# SPDX-License-Identifier: Apache-2.0
"""Lossless packing of K-FAC factor files for archival.

Owner 2026-12-10: "Lossless triangle repacking for K-FAC factors".

A K-FAC factor file (``omk_qad.kfac`` -> ``layer_NN.pt``) holds per-layer dicts of Kronecker factors A [.., n, n] and
G [.., m, m] (fp16, stacked per expert for MoE layers) plus scales/counts. A and G are symmetric, so storing only the
upper triangle halves them; zstd alone gets ~1.08x on this data.

``pack``   layer_NN.pt -> layer_NN.pt.kfpack  (torch.save of the same dict; every exactly-symmetric [.., n, n] tensor is
           replaced by {"__triu__": flat upper-triangle values, "shape", "dtype"}; anything else is kept as is),
           then optionally zstd (``--zstd LEVEL``) -> layer_NN.pt.kfpack.zst.
``unpack`` the reverse; the restored file is re-verified tensor by tensor against the manifest (sha256 of every tensor's
           bytes, keyed by its dotted path) and the original file's sha256 is checked when torch.save reproduces it.
``verify`` pack -> unpack in memory and compare every tensor bit for bit (used before any original is deleted).

A directory manifest ``kfpack.manifest.json`` records, per file: original size + sha256, packed size + sha256, and the
sha256 of every tensor. Nothing here is lossy: a tensor that is not exactly symmetric is stored whole.

  python -m omk_qad.asset_pack pack   SRC_DIR OUT_DIR [--zstd 3] [--threads 8]
  python -m omk_qad.asset_pack unpack PACK_DIR OUT_DIR [--only layer_03.pt,layer_30.pt]
  python -m omk_qad.asset_pack verify FILE.pt
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

MANIFEST = "kfpack.manifest.json"
EXT = ".kfpack"


def _sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


def _sha_t(t: torch.Tensor) -> str:
    t = t.detach().contiguous().cpu()
    raw = t.reshape(-1).view(torch.uint8).numpy().tobytes() if t.numel() else b""  # reshape: 0-dim tensors
    return hashlib.sha256(raw).hexdigest() + f":{t.dtype}:{tuple(t.shape)}"


def _walk(o, p=""):
    if torch.is_tensor(o):
        yield p, o
    elif isinstance(o, dict):
        for k, v in o.items():
            yield from _walk(v, f"{p}.{k}")
    elif isinstance(o, (list, tuple)):
        for i, v in enumerate(o):
            yield from _walk(v, f"{p}[{i}]")


def _is_sym(t: torch.Tensor) -> bool:
    return (t.dim() >= 2 and t.shape[-1] == t.shape[-2] and t.shape[-1] > 1 and t.is_floating_point()
            and torch.equal(t, t.transpose(-1, -2)))


def _pack_obj(o):
    if torch.is_tensor(o):
        if _is_sym(o):
            n = o.shape[-1]
            iu = torch.triu_indices(n, n)
            flat = o.reshape(-1, n, n)[:, iu[0], iu[1]].contiguous()
            return {"__triu__": flat, "shape": list(o.shape), "dtype": str(o.dtype)}
        return o
    if isinstance(o, dict):
        return {k: _pack_obj(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_pack_obj(v) for v in o]
    if isinstance(o, tuple):
        return tuple(_pack_obj(v) for v in o)
    return o


def _unpack_obj(o):
    if isinstance(o, dict) and "__triu__" in o:
        shape = o["shape"]
        n = shape[-1]
        flat = o["__triu__"]
        iu = torch.triu_indices(n, n)
        full = torch.empty((flat.shape[0], n, n), dtype=flat.dtype)
        full[:, iu[0], iu[1]] = flat
        full[:, iu[1], iu[0]] = flat
        return full.reshape(shape)
    if isinstance(o, dict):
        return {k: _unpack_obj(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_unpack_obj(v) for v in o]
    if isinstance(o, tuple):
        return tuple(_unpack_obj(v) for v in o)
    return o


def _tensor_shas(obj) -> dict:
    return {p: _sha_t(t) for p, t in _walk(obj)}


def _zstd(src: Path, level: int, threads: int) -> Path:
    dst = src.with_name(src.name + ".zst")
    subprocess.run(["zstd", f"-{level}", f"-T{threads}", "-q", "-f", "--rm", str(src), "-o", str(dst)], check=True)
    return dst


def pack_file(src: Path, out_dir: Path, zstd: int | None, threads: int) -> dict:
    """Pack one factor file; returns its manifest entry. The packed file is verified by an in-memory unpack."""
    t0 = time.time()
    obj = torch.load(src, map_location="cpu", weights_only=False)
    shas = _tensor_shas(obj)
    packed = _pack_obj(obj)
    back = _tensor_shas(_unpack_obj(packed))
    if back != shas:
        bad = [k for k in shas if back.get(k) != shas[k]][:5]
        raise SystemExit(f"KFPACK_FAIL {src}: in-memory round trip differs on {bad}")
    out = out_dir / (src.name + EXT)
    tmp = out.with_name(out.name + ".partial")
    torch.save(packed, tmp)
    os.replace(tmp, out)
    final = _zstd(out, zstd, threads) if zstd else out
    n_sym = sum(1 for p, t in _walk(obj) if _is_sym(t))
    return {"file": src.name, "orig_size": src.stat().st_size, "orig_sha256": _sha_file(src),
            "packed": final.name, "packed_size": final.stat().st_size, "packed_sha256": _sha_file(final),
            "tensors": shas, "n_triu": n_sym, "sec": round(time.time() - t0, 1)}


def unpack_file(pk: Path, ent: dict, out_dir: Path) -> None:
    """Restore one original file from its packed form and check it against the manifest entry."""
    if _sha_file(pk) != ent["packed_sha256"]:
        raise SystemExit(f"KFPACK_FAIL {pk}: packed sha256 differs from the manifest")
    if pk.name.endswith(".zst"):
        data = subprocess.run(["zstd", "-d", "-q", "-c", str(pk)], check=True, capture_output=True).stdout
        packed = torch.load(io.BytesIO(data), map_location="cpu", weights_only=False)
    else:
        packed = torch.load(pk, map_location="cpu", weights_only=False)
    obj = _unpack_obj(packed)
    if _tensor_shas(obj) != ent["tensors"]:
        raise SystemExit(f"KFPACK_FAIL {pk}: restored tensors differ from the manifest")
    out = out_dir / ent["file"]
    if out.exists():
        raise SystemExit(f"KFPACK_FAIL {out} exists (never overwritten)")
    tmp = out.with_name(out.name + ".partial")
    torch.save(obj, tmp)
    os.replace(tmp, out)
    same = _sha_file(out) == ent["orig_sha256"]
    note = "identical" if same else "differs (torch.save bytes, tensors exact)"
    print(f"KFPACK_UNPACKED {out.name} tensors bit-exact; file sha256 {note}", flush=True)


def main(argv=None) -> None:
    """CLI: pack / unpack / verify; KFPACK_* lines."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    p1 = sp.add_parser("pack")
    p1.add_argument("src")
    p1.add_argument("out")
    p1.add_argument("--zstd", type=int, default=None, help="zstd level for the packed files (default: none)")
    p1.add_argument("--threads", type=int, default=8)
    p1.add_argument("--glob", default="layer_*.pt")
    p2 = sp.add_parser("unpack")
    p2.add_argument("src")
    p2.add_argument("out")
    p2.add_argument("--only", default=None, help="comma list of original file names (default: all of the manifest)")
    p3 = sp.add_parser("verify")
    p3.add_argument("file")
    a = ap.parse_args(argv)
    if a.cmd == "verify":
        obj = torch.load(a.file, map_location="cpu", weights_only=False)
        packed = _pack_obj(obj)
        ok = _tensor_shas(_unpack_obj(packed)) == _tensor_shas(obj)
        buf = io.BytesIO()
        torch.save(packed, buf)
        osz = Path(a.file).stat().st_size
        print(f"KFPACK_VERIFY {a.file} {'OK' if ok else 'FAIL'} orig {osz / 1e9:.3f} GB "
              f"packed {buf.tell() / 1e9:.3f} GB ({osz / max(1, buf.tell()):.2f}x)", flush=True)
        sys.exit(0 if ok else 1)
    src, out = Path(a.src), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "pack":
        man_p = out / MANIFEST
        man = json.loads(man_p.read_text()) if man_p.exists() else {"version": 1, "files": {}}
        files = sorted(src.glob(a.glob))
        if not files:
            raise SystemExit(f"KFPACK_FAIL no {a.glob} in {src}")
        for f in files:
            if f.name in man["files"] and (out / man["files"][f.name]["packed"]).exists():
                continue  # resumable
            ent = pack_file(f, out, a.zstd, a.threads)
            man["files"][f.name] = ent
            tmp = man_p.with_name(MANIFEST + ".partial")
            tmp.write_text(json.dumps(man, indent=1))
            os.replace(tmp, man_p)
            print(f"KFPACK {f.name} {ent['orig_size'] / 1e9:.3f} -> {ent['packed_size'] / 1e9:.3f} GB "
                  f"({ent['orig_size'] / ent['packed_size']:.2f}x, {ent['n_triu']} triangles, {ent['sec']}s)",
                  flush=True)
        o = sum(e["orig_size"] for e in man["files"].values())
        p = sum(e["packed_size"] for e in man["files"].values())
        print(f"KFPACK_DONE {len(man['files'])} files {o / 1e9:.1f} -> {p / 1e9:.1f} GB ({o / max(1, p):.2f}x)",
              flush=True)
    else:
        man = json.loads((src / MANIFEST).read_text())
        only = set(a.only.split(",")) if a.only else None
        if only and only - set(man["files"]):
            raise SystemExit(f"KFPACK_FAIL --only names not in the manifest: {sorted(only - set(man['files']))}")
        done = 0
        for name, ent in sorted(man["files"].items()):
            if only and name not in only:
                continue
            done += 1
            if (out / ent["file"]).exists():  # written by os.replace after the tensor check -> complete; resumable
                print(f"KFPACK_UNPACK_SKIP {ent['file']} exists", flush=True)
                continue
            unpack_file(src / ent["packed"], ent, out)
        print(f"KFPACK_UNPACK_DONE {done} files", flush=True)


if __name__ == "__main__":
    main()
