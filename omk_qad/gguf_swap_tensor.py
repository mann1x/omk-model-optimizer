# SPDX-License-Identifier: Apache-2.0
r"""Copy a GGUF with ONE tensor replaced by new raw bytes of another type (same name and shape); nothing else changes.

    python -m omk_qad.gguf_swap_tensor IN.gguf OUT.gguf --tensor per_layer_token_embd.weight --type 42 \\
        --raw TABLE.raw [--raw-sha256 HEX]

Unlike :mod:`omk_qad.gguf_swap` (same type, patched in place) the replaced tensor may change size, so the file is
rewritten: the header and every KV are copied byte for byte, the tensor-info records are re-emitted (only the
target's type and every data offset change; names, order and shapes stay), and every other tensor's data -- with
its alignment padding -- is copied verbatim into the realigned data section. Made for dropping the Q2_0 n-gram table
(:mod:`omk_qad.ple_q2_0`) into an exporter GGUF in place of its ternary table, and reusable for any export.

Verified before ``OUT.partial`` is renamed: OUT re-parsed (same tensors, order and shapes; only the target's type
differs), its KV bytes equal IN's, the target's bytes hash to the raw file's sha256, and every other tensor's span
hashes the same in both files. ``OUT.swap_tensor.json``: per-tensor hashes, sizes and the three files' sha256.
OUT is never overwritten.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import time
from pathlib import Path

# (block, bytes) of the types a replacement may take; gguf-py's table is consulted first when it is importable.
_SIZES = {0: (1, 4), 1: (1, 2), 30: (1, 2), 8: (32, 34), 2: (32, 18), 42: (64, 18), 143: (128, 28), 142: (128, 34)}
_SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
_CHUNK = 1 << 24


def type_size(qtype: int) -> tuple[int, int]:
    """(values per block, bytes per block) of ggml type ``qtype``."""
    try:
        import gguf

        qt = gguf.GGMLQuantizationType(qtype)
        if qt in gguf.GGML_QUANT_SIZES:
            return tuple(gguf.GGML_QUANT_SIZES[qt])
    except (ImportError, ValueError):
        pass
    if qtype not in _SIZES:
        raise SystemExit(f"GGUF_SWAPT_FAIL ggml type {qtype}: block size unknown")
    return _SIZES[qtype]


def parse(path: Path) -> dict:
    """Byte layout of a GGUF: KV-region end, alignment, data start and per tensor (name, dims, type, offset)."""
    with open(path, "rb") as f:
        def rd(fmt):
            return struct.unpack("<" + fmt, f.read(struct.calcsize(fmt)))[0]

        def string():
            return f.read(rd("Q")).decode("utf-8")

        def skip(vt):
            if vt == 8:
                f.seek(rd("Q"), 1)
            elif vt == 9:
                it, cnt = rd("I"), rd("Q")
                if it in _SCALAR:
                    f.seek(cnt * struct.calcsize(_SCALAR[it]), 1)
                else:
                    for _ in range(cnt):
                        skip(it)
            else:
                f.seek(struct.calcsize(_SCALAR[vt]), 1)

        if f.read(4) != b"GGUF":
            raise SystemExit(f"GGUF_SWAPT_FAIL {path}: not a GGUF file")
        version = rd("I")
        if version < 2:
            raise SystemExit(f"GGUF_SWAPT_FAIL {path}: GGUF v{version} unsupported")
        n_tensors, n_kv = rd("Q"), rd("Q")
        align = 32
        for _ in range(n_kv):
            key, vt = string(), rd("I")
            if key == "general.alignment" and vt == 4:
                align = rd("I")
            else:
                skip(vt)
        kv_end = f.tell()
        tensors = []
        for _ in range(n_tensors):
            name = string()
            nd = rd("I")
            dims = [rd("Q") for _ in range(nd)]
            tensors.append({"name": name, "dims": dims, "type": rd("I"), "offset": rd("Q")})
        info_end = f.tell()
        size = f.seek(0, 2)
    data_start = -(-info_end // align) * align
    for i, t in enumerate(tensors):  # a tensor's span: its data plus the padding up to the next tensor (or EOF)
        nxt = tensors[i + 1]["offset"] if i + 1 < len(tensors) else size - data_start
        t["span"] = nxt - t["offset"]
        if t["span"] < 0 or t["offset"] % align:
            raise SystemExit(f"GGUF_SWAPT_FAIL {path}: tensor {t['name']} offsets are not ascending/aligned")
    return {"version": version, "n_kv": n_kv, "kv_end": kv_end, "align": align, "info_end": info_end,
            "data_start": data_start, "size": size, "tensors": tensors}


def _copy(fi, fo, start: int, n: int, h=None) -> None:
    fi.seek(start)
    while n:
        b = fi.read(min(_CHUNK, n))
        if not b:
            raise SystemExit("GGUF_SWAPT_FAIL short read")
        fo.write(b)
        if h is not None:
            h.update(b)
        n -= len(b)


def _hash(f, start: int, n: int) -> str:
    h = hashlib.sha256()
    f.seek(start)
    while n:
        b = f.read(min(_CHUNK, n))
        if not b:
            raise SystemExit("GGUF_SWAPT_FAIL short read while hashing")
        h.update(b)
        n -= len(b)
    return h.hexdigest()


def _sha(path: Path) -> str:
    with open(path, "rb") as f:
        return _hash(f, 0, path.stat().st_size)


def swap_tensor(src: Path, out: Path, tensor: str, qtype: int, raw: Path, raw_sha256: str | None = None,
                say=print) -> dict:
    """Write OUT (see the module docstring); returns the report."""
    t0 = time.time()
    part = out.with_name(out.name + ".partial")
    if out.exists() or part.exists():
        raise SystemExit(f"GGUF_SWAPT_FAIL {out} (or its .partial) exists: never overwritten")
    lay = parse(src)
    names = [t["name"] for t in lay["tensors"]]
    if tensor not in names:
        raise SystemExit(f"GGUF_SWAPT_FAIL no tensor {tensor} in {src}")
    tgt = lay["tensors"][names.index(tensor)]
    block, bsize = type_size(qtype)
    n = 1
    for d in tgt["dims"]:
        n *= d
    if tgt["dims"][0] % block:
        raise SystemExit(f"GGUF_SWAPT_FAIL {tensor}: row width {tgt['dims'][0]} is not a multiple of block {block}")
    want = n // block * bsize
    if raw.stat().st_size != want:
        raise SystemExit(f"GGUF_SWAPT_FAIL {raw}: {raw.stat().st_size} bytes, {tensor} {tgt['dims']} as type "
                         f"{qtype} needs {want}")
    raw_sha = _sha(raw)
    if raw_sha256 and raw_sha != raw_sha256:
        raise SystemExit(f"GGUF_SWAPT_FAIL {raw}: sha256 {raw_sha} != the expected {raw_sha256}")
    al = lay["align"]
    # new offsets: every untouched span keeps its length (a multiple of the alignment); the target is padded
    new, off = [], 0
    for t in lay["tensors"]:
        if t is tgt:
            ln = want
            span = -(-want // al) * al if t is not lay["tensors"][-1] else want
        else:
            ln = span = t["span"]
        new.append({**t, "type": qtype if t is tgt else t["type"], "offset": off, "len": ln, "new_span": span})
        off += span
    hashes = {}
    with open(src, "rb") as fi, open(part, "wb") as fo:
        _copy(fi, fo, 0, lay["kv_end"])
        for t in new:
            nb = t["name"].encode("utf-8")
            fo.write(struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(t["dims"])))
            fo.write(b"".join(struct.pack("<Q", d) for d in t["dims"]))
            fo.write(struct.pack("<IQ", t["type"], t["offset"]))
        fo.write(b"\0" * (-(-fo.tell() // al) * al - fo.tell()))
        data_start = fo.tell()
        for t, o in zip(new, lay["tensors"], strict=True):
            if fo.tell() != data_start + t["offset"]:
                raise SystemExit(f"GGUF_SWAPT_FAIL internal: {t['name']} lands at {fo.tell() - data_start}")
            h = hashlib.sha256()
            if o is tgt:
                with open(raw, "rb") as fr:
                    _copy(fr, fo, 0, want, h)
                fo.write(b"\0" * (t["new_span"] - want))
            else:
                _copy(fi, fo, lay["data_start"] + o["offset"], o["span"], h)
            hashes[t["name"]] = h.hexdigest()
        fo.flush()
    # verify OUT from disk
    got = parse(part)
    if [(t["name"], t["dims"]) for t in got["tensors"]] != [(t["name"], t["dims"]) for t in lay["tensors"]]:
        raise SystemExit("GGUF_SWAPT_FAIL OUT's tensor names/order/shapes differ from IN's")
    for a, b in zip(got["tensors"], lay["tensors"], strict=True):
        if a["type"] != (qtype if a["name"] == tensor else b["type"]):
            raise SystemExit(f"GGUF_SWAPT_FAIL {a['name']}: type {b['type']} -> {a['type']}")
    if (got["kv_end"], got["n_kv"], got["align"]) != (lay["kv_end"], lay["n_kv"], lay["align"]):
        raise SystemExit("GGUF_SWAPT_FAIL OUT's KV region differs in size from IN's")
    other_bytes = 0
    with open(src, "rb") as fi, open(part, "rb") as fo:
        if _hash(fi, 0, lay["kv_end"]) != _hash(fo, 0, got["kv_end"]):
            raise SystemExit("GGUF_SWAPT_FAIL OUT's header/KV bytes differ from IN's")
        for a, b in zip(got["tensors"], lay["tensors"], strict=True):
            if a["name"] == tensor:
                if _hash(fo, got["data_start"] + a["offset"], want) != raw_sha:
                    raise SystemExit(f"GGUF_SWAPT_FAIL {tensor}: OUT's bytes != {raw}")
                continue
            ho = _hash(fo, got["data_start"] + a["offset"], b["span"])
            if ho != _hash(fi, lay["data_start"] + b["offset"], b["span"]) or ho != hashes[a["name"]]:
                raise SystemExit(f"GGUF_SWAPT_FAIL {a['name']}: bytes differ between IN and OUT")
            other_bytes += b["span"]
    part.replace(out)
    rep = {"in": str(src), "out": str(out), "tensor": tensor, "raw": str(raw),
           "type": {"in": tgt["type"], "out": qtype}, "dims": tgt["dims"],
           "tensor_bytes": {"in_span": tgt["span"], "out": want},
           "size": {"in": lay["size"], "out": out.stat().st_size, "delta": out.stat().st_size - lay["size"]},
           "n_tensors": len(new), "other_tensors_identical": len(new) - 1, "other_bytes_compared": other_bytes,
           "kv_bytes_identical": lay["kv_end"], "tensor_sha256": hashes,
           "sha256": {"in": _sha(src), "raw": raw_sha, "out": _sha(out)}, "seconds": round(time.time() - t0, 1)}
    Path(str(out) + ".swap_tensor.json").write_text(json.dumps(rep, indent=1))
    say(f"GGUF_SWAPT_DONE {tensor} type {tgt['type']} -> {qtype}, {len(new) - 1} other tensors + KVs byte-identical; "
        f"size {lay['size']} -> {rep['size']['out']} ({rep['size']['delta']:+d}); sha {rep['sha256']['out'][:12]}")
    return rep


def extract(donor: Path, tensor: str, raw: Path, say=print) -> dict:
    """Write ``tensor``'s data bytes from ``donor`` (no re-quantization) to ``raw`` + ``raw.json`` (type, dims, sha)."""
    part = raw.with_name(raw.name + ".partial")
    if raw.exists() or part.exists():
        raise SystemExit(f"GGUF_SWAPT_FAIL {raw} (or its .partial) exists: never overwritten")
    lay = parse(donor)
    t = next((t for t in lay["tensors"] if t["name"] == tensor), None)
    if t is None:
        raise SystemExit(f"GGUF_SWAPT_FAIL no tensor {tensor} in {donor}")
    block, bsize = type_size(t["type"])
    n = 1
    for d in t["dims"]:
        n *= d
    nb = n // block * bsize
    if nb > t["span"]:
        raise SystemExit(f"GGUF_SWAPT_FAIL {tensor}: {nb} bytes > its span {t['span']} in {donor}")
    h = hashlib.sha256()
    with open(donor, "rb") as fi, open(part, "wb") as fo:
        _copy(fi, fo, lay["data_start"] + t["offset"], nb, h)
    if _sha(part) != h.hexdigest():
        raise SystemExit(f"GGUF_SWAPT_FAIL {part} does not read back to the bytes copied")
    part.replace(raw)
    rep = {"donor": str(donor), "tensor": tensor, "type": t["type"], "dims": t["dims"], "bytes": nb,
           "sha256": h.hexdigest(), "donor_sha256": _sha(donor)}
    Path(str(raw) + ".json").write_text(json.dumps(rep, indent=1))
    say(f"GGUF_SWAPT_EXTRACT {tensor} type {t['type']} dims {t['dims']} {nb} bytes sha {rep['sha256'][:12]}")
    return rep


def main(argv=None) -> None:
    """CLI (``extract DONOR.gguf RAW --tensor NAME`` writes a tensor's bytes for a later swap)."""
    import sys

    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "extract":
        ex = argparse.ArgumentParser(prog="python -m omk_qad.gguf_swap_tensor extract")
        ex.add_argument("donor", type=Path)
        ex.add_argument("raw", type=Path)
        ex.add_argument("--tensor", required=True)
        e = ex.parse_args(argv[1:])
        extract(e.donor, e.tensor, e.raw)
        return
    ap = argparse.ArgumentParser(prog="python -m omk_qad.gguf_swap_tensor", description=__doc__.split("\n\n")[0])
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--tensor", required=True)
    ap.add_argument("--type", type=int, required=True, help="ggml type id of the replacement bytes")
    ap.add_argument("--raw", type=Path, required=True, help="the tensor's new bytes, exactly the type's size")
    ap.add_argument("--raw-sha256", default=None)
    a = ap.parse_args(argv)
    swap_tensor(a.src, a.out, a.tensor, a.type, a.raw, a.raw_sha256)


if __name__ == "__main__":
    main()
