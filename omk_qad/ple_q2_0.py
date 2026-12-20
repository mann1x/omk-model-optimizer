# SPDX-License-Identifier: Apache-2.0
"""Qwen4's n-gram (PLE) row table as GGML ``Q2_0`` blocks, encoded with the searched-scale rounding ``q2_0s``.

The table is frozen stock weights (the trainer never updates it), so its GGUF form is a function of the checkpoint's
BF16 table only: built once here, then dropped into every export with :mod:`omk_qad.gguf_swap_tensor`
(``per_layer_token_embd.weight``, ggml type 42, same ``[128, rows]`` shape as the exporter's ternary table).

Row order and values are the exporter's (``qad_export._add_ple_table``): the checkpoint's ``ngram_embedding.shard_N``
tensors concatenated in shard order, one 128-wide row per GGUF row, unfolded and unscaled.

Q2_0 (ggml-common.h ``block_q2_0``, llama.cpp b12386 and the opencoti engine): 64 values per block, fp16 ``d`` then
16 bytes of 2-bit codes (value j in bits ``2*(j%4)`` of byte ``j/4``), value = (code - 1) x d, i.e. levels
{-1, 0, 1, 2} x d. A 128-wide row is two blocks, 36 bytes (2.25 bpw).

Rounding ``q2_0s`` (bm-926, omnimergekit ``recipes/qwen4_35b_a3b_prune/ngram_table_quant.py::q2_0_rows(x,
search=True)``, measured +0.0064 nats on the stock 27B vs +0.0215 for the reference absmax encoder): per group d from
a grid of +-absmax fractions (fp16; a negative d gives levels {-2, -1, 0, 1} x |d|, which the stock decoder reads
unchanged since d keeps its sign bit), the least squared error kept (first grid point on ties). :func:`encode` is the
same search returning the codes and d; ``build`` proves on EVERY row that libggml's own Q2_0 decoder applied to the
written bytes equals the imported ``q2_0_rows`` values (value-exact; only the sign of a zero may differ).

  python -m omk_qad.ple_q2_0 build --model DIR --out TABLE.raw --ngq .../ngram_table_quant.py --llama-cpp DIR
      writes TABLE.raw (uint8 [rows, 36], the tensor's GGUF bytes), TABLE.raw.json (provenance, sha256, error)
  python -m omk_qad.ple_q2_0 rowmap --model DIR --gguf EXPORT.gguf [--rows 4096]
      proves the row mapping on an exporter GGUF: its ternary table rows = the exact per-row ternary of the BF16
      checkpoint rows at the same index (sampled across every shard)
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import torch

GGML_TYPE_Q2_0 = 42
QK2_0 = 64
BLOCK_BYTES = 2 + QK2_0 // 4  # 18
GRID = (1.0, 0.85, 0.75, 0.66, 0.6, 0.55, 0.5, 0.45, 0.4, -0.4, -0.45, -0.5, -0.55, -0.6, -0.66, -0.75, -1.0)
FORMAT = "omk_ple_q2_0_v1"


def _roundf(v: torch.Tensor) -> torch.Tensor:
    """C ``roundf`` (half away from zero)."""
    return torch.trunc(v + 0.5 * torch.sign(v))


def encode(x: torch.Tensor, search: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """(codes uint8 [n, 64] in 0..3, d fp16 [n]) of float32 groups ``x`` [n, 64].

    ``search=False`` is ggml's ``quantize_row_q2_0_ref`` (d = absmax); ``search=True`` the q2_0s grid search.
    """
    if x.dim() != 2 or x.shape[1] != QK2_0:
        raise ValueError(f"groups must be [n, {QK2_0}], got {tuple(x.shape)}")
    x = x.float()
    amax = x.abs().amax(dim=1, keepdim=True)
    best_q = best_d = best_err = None
    for f in GRID if search else (1.0,):
        d16 = (amax * f).to(torch.float16)
        d = d16.to(x.dtype) if search else amax  # the reference divides by the fp32 absmax, stores it as fp16
        inv = torch.where(d != 0, 1.0 / d, torch.zeros_like(d))
        qi = torch.clamp(_roundf(x * inv), -1, 2)
        if not search:
            return (qi + 1).to(torch.uint8), d16[:, 0]
        err = ((qi * d - x) ** 2).sum(dim=1, keepdim=True)
        if best_q is None:
            best_q, best_d, best_err = qi, d16, err
        else:
            take = err < best_err
            best_q, best_d, best_err = torch.where(take, qi, best_q), torch.where(take, d16, best_d), \
                torch.where(take, err, best_err)
    return (best_q + 1).to(torch.uint8), best_d[:, 0]


def pack(codes: torch.Tensor, d: torch.Tensor) -> np.ndarray:
    """uint8 [n, 18]: ``block_q2_0`` bytes (fp16 d little-endian, then four 2-bit codes per byte, low bits first)."""
    n = codes.shape[0]
    c = codes.to(torch.uint8).view(n, QK2_0 // 4, 4)
    qs = c[..., 0] | (c[..., 1] << 2) | (c[..., 2] << 4) | (c[..., 3] << 6)
    out = np.empty((n, BLOCK_BYTES), dtype=np.uint8)
    out[:, :2] = d.to(torch.float16).contiguous().view(torch.uint8).view(n, 2).numpy()
    out[:, 2:] = qs.numpy()
    return out


def decode(raw: np.ndarray) -> np.ndarray:
    """float32 [n, 64] of ``block_q2_0`` bytes [n, 18]: numpy port of ``dequantize_row_q2_0``.

    For tests; the build's proof uses libggml itself.
    """
    raw = np.ascontiguousarray(raw, dtype=np.uint8).reshape(-1, BLOCK_BYTES)
    d = raw[:, :2].copy().view(np.float16).astype(np.float32)
    qs = raw[:, 2:]
    codes = np.stack([(qs >> s) & 3 for s in (0, 2, 4, 6)], axis=2).reshape(-1, QK2_0)
    return (codes.astype(np.int32) - 1).astype(np.float32) * d


def load_ngq(path: str | Path):
    """Load omnimergekit's ``ngram_table_quant.py`` as a module (its ``q2_0_rows`` is the rounding of record)."""
    spec = importlib.util.spec_from_file_location("omk_ngram_table_quant", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ggml(llama_cpp: Path):
    import ctypes

    from .ggml_lib import GGMLLib

    gl = GGMLLib(llama_cpp)
    gl.lib.ggml_type_name.restype = ctypes.c_char_p
    gl.lib.ggml_type_name.argtypes = (ctypes.c_int,)
    name = gl.lib.ggml_type_name(GGML_TYPE_Q2_0).decode()
    if name != "q2_0" or gl.row_size(GGML_TYPE_Q2_0, 128) != 2 * BLOCK_BYTES:
        raise SystemExit(f"PLE_Q2_FAIL {gl.path}: ggml type {GGML_TYPE_Q2_0} is {name!r}, "
                         f"row_size(128) {gl.row_size(GGML_TYPE_Q2_0, 128)}")
    return gl


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def build(model_dir: Path, out: Path, ngq_path: Path, llama_cpp: Path, chunk: int = 1 << 18, log=print) -> dict:
    """Encode every table row (see the module docstring); every chunk verified through libggml before it is written."""
    from safetensors import safe_open

    from .ple_table import checkpoint_shards

    if out.exists():
        raise SystemExit(f"PLE_Q2_FAIL {out} exists: never overwritten")
    ngq = load_ngq(ngq_path)
    gl = _ggml(llama_cpp)
    tables = checkpoint_shards(model_dir)
    if len(tables) != 1:
        raise SystemExit(f"PLE_Q2_FAIL {model_dir}: {len(tables)} n-gram tables, expected one")
    (name, shards), = tables.items()
    t0, rows, err, ref, zsign, h = time.time(), 0, 0.0, 0.0, 0, hashlib.sha256()
    part = out.with_name(out.name + ".partial")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(part, "wb") as fo:
        for si, (key, fname) in enumerate(shards):
            with safe_open(str(Path(model_dir) / fname), "pt") as f:
                xs = f.get_tensor(key)
            if xs.dim() != 2 or xs.shape[1] != 2 * QK2_0:
                raise SystemExit(f"PLE_Q2_FAIL {key}: shape {tuple(xs.shape)}, rows must be 128 wide")
            for i in range(0, xs.shape[0], chunk):
                x = xs[i:i + chunk].float()
                n = x.shape[0]
                g = x.reshape(-1, QK2_0)
                codes, d = encode(g)
                raw = pack(codes, d).reshape(n, 2 * BLOCK_BYTES)
                want = ngq.q2_0_rows(g, search=True).numpy().reshape(n, 2 * QK2_0)
                got = gl.dequantize(GGML_TYPE_Q2_0, raw, 2 * QK2_0)
                if not np.isfinite(got).all() or not np.array_equal(got, want):
                    bad = int((got != want).any(1).sum())
                    raise SystemExit(f"PLE_Q2_FAIL {key} rows {i}..{i + n}: libggml decode != q2_0_rows on {bad} rows")
                zsign += int((np.signbit(got) != np.signbit(want)).sum())
                xn = x.numpy()
                err += float(((got - xn).astype(np.float64) ** 2).sum())
                ref += float((xn.astype(np.float64) ** 2).sum())
                b = raw.tobytes()
                fo.write(b)
                h.update(b)
                rows += n
            if si % 8 == 0 or si == len(shards) - 1:
                log(f"PLE_Q2 shard {si + 1}/{len(shards)} rows {rows} rel_err {(err / ref) ** 0.5:.6f} "
                    f"{time.time() - t0:.0f}s")
        fo.flush()
    if _sha(part) != h.hexdigest():
        raise SystemExit("PLE_Q2_FAIL the written file does not read back to the bytes hashed while writing")
    part.replace(out)
    rep = {"format": FORMAT, "ggml_type": GGML_TYPE_Q2_0, "gguf_name": "per_layer_token_embd.weight",
           "table": name, "source": str(model_dir), "shards": len(shards), "rows": rows, "row_bytes": 2 * BLOCK_BYTES,
           "gguf_shape": [2 * QK2_0, rows], "bytes": rows * 2 * BLOCK_BYTES, "sha256": h.hexdigest(),
           "rounding": "q2_0s (d grid search per 64-group, sign included)", "grid": list(GRID),
           "rounding_ref": {"file": str(ngq_path), "sha256": _sha(Path(ngq_path)), "fn": "q2_0_rows(x, search=True)"},
           "proof": {"rows_checked": rows, "decoder": str(gl.path), "value_exact": True, "zero_sign_diffs": zsign},
           "rel_err": (err / ref) ** 0.5 if ref else 0.0, "seconds": round(time.time() - t0, 1)}
    Path(str(out) + ".json").write_text(json.dumps(rep, indent=1))
    log("PLE_Q2_DONE " + json.dumps({k: rep[k] for k in ("rows", "bytes", "sha256", "rel_err", "seconds")}))
    return rep


def rowmap(model_dir: Path, gguf_path: Path, rows: int = 4096, seed: int = 0, log=print) -> dict:
    """Exporter GGUF's ternary table row r == ternary_rows(checkpoint row r): a random run of rows in every shard."""
    from safetensors import safe_open

    from .ple_table import checkpoint_shards, ternary_rows
    from .ternary import BLOCK_BYTES as TB
    from .ternary import TYPES, gguf_tensor_index, unpack

    info = gguf_tensor_index(gguf_path)[0]["per_layer_token_embd.weight"]
    fmt = {v: k for k, v in TYPES.items()}[info["type"]]
    (name, shards), = checkpoint_shards(model_dir).items()
    gen, base, seen, bad = torch.Generator().manual_seed(seed), 0, 0, 0
    with open(gguf_path, "rb") as fg:
        for key, fname in shards:
            with safe_open(str(Path(model_dir) / fname), "pt") as f:
                sl = f.get_slice(key)
                n_rows = sl.get_shape()[0]
                k = min(n_rows, max(1, rows // len(shards)))
                r0 = int(torch.randint(0, n_rows - k + 1, (1,), generator=gen))
                x = sl[r0:r0 + k]
            pick = torch.arange(r0, r0 + k)
            trits, s = ternary_rows(x.float())
            want = trits.float() * s.float().unsqueeze(1)
            raw = np.empty((len(pick), TB[fmt]), dtype=np.uint8)
            for j, r in enumerate(pick.tolist()):
                fg.seek(info["offset"] + (base + r) * TB[fmt])
                raw[j] = np.frombuffer(fg.read(TB[fmt]), dtype=np.uint8)
            t, d = unpack(fmt, raw, 128)
            got = t.float().reshape(len(pick), 128) * d.float().reshape(len(pick), -1)
            bad += int((got != want).any(1).sum())
            seen, base = seen + len(pick), base + n_rows
    rep = {"gguf": str(gguf_path), "type": fmt, "gguf_rows": info["shape"][1], "checkpoint_rows": base,
           "rows_checked": seen, "mismatch": bad}
    log("PLE_Q2_ROWMAP " + json.dumps(rep))
    return rep


def _decode_rows(fg, info: dict, rows: np.ndarray, gl) -> np.ndarray:
    """float32 [len(rows), 128] of table rows ``rows`` of a GGUF tensor (any ternary or libggml type)."""
    from .gguf_swap_tensor import type_size
    from .ternary import TYPES, unpack

    width = info["shape"][0]
    tern = {v: k for k, v in TYPES.items()}
    if info["type"] in tern:
        from .ternary import BLOCK_BYTES as TB

        rb = width // 128 * TB[tern[info["type"]]]
    elif info["type"] in (0, 1, 30):
        rb = width * (4 if info["type"] == 0 else 2)
    else:
        block, bsize = type_size(info["type"])
        rb = width // block * bsize
    raw = np.empty((len(rows), rb), dtype=np.uint8)
    for j, r in enumerate(rows.tolist()):
        fg.seek(info["offset"] + int(r) * rb)
        raw[j] = np.frombuffer(fg.read(rb), dtype=np.uint8)
    if info["type"] in tern:
        t, d = unpack(tern[info["type"]], raw, width)
        return (t.float().reshape(len(rows), width) * d.float().repeat_interleave(128, 1)).numpy()
    if info["type"] == 0:
        return raw.view(np.float32).copy()
    if info["type"] == 1:
        return raw.view(np.float16).astype(np.float32)
    if info["type"] == 30:
        return (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    return gl.dequantize(info["type"], raw, width)


def compare(model_dir: Path, ggufs: list[Path], llama_cpp: Path, per_shard: int = 64, seed: int = 0,
            log=print) -> dict:
    """Each GGUF's n-gram table against the BF16 checkpoint rows at the SAME index; returns {gguf: stats}.

    Rows: both ends of the table and a random run in every shard. Stats: shape, per-row cosine, relative error,
    least-squares gain of the decoded row onto the BF16 row (1 for an unscaled LS quantizer) and the cosine with the
    NEIGHBOUR row (~0 unless the rows are permuted).
    """
    from safetensors import safe_open

    from .ggml_lib import GGMLLib
    from .ple_table import checkpoint_shards
    from .ternary import gguf_tensor_index

    (name, shards), = checkpoint_shards(model_dir).items()
    gen = torch.Generator().manual_seed(seed)
    xs, ids, base = [], [], 0
    for si, (key, fname) in enumerate(shards):
        with safe_open(str(Path(model_dir) / fname), "pt") as f:
            sl = f.get_slice(key)
            n = sl.get_shape()[0]
            if si in (0, len(shards) - 1):  # the table's first and last rows
                r0 = 0 if si == 0 else n - per_shard - 1
            else:
                r0 = int(torch.randint(0, n - per_shard - 1, (1,), generator=gen))
            xs.append(sl[r0:r0 + per_shard + 1].float().numpy())
            ids.append(np.arange(base + r0, base + r0 + per_shard + 1))
            base += n
    x, ids = np.concatenate(xs), np.concatenate(ids)
    gl = GGMLLib(llama_cpp)
    out = {}
    for g in ggufs:
        info = gguf_tensor_index(g)[0]["per_layer_token_embd.weight"]
        rep = {"type": info["type"], "shape": info["shape"], "checkpoint_rows": base,
               "shape_ok": info["shape"] == [x.shape[1], base]}
        with open(g, "rb") as fg:
            q = _decode_rows(fg, info, ids, gl)
        live = np.abs(x).sum(1) > 0
        dot, nx, nq = (q * x).sum(1), np.linalg.norm(x, axis=1), np.linalg.norm(q, axis=1)
        cos = dot[live] / np.maximum(nx[live] * nq[live], 1e-30)
        gain = dot[live] / np.maximum(nq[live] ** 2, 1e-30)
        nb = (q[:-1] * x[1:]).sum(1) / np.maximum(nq[:-1] * nx[1:], 1e-30)
        rep |= {"rows": len(ids), "zero_rows": int((~live).sum()),
                "cos_min": float(cos.min()), "cos_mean": float(cos.mean()),
                "rel_err": float(np.sqrt(((q - x) ** 2).sum() / (x ** 2).sum())),
                "ls_gain_mean": float(gain.mean()), "ls_gain_p01_p99": [float(np.quantile(gain, .01)),
                                                                        float(np.quantile(gain, .99))],
                "neighbour_cos_abs_mean": float(np.abs(nb).mean()),
                "first_last_ids": [int(ids[0]), int(ids[-1])]}
        out[str(g)] = rep
        log("PLE_Q2_COMPARE " + json.dumps({"gguf": Path(g).name, **rep}))
    return out


def main(argv=None) -> None:
    """CLI."""
    ap = argparse.ArgumentParser(prog="python -m omk_qad.ple_q2_0", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--model", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--ngq", type=Path, required=True,
                   help="omnimergekit recipes/qwen4_35b_a3b_prune/ngram_table_quant.py")
    b.add_argument("--llama-cpp", type=Path, required=True, help="llama.cpp tree with build/bin/libggml-base.so")
    b.add_argument("--chunk", type=int, default=1 << 18)
    m = sub.add_parser("rowmap")
    m.add_argument("--model", type=Path, required=True)
    m.add_argument("--gguf", type=Path, required=True)
    m.add_argument("--rows", type=int, default=4096)
    c = sub.add_parser("compare")
    c.add_argument("--model", type=Path, required=True)
    c.add_argument("--llama-cpp", type=Path, required=True)
    c.add_argument("--per-shard", type=int, default=64)
    c.add_argument("ggufs", type=Path, nargs="+")
    a = ap.parse_args(argv)
    if a.cmd == "compare":
        compare(a.model, a.ggufs, a.llama_cpp, a.per_shard)
    elif a.cmd == "build":
        build(a.model, a.out, a.ngq, a.llama_cpp, a.chunk)
    elif rowmap(a.model, a.gguf, a.rows)["mismatch"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
