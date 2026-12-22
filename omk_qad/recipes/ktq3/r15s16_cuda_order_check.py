# SPDX-License-Identifier: Apache-2.0
"""bm-934 (CPU): is a CPU KTQ3_0 export's difference from a CUDA-served dense export ONLY the reduction order?

The r15s16 grid's encoder (``ternary._subscale_quant``) sums 16 and 256 products with ``torch.sum``; on CUDA that sum
runs in a fixed tree order (pinned by ``tests/test_ktq3_r15s16_cuda.py::test_torch_reduce_order_is_the_kernels``;
the bit-exact kernel ``ktq3_cuda.table_quant_r15s16`` reproduces it), on the CPU in another. Near-ties in the
least-squares start / super-scale choice then pick a different (q, D, k) for a few sub-blocks.

This builds the student from a checkpoint on the CPU, re-encodes the chosen KTQ3_0 tensors with ``_subscale_quant``'s
arithmetic but CUDA's summation order (``cuda_order_subscale``), and compares, per tensor:

* the CPU export's KTQ3_0 bytes (``--gguf``) vs the CUDA-order bytes: blocks that differ;
* the dense export (``--hf``, served on CUDA) folded back vs the CUDA-order decode: 16-sub-blocks encoded differently
  (expected 0), and the CPU export's decode vs the same: sub-blocks encoded differently.

    python r15s16_cuda_order_check.py --gguf X-KTQ3_0.gguf --hf DENSE_DIR --out report.json [--tensors a,b] -- \
        <the export's omk_qad.train flags: --mode qad --model .. --layout .. --cache .. --load CKPT --grid-table r15s16>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from omk_qad import ktq3_codec


def _s16(v: torch.Tensor) -> torch.Tensor:
    v = 0.0 + v
    for off in (8, 4, 2, 1):
        v = v[..., :off] + v[..., off : 2 * off]
    return v[..., 0]


def _s256(x: torch.Tensor) -> torch.Tensor:
    m = x[..., 0].numel()
    if m < 16:  # 64 lanes, one float4 each, then lane t + (t + 32)
        v = 0.0 + x.reshape(*x.shape[:-1], 64, 4)
        a = ((v[..., 0] + v[..., 1]) + v[..., 2]) + v[..., 3]
        a = a[..., :32] + a[..., 32:]
    else:  # 32 lanes, float4 t and t + 32
        v = x.reshape(*x.shape[:-1], 2, 32, 4)
        v = (0.0 + v[..., 0, :, :]) + v[..., 1, :, :]
        a = ((v[..., 0] + v[..., 1]) + v[..., 2]) + v[..., 3]
    for off in (16, 8, 4, 2, 1):
        a = a[..., :off] + a[..., off : 2 * off]
    return a[..., 0]


def cuda_order_subscale(x: torch.Tensor, table: str, ready: torch.Tensor | None = None, iters: int = 4):
    """``ternary._subscale_quant`` line for line, with torch.sum replaced by CUDA's 16 / 256 reduction trees."""
    from omk_qad.ternary import (
        GRID_TABLES,
        SUBSCALE_STARTS,
        SUBSCALE_SUPER,
        SUBSCALE_TABLES,
        G,
        _table_round,
    )

    sup, sub, bits = SUBSCALE_TABLES[table]
    rows, n = x.shape
    lv = torch.tensor(GRID_TABLES[table], dtype=torch.float32, device=x.device)
    w = x.detach().float().reshape(rows, n // sub, sub)
    if ready is None:
        imp = torch.ones_like(w)
    else:
        r = ready.to(w.device).float()
        imp = (r.expand(rows, n // G, G) if r.dim() == 2 else r).reshape(rows, n // sub, sub)
    tiny = torch.finfo(torch.float32).tiny
    amax = w.abs().amax(-1).clamp_min(tiny)
    best_s = amax / lv[-1]
    best_e = torch.full_like(amax, float("inf"))
    for f0 in SUBSCALE_STARTS:
        s = amax * f0 / lv[-1]
        for _ in range(iters + 2):
            q = _table_round(w / s[..., None], lv)
            s_new = _s16(imp * q * w) / _s16(imp * q * q).clamp_min(tiny)
            s = torch.where(s_new > 0, s_new, s)
        q = _table_round(w / s[..., None], lv)
        e = _s16(imp * (q * s[..., None] - w) ** 2)
        k = e < best_e
        best_e, best_s = torch.where(k, e, best_e), torch.where(k, s, best_s)
    per, lvl = sup // sub, 2**bits
    sb = best_s.reshape(rows, n // sup, per)
    out = None
    for f in SUBSCALE_SUPER:
        big = (sb.amax(-1) * f).half().float().clamp_min(tiny)
        k = (sb / big[..., None] * lvl).round().clamp(1, lvl)
        d = (big[..., None] * k / lvl).reshape(rows, n // sub)
        q = _table_round(w / d[..., None], lv)
        e = _s256((imp * (q * d[..., None] - w) ** 2).reshape(rows, n // sup, -1))
        if out is None:
            out = [q, d, big, k, e]
        else:
            m = e < out[4]
            ms = m[..., None].expand(rows, n // sup, per).reshape(rows, n // sub)
            out = [torch.where(ms[..., None], q, out[0]), torch.where(ms, d, out[1]), torch.where(m, big, out[2]),
                   torch.where(m[..., None], k, out[3]), torch.where(m, e, out[4])]
    q, d, big, k, _ = out
    zero = (big <= tiny)[..., None].expand(rows, n // sup, per).reshape(rows, n // sub)
    q[zero] = 0
    return q, d, big, k.reshape(rows, n // sub).long()


def main(argv=None) -> int:
    """Re-encode in CUDA order and compare; write the report."""
    argv = sys.argv[1:] if argv is None else argv
    cut = argv.index("--") if "--" in argv else len(argv)
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--hf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tensors", default="", help="GGUF names (default: every KTQ3_0 tensor)")
    a = ap.parse_args(argv[:cut])
    from safetensors import safe_open

    from omk_qad import ternary
    from omk_qad import train as T
    from omk_qad.ternary import HadamardBasis, fold_colperm, gguf_tensor_index

    ta = T.build_parser().parse_args(["--phase", "train", *argv[cut + 1 :]])
    if ta.imatrix == "auto":  # as train.main resolves it
        ta.imatrix = str(Path(ta.cache) / "imatrix.pt") if (Path(ta.cache) / "imatrix.pt").exists() else "none"
    layout = torch.load(ta.layout, weights_only=False)
    ternary.install_layout_signs(layout)  # before build_student, as train.main: the latents take the basis then
    student, lats, _, _, _ = T.build_student(ta, layout)
    T.load_state(ta.load, lats, student, None, weights_only=True)
    idx, _ = gguf_tensor_index(Path(a.gguf))
    raw_all = np.memmap(a.gguf, dtype=np.uint8, mode="r")
    where = {}
    for s in sorted(Path(a.hf).glob("*.safetensors")):
        with safe_open(s, "pt") as f:
            for k in f.keys():  # noqa: SIM118
                where[k] = s
    want = set(a.tensors.split(",")) if a.tensors else None
    ternary.subscale_full = cuda_order_subscale  # what _served_grid's sink calls (imported at call time)
    rep, tot = {}, {"blocks": 0, "blocks_diff": 0, "sub": 0, "sub_cuda_reenc": 0, "sub_cpu_reenc": 0}
    for lat in lats.values():
        if lat.basis is None:
            continue
        names = [seg.gguf for seg in lat.segments if (want is None or seg.gguf in want)]
        if not names:
            continue
        pays = lat.grid_payloads()
        for name in names:
            info = idx[name]
            cols, rows = int(info["shape"][0]), int(np.prod(info["shape"][1:]))
            emu = np.concatenate([p.numpy() for p in pays[name]]).reshape(rows, -1)
            nbytes = rows * cols // ktq3_codec.QK * ktq3_codec.BLOCK_BYTES
            cpu = np.asarray(raw_all[info["offset"] : info["offset"] + nbytes]).reshape(rows, -1)
            bd = (emu.reshape(-1, ktq3_codec.BLOCK_BYTES) != cpu.reshape(-1, ktq3_codec.BLOCK_BYTES)).any(-1)
            lt = layout["targets"][name]
            key = lt["src"] if lt["src"] in where else lt["src"].replace("model.", "model.language_model.", 1)
            with safe_open(where[key], "pt") as f:
                h = f.get_tensor(key).float().reshape(-1, cols)
            if lt.get("rows") is not None:
                h = h[lt["rows"].long()]
            perm = fold_colperm(layout, name)
            hf_fold = HadamardBasis(cols, block=layout["hadamard_block"]).fold(h if perm is None else h[:, perm.long()])

            def reenc(raw, hf_fold=hf_fold, rows=rows, cols=cols):
                y = torch.from_numpy(ktq3_codec.decode(raw, cols))
                d16 = torch.from_numpy(ktq3_codec.scales(*ktq3_codec.unpack(raw, cols)[2:])).reshape(rows, -1)
                return int(((hf_fold - y).abs().reshape(rows, -1, ktq3_codec.SUB).amax(-1) > 0.01 * d16).sum())

            e = {"blocks": int(bd.size), "blocks_cpu_vs_cuda_order": int(bd.sum()),
                 "subblocks": rows * cols // ktq3_codec.SUB, "cuda_order_reencoded": reenc(emu),
                 "cpu_export_reencoded": reenc(cpu)}
            rep[name] = e
            for k2, k1 in (("blocks", "blocks"), ("blocks_diff", "blocks_cpu_vs_cuda_order"), ("sub", "subblocks"),
                           ("sub_cuda_reenc", "cuda_order_reencoded"), ("sub_cpu_reenc", "cpu_export_reencoded")):
                tot[k2] += e[k1]
            print(f"CUDA_ORDER {name:40s} {e}", flush=True)
    Path(a.out).write_text(json.dumps({"tensors": rep, "total": tot}, indent=1))
    print(f"CUDA_ORDER_DONE {tot}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
