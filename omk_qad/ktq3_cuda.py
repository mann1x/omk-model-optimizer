# SPDX-License-Identifier: Apache-2.0
"""bm-934 KTQ3_0 CUDA prototype (``kernels/ktq3/``): mat-vec, dequant, microbenchmark, fused r15 training rounding.

* :func:`mmv` -- decode-phase mat-vec of KTQ3_0 / PTQ1_0 / Q4_0 rows with int8 dp4a on q8 activations
  (:func:`quantize_q8x`: ggml's quantize_row_q8_1 values + the exact integer sum per 32). All three formats share
  one thread geometry, so the timings compare per byte read. Not opencoti's kernel: a reference for its port.
* :func:`dequant` -- KTQ3_0 -> fp16, equal to ``float16(ktq3_codec.decode(...))``.
* :func:`table_quant_r15` -- ``ternary.grid_quant(table="r15")`` with the per-element rounding step fused into one
  kernel; the float32 sums stay torch's own (their order decides the bits), so the result is bit-identical to the
  torch path (``tests/test_ktq3_cuda.py``). Used by ``grid_quant`` only with ``OMK_QAD_GRID_KERNEL=1`` (default
  off: whether a running arm switches is the owner's call).

``python -m omk_qad.ktq3_cuda bench [--shapes 4096x4096,2560x9728,9728x2560] [--json OUT]`` -- the microbenchmark.
Build: ``CUDA_HOME=/usr/local/cuda-12.6`` on solidpc (``/usr/local/cuda`` = 13.3 breaks the omk kernels).
"""

from __future__ import annotations

import os
from pathlib import Path

import torch

FMT = {"KTQ3_0": 0, "PTQ1_0": 1, "Q4_0": 2, "KTQ3A": 3}
# bytes per 128 weights (Q4_0: 4 blocks of 18 B; KTQ3A: benchmark-only 4-byte-aligned KTQ3_0 re-layout, 56 B)
BYTES = {"KTQ3_0": 54, "PTQ1_0": 28, "Q4_0": 72, "KTQ3A": 56}
GRID_KERNEL = os.environ.get("OMK_QAD_GRID_KERNEL", "0") == "1"
_TINY = torch.finfo(torch.float32).tiny


def _ext():
    """The CUDA extension (built on first use); raises if it cannot be built."""
    if not hasattr(_ext, "mod"):
        from modelopt.torch.utils.cpp_extension import load_cpp_extension

        here = Path(__file__).parent / "kernels" / "ktq3"
        _ext.mod = load_cpp_extension(
            name="omk_cuda_ext_ktq3",
            sources=[here / "ktq3.cpp", here / "ktq3.cu"],
            cuda_version_specifiers=">=11.8",
            fail_msg="omk_qad KTQ3_0 CUDA kernels are unavailable.",
            extra_cuda_cflags=["-O3", "--fmad=false"],
            raise_if_failed=True,
        )
    return _ext.mod


def quantize_q8x(x: torch.Tensor) -> torch.Tensor:
    """float32 activation [K] (CUDA) -> q8 blocks uint8 [K / 32 * 36]: fp16 d, int16 exact sum, 32 x int8."""
    return _ext().quantize_q8x(x.float().contiguous())


def mmv(fmt: str, w: torch.Tensor, y: torch.Tensor, lpr: int | None = None) -> torch.Tensor:
    """float32 [rows] = rows of ``w`` (uint8 [rows, K / 128 * bytes]) . the q8 activation ``y``."""
    nitems = w.shape[1] // BYTES[fmt]
    if lpr is None:
        lpr = 32 if nitems >= 64 else 16 if nitems >= 24 else 8
    return _ext().mmv(w, y, FMT[fmt], lpr)


def dequant(w: torch.Tensor) -> torch.Tensor:
    """KTQ3_0 bytes uint8 [rows, K / 128 * 54] (CUDA) -> float16 [rows, K]."""
    return _ext().dequant_ktq3(w.contiguous())


class TorchSteps:
    """The two fused kernels (``r15_round`` / ``r15_err`` of ktq3.cu) as torch ops, op for op (CPU tests).

    Lets the orchestration of :func:`table_quant_r15` be checked against ``ternary._table_quant`` without a GPU; the
    CUDA test checks the kernels themselves against the torch path.
    """

    @staticmethod
    def _imp(w, imp):
        return torch.ones_like(w) if imp.numel() == 0 else imp.reshape(-1, w.shape[-1]).repeat(
            w.numel() // imp.numel(), 1).reshape(w.shape)

    @classmethod
    def r15_round(cls, w, imp, d, want_q):
        """(q or empty, imp * q * w, imp * q * q) of one rounding step at scales ``d``."""
        a = w / d[..., None]
        m = a.abs()
        lvl = torch.where(m <= 0.5, 0.0, torch.where(m <= 1.5, 1.0, torch.where(m <= 2.5, 2.0,
                                                                                 torch.where(m <= 4.0, 3.0, 5.0))))
        q = lvl * ((a > 0).float() - (a < 0).float())
        iq = cls._imp(w, imp) * q
        return (q if want_q else torch.empty(0)), iq * w, iq * q

    @classmethod
    def r15_err(cls, w, imp, q, d):
        """Per-element error terms imp * (q * d - w)^2."""
        t = q * d[..., None] - w
        return cls._imp(w, imp) * (t * t)


def table_quant_r15(x: torch.Tensor, ready: torch.Tensor | None, iters: int, return_qd: bool, ext=None):
    """``ternary._table_quant(x, "r15", ready, iters, return_qd)`` on CUDA, the rounding step fused, same bits.

    ``ext``: the kernel provider (default the CUDA extension; :class:`TorchSteps` = the same steps in torch).
    """
    from .ternary import GRID_STARTS, GRID_TABLES, G

    ext = ext or _ext()
    rows, n = x.shape
    w = x.detach().float().reshape(rows, n // G, G).contiguous()
    lv = torch.tensor(GRID_TABLES["r15"], dtype=torch.float32, device=w.device)
    if ready is None:
        imp = torch.empty(0, device=w.device)
    else:
        r = ready.to(w.device).float()
        imp = r.reshape(-1, G).contiguous() if r.dim() == 2 else r.expand_as(w).contiguous().reshape(-1, G)
    tiny = _TINY
    amax = w.abs().amax(-1)
    best_q = best_d = best_e = None
    for s0 in GRID_STARTS:
        d = (amax * s0 / lv[-1]).clamp_min(tiny)
        for it in range(iters + 1):
            q, num, den = ext.r15_round(w, imp, d.contiguous(), it == iters)
            d = (num.sum(-1) / den.sum(-1).clamp_min(tiny)).clamp_min(tiny)
        d = d.half().float()
        q[(d == 0)[..., None].expand_as(q)] = 0
        e = ext.r15_err(w, imp, q, d.contiguous()).sum(-1)
        if best_e is None:
            best_q, best_d, best_e = q, d, e
        else:
            k = e < best_e
            best_q = torch.where(k[..., None], q, best_q)
            best_d = torch.where(k, d, best_d)
            best_e = torch.where(k, e, best_e)
    if return_qd:
        return best_q, best_d
    return (best_q * best_d[..., None]).reshape(rows, n)


# ------------------------------------------------------------------------------------------------ microbenchmark


def _rand_rows(fmt: str, rows: int, k: int, dev) -> torch.Tensor:
    """Valid random weight bytes of ``fmt`` (real codes, fp16 scales ~0.01)."""
    import numpy as np

    from . import ktq3_codec
    from .ternary import pack

    g = np.random.default_rng(0)
    d = (g.random((rows, k // 128)) * 0.02 + 0.001).astype(np.float16).astype(np.float32)
    if fmt in ("KTQ3_0", "KTQ3A"):
        q = np.array([-5, -3, -2, -1, 0, 1, 2, 3, 5], np.int8)[g.integers(0, 9, (rows, k))]
        raw = ktq3_codec.pack(q, d)
        if fmt == "KTQ3A":
            raw = to_ktq3a(raw)
    elif fmt == "PTQ1_0":
        t = torch.from_numpy(g.integers(-1, 2, (rows, k)).astype(np.int8))
        raw = pack("PTQ1_0", t, torch.from_numpy(d)).numpy()
    else:  # Q4_0: per 32, fp16 d + 16 bytes of nibbles
        nb = k // 32
        dd = (g.random((rows, nb)) * 0.02).astype("<f2").view(np.uint8).reshape(rows, nb, 2)
        qs = g.integers(0, 256, (rows, nb, 16)).astype(np.uint8)
        raw = np.concatenate([dd, qs], -1).reshape(rows, nb * 18)
    return torch.from_numpy(np.ascontiguousarray(raw)).to(dev)


def to_ktq3a(raw):
    """KTQ3_0 rows [rows, nb * 54] -> the benchmark-only aligned layout: qs1, qs2, qh1, qh2, d, 2 pad bytes (56 B)."""
    import numpy as np

    b = raw.reshape(raw.shape[0], -1, 54)
    pad = np.zeros((*b.shape[:2], 2), np.uint8)
    out = np.concatenate([b[..., 0:24], b[..., 26:50], b[..., 24:26], b[..., 50:52], b[..., 52:54], pad], -1)
    return np.ascontiguousarray(out.reshape(raw.shape[0], -1))


def _time(fn, reps: int) -> float:
    """Median seconds of ``fn`` over ``reps`` CUDA-event timed calls (after 10 warm-up calls)."""
    for _ in range(10):
        fn()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b) / 1e3)
    ts.sort()
    return ts[len(ts) // 2]


def bench(shapes=((4096, 4096), (2560, 9728), (9728, 2560)), reps: int = 200, rounds: int = 5) -> dict:
    """GB/s of the mat-vec per format and shape, the measured read roofline, and the fused-rounding speedup."""
    dev = torch.device("cuda")
    ext = _ext()
    sink = torch.zeros(4, dtype=torch.int32, device=dev)
    big = torch.empty(512 * 2**20, dtype=torch.uint8, device=dev)  # 512 MiB: far past L2 (6 MiB on a 3090)
    t_read = min(_time(lambda: ext.read_bw(big, sink), 30) for _ in range(rounds))
    roof = big.numel() / t_read / 1e9
    big = None
    out = {"device": torch.cuda.get_device_name(dev), "read_roofline_gbs": round(roof, 1), "mmv": []}
    for rows, k in shapes:
        x = torch.randn(k, device=dev)
        y = quantize_q8x(x)
        # many copies of the matrix, cycled, so every call reads from DRAM, not from L2
        res = {}
        for fmt in FMT:
            w1 = _rand_rows(fmt, rows, k, dev)
            ncopy = max(2, int(64 * 2**20 // w1.numel()) + 1)
            ws = [w1] + [w1.clone() for _ in range(ncopy - 1)]
            i = [0]

            def call(ws=ws, i=i, fmt=fmt):
                i[0] = (i[0] + 1) % len(ws)
                mmv(fmt, ws[i[0]], y)

            best = min(_time(call, reps) for _ in range(rounds))  # min over rounds: the least disturbed
            res[fmt] = {"us": round(best * 1e6, 2), "bytes": w1.numel(), "gbs": round(w1.numel() / best / 1e9, 1),
                        "roof_pct": round(100 * w1.numel() / best / 1e9 / roof, 1),
                        "gweights_s": round(rows * k / best / 1e9, 1)}
            del ws
        res["ktq3_vs_ptq1_gbs"] = round(res["KTQ3_0"]["gbs"] / res["PTQ1_0"]["gbs"], 3)
        res["ktq3a_vs_ptq1_gbs"] = round(res["KTQ3A"]["gbs"] / res["PTQ1_0"]["gbs"], 3)
        out["mmv"].append({"rows": rows, "k": k, **res})
    # dequant KTQ3_0 -> fp16 on the largest shape (bytes read + written)
    rows, k = max(shapes, key=lambda s: s[0] * s[1])
    w = _rand_rows("KTQ3_0", rows, k, dev)
    t = min(_time(lambda: dequant(w), reps) for _ in range(rounds))
    moved = w.numel() + rows * k * 2
    out["dequant"] = {"rows": rows, "k": k, "us": round(t * 1e6, 2), "gbs": round(moved / t / 1e9, 1),
                      "roof_pct": round(100 * moved / t / 1e9 / roof, 1)}
    # fused r15 rounding vs torch, one 2560 x 9728 tensor with importance
    from .ternary import G, _table_quant, clamped_importance

    xw = torch.randn(2560, 9728, device=dev) * 0.02
    ready = clamped_importance(torch.rand(9728, device=dev) + 0.1, 2560, 9728, dev)
    tt = min(_time(lambda: _table_quant(xw, "r15", ready, 4, True), 5) for _ in range(3))
    tf = min(_time(lambda: table_quant_r15(xw, ready, 4, True), 5) for _ in range(3))
    out["grid_r15"] = {"shape": [2560, 9728], "group": G, "torch_ms": round(tt * 1e3, 2),
                       "fused_ms": round(tf * 1e3, 2), "speedup": round(tt / tf, 2)}
    return out


def main(argv=None) -> None:
    """``python -m omk_qad.ktq3_cuda bench [--shapes RxK,...] [--json OUT]``."""
    import argparse
    import json

    ap = argparse.ArgumentParser(prog="omk_qad.ktq3_cuda")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bench")
    b.add_argument("--shapes", default="4096x4096,2560x9728,9728x2560")
    b.add_argument("--reps", type=int, default=200)
    b.add_argument("--rounds", type=int, default=5)
    b.add_argument("--json", default="")
    a = ap.parse_args(argv)
    shapes = [tuple(int(v) for v in s.split("x")) for s in a.shapes.split(",")]
    r = bench(shapes, a.reps, a.rounds)
    print(json.dumps(r, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
