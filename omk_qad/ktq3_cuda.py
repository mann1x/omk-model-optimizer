# SPDX-License-Identifier: Apache-2.0
"""bm-934 KTQ3 CUDA prototype (``kernels/ktq3/``): mat-vec, dequant, microbenchmark, fused r15 / r15s16 rounding.

The mat-vec / dequant / benchmark kernels read the RETIRED r15 54 B block (KTQ3_0 v1, ``omk_qad.ktq3_r15_codec``;
labelled ``KTQ3_R15`` here since 2026-12-22): they are measurements of that layout, not KTQ3_0 v2 (r15s16,
``omk_qad.ktq3_codec``, 112 B / 256), which has no mat-vec prototype here (opencoti owns the runtime kernels).

* :func:`mmv` -- decode-phase mat-vec of KTQ3_R15 / PTQ1_0 / Q4_0 rows with int8 dp4a on q8 activations
  (:func:`quantize_q8x`: ggml's quantize_row_q8_1 values + the exact integer sum per 32). All three formats share
  one thread geometry, so the timings compare per byte read. Not opencoti's kernel: a reference for its port.
* :func:`dequant` -- KTQ3_R15 -> fp16, equal to ``float16(ktq3_r15_codec.decode(...))``.
* :func:`table_quant_r15s16` -- ``ternary.grid_quant(table="r15s16")`` in one kernel, BIT-EXACT with the torch path
  (torch's own CUDA sum order; ``tests/test_ktq3_r15s16_cuda.py``). Used with ``OMK_QAD_GRID_KERNEL=1``.
* :func:`table_quant_r15` -- ``ternary.grid_quant(table="r15")`` in ONE kernel (one warp per 128-group, the whole
  3-start alternation search in registers, fixed-order warp sums: deterministic, memory-bound). Not torch's bits
  (the format fixes decode, not encode); valid, deterministic, and at least as good per group as the torch path
  (``tests/test_ktq3_cuda.py``). Used by ``grid_quant`` only with ``OMK_QAD_GRID_KERNEL=1`` (default off).

``python -m omk_qad.ktq3_cuda bench [--shapes 4096x4096,2560x9728,9728x2560] [--json OUT]`` -- the microbenchmark.
``python -m omk_qad.ktq3_cuda r15 --seeds DIR [--json OUT]`` -- torch vs fused r15 over seed latents (time, error).
Build: ``CUDA_HOME=/usr/local/cuda-12.6`` on solidpc (``/usr/local/cuda`` = 13.3 breaks the omk kernels).
"""

from __future__ import annotations

from pathlib import Path

import torch

# KTQ3_R15 = the retired 54 B r15 block (KTQ3_0 v1); KTQ3_R15A = its benchmark-only 4-byte-aligned re-layout (56 B)
FMT = {"KTQ3_R15": 0, "PTQ1_0": 1, "Q4_0": 2, "KTQ3_R15A": 3}
# bytes per 128 weights (Q4_0: 4 blocks of 18 B)
BYTES = {"KTQ3_R15": 54, "PTQ1_0": 28, "Q4_0": 72, "KTQ3_R15A": 56}
_TINY = torch.finfo(torch.float32).tiny


def _build(name: str, src: Path, stem: str = "ktq3"):
    """Build / load the extension ``name`` from ``src`` (``stem``.cpp + ``stem``.cu + ``stem``_launch.h)."""
    from modelopt.torch.utils.cpp_extension import load_cpp_extension

    return load_cpp_extension(
        name=name,
        sources=[src / f"{stem}.cpp", src / f"{stem}.cu"],
        cuda_version_specifiers=">=11.8",
        fail_msg="omk_qad KTQ3 CUDA kernels are unavailable.",
        extra_cuda_cflags=["-O3", "--fmad=false"],
        raise_if_failed=True,
    )


def _ext():
    """The CUDA extension (built on first use); raises if it cannot be built."""
    if not hasattr(_ext, "mod"):
        _ext.mod = _build("omk_cuda_ext_ktq3_fused2", Path(__file__).parent / "kernels" / "ktq3")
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
    """KTQ3_R15 (retired r15 54 B) bytes uint8 [rows, K / 128 * 54] (CUDA) -> float16 [rows, K]."""
    return _ext().dequant_ktq3(w.contiguous())


class TorchFused:
    """The ``r15_fused`` kernel's contract in torch (CPU tests, any device): ``ternary._table_quant_torch``.

    Same signature as the extension's ``r15_fused``; its sums are torch's, so with it :func:`table_quant_r15` equals
    the torch path bit for bit -- that checks the wrapper (dtype handling, the ``ready`` -> tiled importance mapping)
    without a GPU. The CUDA kernel itself: validity / optimality / determinism in ``tests/test_ktq3_cuda.py``.
    """

    @staticmethod
    def r15_fused(w, imp, iters, want_qd, out_dtype, starts=7, lpg=8):
        """(q, d) or (values in ``out_dtype``, empty) of w [rows, n] with imp [M, 128] tiled (empty = unweighted)."""
        if starts != 7:
            raise NotImplementedError("TorchFused: all three GRID_STARTS only")
        from .ternary import G, _table_quant_torch

        rows, n = w.shape
        ready = None
        if imp.numel():
            ready = imp.reshape(-1, G).repeat(rows * (n // G) // (imp.numel() // G), 1).reshape(rows, n // G, G)
        if want_qd:
            return _table_quant_torch(w.float(), "r15", ready, iters, True)
        return _table_quant_torch(w.float(), "r15", ready, iters, False).to(out_dtype), torch.empty(0)


_IN_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


def _tiled_importance(ready: torch.Tensor | None, rows: int, ng: int, dev) -> torch.Tensor:
    """``ready`` (anything that broadcasts to [rows, ng, 128]) -> float32 [M, 128] tiled over the groups (g % M).

    A ``ready`` whose shape (leading 1s dropped) is a suffix of [rows, ng, 128] -- [ng, 128], [1, ng, 128], the serve's
    batched [rows, ng, 128] -- is passed as is (no copy); anything else is expanded to [rows * ng, 128].
    """
    from .ternary import G

    if ready is None:
        return torch.empty(0, device=dev)
    r = ready.to(dev, torch.float32)
    shp = list(r.shape)
    while len(shp) > 1 and shp[0] == 1:
        shp.pop(0)
    full = [rows, ng, G]
    if len(shp) <= 3 and shp == full[3 - len(shp):]:
        r = r.reshape(-1, G)
    else:
        r = r.expand(rows, ng, G).reshape(-1, G)
    r = r.contiguous()
    return r if r.data_ptr() % 16 == 0 else r.clone()


R15_LPG = 8  # lanes per 128-group of the r15 kernel (the sum order, so the bits, depend on it; see ktq3.cu)


def table_quant_r15(x: torch.Tensor, ready: torch.Tensor | None, iters: int, return_qd: bool, ext=None,
                    out_dtype: torch.dtype = torch.float32, starts: int = 7, lpg: int | None = None):
    """``ternary._table_quant(x, "r15", ready, iters, return_qd)`` in ONE CUDA kernel (``r15_fused`` of ktq3.cu).

    The same search (3 starts x ``iters`` + 1 alternations, fp16 d, the lowest weighted error kept) and the same
    contract: ``return_qd`` -> (q float32 [rows, n / 128, 128], d float32 [rows, n / 128] holding fp16 values), else
    the values q * d [rows, n] (float32, or ``out_dtype`` = the latent's dtype for a fake-quant forward). ``x`` may be
    float32 / float16 / bfloat16 (read as is, no float32 copy). Deterministic; the sums run in the kernel's own fixed
    order, so the bits may differ from the torch path's (owner's ruling: the format fixes decode, not encode) -- the
    per-group error is checked against it in ``tests/test_ktq3_cuda.py``.
    ``ext``: the kernel provider (default the CUDA extension; :class:`TorchFused` = the torch path). ``starts``: bit
    mask of the ``GRID_STARTS`` searched (7 = all three, the contract; others are for measurements only). ``lpg``:
    lanes per group (default :data:`R15_LPG`).
    """
    from .ternary import G

    ext = ext or _ext()
    rows, n = x.shape
    if n % G:
        raise ValueError(f"row length {n} is not a multiple of {G}")
    w = x.detach()
    if w.dtype not in _IN_DTYPES:
        w = w.float()
    w = w.contiguous()
    if w.is_cuda and w.data_ptr() % 16:
        w = w.clone()
    imp = _tiled_importance(ready, rows, n // G, w.device)
    a, b = ext.r15_fused(w, imp, int(iters), bool(return_qd), out_dtype, int(starts), int(lpg or R15_LPG))
    return (a, b) if return_qd else a


def _ext_s16():
    """The r15s16 extension (``kernels/ktq3/r15s16.*``, its own build: the r15 extension is untouched)."""
    if not hasattr(_ext_s16, "mod"):
        _ext_s16.mod = _build("omk_cuda_ext_ktq3_r15s16", Path(__file__).parent / "kernels" / "ktq3", "r15s16")
    return _ext_s16.mod


def table_quant_r15s16(x: torch.Tensor, ready: torch.Tensor | None, iters: int, return_qd: bool,
                       full: bool = False):
    """``ternary._table_quant(x, "r15s16", ready, iters, return_qd)`` in ONE CUDA kernel, bit-exact with torch.

    Same bits as ``ternary._subscale_quant`` on CUDA: codes, scales d, fp16 D, 3-bit k (``kernels/ktq3/r15s16.cu``).
    ``x`` [rows, n] (n % 256 == 0) float32 / float16 / bfloat16 on CUDA (read as is). ``ready`` as
    :func:`ternary.grid_quant` ([n / 128, 128] or [rows, n / 128, 128]; None = unweighted). Returns the values q * d
    float32 [rows, n], or with ``return_qd`` (q float32 [rows, n / 16, 16], d float32 [rows, n / 16]), or with
    ``full`` (q, d, D float32 [rows, n / 256], k int64 [rows, n / 16]) = ``_subscale_quant``'s tuple.
    """
    from .ternary import GRID_TABLES, SUBSCALE_STARTS, SUBSCALE_SUPER, SUBSCALE_TABLES

    if GRID_TABLES["r15s16"] != (0, 1, 2, 3, 5) or SUBSCALE_TABLES["r15s16"] != (256, 16, 3):
        raise ValueError("r15s16 kernel: built for levels (0, 1, 2, 3, 5), 256 / 16 / 3 bits")
    rows, n = x.shape
    if n % 256:
        raise ValueError(f"r15s16: row length {n} is not a multiple of 256")
    w = x.detach()
    if w.dtype not in _IN_DTYPES:
        w = w.float()
    w = w.contiguous()
    if w.data_ptr() % 16:
        w = w.clone()
    imp = _tiled_importance(ready, rows, n // 128, w.device)
    q, d, big, k = _ext_s16().r15s16_quant(w, imp, int(iters), bool(return_qd or full),
                                           list(SUBSCALE_STARTS), list(SUBSCALE_SUPER))
    if full:
        return q, d, big, k.long()
    return (q, d) if return_qd else q


# ------------------------------------------------------------------------------------------------ microbenchmark


def _rand_rows(fmt: str, rows: int, k: int, dev) -> torch.Tensor:
    """Valid random weight bytes of ``fmt`` (real codes, fp16 scales ~0.01)."""
    import numpy as np

    from . import ktq3_r15_codec
    from .ternary import pack

    g = np.random.default_rng(0)
    d = (g.random((rows, k // 128)) * 0.02 + 0.001).astype(np.float16).astype(np.float32)
    if fmt in ("KTQ3_R15", "KTQ3_R15A"):
        q = np.array([-5, -3, -2, -1, 0, 1, 2, 3, 5], np.int8)[g.integers(0, 9, (rows, k))]
        raw = ktq3_r15_codec.pack(q, d)
        if fmt == "KTQ3_R15A":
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
    """KTQ3_R15 rows [rows, nb * 54] -> the benchmark-only aligned layout: qs1, qs2, qh1, qh2, d, 2 pad bytes (56 B)."""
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
        res["ktq3_vs_ptq1_gbs"] = round(res["KTQ3_R15"]["gbs"] / res["PTQ1_0"]["gbs"], 3)
        res["ktq3a_vs_ptq1_gbs"] = round(res["KTQ3_R15A"]["gbs"] / res["PTQ1_0"]["gbs"], 3)
        out["mmv"].append({"rows": rows, "k": k, **res})
    # dequant KTQ3_R15 -> fp16 on the largest shape (bytes read + written)
    rows, k = max(shapes, key=lambda s: s[0] * s[1])
    w = _rand_rows("KTQ3_R15", rows, k, dev)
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


# ------------------------------------------------------------------------------------------------ r15 acceptance


R15_LEVELS = (-5.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 5.0)


def r15_valid(q: torch.Tensor, d: torch.Tensor) -> None:
    """Asserts a (q, d) is a servable r15 result: q in +-{0,1,2,3,5}, d an fp16 value, d == 0 -> q == 0, all finite."""
    lv = torch.tensor(R15_LEVELS, device=q.device)
    assert torch.isfinite(q).all() and torch.isfinite(d).all(), "NaN / inf in q or d"
    assert torch.isin(q, lv).all(), "q outside the r15 level set"
    assert torch.equal(d, d.half().float()), "d is not an fp16 value"
    assert (d >= 0).all(), "negative d"
    assert not q[d == 0].any(), "a d == 0 group has nonzero codes"


def r15_group_err(x: torch.Tensor, ready, q: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """float64 per-group weighted error sum(imp (q d - w)^2) [rows, n / 128] of a result (q, d) for ``x`` [rows, n]."""
    from .ternary import G

    rows, n = x.shape
    w = x.double().reshape(rows, n // G, G)
    t = (q.double() * d.double()[..., None] - w).square_()
    if ready is not None:
        t.mul_(ready.to(x.device).double().expand_as(w))
    return t.sum(-1)


class R15Compare:
    """Accumulates fused-vs-torch statistics of the r15 grid over tensors (float64 errors of the returned q, d)."""

    def __init__(self, rel_tol: float = 1e-5):
        """``rel_tol``: a group is "ok" when its fused error <= torch error x (1 + rel_tol) + 1e-30."""
        self.rel_tol = rel_tol
        self.groups = self.differ = self.ok = self.better = 0
        self.max_gap = 0.0
        self.sum_gap = 0.0
        self.e_torch = self.e_fused = 0.0

    def add(self, x: torch.Tensor, ready, qt, dt, qf, df) -> None:
        """Adds one tensor ``x`` [rows, n]: the torch result (qt, dt) and the fused one (qf, df)."""
        et, ef = r15_group_err(x, ready, qt, dt), r15_group_err(x, ready, qf, df)
        gap = (ef - et) / et.clamp_min(1e-300)
        self.groups += et.numel()
        self.differ += int(((qt != qf).any(-1) | (dt != df)).sum())
        self.ok += int((ef <= et * (1 + self.rel_tol) + 1e-30).sum())
        self.better += int((ef < et).sum())
        self.max_gap = max(self.max_gap, float(gap.max()))
        self.sum_gap += float(gap.sum())
        self.e_torch += float(et.sum())
        self.e_fused += float(ef.sum())

    def report(self) -> dict:
        """Group counts and fractions, relative gaps (fused - torch) / torch, total errors both ways."""
        g = max(self.groups, 1)
        return {"groups": self.groups, "differ_frac": self.differ / g, "ok_frac": self.ok / g,
                "better_frac": self.better / g, "max_rel_gap": self.max_gap, "mean_rel_gap": self.sum_gap / g,
                "total_err_torch": self.e_torch, "total_err_fused": self.e_fused,
                "total_ratio": self.e_fused / self.e_torch if self.e_torch else 1.0}


def seed_importance(n: int, rows: int, dev, seed: int = 0) -> torch.Tensor:
    """A fixed heavy-tailed per-column importance for a seed latent of width ``n`` (clamped as the trainer does)."""
    from .ternary import clamped_importance

    g = torch.Generator().manual_seed(seed * 1000003 + n)
    return clamped_importance((torch.rand(n, generator=g) ** 4).to(dev), rows, n, dev)


def r15_sweep(seeds: Path, iters: int = 4, files: int = 0, bench_only: bool = False) -> dict:
    """Torch vs fused r15 on every seed latent (key "latent", reshaped [-1, last]), plain and weighted.

    Times each call (latent resident on the GPU, CUDA-synchronised, wrapper included; torch: one call, fused: the
    least of 3 after a warm-up; the torch path gets the fp16 latent as the trainer hands it and converts it itself)
    and, unless ``bench_only``, validates the fused result and compares errors.
    """
    import time

    from .ternary import _table_quant_torch

    dev = torch.device("cuda")
    paths = sorted(seeds.glob("*.pt"))
    if files:
        paths = paths[:files]
    out = {"files": len(paths), "iters": iters, "weights": 0}
    t = dict.fromkeys(("torch_plain", "torch_weighted", "fused_plain", "fused_weighted", "fused_values_plain",
                       "fused_values_weighted"), 0.0)
    cmp = {"plain": R15Compare(), "weighted": R15Compare()}
    ext = _ext()

    def timed(key, fn, reps=1):
        """Runs ``fn``; adds the least of ``reps`` timed calls (after one untimed warm-up when reps > 1)."""
        r = fn() if reps > 1 else None
        best = float("inf")
        for _ in range(reps):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            r = fn()
            torch.cuda.synchronize()
            best = min(best, time.perf_counter() - t0)
        t[key] += best
        return r

    for f in paths:
        lat = torch.load(f, map_location="cpu", weights_only=False)["latent"]
        x = lat.reshape(-1, lat.shape[-1]).to(dev)
        rows, n = x.shape
        out["weights"] += x.numel()
        for kind in ("plain", "weighted"):
            ready = None if kind == "plain" else seed_importance(n, rows, dev)
            qt, dt = timed(f"torch_{kind}", lambda: _table_quant_torch(x, "r15", ready, iters, True))
            qf, df = timed(f"fused_{kind}", lambda: table_quant_r15(x, ready, iters, True, ext=ext), 3)
            v = timed(f"fused_values_{kind}", lambda: table_quant_r15(x, ready, iters, False, ext=ext,
                                                                      out_dtype=x.dtype), 3)
            if not bench_only:
                r15_valid(qf, df)
                assert torch.equal(v, (qf * df[..., None]).reshape(rows, n).to(x.dtype))
                cmp[kind].add(x.float(), ready, qt, dt, qf, df)
            del qt, dt, qf, df, v
    out["seconds"] = {k: round(v, 3) for k, v in t.items()}
    if not bench_only:
        out["compare"] = {k: c.report() for k, c in cmp.items()}
    return out


def _seed_tensors(seeds: Path, files: int = 0):
    """(name, fp16 CUDA latent [rows, n]) of every seed file (key "latent", reshaped [-1, last])."""
    paths = sorted(seeds.glob("*.pt"))
    for f in paths[:files] if files else paths:
        lat = torch.load(f, map_location="cpu", weights_only=False)["latent"]
        yield f.stem, lat.reshape(-1, lat.shape[-1]).to("cuda")


def r15_identity(seeds: Path, ref_src: Path, iters: int = 4, files: int = 0) -> dict:
    """Bit-identity of the current kernel (lpg 8, all starts) with a reference build of ktq3 sources ``ref_src``.

    The reference's binding is the 0abb90122 one: ``r15_fused(w, imp, iters, want_qd, out_dtype)``. Compares (q, d)
    and the fp16 values, plain and weighted, on every seed tensor.
    """
    ref = _build("omk_ktq3_r15_ref", ref_src)
    cur = _ext()
    out = {"tensors": 0, "weights": 0, "mismatching_tensors": []}
    for name, x in _seed_tensors(seeds, files):
        out["tensors"] += 1
        out["weights"] += x.numel()
        rows, n = x.shape
        for kind in ("plain", "weighted"):
            ready = None if kind == "plain" else seed_importance(n, rows, x.device)
            imp = _tiled_importance(ready, rows, n // 128, x.device)
            q0, d0 = ref.r15_fused(x, imp, iters, True, torch.float32)
            q1, d1 = cur.r15_fused(x, imp, iters, True, torch.float32, 7, 8)
            v0 = ref.r15_fused(x, imp, iters, False, torch.float16)[0]
            v1 = cur.r15_fused(x, imp, iters, False, torch.float16, 7, 8)[0]
            same = (torch.equal(q0.view(torch.int32), q1.view(torch.int32))
                    and torch.equal(d0.view(torch.int32), d1.view(torch.int32))
                    and torch.equal(v0.view(torch.int16), v1.view(torch.int16)))
            if not same:
                out["mismatching_tensors"].append(f"{name}:{kind}")
    out["bit_identical"] = not out["mismatching_tensors"]
    return out


STARTS = {1: "1.0", 2: "0.9", 4: "0.8"}


def r15_starts(seeds: Path, iters: int = 4, files: int = 0) -> dict:
    """Which GRID_STARTS win, and the acceptance (vs torch) of every proper subset of them, plain and weighted.

    Winner of a group = the first start whose single-start result equals the 3-start result (the kernel keeps the
    first start of lowest error). Subsets are run with the kernel's ``starts`` mask.
    """
    from .ternary import _table_quant_torch

    masks = (7, 3, 5, 6, 1, 2, 4)
    out = {}
    for kind in ("plain", "weighted"):
        wins = dict.fromkeys(STARTS.values(), 0)
        cmp = {m: R15Compare() for m in masks}
        for _, x in _seed_tensors(seeds, files):
            rows, n = x.shape
            ready = None if kind == "plain" else seed_importance(n, rows, x.device)
            qt, dt = _table_quant_torch(x, "r15", ready, iters, True)
            res = {m: table_quant_r15(x, ready, iters, True, starts=m) for m in masks}
            q7, d7 = res[7]
            left = torch.ones_like(d7, dtype=torch.bool)
            for bit, label in STARTS.items():
                qs, ds = res[bit]
                hit = left & (qs == q7).all(-1) & (ds == d7)
                wins[label] += int(hit.sum())
                left &= ~hit
            assert not left.any(), "a group's result is no single start's"
            xf = x.float()
            for m in masks:
                cmp[m].add(xf, ready, qt, dt, *res[m])
            del res, qt, dt
        out[kind] = {"winner_groups": wins,
                     "subsets": {"+".join(v for b, v in STARTS.items() if m & b): cmp[m].report() for m in masks}}
    return out


def r15_bench(seeds: Path, iters: int = 4, lpgs=(8,), files: int = 0, reps: int = 5,
              ref_src: Path | None = None) -> dict:
    """Kernel seconds for one pass over the seed tensors per lanes-per-group, with the memory floor.

    Per tensor and mode: the least of ``reps`` CUDA-event timed calls after a warm-up; summed over the tensors.
    Memory floor = (latent bytes + output bytes [+ the importance tile]) / the measured streaming-read bandwidth.
    ``ref_src``: also time a reference build of the ktq3 sources (0abb90122 binding), as config "ref".
    """
    dev = torch.device("cuda")
    ext = _ext()
    ref = _build("omk_ktq3_r15_ref", ref_src) if ref_src else None
    cfgs = [*lpgs, "ref"] if ref else list(lpgs)
    sink = torch.zeros(4, dtype=torch.int32, device=dev)
    big = torch.empty(512 * 2**20, dtype=torch.uint8, device=dev)
    roof = big.numel() / min(_time(lambda: ext.read_bw(big, sink), 30) for _ in range(3))
    big = None
    modes = [(k, qd) for k in ("plain", "weighted") for qd in (True, False)]
    secs = {f"lpg{lpg}:{k}:{'qd' if qd else 'values'}": 0.0 for lpg in cfgs for k, qd in modes}
    floor = {f"{k}:{'qd' if qd else 'values'}": 0.0 for k, qd in modes}
    weights = 0
    for _, x in _seed_tensors(seeds, files):
        rows, n = x.shape
        weights += x.numel()
        for kind, qd in modes:
            ready = None if kind == "plain" else seed_importance(n, rows, dev)
            imp = _tiled_importance(ready, rows, n // 128, dev)
            nbytes = x.numel() * x.element_size() + imp.numel() * 4
            nbytes += x.numel() * 4 + rows * (n // 128) * 4 if qd else x.numel() * x.element_size()
            floor[f"{kind}:{'qd' if qd else 'values'}"] += nbytes / roof
            for lpg in cfgs:
                def call(lpg=lpg, imp=imp, qd=qd):
                    if lpg == "ref":
                        return ref.r15_fused(x, imp, iters, qd, x.dtype)
                    return ext.r15_fused(x, imp, iters, qd, x.dtype, 7, lpg)

                call()
                t = []
                for _ in range(reps):
                    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    e0.record()
                    call()
                    e1.record()
                    e1.synchronize()
                    t.append(e0.elapsed_time(e1) / 1e3)
                secs[f"lpg{lpg}:{kind}:{'qd' if qd else 'values'}"] += min(t)
    out = {"device": torch.cuda.get_device_name(dev), "read_roofline_gbs": round(roof / 1e9, 1), "weights": weights,
           "iters": iters, "floor_s": {k: round(v, 4) for k, v in floor.items()}, "configs": {}}
    for key, v in secs.items():
        lpg, kind, mode = key.split(":")
        fl = floor[f"{kind}:{mode}"]
        out["configs"][key] = {"s": round(v, 4), "gw_s": round(weights / v / 1e9, 1),
                               "pct_of_floor_speed": round(100 * fl / v, 1)}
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
    r = sub.add_parser("r15", help="torch vs fused r15 over a dir of seed latents: timings + validity + error gaps")
    r.add_argument("--seeds", required=True)
    r.add_argument("--iters", type=int, default=4)
    r.add_argument("--files", type=int, default=0, help="first N files only (0 = all)")
    r.add_argument("--bench-only", action="store_true")
    r.add_argument("--json", default="")
    ri = sub.add_parser("r15-identity", help="bit-identity of the kernel with a reference build (e.g. 0abb90122)")
    ri.add_argument("--seeds", required=True)
    ri.add_argument("--ref-src", required=True, help="dir with the reference ktq3.cpp / ktq3.cu / ktq3_launch.h")
    rs = sub.add_parser("r15-starts", help="GRID_STARTS winner histogram + acceptance of every subset of starts")
    rs.add_argument("--seeds", required=True)
    rb = sub.add_parser("r15-bench", help="kernel s per pass over the seeds per lanes-per-group, vs memory floor")
    rb.add_argument("--seeds", required=True)
    rb.add_argument("--lpg", default="4,8,16")
    rb.add_argument("--reps", type=int, default=5)
    rb.add_argument("--ref-src", default="", help="also time a reference build of the ktq3 sources (config lpgref)")
    for x in (ri, rs, rb):
        x.add_argument("--iters", type=int, default=4)
        x.add_argument("--files", type=int, default=0)
        x.add_argument("--json", default="")
    a = ap.parse_args(argv)
    if a.cmd in ("r15-identity", "r15-starts", "r15-bench"):
        if a.cmd == "r15-identity":
            res = r15_identity(Path(a.seeds), Path(a.ref_src), a.iters, a.files)
        elif a.cmd == "r15-starts":
            res = r15_starts(Path(a.seeds), a.iters, a.files)
        else:
            res = r15_bench(Path(a.seeds), a.iters, tuple(int(v) for v in a.lpg.split(",")), a.files, a.reps,
                            Path(a.ref_src) if a.ref_src else None)
        print(json.dumps(res, indent=1))
        if a.json:
            Path(a.json).write_text(json.dumps(res, indent=1))
        return
    if a.cmd == "r15":
        res = r15_sweep(Path(a.seeds), a.iters, a.files, a.bench_only)
        print(json.dumps(res, indent=1))
        if a.json:
            Path(a.json).write_text(json.dumps(res, indent=1))
        return
    shapes = [tuple(int(v) for v in s.split("x")) for s in a.shapes.split(",")]
    r = bench(shapes, a.reps, a.rounds)
    print(json.dumps(r, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
