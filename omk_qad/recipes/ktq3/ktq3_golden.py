# SPDX-License-Identifier: Apache-2.0
"""KTQ3_0 v2 (r15s16) golden vectors (bm-934) for the runtime ports (CPU / CUDA / Metal / Vulkan): python -m ... [OUT].

Same deliverable shape as the v1 set (mail #3083; now ``ktq3_r15_golden_retired.py``): ``ktq3_0_golden.npz``
(everything below, numpy) and three raw little-endian files a C test can read without numpy (``.ktq3`` blocks,
``.f32`` decoded values, ``.q8`` activations), into OUT (default ``omk_qad/tests/data``).
``omk_qad/tests/test_ktq3_codec_cpu.py`` rebuilds them and checks the files are unchanged.

Contents (rows = 10, n = 512: 2 blocks of 256 = 224 B per row):

* ``q`` int8 [10, 512] codes, ``D`` float32 [10, 2] fp16 super-scales, ``k`` int8 [10, 32] sub-scales 1..8 (sub-block j
  = weights 16 j .. 16 j + 15 of the row), ``d`` float32 [10, 32] = D k / 8, ``raw`` uint8 [10, 224] the KTQ3_0 bytes,
  ``values`` float32 [10, 512] = decode(raw) = q * d.
  - Row 0: all nine levels at every position ((i + b) mod 9) and every k: k = 1..8, 1..8 in block 0, 8..1, 8..1 in
    block 1.
  - Row 1: block 0 the all-zero super-block (D = 0, q = 0, k = 1: sc = 0); block 1 (D = 0.05) a zero sub-block (j = 3,
    k = 1) inside a non-zero super-block, all +5 (k 8), all -5 (k 8), alternating +-1, the rest random.
  - Row 2: fp16 D extremes: the smallest subnormal 2^-24, and the largest finite 65504 (random codes, random k: values
    up to 5 x 65504 = 327520 -- exact in fp32, ABOVE fp16's range: a dequant to fp16 overflows to +-inf there, the
    f32 values are the reference).
  - Row 3: D = 2^-14 (smallest normal) and 2^-20 (subnormal); random codes and k.
  - Row 4: D = 1.0 with k = 8 (d = 1, the plain r15 levels) and D = 0.5 with k = 1 (d = 1/16); alternating codes.
  - Rows 5..9: ``quantize`` (the trainer's r15s16 encoder, ``ternary.subscale_full``) of: Gaussian with an all-zero
    second half (the encoder's zero super-block -> D = 0, k = 1); Gaussian; Laplace; sparse outliers with a zero
    sub-block (weights 16..31) inside a non-zero super-block; Gaussian importance-weighted (row 9).
* ``x`` float32 [512] an activation, ``xq`` int8 [512] / ``xd`` float32 [16] its q8_1 quantization per 32
  (d = amax / 127 rounded to fp16, q = round-half-away(x / d), as ggml's quantize_row_q8_1), ``xs`` int32 [16] the
  exact integer sums of each 32-block of xq.
* ``sumi`` int32 [10, 32] = sum over each 16-weight sub-block j of q * xq (exact; sub-block j lies in activation block
  j // 2), ``dot_ref`` float32 [10] = sum_j float(D) k_j / 8 * xd[j // 2] * sumi_j accumulated in float64 (the
  mat-vec reference; a backend matches it to fp32 accumulation error, not bit for bit).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from omk_qad.ktq3_codec import NSUB, QK, SUB, decode, pack, quantize, scales, trits_to_q, unpack

ROWS, N = 10, 512
NB = N // QK
NS = N // SUB
CODES = np.array([-5, -3, -2, -1, 0, 1, 2, 3, 5], dtype=np.int8)


def _f16(v):
    return np.float32(np.float16(v))


def q8_1(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize like ggml quantize_row_q8_1: per 32, d = amax / 127 (fp16-stored), q = roundf(x / d)."""
    xb = x.reshape(-1, 32).astype(np.float32)
    amax = np.abs(xb).max(-1)
    d = (amax / np.float32(127)).astype(np.float32)
    idv = np.where(d > 0, np.float32(1) / np.where(d > 0, d, 1), 0).astype(np.float32)
    v = xb * idv[:, None]
    q = (np.sign(v) * np.floor(np.abs(v) + np.float32(0.5))).astype(np.int8)  # roundf: half away from zero
    return q.reshape(-1), d.astype(np.float16).astype(np.float32)


def _hand(rng) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rows 0..4: hand-built (q, D, k)."""
    q = np.zeros((5, N), dtype=np.int8)
    sup = np.zeros((5, NB), dtype=np.float32)
    k = np.ones((5, NS), dtype=np.int8)
    i = np.arange(QK)
    s16 = np.arange(SUB)
    for b in range(NB):  # row 0: every level everywhere, every k
        q[0, b * QK : (b + 1) * QK] = CODES[(i + b) % 9]
        sup[0, b] = _f16(0.01 if b == 0 else 0.0234)
        kk = np.arange(NSUB) % 8 + 1
        k[0, b * NSUB : (b + 1) * NSUB] = kk if b == 0 else kk[::-1]
    # row 1: zero super-block, then a zero sub-block inside a non-zero one
    sup[1, 1] = _f16(0.05)
    blk = CODES[rng.integers(0, 9, QK)]
    kb = rng.integers(1, 9, NSUB).astype(np.int8)
    blk[3 * SUB : 4 * SUB], kb[3] = 0, 1
    blk[5 * SUB : 6 * SUB], kb[5] = 5, 8
    blk[6 * SUB : 7 * SUB], kb[6] = -5, 8
    blk[7 * SUB : 8 * SUB] = np.where(s16 % 2 == 0, 1, -1)
    q[1, QK:], k[1, NSUB:] = blk, kb
    for r, dv in ((2, (2.0**-24, 65504.0)), (3, (2.0**-14, 2.0**-20))):  # fp16 D extremes
        q[r] = CODES[rng.integers(0, 9, N)]
        sup[r] = [_f16(v) for v in dv]
        k[r] = rng.integers(1, 9, NS)
    q[4] = np.where(np.arange(N) % 2 == 0, 3, -2)  # d = 1 (D 1.0, k 8) and d = 1/16 (D 0.5, k 1)
    sup[4] = (_f16(1.0), _f16(0.5))
    k[4, :NSUB], k[4, NSUB:] = 8, 1
    return q, sup, k


def build() -> dict[str, np.ndarray]:
    """The golden set (deterministic)."""
    rng = np.random.default_rng(20261222)
    qh, suph, kh = _hand(rng)
    raw = np.zeros((ROWS, NB * 112), dtype=np.uint8)
    raw[:5] = pack(qh, suph, kh)
    g = rng.standard_normal((2, N)).astype(np.float32) * 0.02
    g[0, QK:] = 0.0  # the encoder's all-zero super-block
    lap = rng.laplace(size=(1, N)).astype(np.float32) * 0.02
    sparse = rng.standard_normal((1, N)).astype(np.float32) * 0.01
    sparse[0, rng.integers(0, N, 6)] *= 40.0
    sparse[0, 16:32] = 0.0  # a zero sub-block inside a non-zero super-block
    raw[5:9] = quantize(np.concatenate([g, lap, sparse], 0))
    imp = (rng.random(N).astype(np.float32) ** 4) + 1e-3
    raw[9:10] = quantize(rng.standard_normal((1, N)).astype(np.float32) * 0.02, imp)
    values = decode(raw, N)
    t1, t2, sup, k = unpack(raw, N)
    q = trits_to_q(t1, t2)
    d = scales(sup, k)
    x = rng.standard_normal(N).astype(np.float32)
    x[100] = 7.5  # an outlier in activation block 3
    xq, xd = q8_1(x)
    xs = xq.astype(np.int32).reshape(-1, 32).sum(-1)
    sumi = (q.astype(np.int32).reshape(ROWS, NS, SUB) * xq.astype(np.int32).reshape(1, NS, SUB)).sum(-1)
    xdj = np.repeat(xd.astype(np.float64), 2)  # [32]: the activation scale of each 16-sub-block
    dot_ref = (d.astype(np.float64) * xdj[None] * sumi).sum(-1).astype(np.float32)
    return {"q": q, "D": sup, "k": k.astype(np.int8), "d": d, "raw": raw, "values": values, "x": x, "xq": xq,
            "xd": xd, "xs": xs.astype(np.int32), "sumi": sumi.astype(np.int32), "dot_ref": dot_ref}


def write(out: Path) -> None:
    """Write the npz and the raw files into ``out``."""
    g = build()
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "ktq3_0_golden.npz", **g)
    g["raw"].tofile(out / "ktq3_0_golden.ktq3")
    g["values"].astype("<f4").tofile(out / "ktq3_0_golden.f32")
    xq = np.concatenate([np.concatenate([np.float16(xd).reshape(1).view(np.uint8), np.zeros(2, np.uint8),
                                         q.view(np.uint8)]) for xd, q in zip(g["xd"], g["xq"].reshape(-1, 32))])
    xq.tofile(out / "ktq3_0_golden.q8")  # per 32: fp16 d, 2 zero bytes, 32 int8 (36 B, block_q8_1's size)


if __name__ == "__main__":
    write(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "tests" / "data")
