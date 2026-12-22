# SPDX-License-Identifier: Apache-2.0
"""RETIRED r15 golden vectors (KTQ3_0 v1, 54 B / 128; the set sent to opencoti in mail #3083): python -m ... [OUT_DIR].

KTQ3_0 is the r15s16 block since 2026-12-22 (``ktq3_golden.py`` writes its set); this generator is kept so the
retired r15 codec (``omk_qad.ktq3_r15_codec``) and the CUDA r15 mat-vec prototype stay checked against the files
opencoti received. Writes ``ktq3_r15_golden.npz`` (everything below, numpy) and three raw little-endian files
(``.ktq3`` blocks, ``.f32`` decoded values, ``.q8`` activations) into OUT_DIR (default:
``omk_qad/tests/data/ktq3_r15_retired``). ``omk_qad/tests/test_ktq3_r15_retired_cpu.py`` checks they are unchanged.

Contents (rows = 8, n = 512, 4 blocks per row):

* ``q`` int8 [8, 512] codes, ``d`` float32 [8, 4] fp16-exact scales, ``raw`` uint8 [8, 216] the KTQ3_0 bytes,
  ``values`` float32 [8, 512] = decode(raw) = q * d.
  Row 0: all nine codes at every position (code (j + 3 r + b) mod 9).  Row 1: zero block, all +5, all -5, alternating
  +-1.  Row 2: a block with d = 0, a subnormal fp16 d, the largest fp16 d (65504), a negative-free random block.
  Rows 3..7: ``quantize`` (grid_quant r15, the trainer's encoder) of Gaussian / Laplace / sparse-outlier rows, row 7
  importance-weighted.
* ``x`` float32 [512] an activation, ``xq`` int8 [512] / ``xd`` float32 [16] its q8_1 quantization per 32
  (d = amax / 127 rounded to fp16, q = round-half-away(x / d), as ggml's quantize_row_q8_1), ``xs`` int32 [16] the
  exact integer sums of each 32-block of xq.
* ``sumi`` int32 [8, 16] = sum over each 32-block of q * xq (exact, the integer every backend must reproduce),
  ``dot_ref`` float32 [8] = sum_b float(d_w) * xd_b * sumi_b accumulated in float64 (the mat-vec reference; a
  backend matches it to fp32 accumulation error, not bit for bit).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from omk_qad.ktq3_r15_codec import G, decode, pack, quantize

ROWS, N = 8, 512
NB = N // G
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


def build() -> dict[str, np.ndarray]:
    """The golden set (deterministic)."""
    rng = np.random.default_rng(20261220)
    q = np.zeros((ROWS, N), dtype=np.int8)
    d = np.zeros((ROWS, NB), dtype=np.float32)
    j = np.arange(G)
    for b in range(NB):
        q[0, b * G : (b + 1) * G] = CODES[(j + 3 * 0 + b) % 9]
        d[0, b] = _f16(0.01 * (b + 1))
    q[1, 0:G], d[1, 0] = 0, _f16(0.5)
    q[1, G : 2 * G], d[1, 1] = 5, _f16(0.0123)
    q[1, 2 * G : 3 * G], d[1, 2] = -5, _f16(0.0123)
    q[1, 3 * G :], d[1, 3] = np.where(j % 2 == 0, 1, -1), _f16(1.0)
    for b, dv in enumerate((0.0, 2.0**-20, 65504.0, 0.03)):
        q[2, b * G : (b + 1) * G] = CODES[rng.integers(0, 9, G)]
        d[2, b] = _f16(dv)
    raw = np.zeros((ROWS, NB * 54), dtype=np.uint8)
    raw[:3] = pack(q[:3], d[:3])
    gauss = rng.standard_normal((2, N)).astype(np.float32) * 0.02
    lap = rng.laplace(size=(1, N)).astype(np.float32) * 0.02
    sparse = rng.standard_normal((1, N)).astype(np.float32) * 0.01
    sparse[0, rng.integers(0, N, 6)] *= 40.0
    xw = np.concatenate([gauss, lap, sparse], 0)
    raw[3:7] = quantize(xw)
    imp = (rng.random(N).astype(np.float32) ** 4) + 1e-3
    raw[7:8] = quantize(rng.standard_normal((1, N)).astype(np.float32) * 0.02, imp)
    values = decode(raw, N)
    from omk_qad.ktq3_r15_codec import trits_to_q, unpack

    t1, t2, dd = unpack(raw, N)
    q = trits_to_q(t1, t2)
    d = dd
    x = rng.standard_normal(N).astype(np.float32)
    x[100] = 7.5  # an outlier in block 3
    xq, xd = q8_1(x)
    xs = xq.astype(np.int32).reshape(-1, 32).sum(-1)
    sumi = (q.astype(np.int32).reshape(ROWS, -1, 32) * xq.astype(np.int32).reshape(1, -1, 32)).sum(-1)
    dw = np.repeat(d.astype(np.float64), 4, axis=1)  # [rows, 16]: the block's d for each 32-sub-block
    dot_ref = (dw * xd.astype(np.float64)[None] * sumi).sum(-1).astype(np.float32)
    return {"q": q, "d": d, "raw": raw, "values": values, "x": x, "xq": xq, "xd": xd, "xs": xs.astype(np.int32),
            "sumi": sumi.astype(np.int32), "dot_ref": dot_ref}


def write(out: Path) -> None:
    """Write the npz and the raw files into ``out``."""
    g = build()
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "ktq3_r15_golden.npz", **g)
    g["raw"].tofile(out / "ktq3_r15_golden.ktq3")
    g["values"].astype("<f4").tofile(out / "ktq3_r15_golden.f32")
    xq = np.concatenate([np.concatenate([np.float16(xd).reshape(1).view(np.uint8), np.zeros(2, np.uint8),
                                         q.view(np.uint8)]) for xd, q in zip(g["xd"], g["xq"].reshape(-1, 32))])
    xq.tofile(out / "ktq3_r15_golden.q8")  # per 32: fp16 d, 2 zero bytes, 32 int8 (36 B, block_q8_1's size)


if __name__ == "__main__":
    write(Path(sys.argv[1]) if len(sys.argv) > 1 else
          Path(__file__).resolve().parents[2] / "tests" / "data" / "ktq3_r15_retired")
