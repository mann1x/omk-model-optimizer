# SPDX-License-Identifier: Apache-2.0
"""RETIRED (2026-12-22): the r15 54 B "KTQ3_0 v1" layout -- two PTQ1_0 trit planes, one fp16 d per 128 weights.

**Not a GGUF format any more.** Owner ruling 2026-12-22 07:03 CET ("replace the old one"): KTQ3_0 is now the r15s16
block (``omk_qad.ktq3_codec``, 112 B per 256 weights, ``docs/formats/ktq3_0.md``). This module has NO ggml type id and
no exporter calls it: nothing writes these bytes into a GGUF. It is kept for the CUDA mat-vec prototype and benchmark
(``omk_qad.ktq3_cuda``, ``tests/test_ktq3_cuda.py``), the r15 golden set sent to opencoti in mail #3083
(``tests/data/ktq3_r15_retired/``) and any in-memory r15 table tool. Old spec: ``docs/formats/ktq3_0_r15_retired.md``.

Retired spec: ``docs/formats/ktq3_0_r15_retired.md``. One block of 128 weights, 54 bytes (3.375 bpw)::

    struct block_ktq3_0 {
        uint8_t   qs1[24];  // plane 1 (weight 3): elements 0..119, 5 trits / byte, base 3 (PTQ1_0's qs)
        uint8_t   qh1[2];   // plane 1: elements 120..127, 4 trits / byte (PTQ1_0's qh)
        uint8_t   qs2[24];  // plane 2 (weight 2): same packing
        uint8_t   qh2[2];
        ggml_half d;        // shared scale
    };                      // 54 B, no padding (every member is byte / half aligned)

    w[j] = d * (3 * t1[j] + 2 * t2[j]),  t1, t2 in {-1, 0, +1}
         = d * q[j],                     q in {0, +-1, +-2, +-3, +-5}  (the "r15" table, a bijection with (t1, t2))

Each plane's 26 bytes are byte-identical to the first 26 bytes of a ``block_ptq1_0`` holding that plane's trits
(``omk_qad.ternary.pack("PTQ1_0")``), so every PTQ1_0 trit decoder (CPU, CUDA ``ptq1_0_trit_step``, Metal) reads a
plane unchanged. Plane packing (PTQ1_0, opencoti patch 0590 / upstream PR #29672): with u = t + 1 in {0, 1, 2},

* ``qs[m]``, m = 0..15:  elements m + 16 n, n = 0..4, first (n = 0) most significant: v = sum u * 3^(4 - n)
* ``qs[16 + m]``, m = 0..7: elements 80 + m + 8 n, same digit order
* ``qh[h]``, h = 0..1:   elements 120 + h + 2 m, m = 0..3, v = 3 * sum u * 3^(3 - m)
* the byte stores ceil(v * 256 / 243); digit n of byte b is ((b * 3^n) & 0xFF) * 3 >> 8.

The ENCODER of record is the trainer's: :func:`omk_qad.ternary.grid_quant` with ``table="r15"`` (importance-weighted
least-squares scale from three starts, nearest level, ties to the smaller magnitude) -- :func:`quantize` calls it, so
the bytes hold exactly the values a ``--grid-table r15`` student is served with. :func:`encode_given_d` is the
deterministic half of it (nearest level for a known fp16 d), for runtimes that bring their own scale search.
"""

from __future__ import annotations

import numpy as np

G = 128
BLOCK_BYTES = 54
PLANE_BYTES = 26  # qs[24] + qh[2]
TABLE = (0, 1, 2, 3, 5)  # r15 magnitudes = ternary.GRID_TABLES["r15"]
# No ggml type id on purpose: type 151 is KTQ3_0 v2 (omk_qad.ktq3_codec). A 54 B r15 block is never written to a GGUF.

_P5 = np.array([81, 27, 9, 3, 1], dtype=np.int32)
_P4 = np.array([27, 9, 3, 1], dtype=np.int32)

# q -> (t1, t2) and back: 3 t1 + 2 t2 takes each of the 9 values exactly once
_PAIRS = {3 * a + 2 * b: (a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)}
_Q2T1 = np.zeros(11, dtype=np.int8)
_Q2T2 = np.zeros(11, dtype=np.int8)
_VALID = np.zeros(11, dtype=bool)
for _q, (_a, _b) in _PAIRS.items():
    _Q2T1[_q + 5], _Q2T2[_q + 5], _VALID[_q + 5] = _a, _b, True


def q_to_trits(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Codes q in {0, +-1, +-2, +-3, +-5} -> (t1, t2) int8 with q = 3 t1 + 2 t2; any other value raises."""
    qi = np.asarray(q).astype(np.int64)
    if qi.size and (qi.min() < -5 or qi.max() > 5 or not _VALID[qi + 5].all()):
        raise ValueError("KTQ3_0 codes must lie in {0, +-1, +-2, +-3, +-5}")
    return _Q2T1[qi + 5], _Q2T2[qi + 5]


def trits_to_q(t1: np.ndarray, t2: np.ndarray) -> np.ndarray:
    """(t1, t2) -> q = 3 t1 + 2 t2, int8."""
    return (3 * np.asarray(t1, dtype=np.int8) + 2 * np.asarray(t2, dtype=np.int8)).astype(np.int8)


def _byte(v: np.ndarray) -> np.ndarray:
    return ((v * 256 + 242) // 243).astype(np.uint8)  # ceil(v * 256 / 243)


def pack_plane(t: np.ndarray) -> np.ndarray:
    """Trits [..., 128] in {-1, 0, 1} -> the 26 PTQ1_0 plane bytes [..., 26] (qs[24] then qh[2])."""
    u = np.asarray(t, dtype=np.int32) + 1
    if u.shape[-1] != G or u.min(initial=0) < 0 or u.max(initial=0) > 2:
        raise ValueError("pack_plane needs trits in {-1, 0, 1}, 128 per block")
    lead = u.shape[:-1]
    a = (u[..., :80].reshape(*lead, 5, 16) * _P5[:, None]).sum(-2)  # byte m: elements m + 16 n
    b = (u[..., 80:120].reshape(*lead, 5, 8) * _P5[:, None]).sum(-2)  # byte 16 + m: elements 80 + m + 8 n
    h = (u[..., 120:].reshape(*lead, 4, 2) * _P4[:, None]).sum(-2) * 3  # byte h: elements 120 + h + 2 m
    return _byte(np.concatenate([a, b, h], -1))


def _digits(b: np.ndarray, n: int) -> np.ndarray:
    """The first n base-3 digits of every byte (most significant first), int32 [..., bytes, n]."""
    p = np.array([1, 3, 9, 27, 81][:n], dtype=np.int32)
    return (((b.astype(np.int32)[..., None] * p) & 0xFF) * 3) >> 8


def unpack_plane(raw: np.ndarray) -> np.ndarray:
    """Inverse of :func:`pack_plane`: bytes [..., 26] -> trits int8 [..., 128]."""
    raw = np.asarray(raw, dtype=np.uint8)
    lead = raw.shape[:-1]
    a = np.swapaxes(_digits(raw[..., :16], 5), -1, -2).reshape(*lead, 80)
    b = np.swapaxes(_digits(raw[..., 16:24], 5), -1, -2).reshape(*lead, 40)
    h = np.swapaxes(_digits(raw[..., 24:26], 4), -1, -2).reshape(*lead, 8)
    return (np.concatenate([a, b, h], -1) - 1).astype(np.int8)


def pack(q: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Codes q [rows, n] (r15 table) + scales d [rows, n // 128] (fp16 values) -> uint8 [rows, n // 128 * 54].

    ``d`` is stored as float16 (round to nearest); pass fp16-exact values for a lossless round trip.
    """
    q = np.asarray(q)
    rows, n = q.shape
    if n % G:
        raise ValueError(f"row length {n} is not a multiple of {G}")
    nb = n // G
    t1, t2 = q_to_trits(q.reshape(rows, nb, G))
    dd = np.ascontiguousarray(np.asarray(d, dtype=np.float32).reshape(rows, nb).astype("<f2")).view(np.uint8)
    blk = np.concatenate([pack_plane(t1), pack_plane(t2), dd.reshape(rows, nb, 2)], -1)
    return np.ascontiguousarray(blk.reshape(rows, nb * BLOCK_BYTES))


def unpack(raw: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """GGUF row bytes [rows, n // 128 * 54] -> (t1 int8 [rows, n], t2 int8 [rows, n], d float32 [rows, n // 128])."""
    nb = n // G
    blk = np.asarray(raw, dtype=np.uint8).reshape(-1, nb, BLOCK_BYTES)
    rows = blk.shape[0]
    t1 = unpack_plane(blk[..., :PLANE_BYTES]).reshape(rows, n)
    t2 = unpack_plane(blk[..., PLANE_BYTES : 2 * PLANE_BYTES]).reshape(rows, n)
    d = np.ascontiguousarray(blk[..., 2 * PLANE_BYTES :]).view("<f2").reshape(rows, nb).astype(np.float32)
    return t1, t2, d


def decode(raw: np.ndarray, n: int) -> np.ndarray:
    """Served float32 values [rows, n] = d * (3 t1 + 2 t2) (one exact fp32 product per weight)."""
    t1, t2, d = unpack(raw, n)
    rows = t1.shape[0]
    q = trits_to_q(t1, t2).astype(np.float32).reshape(rows, n // G, G)
    return (q * d[..., None]).reshape(rows, n)


def encode_given_d(x: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Nearest r15 code of every x / d (fp32 division), ties to the smaller magnitude; d == 0 -> code 0.

    This is ``ternary._table_round`` (bucketize on the midpoints {0.5, 1.5, 2.5, 4}, right=False) in numpy.
    """
    x = np.asarray(x, dtype=np.float32)
    rows, n = x.shape
    dd = np.asarray(d, dtype=np.float32).reshape(rows, n // G, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = x.reshape(rows, n // G, G) / dd
    lv = np.array(TABLE, dtype=np.float32)
    mids = (lv[1:] + lv[:-1]) / 2
    q = lv[np.searchsorted(mids, np.abs(a), side="left")] * np.sign(a)
    q = np.where(dd == 0, 0.0, q)
    return np.nan_to_num(q).astype(np.int8).reshape(rows, n)


def quantize(x, importance=None) -> np.ndarray:
    """Float [rows, n] (folded basis) -> KTQ3_0 bytes, with the trainer's encoder (grid_quant, table r15).

    ``importance``: E[x^2] per column (imatrix) or None, weighted as ``ternary.clamped_importance``.
    """
    import torch

    from .ternary import clamped_importance, grid_quant

    xt = torch.as_tensor(np.asarray(x, dtype=np.float32))
    rows, n = xt.shape
    ready = None if importance is None else clamped_importance(torch.as_tensor(importance), rows, n, xt.device)
    q, d = grid_quant(xt, 0, ready, return_qd=True, table="r15")
    return pack(q.reshape(rows, n).to(torch.int8).numpy(), d.numpy())


def to_ptq1_0_block(raw: np.ndarray, plane: int) -> np.ndarray:
    """A PTQ1_0 block [..., 28] holding plane 1 or 2 of KTQ3_0 blocks [..., 54] with the shared d (for tests/tools)."""
    blk = np.asarray(raw, dtype=np.uint8).reshape(*np.shape(raw)[:-1], -1, BLOCK_BYTES)
    off = 0 if plane == 1 else PLANE_BYTES
    out = np.concatenate([blk[..., off : off + PLANE_BYTES], blk[..., 2 * PLANE_BYTES :]], -1)
    return out.reshape(*np.shape(raw)[:-1], -1)
