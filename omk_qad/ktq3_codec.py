# SPDX-License-Identifier: Apache-2.0
"""KTQ3_0 v2 reference codec (bm-934): the r15s16 grid, numpy, bit-exact. 112 B per 256 weights = 3.5 bpw.

Spec: ``docs/formats/ktq3_0.md``. Owner ruling 2026-12-22 07:03 CET ("replace the old one"): KTQ3_0 IS this block;
the r15 54 B layout of v1 is retired (``omk_qad.ktq3_r15_codec``, no type id, nothing writes it to a GGUF).
Layout agreed with opencoti (mail #3197 / #3198)::

    #define QK_KTQ3_0 256
    typedef struct {
        uint8_t   qs1[48];  // plane 1 (weight 3): weights 0..127's PTQ1_0 qs[24], then weights 128..255's qs[24]
        uint8_t   qh1[4];   // plane 1: weights 0..127's PTQ1_0 qh[2], then weights 128..255's qh[2]
        uint8_t   qs2[48];  // plane 2 (weight 2): same packing
        uint8_t   qh2[4];
        uint8_t   sc[6];    // 16 x 3-bit c_j = k_j - 1, little-endian bit stream (c_0 = bits 0..2 of sc[0]);
                            // sub-block j = weights 16 j .. 16 j + 15
        ggml_half D;        // super-scale, offset 110
    } block_ktq3_0;         // 112 B, no padding

    w[i] = D * k_j / 8 * (3 * t1[i] + 2 * t2[i]),  j = i / 16,  k_j in 1..8,  t1, t2 in {-1, 0, +1}
         = d_j * q[i],   q in {0, +-1, +-2, +-3, +-5}  (r15's levels; d_j = D k_j / 8 is exact in fp32)

Each 128-weight half of a plane (``qs[24 h : 24 h + 24]`` + ``qh[2 h : 2 h + 2]``) is byte-identical to the first 26
bytes of a ``block_ptq1_0`` holding those trits (:func:`pack_plane128`, the v1 / PTQ1_0 packing). An all-zero
super-block is stored D = 0, q = 0, c = 0. Weights are in the Hadamard-folded basis (as PTQ1_0).

The ENCODER of record is the trainer's: :func:`omk_qad.ternary.subscale_full` / ``grid_quant(table="r15s16")``
(``ternary._subscale_quant``, or the bit-exact CUDA kernel ``ktq3_cuda.table_quant_r15s16``) -- :func:`quantize`
calls it and :func:`from_trainer` stores its (q, D, k), so a KTQ3_0 GGUF holds exactly the values a
``--grid-table r15s16`` student was served with. :func:`encode_given` is its deterministic last step (the nearest
level at a known D and k), for runtimes that bring their own scale search.
"""

from __future__ import annotations

import numpy as np

QK = 256  # weights per block (one fp16 D)
SUB = 16  # weights per 3-bit sub-scale
NSUB = QK // SUB  # 16
KBITS = 3
KMAX = 1 << KBITS  # k in 1..8, d_j = D * k_j / 8
G = 128  # one PTQ1_0 half-plane
HALF_BYTES = 26  # qs[24] + qh[2] of one 128-weight half
PLANE_BYTES = 52  # qs[48] + qh[4]
SC_BYTES = 6  # 16 x 3 bits
BLOCK_BYTES = 112
OFF_QS1, OFF_QH1, OFF_QS2, OFF_QH2, OFF_SC, OFF_D = 0, 48, 52, 100, 104, 110
TABLE = (0, 1, 2, 3, 5)  # r15 magnitudes = ternary.GRID_TABLES["r15s16"]
FORMAT_VERSION = 2
# KTQ3_0's ggml type id: PROVISIONAL (opencoti op-476 / roadmap row 57.150, 2026-12-20: "use 151 provisionally";
# opencoti's enum ends at Q2_0S = 150, GGML_TYPE_COUNT = 151). TBD = confirmed only at the opencoti integration.
# v2 keeps 151 (2026-12-22): the v1 54 B block never shipped outside the opencoti gate and is retired.
TYPE_ID_TBD = 151
FILE_TYPE_TBD = 151  # general.file_type (LlamaFileType.MOSTLY_KTQ3_0): provisional, same rule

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


def pack_plane128(t: np.ndarray) -> np.ndarray:
    """Trits [..., 128] in {-1, 0, 1} -> the 26 PTQ1_0 bytes [..., 26] (qs[24] then qh[2]); v1's ``pack_plane``.

    With u = t + 1: ``qs[m]`` m = 0..15 holds elements m + 16 n, n = 0..4; ``qs[16 + m]`` m = 0..7 holds 80 + m + 8 n;
    ``qh[h]`` h = 0..1 holds 120 + h + 2 m, m = 0..3 (times 3); first digit most significant; byte = ceil(v 256 / 243).
    """
    u = np.asarray(t, dtype=np.int32) + 1
    if u.shape[-1] != G or u.min(initial=0) < 0 or u.max(initial=0) > 2:
        raise ValueError("pack_plane128 needs trits in {-1, 0, 1}, 128 per half")
    lead = u.shape[:-1]
    a = (u[..., :80].reshape(*lead, 5, 16) * _P5[:, None]).sum(-2)  # byte m: elements m + 16 n
    b = (u[..., 80:120].reshape(*lead, 5, 8) * _P5[:, None]).sum(-2)  # byte 16 + m: elements 80 + m + 8 n
    h = (u[..., 120:].reshape(*lead, 4, 2) * _P4[:, None]).sum(-2) * 3  # byte h: elements 120 + h + 2 m
    return _byte(np.concatenate([a, b, h], -1))


def _digits(b: np.ndarray, n: int) -> np.ndarray:
    """The first n base-3 digits of every byte (most significant first), int32 [..., bytes, n]."""
    p = np.array([1, 3, 9, 27, 81][:n], dtype=np.int32)
    return (((b.astype(np.int32)[..., None] * p) & 0xFF) * 3) >> 8


def unpack_plane128(raw: np.ndarray) -> np.ndarray:
    """Inverse of :func:`pack_plane128`: bytes [..., 26] -> trits int8 [..., 128]."""
    raw = np.asarray(raw, dtype=np.uint8)
    lead = raw.shape[:-1]
    a = np.swapaxes(_digits(raw[..., :16], 5), -1, -2).reshape(*lead, 80)
    b = np.swapaxes(_digits(raw[..., 16:24], 5), -1, -2).reshape(*lead, 40)
    h = np.swapaxes(_digits(raw[..., 24:26], 4), -1, -2).reshape(*lead, 8)
    return (np.concatenate([a, b, h], -1) - 1).astype(np.int8)


def pack_plane(t: np.ndarray) -> np.ndarray:
    """Trits [..., 256] -> one plane's 52 bytes [..., 52]: qs[48] = (qs of 0..127, qs of 128..255), then qh[4]."""
    t = np.asarray(t)
    if t.shape[-1] != QK:
        raise ValueError(f"pack_plane needs {QK} trits per block")
    lo, hi = pack_plane128(t[..., :G]), pack_plane128(t[..., G:])
    return np.concatenate([lo[..., :24], hi[..., :24], lo[..., 24:], hi[..., 24:]], -1)


def unpack_plane(raw: np.ndarray) -> np.ndarray:
    """Inverse of :func:`pack_plane`: bytes [..., 52] -> trits int8 [..., 256]."""
    raw = np.asarray(raw, dtype=np.uint8)
    lo = np.concatenate([raw[..., 0:24], raw[..., 48:50]], -1)
    hi = np.concatenate([raw[..., 24:48], raw[..., 50:52]], -1)
    return np.concatenate([unpack_plane128(lo), unpack_plane128(hi)], -1)


def half_ptq1_bytes(raw_plane: np.ndarray, half: int) -> np.ndarray:
    """The 26 PTQ1_0 plane bytes (qs[24] + qh[2]) of half 0 (weights 0..127) or 1 (128..255) of a 52 B plane."""
    raw_plane = np.asarray(raw_plane, dtype=np.uint8)
    return np.concatenate([raw_plane[..., 24 * half : 24 * half + 24], raw_plane[..., 48 + 2 * half : 50 + 2 * half]],
                          -1)


def pack_scales(c: np.ndarray) -> np.ndarray:
    """Pack c [..., 16] in 0..7 into sc [..., 6]: the 48-bit little-endian stream, c_j at bits 3 j .. 3 j + 2."""
    c = np.asarray(c).astype(np.int64)
    if c.shape[-1] != NSUB or c.min(initial=0) < 0 or c.max(initial=0) > KMAX - 1:
        raise ValueError(f"pack_scales needs {NSUB} values in 0..{KMAX - 1}")
    word = (c.astype(np.uint64) << (np.arange(NSUB, dtype=np.uint64) * KBITS)).sum(-1, dtype=np.uint64)
    return ((word[..., None] >> (np.arange(SC_BYTES, dtype=np.uint64) * 8)) & 0xFF).astype(np.uint8)


def unpack_scales(sc: np.ndarray) -> np.ndarray:
    """Inverse of :func:`pack_scales`: sc [..., 6] -> c int8 [..., 16] (k = c + 1)."""
    sc = np.asarray(sc, dtype=np.uint8).astype(np.uint64)
    word = (sc << (np.arange(SC_BYTES, dtype=np.uint64) * 8)).sum(-1, dtype=np.uint64)
    return ((word[..., None] >> (np.arange(NSUB, dtype=np.uint64) * KBITS)) & (KMAX - 1)).astype(np.int8)


def _fp16_exact(sup: np.ndarray) -> np.ndarray:
    sup = np.asarray(sup, dtype=np.float32)
    h = sup.astype(np.float16)
    if not np.array_equal(h.astype(np.float32), sup, equal_nan=False) or not np.isfinite(h).all():
        raise ValueError("KTQ3_0: D must be finite fp16 values (pass from_trainer's / fp16-rounded D)")
    return h


def pack(q: np.ndarray, sup: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Codes q [rows, n] (r15 levels) + D [rows, n / 256] (fp16 values) + k [rows, n / 16] (1..8) -> uint8 bytes.

    Strict: D must be exactly fp16-representable; a block with D == 0 must have q == 0 and k == 1 (the all-zero
    super-block). Returns [rows, n / 256 * 112].
    """
    q = np.asarray(q)
    rows, n = q.shape
    if n % QK:
        raise ValueError(f"row length {n} is not a multiple of {QK}")
    nb = n // QK
    sup16 = _fp16_exact(np.asarray(sup).reshape(rows, nb))
    kk = np.asarray(k).astype(np.int64).reshape(rows, nb, NSUB)
    if kk.min(initial=1) < 1 or kk.max(initial=1) > KMAX:
        raise ValueError(f"KTQ3_0: k must lie in 1..{KMAX}")
    qb = q.reshape(rows, nb, QK)
    zero = sup16.astype(np.float32) == 0
    if (qb[zero] != 0).any() or (kk[zero] != 1).any():
        raise ValueError("KTQ3_0: a block with D == 0 must store q == 0 and k == 1 (c == 0)")
    t1, t2 = q_to_trits(qb)
    db = np.ascontiguousarray(sup16.astype("<f2")).view(np.uint8).reshape(rows, nb, 2)
    blk = np.concatenate([pack_plane(t1), pack_plane(t2), pack_scales(kk - 1), db], -1)
    return np.ascontiguousarray(blk.reshape(rows, nb * BLOCK_BYTES))


def unpack(raw: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """GGUF row bytes [rows, n / 256 * 112] -> (t1, t2, D, k).

    t1 / t2 int8 [rows, n], D float32 [rows, n / 256] (fp16 values), k int8 [rows, n / 16] in 1..8.
    """
    nb = n // QK
    blk = np.asarray(raw, dtype=np.uint8).reshape(-1, nb, BLOCK_BYTES)
    rows = blk.shape[0]
    t1 = unpack_plane(blk[..., OFF_QS1:OFF_QS2]).reshape(rows, n)
    t2 = unpack_plane(blk[..., OFF_QS2:OFF_SC]).reshape(rows, n)
    k = (unpack_scales(blk[..., OFF_SC:OFF_D]) + 1).reshape(rows, n // SUB)
    sup = np.ascontiguousarray(blk[..., OFF_D:]).view("<f2").reshape(rows, nb).astype(np.float32)
    return t1, t2, sup, k


def scales(sup: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Per-16 served scales d_j = D * k_j / 8, float32 [rows, n / 16] (exact: an fp16 value times 1..8, / 8)."""
    sup = np.asarray(sup, dtype=np.float32)
    rows, nb = sup.shape
    kk = np.asarray(k).astype(np.float32).reshape(rows, nb, NSUB)
    return (sup[..., None] * kk / np.float32(KMAX)).reshape(rows, nb * NSUB)


def decode(raw: np.ndarray, n: int) -> np.ndarray:
    """Served float32 values [rows, n] = (D k_j / 8) * (3 t1 + 2 t2) (exact in fp32)."""
    t1, t2, sup, k = unpack(raw, n)
    rows = t1.shape[0]
    q = trits_to_q(t1, t2).astype(np.float32).reshape(rows, n // SUB, SUB)
    return (q * scales(sup, k)[..., None]).reshape(rows, n)


def encode_given(x: np.ndarray, sup: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Nearest r15 code of every x / d_j (fp32 division, d_j = D k_j / 8), ties to the smaller magnitude; D == 0 -> 0.

    The encoder's last step (``ternary._subscale_quant``: ``_table_round(w / d)``, bucketize on the midpoints
    {0.5, 1.5, 2.5, 4}, right=False), for a runtime that brings its own (D, k) search.
    """
    x = np.asarray(x, dtype=np.float32)
    rows, n = x.shape
    d = scales(np.asarray(sup, dtype=np.float32).reshape(rows, n // QK), k).reshape(rows, n // SUB, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = x.reshape(rows, n // SUB, SUB) / d
    lv = np.array(TABLE, dtype=np.float32)
    mids = (lv[1:] + lv[:-1]) / 2
    q = lv[np.searchsorted(mids, np.abs(a), side="left")] * np.sign(a)
    q = np.where(d == 0, 0.0, q)
    return np.nan_to_num(q).astype(np.int8).reshape(rows, n)


def from_trainer(q, d, sup, k) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The trainer's (q, d, D, k) (``ternary.subscale_full``, torch / numpy) -> (q int8, D, k) for :func:`pack`.

    ``q`` [rows, n / 16, 16] or [rows, n], ``d`` [rows, n / 16], ``D`` [rows, n / 256] (fp16 values, or float32 tiny
    for an all-zero super-block), ``k`` [rows, n / 16]. A super-block with D <= float32 tiny (the trainer's zero D,
    where it serves q = 0) is stored D = 0, q = 0, k = 1. Checks that the stored (q, D, k) reproduce the served
    values q * d exactly (a signed zero code compares equal: it is the same weight) and refuses otherwise.
    """

    def npy(v):
        return v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v)

    q, d, sup, k = npy(q), npy(d).astype(np.float32), npy(sup).astype(np.float32), npy(k).astype(np.int64)
    rows, nb = sup.shape
    n = nb * QK
    q = q.reshape(rows, n)
    zero = sup <= np.finfo(np.float32).tiny  # the trainer's zero super-block (D clamped to float32 tiny)
    zs = np.repeat(zero, NSUB, axis=1)
    if (q.reshape(rows, nb, QK)[zero] != 0).any():
        raise ValueError("KTQ3_0: the trainer served a non-zero code in a super-block with no fp16 D")
    sup = np.where(zero, np.float32(0), sup)
    k = np.where(zs, 1, k.reshape(rows, n // SUB))
    qi = np.rint(q).astype(np.int8)
    if not np.array_equal(qi.astype(np.float32), q.astype(np.float32)):
        raise ValueError("KTQ3_0: the trainer's codes are not integers")
    served = (q.astype(np.float32).reshape(rows, n // SUB, SUB) * d.reshape(rows, n // SUB, 1))
    stored = (qi.astype(np.float32).reshape(rows, n // SUB, SUB) * scales(sup, k)[..., None])
    if not np.array_equal(served, stored):
        raise ValueError("KTQ3_0: D k / 8 does not reproduce the trainer's served scale")
    return qi, sup, k


def quantize(x, importance=None) -> np.ndarray:
    """Float [rows, n] (folded basis) -> KTQ3_0 bytes, with the trainer's encoder (``ternary.subscale_full``, r15s16).

    ``importance``: E[x^2] per column (imatrix) or None, weighted as ``ternary.clamped_importance``.
    """
    import torch

    from .ternary import clamped_importance, subscale_full

    xt = torch.as_tensor(np.asarray(x, dtype=np.float32))
    rows, n = xt.shape
    ready = None if importance is None else clamped_importance(torch.as_tensor(importance), rows, n, xt.device)
    return pack(*from_trainer(*subscale_full(xt, "r15s16", ready)))


def to_ptq1_0_block(raw: np.ndarray, plane: int, half: int) -> np.ndarray:
    """A PTQ1_0 block [..., 28]: half 0 / 1 of plane 1 / 2 of KTQ3_0 blocks [..., 112] + fp16 d (for tests / tools).

    d = D (the block's super-scale): the trits are PTQ1_0's; the per-16 k_j are not representable in PTQ1_0.
    """
    blk = np.asarray(raw, dtype=np.uint8).reshape(*np.shape(raw)[:-1], -1, BLOCK_BYTES)
    off = OFF_QS1 if plane == 1 else OFF_QS2
    out = np.concatenate([half_ptq1_bytes(blk[..., off : off + PLANE_BYTES], half), blk[..., OFF_D:]], -1)
    return out.reshape(*np.shape(raw)[:-1], -1)
