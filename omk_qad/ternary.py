# SPDX-License-Identifier: Apache-2.0
"""Ternary codecs of PrismML's Bonsai 2 format: ternarizers + bit-exact PQ2_0 / PTQ1_0 packing (plan T1).

Both formats hold one fp16 scale ``d`` per group of 128 weights and a trit ``t`` in {-1, 0, +1} per weight
(value ``t * d``); they decode to the same trits and differ only in packing:

  PQ2_0   type 142, 34 B / 128 w (2.125 bpw): ``d`` then 32 B of 2-bit codes ``t + 1``, element j at byte j // 4,
          bits 2 * (j % 4) (code 3 = +2 is never produced here).
  PTQ1_0  type 143, 28 B / 128 w (1.75 bpw): ``qs`` 24 B = elements 0..79 as 16 bytes x 5 trits plus 80..119 as
          8 bytes x 5 trits (byte m of a stage of width c holds elements m + n * c, n = 0..4, first trit most
          significant), ``qh`` 2 B = elements 120..127 (byte h holds 120 + h + 2 m, m = 0..3, times 3), then ``d``.
          A byte holding base-3 value v stores ceil(v * 256 / 243).

The layouts are those of the opencoti patch ``0590-bonsai2-types.patch`` (PrismML fork / upstream PR #29672);
``tests/test_ternary.py`` checks them against line-by-line ports of its C reference and against a shipped
PrismML GGUF.

The formats' own quantizer (``d = max|w|, t = round(w / d)``) is a PACKER, not a ternarizer: on real weights it
zeroes most of them. A ternarizer chooses the support and the scale:

  ``top:K``  the K largest |w| of each group, ties at the K-th kept (PrismML ships K = 86: measured on its
             27B PTQ1_0 file, every group has >= 86 nonzeros and ~97.6 % exactly 86), d = mean of the kept |w|;
  ``opt``    the exact L2 optimum per group. For a fixed support S the best scale is d = sum_S a|w| / sum_S a and the
             error drops by (sum_S a|w|)^2 / sum_S a; for a fixed d an element belongs in S iff |w| > d / 2 whatever
             its weight a, so the optimal S is a prefix of the |w|-sorted group and one sort + cumsum finds it.

``importance`` (per input column, E[x^2] from the imatrix) weights both the scale and the ``opt`` support: the
output error of a column-wise weight change is sum_j E[x_j^2] dw_j^2 (diagonal approximation). Without it a = 1.
The scale is stored as fp16 (``scale="fp16"``, default). PrismML's shipped scales are full fp16 values: only
~12.5 % are bf16-exact on its 27B file, the chance rate. ``scale="bf16"`` snaps first, as
omnimergekit's bonsai pipeline must (it writes +-d into a bf16 GGUF before packing). The served value is always
the stored fp16 number, so ``decode(encode(x))`` is exactly what the GGUF holds.
"""

from __future__ import annotations

import math
import os
import struct
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from pathlib import Path

G = 128
TYPES = {"PQ2_0": 142, "PTQ1_0": 143}
BLOCK_BYTES = {"PQ2_0": 34, "PTQ1_0": 28}
IMPORTANCE_FLOOR = 1e-4  # of the group-wide mean; zero-activation columns must not zero a denominator


def _snap_bf16(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).float()  # round-to-nearest-even, as PrismML's snap


def clamped_importance(importance: torch.Tensor, rows: int, n: int, device=None) -> torch.Tensor:
    """The floored importance :func:`ternarize` weighs a [rows, n] block with, as [n // 128, 128].

    The floor is a share of the mean over the block as ``ternarize`` always took it (the vector expanded to ``rows``
    rows), so a caller that keeps this per block and passes it back as ``ready`` gets the same bits.
    """
    imp = importance.detach().float().to(device).reshape(1, n // G, G).expand(rows, n // G, G)
    return imp.clamp_min(IMPORTANCE_FLOOR * float(imp.mean().clamp_min(torch.finfo(torch.float32).tiny)))[0].clone()


def ternarize(x: torch.Tensor, method: str = "top:86", importance: torch.Tensor | None = None,
              scale: str = "fp16", ready: torch.Tensor | None = None, batch: int = 1
              ) -> tuple[torch.Tensor, torch.Tensor]:
    """``x`` [rows, n] -> (trits int8 [rows, n], d float32 [rows, n // 128]; d is an fp16 value).

    ``batch`` > 1: ``x`` holds ``batch`` equal blocks of rows, each with its own importance; ``ready`` is then their
    :func:`clamped_importance` stacked as [batch, 1, n // 128, 128] (None = unweighted). Every 128-group is solved
    alone, so the result is the blocks' separate results, concatenated.
    """
    rows, n = x.shape
    if n % G:
        raise ValueError(f"row length {n} is not a multiple of {G}")
    if importance is not None and (ready is not None or batch != 1):
        raise ValueError("ternarize: importance (one block) or ready + batch (stacked blocks), not both")
    if rows % batch:
        raise ValueError(f"{rows} rows are not {batch} equal blocks")
    w = x.detach().float().reshape(batch, rows // batch, n // G, G)
    a = w.abs()
    if importance is not None:
        ready = clamped_importance(importance, rows, n, w.device)[None, None]
    imp = torch.ones_like(a) if ready is None else ready.to(w.device).expand_as(w)
    kind, *arg = method.split(":")
    if kind == "top":
        k = int(arg[0])
        if not 0 < k <= G:
            raise ValueError(f"top:K needs 0 < K <= {G}")
        mask = a >= a.topk(k, dim=-1).values[..., -1:]  # ties at the threshold are kept (PrismML)
    elif kind == "opt":
        srt, order = a.sort(dim=-1, descending=True)
        ws = imp.gather(-1, order)
        num, den = (ws * srt).cumsum(-1), ws.cumsum(-1)
        keep = (num.square() / den).argmax(-1, keepdim=True)  # last kept rank
        ranks = torch.arange(G, device=w.device).expand_as(a) <= keep
        mask = torch.zeros_like(ranks).scatter_(-1, order, ranks)
    else:
        raise ValueError(f"unknown ternarizer {method!r} (top:K | opt)")
    m = mask.float()
    d = (imp * a * m).sum(-1) / (imp * m).sum(-1).clamp_min(torch.finfo(torch.float32).tiny)
    if scale == "bf16":
        d = _snap_bf16(d)
    elif scale != "fp16":
        raise ValueError(f"unknown scale rounding {scale!r} (bf16 | fp16)")
    d = d.half().float()
    trits = (torch.sign(w) * m).to(torch.int8)
    trits[d == 0] = 0  # a zero scale decodes to zeros; keep the trits consistent with what the packer writes
    return trits.reshape(rows, n), d.reshape(rows, n // G)


GRID_TABLES = {
    # bm-934 KTQ3_0 "r15" (owner 2026-12-19): the ratio-1.5 two-plane code 3*t1 + 2*t2 (t1, t2 trits) = {0, +-1, +-2,
    # +-3, +-5} x d, one fp16 d per 128-group, folded basis as PTQ1_0. Normalised {0, .2, .4, .6, 1}: the Gaussian
    # Lloyd-Max 9-level code the screen learned on every tensor (omk_qad/recipes/ktq3/screen.py, arm r15_kfac).
    # Its 54 B GGUF block is RETIRED (2026-12-22, omk_qad.ktq3_r15_codec): an r15 student exports only dense (--out-hf).
    "r15": (0, 1, 2, 3, 5),
    # bm-934 "r15S256s16" (owner 2026-12-21 20:37 CET, grid-shaping research +1.24 dB median kfac over r15 on the 12
    # screen tensors): the same trit code on r15's levels, scaled per 16 weights by d_j = D x k_j / 8 with ONE fp16 D
    # per 256 and a 3-bit k_j in 1..8 per 16 (3.17 + 16/256 + 3/16 -> the same 3.5 bpw as r15's two fp16 per 256).
    # Its GGUF type is KTQ3_0 v2 (owner 2026-12-22 07:03 CET "replace the old one": omk_qad.ktq3_codec, 112 B / 256).
    # See SUBSCALE_TABLES and _subscale_quant.
    "r15s16": (0, 1, 2, 3, 5),
}
SUBSCALE_TABLES = {"r15s16": (256, 16, 3)}  # table -> (weights per fp16 super-scale, weights per sub-scale, bits)
SUBSCALE_STARTS = (0.45, 0.6, 0.75, 0.9, 1.05)  # per-16 fit: initial s = absmax / max(table) x these (the sim's)
SUBSCALE_SUPER = (1.0, 0.94, 0.88)  # D = fp16(f x max s_j): the f with the lowest weighted error is kept
GRID_STARTS = (1.0, 0.9, 0.8)  # table grids: initial d = absmax / max(table) x these, the best weighted fit is kept


def interior_latent(t: torch.Tensor, d: torch.Tensor, pos: torch.Tensor, k: int = 86,
                    importance: torch.Tensor | None = None, margin: float = 0.05
                    ) -> tuple[torch.Tensor, torch.Tensor]:
    """A latent that ``top:K`` encodes to exactly (``t``, ``d``) with every weight at its continuous position (bm-935).

    A seed stored as trits x scale (every kept |w| = d, every other = 0) puts each weight a full d from the point where
    its trit changes, so a QAD step (~0.002 d) can only reshuffle ties (measured 2027-01-02). Here each 128-group keeps
    the target support, signs and served scale, but the magnitudes follow ``pos`` (a continuous latent, e.g. the K-FAC
    W_adj the trits were searched from), mapped into the target's units:

      y = |pos| * d / d_pos       (d_pos = mean of pos's own top-K |pos|)   b = y's own K / K+1 midpoint
      kept    |x| = max(y, b + margin d)        dropped |x| = min(y, b - margin d), >= 0
      kept    |x| <- b + kappa (|x| - b),  kappa = (d - b) / (mean_imp kept |x| - b)   (the served scale is d again)

    A weight ``pos`` puts on the other side of the target (a move the search made) sits ``margin`` d inside the
    boundary. Kept signs are t's, dropped signs pos's. Groups that cannot be built (a target count != K -- ties --,
    d <= b, a zero or empty group) or that do not re-encode bit for bit after the fp16 store keep t x d exactly.
    Returns (latent float32 holding fp16 values [R, C], groups kept as t x d bool [R, C / 128]).
    """
    rows, n = t.shape
    ng = n // G
    tf = t.float().view(rows, ng, G)
    dd = d.float().view(rows, ng, 1)
    a = pos.float().abs().view(rows, ng, G)
    imp = (torch.ones_like(a) if importance is None
           else clamped_importance(importance, rows, n, a.device)[None].expand_as(a))
    kept = tf != 0
    srt = a.sort(-1, descending=True).values
    d_pos = srt[..., :k].mean(-1, keepdim=True)
    y = a * dd / d_pos.clamp_min(1e-30)
    b = 0.5 * (srt[..., k - 1:k] + srt[..., k:k + 1]) * dd / d_pos.clamp_min(1e-30)
    yk = torch.maximum(y, b + margin * dd)
    yd = torch.minimum(y, b - margin * dd).clamp_min(0)
    mk = (imp * yk * kept).sum(-1, keepdim=True) / (imp * kept).sum(-1, keepdim=True).clamp_min(1e-30)
    kappa = (dd - b) / (mk - b).clamp_min(1e-30)
    xk = b + kappa * (yk - b)
    sgn_d = torch.where(pos.view(rows, ng, G) < 0, -1.0, 1.0)
    x = torch.where(kept, tf * xk, sgn_d * yd)
    bad = ((kept.sum(-1) != k) | (dd[..., 0] <= 0) | (d_pos[..., 0] <= 0) | (dd[..., 0] <= b[..., 0])
           | (b[..., 0] - margin * dd[..., 0] <= 0) | ~torch.isfinite(x).all(-1))
    exact = tf * dd
    x = torch.where(bad[..., None], exact, x).view(rows, n).half().float()
    t2, d2 = ternarize(x, f"top:{k}", importance)
    miss = ((t2.view(rows, ng, G) != t.view(rows, ng, G)).any(-1) | (d2 != d.float())) & ~bad
    x = torch.where(miss[..., None], exact, x.view(rows, ng, G)).view(rows, n).half().float()
    return x, bad | miss


def _table_round(a: torch.Tensor, lv: torch.Tensor) -> torch.Tensor:
    """Nearest non-negative level of ``lv`` (sorted, starting at 0) to every |value| in ``a``, with a's sign."""
    mids = (lv[1:] + lv[:-1]) / 2
    return lv[torch.bucketize(a.abs(), mids)] * torch.sign(a)


def grid_quant(x: torch.Tensor, levels: int, ready: torch.Tensor | None = None, iters: int = 4,
               return_qd: bool = False, table: str | None = None):
    """Fake-quantized ``x`` [rows, n] on the symmetric integer grid {-levels..levels} x d, one d per 128-group.

    bm-926 progressive test (owner 2026-12-18 19:18 CET): a training-only grid that CONTAINS ternary (levels=1 is the
    ternary grid), in the same folded basis and the same 128-groups as PTQ1_0, so a student trained on it is a nested
    superset of the ternary one. Scale: importance-weighted least squares by alternation (start d = absmax / levels,
    then ``iters`` + 1 x [q = clamp(round(x / d)); d = sum(imp q x) / sum(imp q^2)]): d is the least-squares scale of
    the integers returned, stored as fp16 like PTQ1_0's.
    ``ready``: :func:`clamped_importance` of the block, [n // 128, 128] (None = unweighted). Returns float32 values
    [rows, n], or with ``return_qd`` the integers q [rows, n // 128, 128] and the scales d [rows, n // 128].
    """
    rows, n = x.shape
    if n % G:
        raise ValueError(f"row length {n} is not a multiple of {G}")
    if table is not None:
        return _table_quant(x, table, ready, iters, return_qd)
    if levels < 1:
        raise ValueError(f"grid levels {levels} < 1")
    w = x.detach().float().reshape(rows, n // G, G)
    imp = torch.ones_like(w) if ready is None else ready.to(w.device).float().expand_as(w)
    tiny = torch.finfo(torch.float32).tiny
    d = (w.abs().amax(-1) / levels).clamp_min(tiny)
    for _ in range(iters + 1):  # the last pass: d is the least-squares scale of the integers kept
        q = (w / d[..., None]).round().clamp(-levels, levels)
        d = ((imp * q * w).sum(-1) / (imp * q * q).sum(-1).clamp_min(tiny)).clamp_min(tiny)
    d = d.half().float()
    q[(d == 0)[..., None].expand_as(q)] = 0
    if return_qd:
        return q, d
    return (q * d[..., None]).reshape(rows, n)


def _table_quant(x: torch.Tensor, table: str, ready: torch.Tensor | None, iters: int, return_qd: bool):
    """:func:`grid_quant` on a fixed integer level table (``GRID_TABLES``): q in +-table, one fp16 d per 128-group.

    Same contract and the same importance-weighted least-squares alternation as the uniform grid, from each of the
    ``GRID_STARTS`` initial scales; per group the start with the lowest weighted error is kept (a non-uniform table
    has more local optima than {-L..L}). The last step of every start is the LS d of the integers it keeps, stored
    fp16; the error is measured with that fp16 d, so the result is exactly what is served.
    """
    if table not in GRID_TABLES:
        raise ValueError(f"grid table {table!r}: one of {sorted(GRID_TABLES)}")
    if table in SUBSCALE_TABLES:  # its own contract (per-16 scales); r15's path below is untouched
        if table == "r15s16" and x.is_cuda and os.environ.get("OMK_QAD_GRID_KERNEL", "0") == "1":
            from .ktq3_cuda import (
                table_quant_r15s16,  # bm-934: one kernel, bit-exact with _subscale_quant
            )

            return table_quant_r15s16(x, ready, iters, return_qd)
        q, d, _, _ = _subscale_quant(x, table, ready, iters)
        rows, n = x.shape
        return (q, d) if return_qd else (q * d[..., None]).reshape(rows, n)
    if table == "r15" and x.is_cuda and os.environ.get("OMK_QAD_GRID_KERNEL", "0") == "1":
        from .ktq3_cuda import (
            table_quant_r15,  # bm-934: the whole search in one kernel; not these bits, no worse fit
        )

        return table_quant_r15(x, ready, iters, return_qd)
    return _table_quant_torch(x, table, ready, iters, return_qd)


def _table_quant_torch(x: torch.Tensor, table: str, ready: torch.Tensor | None, iters: int, return_qd: bool):
    """The torch path of :func:`_table_quant` (the reference; the default)."""
    rows, n = x.shape
    w = x.detach().float().reshape(rows, n // G, G)
    lv = torch.tensor(GRID_TABLES[table], dtype=torch.float32, device=w.device)
    imp = torch.ones_like(w) if ready is None else ready.to(w.device).float().expand_as(w)
    tiny = torch.finfo(torch.float32).tiny
    amax = w.abs().amax(-1)
    best_q = best_d = best_e = None
    for s0 in GRID_STARTS:
        d = (amax * s0 / lv[-1]).clamp_min(tiny)
        for _ in range(iters + 1):
            q = _table_round(w / d[..., None], lv)
            d = ((imp * q * w).sum(-1) / (imp * q * q).sum(-1).clamp_min(tiny)).clamp_min(tiny)
        d = d.half().float()
        q[(d == 0)[..., None].expand_as(q)] = 0
        e = (imp * (q * d[..., None] - w) ** 2).sum(-1)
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


def _subscale_quant(x: torch.Tensor, table: str, ready: torch.Tensor | None, iters: int):
    """Two-level-scale table grid (``SUBSCALE_TABLES``): (q [rows, n/sub, sub], d [rows, n/sub], D, k).

    Per sub-group of ``sub`` weights: an importance-weighted least-squares scale s_j by alternation from each of
    ``SUBSCALE_STARTS`` (the lowest weighted error kept). Stored: D = fp16(f x max_j s_j) per ``sup`` weights and
    k_j = clamp(round(s_j / D x 2^bits), 1, 2^bits); served scale d_j = D x k_j / 2^bits (exact in float32), the codes
    re-rounded to the nearest level at d_j. Of the ``SUBSCALE_SUPER`` factors f the one with the lowest weighted error
    of the served values is kept. ``ready``: [n/128, 128] or [rows, n/128, 128] (as :func:`grid_quant`).
    Returns q (signed table levels, float32), d (float32), D (fp16 values in float32) [rows, n/sup], k (int64 1..2^bits)
    [rows, n/sub]. ``iters`` + 2 alternations per start (the sim's 6 at the default 4).
    """
    sup, sub, bits = SUBSCALE_TABLES[table]
    rows, n = x.shape
    if n % sup:
        raise ValueError(f"{table}: row length {n} is not a multiple of {sup}")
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
            s_new = (imp * q * w).sum(-1) / (imp * q * q).sum(-1).clamp_min(tiny)
            s = torch.where(s_new > 0, s_new, s)
        q = _table_round(w / s[..., None], lv)
        e = (imp * (q * s[..., None] - w) ** 2).sum(-1)
        k = e < best_e
        best_e, best_s = torch.where(k, e, best_e), torch.where(k, s, best_s)
    per, lvl = sup // sub, 2 ** bits
    sb = best_s.reshape(rows, n // sup, per)
    out = None
    for f in SUBSCALE_SUPER:
        big = (sb.amax(-1) * f).half().float().clamp_min(tiny)
        k = (sb / big[..., None] * lvl).round().clamp(1, lvl)
        d = (big[..., None] * k / lvl).reshape(rows, n // sub)
        q = _table_round(w / d[..., None], lv)
        e = (imp * (q * d[..., None] - w) ** 2).reshape(rows, n // sup, -1).sum(-1)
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


def subscale_full(x: torch.Tensor, table: str, ready: torch.Tensor | None = None, iters: int = 4):
    """(q, d, D, k) of a ``SUBSCALE_TABLES`` grid by the SAME path :func:`grid_quant` serves it with.

    The r15s16 CUDA kernel (``OMK_QAD_GRID_KERNEL=1`` on a CUDA tensor, bit-exact with the torch path) or
    :func:`_subscale_quant`; shapes as :func:`_subscale_quant`. The KTQ3_0 exporter stores D and k from this call, so
    its bytes decode to exactly the q * d the serve computed (bm-934, ``omk_qad.ktq3_codec``).
    """
    if table not in SUBSCALE_TABLES:
        raise ValueError(f"grid table {table!r} has no sub-scales: one of {sorted(SUBSCALE_TABLES)}")
    if table == "r15s16" and x.is_cuda and os.environ.get("OMK_QAD_GRID_KERNEL", "0") == "1":
        from .ktq3_cuda import table_quant_r15s16

        return table_quant_r15s16(x, ready, iters, True, full=True)
    return _subscale_quant(x, table, ready, iters)


def decode(trits: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """Served values t * d, float32 [rows, n]."""
    rows, n = trits.shape
    return (trits.float().reshape(rows, n // G, G) * d.float()[..., None]).reshape(rows, n)


def _d_bytes(d: torch.Tensor) -> torch.Tensor:
    return d.half().contiguous().view(torch.uint8).reshape(*d.shape, 2)  # little-endian fp16


def _d_from(raw: torch.Tensor) -> torch.Tensor:
    return raw.contiguous().view(torch.float16).reshape(raw.shape[:-1]).float()


def pack(fmt: str, trits: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """(trits [rows, n], d [rows, n // 128]) -> GGUF row bytes uint8 [rows, n // 128 * block bytes]."""
    rows, n = trits.shape
    nb = n // G
    t = (trits.to(torch.int32) + 1).reshape(rows, nb, G)  # 0, 1, 2
    if fmt == "PQ2_0":
        c = t.reshape(rows, nb, G // 4, 4)
        qs = c[..., 0] | c[..., 1] << 2 | c[..., 2] << 4 | c[..., 3] << 6
        blk = torch.cat([_d_bytes(d), qs.to(torch.uint8)], -1)
    elif fmt == "PTQ1_0":
        p5 = torch.tensor([81, 27, 9, 3, 1], dtype=torch.int32, device=t.device)
        a = (t[..., :80].reshape(rows, nb, 5, 16) * p5[:, None]).sum(-2)
        b = (t[..., 80:120].reshape(rows, nb, 5, 8) * p5[:, None]).sum(-2)
        h = (t[..., 120:].reshape(rows, nb, 4, 2) * p5[1:, None]).sum(-2) * 3
        qs = (torch.cat([a, b, h], -1) * 256 + 242) // 243  # ceil(v * 256 / 243)
        blk = torch.cat([qs.to(torch.uint8), _d_bytes(d)], -1)
    else:
        raise ValueError(f"unknown ternary format {fmt!r}")
    return blk.reshape(rows, nb * BLOCK_BYTES[fmt])


def unpack(fmt: str, raw: torch.Tensor | np.ndarray, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """GGUF row bytes [rows, n // 128 * block bytes] -> (trits int8 [rows, n], d float32 [rows, n // 128]).

    PQ2_0 code 3 (= +2) is returned as 2: it is valid PQ2_0 but not ternary, and the caller decides.
    """
    raw = torch.as_tensor(np.ascontiguousarray(raw) if isinstance(raw, np.ndarray) else raw.contiguous())
    nb = n // G
    blk = raw.reshape(-1, nb, BLOCK_BYTES[fmt])
    rows = blk.shape[0]
    if fmt == "PQ2_0":
        d = _d_from(blk[..., :2])
        q = blk[..., 2:].to(torch.int32)
        shifts = torch.tensor([0, 2, 4, 6], dtype=torch.int32, device=raw.device)
        t = ((q[..., None] >> shifts) & 3).reshape(rows, nb, G)
    elif fmt == "PTQ1_0":
        d = _d_from(blk[..., 26:])
        q = blk[..., :26].to(torch.int32)
        p5 = torch.tensor([1, 3, 9, 27, 81], dtype=torch.int32, device=raw.device)
        trit = (((q[..., None] * p5) & 0xFF) * 3) >> 8  # [rows, nb, 26 bytes, 5 trits]: trit n of each byte
        a = trit[..., :16, :].transpose(-1, -2).reshape(rows, nb, 80)
        b = trit[..., 16:24, :].transpose(-1, -2).reshape(rows, nb, 40)
        h = trit[..., 24:, :4].transpose(-1, -2).reshape(rows, nb, 8)
        t = torch.cat([a, b, h], -1)
    else:
        raise ValueError(f"unknown ternary format {fmt!r}")
    return (t - 1).to(torch.int8).reshape(rows, n), d


class TernaryCodec:
    """The trainer-facing codec shape (encode / decode / to_bytes) for PQ2_0 and PTQ1_0; payload = (trits, d)."""

    def __init__(self, method: str = "top:86", scale: str = "fp16"):
        """``method`` / ``scale`` as :func:`ternarize`."""
        self.method, self.scale = method, scale

    def encode(self, fmt: str, x: torch.Tensor, importance: torch.Tensor | None = None):
        """Ternarize ``x`` [rows, n] (``importance`` = E[x^2] per column, optional)."""
        del fmt  # both formats hold the same trits
        return ternarize(x, self.method, importance, self.scale)

    @staticmethod
    def decode(fmt: str, payload, rows: int, n: int, device="cpu") -> torch.Tensor:
        """Served float32 [rows, n]."""
        del fmt, rows, n
        return decode(*payload).to(device)

    @staticmethod
    def to_bytes(fmt: str, payload, rows: int) -> np.ndarray:
        """GGUF bytes of ``payload`` (flat uint8)."""
        del rows
        trits, d = payload
        return pack(fmt, trits.cpu(), d.cpu()).numpy().reshape(-1)


# --- raw GGUF tensor access (gguf-py cannot open files carrying types 142 / 143) -------------------------------

_SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def gguf_tensor_index(path: Path) -> tuple[dict[str, dict], int]:
    """{name: {"type", "shape" (ne0 first), "offset" (absolute)}} and the file's alignment; KV values skipped."""
    with open(path, "rb") as f:
        def rd(fmt):
            return struct.unpack("<" + fmt, f.read(struct.calcsize(fmt)))[0]

        def string():
            return f.read(rd("Q")).decode("utf-8")

        def value(vt):
            if vt == 8:
                return string()
            if vt == 9:
                it, cnt = rd("I"), rd("Q")
                return [value(it) for _ in range(cnt)]
            return rd(_SCALARS[vt])

        if f.read(4) != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file")
        rd("I")
        n_tensors, n_kv = rd("Q"), rd("Q")
        align = 32
        for _ in range(n_kv):
            key, vt = string(), rd("I")
            v = value(vt)
            if key == "general.alignment":
                align = int(v)
        infos = {}
        for _ in range(n_tensors):
            name = string()
            nd = rd("I")
            shape = [rd("Q") for _ in range(nd)]
            infos[name] = {"type": rd("I"), "shape": shape, "offset": rd("Q")}
        start = (f.tell() + align - 1) // align * align
    for v in infos.values():
        v["offset"] += start
    return infos, align


def gguf_kv(path: Path, keys=(), prefix: str | None = None) -> dict:
    """Values of the KV ``keys`` (and of every key starting with ``prefix``) present in a GGUF; KV section only."""
    keys, out = set(keys), {}
    with open(path, "rb") as f:
        def rd(fmt):
            return struct.unpack("<" + fmt, f.read(struct.calcsize(fmt)))[0]

        def string():
            return f.read(rd("Q")).decode("utf-8")

        def value(vt):
            if vt == 8:
                return string()
            if vt == 9:
                it, cnt = rd("I"), rd("Q")
                if it in _SCALARS and it != 7:
                    fmt = "<" + _SCALARS[it]
                    return np.frombuffer(f.read(cnt * struct.calcsize(fmt)), dtype=np.dtype(fmt)).tolist()
                return [value(it) for _ in range(cnt)]
            return rd(_SCALARS[vt])

        if f.read(4) != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file")
        rd("I")
        _, n_kv = rd("Q"), rd("Q")
        for _ in range(n_kv):
            key, vt = string(), rd("I")
            v = value(vt)
            if key in keys or (prefix is not None and key.startswith(prefix)):
                out[key] = v
    return out


def gguf_raw_rows(path: Path, info: dict, fmt: str, rows: slice | None = None) -> np.ndarray:
    """Raw bytes of a ternary tensor as [rows, row bytes] (memory-mapped; ``rows`` selects a row range)."""
    n = info["shape"][0]
    nrows = int(np.prod(info["shape"][1:], dtype=np.int64)) if len(info["shape"]) > 1 else 1
    rb = n // G * BLOCK_BYTES[fmt]
    mm = np.memmap(path, dtype=np.uint8, mode="r", offset=info["offset"], shape=(nrows, rb))
    return np.array(mm[rows] if rows is not None else mm)


# --- Hadamard basis (the Bonsai 2 runtime contract: y = W_s . H(s * x), H blockwise normalized Sylvester WHT) ------

FOLD_CHUNK = 1 << 26  # elements per row slice in HadamardBasis.fold / unfold (bounds the float32 temporaries)


def fwht(x: torch.Tensor, block: int) -> torch.Tensor:
    """Normalized Walsh-Hadamard transform over the last axis in independent blocks (its own inverse)."""
    shape = x.shape
    x = x.reshape(-1, shape[-1] // block, block)
    h = 1
    while h < block:
        x = x.reshape(x.shape[0], x.shape[1], block // (2 * h), 2, h)
        a, b = x[..., 0, :], x[..., 1, :]
        x = torch.stack((a + b, a - b), dim=-2)
        h *= 2
    return x.reshape(shape) / math.sqrt(block)


_H_MATS: dict = {}


def fwht_matmul(x: torch.Tensor, block: int) -> torch.Tensor:
    """:func:`fwht` as one blocked GEMM (x @ H / sqrt(block), Sylvester order): ~3x faster on CPU.

    NOT bit-identical (fp32 summation order; max |diff| ~2e-6 on unit-scale rows). For consumers that only compare it
    with itself, e.g. the export's converter-mapping check of a trained ternary latent, never for quantized values.
    """
    key = (block, x.device)
    h = _H_MATS.get(key)
    if h is None:
        h = torch.ones(1, 1)
        while h.shape[0] < block:
            h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
        h = _H_MATS[key] = (h / math.sqrt(block)).to(x.device)
    shape = x.shape
    return (x.reshape(-1, block) @ h).reshape(shape)


def hadamard_block(width: int) -> int:
    """Block for an input width: 1024 where it divides, else 512 (PrismML / bonsai rule), else 256 (tiny models)."""
    for b in (1024, 512, 256):
        if width % b == 0:
            return b
    raise ValueError(f"input width {width} is not a multiple of 256: no Hadamard block fits")


# A process-wide sign table replacing the seeded signs (bm-905: a QAD whose step-0 student is a PrismML file must fold
# with that file's signs, else its trits mean another weight). Installed from a layout's ``hadamard_signs`` by
# :func:`install_layout_signs`; ``None`` = the seeded basis.
_SIGN_TABLE: dict[int, torch.Tensor] | None = None
_SIGN_TAG = "seeded"


def table_tag(table: dict[int, torch.Tensor]) -> str:
    """``prism:<sha16>`` of a sign table (widths + signs): the basis identity recorded in layouts and imatrices.

    A table equal at every width to the seeded generator (what our own exports write into prism.hadamard) IS the
    seeded basis and is tagged ``seeded``, so statistics folded in that basis stay valid (bm-926 run5g: the warm start
    from run3's own PTQ1_0 GGUF carries exactly the seeded signs).
    """
    import hashlib

    if table and all(torch.equal(table[w].to(torch.int8).cpu(), _seeded_generator(w).to(torch.int8)) for w in table):
        return "seeded"
    h = hashlib.sha256()
    for w in sorted(table):
        h.update(struct.pack("<Q", w))
        h.update(table[w].to(torch.int8).numpy().tobytes())
    return "prism:" + h.hexdigest()[:16]


def set_sign_table(table: dict[int, torch.Tensor] | None) -> str:
    """Install ``table`` (width -> +-1 [width]) as the signs of every new HadamardBasis; ``None`` restores seeded."""
    global _SIGN_TABLE, _SIGN_TAG
    if table is None:
        _SIGN_TABLE, _SIGN_TAG = None, "seeded"
        return _SIGN_TAG
    out = {}
    for w, s in table.items():
        s = torch.as_tensor(s).float().reshape(-1).cpu()
        if s.numel() != int(w):
            raise ValueError(f"sign table: width {w} holds {s.numel()} values")
        if not bool((s.abs() == 1).all()):
            raise ValueError(f"sign table: width {w} has values other than +-1")
        out[int(w)] = s
    _SIGN_TABLE, _SIGN_TAG = out, table_tag(out)
    return _SIGN_TAG


def sign_basis_tag() -> str:
    """``seeded`` or ``prism:<sha16>`` of the installed table (recorded with every folded statistic)."""
    return _SIGN_TAG


def read_prism_signs(path) -> tuple[int, dict[int, torch.Tensor]]:
    """(``prism.hadamard.block_size``, width -> signs) of a PrismML GGUF (KV section only; no gguf-py)."""
    kv = gguf_kv(path, ("prism.hadamard.block_size", "prism.hadamard.sign_widths", "prism.hadamard.sign_values"))
    if "prism.hadamard.block_size" not in kv:
        raise ValueError(f"{path} has no prism.hadamard metadata")
    widths = [int(w) for w in kv["prism.hadamard.sign_widths"]]
    values = np.asarray(kv["prism.hadamard.sign_values"], dtype=np.float32)
    if sum(widths) != len(values):
        raise ValueError(f"{path}: sign_values holds {len(values)} values, sign_widths sum to {sum(widths)}")
    out, at = {}, 0
    for w in widths:
        out[w] = torch.from_numpy(values[at:at + w].copy())
        at += w
    return int(kv["prism.hadamard.block_size"]), out


def install_layout_signs(layout: dict | None, log=None) -> str:
    """Install the sign table a layout carries (``hadamard_signs``), or the seeded basis; returns the basis tag.

    A table whose block is not the layout's ``hadamard_block`` is refused: the runtime folds all weights with one block.
    """
    hs = (layout or {}).get("hadamard_signs")
    if hs is None:
        return set_sign_table(None)
    if int(hs["block"]) != int(layout.get("hadamard_block") or 0):
        raise SystemExit(f"layout hadamard_signs block {hs['block']} != hadamard_block {layout.get('hadamard_block')}")
    tag = set_sign_table(hs["table"])
    if tag != hs.get("tag", tag):
        raise SystemExit(f"layout hadamard_signs: table hashes to {tag}, the layout recorded {hs['tag']}")
    if log is not None:
        log(f"HADAMARD_SIGNS {tag} from {hs.get('source', '?')} (widths {sorted(hs['table'])}, block {hs['block']})")
    return tag


def attach_prism_signs(layout: dict, gguf_path) -> dict:
    """A copy of ``layout`` carrying the sign table of a PrismML GGUF.

    The file's block must equal the layout's and every folded width of the layout must have signs.
    """
    block, table = read_prism_signs(gguf_path)
    if block != int(layout.get("hadamard_block") or 0):
        raise SystemExit(f"{gguf_path}: prism block {block} != layout hadamard_block {layout.get('hadamard_block')}")
    want = {int(layout["params"][t["src"]][-1]) for t in layout["targets"].values()
            if t.get("type") in TYPES and t.get("src") in layout.get("params", {})}
    miss = sorted(want - set(table))
    if miss:
        raise SystemExit(f"{gguf_path}: no signs for folded widths {miss}")
    kv = gguf_kv(gguf_path, ("general.architecture",), prefix=PRISM)
    arch = kv["general.architecture"]
    geo = gguf_kv(gguf_path, (f"{arch}.ssm.time_step_rank", f"{arch}.ssm.group_count"))
    hs = {"block": block, "table": table, "tag": table_tag(table), "source": str(gguf_path),
          "gdn_v_grouped": bool(kv.get(PRISM + "gdn_v_grouped", False)),
          "prism_kv": {k: v for k, v in kv.items() if k.startswith(PRISM) and k != PRISM + "sign_values"}}
    if hs["gdn_v_grouped"]:
        if len(geo) != 2:
            raise SystemExit(f"{gguf_path}: gdn_v_grouped without {arch}.ssm.time_step_rank / group_count")
        hs["ssm_dt_rank"] = int(geo[f"{arch}.ssm.time_step_rank"])
        hs["ssm_n_group"] = int(geo[f"{arch}.ssm.group_count"])
    out = dict(layout)
    out["hadamard_signs"] = hs
    return out


PRISM = "prism.hadamard."


def gdn_grouped_src(width: int, n_v: int, n_k: int) -> torch.Tensor:
    """``src[i]``: the llama.cpp (tiled) input column a V-head-grouped column ``i`` of a GDN ssm_out reads.

    The runtime (opencoti c14r10 oc-prism-hadamard, ``gdn_v_grouped``) reshapes the activation [hd, nk, rep] ->
    [hd, rep, nk] before signs + Hadamard, so a PrismML ssm_out is folded with its input columns in that grouped order:
    grouped index h + hd * (r + rep * k) <- tiled index h + hd * (k + nk * r).
    """
    if n_k <= 0 or n_v % n_k or width % n_v:
        raise ValueError(f"bad GDN geometry: width {width}, n_v {n_v}, n_k {n_k}")
    hd, rep = width // n_v, n_v // n_k
    h, r, k = torch.arange(hd), torch.arange(rep), torch.arange(n_k)
    return (h[None, None, :] + hd * (k[:, None, None] + n_k * r[None, :, None])).reshape(-1)


def gdn_src(layout: dict, gguf_name: str) -> torch.Tensor | None:
    """The grouped column order of a folded ssm_out under a ``gdn_v_grouped`` sign source, else ``None``."""
    hs = layout.get("hadamard_signs") or {}
    if not hs.get("gdn_v_grouped") or ".ssm_out." not in gguf_name:
        return None
    return gdn_grouped_src(int(layout["targets"][gguf_name]["shape"][-1]), hs["ssm_dt_rank"], hs["ssm_n_group"])


def fold_colperm(layout: dict, gguf_name: str) -> torch.Tensor | None:
    """HF column -> folded-latent column order of a target.

    The layout's GGUF colperm, composed with the grouped order of a ``gdn_v_grouped`` ssm_out (latent column i = GGUF
    column src[i] = HF column colperm[src[i]]; a pure index composition, exact).
    """
    t = layout["targets"][gguf_name]
    cp = t["colperm"]
    src = gdn_src(layout, gguf_name)
    if src is None:
        return cp
    base = cp.long() if cp is not None else torch.arange(int(t["shape"][-1]))
    return base[src]


def seeded_signs(width: int, device=None) -> torch.Tensor:
    """+-1 per input column.

    The installed sign table's (:func:`set_sign_table`), else a fixed generator per width (omnimergekit
    bonsai_tern_lib's seeded basis).
    """
    if _SIGN_TABLE is not None:
        if width not in _SIGN_TABLE:
            raise KeyError(f"installed Hadamard sign table ({_SIGN_TAG}) has no width {width}")
        return _SIGN_TABLE[width].to(device)
    return _seeded_generator(width).to(device)


def _seeded_generator(width: int) -> torch.Tensor:
    """The fixed per-width +-1 generator of the seeded basis (no installed table consulted)."""
    g = torch.Generator().manual_seed(1234 + width)
    return (torch.randint(0, 2, (width,), generator=g) * 2 - 1).float()


class HadamardBasis:
    """fold / unfold along the input (last) axis of [rows, width] tensors in GGUF column order.

    fold(w) = H(w * s) is the latent (ternary) basis; unfold(y) = H(y) * s maps back. Both are orthogonal, so the
    gradient of a folded latent is fold(gradient of the served weight).
    """

    def __init__(self, width: int, device=None, signs: torch.Tensor | None = None, block: int | None = None):
        """Seeded signs and the standard block unless given (a PrismML reference supplies its own)."""
        self.width = width
        self.block = block or hadamard_block(width)
        self.signs = (signs if signs is not None else seeded_signs(width)).float().to(device)

    def _rows(self, w: torch.Tensor, fn) -> torch.Tensor:
        """Apply ``fn`` to row slices of ``w`` (the transform acts on each row alone, so the result is bit-identical).

        One pass over a whole big tensor holds ~3 float32 copies at once (cast, sign product, the butterfly stack):
        ~15 GB for a 248k x 5120 head gradient, the v6 ternary OOM of 2026-12-07. Slices of FOLD_CHUNK elements cap
        the temporaries; only the float32 result is full size.
        """
        x = w.reshape(-1, self.width)
        step = max(1, FOLD_CHUNK // self.width)
        if x.shape[0] <= step:
            return fn(x).reshape(w.shape)
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        for i in range(0, x.shape[0], step):
            out[i:i + step] = fn(x[i:i + step])
        return out.reshape(w.shape)

    def fold(self, w: torch.Tensor) -> torch.Tensor:
        """Model basis -> latent basis (float32)."""
        s = self.signs.to(w.device)
        return self._rows(w, lambda c: fwht(c.float() * s, self.block))

    def unfold(self, y: torch.Tensor, fast: bool = False) -> torch.Tensor:
        """Latent basis -> model basis (float32); ``fast``: :func:`fwht_matmul` (not bit-identical, see there)."""
        s = self.signs.to(y.device)
        f = fwht_matmul if fast else fwht
        return self._rows(y, lambda c: f(c.float(), self.block) * s)


# --- runtime contract (opencoti 0588 / upstream #29600 loader) -----------------------------------------------------
_FOLDABLE_KINDS = ("attn_q", "attn_k", "attn_v", "attn_qkv", "attn_gate", "attn_output", "ffn_gate", "ffn_up",
                   "ffn_down", "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps", "ffn_gate_up_exps", "ffn_gate_shexp",
                   "ffn_up_shexp", "ffn_down_shexp", "ssm_out")


def foldable(gguf_name: str) -> bool:
    """Whether the runtime applies the activation transform for this weight (its loader refuses any other).

    ``output.weight``, ``token_embd.weight`` (as an inverse lookup) and ``blk.<n>.<kind>.weight`` of the kinds above.
    """
    if gguf_name in ("output.weight", "token_embd.weight"):
        return True
    parts = gguf_name.split(".")
    return len(parts) == 4 and parts[0] == "blk" and parts[1].isdigit() and parts[2] in _FOLDABLE_KINDS \
        and parts[3] == "weight"


def model_block(widths) -> int:
    """The one ``prism.hadamard.block_size`` of a model.

    The largest of 1024 / 512 / 256 dividing every folded input width: the runtime has a single block for all.
    """
    widths = set(widths)
    for b in (1024, 512, 256):
        if all(w % b == 0 for w in widths):
            return b
    raise ValueError(f"no Hadamard block of 256..1024 divides every folded input width {sorted(widths)}")


def register_gguf_types(gguf) -> None:
    """Add PQ2_0 (142) / PTQ1_0 (143) / KTQ3_0 v2 (151, provisional) to gguf-py's type enum and size table (idempotent).

    gguf-py's size table is process-wide: a member already registered keeps its entry, so KTQ3_0's (256, 112) is set
    even when the enum member exists (an older registration in the same process would otherwise keep (128, 54)).
    """
    from .ktq3_codec import BLOCK_BYTES as KTQ3_BYTES
    from .ktq3_codec import QK as KTQ3_QK
    from .ktq3_codec import TYPE_ID_TBD

    qt = gguf.GGMLQuantizationType
    sizes = {**{k: (G, v) for k, v in BLOCK_BYTES.items()}, "KTQ3_0": (KTQ3_QK, KTQ3_BYTES)}  # KTQ3_0 v2: 256 -> 112 B
    for name, val in {**TYPES, "KTQ3_0": TYPE_ID_TBD}.items():
        if val in qt._value2member_map_:
            if qt._value2member_map_[val].name == name:
                gguf.GGML_QUANT_SIZES[qt._value2member_map_[val]] = sizes[name]
            continue
        member = int.__new__(qt, val)
        member._name_, member._value_ = name, val
        qt._member_map_[name] = member
        qt._value2member_map_[val] = member
        qt._member_names_.append(name)
        gguf.GGML_QUANT_SIZES[member] = sizes[name]
    if 42 not in qt._value2member_map_:  # GGML Q2_0 (block_q2_0: 64 values, 18 bytes), the n-gram table's type (bm-926)
        member = int.__new__(qt, 42)
        member._name_, member._value_ = "Q2_0", 42
        qt._member_map_["Q2_0"] = member
        qt._value2member_map_[42] = member
        qt._member_names_.append("Q2_0")
        gguf.GGML_QUANT_SIZES[member] = (64, 18)


def main(argv=None) -> None:
    """``python -m omk_qad.ternary attach-prism-signs --layout IN --gguf PRISM.gguf --out OUT [--retype CLS=TYPE]``.

    Writes a copy of a ternary layout carrying the PrismML file's Hadamard sign table (``hadamard_signs``); every
    trainer phase that loads it folds with those signs. ``--retype`` first moves whole classes to another type
    (omk_qad.layout.retype), e.g. ``embedding=PQ2_0`` for the arm that keeps Bonsai-2's ternary embedding (bm-905).
    OUT must not exist.
    """
    import argparse
    import pathlib

    ap = argparse.ArgumentParser(prog="omk_qad.ternary")
    sub = ap.add_subparsers(dest="cmd", required=True)
    at = sub.add_parser("attach-prism-signs", help="layout + a PrismML GGUF's sign table -> new layout")
    at.add_argument("--layout", required=True)
    at.add_argument("--gguf", required=True)
    at.add_argument("--out", required=True)
    at.add_argument("--retype", action="append", default=[], metavar="CLS=TYPE",
                    help="retype a whole class before attaching (repeatable), e.g. embedding=PQ2_0")
    a = ap.parse_args(argv)
    out = pathlib.Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: refusing to overwrite a layout")
    lay = torch.load(a.layout, weights_only=False)
    if a.retype:
        from .layout import retype

        cls_types = dict(r.split("=", 1) for r in a.retype)
        missing = sorted(set(cls_types) - {t.get("cls") for t in lay["targets"].values()})
        if missing:
            raise SystemExit(f"--retype: no targets of class {missing} in {a.layout}")
        lay = retype(lay, cls_types)
        lay.pop("hadamard_signs", None)  # attached below from --gguf
        lay["retyped"] = cls_types
    lay = attach_prism_signs(lay, a.gguf)
    hs = lay["hadamard_signs"]
    lay["hadamard_signs_from_layout"] = str(a.layout)
    torch.save(lay, out)
    print(f"ATTACH_SIGNS {out}: {hs['tag']} block {hs['block']} widths {sorted(hs['table'])} from {a.gguf}")


if __name__ == "__main__":
    main()
