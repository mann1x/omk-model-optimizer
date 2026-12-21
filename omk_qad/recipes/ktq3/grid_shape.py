# SPDX-License-Identifier: Apache-2.0
"""bm-934 KTQ3 grid shaping at ~3.5 bpw: desk simulation of side-info / codebook options around the r15 code.

Owner 2026-12-21: "smooth and expand the grid shape ... increase the SNR while keeping the 3.5 bits". The r15 code
(3 t1 + 2 t2 = {0, +-1, +-2, +-3, +-5} x d, one fp16 d per 128) already equals the screen's learned 9-level Lloyd
table, so the level SHAPE is exhausted; this script measures what the remaining 0.125-0.25 bpw of side info and
non-scalar codebooks buy, on synthetic sources and on the screen's 12 real Qwen4-27B tensors (``screen.py`` inputs,
K-FAC GPTQ rounding, same metrics).

Bit accounting ("fused" KTQ3 layout): codes = two trit planes packed 5 trits/byte = 3.25 bpw for 128 weights
(2 x 26 B). Side info on top: fp16 per 128 = 0.125 -> 3.375; the 3.5 budget leaves 32 bits per 128 weights.

Arms (folded PTQ1_0 basis unless ``raw``):
  r15           {0,1,2,3,5} x fp16 d per 128                                         3.375
  r15g64        fp16 d per 64                                                        3.5
  r15s32        fp16 D per 128 + 4-bit linear sub-scale per 32 (d_j = D (k_j+1)/16)  3.5
  r15s16        fp16 D per 128 + 2-bit sub-scale per 16                              3.5
  r15S256s32    fp16 D per 256 + 6-bit sub-scale per 32 (Q3_K-style two level)       3.5
  r15S256s16    fp16 D per 256 + 3-bit sub-scale per 16                              3.5
  r15s8         fp16 D per 128 + 1-bit sub-scale per 8 (d_j in {D/2, D})             3.5
  r15asym       fp16 d + fp16 offset per 128                                         3.5
  vq2           81-point 2-D codebook (Gaussian Lloyd, the 4 trits of a weight pair index it, LUT) x fp16 d/128  3.375
  vq2s32        vq2 + 4-bit sub-scale per 32                                         3.5
  vq4           6561-point 4-D codebook (8 trits per 4 weights, 52 KB LUT: an upper bound, not a kernel)   3.375
  r15raw        r15 in the model basis (no Hadamard fold): does rotation change what side info buys?
Each arm has _rtn (importance-weighted multi-start fit) and _kfac (GPTQ under the folded A + A-weighted refit of
the scales, 2 rounds, best stage kept, as screen.py's ``_codebook_arm``).

Synthetic (``--synthetic``): i.i.d. Gaussian / Laplace / Student-t(4) and a per-32 variance-heterogeneous Gaussian,
unweighted SQNR of the RTN arms, the ratio sweep of the two-plane family a t1 + b t2, an 8-state TCQ at 3 bit vs
Lloyd-Max 8 / 9 levels, and the Shannon bound.

usage:  python -m omk_qad.recipes.ktq3.grid_shape --synthetic --out DIR
        python -m omk_qad.recipes.ktq3.grid_shape --real --out DIR [--tensors ..] [--arms ..]  (bs2, screen inputs)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch

G = 128
R15 = torch.tensor([0.0, 1.0, 2.0, 3.0, 5.0])  # non-negative levels; signed table = +-R15


def log(msg: str) -> None:
    """Timestamped log line."""
    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] {msg}", flush=True)


def fp16(x: torch.Tensor) -> torch.Tensor:
    """Round to fp16 values (kept float32)."""
    return x.half().float()


def sqnr(x: torch.Tensor, q: torch.Tensor) -> float:
    """10 log10 |x|^2 / |x - q|^2."""
    return 10 * math.log10(float((x.double() ** 2).sum()) / max(float(((x - q).double() ** 2).sum()), 1e-300))


# ------------------------------------------------------------------------------------------------ formats
class Fmt:
    """A weight format: codebook (scalar table or k-D VQ), scale granularity and how scales are stored.

    sub: weights per scale; sup: weights per stored super-scale (two-level) or None (each sub-scale is fp16);
    bits: sub-scale bits (two-level); asym: an fp16 offset per sub group; vq: [K, k] codebook (None = scalar).
    """

    def __init__(self, name, bpw, sub=128, sup=None, bits=0, asym=False, vq=None, table=R15):
        """See the class docstring; ``table``: the non-negative scalar levels (ignored for VQ)."""
        self.name, self.bpw, self.sub, self.sup, self.bits, self.asym = name, bpw, sub, sup, bits, asym
        self.vq = vq
        self.k = 1 if vq is None else vq.shape[1]
        lv = table.float()
        self.lv = lv  # non-negative scalar levels
        self.signed = torch.cat([-lv.flip(0)[:-1], lv]) if lv[0] == 0 else torch.cat([-lv.flip(0), lv])
        self.span = G if sup is None else max(G, sup)  # columns per GPTQ group (params decided at its start)

    # -- nearest code (unit-scale values) of x [N, k] (k = self.k) given scale s [N]
    def nearest(self, x: torch.Tensor, s: torch.Tensor, m: torch.Tensor | None = None) -> torch.Tensor:
        """Dequantized nearest values of x [N, k] at scale s [N] (and offset m [N])."""
        s = s.clamp_min(1e-30)
        z = x if m is None else x - m[:, None]
        if self.vq is None:
            u = z / s[:, None]
            mids = (self.lv[1:] + self.lv[:-1]) / 2
            c = self.lv[torch.bucketize(u.abs(), mids)] * torch.sign(u)
        else:
            u = z / s[:, None]
            cb = self.vq
            d = (u * u).sum(1, keepdim=True) - 2 * u @ cb.T + (cb * cb).sum(1)[None]
            c = cb[d.argmin(1)]
        q = c * s[:, None]
        return q if m is None else q + m[:, None]

    def unit_codes(self, x: torch.Tensor, s: torch.Tensor, m: torch.Tensor | None = None) -> torch.Tensor:
        """Unit codes (q - m) / s of x [N, k]."""
        q = self.nearest(x, s, m)
        z = q if m is None else q - m[:, None]
        return z / s.clamp_min(1e-30)[:, None]

    # -- per (row, sub-group) least-squares scale fit of a block [R, n], weights w [n] (multi-start)
    def fit(self, x: torch.Tensor, w: torch.Tensor, iters: int = 6, starts=(0.45, 0.6, 0.75, 0.9, 1.05)):
        """-> (s [R, n/sub], m [R, n/sub] | None), unquantized."""
        rows, n = x.shape
        ns = n // self.sub
        xs = x.reshape(rows, ns, self.sub)
        ws = w.reshape(1, ns, self.sub).expand_as(xs)
        m = (ws * xs).sum(-1) / ws.sum(-1) if self.asym else None
        z = xs if m is None else xs - m[..., None]
        amax = z.abs().amax(-1).clamp_min(1e-30)
        top = float(self.lv.max()) if self.vq is None else float(self.vq.abs().max())
        best_e = torch.full(amax.shape, float("inf"))
        best_s = amax / top
        for f in starts:
            s = amax * f / top
            for _ in range(iters):
                c = self._codes_block(z, s)
                s_new = (ws * c * z).sum(-1) / (ws * c * c).sum(-1).clamp_min(1e-30)
                s = torch.where(s_new > 0, s_new, s)
            c = self._codes_block(z, s)
            e = (ws * (z - s[..., None] * c) ** 2).sum(-1)
            better = e < best_e
            best_e = torch.where(better, e, best_e)
            best_s = torch.where(better, s, best_s)
        return best_s, m

    def _codes_block(self, z: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        """Unit codes of z [R, ns, sub] at s [R, ns]."""
        rows, ns, sub = z.shape
        flat = z.reshape(-1, self.k)
        sf = s[..., None].expand(rows, ns, sub // self.k).reshape(-1)
        return self.unit_codes(flat, sf).reshape(rows, ns, sub)

    # -- store the scales in the format (fp16, or two-level fp16 super + bits-bit linear sub-scales)
    def store(self, s: torch.Tensor, m: torch.Tensor | None):
        """Quantize the scales s [R, n/sub] (and offsets) to what the format stores."""
        s = s.abs()
        if self.sup is None or self.bits == 0:
            return fp16(s), (fp16(m) if m is not None else None)
        rows, ns = s.shape
        per = self.sup // self.sub
        sb = s.reshape(rows, ns // per, per)
        lvl = 2 ** self.bits
        best = None
        for f in (1.0, 0.94, 0.88):  # super-scale = f x max sub-scale, best squared scale error
            dmax = fp16(sb.amax(-1) * f).clamp_min(1e-30)
            k = (sb / dmax[..., None] * lvl).round().clamp(1, lvl)
            q = dmax[..., None] * k / lvl
            e = ((q - sb) ** 2 / sb.clamp_min(1e-30) ** 2).sum(-1)
            best = (e, q) if best is None else (torch.minimum(best[0], e), torch.where((e < best[0])[..., None], q,
                                                                                       best[1]))
        return best[1].reshape(rows, ns), (fp16(m) if m is not None else None)

    # -- RTN of a whole [R, n] tensor, importance w [n]
    def rtn(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """Importance-weighted RTN with stored scales."""
        out = torch.empty_like(x)
        for c0 in range(0, x.shape[1], self.span):
            c1 = c0 + self.span
            s, m = self.store(*self.fit(x[:, c0:c1], w[c0:c1]))
            out[:, c0:c1] = self.apply(x[:, c0:c1], s, m)
        return out

    def apply(self, x: torch.Tensor, s: torch.Tensor, m: torch.Tensor | None) -> torch.Tensor:
        """Nearest dequantized values of a block [R, n] at the given stored params."""
        rows, n = x.shape
        ns = n // self.sub
        xs = x.reshape(rows, ns, self.sub // self.k, self.k)
        sf = s[..., None].expand(rows, ns, self.sub // self.k).reshape(-1)
        mf = None if m is None else m[..., None].expand(rows, ns, self.sub // self.k).reshape(-1)
        return self.nearest(xs.reshape(-1, self.k), sf, mf).reshape(rows, n)


# ------------------------------------------------------------------------------------------------ codebooks
def lloyd_vq(k: int, levels1d: torch.Tensor, n: int = 1_000_000, iters: int = 30, seed: int = 0) -> torch.Tensor:
    """K = 9^k point k-D codebook, Lloyd on N(0, 1)^k, init = the product of the 1-D table scaled to Gaussian MSE."""
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(n, k, generator=gen)
    t = torch.cat([-levels1d.flip(0)[:-1], levels1d])  # 9 signed levels
    s = 1.0
    for _ in range(10):  # LS scale of the 1-D table on N(0,1)
        z = torch.randn(200_000, generator=gen)
        idx = (z[:, None] / s - t).abs().argmin(1)
        s = float((t[idx] * z).sum() / (t[idx] ** 2).sum())
    grids = torch.meshgrid(*([t * s] * k), indexing="ij")
    cb = torch.stack([g.reshape(-1) for g in grids], 1)
    for _ in range(iters):
        num = torch.zeros_like(cb)
        cnt = torch.zeros(cb.shape[0])
        for c0 in range(0, n, 50_000):
            xb = x[c0:c0 + 50_000]
            d = (xb * xb).sum(1, keepdim=True) - 2 * xb @ cb.T + (cb * cb).sum(1)[None]
            i = d.argmin(1)
            num.index_add_(0, i, xb)
            cnt.index_add_(0, i, torch.ones(len(i)))
        cb = torch.where(cnt[:, None] > 0, num / cnt.clamp_min(1)[:, None], cb)
    return cb


def tcq8(x: torch.Tensor, rate: int = 3) -> torch.Tensor:
    """8-state trellis-coded quantization of the rows of x [N, n] at ``rate`` bits/sample.

    Marcellin-Fischer TCQ on the JPEG2000-part-2 trellis: a union codebook of 2^(rate+1) uniform levels in 4 cosets,
    Viterbi per row, the step searched per row. Returns the reconstruction.
    """
    nxt = [(0, 4), (0, 4), (1, 5), (1, 5), (2, 6), (2, 6), (3, 7), (3, 7)]
    sub = [(0, 2), (2, 0), (1, 3), (3, 1), (2, 0), (0, 2), (3, 1), (1, 3)]
    nl = 2 ** (rate + 1)
    idx = torch.arange(nl) - nl / 2 + 0.5  # uniform levels ..., -0.5, 0.5, ...
    cos = [idx[torch.arange(nl) % 4 == j] for j in range(4)]
    rows, n = x.shape
    best = None
    rms = x.pow(2).mean(1).sqrt()
    for f in (0.14, 0.18, 0.22, 0.26, 0.30, 0.34, 0.38):  # union-codebook step = f x rms
        step = (rms * f).clamp_min(1e-30)
        u = x / step[:, None]
        cost = torch.full((rows, 8), float("inf"))
        cost[:, 0] = 0
        back = torch.zeros(rows, n, 8, dtype=torch.long)
        val = torch.zeros(rows, n, 8)
        for t in range(n):
            nc = torch.full((rows, 8), float("inf"))
            nb = torch.zeros(rows, 8, dtype=torch.long)
            nv = torch.zeros(rows, 8)
            for s in range(8):
                for b in range(2):
                    cset = cos[sub[s][b]]
                    j = (u[:, t:t + 1] - cset).abs().argmin(1)
                    v = cset[j]
                    c = cost[:, s] + (u[:, t] - v) ** 2
                    ns = nxt[s][b]
                    better = c < nc[:, ns]
                    nc[:, ns] = torch.where(better, c, nc[:, ns])
                    nb[:, ns] = torch.where(better, torch.full_like(nb[:, ns], s), nb[:, ns])
                    nv[:, ns] = torch.where(better, v, nv[:, ns])
            cost, back[:, t], val[:, t] = nc, nb, nv
        st = cost.argmin(1)
        rec = torch.zeros(rows, n)
        for t in range(n - 1, -1, -1):
            rec[:, t] = val[torch.arange(rows), t, st]
            st = back[torch.arange(rows), t, st]
        rec = rec * step[:, None]
        e = ((rec - x) ** 2).sum(1)
        best = (e, rec) if best is None else (torch.minimum(best[0], e), torch.where((e < best[0])[:, None], rec,
                                                                                     best[1]))
    return best[1]


def lloyd_max_1d(n_levels: int, iters: int = 200) -> torch.Tensor:
    """Lloyd-Max levels for N(0, 1) (sample-based)."""
    z = torch.randn(2_000_000, generator=torch.Generator().manual_seed(1))
    t = torch.quantile(z[:500_000], (torch.arange(n_levels) + 0.5) / n_levels)
    for _ in range(iters):
        i = (z[:, None] - t).abs().argmin(1)
        t = torch.zeros(n_levels).index_add_(0, i, z) / torch.bincount(i, minlength=n_levels).clamp_min(1)
    return t


def formats(vq2: torch.Tensor | None, vq4: torch.Tensor | None) -> dict:
    """The arms' formats."""
    f = {
        "r15": Fmt("r15", 3.375),
        "r15g64": Fmt("r15g64", 3.5, sub=64),
        "r15s32": Fmt("r15s32", 3.5, sub=32, sup=128, bits=4),
        "r15s16": Fmt("r15s16", 3.5, sub=16, sup=128, bits=2),
        "r15S256s32": Fmt("r15S256s32", 3.5, sub=32, sup=256, bits=6),
        "r15S256s16": Fmt("r15S256s16", 3.5, sub=16, sup=256, bits=3),
        "r15s8": Fmt("r15s8", 3.5, sub=8, sup=128, bits=1),
        "r15asym": Fmt("r15asym", 3.5, asym=True),
        "tied": Fmt("tied", 3.375, table=torch.arange(5.0)),
        "tieds32": Fmt("tieds32", 3.5, sub=32, sup=128, bits=4, table=torch.arange(5.0)),
    }
    if vq2 is not None:
        f["vq2"] = Fmt("vq2", 3.375, vq=vq2)
        f["vq2s32"] = Fmt("vq2s32", 3.5, sub=32, sup=128, bits=4, vq=vq2)
        f["vq2S256s16"] = Fmt("vq2S256s16", 3.5, sub=16, sup=256, bits=3, vq=vq2)
    if vq4 is not None:
        f["vq4"] = Fmt("vq4", 3.375, vq=vq4)
    return f


# ------------------------------------------------------------------------------------------------ synthetic
def synthetic(out: Path) -> dict:
    """i.i.d. sources, unweighted RTN SQNR of every format + ratio sweep + TCQ / Lloyd-Max / Shannon references."""
    torch.manual_seed(0)
    rows, n = 256, 4096
    gen = torch.Generator().manual_seed(0)
    src = {
        "gauss": torch.randn(rows, n, generator=gen),
        "laplace": torch.distributions.Laplace(0.0, 1.0).sample((rows, n)),
        "student_t4": torch.distributions.StudentT(4.0).sample((rows, n)),
        # per-32 sub-block std drawn log-uniform in [0.6, 1.6]: what a non-rotated weight looks like to sub-scales
        "gauss_het32": torch.randn(rows, n, generator=gen) * torch.exp(
            torch.empty(rows, n // 32, 1).uniform_(math.log(0.6), math.log(1.6), generator=gen)).expand(
            rows, n // 32, 32).reshape(rows, n),
    }
    log("SYN building codebooks (vq2 81 pts, vq4 6561 pts)")
    vq2 = lloyd_vq(2, R15)
    vq4 = lloyd_vq(4, R15, n=600_000, iters=20)
    torch.save({"vq2": vq2, "vq4": vq4}, out / "codebooks.pt")
    fm = formats(vq2, vq4)
    res: dict = {"rtn": {}, "ratio": {}, "refs": {}}
    w1 = torch.ones(n)
    for sname, x in src.items():
        res["rtn"][sname] = {}
        for k, f in fm.items():
            xx = x if k != "vq4" else x[:64]
            res["rtn"][sname][k] = round(sqnr(xx, f.rtn(xx, w1)), 3)
            log(f"SYN {sname} {k} {res['rtn'][sname][k]:.3f} dB")
    # two-plane ratio family a t1 + b t2, b = 1: levels {0, 1, a-1, a, a+1} (a = 2 collapses to 7 levels)
    for sname in ("gauss", "laplace", "student_t4"):
        res["ratio"][sname] = {}
        for a in (1.25, 4 / 3, 1.4, 1.5, 1.6, 5 / 3, 1.8, 2.5, 3.0, 3.5):
            lv = torch.tensor(sorted({0.0, 1.0, abs(a - 1), a, a + 1}))
            f = Fmt(f"r{a:.3f}", 3.375, table=lv)
            res["ratio"][sname][f"{a:.3f}"] = round(sqnr(src[sname], f.rtn(src[sname], w1)), 3)
    # references on N(0,1) with one fp16 scale per 128 (Lloyd-Max levels, TCQ) and the bounds
    x = src["gauss"]
    for nl in (8, 9, 16):
        lm = lloyd_max_1d(nl)
        f = Fmt(f"lm{nl}", 0, table=lm[lm >= 0] if nl % 2 else lm[lm > 0])
        res["refs"][f"lloydmax{nl}_rtn"] = round(sqnr(x, f.rtn(x, w1)), 3)
    xt = x[:16].reshape(-1, G)
    res["refs"]["tcq8_3bit_rtn"] = round(sqnr(xt, tcq8(xt, 3)), 3)
    res["refs"]["shannon_3.17b"] = round(6.0206 * math.log2(9), 3)
    res["refs"]["shannon_3.25b"] = round(6.0206 * 3.25, 3)
    res["refs"]["shannon_3.0b"] = round(6.0206 * 3.0, 3)
    (out / "synthetic.json").write_text(json.dumps(res, indent=1))
    log(f"SYN_DONE {out / 'synthetic.json'}")
    return res


# ------------------------------------------------------------------------------------------------ real tensors
def gptq_fmt(t, f: Fmt, target: torch.Tensor, rounds: int = 2):
    """GPTQ (k-column chunks) under the folded A with the format's per-group params + A-weighted scale refit.

    Round 1 params come from the RTN fit of the error-updated block at its start; the refit (one scale per sub
    group; with ``asym`` an offset too) is stored in the format and fixed for the next round. Best stage by A-loss.
    """
    from omk_qad.recipes.ktq3 import screen as sc

    u, af = t.uf, t.af
    imp = t.ready.reshape(-1)
    rows, cols = target.shape
    best, hist, fixed = None, [], None
    for rnd in range(rounds):
        w = target.clone()
        q = torch.zeros_like(w)
        unit = torch.zeros_like(w)
        for s0 in range(0, cols, f.span):
            s1 = s0 + f.span
            if fixed is None:
                s, m = f.store(*f.fit(w[:, s0:s1], imp[s0:s1]))
            else:
                s, m = fixed[0][:, s0 // f.sub:s1 // f.sub], (None if fixed[1] is None else
                                                             fixed[1][:, s0 // f.sub:s1 // f.sub])
            wb = w[:, s0:s1].clone()
            err = torch.zeros(rows, f.span)
            ub = u[s0:s1, s0:s1]
            for j in range(0, f.span, f.k):
                c = wb[:, j:j + f.k]
                sj = s[:, j // f.sub]
                mj = None if m is None else m[:, j // f.sub]
                qc = f.nearest(c, sj, mj)
                q[:, s0 + j:s0 + j + f.k] = qc
                z = qc if mj is None else qc - mj[:, None]
                unit[:, s0 + j:s0 + j + f.k] = z / sj.clamp_min(1e-30)[:, None]
                e = torch.linalg.solve_triangular(ub[j:j + f.k, j:j + f.k], c - qc, upper=True, left=False)
                if j + f.k < f.span:
                    wb[:, j + f.k:] -= e @ ub[j:j + f.k, j + f.k:]
                err[:, j:j + f.k] = e
            if s1 < cols:
                w[:, s1:] -= err @ u[s0:s1, s1:]
        lq = sc.wloss(q - target, af)
        hist.append(("gptq", rnd, lq))
        if best is None or lq < best[0]:
            best = (lq, q)
        planes = [unit] + ([torch.ones_like(unit)] if f.asym else [])
        coef = refit_g(target, af, planes, f.sub)
        s_new, m_new = f.store(coef[..., 0], coef[..., 1] if f.asym else None)
        q2 = (unit.reshape(rows, -1, f.sub) * s_new[..., None]).reshape(rows, cols)
        if f.asym:
            q2 = q2 + m_new[..., None].expand(rows, cols // f.sub, f.sub).reshape(rows, cols)
        l2 = sc.wloss(q2 - target, af)
        hist.append(("refit", rnd, l2))
        if l2 < best[0]:
            best = (l2, q2)
        fixed = (s_new, m_new)
    ref = sc.wloss(target, af)
    return best[1], {"stages": [(s, r, round(sc.db(ref, x), 3)) for s, r, x in hist]}


def refit_g(target: torch.Tensor, a: torch.Tensor, planes: list[torch.Tensor], gs: int, chunk: int = 128):
    """A-weighted LS of one coefficient per (row, gs-group, plane) (screen.refit, any group size, block-sparse)."""
    rows, cols = target.shape
    ng, npl = cols // gs, len(planes)
    k = ng * npl
    ar = a.float().reshape(ng, gs, cols)
    out = torch.zeros(rows, ng, npl)
    for r0 in range(0, rows, chunk):
        r1 = min(r0 + chunk, rows)
        p = torch.stack([pl[r0:r1].reshape(r1 - r0, ng, gs) for pl in planes], 2)  # [r, ng, npl, gs]
        ba = torch.einsum("rgpi,gic->rgpc", p, ar).reshape(r1 - r0, k, cols)  # rows of B A
        pf = p.reshape(r1 - r0, k, gs)
        gid = torch.arange(k) // npl
        mm = torch.einsum("rkli,rli->rkl", ba.reshape(r1 - r0, k, ng, gs)[:, :, gid], pf)
        rhs = torch.einsum("rkc,rc->rk", ba, target[r0:r1])
        tr = mm.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-30)
        mm = mm + torch.eye(k) * (1e-7 * tr)[:, None, None]
        try:
            c = torch.linalg.solve(mm.double(), rhs.double()[..., None])[..., 0].float()
        except RuntimeError:  # MKL batched LU can refuse large batches (DLASWP parameter 6): solve row by row
            c = torch.stack([torch.linalg.lstsq(mm[i].double(), rhs[i].double()[:, None]).solution[:, 0]
                             for i in range(r1 - r0)]).float()
        out[r0:r1] = c.reshape(r1 - r0, ng, npl)
    return out



def real(a) -> None:
    """The new arms on the screen's tensors (folded, K-FAC GPTQ), scored with screen.score."""
    from omk_qad.recipes.ktq3 import screen as sc

    torch.set_num_threads(a.threads)
    out = Path(a.out)
    (out / "tensors").mkdir(parents=True, exist_ok=True)
    arms = a.arms.split(",")
    cbp = Path(a.codebooks)
    if cbp.exists():
        cb = torch.load(cbp)
    elif any(x.startswith("vq") for x in arms):
        cb = {"vq2": lloyd_vq(2, R15), "vq4": lloyd_vq(4, R15, n=600_000, iters=20)}
        torch.save(cb, cbp)
    else:
        cb = {"vq2": None, "vq4": None}
    fm = formats(cb["vq2"], cb["vq4"])
    inp = sc.Inputs(a)
    want = [x for x in sc.DEFAULT_SET if a.tensors == "all" or x[0] in a.tensors.split(",")]
    log(f"GS_START tensors {len(want)} arms {arms}")
    for tag, layer, stem, which in want:
        fp = out / "tensors" / f"{tag}.json"
        rec = json.loads(fp.read_text()) if fp.exists() else {"arms": {}}
        todo = [x for x in arms if x not in rec["arms"]]
        if not todo:
            continue
        t = sc.Tensor(inp, tag, layer, stem, which, a.damp)
        rec["meta"] = t.meta
        imp_m = t.m.clamp_min(1e-3 * float(t.m.mean()))
        for arm in todo:
            if (out / "control").exists() and (out / "control").read_text().strip() == "drain":
                log("GS_DRAINED")
                sys.exit(75)
            t1 = time.time()
            name, meth = arm.rsplit("_", 1)
            try:
                if name.endswith("raw"):  # model basis, imatrix-weighted, RTN only
                    f = fm[name[:-3]]
                    q, info = f.rtn(t.w0, imp_m), {}
                else:
                    f = fm[name]
                    if meth == "rtn":
                        qf, info = f.rtn(t.wf, t.ready.reshape(-1)), {}
                    else:
                        qf, info = gptq_fmt(t, f, t.wf)
                    q = t.unfold(qf)
                res = sc.score(q, t.w0, t.ctx)
                res.update(info, bpw=f.bpw)
            except Exception as ex:
                import traceback

                traceback.print_exc()
                res = {"error": f"{type(ex).__name__}: {ex}"}
            res["seconds"] = round(time.time() - t1, 1)
            rec["arms"][arm] = res
            tmp = fp.with_suffix(".tmp")
            tmp.write_text(json.dumps(rec, indent=1))
            os.replace(tmp, fp)
            log(f"GS_ARM {tag} {arm} " + " ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}"
                                                  for k, v in res.items() if k in ("wsqnr_db", "out_db", "kfac_db",
                                                                                    "seconds", "error")))
        del t
    summarize(out, arms)


def summarize(out: Path, arms: list[str]) -> None:
    """Median kfac / wSQNR per arm, and per-tensor kfac dB."""
    import numpy as np

    recs = {p.stem: json.loads(p.read_text()) for p in sorted((out / "tensors").glob("*.json"))}
    lines = ["| arm | bpw | median kfac dB | mean | median wSQNR | n |", "|---|---|---|---|---|---|"]
    rows = []
    for arm in arms:
        ok = [r["arms"][arm] for r in recs.values() if arm in r["arms"] and "error" not in r["arms"][arm]]
        if not ok:
            continue
        kd = [v["kfac_db"] for v in ok]
        rows.append((arm, ok[0]["bpw"], float(np.median(kd)), float(np.mean(kd)),
                     float(np.median([v["wsqnr_db"] for v in ok])), len(ok)))
    lines.extend(f"| {r[0]} | {r[1]} | {r[2]:.2f} | {r[3]:.2f} | {r[4]:.2f} | {r[5]} |"
                 for r in sorted(rows, key=lambda r: -r[2]))
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    log("GS_SUMMARY\n" + "\n".join(lines))


def main(argv=None) -> None:
    """CLI."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--codebooks", default="", help="codebooks.pt (default <out>/codebooks.pt)")
    ap.add_argument("--arms", default="r15_kfac,r15g64_kfac,r15s32_kfac,r15s16_kfac,r15S256s32_kfac,r15asym_kfac,"
                                      "vq2_kfac,vq2s32_kfac,r15_rtn,r15s32_rtn,r15raw_rtn,r15s32raw_rtn,vq4_kfac")
    ap.add_argument("--tensors", default="all")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--damp", type=float, default=0.01)
    # screen.Inputs paths (bs2 defaults, as screen.py)
    ap.add_argument("--model", default="/mnt/sdc/ml/qwen4/release/Qwen4-27B-A3B-Coder")
    ap.add_argument("--imatrix", default="/mnt/sdc/ml/qwen4/ternary_v2/cache_27b_razor/imatrix.gguf")
    ap.add_argument("--factors", default="/mnt/sdc/ml/qwen4/ternary_v2/kfac/factors_seqa_full")
    ap.add_argument("--layout", default="/mnt/sdc/ml/qwen4/ternary_v2/layout/layout_v2_experts_ptq1_mtp.pt")
    ap.add_argument("--seeds", default="/mnt/sdc/ml/qwen4/ternary_v2/seeds")
    ap.add_argument("--llama-cpp", default="/mnt/sdc/ml/llama.cpp-b12386")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    a.codebooks = a.codebooks or str(out / "codebooks.pt")
    torch.set_num_threads(a.threads)
    if a.synthetic:
        synthetic(out)
    if a.real:
        real(a)


if __name__ == "__main__":
    main()
