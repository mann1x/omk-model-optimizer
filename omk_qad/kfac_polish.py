# SPDX-License-Identifier: Apache-2.0
"""Exact local search on a ternary (PTQ1_0 / PQ2_0 ternary) rounding under the K-FAC quadratic (bm-935, 2027-01-01).

For one expert matrix in the folded basis, with Q = t ⊙ d (trits t in {-1, 0, +1}, one fp16 scale d per 128-column
group of a row) and Δ = Q - W0, the objective of :mod:`omk_qad.kfac_round` is

    L(Δ) = ½ tr(Δ A Δᵀ G)          (A = E[x xᵀ] folded [C, C], G = the output Fisher, [R, R] or diagonal [R])

This module searches the three kinds of single move that keep a group's trit count (the trainer's ``top:K`` keeps K
non-zeros per group, so every seed it can load has that count) and are therefore representable by a latent:

  * FLIP   one non-zero trit changes sign                    δ = -2 t d            at (r, c)
  * SWAP   one non-zero trit becomes 0 and one 0 becomes ±1   δ_i = -t_i d, δ_j = s d in the same (r, group)
  * SCALE  the group's d moves to its exact 1-D optimum (fp16)  Δ_group += ε t_group

The exact change of L for a move (gradient R = G Δ A):

    single δ at (r, c):            δ R_rc + ½ δ² G_rr A_cc
    pair (r, i), (r, j):           the two singles + δ_i δ_j G_rr A_ij
    scale ε on group (r, g):       ε (R_r,g · t_g) + ½ ε² G_rr (t_gᵀ A_gg t_g)

Each sweep takes every (row, group)'s best improving move (the most negative exact change), applies them together,
and recomputes L exactly; if the joint step does not lower L (moves of different rows interact through the
off-diagonal of G, of different groups through A), only the better half of the moves is kept, down to one. The
search stops when no single move lowers L by more than ``tol`` x L: that end state is the certificate -- ZERO
improving flips, swaps or scale steps remain -- reported as ``remaining_best_gain`` (the most negative single-move
change left, >= -tol x L).

``free_count`` (bm-935, 2027-01-02) adds two single moves that change the group's trit count:

  * DROP   one non-zero trit becomes 0                       δ = -t d              at (r, c)
  * ADD    one zero becomes ±1                               δ = s d               at (r, c)

PTQ1_0 packs any count; such a latent is served by ``ternarize(opt)`` (its prefix rule keeps exactly the ±d entries),
not by ``top:K``.

The result is returned as a latent that the trainer's ``ternarize(top:K)`` encodes to exactly these trits and fp16
scales (non-zeros at ±d, zeros at 0), so ``seed_latents`` serves it bit for bit; the caller re-encodes and checks.
"""

from __future__ import annotations

import torch

from .ternary import G as TG


def _loss(delta: torch.Tensor, a: torch.Tensor, g: torch.Tensor) -> float:
    """½ tr(Δ A Δᵀ G) in float64 (the accept test compares losses that differ by ~1e-7 of L)."""
    delta, a, g = delta.double(), a.double(), g.double()
    da = delta @ a
    if g.dim() == 2:
        return 0.5 * float((da * (g @ delta)).sum())
    return 0.5 * float((da * delta * g[:, None]).sum())


def _grad(delta: torch.Tensor, a: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """G Δ A in float64.

    Single-move gains are ~1e-4 of L, the size of a float32 gradient's rounding (on the 27B layer 0 only 10 of ~3000
    'compatible' moves per sweep survived the exact joint check).
    """
    delta, a, g = delta.double(), a.double(), g.double()
    da = delta @ a
    return g @ da if g.dim() == 2 else da * g[:, None]


@torch.no_grad()
def polish(w0: torch.Tensor, t: torch.Tensor, d: torch.Tensor, a: torch.Tensor, g: torch.Tensor,
           max_sweeps: int = 300, tol: float = 1e-6, free_count: bool = False) -> dict:
    """Local search from trits ``t`` [R, C] (int8) and scales ``d`` [R, C/128] (fp16 values, float32).

    Returns {t, d, latent (float32, encodes to t/d), loss0, loss, sweeps, moves {flip, swap, scale},
    remaining_best_gain, certified}.
    """
    dev = w0.device
    R, C = w0.shape  # noqa: N806
    ng = C // TG
    w0, a, g = w0.float(), a.float(), g.float()
    t = t.to(dev).to(torch.int8).clone()
    d = d.to(dev).float().clone()
    gd = g.diagonal() if g.dim() == 2 else g  # [R]
    ad = a.diagonal()  # [C]
    ablk = torch.stack([a[k * TG:(k + 1) * TG, k * TG:(k + 1) * TG] for k in range(ng)])  # [ng, 128, 128]
    ablk64 = ablk.double()
    inf = float("inf")

    def q_of(tt, dd):
        return (tt.float().view(R, ng, TG) * dd[..., None]).view(R, C)

    delta = q_of(t, d) - w0
    loss0 = loss = _loss(delta, a, g)
    moves = {"flip": 0, "swap": 0, "scale": 0, "drop": 0, "add": 0}
    prof = {"cand": 0, "kept": 0, "applied": 0}
    best_left = 0.0
    sweeps = 0
    for sweeps in range(1, max_sweeps + 1):
        r3 = _grad(delta, a, g).view(R, ng, TG)
        tf = t.double().view(R, ng, TG)
        dd = d.double()[..., None]  # [R, ng, 1]
        gr = gd.double()[:, None, None]
        a3 = ad.double().view(ng, TG)[None]  # [1, ng, 128]
        nz = tf != 0
        # FLIP: best per (r, g)
        dl = -2.0 * tf * dd
        flip = torch.where(nz, dl * r3 + 0.5 * dl.square() * gr * a3, torch.full_like(dl, inf))
        fbest, fidx = flip.min(-1)  # [R, ng]
        # SWAP: out i (non-zero), in j (zero, sign s): best per (r, g)
        di = -tf * dd
        gi = torch.where(nz, di * r3 + 0.5 * di.square() * gr * a3, torch.full_like(di, inf))
        sbest = torch.full((R, ng), inf, device=dev, dtype=torch.float64)
        s_i = torch.zeros(R, ng, dtype=torch.long, device=dev)
        s_j = torch.zeros_like(s_i)
        s_s = torch.zeros_like(s_i)
        for si, s in enumerate((1.0, -1.0)):
            for r0 in range(0, R, 128):  # row chunks: [128, ng, 128, 128] pair tensors
                r1 = min(r0 + 128, R)
                dj = s * dd[r0:r1].expand(r1 - r0, ng, TG)
                gj = torch.where(~nz[r0:r1], dj * r3[r0:r1] + 0.5 * dj.square() * gr[r0:r1] * a3,
                                 torch.full_like(dj, inf))
                pair = (gi[r0:r1, :, :, None] + gj[:, :, None, :]
                        + (di[r0:r1, :, :, None] * dj[:, :, None, :]) * gr[r0:r1, :, :, None] * ablk64[None])
                pb, pix = pair.view(r1 - r0, ng, -1).min(-1)
                better = pb < sbest[r0:r1]
                sbest[r0:r1] = torch.where(better, pb, sbest[r0:r1])
                s_i[r0:r1] = torch.where(better, pix // TG, s_i[r0:r1])
                s_j[r0:r1] = torch.where(better, pix % TG, s_j[r0:r1])
                s_s[r0:r1] = torch.where(better, torch.full_like(pix, si), s_s[r0:r1])
                del pair
        # SCALE: exact 1-D optimum per (r, g), rounded to fp16
        num = (r3 * tf).sum(-1)  # [R, ng]
        den = gd.double()[:, None] * torch.einsum("rgi,gij,rgj->rg", tf, ablk64, tf)
        eps = torch.where(den > 0, -num / den.clamp_min(1e-30), torch.zeros_like(num))
        dnew = (d.double() + eps).half().float()
        eps = dnew.double() - d.double()
        cgain = torch.where((eps != 0) & (dnew > 0), eps * num + 0.5 * eps.square() * den, torch.full_like(num, inf))
        kinds = [fbest, sbest, cgain]
        didx = aidx = asgn = None
        if free_count:  # DROP (the single "out" gain gi) and ADD (the single "in" gain of either sign)
            dbest, didx = gi.min(-1)
            ga = torch.stack([torch.where(~nz, dj_ * r3 + 0.5 * dj_.square() * gr * a3, torch.full_like(r3, inf))
                              for dj_ in (dd.expand_as(r3), -dd.expand_as(r3))], -1)  # [R, ng, 128, 2]
            abest, aflat = ga.view(R, ng, -1).min(-1)
            aidx, asgn = aflat // 2, aflat % 2
            kinds += [dbest, abest]
        gain, kind = torch.stack(kinds, -1).min(-1)  # [R, ng]
        best_left = float(gain.min())
        thr = -tol * max(loss, 1e-30)
        if not best_left < thr:
            break
        cand = torch.nonzero(gain < thr)  # [n, 2] (r, g)
        cand = cand[torch.argsort(gain[cand[:, 0], cand[:, 1]])]
        prof["cand"] += len(cand)
        cand = _compatible(cand, gain, kind, fidx, s_i, s_j, s_s, tf, d, eps, a, g, gd, extra=(didx, aidx, asgn))
        prof["kept"] += len(cand)
        take = len(cand)
        while take >= 1:
            rr, gg = cand[:take, 0], cand[:take, 1]
            kk = kind[rr, gg]
            t2, d2 = t.clone(), d.clone()
            t2v = t2.view(R, ng, TG)
            m = kk == 0
            if m.any():
                cc = fidx[rr[m], gg[m]]
                t2v[rr[m], gg[m], cc] = -t2v[rr[m], gg[m], cc]
            m = kk == 1
            if m.any():
                r_, g_ = rr[m], gg[m]
                t2v[r_, g_, s_i[r_, g_]] = 0
                t2v[r_, g_, s_j[r_, g_]] = torch.where(s_s[r_, g_] == 0, 1, -1).to(torch.int8)
            m = kk == 2
            if m.any():
                d2[rr[m], gg[m]] = dnew[rr[m], gg[m]]
            m = kk == 3
            if m.any():
                t2v[rr[m], gg[m], didx[rr[m], gg[m]]] = 0
            m = kk == 4
            if m.any():
                t2v[rr[m], gg[m], aidx[rr[m], gg[m]]] = torch.where(asgn[rr[m], gg[m]] == 0, 1, -1).to(torch.int8)
            delta2 = q_of(t2, d2) - w0
            l2 = _loss(delta2, a, g)
            if l2 < loss:
                for k, nm in enumerate(("flip", "swap", "scale", "drop", "add")):
                    moves[nm] += int((kk == k).sum())
                t, d, delta, loss = t2, d2, delta2, l2
                prof["applied"] += take
                break
            take //= 2
        else:
            break  # not even the single best move lowers L when applied: the numerical floor
    latent = q_of(t, d)
    return {"t": t, "d": d, "latent": latent, "loss0": loss0, "loss": loss, "sweeps": sweeps, "moves": moves,
            "remaining_best_gain": best_left, "profile": prof, "certified": not best_left < -tol * max(loss, 1e-30)}


def _compatible(cand, gain, kind, fidx, s_i, s_j, s_s, tf, d, eps, a, g, gd, iters: int = 200, extra=None):
    """Keep the candidates whose gain stays negative with the exact interaction of the better-ranked kept ones.

    Candidates are sorted best first. Move m changes entries (r, c) by δ; two moves interact by
    Σ δ δ' G[r, r'] A[c, c'] (a scale move touches its whole group: δ = ε t). Removal-only fixed point.
    """
    n = len(cand)
    if n <= 1:
        return cand
    dev = cand.device
    rr, gg = cand[:, 0], cand[:, 1]
    kk = kind[rr, gg]
    idx_m, idx_r, idx_c, val = [], [], [], []
    ar = torch.arange(n, device=dev)
    m = kk == 0
    if m.any():
        c = gg[m] * TG + fidx[rr[m], gg[m]]
        idx_m.append(ar[m]), idx_r.append(rr[m]), idx_c.append(c)
        val.append(-2.0 * tf[rr[m], gg[m], fidx[rr[m], gg[m]]] * d[rr[m], gg[m]])
    m = kk == 1
    if m.any():
        r_, g_ = rr[m], gg[m]
        ci, cj = g_ * TG + s_i[r_, g_], g_ * TG + s_j[r_, g_]
        idx_m += [ar[m], ar[m]]
        idx_r += [r_, r_]
        idx_c += [ci, cj]
        val += [-tf[r_, g_, s_i[r_, g_]] * d[r_, g_], torch.where(s_s[r_, g_] == 0, 1.0, -1.0) * d[r_, g_]]
    m = kk == 2
    if m.any():  # a scale step: every non-zero trit of the group moves by ε t
        r_, g_ = rr[m], gg[m]
        tt = tf[r_, g_]  # [k, 128]
        k_, j_ = torch.nonzero(tt, as_tuple=True)
        idx_m.append(ar[m][k_]), idx_r.append(r_[k_]), idx_c.append(g_[k_] * TG + j_)
        val.append(eps[r_[k_], g_[k_]] * tt[k_, j_])
    didx, aidx, asgn = extra if extra is not None else (None, None, None)
    m = kk == 3  # DROP: one entry, -t d
    if m.any():
        r_, g_ = rr[m], gg[m]
        c_ = didx[r_, g_]
        idx_m.append(ar[m]), idx_r.append(r_), idx_c.append(g_ * TG + c_)
        val.append(-tf[r_, g_, c_] * d[r_, g_])
    m = kk == 4  # ADD: one entry, s d
    if m.any():
        r_, g_ = rr[m], gg[m]
        idx_m.append(ar[m]), idx_r.append(r_), idx_c.append(g_ * TG + aidx[r_, g_])
        val.append(torch.where(asgn[r_, g_] == 0, 1.0, -1.0).double() * d[r_, g_])
    im, ir, ic, v = torch.cat(idx_m), torch.cat(idx_r), torch.cat(idx_c), torch.cat(val).double()
    order = torch.argsort(im, stable=True)  # entries were grouped by move KIND: order them by move rank
    im, ir, ic, v = im[order], ir[order], ic[order], v[order]
    if len(v) > 24000:  # the [E, E] float64 interaction matrix: keep it under ~4.6 GB
        keep = im < int(im[24000])
        im, ir, ic, v = im[keep], ir[keep], ic[keep], v[keep]
        n = int(im.max()) + 1
        cand = cand[:n]
    if g.dim() == 2:
        gsub = g[ir][:, ir]
    else:  # diagonal G: only entries of the same row interact
        gsub = (ir[:, None] == ir[None, :]).float() * gd[ir][:, None]
    kx = ((v[:, None] * v[None, :]) * gsub.double() * a[ic][:, ic].double())
    mm = torch.zeros(n, len(v), device=dev, dtype=torch.float64).index_add_(0, im, kx)  # rows summed per move
    mm = torch.zeros(n, n, device=dev, dtype=torch.float64).index_add_(1, im, mm)  # [n, n] move-move interactions
    mm.fill_diagonal_(0.0)
    low = torch.tril(mm, -1)  # interaction with better-ranked moves
    gv = gain[rr[:n], gg[:n]]
    keep = torch.ones(n, dtype=torch.bool, device=dev)
    for _ in range(iters):  # removal only, to a fixed point: then every kept move has gain + its interaction with the
        new = keep & ((gv + low @ keep.double()) < 0)  # better-ranked kept ones < 0, and their sum (the exact joint
        if torch.equal(new, keep):  # change of L: singles + pairwise terms) is negative
            break
        keep = new
    keep[0] = True  # the best single move is always a valid step
    return cand[:n][keep]
