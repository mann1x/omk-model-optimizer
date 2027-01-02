# SPDX-License-Identifier: Apache-2.0
"""Batched CUDA exact local search of ternary roundings under the K-FAC quadratic (bm-935, 2027-01-01).

The same search and the same certificate as :func:`omk_qad.kfac_polish.polish` (FLIP / count-keeping SWAP / fp16
SCALE moves, scored by their exact change of L = ½ tr(Δ A Δᵀ G)), for all experts of a stem at once:

* ``kernels/polish.cu::best_move`` -- the best move of every (expert, row, 128-group) in one kernel, the group's
  diagonal block of A in shared memory (no [R, groups, 128, 128] pair tensors);
* the interactions of the top ``k_cand`` candidates of each expert, I[m, m'] = G[r_m, r_m'] u_mᵀ A u_m'
  (u = the move's change of the row, dense over the columns), by two batched matmuls;
* ``kernels/polish.cu::greedy_accept`` -- candidates best first, accepted while gain + interaction with the accepted
  ones < 0: the accepted set lowers L by exactly the sum (singles + pairwise terms of a quadratic).

Precision: the search runs in float32 (TF32 off); every ``check_every`` sweeps the exact float64 L of every expert is
recomputed, and an expert whose L went up is rolled back to its last checked state and finished in float64. After
the float32 phase the certificate is computed in float64 (gradient, best-move scan); experts that still have an
improving single move beyond ``tol`` x L run float64 sweeps (same kernels, T = double) until none is left or
``tail_sweeps`` runs out. ``certified`` = no single move lowers L by more than ``tol`` x L, in float64.

``free_count`` (bm-935, 2027-01-02) adds DROP (a non-zero trit -> 0) and ADD (a zero -> ±1) to the moves: the group's
trit count is searched too (PTQ1_0 packs any count; the trainer serves such a latent with ``--ternary-method opt``,
whose prefix rule keeps exactly the ±d entries). Without it the count is kept, as before.
"""

from __future__ import annotations

import time
from pathlib import Path

import torch

from .ternary import G as TG

_EXT = {}
NKIND = 5  # move kinds: flip, swap, scale, drop, add (drop / add only with free_count)


def _ext():
    if "m" not in _EXT:
        from modelopt.torch.utils.cpp_extension import load_cpp_extension

        here = Path(__file__).parent / "kernels"
        _EXT["m"] = load_cpp_extension(
            name="omk_cuda_ext_kfac_polish4",
            sources=[here / "polish.cpp", here / "polish.cu"],
            cuda_version_specifiers=">=11.8",
            fail_msg="omk_qad K-FAC polish CUDA kernels are unavailable (kfac_polish.polish is the torch path).",
            extra_cuda_cflags=["-O3", "--fmad=false"],
            raise_if_failed=True,
        )
    return _EXT["m"]


def _q(t: torch.Tensor, d: torch.Tensor, dtype=torch.float32) -> torch.Tensor:
    e, r, c = t.shape
    return (t.to(dtype).view(e, r, c // TG, TG) * d.to(dtype)[..., None]).view(e, r, c)


def _delta(t, d, w0, dtype=torch.float64):
    """Δ = t d - W0 formed in ``dtype`` (float64 for L and the certificate: no float32 rounding of Δ)."""
    return _q(t, d, dtype) - w0.to(dtype)


def _loss64(t, d, w0, a: torch.Tensor, g: torch.Tensor, chunk: int = 16) -> torch.Tensor:
    """½ tr(Δ A Δᵀ G) per expert, float64 [E], Δ formed in float64."""
    out = []
    for s in range(0, w0.shape[0], chunk):
        dl = _delta(t[s:s + chunk], d[s:s + chunk], w0[s:s + chunk])
        aa, gg = a[s:s + chunk].double(), g[s:s + chunk].double()
        da = torch.bmm(dl, aa)
        gdl = torch.bmm(gg, dl) if gg.dim() == 3 else dl * gg[..., None]
        out.append(0.5 * (da * gdl).sum((1, 2)))
    return torch.cat(out)


def psd_project(m: torch.Tensor, floor: float = 1e-6, chunk: int = 8) -> tuple[torch.Tensor, int]:
    """Symmetric PSD version of each [n, n] matrix of ``m`` [E, n, n]; returns (matrices, how many were rebuilt).

    Eigenvalues below ``floor`` x λ_max are raised to it (only such matrices are rebuilt). The stored K-FAC factors
    are fp16: some experts' A / G have small negative eigenvalues (measured to -2e-5 λ_max, up to ~600 of them) along
    which the exact search would 'lower' a quadratic that is no longer a loss.
    """
    out = m.clone()
    fixed = 0
    for s in range(0, m.shape[0], chunk):
        x = 0.5 * (m[s:s + chunk] + m[s:s + chunk].transpose(1, 2)).double()
        ev, vec = torch.linalg.eigh(x)
        lo = floor * ev[:, -1:].clamp_min(0)
        need = (ev[:, :1] < lo).flatten()
        if bool(need.any()):
            ev2 = torch.maximum(ev, lo)
            rb = (vec * ev2[:, None, :]) @ vec.transpose(1, 2)
            out[s:s + chunk][need] = rb[need].to(m.dtype)
            fixed += int(need.sum())
    return out, fixed


def _grad(delta: torch.Tensor, a: torch.Tensor, g: torch.Tensor, dtype, chunk: int = 32) -> torch.Tensor:
    """R = G Δ A in ``dtype`` [E, R, C]."""
    out = torch.empty(delta.shape, dtype=dtype, device=delta.device)
    for s in range(0, delta.shape[0], chunk):
        da = torch.bmm(delta[s:s + chunk].to(dtype), a[s:s + chunk].to(dtype))
        gg = g[s:s + chunk].to(dtype)
        out[s:s + chunk] = torch.bmm(gg, da) if gg.dim() == 3 else da * gg[..., None]
    return out


def _sweep(t, d, w0, a, g, gd, grad, loss, thr_rel, dtype, k_cand, rpb, rounds=1, free_count=False):
    """One sweep on all experts given: apply the accepted moves to t / d and their exact change to ``grad`` in place.

    ``grad`` = G Δ A in ``dtype`` at the current t / d; the update adds G[:, r_m] ⊗ (u_m A) of every accepted move
    (the same u_m A the interactions used). Returns (predicted ΔL [E], move counts [E, 3], best single gain [E] before
    the sweep, candidates [E], accepted [E]); move kinds 0 flip, 1 swap, 2 scale, 3 drop, 4 add.
    """
    ext = _ext()
    E, R, C = w0.shape  # noqa: N806
    ng = C // TG
    dev = w0.device
    gain, code, dnew = ext.best_move(grad, t, d, gd.to(dtype).contiguous(), a, rpb, free_count)
    flat = gain.view(E, -1)
    best = flat.min(1).values
    thr = (-thr_rel * loss).to(dtype)[:, None]
    flat = torch.where(flat < thr, flat, torch.full_like(flat, float("inf")))
    k = min(k_cand, flat.shape[1])
    vals, idx = torch.topk(flat, k, dim=1, largest=False, sorted=True)
    valid = torch.isfinite(vals)
    ncand = valid.sum(1)
    if not bool(valid.any()):
        z = torch.zeros(E, dtype=torch.long, device=dev)
        cnt0 = torch.zeros(E, NKIND, dtype=torch.long, device=dev)
        return torch.zeros(E, dtype=torch.float64, device=dev), cnt0, best, z, z
    r, gg = idx // ng, idx % ng
    ei = torch.arange(E, device=dev)[:, None].expand(E, k)
    cd = code.view(E, -1).gather(1, idx)
    kind = torch.where(valid, cd & 7, torch.full_like(cd, 7))
    ii, jj, ss = (cd >> 3) & 127, (cd >> 10) & 127, (cd >> 17) & 1
    dd = d[ei, r, gg].to(dtype)
    tv = t.view(E, R, ng, TG)
    # u_m: the move's change of its row (dense over the C columns)
    u = torch.zeros(E, k, C, dtype=dtype, device=dev)
    uv = u.view(E, k, ng, TG)
    mi = torch.arange(k, device=dev)[None].expand(E, k)
    ti = tv[ei, r, gg, ii].to(dtype)
    m = kind == 0
    uv[ei[m], mi[m], gg[m], ii[m]] = -2.0 * ti[m] * dd[m]
    m = kind == 1
    uv[ei[m], mi[m], gg[m], ii[m]] = -ti[m] * dd[m]
    uv[ei[m], mi[m], gg[m], jj[m]] = (1.0 - 2.0 * ss[m].to(dtype)) * dd[m]
    m = kind == 2
    eps = dnew[ei, r, gg].to(dtype) - dd
    uv[ei[m], mi[m], gg[m]] = eps[m][:, None] * tv[ei[m], r[m], gg[m]].to(dtype)
    m = kind == 3  # DROP
    uv[ei[m], mi[m], gg[m], ii[m]] = -ti[m] * dd[m]
    m = kind == 4  # ADD (sign in ss)
    uv[ei[m], mi[m], gg[m], ii[m]] = (1.0 - 2.0 * ss[m].to(dtype)) * dd[m]
    ua = torch.bmm(u, a.to(dtype) if dtype != torch.float32 else a)
    p = torch.bmm(ua, u.transpose(1, 2))
    del u
    if g.dim() == 3:  # G[r_m, r_m'] by two gathers ([E, k, R] then [E, k, k])
        grow = g.gather(1, r[:, :, None].expand(E, k, R))
        p.mul_(grow.gather(2, r[:, None, :].expand(E, k, k)).to(dtype))
        del grow
    else:
        p.mul_((r[:, :, None] == r[:, None, :]).to(dtype) * gd[ei, r].to(dtype)[:, :, None])
    p.diagonal(dim1=1, dim2=2).zero_()
    acc, pred = ext.greedy_accept(vals.contiguous(), p.contiguous())
    acc &= valid
    # further rounds on the same candidates (exact): each candidate is one move of its own (row, group), the accepted
    # ones change only their own groups, so every remaining u_m is unchanged and its gain after the accepted set S is
    # g_m + Σ_{s∈S} I[m, s]; a greedy round on the remaining ones (re-sorted) adds its own exact ΔL.
    cur = vals.clone()
    new = acc.clone()
    for _ in range(rounds - 1):
        if not bool(new.any()):
            break
        cur = cur + torch.bmm(p, new.to(dtype)[:, :, None])[:, :, 0]
        cur = torch.where(acc | ~valid, torch.full_like(cur, float("inf")), cur)
        cur = torch.where(cur < thr, cur, torch.full_like(cur, float("inf")))
        v2, o2 = torch.sort(cur, dim=1)
        if not bool(torch.isfinite(v2).any()):
            break
        p2 = p.gather(1, o2[:, :, None].expand(E, k, k)).gather(2, o2[:, None, :].expand(E, k, k))
        a2, pr2 = ext.greedy_accept(v2.contiguous(), p2.contiguous())
        del p2
        a2 &= torch.isfinite(v2)
        new = torch.zeros_like(acc).scatter_(1, o2, a2)
        acc |= new
        pred = pred + pr2
    del p
    # the gradient's exact change: Σ_accepted G[:, r_m] ⊗ (u_m A) (accepted moves compacted first)
    na = acc.sum(1)
    nm = int(na.max())
    if nm:
        order = torch.argsort(acc.to(torch.int8), dim=1, descending=True, stable=True)[:, :nm]
        live = acc.gather(1, order).to(dtype)[:, :, None]
        ua_s = ua.gather(1, order[:, :, None].expand(E, nm, C)) * live
        r_s = r.gather(1, order)
        if g.dim() == 3:
            gcol = g.gather(2, r_s[:, None, :].expand(E, R, nm)).to(dtype)
            grad.add_(torch.bmm(gcol, ua_s))
            del gcol
        else:
            grad.scatter_add_(1, r_s[:, :, None].expand(E, nm, C), gd.to(dtype).gather(1, r_s)[:, :, None] * ua_s)
        del ua_s
    del ua
    # apply (one move per (r, g): the accepted moves touch disjoint row-groups)
    cnt = torch.stack([(acc & (kind == q)).sum(1) for q in range(NKIND)], 1)
    m = acc & (kind == 0)
    tv[ei[m], r[m], gg[m], ii[m]] = -tv[ei[m], r[m], gg[m], ii[m]]
    m = acc & (kind == 1)
    tv[ei[m], r[m], gg[m], ii[m]] = 0
    tv[ei[m], r[m], gg[m], jj[m]] = (1 - 2 * ss[m]).to(torch.int8)
    m = acc & (kind == 2)
    d[ei[m], r[m], gg[m]] = dnew[ei[m], r[m], gg[m]]
    m = acc & (kind == 3)
    tv[ei[m], r[m], gg[m], ii[m]] = 0
    m = acc & (kind == 4)
    tv[ei[m], r[m], gg[m], ii[m]] = (1 - 2 * ss[m]).to(torch.int8)
    return pred.double(), cnt, best.double(), ncand, na


@torch.no_grad()
def polish_batched(w0: torch.Tensor, t: torch.Tensor, d: torch.Tensor, a: torch.Tensor, g: torch.Tensor,
                   max_sweeps: int = 2000, tol: float = 1e-6, k_cand: int = 512, check_every: int = 25,
                   tail_sweeps: int = 300, rpb: int = 64, psd: float = 1e-6, rounds: int = 1,
                   log=None, free_count: bool = False) -> dict:
    """Polish experts [E, R, C] in the folded basis.

    w0 float32, t int8, d [E, R, C/128] (fp16 values), a [E, C, C], g [E, R, R] or [E, R]. Returns {t, d, latent,
    loss0, loss, certified, best_gain (float64 certificate), moves [E, 5] (flip, swap, scale, drop, add), sweeps32,
    sweeps64, rolled_back, seconds, psd_fixed [A, G], a, g (the factors searched: PSD-projected when ``psd`` > 0;
    L, loss0 and the certificate are under them)}.
    """
    t0 = time.time()
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        dev = w0.device
        E = w0.shape[0]  # noqa: N806
        w0 = w0.float().contiguous()
        a = a.float().contiguous()
        g = g.float().contiguous()
        t = t.to(dev, torch.int8).contiguous().clone()
        d = d.to(dev).float().contiguous().clone()
        psd_fixed = [0, 0]
        if psd > 0:  # the search needs a convex quadratic: fp16-stored factors can have small negative eigenvalues
            a, psd_fixed[0] = psd_project(a, psd)
            if g.dim() == 3:
                g, psd_fixed[1] = psd_project(g, psd)
            else:
                psd_fixed[1] = int((g < 0).any(1).sum())
                g = g.clamp_min(0)
        gd = g.diagonal(dim1=1, dim2=2).contiguous() if g.dim() == 3 else g
        loss0 = _loss64(t, d, w0, a, g)
        loss = loss0.clone()
        moves = torch.zeros(E, NKIND, dtype=torch.long, device=dev)
        active = torch.ones(E, dtype=torch.bool, device=dev)
        ck = (t.clone(), d.clone(), loss.clone(), moves.clone())
        rolled = torch.zeros(E, dtype=torch.bool, device=dev)
        s32 = 0
        stat = {"cand": 0, "accepted": 0}
        grad = _grad(_delta(t, d, w0, torch.float32), a, g, torch.float32)
        for s32 in range(1, max_sweeps + 1):
            ix = torch.nonzero(active).flatten()
            if len(ix) == 0:
                break
            alln = len(ix) == E
            sub = [x if alln else x[ix].contiguous() for x in (t, d, w0, a, g, gd, grad)]
            pred, cnt, _, nc, na = _sweep(*sub, loss[ix], tol, torch.float32, k_cand, rpb, rounds,
                                          free_count)
            if not alln:
                t[ix], d[ix], grad[ix] = sub[0], sub[1], sub[6]
            loss[ix] += pred
            moves[ix] += cnt
            stat["cand"] += int(nc.sum())
            stat["accepted"] += int(na.sum())
            done = nc == 0
            if s32 % check_every == 0 or bool(done.all()):  # exact float64 L of the experts this sweep touched
                ex = _loss64(t[ix], d[ix], w0[ix], a[ix], g[ix])
                bad = ex > ck[2][ix] * (1 + 1e-9)
                if bool(bad.any()):  # float32 drift: roll back, finish in float64
                    bi = ix[bad]
                    t[bi], d[bi], moves[bi] = ck[0][bi], ck[1][bi], ck[3][bi]
                    ex[bad] = ck[2][bi]
                    rolled[bi] = True
                    active[bi] = False
                loss[ix] = ex
                ck[0][ix], ck[1][ix], ck[2][ix], ck[3][ix] = t[ix], d[ix], loss[ix], moves[ix]
                grad[ix] = _grad(_delta(t[ix], d[ix], w0[ix], torch.float32), a[ix], g[ix], torch.float32)
            active[ix[done]] = False
            if log and s32 % 50 == 0:
                log(f"KFACP_SWEEP32 {s32} active {int(active.sum())}/{E} loss {float(loss.sum()):.6e} "
                    f"({float(loss.sum() / loss0.sum()):.4f}x) cand/sw {stat['cand'] / s32:.0f} "
                    f"accepted/sw {stat['accepted'] / s32:.0f} {time.time() - t0:.0f}s")
        loss = _loss64(t, d, w0, a, g)
        # float64 certificate + tail
        s64 = 0
        best = torch.zeros(E, dtype=torch.float64, device=dev)
        todo = torch.ones(E, dtype=torch.bool, device=dev)
        for s64 in range(tail_sweeps + 1):
            ix = torch.nonzero(todo).flatten()
            if len(ix) == 0:
                break
            sub = [x[ix].contiguous() for x in (t, d, w0, a, g, gd)]
            g64 = _grad(_delta(sub[0], sub[1], sub[2]), sub[3], sub[4], torch.float64)  # fresh each round
            if s64 == tail_sweeps:  # the last round only measures
                gain, _, _ = _ext().best_move(g64, sub[0], sub[1], sub[5].double().contiguous(), sub[3], rpb,
                                              free_count)
                best[ix] = gain.view(len(ix), -1).min(1).values
                break
            pred, cnt, b, nc, _ = _sweep(*sub, g64, loss[ix], tol, torch.float64, k_cand, rpb, rounds, free_count)
            del g64
            best[ix] = b
            t[ix], d[ix] = sub[0], sub[1]
            moves[ix] += cnt
            loss[ix] += pred
            todo[ix[nc == 0]] = False  # no single move beyond tol x L (float64): certified at this state
        loss = _loss64(t, d, w0, a, g)
        certified = best >= -tol * loss
        return {"t": t, "d": d, "latent": _q(t, d), "loss0": loss0, "loss": loss, "certified": certified,
                "best_gain": best, "moves": moves, "sweeps32": s32, "sweeps64": s64, "rolled_back": rolled,
                "seconds": time.time() - t0, "stat": stat, "psd_fixed": psd_fixed, "a": a, "g": g}
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32
