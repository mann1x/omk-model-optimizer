# SPDX-License-Identifier: Apache-2.0
"""bm-917 Phase A: K-FAC-weighted proxy of low-bit PTQ arms on real tensors (CPU, no model forward).

For one weight W [out, in] with its K-FAC factors A = E[x xᵀ] [in, in] and G (output Fisher) [out, out], every arm
returns a dequantised W_hat and its TRUE storage in bits/weight; the score is the relative K-FAC error

    rel = tr(Δ A Δᵀ G) / tr(W A Wᵀ G),   Δ = W_hat - W,

the quantity omk_qad.kfac_round minimises. It is a weight-space proxy: winners still need a KL check on the model
(Phase B). Arms (owner 2026-12-09, plan docs/plans/plan_bm917_twla_ternary_ptq.md in backup_models):

  basis   none | hadamard (our Bonsai fold: seeded signs, fwht block) | kotms (TWLA's learned per-tensor
          Kronecker rotation C (x) B on the input axis -- a NEW online activation op at inference, see kotms())
  tern_top86 / tern_opt       current omk_qad.ternary.ternarize (diagonal importance), PTQ1_0 1.75 bpw
  tern_opt_refit              + item 2: per-row joint scale refit under the full A (trits frozen)
  tern_gptq / tern_gptq_refit item 1: K-FAC GPTQ (group 128) with the ternary encoder, then the refit
  asym / asym_refit           new-format candidate: m + d*{-1,0,1} per 128 (fp16 d + fp16 m: 1.875 bpw)
  pq2_4lvl / pq2_4lvl_refit   item 3: PQ2_0's code 3 (+2): grid {-1,0,1,2}*d with signed d per group, 2.125 bpw
  twla                        TWLA's shipped quantizer (github Kishon-zzx/TWLA, run_twla defaults: GPTQ blocks of
                              128, salient order-2 groups, order2_group, num_p=1) with its storage COUNTED from the
                              masks it builds: trits + group-membership bits + fp16 params per row per block
  ref:<TYPE>[:gptq]           llama.cpp types through libggml (--llama-cpp), RTN or K-FAC GPTQ, true bpw

Usage (one layer of factors, HF weights):
  python -m omk_qad.ptq_proxy --weights <hf model dir> --factors <layer_NN.pt> --layer NN \
      --tensors mlp.gate_proj,mlp.down_proj --arms tern_opt,tern_opt_refit,... --basis none,hadamard \
      [--llama-cpp /opt/llama.cpp] [--twla-repo <TWLA clone>] --out result.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

from . import ternary
from .kfac_round import HfWeights, inverse_cholesky
from .kfac_validate import quad

G128 = 128
TRIT_BITS = math.log2(3)

# HF tensor (suffix after layers.N.) -> (A key, G key, G row slice or None) in the v6 / Qwen3.5-3.8 dense factor files
TENSORS = {
    "mlp.gate_proj": ("dense_mlp_in_A", "dense_gate_G", None),
    "mlp.up_proj": ("dense_mlp_in_A", "dense_up_G", None),
    "mlp.down_proj": ("dense_down_A", "dense_down_G", None),
    "self_attn.q_proj": ("attn_in_A", "attn_q_G", None),
    "self_attn.k_proj": ("attn_in_A", "attn_k_G", None),
    "self_attn.v_proj": ("attn_in_A", "attn_v_G", None),
    "self_attn.o_proj": ("attn_out_A", "attn_out_G", None),
    "linear_attn.in_proj_qkv": ("attn_in_A", "attn_qkvz_G", "head"),  # rows [0, out) of the fused qkv|z G
    "linear_attn.in_proj_z": ("attn_in_A", "attn_qkvz_G", "tail"),
    "linear_attn.out_proj": ("attn_out_A", "attn_out_G", None),
}

REF_BPW = {"Q2_K": 2.625, "IQ2_XXS": 2.0625, "IQ2_XS": 2.3125, "IQ2_S": 2.5, "IQ3_XXS": 3.0625, "IQ3_S": 3.4375,
           "Q3_K": 3.4375, "IQ4_XS": 4.25, "IQ4_NL": 4.5, "Q4_K": 4.5, "IQ1_S": 1.5625, "IQ1_M": 1.75}


# ----------------------------------------------------------------------------------------------- factors / basis
def load_factor(f: dict, key: str) -> torch.Tensor:
    """fp32 factor with its stored scale applied; dense factors carry no expert axis here."""
    t = f[key].float()
    s = f[key + "_scale"].float() if key + "_scale" in f else torch.tensor(1.0)
    t = t * s
    return t[0] if t.dim() == 3 else t


def g_for(g: torch.Tensor, rows: int, part: str | None) -> torch.Tensor:
    """The G block of a tensor that owns only part of a fused output (in_proj_qkv / in_proj_z)."""
    if part is None:
        return g
    full = g.shape[0]
    sl = slice(0, rows) if part == "head" else slice(full - rows, full)
    return g[sl, sl] if g.dim() == 2 else g[sl]


def rel_err(w: torch.Tensor, w_hat: torch.Tensor, a: torch.Tensor, g: torch.Tensor) -> float:
    """tr(Δ A Δᵀ G) / tr(W A Wᵀ G) in float64."""
    num = quad((w_hat - w).double()[None], a.double()[None], g.double()[None])[0].item()
    den = quad(w.double()[None], a.double()[None], g.double()[None])[0].item()
    return num / den


class Basis:
    """An orthogonal map R on the input axis: W_b = W @ R (fold), W = W_b @ Rᵀ (unfold), A_b = Rᵀ A R."""

    def __init__(self, kind: str, w: torch.Tensor, a: torch.Tensor, kotms_iters: int = 100):
        """``kind`` none | hadamard (seeded signs) | hadamard:<seed> (random signs) | kotms (learned on ``w``)."""
        self.kind = kind
        n = w.shape[1]
        if kind == "none":
            self.r = None
        elif kind == "hadamard":
            self.r = ternary.HadamardBasis(n, device=w.device).fold(torch.eye(n, device=w.device))  # W @ fold(I)
        elif kind.startswith("hadamard:"):  # item 4: another +-1 sign table (seed), same block, same runtime op
            gen = torch.Generator().manual_seed(int(kind.split(":")[1]))
            signs = (torch.randint(0, 2, (n,), generator=gen) * 2 - 1).float()
            self.r = ternary.HadamardBasis(n, device=w.device, signs=signs).fold(torch.eye(n, device=w.device))
        elif kind == "kotms":
            self.r = kotms(w, iters=kotms_iters)
        else:
            raise ValueError(kind)

    def fold(self, w: torch.Tensor) -> torch.Tensor:
        """Model basis -> rotated basis."""
        return w if self.r is None else w @ self.r

    def unfold(self, wb: torch.Tensor) -> torch.Tensor:
        """Rotated basis -> model basis."""
        return wb if self.r is None else wb @ self.r.T

    def a(self, a: torch.Tensor) -> torch.Tensor:
        """A in the folded basis: W x = W_b (Rᵀ x), so A_b = Rᵀ A R."""
        return a if self.r is None else self.r.T @ a @ self.r


def kotms(w: torch.Tensor, iters: int = 100, lr: float = 1e-2, sigma0_ratio: float = 0.25,
          sigma1_ratio: float = 0.25, balance_w: float = 0.1) -> torch.Tensor:
    """TWLA KOTMS: a learned Kronecker rotation of the input axis (W_rot = W @ R).

    Ported from TWLA quantize/k_preprocessor_ternary.train_trigauss_two_sided (Apache-2.0): R = (C (x) B) acting on the
    input axis reshaped [l, r], Cayley-orthogonal C [l, l], B [r, r], Adam on a tri-Gaussian NLL of the row-centred
    rotated weights. (l, r) by its budget rule. Returns the dense [in, in] R with W_rot = W @ R.
    Defaults = KroneckerSmoothConfig (sigma 0.25/0.25, balance 0.1); README runs --gmm_iters 100 --gmm_lr 1e-2.
    At inference TWLA applies x <- C x B per linear ONLINE (scripts/KOTMS.py QLinear.forward): not in llama.cpp.
    """
    oc, ic = w.shape
    r0 = max(1, min(math.isqrt(max(1, (oc * ic) // 64)), ic))
    r = next(k for k in range(r0, 0, -1) if ic % k == 0)
    l = ic // r  # noqa: E741 -- TWLA's name for the left factor size
    s_r = torch.zeros(r, r, device=w.device, requires_grad=True)
    s_l = torch.zeros(l, l, device=w.device, requires_grad=True)
    opt = torch.optim.Adam([s_r, s_l], lr=lr)

    def ortho(s):
        a = s - s.T
        eye = torch.eye(a.shape[0], device=a.device)
        return torch.linalg.solve(eye + a, eye - a)

    log2pi = math.log(2 * math.pi)
    target = torch.full((3,), 1 / 3, device=w.device)
    for _ in range(iters):
        opt.zero_grad()
        b, c = ortho(s_r), ortho(s_l)
        x = torch.einsum("lm,omr,rs->ols", c, w.view(oc, l, r), b).reshape(oc, ic)
        x = x - x.mean(1, keepdim=True)
        with torch.no_grad():
            cc = x.abs().mean(1, keepdim=True).clamp_min(1e-10)
            s0, s1 = sigma0_ratio * cc, sigma1_ratio * cc
        lp = torch.stack([-0.5 * (log2pi + 2 * torch.log(s1) + (x + cc) ** 2 / s1 ** 2),
                          -0.5 * (log2pi + 2 * torch.log(s0) + x ** 2 / s0 ** 2),
                          -0.5 * (log2pi + 2 * torch.log(s1) + (x - cc) ** 2 / s1 ** 2)], -1)
        loss = -(torch.logsumexp(lp, -1) - math.log(3)).mean() \
            + balance_w * (torch.softmax(lp, -1).mean((0, 1)) - target).square().sum()
        loss.backward()
        opt.step()
    with torch.no_grad():
        b, c = ortho(s_r), ortho(s_l)
        # W_rot[o, (m, s)] = sum_{l', r'} C[m, l'] W[o, (l', r')] B[r', s]  ->  W_rot = W @ R, R = (Cᵀ (x) B)
        return torch.kron(c.T.contiguous(), b.contiguous())


# ----------------------------------------------------------------------------------------------- encoders
def imp_of(a: torch.Tensor) -> torch.Tensor:
    """Diagonal importance E[x_j²] (the imatrix view of A)."""
    return a.diagonal().clamp_min(0)


def enc_tern(w: torch.Tensor, imp: torch.Tensor, method: str = "opt") -> torch.Tensor:
    """Dequantised omk_qad.ternary.ternarize (PTQ1_0 / PQ2_0 values)."""
    t, d = ternary.ternarize(w, method, importance=imp)
    return ternary.decode(t, d)


def enc_asym(w: torch.Tensor, imp: torch.Tensor, iters: int = 6, codes: bool = False):
    """Asymmetric ternary m + d*t per 128-group, t in {-1,0,1}.

    Alternates opt-ternarizing the residual x - m and a joint weighted LS of (m, d); returns the values, or
    (values, trits) with ``codes``.
    """
    rows, n = w.shape
    x = w.reshape(rows, n // G128, G128)
    a = imp.reshape(1, n // G128, G128).expand_as(x).clamp_min(1e-12)
    m = (a * x).sum(-1, keepdim=True) / a.sum(-1, keepdim=True)
    for _ in range(iters):
        t, d = ternary.ternarize((x - m).reshape(rows, n), "opt", importance=imp)
        t = t.reshape(x.shape).float()
        # weighted LS of x ~ m + d t per group: [[Σa, Σat],[Σat, Σat²]] [m, d] = [Σax, Σatx]
        s0, s1, s2 = a.sum(-1), (a * t).sum(-1), (a * t * t).sum(-1)
        r0, r1 = (a * x).sum(-1), (a * t * x).sum(-1)
        det = (s0 * s2 - s1 * s1).clamp_min(1e-30)
        m = ((s2 * r0 - s1 * r1) / det).half().float()[..., None]
        dd = ((s0 * r1 - s1 * r0) / det).half().float()[..., None]
    vals = (m + dd * t).reshape(rows, n)
    return (vals, t.reshape(rows, n)) if codes else vals


def enc_pq2_4lvl(w: torch.Tensor, imp: torch.Tensor, iters: int = 8) -> torch.Tensor:
    """PQ2_0 4-level: q in {-1,0,1,2}, value q*d, d signed fp16 per 128 (d<0 mirrors the grid).

    Both orientations, alternating assignment / weighted LS; the better one is kept per group.
    """
    rows, n = w.shape
    x = w.reshape(rows, n // G128, G128)
    a = imp.reshape(1, n // G128, G128).expand_as(x).clamp_min(1e-12)
    best, best_err = None, None
    for s in (1.0, -1.0):
        xs = x * s
        d = (xs.abs().amax(-1, keepdim=True) / 2).clamp_min(1e-12)
        for _ in range(iters):
            q = torch.clamp(torch.round(xs / d), -1, 2)
            d = ((a * q * xs).sum(-1, keepdim=True) / (a * q * q).sum(-1, keepdim=True).clamp_min(1e-30))
            d = d.clamp_min(1e-12).half().float()
        q = torch.clamp(torch.round(xs / d), -1, 2)
        y = s * q * d
        err = (a * (y - x) ** 2).sum(-1)
        if best is None:
            best, best_err = y, err
        else:
            take = (err < best_err)[..., None]
            best = torch.where(take, y, best)
            best_err = torch.minimum(err, best_err)
    return best.reshape(rows, n)


def codes_of(w_hat: torch.Tensor, kind: str) -> list[torch.Tensor]:
    """The per-group basis vectors of a decoded tensor, for the refit: [rows, groups, 128] each."""
    rows, n = w_hat.shape
    x = w_hat.reshape(rows, n // G128, G128)
    if kind == "sym":  # value = d * code -> one basis: the code pattern (sign / magnitude), d re-solved
        scale = x.abs().amax(-1, keepdim=True)
        return [torch.where(scale > 0, x / scale.clamp_min(1e-30), torch.zeros_like(x))]
    raise ValueError(kind)


def refit(w: torch.Tensor, a: torch.Tensor, bases: list[torch.Tensor], chunk: int = 64,
          fp16: bool = True) -> torch.Tensor:
    """Item 2 (TWLA E2M Stage II, generalised): codes frozen, coefficients re-solved under the full A.

    Per row: min_c (w_r - V_r c)ᵀ A (w_r - V_r c), V_r = the per-group basis vectors; all groups of a row jointly.
    Coefficients are rounded to fp16 (what the format stores).
    """
    rows, n = w.shape
    ng = n // G128
    nb = len(bases)
    a4 = a.reshape(ng, G128, ng, G128)
    out = torch.empty_like(w)
    for r0 in range(0, rows, chunk):
        r1 = min(rows, r0 + chunk)
        v = torch.stack([b[r0:r1] for b in bases], 2)  # [R, ng, nb, 128]
        va = torch.einsum("rgbi,gihj->rgbhj", v, a4).reshape(r1 - r0, ng * nb, n)  # (V_rᵀ A) rows
        vfull = torch.zeros(r1 - r0, ng * nb, n, device=w.device)
        for g in range(ng):
            vfull[:, g * nb:(g + 1) * nb, g * G128:(g + 1) * G128] = v[:, g]
        m = torch.einsum("rkn,rln->rkl", va, vfull)
        rhs = torch.einsum("rkn,rn->rk", va, w[r0:r1])
        ridge = 1e-9 * m.diagonal(dim1=1, dim2=2).mean(1).clamp_min(1e-30)
        m = m + ridge[:, None, None] * torch.eye(ng * nb, device=w.device)
        c = torch.linalg.solve(m.double(), rhs.double()[..., None])[..., 0].float()
        if fp16:
            c = c.half().float()
        out[r0:r1] = torch.einsum("rk,rkn->rn", c, vfull)
    return out


def gptq(w: torch.Tensor, a: torch.Tensor, encode, damp: float = 0.01, group: int = G128) -> torch.Tensor:
    """K-FAC GPTQ (kfac_round.gptq_expert's loop) with an arbitrary group encoder encode(block, imp) -> dequant."""
    rows, cols = w.shape
    u, _ = inverse_cholesky(a, damp)
    imp = imp_of(a)
    w = w.clone()
    for s0 in range(0, cols, group):
        s1 = s0 + group
        blk = w[:, s0:s1]
        q = encode(blk, imp[s0:s1])
        if s1 < cols:
            err = torch.linalg.solve_triangular(u[s0:s1, s0:s1], blk - q, upper=True, left=False)
            w[:, s1:].addmm_(err, u[s0:s1, s1:], alpha=-1.0)
        w[:, s0:s1] = q
    return w


# ----------------------------------------------------------------------------------------------- TWLA as shipped
def twla(w: torch.Tensor, a: torch.Tensor, repo: Path, percdamp: float = 0.1) -> tuple[torch.Tensor, dict]:
    """TWLA's TRAGPTQ.fasterquant on W with S = A, and its storage counted from the masks it builds.

    A is fed as inp = (V sqrt(Λ))ᵀ so that XᵀX = A; the per-block structure search is wrapped to record its masks.
    """
    import types
    sys.modules.setdefault("exceptiongroup", types.SimpleNamespace(catch=None))
    sys.path.insert(0, str(repo))
    import quantize.tra_gptq as tg
    from quantize.E2M_ATQ import Ternarization

    rec = []
    orig = tg.structural_guassian_distribution_multip_alternating_group_x

    def spy(*args, **kw):
        ml = orig(*args, **kw)
        rec.append([m.clone() for m in ml])
        return ml
    tg.structural_guassian_distribution_multip_alternating_group_x = spy
    tg.DEBUG = False
    try:
        lin = torch.nn.Linear(w.shape[1], w.shape[0], bias=False, device=w.device)
        lin.weight.data = w.clone()
        q = tg.TRAGPTQ(lin, Ternarization(w, groupsize=G128), "hessian", disable_gptq=False, order2_group=True)
        ev, vec = torch.linalg.eigh(a.double())
        x = (vec * ev.clamp_min(0).sqrt()).T.float()  # rows "tokens": xᵀx = A
        q.add_batch(x[None], None)
        q.fasterquant(blocksize=G128, percdamp=percdamp, orders=(1, 1, 2), num_p=1)
        w_hat = lin.weight.data.float().clone()
    finally:
        tg.structural_guassian_distribution_multip_alternating_group_x = orig
        sys.path.remove(str(repo))
    # storage: order2_group=True, num_p=1 -> masks [salient-a, salient-b, nonsal-hi, nonsal-lo], orders [2,2,1,1]
    rows, cols = w.shape
    orders = [2, 2, 1, 1]
    trit = member = member_h = params = colmap = 0.0
    for ml in rec:
        assert len(ml) == 4, f"expected 4 masks per block, got {len(ml)}"
        nb = ml[0].shape[1]
        sal = (ml[0] | ml[1])
        sal_cols = sal.any(0)
        colmap += nb  # one bit per column: salient or not (shared by all rows)
        for m, o in zip(ml, orders):
            trit += m.sum().item() * o * TRIT_BITS
            params += (m.any(1).sum().item()) * (3 if o == 2 else 2) * 16  # per row: mu + alpha (+ alpha1)
        for pair in ((ml[0], ml[1]), (ml[2], ml[3])):  # element-wise membership inside the two splits
            n_el = (pair[0] | pair[1]).sum().item()
            member += n_el
            p = pair[0].sum().item() / max(n_el, 1)
            h = 0.0 if p in (0.0, 1.0) else -(p * math.log2(p) + (1 - p) * math.log2(1 - p))
            member_h += n_el * h
        del sal_cols
    tot = rows * cols
    info = {"bpw_trits_only": trit / tot, "bpw_true": (trit + member + params + colmap) / tot,
            "bpw_true_entropy_coded_membership": (trit + member_h + params + colmap) / tot,
            "bpw_parts": {"trits": trit / tot, "membership": member / tot, "params": params / tot,
                          "colmap": colmap / tot}}
    return w_hat, info


# ----------------------------------------------------------------------------------------------- driver
def run_arm(arm: str, w: torch.Tensor, a: torch.Tensor, args) -> tuple[torch.Tensor, float, dict]:
    """(W_hat, true bits/weight, extra info) of one arm, in the basis ``w`` / ``a`` are given in."""
    imp = imp_of(a)
    extra = {}
    if arm == "tern_top86":
        return enc_tern(w, imp, "top:86"), 1.75, extra
    if arm == "tern_opt":
        return enc_tern(w, imp, "opt"), 1.75, extra
    if arm == "tern_opt_refit":
        q = enc_tern(w, imp, "opt")
        return refit(w, a, codes_of(q, "sym")), 1.75, extra
    if arm == "tern_gptq":
        return gptq(w, a, lambda b, i: enc_tern(b, i, "opt")), 1.75, extra
    if arm == "tern_gptq_refit":
        q = gptq(w, a, lambda b, i: enc_tern(b, i, "opt"))
        return refit(w, a, codes_of(q, "sym")), 1.75, extra
    if arm == "asym":
        return enc_asym(w, imp), 1.875, extra
    if arm == "asym_refit":
        _, t = enc_asym(w, imp, codes=True)
        rows, n = t.shape
        t = t.float().reshape(rows, n // G128, G128)
        return refit(w, a, [t, torch.ones_like(t)]), 1.875, extra
    if arm == "pq2_4lvl":
        return enc_pq2_4lvl(w, imp), 2.125, extra
    if arm == "pq2_4lvl_refit":
        q = enc_pq2_4lvl(w, imp)
        return refit(w, a, codes_of(q, "sym")), 2.125, extra
    if arm == "pq2_4lvl_gptq":
        return gptq(w, a, enc_pq2_4lvl), 2.125, extra
    if arm == "twla":
        w_hat, info = twla(w, a, Path(args.twla_repo))
        return w_hat, info["bpw_true"], info
    if arm.startswith("ref:"):
        from .kfac_round import GgmlNative
        _, qt, *meth = arm.split(":")
        lib = GgmlNative(args.llama_cpp)

        def enc(b, i, qt=qt):
            p = lib.encode(qt, b, i)
            return lib.decode(qt, p, b.shape[0], b.shape[1])
        if meth and meth[0] == "gptq":
            return gptq(w, a, enc, group=256 if w.shape[1] % 256 == 0 else G128), REF_BPW[qt], extra
        return enc(w, imp), REF_BPW[qt], extra
    raise ValueError(f"unknown arm {arm}")


def main(argv=None) -> None:
    """CLI: one layer, several tensors x bases x arms -> PROXY lines + a JSON list."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--weights", required=True, help="HF model dir (safetensors + index)")
    ap.add_argument("--factors", required=True, nargs="+", help="factor .pt file(s) of the layer (mlp, attn)")
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--tensors", required=True, help="comma list of HF suffixes (see TENSORS)")
    ap.add_argument("--arms", required=True)
    ap.add_argument("--basis", default="none,hadamard")
    ap.add_argument("--kotms-iters", type=int, default=100)
    ap.add_argument("--llama-cpp", default=None)
    ap.add_argument("--twla-repo", default=None)
    ap.add_argument("--device", default="cpu", help="cpu | cuda (refs encode through libggml on the CPU either way)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    hf = HfWeights(args.weights)
    f = {}
    for p in args.factors:
        f.update(torch.load(p, map_location="cpu", weights_only=False))
    res = []
    outp = Path(args.out)
    for name in args.tensors.split(","):
        ak, gk, part = TENSORS[name]
        dev = torch.device(args.device)
        w = hf.get(args.layer, name).to(dev)
        a = load_factor(f, ak).to(dev)
        g = g_for(load_factor(f, gk), w.shape[0], part).to(dev)
        if a.shape[0] != w.shape[1] or g.shape[0] != w.shape[0]:
            raise SystemExit(f"PROXY_FAIL {name}: W {tuple(w.shape)} A {tuple(a.shape)} G {tuple(g.shape)}")
        for bk in args.basis.split(","):
            t0 = time.time()
            bas = Basis(bk, w, a, args.kotms_iters)
            wb, ab = bas.fold(w), bas.a(a)
            for arm in args.arms.split(","):
                if arm.startswith("ref:") and bk != "none":
                    continue  # llama.cpp types are served unrotated
                t1 = time.time()
                w_hat_b, bpw, extra = run_arm(arm, wb, ab, args)
                e = rel_err(w, bas.unfold(w_hat_b), a, g)
                row = {"layer": args.layer, "tensor": name, "shape": list(w.shape), "basis": bk, "arm": arm,
                       "bpw": bpw, "rel_kfac_err": e, "sec": round(time.time() - t1, 1), **extra}
                res.append(row)
                print(f"PROXY {name} {bk:8s} {arm:18s} bpw {bpw:.3f} rel {e:.5f} ({row['sec']}s)", flush=True)
                outp.write_text(json.dumps(res, indent=1))
            print(f"PROXY_BASIS {name} {bk} {time.time() - t0:.0f}s", flush=True)
    print(f"PROXY_DONE {outp}")


if __name__ == "__main__":
    main()
