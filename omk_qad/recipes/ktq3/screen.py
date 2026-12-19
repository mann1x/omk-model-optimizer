# SPDX-License-Identifier: Apache-2.0
"""bm-934 step 2: CPU screening of KTQ3_0 (dual-trit, "PTQ1_0 x 2") weight codes on real Qwen4-27B-A3B-Coder tensors.

Screening only (owner 2026-12-19): the format is decided by downstream evals of a QAD-trained student, these numbers
pick the arm to train. Everything runs on the CPU (``CUDA_VISIBLE_DEVICES=''``), one tensor at a time.

Tensors (``--tensors``, default ``DEFAULT_SET``): attention q / o of a full-attention layer, the shared expert's gate
and down, a hot and a cold routed expert's gate / up / down (the layer's most / least routed expert by the K-FAC token
count ``n``) and a late-layer routed down projection.

Curvature per tensor (A = E[x xᵀ] of the input, G = the output Fisher):
  routed gate / up   A = gu_A[e], G = the gate / up diagonal block of gu_G[e]       (factors_seqa_full, exact K-FAC)
  routed down        A = dn_A[e], G = diag dn_G[e]
  shared gate / up   A = Σ_e n_e gu_A[e] / Σ_e n_e (the same MLP input, every token counted top-k times), G = I
  shared down, attn  A = diag(imatrix E[x²]) (no factors collected for them), G = I
Metrics (all in the MODEL basis the weights are served in; folded arms are unfolded first):
  wsqnr_db   imatrix-weighted weight SQNR, 10 log10 Σ m W² / Σ m ΔW²
  out_db     layer-output SQNR under A: 10 log10 tr(W A Wᵀ) / tr(ΔW A ΔWᵀ)
  kfac_db    the same with G: 10 log10 tr(G W A Wᵀ) / tr(G ΔW A ΔWᵀ) (= out_db where G = I)
  kfac_loss  ½ tr(G ΔW A ΔWᵀ) x n_e / scored: the expected per-token loss increase (routed only)

Arms (folded = the PTQ1_0 Hadamard basis of the stage-B layout, 128-groups, fp16 scales):
  ptq1_rtn / ptq1_kfac           PTQ1_0 top:86 (plain; GPTQ under A, 128-column blocks, as the K-FAC seeder)
  tied_rtn / tied_gridq / tied_kfac
                                 KTQ3 tied (s2 = s1/3): uniform {-4..4} x s per group. rtn = multi-start weighted fit,
                                 gridq = omk_qad.ternary.grid_quant(levels=4) (the trainer's fake-quant), kfac = GPTQ
                                 column pass over the 9 values + A-weighted scale refit, 2 rounds
  free_rtn / free_kfac           KTQ3 free scales: PTQTP joint 9-combo solve of (a1, a2) per group (imatrix-weighted,
                                 fp16-aware), then GPTQ over the per-group 9 values + A-weighted joint (a1, a2) refit
  resid_rtn / resid_kfac         plane 1 = PTQ1_0 top:86 as the K-FAC seeder makes it (the stage-B seed latent for the
                                 routed tensors, ptq1_kfac otherwise), plane 2 = a ternary fit to the residual (opt
                                 ternarizer / GPTQ + A-weighted d2 refit)
  lloyd_rtn / lloyd_kfac         a non-uniform 9-level table learned per tensor (weighted Lloyd on group-normalized
                                 folded values) x a per-group fp16 scale (LUT decode)
  <TYPE>_rtn / <TYPE>_kfac       llama.cpp controls through libggml (llama-quantize's encoder, same imatrix): IQ3_XXS
                                 Q3_K IQ3_S IQ4_XS Q4_K Q5_K Q6_K; kfac = GPTQ under A in 256-column super-blocks
Containers (part B question): for the KTQ3 kfac arms, the error of storing the served weight in stock GGUF types.

Output: ``<out>/tensors/<tag>.json`` per tensor (arms are added as they finish; a rerun skips finished arms),
``<out>/summary.json`` + ``summary.md`` (``--summary``). ``<out>/control`` containing ``drain`` stops the run between
arms (exit 75).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

G = 128
LEVELS9 = torch.arange(-4, 5, dtype=torch.float32)
# 3 t1 + 2 t2 (two trit planes, fixed ratio 1.5, one scale): {0, ±1, ±2, ±3, ±5}. The screen's learned Lloyd table
# ({0, ±.19, ±.40, ±.64, ±1}, the same on every tensor) and the free fit's median a1/a2 = 1.53 both land here.
LEVELS_R15 = torch.tensor([-5.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 5.0])
COMBOS = torch.tensor([(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)], dtype=torch.float32)  # [9, 2]
CONTROLS = ("IQ3_XXS", "Q3_K", "IQ3_S", "IQ4_XS", "Q4_K", "Q5_K", "Q6_K")
KTQ3_ARMS = ("ptq1_rtn", "ptq1_kfac", "tied_rtn", "tied_gridq", "tied_kfac", "free_rtn", "free_kfac",
             "resid_rtn", "resid_kfac", "lloyd_rtn", "lloyd_kfac", "r15_rtn", "r15_kfac")
ARMS = KTQ3_ARMS + tuple(f"{q}_{m}" for q in CONTROLS for m in ("rtn", "kfac"))
BPW = {"ptq1": 1.75, "tied": 3.5, "free": 3.5, "resid": 3.5, "lloyd": 3.5, "r15": 3.5}
# tied: 2 PTQ1_0 blocks (3.5; 3.375 fused with one scale); lloyd: 9-entry index in 2 trit planes + 1 scale (3.375
# fused, 3.5 in the PTQ1_0 layout) + a 9-entry table per tensor; the controls' bpw come from libggml's row size
DEFAULT_SET = [
    # (tag, layer, stem, expert)  expert: "hot" | "cold" | None
    ("L19.attn_q", 19, "attn_q", None),
    ("L19.attn_output", 19, "attn_output", None),
    ("L19.ffn_gate_shexp", 19, "ffn_gate_shexp", None),
    ("L19.ffn_down_shexp", 19, "ffn_down_shexp", None),
    ("L19.hot.ffn_gate_exps", 19, "ffn_gate_exps", "hot"),
    ("L19.hot.ffn_up_exps", 19, "ffn_up_exps", "hot"),
    ("L19.hot.ffn_down_exps", 19, "ffn_down_exps", "hot"),
    ("L19.cold.ffn_gate_exps", 19, "ffn_gate_exps", "cold"),
    ("L19.cold.ffn_up_exps", 19, "ffn_up_exps", "cold"),
    ("L19.cold.ffn_down_exps", 19, "ffn_down_exps", "cold"),
    ("L39.hot.ffn_down_exps", 39, "ffn_down_exps", "hot"),
    ("L3.attn_q", 3, "attn_q", None),
]
ROUTED = ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps")


def log(msg: str) -> None:
    """Timestamped log line."""
    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] {msg}", flush=True)


def fp16(x: torch.Tensor) -> torch.Tensor:
    """Round to fp16 values (kept as float32)."""
    return x.half().float()


# ---------------------------------------------------------------------------------------------------- inputs
class Inputs:
    """The model's weights, imatrix, K-FAC factors, layout basis and the stage-B seeds."""

    def __init__(self, a):
        """Open the imatrix, layout (installs its Hadamard signs), libggml and the safetensors index."""
        self.a = a
        for p in (str(Path(a.llama_cpp) / "gguf-py"),):
            if p not in sys.path:
                sys.path.insert(0, p)
        import gguf

        from omk_qad.ggml_lib import GGMLLib
        from omk_qad.ternary import install_layout_signs

        self.gguf = gguf
        self.ggml = GGMLLib(Path(a.llama_cpp), threads=a.threads)
        self.layout = torch.load(a.layout, weights_only=False)
        self.basis_tag = install_layout_signs(self.layout, log)
        self.block = int(self.layout["hadamard_block"])
        r = gguf.GGUFReader(a.imatrix)
        self.imat = {t.name: t for t in r.tensors}
        idx = json.loads((Path(a.model) / "model.safetensors.index.json").read_text())["weight_map"]
        self.wmap = idx
        self._fac: dict = {}

    # -- weights
    def _st(self, key: str) -> torch.Tensor:
        from safetensors import safe_open

        with safe_open(str(Path(self.a.model) / self.wmap[key]), "pt") as fh:
            return fh.get_tensor(key).float()

    def hf_key(self, gname: str) -> str:
        """The HF key of a layout target."""
        src = self.layout["targets"][gname]["src"]
        if src in self.wmap:
            return src
        keys = [k for k in self.wmap if k.endswith(src.split("model.", 1)[1]) and "visual" not in k and "mtp" not in k]
        if len(keys) != 1:
            raise SystemExit(f"KTQ3S_FAIL {gname}: src {src} -> {keys}")
        return keys[0]

    def weight(self, layer: int, stem: str, e: int | None) -> torch.Tensor:
        """float32 W0 [R, C] of a tensor (a routed expert's gate / up / down slice)."""
        gname = f"blk.{layer}.{stem}.weight"
        t = self.layout["targets"][gname]
        if t["colperm"] is not None:
            raise SystemExit(f"KTQ3S_FAIL {gname} has a column permutation (not handled here)")
        w = self._st(self.hf_key(gname))
        if stem in ROUTED:
            w = w[e]
            if stem != "ffn_down_exps":
                half = w.shape[0] // 2
                w = w[:half] if stem == "ffn_gate_exps" else w[half:]
        return w.contiguous()

    # -- imatrix E[x²] [C] (model basis, GGUF column order = HF here)
    def imatrix(self, layer: int, stem: str, e: int | None) -> torch.Tensor:
        """E[x²] per input column of the tensor (the expert's row for routed tensors)."""
        n = f"blk.{layer}.{stem}.weight"
        c = np.asarray(self.imat[n + ".counts"].data, dtype=np.float64).reshape(-1, 1)
        s = np.asarray(self.imat[n + ".in_sum2"].data, dtype=np.float64).reshape(c.shape[0], -1)
        m = s / np.maximum(c, 1.0)
        m[(c == 0)[:, 0]] = 1.0
        return torch.from_numpy(m[e if (e is not None and m.shape[0] > 1) else 0].astype(np.float32))

    # -- factors
    def factors(self, layer: int) -> dict:
        """The layer's K-FAC factor file (memory-mapped, one layer held)."""
        if layer not in self._fac:
            self._fac = {layer: torch.load(Path(self.a.factors) / f"layer_{layer:02d}.pt", map_location="cpu",
                                           weights_only=False, mmap=True)}
        return self._fac[layer]

    def expert_of(self, layer: int, which: str) -> int:
        """The most (hot) or least (cold) routed expert of the layer by the factor token count."""
        n = self.factors(layer)["n"]
        return int(n.argmax()) if which == "hot" else int(n.argmin())

    def curvature(self, layer: int, stem: str, e: int | None, rows: int, m: torch.Tensor):
        """(A [C, C], G [R, R] | [R] | None, weight n_e / scored | None, note)."""
        f = self.factors(layer)
        if stem in ("ffn_gate_exps", "ffn_up_exps"):
            a = f["gu_A"][e].float() * f["gu_A_scale"][e]
            g = f["gu_G"][e].float() * f["gu_G_scale"][e]
            if g.shape[0] != 2 * rows:
                raise SystemExit(f"KTQ3S_FAIL gu_G {tuple(g.shape)} vs rows {rows}")
            g = g[:rows, :rows] if stem == "ffn_gate_exps" else g[rows:, rows:]
            return a, g.contiguous(), float(f["n"][e]) / float(f["meta"]["scored"]), "kfac gu_A/gu_G"
        if stem == "ffn_down_exps":
            a = f["dn_A"][e].float() * f["dn_A_scale"][e]
            g = f["dn_G"][e].float() * f["dn_G_scale"][e]
            return a, g, float(f["n"][e]) / float(f["meta"]["scored"]), "kfac dn_A/diag dn_G"
        if stem in ("ffn_gate_shexp", "ffn_up_shexp"):
            n = f["n"].double()
            acc = torch.zeros(f["gu_A"].shape[1:], dtype=torch.float64)
            for e0 in range(0, n.numel(), 16):
                blk = f["gu_A"][e0:e0 + 16].double() * f["gu_A_scale"][e0:e0 + 16].double()[:, None, None]
                acc += (blk * n[e0:e0 + 16, None, None]).sum(0)
            return (acc / n.sum()).float(), None, None, "A = token-weighted mean of gu_A (exact MLP-input E[xx']), G=I"
        return torch.diag(m.clamp_min(0)), None, None, "A = diag(imatrix), G=I (no factors for this tensor)"

    def seed_plane1(self, layer: int, stem: str, e: int) -> torch.Tensor | None:
        """The stage-B K-FAC seed latent of a routed expert (folded basis), or None."""
        p = Path(self.a.seeds) / f"layer_{layer:02d}.{stem}.pt"
        if not p.exists():
            return None
        s = torch.load(p, map_location="cpu", weights_only=False, mmap=True)
        if s.get("basis") != "folded" or int(s.get("block", 0)) != self.block or s.get("ternary_method") != "top:86":
            return None
        return s["latent"][e].float().clone()


# ---------------------------------------------------------------------------------------------------- math
def inv_chol(a: torch.Tensor, damp: float) -> torch.Tensor:
    """Upper Cholesky factor of the damped inverse of A (kfac_round's, eigenvalue-floored)."""
    from omk_qad.kfac_round import inverse_cholesky

    return inverse_cholesky(a, damp)[0]


def fold_a(a: torch.Tensor, basis) -> torch.Tensor:
    """Tᵀ A T for the folded basis."""
    from omk_qad.kfac_round import fold_factor

    return fold_factor(a, basis)


def quad(d: torch.Tensor, a: torch.Tensor, g: torch.Tensor | None) -> float:
    """tr(G Δ A Δᵀ) (G full [R, R], diagonal [R] or None = I), float64."""
    d = d.double()
    da = d @ a.double()
    if g is None:
        return float((da * d).sum())
    if g.dim() == 1:
        return float((da * d * g.double()[:, None]).sum())
    return float((da * (g.double() @ d)).sum())


def db(num: float, den: float) -> float:
    """10 log10(num / den)."""
    return 10 * math.log10(max(num, 1e-300) / max(den, 1e-300))


def score(q: torch.Tensor, w0: torch.Tensor, ctx: dict) -> dict:
    """The screening metrics of a dequantized weight q against W0."""
    d = q - w0
    m = ctx["m"].double()
    out = {"wsqnr_db": db(float((w0.double() ** 2 * m).sum()), float((d.double() ** 2 * m).sum())),
           "out_db": db(ctx["ref_a"], quad(d, ctx["A"], None))}
    if ctx["G"] is not None:
        k = quad(d, ctx["A"], ctx["G"])
        out["kfac_db"] = db(ctx["ref_ag"], k)
        out["kfac_loss"] = 0.5 * k * ctx["n_frac"]
    else:
        out["kfac_db"] = out["out_db"]
    return out


def wloss(d: torch.Tensor, a: torch.Tensor) -> float:
    """tr(Δ A Δᵀ) (float64)."""
    return float(((d.double() @ a.double()) * d.double()).sum())


# -- per-group fits (folded basis). x [R, n], w [n // G, G] importance (clamped), returns values [R, n]
def fit_table(x: torch.Tensor, w: torch.Tensor, table: torch.Tensor, iters: int = 10, starts: int = 8):
    """Per-(row, group) scale s for values s x table (nearest + weighted LS, multi-start). -> (q, s [R, ng], idx)."""
    rows, n = x.shape
    xg = x.reshape(rows, n // G, G)
    wg = w.expand_as(xg)
    tmax = table.abs().max()
    amax = xg.abs().amax(-1).clamp_min(1e-30)
    best_e = torch.full(amax.shape, float("inf"))
    best_s = torch.zeros_like(amax)
    for f in torch.linspace(0.35, 1.05, starts):
        s = amax * f / tmax
        for _ in range(iters):
            idx = (xg[..., None] / s[..., None, None] - table).abs().argmin(-1)
            c = table[idx]
            s_new = (wg * c * xg).sum(-1) / (wg * c * c).sum(-1).clamp_min(1e-30)
            s = torch.where(s_new > 0, s_new, s)
        s = fp16(s)
        idx = (xg[..., None] / s[..., None, None].clamp_min(1e-30) - table).abs().argmin(-1)
        e = (wg * (xg - s[..., None] * table[idx]) ** 2).sum(-1)
        better = e < best_e
        best_e = torch.where(better, e, best_e)
        best_s = torch.where(better, s, best_s)
    idx = (xg[..., None] / best_s[..., None, None].clamp_min(1e-30) - table).abs().argmin(-1)
    return (best_s[..., None] * table[idx]).reshape(rows, n), best_s, idx


def ptqtp_fit(x: torch.Tensor, w: torch.Tensor, iters: int = 20):
    """Free dual-trit per (row, group): x ~ a1 t1 + a2 t2 -> (q [R, n], a [R, ng, 2]).

    Exhaustive 9-combo assignment + weighted 2x2 LS from several ratio inits, fp16-aware (a1 rounded, a2 refit given
    it, rounded).
    """
    rows, n = x.shape
    xg = x.reshape(rows, n // G, G)
    wg = w.expand_as(xg)
    amax = xg.abs().amax(-1).clamp_min(1e-30)
    best_e = torch.full(amax.shape, float("inf"))
    best_a = torch.zeros(*amax.shape, 2)
    eye = torch.eye(2) * 1e-12
    for r in (3.0, 2.5, 2.0, 4.0, 1.6):
        a = torch.stack([amax * r / (r + 1), amax / (r + 1)], -1) * 0.8
        for _ in range(iters):
            vals = a @ COMBOS.T  # [R, ng, 9]
            idx = (xg[..., None] - vals[..., None, :]).abs().argmin(-1)  # [R, ng, G]
            s = COMBOS[idx]  # [R, ng, G, 2]
            mm = torch.einsum("rgki,rgk,rgkj->rgij", s, wg, s) + eye * (amax[..., None, None] ** 2 + 1e-30)
            b = torch.einsum("rgki,rgk,rgk->rgi", s, wg, xg)
            a = torch.linalg.solve(mm, b[..., None])[..., 0]
        # fp16-aware: round a1, refit a2 on the same codes, round a2
        vals = a @ COMBOS.T
        idx = (xg[..., None] - vals[..., None, :]).abs().argmin(-1)
        s = COMBOS[idx]
        a1 = fp16(a[..., 0])
        num = (wg * s[..., 1] * (xg - a1[..., None] * s[..., 0])).sum(-1)
        den = (wg * s[..., 1] ** 2).sum(-1)
        a2 = fp16(torch.where(den > 0, num / den.clamp_min(1e-30), a[..., 1]))
        a = torch.stack([a1, a2], -1)
        vals = a @ COMBOS.T
        idx = (xg[..., None] - vals[..., None, :]).abs().argmin(-1)
        q = torch.gather(vals, -1, idx)
        e = (wg * (xg - q) ** 2).sum(-1)
        better = e < best_e
        best_e = torch.where(better, e, best_e)
        best_a = torch.where(better[..., None], a, best_a)
    vals = best_a @ COMBOS.T
    idx = (xg[..., None] - vals[..., None, :]).abs().argmin(-1)
    return torch.gather(vals, -1, idx).reshape(rows, n), best_a


def lloyd_table(x: torch.Tensor, w: torch.Tensor, rounds: int = 3, iters: int = 40, sample: int = 4_000_000):
    """A 9-level table per tensor: weighted Lloyd on group-normalized values, alternated with the scale fit."""
    rows, n = x.shape
    xg = x.reshape(rows, n // G, G)
    wg = w.expand_as(xg)
    rms = ((wg * xg ** 2).sum(-1) / wg.sum(-1)).sqrt().clamp_min(1e-30)
    s = rms
    gen = torch.Generator().manual_seed(0)
    table = None
    for _ in range(rounds):
        z = (xg / s[..., None]).reshape(-1)
        ww = wg.reshape(-1)
        if z.numel() > sample:
            pick = torch.randint(0, z.numel(), (sample,), generator=gen)
            z, ww = z[pick], ww[pick]
        z = torch.cat([z, -z])  # symmetric data, free (non-symmetric) table
        ww = torch.cat([ww, ww])
        if table is None:
            table = torch.quantile(z[:1_000_000], (torch.arange(9) + 0.5) / 9)
        for _ in range(iters):
            idx = (z[:, None] - table).abs().argmin(1)
            num = torch.zeros(9).index_add_(0, idx, ww * z)
            den = torch.zeros(9).index_add_(0, idx, ww)
            table = torch.where(den > 0, num / den.clamp_min(1e-30), table)
        table = table / table.abs().max()
        _, s, _ = fit_table(x, w, table, iters=6, starts=4)
        s = s.clamp_min(1e-30)
    return table


def colgptq(w: torch.Tensor, u: torch.Tensor, builder):
    """GPTQ, one column at a time, with a per-(row, 128-group) codebook: ``builder(g0, block)`` -> values [R, nv].

    ``u``: upper Cholesky factor of the damped inverse of A. Returns (Q [R, C], codes [R, C] int64, [values per group]).
    """
    rows, cols = w.shape
    w = w.clone()
    q = torch.zeros_like(w)
    codes = torch.zeros(rows, cols, dtype=torch.long)
    books = []
    for s0 in range(0, cols, G):
        s1 = s0 + G
        v = builder(s0, w[:, s0:s1])
        books.append(v)
        wb = w[:, s0:s1].clone()
        err = torch.zeros(rows, G)
        ub = u[s0:s1, s0:s1]
        for j in range(G):
            col = wb[:, j]
            idx = (col[:, None] - v).abs().argmin(1)
            qc = v.gather(1, idx[:, None])[:, 0]
            codes[:, s0 + j] = idx
            q[:, s0 + j] = qc
            e = (col - qc) / ub[j, j]
            if j + 1 < G:
                wb[:, j + 1:] -= e[:, None] * ub[j, j + 1:][None]
            err[:, j] = e
        if s1 < cols:
            w[:, s1:] -= err @ u[s0:s1, s1:]
    return q, codes, books


def blockgptq(w: torch.Tensor, u: torch.Tensor, enc, group: int):
    """GPTQ at an encoder's block granularity (kfac_round.gptq_expert): ``enc(block, c0)`` -> dequantized block."""
    rows, cols = w.shape
    w = w.clone()
    q = torch.zeros_like(w)
    for s0 in range(0, cols, group):
        s1 = s0 + group
        blk = w[:, s0:s1].clone()
        qb = enc(blk, s0)
        q[:, s0:s1] = qb
        if s1 < cols:
            e = torch.linalg.solve_triangular(u[s0:s1, s0:s1], blk - qb, upper=True, left=False)
            w[:, s1:] -= e @ u[s0:s1, s1:]
    return q


def refit(target: torch.Tensor, a: torch.Tensor, planes: list[torch.Tensor], chunk: int = 256) -> torch.Tensor:
    """A-weighted LS of one coefficient per (row, 128-group, plane): Q = Σ_p Σ_g c[r, g, p] P_p[r, g-cols].

    ``planes``: code values [R, C] per plane (e.g. table entries, trits). Returns the coefficients [R, ng, np] (fp16
    values). Exact LS given the codes (the scale refit of the PTQTP / BPDQ solvers, with the full A).
    """
    rows, cols = target.shape
    ng, npl = cols // G, len(planes)
    k = ng * npl
    a = a.float()
    out = torch.zeros(rows, ng, npl)
    gid = torch.arange(cols) // G
    for r0 in range(0, rows, chunk):
        r1 = min(r0 + chunk, rows)
        b = torch.zeros(r1 - r0, k, cols)
        for p, pl in enumerate(planes):
            for g in range(ng):
                b[:, g * npl + p, g * G:(g + 1) * G] = pl[r0:r1, g * G:(g + 1) * G]
        ba = b @ a  # [r, k, C]
        mm = ba @ b.transpose(1, 2)  # [r, k, k]
        rhs = (ba @ target[r0:r1, :, None])[..., 0]
        tr = mm.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-30)
        mm = mm + torch.eye(k) * (1e-7 * tr)[:, None, None]
        c = torch.linalg.solve(mm.double(), rhs.double()[..., None])[..., 0].float()
        out[r0:r1] = c.reshape(r1 - r0, ng, npl)
        del b, ba
    _ = gid
    return fp16(out)


def expand(coef: torch.Tensor, planes: list[torch.Tensor]) -> torch.Tensor:
    """Q from the refit coefficients and the code planes."""
    rows, cols = planes[0].shape
    q = torch.zeros(rows, cols)
    for p, pl in enumerate(planes):
        q += (pl.reshape(rows, cols // G, G) * coef[..., p:p + 1]).reshape(rows, cols)
    return q


# ---------------------------------------------------------------------------------------------------- arms
class Tensor:
    """One screened tensor: W0, curvature, folded copies, and the arm implementations."""

    def __init__(self, inp: Inputs, tag: str, layer: int, stem: str, which: str | None, damp: float):
        """Load W0, its imatrix and curvature, and the folded copies."""
        from omk_qad.ternary import HadamardBasis, clamped_importance

        self.inp, self.tag, self.layer, self.stem = inp, tag, layer, stem
        self.e = inp.expert_of(layer, which) if which else None
        t0 = time.time()
        self.w0 = inp.weight(layer, stem, self.e)
        rows, cols = self.w0.shape
        self.m = inp.imatrix(layer, stem, self.e)
        if self.m.numel() != cols:
            raise SystemExit(f"KTQ3S_FAIL {tag}: imatrix {self.m.numel()} cols vs weight {cols}")
        a, g, nf, note = inp.curvature(layer, stem, self.e, rows, self.m)
        self.ctx = {"A": a, "G": g, "n_frac": nf, "m": self.m, "note": note}
        self.ctx["ref_a"] = quad(self.w0, a, None)
        self.ctx["ref_ag"] = quad(self.w0, a, g) if g is not None else None
        self.basis = HadamardBasis(cols, "cpu", block=inp.block)
        self.wf = self.basis.fold(self.w0)
        self.af = fold_a(a, self.basis)
        self.imp_f = self.af.diagonal().clamp_min(0).contiguous()
        self.ready = clamped_importance(self.imp_f, rows, cols)  # [ng, G]
        self.damp = damp
        self._uf = None
        self._um = None
        self.cache: dict = {}
        self.meta = {"tag": tag, "layer": layer, "stem": stem, "expert": self.e, "which": which,
                     "shape": [rows, cols], "curvature": note, "n_frac": nf, "block": inp.block,
                     "basis": inp.basis_tag, "load_s": round(time.time() - t0, 1)}

    @property
    def uf(self):
        """Cholesky factor in the folded basis (lazy)."""
        if self._uf is None:
            self._uf = inv_chol(self.af, self.damp)
        return self._uf

    @property
    def um(self):
        """Cholesky factor in the model basis (lazy)."""
        if self._um is None:
            self._um = inv_chol(self.ctx["A"].float(), self.damp)
        return self._um

    def unfold(self, qf: torch.Tensor) -> torch.Tensor:
        """Folded -> model basis."""
        return self.basis.unfold(qf)

    # ---- PTQ1_0
    def _tern(self, x: torch.Tensor, imp: torch.Tensor, method: str = "top:86") -> torch.Tensor:
        from omk_qad.ternary import decode, ternarize

        t, d = ternarize(x, method, imp)
        return decode(t, d)

    def ptq1_rtn(self):
        """PTQ1_0 top:86, imatrix-weighted (the trainer's step-0 rounding)."""
        return self._tern(self.wf, self.imp_f), {}

    def ptq1_kfac(self):
        """PTQ1_0 top:86 with GPTQ error feedback under A (the K-FAC seeder's rounding)."""
        if "ptq1_kfac" not in self.cache:
            imp = self.imp_f
            self.cache["ptq1_kfac"] = blockgptq(self.wf, self.uf, lambda b, c0: self._tern(b, imp[c0:c0 + G]), G)
        return self.cache["ptq1_kfac"], {}

    # ---- KTQ3 tied
    def tied_rtn(self):
        """Tied KTQ3, multi-start weighted scale fit."""
        q, _, _ = fit_table(self.wf, self.ready, LEVELS9)
        return q, {}

    def tied_gridq(self):
        """Tied KTQ3 through omk_qad.ternary.grid_quant(levels=4)."""
        from omk_qad.ternary import grid_quant

        return grid_quant(self.wf, 4, ready=self.ready), {}

    def _codebook_arm(self, target: torch.Tensor, first_builder, planes_of, books_fixed_of, rounds: int = 2):
        """GPTQ pass + A-weighted coefficient refit, ``rounds`` times; keeps the best (A-loss) of every stage.

        The first pass takes its per-group books from ``first_builder``, the later ones the refit books, fixed.
        """
        af = self.af
        best = None
        hist = []
        builder = first_builder
        for rnd in range(rounds):
            q, codes, books = colgptq(target, self.uf, builder)
            lq = wloss(q - target, af)
            hist.append(("gptq", rnd, lq))
            if best is None or lq < best[0]:
                best = (lq, q)
            planes = planes_of(codes, books)
            coef = refit(target, af, planes)
            q2 = expand(coef, planes)
            l2 = wloss(q2 - target, af)
            hist.append(("refit", rnd, l2))
            if l2 < best[0]:
                best = (l2, q2)
            fixed = books_fixed_of(coef)

            def builder(s0, blk, fixed=fixed):
                return fixed[:, s0 // G]
        return best[1], {"stages": [(s, r, round(db(wloss(target, af), x), 3)) for s, r, x in hist]}

    def tied_kfac(self):
        """Tied KTQ3, GPTQ over {-4..4} x s + A-weighted scale refit."""
        ready = self.ready

        def first(s0, blk):
            _, s, _ = fit_table(blk, ready[s0 // G:s0 // G + 1], LEVELS9)
            return s[:, 0:1] * LEVELS9

        def planes_of(codes, books):
            return [LEVELS9[codes]]

        def fixed_of(coef):
            return coef[..., 0:1] * LEVELS9  # [R, ng, 9]

        return self._codebook_arm(self.wf, first, planes_of, fixed_of)

    # ---- KTQ3 free
    def free_rtn(self):
        """Free KTQ3, PTQTP joint solve; logs the a1/a2 ratio quantiles."""
        q, a = ptqtp_fit(self.wf, self.ready)
        r = (a[..., 0].abs() / a[..., 1].abs().clamp_min(1e-30)).flatten()
        return q, {"ratio_q": [round(float(x), 3) for x in torch.quantile(r.clamp(max=1e6), torch.tensor(
            [0.05, 0.25, 0.5, 0.75, 0.95]))]}

    def free_kfac(self):
        """Free KTQ3, GPTQ over the per-group 9 values + A-weighted (a1, a2) refit."""
        ready = self.ready

        def first(s0, blk):
            _, a = ptqtp_fit(blk, ready[s0 // G:s0 // G + 1])
            return a[:, 0] @ COMBOS.T  # [R, 9]

        def planes_of(codes, books):
            return [COMBOS[codes][..., 0], COMBOS[codes][..., 1]]

        def fixed_of(coef):
            return coef @ COMBOS.T  # [R, ng, 9]

        return self._codebook_arm(self.wf, first, planes_of, fixed_of)

    # ---- residual
    def plane1(self):
        """PTQ1_0 plane 1 (the stage-B seed for routed tensors, else ptq1_kfac) and its source."""
        if "plane1" not in self.cache:
            src = "own ptq1_kfac"
            p1 = None
            if self.stem in ROUTED:
                lat = self.inp.seed_plane1(self.layer, self.stem, self.e)
                if lat is not None:
                    p1 = self._tern(lat, self.imp_f)
                    src = "stage-B K-FAC seed latent, top:86"
            if p1 is None:
                p1 = self.ptq1_kfac()[0]
            self.cache["plane1"] = (p1, src)
        return self.cache["plane1"]

    def resid_rtn(self):
        """Plane 2 = opt ternarization of the residual."""
        p1, src = self.plane1()
        return p1 + self._tern(self.wf - p1, self.imp_f, "opt"), {"plane1": src}

    def resid_kfac(self):
        """Plane 2 = GPTQ ternary on the residual + A-weighted d2 refit."""
        p1, src = self.plane1()
        target = self.wf - p1
        imp = self.imp_f
        tern = torch.tensor([-1.0, 0.0, 1.0])

        def first(s0, blk):
            from omk_qad.ternary import ternarize

            _, d = ternarize(blk, "opt", imp[s0:s0 + G])
            return d[:, 0:1] * tern

        def planes_of(codes, books):
            return [tern[codes]]

        def fixed_of(coef):
            return coef[..., 0:1] * tern

        q2, info = self._codebook_arm(target, first, planes_of, fixed_of)
        info["plane1"] = src
        return p1 + q2, info

    # ---- non-uniform 9-level table
    def table(self):
        """The tensor's learned 9-level table (cached)."""
        if "table" not in self.cache:
            self.cache["table"] = lloyd_table(self.wf, self.ready)
        return self.cache["table"]

    def lloyd_rtn(self):
        """Learned-table code, weighted scale fit."""
        t = self.table()
        q, _, _ = fit_table(self.wf, self.ready, t)
        return q, {"table": [round(float(x), 4) for x in t]}

    def lloyd_kfac(self):
        """Learned-table code, GPTQ + A-weighted scale refit."""
        t = self.table()
        ready = self.ready

        def first(s0, blk):
            _, s, _ = fit_table(blk, ready[s0 // G:s0 // G + 1], t)
            return s[:, 0:1] * t

        def planes_of(codes, books):
            return [t[codes]]

        def fixed_of(coef):
            return coef[..., 0:1] * t

        q, info = self._codebook_arm(self.wf, first, planes_of, fixed_of)
        info["table"] = [round(float(x), 4) for x in t]
        return q, info

    # ---- fixed ratio-1.5 two-plane code {0, ±1, ±2, ±3, ±5} x s (one scale, integer, one dp4a)
    def r15_rtn(self):
        """Ratio-1.5 tied code, multi-start weighted scale fit."""
        q, _, _ = fit_table(self.wf, self.ready, LEVELS_R15)
        return q, {}

    def r15_kfac(self):
        """Ratio-1.5 tied code, GPTQ + A-weighted scale refit."""
        ready = self.ready

        def first(s0, blk):
            _, s, _ = fit_table(blk, ready[s0 // G:s0 // G + 1], LEVELS_R15)
            return s[:, 0:1] * LEVELS_R15

        def planes_of(codes, books):
            return [LEVELS_R15[codes]]

        def fixed_of(coef):
            return coef[..., 0:1] * LEVELS_R15

        return self._codebook_arm(self.wf, first, planes_of, fixed_of)

    # ---- llama.cpp controls (model basis)
    def control(self, qtype: str, method: str):
        """A llama.cpp type through libggml: rtn (llama-quantize) or GPTQ under A."""
        lib = self.inp.ggml
        qid = int(self.inp.gguf.GGMLQuantizationType[qtype])
        m = self.m.numpy().astype(np.float32)

        def enc(x: torch.Tensor, c0: int) -> torch.Tensor:
            n = x.shape[1]
            p = lib.quantize(qid, x.float().numpy(), m[c0:c0 + n])
            return torch.from_numpy(lib.dequantize(qid, p, n))

        cols = self.w0.shape[1]
        bpw = lib.row_size(qid, cols) * 8 / cols
        if method == "rtn":
            return enc(self.w0, 0), {"bpw": bpw}
        return blockgptq(self.w0, self.um, enc, 256 if cols % 256 == 0 else G), {"bpw": bpw}

    def run_arm(self, arm: str) -> tuple[torch.Tensor, dict]:
        """(Q in the model basis, info)."""
        fam = arm.split("_")[0]
        if fam in BPW:
            qf, info = getattr(self, arm)()
            info = dict(info, bpw=BPW[fam], folded=True)
            self.cache["qf:" + arm] = qf
            return self.unfold(qf), info
        qtype, method = arm.rsplit("_", 1)
        return self.control(qtype, method)

    def containers(self, arm: str) -> dict:
        """Error of the served weight stored in stock containers (part B question).

        Folded Q8_0 / Q4_0 (needs the runtime's Hadamard transform), model-basis BF16 / Q8_0 / Q4_0 (unfolded).
        """
        qf = self.cache.get("qf:" + arm)
        if qf is None:
            return {}
        lib = self.inp.ggml
        qm = self.unfold(qf)
        out = {}
        for name, x in (("folded", qf), ("model", qm)):
            for ty in ("Q8_0", "Q4_0"):
                qid = int(self.inp.gguf.GGMLQuantizationType[ty])
                y = torch.from_numpy(lib.dequantize(qid, lib.quantize(qid, x.numpy()), x.shape[1]))
                err = float(((y - x) ** 2).sum())
                out[f"{name}_{ty}_db"] = db(float((x ** 2).sum()), err) if err > 0 else float("inf")
        bf = qm.bfloat16().float()
        err = float(((bf - qm) ** 2).sum())
        out["model_BF16_db"] = db(float((qm ** 2).sum()), err) if err > 0 else float("inf")
        # tied: every value is k x s with s an fp16 group scale and |k| <= 4, so a folded Q4_0 / Q8_0 block with
        # d = s holds it bit-exactly by construction (llama.cpp's own Q4_0 / Q8_0 quantizer picks d = absmax / 8 or
        # / 127 instead, which is what the *_db numbers above measure)
        return out


# ---------------------------------------------------------------------------------------------------- driver
def drained(out: Path) -> bool:
    """Whether the control file asks for a drain."""
    c = out / "control"
    return c.exists() and c.read_text().strip() == "drain"


def run(a) -> None:
    """Screen every (tensor, arm) not done yet."""
    torch.set_num_threads(a.threads)
    out = Path(a.out)
    (out / "tensors").mkdir(parents=True, exist_ok=True)
    inp = Inputs(a)
    want = [x for x in DEFAULT_SET if a.tensors == "all" or x[0] in a.tensors.split(",")]
    arms = [x for x in ARMS if a.arms == "all" or x in a.arms.split(",")]
    log(f"KTQ3S_START tensors {len(want)} arms {len(arms)} threads {a.threads} basis {inp.basis_tag} "
        f"block {inp.block}")
    for tag, layer, stem, which in want:
        fp = out / "tensors" / f"{tag}.json"
        rec = json.loads(fp.read_text()) if fp.exists() else {"arms": {}}
        todo = [x for x in arms if x not in rec["arms"]]
        if not todo:
            log(f"KTQ3S_SKIP {tag} all {len(arms)} arms done")
            continue
        t = Tensor(inp, tag, layer, stem, which, a.damp)
        rec["meta"] = t.meta
        log(f"KTQ3S_TENSOR {tag} shape {t.meta['shape']} expert {t.e} curvature: {t.meta['curvature']}")
        for arm in todo:
            if drained(out):
                log("KTQ3S_DRAINED")
                sys.exit(75)
            t1 = time.time()
            try:
                q, info = t.run_arm(arm)
                res = score(q, t.w0, t.ctx)
                res.update(info)
                if arm in ("tied_kfac", "free_kfac", "lloyd_kfac", "r15_kfac"):
                    res["containers"] = t.containers(arm)
            except Exception as ex:
                res = {"error": f"{type(ex).__name__}: {ex}"}
            res["seconds"] = round(time.time() - t1, 1)
            rec["arms"][arm] = res
            tmp = fp.with_suffix(".tmp")
            tmp.write_text(json.dumps(rec, indent=1))
            os.replace(tmp, fp)
            log(f"KTQ3S_ARM {tag} {arm} " + " ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}"
                                                    for k, v in res.items() if k in
                                                    ("bpw", "wsqnr_db", "out_db", "kfac_db", "seconds", "error")))
        del t
    log("KTQ3S_DONE")
    summary(a)


def summary(a) -> None:
    """Aggregate the per-tensor files into summary.json / summary.md."""
    out = Path(a.out)
    recs = {p.stem: json.loads(p.read_text()) for p in sorted((out / "tensors").glob("*.json"))}
    tags = [x[0] for x in DEFAULT_SET if x[0] in recs]
    rows = []
    for arm in ARMS:
        vals = {t: recs[t]["arms"].get(arm) for t in tags}
        ok = {t: v for t, v in vals.items() if v and "error" not in v}
        if not ok:
            continue
        kd = [v["kfac_db"] for v in ok.values()]
        wd = [v["wsqnr_db"] for v in ok.values()]
        loss = sum(v.get("kfac_loss", 0.0) for v in ok.values())
        bpw = float(np.median([v["bpw"] for v in ok.values()]))
        rows.append({"arm": arm, "bpw": round(bpw, 3), "n": len(ok), "kfac_db_median": round(float(np.median(kd)), 2),
                     "kfac_db_mean": round(float(np.mean(kd)), 2), "wsqnr_db_median": round(float(np.median(wd)), 2),
                     "routed_kfac_loss_sum": loss,
                     "per_tensor_kfac_db": {t: round(v["kfac_db"], 2) for t, v in ok.items()}})
    (out / "summary.json").write_text(json.dumps({"rows": rows, "tensors": {t: recs[t].get("meta") for t in tags}},
                                                 indent=1))
    lines = ["| arm | bpw | median kfac/out dB | mean | median wSQNR dB | Σ routed ½tr·n/N | " +
             " | ".join(tags) + " |", "|" + "---|" * (6 + len(tags))]
    for r in sorted(rows, key=lambda r: -r["kfac_db_median"]):
        lines.append(  # noqa: PERF401
            f"| {r['arm']} | {r['bpw']:.2f} | {r['kfac_db_median']:.2f} | {r['kfac_db_mean']:.2f} | "
                     f"{r['wsqnr_db_median']:.2f} | {r['routed_kfac_loss_sum']:.3e} | " +
                     " | ".join(f"{r['per_tensor_kfac_db'].get(t, float('nan')):.2f}" for t in tags) + " |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    log(f"KTQ3S_SUMMARY {out / 'summary.md'} ({len(rows)} arms)")


def selftest() -> None:
    """Synthetic CPU check of the solvers (no model).

    GPTQ beats RTN under a correlated A, the refit never worsens its codes' A-loss, free / lloyd >= tied on SQNR.
    """
    torch.manual_seed(0)
    rows, cols = 64, 512
    w = torch.randn(rows, cols)
    x = torch.randn(4096, cols) @ (torch.eye(cols) + 0.3 * torch.randn(cols, cols) / math.sqrt(cols))
    a = x.T @ x / x.shape[0]
    ready = torch.ones(cols // G, G)
    u = inv_chol(a, 0.01)
    rtn, s, idx = fit_table(w, ready, LEVELS9)
    q, codes, books = colgptq(w, u, lambda s0, blk: fit_table(blk, ready[:1], LEVELS9)[1][:, 0:1] * LEVELS9)
    coef = refit(w, a, [LEVELS9[codes]])
    q2 = expand(coef, [LEVELS9[codes]])
    l_rtn, l_g, l_r = wloss(rtn - w, a), wloss(q - w, a), wloss(q2 - w, a)
    fq, _ = ptqtp_fit(w, ready)
    t = lloyd_table(w, ready)
    lq, _, _ = fit_table(w, ready, t)
    sq = lambda z: db(float((w ** 2).sum()), float(((z - w) ** 2).sum()))  # noqa: E731
    print(f"tied rtn {sq(rtn):.2f} dB  free {sq(fq):.2f}  lloyd {sq(lq):.2f}  | A-loss rtn {l_rtn:.4g} gptq {l_g:.4g} "
          f"refit {l_r:.4g}")
    assert l_g < l_rtn and l_r <= l_g * 1.001, "GPTQ / refit ordering"
    assert sq(fq) > sq(rtn) - 0.3 and sq(lq) > sq(rtn) - 0.3
    print("KTQ3S_SELFTEST_OK")


def main(argv=None) -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="/mnt/sdc/ml/qwen4/release/Qwen4-27B-A3B-Coder")
    ap.add_argument("--imatrix", default="/mnt/sdc/ml/qwen4/ternary_v2/cache_27b_razor/imatrix.gguf")
    ap.add_argument("--factors", default="/mnt/sdc/ml/qwen4/ternary_v2/kfac/factors_seqa_full")
    ap.add_argument("--layout", default="/mnt/sdc/ml/qwen4/ternary_v2/layout/layout_v2_experts_ptq1_mtp.pt")
    ap.add_argument("--seeds", default="/mnt/sdc/ml/qwen4/ternary_v2/seeds")
    ap.add_argument("--llama-cpp", default="/mnt/sdc/ml/llama.cpp-b12386")
    ap.add_argument("--out", default="/mnt/sdc/ml/ktq3/screen")
    ap.add_argument("--tensors", default="all")
    ap.add_argument("--arms", default="all")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument("--summary", action="store_true", help="only rebuild summary.json / summary.md")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        selftest()
    elif a.summary:
        summary(a)
    else:
        run(a)


if __name__ == "__main__":
    main()
