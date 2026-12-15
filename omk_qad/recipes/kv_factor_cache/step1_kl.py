# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: N803, N806  (matrix notation: A, G, W, Σ, T)
"""bm-925 step 1: MEASURED KL of KV-cache quantization schemes on the v6 held-out windows (GPU).

The v6 BF16 text model runs the QAD cache's ``eval.pt`` windows (16,384 tokens, teacher top-64 log-probs of the same
model). A wrapper around the SDPA attention function quantizes K and V of the full-attention layers exactly where the
cache holds them (K after k_norm and RoPE, V after v_proj), then dequantizes them, so every query attends to the
quantized cache. KL(teacher || model) over the top-64 + rest bin is measured on the scored positions, as omk_qad's
eval does; the unquantized pass is the reference (its KL is the BF16-vs-cache numerical floor).

Schemes, per full-attention layer and KV head (the step-0 maths, ``step0_spectra``):
  * ``uniform``  orthonormal Walsh-Hadamard (KVarN's fixed rotation), the same bits on every coordinate;
  * ``pca``      Σ eigenbasis, per-coordinate static standardisation, integer bits by Σ eigenvalue (greedy);
  * ``ideal``    K-FAC basis y = Uᵀ G^½ x (eigenvectors of G^½ Σ G^½), standardised, integer bits per direction;
  * ``bands2`` / ``bands3``  the K-FAC basis with 2 / 3 contiguous bit bands (the layout KVarN can carry).
For K the 32 RoPE pairs (dims i, i+32 of [0, 64)) keep the identity basis in every calibrated scheme (they rotate
with position), one width per pair. Every scheme uses the same quantizer (``HeadQuant``): coordinates ordered by
(bits, variance) descending, groups of 32 share one per-token RMS scale, MSE-optimal Gaussian step per bit width,
b = 0 drops the coordinate.

Factor sources: ``--slim`` (step 0: Σ = W A Wᵀ from the weight factors; K's pre-norm G mapped through k_norm, valid
on layers 3-19 only, and measured to misplace K's sensitivity) or ``--cachefac`` (step 1b: S and G measured on the
cached K / V themselves, every full-attention layer for both).

Runs: ``base``, then ``{v,k}_{scheme}_{bits}`` for ``--which`` x ``--schemes`` x ``--budgets`` (default: all,
2 / 3 / 4 bits per coordinate on average). ``--eval`` may also be a long-context reference (``step1_long_ref``).

  python -m omk_qad.recipes.kv_factor_cache.step1_kl --model V6_DIR --eval CACHE/eval.pt \
      (--slim STEP0/slim | --cachefac STEP1B/cache_factors.pt) --out OUT [--rows 24] [--device cuda:0]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from omk_qad.losses import kl_topk_rest
from omk_qad.ptq import load_text_causal_lm
from omk_qad.recipes.kv_factor_cache.step0_spectra import (
    HD,
    HEADS,
    LAYERS,
    ROT,
    _psd_sqrt,
    _sym,
    band_search,
    greedy_bits,
)

K_LAYERS = (3, 7, 11, 15, 19)
SCHEMES = ("uniform", "pca", "ideal", "bands2", "bands3")
BUDGETS = (2, 3, 4)
GROUP = 32


def log(*a):
    """Timestamped, flushed print."""
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def hadamard(n: int) -> np.ndarray:
    """Orthonormal Sylvester Hadamard matrix of order n (a power of two)."""
    H = np.array([[1.0]])
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return H / math.sqrt(n)


def _eig_desc(M: np.ndarray):
    w, v = np.linalg.eigh(M)
    o = np.argsort(-w)
    return np.clip(w[o], 0, None), v[:, o]


def build_scheme(Sig: np.ndarray, G: np.ndarray, rot_pairs: int, scheme: str, budget: float) -> dict:
    """Forward transform T, inverse Tinv, per-coordinate bits and std of y = T x for one KV head (d = 256)."""
    d = Sig.shape[0]
    r = 2 * rot_pairs
    if scheme == "uniform":
        H = hadamard(d)
        return {"T": H, "Tinv": H.T, "bits": np.full(d, int(budget)), "std": np.ones(d), "var": np.diag(H @ Sig @ H.T)}
    T = np.zeros((d, d))
    Tinv = np.zeros((d, d))
    unit_mu, unit_var, unit_dims, unit_coords = [], [], [], []
    for i in range(rot_pairs):  # RoPE pairs: identity basis, one unit of 2 coordinates
        ix = [i, i + rot_pairs]
        T[ix, ix] = 1.0
        Tinv[ix, ix] = 1.0
        v = np.trace(Sig[np.ix_(ix, ix)]) / 2
        g = np.trace(G[np.ix_(ix, ix)]) / 2
        unit_mu.append(g * v if scheme != "pca" else v)
        unit_var.append(v)
        unit_dims.append(2)
        unit_coords.append(ix)
    S2, G2 = Sig[r:, r:], G[r:, r:]
    if scheme == "pca":
        lam, V = _eig_desc(S2)
        B, Binv, var, mu = V.T, V, lam, lam
    else:
        Gh = _psd_sqrt(G2)
        gw, gv = np.linalg.eigh(G2)
        floor = gw.max() * 1e-8
        Ghi = (gv / np.sqrt(np.clip(gw, floor, None))) @ gv.T
        mu, U = _eig_desc(Gh @ S2 @ Gh)
        B, Binv = U.T @ Gh, Ghi @ U
        var = mu  # var(y_i) = u_iᵀ G^½ Σ G^½ u_i = μ_i
    T[r:, r:] = B
    Tinv[r:, r:] = Binv
    for j in range(d - r):
        unit_mu.append(mu[j])
        unit_var.append(var[j])
        unit_dims.append(1)
        unit_coords.append([r + j])
    mu_a, dims = np.array(unit_mu), np.array(unit_dims, dtype=float)
    if scheme in ("pca", "ideal"):
        ub = greedy_bits(mu_a, dims, budget * d)
    else:
        nb = 2 if scheme == "bands2" else 3
        _, lay = band_search(mu_a, dims, budget * d, nb)
        order = np.argsort(-mu_a)
        cd = np.concatenate([[0], np.cumsum(dims[order])])
        ub = np.zeros(len(mu_a), dtype=int)
        edges = lay["edges_dims"]
        for k, w in enumerate(lay["bits"]):
            sel = (cd[:-1] >= edges[k]) & (cd[:-1] < edges[k + 1])
            ub[order[sel]] = w
    bits = np.zeros(d, dtype=int)
    std = np.ones(d)
    for u, cs in enumerate(unit_coords):
        for c in cs:
            bits[c] = ub[u]
            std[c] = math.sqrt(max(unit_var[u], 1e-30))
    return {"T": T, "Tinv": Tinv, "bits": bits, "std": std, "var": np.array([unit_var[u] for u, cs in
                                                                            enumerate(unit_coords) for _ in cs])}


# Step of the MSE-optimal uniform quantizer of a unit Gaussian with 2^b levels (Max 1960), b = 1..8.
GAUSS_STEP = {1: 1.596, 2: 0.9957, 3: 0.5860, 4: 0.3352, 5: 0.1881, 6: 0.1041, 7: 0.0568, 8: 0.0307}


class HeadQuant:
    """Torch-side quantize/dequantize of one KV head's vectors [..., 256] under a scheme.

    Every scheme uses the same quantizer: coordinates ordered by (bits, variance) descending, groups of 32 share one
    per-token RMS scale s; a b-bit coordinate takes 2^b uniform levels (k - (2^b - 1) / 2) * step_b * s with the
    MSE-optimal Gaussian step for b (a 1-bit coordinate is ±0.798 s, not ±absmax), b = 0 drops it. The first version
    used an absmax scale, which at 1 bit gives ~2.3x the error of dropping the coordinate and penalised every scheme
    that spends 1 bit on its tail (2026-12-15, step1_results.absmax_quantizer_partial.json).
    """

    def __init__(self, sch: dict, device):
        """Precompute the standardised, reordered transform and the per-coordinate levels and steps."""
        bits, std = sch["bits"], sch["std"]
        order = np.lexsort((-sch["var"], -bits))  # bits desc, then variance desc
        f32 = torch.float32
        self.T = torch.tensor((sch["T"] / std[:, None])[order], dtype=f32, device=device)
        self.Tinv = torch.tensor((sch["Tinv"] * std[None, :])[:, order], dtype=f32, device=device)
        b = bits[order]
        self.half = torch.tensor((2.0 ** b - 1) / 2, dtype=f32, device=device)
        self.step = torch.tensor([GAUSS_STEP.get(int(x), 1.0) for x in b], dtype=f32, device=device)
        self.keep = torch.tensor(b > 0, device=device)
        self.n_bits = int(bits.sum())

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """Quantize-dequantize ``x`` [..., 256] (returns the cache value the attention would read)."""
        shp = x.shape
        y = x.float().reshape(-1, shp[-1]) @ self.T.T
        yg = y.view(y.shape[0], -1, GROUP)
        s = yg.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-12)
        st = self.step.view(-1, GROUP) * s
        h = self.half.view(-1, GROUP)
        q = torch.minimum(torch.maximum(torch.round(yg / st + h), torch.zeros_like(h)), 2 * h)
        deq = torch.where(self.keep.view(-1, GROUP), (q - h) * st, torch.zeros_like(yg))
        return (deq.view(y.shape) @ self.Tinv.T).view(shp).to(x.dtype)


def split_alpha(scheme: str) -> tuple[str, float]:
    """``ideal_a050`` -> ("ideal", 0.50): the scheme with its sensitivity factor blended toward the identity."""
    if "_a" in scheme:
        base, a = scheme.rsplit("_a", 1)
        return base, int(a) / 100
    return scheme, 0.0


def blend_g(G: np.ndarray, alpha: float) -> np.ndarray:
    """(1 - α) G / mean-eig(G) + α I: α = 0 is the K-FAC factor, α = 1 turns ``ideal`` into a Σ-eigenbasis (PCA).

    For K the second-order model is not exact (K enters through softmax(qᵀk), V linearly): step 1 rerun with the
    cache-coordinate factors still put every factor scheme on K behind plain PCA, so α scans between the two.
    """
    if alpha <= 0:
        return G
    d = G.shape[0]
    return (1 - alpha) * G / (np.trace(G) / d) + alpha * np.eye(d)


def make_quantizers(slim: Path | None, scheme: str, budget: float, which: str, device, cachefac=None) -> dict:
    """{(layer, 'k'|'v'): [HeadQuant x 4]} for the layers this run quantizes."""
    out = {}
    scheme, alpha = split_alpha(scheme)
    if cachefac is not None:  # step 1b: S and G measured in cache coordinates, every full-attention layer
        for i, L in enumerate(cachefac["layers"]):
            qs = []
            for h in range(HEADS):
                S = cachefac[which + "S"][i, h].double().numpy()
                G = blend_g(cachefac[which + "G"][i, h].double().numpy(), alpha)
                qs.append(HeadQuant(build_scheme(S, G, ROT // 2 if which == "k" else 0, scheme, budget), device))
            out[(L, which)] = qs
        return out
    layers = LAYERS if which == "v" else K_LAYERS
    for L in layers:
        f = torch.load(slim / f"layer_{L:02d}.pt", map_location="cpu", weights_only=False)
        A = _sym(f["attn_in_A"], f["attn_in_A_scale"])
        if which == "v":
            Gf, W = _sym(f["attn_v_G"], f["attn_v_G_scale"]), f["w_v_proj"].double().numpy()
        else:
            Gf, W = _sym(f["attn_k_G"], f["attn_k_G_scale"]), f["w_k_proj"].double().numpy()
            gain = 1.0 + f["w_k_norm"].double().numpy()
        qs = []
        for h in range(HEADS):
            sl = slice(h * HD, (h + 1) * HD)
            S = W[sl] @ A @ W[sl].T
            G = Gf[sl, sl]
            if which == "k":  # cache coordinates: k_norm linearised (D = gain / rms), step 0
                D = gain / math.sqrt(np.trace(S) / HD)
                S = (S * D[:, None]) * D[None, :]
                G = (G / D[:, None]) / D[None, :]
            qs.append(HeadQuant(build_scheme(S, G, ROT // 2 if which == "k" else 0, scheme, budget), device))
        out[(L, which)] = qs
    return out


class KVHook:
    """Wraps the SDPA attention function: quantize K / V of the configured full-attention layers before attention."""

    def __init__(self):
        """No quantizers until ``qmap`` is set; ``calls`` counts quantized tensors (a liveness check)."""
        self.qmap: dict = {}
        self.calls = 0
        self.gmap: dict = {}  # (layer, 'k'|'v') -> [G_h on device]: --diag accumulates the real error under G
        self.diag: dict = {}

    def install(self):
        """Replace the global SDPA attention function with the quantizing wrapper (process-wide)."""
        from transformers.modeling_utils import AttentionInterface

        orig = AttentionInterface._global_mapping["sdpa"]

        def wrapped(module, query, key, value, *a, **kw):
            li = getattr(module, "layer_idx", None)
            if self.qmap:
                if (li, "k") in self.qmap:
                    key = self._quant(li, "k", key)
                if (li, "v") in self.qmap:
                    value = self._quant(li, "v", value)
            return orig(module, query, key, value, *a, **kw)

        AttentionInterface._global_mapping["sdpa"] = wrapped

    def _quant(self, li: int, w: str, t: torch.Tensor) -> torch.Tensor:
        """Quantize-dequantize every KV head of ``t`` [B, H, S, D]; with ``gmap`` also add up eᵀGe and eᵀe."""
        outs = []
        for h, q in enumerate(self.qmap[(li, w)]):
            x = t[:, h]
            xq = q(x)
            if (li, w) in self.gmap:
                e = (xq.float() - x.float()).reshape(-1, x.shape[-1])
                d = self.diag.setdefault(f"{w}{li}", [0.0, 0.0, 0])
                d[0] += float(((e @ self.gmap[(li, w)][h]) * e).sum())
                d[1] += float((e * e).sum())
                d[2] += e.shape[0]
            outs.append(xq)
        self.calls += 1
        return torch.stack(outs, 1)


@torch.no_grad()
def run_pass(model, ev: dict, rows: list[int], device, chunk: int = 2048) -> dict:
    """Mean top-64+rest KL and top-1 agreement over the scored positions of ``rows``."""
    lm_head = model.get_output_embeddings()
    n, kl_sum, top1 = 0, 0.0, 0
    for r in rows:
        x = ev["x"][r : r + 1].long().to(device)
        want = (ev["role"][r, 1:] > 0).to(device)
        hs = model.model(input_ids=x, use_cache=False).last_hidden_state[0, :-1]
        pos = torch.nonzero(want).squeeze(1)
        for s in range(0, len(pos), chunk):
            p = pos[s : s + chunk]
            logits = lm_head(hs[p]).float()
            ti = ev["idx"][r][p.cpu()].to(device)
            tv = ev["val"][r][p.cpu()].to(device)
            kl = kl_topk_rest(logits, ti, tv)
            kl_sum += float(kl.sum())
            top1 += int((logits.argmax(-1) == ti[:, 0].long()).sum())
            n += len(p)
    return {"n": n, "kl": kl_sum / n, "top1": top1 / n}


def main(argv=None) -> None:
    """CLI entry: base pass, then V-all-layers and K-layers-3-19 runs per scheme and budget (resumable)."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--eval", required=True)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--slim", help="step 0 slim factor dir (layer_NN.pt)")
    src.add_argument("--cachefac", help="step 1b cache_factors.pt (S, G measured on the cached K / V)")
    ap.add_argument("--which", default="v,k")
    ap.add_argument("--schemes", default=",".join(SCHEMES))
    ap.add_argument("--budgets", default=",".join(map(str, BUDGETS)))
    ap.add_argument("--diag", action="store_true", help="with --cachefac: also record the real quantization error "
                    "weighted by G (gerr) and unweighted (mse) per layer, per run: does the second-order model rank "
                    "the schemes like the measured KL?")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", type=int, default=24, help="eval rows used, spread evenly over the families")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res_p = out / "step1_results.json"
    res = json.loads(res_p.read_text()) if res_p.exists() else {}
    ev = torch.load(a.eval, weights_only=False)
    fam = ev["family"].tolist()
    per = max(1, a.rows // len(ev["families"]))
    rows = [r for f in range(len(ev["families"])) for r in [i for i, x in enumerate(fam) if x == f][:per]]
    log(f"STEP1_START rows {len(rows)} ({per} per family) of {len(fam)}; scored positions in them "
        f"{int(sum((ev['role'][r, 1:] > 0).sum() for r in rows))}")
    model, _ = load_text_causal_lm(a.model, a.device)
    assert model.config._attn_implementation == "sdpa", model.config._attn_implementation
    hook = KVHook()
    hook.install()
    runs = [("base", "-", 0, "-")]
    budgets = [int(b) for b in a.budgets.split(",")]
    for w in a.which.split(","):
        runs += [(f"{w}_{s}_{b}", s, b, w) for b in budgets for s in a.schemes.split(",")]
    slim = Path(a.slim) if a.slim else None
    cf = torch.load(a.cachefac, weights_only=False) if a.cachefac else None
    if cf is not None:
        log(f"STEP1_FACTORS cachefac {a.cachefac}: layers {cf['layers']}, {cf['tokens']} tokens, args {cf['args']}")
    for name, s, b, which in runs:
        if name in res:
            log(f"STEP1_SKIP {name} (done)")
            continue
        t0 = time.time()
        hook.qmap = {} if which == "-" else make_quantizers(slim, s, b, which, a.device, cf)
        hook.calls = 0
        hook.diag = {}
        hook.gmap = {}
        if a.diag and cf is not None and which != "-":
            for i, L in enumerate(cf["layers"]):
                hook.gmap[(L, which)] = [cf[which + "G"][i, h].float().to(a.device) for h in range(HEADS)]
        m = run_pass(model, ev, rows, a.device)
        want_calls = len(rows) * len(hook.qmap)
        if hook.calls != want_calls:
            raise SystemExit(f"STEP1_FAIL {name}: quantizer ran {hook.calls} times, expected {want_calls}")
        m.update(scheme=s, bits=b, which=which, secs=round(time.time() - t0, 1))
        if hook.diag:
            m["diag"] = {k: {"gerr": v[0] / v[2], "mse": v[1] / v[2]} for k, v in hook.diag.items()}
            m["gerr"] = sum(v["gerr"] for v in m["diag"].values())
            m["mse"] = sum(v["mse"] for v in m["diag"].values())
        if "base" in res and name != "base":
            m["dkl"] = m["kl"] - res["base"]["kl"]
        res[name] = m
        tmp = res_p.with_name(res_p.name + ".partial")
        tmp.write_text(json.dumps(res, indent=1))
        os.replace(tmp, res_p)
        extra = f" gerr {m['gerr']:.4e} mse {m['mse']:.2f}" if "gerr" in m else ""
        log(f"STEP1_RUN {name}: KL {m['kl']:.5f} (+{m.get('dkl', 0):.5f}) top1 {m['top1']:.4f} {m['secs']}s{extra}")
    log("STEP1_DONE")


if __name__ == "__main__":
    main()
