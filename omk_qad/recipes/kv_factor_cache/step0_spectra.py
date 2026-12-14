# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: N803, N806  (matrix notation: A, G, W, Σ)
"""bm-925 step 0: how compressible is the KV cache of Qwen3.8-27B (v6) under the K-FAC metric — CPU only.

Inputs, per full-attention layer (3, 7, ..., 63):
  * the v6 attention K-FAC factors (``omk_qad.kfac --groups attn``, factors_attn_w512_s2048, HF dataset
    ManniX-ITA/Qwen3.8-27B-Omnimerge-v6-KFAC-QAD-assets): ``attn_in_A`` (input covariance shared by q/k/v, 5120²),
    ``attn_k_G`` / ``attn_v_G`` (output-gradient covariance of k_proj / v_proj, 1024² = 4 KV heads × 256);
  * the v6 weights k_proj / v_proj (1024×5120) and k_norm (256), range-read from the HF safetensors.

Per layer, per KV head, for K and V: Σ = W A Wᵀ (where the values live) and G (what an error costs). The
sensitivity-weighted error of a cache approximation with noise covariance N is tr(G N) (the K-FAC quadratic).

A. Quantization (a b-bit uniform quantizer on a coordinate of variance s² leaves noise ∝ s² 4^-b; the common
   constant cancels in every ratio reported):
   * ``uniform``   fixed Hadamard rotation, same bits everywhere (KVarN today): noise isotropic, tr(Σ)/d · 4^-b per
                   coordinate → cost tr(G) tr(Σ)/d · 4^-b;
   * ``pca``       Σ eigenbasis, integer bits allocated by Σ alone (plain PCA, no G);
   * ``ideal``     the K-FAC basis (eigenvectors of G^½ Σ G^½, eigenvalues μ): integer bits per direction by greedy
                   marginal allocation (optimal for this separable convex problem), cap 8;
   * ``bands2`` / ``bands3``  the same basis, 2 or 3 contiguous bands of directions (sorted by μ), one integer width
                   per band (0 = not stored), exhaustive search — the form KVarN's record layout can carry (opencoti
                   #2846).
   K handling: the cached key is k_norm(k_proj h) then RoPE on dims [0, 64) with pairs (i, i+32). The factors are
   at the k_proj output, so K is mapped to cache coordinates by D = diag(1 + k_norm.weight) / rms (rms² ≈ tr Σ_head
   / 256; a linearisation of RMSNorm). The 192 non-rotary dims get a calibrated basis; the 32 rotary pairs rotate
   with position, so each pair is one isotropic 2-dim unit (rotation-averaged covariance) that can only take its own
   bit width. V has no norm and no rotation.

B. Factored latent KV: rank-r approximation of the projections under the metric, error = tail of the singular values
   of G^½ W A^½ (relative to tr(G W A Wᵀ)), for (i) K non-rotary rows of the 4 heads (768 rows), (ii) V (1024 rows),
   (iii) one joint latent for both (MLA-style), each against plain SVD of W (no A, no G) and A-only weighting
   (activation-aware, no G).

  python -m omk_qad.recipes.kv_factor_cache.step0_spectra fetch   OUT_DIR
  python -m omk_qad.recipes.kv_factor_cache.step0_spectra analyze OUT_DIR
"""
from __future__ import annotations

import argparse
import io
import itertools
import json
import os
import struct
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch

ASSETS = "https://huggingface.co/datasets/ManniX-ITA/Qwen3.8-27B-Omnimerge-v6-KFAC-QAD-assets/resolve/main/kfac/factors_attn_w512_s2048"
MODEL = "https://huggingface.co/ManniX-ITA/Qwen3.8-27B-Omnimerge-v6/resolve/main"
LAYERS = list(range(3, 64, 4))
HEADS, HD, ROT = 4, 256, 64
BUDGETS = (2.0, 3.0, 4.0)
BITS = (0, 1, 2, 3, 4, 5, 6, 8)


def log(*a):
    """Timestamped, flushed print."""
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def _get(url: str, rng: tuple[int, int] | None = None) -> bytes:
    tok = os.environ.get("HF_TOKEN")
    if not tok:
        raise SystemExit("HF_TOKEN must be exported")
    h = {"Authorization": f"Bearer {tok}"}
    if rng:
        h["Range"] = f"bytes={rng[0]}-{rng[1] - 1}"
    for attempt in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=300) as r:
                data = r.read()
            if rng and len(data) != rng[1] - rng[0]:
                raise OSError(f"short read {len(data)} != {rng[1] - rng[0]}")
            return data
        except Exception as e:  # noqa: PERF203 - retried, then raised
            if attempt == 4:
                raise
            log(f"retry {attempt + 1} {url.rsplit('/', 1)[-1]}: {e}")
            time.sleep(10 * (attempt + 1))
    raise AssertionError


def fetch(out: Path) -> None:
    """Slim factor files (in_A, k_G, v_G + scales, verified against the kfpack manifest) and the k/v weights."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from omk_qad import asset_pack as ap

    (out / "slim").mkdir(parents=True, exist_ok=True)
    (out / "packed").mkdir(exist_ok=True)
    man_p = out / "packed" / ap.MANIFEST
    if not man_p.exists():
        man_p.write_bytes(_get(f"{ASSETS}/{ap.MANIFEST}"))
    man = json.loads(man_p.read_text())["files"]
    idx = json.loads(_get(f"{MODEL}/model.safetensors.index.json"))["weight_map"]
    headers: dict[str, tuple[int, dict]] = {}
    for L in LAYERS:
        dst = out / "slim" / f"layer_{L:02d}.pt"
        if dst.exists():
            log(f"have {dst.name}")
            continue
        ent = man[f"layer_{L:02d}.pt"]
        pk = out / "packed" / f"layer_{L:02d}.pt.kfpack.zst"
        if not pk.exists() or ap._sha_file(pk) != ent["packed_sha256"]:
            tmp = pk.with_name(pk.name + ".partial")
            subprocess.run(["curl", "-sfL", "--retry", "5", "-H", f"Authorization: Bearer {os.environ['HF_TOKEN']}",
                            "-o", str(tmp), f"{ASSETS}/{pk.name}"], check=True)
            os.replace(tmp, pk)
        if ap._sha_file(pk) != ent["packed_sha256"]:
            raise SystemExit(f"STEP0_FAIL {pk.name}: packed sha256 differs from the manifest")
        data = subprocess.run(["zstd", "-d", "-q", "-c", str(pk)], check=True, capture_output=True).stdout
        obj = ap._unpack_obj(torch.load(io.BytesIO(data), map_location="cpu", weights_only=False))
        if ap._tensor_shas(obj) != ent["tensors"]:
            raise SystemExit(f"STEP0_FAIL {pk.name}: restored tensors differ from the manifest")
        assert obj["attn_kind"] == "full", (L, obj["attn_kind"])
        slim = {k: obj[k] for k in ("attn_in_A", "attn_in_A_scale", "attn_k_G", "attn_k_G_scale", "attn_v_G",
                                    "attn_v_G_scale", "attn_n", "meta")}
        pre = f"model.language_model.layers.{L}.self_attn."
        for name in ("k_proj.weight", "v_proj.weight", "k_norm.weight"):
            shard = idx[pre + name]
            if shard not in headers:
                n = struct.unpack("<Q", _get(f"{MODEL}/{shard}", (0, 8)))[0]
                headers[shard] = (8 + n, json.loads(_get(f"{MODEL}/{shard}", (8, 8 + n))))
            base, hdr = headers[shard]
            t = hdr[pre + name]
            assert t["dtype"] == "BF16", t
            a, b = t["data_offsets"]
            raw = _get(f"{MODEL}/{shard}", (base + a, base + b))
            w = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(t["shape"]).clone()
            slim["w_" + name.split(".")[0]] = w
        tmp = dst.with_name(dst.name + ".partial")
        torch.save(slim, tmp)
        os.replace(tmp, dst)
        log(f"STEP0_FETCHED layer {L}: factors verified ({obj['meta']['windows']}x{obj['meta']['seq']}, "
            f"n={obj['attn_n']}), k/v/k_norm weights {tuple(slim['w_k_proj'].shape)}")
    log("STEP0_FETCH_DONE")


# ---------------------------------------------------------------- analysis

def _sym(t, s) -> np.ndarray:
    m = t.double().numpy() * float(s)
    return (m + m.T) / 2


def _psd_sqrt(m: np.ndarray) -> np.ndarray:
    w, v = np.linalg.eigh(m)
    return (v * np.sqrt(np.clip(w, 0, None))) @ v.T


def greedy_bits(mu: np.ndarray, dims: np.ndarray, total: float, cap: int = 8) -> np.ndarray:
    """Integer bits per unit minimising sum(mu_i * dims_i * 4^-b_i) at sum(b_i * dims_i) <= total.

    Unit i has ``dims[i]`` coordinates. Greedy on the cost drop per bit spent (mu_i * 0.75 * 4^-b_i), which is optimal
    for this separable convex problem.
    """
    b = np.zeros(len(mu), dtype=int)
    spent = 0.0
    while True:
        gain = np.where((b < cap) & (spent + dims <= total + 1e-9), mu * 0.75 * 4.0 ** -b, -1.0)
        i = int(np.argmax(gain))
        if gain[i] <= 0:
            return b
        b[i] += 1
        spent += dims[i]


def cost(mu, dims, b) -> float:
    """Total sensitivity-weighted cost of an integer bit assignment."""
    return float(np.sum(mu * dims * 4.0 ** -np.asarray(b, dtype=float)))


def band_search(mu: np.ndarray, dims: np.ndarray, total: float, nb: int, step: int = 8):
    """Best ``nb`` contiguous bands over units sorted by mu (desc), one width per band from BITS, budget ``total``."""
    order = np.argsort(-mu)
    m, d = mu[order], dims[order]
    cd = np.concatenate([[0], np.cumsum(d)])
    cm = np.concatenate([[0], np.cumsum(m * d)])
    n = len(m)
    cuts = list(range(step, n, step))
    best = (np.inf, None)
    for bounds in itertools.combinations(cuts, nb - 1):
        edges = (0, *bounds, n)
        segd = np.array([cd[edges[k + 1]] - cd[edges[k]] for k in range(nb)])
        segm = np.array([cm[edges[k + 1]] - cm[edges[k]] for k in range(nb)])
        for ws in itertools.product(BITS, repeat=nb):
            if any(ws[k] < ws[k + 1] for k in range(nb - 1)):
                continue  # widths never increase down the sorted spectrum
            if float(np.dot(segd, ws)) > total + 1e-9:
                continue
            c = float(np.dot(segm, 4.0 ** -np.asarray(ws, dtype=float)))
            if c < best[0]:
                best = (c, {"edges_dims": [int(cd[e]) for e in edges], "bits": list(ws)})
    return best


def quant_report(Sig: np.ndarray, G: np.ndarray, rot_pairs: int) -> dict:
    """Σ, G in cache coordinates (d×d); the first 2*rot_pairs dims are RoPE pairs (i, i+rot_pairs)."""
    d = Sig.shape[0]
    r = 2 * rot_pairs
    units_mu, units_dim = [], []
    for i in range(rot_pairs):  # rotation-averaged isotropic 2-dim units
        ix = [i, i + rot_pairs]
        units_mu.append((np.trace(G[np.ix_(ix, ix)]) / 2) * (np.trace(Sig[np.ix_(ix, ix)]) / 2))
        units_dim.append(2)
    S2, G2 = Sig[r:, r:], G[r:, r:]
    Gh = _psd_sqrt(G2)
    mu_nr = np.clip(np.linalg.eigvalsh(Gh @ S2 @ Gh), 0, None)
    units_mu += list(mu_nr)
    units_dim += [1] * (d - r)
    mu, dims = np.array(units_mu), np.array(units_dim, dtype=float)
    # plain PCA: Σ eigenbasis on the non-rotary block, bits by Σ eigenvalue only, scored under G
    lam, V = np.linalg.eigh(S2)
    lam = np.clip(lam, 0, None)
    gdir = np.einsum("ij,jk,ki->i", V.T, G2, V)
    rot_s = [np.trace(Sig[np.ix_([i, i + rot_pairs], [i, i + rot_pairs])]) / 2 for i in range(rot_pairs)]
    pca_mu_alloc = np.array(rot_s + list(lam))  # bits by variance only
    pca_mu_cost = np.array(units_mu[:rot_pairs] + list(lam * gdir))  # scored under G
    out = {"trG_trS_over_d": float(np.trace(G) * np.trace(Sig) / d),
           "mu_sorted_nonrot": np.sort(mu_nr)[::-1].tolist(), "rot_unit_mu": units_mu[:rot_pairs]}
    for B in BUDGETS:
        tot = B * d
        uni = float(np.trace(G) * np.trace(Sig) / d * 4.0 ** -B)
        bp = greedy_bits(pca_mu_alloc, dims, tot)
        pca = cost(pca_mu_cost, dims, bp)
        bi = greedy_bits(mu, dims, tot)
        ideal = cost(mu, dims, bi)
        b2 = band_search(mu, dims, tot, 2)
        b3 = band_search(mu, dims, tot, 3)
        out[f"b{B:g}"] = {
            "uniform": uni, "pca": pca, "ideal": ideal, "bands2": b2[0], "bands3": b3[0],
            "bands2_layout": b2[1], "bands3_layout": b3[1],
            "ideal_bits_hist": {int(k): int(v) for k, v in zip(*np.unique(np.repeat(bi, dims.astype(int)),
                                                                           return_counts=True))},
        }
    return out


def lowrank_report(W: np.ndarray, G: np.ndarray, Ah: np.ndarray, ranks) -> dict:
    """Relative sensitivity-weighted error tr(G E A Eᵀ) / tr(G W A Wᵀ) of rank-r approximations of W (rows = outputs).

    ``kfac``: best rank r under the metric (tail of the singular values of G^½ W A^½). ``plain``: truncated SVD of W.
    ``act_only``: truncated SVD of W A^½ (activation-aware, no G). Both baselines are projections U_r U_rᵀ W on the
    left, so their error is ||G^½ (I - U_r U_rᵀ) W A^½||² without any 5120² product per rank.
    """
    Gh = _psd_sqrt(G)
    WAh = W @ Ah
    M = Gh @ WAh
    total = float(np.sum(M * M))
    s2 = np.linalg.svd(M, compute_uv=False) ** 2
    U0 = np.linalg.svd(W, full_matrices=False)[0]
    Ua = np.linalg.svd(WAh, full_matrices=False)[0]

    def err_proj(U):
        R = M - (Gh @ U) @ (U.T @ WAh)
        return float(np.sum(R * R)) / total

    res = {"total": total, "kfac": {}, "plain": {}, "act_only": {}}
    for r in ranks:
        if r > min(W.shape):
            continue
        res["kfac"][r] = float(s2[r:].sum() / s2.sum())
        res["plain"][r] = err_proj(U0[:, :r])
        res["act_only"][r] = err_proj(Ua[:, :r])
    return res


def analyze(out: Path) -> None:
    """Write step0_report.json: quantization costs (A) and low-rank errors (B) per full-attention layer."""
    from threadpoolctl import threadpool_limits

    threadpool_limits(int(os.environ.get("STEP0_THREADS", "4")))  # solidpc: never sustained all-core load
    rep = {"layers": {}}
    ranks = (32, 64, 128, 192, 256, 320, 384, 512, 768)
    for L in LAYERS:
        f = torch.load(out / "slim" / f"layer_{L:02d}.pt", map_location="cpu", weights_only=False)
        A = _sym(f["attn_in_A"], f["attn_in_A_scale"])
        GK = _sym(f["attn_k_G"], f["attn_k_G_scale"])
        GV = _sym(f["attn_v_G"], f["attn_v_G_scale"])
        Wk = f["w_k_proj"].double().numpy()
        Wv = f["w_v_proj"].double().numpy()
        gain = 1.0 + f["w_k_norm"].double().numpy()
        t0 = time.time()
        Ah = _psd_sqrt(A)
        lay = {"K": [], "V": []}
        for h in range(HEADS):
            sl = slice(h * HD, (h + 1) * HD)
            Sk = Wk[sl] @ A @ Wk[sl].T
            rms2 = np.trace(Sk) / HD
            D = gain / np.sqrt(rms2)
            Sk_c = (Sk * D[:, None]) * D[None, :]
            Gk_c = (GK[sl, sl] / D[:, None]) / D[None, :]
            lay["K"].append(quant_report(Sk_c, Gk_c, ROT // 2))
            Sv = Wv[sl] @ A @ Wv[sl].T
            lay["V"].append(quant_report(Sv, GV[sl, sl], 0))
        nr = np.concatenate([np.arange(h * HD + ROT, (h + 1) * HD) for h in range(HEADS)])
        lay["lowrank_K_nonrot"] = lowrank_report(Wk[nr], GK[np.ix_(nr, nr)], Ah, ranks)
        lay["lowrank_V"] = lowrank_report(Wv, GV, Ah, ranks)
        Wj = np.vstack([Wk[nr], Wv])
        Gj = np.zeros((len(Wj), len(Wj)))
        Gj[: len(nr), : len(nr)] = GK[np.ix_(nr, nr)]
        Gj[len(nr):, len(nr):] = GV
        lay["lowrank_joint"] = lowrank_report(Wj, Gj, Ah, ranks)
        rep["layers"][L] = lay
        b3 = lambda kv, k: np.mean([x["b3"][k] / x["b3"]["uniform"] for x in lay[kv]])  # noqa: E731
        log(f"STEP0_LAYER {L} ({time.time() - t0:.0f}s) 3-bit cost vs uniform: K pca {b3('K', 'pca'):.3f} "
            f"ideal {b3('K', 'ideal'):.3f} bands3 {b3('K', 'bands3'):.3f} | V pca {b3('V', 'pca'):.3f} "
            f"ideal {b3('V', 'ideal'):.3f} bands3 {b3('V', 'bands3'):.3f} | joint latent r256 err "
            f"kfac {lay['lowrank_joint']['kfac'].get(256, float('nan')):.4f} plain "
            f"{lay['lowrank_joint']['plain'].get(256, float('nan')):.4f}")
        (out / "step0_report.json").write_text(json.dumps(rep, indent=1))
    log("STEP0_ANALYZE_DONE")


def main(argv=None) -> None:
    """CLI entry."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("fetch", "analyze"))
    ap.add_argument("out")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (fetch if a.cmd == "fetch" else analyze)(out)


if __name__ == "__main__":
    main()
