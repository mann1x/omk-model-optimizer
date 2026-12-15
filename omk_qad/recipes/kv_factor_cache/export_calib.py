# SPDX-License-Identifier: Apache-2.0
"""bm-925 step 2 hand-off: the KV calibration sidecar for an engine prototype (KVarN), plus its reference check.

For every full-attention layer, cache tensor (k / v) and KV head, the sidecar (safetensors) holds the transform of
step 1's ``HeadQuant`` exactly as the measured KL used it, already standardised and reordered:

  ``kvf.blk.{L}.{k|v}.fwd``  float32 [n_kv, 256, 256]   z = fwd @ x      (x: one head's cached vector, HF dim order)
  ``kvf.blk.{L}.{k|v}.inv``  float32 [n_kv, 256, 256]   x̂ = inv @ ẑ      (inv @ fwd = I)
  ``kvf.blk.{L}.{k|v}.order.{scheme}{budget}``  int16 [n_kv, 256]   y = z[order]: the quantizer's coordinate order
  ``kvf.blk.{L}.{k|v}.bits.{scheme}{budget}``   uint8 [n_kv, 256]   bits of y[j], non-increasing in j

The basis (fwd / inv, standardised) is shared by every scheme and budget; only the order and the bits differ (an engine
folds the order into fwd / inv at load: fwd[order], inv[:, order]).

Quantizer (the same for every scheme, step 1 ``HeadQuant``): y is split into 8 groups of 32 consecutive coordinates;
each group, per token, gets one scale s = sqrt(mean(y_g²)); coordinate j with b = bits[j] > 0 stores
q = clamp(round(y / (step_b s) + (2^b - 1) / 2), 0, 2^b - 1) and decodes ŷ = (q - (2^b - 1) / 2) step_b s, with
step_b the MSE-optimal uniform step of a unit Gaussian (``GAUSS_STEP``, metadata); b = 0 is not stored (ŷ = 0).
An absmax scale instead of the RMS one makes every calibrated scheme lose to uniform (1-bit coordinates), measured.

K is the key AFTER k_norm and RoPE (what the cache holds); its 32 RoPE pairs (dims i, i + 32, i < 32) keep the
identity basis. One basis serves every budget of a scheme family (the bits are monotone in the basis order).

  python -m omk_qad.recipes.kv_factor_cache.export_calib --cachefac STEP1B/cache_factors.pt --out kvf_v6.safetensors \
      [--schemes ideal,bands3 --budgets 2,3,4] [--k-schemes ideal_a075,bands3_a075 --v-schemes ideal,bands3]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from omk_qad.recipes.kv_factor_cache.step0_spectra import HD, HEADS, ROT
from omk_qad.recipes.kv_factor_cache.step1_kl import (
    GAUSS_STEP,
    GROUP,
    HeadQuant,
    blend_g,
    build_scheme,
    split_alpha,
)


def reference_dequant(fwd: np.ndarray, inv: np.ndarray, bits: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Numpy reference of the sidecar's quantizer (the spec an engine port must match), x [n, 256]."""
    y = x @ fwd.T
    yg = y.reshape(len(y), -1, GROUP)
    s = np.sqrt((yg**2).mean(-1, keepdims=True)).clip(1e-12)
    b = bits.reshape(-1, GROUP)
    step = np.vectorize(lambda v: GAUSS_STEP.get(int(v), 1.0))(b) * s
    h = (2.0**b - 1) / 2
    q = np.clip(np.round(yg / step + h), 0, 2 * h)
    deq = np.where(b > 0, (q - h) * step, 0.0)
    return deq.reshape(y.shape) @ inv.T


def main(argv=None) -> None:
    """CLI entry point (see the module docstring)."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cachefac", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--schemes", default="ideal,bands3", help="schemes for K and V (step1_kl names, e.g. ideal_a075)")
    ap.add_argument("--k-schemes", default=None, help="K only (default --schemes); one blend per family")
    ap.add_argument("--v-schemes", default=None, help="V only (default --schemes)")
    ap.add_argument("--budgets", default="2,3,4")
    ap.add_argument("--model-name", default="Qwen3.8-27B-Omnimerge-v6")
    a = ap.parse_args(argv)
    cf = torch.load(a.cachefac, weights_only=False)
    rng = np.random.default_rng(0)
    tensors, worst = {}, 0.0
    for i, li in enumerate(cf["layers"]):
        for w in ("k", "v"):
            fwd, inv, bitsd, orderd = [], [], {}, {}
            for h in range(HEADS):
                S = cf[w + "S"][i, h].double().numpy()  # noqa: N806
                G = cf[w + "G"][i, h].double().numpy()  # noqa: N806
                rp = ROT // 2 if w == "k" else 0
                base = None
                schemes = (a.k_schemes if w == "k" else a.v_schemes) or a.schemes
                for sch in schemes.split(","):
                    base_sch, alpha = split_alpha(sch)
                    for b in map(int, a.budgets.split(",")):
                        sc = build_scheme(S, blend_g(G, alpha), rp, base_sch, b)
                        hq = HeadQuant(sc, "cpu")
                        f, v = sc["T"] / sc["std"][:, None], sc["Tinv"] * sc["std"][None, :]
                        if base is None:
                            base = (f, v)
                        elif not (np.allclose(f, base[0], atol=1e-6) and np.allclose(v, base[1], atol=1e-6)):
                            raise SystemExit(f"EXPORT_FAIL layer {li} {w} head {h}: {sch}{b} basis differs from the "
                                             "first scheme's; export them as separate families")
                        order = np.lexsort((-sc["var"], -sc["bits"]))  # HeadQuant's order
                        bits = torch.tensor(sc["bits"][order], dtype=torch.uint8)
                        if not torch.equal(bits, (hq.half * 2 + 1).log2().round().to(torch.uint8)):
                            raise SystemExit(f"EXPORT_FAIL layer {li} {w} head {h} {sch}{b}: order/bits != HeadQuant")
                        bitsd.setdefault(f"{sch}{b}", []).append(bits)
                        orderd.setdefault(f"{sch}{b}", []).append(torch.tensor(order, dtype=torch.int16))
                        x = rng.multivariate_normal(np.zeros(HD), S + 1e-9 * np.trace(S) * np.eye(HD), 256)
                        ref = reference_dequant(f[order], v[:, order], bits.numpy(), x)
                        got = hq(torch.tensor(x, dtype=torch.float32)).double().numpy()
                        fo = f[order]  # compare in quantizer space: a float32 rounding-boundary flip moves one code
                        d = np.abs(ref @ fo.T - got @ fo.T) > 1e-3
                        worst = max(worst, float(d.mean()))
                fwd.append(torch.tensor(base[0], dtype=torch.float32))
                inv.append(torch.tensor(base[1], dtype=torch.float32))
            tensors[f"kvf.blk.{li}.{w}.fwd"] = torch.stack(fwd).contiguous()
            tensors[f"kvf.blk.{li}.{w}.inv"] = torch.stack(inv).contiguous()
            for key, bl in bitsd.items():
                tensors[f"kvf.blk.{li}.{w}.bits.{key}"] = torch.stack(bl).contiguous()
                tensors[f"kvf.blk.{li}.{w}.order.{key}"] = torch.stack(orderd[key]).contiguous()
    if worst > 1e-3:
        raise SystemExit(f"EXPORT_FAIL numpy reference vs HeadQuant: {worst:.2e} of the codes differ (> 1e-3)")
    meta = {"model": a.model_name, "layers": json.dumps(cf["layers"]), "n_kv": str(HEADS), "head_dim": str(HD),
            "group": str(GROUP), "gauss_step": json.dumps(GAUSS_STEP), "rope_dims": f"0..{ROT - 1} (pairs i, i+32)",
            "k_point": "after k_norm and RoPE", "v_point": "after v_proj", "dim_order": "HF",
            "k_schemes": a.k_schemes or a.schemes, "v_schemes": a.v_schemes or a.schemes,
            "blend": "<scheme>_aNNN: G -> (1 - NNN/100) G / mean-eig(G) + NNN/100 I before the basis is built",
            "budgets": a.budgets, "factors": json.dumps(cf["args"]),
            "factor_tokens": str(cf["tokens"]), "bm": "bm-925", "ref_check_code_mismatch": f"{worst:.2e}"}
    save_file(tensors, a.out, metadata=meta)
    sha = hashlib.sha256(Path(a.out).read_bytes()).hexdigest()
    print(f"EXPORT_DONE {a.out} tensors {len(tensors)} sha256 {sha} ref-check code mismatch {worst:.2e}", flush=True)


if __name__ == "__main__":
    main()
