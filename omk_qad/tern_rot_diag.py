# SPDX-License-Identifier: Apache-2.0
"""bm-917: per-tensor rotation diagnostic -- why is TWLA's learned KOTMS rotation worse than the Hadamard fold on ssm_out?

For each (layer, tensor) in the layout basis (rows subset, grouped column permutation for ssm_out exactly as the export):
  K-FAC rel error tr(ΔAΔᵀ)/tr(WAWᵀ) of GPTQ ternary under
    none        no rotation (model column order)
    hadamard    layout fold (perm -> signs -> blocked Hadamard), the shipped basis
    kotms       KOTMS learned on W in model column order (what tern_sim_patch does)
    kotms_perm  KOTMS learned on W[:, perm] (the grouped head order the engine uses for ssm_out; = kotms elsewhere)
  plus diagnostics in each basis: A spectrum concentration (top-1 % eigen share), activation energy spread over
  128-wide groups (max/min of diag(A_b) group sums = how unequal the per-scale-group activation energy is),
  weight outlier ratio (mean over rows of max|w|/rms) and excess kurtosis, KOTMS (l, r) factor sizes.
TDIAG lines + JSON.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from .kfac_round import HfWeights
from .tern_ptq_patch import gptq_ternary
from .tern_refit import A_KEY, ATTN, factor, rel
from .tern_sim_patch import kotms
from .ternary import HadamardBasis, decode, fold_colperm, install_layout_signs


def stats(w: torch.Tensor, a: torch.Tensor) -> dict:
    """Diagnostics of a weight [rows, n] and its input second moment a [n, n] in one basis."""
    ev = torch.linalg.eigvalsh(a.double()).clamp_min(0).flip(0)
    k = max(1, ev.numel() // 100)
    g = a.diagonal().reshape(-1, 128).sum(1)
    rms = w.square().mean(1).sqrt().clamp_min(1e-12)
    z = (w - w.mean(1, keepdim=True)) / w.std(1, keepdim=True).clamp_min(1e-12)
    return {"a_top1pct": float(ev[:k].sum() / ev.sum()), "a_group_maxmin": float(g.max() / g.min().clamp_min(1e-30)),
            "w_outlier": float((w.abs().amax(1) / rms).mean()), "w_kurt": float((z ** 4).mean() - 3)}


def main(argv=None) -> None:
    """CLI: TDIAG per tensor and basis."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--layout", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--factors", required=True)
    ap.add_argument("--layers", required=True)
    ap.add_argument("--stems", default="out_proj,in_proj_qkv")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    dev = torch.device(a.device)
    torch.manual_seed(0)
    layout = torch.load(a.layout, weights_only=False)
    install_layout_signs(layout)
    hf = HfWeights(a.model)
    keep, stems = {int(x) for x in a.layers.split(",")}, set(a.stems.split(","))
    res, cache = [], {}
    for g, t in sorted(layout["targets"].items(), key=lambda kv: (int(kv[0].split(".")[1]) if kv[0].startswith("blk.") else -1, kv[0])):
        m = ATTN.search(t.get("src") or "")
        if t["type"] != "PTQ1_0" or not m or int(m.group(1)) not in keep or (m.group(3) or m.group(4)) not in stems:
            continue
        layer, stem = int(m.group(1)), (m.group(3) or m.group(4))
        af = factor(Path(a.factors), layer, A_KEY[stem], cache).to(dev).float()
        n = af.shape[0]
        w = hf.get(layer, t["src"].split(f".layers.{layer}.")[1].removesuffix(".weight")).to(dev).float().reshape(-1, n)[t["rows"].long()]
        perm = fold_colperm(layout, g)
        p = None if perm is None else perm.long().to(dev)
        hb = HadamardBasis(n, dev, block=layout["hadamard_block"])
        wp = w if p is None else w[:, p]
        ap_ = af if p is None else af[p][:, p]
        bases = {"none": (w, af)}
        y = hb.fold(wp)
        ah = hb.fold(hb.fold(ap_).T)
        bases["hadamard"] = (y, 0.5 * (ah + ah.T))
        t0 = time.time()
        r = kotms(w)
        ar = r.T @ af @ r
        bases["kotms"] = (w @ r, 0.5 * (ar + ar.T))
        ksec = time.time() - t0
        if p is not None:
            rp = kotms(wp)
            arp = rp.T @ ap_ @ rp
            bases["kotms_perm"] = (wp @ rp, 0.5 * (arp + arp.T))
        oc, ic = w.shape
        r0 = max(1, min(math.isqrt(max(1, (oc * ic) // 64)), ic))
        rr = next(k for k in range(r0, 0, -1) if ic % k == 0)
        for bk, (wb, ab) in bases.items():
            q = decode(*gptq_ternary(wb, ab))
            row = {"layer": layer, "tensor": g, "stem": stem, "shape": list(w.shape), "basis": bk,
                   "rel_gptq": rel(wb, q, ab), "kotms_lr": [ic // rr, rr], "kotms_sec": round(ksec, 1), **stats(wb, ab)}
            res.append(row)
            print(f"TDIAG L{layer:02d} {stem:12s} {bk:10s} rel {row['rel_gptq']:.5f}  A top1% {row['a_top1pct']:.3f}  "
                  f"grpE max/min {row['a_group_maxmin']:9.1f}  w outl {row['w_outlier']:6.2f} kurt {row['w_kurt']:7.2f}", flush=True)
        Path(a.out).write_text(json.dumps(res, indent=1))
    print(f"TDIAG_DONE {a.out}")


if __name__ == "__main__":
    main()
