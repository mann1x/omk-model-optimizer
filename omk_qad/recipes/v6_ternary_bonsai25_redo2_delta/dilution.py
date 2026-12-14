# SPDX-License-Identifier: Apache-2.0
"""bm-905 (owner 2026-12-14 15:42 CET): is the v6 delta diluted on Bonsai 2.5 vs Bonsai 2?

For one PrismML ternary GGUF, over every attention / linear-attention ternary target, in the latent (folded) basis:
  dist    = ||Bonsai latent - fold(W_Qwen3.8)|| / ||fold(W_Qwen3.8)||      (how far Bonsai sits from the stock base)
  delta   = ||fold(W_v6 - W_Qwen3.8)|| / ||fold(W_Qwen3.8)||               (the v6 shift, same for both Bonsais)
  per alpha a, seed = ternarize(Bonsai + a * delta) (as omk_qad's delta seed, method top:86):
  changed = share of 128-groups whose trits or scale differ from Bonsai   (= omk_qad.delta_seed stats)
  gain    = <seed - Bonsai, a*delta> / ||a*delta||^2   (share of the intended shift realized along the delta)
  cos     = cos(seed - Bonsai, a*delta)                 (how much of the realized change points the v6 way)

  python dilution.py --model V6 --base QWEN38 --layout L.pt --gguf BONSAI.gguf --alphas 0.5,1,1.5,2 \
      --device cuda:0 --out X.json
"""

from __future__ import annotations

import argparse
import collections
import json
import time
from pathlib import Path

import torch

from omk_qad.delta_seed import HFCheckpoint, _or_none, hf_rows
from omk_qad.ternary import (
    TYPES,
    HadamardBasis,
    decode,
    fold_colperm,
    gguf_raw_rows,
    gguf_tensor_index,
    install_layout_signs,
    ternarize,
    unpack,
)

CLASSES = ("attention", "linear_attn")


def main():
    """Measure one GGUF and write the per-class summary."""
    ap = argparse.ArgumentParser()
    for k in ("model", "base", "layout", "gguf", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--alphas", default="0.5,1,1.5,2")
    ap.add_argument("--method", default="top:86")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    alphas = [float(x) for x in a.alphas.split(",")]
    dev = torch.device(a.device)
    layout = torch.load(a.layout, weights_only=False)
    install_layout_signs(layout, print)
    model, base = HFCheckpoint(a.model), HFCheckpoint(a.base)
    gguf = Path(a.gguf)
    index, _ = gguf_tensor_index(gguf)
    inv = {v: k for k, v in TYPES.items()}
    acc = collections.defaultdict(float)  # (cls, key) -> sum
    by_src = collections.defaultdict(list)
    for g, t in layout["targets"].items():
        if t["type"] in TYPES and (t.get("cls") or "?") in CLASSES:
            by_src[t["src"]].append(g)
    t0 = time.time()
    for i, (p, gs) in enumerate(sorted(by_src.items())):
        shape = layout["params"][p]
        cls = layout["targets"][gs[0]].get("cls")
        perm = fold_colperm(layout, gs[0])
        if any(not torch.equal(_or_none(fold_colperm(layout, g)), _or_none(perm)) for g in gs[1:]):
            raise SystemExit(f"DIL_FAIL {p}: targets with different column orders")
        basis = HadamardBasis(shape[-1], block=layout["hadamard_block"])
        w38 = hf_rows(base, p, shape).to(dev)
        dl = hf_rows(model, p, shape).to(dev) - w38
        if perm is not None:
            pp = perm.long().to(dev)
            w38, dl = w38[:, pp], dl[:, pp]
        f38, df = basis.fold(w38), basis.fold(dl)
        del w38, dl
        for g in gs:
            info = index[g]
            fmt, n = inv[info["type"]], info["shape"][0]
            tr, d = unpack(fmt, gguf_raw_rows(gguf, info, fmt), n)
            tr, d = tr.to(dev), d.to(dev)
            y = decode(tr, d)
            rows = layout["targets"][g]["rows"].long().to(dev)
            b, dd = f38[rows].double(), df[rows]
            acc[cls, "w38"] += float(b.square().sum())
            acc[cls, "dist"] += float((y.double() - b).square().sum())
            acc[cls, "delta"] += float(dd.double().square().sum())
            acc[cls, "groups"] += d.numel()
            for al in alphas:
                t2, d2 = ternarize(y + al * dd, a.method)
                nb = n // 128
                acc[cls, f"changed_{al}"] += float(((t2 != tr).reshape(-1, nb, 128).any(-1) | (d2 != d)).sum())
                r = (decode(t2, d2) - y).double()
                acc[cls, f"rd_{al}"] += float((r * dd.double()).sum()) * al
                acc[cls, f"rr_{al}"] += float(r.square().sum())
            del y, b, dd, tr, d
        del f38, df
        print(f"DIL {i + 1}/{len(by_src)} {p} ({cls}) {time.time() - t0:.0f}s", flush=True)
    out = {"model": a.model, "base": a.base, "layout": a.layout, "gguf": a.gguf, "method": a.method, "classes": {}}
    for cls in CLASSES:
        w = acc[cls, "w38"]
        c = {"dist_rel": (acc[cls, "dist"] / w) ** 0.5, "delta_rel": (acc[cls, "delta"] / w) ** 0.5,
             "delta_over_dist": (acc[cls, "delta"] / acc[cls, "dist"]) ** 0.5, "groups": int(acc[cls, "groups"])}
        for al in alphas:
            want = al * al * acc[cls, "delta"]
            c[f"a{al}"] = {"changed": acc[cls, f"changed_{al}"] / acc[cls, "groups"],
                           "gain": acc[cls, f"rd_{al}"] / want,
                           "cos": acc[cls, f"rd_{al}"] / (want * acc[cls, f"rr_{al}"]) ** 0.5}
        out["classes"][cls] = c
    Path(a.out).write_text(json.dumps(out, indent=1))
    print("DIL_DONE", json.dumps(out["classes"]), flush=True)


if __name__ == "__main__":
    main()
