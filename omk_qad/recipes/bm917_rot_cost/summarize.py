#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""bm-917 rotation-cost summary: per (layer, tensor) the error of each variant relative to the shipped Hadamard.

  python summarize.py OUT_DIR [--metric rel|relg]
Prints a markdown table (ratio variant / had; relg is used for writers when present and --metric relg) and geomeans
per tensor group.
"""
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

GROUP = {"linear_attn.in_proj_qkv": "attn reader", "linear_attn.in_proj_z": "attn reader",
         "self_attn.q_proj": "attn reader", "self_attn.k_proj": "attn reader", "self_attn.v_proj": "attn reader", "linear_attn.out_proj": "attn writer",
         "self_attn.o_proj": "attn writer", "mlp.gate_proj": "mlp reader", "mlp.up_proj": "mlp reader",
         "mlp.down_proj": "mlp writer"}
ORDER = ["none", "had256", "sgn0", "sgn1", "gain", "fold", "rowrot"]


def main() -> None:
    """Print the per-tensor table and the per-group geomeans."""
    out = Path(sys.argv[1])
    metric = sys.argv[sys.argv.index("--metric") + 1] if "--metric" in sys.argv else "rel"
    rows = [r for p in sorted(out.glob("layer_*.json")) for r in json.loads(p.read_text())]
    by = defaultdict(dict)
    for r in rows:
        v = r[metric] if r.get(metric) is not None else r["rel"]
        by[(r["layer"], r["tensor"])][r["variant"]] = v
    print(f"| layer | tensor | had ({metric}) | " + " | ".join(ORDER) + " |\n|---|---|---|" + "---|" * len(ORDER))
    geo = defaultdict(lambda: defaultdict(list))
    for (layer, tensor), v in sorted(by.items()):
        cells = []
        for k in ORDER:
            if k in v:
                ratio = v[k] / v["had"]
                geo[GROUP[tensor]][k].append(ratio)
                geo["all"][k].append(ratio)
                cells.append(f"{ratio:.2f}")
            else:
                cells.append("")
        print(f"| {layer} | {tensor} | {v['had']:.4f} | " + " | ".join(cells) + " |")
    print("\n| group (geomean of ratios to had) | n | " + " | ".join(ORDER) + " |\n|---|---|" + "---|" * len(ORDER))
    for g in ["attn reader", "mlp reader", "attn writer", "mlp writer", "all"]:
        n = len(geo[g]["none"])
        cells = [f"{math.exp(sum(map(math.log, geo[g][k])) / len(geo[g][k])):.3f}" if geo[g][k] else "" for k in ORDER]
        print(f"| {g} | {n} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
