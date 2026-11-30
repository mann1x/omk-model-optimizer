#!/usr/bin/env python3
"""v6_layout_match.py PUB.gguf LAYOUT.pt [--regex-out FILE] -- bm-903: per-tensor types of the PUBLISHED v6 IQ2_XXS vs a layout's GGUF
targets. The published file carries split names (attn_qkv + attn_gate, ssm_beta + ssm_alpha; v6_unmerge.py), the layout merged ones
(attn_qkv_gate, ssm_beta_alpha): a merged target takes its parts' type and is refused if the parts differ. Prints LAYOUT_MATCH / LAYOUT_DIFF;
--regex-out writes one '^name$=type' per target (the published types) for omk_qad.layout --override-regex."""
import re, sys, collections
sys.path.insert(0, "/mnt/sdc/ml/llama.cpp-b12386/gguf-py")
import torch
from gguf import GGUFReader
pub, lay = sys.argv[1], sys.argv[2]
rx_out = sys.argv[sys.argv.index("--regex-out") + 1] if "--regex-out" in sys.argv else None
P = {t.name: t.tensor_type.name for t in GGUFReader(pub).tensors}
L = torch.load(lay, weights_only=False)["targets"]
MERGE = {"attn_qkv_gate": ("attn_qkv", "attn_gate"), "ssm_beta_alpha": ("ssm_beta", "ssm_alpha")}
want, bad = {}, []
for n in L:
    m = re.match(r"(blk\.\d+)\.(attn_qkv_gate|ssm_beta_alpha)\.weight$", n)
    if m:
        parts = [P.get(f"{m.group(1)}.{p}.weight") for p in MERGE[m.group(2)]]
        if None in parts or parts[0] != parts[1]: bad.append((n, parts)); continue
        want[n] = parts[0]
    elif n in P: want[n] = P[n]
    else: bad.append((n, "not in published"))
used = set()
for n in want:
    m = re.match(r"(blk\.\d+)\.(attn_qkv_gate|ssm_beta_alpha)\.weight$", n)
    used |= {f"{m.group(1)}.{p}.weight" for p in MERGE[m.group(2)]} if m else {n}
extra = sorted(set(P) - used)
diff = [(n, L[n]["type"], want[n]) for n in want if L[n]["type"].upper() != want[n].upper()]
print("published tensors", len(P), "layout targets", len(L), "| unmapped", bad[:5], len(bad), "| published-only", extra[:5], len(extra))
print("type diffs layout->published", len(diff), collections.Counter((a, b) for _, a, b in diff).most_common(12))
if rx_out:
    with open(rx_out, "w") as f:
        for n, t in want.items(): f.write(f"^{re.escape(n)}$={t.lower()}\n")
print("LAYOUT_MATCH" if not diff and not bad and not extra else "LAYOUT_DIFF")
