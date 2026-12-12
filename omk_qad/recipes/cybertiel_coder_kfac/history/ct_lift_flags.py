#!/usr/bin/env python3
"""ct_lift_flags.py DRY_RUN_LOG -- v6 "lift" attention mode for a Cyber-Tiel tier (owner 2026-12-05 10:14 "yes lift too").

Reads a `llama-quantize --dry-run` log of the tier (with the MTP-head flag already applied) and prints one
`--tensor-type` argument per line: every attention tensor whose v6 template type is WIDER than llama-quantize's own type
for that tensor is raised to the template type. A tensor is never narrowed (v6 2026-11-29 15:16: the full template
narrowed Q3_K_M/IQ3_XS/IQ4_XS qkv from Q4_K/Q5_K and lost the gain). The MTP head blk.40 is left alone.
Template: linear attn_qkv/attn_gate iq3_xxs; ssm_out + full attn_q/k/v q4_k; ssm_alpha/ssm_beta q8_0.
"""
import re
import sys

BPW = {"f32": 32, "bf16": 16, "f16": 16, "q8_0": 8.5, "q6_k": 6.5625, "q5_k": 5.5, "q5_0": 5.5, "q5_1": 6,
       "iq4_nl": 4.5, "q4_k": 4.5, "q4_0": 4.5, "q4_1": 5, "iq4_xs": 4.25, "q3_k": 3.4375, "iq3_s": 3.4375,
       "iq3_xxs": 3.0625, "q2_k": 2.625, "iq2_s": 2.5, "iq2_xs": 2.3125, "iq2_xxs": 2.0625, "iq1_m": 1.75, "iq1_s": 1.5625}
TMPL = {"attn_qkv": "iq3_xxs", "attn_gate": "iq3_xxs", "attn_q": "q4_k", "attn_k": "q4_k", "attn_v": "q4_k",
        "ssm_out": "q4_k", "ssm_alpha": "q8_0", "ssm_beta": "q8_0"}
MTP_BLK = "40"
row = re.compile(r"\]\s+blk\.(\d+)\.(\w+)\.weight\s.*->.*\((\w+)\)\s*$")
n_seen = n_lift = 0
for line in open(sys.argv[1]):
    m = row.search(line)
    if not m:
        continue
    blk, stem, cur = m.group(1), m.group(2), m.group(3).lower()
    if stem not in TMPL or blk == MTP_BLK:
        continue
    n_seen += 1
    want = TMPL[stem]
    if cur not in BPW:
        sys.exit(f"LIFT_FAIL unknown type {cur} for blk.{blk}.{stem}")
    if BPW[want] > BPW[cur]:
        n_lift += 1
        print(f"--tensor-type\n^blk\\.{blk}\\.{stem}\\.weight$={want}")
if n_seen == 0:
    sys.exit("LIFT_FAIL no attention tensors in the dry-run log")
print(f"LIFT_PLAN {n_lift}/{n_seen} attention tensors raised", file=sys.stderr)
