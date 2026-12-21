"""bm-934 KTQ3 recipes: a copy of a student layout with protected tensors at a llama type in their own class.

Each ``REGEX=TYPE`` retypes every target whose GGUF name matches (``re.search``) and moves its HF parameter to the
class ``protected`` (unless the target is the tied embedding, whose class ``lm_head`` is kept), so ``omk_qad.train
--train-classes`` leaves it out: it is present at its served llama type and FROZEN during the QAD. Every other field
is kept. usage: recipe_layout.py IN.pt OUT.pt REGEX=TYPE [REGEX=TYPE ...]
"""
import copy
import json
import re
import sys
from collections import Counter

import torch

src, dst, rules = sys.argv[1], sys.argv[2], [r.split("=", 1) for r in sys.argv[3:]]
lay = torch.load(src, map_location="cpu", weights_only=False)
out = copy.deepcopy(lay)
hits = Counter()
for g, t in out["targets"].items():
    for pat, typ in rules:
        if re.search(pat, g):
            t["type"] = typ
            if t["cls"] != "lm_head":
                t["cls"] = "protected"
                out["classes"][t["src"]] = "protected"
            hits[(pat, typ)] += 1
            break
for pat, typ in rules:
    if not hits[(pat, typ)]:
        raise SystemExit(f"RECIPE_FAIL {pat}={typ} matches no target")
out["recipe"] = {"from": src, "rules": rules}
torch.save(out, dst)
types = Counter(t["type"] for t in out["targets"].values())
print("RECIPE_LAYOUT", dst, json.dumps({f"{p}={t}": n for (p, t), n in hits.items()}), dict(types))
