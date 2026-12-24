"""bm-926 on-policy check (owner 2026-12-24 22:14 "Run the check, these lcb scores are puzzling"): build an eval stub
(the kl_by_class / omk_qad.gguf_reteach format: x, role, idx, val, family) from each model's OWN LiveCodeBench
generations, so the BF16-side teacher (Q8_0 GGUF) and each student GGUF can be scored on them.
Sequence = Qwen4 chat render of the LCB prompt (add_generation_prompt -> ends "<think>") + the model's completion
(the LCB shim stores reasoning + "\n" + content; when the completion ends with a final ```python block, "</think>"
replaces the "\n" before that block), truncated to MAXGEN generated tokens. role = 1 on generated tokens.
family = the generator. Usage: build_onpolicy_stub.py OUT.pt NAME=samples.jsonl ..."""
import json, sys
import torch
from transformers import AutoTokenizer

MAXGEN, T = 8192, 10240
tok = AutoTokenizer.from_pretrained("/mnt/sdc/ml/qwen4/release/Qwen4-27B-A3B-Coder/tokenizer-compat")
out = sys.argv[1]; specs = [a.split("=", 1) for a in sys.argv[2:]]
xs, roles, fam, meta = [], [], [], []
for fi, (name, path) in enumerate(specs):
    for line in open(path):
        r = json.loads(line)
        comp = r["completion"]
        k = comp.rfind("```python")
        split = False
        if comp.rstrip().endswith("```") and k > 0 and comp[k - 1] == "\n":
            comp = comp[:k - 1] + "</think>\n\n" + comp[k:]; split = True
        pt = tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], add_generation_prompt=True, tokenize=False)
        p = tok(pt, add_special_tokens=False)["input_ids"]
        g = tok(comp, add_special_tokens=False)["input_ids"][:MAXGEN]
        ids = (list(p) + g)[:T]
        x = torch.zeros(T, dtype=torch.int32); x[:len(ids)] = torch.tensor(ids, dtype=torch.int32)
        role = torch.zeros(T, dtype=torch.int32); role[len(p):len(ids)] = 1
        xs.append(x); roles.append(role); fam.append(fi)
        meta.append({"gen": name, "task": r["task_id"], "passed": r["passed"], "finish": r.get("finish_reason"),
                     "prompt_tok": len(p), "gen_tok": len(ids) - len(p), "split": split})
n = len(xs)
d = {"x": torch.stack(xs), "role": torch.stack(roles), "idx": torch.zeros(n, T - 1, 64, dtype=torch.int32),
     "val": torch.zeros(n, T - 1, 64, dtype=torch.float16), "families": [s[0] for s in specs],
     "family": torch.tensor(fam), "identity": "onpolicy_lcb:" + ",".join(s[0] for s in specs), "teacher_ppl": None}
torch.save(d, out); json.dump(meta, open(out + ".meta.json", "w"))
print("STUB", out, "rows", n, "scored", int(sum(int(r[1:].sum()) for r in d["role"])), "per gen",
      {s[0]: sum(1 for m in meta if m["gen"] == s[0]) for s in specs}, "split", sum(m["split"] for m in meta))
