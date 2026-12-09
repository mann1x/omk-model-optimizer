"""bm-909 (copy of bm-892 lossless_diag4.py, owner 2026-12-05 07:46): the Cyber-Tiel Coder A3B teacher's batch-composition noise floor, split by role.

4 sft11 role windows (first --seq tokens of one row per file), forwarded as one batch of 4 and each alone (same
teacher, same kernels otherwise). Exact full-vocab KL(alone || batch) and top-1 agreement per position, split into
assistant (role > 0), context (role == 0, not pad) and pad. If the assistant floor is small, a gate and a loss
scoped to assistant positions are measurable; context positions carry the noise.
Usage: python lossless_diag4.py <model> <seq> <roles.jsonl> [<roles.jsonl> ...]   (4 files)
"""
import json
import sys

import torch
import torch.nn.functional as F

from omk_qad.ptq import load_text_causal_lm
from omk_qad.train import softcap, softcap_of

model, seq, files = sys.argv[1], int(sys.argv[2]), sys.argv[3:7]
ids, roles = [], []
for f in files:
    row = json.loads(open(f).readline())
    ids.append(row["ids"][:seq])
    roles.append(row["role"][:seq])
x = torch.tensor(ids).cuda()
role = torch.tensor(roles)
teacher, tok = load_text_causal_lm(model, "cuda:0", torch.bfloat16)
teacher.requires_grad_(False).eval()
cap = softcap_of(teacher)
W = teacher.get_output_embeddings()


@torch.no_grad()
def logp(h):
    return torch.cat([F.log_softmax(softcap(W(h[c:c + 512]).float(), cap), -1).cpu()
                      for c in range(0, h.shape[0] - 1, 512)])[: h.shape[0] - 1]


with torch.no_grad():
    hb = teacher.get_decoder()(input_ids=x).last_hidden_state
    acc = {k: [0.0, 0.0, 0] for k in ("assistant", "context", "pad")}
    for r in range(len(files)):
        ha = teacher.get_decoder()(input_ids=x[r:r + 1]).last_hidden_state[0]
        pa, pb = logp(ha), logp(hb[r])
        kl = (pa.exp() * (pa - pb)).sum(-1)
        t1 = (pa.argmax(-1) == pb.argmax(-1)).float()
        tgt_role = role[r, 1:]
        pid = tok.pad_token_id
        pad = x[r, 1:].cpu() == pid if pid is not None else torch.zeros_like(tgt_role, dtype=torch.bool)
        for name, m in (("assistant", tgt_role > 0), ("context", (tgt_role == 0) & ~pad), ("pad", pad)):
            acc[name][0] += float(kl[m].sum())
            acc[name][1] += float(t1[m].sum())
            acc[name][2] += int(m.sum())
        print(f"{files[r].rsplit('/', 1)[-1]}: all-position KL {float(kl.mean()):.4f} top1 {float(t1.mean()):.4f}",
              flush=True)
for name, (k, t, n) in acc.items():
    if n:
        print(f"FLOOR {name:9s} n={n:6d}  KL(alone||batch) {k / n:.5f}  top1 {t / n:.4f}", flush=True)
print("DIAG4_DONE", flush=True)
