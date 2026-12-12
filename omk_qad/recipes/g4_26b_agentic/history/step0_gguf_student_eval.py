#!/usr/bin/env python3
"""bm-892 v2 step 0: score a GGUF against the QAD's cached teacher eval set, the way the trainer scored the torch student.

The trainer's eval (omk_qad.train._score) gives per position, over the teacher's cached top-64 + one rest bin:
top-1 agreement (student argmax == teacher top-1) and KL(teacher || student). Here the student is a GGUF run by
llama_topk (libllama, the serving kernels), which returns only the student's own top-``--topk`` log-probs. A teacher
token missing from that set gets the student's K-th log-prob, an upper bound on its true log-prob, so ``klk`` here
is a LOWER bound of the trainer's quantity; ``miss_mass`` (teacher probability on such tokens) says how loose it is.
Run it on the teacher's own BF16 GGUF too: that gives the method floor (llama.cpp vs the torch teacher).

Mask = the trainer's: positions predicting a token whose role is teacher-scored, anchor counted as teacher
(the run used --anchor-as-teacher): role in {1, 2, 3, 4}. The scored count must equal the trainer's (256853).
Usage: gguf_student_eval.py --gguf F --eval eval.pt --bin llama_topk --omk OMK_CODE_DIR [--topk 256] [--out J]
"""

import argparse
import json
import math
import sys
import time

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--gguf", required=True)
ap.add_argument("--eval", required=True)
ap.add_argument("--bin", required=True)
ap.add_argument("--omk", required=True)
ap.add_argument("--topk", type=int, default=256)
ap.add_argument("--n-vocab", type=int, default=262144)
ap.add_argument("--device", default="cuda:0")
ap.add_argument("--expect-scored", type=int, default=256853)
ap.add_argument("--out", default="")
a = ap.parse_args()
sys.path.insert(0, a.omk)
from omk_qad.gguf_teacher import GGUFTeacher  # noqa: E402

ev = torch.load(a.eval, weights_only=False)
x_all, role_all, ti_all, tv_all = ev["x"], ev["role"], ev["idx"], ev["val"]
fams, fam_of = ev["families"], ev["family"].tolist()
n_rows, seq = x_all.shape
g = GGUFTeacher(a.gguf, seq + 8, a.topk, a.n_vocab, a.bin, ngl=999, device=a.device)
acc = [dict(n=0, top1=0.0, klk=0.0, miss=0.0) for _ in fams]
t0 = time.time()
for r in range(n_rows):
    x = x_all[r : r + 1].long()
    role = role_all[r].long()
    want = (role[1:] > 0)[None]  # roles 1..4 (anchor as teacher)
    if not want.any():
        continue
    gi, gv, _ = g(x, want)
    gi, gv = np.asarray(gi[0]), np.asarray(gv[0].float() if torch.is_tensor(gv) else gv[0], np.float32)
    ti, tv = ti_all[r].numpy(), tv_all[r].float().numpy()
    f = acc[fam_of[r]]
    for p in np.nonzero(want[0].numpy())[0]:
        s = dict(zip(gi[p].tolist(), gv[p].tolist()))
        floor = gv[p, -1]
        lps = np.array([s.get(int(t), floor) for t in ti[p]], np.float64)
        miss = np.array([int(t) not in s for t in ti[p]])
        lpt = tv[p].astype(np.float64)
        pt = np.exp(lpt)
        pt_rest = max(0.0, 1.0 - pt.sum())
        ps_rest = max(1e-12, 1.0 - np.exp(lps).sum())
        kl = float((pt * (lpt - lps)).sum() + (pt_rest * math.log(pt_rest) if pt_rest > 0 else 0.0)
                   - pt_rest * math.log(ps_rest))
        f["n"] += 1
        f["top1"] += float(gi[p, 0] == ti[p, 0])
        f["klk"] += kl
        f["miss"] += float((pt * miss).sum())
    done = sum(v["n"] for v in acc)
    print(f"row {r + 1}/{n_rows} {fams[fam_of[r]]} scored {done} {time.time() - t0:.0f}s", flush=True)
g.close()
n = sum(v["n"] for v in acc)
res = {"gguf": a.gguf, "topk": a.topk, "scored": n,
       "klk": sum(v["klk"] for v in acc) / n, "top1": sum(v["top1"] for v in acc) / n,
       "miss_mass": sum(v["miss"] for v in acc) / n,
       "families": {nm: {"n": v["n"], "klk": v["klk"] / v["n"], "top1": v["top1"] / v["n"], "miss_mass": v["miss"] / v["n"]}
                    for nm, v in zip(fams, acc, strict=True) if v["n"]}}
print(json.dumps(res, indent=1))
if a.out:
    open(a.out, "w").write(json.dumps(res, indent=1))
print("GGUF_STUDENT_EVAL", "OK" if n == a.expect_scored else f"SCORED_MISMATCH {n} != {a.expect_scored}")
