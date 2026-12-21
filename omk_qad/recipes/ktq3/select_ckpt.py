"""bm-934: pick the QAD checkpoint by the mean KL of the code / tech / general eval families (not the overall mean).

The overall eval mean is dominated by the agent families' high starting KL (r15 run: code 0.086 -> 0.170 while the
mean improved). Reads the run's ``EVAL`` lines (log.txt), considers only steps that have a ``ckpt_stepN.pt`` (or
``init`` = the seed), prints a table and the chosen tag. usage: select_ckpt.py RUN_STAGE_DIR [families...]
"""
import json
import sys
from pathlib import Path

run = Path(sys.argv[1])
fams = sys.argv[2:] or ["eval_code", "eval_tech", "eval_general"]
rows = []
for line in (run / "log.txt").read_text(errors="replace").splitlines():
    if not line.startswith("EVAL {"):
        continue
    r = json.loads(line[5:])
    f = r.get("families") or {}
    if not all(k in f for k in fams):
        continue
    tag = r["tag"]
    step = 0 if tag == "init" else int(tag.removeprefix("step")) if tag.startswith("step") else None
    if step is None:
        continue
    ck = run / f"ckpt_step{step:07d}.pt"
    ok = tag == "init" or ck.exists() or ((run / "final.pt").exists() and tag == "final")
    rows.append((sum(f[k]["klk"] for k in fams) / len(fams), tag, step, ok, {k: round(f[k]["klk"], 4) for k in fams},
                 round(r["klk"], 4), round(r["top1"], 4)))
for m, tag, step, ok, per, klk, top1 in rows:
    print(f"{tag:>10} sel_klk {m:.4f} {per} all_klk {klk} top1 {top1}{'' if ok else '  (no checkpoint)'}")
best = min((r for r in rows if r[3]), key=lambda r: r[0], default=None)
if best is None:
    raise SystemExit("SELECT_FAIL no evaluated checkpoint")
print(f"SELECT {best[1]} step {best[2]} sel_klk {best[0]:.4f}")
