#!/usr/bin/env python3
"""bm-909 Cyber-Tiel-Coder-27B-A3B on-policy QAD corpus v1: capture trees for train / eval (symlinks; captures never modified).
Adapted from v6 corpus_split.py. part2 = the P2 PASS automaticum runs (arm ct-coder-bf16-vllm-onpolicy; model_requests tarballs
extracted once into cap_part2/<run>/); part2 eval = 1 HARD + 2 MEDIUM + 3 EASY runs from tasks that keep >= 1 other PASS in train
(seed 0; classes = shared pool task_difficulty_20261202.txt via traj_census.jsonl). part1 / part3: the P1/P3 generators already
wrote separate train and eval captures from the v6 eval prompt files (by prompt, never by window), so they are linked as they are.
Writes split.json."""
import glob, io, json, os, random, re, subprocess, tarfile, collections
B = "/mnt/sdc/ml/cybertiel/onpolicy_corpus"; C = f"{B}/corpus_v1"; G = "/mnt/sdc/ml/cybertiel/onpolicy"; os.makedirs(C, exist_ok=True)
rng = random.Random(0)
cen = [json.loads(l) for l in open(f"{B}/traj_census.jsonl")]
runs = {r["run"]: (r["task"], r["cls"]) for r in cen if "error" not in r}
env = {"AUTOMATICUM_CONFIG": "/mnt/sdc/automaticum/config", "PATH": "/usr/bin:/bin"}
P2 = f"{B}/cap_part2"; os.makedirs(P2, exist_ok=True)
for rid in runs:
    if os.path.isdir(f"{P2}/run-{rid}"):
        continue
    show = subprocess.run(["/mnt/sdc/automaticum/bin/automaticum", "run", "show", rid], capture_output=True, text=True,
                          env=env, cwd="/mnt/sdc/automaticum/repo").stdout
    h = re.search(r"model_requests\s+requests\s+\S+\s+\S+\s+([0-9a-f]{12})", show).group(1)
    blob = glob.glob(f"/mnt/sdc/automaticum/data/blobs/{h[:2]}/{h[2:4]}/{h}*")[0]
    tarfile.open(fileobj=io.BytesIO(subprocess.run(["zstd", "-dc", blob], capture_output=True, check=True).stdout)).extractall(P2 + ".tmp")
    os.rename(f"{P2}.tmp/run-{rid}", f"{P2}/run-{rid}")
by_task = collections.defaultdict(list)
for rid, (t, c) in runs.items():
    by_task[(c, t)].append(rid)
ev2 = []
for c, k in (("HARD", 1), ("MEDIUM", 2), ("EASY", 3)):
    cands = sorted((t for (cc, t), v in by_task.items() if cc == c and len(v) >= 2))
    for t in rng.sample(cands, min(k, len(cands))):
        ev2.append(sorted(by_task[(c, t)])[0])
def link(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not os.path.lexists(dst): os.symlink(src, dst)
for rid in runs:
    part = "eval" if rid in ev2 else "train"
    for f in sorted(os.listdir(f"{P2}/run-{rid}")):
        link(f"{P2}/run-{rid}/{f}", f"{C}/{part}_part2/run-{rid}/{f}")
n13 = collections.Counter()
for name, cap in (("part1", "cap_p1"), ("part3", "cap_p3")):
    for sp in ("train", "eval"):
        root = f"{G}/{cap}_{sp}"
        for fam in sorted(os.listdir(root)):
            d = f"{root}/{fam}"
            if not os.path.isdir(d): continue
            for f in sorted(os.listdir(d)):
                if f.endswith(".json"):
                    link(f"{d}/{f}", f"{C}/{sp}_{name}/{fam}/{f}"); n13[(name, sp)] += f.endswith(".response.json")
json.dump({"seed": 0, "eval_part2_runs": {r: runs[r] for r in ev2}, "part13_responses": {f"{a}/{b}": v for (a, b), v in n13.items()}},
          open(f"{C}/split.json", "w"), indent=1)
print("SPLIT_DONE eval part2", {r: runs[r] for r in ev2}, "part1/3 responses", dict(n13))
