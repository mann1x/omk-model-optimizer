#!/usr/bin/env python3
"""v6 on-policy QAD corpus v1: capture trees for train / eval (symlinks; captures are never modified).
part2 = the 155 PASS automaticum runs (model_requests tarballs extracted once into cap_part2/<run>/);
eval = 1 HARD + 2 MEDIUM + 3 EASY runs from tasks that keep >= 1 other PASS in train (seed 0);
part1 (cap_sft11_train) / part3 (cap_code_train): 8 requests per family dir to eval (seed 0). Writes split.json."""
import glob, io, json, os, random, re, subprocess, tarfile, collections
B = "/mnt/sdc/omk-model-optimizer/runs/v6_onpolicy"; C = f"{B}/corpus_v1"; os.makedirs(C, exist_ok=True)
rng = random.Random(0)
cen = [json.loads(l) for l in open(f"{B}/traj_census.jsonl")]
runs = {r["run"]: (r["task"], r["cls"]) for r in cen}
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
    for t in rng.sample(cands, k):
        ev2.append(sorted(by_task[(c, t)])[0])
def link(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not os.path.lexists(dst): os.symlink(src, dst)
for rid in runs:
    part = "eval" if rid in ev2 else "train"
    for f in sorted(os.listdir(f"{P2}/run-{rid}")):  # file links: pathlib's "**" does not enter a symlinked dir
        link(f"{P2}/run-{rid}/{f}", f"{C}/{part}_part2/run-{rid}/{f}")
ev13 = {}
for name, cap in (("part1", "cap_sft11_train"), ("part3", "cap_code_train")):
    for fam in sorted(os.listdir(f"{B}/{cap}")):
        d = f"{B}/{cap}/{fam}"
        if not os.path.isdir(d): continue
        stems = sorted(f[:-5] for f in os.listdir(d) if f.endswith(".json") and not f.endswith(".response.json"))
        ev = set(rng.sample(stems, min(8, len(stems))))
        ev13[f"{name}/{fam}"] = sorted(ev)
        for s in stems:
            part = "eval" if s in ev else "train"
            for suf in (".json", ".response.json"):
                if os.path.exists(f"{d}/{s}{suf}"):
                    link(f"{d}/{s}{suf}", f"{C}/{part}_{name}/{fam}/{s}{suf}")
json.dump({"seed": 0, "eval_part2_runs": {r: runs[r] for r in ev2}, "eval_part13": ev13}, open(f"{C}/split.json", "w"), indent=1)
print("SPLIT_DONE eval part2", {r: runs[r] for r in ev2}, "eval part1/3 requests", sum(len(v) for v in ev13.values()))
