#!/usr/bin/env python3
# bm-909 Cyber-Tiel copy of v6 corpus_order.py (unchanged logic; reads <dir>/traj_census.jsonl next to the corpus dir).
"""v6 on-policy corpus v1: one train source in a planned order (owner 2026-12-02 "spread the hard traces").

Groups: part1/<family>, part3/<lang>, part2/<HARD|MEDIUM|EASY>. Inside a group a window's key spreads its TRACE (one
session/chain) evenly: key_in = (j + u) / n_trace for the j-th window of a trace of n_trace windows; the group is sorted
by it. Each group's k-th window then gets the global key (k + u') / n_group, and all windows are merged by global key:
every stretch of the epoch carries every group in proportion, and a trace's windows are spaced across the epoch.
Seeded (0). Writes train.roles.jsonl (+ .stats.json: windows, sha256, complete) and eval.roles.jsonl, order.json.
The cache must read train.roles.jsonl as its ONLY source with --n-seq = its window count (one epoch, no repeat)."""
import hashlib, json, random, sys, collections
C = sys.argv[1]; B = C.rsplit("/", 1)[0]; rng = random.Random(0)
cls = {json.loads(l)["run"]: json.loads(l)["cls"] for l in open(f"{B}/traj_census.jsonl")}
def group_trace(part, wid):
    first = wid.split("+")[0]
    top, rest = first.split("/", 1)[0], first
    if part == "part2":
        return f"part2/{cls[top.removeprefix('run-')]}", top
    trace = rest.rsplit("/w", 1)[0] if "/w" in rest else rest
    return f"{part}/{top}", trace
def load(sp):
    rows = []
    for part in ("part1", "part2", "part3"):
        for ln in open(f"{C}/{sp}_{part}.roles.jsonl"):
            if ln.strip():
                w = json.loads(ln); g, t = group_trace(part, w["id"]); rows.append((g, t, ln))
    return rows
def write(path, lines, extra):
    data = "".join(lines)
    open(path, "w").write(data)
    st = {"windows": len(lines), "sha256": hashlib.sha256(data.encode()).hexdigest(), "complete": True, **extra}
    json.dump(st, open(path[: -len(".roles.jsonl")] + ".roles.stats.json", "w"), indent=1)
    return st
tr = load("train")
groups = collections.defaultdict(lambda: collections.defaultdict(list))
for g, t, ln in tr:
    groups[g][t].append(ln)
keyed = []
for g, traces in groups.items():
    inner = []
    for t, wins in traces.items():
        u = rng.random()
        inner += [((j + u) / len(wins), rng.random(), ln) for j, ln in enumerate(wins)]
    inner.sort()
    n = len(inner)
    keyed += [((k + rng.random()) / n, g, ln) for k, (_, _, ln) in enumerate(inner)]
keyed.sort(key=lambda x: x[0])
order = [g for _, g, _ in keyed]
counts = collections.Counter(order)
# spread check: share of each group in each tenth of the epoch
tenths = {g: [0] * 10 for g in counts}
for i, g in enumerate(order):
    tenths[g][i * 10 // len(order)] += 1
st = write(f"{C}/train.roles.jsonl", [ln for _, _, ln in keyed], {"groups": dict(counts), "seed": 0})
ev = load("eval")
st_e = write(f"{C}/eval.roles.jsonl", [ln for _, _, ln in ev], {"groups": dict(collections.Counter(g for g, _, _ in ev))})
json.dump({"train": st, "eval": st_e, "tenths": tenths}, open(f"{C}/order.json", "w"), indent=1)
print("ORDER train", st["windows"], "eval", st_e["windows"])
for g in sorted(counts):
    print(f"  {g:24s} {counts[g]:5d}  per tenth {tenths[g]}")
