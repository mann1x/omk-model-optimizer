#!/usr/bin/env python3
"""bm-909 Cyber-Tiel P2 (copy of v6 traj_census.py, model+code path changed): per PASS run, split the captured requests into prefix chains and price two window layouts.

per-request : one example per request (rollouts --capture today): windows of seq ending on its generated turn.
trajectory  : one example per chain (render of its LAST request + response, every generated turn scored),
              windows of seq with stride S scoring each token once.
A chain = consecutive requests where request k's render (prompt + generated) is a string prefix of request k+1's render.
Read-only. Usage: traj_census.py <pass_tokens.tsv> <task_difficulty.txt> <out.jsonl>
"""
import io, json, re, subprocess, sys, tarfile, glob, collections
sys.path.insert(0, "/mnt/sdc/omk-model-optimizer/code/omk-v6corpus")
from transformers import AutoTokenizer
from omk_qad import rollouts as R

SEQ = 16384
tok = AutoTokenizer.from_pretrained("/mnt/sdc/ml/models/Cyber-Tiel-Coder-27B-A3B")
A = ["/mnt/sdc/automaticum/bin/automaticum"]
ENV = {"AUTOMATICUM_CONFIG": "/mnt/sdc/automaticum/config", "PATH": "/usr/bin:/bin"}
cls = {}
for l in open(sys.argv[2]):
    m = re.match(r"(EASY|MEDIUM|HARD)\s+\S+\s+\S+\s+\d+\s+(\S+)", l)
    if m: cls[m.group(2)] = m.group(1)

def nwin(n_tok, first_scored, stride):  # windows() count for one example: scored span [first_scored, n_tok)
    e, cnt, scored_to = min(SEQ, n_tok), 0, 0
    while True:
        if e > max(first_scored, scored_to): cnt += 1
        scored_to = e
        if e >= n_tok: return cnt
        e = min(e + stride, n_tok)

import os
done = {json.loads(l)["run"] for l in open(sys.argv[3])} if os.path.exists(sys.argv[3]) else set()
out = open(sys.argv[3], "a")
for line in open(sys.argv[1]):
    rid, task, comp = line.rstrip("\n").split("\t")
    if rid in done: continue
    show = subprocess.run(A + ["run", "show", rid], capture_output=True, text=True, env=ENV, cwd="/mnt/sdc/automaticum/repo").stdout
    m = re.search(r"model_requests\s+requests\s+\S+\s+\S+\s+([0-9a-f]{12})", show)
    if not m:
        out.write(json.dumps({"run": rid, "task": task, "error": "no model_requests"}) + "\n"); continue
    h = m.group(1); blob = glob.glob(f"/mnt/sdc/automaticum/data/blobs/{h[:2]}/{h[2:4]}/{h}*")[0]
    raw = subprocess.run(["zstd", "-dc", blob], capture_output=True).stdout
    tf = tarfile.open(fileobj=io.BytesIO(raw))
    files = {mm.name: mm for mm in tf.getmembers() if mm.isfile()}
    reqs = sorted(n for n in files if n.endswith(".json") and not n.endswith(".response.json"))
    chains, cur, prev_text = [], [], None
    refused = collections.Counter()
    for n in reqs:
        body = json.load(tf.extractfile(files[n])); body = body.get("body", body)
        rn = n[:-5] + ".response.json"
        resp = json.load(tf.extractfile(files[rn])) if rn in files else None
        got = R.render_captured(tok, body, resp, [], {})
        if isinstance(got, str):
            refused[got] += 1; continue
        text, roles = got
        if prev_text is not None and text.startswith(prev_text):
            cur.append((n, text, roles))
        else:
            if cur: chains.append(cur)
            cur = [(n, text, roles)]
        prev_text = text
    if cur: chains.append(cur)
    rec0 = None
    rec = {"run": rid, "task": task, "cls": cls.get(task, "?"), "completion_tokens": int(comp), "requests": len(reqs),
           "refused": dict(refused), "chains": []}
    for ch in chains:
        per_req_win = scored = 0
        ok_ch = []
        for n, text, roles in ch:
            try:
                ids, tr = R.token_roles(tok, text, roles)
            except ValueError:  # same refusal as rollouts.build (id <-> char map would be wrong)
                refused["no_roundtrip"] += 1; continue
            ok_ch.append((n, text, roles))
            first = int((tr > 0).argmax()) if (tr > 0).any() else len(ids)
            per_req_win += nwin(len(ids), first, SEQ // 2)
            scored += int((tr > 0).sum())
        if not ok_ch: continue
        ch = ok_ch
        # trajectory: union of the scored chars of every request, laid onto the last render
        last_text = ch[-1][1]; import numpy as np
        u = np.zeros(len(last_text), np.int8)
        for n, text, roles in ch: u[: len(roles)] = np.maximum(u[: len(roles)], roles)
        try:
            ids, tr = R.token_roles(tok, last_text, u)
        except ValueError:
            refused["traj_no_roundtrip"] += 1; continue
        first = int((tr > 0).argmax()) if (tr > 0).any() else len(ids)
        rec["chains"].append({"requests": len(ch), "tokens": len(ids), "scored": int((tr > 0).sum()), "scored_per_request_sum": scored,
                              "win_per_request": per_req_win, "win_traj_s8k": nwin(len(ids), first, 8192),
                              "win_traj_s4k": nwin(len(ids), first, 4096)})
    out.write(json.dumps(rec) + "\n"); out.flush()
    print(rid, rec["cls"], task, "req", len(reqs), "chains", [(c["requests"], c["tokens"], c["win_per_request"], c["win_traj_s8k"]) for c in rec["chains"]], dict(refused), flush=True)
