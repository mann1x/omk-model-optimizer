#!/usr/bin/env python
"""v6 corpus-gate on-policy audit (G3): bf16 v6 on a stratified sample of its own corpus windows.
Port of lean26/sft16_entdiag.py pass 1 to Qwen3.8 (markers <think>/</think>, <tool_call>/</tool_call>, <|im_*|>; no
softcap; plain forward exactly as the cache/trainer forward a window). Every scored (role 1/2) position: entropy, target
NLL, kind (content / thinking / tool_call / marker), top-64 log-probs. Output <out>/<tag>.pt for sft17/onpolicy_gate.py.
Usage: entdiag_v6.py --code C --model M --roles train.roles.jsonl --n 400 --out D --tag T"""
import argparse, collections, json, random, sys, time
from pathlib import Path
import torch
import torch.nn.functional as F
ap = argparse.ArgumentParser()
for k in ("--code", "--model", "--roles", "--out", "--tag"): ap.add_argument(k, required=True)
ap.add_argument("--n", type=int, default=400); ap.add_argument("--topk", type=int, default=64); ap.add_argument("--chunk", type=int, default=1024)
a = ap.parse_args(); sys.path.insert(0, a.code)
from omk_qad.ptq import load_text_causal_lm  # noqa: E402
t0 = time.time(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
rows = [l for l in open(a.roles) if l.strip()]
grp = collections.defaultdict(list)
for i, l in enumerate(rows):
    wid = json.loads(l[: l.index('"ids"')].rstrip(", ") + "}")["id"] if l.startswith('{"id"') else json.loads(l)["id"]
    top = wid.split("+")[0].split("/")[0]
    grp["part2" if top.startswith("run-") else ("part3" if top.startswith("code_") else "part1")].append(i)
rng = random.Random(0); pick = []
for g, ix in sorted(grp.items()):
    pick += [(g, i) for i in rng.sample(ix, max(1, round(a.n * len(ix) / len(rows))))]
model, tok = load_text_causal_lm(a.model, "cuda:0", torch.bfloat16); model.eval()
mark = {n: tok.convert_tokens_to_ids(n) for n in ("<think>", "</think>", "<tool_call>", "</tool_call>", "<|im_start|>", "<|im_end|>",
                                                  "<tool_response>", "</tool_response>")}
assert all(v is not None and v != tok.unk_token_id for v in mark.values()), mark
print("ENTDIAG markers", mark, "sample", collections.Counter(g for g, _ in pick), f"load {time.time()-t0:.0f}s", flush=True)
KIND = ["content", "thinking", "tool_call", "marker"]; mset = set(mark.values())
def kinds_of(ids):
    k = torch.zeros(len(ids), dtype=torch.int8); st = 0
    for j, t in enumerate(ids):
        if t in mset:
            k[j] = 3; st = 1 if t == mark["<think>"] else 2 if t == mark["<tool_call>"] else 0 if t in (mark["</think>"], mark["</tool_call>"], mark["<|im_end|>"]) else st
        else:
            k[j] = st
    return k
srcs = sorted(grp); rec = {k: [] for k in ("src", "kind", "role", "tgt", "ent", "nll", "top_i", "top_lp")}
wh = model.get_output_embeddings().weight; pos = 0
with torch.no_grad():
    for n_, (g, i) in enumerate(pick):
        w = json.loads(rows[i]); ids = w["ids"]; role = torch.tensor(w["role"], dtype=torch.int8)
        x = torch.tensor(ids, device="cuda:0")[None]
        h = model.model(input_ids=x).last_hidden_state[0]
        kr = kinds_of(ids)
        for c0 in range(0, len(ids) - 1, a.chunk):
            c1 = min(c0 + a.chunk, len(ids) - 1); rr = role[c0 + 1:c1 + 1]; m = (rr == 1) | (rr == 2)
            if not m.any(): continue
            lg = F.linear(h[c0:c1], wh)[m.to("cuda:0")].float(); tgt = x[0, c0 + 1:c1 + 1][m.to("cuda:0")]
            lsm = F.log_softmax(lg, -1); ent = -(lsm.exp() * lsm).sum(-1); nll = -lsm.gather(1, tgt[:, None])[:, 0]
            v, ix = lsm.topk(a.topk, -1)
            for k_, t_ in (("ent", ent.half()), ("nll", nll.half()), ("top_i", ix.int()), ("top_lp", v.half()), ("tgt", tgt.int())):
                rec[k_].append(t_.cpu())
            rec["kind"].append(kr[c0 + 1:c1 + 1][m]); rec["role"].append(rr[m]); rec["src"].append(torch.full((int(m.sum()),), srcs.index(g), dtype=torch.int16))
            pos += int(m.sum())
        if n_ % 25 == 0: print(f"ENTDIAG {n_+1}/{len(pick)} positions {pos} {time.time()-t0:.0f}s", flush=True)
res = {k: torch.cat(v) for k, v in rec.items()}; res["sources"], res["kinds"] = srcs, KIND
torch.save(res, out / f"{a.tag}.pt")
summ = {}
for s, sn in enumerate(srcs):
    for k, kn in enumerate(KIND):
        mm = (res["src"] == s) & (res["kind"] == k)
        if mm.any(): summ[f"{sn}|{kn}"] = {"n": int(mm.sum()), "nll": res["nll"][mm].float().mean().item(), "ent": res["ent"][mm].float().mean().item()}
(out / f"{a.tag}.summary.json").write_text(json.dumps(summ, indent=1))
print(f"ENTDIAG_DONE {a.tag} positions {pos} {time.time()-t0:.0f}s", flush=True)
