#!/usr/bin/env python3
"""Own-regime reference for the v6 corpus card: thinking length (tokens) of EVERY captured v6 response (raw, whole blocks,
before windowing), parts 1-3 incl. eval; plus per part. Out: own_regime.json {think_p50, think_p90, ...}."""
import glob, json, sys, statistics
sys.path.insert(0, "/mnt/sdc/omk-model-optimizer/code/omk-v6corpus")
from transformers import AutoTokenizer
from omk_qad.rollouts import parse_response
B = "/mnt/sdc/omk-model-optimizer/runs/v6_onpolicy"
tok = AutoTokenizer.from_pretrained("/mnt/sdc/ml/models/Qwen3.8-27B-Omnimerge-v6")
def q(v, p): v = sorted(v); return v[min(len(v) - 1, int(p * len(v)))] if v else 0
res, allv = {}, []
for part, pat in (("part1", f"{B}/cap_sft11_train/*/*.response.json"), ("part2", f"{B}/cap_part2/*/*.response.json"),
                  ("part3", f"{B}/cap_code_train/*/*.response.json")):
    texts = []
    for f in glob.glob(pat):
        r = json.load(open(f))
        if r.get("status") != 200: continue
        try: m, _ = parse_response(r.get("body") or "")
        except Exception: continue
        if m.get("reasoning_content"): texts.append(m["reasoning_content"])
    lens = [len(x) for x in tok(texts, add_special_tokens=False)["input_ids"]] if texts else []
    allv += lens
    res[part] = {"n": len(lens), "p10": q(lens, .1), "p50": q(lens, .5), "p90": q(lens, .9), "max": max(lens, default=0)}
res.update(think_p50=q(allv, .5), think_p90=q(allv, .9), n=len(allv),
           source="every captured v6 bf16 response (reasoning_content, whole blocks), parts 1-3, before windowing")
json.dump(res, open(sys.argv[1], "w"), indent=1); print(json.dumps(res))
