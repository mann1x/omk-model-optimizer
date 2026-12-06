#!/usr/bin/env python3
"""v6l_rows.py -- bm-914: build the on-policy ladder rows (card, ollama card, kfac-rounding §6.4) from the bs2 ladder results.

Reads, over ssh, every runs/v6_qad_onpolicy/ladder/<TIER> with .published_ollama: ptq.eval.json, kfac.eval.json, times.tsv,
mlp.log / attn.log KFACR_DONE ratios; file sizes from the HF API. Writes the three blocks between
<!-- onpolicy-tiers:start --> / <!-- onpolicy-tiers:end --> markers and removes the redone tiers' rows from the OLD tables
(card: the "| Tier |" table; ollama card: its <tbody> rows). Prints a summary. --dry-run prints the rows only.
"""
import json, re, subprocess, sys
L = "/mnt/sdc/omk-model-optimizer/runs/v6_qad_onpolicy/ladder"
ORDER = "Q8_0 Q6_K_L Q6_K Q5_K_L Q5_K_M Q5_K_S Q4_K_L Q4_K_M Q4_K_S IQ4_XS IQ4_NL Q3_K_XL Q3_K_L Q3_K_M Q3_K_S IQ3_M IQ3_XS IQ3_XXS Q2_K IQ2_M IQ2_S IQ2_XS".split()
CARD = "/shared/dev/omk-model-optimizer/omk/models/qwen3.8-27b-omnimerge-v6/cards/v6_gguf_card.md"
OLC = "/srv/dev-disk-by-uuid-f8b1803e-334f-4f4b-af3b-f802bb6883c5/backup_models/docs/ollama_card_omnimerge_v6.html"
DOC = "/shared/dev/omk-model-optimizer/omk/docs/kfac-rounding.md"
REPO = "ManniX-ITA/Qwen3.8-27B-Omnimerge-v6-MTP-GGUF"; STEM = "Qwen3.8-27B-Omnimerge-v6"
S, E = "<!-- onpolicy-tiers:start -->", "<!-- onpolicy-tiers:end -->"

remote = r'''
cd %s; for d in */; do t=${d%%/}; [ -e $t/.published_ollama ] || continue
python3 - $t <<'PY'
import json,re,sys
t=sys.argv[1]; r={"tier":t}
for a in ("ptq","kfac"): r[a]=json.load(open(f"{t}/{a}.eval.json"))
tm={}
for l in open(f"{t}/times.tsv"):
    k,v=l.split(); tm.setdefault(k,[]).append(int(v))
r["times"]=tm
for s in ("mlp","attn"):
    m=[x for x in open(f"{t}/{s}.log",errors="ignore") if x.startswith("KFACR_DONE")]
    g=re.search(r"\(([0-9.]+)x\)", m[-1]) if m else None; r[s+"_x"]=float(g.group(1)) if g else None
print(json.dumps(r))
PY
done''' % L
out = subprocess.run(["ssh", "-n", "bs2", remote], capture_output=True, text=True, timeout=120).stdout
R = {r["tier"]: r for r in (json.loads(x) for x in out.splitlines() if x.startswith("{"))}
from huggingface_hub import HfApi
info = {i.path: i.size for i in HfApi().get_paths_info(REPO, [f"{STEM}-{t}.gguf" for t in R])}
def mins(s): return f"{s/60:.0f} min" if s < 5400 else f"{s/3600:.1f} h"
rows = []
for t in [t for t in ORDER if t in R]:
    r = R[t]; p, k = r["ptq"], r["kfac"]; tm = r["times"]
    wall = tm["ptq"][0] + tm["mlp"][0] + tm["attn"][0] + tm["score"][0]
    rows.append(dict(t=t, gb=info.get(f"{STEM}-{t}.gguf", 0) / 1e9, p=p, k=k, d=(k["klk"] - p["klk"]) / p["klk"] * 100,
                     mx=r["mlp_x"], ax=r["attn_x"], wall=wall, tm=tm))
def h(t): return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", re.sub(r"`(.+?)`", r"<code>\1</code>", t))
NOTES = json.load(open(__file__.rsplit("/", 1)[0] + "/v6l_notes.json"))
md = ["| Tier | Size | KL, plain `llama-quantize` + imatrix | KL, **K-FAC** (MLP + attention) | ΔKL | Notes |", "|---|---|---|---|---|---|"]
md += [
       f"| {x['t']} | {x['gb']:.2f} GB | {x['p']['klk']:.5f} | **{x['k']['klk']:.5f}** | {'−' if x['d']<0 else '+'}{abs(x['d']):.1f} % | {NOTES.get(x['t'], '').replace('attention template ¹', 'attention type lift').strip('; ')} |" for x in rows]
doc = ["| tier | size (GB) | llama-quantize + imatrix klk / top1 | **K-FAC** (MLP + attention) klk / top1 | ΔKL | MLP rounding error vs RTN | attention rounding error vs RTN | wall time (twin / MLP / attention / scores) |",
       "|---|---:|---|---|---:|---:|---:|---|"]
doc += [f"| {x['t']} | {x['gb']:.2f} | {x['p']['klk']:.5f} / {x['p']['top1']:.4f} | **{x['k']['klk']:.5f} / {x['k']['top1']:.4f}** | {'−' if x['d']<0 else '+'}{abs(x['d']):.1f} % | {x['mx']:.3f}x | {x['ax']:.3f}x | {mins(x['wall'])} ({x['tm']['ptq'][0]//60} / {x['tm']['mlp'][0]//60} / {x['tm']['attn'][0]//60} / {x['tm']['score'][0]//60} min) |" for x in rows]
html = "".join(f'<tr><td>{x["t"]}</td><td align="right">{x["gb"]:.2f} GB</td><td align="right">{x["p"]["klk"]:.5f}</td><td align="right"><b>{x["k"]["klk"]:.5f}</b></td><td align="right">{"−" if x["d"]<0 else "+"}{abs(x["d"]):.1f} %</td><td>{h(NOTES.get(x["t"], "").replace("attention template ¹", "attention type lift").strip("; "))}</td></tr>\n' for x in rows)
if "--dry-run" in sys.argv:
    print("\n".join(md)); print(); print("\n".join(doc)); sys.exit(0)

def put(path, block):
    s = open(path).read()
    assert s.count(S) == 1 and s.count(E) == 1, path
    s = s[:s.index(S) + len(S)] + "\n" + block + "\n" + s[s.index(E):]
    return s
done = set(R)
# card
s = put(CARD, "\n".join(md))
old = s.index("| Tier | Size | KL, plain `llama-quantize` + imatrix | KL, **K-FAC** | ΔKL | Notes |")
lines = s[old:].split("\n"); keep = []
for i, l in enumerate(lines):
    m = re.match(r"\| \**([A-Z0-9_]+)\**(?: ⭐)?(?: [²³]+)* \|", l)
    if i > 1 and l.startswith("|") and m and m.group(1) in done: continue
    if i > 1 and not l.startswith("|"): keep += lines[i:]; break
    keep.append(l)
open(CARD, "w").write(s[:old] + "\n".join(keep))
# ollama card
s = put(OLC, '<table>\n<thead><tr><th>Tier</th><th>Size</th><th>KL, plain llama-quantize + imatrix</th><th>KL, <b>K-FAC</b> (MLP + attention)</th><th>ΔKL</th><th>Note</th></tr></thead>\n<tbody>\n' + html + "</tbody>\n</table>")
tail = s[s.index(E):]
tail = re.sub(r"<tr><td>(?:<b>)?([A-Z0-9_]+)(?:</b>)?(?: ⭐)?(?: [²³]+)*</td>.*?</tr>\n", lambda m: "" if m.group(1) in done else m.group(0), tail)
open(OLC, "w").write(s[:s.index(E)] + tail)
new_doc = put(DOC, "\n".join(doc))   # read BEFORE opening for write (opening truncates)
open(DOC, "w").write(new_doc)
print("ROWS", " ".join(x["t"] for x in rows))
