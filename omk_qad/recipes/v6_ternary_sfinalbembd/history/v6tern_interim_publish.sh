#!/bin/bash
# v6tern_interim_publish.sh -- bm-905 interim release of the v6 ternary QAD student `sfinalbembd` (owner GO 2026-12-11 17:25 CET).
# Runs on bs2. Lines PUB_* in /mnt/sdc/omnimerge_v6/pub905/publish.log. Resumable: a stage that verified writes a .done marker.
#  A  HF ManniX-ITA/Qwen3.8-27B-Omnimerge-v6-MTP-GGUF: Qwen3.8-27B-Omnimerge-v6-{PTQ1_0,PQ2_0}.gguf (MTP head included) + .sha256
#     sidecars (format "<sha>  <file>", as the other tiers) + mmproj-Qwen3.8-27B-Omnimerge-v6-Q8_0.gguf; each verified on the Hub
#     (size + LFS sha256). Then README.md = docs/hf_cards/omnimerge_v6_mtp_gguf/README.staged.md (gitleaks-clean 17:26).
#  B  12 xollama tags mannix/omnimerge-v6:[mtp-][vision-|lvision-]{ptq1_0,pq2_0} (:latest untouched) on bs2 xollama :22434,
#     mirroring mannix/bonsai-2-27b: RENDERER qwen3.8 / PARSER qwen3.5 / the same params blob (e7a4ccdae39a: temp 1, top_k 20,
#     top_p 0.95, min_p 0.05, think_budget high + message) / LICENSE = Apache-2.0 + PrismML NOTICE (as the Bonsai tags: our MLP and
#     embedding are Bonsai 2's). plain = NextN-stripped files, mtp- = with the trained Q4_K head; vision- = v6 mmproj F16,
#     lvision- = v6 mmproj Q8_0. Gate per tag, then push + verify the registry manifest equals the local one.
set -uo pipefail
P=/mnt/sdc/omnimerge_v6/pub905; H=$P/hf; W=$P/ollama; mkdir -p $H $W; L=$P/publish.log
E=/mnt/sdc/omk-model-optimizer/runs/v6_ternary/export_freeze_stepfinalbembd; S=Qwen3.8-27B-Omnimerge-v6-ternary-bonsai2-attn-stepfinalbembd
MM=/mnt/sdc/omnimerge_v6/mmproj; REPO=ManniX-ITA/Qwen3.8-27B-Omnimerge-v6-MTP-GGUF; ST=Qwen3.8-27B-Omnimerge-v6
PY=/srv/ml/envs/envs/omk-modelopt/bin/python; HFB=/usr/local/bin/hf
export XOLLAMA_HOST=127.0.0.1:22434 OLLAMA_HOST=127.0.0.1:22434; X=/usr/local/bin/xollama; N=mannix/omnimerge-v6; PUB_PARAMS=e7a4ccdae39a
say(){ echo "[pub $(date -u +%FT%TZ)] $*" | tee -a $L; }
[ -s $P/README.staged.md ] || { say "PUB_FAIL no README.staged.md"; exit 1; }
say "PUB_START"
# ---- A: HF ----
declare -A SRC=([$ST-PTQ1_0.gguf]=$E/$S-PTQ1_0.gguf [$ST-PQ2_0.gguf]=$E/$S-PQ2_0.gguf [mmproj-$ST-Q8_0.gguf]=$MM/mmproj-$ST-Q8_0.gguf)
for f in $ST-PTQ1_0.gguf $ST-PQ2_0.gguf mmproj-$ST-Q8_0.gguf; do
  [ -e $H/$f.done ] && { say "PUB_HF_SKIP $f (verified before)"; continue; }
  [ -e $H/$f ] || ln ${SRC[$f]} $H/$f || { say "PUB_FAIL link $f"; exit 1; }
  [ -s $H/$f.sha256 ] || ( cd $H && nice -n 10 sha256sum $f > $f.sha256.tmp && mv $f.sha256.tmp $f.sha256 )
  ups="$f"; [[ $f == mmproj-* ]] || ups="$f $f.sha256"
  for u in $ups; do
    nice -n 5 $HFB upload $REPO $H/$u $u --repo-type model --commit-message "bm-905 interim ternary: $u" >> $P/hf_upload.out 2>&1 || { say "PUB_FAIL upload $u"; exit 1; }
  done
  $PY - $REPO $f $H/$f $(cut -d' ' -f1 $H/$f.sha256) <<'PYV' >> $L 2>&1 || { say "PUB_FAIL verify $f"; exit 1; }
import os, sys
from huggingface_hub import HfApi
repo, name, lp, sha = sys.argv[1:5]
info = HfApi().get_paths_info(repo, [name], expand=True)[0]
rs = info.lfs.sha256 if info.lfs else None
assert info.size == os.path.getsize(lp), (info.size, os.path.getsize(lp))
assert rs == sha, (rs, sha)
print("verified", name, info.size, rs[:16])
PYV
  touch $H/$f.done; say "PUB_HF_OK $f $(cut -c1-16 $H/$f.sha256)"
done
if [ ! -e $H/README.done ]; then
  $HFB upload $REPO $P/README.staged.md README.md --repo-type model --commit-message "card: ternary PTQ1_0/PQ2_0 interim release (bm-905)" >> $P/hf_upload.out 2>&1 || { say "PUB_FAIL README"; exit 1; }
  $PY -c "
import sys,hashlib
from huggingface_hub import hf_hub_download
p=hf_hub_download('$REPO','README.md',force_download=True)
a,b=open(p,'rb').read(),open('$P/README.staged.md','rb').read(); sys.exit(0 if a==b else 1)" || { say "PUB_FAIL README readback differs"; exit 1; }
  touch $H/README.done; say "PUB_HF_README_OK"
fi
# ---- B: xollama tags ----
LIC=$W/LICENSE; NOT=$W/NOTICE.txt
for d in 59899c6091b5:LICENSE 1112e87a9834:NOTICE.txt; do
  [ -s $W/${d#*:} ] && continue
  dg=$(curl -s -m 30 -H 'Accept: application/vnd.docker.distribution.manifest.v2+json' https://registry.ollama.ai/v2/mannix/bonsai-2-27b/manifests/ptq1_0 | python3 -c "import json,sys;print([l['digest'] for l in json.load(sys.stdin)['layers'] if '${d%%:*}' in l['digest']][0])")
  curl -sfL -m 60 -o $W/${d#*:} https://registry.ollama.ai/v2/mannix/bonsai-2-27b/blobs/$dg || { say "PUB_FAIL license blob $d"; exit 1; }
done
declare -A M=([ptq1_0]=$E/$S-nomtp-PTQ1_0.gguf [pq2_0]=$E/$S-nomtp-PQ2_0.gguf [mtp-ptq1_0]=$E/$S-PTQ1_0.gguf [mtp-pq2_0]=$E/$S-PQ2_0.gguf)
VIS=$MM/mmproj-$ST-F16.gguf; LVIS=$MM/mmproj-$ST-Q8_0.gguf
for f in ${M[@]} $VIS $LVIS $LIC $NOT; do [ -s $f ] || { say "PUB_FAIL missing $f"; exit 1; }; done
mf(){ local model=$1 proj=$2
  echo "FROM $model"; [ -n "$proj" ] && echo "FROM $proj"
  echo "RENDERER qwen3.8"; echo "PARSER qwen3.5"
  printf 'PARAMETER temperature 1\nPARAMETER top_k 20\nPARAMETER top_p 0.95\nPARAMETER min_p 0.05\nPARAMETER presence_penalty 0\nPARAMETER repeat_penalty 1\nPARAMETER think_budget high\n'
  printf 'PARAMETER think_budget_message """\n\nI have used my thinking budget. I must stop analysing now and act on what I have: make the tool call, or give a short final answer if no call is needed.\nI'"'"'ll be more terse and concise now and maybe I need to consider a different approach.\n"""\n'
  printf 'LICENSE """%s"""\n' "$(cat $LIC)"; printf 'LICENSE """%s"""\n' "$(cat $NOT)"; }
TAGS=""; for q in ptq1_0 pq2_0; do for m in "" mtp-; do for v in "" vision- lvision-; do TAGS="$TAGS ${m}${v}${q}"; done; done; done
for t in $TAGS; do
  [ -e $W/$t.pushed ] && { say "PUB_TAG_SKIP $t (pushed before)"; continue; }
  q=${t##*-}; base=$q; [[ $t == mtp-* ]] && base=mtp-$q
  proj=""; [[ $t == *lvision-* ]] && proj=$LVIS || { [[ $t == *vision-* ]] && proj=$VIS; }
  mf ${M[$base]} "$proj" > $W/Modelfile.$t
  $X create $N:$t -f $W/Modelfile.$t > $W/create.$t.log 2>&1 || { say "PUB_FAIL create $t: $(tail -2 $W/create.$t.log | tr '\n' ' ')"; exit 1; }
  mfst=/mnt/sdc/ollama/models/manifests/registry.ollama.ai/mannix/omnimerge-v6/$t
  python3 - $mfst $t $PUB_PARAMS "$proj" > $W/gate.$t.txt <<'PYG' || { say "PUB_FAIL gate $t: $(cat $W/gate.$t.txt)"; exit 1; }
import json,sys
p,t,pub,proj=sys.argv[1:5]; m=json.load(open(p)); L={}
for l in m["layers"]: L.setdefault(l["mediaType"].split(".")[-1],[]).append(l["digest"][7:])
cfg=json.load(open("/mnt/sdc/ollama/models/blobs/sha256-"+m["config"]["digest"][7:]))
ft={"ptq1_0":"PTQ1_0","pq2_0":"PQ2_0"}[t.split("-")[-1]]
ok=(L.get("params",[""])[0].startswith(pub) and len(L.get("model",[]))==1 and len(L.get("license",[]))==2
    and cfg.get("renderer")=="qwen3.8" and cfg.get("parser")=="qwen3.5" and len(L.get("projector",[]))==(1 if proj else 0))
print(t, "OK" if ok else "BAD", {k:[d[:12] for d in v] for k,v in L.items()}, cfg.get("renderer"), cfg.get("parser"), cfg.get("file_type"), "want", ft)
sys.exit(0 if ok else 1)
PYG
  say "PUB_TAG_OK $(cat $W/gate.$t.txt)"
  $X push $N:$t > $W/push.$t.log 2>&1 || { say "PUB_FAIL push $t: $(tail -2 $W/push.$t.log | tr '\n' ' ')"; exit 1; }
  python3 - $mfst $N $t <<'PYP' >> $L 2>&1 || { say "PUB_FAIL registry verify $t"; exit 1; }
import json,sys,urllib.request
p,n,t=sys.argv[1:4]; loc=json.load(open(p))
rq=urllib.request.Request(f"https://registry.ollama.ai/v2/{n}/manifests/{t}",headers={"Accept":"application/vnd.docker.distribution.manifest.v2+json"})
rem=json.load(urllib.request.urlopen(rq,timeout=60))
keep=lambda m:sorted(l["digest"] for l in m["layers"] if not l["mediaType"].endswith("manifest.v2+json"))+[m["config"]["digest"]]
a,b=keep(loc),keep(rem)  # xollama keeps a local-only manifest.v2+json layer (provenance) that push does not send
assert a==b,(a,b); print("registry ok",t)
PYP
  touch $W/$t.pushed; say "PUB_PUSHED $t"
done
say "PUB_DONE HF 3 files + card, 12 tags pushed and verified"
