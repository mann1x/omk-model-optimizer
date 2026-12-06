#!/bin/bash
# v6l_prep.sh -- bm-914 on-policy K-FAC ladder redo, prep (owner 2026-12-06 11:31 CET "when can we start kfac quantization").
# Restores to bs2 what the 12-05 cleanup removed: the BF16 base GGUF (re-convert of the HF weights, must reproduce sha a13c03ca)
# and the on-policy MLP + attention factors (HF datasets/ManniX-ITA/Qwen3.8-27B-Omnimerge-v6-KFAC-QAD-assets kfac/). Both run
# in parallel (CPU convert / network download); every step is idempotent (rerun resumes: snapshot_download skips finished files).
# Sentinels V6LP_* in $W/prep.log. bs2 downloads: HF_HUB_DISABLE_XET=1 (hf_xet large-file freeze, memory feedback_bs2_hf_download).
set -uo pipefail
Q=/mnt/sdc/omk-model-optimizer/runs/v6_qad_onpolicy; W=$Q/kfac; LOG=$W/prep.log
HF=/mnt/sdc/ml/models/Qwen3.8-27B-Omnimerge-v6; LC=/mnt/sdc/ml/llama.cpp-b12386; PY=/srv/ml/envs/envs/omk-modelopt/bin/python
PYH=/srv/ml/envs/envs/omnimergekit/bin/python
BASE=$W/Qwen3.8-27B-Omnimerge-v6-BF16.gguf; BASE_SHA=a13c03ca2cb0cbfe977aa5b7ff0915c724f74fd68d98bccb94411b9d73ee11a6
say(){ echo "[v6lp $(date -u +%FT%TZ)] $*" >> $LOG; }
a=$(df --output=avail -BG /mnt/sdc | tail -1 | tr -dc 0-9); [ "$a" -ge 240 ] || { say "V6LP_FAIL /mnt/sdc ${a}G < 240G"; exit 1; }
say "V6LP_START disk ${a}G"
( if [ ! -s $BASE ]; then
    rm -f $BASE.partial
    PYTHONPATH=$LC/gguf-py taskset -c 0-7 $PY $LC/convert_hf_to_gguf.py $HF --outtype bf16 --outfile $BASE.partial > $W/convert_ladder.log 2>&1 < /dev/null \
      || { say "V6LP_FAIL convert"; exit 1; }
    s=$(sha256sum $BASE.partial | cut -c1-64); [ "$s" = "$BASE_SHA" ] || { say "V6LP_FAIL base sha $s"; exit 1; }
    mv $BASE.partial $BASE; fi
  say "V6LP_BASE ok ${BASE_SHA:0:16}" ) &
CP=$!
( HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=0 $PYH - <<'PY' >> $W/factors_dl.log 2>&1
import os, shutil, time
from huggingface_hub import snapshot_download
R = "ManniX-ITA/Qwen3.8-27B-Omnimerge-v6-KFAC-QAD-assets"; W = "/mnt/sdc/omk-model-optimizer/runs/v6_qad_onpolicy/kfac"
stage = W + "/hfdl"
t = time.time()
snapshot_download(R, repo_type="dataset", local_dir=stage, max_workers=8,
                  allow_patterns=["kfac/factors_mlp_w512_s2048/*", "kfac/factors_attn_w512_s2048/*"])
for src, dst in (("kfac/factors_mlp_w512_s2048", "factors_w512_s2048"), ("kfac/factors_attn_w512_s2048", "factors_attn_w512_s2048")):
    s, d = os.path.join(stage, src), os.path.join(W, dst)
    if not os.path.exists(d):
        os.rename(s, d)
    print("DL_PLACED", d, len(os.listdir(d)), "files", flush=True)
print("DL_DONE %.0fs" % (time.time() - t), flush=True)
PY
  grep -q DL_DONE $W/factors_dl.log && say "V6LP_FACTORS $(du -sh $W/factors_w512_s2048 | cut -f1) MLP, $(du -sh $W/factors_attn_w512_s2048 | cut -f1) attn" || { say "V6LP_FAIL factors download"; exit 1; } ) &
DP=$!
wait $CP; c=$?; wait $DP; d=$?
[ $c = 0 ] && [ $d = 0 ] && say "V6LP_DONE" || say "V6LP_FAIL convert rc=$c download rc=$d"
