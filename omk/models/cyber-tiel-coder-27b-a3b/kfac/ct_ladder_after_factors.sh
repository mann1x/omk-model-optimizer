#!/bin/bash
# ct_ladder_after_factors.sh -- bm-910 (opencoti #2689: GPU1 free until ~07:00 CET 12-09): when the repaired Coder K-FAC factors
# finish (CTK_DONE after the 16:25Z relaunch), move the PRE-REPAIR ladder dir aside (ladder -> ladder.v1_prerepair: its tiers,
# Dec-5 base gate and kfac_cache were built on the pre-repair factors/BF16; nothing deleted), then start ct_ladder.sh (BASE = the
# sampler-20261208 BF16) and ct_publish.sh (HF per tier; ollama holds until $LAD/.ollama_ok, set by the coordinator after checking
# the first tier). Drain: echo drain > ladder/control. Lines CLA_* in ct_ladder_after_factors.log.
set -uo pipefail
R=/mnt/sdc/omk-model-optimizer/runs/ct_coder_qad; L=$R/ct_ladder_after_factors.log; say(){ echo "[cla $(date -u +%FT%TZ)] $*" >> $L; }
say "CLA_WAIT factors"
for i in $(seq 1 240); do
  o=$(sed -n "/16:25:23Z\] CTK_START/,\$p" $R/kfac_chain.log | grep -aE "CTK_(DONE|FAIL|DRAINED)" | tail -1)
  [ -n "$o" ] && break; sleep 30; done
case "$o" in *CTK_DONE*) say "CLA_FACTORS $o";; *) say "CLA_FAIL factors: ${o:-timeout}"; exit 1;; esac
sleep 20; used=$(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits); [ "${used:-99999}" -lt 2000 ] || { say "CLA_FAIL GPU1 busy $used MiB"; exit 1; }
[ -e $R/ladder.v1_prerepair ] && { say "CLA_FAIL ladder.v1_prerepair already exists"; exit 1; }
mv $R/ladder $R/ladder.v1_prerepair && say "CLA_MOVED ladder -> ladder.v1_prerepair" || { say "CLA_FAIL move"; exit 1; }
( cd $R && setsid nohup bash $R/ct_ladder.sh >> $R/ladder.nohup.out 2>&1 < /dev/null & )
sleep 60; mkdir -p $R/ladder; ( cd $R && setsid nohup bash $R/ct_publish.sh >> $R/publish.nohup.out 2>&1 < /dev/null & )
sleep 5; say "CLA_STARTED ladder + publish: $(tail -1 $R/ladder/ladder.log 2>/dev/null | cut -c1-200)"
