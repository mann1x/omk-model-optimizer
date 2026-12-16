#!/bin/bash
# bm-930 / bm-926 (owner 2026-12-16 17:13 CET): the training is taken off the GPUs for the faster-encode work, and the
# reference quants are scored on the GPUs meanwhile. Waits for the eval + numbered snapshot of step $AT, drains the run,
# stops the CPU scoring lane (its finished windows are kept) and scores on GPU over the full eval set:
#   cuda:1  IQ2_XXS (resumes IQ2_XXS.rows.json)      cuda:0  IQ2_M
#   OMK=<omk-model-optimizer tree with gguf_score> [AT=200] bs2_drain_then_score.sh
# Markers in $S/drain_then_score.log: DTS_ARMED / DTS_EVAL / DTS_DRAINED / DTS_SCORING / DTS_ABORT.
# Resume of the training afterwards: SNAPSHOT_KEEP=4 bs2_train.sh (GPUs must be free: stop or finish the scoring first;
# scoring resumes from its per-window sums).
set -uo pipefail
OMK=${OMK:?tree}; AT=${AT:-200}; T=/mnt/sdc/ml/qwen4/ternary_v1; S=/mnt/sdc/ml/qwen4/gguf_score; G=/mnt/sdc/ml/qwen4/gguf_27b
TR=/mnt/sdc/omk-model-optimizer/code/omk-qwen4qad/omk_qad/recipes/qwen4_27b_ternary_qad/run.sh
R=$OMK/omk_qad/recipes/qwen4_27b_ternary_qad/runhost/bs2_score_gguf.sh
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a $S/drain_then_score.log; }
say "DTS_ARMED at step $AT omk $(cat $OMK/COMMIT 2> /dev/null)"
n=0; snap=$(printf "%s/run1/stage1/ckpt_step%07d.pt" $T $AT)
until grep -a -q "^EVAL {\"tag\": \"step$AT\"" $T/run1.train.log && [ -s $snap ]; do
  n=$((n + 1)); [ $n -gt 180 ] && { say "DTS_ABORT no eval + snapshot of step $AT within 90 min"; exit 1; }
  grep -a -q "Q4TERN_FAIL\|Q4TERN_DRAINED\|Q4TERN_DONE" <(tail -n 1 $T/run1.driver.log) && { say "DTS_ABORT the run ended by itself: $(tail -n 1 $T/run1.driver.log | cut -c1-160)"; exit 1; }
  sleep 30
done
say "DTS_EVAL $(grep -a "^EVAL {\"tag\": \"step$AT\"" $T/run1.train.log | cut -c1-140)"
timeout 900 bash $TR drain > $S/drain.out 2>&1; say "DTS_DRAIN rc $? $(tail -n 1 $S/drain.out | cut -c1-200)"
n=0; until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -n 1)" -lt 2000 ]; do
  n=$((n + 1)); [ $n -gt 120 ] && { say "DTS_ABORT GPUs not free 10 min after the drain"; exit 1; }; sleep 5; done
say "DTS_DRAINED $(tail -n 1 $T/run1.driver.log | cut -c1-120)"
for pg in $(ps -eo pgid,args | awk '/[l]ane_iq2xxs.sh/{print $1}' | sort -u); do kill -TERM -- -$pg; done
n=0; while ps -eo args | grep -q "[l]lama_topk_b12386" && [ $n -lt 30 ]; do sleep 1; n=$((n + 1)); done
( OMK=$OMK ORDER=scored THREADS=12 CORES=0-11 setsid nohup bash $R cuda:1 1 IQ2_XXS=$G/onebit_trials/iq2xxs.gguf > $S/gpu_IQ2_XXS.lane.log 2>&1 < /dev/null & ) > /dev/null 2>&1
( OMK=$OMK ORDER=scored THREADS=12 CORES=12-15,24-31 setsid nohup bash $R cuda:0 1 IQ2_M=$G/Qwen4-27B-A3B-Coder-IQ2_M.gguf > $S/gpu_IQ2_M.lane.log 2>&1 < /dev/null & ) > /dev/null 2>&1
say "DTS_SCORING IQ2_XXS on cuda:1 (resumed), IQ2_M on cuda:0"
