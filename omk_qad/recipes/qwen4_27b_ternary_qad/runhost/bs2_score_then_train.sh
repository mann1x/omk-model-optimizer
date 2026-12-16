#!/bin/bash
# bm-930 / bm-926: when the sharded GPU scoring of the reference quants has ended, write their complete results from
# the shards' rows and resume the training (both GPUs must be free, bs2_train.sh checks it).
#   OMK=<tree with gguf_score> [SNAPSHOT_KEEP=4] bs2_score_then_train.sh NAME=FILE [NAME=FILE ...]
# Markers in $S/score_then_train.log: STT_ARMED / STT_SCORED / STT_RESULT / STT_TRAIN / STT_ABORT.
set -uo pipefail
OMK=${OMK:?tree}; S=/mnt/sdc/ml/qwen4/gguf_score; R=$OMK/omk_qad/recipes/qwen4_27b_ternary_qad/runhost
TRAIN=/mnt/sdc/omk-model-optimizer/code/omk-qwen4qad/omk_qad/recipes/qwen4_27b_ternary_qad/runhost/bs2_train.sh
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a $S/score_then_train.log; }
say "STT_ARMED $* keep ${SNAPSHOT_KEEP:-1}"
n=0; while ps -eo args | grep -q "[l]lama_topk_b12386\|[o]mk_qad.gguf_score"; do
  n=$((n + 1)); [ $n -gt 720 ] && { say "STT_ABORT scoring still running after 2 h"; exit 1; }; sleep 10; done
say "STT_SCORED $(grep -a -c "SCORE_FAIL" <(sed -n '/SCORE_SHARDS/,$p' $S/score.log)) failures since the shard launch"
OMK=$OMK bash $R/bs2_score_gguf.sh cpu 1 "$@" > $S/merge.out 2>&1
for pair in "$@"; do
  n=${pair%%=*}; say "STT_RESULT $(grep -a "SCORE_RESULT $n \|SCORE_SKIP $n \|SCORE_FAIL $n " $S/score.log | tail -n 1 | cut -c1-220)"
done
bad=0; for pair in "$@"; do grep -a "SCORE_RESULT ${pair%%=*} " $S/score.log | tail -n 1 | grep -q "complete True" || bad=1; done
[ $bad = 0 ] || say "STT_WARN a result is not complete (see above); the training is resumed anyway"
( SNAPSHOT_KEEP=${SNAPSHOT_KEEP:-1} setsid nohup bash $TRAIN > /dev/null 2>&1 < /dev/null & ) > /dev/null 2>&1
sleep 15; say "STT_TRAIN $(tail -n 1 /mnt/sdc/ml/qwen4/ternary_v1/run1.driver.log | cut -c1-200)"
