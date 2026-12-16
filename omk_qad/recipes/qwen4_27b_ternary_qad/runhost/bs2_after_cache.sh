#!/bin/bash
# bm-926: start the training when the teacher cache is complete and the throwaway trend run has left GPU1.
# Runs on bs2 so that nothing depends on a waiter on solidpc. Stop this chain: touch $T/q4tern_after_cache.stop
T=/mnt/sdc/ml/qwen4/ternary_v1; S=$T/smoke_real
R=/mnt/sdc/omk-model-optimizer/code/omk-qwen4qad/omk_qad/recipes/qwen4_27b_ternary_qad
say() { echo "[$(date -u +%FT%TZ)] $*"; }
say "AFTER_CACHE_ARMED keep ${SNAPSHOT_KEEP:-1}"
until grep -a -q "Q4CACHE_DONE\|Q4CACHE_FAILED" $T/q4tern_cache.log; do [ -e $T/q4tern_after_cache.stop ] && { say "AFTER_CACHE_STOPPED"; exit 0; }; sleep 30; done
grep -a -q "Q4CACHE_DONE" $T/q4tern_cache.log || { say "AFTER_CACHE_ABORT cache failed"; exit 1; }
say "cache done: $(tail -n 1 $T/q4tern_cache.log)"
until grep -a -q "TREND_RC" $S/trend.log; do [ -e $T/q4tern_after_cache.stop ] && { say "AFTER_CACHE_STOPPED"; exit 0; }; sleep 30; done
n=0; until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>=2000' | wc -l)" -eq 0 ] || [ $n -ge 40 ]; do sleep 15; n=$((n+1)); done
[ -e $T/q4tern_after_cache.stop ] && { say "AFTER_CACHE_STOPPED"; exit 0; }
say "AFTER_CACHE_LAUNCH"
bash $R/runhost/bs2_train.sh; say "AFTER_CACHE_TRAIN_EXIT rc $?"
