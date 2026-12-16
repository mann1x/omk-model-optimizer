#!/bin/bash
# bm-926 / bm-928: start the ternary training when BOTH the teacher cache and the AtomicChat imatrix of the pruned
# Qwen4-27B are done (owner 2026-12-16: the imatrix is computed before the two-day training takes the GPUs).
# Runs on bs2 so that nothing depends on a waiter on solidpc. Stop this chain: touch $T/q4tern_after_cache.stop
#   SNAPSHOT_KEEP=4 MERGE=<omnimergekit tree>/recipes/qwen4_35b_a3b_prune/runhost/gguf27_imatrix_merge.sh bs2_after_cache_imatrix.sh
# Markers: AFTER_CACHE_ARMED | STOPPED | ABORT <why> | IMATRIX_DONE | LAUNCH | TRAIN_EXIT rc
T=/mnt/sdc/ml/qwen4/ternary_v1; G=/mnt/sdc/ml/qwen4/gguf_27b; O=$G/imatrix_q8
R=/mnt/sdc/omk-model-optimizer/code/omk-qwen4qad/omk_qad/recipes/qwen4_27b_ternary_qad
MERGE=${MERGE:?path of gguf27_imatrix_merge.sh}
say() { echo "[$(date -u +%FT%TZ)] $*"; }
stopped() { [ -e $T/q4tern_after_cache.stop ] && { say "AFTER_CACHE_STOPPED"; exit 0; }; }
say "AFTER_CACHE_ARMED keep ${SNAPSHOT_KEEP:-1} merge $MERGE"
until grep -a -q "Q4CACHE_DONE\|Q4CACHE_FAILED" $T/q4tern_cache.log; do stopped; sleep 30; done
grep -a -q "Q4CACHE_DONE" $T/q4tern_cache.log || { say "AFTER_CACHE_ABORT cache failed"; exit 1; }
say "cache done: $(tail -n 1 $T/q4tern_cache.log)"
# imatrix: every part written, no worker left (bounded: 3 h after the cache)
n=0; until { [ "$(ls $O/part_?????.gguf 2> /dev/null | wc -l)" -eq 24 ] && ! ls -d $O/*.lock > /dev/null 2>&1; } || [ $n -ge 360 ]; do
  stopped
  if ! ps -eo args | awk '/[g]guf27_imatrix_worker/{f=1} END{exit !f}' && ! ls -d $O/*.lock > /dev/null 2>&1 \
     && [ "$(ls $O/part_?????.gguf 2> /dev/null | wc -l)" -ne 24 ]; then
    say "AFTER_CACHE_ABORT no imatrix worker left and $(ls $O/part_?????.gguf 2> /dev/null | wc -l) of 24 parts (training NOT started)"; exit 1
  fi
  sleep 30; n=$((n+1))
done
[ "$(ls $O/part_?????.gguf 2> /dev/null | wc -l)" -eq 24 ] || { say "AFTER_CACHE_ABORT imatrix not complete after 3 h (training NOT started)"; exit 1; }
if [ ! -s $G/imatrix.gguf ] || [ ! -s $G/imatrix.dat ]; then bash "$MERGE" || { say "AFTER_CACHE_ABORT imatrix merge failed (training NOT started)"; exit 1; }; fi
say "IMATRIX_DONE $(cat $G/imatrix.sha256 | tr '\n' ' ' | cut -c1-200)"
n=0; until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>=2000' | wc -l)" -eq 0 ] || [ $n -ge 40 ]; do sleep 15; n=$((n+1)); done
stopped
say "AFTER_CACHE_LAUNCH"
bash $R/runhost/bs2_train.sh; say "AFTER_CACHE_TRAIN_EXIT rc $?"
