#!/bin/bash
# bm-903 step 7: v6 bf16 teacher cache (top-64) on the on-policy corpus v1 (corpus_v1/train.roles.jsonl, ONE source, n-seq = its
# 6537 windows = one epoch, no repeat; the planned order is kept by --data-order cache at train time). Eval = 16 evenly spread
# windows per part (eval_part{1,2,3}.spread.roles.jsonl). New cache imatrix (256 seqs) for the step-6 K-FAC re-measure.
# Refuses without the owner's corpus-card approval (omk/docs/protocols/corpus-gate.md G5). GPU0 (claim afc2cac06066).
set -uo pipefail
B=/mnt/sdc/omk-model-optimizer/runs/v6_onpolicy; C=$B/corpus_v1; Q=/mnt/sdc/omk-model-optimizer/runs/v6_qad_onpolicy; CACHE=$Q/cache
PY=/srv/ml/envs/envs/omk-modelopt/bin/python; OMK=/mnt/sdc/omk-model-optimizer/code/omk-v6corpus; LOG=$Q/cache.log; mkdir -p $Q
export PYTHONPATH=$OMK CUDA_HOME=/usr/local/cuda-12.8 PATH=/usr/local/cuda-12.8/bin:$PATH CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=16 PYTORCH_ALLOC_CONF=expandable_segments:True
fail(){ echo "V6CACHE_FAIL $(date -u +%FT%TZ) $*" | tee -a $LOG; exit 1; }
( cd $OMK && $PY -m omk_qad.corpus_card check $C/corpus_card.json ) || fail "corpus card not approved"
n=$(python3 -c "import json;print(json.load(open('$C/train.roles.stats.json'))['windows'])")
used=$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits); [ "$used" -lt 2000 ] || fail "GPU0 not free ($used MiB)"
free=$(df --output=avail -BG /mnt/sdc | tail -1 | tr -dc 0-9); [ "$free" -ge 60 ] || fail "only ${free}G free (cache ~42G + margin)"
echo "V6CACHE_START $(date -u +%FT%TZ) n_seq $n" | tee -a $LOG
# drain/resume (owner 2026-12-03): ops_drain.sh writes "drain" to $CACHE/control (exits at the next 64-window shard boundary,
#   ~3.5 min); ops_resume.sh relaunches this script, omk_qad resumes from the cached shards (identity + row sha checked).
python3 -c "import json,sys;json.dump({'stage':'cache','control':sys.argv[1],'state':sys.argv[2],'relaunch':sys.argv[3],'log':sys.argv[4]},open(sys.argv[5],'w'))" \
  $CACHE/control $CACHE/state.json "bash $B/v6_onpolicy_cache.sh" $Q/v6_onpolicy_cache.launch.out $Q/active.json
taskset -c 16-31 $PY -m omk_qad.train --phase cache --mode qad --model /mnt/sdc/ml/models/Qwen3.8-27B-Omnimerge-v6 --cache $CACHE \
  --layout /srv/ml/tmp/v6_qad/layout_split/layout_iq2xxs_split.pt --data $C/train.roles.jsonl \
  --eval-data $C/eval_part1.spread.roles.jsonl,$C/eval_part2.spread.roles.jsonl,$C/eval_part3.spread.roles.jsonl --eval-roles --n-eval 16 \
  --seq 16384 --n-seq $n --topk 64 --shard 64 --imatrix-seqs 256 --mtp train --device cuda:0 --llama-cpp /mnt/sdc/ml/llama.cpp-b12386 \
  >> $LOG 2>&1 < /dev/null || fail "cache rc $?: $(grep -v Warn $LOG | tail -3 | tr '\n' ' ' | cut -c1-400)"
st=$(python3 -c "import json;print(json.load(open('$CACHE/state.json')).get('status'))" 2>/dev/null)
[ "$st" = drained ] && { echo "V6CACHE_DRAINED $(date -u +%FT%TZ) $(python3 -c "import json;print(json.load(open('$CACHE/state.json')).get('cached'))") cached; resume = ops_resume.sh" | tee -a $LOG; exit 3; }
[ -s $CACHE/cache.json ] && [ -s $CACHE/eval.pt ] && [ -s $CACHE/imatrix.gguf ] || fail "cache outputs missing"
echo "V6CACHE_OK $(date -u +%FT%TZ)" | tee -a $LOG
