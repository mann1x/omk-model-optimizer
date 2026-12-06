#!/bin/bash
# v6 on-policy QAD corpus v1 (owner 2026-12-02: trajectory windows stride 4k, rejected compaction retries dropped).
# Code: bs2 code/omk-v6corpus = omk-v6attn + rollouts token_roles scored-only round trip + --trajectory (local omk tree).
set -uo pipefail
B=/mnt/sdc/omk-model-optimizer/runs/v6_onpolicy; C=$B/corpus_v1; PY=/srv/ml/envs/envs/omk-modelopt/bin/python
M=/mnt/sdc/ml/models/Qwen3.8-27B-Omnimerge-v6; ts(){ date -u +%FT%TZ; }
export PYTHONPATH=/mnt/sdc/omk-model-optimizer/code/omk-v6corpus TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
echo "[$(ts)] CB_START"
taskset -c 16-31 python3 $B/corpus_split.py || { echo "[$(ts)] CB_FAIL split"; exit 1; }
pids=()
for part in part1 part2 part3; do for sp in train eval; do
  taskset -c 16-31 $PY -m omk_qad.rollouts --model $M --capture $C/${sp}_$part --trajectory --pack --seq 16384 --stride 4096 \
    --template-kwargs '{}' --out $C/${sp}_$part.roles.jsonl > $C/${sp}_$part.build.log 2>&1 &
  pids+=($!)
done; done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
for f in $C/*.build.log; do echo "[$(ts)] CB_PART $(basename $f .build.log) $(tail -1 $f | cut -c1-600)"; done
[ $rc = 0 ] || { echo "[$(ts)] CB_FAIL a build"; exit 1; }
for f in $C/*_part*.roles.stats.json; do  # a part with no windows is a broken input, never a valid corpus
  python3 -c "import json,sys; sys.exit(0 if json.load(open('$f')).get('windows',0)>0 else 1)" || { echo "[$(ts)] CB_FAIL $(basename $f) has 0 windows"; exit 1; }
done
taskset -c 16-31 $PY $B/corpus_order.py $C && echo "[$(ts)] CB_DONE" || echo "[$(ts)] CB_FAIL order"
