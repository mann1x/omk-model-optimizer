#!/bin/bash
# bm-909 Cyber-Tiel-Coder-27B-A3B on-policy QAD corpus v1 (plan_bm909: same pipeline as v6 corpus v1 -- trajectory windows
# seq 16384 stride 4096, rejected compaction retries dropped). CPU only (taskset 0-15). Rerun-safe: census appends, split skips
# extracted runs and existing links; rollouts rebuild their outputs. Code: omk-v6corpus (rollouts --trajectory, token_roles).
set -uo pipefail
B=/mnt/sdc/ml/cybertiel/onpolicy_corpus; C=$B/corpus_v1; PY=/srv/ml/envs/envs/omk-modelopt/bin/python
M=/mnt/sdc/ml/models/Cyber-Tiel-Coder-27B-A3B; ARM=ct-coder-bf16-vllm-onpolicy; ts(){ date -u +%FT%TZ; }
D=/mnt/sdc/omk-model-optimizer/runs/v6_onpolicy/task_difficulty_20261202.txt
export PYTHONPATH=/mnt/sdc/omk-model-optimizer/code/omk-v6corpus TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
export AUTOMATICUM_CONFIG=/mnt/sdc/automaticum/config
mkdir -p $C; echo $$ > $B/corpus_build.pid
echo "[$(ts)] CB_START"
if [ ! -s $B/pass_tokens.tsv ]; then
  ( cd /mnt/sdc/automaticum/repo && ../bin/automaticum run ls -arm-name $ARM -limit 10000 -json ) | python3 -c "
import json,sys; d=json.load(sys.stdin); r=d if isinstance(d,list) else d.get('runs',d)
[print(x['id'],x['task'],sep='\t') for x in r if x.get('verdict')=='PASS']" | while IFS=$'\t' read -r id t; do
    tc=$( cd /mnt/sdc/automaticum/repo && ../bin/automaticum run show $id 2>/dev/null | awk '$1=="tokens.completion"{gsub(",","",$2);print $2}'); echo -e "$id\t$t\t${tc:-0}"; done > $B/pass_tokens.tsv.tmp && mv $B/pass_tokens.tsv.tmp $B/pass_tokens.tsv
fi
echo "[$(ts)] CB_PASS_RUNS $(wc -l < $B/pass_tokens.tsv)"
taskset -c 0-15 $PY $B/ct_traj_census.py $B/pass_tokens.tsv $D $B/traj_census.jsonl > $B/traj_census.log 2>&1 || { echo "[$(ts)] CB_FAIL census"; exit 1; }
echo "[$(ts)] CB_CENSUS $(wc -l < $B/traj_census.jsonl) runs, classes $(python3 -c "import json,collections;print(dict(collections.Counter(json.loads(l).get('cls','err') for l in open('$B/traj_census.jsonl'))))")"
taskset -c 0-15 python3 $B/ct_corpus_split.py || { echo "[$(ts)] CB_FAIL split"; exit 1; }
pids=()
for part in part1 part2 part3; do for sp in train eval; do
  taskset -c 0-15 $PY -m omk_qad.rollouts --model $M --capture $C/${sp}_$part --trajectory --pack --seq 16384 --stride 4096 \
    --template-kwargs '{}' --out $C/${sp}_$part.roles.jsonl > $C/${sp}_$part.build.log 2>&1 &
  pids+=($!)
done; done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
for f in $C/*.build.log; do echo "[$(ts)] CB_PART $(basename $f .build.log) $(tail -1 $f | cut -c1-600)"; done
[ $rc = 0 ] || { echo "[$(ts)] CB_FAIL a build"; exit 1; }
for f in $C/*_part*.roles.stats.json; do  # a part with no windows is a broken input, never a valid corpus
  python3 -c "import json,sys; sys.exit(0 if json.load(open('$f')).get('windows',0)>0 else 1)" || { echo "[$(ts)] CB_FAIL $(basename $f) has 0 windows"; exit 1; }
done
taskset -c 0-15 $PY $B/ct_corpus_order.py $C && echo "[$(ts)] CB_DONE" || echo "[$(ts)] CB_FAIL order"
