#!/bin/bash
# v6 on-policy corpus v1 gate (omk/docs/protocols/corpus-gate.md G1-G3), after corpus_build.sh CB_DONE. GPU0 (claim afc2cac06066).
set -uo pipefail
B=/mnt/sdc/omk-model-optimizer/runs/v6_onpolicy; C=$B/corpus_v1; PY=/srv/ml/envs/envs/omk-modelopt/bin/python
M=/mnt/sdc/ml/models/Qwen3.8-27B-Omnimerge-v6; CODE=/mnt/sdc/omk-model-optimizer/code/omk-v6corpus; ts(){ date -u +%FT%TZ; }
export CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$CODE OMP_NUM_THREADS=16 PYTORCH_ALLOC_CONF=expandable_segments:True
for i in $(seq 1 360); do grep -qE "CB_DONE|CB_FAIL" $B/corpus_build.log && break; sleep 10; done
grep -q CB_DONE $B/corpus_build.log || { echo "[$(ts)] GATE_ABORT build: $(grep -E 'CB_FAIL' $B/corpus_build.log | tail -1)"; exit 1; }
echo "[$(ts)] GATE_START"
# G1 card (CPU) in the background while the GPU audit runs
( cd $CODE && taskset -c 16-23 $PY -m omk_qad.corpus_card build --model $M \
    --train part1=$C/train_part1.roles.jsonl part2=$C/train_part2.roles.jsonl part3=$C/train_part3.roles.jsonl \
    --eval part1=$C/eval_part1.roles.jsonl part2=$C/eval_part2.roles.jsonl part3=$C/eval_part3.roles.jsonl \
    --whose own --whose-note "v6 bf16 generated every scored turn (vLLM :8301, sampler temp 1 / top_k 20 / top_p .95 / min_p .05); part2 = 155 PASS automaticum runs as stride-4k prefix-chain trajectories, rejected compaction retries dropped" \
    --history-reasoning keep --thinking 1 --steps $(python3 -c "import json;print(json.load(open('$C/train.roles.stats.json'))['windows'])") --bs 1 \
    --out $C/corpus_card.json > $C/card.log 2>&1 && echo "[$(ts)] GATE_CARD ok" || echo "[$(ts)] GATE_CARD_FAIL $(tail -2 $C/card.log | tr '\n' ' ')" ) &
cpid=$!
# G3 on-policy audit (GPU0)
taskset -c 24-31 $PY $B/entdiag_v6.py --code $CODE --model $M --roles $C/train.roles.jsonl --n 400 --out $C/audit --tag onpolicy > $C/audit.log 2>&1 \
  || { echo "[$(ts)] GATE_AUDIT_FAIL $(tail -2 $C/audit.log | tr '\n' ' ')"; wait $cpid; exit 1; }
$PY /mnt/sdc/omk-model-optimizer/g4_recovery/lean26/sft17/onpolicy_gate.py $C/audit/onpolicy.pt $C/audit/onpolicy_gate.json > $C/audit/gate.txt 2>&1
echo "[$(ts)] GATE_AUDIT $(tail -1 $C/audit/gate.txt)"
wait $cpid
( cd $CODE && $PY -m omk_qad.corpus_card diff $C/corpus_card.json $B/../corpus_cards/v6_qad_2ep.card.json $B/../corpus_cards/g4_26b_qad.card.json ) > $C/card_diff.txt 2>&1
echo "[$(ts)] GATE_DIFF rc=$? $(grep -c RED $C/card_diff.txt) red lines"
echo "[$(ts)] GATE_DONE"
