#!/bin/bash
# bm-909 Cyber-Tiel corpus v1 gate (omk/docs/protocols/corpus-gate.md G1-G3), copy of v6 corpus_gate.sh: card (CPU 0-15) + on-policy
# audit of the BF16 Cyber-Tiel-Coder-27B-A3B on its own train windows (GPU1, claim e8169f39770d) + card diff vs the v6 cards.
# Note: onpolicy_gate.py's 'impossible' uses top-64 / 0.95 nucleus (v6 vendor sampler); the Coder sampled top_k 20 / top_p .95 /
# temp 0.6, so a sampled target is always inside top-64: the check is looser than the real sampler, never stricter.
set -uo pipefail
B=/mnt/sdc/ml/cybertiel/onpolicy_corpus; C=$B/corpus_v1; PY=/srv/ml/envs/envs/omk-modelopt/bin/python
M=/mnt/sdc/ml/models/Cyber-Tiel-Coder-27B-A3B; CODE=/mnt/sdc/omk-model-optimizer/code/omk-v6corpus; V=/mnt/sdc/omk-model-optimizer/runs
ts(){ date -u +%FT%TZ; }
export CUDA_VISIBLE_DEVICES=1 PYTHONPATH=$CODE OMP_NUM_THREADS=8 PYTORCH_ALLOC_CONF=expandable_segments:True
echo $$ > $B/corpus_gate.pid
grep -q CB_DONE $B/corpus_build.log || { echo "[$(ts)] GATE_ABORT build not done"; exit 1; }
echo "[$(ts)] GATE_START"
( cd $CODE && taskset -c 0-7 $PY -m omk_qad.corpus_card build --model $M \
    --train part1=$C/train_part1.roles.jsonl part2=$C/train_part2.roles.jsonl part3=$C/train_part3.roles.jsonl \
    --eval part1=$C/eval_part1.roles.jsonl part2=$C/eval_part2.roles.jsonl part3=$C/eval_part3.roles.jsonl \
    --whose own --whose-note "Cyber-Tiel-Coder-27B-A3B bf16 generated every scored turn (vLLM 0.27.1 :8311, model card sampler temp 0.6 / top_k 20 / top_p .95 / min_p 0); part1/part3 = v6 corpus prompt sets (train/eval by prompt file); part2 = 86 PASS automaticum runs (arm ct-coder-bf16-vllm-onpolicy) as stride-4k prefix-chain trajectories, rejected compaction retries dropped" \
    --history-reasoning keep --thinking 1 --steps $(python3 -c "import json;print(json.load(open('$C/train.roles.stats.json'))['windows'])") --bs 1 \
    --out $C/corpus_card.json > $C/card.log 2>&1 && echo "[$(ts)] GATE_CARD ok" || echo "[$(ts)] GATE_CARD_FAIL $(tail -2 $C/card.log | tr '\n' ' ')" ) &
cpid=$!
taskset -c 8-15 $PY $V/v6_onpolicy/entdiag_v6.py --code $CODE --model $M --roles $C/train.roles.jsonl --n 400 --out $C/audit --tag onpolicy > $C/audit.log 2>&1 \
  || { echo "[$(ts)] GATE_AUDIT_FAIL $(tail -2 $C/audit.log | tr '\n' ' ')"; wait $cpid; exit 1; }
$PY /mnt/sdc/omk-model-optimizer/g4_recovery/lean26/sft17/onpolicy_gate.py $C/audit/onpolicy.pt $C/audit/onpolicy_gate.json > $C/audit/gate.txt 2>&1
echo "[$(ts)] GATE_AUDIT $(tail -1 $C/audit/gate.txt)"
wait $cpid
( cd $CODE && $PY -m omk_qad.corpus_card diff $C/corpus_card.json $V/v6_onpolicy/corpus_v1/corpus_card.json $V/corpus_cards/v6_qad_2ep.card.json ) > $C/card_diff.txt 2>&1
echo "[$(ts)] GATE_DIFF rc=$? $(grep -c RED $C/card_diff.txt) red lines"
echo "[$(ts)] GATE_DONE"
