#!/bin/bash
# omk_qad recipe: OmnimergeLoop adapter retrained on the v6 ternary (bm-920). See README.md.
#   = the bm-918 recipe (the released b210 adapter, v6 BF16 base) with: base = the dense BF16 copy of the ternary redo
#     final, KL teacher = v6 BF16 from the QAD cache (--teacher-cache, owner 2026-12-12) instead of the base itself.
#
#   run.sh train-a                     phase A: 150 steps, zero-init, LoRA frozen       (resume = the same command)
#   run.sh train-b                     phase B: 210 steps from A's final, LoRA on       (only after gate A, README)
#   run.sh drain|pause|continue|status A|B      run control of phase A or B (python -m omk_qad.runctl)
#   run.sh probe-base NAME             held-out NLL of BASE at T=1 by position / role bucket  (omk_qad.loop.probe)
#   run.sh probe ADAPTER NAME          the same with a loop adapter at T=1/2/3                (resume = same command)
#   run.sh gate-a                      phase-A gate on phase A's last validation              (omk_qad.loop.gate a)
#   run.sh gate-final NAME             NLL(T3) < NLL(T2) < NLL(T1) per bucket of probe NAME   (omk_qad.loop.gate final)
#   run.sh score-base NAME             klk / top-1 of BASE vs v6 BF16 on the cache's eval.pt  (omk_qad.loop.score)
#   run.sh score ADAPTER NAME          the same with a loop adapter at T=1/2/3                (resume = same command)
#   run.sh gate-kl NAME                klk at T=3 below T=1 of score NAME                     (omk_qad.loop.gate kl)
#
set -euo pipefail

# ---------------------------------------------------------------- template (paths of this host) --
OMK=/mnt/sdc/omk-model-optimizer/code/omk-main                    # git checkout of omk-model-optimizer
PY=/srv/ml/envs/envs/omk-modelopt/bin/python
BASE=/mnt/sdc/ml/models/Qwen3.8-27B-Omnimerge-v6-ternary-b25redo-dense   # dense BF16 HF dir of the ternary redo final
TEACHER_CACHE=/mnt/sdc/omk-model-optimizer/runs/v6_qad_onpolicy/cache    # v6 BF16 top-64 on corpus_v1 train (6537 rows)
EVAL=/mnt/sdc/omk-model-optimizer/runs/v6_onpolicy/corpus_v1/eval.roles.jsonl
RUNS=/mnt/sdc/ml/bm920_loop/runs
PROBES=/mnt/sdc/ml/bm920_loop/probes                              # probe NAME -> $PROBES/NAME.jsonl + .summary.json
GATE_BUCKETS=all,p0_4k,p4_8k,p8k                                  # + the tool-span role bucket once named (README)
SCORES=/mnt/sdc/ml/bm920_loop/scores                              # score NAME -> $SCORES/NAME.jsonl + .summary.json
WANDB_PROJECT=omk-loop-v6                                         # W&B key: WANDB_API_KEY in the environment
TRAIN_ENV=(CUDA_VISIBLE_DEVICES=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True)
CPU_PREFIX=(taskset -c 0-15)
# ------------------------------------------------------------------------------- end of template --

COMMON=(--model "$BASE" --teacher-cache "$TEACHER_CACHE" --eval "$EVAL" --seq-len 16384 --delta-rms-match
        --lr 2.5e-4 --gate-lr 2.5e-3 --lora-lr 3e-5 --max-train-passes 4 --t2-prob 0.45 --grad-accum 2 --lam-kl 0.1
        --kl-window 256 --kl-topk 128 --ret-frac 0.25 --val-every 50 --val-n 48 --ckpt-every 50 --keep 4 --seed 0
        --wandb-project "$WANDB_PROJECT")
CTL=("$PY" -m omk_qad.runctl)
export PYTHONPATH=$OMK
cd "$OMK"

case "${1:-}" in
  train-a)  env "${TRAIN_ENV[@]}" "${CPU_PREFIX[@]}" "$PY" -u -m omk_qad.loop.train "${COMMON[@]}" --steps 150 \
              --freeze-lora-steps 150 --out "$RUNS/v6tern_loop_a" --wandb-name v6tern_loop_a \
              >> "$RUNS/v6tern_loop_a.log" 2>&1 < /dev/null ;;
  train-b)  env "${TRAIN_ENV[@]}" "${CPU_PREFIX[@]}" "$PY" -u -m omk_qad.loop.train "${COMMON[@]}" --steps 210 \
              --init-from "$RUNS/v6tern_loop_a/final.safetensors" --anchor-dropout 0.25 --lam-margin 0.35 \
              --state-margin 0.02 --out "$RUNS/v6tern_loop_b" --wandb-name v6tern_loop_b \
              >> "$RUNS/v6tern_loop_b.log" 2>&1 < /dev/null ;;
  drain)    "${CTL[@]}" drain "$RUNS/v6tern_loop_${2,,}" --wait ;;
  pause)    "${CTL[@]}" pause "$RUNS/v6tern_loop_${2,,}" ;;
  continue) "${CTL[@]}" run "$RUNS/v6tern_loop_${2,,}" ;;
  status)   "${CTL[@]}" status "$RUNS/v6tern_loop_${2,,}" ;;
  probe-base) env "${TRAIN_ENV[@]}" "${CPU_PREFIX[@]}" "$PY" -u -m omk_qad.loop.probe --model "$BASE" --data "$EVAL" \
              --every 1 --seq-len 16384 --device cuda:0 --out "$PROBES/$2.jsonl" --summary "$PROBES/$2.summary.json" \
              >> "$PROBES/$2.log" 2>&1 < /dev/null ;;
  probe)    env "${TRAIN_ENV[@]}" "${CPU_PREFIX[@]}" "$PY" -u -m omk_qad.loop.probe --model "$BASE" --data "$EVAL" \
              --adapter "$2" --passes 2,3 --every 1 --seq-len 16384 --device cuda:0 --out "$PROBES/$3.jsonl" \
              --summary "$PROBES/$3.summary.json" >> "$PROBES/$3.log" 2>&1 < /dev/null ;;
  gate-a)   "$PY" -m omk_qad.loop.gate a "$RUNS/v6tern_loop_a/val.jsonl" --min-tanh 0.08 ;;
  gate-final) "$PY" -m omk_qad.loop.gate final "$PROBES/$2.summary.json" --buckets "$GATE_BUCKETS" ;;
  score-base) env "${TRAIN_ENV[@]}" "${CPU_PREFIX[@]}" "$PY" -u -m omk_qad.loop.score --model "$BASE" \
              --eval "$TEACHER_CACHE/eval.pt" --device cuda:0 --out "$SCORES/$2.jsonl" \
              --summary "$SCORES/$2.summary.json" >> "$SCORES/$2.log" 2>&1 < /dev/null ;;
  score)    env "${TRAIN_ENV[@]}" "${CPU_PREFIX[@]}" "$PY" -u -m omk_qad.loop.score --model "$BASE" \
              --eval "$TEACHER_CACHE/eval.pt" --adapter "$2" --passes 2,3 --device cuda:0 --out "$SCORES/$3.jsonl" \
              --summary "$SCORES/$3.summary.json" >> "$SCORES/$3.log" 2>&1 < /dev/null ;;
  gate-kl)  "$PY" -m omk_qad.loop.gate kl "$SCORES/$2.summary.json" --t 3 ;;
  *)        sed -n 6,16p "$0"; exit 2 ;;
esac
