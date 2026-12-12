#!/bin/bash
# omk_qad recipe: OmnimergeLoop adapter retrained on the v6 ternary (bm-920). See README.md.
#   = the bm-918 recipe (the released b210 adapter, v6 BF16 base) with: base = the dense BF16 copy of the ternary redo
#     final, KL teacher = v6 BF16 from the QAD cache (--teacher-cache, owner 2026-12-12) instead of the base itself.
#
#   run.sh train-a                     phase A: 150 steps, zero-init, LoRA frozen       (resume = the same command)
#   run.sh train-b                     phase B: 210 steps from A's final, LoRA on       (only after gate A, README)
#   run.sh drain|pause|continue|status A|B      run control of phase A or B (python -m omk_qad.runctl)
#
set -euo pipefail

# ---------------------------------------------------------------- template (paths of this host) --
OMK=/mnt/sdc/omk-model-optimizer/code/omk-main                    # git checkout of omk-model-optimizer
PY=/srv/ml/envs/envs/omk-modelopt/bin/python
BASE=/mnt/sdc/ml/models/Qwen3.8-27B-Omnimerge-v6-ternary-b25redo-dense   # dense BF16 HF dir of the ternary redo final
TEACHER_CACHE=/mnt/sdc/omk-model-optimizer/runs/v6_qad_onpolicy/cache    # v6 BF16 top-64 on corpus_v1 train (6537 rows)
EVAL=/mnt/sdc/omk-model-optimizer/runs/v6_onpolicy/corpus_v1/eval.roles.jsonl
RUNS=/mnt/sdc/ml/bm920_loop/runs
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
  *)        sed -n 6,9p "$0"; exit 2 ;;
esac
