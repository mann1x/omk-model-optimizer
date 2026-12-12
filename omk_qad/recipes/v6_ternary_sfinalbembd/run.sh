#!/bin/bash
# omk_qad recipe: the released v6 ternary "sfinalbembd" (bm-905, published 2026-12-11): QAD of v6's attention + linear
# attention on Bonsai 2's frozen ternary MLP, then Bonsai 2's own ternary token embedding swapped in. See README.md.
#   run.sh train                  6537 updates on one GPU                                       (resume = the same command)
#   run.sh drain|pause|continue|status     run control of the training (python -m omk_qad.runctl)
#   run.sh export FMT LAYOUT OUT  final.pt -> FMT GGUF (PQ2_0 with LAYOUT=$LAY, PTQ1_0 with LAYOUT=$LAY_PTQ1)
#   run.sh embd-swap IN OUT       token_embd + its prism inverse names from Bonsai 2 (history/embd_swap.py, see README)
#   run.sh score GGUF OUT.json    klk / top-1 on the on-policy eval (211,855 positions)          (omk_qad.gguf_score)
set -euo pipefail

# ---------------------------------------------------------------- template (paths of this host) --
OMK=/mnt/sdc/omk-model-optimizer/code/omk-main                    # git checkout (as ran: train 2b9bcc4d5, export 9f278e331+)
PY=/srv/ml/envs/envs/omk-modelopt/bin/python
HF=/mnt/sdc/ml/models/Qwen3.8-27B-Omnimerge-v6
DELTA_BASE=/mnt/sdc/ml/models/Qwen3.8-27B                         # v6 - Qwen3.8 delta added to Bonsai's attention (alpha 1.0)
BONSAI=/mnt/sdc/opencoti-models/bonsai2/Ternary-Bonsai-2-27B-PQ2_0.gguf
T=/mnt/sdc/omk-model-optimizer/runs/v6_ternary
LAY=$T/layout_pq2_bonsai_v2.pt                                    # Bonsai 2's PQ2_0 layout
LAY_PTQ1=$T/layout_ptq1_bonsai_v2.pt                              # the same retyped to PTQ1_0 (omk_qad.layout.retype_ternary)
IMAT=$T/bonsai_imatrix/imatrix_combined.gguf
CACHE=/mnt/sdc/omk-model-optimizer/runs/v6_qad_onpolicy/cache     # = the v6 IQ2_XXS QAD cache (6537 x 16k, top-64)
RUN=$T/bonsai_freeze_long_a1.0_fp
LLAMA_CPP=/mnt/sdc/ml/llama.cpp-b12386
LLAMA_TOPK=/mnt/sdc/omk-model-optimizer/opencoti_c14r10_cuda/llama_topk   # recipes/llama_topk (opencoti c14r10: ternary types)
N_VOCAB=248320
EXPECT_SCORED=211855
WANDB_PROJECT=omk-qad-v6-ternary-onpolicy                         # W&B key: WANDB_API_KEY in the environment
GPU_ENV=(CUDA_VISIBLE_DEVICES=0 PYTORCH_ALLOC_CONF=expandable_segments:True CUDA_HOME=/usr/local/cuda-12.8
         PATH=/usr/local/cuda-12.8/bin:$PATH)
CPU_PREFIX=(taskset -c 16-31)
# ------------------------------------------------------------------------------- end of template --

export PYTHONPATH=$OMK
G=(env "${GPU_ENV[@]}" "${CPU_PREFIX[@]}" "$PY" -m)
CTL=("$PY" -m omk_qad.runctl)
COMMON=(--mode qad --model "$HF" --cache "$CACHE" --device cuda:0 --llama-cpp "$LLAMA_CPP" --imatrix "$IMAT"
        --imatrix-convention msq --ternary-method top:86 --seq 16384 --topk 64 --mtp train --latent-dtype fp16
        --init-from-gguf "$BONSAI" --init-fp-from-gguf)

case "${1:-}" in
  train)     "${G[@]}" omk_qad.train --phase train "${COMMON[@]}" --layout "$LAY" --data-order cache --n-seq 6537 --bs 1 \
               --accum 1 --cache-epochs 1 --steps 6537 --lr 1e-5 --fp-lr 1e-5 --min-lr 1e-7 --warmup 100 --beta1 0 \
               --beta2 0.999 --clip 1.0 --loss kl --anchor-as-teacher --mtp-weight 0.3 --export-only embedding --refresh 4 \
               --ggml-refresh 4 --eval-every 200 --save-every 200 --snapshot-every 100 --snapshot-keep 2 --log-every 1 \
               --wandb-project "$WANDB_PROJECT" --wandb-name v6tern_bonsai_freeze_long_a1.0_fp \
               --init-delta-base "$DELTA_BASE" --init-delta-alpha 1.0 --train-classes attention,linear_attn \
               --train-norms no --out "$RUN" >> "$RUN.train.log" 2>&1 < /dev/null ;;
  drain)     "${CTL[@]}" drain "$RUN/stage1" --wait ;;
  pause)     "${CTL[@]}" pause "$RUN/stage1" ;;
  continue)  "${CTL[@]}" run "$RUN/stage1" ;;
  status)    "${CTL[@]}" status "$RUN/stage1" ;;
  export)    "${G[@]}" omk_qad.train --phase export "${COMMON[@]}" --layout "$3" --export-only embedding \
               --out "$T/export_freeze_stepfinal/run_$2" --load "$RUN/stage1/final.pt" --file-type "$2" --gguf "$4" \
               > "$T/export_freeze_stepfinal/export_$2.log" 2>&1 < /dev/null ;;
  embd-swap) "$PY" "$OMK/omk_qad/recipes/v6_ternary_sfinalbembd/history/embd_swap.py" "$2" "$BONSAI" "$3" ;;
  score)     "${G[@]}" omk_qad.gguf_score --gguf "$2" --eval "$CACHE/eval.pt" --bin "$LLAMA_TOPK" --topk 256 \
               --n-vocab "$N_VOCAB" --expect-scored "$EXPECT_SCORED" --device cuda:0 --out "$3" \
               > "${3%.json}.log" 2>&1 < /dev/null ;;
  *)         sed -n 2,9p "$0"; exit 2 ;;
esac
