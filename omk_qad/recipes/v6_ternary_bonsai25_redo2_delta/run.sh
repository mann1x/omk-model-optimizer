#!/bin/bash
# omk_qad recipe: Qwen3.8-27B-Omnimerge-v6 ternary QAD from Ternary-Bonsai-2.5 (bm-905 redo2-delta: Bonsai 2.5 + 1.0 x (v6 - Qwen3.8) in every tensor = the v6-like long run's init, on the exact-seed trainer). See README.md.
#
#   run.sh train                       launch; RESUME = the same command again (omk_qad continues from last.pt)
#   run.sh drain                       checkpoint at the next step and exit (= stop); returns when the process is gone
#   run.sh pause | run.sh continue     checkpoint and park with the model loaded / go on
#   run.sh snapshot [label]            pin this step's checkpoint (+ an export request) and keep training
#   run.sh status
#   run.sh export CKPT OUT.gguf TYPE   GGUF of a checkpoint, TYPE = PTQ1_0 | PQ2_0
#   run.sh export-seed OUT.gguf TYPE   GGUF of the untrained step-0 seed (Bonsai 2.5 + v6 delta): the frozen-exact reference
#   run.sh export-dense CKPT DIR DTYPE  the student as a plain HF checkpoint (served weights; DTYPE source|fp16|fp32)
#                                      = the base of the loop adapter (recipes/v6_ternary_loop_adapter, bm-920)
#   run.sh score OUT.gguf              klk / top1 of a GGUF on the cache's held-out eval set (omk_qad.gguf_score)
#
# Everything host-specific is in the template below; the rest is the omk_qad command line of the recipe.
set -euo pipefail

# ---------------------------------------------------------------- template (paths of this host) --
OMK=/mnt/sdc/omk-model-optimizer/code/omk-main                    # git checkout of omk-model-optimizer
PY=/srv/ml/envs/envs/omk-modelopt/bin/python
MODEL=/mnt/sdc/ml/models/Qwen3.8-27B-Omnimerge-v6                 # HF ManniX-ITA/Qwen3.8-27B-Omnimerge-v6
LLAMA_CPP=/mnt/sdc/ml/llama.cpp-b12386                            # llama.cpp c6c0ec6d5, built (libggml codec)
LLAMA_TOPK=/mnt/sdc/omk-model-optimizer/opencoti_c14r10_cuda/llama_topk  # omk_qad/llama_topk on opencoti c14r10 (PQ2_0/PTQ1_0)
CACHE=/mnt/sdc/omk-model-optimizer/runs/v6_qad_onpolicy/cache     # QAD teacher cache (v6 BF16), 6537 rows
LAYOUT=/mnt/sdc/omk-model-optimizer/runs/v6_ternary/layout_pq2_bonsai25_embd_gatef32.pt
IMATRIX=/mnt/sdc/omk-model-optimizer/runs/v6_ternary/bonsai_imatrix/imatrix_combined.gguf
INIT_GGUF=/mnt/sdc/opencoti-models/bonsai2.5/Ternary-Bonsai-2.5-27B-PQ2_0.gguf
INIT_MTP_GGUF=/mnt/sdc/opencoti-models/bonsai2.5/Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf
DELTA_BASE=/mnt/sdc/ml/models/Qwen3.8-27B                         # stock Qwen3.8-27B: the v6 delta = MODEL - DELTA_BASE
OUT=/mnt/sdc/omk-model-optimizer/runs/v6_ternary/bonsai25_redo2_delta  # run dir (stage1/ inside)
LOG=/mnt/sdc/omk-model-optimizer/runs/v6_ternary/bonsai25_redo2_delta.train.log
WANDB_PROJECT=omk-qad-v6-ternary-onpolicy                         # W&B key: WANDB_API_KEY in the environment
WANDB_NAME=v6tern_bonsai25_redo2_delta_exactseed
TRAIN_ENV=(CUDA_VISIBLE_DEVICES=0,1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_HOME=/usr/local/cuda-12.8
           PATH=/usr/local/cuda-12.8/bin:$PATH OMP_NUM_THREADS=16 PYTORCH_ALLOC_CONF=expandable_segments:True)
EXPORT_ENV=(CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=20 OMK_GGML_THREADS=20)  # CPU export beside the training
EXPORT_DEVICE=cpu                                                 # cpu, or cuda:0 (encoder on a GPU, student in RAM)
EXPORT_PREFIX=(nice -n 10 taskset -c 8-31)                        # keep the export off the trainer's cores
SCORE_ENV=(CUDA_VISIBLE_DEVICES=0)                                # score: a GPU the training does not hold
# ------------------------------------------------------------------------------- end of template --

RECIPE=(--mode qad --model "$MODEL" --layout "$LAYOUT" --cache "$CACHE" --llama-cpp "$LLAMA_CPP" --imatrix "$IMATRIX"
        --imatrix-convention msq --ternary-method top:86 --seq 16384 --topk 64 --mtp train --latent-dtype fp16
        --export-only "" --init-from-gguf "$INIT_GGUF" --init-fp-from-gguf
        --init-delta-base "$DELTA_BASE" --init-delta-alpha 1.0)
TRAIN=(--phase train "${RECIPE[@]}" --device cuda:0 --dp 2 --bs 1 --data-order cache --n-seq 6537 --cache-epochs 1
       --steps 3268 --lr 1e-5 --fp-lr 1e-5 --min-lr 1e-7 --warmup 50 --beta1 0 --beta2 0.999 --clip 1.0 --loss kl
       --anchor-as-teacher --mtp-weight 0.3 --refresh 4 --ggml-refresh 4 --init-mtp-from-gguf "$INIT_MTP_GGUF"
       --train-classes attention,linear_attn --train-norms no --eval-every 100 --save-every 100 --save-minutes 600
       --snapshot-every 100 --snapshot-keep 2 --background-save --log-every 1 --allow-change accum dp
       --wandb-project "$WANDB_PROJECT" --wandb-name "$WANDB_NAME" --out "$OUT")
CTL=("$PY" -m omk_qad.runctl)
export PYTHONPATH=$OMK
cd "$OMK"

case "${1:-}" in
  train)    env "${TRAIN_ENV[@]}" "$PY" -m omk_qad.train "${TRAIN[@]}" >> "$LOG" 2>&1 < /dev/null ;;
  drain)    "${CTL[@]}" drain "$OUT" --wait ;;
  pause)    "${CTL[@]}" pause "$OUT" ;;
  continue) "${CTL[@]}" run "$OUT" ;;
  snapshot) "${CTL[@]}" snapshot "$OUT" --label "${2:-}" ;;
  status)   "${CTL[@]}" status "$OUT" ;;
  export)   env "${EXPORT_ENV[@]}" "${EXPORT_PREFIX[@]}" "$PY" -m omk_qad.train --phase export "${RECIPE[@]}" --device cpu \
              --export-device "$EXPORT_DEVICE" --load "$2" --gguf "$3" --ternary-type "$4" --file-type "$4" \
              --out "$3.export" ;;
  export-seed) env "${EXPORT_ENV[@]}" "${EXPORT_PREFIX[@]}" "$PY" -m omk_qad.train --phase export "${RECIPE[@]}" --device cpu \
              --export-device "$EXPORT_DEVICE" --gguf "$2" --ternary-type "$3" --file-type "$3" --out "$2.export" ;;
  export-dense) env "${EXPORT_ENV[@]}" "${EXPORT_PREFIX[@]}" "$PY" -m omk_qad.train --phase export "${RECIPE[@]}" \
              --device cpu --export-device "$EXPORT_DEVICE" --load "$2" --out-hf "$3" --out-hf-dtype "$4" \
              --out "$3.export" ;;
  score)    env "${SCORE_ENV[@]}" "$PY" -m omk_qad.gguf_score --gguf "$2" --eval "$CACHE/eval.pt" --bin "$LLAMA_TOPK" \
              --n-vocab 248320 --expect-scored 211855 --device cuda:0 --out "$2.score.json" ;;
  *)        sed -n 4,14p "$0"; exit 2 ;;
esac
