#!/bin/bash
# omk_qad recipe: Qwen3.8-27B-Omnimerge-v6 IQ2_XXS, QAD on v6's own traffic (bm-903, published 2026-12-06). See README.md.
#   run.sh cache                       teacher cache: corpus_v1 train windows at 16k, top-64 + eval.pt      (resume = same command)
#   run.sh convert                     BF16 base GGUF of the HF model (llama.cpp convert_hf_to_gguf.py)
#   run.sh imatrix                     combined imatrix = AtomicChat imatrix + the cache's fused imatrix (llama-imatrix --in-file)
#   run.sh grow-probe                  drop-grow probe -> the cut = grow_probe.json pooled q0.99 (1.263 as ran)
#   run.sh factors-mlp | factors-attn  K-FAC factors on the cache (attention matched to the MLP windows)
#   run.sh seed-mlp | seed-attn        K-FAC rounding of the published IQ2_XXS: MLP, then attention on top -> seed latents
#   run.sh score GGUF OUT.json         klk / top-1 on eval.pt (211,855 positions)                         (omk_qad.gguf_score)
#   run.sh train                       QAD, one epoch of the cache from the seed                           (resume = same command)
#   run.sh drain|pause|continue|status RUN    run control (RUN = a stage's out dir / output file, or $RUN/stage1)
#   run.sh export                      final.pt -> the IQ2_XXS GGUF
set -euo pipefail

# ---------------------------------------------------------------- template (paths of this host) --
OMK=/mnt/sdc/omk-model-optimizer/code/omk-main                    # git checkout (as ran: asran/omk-v6corpus, asran/omk-v6attn)
PY=/srv/ml/envs/envs/omk-modelopt/bin/python
HF=/mnt/sdc/ml/models/Qwen3.8-27B-Omnimerge-v6                    # HF ManniX-ITA/Qwen3.8-27B-Omnimerge-v6
CORPUS=/mnt/sdc/omk-model-optimizer/runs/v6_onpolicy/corpus_v1   # corpus card 518af5eb (approved)
Q=/mnt/sdc/omk-model-optimizer/runs/v6_qad_onpolicy
CACHE=$Q/cache
W=$Q/kfac
LAYOUT=/srv/ml/tmp/v6_qad/layout_split/layout_iq2xxs_split.pt     # the shipped IQ2_XXS layout, qwen35 merges kept split
BASE=$W/Qwen3.8-27B-Omnimerge-v6-BF16.gguf                        # sha256 a13c03ca2cb0cbfe...
AC_IMAT=/mnt/sdc/omk-model-optimizer/runs/v6_kfac/ac_b12386_fused.reread.gguf
IMAT=$W/imatrix_combined.gguf
CUT=1.263                                                         # grow_probe.json pooled q0.99 (set from grow-probe)
PUB=/srv/ml/tmp/v6_qad/dl/Qwen3.8-27B-Omnimerge-v6-IQ2_XXS.gguf   # the published IQ2_XXS before the QAD (seed reference)
RUN=$Q/qad_v6_onpolicy_e1
EXPORT=$Q/export_final/Qwen3.8-27B-Omnimerge-v6-IQ2_XXS-qad.gguf
LLAMA_CPP=/mnt/sdc/ml/llama.cpp-b12386
LLAMA_TOPK=/mnt/sdc/omk-model-optimizer/llama_topk_b12386/llama_topk   # recipes/llama_topk with LLAMA_SRC = $LLAMA_CPP
N_SEQ=6537                                                        # corpus_v1 train windows (train.roles.stats.json)
N_VOCAB=248320
EXPECT_SCORED=211855
THREADS=16
WANDB_PROJECT=omk-qad-v6-iq2xxs-onpolicy                          # W&B key: WANDB_API_KEY in the environment
GPU_ENV=(CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_ALLOC_CONF=expandable_segments:True
         CUDA_HOME=/usr/local/cuda-12.8 PATH=/usr/local/cuda-12.8/bin:$PATH OMP_NUM_THREADS=$THREADS
         MKL_NUM_THREADS=$THREADS OMK_GGML_THREADS=$THREADS TOKENIZERS_PARALLELISM=false)
CPU_PREFIX=(taskset -c 16-31)
# ------------------------------------------------------------------------------- end of template --

export PYTHONPATH=$OMK
G=(env "${GPU_ENV[@]}" "${CPU_PREFIX[@]}" "$PY" -m)
CTL=("$PY" -m omk_qad.runctl)
KF=(--model "$HF" --cache "$CACHE" --device cuda:0 --seq 2048 --seed 1)
KR=(--base "$BASE" --imatrix "$IMAT" --qtype auto --device cuda:0 --llama-cpp "$LLAMA_CPP")
COMMON=(--mode qad --model "$HF" --layout "$LAYOUT" --cache "$CACHE" --device cuda:0 --llama-cpp "$LLAMA_CPP"
        --imatrix "$IMAT" --imatrix-convention msq --latent-dtype fp16 --mtp train --topk 64 --export-only embedding)

case "${1:-}" in
  cache)        "${G[@]}" omk_qad.train --phase cache --mode qad --model "$HF" --cache "$CACHE" --layout "$LAYOUT" \
                  --data "$CORPUS/train.roles.jsonl" \
                  --eval-data "$CORPUS/eval_part1.spread.roles.jsonl,$CORPUS/eval_part2.spread.roles.jsonl,$CORPUS/eval_part3.spread.roles.jsonl" \
                  --eval-roles --n-eval 16 --seq 16384 --n-seq "$N_SEQ" --topk 64 --shard 64 --imatrix-seqs 256 --mtp train \
                  --device cuda:0 --llama-cpp "$LLAMA_CPP" >> "$Q/cache.log" 2>&1 < /dev/null ;;
  convert)      PYTHONPATH=$LLAMA_CPP/gguf-py "${CPU_PREFIX[@]}" "$PY" "$LLAMA_CPP/convert_hf_to_gguf.py" "$HF" \
                  --outtype bf16 --outfile "$BASE" > "$W/convert.log" 2>&1 < /dev/null ;;
  imatrix)      "${CPU_PREFIX[@]}" "$LLAMA_CPP/build/bin/llama-imatrix" -m "$BASE" --in-file "$AC_IMAT,$W/cache_imatrix_fused.gguf" \
                  -o "$IMAT" -t "$THREADS" > "$W/imatrix_combine.log" 2>&1 < /dev/null ;;
  grow-probe)   "${G[@]}" omk_qad.kfac "${KF[@]}" --out "$W/grow_probe" --dense --probe-grow 64 \
                  > "$W/grow_probe.log" 2>&1 < /dev/null ;;
  factors-mlp)  "${G[@]}" omk_qad.kfac "${KF[@]}" --out "$W/factors_w512_s2048" --windows 512 --layers-per-pass 3 \
                  --down-g diag --dense --drop-grow "$CUT" >> "$W/factors.log" 2>&1 < /dev/null ;;
  factors-attn) "${G[@]}" omk_qad.kfac "${KF[@]}" --out "$W/factors_attn_w512_s2048" --windows 512 --layers-per-pass 7 \
                  --down-g diag --drop-grow "$CUT" --groups attn --match-factors "$W/factors_w512_s2048" \
                  >> "$W/factors_attn.log" 2>&1 < /dev/null ;;
  seed-mlp)     "${G[@]}" omk_qad.kfac_round "${KR[@]}" --factors "$W/factors_w512_s2048" --stems dense --ref "$PUB" \
                  --out "$W/seed/mlp.gguf" --report "$W/seed/mlp.json" --save-latents "$W/seed/latents" \
                  >> "$W/seed/mlp.log" 2>&1 < /dev/null ;;
  seed-attn)    "${G[@]}" omk_qad.kfac_round "${KR[@]}" --factors "$W/factors_attn_w512_s2048" --stems attn \
                  --ref "$W/seed/mlp.gguf" --out "$W/seed/attnk.gguf" --report "$W/seed/attnk.json" \
                  --save-latents "$W/seed/latents" >> "$W/seed/attnk.log" 2>&1 < /dev/null ;;
  score)        "${G[@]}" omk_qad.gguf_score --gguf "$2" --eval "$CACHE/eval.pt" --bin "$LLAMA_TOPK" --topk 256 \
                  --n-vocab "$N_VOCAB" --expect-scored "$EXPECT_SCORED" --device cuda:0 --out "$3" \
                  > "${3%.json}.log" 2>&1 < /dev/null ;;
  train)        "${G[@]}" omk_qad.train --phase train "${COMMON[@]}" --out "$RUN" --data-order cache \
                  --init-latents "$W/seed/latents" --seq 16384 --n-seq "$N_SEQ" --bs 1 --accum 1 --cache-epochs 1 \
                  --steps "$N_SEQ" --stop-at 0 --lr 2e-6 --fp-lr 2e-6 --min-lr 1e-7 --warmup 50 --beta1 0 --beta2 0.999 \
                  --clip 1.0 --loss kl --anchor-as-teacher --mtp-weight 0.3 --refresh 4 --ggml-refresh 4 --eval-every 200 \
                  --save-every 100 --snapshot-every 100 --snapshot-keep 2 --log-every 1 --wandb-project "$WANDB_PROJECT" \
                  --wandb-name qad_v6_onpolicy_e1 >> "$RUN.train.log" 2>&1 < /dev/null ;;
  drain)        "${CTL[@]}" drain "$2" --wait ;;
  pause)        "${CTL[@]}" pause "$2" ;;
  continue)     "${CTL[@]}" run "$2" ;;
  status)       "${CTL[@]}" status "$2" ;;
  export)       "${G[@]}" omk_qad.train --phase export "${COMMON[@]}" --out "$Q/export_final/run" \
                  --load "$RUN/stage1/final.pt" --gguf "$EXPORT" > "$Q/export_final/export.log" 2>&1 < /dev/null ;;
  *)            sed -n 2,13p "$0"; exit 2 ;;
esac
