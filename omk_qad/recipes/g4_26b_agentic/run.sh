#!/bin/bash
# omk_qad recipe: gemma-4-26B-A4B-agentic GGUF ladder = 15 K-FAC tiers + IQ2_XXS from a K-FAC-seeded QAD (bm-892 / bm-895 /
# bm-897, published 2026-11-16..18). README.md. Teacher side:
#   run.sh layout-cache            the cache's layout (as ran: omk_qad.multi plan of history/g4_agentic_iq2_r16k.yaml)
#   run.sh cache                   bf16 teacher cache, assistant-only r16k (11 sft11 families, 4217 x 16384, top-64)
#   run.sh factors                 MLP K-FAC factors, |g| row cut 10 ("g10")                                (omk_qad.kfac)
# IQ2_XXS (QAD, layout E + Q6_K attention):
#   run.sh layout-e | layout-e6    layout E (attention Q8_0: the seed gate) | E6 (attention Q6_K: training) (omk_qad.layout)
#   run.sh ptq-e                   llama-quantize PTQ arm E (the rounding reference)                     -> step1/E.gguf
#   run.sh seed-ref | seed         K-FAC gate_up IQ2_XXS gptq on E -> round/E_gptq.gguf | --save-latents -> round/E_latents
#   run.sh seed-gate | seed-base   untrained seeded export at E | at E6 (the baseline the QAD must beat)
#   run.sh train                   QAD from the seed, 600 steps; RESUME = the same command          (omk_qad.train)
#   run.sh export CKPT OUT.gguf    GGUF of a checkpoint at layout E6
# K-FAC ladder (every tier but IQ2_XXS):
#   run.sh ptq TIER | round TIER   llama-quantize twin (attention rule) | omk_qad.kfac_round --stems all on it
#   run.sh score GGUF OUT.json     klk / top-1 on the cache eval rows (256,853 positions)              (omk_qad.gguf_score)
#   run.sh unpack PACK_DIR         restore the archived (triangle-packed) factors into $FACT          (omk_qad.asset_pack)
#   run.sh drain|pause|continue|snapshot|status RUN     run control: $OUT, $FACT or a tier's kfac.gguf (omk_qad.runctl)
# Gates (README). Publishing (HF + ollama) is not in omk_qad.
set -euo pipefail

# ---------------------------------------------------------------- template (paths of this host) --
OMK=/mnt/sdc/omk-model-optimizer/code/omk-main                    # git checkout (as ran: one commit per stage, README)
PY=/srv/ml/envs/envs/omk-modelopt/bin/python
MODEL=/mnt/sdc/bm889-exports/gemma-4-26B-A4B-agentic              # HF ManniX-ITA/gemma-4-26B-A4B-agentic (sft11 final, bf16)
BASE=/mnt/sdc/bm889-exports/gemma-4-26B-A4B-it-bm889-sft11-sfinal-BF16-eos106.gguf   # its BF16 GGUF, eos 106
REND=/mnt/sdc/omk-model-optimizer/g4_recovery/sft11_build/render  # sft11 role renders (HF dataset of the sft11 corpus)
DATA="$REND/agentic.train.roles.jsonl=14.87,$REND/opencode.train.roles.jsonl=22.90,$REND/ifchat_v1.train.roles.jsonl=5.73,\
$REND/hermes.train.roles.jsonl=3.29,$REND/ifchat_v2.train.roles.jsonl=2.84,$REND/kimi31b.train.roles.jsonl=2.64,\
$REND/swe.train.roles.jsonl=1.03,$REND/multilingual.train.roles.jsonl=0.62,$REND/math.train.roles.jsonl=0.29,\
$REND/science.train.roles.jsonl=0.26,$REND/cp.train.roles.jsonl=0.19"
EVAL_DATA="$REND/agentic.eval.roles.jsonl,$REND/opencode.eval.roles.jsonl,$REND/ifchat_v1.eval.roles.jsonl,\
$REND/hermes.eval.roles.jsonl,$REND/ifchat_v2.eval.roles.jsonl,$REND/kimi31b.eval.roles.jsonl,$REND/swe.eval.roles.jsonl,\
$REND/multilingual.eval.roles.jsonl,$REND/math.eval.roles.jsonl,$REND/science.eval.roles.jsonl,$REND/cp.eval.roles.jsonl"
R=/mnt/sdc/omk-model-optimizer/runs/g4_agentic_iq2_r16k
CACHE=$R/cache                                                    # HF gemma-4-26B-A4B-agentic omk-artifacts/26b_agentic_iq2_r16k/cache
CACHE_LAYOUT=$R/iq2/layout.pt
IMAT=$CACHE/imatrix.gguf                                          # the cache imatrix: ladder PTQ + rounding (= imatrix.gguf on the GGUF repo)
IMAT_PT=$CACHE/imatrix.pt                                         # the same, for the trainer / exporter
K=/mnt/sdc/omk-model-optimizer/runs/g4_agentic_kfac
FACT=$K/factors_w512_s2048_g10                                    # 77 GB; HF omk-qad-artifacts-gemma4-agentic 26b_agentic_kfac/ (packed)
LAD=$K/ladder
LAY_GATE=$R/layout_E/layout.pt
LAY_TRAIN=$R/layout_E_attn_Q6_K/layout.pt
PTQ_E=$R/step1/E.gguf
SEED_REF=$K/round/E_gptq.gguf                                     # HF omk-artifacts/26b_agentic_kfac/round/
SEED=$K/round/E_latents
W=$R/seedgate_E
OUT=$R/qadE6_kfacseed                                             # HF gemma-4-26B-A4B-agentic qad/iq2_xxs_qadE6_kfacseed/
LOG=$R/qadE6_kfacseed.train.log
LLAMA_CPP_CACHE=/mnt/sdc/ml/llama.cpp-b9700                       # the cache phase's tree
LLAMA_CPP=/mnt/sdc/ml/llama.cpp-b12386                            # everything else (c6c0ec6d5)
LLAMA_TOPK=/mnt/sdc/omk-model-optimizer/llama_topk_b12386/llama_topk
N_VOCAB=262144
EXPECT_SCORED=256853
WANDB_PROJECT=omk-qad-26b-agentic-iq2-qad
WANDB_NAME=qadE6_kfacseed_r4
CUDA=(CUDA_HOME=/usr/local/cuda-12.8 PATH=/usr/local/cuda-12.8/bin:$PATH)
CACHE_ENV=("${CUDA[@]}" TORCH_CUDA_ARCH_LIST=12.0 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0)
TRAIN_ENV=("${CUDA[@]}" CUDA_VISIBLE_DEVICES=1)                   # factors, seed, seed gate, train, export: GPU1
ROUND_ENV=("${CUDA[@]}" CUDA_VISIBLE_DEVICES=0 OMK_GGML_THREADS=8 OMP_NUM_THREADS=8)   # ladder rounding beside the QAD
SCORE_ENV=("${CUDA[@]}" CUDA_VISIBLE_DEVICES=0)                   # as ran: the first GPU under 60 GB used
# llama-quantize flags per tier = the Gemma-4 A4B attention rule (quantize_gguf.gemma4_attention_type): Q4_K_M and above
# attention Q8_0, below Q6_K (kfac_ladder_twins.sh attn_type). IQ2_XXS is the QAD tier, not built here.
declare -A QFLAGS=(
  [Q4_K_M]='--tensor-type blk\.\d+\.attn_(q|k|v|output)\.weight=q8_0' [Q5_K_S]='--tensor-type blk\.\d+\.attn_(q|k|v|output)\.weight=q8_0'
  [Q5_K_M]='--tensor-type blk\.\d+\.attn_(q|k|v|output)\.weight=q8_0' [Q6_K]='--tensor-type blk\.\d+\.attn_(q|k|v|output)\.weight=q8_0'
  [Q8_0]='--tensor-type blk\.\d+\.attn_(q|k|v|output)\.weight=q8_0'
  [Q4_K_S]='--tensor-type blk\.\d+\.attn_(q|k|v|output)\.weight=q6_k' [IQ4_XS]='--tensor-type blk\.\d+\.attn_(q|k|v|output)\.weight=q6_k'
  [IQ4_NL]='--tensor-type blk\.\d+\.attn_(q|k|v|output)\.weight=q6_k' [Q3_K_M]='--tensor-type blk\.\d+\.attn_(q|k|v|output)\.weight=q6_k'
  [IQ3_M]='--tensor-type blk\.\d+\.attn_(q|k|v|output)\.weight=q6_k' [IQ3_XS]='--tensor-type blk\.\d+\.attn_(q|k|v|output)\.weight=q6_k'
  [IQ3_XXS]='--tensor-type blk\.\d+\.attn_(q|k|v|output)\.weight=q6_k' [IQ2_M]='--tensor-type blk\.\d+\.attn_(q|k|v|output)\.weight=q6_k'
  [IQ2_S]='--tensor-type blk\.\d+\.attn_(q|k|v|output)\.weight=q6_k' [IQ2_XS]='--tensor-type blk\.\d+\.attn_(q|k|v|output)\.weight=q6_k')
# PTQ arm E (step1_layouts.sh ARMS[E]): explicit per-class types on the IQ2_M rest rules, token_embd Q5_K
PTQ_E_FLAGS=(--token-embedding-type q5_K --tensor-type 'ffn_gate_up_exps\.weight=iq2_xxs' --tensor-type 'ffn_down_exps\.weight=iq4_nl'
             --tensor-type 'ffn_gate\.weight=q4_k' --tensor-type 'ffn_up\.weight=q4_k' --tensor-type 'ffn_down\.weight=iq4_nl'
             --tensor-type 'attn_q\.weight=q8_0' --tensor-type 'attn_k\.weight=q8_0' --tensor-type 'attn_v\.weight=q8_0'
             --tensor-type 'attn_output\.weight=q8_0')
LAYOUT_E=(--rest IQ2_M --fixed routed_experts=iq2_xxs --override-regex 'ffn_gate\.weight$=Q4_K' --override-regex 'ffn_up\.weight$=Q4_K'
          --override-regex 'ffn_down\.weight$=IQ4_NL')
# ------------------------------------------------------------------------------- end of template --

COMMON=(--mode qad --model "$MODEL" --cache "$CACHE" --device cuda:0 --llama-cpp "$LLAMA_CPP" --ggml-encode Q8_0
        --imatrix "$IMAT_PT" --imatrix-convention msq --train-scope gemma4 --export-only embedding --latent-dtype fp16
        --mtp train --topk 64)
TRAIN=(--phase train "${COMMON[@]}" --layout "$LAY_TRAIN" --out "$OUT" --init-latents "$SEED" --seq 4096 --n-seq 16000
       --bs 1 --accum 1 --steps 600 --lr 2e-6 --fp-lr 2e-6 --min-lr 1e-7 --warmup 50 --beta1 0 --beta2 0.999 --clip 1.0
       --loss kl --anchor-as-teacher --mtp-weight 0.3 --refresh 4 --ggml-refresh 4 --eval-every 100 --save-every 100
       --snapshot-every 0 --log-every 10 --allow-change ggml_encode --wandb-project "$WANDB_PROJECT" --wandb-name "$WANDB_NAME")
ROUND=(--factors "$FACT" --base "$BASE" --imatrix "$IMAT" --device cuda:0 --llama-cpp "$LLAMA_CPP")
CTL=("$PY" -m omk_qad.runctl)
export PYTHONPATH=$OMK
cd "$OMK"

case "${1:-}" in
  layout-cache) env CUDA_VISIBLE_DEVICES= "$PY" -m omk_qad.layout --model "$MODEL" --out "$CACHE_LAYOUT" --llama-cpp "$LLAMA_CPP_CACHE" \
                  --rest IQ2_M --fixed routed_experts=iq2_xxs,dense_mlp=iq2_xxs ;;
  cache)    mkdir -p "$R/logs"; env "${CACHE_ENV[@]}" "$PY" -m omk_qad.train --phase cache --model "$MODEL" --cache "$CACHE" \
              --layout "$CACHE_LAYOUT" --device cuda:0 --llama-cpp "$LLAMA_CPP_CACHE" --data "$DATA" --eval-data "$EVAL_DATA" \
              --eval-roles --n-seq 4217 --n-eval 4 --seq 16384 --shard 250 --topk 64 --imatrix-seqs 256 \
              >> "$R/logs/cache.out" 2>&1 < /dev/null ;;
  factors)  env "${TRAIN_ENV[@]}" "$PY" -m omk_qad.kfac --model "$MODEL" --cache "$CACHE" --out "$FACT" --device cuda:0 \
              --windows 512 --seq 2048 --seed 1 --layers-per-pass 3 --down-g diag --dense --drop-grow 10 \
              >> "$K/collect_g10.log" 2>&1 < /dev/null ;;
  unpack)   "$PY" -m omk_qad.asset_pack unpack "$2" "$FACT" ;;
  layout-e)  env CUDA_VISIBLE_DEVICES= "$PY" -m omk_qad.layout --model "$MODEL" --out "$LAY_GATE" --llama-cpp "$LLAMA_CPP" \
               "${LAYOUT_E[@]}" --override-regex 'attn_q\.weight$=Q8_0' --override-regex 'attn_k\.weight$=Q8_0' \
               --override-regex 'attn_v\.weight$=Q8_0' --override-regex 'attn_output\.weight$=Q8_0' ;;
  layout-e6) env CUDA_VISIBLE_DEVICES= "$PY" -m omk_qad.layout --model "$MODEL" --out "$LAY_TRAIN" --llama-cpp "$LLAMA_CPP" \
               "${LAYOUT_E[@]}" --override-regex 'attn_q\.weight$=Q6_K' --override-regex 'attn_k\.weight$=Q6_K' \
               --override-regex 'attn_v\.weight$=Q6_K' --override-regex 'attn_output\.weight$=Q6_K' ;;
  ptq-e)    mkdir -p "$R/step1"; env CUDA_VISIBLE_DEVICES= "$LLAMA_CPP/build/bin/llama-quantize" --imatrix "$IMAT" "${PTQ_E_FLAGS[@]}" "$BASE" "$PTQ_E" \
              IQ2_M 28 > "$R/step1/E.quant.log" 2>&1 < /dev/null ;;
  seed-ref) mkdir -p "$K/round"; env "${TRAIN_ENV[@]}" "$PY" -m omk_qad.kfac_round "${ROUND[@]}" --qtype IQ2_XXS --method gptq --ref "$PTQ_E" \
              --out "$SEED_REF" --report "$K/round/E_gptq.json" >> "$K/round/E_gptq.log" 2>&1 < /dev/null ;;
  seed)     env "${TRAIN_ENV[@]}" "$PY" -m omk_qad.kfac_round "${ROUND[@]}" --qtype IQ2_XXS --method gptq --ref "$PTQ_E" \
              --save-latents "$SEED" --report "$K/round/E_gptq_latents.json" >> "$K/round/E_latents.log" 2>&1 < /dev/null ;;
  seed-gate) mkdir -p "$W"; env "${TRAIN_ENV[@]}" "$PY" -m omk_qad.train --phase export "${COMMON[@]}" --layout "$LAY_GATE" --out "$W/run_export" \
               --init-latents "$SEED" --gguf "$W/seed_export.gguf" > "$W/export.log" 2>&1 < /dev/null ;;
  seed-base) env "${TRAIN_ENV[@]}" "$PY" -m omk_qad.train --phase export "${COMMON[@]}" --layout "$LAY_TRAIN" --out "$W/run_export_q6" \
               --init-latents "$SEED" --gguf "$W/seed_export_attnQ6K.gguf" > "$W/export_q6.log" 2>&1 < /dev/null ;;
  train)    env "${TRAIN_ENV[@]}" "$PY" -m omk_qad.train "${TRAIN[@]}" >> "$LOG" 2>&1 < /dev/null ;;
  export)   env "${TRAIN_ENV[@]}" "$PY" -m omk_qad.train --phase export "${COMMON[@]}" --layout "$LAY_TRAIN" \
              --out "$OUT/export_run_s600" --load "$2" --gguf "$3" > "$OUT/export_s600.log" 2>&1 < /dev/null ;;
  ptq)      mkdir -p "$LAD/$2"; set -f
            "$LLAMA_CPP/build/bin/llama-quantize" --imatrix "$IMAT" ${QFLAGS[$2]} "$BASE" "$LAD/$2/ptq.partial.gguf" "$2" 8 \
              > "$LAD/$2/ptq.log" 2>&1 < /dev/null && mv "$LAD/$2/ptq.partial.gguf" "$LAD/$2/ptq.gguf" ;;
  round)    env "${ROUND_ENV[@]}" "$PY" -m omk_qad.kfac_round "${ROUND[@]}" --qtype auto --stems all --ref "$LAD/$2/ptq.gguf" \
              --out "$LAD/$2/kfac.gguf" --report "$LAD/$2/kfac.json" > "$LAD/$2/kfac.log" 2>&1 < /dev/null ;;
  score)    env "${SCORE_ENV[@]}" "$PY" -m omk_qad.gguf_score --gguf "$2" --eval "$CACHE/eval.pt" --bin "$LLAMA_TOPK" \
              --topk 256 --n-vocab "$N_VOCAB" --expect-scored "$EXPECT_SCORED" --device cuda:0 --out "$3" \
              > "${3%.json}.log" 2>&1 < /dev/null ;;
  drain)    "${CTL[@]}" drain "$2" --wait ;;
  pause)    "${CTL[@]}" pause "$2" ;;
  continue) "${CTL[@]}" run "$2" ;;
  snapshot) "${CTL[@]}" snapshot "$2" --label "${3:-}" ;;
  status)   "${CTL[@]}" status "$2" ;;
  *)        sed -n 2,19p "$0"; exit 2 ;;
esac
