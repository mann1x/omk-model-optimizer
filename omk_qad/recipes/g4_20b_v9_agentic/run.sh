#!/bin/bash
# omk_qad recipe: gemma-4-20B-v9-agentic GGUF (bm-893 / bm-897 / bm-898). README.md: what is on the Hub and what is not.
# A. The build in ManniX-ITA/gemma-4-20B-v9-agentic-GGUF (PRIVATE, "internal, not released"): base-mlk8-noa-sft11, 15 K-FAC tiers
#   run.sh factors                 MLP K-FAC factors, g10, token windows of the 26B r16k cache          (omk_qad.kfac)
#   run.sh unpack PACK_DIR         restore the archived (triangle-packed) factors into $FACT       (omk_qad.asset_pack)
#   run.sh ptq TIER | round TIER   llama-quantize twin (attention rule) | omk_qad.kfac_round --stems all on it
#   run.sh score GGUF OUT.json     klk / top-1 vs this model's F16 on the 44 eval rows (256,853)  (omk_qad.gguf_score)
# B. The superseded sft12 build's IQ2_XXS (published 2026-11-17 08:10Z, repo replaced 2026-11-20): K-FAC-seeded QAD
#   run.sh sft12-factors | sft12-cache | sft12-layout | sft12-ptq | sft12-seed | sft12-seed-gate | sft12-train
#   run.sh sft12-export CKPT OUT.gguf | sft12-score GGUF OUT.json
#   run.sh drain|pause|continue|snapshot|status RUN     run control: a run dir, $FACT or a tier's kfac.gguf (omk_qad.runctl)
# Gates (README). Publishing is not in omk_qad.
set -euo pipefail

# ---------------------------------------------------------------- template (paths of this host) --
OMK=/mnt/sdc/omk-model-optimizer/code/omk-main                    # git checkout (as ran: one commit per stage, README)
PY=/srv/ml/envs/envs/omk-modelopt/bin/python
LLAMA_CPP=/mnt/sdc/ml/llama.cpp-b12386                            # c6c0ec6d5, built
LLAMA_TOPK=/mnt/sdc/omk-model-optimizer/llama_topk_b12386/llama_topk
TOKEN_CACHE=/mnt/sdc/omk-model-optimizer/runs/g4_agentic_iq2_r16k/cache   # 26B r16k cache: token windows only (same tokenizer)
N_VOCAB=262144
EXPECT_SCORED=256853
CUDA=(CUDA_HOME=/usr/local/cuda-12.8 PATH=/usr/local/cuda-12.8/bin:$PATH)
# A. base-mlk8-noa-sft11
MODEL=/mnt/sdc/ml/v9a_base/mlk8-noa-sft11/gemma-4-20B-v9-agentic-base-mlk8-noa-sft11   # bf16 export, = HF gemma-4-20B-v9-agentic (private)
GG=/mnt/sdc/ml/v9a_base/mlk8-noa-sft11/gguf
BASE=$GG/gemma-4-20B-v9-agentic-base-mlk8-noa-sft11-F16.gguf      # = the GGUF repo's -F16.gguf (sha 8f9844051e4a)
IMAT=$GG/imatrix_ac.dat                                           # full AtomicChat v9 imatrix (= the repo's imatrix.dat, 52b65c66)
K=/mnt/sdc/omk-model-optimizer/runs/g4_20b_base_kfac
FACT=$K/factors_w512_s2048_g10                                    # HF omk-qad-artifacts-gemma4-agentic 20b_base_mlk8noa_kfac/ (packed)
EVAL=$K/eval_20b_base.pt                                          # same HF dir; built by history/build_eval_from_gguf.py
LAD=$K/ladder
FACT_ENV=(CUDA_VISIBLE_DEVICES=0)
ROUND_ENV=("${CUDA[@]}" CUDA_VISIBLE_DEVICES=0 OMK_GGML_THREADS=8 OMP_NUM_THREADS=8 TORCH_EXTENSIONS_DIR=$OMK/torch_ext)
SCORE_ENV=("${CUDA[@]}" CUDA_VISIBLE_DEVICES=0)                   # as ran: the first GPU under 60 GB used
# llama-quantize flags per tier = the Gemma-4 A4B attention rule: Q4_K_M and above attention Q8_0, below Q6_K.
declare -A QFLAGS=(
  [Q4_K_M]='--tensor-type blk\.\d+\.attn_(q|k|v|output)\.weight=q8_0' [Q4_K_S]='--tensor-type blk\.\d+\.attn_(q|k|v|output)\.weight=q6_k'
  [Q5_K_S]='--tensor-type blk\.\d+\.attn_(q|k|v|output)\.weight=q8_0' [Q5_K_M]='--tensor-type blk\.\d+\.attn_(q|k|v|output)\.weight=q8_0'
  [Q6_K]='--tensor-type blk\.\d+\.attn_(q|k|v|output)\.weight=q8_0' [Q8_0]='--tensor-type blk\.\d+\.attn_(q|k|v|output)\.weight=q8_0'
  [IQ4_XS]='--tensor-type blk\.\d+\.attn_(q|k|v|output)\.weight=q6_k' [IQ4_NL]='--tensor-type blk\.\d+\.attn_(q|k|v|output)\.weight=q6_k'
  [Q3_K_M]='--tensor-type blk\.\d+\.attn_(q|k|v|output)\.weight=q6_k' [IQ3_M]='--tensor-type blk\.\d+\.attn_(q|k|v|output)\.weight=q6_k'
  [IQ3_XS]='--tensor-type blk\.\d+\.attn_(q|k|v|output)\.weight=q6_k' [IQ3_XXS]='--tensor-type blk\.\d+\.attn_(q|k|v|output)\.weight=q6_k'
  [IQ2_M]='--tensor-type blk\.\d+\.attn_(q|k|v|output)\.weight=q6_k' [IQ2_S]='--tensor-type blk\.\d+\.attn_(q|k|v|output)\.weight=q6_k'
  [IQ2_XS]='--tensor-type blk\.\d+\.attn_(q|k|v|output)\.weight=q6_k')
# B. sft12 (removed from bs2; archive: HF omk-qad-artifacts-gemma4-agentic 20b_v9agentic_iq2/ = cache, step1, round, seedgate_E6)
S12_MODEL=/mnt/sdc/ml/v9a_sft11/mlk8-noa-sft12/gemma-4-20B-v9-agentic-sft11-mlk8-noa-sft12
S12_BASE=/srv/ml/scratch/sft12_ac_imatrix/gemma-4-20B-v9-agentic-sft11-mlk8-noa-sft12-F16.gguf
S12_FACT=/mnt/sdc/omk-model-optimizer/runs/g4_20b_kfac/factors_w512_s2048_g10
S=/mnt/sdc/omk-model-optimizer/runs/g4_20b_iq2
S12_LAYOUT=$S/layout_E_attn_Q6_K/layout.pt
S12_PTQ=$S/step1/E6.gguf
S12_SEED=$S/round/E6_latents
S12_OUT=$S/qadE6_kfacseed
REND=/mnt/sdc/omk-model-optimizer/g4_recovery/sft11_build/render  # the 26B cache's corpus mix (HF ManniX-ITA/gemma-4-26B-A4B-agentic-sft render/)
S12_DATA="$REND/agentic.train.roles.jsonl=14.87,$REND/opencode.train.roles.jsonl=22.90,$REND/ifchat_v1.train.roles.jsonl=5.73,\
$REND/hermes.train.roles.jsonl=3.29,$REND/ifchat_v2.train.roles.jsonl=2.84,$REND/kimi31b.train.roles.jsonl=2.64,\
$REND/swe.train.roles.jsonl=1.03,$REND/multilingual.train.roles.jsonl=0.62,$REND/math.train.roles.jsonl=0.29,\
$REND/science.train.roles.jsonl=0.26,$REND/cp.train.roles.jsonl=0.19"
S12_EVAL_DATA="$REND/agentic.eval.roles.jsonl,$REND/opencode.eval.roles.jsonl,$REND/ifchat_v1.eval.roles.jsonl,\
$REND/hermes.eval.roles.jsonl,$REND/ifchat_v2.eval.roles.jsonl,$REND/kimi31b.eval.roles.jsonl,$REND/swe.eval.roles.jsonl,\
$REND/multilingual.eval.roles.jsonl,$REND/math.eval.roles.jsonl,$REND/science.eval.roles.jsonl,$REND/cp.eval.roles.jsonl"
S12_WANDB_PROJECT=omk-qad-20b-v9agentic-iq2-qad
S12_WANDB_NAME=qadE6_kfacseed_r4
S12_TRAIN_ENV=("${CUDA[@]}" CUDA_VISIBLE_DEVICES=1)
S12_GPU0_ENV=("${CUDA[@]}" CUDA_VISIBLE_DEVICES=0)
S12_PTQ_FLAGS=(--token-embedding-type q5_K --tensor-type 'ffn_gate_up_exps\.weight=iq2_xxs' --tensor-type 'ffn_down_exps\.weight=iq4_nl'
               --tensor-type 'ffn_gate\.weight=q4_k' --tensor-type 'ffn_up\.weight=q4_k' --tensor-type 'ffn_down\.weight=iq4_nl'
               --tensor-type 'attn_q\.weight=q6_k' --tensor-type 'attn_k\.weight=q6_k' --tensor-type 'attn_v\.weight=q6_k'
               --tensor-type 'attn_output\.weight=q6_k')
# ------------------------------------------------------------------------------- end of template --

S12_COMMON=(--mode qad --model "$S12_MODEL" --cache "$S/cache" --device cuda:0 --llama-cpp "$LLAMA_CPP" --ggml-encode Q8_0
            --imatrix "$S/cache/imatrix.pt" --imatrix-convention msq --train-scope gemma4 --export-only embedding
            --latent-dtype fp16 --mtp train --topk 64)
S12_TRAIN=(--phase train "${S12_COMMON[@]}" --layout "$S12_LAYOUT" --out "$S12_OUT" --init-latents "$S12_SEED" --seq 4096
           --n-seq 16000 --bs 1 --accum 1 --steps 600 --lr 2e-6 --fp-lr 2e-6 --min-lr 1e-7 --warmup 50 --beta1 0 --beta2 0.999
           --clip 1.0 --loss kl --anchor-as-teacher --mtp-weight 0.3 --refresh 4 --ggml-refresh 4 --eval-every 100
           --save-every 100 --snapshot-every 0 --log-every 10 --wandb-project "$S12_WANDB_PROJECT" --wandb-name "$S12_WANDB_NAME")
CTL=("$PY" -m omk_qad.runctl)
export PYTHONPATH=$OMK
cd "$OMK"

case "${1:-}" in
  factors)  env "${FACT_ENV[@]}" "$PY" -m omk_qad.kfac --model "$MODEL" --cache "$TOKEN_CACHE" --out "$FACT" --device cuda:0 \
              --windows 512 --seq 2048 --seed 1 --layers-per-pass 3 --down-g diag --dense --drop-grow 10 \
              >> "$K/kfac_inputs.driver.log" 2>&1 < /dev/null ;;
  unpack)   "$PY" -m omk_qad.asset_pack unpack "$2" "$FACT" ;;
  ptq)      mkdir -p "$LAD/$2"; set -f
            "$LLAMA_CPP/build/bin/llama-quantize" --imatrix "$IMAT" ${QFLAGS[$2]} "$BASE" "$LAD/$2/ptq.partial.gguf" "$2" 8 \
              > "$LAD/$2/ptq.log" 2>&1 < /dev/null && mv "$LAD/$2/ptq.partial.gguf" "$LAD/$2/ptq.gguf" ;;
  round)    env "${ROUND_ENV[@]}" "$PY" -m omk_qad.kfac_round --factors "$FACT" --base "$BASE" --imatrix "$IMAT" --qtype auto \
              --stems all --ref "$LAD/$2/ptq.gguf" --out "$LAD/$2/kfac.gguf" --device cuda:0 --llama-cpp "$LLAMA_CPP" \
              --report "$LAD/$2/kfac.json" > "$LAD/$2/kfac.log" 2>&1 < /dev/null ;;
  score)    env "${SCORE_ENV[@]}" "$PY" -m omk_qad.gguf_score --gguf "$2" --eval "$EVAL" --bin "$LLAMA_TOPK" --topk 256 \
              --n-vocab "$N_VOCAB" --expect-scored "$EXPECT_SCORED" --device cuda:0 --out "$3" > "${3%.json}.log" 2>&1 < /dev/null ;;
  sft12-factors) env CUDA_VISIBLE_DEVICES=0 "$PY" -m omk_qad.kfac --model "$S12_MODEL" --cache "$TOKEN_CACHE" --out "$S12_FACT" \
              --device cuda:0 --windows 512 --seq 2048 --seed 1 --layers-per-pass 3 --down-g diag --dense --drop-grow 10 \
              >> /mnt/sdc/omk-model-optimizer/runs/g4_20b_kfac/collect_g10.log 2>&1 < /dev/null ;;
  sft12-cache) env "${S12_GPU0_ENV[@]}" "$PY" -m omk_qad.train --phase cache --mode qad --model "$S12_MODEL" --cache "$S/cache" \
              --data "$S12_DATA" --eval-data "$S12_EVAL_DATA" --seq 16384 --n-seq 4217 --topk 64 --shard 250 \
              --train-scope gemma4 --latent-dtype fp16 --export-only embedding --mtp train --device cuda:0 \
              --llama-cpp "$LLAMA_CPP" > "$S/cache.driver.log" 2>&1 < /dev/null ;;
  sft12-layout) mkdir -p "$S/layout_E_attn_Q6_K"; env CUDA_VISIBLE_DEVICES= "$PY" -m omk_qad.layout --model "$S12_MODEL" --out "$S12_LAYOUT" --llama-cpp "$LLAMA_CPP" \
              --rest IQ2_M --fixed routed_experts=iq2_xxs --no-mtp --override-regex 'ffn_down_exps\.weight$=IQ4_NL' \
              --override-regex 'ffn_gate\.weight$=Q4_K' --override-regex 'ffn_up\.weight$=Q4_K' \
              --override-regex 'ffn_down\.weight$=IQ4_NL' --override-regex 'attn_q\.weight$=Q6_K' \
              --override-regex 'attn_k\.weight$=Q6_K' --override-regex 'attn_v\.weight$=Q6_K' \
              --override-regex 'attn_output\.weight$=Q6_K' > "$S/layout_E_attn_Q6_K/build.driver.log" 2>&1 < /dev/null ;;
  sft12-ptq) mkdir -p "$S/step1"; env CUDA_VISIBLE_DEVICES= "$LLAMA_CPP/build/bin/llama-quantize" --imatrix "$S/cache/imatrix.gguf" "${S12_PTQ_FLAGS[@]}" \
              "$S12_BASE" "$S12_PTQ.partial" IQ2_M 8 > "$S/step1/E6.quant.log" 2>&1 < /dev/null && mv "$S12_PTQ.partial" "$S12_PTQ" ;;
  sft12-seed) mkdir -p "$S/round"; env "${S12_GPU0_ENV[@]}" OMK_GGML_THREADS=8 OMP_NUM_THREADS=8 "$PY" -m omk_qad.kfac_round --factors "$S12_FACT" \
              --base "$S12_BASE" --imatrix "$S/cache/imatrix.gguf" --qtype IQ2_XXS --method gptq --ref "$S12_PTQ" \
              --out "$S/round/E6_gptq.gguf" --report "$S/round/E6_gptq.json" --save-latents "$S12_SEED" --device cuda:0 \
              --llama-cpp "$LLAMA_CPP" > "$S/round/E6_gptq.log" 2>&1 < /dev/null ;;
  sft12-seed-gate) mkdir -p "$S/seedgate_E6"; env "${S12_GPU0_ENV[@]}" "$PY" -m omk_qad.train --phase export "${S12_COMMON[@]}" --layout "$S12_LAYOUT" \
              --out "$S/seedgate_E6/run_export" --init-latents "$S12_SEED" --gguf "$S/seedgate_E6/seed_export.gguf" \
              > "$S/seedgate_E6/export.log" 2>&1 < /dev/null ;;
  sft12-train) env "${S12_TRAIN_ENV[@]}" "$PY" -m omk_qad.train "${S12_TRAIN[@]}" > "$S12_OUT.train.log" 2>&1 < /dev/null ;;
  sft12-export) env "${S12_TRAIN_ENV[@]}" "$PY" -m omk_qad.train --phase export "${S12_COMMON[@]}" --layout "$S12_LAYOUT" \
              --load "$2" --out "$S/export_s600" --gguf "$3" > "$S/export_s600.log" 2>&1 < /dev/null ;;
  sft12-score) env "${S12_GPU0_ENV[@]}" "$PY" -m omk_qad.gguf_score --gguf "$2" --eval "$S/cache/eval.pt" --bin "$LLAMA_TOPK" \
              --topk 256 --n-vocab "$N_VOCAB" --expect-scored "$EXPECT_SCORED" --device cuda:0 --out "$3" \
              > "${3%.json}.log" 2>&1 < /dev/null ;;
  drain)    "${CTL[@]}" drain "$2" --wait ;;
  pause)    "${CTL[@]}" pause "$2" ;;
  continue) "${CTL[@]}" run "$2" ;;
  snapshot) "${CTL[@]}" snapshot "$2" --label "${3:-}" ;;
  status)   "${CTL[@]}" status "$2" ;;
  *)        sed -n 2,12p "$0"; exit 2 ;;
esac
