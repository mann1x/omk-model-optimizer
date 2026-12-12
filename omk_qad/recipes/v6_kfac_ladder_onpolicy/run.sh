#!/bin/bash
# omk_qad recipe: the v6 K-FAC ladder on v6's own traffic (bm-914, published 2026-12-06/07). One tier = four commands:
#   run.sh ptq TIER            llama-quantize twin (combined imatrix + the tier's published type flags)      -> $LAD/TIER/ptq.gguf
#   run.sh round-mlp TIER      K-FAC rounding of the MLP on the twin            (omk_qad.kfac_round --stems dense) -> mlp.gguf
#   run.sh round-attn TIER     K-FAC rounding of the attention on top           (omk_qad.kfac_round --stems attn)  -> kfac.gguf
#   run.sh score GGUF OUT      klk / top-1 on the on-policy eval (211,855 positions)             (omk_qad.gguf_score)
#   run.sh unmerge IN OUT      split the qwen35 shared-input merges for older loaders (history/v6_unmerge.py, see README)
#   run.sh drain|pause|continue TIER STAGE     run control of a rounding (STAGE = mlp | attn)
# Gate (README): kfac.gguf's klk < ptq.gguf's klk, else the tier is not published. See README.md.
set -euo pipefail

# ---------------------------------------------------------------- template (paths of this host) --
OMK=/mnt/sdc/omk-model-optimizer/code/omk-main                    # git checkout (as ran: a06774c7b, see README)
PY=/srv/ml/envs/envs/omk-modelopt/bin/python
PYH=/srv/ml/envs/envs/omnimergekit/bin/python                     # gguf-py for unmerge
W=/mnt/sdc/omk-model-optimizer/runs/v6_qad_onpolicy/kfac          # HF datasets/ManniX-ITA/Qwen3.8-27B-Omnimerge-v6-KFAC-QAD-assets kfac/
BASE=$W/Qwen3.8-27B-Omnimerge-v6-BF16.gguf                        # convert of the v6 HF safetensors (sha a13c03ca...)
IMAT=$W/imatrix_combined.gguf                                     # AC + QAD-cache combined imatrix
FACT_MLP=$W/factors_w512_s2048                                    # on-policy MLP factors, drop-grow cut 1.263
FACT_ATTN=$W/factors_attn_w512_s2048                              # on-policy attention factors
CACHE=/mnt/sdc/omk-model-optimizer/runs/v6_qad_onpolicy/cache     # eval.pt = 211,855 scored positions
LAD=/mnt/sdc/omk-model-optimizer/runs/v6_qad_onpolicy/ladder      # one dir per tier
LLAMA_CPP=/mnt/sdc/ml/llama.cpp-b12386
LLAMA_TOPK=/mnt/sdc/omk-model-optimizer/llama_topk_b12386/llama_topk   # recipes/llama_topk, LLAMA_SRC = $LLAMA_CPP
UNMERGE=$OMK/omk_qad/recipes/v6_kfac_ladder_onpolicy/history/v6_unmerge.py
N_VOCAB=248320
EXPECT_SCORED=211855
THREADS=16
GPU_ENV=(CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_ALLOC_CONF=expandable_segments:True
         CUDA_HOME=/usr/local/cuda-12.8 PATH=/usr/local/cuda-12.8/bin:$PATH OMP_NUM_THREADS=$THREADS
         MKL_NUM_THREADS=$THREADS OMK_GGML_THREADS=$THREADS TOKENIZERS_PARALLELISM=false)
CPU_PREFIX=(taskset -c 16-31)

# llama-quantize type + flags of every published tier (published v6 recipe: MTP-head floor q4_k on the 2-3 bit tiers,
# attention lift on IQ2_XS, _L/_XL = the base tier with output + token embedding at q8_0)
declare -A QTYPE=([Q8_0]=Q8_0 [Q6_K_L]=Q6_K [Q6_K]=Q6_K [Q5_K_L]=Q5_K_M [Q5_K_M]=Q5_K_M [Q5_K_S]=Q5_K_S
                  [Q4_K_L]=Q4_K_M [Q4_K_M]=Q4_K_M [Q4_K_S]=Q4_K_S [IQ4_XS]=IQ4_XS [IQ4_NL]=IQ4_NL [Q3_K_XL]=Q3_K_M
                  [Q3_K_L]=Q3_K_L [Q3_K_M]=Q3_K_M [Q3_K_S]=Q3_K_S [IQ3_M]=IQ3_M [IQ3_XS]=IQ3_XS [IQ3_XXS]=IQ3_XXS
                  [Q2_K]=Q2_K [IQ2_M]=IQ2_M [IQ2_S]=IQ2_S [IQ2_XS]=IQ2_XS)
declare -A QFLAGS=(
  [Q6_K_L]='--output-tensor-type q8_0 --token-embedding-type q8_0' [Q5_K_L]='--output-tensor-type q8_0 --token-embedding-type q8_0'
  [Q4_K_L]='--output-tensor-type q8_0 --token-embedding-type q8_0' [Q3_K_XL]='--output-tensor-type q8_0 --token-embedding-type q8_0'
  [IQ3_XS]='--tensor-type blk\.64\.=q4_k' [IQ3_XXS]='--tensor-type blk\.64\.=q4_k' [Q2_K]='--tensor-type blk\.64\.=q4_k'
  [IQ2_M]='--tensor-type blk\.64\.=q4_k' [IQ2_S]='--tensor-type blk\.64\.=q4_k'
  [IQ2_XS]='--tensor-type blk\.64\.=q4_k --tensor-type attn_qkv_gate\.weight=iq3_xxs --tensor-type \.attn_q\.weight=q4_k --tensor-type \.attn_k\.weight=q4_k --tensor-type \.attn_v\.weight=q4_k --tensor-type ssm_out\.weight=q4_k --tensor-type ssm_beta_alpha\.weight=q8_0')
# ------------------------------------------------------------------------------- end of template --

export PYTHONPATH=$OMK
CTL=("$PY" -m omk_qad.runctl)
round() { env "${GPU_ENV[@]}" "${CPU_PREFIX[@]}" "$PY" -m omk_qad.kfac_round --factors "$2" --base "$BASE" --imatrix "$IMAT" \
            --qtype auto --stems "$1" --ref "$3" --out "$4" --device cuda:0 --llama-cpp "$LLAMA_CPP" \
            --report "${4%.gguf}.json" >> "${4%.gguf}.log" 2>&1 < /dev/null; }

case "${1:-}" in
  ptq)        mkdir -p "$LAD/$2"; set -f
              "${CPU_PREFIX[@]}" "$LLAMA_CPP/build/bin/llama-quantize" --imatrix "$IMAT" ${QFLAGS[$2]:-} "$BASE" \
                "$LAD/$2/ptq.partial.gguf" "${QTYPE[$2]}" "$THREADS" > "$LAD/$2/ptq.log" 2>&1 < /dev/null \
                && mv "$LAD/$2/ptq.partial.gguf" "$LAD/$2/ptq.gguf" ;;
  round-mlp)  round dense "$FACT_MLP" "$LAD/$2/ptq.gguf" "$LAD/$2/mlp.gguf" ;;
  round-attn) round attn "$FACT_ATTN" "$LAD/$2/mlp.gguf" "$LAD/$2/kfac.gguf" ;;
  score)      env "${GPU_ENV[@]}" "${CPU_PREFIX[@]}" "$PY" -m omk_qad.gguf_score --gguf "$2" --eval "$CACHE/eval.pt" \
                --bin "$LLAMA_TOPK" --topk 256 --n-vocab "$N_VOCAB" --expect-scored "$EXPECT_SCORED" --device cuda:0 \
                --out "$3" > "${3%.json}.log" 2>&1 < /dev/null ;;
  unmerge)    "$PYH" "$UNMERGE" "$2" "$3" ;;
  drain)      "${CTL[@]}" drain "$LAD/$2/$3.gguf" --wait ;;
  pause)      "${CTL[@]}" pause "$LAD/$2/$3.gguf" ;;
  continue)   "${CTL[@]}" run "$LAD/$2/$3.gguf" ;;
  *)          sed -n 2,8p "$0"; exit 2 ;;
esac
