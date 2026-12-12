# v6_env.sh -- shared paths/settings of the OmniMerge v6 K-FAC ladder on bs2 (sourced by the v6_*.sh scripts, not executable).
V=/mnt/sdc/omk-model-optimizer/runs/v6_kfac
HF=/mnt/sdc/ml/models/Qwen3.8-27B-Omnimerge-v6                  # bf16 safetensors, HF ManniX-ITA/Qwen3.8-27B-Omnimerge-v6
BASE=$V/Qwen3.8-27B-Omnimerge-v6-BF16.gguf                      # b12386 convert of $HF (MTP head = blk.64 nextn)
AC=/mnt/sdc/ml/omnimerge-v6/imatrix.dat                         # AtomicChat calib-corpora builds/qwen3.8-27b, all 9,703 chunks
AC_SHA=50f44d8f0944866aa3d2b0de108cb9d31324cb7aaab0a6ab2250d04cd5e29cdc
CACHE=$V/cache; LAYOUT=$V/layout.pt; RENDER=$V/render
IMAT=$V/imatrix_combined.gguf                                   # llama-imatrix --in-file AC --in-file cache/imatrix.gguf
FACT=$V/factors_w512_s2048                                      # + _g<cut> suffix is in meta.json (drop_grow)
LAD=$V/ladder
OMK=/mnt/sdc/omk-model-optimizer/code/omk-v6kfac
LC=/mnt/sdc/ml/llama.cpp-b12386; BIN=$LC/build/bin; QUANT=$BIN/llama-quantize
TOPK=/mnt/sdc/omk-model-optimizer/llama_topk_b12386/llama_topk
SCORER=/mnt/sdc/omk-model-optimizer/runs/g4_agentic_iq2_r16k/step0_gguf_student_eval.py
PY=/srv/ml/envs/envs/omk-modelopt/bin/python
NVOCAB=248320
CONV=/mnt/sdc/omk-model-optimizer/g4_recovery/sft11_build/hub_conv_20261121/conv   # HF ManniX-ITA/gemma-4-26B-A4B-agentic-sft
# the 26B/20B cache mix (g4_agentic_iq2_r16k.yaml), family=weight
FAMS="agentic=14.87 opencode=22.90 ifchat_v1=5.73 hermes=3.29 ifchat_v2=2.84 kimi31b=2.64 swe=1.03 multilingual=0.62 math=0.29 science=0.26 cp=0.19"
# the 20B/26B K-FAC ladder (omk/docs/kfac-rounding.md 4.4), owner 2026-11-27 18:2x: "those which the K-FAC ladder can produce"
TIERS="Q4_K_M Q6_K Q8_0 Q5_K_M Q4_K_L Q6_K_L Q5_K_L IQ4_XS IQ4_NL Q5_K_S Q4_K_S Q3_K_XL Q3_K_L Q3_K_M Q3_K_S IQ3_M IQ3_XS IQ3_XXS Q2_K IQ2_M IQ2_S IQ2_XS IQ2_XXS"  # every published tier + the Gemma-set extras (owner 20:22); ONE tier on disk at a time (19:24)
CPUS=${CPUS:-16-31}; NT=16                                      # owner 2026-11-27: at most 16 CPU threads (sft14 holds 0-15 until ~02:45)
export CUDA_HOME=/usr/local/cuda-12.8 PATH=/usr/local/cuda-12.8/bin:$PATH TORCH_EXTENSIONS_DIR=$OMK/torch_ext \
       OMP_NUM_THREADS=$NT MKL_NUM_THREADS=$NT OMK_GGML_THREADS=$NT TOKENIZERS_PARALLELISM=false
TS="taskset -c $CPUS"
# the bartowski-style _L/_XL tiers = a base K tier with output + token embedding at q8_0 (published v6 recipe, quantize_gguf.py
# _L_XL_VARIANTS); the rounder keeps those bytes from the twin and re-rounds the MLP only
qbase() { case $1 in Q6_K_L) echo Q6_K ;; Q5_K_L) echo Q5_K_M ;; Q4_K_L) echo Q4_K_M ;; Q3_K_XL) echo Q3_K_M ;; *) echo $1 ;; esac; }
lflags() { case $1 in Q6_K_L|Q5_K_L|Q4_K_L|Q3_K_XL) echo "--output-tensor-type q8_0 --token-embedding-type q8_0" ;; esac; }
# attention template (owner 2026-11-29 10:33, plan_v6_kfac_attention.md): linear attn_qkv_gate iq3_xxs, ssm_out + full attn_q/k/v
# q4_k, ssm_beta_alpha q8_0, attn_output = the tier default. llama-quantize takes the FIRST matching --tensor-type, and mtp_floor
# (blk.64) comes first in the args, so these reach blocks 0-63 only. No [..] in the patterns: the args expand unquoted.
ATTN_TIERS="IQ2_XS IQ2_XXS"
aflags() { case " $ATTN_TIERS " in *" $1 "*) echo "--tensor-type attn_qkv_gate\.weight=iq3_xxs --tensor-type \.attn_q\.weight=q4_k --tensor-type \.attn_k\.weight=q4_k --tensor-type \.attn_v\.weight=q4_k --tensor-type ssm_out\.weight=q4_k --tensor-type ssm_beta_alpha\.weight=q8_0" ;; esac; }
mtp_floor() { case $1 in IQ2_*|IQ3_XXS|IQ3_XS|Q2_K|IQ1_*) echo "--tensor-type blk\.64\.=q4_k" ;; esac; }  # published v6 recipe (MTP_HEAD_OVERRIDE_TIERS)
# publishing (v6_publish_tier.sh / v6_publish_once.sh)
REPO=ManniX-ITA/Qwen3.8-27B-Omnimerge-v6-MTP-GGUF; STEM=Qwen3.8-27B-Omnimerge-v6; PYH=/srv/ml/envs/envs/omnimergekit/bin/python
hub_sha(){ $PYH -c "
from huggingface_hub import HfApi
i = HfApi().get_paths_info('$REPO', ['$1'], expand=True)
print(i[0].lfs.sha256 if i and getattr(i[0], 'lfs', None) else '')"; }
olpub(){  # <work dir> <tiers> -- canonical ollama_publish_tiers.sh with the published v6 identity + min_p 0.05 (stages from $V/ollama_stage)
  PY=$PYH HF_REPO=$REPO OL_BASE=mannix/omnimerge-v6 GGUF_STEM=$STEM MMPROJ=/mnt/sdc/omnimerge_v6/mmproj/mmproj-Qwen3.8-27B-Omnimerge-v6-F16.gguf \
    WORK=$1 STAGE=$V/ollama_stage LATEST_TIER=Q4_K_M TIERS="$2" OL_RENDERER=qwen3.8 OL_PARSER=qwen3.5 OL_REQUIRES=0.32.12 \
    OL_NUM_CTX=32768 OL_TEMPERATURE=1 OL_TOP_P=0.95 OL_TOP_K=20 OL_MIN_P=0.05 OL_PRESENCE_PENALTY=0 OL_REPEAT_PENALTY=1 DRAFT_N=4 \
    bash /srv/ml/scripts/ollama_publish_tiers.sh >> $1/publish.log 2>&1 < /dev/null; }
