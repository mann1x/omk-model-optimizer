# ct_env.sh -- shared paths of the Cyber-Tiel-Neuromancer-27B-A3B K-FAC ladder on bs2 (sourced, not executable). bm-911, ported from ct_coder_qad/ct_env.sh 2026-12-09.
R=/mnt/sdc/omk-model-optimizer/runs/ct_neuromancer_qad; LAD=$R/ladder; CACHE=$R/cache
HF=/mnt/sdc/ml/models/Cyber-Tiel-Neuromancer-27B-A3B; REL=/mnt/sdc/ml/cybertiel/release/Cyber-Tiel-Neuromancer-27B-A3B
# BASE = the owner-sampler 2026-12-08 copy (general.sampling.*; tensors == the original BF16 GGUF, 753/753)
BASE=$REL/Cyber-Tiel-Neuromancer-27B-A3B-BF16.sampler-20261208.gguf;  IMAT=$R/kfac/imatrix_combined.gguf; FACT=$R/kfac/factors_mlp_attn_w512_s2048
OMK=/mnt/sdc/omk-model-optimizer/code/omk-cache
LC=/mnt/sdc/ml/llama.cpp-b12386; BIN=$LC/build/bin; QUANT=$BIN/llama-quantize
TOPK=/mnt/sdc/omk-model-optimizer/llama_topk_b12386/llama_topk
SCORER=/mnt/sdc/omk-model-optimizer/runs/g4_agentic_iq2_r16k/step0_gguf_student_eval.py
PY=/srv/ml/envs/envs/omk-modelopt/bin/python; NVOCAB=248320
# owner 2026-12-05 07:26: the 10 tiers; IQ2_XS first with the attention-template test arm
TIERS="Q4_K_M IQ4_XS:lift Q3_K_M:lift Q5_K_M Q6_K IQ3_XXS:full Q8_0"  # bm-911 owner 2026-12-09 15:57: the Coder ladder minus IQ2_M/IQ2_XS (sub-3-bit A3B without full QAD not acceptable); Coder order (Q4_K_M first for the ollama template check, Q8_0 last)
NT=16; TS="taskset -c 0-15"
export CUDA_VISIBLE_DEVICES=1 CUDA_HOME=/usr/local/cuda-12.8 PATH=/usr/local/cuda-12.8/bin:$PATH \
       OMP_NUM_THREADS=$NT MKL_NUM_THREADS=$NT OMK_GGML_THREADS=$NT TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True
