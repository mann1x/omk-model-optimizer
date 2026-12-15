#!/bin/bash
# bm-925: why do factor schemes lose to PCA on K? Real quantization error weighted by the cache-coordinate G (gerr)
# next to the measured KL, K at 2 bits with G blended toward the identity (alpha 0 = K-FAC ... 1 = PCA), V for contrast.
# Runs after step1bc_chain_bs2.sh (CHAIN_DONE), same GPU claim. Resumable (results JSON). bs2 GPU1 only.
set -uo pipefail
export CUDA_VISIBLE_DEVICES=1
R=/mnt/sdc/omk-model-optimizer/runs/kv_factor
C=/mnt/sdc/omk-model-optimizer/code/omk-kvfactor-diag
PY=/srv/ml/envs/envs/omk-modelopt/bin/python
M=/mnt/sdc/ml/models/Qwen3.8-27B-Omnimerge-v6
EV=/mnt/sdc/omk-model-optimizer/runs/v6_qad_onpolicy/cache/eval.pt
export PYTHONPATH=$C
cd $R || exit 1
say() { echo "$(date -u +%H:%M:%S) $*"; }
say "DIAG_START code $(cat $C/COMMIT)"
$PY -m omk_qad.recipes.kv_factor_cache.step1_kl --model $M --eval $EV --cachefac step1b/cache_factors.pt --diag \
    --out step1diag --rows 24 --which k --budgets 2 \
    --schemes uniform,pca,ideal,ideal_a025,ideal_a050,ideal_a075,bands3,bands3_a050 || { say "DIAG_FAIL k rc=$?"; exit 1; }
$PY -m omk_qad.recipes.kv_factor_cache.step1_kl --model $M --eval $EV --cachefac step1b/cache_factors.pt --diag \
    --out step1diag --rows 24 --which v --budgets 2 --schemes uniform,pca,ideal || { say "DIAG_FAIL v rc=$?"; exit 1; }
say "DIAG_DONE"
