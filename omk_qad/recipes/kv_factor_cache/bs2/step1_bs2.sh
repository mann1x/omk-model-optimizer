#!/bin/bash
# bm-925 step 1 on bs2 GPU1 (runs ON bs2). Log runs/kv_factor/step1.log (STEP1_*). Resumable: done runs are skipped.
set -o pipefail
R=/mnt/sdc/omk-model-optimizer/runs/kv_factor
export CUDA_VISIBLE_DEVICES=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=8 PYTHONPATH=/mnt/sdc/omk-model-optimizer/code/omk-kvfactor
cd /mnt/sdc/omk-model-optimizer/code/omk-kvfactor
/srv/ml/envs/envs/omk-modelopt/bin/python -m omk_qad.recipes.kv_factor_cache.step1_kl \
  --model /mnt/sdc/ml/models/Qwen3.8-27B-Omnimerge-v6 --eval /mnt/sdc/omk-model-optimizer/runs/v6_qad_onpolicy/cache/eval.pt \
  --slim $R/slim --out $R/step1 --rows 24 --device cuda:0 || echo "STEP1_FAIL rc=$?"
