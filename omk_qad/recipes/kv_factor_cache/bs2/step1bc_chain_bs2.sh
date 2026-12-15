#!/bin/bash
# bm-925 (owner "Go" 2026-12-15): step 1b cache-coordinate factors -> long-context reference -> step 1 rerun with
# the cache factors (eval.pt, V+K all 16 layers) -> long-context step 1 (64k windows). bs2 GPU1 only. Each stage
# skips when its output exists (resumable); step 1b drains on `touch $R/step1b/DRAIN`.
set -uo pipefail
export CUDA_VISIBLE_DEVICES=1
R=/mnt/sdc/omk-model-optimizer/runs/kv_factor
C=/mnt/sdc/omk-model-optimizer/code/omk-kvfactor
PY=/srv/ml/envs/envs/omk-modelopt/bin/python
M=/mnt/sdc/ml/models/Qwen3.8-27B-Omnimerge-v6
CACHE=/mnt/sdc/omk-model-optimizer/runs/v6_qad_onpolicy/cache
export PYTHONPATH=$C
cd $R || exit 1
say() { echo "$(date -u +%H:%M:%S) $*"; }
say "CHAIN_START code $(cat $C/COMMIT)"
mkdir -p long
if [ ! -s long/wiki.test.raw ]; then
  $PY -c "
import pyarrow as pa,glob
p=glob.glob('/root/.cache/huggingface/datasets/Salesforce___wikitext/wikitext-2-raw-v1/0.0.0/*/wikitext-test.arrow')[0]
t=pa.ipc.open_stream(open(p,'rb')).read_all(); open('long/wiki.test.raw','w').write(''.join(t.column('text').to_pylist()))" || { say "CHAIN_FAIL wiki extract"; exit 1; }
fi
$PY -m omk_qad.recipes.kv_factor_cache.step1b_cache_factors --model $M --cache $CACHE --out step1b \
    --windows 1024 --seq 2048 --seed 1 --rademacher || { say "CHAIN_FAIL step1b rc=$?"; exit 1; }
[ -s step1b/cache_factors.pt ] || { say "CHAIN_DRAINED step1b (no cache_factors.pt)"; exit 0; }
$PY -m omk_qad.recipes.kv_factor_cache.step1_long_ref --model $M --out long/longeval.pt \
    --source wikitext=long/wiki.test.raw --source code=/mnt/sdc/omk-model-optimizer/opencoti_c14r10_cuda/src/ggml/src \
    --glob '*.c,*.cpp,*.h,*.cu,*.cuh' --seq 65536 --per-family 2 --score-from 32768 || { say "CHAIN_FAIL longref rc=$?"; exit 1; }
$PY -m omk_qad.recipes.kv_factor_cache.step1_kl --model $M --eval $CACHE/eval.pt --cachefac step1b/cache_factors.pt \
    --out step1c --rows 24 || { say "CHAIN_FAIL step1c rc=$?"; exit 1; }
$PY -m omk_qad.recipes.kv_factor_cache.step1_kl --model $M --eval long/longeval.pt --cachefac step1b/cache_factors.pt \
    --out step1long --rows 4 --schemes uniform,pca,ideal,bands3 --budgets 2,3 || { say "CHAIN_FAIL step1long rc=$?"; exit 1; }
say "CHAIN_DONE"
