#!/bin/bash
# bm-925 step 1d (owner "ok for the long-window recollection" 2026-12-15 08:35 CET): cache-coordinate factors from
# LONG mixed windows, then the same scoring on the 16k agentic eval and the 64k long reference. bs2 GPU1 only.
#   1. wikitext-2 TRAIN extract (the 64k reference uses TEST)
#   2. calibration windows: agentic (v6 cache train rows) + wikitext train + code (opencoti src/src + src/common;
#      the 64k reference's code is src/ggml/src), --per-family x --seq each
#   3. checkpoint equivalence check at 2k (factors with vs without --grad-ckpt from the same sampler state)
#   4. factors at 16k with --grad-ckpt; on OOM rebuild the windows at 8k and collect there
#   5. step1_kl with the new factors: eval.pt (24 rows) and longeval.pt (4 x 64k), V and K at 2 and 3 bits
# Every stage skips when its output exists; the collector drains on `touch $R/step1d/fac*/DRAIN`.
set -uo pipefail
export CUDA_VISIBLE_DEVICES=1
R=/mnt/sdc/omk-model-optimizer/runs/kv_factor
C=/mnt/sdc/omk-model-optimizer/code/omk-kvfactor-1d
PY=/srv/ml/envs/envs/omk-modelopt/bin/python
M=/mnt/sdc/ml/models/Qwen3.8-27B-Omnimerge-v6
CACHE=/mnt/sdc/omk-model-optimizer/runs/v6_qad_onpolicy/cache
SRC=/mnt/sdc/omk-model-optimizer/opencoti_c14r10_cuda/src
export PYTHONPATH=$C
cd $R || exit 1
say() { echo "$(date -u +%H:%M:%S) $*"; }
say "D_CHAIN_START code $(cat $C/COMMIT)"
mkdir -p long step1d
if [ ! -s long/wiki.train.raw ]; then
  $PY -c "
import glob, pyarrow as pa
p=glob.glob('/root/.cache/huggingface/datasets/Salesforce___wikitext/wikitext-2-raw-v1/0.0.0/*/wikitext-train.arrow')[0]
t=pa.ipc.open_stream(open(p,'rb')).read_all(); open('long/wiki.train.raw','w').write(''.join(t.column('text').to_pylist()))" \
    || { say "D_CHAIN_FAIL wiki train extract"; exit 1; }
fi
win() {  # $1 seq, $2 per-family
  $PY -m omk_qad.recipes.kv_factor_cache.step1d_calib_windows --model $M --cache $CACHE --out step1d/calib$1.pt \
      --source wikitext=long/wiki.train.raw --source code=$SRC/src,$SRC/common --seq $1 --per-family $2 --seed 1
}
win 16384 42 || { say "D_CHAIN_FAIL windows 16k rc=$?"; exit 1; }
if [ ! -s step1d/ckcheck.ok ]; then
  $PY -m omk_qad.recipes.kv_factor_cache.step1b_cache_factors --model $M --cache $CACHE --out step1d/ckcheck \
      --seq 2048 --seed 1 --rademacher --check-ckpt 4 > step1d/ckcheck.log 2>&1
  grep -a "STEP1B_CKPT_CHECK" step1d/ckcheck.log
  grep -aq "STEP1B_CKPT_CHECK PASS" step1d/ckcheck.log || { say "D_CHAIN_FAIL checkpoint check"; exit 1; }
  touch step1d/ckcheck.ok
fi
SEQ=16384
N=126
fac() {  # $1 seq, $2 windows
  $PY -m omk_qad.recipes.kv_factor_cache.step1b_cache_factors --model $M --cache $CACHE --out step1d/fac$1 \
      --windows-file step1d/calib$1.pt --windows $2 --seq $1 --seed 1 --rademacher --grad-ckpt --ckpt 8 \
      2>&1 | tee -a step1d/fac$1.log
  return "${PIPESTATUS[0]}"
}
if [ ! -s step1d/fac8192/cache_factors.pt ]; then
  fac $SEQ $N
  rc=$?
  if [ -f step1d/fac$SEQ/DRAIN ] && [ ! -s step1d/fac$SEQ/cache_factors.pt ]; then say "D_CHAIN_DRAINED"; exit 0; fi
  if [ $rc -ne 0 ]; then
    if grep -aq "out of memory" step1d/fac$SEQ.log; then
      say "D_CHAIN 16k OOM -> 8k"
      SEQ=8192
      N=255
      win 8192 85 || { say "D_CHAIN_FAIL windows 8k rc=$?"; exit 1; }
      fac $SEQ $N || { say "D_CHAIN_FAIL factors 8k rc=$?"; exit 1; }
    else
      say "D_CHAIN_FAIL factors 16k rc=$rc"
      exit 1
    fi
  fi
else
  SEQ=8192
fi
F=step1d/fac$SEQ/cache_factors.pt
[ -s $F ] || { say "D_CHAIN_FAIL no $F"; exit 1; }
say "D_CHAIN factors $F"
kl() {  # $1 eval, $2 out, $3 rows, $4 which, $5 schemes
  $PY -m omk_qad.recipes.kv_factor_cache.step1_kl --model $M --eval $1 --cachefac $F --out step1d/$2 --rows $3 \
      --which $4 --schemes $5 --budgets 2,3 || { say "D_CHAIN_FAIL $2 rc=$?"; exit 1; }
}
kl $CACHE/eval.pt eval_k 24 k uniform,pca,ideal,bands3,ideal_a075,bands3_a050
kl long/longeval.pt long_k 4 k uniform,pca,ideal,bands3,ideal_a075,bands3_a050
kl $CACHE/eval.pt eval_v 24 v uniform,pca,ideal,bands3
kl long/longeval.pt long_v 4 v uniform,pca,ideal,bands3
say "D_CHAIN_DONE"
