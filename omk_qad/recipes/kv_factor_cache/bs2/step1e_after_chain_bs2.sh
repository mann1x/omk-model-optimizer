#!/bin/bash
# bm-925 step 1e (bs2): after step1d's D_CHAIN_DONE, score K bands3_a075 (same basis as ideal_a075, the KVarN
# 3-band layout) on the 16k eval and the 64k test, then export the mixed-factor sidecar:
# K ideal_a075,bands3_a075 / V ideal,bands3 at 2,3,4 bits. Stop: touch $R/step1e.stop
set -uo pipefail
export CUDA_VISIBLE_DEVICES=1
R=/mnt/sdc/omk-model-optimizer/runs/kv_factor
C=/mnt/sdc/omk-model-optimizer/code/omk-kvfactor-1e
PY=/srv/ml/envs/envs/omk-modelopt/bin/python
M=/mnt/sdc/ml/models/Qwen3.8-27B-Omnimerge-v6
CACHE=/mnt/sdc/omk-model-optimizer/runs/v6_qad_onpolicy/cache
F=step1d/fac16384/cache_factors.pt
export PYTHONPATH=$C
cd $R || exit 1
say() { echo "$(date -u +%H:%M:%S) $*"; }
say "E_WAIT for D_CHAIN_DONE"
last() { tac step1d_chain.log | sed '/D_CHAIN_START/q'; }  # the current chain run only
while ! last | grep -aq "D_CHAIN_DONE"; do
  [ -f step1e.stop ] && { say "E_STOPPED"; exit 0; }
  last | grep -aq "D_CHAIN_FAIL\|D_CHAIN_DRAINED" && { say "E_SKIP chain did not finish"; exit 0; }
  sleep 30
done
sleep 15  # D_CHAIN_DONE is the chain's last line: its step1_kl has exited and freed the GPU
say "E_START code $(cat $C/COMMIT)"
for ev in "$CACHE/eval.pt eval_k_b3a075 24" "long/longeval.pt long_k_b3a075 4"; do
  set -- $ev
  $PY -m omk_qad.recipes.kv_factor_cache.step1_kl --model $M --eval $1 --cachefac $F --out step1d/$2 --rows $3 \
      --which k --schemes uniform,bands3_a075 --budgets 2,3 || { say "E_FAIL $2 rc=$?"; exit 1; }
done
$PY -m omk_qad.recipes.kv_factor_cache.export_calib --cachefac $F --out kvf_qwen38_27b_omnimerge_v6.mix16k.safetensors \
    --k-schemes ideal_a075,bands3_a075 --v-schemes ideal,bands3 --budgets 2,3,4 || { say "E_FAIL export rc=$?"; exit 1; }
say "E_DONE"
