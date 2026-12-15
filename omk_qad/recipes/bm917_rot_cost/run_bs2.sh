#!/bin/bash
# bm-917 items 4/6/7 on bs2 GPU1: per-tensor K-FAC GPTQ ternary error with the rotation on / off / smaller blocks /
# other sign tables / folded into the residual stream (omk_qad.tern_rot_cost). One layer at a time, as its factors
# arrive (fetch_factors_bs2.sh runs beside it). Resumable (finished layers are skipped). Lines RC_* + TRC ...
# Stop: touch $R/$OUT/stop (OUT defaults to out)
set -uo pipefail
R=/mnt/sdc/omk-model-optimizer/runs/bm917_rot; CODE=/mnt/sdc/omk-model-optimizer/code/omk-bm917rot
PY=/srv/ml/envs/envs/omk-modelopt/bin/python; M=/mnt/sdc/ml/models/Qwen3.8-27B-Omnimerge-v6
LAYERS=${LAYERS:?LAYERS must be set}; SIGN_LAYERS=${SIGN_LAYERS:-}; O=$R/${OUT:-out}
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=8 PYTHONWARNINGS=ignore
say(){ echo "$(date -u +%T) $*"; }
say "RC_START code $(cat $CODE/COMMIT) layers $LAYERS signs $SIGN_LAYERS"
mkdir -p $O
for L in $LAYERS; do
  LL=$(printf %02d "$L")
  [ -e $O/stop ] && { say "RC_STOPPED"; exit 0; }
  [ -s $O/layer_$LL.json ] && continue
  n=0; until [ -s $R/factors_attn/layer_$LL.pt ] && [ -s $R/factors_mlp/layer_$LL.pt ]; do
    grep -q FF_FAIL $R/fetch.log 2>/dev/null && { say "RC_FAIL fetch failed"; exit 1; }
    n=$((n+1)); [ $n -gt 360 ] && { say "RC_FAIL factors of layer $L never arrived"; exit 1; }; sleep 10; done
  ( cd $CODE && $PY -m omk_qad.tern_rot_cost --model $M --factors $R/factors_attn $R/factors_mlp --layers $L \
      --sign-layers "$SIGN_LAYERS" --out $O ) || { say "RC_FAIL layer $L"; exit 1; }
done
say "RC_DONE"
