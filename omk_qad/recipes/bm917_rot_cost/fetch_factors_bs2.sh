#!/bin/bash
# bm-917 items 4/6/7: fetch the v6 K-FAC factor packs of the layers in LAYERS (attention + MLP) from the Hub assets repo
# and unpack them (asset_pack checks every tensor against kfpack.manifest.json). Resumable. Lines FF_*.
# Stop: touch $R/fetch.stop
set -uo pipefail
R=/mnt/sdc/omk-model-optimizer/runs/bm917_rot; CODE=/mnt/sdc/omk-model-optimizer/code/omk-bm917rot
PY=/srv/ml/envs/envs/omk-modelopt/bin/python; HF=/srv/ml/envs/envs/omnimergekit/bin/hf
LAYERS=${LAYERS:?LAYERS must be set, e.g. "30 31 3"}
eval "$(grep -m1 "^export HF_TOKEN=" ~/.bashrc)"; export HF_TOKEN="${HF_TOKEN:?HF_TOKEN must be exported}"
export HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=0 OMP_NUM_THREADS=8
REPO=ManniX-ITA/Qwen3.8-27B-Omnimerge-v6-KFAC-QAD-assets
say(){ echo "$(date -u +%T) $*"; }
mkdir -p $R/packed
free=$(df -BG --output=avail /mnt/sdc | tail -1 | tr -dc 0-9); [ "$free" -lt 250 ] && { say "FF_FAIL /mnt/sdc ${free}G < 250G"; exit 1; }
for L in $LAYERS; do
  LL=$(printf %02d "$L")
  for G in attn mlp; do
    [ -e $R/fetch.stop ] && { say "FF_STOPPED"; exit 0; }
    S=kfac/factors_${G}_w512_s2048; O=$R/factors_$G; mkdir -p $O
    [ -s $O/layer_$LL.pt ] && continue
    $HF download $REPO --repo-type dataset $S/kfpack.manifest.json $S/layer_$LL.pt.kfpack.zst --local-dir $R/packed >> $R/dl.log 2>&1 \
      || { say "FF_FAIL download $G $LL"; exit 1; }
    ( cd $CODE && nice -n 5 $PY -m omk_qad.asset_pack unpack $R/packed/$S $O --only layer_$LL.pt ) >> $R/unpack.log 2>&1 \
      || { say "FF_FAIL unpack $G $LL: $(tail -1 $R/unpack.log)"; exit 1; }
    say "FF_OK $G $LL $(du -h $O/layer_$LL.pt | cut -f1)"
  done
done
say "FF_DONE $LAYERS"
