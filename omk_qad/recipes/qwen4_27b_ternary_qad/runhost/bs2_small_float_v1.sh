#!/bin/bash
# bm-926 / opencoti 57.127 (#2977, owner ruling 2026-12-18 00:02 "reproduce with bf16 with and without those small
# weights at 8-bit"): the v1 all-ternary student (run1 final.pt) exported again with the Q8_0 small tensors (hc_*
# mixers, ssm_alpha / ssm_beta, n-gram key / value) and the n-gram conv1d as BF16, then as F32 -- the served values,
# so the ternary tensors and the weights are the plain export's; only how those small matmuls execute changes.
# Waits for a running ref job to finish (it deletes the old-map rebuild), rebuilds the old map if missing, exports,
# deletes the rebuild (logged).   OMK=<omk tree> OMNI=<omnimergekit tree> bs2_small_float_v1.sh     lines SF1_*
set -u; OMK=${OMK:?tree}; OMNI=${OMNI:?omnimergekit tree}; Q=/mnt/sdc/ml/qwen4; T=$Q/ternary_v1; E=$T/export
M=$Q/release/Qwen4-27B-A3B-Coder-uw4; L=$T/small_float_v1.log; R=$OMK/omk_qad/recipes/qwen4_27b_ternary_qad/run.sh
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$L"; }
say "SF1_START omk $(cat $OMK/COMMIT 2>/dev/null)"
while ps -eo args | awk '/[b]s2_ref_logits_v1.sh/{f=1} END{exit !f}'; do sleep 30; done
MIN_FREE_G=100 bash $OMNI/recipes/qwen4_35b_a3b_prune/runhost/release_build.sh Uw4_ml20_ws Qwen4-27B-A3B-Coder-uw4 >> $L 2>&1
[ -e $M/BUILD_DONE ] && cmp -s $M/drop_map.json $Q/dropmap_v1/Uw4_ml20_ws.json || { say "SF1_ABORT old-map rebuild failed"; exit 1; }
( cd $M && grep 'model-.*safetensors' $Q/publish_uw4/Qwen4-27B-A3B-Coder/SHA256SUMS | sha256sum -c --quiet ) >> $L 2>&1 \
  && say "SF1_MODEL rebuild == published shards (sha256)" || { say "SF1_ABORT the rebuild differs from the published shards"; exit 1; }
rc=0
for ty in BF16 F32; do
  lc=$(echo $ty | tr A-Z a-z); out=$E/Qwen4-27B-A3B-Coder-Ternary-PTQ1_0-small$lc.gguf
  [ -s $out ] && grep -q '"verified"' $out.export.json 2>/dev/null && { say "SF1_SKIP $ty exists"; continue; }
  MODEL=$M OMK=$OMK SMALL_FLOAT=$ty nice -n 10 bash $R export $T/run1/stage1/final.pt $out PTQ1_0 > $E/${out##*/}.log 2>&1 \
    || { say "SF1_FAIL $ty: $(tail -n 2 $E/${out##*/}.log | tr '\n' ' ' | cut -c1-240)"; rc=1; continue; }
  ( cd $E && sha256sum ${out##*/} > ${out##*/}.sha256 )
  say "SF1_OK $ty $out $(stat -c %s $out) bytes $(grep -a 'EXPORT_SMALL_FLOAT' $E/${out##*/}.log | cut -c1-160)"
done
s=$(du -sb $M | cut -f1); rm -rf -- "$M" && echo "$(date -u +%FT%TZ) $M $s bytes — temp old-map rebuild for the --small-float exports (opencoti #2977), rebuildable" >> /mnt/sdc/omk-model-optimizer/DELETED.log
say "SF1_DONE rc $rc temp rebuild removed"
