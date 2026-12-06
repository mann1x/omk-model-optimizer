#!/bin/bash
# hf_assets_v6_refresh.sh -- owner 2026-12-04 17:26 CET: README + public + "kept updated, latest everything" for
# ManniX-ITA/Qwen3.8-27B-Omnimerge-v6-KFAC-QAD-assets. Adds to the hf_assets_v6.sh staging mirror: the legacy v6_kfac ladder
# (cache hardlinks, AC/combined imatrices, factor meta, per-tier eval/kfac json), fresh COPIES of live logs/state (QAD run, chain),
# README.md; then runs hf_assets_v6.sh (resumable upload + size verify). Idempotent; only changed files upload.
# QAD checkpoints (last.pt 63 GB, rewritten every 100 steps) are NOT uploaded here: final checkpoint + export GGUF at run end.
set -u -o pipefail
B=/mnt/sdc/omk-model-optimizer/runs/v6_onpolicy; ST=/mnt/sdc/omk-model-optimizer/hf_staging/v6_kfac_qad_assets
K=/mnt/sdc/omk-model-optimizer/runs/v6_kfac; Q=/mnt/sdc/omk-model-optimizer/runs/v6_qad_onpolicy; R=$Q/qad_v6_onpolicy_e1
L=$B/hf_assets_v6.log; say(){ echo "[$(date -u +%FT%TZ)] $*" >> $L; }
say "HFR_START"
LG=$ST/legacy_v6_kfac_ladder; mkdir -p $LG/ladder $LG/imatrix $LG/factors_meta $ST/qad/qad_v6_onpolicy_e1 || { say "HFR_FAIL mkdir"; exit 1; }
[ -d $LG/cache ] || cp -r -l -L $K/cache $LG/cache || { say "HFR_FAIL legacy cache"; exit 1; }
for f in $K/ac_b12386.gguf $K/ac_b12386_fused.gguf $K/imatrix_combined.gguf $K/imatrix_combined.gguf.sha256 $K/imatrix_combine.log; do
  [ -f $f ] && { [ -e $LG/imatrix/$(basename $f) ] || ln $f $LG/imatrix/; }; done
for f in $K/factors_w512_s2048.meta.json $K/factors_attn_w512_s2048.meta.json $K/factors.log $K/factors_attn.log; do
  [ -f $f ] && cp -p $f $LG/factors_meta/; done
for t in $(ls $K/ladder); do [ -d $K/ladder/$t ] || continue; mkdir -p $LG/ladder/$t
  for f in $K/ladder/$t/*.eval.json $K/ladder/$t/kfac.json $K/ladder/$t/*.sha256; do [ -f "$f" ] && cp -p "$f" $LG/ladder/$t/; done; done
# live files: copies (a hardlink would upload a file still being written)
for f in identity.json log.txt state.json summary.json last.json; do [ -f $R/stage1/$f ] && cp -p $R/stage1/$f $ST/qad/qad_v6_onpolicy_e1/; done
[ -f $Q/qad_v6_onpolicy_e1.train.log ] && cp -p $Q/qad_v6_onpolicy_e1.train.log $ST/qad/qad_v6_onpolicy_e1/train.log
for f in $Q/kfac_chain.log $Q/kfac/chain_state.json $Q/active.json; do [ -f $f ] && { rm -f $ST/kfac/$(basename $f); cp -p $f $ST/kfac/; }; done
cp $B/hf_assets_README.md $ST/README.md || { say "HFR_FAIL README"; exit 1; }
say "HFR_STAGED $(du -sBG $ST | cut -f1)"
bash $B/hf_assets_v6.sh || { say "HFR_FAIL upload/verify"; exit 1; }
say "HFR_DONE"
