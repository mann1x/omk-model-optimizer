#!/bin/bash
# bm-926: the teacher cache on bs2 GPU0 (corpus approved by the owner 2026-12-16 10:07 CET). Resume = run again.
T=/mnt/sdc/ml/qwen4/ternary_v1; R=/mnt/sdc/omk-model-optimizer/code/omk-qwen4qad/omk_qad/recipes/qwen4_27b_ternary_qad
say() { echo "[$(date -u +%FT%TZ)] $*"; }
say "Q4CACHE_START code $(cat /mnt/sdc/omk-model-optimizer/code/omk-qwen4qad/COMMIT)"
bash $R/run.sh cache; rc=$?
if [ $rc -eq 0 ] && grep -a -q "CACHE_DONE" $T/cache_27b_v1.log; then say "Q4CACHE_DONE $(du -sh $T/cache_27b_v1 | cut -f1)"; else say "Q4CACHE_FAILED rc $rc"; fi
