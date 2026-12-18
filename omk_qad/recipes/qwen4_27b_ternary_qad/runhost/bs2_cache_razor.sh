#!/bin/bash
# bm-926 v2: windows + teacher cache of the Razor-map 27B on its own on-policy corpus (corpus_27b_razor, approved by the
# owner 2026-12-18 09:19 CET: "same as the previous v1 ... approved if no changes"; loop cuts qad_cuts.json = 22 auto +
# 2 read by hand, see qad_cuts.notes.md). Teacher = MODEL default (release dir = the Razor 27B, BF16). Both GPUs:
# one cache worker per GPU (CACHE_GPUS). Resume = run again (windows are rebuilt only if missing; the cache resumes).
# The layout is v1's (same tensors): the cache uses it only to name/fold the imatrix, both re-derivable for v2's layout.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); R=$(dirname "$HERE")
export OMK=${OMK:-$(cd "$R/../../.." && pwd)}
export CORPUS=/mnt/sdc/ml/qwen4/corpus_27b_razor RUN=/mnt/sdc/ml/qwen4/ternary_v2
export WINDOWS=$RUN/windows_27b_razor_16384 CACHE=$RUN/cache_27b_razor CACHE_LOG=$RUN/cache_27b_razor.log
export LAYOUT=$RUN/layout/layout_ptq1_full_mtp.v1.pt
export CACHE_GPUS=${CACHE_GPUS:-"0 1"}   # one cache worker per GPU (owner 2026-12-18: "add multi-gpu support")
V1_LAYOUT=/mnt/sdc/ml/qwen4/ternary_v1/layout/layout_ptq1_full_mtp.pt
say() { echo "[$(date -u +%FT%TZ)] $*"; }
say "Q4RC_START code $(cat "$OMK/COMMIT" 2>/dev/null) corpus $CORPUS"
[ -s "$CORPUS/qad_cuts.json" ] || { say "Q4RC_FAIL no $CORPUS/qad_cuts.json"; exit 1; }
mkdir -p "$RUN/layout"
[ -s "$LAYOUT" ] || cp -v "$V1_LAYOUT" "$LAYOUT" || { say "Q4RC_FAIL layout copy"; exit 1; }
if [ -s "$WINDOWS/train.roles.jsonl" ] && [ -s "$WINDOWS/eval.roles.jsonl" ]; then
  say "windows exist, reused"
else
  rm -f "$WINDOWS"/*.roles.jsonl
  bash "$R/run.sh" windows || { say "Q4RC_FAIL windows"; exit 1; }
fi
N_TRAIN=$(wc -l < "$WINDOWS/train.roles.jsonl"); N_EVAL=$(wc -l < "$WINDOWS/eval.roles.jsonl"); export N_TRAIN N_EVAL
say "Q4RC_WINDOWS train $N_TRAIN eval $N_EVAL sha $(sha256sum "$WINDOWS/train.roles.jsonl" | cut -c1-12) $(sha256sum "$WINDOWS/eval.roles.jsonl" | cut -c1-12)"
bash "$R/run.sh" cache; rc=$?
if [ $rc -eq 0 ] && grep -a -q "CACHE_DONE" "$CACHE_LOG"; then say "Q4RC_DONE $(du -sh "$CACHE" | cut -f1)"; else say "Q4RC_FAIL cache rc $rc (rerun resumes)"; exit 1; fi
