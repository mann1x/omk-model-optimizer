#!/bin/bash
# bm-926 (owner 2026-12-22 08:18 CET "yes set it up"): score a run7 checkpoint at step 0 of a throwaway stage-2 start,
# optionally with classes KEEP (e.g. attention,linear_attn) put back to their untrained start (--keep-init-classes).
#   bs2_eval_run7_ckpt.sh CKPT TABLE TAG [KEEP]   -> $V/run7_eval_TAG.train.log, ET_* lines in $V/run7_eval.log
# bm-926 (owner 2026-12-21 21:55 CET "can we eval at step400 run6 also with n-gram at quality level iq4_nl?"):
# score a run6 checkpoint with ANOTHER frozen n-gram table: a stage-2 start from CKPT (weights only) with TABLE, whose
# step-0 EVAL is the measurement; the runner drains the trainer right after that EVAL (no training step is kept).
#   bs2_eval_run6_table.sh CKPT TABLE TAG      -> trainer log $V/run7_eval_TAG.train.log, lines ET_* in $V/run7_eval.log
# Needs both GPUs free (run6 drained first, by the operator). Claims (bs2/gpu0 + gpu1) are the operator's.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); R=$(dirname "$HERE")
export OMK=${OMK:-$(cd "$R/../../.." && pwd)}
CK=${1:?checkpoint}; TBL=${2:?table}; TAG=${3:?tag}; KEEP=${4:-}
Q=/mnt/sdc/ml/qwen4; V=$Q/ternary_v2; W=$V/windows_27b_razor_16384
B=$V/run7_eval_$TAG; BL=$V/run7_eval_$TAG.train.log; L=$V/run7_eval.log; DRAIN=$V/run7_eval_$TAG.drain
export RUN=$V CORPUS=$Q/corpus_27b_razor WINDOWS=$W CACHE=$V/cache_27b_razor LAYOUT=$V/layout/layout_v2_experts_ptq1_mtp.pt
export TABLE=$TBL CACHE_EPOCHS=2 OMK_DRAIN_FILE=$DRAIN OMK_QAD_TERNARY_FUSED=1
N_TRAIN=$(wc -l < "$W/train.roles.jsonl" 2>/dev/null || echo 0); N_EVAL=$(wc -l < "$W/eval.roles.jsonl" 2>/dev/null || echo 0)
export N_TRAIN N_EVAL
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$L"; }
[ -s "$CK" ] && [ -s "$TBL" ] || { say "ET_FAIL $TAG missing $CK or $TBL"; exit 1; }
m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
echo "$m" | awk '$1 > 1024 {b=1} END {exit !b}' && { say "ET_FAIL $TAG GPUs busy ($m)"; exit 1; }
rm -f "$DRAIN"; cd "$OMK" || exit 1
say "ET_START $TAG ckpt $CK table $TBL tree $(cat "$OMK/COMMIT" 2>/dev/null)"
env OUT="$B" LOG="$BL" WANDB_NAME=q4tern_v3c_run7_eval_$TAG \
  TRAIN_EXTRA="--train-classes routed_experts,attention,linear_attn,mtp --stage 2 --branch evaltbl --init-from $CK${KEEP:+ --keep-init-classes $KEEP}" \
  bash "$R/run.sh" train < /dev/null >> "$BL" 2>&1 &
CHILD=$!; t0=$SECONDS
while kill -0 "$CHILD" 2>/dev/null; do
  grep -aq '^EVAL {"tag": "init"' "$BL" 2>/dev/null && [ ! -e "$DRAIN" ] && { touch "$DRAIN"; say "ET_EVAL $TAG $(grep -a '^EVAL {"tag": "init"' "$BL" | tail -n 1 | cut -c1-200)"; }
  [ $((SECONDS - t0)) -gt 5400 ] && [ ! -e "$DRAIN" ] && { touch "$DRAIN"; say "ET_FAIL $TAG no init EVAL in 90 min, draining"; }
  sleep 20
done
wait "$CHILD"
# the drain leaves a full checkpoint (~61 GB: the scored weights + one step on TABLE); it has no use, and it pushed
# /mnt/sdc under run6's 130 GB resume floor on 2026-12-21. The measurement is the EVAL line in $BL.
E=$B/stage2/evaltbl; grep -q '"status": "drained"' "$E/state.json" 2>/dev/null && rm -f "$E/last.pt" && say "ET_CLEAN $TAG removed the drain checkpoint"
grep -aq '^EVAL {"tag": "init"' "$BL" && say "ET_DONE $TAG" || say "ET_FAIL $TAG trainer ended without an init EVAL ($(grep -a "Error\|Traceback\|SystemExit" "$BL" | tail -n 1 | cut -c1-200))"
