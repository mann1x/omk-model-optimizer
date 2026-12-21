#!/bin/bash
# bm-926 ternary "v3" WARM (owner 2026-12-21 14:23 CET "switch"): continue from run3 final (stage 2, exact latents,
# fresh optimizer/schedule/RNG), 1 epoch, routed PTQ1_0 + shared experts TRAINED at Q8_0. Was (run4, superseded): redo from the same step 0 as run3 — sequential
# K-FAC seeds $V/seeds_seqa_full, exact BF16 n-gram table (TABLE=host), corpus/windows/cache of run3, 2 epochs —
# with the shared experts TRAINED (Q8_0 STE, exported as Q8_0 = exactly the served values) next to the routed
# experts (PTQ1_0). run3 froze the shared experts at Q8_0; they never adapted to the ternary routed experts.
# Plan: docs/plans/plan_qwen4_27b_ternary_v3_shared_trained.md (backup_models). Run dir $V/run5/stage2/warm (run3/run4 untouched).
#
#   bs2_shtrain_run5_warm.sh          run / resume (resumes from stage2/warm/last.pt)
#   bs2_shtrain_run5_warm.sh drain    the trainer checkpoints at its next step and exits; rerun = resume. SIGTERM = drain.
#   bs2_shtrain_run5_warm.sh status
# Waits (bounded): both GPUs < 1 GiB, /mnt/sdc >= 130 GB free. Claims (bs2/gpu0 + gpu1) are the operator's.
# Log lines R5_*, log $V/run5_runner.log; trainer log $V/run5.train.log.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); R=$(dirname "$HERE")
export OMK=${OMK:-$(cd "$R/../../.." && pwd)}
Q=/mnt/sdc/ml/qwen4; V=$Q/ternary_v2; PY=/mnt/sdc/envs/omk-modelopt-q4/bin/python
INIT=$V/run3/stage1/final.pt; B=$V/run5; SD=$B/stage2/warm; BL=$V/run5.train.log; L=$V/run5_runner.log; DRAIN=$V/run5.drain
W=$V/windows_27b_razor_16384
export RUN=$V CORPUS=$Q/corpus_27b_razor WINDOWS=$W CACHE=$V/cache_27b_razor LAYOUT=$V/layout/layout_v2_experts_ptq1_mtp.pt
export TABLE=host CACHE_EPOCHS=1 OMK_DRAIN_FILE=$DRAIN
export OMK_QAD_TERNARY_FUSED=1   # 5b6a706cb fused PTQ1_0 encode/unfold, bit-identical to the bm-930 path (owner 12:47 CET)
N_TRAIN=$(wc -l < "$W/train.roles.jsonl" 2>/dev/null || echo 0); N_EVAL=$(wc -l < "$W/eval.roles.jsonl" 2>/dev/null || echo 0)
export N_TRAIN N_EVAL
CTL=(env PYTHONPATH="$OMK" "$PY" -m omk_qad.runctl)
POLL=30; T_GPU=${R5_WAIT_GPU_S:-21600}; FLOOR=${R5_DISK_FLOOR_G:-130}
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$L"; }
die() { say "R5_FAIL $*"; exit 1; }
drained() { [ -e "$DRAIN" ]; }
case "${1:-}" in
  drain)  touch "$DRAIN"; [ -e "$SD" ] && "${CTL[@]}" drain "$SD" > /dev/null 2>&1
          echo "drain requested; the runner logs R5_DRAINED when the trainer has stopped"; exit 0 ;;
  status) tail -n 6 "$L" 2>/dev/null; [ -e "$SD" ] && "${CTL[@]}" status "$SD" 2>&1 | tail -n 3; exit 0 ;;
  "")     ;;
  *)      sed -n 2,13p "$0"; exit 2 ;;
esac
rm -f "$DRAIN"; CHILD=""
trap 'say "R5_DRAIN_REQUESTED by signal"; touch "$DRAIN"; [ -e "$SD" ] && "${CTL[@]}" drain "$SD" > /dev/null 2>&1' TERM INT
cd "$OMK" || die "no tree $OMK"
[ -s "$INIT" ] || die "no $INIT (copy back from the solidpc archive first)"
grep -aq "QAD_DONE" "$BL" 2>/dev/null && { say "R5_SKIP already finished ($(grep -a QAD_DONE "$BL" | tail -n 1 | cut -c1-120))"; exit 0; }
say "R5_START tree $(cat "$OMK/COMMIT" 2>/dev/null || echo "?") n_train $N_TRAIN n_eval $N_EVAL init $INIT"
f=$(df -BG --output=avail "$V" | tail -n 1 | tr -dc '0-9'); [ "$f" -ge "$FLOOR" ] || die "/mnt/sdc ${f}G free < ${FLOOR}G"
t0=$SECONDS
until m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) && ! echo "$m" | awk '$1 > 1024 {b=1} END {exit !b}'; do
  drained && { say "R5_DRAINED waiting for the GPUs"; exit 0; }
  [ $((SECONDS - t0)) -ge "$T_GPU" ] && die "GPUs not free after ${T_GPU}s ($m)"; sleep $POLL; done
OFF=$(stat -c %s "$BL" 2>/dev/null || echo 0)
say "R5_TRAIN_START $B$([ -e "$SD/last.pt" ] && echo ' RESUME from last.pt') classes routed_experts,shared_experts"
env OUT="$B" LOG="$BL" WANDB_NAME=q4tern_v3_run5_warm_shtrain \
  TRAIN_EXTRA="--train-classes routed_experts,shared_experts --stage 2 --branch warm --init-from $INIT" \
  bash "$R/run.sh" train < /dev/null >> "$BL" 2>&1 &
CHILD=$!
while kill -0 "$CHILD" 2>/dev/null; do drained && "${CTL[@]}" drain "$SD" > /dev/null 2>&1; sleep $POLL; done
wait "$CHILD"; RC=$?
new=$(tail -c +$((OFF + 1)) "$BL")
if echo "$new" | grep -aq QAD_DONE; then say "R5_DONE $(echo "$new" | grep -a QAD_DONE | tail -n 1 | cut -c1-160)"
elif echo "$new" | grep -aq "PAUSED at step"; then say "R5_DRAINED $(echo "$new" | grep -a "PAUSED at step" | tail -n 1 | grep -o 'step [0-9]*') (rerun resumes)"
else die "trainer rc $RC without QAD_DONE/PAUSED ($(echo "$new" | grep -a "Error\|Traceback\|SystemExit" | tail -n 1 | cut -c1-200))"; fi
