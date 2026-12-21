#!/bin/bash
# bm-926 ternary "v3" WARM from the GGUF (owner 2026-12-21 14:23 "switch", 14:31 "yes start from the gguf", 14:42
# "frozen only what DOES NOT NEED training ... train in the format used for export"): routed PTQ1_0 latents start at
# run3 final PTQ1_0 GGUF trits x d (--init-from-gguf, byte-exact; layout + run3's sign table). EVERY quantized tensor
# TRAINS in its export type: routed PTQ1_0, shared experts / hyper-connection / ssm_alpha,beta Q8_0, attention /
# linear attention / embedding / lm_head Q6_K, MTP head (from the base, its own types). Frozen: the n-gram (ple class)
# and the exact F32/F16 tensors (router, indexer, norms, conv1d: no quantization to recover). Export: NO --small-float
# (every Q8_0 latent ships as the Q8_0 it trained as). n-gram held at the Q2_0 table that ships (owner 14:53:
# TABLE = ple_q2_0.raw, ple_table.Q2Rows; the export writes the same bytes). 1 epoch.
# Plan: docs/plans/plan_qwen4_27b_ternary_v3_shared_trained.md (backup_models). Run dir $V/run5g (run3/run4 untouched).
#
#   bs2_shtrain_run5g_warm.sh          run / resume (run5g resumes from last.pt)
#   bs2_shtrain_run5g_warm.sh drain    the trainer checkpoints at its next step and exits; rerun = resume. SIGTERM = drain.
#   bs2_shtrain_run5g_warm.sh status
# Waits (bounded): both GPUs < 1 GiB, /mnt/sdc >= 130 GB free. Claims (bs2/gpu0 + gpu1) are the operator's.
# Log lines R5G_*, log $V/run5g_runner.log; trainer log $V/run5g.train.log.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); R=$(dirname "$HERE")
export OMK=${OMK:-$(cd "$R/../../.." && pwd)}
Q=/mnt/sdc/ml/qwen4; V=$Q/ternary_v2; PY=/mnt/sdc/envs/omk-modelopt-q4/bin/python
INIT=$V/export_final/Qwen4-27B-A3B-Coder-Ternary-v2-final-PTQ1_0.gguf; B=$V/run5g; BL=$V/run5g.train.log; L=$V/run5g_runner.log; DRAIN=$V/run5g.drain
W=$V/windows_27b_razor_16384
export RUN=$V CORPUS=$Q/corpus_27b_razor WINDOWS=$W CACHE=$V/cache_27b_razor LAYOUT=$V/layout/layout_v2_experts_ptq1_mtp_run3signs.pt
export TABLE=$V/ple_table/Qwen4-27B-A3B-Coder.ple_q2_0.raw CACHE_EPOCHS=1 OMK_DRAIN_FILE=$DRAIN
export OMK_QAD_TERNARY_FUSED=1   # 5b6a706cb fused PTQ1_0 encode/unfold, bit-identical to the bm-930 path (owner 12:47 CET)
N_TRAIN=$(wc -l < "$W/train.roles.jsonl" 2>/dev/null || echo 0); N_EVAL=$(wc -l < "$W/eval.roles.jsonl" 2>/dev/null || echo 0)
export N_TRAIN N_EVAL
CTL=(env PYTHONPATH="$OMK" "$PY" -m omk_qad.runctl)
POLL=30; T_GPU=${R5G_WAIT_GPU_S:-21600}; FLOOR=${R5G_DISK_FLOOR_G:-130}
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$L"; }
die() { say "R5G_FAIL $*"; exit 1; }
drained() { [ -e "$DRAIN" ]; }
case "${1:-}" in
  drain)  touch "$DRAIN"; [ -e "$B/stage1" ] && "${CTL[@]}" drain "$B" > /dev/null 2>&1
          echo "drain requested; the runner logs R5G_DRAINED when the trainer has stopped"; exit 0 ;;
  status) tail -n 6 "$L" 2>/dev/null; [ -e "$B/stage1" ] && "${CTL[@]}" status "$B" 2>&1 | tail -n 3; exit 0 ;;
  "")     ;;
  *)      sed -n 2,13p "$0"; exit 2 ;;
esac
rm -f "$DRAIN"; CHILD=""
trap 'say "R5G_DRAIN_REQUESTED by signal"; touch "$DRAIN"; [ -e "$B/stage1" ] && "${CTL[@]}" drain "$B" > /dev/null 2>&1' TERM INT
cd "$OMK" || die "no tree $OMK"
[ -s "$INIT" ] || die "no $INIT"
grep -aq "QAD_DONE" "$BL" 2>/dev/null && { say "R5G_SKIP already finished ($(grep -a QAD_DONE "$BL" | tail -n 1 | cut -c1-120))"; exit 0; }
say "R5G_START tree $(cat "$OMK/COMMIT" 2>/dev/null || echo "?") n_train $N_TRAIN n_eval $N_EVAL init $INIT"
f=$(df -BG --output=avail "$V" | tail -n 1 | tr -dc '0-9'); [ "$f" -ge "$FLOOR" ] || die "/mnt/sdc ${f}G free < ${FLOOR}G"
t0=$SECONDS
until m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) && ! echo "$m" | awk '$1 > 1024 {b=1} END {exit !b}'; do
  drained && { say "R5G_DRAINED waiting for the GPUs"; exit 0; }
  [ $((SECONDS - t0)) -ge "$T_GPU" ] && die "GPUs not free after ${T_GPU}s ($m)"; sleep $POLL; done
OFF=$(stat -c %s "$BL" 2>/dev/null || echo 0)
say "R5G_TRAIN_START $B$([ -e "$B/stage1/last.pt" ] && echo ' RESUME from last.pt') classes routed_experts,shared_experts,attention,linear_attn,hyper_conn,small_proj,embedding,lm_head,mtp"
env OUT="$B" LOG="$BL" WANDB_NAME=q4tern_v3_run5g_warm_gguf \
  TRAIN_EXTRA="--train-classes routed_experts,shared_experts,attention,linear_attn,hyper_conn,small_proj,embedding,lm_head,mtp --init-from-gguf $INIT" \
  bash "$R/run.sh" train < /dev/null >> "$BL" 2>&1 &
CHILD=$!
while kill -0 "$CHILD" 2>/dev/null; do drained && "${CTL[@]}" drain "$B" > /dev/null 2>&1; sleep $POLL; done
wait "$CHILD"; RC=$?
new=$(tail -c +$((OFF + 1)) "$BL")
if echo "$new" | grep -aq QAD_DONE; then say "R5G_DONE $(echo "$new" | grep -a QAD_DONE | tail -n 1 | cut -c1-160)"
elif echo "$new" | grep -aq "PAUSED at step"; then say "R5G_DRAINED $(echo "$new" | grep -a "PAUSED at step" | tail -n 1 | grep -o 'step [0-9]*') (rerun resumes)"
else die "trainer rc $RC without QAD_DONE/PAUSED ($(echo "$new" | grep -a "Error\|Traceback\|SystemExit" | tail -n 1 | cut -c1-200))"; fi
