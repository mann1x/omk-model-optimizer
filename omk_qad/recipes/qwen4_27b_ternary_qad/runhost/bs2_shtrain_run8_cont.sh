#!/usr/bin/env bash
# bm-926 run8 CONTINUATION (owner 2026-12-22 12:57 CET "if confirmed, drop run7 and continue run8"; confirmed: run8 s400
# KL 0.2572 vs run3 0.2546, run7 0.2735): resume run8 from last.pt (step 400) to the end of its 2-epoch schedule (5318),
# same args minus --stop-at (a runtime arg). Done = STAGE_DONE (final.pt), not the stop-at's QAD_DONE.
# bm-926 run8 = DIAGNOSTIC (owner 2026-12-22 09:31 CET "for bs2 short test and then give it to opencoti"): run7 exactly
# (code, BF16 seeds seqa_full, corpus/windows/cache, lr 1e-5, 2-epoch schedule, Q2_0 table, fused PTQ1_0) but attention +
# linear_attn FROZEN (trained: routed_experts + mtp, like run3) and (schedule unchanged). Question: does
# training attention cause run7's KL gap to run3? Compare EVAL s200/s400 with run7 0.2741/0.2735 and run3 0.2666/0.2546.
# Not the final recipe (owner: attention must be trained). Run dir $V/run8.
# bm-926 ternary "v3b" FROM BF16 (owner 2026-12-21 19:06 CET: "stop v3, doesnt make sense. re-start like v2 from bf16,
# bm-926 v3c (owner 2026-12-21 23:04 CET "Why training the embeddings? ... train at protected quantization what must be
# trained and keep frozen at the quantization level of the export. Attention and linear attention must be trained."):
# run6 with the trained set cut to routed_experts (PTQ1_0) + attention + linear_attn + mtp, each in its export format;
# embedding, lm_head, shared_experts, hyper_conn, small_proj, router, n-gram (Q2_0) FROZEN at their export quant.
# not from the ternary"): same step 0 as run3/v2 — sequential K-FAC seeds $V/seeds_seqa_full over the BF16 model, run3's
# corpus/windows/cache, 2 epochs — with today's owner format rules: EVERY quantized tensor TRAINS in its export type
# (routed PTQ1_0, shared experts / hyper-connection / ssm_alpha,beta Q8_0, attention / linear attention / embedding /
# lm_head Q6_K, MTP head), frozen only the n-gram (held at the Q2_0 table that ships, ple_q2_0.raw) and the exact
# F32/F16 tensors. Export: NO --small-float. Run dir $V/run7 (run3/run4/run7 untouched).
#
#   bs2_shtrain_run7_bf16.sh          run / resume (run7 resumes from last.pt)
#   bs2_shtrain_run7_bf16.sh drain    the trainer checkpoints at its next step and exits; rerun = resume. SIGTERM = drain.
#   bs2_shtrain_run7_bf16.sh status
# Waits (bounded): both GPUs < 1 GiB, /mnt/sdc >= 130 GB free. Claims (bs2/gpu0 + gpu1) are the operator's.
# Log lines R8_*, log $V/run7_runner.log; trainer log $V/run7.train.log.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); R=$(dirname "$HERE")
export OMK=${OMK:-$(cd "$R/../../.." && pwd)}
Q=/mnt/sdc/ml/qwen4; V=$Q/ternary_v2; PY=/mnt/sdc/envs/omk-modelopt-q4/bin/python
SEEDS=$V/seeds_seqa_full; B=$V/run8; BL=$V/run8.train.log; L=$V/run8_runner.log; DRAIN=$V/run8.drain
W=$V/windows_27b_razor_16384
export RUN=$V CORPUS=$Q/corpus_27b_razor WINDOWS=$W CACHE=$V/cache_27b_razor LAYOUT=$V/layout/layout_v2_experts_ptq1_mtp.pt
export TABLE=$V/ple_table/Qwen4-27B-A3B-Coder.ple_q2_0.raw CACHE_EPOCHS=2 OMK_DRAIN_FILE=$DRAIN
export OMK_QAD_TERNARY_FUSED=1   # 5b6a706cb fused PTQ1_0 encode/unfold, bit-identical to the bm-930 path (owner 12:47 CET)
N_TRAIN=$(wc -l < "$W/train.roles.jsonl" 2>/dev/null || echo 0); N_EVAL=$(wc -l < "$W/eval.roles.jsonl" 2>/dev/null || echo 0)
export N_TRAIN N_EVAL
CTL=(env PYTHONPATH="$OMK" "$PY" -m omk_qad.runctl)
POLL=30; T_GPU=${R8_WAIT_GPU_S:-21600}; FLOOR=${R8_DISK_FLOOR_G:-130}
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$L"; }
die() { say "R8_FAIL $*"; exit 1; }
drained() { [ -e "$DRAIN" ]; }
case "${1:-}" in
  drain)  touch "$DRAIN"; [ -e "$B/stage1" ] && "${CTL[@]}" drain "$B" > /dev/null 2>&1
          echo "drain requested; the runner logs R8_DRAINED when the trainer has stopped"; exit 0 ;;
  status) tail -n 6 "$L" 2>/dev/null; [ -e "$B/stage1" ] && "${CTL[@]}" status "$B" 2>&1 | tail -n 3; exit 0 ;;
  "")     ;;
  *)      sed -n 2,13p "$0"; exit 2 ;;
esac
rm -f "$DRAIN"; CHILD=""
trap 'say "R8_DRAIN_REQUESTED by signal"; touch "$DRAIN"; [ -e "$B/stage1" ] && "${CTL[@]}" drain "$B" > /dev/null 2>&1' TERM INT
cd "$OMK" || die "no tree $OMK"
[ "$(find "$SEEDS" -maxdepth 1 -name 'layer_*.pt' | wc -l)" -ge 40 ] || die "$SEEDS holds < 40 seed files"
grep -aq "STAGE_DONE" "$BL" 2>/dev/null && { say "R8_SKIP already finished ($(grep -a STAGE_DONE "$BL" | tail -n 1 | cut -c1-120))"; exit 0; }
say "R8_START tree $(cat "$OMK/COMMIT" 2>/dev/null || echo "?") n_train $N_TRAIN n_eval $N_EVAL seeds $SEEDS"
f=$(df -BG --output=avail "$V" | tail -n 1 | tr -dc '0-9'); [ "$f" -ge "$FLOOR" ] || die "/mnt/sdc ${f}G free < ${FLOOR}G"
t0=$SECONDS
until m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) && ! echo "$m" | awk '$1 > 1024 {b=1} END {exit !b}'; do
  drained && { say "R8_DRAINED waiting for the GPUs"; exit 0; }
  [ $((SECONDS - t0)) -ge "$T_GPU" ] && die "GPUs not free after ${T_GPU}s ($m)"; sleep $POLL; done
OFF=$(stat -c %s "$BL" 2>/dev/null || echo 0)
say "R8_TRAIN_START $B$([ -e "$B/stage1/last.pt" ] && echo ' RESUME from last.pt') classes routed_experts,mtp (continuation to 5318)"
env OUT="$B" LOG="$BL" WANDB_NAME=q4tern_v3d_run8_noattn \
  TRAIN_EXTRA="--train-classes routed_experts,mtp --init-latents $SEEDS" \
  bash "$R/run.sh" train < /dev/null >> "$BL" 2>&1 &
CHILD=$!
while kill -0 "$CHILD" 2>/dev/null; do drained && "${CTL[@]}" drain "$B" > /dev/null 2>&1; sleep $POLL; done
wait "$CHILD"; RC=$?
new=$(tail -c +$((OFF + 1)) "$BL")
if echo "$new" | grep -aq STAGE_DONE; then say "R8_DONE $(echo "$new" | grep -a STAGE_DONE | tail -n 1 | cut -c1-160)"
elif echo "$new" | grep -aq "PAUSED at step"; then say "R8_DRAINED $(echo "$new" | grep -a "PAUSED at step" | tail -n 1 | grep -o 'step [0-9]*') (rerun resumes)"
else die "trainer rc $RC without QAD_DONE/PAUSED ($(echo "$new" | grep -a "Error\|Traceback\|SystemExit" | tail -n 1 | cut -c1-200))"; fi
