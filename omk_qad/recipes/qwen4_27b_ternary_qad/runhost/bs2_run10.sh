#!/usr/bin/env bash
# bm-935 RUN 10 (owner 2026-12-29 20:46 CET "Train indexer and output layer as well. Ngram frozen. ... learning rates
# can't be the same for all"; 2026-12-30 09:08 CET "1, same evals as run9 at 200 until 800 then every 600").
# Run 9's corpus, windows, teacher cache, seeds (seeds_run9_seqa), schedule (7,109 steps, lr 8.65e-6, warm-up 100) and
# eval set (442 cache windows per family + IFEval; init eval; every 200 to 800, then every 600, + the last), with EVERY
# class that needs training trained at its export format: only the embedding is frozen (and the n-gram table, which is
# a host table outside the parameters). Per-format rates from the bm-935 LR test (arm LS, step 200 KL 0.2074 vs run 9
# 0.2130; 1.0x arm LD 0.2133, 0.1x LA / 0.03x LB worse): latent lr x Q6_K 0.3, Q8_0 0.1, F32 0.3, F16 0.3 (ternary
# experts x1); fp params AdamW at a relative step 6e-5 (--fp-lr-scale rms). Indexer trained by its attention-
# distribution loss (--indexer-loss 1). Before training the runner checks the TRAINABLE census: anything frozen
# besides the embedding drains the run.
#   bs2_run10.sh          run / resume (the trainer resumes from last.pt)
#   bs2_run10.sh drain    the trainer checkpoints at its next step and exits; rerun = resume. SIGTERM = drain.
#   bs2_run10.sh status
# Markers R10_* in $V/run10_runner.log; trainer log $V/run10.train.log. Claims (bs2/gpu0 + gpu1) are the operator's.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); R=$(dirname "$HERE")
export OMK=${OMK:-$(cd "$R/../../.." && pwd)}
Q=/mnt/sdc/ml/qwen4; V=$Q/ternary_v2; SEEDS=$V/seeds_run9_seqa
W=$V/windows_run9_16384; C=$V/cache_run9; B=$V/run10; BL=$V/run10.train.log; L=$V/run10_runner.log; DRAIN=$V/run10.drain
LR=8.65e-6
export RUN=$V CORPUS=$Q/corpus_27b_run9 WINDOWS=$W CACHE=$C LAYOUT=$V/layout/layout_v2_experts_ptq1_mtp.pt
export TABLE=$V/ple_table/Qwen4-27B-A3B-Coder.ple_q2_0.raw CACHE_EPOCHS=2 OMK_DRAIN_FILE=$DRAIN OMK_QAD_TERNARY_FUSED=1
CTL=(env PYTHONPATH="$OMK" /mnt/sdc/envs/omk-modelopt-q4/bin/python -m omk_qad.runctl)
POLL=30; FLOOR=${R10_FLOOR_G:-140}
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$L"; }
die() { say "R10_FAIL $*"; exit 1; }
drained() { [ -e "$DRAIN" ]; }
case "${1:-}" in
  drain)  touch "$DRAIN"; [ -e "$B/stage1" ] && "${CTL[@]}" drain "$B" > /dev/null 2>&1
          echo "drain requested; the runner logs R10_DRAINED when the trainer has stopped"; exit 0 ;;
  status) tail -n 6 "$L" 2>/dev/null; grep -a "^EVAL\|^step " "$BL" 2>/dev/null | tail -n 2 | cut -c1-200; exit 0 ;;
  "")     ;;
  *)      sed -n 2,16p "$0"; exit 2 ;;
esac
rm -f "$DRAIN"
trap 'say "R10_DRAIN_REQUESTED by signal"; touch "$DRAIN"; [ -e "$B/stage1" ] && "${CTL[@]}" drain "$B" > /dev/null 2>&1' TERM INT
cd "$OMK" || die "no tree $OMK"
grep -aq "STAGE_DONE" "$BL" 2>/dev/null && { say "R10_SKIP already finished"; exit 0; }
[ "$(find "$SEEDS" -maxdepth 1 -name 'layer_*.pt' | wc -l)" -ge 40 ] || die "$SEEDS holds < 40 seed files"
grep -q "W9_DONE" "$W/build.log" && [ -s "$W/mix.json" ] || die "no run-9 windows ($W)"
python3 -c "import json,sys; m=json.load(open('$W/mix.json')); sys.exit(1 if m['row_mismatch'] else 0)" || die "mix.json row mismatch"
N_TRAIN=$(wc -l < "$W/train.roles.jsonl"); N_EVAL=$(wc -l < "$W/eval.roles.jsonl"); export N_TRAIN N_EVAL
say "R10_START tree $(cat "$OMK/COMMIT" 2>/dev/null || echo "?") n_train $N_TRAIN n_eval $N_EVAL lr $LR sha $(python3 -c "import json;print(json.load(open('$W/mix.json'))['sha256']['train'][:12])")"
waitdisk() { local t0=$SECONDS f; until f=$(df -BG --output=avail "$V" | tail -n 1 | tr -dc '0-9') && [ "$f" -ge "$1" ]; do
    drained && { say "R10_DRAINED waiting for disk"; exit 0; }
    [ $((SECONDS - t0)) -lt 60 ] && say "R10_WAIT_DISK ${f}G free < $1G"
    [ $((SECONDS - t0)) -ge 43200 ] && die "disk below $1G for 12 h"; sleep 120; done; }
gpusfree() { local t0=$SECONDS m; until m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) && ! echo "$m" | awk '$1 > 1024 {b=1} END {exit !b}'; do
    drained && { say "R10_DRAINED waiting for the GPUs"; exit 0; }
    [ $((SECONDS - t0)) -ge 3600 ] && die "GPUs not free after 1 h ($m)"; sleep $POLL; done; }
grep -q '"identity"' "$C/cache.json" 2>/dev/null || die "no run-9 teacher cache ($C)"
[ -s "$C/evalset_ifeval.pt" ] || die "no IFEval held-out set ($C/evalset_ifeval.pt)"
CLS=routed_experts,shared_experts,attention,linear_attn,hyper_conn,small_proj,lm_head,mtp,router,vectors,other,ple,indexer
census() { python3 -c "
import json,sys
for l in open('$BL',errors='ignore'):
    if l.startswith('TRAINABLE '):
        d=json.loads(l[10:]); fr={k:v['frozen'][1] for k,v in d['by_class'].items() if v['frozen'][1]}
        tr={k:v['train'][1] for k,v in d['by_class'].items() if v['train'][1]}
        print('frozen', fr, '| trained', tr); sys.exit(0 if set(fr)=={'embedding'} else 1)
sys.exit(2)"; }
# 2. train
waitdisk "$FLOOR"; gpusfree
OFF=$(stat -c %s "$BL" 2>/dev/null || echo 0)
LRS=Q6_K=0.3,Q8_0=0.1,F32=0.3,F16=0.3; FPLR=6e-5
say "R10_TRAIN_START $B$([ -e "$B/stage1/last.pt" ] && echo ' RESUME from last.pt') steps $N_TRAIN lr $LR lr-by-type $LRS fp-lr $FPLR (rms) indexer-loss 1 classes $CLS"
env OUT="$B" LOG="$BL" WANDB_NAME=q4tern_run10 \
  TRAIN_EXTRA="--train-classes $CLS --init-latents $SEEDS --lr $LR --lr-by-type $LRS --fp-lr $FPLR --fp-lr-scale rms --indexer-loss 1 --eval-set ifeval --eval-every-after 800:600" \
  bash "$R/run.sh" train < /dev/null >> "$BL" 2>&1 &
CHILD=$!
CEN=0
while kill -0 "$CHILD" 2>/dev/null; do
  drained && "${CTL[@]}" drain "$B" > /dev/null 2>&1
  if [ $CEN = 0 ] && tail -c +$((OFF + 1)) "$BL" | grep -aq '^TRAINABLE '; then
    out=$(census); rc=$?
    if [ $rc = 1 ]; then say "R10_FAIL census: something besides the embedding is frozen: $out; draining"; touch "$DRAIN"; "${CTL[@]}" drain "$B" > /dev/null 2>&1
    elif [ $rc = 0 ]; then CEN=1; say "R10_CENSUS_OK $out"; say "R10_LR_BY_TYPE $(grep -a '^LR_BY_TYPE' "$BL" | tail -n 1 | cut -c1-600)"; fi
  fi
  sleep $POLL; done
wait "$CHILD"; RC=$?
new=$(tail -c +$((OFF + 1)) "$BL")
if echo "$new" | grep -aq STAGE_DONE; then say "R10_DONE $(echo "$new" | grep -a '^EVAL' | tail -n 1 | cut -c1-200)"
elif echo "$new" | grep -aq "PAUSED at step"; then say "R10_DRAINED $(echo "$new" | grep -a "PAUSED at step" | tail -n 1 | grep -o 'step [0-9]*') (rerun resumes)"
else die "trainer rc $RC ($(echo "$new" | grep -a "Error\|Traceback\|SystemExit" | tail -n 1 | cut -c1-200))"; fi
