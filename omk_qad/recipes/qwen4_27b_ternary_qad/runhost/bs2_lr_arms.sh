#!/usr/bin/env bash
# bm-935 routed-expert LEARNING-RATE CALIBRATION (owner 2027-01-01 15:37 CET "find the right learning rate for the routed
# experts ... make sure the learning rates actually improve instead of regressing compared to bf16 and that the
# ternary weights are moved"; go 22:40 CET). Short arms from the exact-polished seeds (seeds_run9_polish,
# bs2_seed_polish.sh), run 10's recipe unchanged except the ternary experts' rate:
#   every class that needs training is trained (only the embedding frozen; census checked, anything else frozen
#   drains the arm), run-9 corpus / windows / teacher cache / schedule (7,109 steps, lr 8.65e-6, warm-up 100) stopped
#   at step 200 (--stop-at, schedule unchanged), --lr-by-type Q6_K 0.3 / Q8_0 0.1 / F32 0.3 / F16 0.3 (run 10),
#   fp params AdamW 6e-5 relative, indexer loss 1; PTQ1_0 (routed + MTP experts) multiplier = the arm's:
#     A1 x1 (8.65e-6 = run 10), A4 x4 (3.46e-5), A16 x16 (1.38e-4), A64 x64 (5.54e-4)
#   (ARMS env overrides, "NAME:MULT[:extra trainer flags]", e.g. the momentum arm "M16:16:--beta1 0.9").
#   SCALE-ONLY arms (owner 2027-01-02 08:11 "yes"): an arm named S<...> trains the routed experts of the 40 layers with
#   --ternary-scale-only (their trits stay the polished seed's, only the per-128-group scales train; the MTP head's
#   experts are not seeded and train normally). Gates: the trainer logs TERNARY_SCALE_ONLY 80 latents (its exact
#   trit x scale check passed) and tern_moved.py finds exactly 0 flipped trits at every layer, else LRA_FAIL.
#   e.g. ARMS="A1:1 S4:4 S16:16 S64:64" (A1 listed so the done arm is skipped and no second step-0 eval runs).
#   ARM_EXTRA="--beta1 0.9 --state-dtype bf16 --state-device cpu" adds flags with spaces to every arm of this launch;
#   KEEP_CKPT=1 keeps the step-200 checkpoint (and its momentum) for a trit analysis.
#   INTERIOR-SEED arms (owner 2027-01-02 15:06 "go 1"): SEEDS=$V/seeds_run9_interior (bs2_interior_seed.sh: the polished
#   seed's exact trits + scales, every weight at its continuous position instead of the cell centre 0 / ±d, where no
#   step could move a trit), e.g. SEEDS=... ARMS="A1:1 I16:16". Same served model at step 0 (kfac_round verified the
#   payload byte for byte), so the A1-first step-0 eval stands; trits moved are counted against these seeds.
# Per arm, measured against BF16 and the seed:
#   1. held-out KL / top-1 at step 200 (the run-9 eval set + IFEval); the FIRST arm also evals step 0 = the seed
#   2. trits moved vs the seed per layer / stem (diag935/tern_moved.py on the step-200 checkpoint)
#   3. per-layer LOCAL error (each MoE block fed BF16's own input, 6 sequences, both GPUs: diag935/run_local_arm.sh),
#      compared with the seed and runs 9/10 (diag935/compare_local.py)
#   then the checkpoint is deleted (one arm's checkpoint at a time on /mnt/sdc).
#   bs2_lr_arms.sh          run / resume (a finished arm is skipped; an arm is redone from step 0)
#   bs2_lr_arms.sh drain    stop after the running step (the arm restarts on the next launch)
# Markers LRA_* in $V/lrarms/runner.log. Claims (bs2/gpu0 + gpu1) are the operator's.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); R=$(dirname "$HERE")
export OMK=${OMK:-$(cd "$R/../../.." && pwd)}
Q=/mnt/sdc/ml/qwen4; V=$Q/ternary_v2; SEEDS=${SEEDS:-$V/seeds_run9_polish}; A_DIR=$V/lrarms; D=$V/diag935
W=$V/windows_run9_16384; C=$V/cache_run9; L=$A_DIR/runner.log; DRAIN=$A_DIR/drain
PY=/mnt/sdc/envs/omk-modelopt-q4/bin/python
CLS=routed_experts,shared_experts,attention,linear_attn,hyper_conn,small_proj,lm_head,mtp,router,vectors,other,ple,indexer
ARMS=${ARMS:-A1:1 A4:4 A16:16 A64:64}
FLOOR=${LRA_FLOOR_G:-75}
mkdir -p "$A_DIR"
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$L"; }
die() { say "LRA_FAIL $*"; exit 1; }
case "${1:-}" in
  drain) touch "$DRAIN"; for o in "$A_DIR"/*/; do [ -e "$o/stage1" ] && env PYTHONPATH="$OMK" "$PY" -m omk_qad.runctl drain "$o" > /dev/null 2>&1; done
         echo "drain requested"; exit 0 ;;
  "") ;;
  *) sed -n 2,24p "$0"; exit 2 ;;
esac
rm -f "$DRAIN"
export RUN=$V CORPUS=$Q/corpus_27b_run9 WINDOWS=$W CACHE=$C LAYOUT=$V/layout/layout_v2_experts_ptq1_mtp.pt
export TABLE=$V/ple_table/Qwen4-27B-A3B-Coder.ple_q2_0.raw CACHE_EPOCHS=2 OMK_QAD_TERNARY_FUSED=1 OMK_DRAIN_FILE=$DRAIN
N_TRAIN=$(wc -l < "$W/train.roles.jsonl"); N_EVAL=$(wc -l < "$W/eval.roles.jsonl"); export N_TRAIN N_EVAL
eval "$(grep -m1 '^export WANDB_API_KEY=' ~/.bashrc 2>/dev/null)"
[ "$(find "$SEEDS" -maxdepth 1 -name 'layer_*.done.json' | wc -l)" -ge 40 ] || die "$SEEDS: < 40 done layers"
cd "$OMK" || die "no tree $OMK"
say "LRA_START tree $(cat "$OMK/COMMIT" 2>/dev/null || echo "?") arms $ARMS seeds $SEEDS"
ev() {  # tag -> "klk top1" of an EVAL line of log $1
  python3 -c "
import json,sys
d=None
for l in open('$1',errors='ignore'):
    if l.startswith('EVAL ') and '\"tag\": \"$2\"' in l: d=json.loads(l[5:])
print('%.4f %.4f' % (d['klk'], d['top1']) if d else 'nan nan')"; }
census_ok() { python3 -c "
import json,sys
for l in open('$1',errors='ignore'):
    if l.startswith('TRAINABLE '):
        d=json.loads(l[10:]); fr={k:v['frozen'][1] for k,v in d['by_class'].items() if v['frozen'][1]}
        tr={k:v['train'][1] for k,v in d['by_class'].items() if v['train'][1]}
        print('frozen', fr, '| trained', tr); sys.exit(0 if set(fr)=={'embedding'} else 1)
sys.exit(2)"; }
gpusfree() { local t0=$SECONDS m; until m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) && ! echo "$m" | awk '$1 > 1024 {b=1} END {exit !b}'; do
    [ -e "$DRAIN" ] && { say "LRA_DRAINED waiting for the GPUs"; exit 0; }
    [ $((SECONDS - t0)) -ge 3600 ] && die "GPUs not free after 1 h ($m)"; sleep 30; done; }
first=1
for spec in $ARMS; do
  A=${spec%%:*}; rest=${spec#*:}; MULT=${rest%%:*}; EXTRA=""; [ "$rest" != "$MULT" ] && EXTRA=${rest#*:}
  [ -n "${ARM_EXTRA:-}" ] && EXTRA="$EXTRA $ARM_EXTRA"  # trainer flags with spaces (ARMS splits on them)
  SO=0; [ "${A#S}" != "$A" ] && { SO=1; EXTRA="--ternary-scale-only ^model\\.layers\\.[0-9]+\\.mlp\\.experts\\. $EXTRA"; }
  OUT=$A_DIR/$A; BL=$A_DIR/$A.train.log; CK=$OUT/stage1/last.pt
  [ -e "$DRAIN" ] && { say "LRA_DRAINED before $A"; exit 0; }
  if [ -e "$A_DIR/$A.DONE" ]; then say "LRA_SKIP $A done ($(cat "$A_DIR/$A.DONE"))"; first=0; continue; fi
  # 1. train 200 steps (a partial arm is redone from step 0: no resume across a changed tree)
  if ! grep -aq '"tag": "step200"' "$BL" 2>/dev/null; then
    rm -rf -- "$OUT"
    f=$(df -BG --output=avail /mnt/sdc | tail -n 1 | tr -dc 0-9); [ "$f" -ge "$FLOOR" ] || die "disk ${f}G < ${FLOOR}G before $A"
    gpusfree
    LRS="PTQ1_0=$MULT,Q6_K=0.3,Q8_0=0.1,F32=0.3,F16=0.3"
    INIT=--skip-init-eval; [ $first = 1 ] && INIT=""
    say "LRA_ARM_START $A lr-by-type $LRS ${EXTRA:+extra $EXTRA }${INIT:-(+ step-0 eval of the seed)}"
    env OUT="$OUT" LOG="$BL" WANDB_NAME="q4tern_lrarm_$A" \
      TRAIN_EXTRA="--train-classes $CLS --init-latents $SEEDS --lr 8.65e-6 --lr-by-type $LRS --fp-lr 6e-5 --fp-lr-scale rms --indexer-loss 1 --eval-set ifeval --stop-at 200 --save-every 100000 --save-minutes 100000 --snapshot-every 0 $INIT $EXTRA" \
      bash "$R/run.sh" train < /dev/null >> "$BL" 2>&1 &
    P=$!; ok=0
    while kill -0 $P 2>/dev/null; do
      [ -e "$DRAIN" ] && env PYTHONPATH="$OMK" "$PY" -m omk_qad.runctl drain "$OUT" > /dev/null 2>&1
      if [ $ok = 0 ] && grep -aq '^TRAINABLE ' "$BL"; then
        out=$(census_ok "$BL"); rc=$?
        if [ $rc = 1 ]; then say "LRA_FAIL $A census: something besides the embedding is frozen: $out; draining"
          env PYTHONPATH="$OMK" "$PY" -m omk_qad.runctl drain "$OUT" > /dev/null 2>&1; wait $P; exit 1; fi
        [ $rc = 0 ] && { ok=1; say "LRA_CENSUS_OK $A $out"; say "LRA_LR_BY_TYPE $A $(grep -a -m1 '^LR_BY_TYPE' "$BL" | cut -c1-700)"; }
      fi
      sleep 30; done
    wait $P
    [ -e "$DRAIN" ] && { say "LRA_DRAINED in $A"; exit 0; }
    grep -aq '"tag": "step200"' "$BL" || die "$A: no step-200 eval (log $BL)"
  fi
  [ -s "$CK" ] || die "$A: no checkpoint $CK"
  [ $first = 1 ] && say "LRA_SEED_EVAL klk/top1 $(ev "$BL" init)"
  say "LRA_EVAL $A step200 klk/top1 $(ev "$BL" step200)"
  # 2. trits moved (CPU) + 3. local test (both GPUs) in parallel
  ( "$PY" "$D/tern_moved.py" "$CK" "$SEEDS" "$A_DIR/$A.moved.json" "$OMK" > "$A_DIR/$A.moved.log" 2>&1; echo "rc $?" >> "$A_DIR/$A.moved.log" ) &
  PM=$!
  ids=("$D"/ids/*.ids)
  ( M=$A CKPT=$CK GPU=0 bash "$D/run_local_arm.sh" "${ids[@]:0:3}" ) & P0=$!
  ( M=$A CKPT=$CK GPU=1 bash "$D/run_local_arm.sh" "${ids[@]:3:3}" ) & P1=$!
  wait $P0; r0=$?; wait $P1; r1=$?; wait $PM
  [ $r0 = 0 ] && [ $r1 = 0 ] || die "$A: local test failed ($r0/$r1, $D/local.log)"
  grep -q "^rc 0" "$A_DIR/$A.moved.log" || die "$A: tern_moved failed ($A_DIR/$A.moved.log)"
  # the seed's dump (polish) + this arm's; older references live in diag935/local_error.txt (dumps deleted)
  cmp_args=()
  for n in ptq polish $(for o in $ARMS; do echo "${o%%:*}"; done) run10; do
    [ -d "$D/local/$n" ] && cmp_args+=("$n=$D/local/$n"); done
  "$PY" "$D/compare_local.py" "$D/local/teacher" "$D/ids" "${cmp_args[@]}" > "$A_DIR/local_error.txt" 2>&1
  say "LRA_MOVED $A $(grep '^MEAN' "$A_DIR/$A.moved.log" | cut -c1-400)"
  if [ $SO = 1 ]; then  # scale-only: the trainer's exact check ran on all 80 seeded latents, and no trit moved
    grep -aq '^TERNARY_SCALE_ONLY 80 latents checked exactly' "$BL" || die "$A: no TERNARY_SCALE_ONLY 80 line in $BL"
    nf=$(python3 -c "import json;d=json.load(open('$A_DIR/$A.moved.json'))['layers'];print(sum(1 for v in d.values() for s in v.values() if s['flip']!=0))")
    [ "$nf" = 0 ] || die "$A: scale-only arm flipped trits in $nf layer/stem cells ($A_DIR/$A.moved.log)"
    say "LRA_SCALE_ONLY_OK $A 0 flipped trits in 120 layer/stem cells; $(grep -a '^TERNARY_SCALE_ONLY' "$BL" | head -1 | cut -c1-160)"
  fi
  say "LRA_LOCAL $A $(grep -E '^MEAN L11-35' "$A_DIR/local_error.txt" | cut -c1-500)"
  # owner 2027-01-02 00:52 CET "if the test is done and the output is not needed, delete it": the arm's table is kept
  # ($A_DIR/local_error.$A.txt), its 17 GB per-layer dump and its checkpoint are not
  cp -f "$A_DIR/local_error.txt" "$A_DIR/local_error.$A.txt"
  rm -rf -- "${D:?}/local/$A"
  [ -n "${KEEP_CKPT:-}" ] || rm -f -- "$CK" "$OUT/stage1/last.json"  # KEEP_CKPT=1: kept for a trit analysis
  echo "step200 $(ev "$BL" step200) moved $(python3 -c "import json;m=json.load(open('$A_DIR/$A.moved.json'))['mean'];print(' '.join(f'{k} {v[\"flip\"]:.4f}' for k,v in m.items()))")" > "$A_DIR/$A.DONE"
  say "LRA_ARM_DONE $A $(cat "$A_DIR/$A.DONE")"
  first=0
done
say "LRA_DONE"
