#!/bin/bash
# bm-935 (owner 2027-01-02 13:46 CET): "make a test run to verify these conditions. I want to see real and certified
# improvements in long thinking from the start to the step 200 before doing anything else."
#
# One arm from the polished seeds (seeds_run9_polish), run 10's recipe: every class but the embedding trained at its
# export format, per-format lr (routed PTQ1_0 x MULT, Q6_K 0.3, Q8_0 0.1, F32/F16 0.3), fp AdamW 6e-5 rms, indexer
# loss, run-9 windows/cache/schedule, stopped at step 200. Measured, step 0 (the seed) vs step 200:
#   1. held-out teacher-forced eval (all families, incl. the long-reasoning lcb / cp / math windows)      -> EVAL lines
#   2. routed-expert trits moved from the seed, per layer/stem (diag935/tern_moved.py)                   -> LT_MOVED
#   3. per-layer degradation vs BF16 on 6 long LCB reasoning sequences: routed MoE, shared expert, router
#      overlap, each block fed BF16's own input (diag935/run_local_arm.sh + compare_local.py)             -> LT_LOCAL
#   4. LONG THINKING, free-running: both models exported to PTQ1_0 GGUF, AIME 100 (aime_100_qwen_128k, greedy,
#      49,152 thinking tokens) on the opencoti engine, one GPU each, paired per problem: McNemar exact p,
#      solved both / only s0 / only s200, thinking length, budget hits                                 -> LT_AIME
# Outputs not needed after the table (checkpoint, GGUFs, per-layer dump) are deleted (owner 2027-01-02 00:52 CET).
#   bs2_longthink_test.sh          run (resumable: each finished stage is skipped)
#   bs2_longthink_test.sh drain    stop the trainer after the running step / the evals after the running bench
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); R=$(dirname "$HERE")
export OMK=${OMK:-$(cd "$R/../../.." && pwd)}
Q=/mnt/sdc/ml/qwen4; V=$Q/ternary_v2; SEEDS=$V/seeds_run9_polish; T=$V/ltest; D=$V/diag935; EV=$Q/evals
W=$V/windows_run9_16384; C=$V/cache_run9; L=$T/runner.log; DRAIN=$T/drain
PY=/mnt/sdc/envs/omk-modelopt-q4/bin/python
CLS=routed_experts,shared_experts,attention,linear_attn,hyper_conn,small_proj,lm_head,mtp,router,vectors,other,ple,indexer
A=${ARM:-T16}; MULT=${MULT:-16}; EXTRA=${EXTRA:-}
LRS="PTQ1_0=$MULT,Q6_K=0.3,Q8_0=0.1,F32=0.3,F16=0.3"
BENCH=aime_100_qwen_128k
FLOOR=${LT_FLOOR_G:-120}
mkdir -p "$T"
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$L"; }
die() { say "LT_FAIL $*"; exit 1; }
case "${1:-}" in
  drain) touch "$DRAIN" "$EV/results/DRAIN"; [ -e "$T/$A/stage1" ] && env PYTHONPATH="$OMK" "$PY" -m omk_qad.runctl drain "$T/$A" > /dev/null 2>&1
         echo "drain requested"; exit 0 ;;
  "") ;;
  *) sed -n 2,19p "$0"; exit 2 ;;
esac
rm -f "$DRAIN" "$EV/results/DRAIN"
export RUN=$V CORPUS=$Q/corpus_27b_run9 WINDOWS=$W CACHE=$C LAYOUT=$V/layout/layout_v2_experts_ptq1_mtp.pt
export TABLE=$V/ple_table/Qwen4-27B-A3B-Coder.ple_q2_0.raw CACHE_EPOCHS=2 OMK_QAD_TERNARY_FUSED=1 OMK_DRAIN_FILE=$DRAIN
N_TRAIN=$(wc -l < "$W/train.roles.jsonl"); N_EVAL=$(wc -l < "$W/eval.roles.jsonl"); export N_TRAIN N_EVAL
eval "$(grep -m1 '^export WANDB_API_KEY=' ~/.bashrc 2>/dev/null)"
[ "$(find "$SEEDS" -maxdepth 1 -name 'layer_*.done.json' | wc -l)" -ge 40 ] || die "$SEEDS: < 40 done layers"
cd "$OMK" || die "no tree $OMK"
say "LT_START tree $(cat "$OMK/COMMIT" 2>/dev/null || echo "?") arm $A lr-by-type $LRS seeds $SEEDS ${EXTRA:+extra $EXTRA}"
OUT=$T/$A; BL=$T/$A.train.log; CK=$OUT/stage1/last.pt
G0=$T/lt_s0.gguf; G200=$T/lt_s200.gguf
ev() { python3 -c "
import json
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
# export: the recipe's CPU export (run.sh export) with the checkpoint, or the untrained seed (no --load, --init-latents)
export_gguf() {  # $1 ckpt|seed  $2 out.gguf
  local src=$1 g=$2 lg=$2.log
  if grep -q "^EXPORT_RC 0" "$lg" 2>/dev/null && [ -s "$g" ]; then say "LT_SKIP export $g"; return 0; fi
  rm -f -- "$g" "$g.export.json"
  if [ "$src" = seed ]; then
    env CUDA_DEVICE_ORDER=PCI_BUS_ID TMPDIR=/mnt/sdc/envs/tmp XDG_CACHE_HOME=/mnt/sdc/envs/xdg_cache HF_HUB_OFFLINE=1 \
      CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=20 OMK_GGML_THREADS=20 PYTHONPATH="$OMK" nice -n 10 taskset -c 16-31 \
      "$PY" -W ignore -m omk_qad.train --phase export --mode qad --model "$Q/release/Qwen4-27B-A3B-Coder" --layout "$LAYOUT" \
      --cache "$CACHE" --llama-cpp /mnt/sdc/ml/llama.cpp-b12386 --seq 16384 --topk 64 --mtp train \
      --imatrix "$CACHE/imatrix.gguf" --imatrix-convention msq --ternary-method top:86 --latent-dtype fp16 --export-only "" \
      --ple-table "$TABLE" --gate 0.1 --init-latents "$SEEDS" --device cpu --export-device cpu --gguf "$g" \
      --ternary-type PTQ1_0 --file-type PTQ1_0 --out "$g.export" > "$lg" 2>&1
  else
    bash "$R/run.sh" export "$src" "$g" PTQ1_0 > "$lg" 2>&1
  fi
  local rc=$?; echo "EXPORT_RC $rc" >> "$lg"
  [ $rc = 0 ] || die "export $src -> $g rc $rc ($lg)"
  grep -aq '"verify_failures": \[\]' "$g.export.json" && grep -aq '"type_mismatches": \[\]' "$g.export.json" \
    || die "export $g: verify_failures / type_mismatches not empty ($g.export.json)"
  say "LT_EXPORT $g $(du -h "$g" | cut -f1) verify_failures [] type_mismatches []"
}
f=$(df -BG --output=avail /mnt/sdc | tail -n 1 | tr -dc 0-9); [ "$f" -ge "$FLOOR" ] || die "disk ${f}G < ${FLOOR}G"

# 1. step-0 model (the seed) exported on the CPU while the arm trains on both GPUs
( export_gguf seed "$G0" ) & PX=$!

# 2. train 200 steps with the step-0 held-out eval (a partial arm is redone from step 0)
if ! grep -aq '"tag": "step200"' "$BL" 2>/dev/null; then
  rm -rf -- "$OUT"
  TRAIN_EXTRA="--train-classes $CLS --init-latents $SEEDS --lr 8.65e-6 --lr-by-type $LRS --fp-lr 6e-5 --fp-lr-scale rms --indexer-loss 1 --eval-set ifeval --stop-at 200 --save-every 100000 --save-minutes 100000 --snapshot-every 0 $EXTRA" \
    OUT=$OUT LOG=$BL WANDB_NAME=q4tern_lt_$A bash "$R/run.sh" train < /dev/null >> "$T/$A.runsh.log" 2>&1 &
  P=$!; ok=0
  while kill -0 $P 2>/dev/null; do
    [ -e "$DRAIN" ] && env PYTHONPATH="$OMK" "$PY" -m omk_qad.runctl drain "$OUT" > /dev/null 2>&1
    if [ $ok = 0 ] && grep -aq '^TRAINABLE ' "$BL"; then
      out=$(census_ok "$BL"); rc=$?
      if [ $rc = 1 ]; then say "LT_FAIL census: something besides the embedding is frozen: $out; draining"
        env PYTHONPATH="$OMK" "$PY" -m omk_qad.runctl drain "$OUT" > /dev/null 2>&1; wait $P; exit 1; fi
      [ $rc = 0 ] && { ok=1; say "LT_CENSUS_OK $out"; say "LT_LR_BY_TYPE $(grep -a -m1 '^LR_BY_TYPE' "$BL" | cut -c1-700)"; }
    fi
    sleep 30; done
  wait $P
  [ -e "$DRAIN" ] && { say "LT_DRAINED in training"; exit 0; }
  grep -aq '"tag": "step200"' "$BL" || die "no step-200 eval (log $BL)"
fi
[ -s "$CK" ] || die "no checkpoint $CK"
say "LT_EVAL step0 klk/top1 $(ev "$BL" init) | step200 $(ev "$BL" step200)"

# 3. trits moved (CPU) + per-layer degradation vs BF16 (both GPUs), as the LR arms
if [ ! -s "$T/$A.local_error.txt" ]; then
  ( "$PY" "$D/tern_moved.py" "$CK" "$SEEDS" "$T/$A.moved.json" "$OMK" > "$T/$A.moved.log" 2>&1; echo "rc $?" >> "$T/$A.moved.log" ) &
  PM=$!
  ids=("$D"/ids/*.ids)
  ( M=$A CKPT=$CK GPU=0 bash "$D/run_local_arm.sh" "${ids[@]:0:3}" ) & P0=$!
  ( M=$A CKPT=$CK GPU=1 bash "$D/run_local_arm.sh" "${ids[@]:3:3}" ) & P1=$!
  wait $P0; r0=$?; wait $P1; r1=$?; wait $PM
  [ $r0 = 0 ] && [ $r1 = 0 ] || die "local test failed ($r0/$r1, $D/local.log)"
  grep -q "^rc 0" "$T/$A.moved.log" || die "tern_moved failed ($T/$A.moved.log)"
  cmp_args=(); for n in ptq polish "$A" run10; do [ -d "$D/local/$n" ] && cmp_args+=("$n=$D/local/$n"); done
  "$PY" "$D/compare_local.py" "$D/local/teacher" "$D/ids" "${cmp_args[@]}" > "$T/$A.local_error.txt" 2>&1 || die "compare_local failed"
  rm -rf -- "${D:?}/local/$A"
fi
say "LT_MOVED $(grep '^MEAN' "$T/$A.moved.log" | cut -c1-400)"
say "LT_LOCAL $(grep -E '^MEAN L' "$T/$A.local_error.txt" | tr '\n' ' ' | cut -c1-900)"

# 4. step-200 model exported, then the checkpoint goes
wait $PX || die "step-0 export failed ($G0.log)"
export_gguf "$CK" "$G200"
rm -f -- "$CK" "$OUT/stage1/last.json"

# 5. AIME 100, long thinking (49,152 thinking tokens), s0 on GPU0 and s200 on GPU1 in parallel
( ON_BENCHES=' ' OFF_BENCHES=' ' ON2_BENCHES=' ' ON49_BENCHES=$BENCH bash "$EV/q4tern_eval.sh" lt_s0 "$G0" 0 8331 < /dev/null > "$T/eval_s0.log" 2>&1 ) & E0=$!
( ON_BENCHES=' ' OFF_BENCHES=' ' ON2_BENCHES=' ' ON49_BENCHES=$BENCH bash "$EV/q4tern_eval.sh" lt_s200 "$G200" 1 8332 < /dev/null > "$T/eval_s200.log" 2>&1 ) & E1=$!
wait $E0; wait $E1
[ -e "$EV/results/DRAIN" ] && { say "LT_DRAINED in the AIME evals (resume: rerun)"; exit 0; }
"$PY" "$HERE/longthink_compare.py" "$EV/results/lt_s0/$BENCH" "$EV/results/lt_s200/$BENCH" "$T/aime_compare.json" \
  > "$T/aime_compare.txt" 2>&1 || die "AIME compare failed ($T/aime_compare.txt)"
say "LT_AIME $(tail -n 1 "$T/aime_compare.txt" | cut -c1-900)"
rm -f -- "$G0" "$G200"
say "LT_DONE"
