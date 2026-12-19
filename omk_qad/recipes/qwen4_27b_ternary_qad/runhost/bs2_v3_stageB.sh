#!/bin/bash
# bm-926 v2, after the 40-layer sequential seeds (owner 2026-12-18/19): the seed gate, then stage B on the EXACT table.
#   0. trigger  waits for SQF_DONE (+ the drop-in check $V/seqa_full.dropin.json) after the latest SQF_START of
#               $V/seqa_full.log; SQF_FAIL / SQF_DRAINED there -> V3_SKIP, nothing launched
#   1. gate (a) the trainer's step-0 eval (EVAL init, 305 windows) of the CURRENT seeds ($V/seeds, GPTQ + STE 40 @ 0.01)
#               with the exact BF16 n-gram table (TABLE=host), run dir $V/gate_v3_cur, drained right after the eval;
#               its drain checkpoint is an untrained throwaway (63 GB): removed + logged (V3_KEEP_GATE_CKPT=1 keeps it)
#   2. stage B  run.sh train into $V/run3 (NEW dir; $V/run2 is not touched) from the SEQUENTIAL seeds
#               ($V/seeds_seqa_full), TABLE=host, 2 epochs, the run2 recipe otherwise (evals, snapshots, W&B project).
#               Its own step-0 eval is gate (b): klk strictly below (a) -> it keeps training (V3_GATE winner seqa);
#               otherwise it is drained, moved to $V/gate_v3_seqa (its step-0 checkpoint removed + logged) and run3 is
#               launched fresh from the current seeds (V3_GATE winner cur). The decision is kept in $V/v3_gate.json.
# No progressive stage (block test 2026-12-19: the 3-bit detour re-rounds to the K-FAC seed's own start).
#
#   bs2_v3_stageB.sh            run / resume (every stage is skipped when its result exists; run3 resumes from last.pt)
#   bs2_v3_stageB.sh drain      every stage stops: the trainer checkpoints at its next step and exits (also during its
#                               model load: OMK_DRAIN_FILE), the trigger / GPU waits exit; rerun = resume. SIGTERM to the
#                               runner = drain.
#   bs2_v3_stageB.sh status
# Waits: GPUs both < 1 GiB before each GPU stage, disk floor of /mnt/sdc before each stage, all bounded (V3_FAIL on
# timeout). Claims (bs2/gpu0 + gpu1) are the operator's, not touched here. Log lines V3_*, log $V/v3_stageB.log.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); R=$(dirname "$HERE")
export OMK=${OMK:-$(cd "$R/../../.." && pwd)}
Q=/mnt/sdc/ml/qwen4; V=${V3_V:-$Q/ternary_v2}; PY=${V3_PY:-/mnt/sdc/envs/omk-modelopt-q4/bin/python}
SEEDS_CUR=$V/seeds; SEEDS_SEQ=$V/seeds_seqa_full; SQL=$V/seqa_full.log; DROPIN=$V/seqa_full.dropin.json
L=$V/v3_stageB.log; DRAIN=$V/v3.drain; GJ=$V/v3_gate.json
GA=$V/gate_v3_cur; GAL=$V/gate_v3_cur.log; B=$V/run3; BL=$V/run3.train.log; BSEEDS=$V/run3.seeds
W=$V/windows_27b_razor_16384
# run.sh with the v2 paths (as bs2_v2_chain.sh) and the exact table: TABLE=host -> --ple-table host (student + teacher)
export RUN=$V CORPUS=$Q/corpus_27b_razor WINDOWS=$W CACHE=$V/cache_27b_razor LAYOUT=$V/layout/layout_v2_experts_ptq1_mtp.pt
export TABLE=host CACHE_EPOCHS=2 OMK_DRAIN_FILE=$DRAIN
N_TRAIN=$(wc -l < "$W/train.roles.jsonl" 2>/dev/null || echo 0); N_EVAL=$(wc -l < "$W/eval.roles.jsonl" 2>/dev/null || echo 0)
export N_TRAIN N_EVAL
# injectable for the CPU test of this runner (omk_qad/tests/test_v3_stageb_runner_cpu.py)
read -r -a TRAIN_CMD <<< "${V3_TRAIN_CMD:-bash $R/run.sh train}"
read -r -a CTL <<< "${V3_CTL_CMD:-env PYTHONPATH=$OMK $PY -m omk_qad.runctl}"
POLL=${V3_POLL_S:-30}; T_TRIG=${V3_WAIT_TRIGGER_S:-43200}; T_GPU=${V3_WAIT_GPU_S:-10800}; T_INIT=${V3_WAIT_INIT_S:-10800}
FLOOR_GATE=${V3_DISK_FLOOR_GATE_G:-70}; FLOOR_B=${V3_DISK_FLOOR_STAGEB_G:-130}  # a drain ckpt 63 GB; a save 2 x 63 GB
DELETED=${V3_DELETED_LOG:-/mnt/sdc/omk-model-optimizer/DELETED.log}
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$L"; }
die() { say "V3_FAIL $*"; exit 1; }
drained() { [ -e "$DRAIN" ]; }

tell_drain() { touch "$DRAIN"; for d in "$GA" "$B"; do [ -e "$d/stage1" ] && "${CTL[@]}" drain "$d" > /dev/null 2>&1; done; return 0; }
case "${1:-}" in
  drain)  tell_drain; echo "drain requested ($DRAIN); the runner logs V3_DRAINED when the running stage has stopped"; exit 0 ;;
  status) tail -n 8 "$L" 2>/dev/null; [ -s "$GJ" ] && cat "$GJ"; echo
          [ -e "$B/stage1" ] && "${CTL[@]}" status "$B" 2>&1 | tail -n 3; drained && echo "drain requested: $DRAIN"; exit 0 ;;
  "")     ;;
  *)      sed -n 2,23p "$0"; exit 2 ;;
esac
rm -f "$DRAIN"
CHILD=""
trap 'say "V3_DRAIN_REQUESTED by signal"; tell_drain' TERM INT
cd "$OMK" || die "no tree $OMK"
say "V3_START tree $(cat "$OMK/COMMIT" 2>/dev/null || echo "?") n_train $N_TRAIN n_eval $N_EVAL table host"

# ---- helpers ------------------------------------------------------------------------------------------------------
init_klk() {  # LOG: klk of its (first) EVAL init line
  grep -a -m 1 '^EVAL {"tag": "init"' "$1" 2>/dev/null | "$PY" -c "import json,sys; print(json.loads(sys.stdin.read()[5:])['klk'])" 2>/dev/null; }
init_top1() { grep -a -m 1 '^EVAL {"tag": "init"' "$1" 2>/dev/null | "$PY" -c "import json,sys; print(json.loads(sys.stdin.read()[5:])['top1'])" 2>/dev/null; }
gpus_free() {
  [ -n "${V3_NO_GPU_CHECK:-}" ] && return 0
  local m; m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null) || return 1
  [ "$(echo "$m" | wc -l)" -ge 2 ] && ! echo "$m" | awk '$1 > 1024 {bad=1} END {exit !bad}'; }
wait_gpus() {  # WHAT
  local t0=$SECONDS; until gpus_free; do drained && { say "V3_DRAINED waiting for the GPUs ($1)"; exit 0; }
    [ $((SECONDS - t0)) -ge "$T_GPU" ] && die "$1: GPUs not free after ${T_GPU}s ($(nvidia-smi --query-gpu=memory.used --format=csv,noheader 2>/dev/null | tr '\n' ' '))"
    sleep "$POLL"; done; }
disk_ok() {  # FLOOR_G WHAT
  local f; f=$(df -BG --output=avail "$V" | tail -n 1 | tr -dc '0-9')
  [ "$f" -ge "$1" ] || die "$2: /mnt/sdc has ${f}G free, needs >= ${1}G (a drain checkpoint is 63 GB, a stage-B save holds 2 x 63 GB for a moment)"; }
rm_ckpts() {  # DIR WHY: the untrained step-0 checkpoints of a gate run, logged
  [ -n "${V3_KEEP_GATE_CKPT:-}" ] && { say "V3_KEEP_GATE_CKPT: $1 kept"; return 0; }
  local f; for f in "$1"/stage*/last.pt "$1"/stage*/ckpt_step*.pt; do
    [ -e "$f" ] && rm -f "$f" && echo "$(date -u +%FT%TZ) rm $f ($2)" >> "$DELETED"; done; return 0; }
launch() {  # OUT LOG WANDB_NAME SEEDS EXTRA: run.sh train in the background (CHILD)
  env OUT="$1" LOG="$2" WANDB_NAME="$3" TRAIN_EXTRA="--train-classes routed_experts --init-latents $4 ${5:-}" \
    "${TRAIN_CMD[@]}" < /dev/null >> "$2" 2>&1 &
  CHILD=$!; }
alive() { [ -n "$CHILD" ] && kill -0 "$CHILD" 2>/dev/null; }
retell() { drained && "${CTL[@]}" drain "$1" > /dev/null 2>&1; return 0; }  # a drain sent during the model load
wait_init() {  # OUT LOG: until the child's EVAL init (0) | it exited without one (1) | timeout (3)
  local t0=$SECONDS; while [ -z "$(init_klk "$2")" ]; do
    alive || { [ -n "$(init_klk "$2")" ] && return 0; return 1; }
    retell "$1"; [ $((SECONDS - t0)) -ge "$T_INIT" ] && return 3; sleep "$POLL"; done; return 0; }
wait_exit() {  # OUT: until the child is gone (re-telling a drain); its exit code in RC
  while alive; do retell "$1"; sleep "$POLL"; done; RC=0; [ -n "$CHILD" ] && { wait "$CHILD" 2>/dev/null; RC=$?; }; CHILD=""; }
since() { tail -c +$(($2 + 1)) "$1" 2>/dev/null; }  # LOG OFFSET: what this launch wrote

# ---- 0. trigger: the sequential seeds are done --------------------------------------------------------------------
t0=$SECONDS
while :; do
  s=$(grep -an "SQF_START" "$SQL" 2>/dev/null | tail -n 1 | cut -d: -f1)
  if [ -n "$s" ]; then
    seg=$(tail -n +"$s" "$SQL")
    echo "$seg" | grep -aq "SQF_FAIL\|SQF_DRAINED" && { say "V3_SKIP seqa_full ended without SQF_DONE: $(echo "$seg" | grep -a "SQF_FAIL\|SQF_DRAINED" | tail -n 1 | cut -c1-200)"; exit 0; }
    echo "$seg" | grep -aq "SQF_DONE" && break
  fi
  drained && { say "V3_DRAINED waiting for SQF_DONE"; exit 0; }
  [ $((SECONDS - t0)) -ge "$T_TRIG" ] && die "no SQF_DONE in $SQL after ${T_TRIG}s"
  sleep "$POLL"
done
[ -s "$DROPIN" ] || die "SQF_DONE without the drop-in check $DROPIN"
for d in "$SEEDS_CUR" "$SEEDS_SEQ"; do
  [ "$(find "$d" -maxdepth 1 -name 'layer_*.pt' 2>/dev/null | wc -l)" -ge 40 ] || die "$d holds < 40 seed files"; done
say "V3_TRIGGER SQF_DONE; seeds cur $SEEDS_CUR seq $SEEDS_SEQ (drop-in $DROPIN)"

# ---- 1. gate (a): the current seeds' step-0 eval on the exact table ----------------------------------------------
if [ ! -s "$GJ" ] && [ -z "$(init_klk "$GAL")" ]; then
  if [ -e "$GA" ]; then  # an earlier gate (a) run without its init eval (crashed in its load): start it fresh
    mv "$GA" "$GA.stale.$(date -u +%H%M%S)"; [ -e "$GAL" ] && mv "$GAL" "$GAL.stale.$(date -u +%H%M%S)"; fi
  disk_ok "$FLOOR_GATE" "gate (a)"; wait_gpus "gate (a)"
  drained && { say "V3_DRAINED before gate (a)"; exit 0; }
  say "V3_GATE_A_START $GA (seeds $SEEDS_CUR, table host)"
  launch "$GA" "$GAL" q4tern_v2_gate_v3_cur "$SEEDS_CUR" "--no-wandb"
  wait_init "$GA" "$GAL"; w=$?
  "${CTL[@]}" drain "$GA" > /dev/null 2>&1; wait_exit "$GA"
  rm_ckpts "$GA" "bm-926 v3 gate (a) run's drain checkpoint, untrained step 0"
  [ $w = 3 ] && die "gate (a): no EVAL init after ${T_INIT}s"
  [ $w = 0 ] || { drained && { say "V3_DRAINED in gate (a) before its eval (rerun starts it fresh)"; exit 0; }
                  die "gate (a): exited without EVAL init ($(grep -a "Error\|SystemExit\|SEED_FAIL" "$GAL" | tail -n 1 | cut -c1-200))"; }
fi
KA=$(init_klk "$GAL"); TA=$(init_top1 "$GAL")
[ -s "$GJ" ] || [ -n "$KA" ] || die "gate (a): no klk in $GAL"
[ -n "$KA" ] && say "V3_GATE_A cur seeds init klk $KA top1 $TA"
drained && { say "V3_DRAINED after gate (a)"; exit 0; }

# ---- 2. stage B from the sequential seeds; its step-0 eval decides --------------------------------------------------
winner() { "$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['winner'])" "$GJ"; }
write_gate() {  # WINNER KB TB
  "$PY" - "$GJ" "$1" "$KA" "$TA" "$2" "$3" "$SEEDS_CUR" "$SEEDS_SEQ" <<'PY'
import json, os, sys
p, w, ka, ta, kb, tb, sc, ss = sys.argv[1:9]
d = {"winner": w, "seeds": ss if w == "seqa" else sc, "cur": {"seeds": sc, "klk": float(ka), "top1": float(ta)},
     "seqa": {"seeds": ss, "klk": float(kb), "top1": float(tb)}, "rule": "seqa only if its klk is strictly lower",
     "table": "host (exact BF16)"}
json.dump(d, open(p + ".tmp", "w"), indent=1); os.replace(p + ".tmp", p)
PY
}
run3() {  # SEEDS NAME: launch or resume run3 and wait for its init eval when it is a fresh run
  local s=$1
  [ -e "$BSEEDS" ] && [ "$(cat "$BSEEDS")" != "$s" ] && die "$B was started from $(cat "$BSEEDS"), not $s: look before moving it"
  echo "$s" > "$BSEEDS"
  disk_ok "$FLOOR_B" "stage B"; wait_gpus "stage B"
  drained && { say "V3_DRAINED before stage B"; exit 0; }
  OFF=$(stat -c %s "$BL" 2>/dev/null || echo 0)
  say "V3_STAGEB_START $B seeds $s table host 2 epochs$([ -e "$B/stage1/last.pt" ] && echo ' RESUME from last.pt')"
  launch "$B" "$BL" q4tern_v2_run3 "$s"; }

if [ ! -s "$GJ" ]; then
  run3 "$SEEDS_SEQ"
  wait_init "$B" "$BL"; w=$?
  [ $w = 3 ] && { "${CTL[@]}" drain "$B" > /dev/null 2>&1; wait_exit "$B"; die "stage B (seqa): no EVAL init after ${T_INIT}s"; }
  if [ $w != 0 ]; then wait_exit "$B"
    drained && { say "V3_DRAINED in stage B (seqa) before its init eval"; exit 0; }
    die "stage B (seqa): exited without EVAL init ($(grep -a "Error\|SystemExit\|SEED_FAIL" "$BL" | tail -n 1 | cut -c1-200))"; fi
  KB=$(init_klk "$BL"); TB=$(init_top1 "$BL")
  if "$PY" -c "import sys; sys.exit(0 if float(sys.argv[1]) < float(sys.argv[2]) else 1)" "$KB" "$KA"; then
    write_gate seqa "$KB" "$TB"
    say "V3_GATE winner seqa: seqa init klk $KB top1 $TB < cur klk $KA top1 $TA -> stage B keeps training ($B)"
  else
    write_gate cur "$KB" "$TB"
    say "V3_GATE winner cur: seqa init klk $KB top1 $TB >= cur klk $KA top1 $TA -> stage B restarts from $SEEDS_CUR"
    "${CTL[@]}" drain "$B" > /dev/null 2>&1; wait_exit "$B"
  fi
fi
WIN=$(winner) || die "unreadable $GJ"; WS=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['seeds'])" "$GJ")
if [ "$WIN" = cur ] && [ -e "$BSEEDS" ] && [ "$(cat "$BSEEDS")" = "$SEEDS_SEQ" ]; then  # the losing seqa run -> aside
  [ -e "$V/gate_v3_seqa" ] && die "$V/gate_v3_seqa exists: look before moving $B there"
  alive && wait_exit "$B"
  if ! { mv "$B" "$V/gate_v3_seqa" && mv "$BL" "$V/gate_v3_seqa.log" && rm -f "$BSEEDS"; }; then die "moving the seqa run aside"; fi
  rm_ckpts "$V/gate_v3_seqa" "bm-926 v3 gate (b) run (sequential seeds lost the gate), drain checkpoint at step 0"
  say "V3_GATE_B_MOVED $V/gate_v3_seqa (its log $V/gate_v3_seqa.log)"
fi
drained && ! alive && { say "V3_DRAINED after the gate"; exit 0; }
if ! alive; then
  grep -aq "QAD_DONE" "$BL" 2>/dev/null && { say "V3_SKIP stage B already finished ($(grep -a QAD_DONE "$BL" | tail -n 1 | cut -c1-120))"; exit 0; }
  run3 "$WS"
fi
wait_exit "$B"
if since "$BL" "$OFF" | grep -aq "QAD_DONE"; then
  say "V3_DONE stage B: $(since "$BL" "$OFF" | grep -a QAD_DONE | tail -n 1 | cut -c1-160)"
elif since "$BL" "$OFF" | grep -aq "PAUSED at step"; then
  say "V3_DRAINED stage B $(since "$BL" "$OFF" | grep -a "PAUSED at step" | tail -n 1 | grep -o 'step [0-9]*') (rerun resumes from $B/stage1/last.pt)"
else
  die "stage B exited rc $RC without QAD_DONE / PAUSED ($(since "$BL" "$OFF" | grep -a "Error\|Traceback\|SystemExit" | tail -n 1 | cut -c1-200))"
fi
