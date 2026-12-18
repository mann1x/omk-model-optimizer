#!/bin/bash
# bm-926 test 3 (owner 2026-12-18 19:08 + 19:18 CET): what start does the ternary QAD want? Three arms, the stage-B
# recipe (run.sh, v2 experts-only layout, both GPUs, cache_27b_razor, the 305 eval windows, the schedule of a 2-epoch
# run cut with --stop-at), every student on the EXACT BF16 n-gram table (TABLE=host), evals every 100 steps:
#   A  K-FAC seeds ($SEEDS), ternary from step 0, 400 steps
#   C  plain ternarization (no seeds: the gate's 0.5515 start), 400 steps
#   B  B1: 200 steps on the nested 7-level grid {-3..3} x d (--grid-levels 3: the folded basis and 128-groups of
#          PTQ1_0, so ternary is a subset), from BF16, warmup 20
#      B2: K-FAC re-round of B1's latents to ternary (kfac_round --base-ckpt, GPTQ + STE 40 at lr 0.01, the BF16
#          factors), one half per GPU -> $P/seeds_B
#      B3: 200 ternary steps from those seeds, fresh optimizer, data cursor after B1's rows (--data-skip 400)
# Order A, C, B. Log $V/prog_test.log: PROG_EVAL per eval, PROG_TABLE at total steps 0 / 200 / 400 at the end.
#
# Drain / resume (owner 19:23 CET "make sure the tests can be drained and resumed at will"):
#   bs2_prog_test.sh drain   control file $P/control = drain, and the running stage is told: a training phase through
#                            the trainer's own control (omk_qad.runctl drain = checkpoint at the next step, exit), the
#                            re-round through its --control files (stops at the next layer boundary, exit 75). The
#                            runner logs PROG_DRAINED arm X phase Y and exits; the GPUs are free when it has.
#   SIGTERM / SIGINT to the runner = the same drain. SIGTERM to a trainer = its own drain (omk_qad.runctl).
#   rerun                    clears the control file; a stage with a verified done marker ($P/<stage>.done: the
#                            stage's final eval line, checked against its log) is skipped; a drained or crashed
#                            training phase resumes from its last.pt (the trainer's RESUME: same args, seed and data
#                            order verified, rows_done restored); the re-round skips layers with a done marker.
#   checkpoints              every 100 steps (rolling last.pt) + at a drain: a crash loses < 100 steps.
#   bs2_prog_test.sh check   dry: inputs, disk, GPUs and the five commands; launches nothing.
# Disk: one arm's rolling save needs ~2 x 64.5 GB for a moment. PROG_RM_CKPT=1 removes a finished arm's last.pt (A, C
# after their done marker; B1 after the seeds; logged in DELETED.log); otherwise an arm refuses to start below its
# floor. Claims (bs2/gpu0 + gpu1, --no-perf) are taken by the operator on solidpc, not here.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); R=$(dirname "$HERE")
export OMK=${OMK:-$(cd "$R/../../.." && pwd)}
Q=/mnt/sdc/ml/qwen4; V=${PROG_V:-$Q/ternary_v2}; P=$V/prog_test; PY=${PROG_PY:-/mnt/sdc/envs/omk-modelopt-q4/bin/python}
CACHE=$V/cache_27b_razor; K=$V/kfac/factors
LAYOUT=$V/layout/layout_v2_experts_ptq1_mtp.pt; SEEDS=${SEEDS:-$V/seeds}; L=$V/prog_test.log
HOST_ENV=(CUDA_DEVICE_ORDER=PCI_BUS_ID TMPDIR=/mnt/sdc/envs/tmp XDG_CACHE_HOME=/mnt/sdc/envs/xdg_cache HF_HUB_OFFLINE=1
          PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "PYTHONPATH=$OMK")
W=$V/windows_27b_razor_16384
export RUN=$V CORPUS=$Q/corpus_27b_razor WINDOWS=$W CACHE LAYOUT TABLE=host CACHE_EPOCHS=2
N_TRAIN=$(wc -l < "$W/train.roles.jsonl" 2>/dev/null || echo 0); N_EVAL=$(wc -l < "$W/eval.roles.jsonl" 2>/dev/null || echo 0)
export N_TRAIN N_EVAL
ROWS_PER_STEP=2; B1N=200  # run.sh: --bs 1, accum 1, --dp 2
# the commands, injectable for the CPU test of this runner's own logic (omk_qad/tests/test_prog_runner_cpu.py)
read -r -a TRAIN_CMD <<< "${PROG_TRAIN_CMD:-bash $R/run.sh train}"
read -r -a KR_CMD <<< "${PROG_KR_CMD:-$PY -W ignore -m omk_qad.kfac_round}"
read -r -a CTL <<< "${PROG_CTL_CMD:-env PYTHONPATH=$OMK $PY -m omk_qad.runctl}"
read -r -a PIN0 <<< "${PROG_PIN0:-taskset -c 0-15}"
read -r -a PIN1 <<< "${PROG_PIN1:-taskset -c 16-31}"
FLOOR_G=${PROG_DISK_FLOOR_G:-135}  # an arm without a last.pt yet: its first rolling save holds two for a moment
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$L"; }
die() { say "PROG_FAIL $*"; exit 1; }
drained() { [ "$(cat "$P/control" 2>/dev/null)" = drain ]; }
mkdir -p "$P"

evals() {  # ARM LOG OFFSET PHASE: one PROG_EVAL line per EVAL of the log (total step = OFFSET + step)
  [ -s "$2" ] || return 0
  "$PY" - "$@" <<'PY'
import json, sys
arm, log, off, phase = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
seen = {}
for ln in open(log, errors="replace"):
    if ln.startswith("EVAL {"):
        r = json.loads(ln[5:])
        tag = r.get("tag", "")
        s = 0 if tag == "init" else int(tag[4:]) if tag.startswith("step") and tag[4:].isdigit() else None
        if s is not None:
            seen[s] = r  # a resumed run may log an eval twice: the last one counts
for s, r in sorted(seen.items()):
    print(f"PROG_EVAL arm {arm} phase {phase} total_step {off + s} klk {r['klk']:.4f} top1 {r['top1']:.4f}")
PY
}
eval_line() { grep -a "^EVAL {\"tag\": \"step$2\"" "$1" 2>/dev/null | tail -n 1; }
is_done() {  # STAGE LOG STOP: the done marker exists and is the log's own step-STOP eval
  [ -s "$P/$1.done" ] && [ "$(cat "$P/$1.done")" = "$(eval_line "$2" "$3")" ]
}
_gpus_free() {
  [ "${PROG_NO_GPU_CHECK:-0}" = 1 ] && return 0
  for g in 0 1; do
    u=$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits) || return 1
    [ "$u" -le 1024 ] || { echo "GPU$g has $u MiB in use"; return 1; }
  done
}
gpus_free() {  # both GPUs empty (a finished stage's processes get 2 min to release theirs)
  local n=0; while [ $n -lt 12 ] && ! _gpus_free > /dev/null; do sleep 10; n=$((n + 1)); done; _gpus_free
}
disk_ok() {  # OUTDIR: room for the arm's rolling save
  local need=$FLOOR_G; [ -e "$1/stage1/last.pt" ] && need=$((FLOOR_G - 65))
  local free; free=$(df -BG --output=avail "$V" | tail -n 1 | tr -dc 0-9)
  [ "$free" -ge "$need" ] || { echo "$V has ${free}G free, $1 needs ${need}G (PROG_RM_CKPT=1 frees finished arms)"; return 1; }
}
rm_ckpt() {  # OUTDIR WHY: a finished arm's last.pt (only with PROG_RM_CKPT=1), logged
  [ "${PROG_RM_CKPT:-0}" = 1 ] || return 0
  for f in "$1"/stage1/last.pt "$1"/stage1/last.json; do
    [ -e "$f" ] && rm -f "$f" && echo "$(date -u +%FT%TZ) rm $f (bm-926 test 3: $2)" >> "${PROG_DELETED_LOG:-/mnt/sdc/omk-model-optimizer/DELETED.log}"
  done
}
tell_drain() {  # the running stage: trainers through their run control, the re-round through its control files
  echo drain > "$P/control"
  for d in "$P/A" "$P/C" "$P/B1" "$P/B3"; do [ -e "$d/stage1" ] && "${CTL[@]}" drain "$d" > /dev/null 2>&1; done
  for f in "$P"/seeds_B.control.a "$P"/seeds_B.control.b; do [ -e "$f" ] && echo drain > "$f"; done
  return 0
}

if [ "${1:-}" = drain ]; then
  tell_drain; echo "drain requested ($P/control); the runner logs PROG_DRAINED when the stage has stopped"; exit 0
fi
if [ "${1:-}" = check ]; then  # dry: inputs, disk, GPUs, the commands; launches nothing, writes no log
  echo "tree $OMK ($(cat "$OMK/COMMIT" 2>/dev/null)) n_train $N_TRAIN n_eval $N_EVAL seeds $SEEDS"
  for f in "$CACHE/cache.json" "$CACHE/imatrix.gguf" "$CACHE/imatrix.folded.pt" "$LAYOUT" "$K/meta.json"; do
    if [ -s "$f" ]; then echo "ok $f"; else echo "MISSING $f"; fi; done
  echo "seeds: $(find "$SEEDS" -maxdepth 1 -name 'layer_*.pt' 2>/dev/null | wc -l) files; factors: $(find "$K" -maxdepth 1 -name 'layer_*.pt' 2>/dev/null | wc -l) layers"
  for d in A C B1 B3; do echo "$d: $(disk_ok "$P/$d" && echo disk ok) $([ -s "$P/$d.done" ] && echo DONE)"; done
  _gpus_free && echo "GPUs free"
  free -g | sed -n 2p
  echo "A : ${TRAIN_CMD[*]} + --train-classes routed_experts --stop-at 400 --init-latents $SEEDS (TABLE=host CACHE_EPOCHS=2)"
  echo "C : ${TRAIN_CMD[*]} + --train-classes routed_experts --stop-at 400"
  echo "B1: ${TRAIN_CMD[*]} + --train-classes routed_experts --stop-at $B1N --grid-levels 3 --warmup 20"
  echo "B2: ${KR_CMD[*]} --base-ckpt $P/B1/stage1/last.pt --ste ${KR_STE:-40} --lr ${KR_LR:-0.01} -> $P/seeds_B"
  echo "B3: ${TRAIN_CMD[*]} + --train-classes routed_experts --stop-at 200 --init-latents $P/seeds_B --data-skip $((B1N * ROWS_PER_STEP))"
  exit 0
fi

rm -f "$P/control"
CHILDREN=()
on_term() { say "PROG_DRAIN_REQUESTED by signal"; tell_drain; }
trap on_term TERM INT
# A drain that lands while a stage starts up is not lost: the trainer refuses runctl drain before it holds its run
# lock (model load), and a stage's Control resets its control file to run at start. While a drain is pending, this
# re-tells the running stage every 10 s until its processes are gone.
guard_drain() {  # PIDS...
  ( while :; do
      alive=0; for q in "$@"; do kill -0 "$q" 2> /dev/null && alive=1; done
      [ $alive = 1 ] || exit 0
      drained && tell_drain
      sleep 10
    done ) &
  GUARD=$!
}
wait_children() {  # wait for every child even when a signal interrupts the wait; RCS = their exit codes
  RCS=(); local p rc
  guard_drain "${CHILDREN[@]}"
  for p in "${CHILDREN[@]}"; do
    while :; do wait "$p"; rc=$?; kill -0 "$p" 2> /dev/null || break; done
    RCS+=("$rc")
  done
  kill "$GUARD" 2> /dev/null; wait "$GUARD" 2> /dev/null
  CHILDREN=()
}
cd "$OMK" || die "no tree $OMK"
say "PROG_START tree $(cat "$OMK/COMMIT" 2>/dev/null) seeds $SEEDS n_train $N_TRAIN n_eval $N_EVAL table host"
{ [ -s "$CACHE/cache.json" ] && [ -s "$LAYOUT" ] && [ -s "$K/meta.json" ]; } || die "cache / layout / factors missing"
[ "$(find "$SEEDS" -maxdepth 1 -name 'layer_*.pt' | wc -l)" -ge 40 ] || die "arm A needs the K-FAC seeds: $SEEDS has < 40 files"

arm() {  # STAGE ARM PHASE STOP EXTRA...: one training run of the stage-B recipe until its step-STOP eval
  local name=$1 armn=$2 phase=$3 stop=$4; shift 4
  local out=$P/$name log=$P/$name.train.log m from line
  is_done "$name" "$log" "$stop" && { say "PROG_SKIP $name done ($P/$name.done)"; return 0; }
  drained && { say "PROG_DRAINED arm $armn phase $phase (before start)"; exit 0; }
  m=$(gpus_free) || die "$name: $m (the test needs both GPUs)"
  m=$(disk_ok "$out") || die "$name: $m"
  from=$(stat -c %s "$log" 2>/dev/null || echo 0)
  say "PROG_ARM_START $name arm $armn phase $phase -> $out (stop at $stop)$([ -e "$out/stage1/last.pt" ] && echo ' RESUME from last.pt') $*"
  env OUT="$out" LOG="$log" WANDB_NAME="q4tern_prog_$name" \
    TRAIN_EXTRA="--train-classes routed_experts --stop-at $stop --eval-every 100 --save-every 100 --snapshot-every 0 $*" \
    "${TRAIN_CMD[@]}" < /dev/null &
  CHILDREN=($!)
  wait_children
  line=$(eval_line "$log" "$stop")
  if [ -n "$line" ] && [ "${RCS[0]}" = 0 ]; then
    echo "$line" > "$P/$name.done.tmp" && mv "$P/$name.done.tmp" "$P/$name.done"
    say "PROG_ARM_DONE $name arm $armn phase $phase"
    evals "$armn" "$log" "$([ "$name" = B3 ] && echo "$B1N" || echo 0)" "$phase" | tee -a "$L" > /dev/null
    return 0
  fi
  if tail -c +$((from + 1)) "$log" 2>/dev/null | grep -aq "PAUSED at step"; then
    say "PROG_DRAINED arm $armn phase $phase at $(tail -c +$((from + 1)) "$log" | grep -a "PAUSED at step" | tail -n 1 | grep -o 'step [0-9]*') (rerun resumes from $out/stage1/last.pt)"
    exit 0
  fi
  die "$name (arm $armn phase $phase) rc ${RCS[0]} without its step-$stop eval: $(tail -c +$((from + 1)) "$log" | grep -a "Error\|SystemExit\|SEED_FAIL\|RUN_REFUSED" | tail -n 1 | cut -c1-240) (rerun resumes from the last checkpoint)"
}

# ---- A: K-FAC seeds, ternary from step 0 ----------------------------------------------------------------------------
arm A A tern 400 --init-latents "$SEEDS"
rm_ckpt "$P/A" "arm A finished (done marker $P/A.done)"
# ---- C: plain ternarization -----------------------------------------------------------------------------------------
arm C C tern 400
rm_ckpt "$P/C" "arm C finished (done marker $P/C.done)"
# ---- B1: nested 7-level grid from BF16 ------------------------------------------------------------------------------
arm B1 B grid3 "$B1N" --grid-levels 3 --warmup 20
# ---- B2: K-FAC re-round of B1's latents to ternary (resumable per layer) --------------------------------------------
SB=$P/seeds_B
if [ ! -s "$P/B2.done" ]; then
  drained && { say "PROG_DRAINED arm B phase reround (before start)"; exit 0; }
  [ -s "$P/B1/stage1/last.pt" ] || die "B2: no $P/B1/stage1/last.pt (B1's checkpoint is the input of the re-round)"
  m=$(gpus_free) || die "B2: $m"
  KR=(--factors "$K" --base-ckpt "$P/B1/stage1/last.pt" --imatrix "$CACHE/imatrix.gguf" --qtype PTQ1_0 --stems qwen_routed
      --ternary-layout "$LAYOUT" --imatrix-folded "$CACHE/imatrix.folded.pt" --method gptq --ste "${KR_STE:-40}"
      --lr "${KR_LR:-0.01}" --save-latents "$SB" --device cuda:0)
  say "PROG_B2_START kfac_round --base-ckpt $P/B1/stage1/last.pt -> $SB ($(find "$SB" -maxdepth 1 -name 'layer_*.done.json' 2>/dev/null | wc -l) layers done before)"
  for h in a b; do echo run > "$SB.control.$h"; done
  env "${HOST_ENV[@]}" CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 "${PIN0[@]}" "${KR_CMD[@]}" "${KR[@]}" \
    --layers 0-19 --report "$P/kfac_round_B.a.json" --control "$SB.control.a" >> "$P/kfac_round_B.a.log" 2>&1 < /dev/null &
  CHILDREN=($!)
  env "${HOST_ENV[@]}" CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=8 "${PIN1[@]}" "${KR_CMD[@]}" "${KR[@]}" \
    --layers 20-39 --report "$P/kfac_round_B.b.json" --control "$SB.control.b" >> "$P/kfac_round_B.b.log" 2>&1 < /dev/null &
  CHILDREN+=($!)
  wait_children
  if [ "${RCS[0]}" = 0 ] && [ "${RCS[1]}" = 0 ] && [ -s "$P/kfac_round_B.a.json" ] && [ -s "$P/kfac_round_B.b.json" ]; then
    n=$(find "$SB" -maxdepth 1 -name 'layer_*.done.json' | wc -l); [ "$n" -ge 40 ] || die "B2: $n of 40 layers marked done"
    echo "$n layers $(date -u +%FT%TZ)" > "$P/B2.done"
    say "PROG_B2_DONE $n layers, $(du -sh "$SB" | cut -f1)"
  elif [ "${RCS[0]}" = 75 ] || [ "${RCS[1]}" = 75 ] || drained; then
    say "PROG_DRAINED arm B phase reround: $(find "$SB" -maxdepth 1 -name 'layer_*.done.json' | wc -l)/40 layers done (rerun continues)"
    exit 0
  else
    die "B2 kfac_round rc ${RCS[*]}: $(tail -n 2 "$P/kfac_round_B.a.log" "$P/kfac_round_B.b.log" | tr '\n' ' ' | cut -c1-300) (rerun continues from the finished layers)"
  fi
fi
rm_ckpt "$P/B1" "arm B phase 1 re-rounded into $SB"
# ---- B3: ternary from the re-rounded seeds, data after B1's rows ----------------------------------------------------
arm B3 B tern 200 --init-latents "$SB" --data-skip $((B1N * ROWS_PER_STEP))

{ evals A "$P/A.train.log" 0 tern; evals C "$P/C.train.log" 0 tern; evals B "$P/B1.train.log" 0 grid3
  evals B "$P/B3.train.log" "$B1N" tern; } >> "$L"
"$PY" - "$L" <<'PY' | tee -a "$L"
import collections, sys
best = collections.defaultdict(dict)
for ln in open(sys.argv[1]):
    if "PROG_EVAL" in ln:
        f = ln.split("PROG_EVAL", 1)[1].split()
        kv = dict(zip(f[::2], f[1::2]))
        if kv["phase"] == "tern" or kv["total_step"] == "0":
            best[kv["arm"]][int(kv["total_step"])] = (kv["klk"], kv["top1"], kv["phase"])
for s in (0, 200, 400):
    cells = []
    for arm in ("A", "C", "B"):
        v = best[arm].get(s)
        cells.append(f"{arm} " + (f"klk {v[0]} top1 {v[1]}{'' if v[2] == 'tern' else ' (' + v[2] + ')'}" if v else "-"))
    print(f"PROG_TABLE total_step {s} | " + " | ".join(cells))
PY
say "PROG_DONE"
