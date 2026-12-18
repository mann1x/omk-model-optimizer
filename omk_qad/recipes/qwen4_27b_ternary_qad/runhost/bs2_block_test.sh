#!/bin/bash
# bm-926 test 3, BLOCK-WISE (owner 2026-12-18 20:07 CET; the end-to-end confirmation of the winner comes after):
# which start does the ternary QAD want -- A K-FAC seeds, C plain ternarization, B nested 7-level grid re-rounded to
# ternary? One MoE layer's routed experts trained alone on cached teacher data (omk_qad.block_test), layers 8 and 33.
#   1. capture  ONE BF16 teacher forward (exact host n-gram table) over 1536 train + 128 eval cache windows x 2048
#               tokens (the K-FAC factors' --seed 1 order; eval from its end): per layer the experts' input, the
#               teacher's selection + weights and output -> $P/capture (~54 GB), on the first GPU given
#   2. arms     6 jobs (2 layers x A/C/B), spread round-robin over the GPUs given, all at once: stage B's update count
#               (5475) and schedule (lr 1e-5 -> 1e-7, warmup 100), 65,536 tokens a step (2x stage B's per-expert
#               tokens); B = grid for half the steps, kfac_round --base-ckpt re-round, ternary for the rest
#   3. table    BLK_TABLE: per layer and eval step A / C / B held-out relative MSE and the A - C gap
#
#   bs2_block_test.sh [GPUS]   run / RESUME (default GPUS 0,1); log $V/block_test.log
#   bs2_block_test.sh drain    every running stage stops at its next step / window with a snapshot (exit 75), the
#                              runner logs BLK_DRAINED; SIGTERM / SIGINT to the runner = the same
#   bs2_block_test.sh status   what is done, drained or running
#   bs2_block_test.sh check    inputs, disk, GPUs, the commands; launches nothing
# Resume = the same command: the capture continues at its next window, each arm from its snapshot (latents,
# optimizer, RNG, evals), a finished capture / arm (verified DONE.json) is skipped. Claims (bs2/gpu0 + gpu1,
# --no-perf) are the operator's, on solidpc.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); R=$(dirname "$HERE")
export OMK=${OMK:-$(cd "$R/../../.." && pwd)}
Q=/mnt/sdc/ml/qwen4; V=${BLK_V:-$Q/ternary_v2}; P=${BLK_P:-$V/block_test}; PY=${BLK_PY:-/mnt/sdc/envs/omk-modelopt-q4/bin/python}
MODEL=${MODEL:-$Q/release/Qwen4-27B-A3B-Coder}; LLAMA_CPP=${LLAMA_CPP:-/mnt/sdc/ml/llama.cpp-b12386}
CACHE=$V/cache_27b_razor; K=$V/kfac/factors; LAYOUT=$V/layout/layout_v2_experts_ptq1_mtp.pt; SEEDS=${SEEDS:-$V/seeds}
LAYERS=${BLK_LAYERS:-8 33}; ARMS=${BLK_ARMS:-A C B}; CAP=$P/capture; L=${BLK_LOG:-$V/block_test.log}
CAPTURE_ARGS=(--train-windows "${BLK_TRAIN_WINDOWS:-1536}" --eval-windows "${BLK_EVAL_WINDOWS:-128}" --seq "${BLK_SEQ:-2048}" --seed 1)
read -r -a CAPTURE_EXTRA <<< "${BLK_CAPTURE_ARGS:-}"  # e.g. --shard 2 --min-free-gb 0 (CPU test)
read -r -a TRAIN_ARGS <<< "${BLK_TRAIN_ARGS:-}"  # e.g. "--steps 2000 --tokens-per-step 32768"
HOST_ENV=(CUDA_DEVICE_ORDER=PCI_BUS_ID TMPDIR=/mnt/sdc/envs/tmp XDG_CACHE_HOME=/mnt/sdc/envs/xdg_cache HF_HUB_OFFLINE=1
          PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "PYTHONPATH=$OMK" OMP_NUM_THREADS=4)
read -r -a BT <<< "${BLK_CMD:-$PY -W ignore -m omk_qad.block_test}"  # injectable for a CPU test of this runner
DEV=${BLK_DEVICE:-cuda:0}  # cpu in the runner's own CPU test (omk_qad/tests/test_block_test_cpu.py)
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$L"; }
die() { say "BLK_FAIL $*"; exit 1; }
drained() { [ "$(cat "$P/control" 2>/dev/null)" = drain ]; }
mkdir -p "$P"

jobs_dirs() { local j a; for j in $LAYERS; do for a in $ARMS; do echo "$P/L${j}_$a"; done; done; }
tell_drain() {  # every stage: the capture / arm processes through their control files, B's re-round through its own
  echo drain > "$P/control"
  local d
  for d in "$CAP" $(jobs_dirs); do
    [ -e "$d/control" ] && echo drain > "$d/control"
    [ -e "$d/reround.control" ] && echo drain > "$d/reround.control"
  done
  return 0
}
gpu_used() { [ "${BLK_NO_GPU_CHECK:-0}" = 1 ] && echo 0 && return 0
  nvidia-smi -i "$1" --query-gpu=memory.used --format=csv,noheader,nounits; }

case "${1:-}" in
  drain) tell_drain; echo "drain requested ($P/control); the runner logs BLK_DRAINED when every stage has stopped"; exit 0 ;;
  status)
    echo "control: $(cat "$P/control" 2>/dev/null || echo -)"
    if [ -s "$CAP/DONE.json" ]; then echo "capture: DONE"; else echo "capture: $(cat "$CAP"/progress_*.json 2>/dev/null | tr '\n' ' ')"; fi
    for d in $(jobs_dirs); do
      s=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1])).get('status','?'))" "$d/state.json" 2>/dev/null)
      echo "$(basename "$d"): $([ -s "$d/DONE.json" ] && echo DONE || echo "${s:--}") $(grep -a "BLK_STEP\|BLK_EVAL" "$P/$(basename "$d").log" 2>/dev/null | tail -n 1 | cut -c1-140)"
    done
    tail -n 3 "$L" 2>/dev/null; exit 0 ;;
  check)
    echo "tree $OMK ($(cat "$OMK/COMMIT" 2>/dev/null)) layers $LAYERS arms $ARMS"
    for f in "$CACHE/cache.json" "$CACHE/imatrix.gguf" "$CACHE/imatrix.folded.pt" "$LAYOUT" "$K/meta.json" "$MODEL/config.json"; do
      if [ -s "$f" ]; then echo "ok $f"; else echo "MISSING $f"; fi; done
    for j in $LAYERS; do for s in ffn_gate_exps ffn_up_exps ffn_down_exps; do
      [ -s "$SEEDS/layer_$(printf %02d "$j").$s.pt" ] || echo "MISSING seed layer $j $s"; done
      [ -s "$K/layer_$(printf %02d "$j").pt" ] || echo "MISSING factors layer $j"; done
    echo "disk: $(df -BG --output=avail "$V" | tail -n 1) free on $V; ram: $(free -g | awk 'NR==2{print $7}')G available"
    for g in 0 1; do echo "GPU$g: $(gpu_used "$g") MiB used"; done
    echo "capture: ${BT[*]} capture --model $MODEL --cache $CACHE --out $CAP --layers ${LAYERS// /,} ${CAPTURE_ARGS[*]}"
    echo "arm    : ${BT[*]} train --capture $CAP --layer J --arm X --layout $LAYOUT --imatrix $CACHE/imatrix.gguf --seeds $SEEDS --factors $K ${TRAIN_ARGS[*]}"
    exit 0 ;;
esac

IFS=, read -r -a GPUS <<< "${1:-0,1}"
rm -f "$P/control"
CHILDREN=()
on_term() { say "BLK_DRAIN_REQUESTED by signal"; tell_drain; }
trap on_term TERM INT
guard_drain() {  # a drain sent while a stage is still starting (its Control resets its file to run) is re-told
  ( while :; do
      alive=0; for q in "$@"; do kill -0 "$q" 2> /dev/null && alive=1; done
      [ $alive = 1 ] || exit 0
      drained && tell_drain
      sleep 10
    done ) &
  GUARD=$!
}
wait_children() {  # every child, even when a signal interrupts the wait; RCS = their exit codes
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
say "BLK_RUN_START tree $(cat "$OMK/COMMIT" 2>/dev/null) gpus ${GPUS[*]} layers $LAYERS arms $ARMS"
for g in "${GPUS[@]}"; do
  u=$(gpu_used "$g") || die "nvidia-smi GPU$g"
  [ "$u" -le 1024 ] || die "GPU$g has $u MiB in use (the test needs its GPUs empty)"
done

# ---- 1. capture ------------------------------------------------------------------------------------------------------
if [ ! -s "$CAP/DONE.json" ]; then
  drained && { say "BLK_DRAINED stage capture (before start)"; exit 0; }
  say "BLK_CAPTURE_STAGE GPU${GPUS[0]} -> $CAP"
  env "${HOST_ENV[@]}" CUDA_VISIBLE_DEVICES="${GPUS[0]}" "${BT[@]}" capture --model "$MODEL" --cache "$CACHE" \
    --out "$CAP" --layers "${LAYERS// /,}" "${CAPTURE_ARGS[@]}" "${CAPTURE_EXTRA[@]}" --device "$DEV" >> "$P/capture.log" 2>&1 < /dev/null &
  CHILDREN=($!)
  wait_children
  case "${RCS[0]}" in
    0) [ -s "$CAP/DONE.json" ] || die "capture rc 0 without DONE.json"; say "BLK_CAPTURE_STAGE_DONE $(grep -a BLK_CAPTURE_DONE "$P/capture.log" | tail -n 1 | cut -c1-160)" ;;
    75) say "BLK_DRAINED stage capture: $(grep -a BLK_CAPTURE_DRAINED "$P/capture.log" | tail -n 1 | cut -c1-160)"; exit 0 ;;
    *) die "capture rc ${RCS[0]}: $(grep -a "Error\|BLK_FAIL\|BLK_REFUSED" "$P/capture.log" | tail -n 1 | cut -c1-240)" ;;
  esac
fi

# ---- 2. arms: every (layer, arm) at once, round-robin over the GPUs --------------------------------------------------
drained && { say "BLK_DRAINED stage arms (before start)"; exit 0; }
k=0; NAMES=()
for j in $LAYERS; do for a in $ARMS; do
  d=$P/L${j}_$a; g=${GPUS[$((k % ${#GPUS[@]}))]}; k=$((k + 1))
  if [ -s "$d/DONE.json" ]; then say "BLK_SKIP L${j}_$a done"; continue; fi
  say "BLK_ARM_START L${j}_$a GPU$g$([ -e "$d/snapshot.pt" ] && echo ' RESUME from snapshot')"
  env "${HOST_ENV[@]}" CUDA_VISIBLE_DEVICES="$g" "${BT[@]}" train --capture "$CAP" --layer "$j" --arm "$a" \
    --layout "$LAYOUT" --imatrix "$CACHE/imatrix.gguf" --llama-cpp "$LLAMA_CPP" --seeds "$SEEDS" --factors "$K" \
    --out "$d" --device "$DEV" "${TRAIN_ARGS[@]}" >> "$P/L${j}_$a.log" 2>&1 < /dev/null &
  CHILDREN+=($!); NAMES+=("L${j}_$a")
done; done
if [ ${#CHILDREN[@]} -gt 0 ]; then
  wait_children
  bad=(); dr=()
  for i in "${!NAMES[@]}"; do
    case "${RCS[$i]}" in
      0) [ -s "$P/${NAMES[$i]}/DONE.json" ] || bad+=("${NAMES[$i]}:no-DONE") ;;
      75) dr+=("${NAMES[$i]}") ;;
      *) bad+=("${NAMES[$i]}:rc${RCS[$i]}") ;;
    esac
  done
  [ ${#bad[@]} -eq 0 ] || die "arms ${bad[*]}: $(for n in "${bad[@]}"; do grep -a "Error\|BLK_FAIL\|BLK_REFUSED" "$P/${n%%:*}.log" | tail -n 1 | cut -c1-200; done | tr '\n' ' ')(rerun resumes the others from their snapshots)"
  if [ ${#dr[@]} -gt 0 ]; then say "BLK_DRAINED arms ${dr[*]} (rerun the same command to resume)"; exit 0; fi
fi

# ---- 3. table --------------------------------------------------------------------------------------------------------
# shellcheck disable=SC2046
env "PYTHONPATH=$OMK" "${BT[@]}" table $(jobs_dirs) 2>&1 | tee -a "$L" > /dev/null
say "BLK_DONE (table above; per-arm curves in $P/L*_*/evals.jsonl)"
