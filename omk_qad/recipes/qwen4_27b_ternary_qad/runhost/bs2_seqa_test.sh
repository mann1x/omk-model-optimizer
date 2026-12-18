#!/bin/bash
# bm-926 v2 (owner 2026-12-18 18:20 CET "Hold and test"): does rounding against the STUDENT's A factors (sequential:
# down_proj's input h from the already-ternary gate/up, x from the quantized layers before) beat the current seeds?
# Two layers (8, 33), one GPU, nothing else touched. Lines SQT_*.
#
#   1. omk_qad.kfac_seqa collect  gu_A + dn_A of layers 8, 33 in the seeded step-0 student ($V/seeds), same 512 windows
#      x 2048 tokens / seed 1 as the BF16 factors ($K/factors; --match-factors checks rows + cache)  -> $K/seqa_test
#   2. merge                      $K/factors with those A (G, n, meta kept)                         -> $K/factors_seqa_test
#   3. round SEQ                  kfac_round on the merged factors (same method as the seeds: GPTQ + STE 40 @ 0.01),
#                                 seeds -> $V/seeds_seqa_test, scored ALSO under the BF16 factors (--score-factors)
#   4. round BF16                 the current method on $K/factors (= what $V/seeds holds for these layers), scored ALSO
#                                 under the student's factors
# Reading: each rounding wins on its own factors by construction. The question is the cross terms: the BF16-factor
# seeds scored under the student's A (the error the served model actually sees at step 0) against the sequential seeds
# there. The deciding number is still end-to-end: if the sequential seeds win clearly on down, collect all 40 layers
# (--keys dn: one pass; gu,dn: ~6 passes) and run the gate's seeded init eval on the full sequential seed set.
#
# usage: bs2_seqa_test.sh GPU            run, or resume (refuses a GPU with > 1 GiB in use: the chain's gate / stage B)
#        bs2_seqa_test.sh drain [--wait] every running stage stops at its next safe point; rerun GPU = resume
#
# Drain / resume contract (owner 2026-12-18 19:23 CET "make sure the tests can be drained and resumed at will"):
#   drain     touches $V/seqa_test.drain and writes `drain` into the running stage's runctl control file.
#             collect: stops before its next window (~1-3 s) with a snapshot of the accumulators + next window
#             (KSEQ_SNAPSHOT), exit 75. merge: seconds long, the drain is taken before / after it.
#             round: kfac_round runs ONE LAYER per process; the layer in progress FINISHES (a few min; kfac_round
#             has no sub-layer resume without --out/--ref), its outputs are published, then the runner stops.
#             Every drain logs `SQT_DRAINED stage <stage>`, the runner exits 75 and no process holds the GPU.
#   resume    the same `bs2_seqa_test.sh GPU`: the drain file is cleared at start; a stage is skipped only on a
#             verified marker written after its output was complete (collect: kfac_seqa DONE.json with every
#             layer file's size; merge: the final dir, renamed whole from .partial, meta.seq_a listing the layers;
#             round: $ST/<arm>/L<j>/DONE after report + latents were checked and moved); the interrupted collect
#             continues from its snapshot (bitwise: tiny_kfac_seqa_drain_check.py).
#   SIGTERM / crash   SIGTERM (runner or stage) = drain. A crash or kill -9: collect resumes from its last
#             periodic snapshot (10 min); an unmarked round layer is redone from scratch (its staging dir removed);
#             a half merge (.partial) is rebuilt. Nothing partial is ever taken as done.
set -uo pipefail
ACTION=${1:?usage: bs2_seqa_test.sh GPU | drain [--wait]}
Q=/mnt/sdc/ml/qwen4; V=$Q/ternary_v2; K=$V/kfac; MODEL=$Q/release/Qwen4-27B-A3B-Coder; CACHE=$V/cache_27b_razor
LAYOUT=$V/layout/layout_v2_experts_ptq1_mtp.pt; SEEDS=$V/seeds; TABLE=$V/ple_table/Qwen4-27B-A3B-Coder.ple_tern.safetensors
LLAMA_CPP=/mnt/sdc/ml/llama.cpp-b12386; PY=/mnt/sdc/envs/omk-modelopt-q4/bin/python
OMK=$(cd "$(dirname "$0")/../../../.." && pwd); L=$V/seqa_test.log; LAYERS=${LAYERS:-8,33}
COL=$K/seqa_test; MRG=$K/factors_seqa_test; ST=$V/seqa_test.stage; OUTSEEDS=$V/seeds_seqa_test
DRAIN=$V/seqa_test.drain; LOCK=$V/seqa_test.lock; CTL_R=$V/seqa_test.round.control
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$L"; }
die() { say "SQT_FAIL $*"; exit 1; }
request_drain() {
  touch "$DRAIN"
  for c in "$COL/control" "$CTL_R"; do [ -e "$c" ] && echo drain > "$c"; done
  return 0
}
if [ "$ACTION" = drain ]; then
  request_drain
  say "SQT_DRAIN_REQUESTED (control files: $COL/control $CTL_R)"
  if [ "${2:-}" = --wait ]; then
    exec 9>>"$LOCK"; flock 9 && say "SQT_DRAIN_WAITED runner gone, GPU free"
  fi
  exit 0
fi
GPU=$ACTION
[[ "$GPU" =~ ^[0-9]+$ ]] || die "first argument: a GPU index or drain"
exec 9>>"$LOCK"; flock -n 9 || die "another bs2_seqa_test.sh holds $LOCK"
rm -f "$DRAIN"  # a restart is explicit: an old drain request never stops the new run
HOST_ENV=(CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU" TMPDIR=/mnt/sdc/envs/tmp
          XDG_CACHE_HOME=/mnt/sdc/envs/xdg_cache HF_HUB_OFFLINE=1 "PYTHONPATH=$OMK" OMP_NUM_THREADS=8)
child=0
on_term() { say "SQT_SIGNAL -> drain"; request_drain; [ "$child" -gt 0 ] && kill -TERM "$child" 2>/dev/null; }
trap on_term TERM INT
run_stage() {  # the stage in the background so a signal reaches the trap; returns the stage's exit code
  "$@" >> "$L" 2>&1 < /dev/null &
  child=$!
  local rc
  while :; do wait "$child"; rc=$?; kill -0 "$child" 2>/dev/null || break; done
  child=0
  return "$rc"
}
drained() { say "SQT_DRAINED stage $1"; exit 75; }
check_drain() { [ -e "$DRAIN" ] && drained "$1"; return 0; }
gpu_free() {
  local used
  used=$(CUDA_DEVICE_ORDER=PCI_BUS_ID nvidia-smi --id="$GPU" --query-gpu=memory.used --format=csv,noheader,nounits)
  [ "${used:-99999}" -lt 1024 ] || die "GPU $GPU has ${used} MiB in use (the chain's gate / stage B?): not sharing it"
}
pyok() { env "${HOST_ENV[@]}" "$PY" -c "$1" "${@:2}" 2>>"$L"; }
LLAMA_CPP=$(cd "$LLAMA_CPP" && pwd) || die "no llama.cpp at $LLAMA_CPP"
n=$(find "$SEEDS" -maxdepth 1 -name 'layer_*.pt' 2>/dev/null | wc -l)
[ "$n" -ge 120 ] && [ -s "$V/kfac_round.b.json" ] || die "seeds incomplete ($n files, kfac_round.b.json)"
cd "$OMK" || die "no tree"
say "SQT_START tree $(cat "$OMK/COMMIT" 2>/dev/null || echo ?) gpu $GPU layers $LAYERS seeds $SEEDS ($n files)"

# 1. collect ------------------------------------------------------------------------------------------------------
col_done() { pyok 'import sys; from pathlib import Path; from omk_qad.kfac_seqa import done_marker, parse_layers
sys.exit(0 if done_marker(Path(sys.argv[1]), parse_layers(sys.argv[2], 10**6)) else 1)' "$COL" "$LAYERS"; }
if col_done; then
  say "SQT_SKIP collect: $COL/DONE.json verified"
else
  check_drain collect
  gpu_free
  run_stage env "${HOST_ENV[@]}" "$PY" -W ignore -m omk_qad.kfac_seqa collect --model "$MODEL" --layout "$LAYOUT" \
    --cache "$CACHE" --llama-cpp "$LLAMA_CPP" --imatrix "$CACHE/imatrix.gguf" --ple-table "$TABLE" \
    --init-latents "$SEEDS" --out "$COL" --windows 512 --seq 2048 --seed 1 --layers "$LAYERS" --keys gu,dn \
    --match-factors "$K/factors"
  rc=$?
  [ "$rc" = 75 ] && drained "collect (snapshot $COL/snapshot.pt)"
  [ "$rc" != 0 ] && [ -e "$DRAIN" ] && drained "collect (exit $rc during the drain: resumes from the last snapshot)"
  [ "$rc" = 0 ] || die "collect exit $rc (log $L)"
  col_done || die "collect exited 0 without a verified $COL/DONE.json"
  say "SQT_COLLECTED $COL"
fi

# 2. merge --------------------------------------------------------------------------------------------------------
mrg_done() { pyok 'import json, sys
from omk_qad.kfac_seqa import parse_layers
m = json.load(open(sys.argv[1] + "/meta.json"))["seq_a"]["merged"]
sys.exit(0 if all(f"layer_{j:02d}.pt" in m for j in parse_layers(sys.argv[2], 10**6)) else 1)' "$MRG" "$LAYERS"; }
if mrg_done; then
  say "SQT_SKIP merge: $MRG verified"
else
  check_drain merge
  [ -e "$MRG" ] && die "$MRG exists but does not hold the merged layers $LAYERS: look before removing it"
  run_stage env "${HOST_ENV[@]}" "$PY" -m omk_qad.kfac_seqa merge --base "$K/factors" --seq-a "$COL" --out "$MRG"
  rc=$?
  [ "$rc" != 0 ] && [ -e "$DRAIN" ] && drained "merge (interrupted: rebuilt from .partial on resume)"
  [ "$rc" = 0 ] && mrg_done || die "merge exit $rc"
  say "SQT_MERGED $MRG"
fi

# 3. round, one layer per process ---------------------------------------------------------------------------------
KR=(--base-hf "$MODEL" --imatrix "$CACHE/imatrix.gguf" --qtype PTQ1_0 --stems qwen_routed --ternary-layout "$LAYOUT"
    --imatrix-folded "$CACHE/imatrix.folded.pt" --method gptq --ste 40 --lr 0.01 --device cuda:0 --control "$CTL_R")
mkdir -p "$OUTSEEDS"
for arm in seq bf16; do
  if [ "$arm" = seq ]; then FAC=$MRG; OTHER=$K/factors; else FAC=$K/factors; OTHER=$MRG; fi
  for j in ${LAYERS//,/ }; do
    d=$ST/$arm/L$j; jj=$(printf %02d "$j")
    if [ -s "$d/DONE" ]; then say "SQT_SKIP round $arm layer $j: $d/DONE"; continue; fi
    check_drain "round $arm before layer $j"
    gpu_free
    rm -rf "$d"; mkdir -p "$d"  # never a half layer: the staging dir is ours and unmarked
    lat=(); [ "$arm" = seq ] && lat=(--save-latents "$d/lat")
    run_stage env "${HOST_ENV[@]}" "$PY" -W ignore -m omk_qad.kfac_round "${KR[@]}" --factors "$FAC" \
      --score-factors "$OTHER" --layers "$j" --report "$d/report.json" "${lat[@]}"
    rc=$?
    [ "$rc" != 0 ] && [ -e "$DRAIN" ] && drained "round $arm layer $j (interrupted: redone on resume)"
    [ "$rc" = 0 ] || die "round $arm layer $j exit $rc"
    pyok 'import json, sys; r = json.load(open(sys.argv[1]))
sys.exit(0 if str(sys.argv[2]) in {str(k) for k in r["per_layer"]} and "under" in r else 1)' "$d/report.json" "$j" \
      || die "round $arm layer $j: report incomplete"
    if [ "$arm" = seq ]; then
      ls "$d/lat/layer_$jj".*pt >/dev/null 2>&1 || ls "$d/lat/layer_$jj.pt" >/dev/null 2>&1 \
        || die "round seq layer $j: no latents in $d/lat"
      rm -f "$OUTSEEDS/layer_$jj.pt" "$OUTSEEDS/layer_$jj".*.pt  # a crash between move and marker left these
      mv "$d"/lat/layer_"$jj"*.pt "$OUTSEEDS"/ || die "move latents of layer $j"
    fi
    date -u +%FT%TZ > "$d/DONE"
    say "SQT_ROUNDED $arm layer $j"
  done
done
check_drain "table"

# 4. table: the per-layer reports summed (each total is a sum over layers) --------------------------------------------
"$PY" - "$ST" "$LAYERS" <<'PY' | tee -a "$L"
import json, sys
st, layers = sys.argv[1], [int(x) for x in sys.argv[2].split(",")]
def tot(arm, under, stem=None):
    s = 0.0
    for j in layers:
        r = json.load(open(f"{st}/{arm}/L{j}/report.json"))
        r = r["under"] if under else r
        s += (r["total_by_stem"][stem] if stem else r["total"])["final"]["kfac"]
    return s
stems = list(json.load(open(f"{st}/bf16/L{layers[0]}/report.json"))["total_by_stem"])
print("SQT_TABLE K-FAC error (lower = better); seeds x factors     under BF16 A     under student A")
for st_ in stems + [None]:
    bb, bs, sb, ss = tot("bf16", False, st_), tot("bf16", True, st_), tot("seq", True, st_), tot("seq", False, st_)
    print(f"SQT_ROW {st_ or 'all':15s} BF16-A seeds {bb:.5f} | {bs:.5f}    student-A seeds {sb:.5f} | {ss:.5f}    "
          f"under student A: {ss / max(bs, 1e-30):.3f}x")
PY
say "SQT_DONE reports $ST/{seq,bf16}/L*/report.json, seeds $OUTSEEDS"
