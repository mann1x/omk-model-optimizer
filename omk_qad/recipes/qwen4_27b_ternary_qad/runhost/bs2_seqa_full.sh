#!/bin/bash
# bm-926 v2: the FULL sequential seed set (owner 2026-12-18 23:30 CET: "7% is not peanuts ... let's do it").
# Test 1 (bs2_seqa_test.sh, layers 8 + 33): seeds rounded on the student's A are 0.930x the BF16-A seeds under the
# student's A (gate 0.914, up 0.917, down 0.962). This builds them for all 40 layers -> $V/seeds_seqa_full, a drop-in
# for the chain's SEEDS= (stage B --init-latents, the gate's seeded init eval): same writer (kfac_round
# --save-latents), same flags, same 120 files; checked file by file against $V/seeds (SQF_DROPIN).
#
#   1. collect   omk_qad.kfac_seqa collect gu_A + dn_A of all 40 layers in the seeded step-0 student ($V/seeds), the
#                BF16 factors' 512 windows x 2048 / seed 1 (--match-factors). The layers are split into one part per
#                GPU of the FIRST launch (0,1: 0-19 | 20-39, one process each; 0: 0-39 in passes) -> $K/seqa_full.parts/
#                p<i>; passes sized from free GPU memory (margin 8 GiB: 20 layers = 64 GiB of fp32 sums + 15 GiB student)
#   2. assemble  the parts' layer files hard-linked into $K/seqa_full (+ meta, DONE.json)
#   3. merge     $K/factors with those A -> $K/factors_seqa_full (G, n, meta kept)
#   4. round     SEQ arm only: kfac_round GPTQ + STE 40 @ lr 0.01 on the merged factors (= how $V/seeds was made), one
#                process per part, per-layer resumable (layer_NN.done.json) -> $V/seeds_seqa_full, reports
#                $R.round.p<i>.json, also scored under the BF16 factors (--score-factors, free)
#   5. dropin    $V/seeds_seqa_full vs $V/seeds: same files, same stems / qtype / method / basis / block / signs /
#                ternary method / latent shape + dtype, every layer's done marker -> SQF_DROPIN OK ($R.dropin.json)
#   6. score     (report only; a failure here is SQF_SCORE_SKIPPED, never a failed run) the CURRENT seeds re-encoded
#                as the trainer serves them (kfac_round --score-latents, no rounding) under the student's A and the
#                BF16 A; a self-check first: the new seeds scored the same way must reproduce their own round report
#   7. table     SQF_LAYER per layer, SQF_STEM / SQF_TOTAL: K-FAC error under the student's A, current vs sequential
#
# usage: bs2_seqa_full.sh GPUS            GPUS = 0,1 | 0 | 1: run, or resume (a GPU with > 1 GiB in use is refused)
#        bs2_seqa_full.sh drain [--wait]  every running stage stops at its next safe point; rerun GPUS = resume
#        bs2_seqa_full.sh status          markers + last lines
#
# Drain / resume contract (as bs2_seqa_test.sh; owner 2026-12-18 19:23 CET):
#   drain     touches $R.drain; every stage process gets it as OMK_DRAIN_FILE (runctl reads it at every boundary, so a
#             drain that lands while a stage is still starting is not lost). collect: before its next window (~11 s),
#             then the accumulator snapshot is written (20 layers = 64 GB: ~1 min at 1 GB/s); merge: before its next
#             layer file; round / score: the layer in progress finishes (~110 s round, seconds score). SQT-style
#             `SQF_DRAINED stage <stage>`, exit 75, no process left on a GPU.
#   resume    the same command (any GPU list: the part split of the first launch is kept in $R.split, parts are dealt
#             to the GPUs given); $R.drain cleared at start; a stage is skipped only on a verified marker (collect:
#             each part's DONE.json with layer file sizes; assemble: $K/seqa_full DONE.json; merge: the final dir,
#             renamed whole, meta.seq_a listing every layer; round: every layer's done marker + the part report
#             covering its layers; dropin: $R.dropin.json); the interrupted collect continues from its snapshot.
#   SIGTERM / crash   SIGTERM (runner or stage) = drain. A crash or kill -9: collect resumes from its last periodic
#             snapshot (every 30 min here; a torn snapshot restarts that pass), merge from its .partial, round from
#             its last finished layer. Nothing partial is ever taken as done.
# Env overrides (the CPU check, tiny_seqa_full_runner_check.sh): SQF_V SQF_MODEL SQF_PY SQF_NVSMI SQF_LAYERS SQF_WINDOWS
# Another run (run 9, bs2_run9_stageA.sh): SQF_CACHE SQF_K SQF_SEEDS SQF_TABLE SQF_OUTSEEDS SQF_R (defaults = the v2 run)
set -uo pipefail
ACTION=${1:?usage: bs2_seqa_full.sh GPUS (0,1 | 0) | drain [--wait] | status}
Q=/mnt/sdc/ml/qwen4; V=${SQF_V:-$Q/ternary_v2}; K=${SQF_K:-$V/kfac}; MODEL=${SQF_MODEL:-$Q/release/Qwen4-27B-A3B-Coder}
CACHE=${SQF_CACHE:-$V/cache_27b_razor}; LAYOUT=$V/layout/layout_v2_experts_ptq1_mtp.pt; SEEDS=${SQF_SEEDS:-$V/seeds}
TABLE=${SQF_TABLE:-$V/ple_table/Qwen4-27B-A3B-Coder.ple_tern.safetensors}; LLAMA_CPP=/mnt/sdc/ml/llama.cpp-b12386
PY=${SQF_PY:-/mnt/sdc/envs/omk-modelopt-q4/bin/python}; NVSMI=${SQF_NVSMI:-nvidia-smi}
ALL=${SQF_LAYERS:-0-39}; WINDOWS=${SQF_WINDOWS:-512}
OMK=$(cd "$(dirname "$0")/../../../.." && pwd)
COLR=$K/seqa_full.parts; COL=$K/seqa_full; MRG=$K/factors_seqa_full; OUTSEEDS=${SQF_OUTSEEDS:-$V/seeds_seqa_full}; R=${SQF_R:-$V/seqa_full}
L=$R.log; DRAIN=$R.drain
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$L"; }
die() { say "SQF_FAIL $*"; exit 1; }
lo=${ALL%-*}; hi=${ALL#*-}

if [ "$ACTION" = drain ]; then
  touch "$DRAIN"
  say "SQF_DRAIN_REQUESTED ($DRAIN)"
  if [ "${2:-}" = --wait ]; then exec 9>>"$R.lock"; flock 9 && say "SQF_DRAIN_WAITED runner gone, GPUs free"; fi
  exit 0
fi
if [ "$ACTION" = status ]; then
  for f in "$R.split" "$COL/DONE.json" "$MRG/meta.json" "$R.dropin.json" "$R.drain"; do
    printf '%-60s %s\n' "$f" "$([ -e "$f" ] && echo present || echo -)"
  done
  ls "$COLR"/p*/DONE.json "$COLR"/p*/snapshot/head.json 2>/dev/null
  echo "seeds: $(find "$OUTSEEDS" -maxdepth 1 -name 'layer_*.done.json' 2>/dev/null | wc -l) layers done"
  grep -a -E '^\[.*SQF_' "$L" 2>/dev/null | tail -n 8
  exit 0
fi
[[ "$ACTION" =~ ^[0-9]+(,[0-9]+)*$ ]] || die "first argument: a GPU list (0,1 | 0), drain or status"
IFS=, read -r -a GPUS <<< "$ACTION"
NG=${#GPUS[@]}
exec 9>>"$R.lock"; flock -n 9 || die "another bs2_seqa_full.sh holds $R.lock"
rm -f "$DRAIN"  # a restart is explicit: an old drain request never stops the new run
HOST_ENV=(CUDA_DEVICE_ORDER=PCI_BUS_ID TMPDIR=/mnt/sdc/envs/tmp XDG_CACHE_HOME=/mnt/sdc/envs/xdg_cache HF_HUB_OFFLINE=1
          "PYTHONPATH=$OMK" OMP_NUM_THREADS=8 "OMK_DRAIN_FILE=$DRAIN")
trap 'say "SQF_SIGNAL -> drain"; touch "$DRAIN"' TERM INT
drained() { say "SQF_DRAINED stage $1"; exit 75; }
check_drain() { [ -e "$DRAIN" ] && drained "$1"; return 0; }
U() { env "${HOST_ENV[@]}" CUDA_VISIBLE_DEVICES= "$PY" "$OMK/omk_qad/recipes/qwen4_27b_ternary_qad/seqa_full_util.py" "$@" 2>>"$L"; }
gpu_free() {  # GPU index -> 0 when (nearly) empty
  local used
  used=$(CUDA_DEVICE_ORDER=PCI_BUS_ID $NVSMI --id="$1" --query-gpu=memory.used --format=csv,noheader,nounits)
  [ "${used:-99999}" -lt 1024 ] || { say "SQF_GPU_BUSY gpu $1 has ${used} MiB in use: not sharing it"; return 1; }
}
cpus() { [ "$NG" -gt 1 ] && [ "$(nproc)" -ge $((16 * NG)) ] && echo "taskset -c $((16 * $1))-$((16 * $1 + 15))"; }

cd "$OMK" || die "no tree $OMK"
LLAMA_CPP=$(cd "$LLAMA_CPP" 2>/dev/null && pwd) || LLAMA_CPP=/mnt/sdc/ml/llama.cpp-b12386
n=$(find "$SEEDS" -maxdepth 1 -name 'layer_*.pt' 2>/dev/null | wc -l)
[ "$n" -ge $((3 * (hi - lo + 1))) ] || die "the current seeds $SEEDS have $n files, expected 3 a layer (the collect's student is seeded with them)"

# the part split of the first launch (a resume on another GPU list deals the same parts to the GPUs it has)
if [ ! -s "$R.split" ]; then
  parts=(); span=$((hi - lo + 1))
  for ((i = 0; i < NG; i++)); do parts+=("$((lo + i * span / NG))-$((lo + (i + 1) * span / NG - 1))"); done
  echo "${parts[*]}" > "$R.split.tmp" && mv "$R.split.tmp" "$R.split"
fi
read -r -a PARTS < "$R.split"
NP=${#PARTS[@]}
say "SQF_START tree $(cat "$OMK/COMMIT" 2>/dev/null || echo ?) gpus ${GPUS[*]} parts ${PARTS[*]} seeds $SEEDS ($n files)"

# run STAGE over the parts: worker g takes parts g, g+NG, ... on GPUS[g]; each stage_STAGE P GPU WIDX returns
# 0 (done) | 75 (drained) | other (failed). A failed worker drains the others so they stop at a safe point.
# run_parts STAGE [soft]: returns 0 | 75 (drained) | 1 (failed: with soft the caller decides, else SQF_FAIL)
run_parts() {
  local stage=$1 soft=${2:-} g p rc st fail=0 drn=0
  rm -f "$R.$stage".w*.rc
  for ((g = 0; g < NG; g++)); do
    (
      trap '' TERM INT  # the runner's trap turns a signal into the drain file; the stage drains on it
      for ((p = g; p < NP; p += NG)); do
        "stage_$stage" "$p" "${GPUS[g]}" "$g"; rc=$?
        [ "$rc" = 0 ] || { echo "$rc" > "$R.$stage.w$g.rc"; exit 0; }
      done
      echo 0 > "$R.$stage.w$g.rc"
    ) &
  done
  while :; do
    st=0
    for ((g = 0; g < NG; g++)); do
      [ -s "$R.$stage.w$g.rc" ] || { st=1; continue; }
      rc=$(cat "$R.$stage.w$g.rc")
      if [ "$rc" != 0 ] && [ "$rc" != 75 ] && [ ! -e "$DRAIN" ] && [ "$fail" = 0 ]; then
        say "SQF_WORKER_FAILED $stage worker $g exit $rc: stopping the others at their next safe point"
        fail=$rc; touch "$DRAIN.$stage"
      fi
    done
    [ "$st" = 0 ] && break
    [ -e "$DRAIN.$stage" ] && [ ! -e "$DRAIN" ] && touch "$DRAIN"
    sleep 2
  done
  wait
  for ((g = 0; g < NG; g++)); do
    rc=$(cat "$R.$stage.w$g.rc")
    [ "$rc" = 75 ] && drn=1
    [ "$rc" != 0 ] && [ "$rc" != 75 ] && fail=$rc
  done
  rm -f "$R.$stage".w*.rc
  if [ -e "$DRAIN.$stage" ]; then  # our own stop after a failure, not an owner's drain
    rm -f "$DRAIN.$stage" "$DRAIN"; drn=0
  fi
  if [ "$fail" != 0 ]; then
    [ -n "$soft" ] && return 1
    die "$stage: a worker failed (exit $fail; logs $R.$stage.p*.log)"
  fi
  { [ "$drn" = 1 ] || [ -e "$DRAIN" ]; } && return 75
  return 0
}

# ---- 1. collect ----------------------------------------------------------------------------------------------------
col_done() { U col-done "$1" "$2"; }
stage_collect() {
  local p=$1 gpu=$2 w=$3 d=$COLR/p$1 spec=${PARTS[$1]} rc
  if col_done "$d" "$spec"; then say "SQF_SKIP collect part $p ($spec): $d/DONE.json verified"; return 0; fi
  [ -e "$DRAIN" ] && return 75
  gpu_free "$gpu" || return 3
  say "SQF_COLLECT part $p layers $spec gpu $gpu"
  # shellcheck disable=SC2046
  env "${HOST_ENV[@]}" CUDA_VISIBLE_DEVICES="$gpu" $(cpus "$w") "$PY" -W ignore -m omk_qad.kfac_seqa collect \
    --model "$MODEL" --layout "$LAYOUT" --cache "$CACHE" --llama-cpp "$LLAMA_CPP" --imatrix "$CACHE/imatrix.gguf" \
    --ple-table "$TABLE" --init-latents "$SEEDS" --out "$d" --windows "$WINDOWS" --seq 2048 --seed 1 \
    --layers "$spec" --keys gu,dn --match-factors "$K/factors" --margin-gib 8 --snapshot-minutes 30 \
    >> "$R.collect.p$p.log" 2>&1 < /dev/null
  rc=$?
  [ "$rc" = 0 ] && { col_done "$d" "$spec" || { say "SQF_FAIL collect part $p exit 0 without DONE.json"; rc=4; }; }
  [ "$rc" = 0 ] && say "SQF_COLLECTED part $p ($spec)"
  [ "$rc" != 0 ] && [ -e "$DRAIN" ] && rc=75  # killed during a drain: resumes from its last snapshot
  return "$rc"
}
if col_done "$COL" "$ALL"; then
  say "SQF_SKIP collect + assemble: $COL/DONE.json verified"
else
  check_drain collect
  mkdir -p "$COLR"
  run_parts collect; [ $? = 75 ] && drained collect
  # ---- 2. assemble -------------------------------------------------------------------------------------------------
  [ -e "$COL" ] && die "$COL exists without a verified DONE.json: look before removing it"
  # shellcheck disable=SC2046
  U assemble "$COL" "$ALL" $(for ((p = 0; p < NP; p++)); do echo "$COLR/p$p"; done) | tee -a "$L" \
    && [ "${PIPESTATUS[0]}" = 0 ] || die "assemble $COL"
  col_done "$COL" "$ALL" || die "assembled $COL does not verify"
  say "SQF_ASSEMBLED $COL ($NP parts)"
fi

# ---- 3. merge ------------------------------------------------------------------------------------------------------
mrg_done() { U merge-done "$MRG" "$ALL"; }
if mrg_done; then
  say "SQF_SKIP merge: $MRG verified"
else
  check_drain merge
  [ -e "$MRG" ] && die "$MRG exists but does not hold every merged layer: look before removing it"
  say "SQF_MERGE $K/factors + $COL -> $MRG"
  env "${HOST_ENV[@]}" CUDA_VISIBLE_DEVICES= "$PY" -m omk_qad.kfac_seqa merge --base "$K/factors" --seq-a "$COL" --out "$MRG" \
    >> "$R.merge.log" 2>&1 < /dev/null &
  wait $!; rc=$?
  while kill -0 $! 2>/dev/null; do wait $!; rc=$?; done  # a signal interrupted the wait: the merge drains on its own
  [ "$rc" = 75 ] && drained "merge (resumes from $MRG.partial)"
  [ "$rc" != 0 ] && [ -e "$DRAIN" ] && drained "merge (exit $rc during the drain: resumes from $MRG.partial)"
  [ "$rc" = 0 ] && mrg_done || die "merge exit $rc (log $R.merge.log)"
  say "SQF_MERGED $MRG"
fi

# ---- 4. round, SEQ arm ---------------------------------------------------------------------------------------------
KR=(--base-hf "$MODEL" --imatrix "$CACHE/imatrix.gguf" --qtype PTQ1_0 --stems qwen_routed --ternary-layout "$LAYOUT"
    --imatrix-folded "$CACHE/imatrix.folded.pt" --method gptq --ste 40 --lr 0.01 --device cuda:0)
round_done() { U round-done "$R.round.p$1.json" "${PARTS[$1]}" "$OUTSEEDS"; }
stage_round() {
  local p=$1 gpu=$2 w=$3 spec=${PARTS[$1]} rc
  if round_done "$p"; then say "SQF_SKIP round part $p ($spec)"; return 0; fi
  [ -e "$DRAIN" ] && return 75
  gpu_free "$gpu" || return 3
  rm -f "$R.round.p$p.json"
  say "SQF_ROUND part $p layers $spec gpu $gpu"
  # shellcheck disable=SC2046
  env "${HOST_ENV[@]}" CUDA_VISIBLE_DEVICES="$gpu" $(cpus "$w") "$PY" -W ignore -m omk_qad.kfac_round "${KR[@]}" \
    --factors "$MRG" --score-factors "$K/factors" --layers "$spec" --save-latents "$OUTSEEDS" \
    --report "$R.round.p$p.json" --control "$R.round.p$p.control" >> "$R.round.p$p.log" 2>&1 < /dev/null
  rc=$?
  [ "$rc" = 0 ] && { round_done "$p" || { say "SQF_FAIL round part $p exit 0, outputs incomplete"; rc=4; }; }
  [ "$rc" = 0 ] && say "SQF_ROUNDED part $p ($spec)"
  [ "$rc" != 0 ] && [ -e "$DRAIN" ] && rc=75
  return "$rc"
}
check_drain round
run_parts round; [ $? = 75 ] && drained round

# ---- 5. drop-in check against $V/seeds -------------------------------------------------------------------------------
if [ -s "$R.dropin.json" ]; then
  say "SQF_SKIP dropin: $R.dropin.json"
else
  U dropin "$SEEDS" "$OUTSEEDS" "$ALL" "$R.dropin.json" | tee -a "$L"
  [ -s "$R.dropin.json" ] || die "drop-in check (log $L)"
fi
say "SQF_SEEDS_READY $OUTSEEDS (SEEDS=$OUTSEEDS for stage B / the gate's seeded init eval)"

# ---- 6. score the current seeds (report only) ------------------------------------------------------------------------
score_done() { U score-done "$1" "$2"; }
stage_score() {
  local p=$1 gpu=$2 w=$3 spec=${PARTS[$1]} rc
  if score_done "$R.score_cur.p$p.json" "$spec"; then say "SQF_SKIP score part $p"; return 0; fi
  [ -e "$DRAIN" ] && return 75
  gpu_free "$gpu" || return 3
  rm -f "$R.score_cur.p$p.json"
  # shellcheck disable=SC2046
  env "${HOST_ENV[@]}" CUDA_VISIBLE_DEVICES="$gpu" $(cpus "$w") "$PY" -W ignore -m omk_qad.kfac_round "${KR[@]}" \
    --factors "$MRG" --score-factors "$K/factors" --layers "$spec" --score-latents "$SEEDS" \
    --report "$R.score_cur.p$p.json" --control "$R.score.p$p.control" >> "$R.score.p$p.log" 2>&1 < /dev/null
  rc=$?
  [ "$rc" = 0 ] && { score_done "$R.score_cur.p$p.json" "$spec" || rc=4; }
  [ "$rc" != 0 ] && [ -e "$DRAIN" ] && rc=75
  return "$rc"
}
SCORE=ok
check_drain score
# the scorer's self-check: the NEW seeds re-encoded must reproduce their own round report (layer $lo)
if [ ! -s "$R.scorecheck.ok" ]; then
  if gpu_free "${GPUS[0]}"; then
    env "${HOST_ENV[@]}" CUDA_VISIBLE_DEVICES="${GPUS[0]}" "$PY" -W ignore -m omk_qad.kfac_round "${KR[@]}" \
      --factors "$MRG" --layers "$lo" --score-latents "$OUTSEEDS" --report "$R.scorecheck.json" \
      --control "$R.score.check.control" >> "$R.score.check.log" 2>&1 < /dev/null; rc=$?
    [ "$rc" != 0 ] && [ -e "$DRAIN" ] && drained "score (self-check)"
    if [ "$rc" = 0 ] && U scorecheck "$R.scorecheck.json" "$lo" "$R".round.p*.json | tee -a "$L" \
       && [ "${PIPESTATUS[0]}" = 0 ]; then
      date -u +%FT%TZ > "$R.scorecheck.ok"
    else
      SCORE="self-check failed (exit $rc, log $R.score.check.log)"
    fi
  else
    SCORE="GPU ${GPUS[0]} busy"
  fi
fi
if [ "$SCORE" = ok ]; then
  run_parts score soft; rc=$?
  [ "$rc" = 75 ] && drained score
  [ "$rc" != 0 ] && SCORE="scoring failed (logs $R.score.p*.log)"
fi
[ "$SCORE" = ok ] || say "SQF_SCORE_SKIPPED $SCORE: the table shows the sequential seeds only"

# ---- 7. table --------------------------------------------------------------------------------------------------------
U table "$R" "$NP" "$([ "$SCORE" = ok ] && echo score)" | tee -a "$L"
say "SQF_DONE seeds $OUTSEEDS, reports $R.round.p*.json $R.score_cur.p*.json"
