#!/bin/bash
# bm-926 ternary v2 (experts only) on bs2, everything after the Razor teacher cache, one stage after another. Every stage
# is skipped when its output exists, so a rerun of this script resumes; stop = `bs2_v2_chain.sh drain` (drains the
# stage that runs, then the chain exits at the next stage boundary). Log lines V2C_*, log $V/v2_chain.log.
#   1. scores  the Razor IQ2_XXS / IQ2_M GGUFs on the v2 eval set (305 windows), one per GPU: the bar for v2
#   2. kfac    K-FAC factors of the routed experts on the BF16 27B: --check-only smoke, then layers 0-19 on GPU0 and
#              20-39 on GPU1 (two out dirs, merged by links into $V/kfac/factors)
#   3. round   omk_qad.kfac_round --qtype PTQ1_0 in the v2 layout's folded basis (GPTQ + STE 40 steps at lr 0.01: the 2026-12-18 sweep, ~1 % over GPTQ alone; damping 0.001-0.1 changes nothing), seeds -> $V/seeds
#              (two halves, one per GPU); then the factors are archived to a private HF repo (archive_to_hf.sh, deletes
#              nothing; the local copy goes after AR_VERIFIED, by hand, logged)
#   4. gate    the trainer's step-0 eval (EVAL init, 305 windows) of the unseeded experts-only student (plain
#              ternarization), then drained
#   5. stageB  experts-only QAD from the K-FAC seed, 2 epochs (owner 2026-12-18 10:26 CET). Its own step-0 eval is the
#              seeded number: klk below the plain one -> it keeps training (V2C_GATE_PASS, owner: launch directly);
#              otherwise it is drained and the chain stops (V2C_GATE_FAIL, report to the owner)
# Both GPUs belong to this chain from stage 1 on (claims are taken on solidpc by the operator, not here).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); R=$(dirname "$HERE")
export OMK=${OMK:-$(cd "$R/../../.." && pwd)}
Q=/mnt/sdc/ml/qwen4; V=$Q/ternary_v2; PY=/mnt/sdc/envs/omk-modelopt-q4/bin/python
MODEL=$Q/release/Qwen4-27B-A3B-Coder; CACHE=$V/cache_27b_razor
LAYOUT=$V/layout/layout_v2_experts_ptq1_mtp.pt; K=$V/kfac; SEEDS=$V/seeds; L=$V/v2_chain.log
HOST_ENV=(CUDA_DEVICE_ORDER=PCI_BUS_ID TMPDIR=/mnt/sdc/envs/tmp XDG_CACHE_HOME=/mnt/sdc/envs/xdg_cache HF_HUB_OFFLINE=1
          PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$OMK)
# stage B / the gate run through run.sh with the v2 paths (the recipe's command line, nothing new)
export RUN=$V CORPUS=$Q/corpus_27b_razor WINDOWS=$V/windows_27b_razor_16384 CACHE LAYOUT
export N_TRAIN=$(wc -l < "$V/windows_27b_razor_16384/train.roles.jsonl") N_EVAL=$(wc -l < "$V/windows_27b_razor_16384/eval.roles.jsonl")
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$L"; }
die() { say "V2C_FAIL $*"; exit 1; }
CTL=(env PYTHONPATH=$OMK "$PY" -m omk_qad.runctl)
drained() { [ "$(cat "$V/v2_chain.control" 2>/dev/null)" = drain ]; }
if [ "${1:-}" = drain ]; then  # stop the chain: the running stage drains, the chain exits at the next boundary
  echo drain > "$V/v2_chain.control"
  for d in "$K/fac_a" "$K/fac_b" "$V/gate_plain" "$V/run2"; do [ -e "$d" ] && "${CTL[@]}" drain "$d" 2>&1 | tail -n 1; done
  for f in "$SEEDS".control.a "$SEEDS".control.b; do [ -e "$f" ] && echo drain > "$f"; done
  exit 0
fi
rm -f "$V/v2_chain.control"
cd "$OMK" || die "no tree $OMK"
say "V2C_START tree $(cat "$OMK/COMMIT" 2>/dev/null) n_train $N_TRAIN n_eval $N_EVAL"
[ -s "$CACHE/cache.json" ] || die "the cache is not finished ($CACHE/cache.json missing)"
[ -s "$LAYOUT" ] || die "no v2 layout (runhost/bs2_layout_v2.sh)"

# ---- 1. IQ2 scores on the v2 eval set -------------------------------------------------------------------------------
S=$V/gguf_score; mkdir -p "$S"
lane() {  # GPU NAME FILE CORES
  [ -s "$S/$2.s1.json" ] && return 0
  env OMK="$OMK" S="$S" EVAL="$CACHE/eval.pt" BIN=$Q/gguf_score/llama_topk_b12386 CORES="$4" CUDA_VISIBLE_DEVICES="$1" \
    CUDA_DEVICE_ORDER=PCI_BUS_ID bash "$HERE/bs2_score_gguf.sh" cuda:0 1 "$2=$3" > "$S/$2.lane.log" 2>&1
}
lane 0 IQ2_XXS "$Q/gguf_27b/Qwen4-27B-A3B-Coder-IQ2_XXS.gguf" 0-15 & p0=$!
lane 1 IQ2_M "$Q/gguf_27b/Qwen4-27B-A3B-Coder-IQ2_M.gguf" 16-31 & p1=$!
wait $p0; wait $p1
for n in IQ2_XXS IQ2_M; do
  [ -s "$S/$n.s1.json" ] || die "score $n: $(tail -n 2 "$S/$n.lane.log" | tr '\n' ' ' | cut -c1-200)"
  say "V2C_SCORE $n $("$PY" -c "import json,sys; d=json.load(open(sys.argv[1])); print('klk %.4f top1 %.4f rows %d' % (d['klk'], d['top1'], d['rows']))" "$S/$n.s1.json")"
done
drained && { say "V2C_DRAINED after scores"; exit 0; }

# ---- 2. K-FAC factors -------------------------------------------------------------------------------------------------
mkdir -p "$K"
# --layers-per-pass 2 (measured 2026-12-18 on bs2, 95 GiB GPU): weights 50.3 GiB (the n-gram table stays in host RAM,
# 38 GiB), one 2,048-token forward + backward ~30 GiB, accumulators ~4 GiB per layer: 1 layer peaked at 85.4 GiB, 5 OOMed.
# 2.77 s/window -> 512 windows = ~24 min per pass, 10 passes per GPU = ~4 h.
KF=(--model "$MODEL" --cache "$CACHE" --device cuda:0 --windows 512 --seq 2048 --seed 1 --layers-per-pass "${KFAC_LPP:-2}"
    --down-g diag --ple-table host)
if [ ! -s "$K/factors/meta.json" ]; then
  if ! grep -q KFAC_SMOKE_OK "$L"; then
    env "${HOST_ENV[@]}" CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 taskset -c 0-15 "$PY" -W ignore -m omk_qad.kfac "${KF[@]}" \
      --out "$K/smoke" --check-only > "$K/smoke.log" 2>&1 || die "kfac --check-only: $(tail -n 3 "$K/smoke.log" | tr '\n' ' ' | cut -c1-300)"
    say "V2C_KFAC_SMOKE_OK $(grep -a -i "self.check\|SELF_CHECK" "$K/smoke.log" | tail -n 1 | cut -c1-200)"
  fi
  env "${HOST_ENV[@]}" CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 taskset -c 0-15 "$PY" -W ignore -m omk_qad.kfac "${KF[@]}" \
    --out "$K/fac_a" --layers 0-19 >> "$K/fac_a.log" 2>&1 < /dev/null & p0=$!
  env "${HOST_ENV[@]}" CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=8 taskset -c 16-31 "$PY" -W ignore -m omk_qad.kfac "${KF[@]}" \
    --out "$K/fac_b" --layers 20-39 >> "$K/fac_b.log" 2>&1 < /dev/null & p1=$!
  wait $p0; r0=$?; wait $p1; r1=$?
  grep -aq KFAC_DRAINED "$K/fac_a.log" "$K/fac_b.log" && { say "V2C_DRAINED in kfac (rerun resumes)"; exit 0; }
  [ $r0 = 0 ] && [ $r1 = 0 ] || die "kfac a rc $r0 b rc $r1: $(tail -n 2 "$K/fac_a.log" "$K/fac_b.log" | tr '\n' ' ' | cut -c1-300)"
  n=$(ls "$K"/fac_a/layer_*.pt "$K"/fac_b/layer_*.pt 2>/dev/null | wc -l); [ "$n" = 40 ] || die "kfac: $n of 40 layer files"
  "$PY" - "$K" <<'PY' || die "kfac halves disagree"
import json, sys
k = sys.argv[1]
a, b = (json.load(open(f"{k}/{h}/meta.json")) for h in ("fac_a", "fac_b"))
for key in ("args", "cache_identity", "rows"):
    if a.get(key) != b.get(key):
        sys.exit(f"meta {key} differs")
PY
  mkdir -p "$K/factors"; for f in "$K"/fac_a/layer_*.pt "$K"/fac_b/layer_*.pt; do ln -f "$f" "$K/factors/"; done
  cp "$K/fac_a/meta.json" "$K/factors/meta.json"
  say "V2C_KFAC_DONE 40 layers, $(du -sh "$K/factors" | cut -f1)"
fi
drained && { say "V2C_DRAINED after kfac"; exit 0; }

# ---- 3. ternary rounding -> seeds -------------------------------------------------------------------------------------
KR=(--factors "$K/factors" --base-hf "$MODEL" --imatrix "$CACHE/imatrix.gguf" --qtype PTQ1_0 --stems qwen_routed
    --ternary-layout "$LAYOUT" --imatrix-folded "$CACHE/imatrix.folded.pt" --method gptq --ste "${KR_STE:-40}" --lr "${KR_LR:-0.01}" --save-latents "$SEEDS"
    --device cuda:0)
if [ "$(ls "$SEEDS"/layer_*.pt 2>/dev/null | wc -l)" -lt 40 ] || [ ! -s "$V/kfac_round.b.json" ]; then
  env "${HOST_ENV[@]}" CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 taskset -c 0-15 "$PY" -W ignore -m omk_qad.kfac_round "${KR[@]}" \
    --layers 0-19 --report "$V/kfac_round.a.json" --control "$SEEDS.control.a" >> "$V/kfac_round.a.log" 2>&1 < /dev/null & p0=$!
  env "${HOST_ENV[@]}" CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=8 taskset -c 16-31 "$PY" -W ignore -m omk_qad.kfac_round "${KR[@]}" \
    --layers 20-39 --report "$V/kfac_round.b.json" --control "$SEEDS.control.b" >> "$V/kfac_round.b.log" 2>&1 < /dev/null & p1=$!
  wait $p0; r0=$?; wait $p1; r1=$?
  drained && { say "V2C_DRAINED in rounding (rerun resumes)"; exit 0; }
  [ $r0 = 0 ] && [ $r1 = 0 ] && [ -s "$V/kfac_round.a.json" ] && [ -s "$V/kfac_round.b.json" ] \
    || die "kfac_round a rc $r0 b rc $r1: $(tail -n 2 "$V/kfac_round.a.log" "$V/kfac_round.b.log" | tr '\n' ' ' | cut -c1-300)"
  say "V2C_SEEDS $(ls "$SEEDS"/layer_*.pt | wc -l) files, $(du -sh "$SEEDS" | cut -f1)"
fi
if [ ! -e "$K/archive.started" ]; then  # owner 10:26: archive the factors to HF once the seed exists (deletes nothing)
  touch "$K/archive.started"
  ( setsid nohup bash /mnt/sdc/omk-model-optimizer/code/omnimergekit-e12daa9/recipes/qwen4_35b_a3b_prune/runhost/archive_to_hf.sh \
      "$K/factors" ManniX-ITA/Qwen4-27B-A3B-Coder-Ternary-v2-kfac-factors >> "$K/archive_to_hf.log" 2>&1 < /dev/null & ) > /dev/null 2>&1
  say "V2C_ARCHIVE_STARTED $K/factors -> private HF repo (log $K/archive_to_hf.log)"
fi
drained && { say "V2C_DRAINED after rounding"; exit 0; }

# ---- 4/5. gate: plain step-0 eval, then stage B from the seed ---------------------------------------------------------
# a trainer of OUT dir $1 is running (the pattern comes from the environment, so awk never matches itself)
alive() { O="--out $1" ps -eo args | O="--out $1" awk 'index($0, "omk_qad.trai" "n") && index($0, ENVIRON["O"])' | grep -q .; }
init_klk() { grep -a '^EVAL {"tag": "init"' "$1" 2>/dev/null | tail -n 1 | "$PY" -c "import json,sys; print(json.loads(sys.stdin.read()[5:])['klk'])" 2>/dev/null; }
wait_init() {  # LOG OUTDIR: until the run's EVAL init line (or it died); bounded 3 h
  local n=0; while [ $n -lt 1080 ]; do
    [ -n "$(init_klk "$1")" ] && return 0
    alive "$2" || { sleep 20; [ -n "$(init_klk "$1")" ] && return 0; alive "$2" || return 1; }
    drained && return 2; sleep 10; n=$((n + 1)); done; return 1; }
# the ternarized n-gram table (run.sh's TABLE); v2 reuses v1's (same layout of the table), hard-linked under $V
export TABLE=$V/ple_table/Qwen4-27B-A3B-Coder.ple_tern.safetensors
[ -s "$TABLE" ] || die "gate: $TABLE missing (ln -f the v1 table there)"
PL=$V/gate_plain.log
if [ -z "$(init_klk "$PL")" ]; then
  env OUT="$V/gate_plain" LOG="$PL" WANDB_NAME=q4tern_v2_gate_plain TRAIN_EXTRA="--train-classes routed_experts --no-wandb" \
    bash "$R/run.sh" train & pg=$!
  wait_init "$PL" "$V/gate_plain"; w=$?
  "${CTL[@]}" drain "$V/gate_plain" --wait > /dev/null 2>&1; wait $pg
  # the drain's checkpoint is an untrained throwaway (63 GB): removed, logged
  for f in "$V"/gate_plain/stage*/last.pt "$V"/gate_plain/stage*/ckpt_step*.pt; do
    [ -e "$f" ] && rm -f "$f" && echo "$(date -u +%FT%TZ) rm $f (bm-926 v2 gate run's drain checkpoint, untrained)" >> /mnt/sdc/omk-model-optimizer/DELETED.log
  done
  [ $w = 2 ] && { say "V2C_DRAINED in the gate run"; exit 0; }
  [ $w = 0 ] || die "gate run: no EVAL init ($(grep -a "Error\|SystemExit" "$PL" | tail -n 1 | cut -c1-200))"
fi
KP=$(init_klk "$PL"); say "V2C_GATE_PLAIN init klk $KP"
BL=$V/run2.train.log
if [ -z "$(init_klk "$BL")" ]; then
  ( setsid nohup env OUT="$V/run2" LOG="$BL" WANDB_NAME=q4tern_v2_run2 CACHE_EPOCHS=2 \
      TRAIN_EXTRA="--train-classes routed_experts --init-latents $SEEDS" bash "$R/run.sh" train < /dev/null & ) > /dev/null 2>&1
  say "V2C_STAGEB_LAUNCHED $V/run2 (2 epochs, seeded), log $BL"
  wait_init "$BL" "$V/run2"; w=$?
  [ $w = 2 ] && { say "V2C_DRAINED waiting for stage B's init eval"; exit 0; }
  [ $w = 0 ] || die "stage B: no EVAL init ($(grep -a "Error\|SystemExit\|SEED_FAIL" "$BL" | tail -n 1 | cut -c1-200))"
fi
KS=$(init_klk "$BL")
if "$PY" -c "import sys; sys.exit(0 if float(sys.argv[1]) < float(sys.argv[2]) else 1)" "$KS" "$KP"; then
  say "V2C_GATE_PASS seeded init klk $KS < plain $KP: stage B keeps training ($V/run2)"
else
  say "V2C_GATE_FAIL seeded init klk $KS >= plain $KP: draining stage B, report to the owner"
  "${CTL[@]}" drain "$V/run2" --wait > /dev/null 2>&1
fi
say "V2C_DONE"
