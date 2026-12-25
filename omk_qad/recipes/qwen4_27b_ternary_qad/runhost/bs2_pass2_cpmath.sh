#!/usr/bin/env bash
# bm-926 PASS 2 (owner 2026-12-25 02:04 CET "prepare corpus with competitive programming and math, let's see a 2nd pass
# with it"; 02:25 CET: replay 1:1, lr 5e-6, 2 epochs): stage 2 of run 8 on the cp + math tier.
#   * corpus: omnimergekit recipes/qwen4_35b_a3b_prune (CORPUS_TAG=cpmath corpus27.sh cpmath_gen.sh) -> corpus_27b_cpmath
#   * windows: the cp/math train windows + as many run-8 train windows (seeded sample, shuffled together); eval = run 8's
#     305 windows + the cp/math eval windows (families from row ids: cp, math, and every run-8 family)
#   * cache: BF16 teacher top-64 over those windows (new dir; run 8's cache untouched)
#   * train: --stage 2 --branch cpmath --init-from run8/stage1/final.pt, routed_experts + mtp as run 8, lr 5e-6,
#     2 epochs, run 8's imatrix (the student's ternary importance stays the one run 8 trained and exported with)
# Install this file in the run-8 tree (omk-79a11f0f4) so OMK = that tree: the trainer is the one run 8 ran.
#   bs2_pass2_cpmath.sh            run / resume (every step skips what is done; the trainer resumes from last.pt)
#   bs2_pass2_cpmath.sh drain      the trainer checkpoints at its next step and exits; rerun = resume. SIGTERM = drain.
#   bs2_pass2_cpmath.sh status
# Waits (bounded): corpus CM_DONE, both GPUs < 1 GiB, /mnt/sdc >= P2_DISK_FLOOR_G (140) before training.
# Claims (bs2/gpu0 + gpu1) are the operator's. Markers P2_* in $V/pass2_runner.log; trainer log $V/pass2.train.log.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); R=$(dirname "$HERE")
export OMK=${OMK:-$(cd "$R/../../.." && pwd)}
Q=/mnt/sdc/ml/qwen4; V=$Q/ternary_v2; PYW=/srv/ml/envs/envs/omk-modelopt/bin/python
C2=$Q/corpus_27b_cpmath; CM_LOG=$Q/onpolicy_27b_cpmath/p1p3.log
W0=$V/windows_27b_razor_16384; W2=$V/windows_pass2_cpmath; CACHE2=$V/cache_pass2_cpmath
B=$V/run8; ST=$B/stage2/cpmath; BL=$V/pass2.train.log; L=$V/pass2_runner.log; DRAIN=$V/pass2.drain
INIT=$B/stage1/final.pt; IMAT=$V/cache_27b_razor/imatrix.gguf
export RUN=$V CORPUS=$C2 WINDOWS=$W2 CACHE=$CACHE2 LAYOUT=$V/layout/layout_v2_experts_ptq1_mtp.pt
export TABLE=$V/ple_table/Qwen4-27B-A3B-Coder.ple_q2_0.raw CACHE_EPOCHS=2 OMK_DRAIN_FILE=$DRAIN
export OMK_QAD_TERNARY_FUSED=1   # as run 8
POLL=30; FLOOR=${P2_DISK_FLOOR_G:-140}
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$L"; }
die() { say "P2_FAIL $*"; exit 1; }
drained() { [ -e "$DRAIN" ]; }
case "${1:-}" in
  drain)  touch "$DRAIN"; echo "drain requested; the runner logs P2_DRAINED when the trainer has stopped"; exit 0 ;;
  status) tail -n 8 "$L" 2>/dev/null; grep -a "EVAL\|step " "$BL" 2>/dev/null | tail -n 2; exit 0 ;;
  "")     ;;
  *)      sed -n 2,16p "$0"; exit 2 ;;
esac
rm -f "$DRAIN"
trap 'say "P2_DRAIN_REQUESTED by signal"; touch "$DRAIN"' TERM INT
cd "$OMK" || die "no tree $OMK"
[ -s "$INIT" ] && [ -s "$IMAT" ] || die "missing $INIT or $IMAT"
say "P2_START tree $(cat "$OMK/COMMIT" 2>/dev/null || echo "?")"

# 1. corpus
t0=$SECONDS
until grep -aq "CM_DONE" "$CM_LOG" 2>/dev/null; do
  grep -aq "CM_FAIL" "$CM_LOG" 2>/dev/null && die "corpus: $(grep -a CM_FAIL "$CM_LOG" | tail -n 1 | cut -c1-200)"
  drained && { say "P2_DRAINED waiting for the corpus"; exit 0; }
  [ $((SECONDS - t0)) -ge 43200 ] && die "corpus not done after 12 h"; sleep 60; done
if [ ! -s "$C2/qad_cuts.json" ]; then cp "$C2/qad_cuts.auto.json" "$C2/qad_cuts.json" || die "no loop cuts"; fi
say "P2_CORPUS $(grep -a CM_SEQS "$CM_LOG" | tail -n 1 | cut -d' ' -f3- | cut -c1-200) cuts $(grep -c '"' "$C2/qad_cuts.json")"

# 2. windows (cp/math alone, then the mix)
mkdir -p "$W2"
for sp in train eval; do
  [ -s "$W2/cpmath.$sp.roles.jsonl" ] && continue
  env TMPDIR=/mnt/sdc/envs/tmp "$PYW" -m omk_qad.ids_windows --seqs "$C2/seqs.cp_$sp.jsonl" --seqs "$C2/seqs.math_$sp.jsonl" \
    --out "$W2/cpmath.$sp.roles.jsonl.tmp" --seq 16384 --cuts "$C2/qad_cuts.json" >> "$L" 2>&1 || die "ids_windows $sp"
  mv "$W2/cpmath.$sp.roles.jsonl.tmp" "$W2/cpmath.$sp.roles.jsonl"
done
if [ ! -s "$W2/mix.json" ]; then
  "$PYW" - "$W0" "$W2" <<'PY' >> "$L" 2>&1 || die "mix"
import json, random, sys, hashlib
w0, w2 = sys.argv[1], sys.argv[2]
rd = lambda p: [l for l in open(p) if l.strip()]
new_tr, new_ev = rd(f"{w2}/cpmath.train.roles.jsonl"), rd(f"{w2}/cpmath.eval.roles.jsonl")
old_tr, old_ev = rd(f"{w0}/train.roles.jsonl"), rd(f"{w0}/eval.roles.jsonl")
rng = random.Random(20261225)
rep = rng.sample(range(len(old_tr)), len(new_tr))            # owner 02:25 CET: replay 1:1
train = [old_tr[i] for i in sorted(rep)] + new_tr
rng.shuffle(train)
ev = old_ev + new_ev                                         # run 8's eval first: its rows keep their indices
for n, rows in (("train", train), ("eval", ev)):
    open(f"{w2}/{n}.roles.jsonl", "w").writelines(rows)
sha = {n: hashlib.sha256(open(f"{w2}/{n}.roles.jsonl", "rb").read()).hexdigest() for n in ("train", "eval")}
m = {"train": len(train), "eval": len(ev), "new_train": len(new_tr), "replay_train": len(rep), "new_eval": len(new_ev),
     "old_eval": len(old_ev), "replay_rows": sorted(rep), "seed": 20261225, "sha256": sha}
json.dump(m, open(f"{w2}/mix.json", "w"), indent=1)
print("P2_MIX", {k: v for k, v in m.items() if k != "replay_rows"})
PY
fi
N_TRAIN=$(wc -l < "$W2/train.roles.jsonl"); N_EVAL=$(wc -l < "$W2/eval.roles.jsonl"); export N_TRAIN N_EVAL
say "P2_WINDOWS train $N_TRAIN eval $N_EVAL $(python3 -c "import json;m=json.load(open('$W2/mix.json'));print('new',m['new_train'],'replay',m['replay_train'],'new_eval',m['new_eval'])")"

# 3. teacher cache (both GPUs)
if ! grep -q '"identity"' "$CACHE2/cache.json" 2>/dev/null; then
  until m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) && ! echo "$m" | awk '$1 > 1024 {b=1} END {exit !b}'; do
    drained && { say "P2_DRAINED waiting for the GPUs"; exit 0; }; sleep $POLL; done
  say "P2_CACHE_START $CACHE2"
  CACHE_GPUS="0 1" CACHE_LOG=$V/cache_pass2_cpmath.log bash "$R/run.sh" cache || die "cache (log $V/cache_pass2_cpmath.log)"
  grep -q '"identity"' "$CACHE2/cache.json" 2>/dev/null || die "cache finished without cache.json"
fi
say "P2_CACHE_DONE $(du -sh "$CACHE2" | cut -f1)"

# 4. train (stage 2)
grep -aq "STAGE_DONE" "$BL" 2>/dev/null && [ -s "$ST/final.pt" ] && { say "P2_SKIP already finished"; exit 0; }
t0=$SECONDS
until f=$(df -BG --output=avail "$V" | tail -n 1 | tr -dc '0-9') && [ "$f" -ge "$FLOOR" ]; do
  drained && { say "P2_DRAINED waiting for disk"; exit 0; }
  [ $((SECONDS - t0)) -lt 60 ] && say "P2_WAIT_DISK ${f}G free < ${FLOOR}G (a checkpoint is 63 GB, a save briefly holds two)"
  [ $((SECONDS - t0)) -ge 86400 ] && die "disk below ${FLOOR}G for 24 h"; sleep 300; done
until m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) && ! echo "$m" | awk '$1 > 1024 {b=1} END {exit !b}'; do
  drained && { say "P2_DRAINED waiting for the GPUs"; exit 0; }; sleep $POLL; done
OFF=$(stat -c %s "$BL" 2>/dev/null || echo 0)
say "P2_TRAIN_START $ST$([ -e "$ST/last.pt" ] && echo ' RESUME from last.pt') steps $N_TRAIN lr 5e-6"
env OUT="$B" LOG="$BL" WANDB_NAME=q4tern_pass2_cpmath \
  TRAIN_EXTRA="--stage 2 --branch cpmath --init-from $INIT --train-classes routed_experts,mtp --imatrix $IMAT --lr 5e-6 --fp-lr 5e-6" \
  bash "$R/run.sh" train < /dev/null >> "$BL" 2>&1 &
CHILD=$!
wait "$CHILD"; RC=$?
new=$(tail -c +$((OFF + 1)) "$BL")
if echo "$new" | grep -aq "STAGE_DONE"; then say "P2_DONE $(echo "$new" | grep -a "EVAL" | tail -n 1 | cut -c1-200)"
elif echo "$new" | grep -aq "PAUSED at step"; then say "P2_DRAINED $(echo "$new" | grep -a "PAUSED at step" | tail -n 1 | grep -o 'step [0-9]*') (rerun resumes)"
else die "trainer rc $RC ($(echo "$new" | grep -a "Error\|Traceback\|SystemExit" | tail -n 1 | cut -c1-200))"; fi
