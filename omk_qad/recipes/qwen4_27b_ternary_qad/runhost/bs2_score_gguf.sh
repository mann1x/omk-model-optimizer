#!/bin/bash
# bm-928 / bm-926: score GGUF files of the pruned Qwen4-27B on the ternary run's own held-out eval set (cache eval.pt:
# 316 windows of 16,384 tokens, 1,142,918 scored generated positions) with omk_qad.gguf_score: KL to the BF16 teacher and
# top-1, the trainer's arithmetic, so a plain quant and the ternary student read on one scale.
#   OMK=<omk-model-optimizer tree> bs2_score_gguf.sh DEVICE STRIDE NAME=FILE [NAME=FILE ...]
#   DEVICE  cpu (both GPUs train; use a STRIDE, e.g. 10 = 32 windows) | cuda:N (full set: STRIDE 1)
#   ORDER=scored  windows with the most scored positions first (150 of the 316 hold 93 % of the positions)
#   SHARD=I/N     one of N processes on the same file (each its own rows file; they read each other's at start);
#                 when all are done, one run without SHARD writes the complete result from their rows
#   MAX_ROWS=N    only the first N windows of that order (a cross-check of another file on the same windows)
#   bs2_score_gguf.sh status NAME   running KL / top-1 / coverage of NAME from its per-window sums (any time)
#   bs2_score_gguf.sh reteach DEVICE STRIDE NAME=REF.gguf   the same windows with REF's top-K as the teacher
#       (omk_qad.gguf_reteach; SHARD / ORDER / MAX_ROWS as above; a last run without SHARD assembles): a quant of
#       another model (the unpruned 35B) is then scored with EVAL=$S/eval.NAME.sSTRIDE.pt, quantization error only
# Engine: llama_topk built against llama.cpp b12386 (qwen4exp) = $BIN; build it with `bs2_score_gguf.sh build`.
# Another host (solidpc's 3090, 2026-12-16): set Q S LC BIN PY EVAL SCRATCH CORES; the defaults are bs2's.
# A split GGUF is given by its first part (-00001-of-0000N.gguf).
# Results: $S/<NAME>.s<STRIDE>.json, log $S/score.log. Markers SCORE_START / SCORE_RESULT / SCORE_FAIL / SCORE_ALL_DONE.
# A result that exists is kept. Every finished window is kept in $S/<NAME>.rows.json: stop = SIGTERM the process group,
# resume = run again; a later run at a smaller STRIDE (or 1 = full set) reuses the windows already scored.
set -uo pipefail
OMK=${OMK:?path of the omk-model-optimizer tree}; Q=${Q:-/mnt/sdc/ml/qwen4}; S=${S:-$Q/gguf_score}; mkdir -p $S
LC=${LC:-/mnt/sdc/ml/llama.cpp-b12386}; BIN=${BIN:-$S/llama_topk_b12386}; PY=${PY:-/mnt/sdc/envs/omk-modelopt-q4/bin/python}
EVAL=${EVAL:-$Q/ternary_v1/cache_27b_v1/eval.pt}; THREADS=${THREADS:-16}; CORES=${CORES:-8-23}
SCRATCH=${SCRATCH:-/mnt/sdc/envs}  # TMPDIR / XDG cache root (never a RAM disk)
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a $S/score.log; }
if [ "${1:-}" = build ]; then
  g++ -O3 -fopenmp -std=c++17 $OMK/omk_qad/llama_topk/llama_topk.cpp -I$LC/include -I$LC/ggml/include -L$LC/build/bin \
    -lllama -lggml -lggml-base -Wl,-rpath,$LC/build/bin -o $BIN.new > $S/build.log 2>&1 && mv $BIN.new $BIN \
    && say "SCORE_BUILD_OK $BIN engine $(git -C $LC log --oneline -1 | cut -c1-9)" || { say "SCORE_BUILD_FAIL $(tail -n 3 $S/build.log | tr '\n' ' ' | cut -c1-240)"; exit 1; }
  exit 0
fi
if [ "${1:-}" = status ]; then
  $PY -I - $EVAL $(ls $S/${2:?name}.rows.json $S/$2.shard*.rows.json 2> /dev/null) <<'PYS'
import json, sys, torch
st = {}
for f in sys.argv[2:]:
    st.update(json.load(open(f))["rows"])
total = int((torch.load(sys.argv[1], weights_only=False)["role"][:, 1:] > 0).sum())
n = sum(v["n"] for v in st.values())
print("SCORE_STATUS windows %d scored %d coverage %.4f klk %.4f top1 %.4f miss %.4f" % (
    len(st), n, n / total, sum(v["klk"] for v in st.values()) / max(n, 1), sum(v["top1"] for v in st.values()) / max(n, 1),
    sum(v["miss"] for v in st.values()) / max(n, 1)))
PYS
  exit $?
fi
if [ "${1:-}" = reteach ]; then  # reteach DEVICE STRIDE NAME=REF.gguf -> $S/eval.NAME.sSTRIDE.pt (EVAL for a later scoring run)
  DEV=${2:?cpu or cuda:N}; STRIDE=${3:?stride}; n=${4%%=*}; f=${4#*=}; [ -s "$f" ] || { say "RETEACH_FAIL no file $f"; exit 1; }
  if [ "$DEV" = cpu ]; then export CUDA_VISIBLE_DEVICES=; NGL=0; else export CUDA_DEVICE_ORDER=PCI_BUS_ID; NGL=999; fi
  mkdir -p $SCRATCH/tmp $SCRATCH/xdg_cache
  export PYTHONPATH=$OMK TMPDIR=$SCRATCH/tmp XDG_CACHE_HOME=$SCRATCH/xdg_cache HF_HUB_OFFLINE=1 OMP_NUM_THREADS=$THREADS
  cd $OMK; out=$S/eval.$n.s$STRIDE.pt; tag=$n.reteach${SHARD:+.shard${SHARD%%/*}}
  say "RETEACH_START $n dev $DEV stride $STRIDE order ${ORDER:-index} shard ${SHARD:-0/1} threads $THREADS cores $CORES: $f"
  nice -n 5 taskset -c $CORES $PY -W ignore -m omk_qad.gguf_reteach --gguf "$f" --eval $EVAL --out $out --parts $S/reteach_$n \
    --bin $BIN --n-vocab 248320 --device "$DEV" --ngl $NGL --threads $THREADS --stride $STRIDE --order ${ORDER:-index} \
    --max-rows ${MAX_ROWS:-0} --shard ${SHARD:-0/1} >> $S/$tag.log 2>&1
  say "RETEACH_END $tag rc $? $(tail -n 1 $S/$tag.log | cut -c1-80) $(ls -la $out 2> /dev/null | awk '{print $5}')"
  exit 0
fi
DEV=${1:?cpu or cuda:N}; STRIDE=${2:?stride}; shift 2
[ -x $BIN ] || { say "SCORE_FAIL no $BIN (run: bs2_score_gguf.sh build)"; exit 1; }
if [ "$DEV" = cpu ]; then export CUDA_VISIBLE_DEVICES=; NGL=0; else export CUDA_DEVICE_ORDER=PCI_BUS_ID; NGL=999; fi
mkdir -p $SCRATCH/tmp $SCRATCH/xdg_cache
export PYTHONPATH=$OMK TMPDIR=$SCRATCH/tmp XDG_CACHE_HOME=$SCRATCH/xdg_cache HF_HUB_OFFLINE=1 OMP_NUM_THREADS=$THREADS
cd $OMK  # python -m puts the working directory first on sys.path: it must be THIS tree (2026-12-16: a merge
         # started from the training tree imported its older gguf_score and failed on the new arguments)
say "SCORE_START dev $DEV stride $STRIDE order ${ORDER:-index} threads $THREADS cores $CORES omk $(cat $OMK/COMMIT 2> /dev/null): $*"
for pair in "$@"; do
  n=${pair%%=*}; f=${pair#*=}; tag=$n; [ -n "${SHARD:-}" ] && tag=$n.shard${SHARD%%/*}; out=$S/$tag.s$STRIDE.json
  seeds=$(ls $S/$n.rows.json $S/$n.shard*.rows.json 2> /dev/null | grep -v -F "$S/$tag.rows.json" | tr "\n" " ")
  [ -s $out ] && { say "SCORE_SKIP $n (result exists)"; continue; }
  [ -s "$f" ] || { say "SCORE_FAIL $n no file $f"; continue; }
  if nice -n 5 taskset -c $CORES $PY -W ignore -m omk_qad.gguf_score --gguf "$f" --eval $EVAL --bin $BIN --n-vocab 248320 \
       --device "$DEV" --ngl $NGL --threads $THREADS --stride $STRIDE --order ${ORDER:-index} --max-rows ${MAX_ROWS:-0} --shard ${SHARD:-0/1} --seed-rows $seeds \
       --resume-rows $S/$tag.rows.json --out $out >> $S/$tag.s$STRIDE.log 2>&1; then
    say "SCORE_RESULT $tag $($PY -I -c "import json,sys; d=json.load(open(sys.argv[1])); print('klk %.4f top1 %.4f miss %.4f scored %d coverage %.4f complete %s rows %d/%d %.0fs' % (d['klk'], d['top1'], d['miss_mass'], d['scored'], d['coverage'], d['complete'], d['rows'], d['rows_total'], d['seconds']))" $out)"
  else say "SCORE_FAIL $tag $(tail -n 2 $S/$tag.s$STRIDE.log | tr '\n' ' ' | cut -c1-240)"; fi
done
say "SCORE_ALL_DONE"
