#!/bin/bash
# bm-926 (owner 2026-12-18 "can't we create kfac factors for the ngram table too?"): K-FAC factors of the n-gram table
# and what rounding in their basis buys. Lines PKT_*.
#
#   1. omk_qad.kfac_ple   per-head G (true Fisher at the gathered vector) + C (row covariance), per-row counts and
#                         Fisher trace, on the 27B Coder with the table on the host; the same 512 windows x 2048 tokens /
#                         seed 1 as the expert factors ($K/factors, --match-factors) -> $V/ple_kfac/ple_fisher.pt.
#                         SKIPPED when that file exists (done 2026-12-18: 0.73 s/window, 75.9 GiB, first GPU only).
#   2. table-only NLL     omnimergekit ngram_eval.sh on the 27B Coder (the model G came from; the stock 35B BF16 the
#                         Dec-16 arms used was deleted 2026-12-18), held-out parts of corpus_v1 (pre-tokenized ids, the
#                         27B's tokenizer files are byte-identical to the 35B's) -> $V/ngram/<arm>. Arms are split
#                         round-robin over the GPUs, one ngram_eval.sh (one map process, own log eval_gpu<G>.log, own
#                         cores) per GPU at a time. "stock" (no patch) is the reference: it goes first on the first GPU.
#   3. the table          STOCK=$V/ngram/stock/shard_0 EVALDIR=$V/ngram dropmap_table.sh -> $V/ngram/nll_table.txt
#                         (nats/token over stock; "none" = the patch path with no rounding, must be ~0)
#
# usage: bs2_ple_kfac_test.sh GPUS     e.g. 0 or 0,1   (refuses a GPU with > 1 GiB in use)
#        bs2_ple_kfac_test.sh drain    every running stage stops at its next safe point (collector: next window,
#                                      snapshot first; each NLL arm: next sequence, its sums saved), PKT_DRAINED, GPUs
#                                      freed. SIGTERM to the runner does the same. Rerun with GPUS = resume: the
#                                      control/drain files are cleared, a complete ple_fisher.pt skips the collection,
#                                      finished arms (complete map.json) are skipped, interrupted arms continue.
#        bs2_ple_kfac_test.sh status
#   ARMS="name=spec ..." overrides the arm list (@F = the factor file, "-" = no patch); OMNI= the omnimergekit tree
#   PKT_CORES="a-b c-d ..." the cores of each GPU's map process (default 16-23 8-15 24-31 0-7; the iq4_nl arm's libggml
#   encoder uses all of them). Every variable reaches the map process (NGRAM_GGML_LIB / NGRAM_GGML_THREADS: iq4_nl).
#   HOST_GIB (default 48): host RAM budgeted per map process (the table alone is 38.1 GiB bf16 on the host); refused
#   when MemAvailable < GPUs x HOST_GIB. NG_END lines report each process's measured peak (host_peak_gib).
set -uo pipefail
Q=/mnt/sdc/ml/qwen4; V=$Q/ternary_v2; K=$V/kfac; MODEL=$Q/release/Qwen4-27B-A3B-Coder; CACHE=$V/cache_27b_razor
PY=/mnt/sdc/envs/omk-modelopt-q4/bin/python; OUT=$V/ple_kfac; F=$OUT/ple_fisher.pt; NG=$V/ngram
OMNI=${OMNI:-/mnt/sdc/omk-model-optimizer/code/omnimergekit-bd0b9de}; R=$OMNI/recipes/qwen4_35b_a3b_prune
OMK=$(cd "$(dirname "$0")/../../../.." && pwd); L=$V/ple_kfac_test.log; HOST_GIB=${HOST_GIB:-48}
ARMS=${ARMS:-"stock=- none=none q4=q4 tern=tern tern_fgm=tern+fisher=@F tern_fg4=tern+fisher=@F:0.01:g4
              q2_0=q2_0 q2_0_fgm=q2_0+fisher=@F q2_0s=q2_0s q2_0s_fgm=q2_0s+fisher=@F tern_cp=tern+cp
              q2_0s_cp=q2_0s+cp"}
read -r -a CORES <<< "${PKT_CORES:-16-23 8-15 24-31 0-7}"  # the map process cores per GPU (PKT_CORES="16-31": one GPU, 16)
CTL=$V/ple_kfac_test.control
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$L"; }
die() { say "PKT_FAIL $*"; exit 1; }
mkdir -p "$OUT" "$NG"
drain_all() { echo drain > "$CTL"; touch "$OUT/drain" "$NG/drain"; }  # the one verb: every stage watches its file
case ${1:?GPU list (0 or 0,1) | drain | status} in
  drain) drain_all; say "PKT_DRAIN requested (control $CTL)"; exit 0;;
  status)
    echo "control: $(cat "$CTL" 2>/dev/null || echo none)"; tail -n 3 "$L" 2>/dev/null
    for d in "$NG"/*/shard_0; do [ -d "$d" ] || continue
      echo "$(basename "$(dirname "$d")") $( [ -s "$d/map.json" ] && echo "done" || echo "$(python3 -c "import json,sys;print(len(json.load(open(sys.argv[1]))['done']),'seqs saved')" "$d/state.json" 2>/dev/null || echo not started)")"
    done; exit 0;;
esac
GPUS=$1; IFS=, read -r -a GL <<< "$GPUS"
rm -f "$CTL" "$OUT/drain" "$NG/drain"  # a rerun resumes: clear the previous drain request
trap 'drain_all; say "PKT_SIGTERM drain requested"' TERM
grep -q "def norm_restore" "$R/ngram_table_quant.py" 2>/dev/null || die "$R/ngram_table_quant.py lacks +fisher/+cp (OMNI=$OMNI)"
grep -q 'NGOUT' "$R/runhost/ngram_eval.sh" || die "$R/runhost/ngram_eval.sh lacks NGOUT/MODEL"
[ "${#GL[@]}" -le "${#CORES[@]}" ] || die "at most ${#CORES[@]} GPUs"
for g in "${GL[@]}"; do
  used=$(CUDA_DEVICE_ORDER=PCI_BUS_ID nvidia-smi --id="$g" --query-gpu=memory.used --format=csv,noheader,nounits)
  [ "${used:-99999}" -le 1024 ] || die "GPU $g has ${used} MiB in use"
done
avail=$(awk '/^MemAvailable/{print int($2 / 1048576)}' /proc/meminfo)
[ "$avail" -ge $(( ${#GL[@]} * HOST_GIB )) ] || die "MemAvailable ${avail} GiB < ${#GL[@]} x ${HOST_GIB} GiB"
for p in p2_eval p3_eval p3py_eval p1_eval pimg_eval; do
  [ -s "$Q/corpus_v1/seqs.$p.jsonl" ] || die "missing $Q/corpus_v1/seqs.$p.jsonl"; done
say "PKT_START gpus ${GL[*]} mem_avail ${avail}GiB omk $(cut -c1-12 "$OMK/COMMIT" 2>/dev/null) omni $(cut -c1-12 "$R/runhost/COMMIT" 2>/dev/null)"

if [ -s "$F" ] && "$PY" -c "import sys, torch; d = torch.load(sys.argv[1], weights_only=False); \
     sys.exit(0 if d['meta']['args']['windows'] == 512 and d['layers'] else 1)" "$F" 2>/dev/null; then
  say "PKT_COLLECT skipped: $F complete"
else
  say "PKT_COLLECT gpu ${GL[0]} -> $OUT"
  env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${GL[0]}" TMPDIR=/mnt/sdc/envs/tmp \
      XDG_CACHE_HOME=/mnt/sdc/envs/xdg_cache HF_HUB_OFFLINE=1 PYTHONPATH="$OMK" OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 \
    nice "$PY" -m omk_qad.kfac_ple --model "$MODEL" --cache "$CACHE" --out "$OUT" --windows 512 --seq 2048 --seed 1 \
      --match-factors "$K/factors" --check >> "$OUT/collect.log" 2>&1
  rc=$?
  grep -a -E '^KPLE_(MATCH|MODEL|CHECK_OK|LAYER|DRAINED|DONE|FAIL|REFUSED)' "$OUT/collect.log" | tail -n 6 | cut -c1-400 | \
    while read -r l; do say "PKT_COLLECT $l"; done
  tail -n 2 "$OUT/collect.log" | grep -a -q '^KPLE_DRAINED' && [ ! -s "$F" ] && { say "PKT_DRAINED in the collection (rerun to resume)"; exit 0; }
  if [ $rc -ne 0 ] || [ ! -s "$F" ]; then
    die "collect rc $rc: $(grep -a -E 'Error|Traceback|KPLE_FAIL' "$OUT/collect.log" | tail -1 | cut -c1-300)"; fi
fi
say "PKT_FACTORS $F"

# round-robin split, "stock" first on the first GPU
all=(); for a in $ARMS; do all+=("${a//@F/$F}"); done
ord=(); for a in "${all[@]}"; do [ "${a%%=*}" = stock ] && ord=("$a"); done
for a in "${all[@]}"; do [ "${a%%=*}" = stock ] || ord+=("$a"); done
declare -A per; i=0
for a in "${ord[@]}"; do g=${GL[$((i % ${#GL[@]}))]}; per[$g]="${per[$g]:-} $a"; i=$((i + 1)); done
pids=()
for k in "${!GL[@]}"; do
  g=${GL[$k]}; [ -n "${per[$g]:-}" ] || continue
  say "PKT_ARMS gpu $g cores ${CORES[$k]}:${per[$g]}"
  # shellcheck disable=SC2086  # the arm list is word-split on purpose
  MODEL=$MODEL NGOUT=$NG CPUS=${CORES[$k]} bash "$R/runhost/ngram_eval.sh" "$g" ${per[$g]} >> "$L.gpu$g" 2>&1 &
  pids+=("$!")
done
# wait for every GPU's chain (a trapped SIGTERM interrupts `wait`: re-wait until they are gone)
fail=0; for p in "${pids[@]}"; do while kill -0 "$p" 2>/dev/null; do wait "$p"; r=$?; [ $r -lt 128 ] && { [ $r = 0 ] || fail=1; }; done; done
grep -a -h 'NG_END' "$NG"/eval_gpu*.log 2>/dev/null | cut -c1-600 | while read -r l; do say "PKT_ARM $l"; done
[ "$fail" = 0 ] || die "ngram_eval.sh failed: see $NG/eval_gpu*.log ($(grep -a -h -E 'NG_(STOP|FAIL)' "$NG"/eval_gpu*.log | tail -1 | cut -c1-200))"
[ -e "$NG/drain" ] && { say "PKT_DRAINED (rerun the same command to resume)"; exit 0; }
grep -a -q '^QMAP_DONE' "$NG/stock/shard_0/run.log" 2>/dev/null || die "no finished stock arm"
STOCK=$NG/stock/shard_0 EVALDIR=$NG bash "$R/runhost/dropmap_table.sh" >> "$L" 2>&1 || die "dropmap_table.sh"
say "PKT_TABLE $NG/nll_table.txt"
while read -r l; do say "PKT_ROW $l"; done < "$NG/nll_table.txt"
say "PKT_DONE"
