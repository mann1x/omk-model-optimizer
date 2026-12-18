#!/bin/bash
# bm-926 (owner 2026-12-18 "can't we create kfac factors for the ngram table too?"): K-FAC factors of the n-gram table
# and what rounding in their basis buys. One GPU, nothing else touched. Lines PKT_*.
#
#   1. omk_qad.kfac_ple   per-head G (true Fisher at the gathered vector) + C (row covariance), per-row counts and
#                         Fisher trace, on the 27B Coder with the table on the host; the same 512 windows x 2048 tokens /
#                         seed 1 as the expert factors ($K/factors, --match-factors) -> $V/ple_kfac/ple_fisher.pt
#   2. table-only NLL     omnimergekit ngram_eval.sh, the Dec-16 protocol (stock Qwen4-35B-A3B, held-out parts, 1.13M
#                         generated tokens) into $Q/ternary_v1/ngram next to the Dec-16 arms, so the anchors stand:
#                         tern +0.0222, q4 +0.0027, tern_g64 +0.0216, tern_white_had_fit +0.0279 (all = nats/token).
#                         q4_r2 re-runs q4 under the new code (must land at ~+0.0027).
#   3. the table          EVALDIR=$Q/ternary_v1/ngram dropmap_table.sh -> nll_table.txt (one row per arm)
#
# The G is the 27B's (the deployment model), the NLL is measured on the stock 35B like the Dec-16 arms: the table and
# the PLE block are the same tensors in both (pruning dropped experts only), the gradients that reach it differ.
#
# usage: bs2_ple_kfac_test.sh GPU      (refuses a GPU with > 1 GiB in use)
#   ARMS="name=spec ..." overrides the arm list (@F = the factor file); OMNI= the omnimergekit tree (default below)
#   drain: touch $V/ple_kfac/drain (collector, resumable) and $Q/ternary_v1/ngram/drain (between arms); rerun = resume
set -uo pipefail
GPU=${1:?GPU index (0 or 1)}
Q=/mnt/sdc/ml/qwen4; V=$Q/ternary_v2; K=$V/kfac; MODEL=$Q/release/Qwen4-27B-A3B-Coder; CACHE=$V/cache_27b_razor
PY=/mnt/sdc/envs/omk-modelopt-q4/bin/python; OUT=$V/ple_kfac; F=$OUT/ple_fisher.pt
OMNI=${OMNI:-/mnt/sdc/omk-model-optimizer/code/omnimergekit-7ef60e4}; R=$OMNI/recipes/qwen4_35b_a3b_prune
OMK=$(cd "$(dirname "$0")/../../../.." && pwd); L=$V/ple_kfac_test.log
ARMS=${ARMS:-"q4_r2=q4 tern_fgm=tern+fisher=@F tern_fg4=tern+fisher=@F:0.01:g4 q2_0=q2_0 q2_0_fgm=q2_0+fisher=@F
              q2_0s=q2_0s q2_0s_fgm=q2_0s+fisher=@F"}
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$L"; }
die() { say "PKT_FAIL $*"; exit 1; }
mkdir -p "$OUT"
grep -q "def fisher_basis" "$R/ngram_table_quant.py" 2>/dev/null || die "$R/ngram_table_quant.py has no +fisher (OMNI=$OMNI)"
used=$(CUDA_DEVICE_ORDER=PCI_BUS_ID nvidia-smi --id="$GPU" --query-gpu=memory.used --format=csv,noheader,nounits)
[ "${used:-99999}" -le 1024 ] || die "GPU $GPU has ${used} MiB in use"
say "PKT_START gpu $GPU omk $(cut -c1-12 "$OMK/COMMIT" 2>/dev/null) omni $(cut -c1-12 "$R/runhost/COMMIT" 2>/dev/null)"

if [ ! -s "$F" ]; then
  say "PKT_COLLECT -> $OUT"
  env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU" TMPDIR=/mnt/sdc/envs/tmp XDG_CACHE_HOME=/mnt/sdc/envs/xdg_cache \
      HF_HUB_OFFLINE=1 PYTHONPATH="$OMK" OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 \
    nice "$PY" -m omk_qad.kfac_ple --model "$MODEL" --cache "$CACHE" --out "$OUT" --windows 512 --seq 2048 --seed 1 \
      --match-factors "$K/factors" --check >> "$OUT/collect.log" 2>&1
  rc=$?
  grep -a -E '^KPLE_(MATCH|MODEL|CHECK_OK|LAYER|DRAINED|DONE|FAIL|REFUSED)' "$OUT/collect.log" | tail -n 6 | cut -c1-400 | \
    while read -r l; do say "PKT_COLLECT $l"; done
  tail -n 2 "$OUT/collect.log" | grep -a -q '^KPLE_DRAINED' && [ ! -s "$F" ] && { say "PKT_DRAINED in the collection"; exit 0; }
  if [ $rc -ne 0 ] || [ ! -s "$F" ]; then die "collect rc $rc: $(grep -a -E 'Error|Traceback|KPLE_FAIL' "$OUT/collect.log" | tail -1 | cut -c1-300)"; fi
fi
say "PKT_FACTORS $F"

arms=(); for a in $ARMS; do arms+=("${a//@F/$F}"); done
say "PKT_ARMS ${arms[*]}"
T=$Q/ternary_v1 bash "$R/runhost/ngram_eval.sh" "$GPU" "${arms[@]}" >> "$L" 2>&1 || die "ngram_eval.sh: see $Q/ternary_v1/ngram/eval_gpu$GPU.log"
[ -e "$Q/ternary_v1/ngram/drain" ] && { say "PKT_DRAINED between arms"; exit 0; }
EVALDIR=$Q/ternary_v1/ngram bash "$R/runhost/dropmap_table.sh" >> "$L" 2>&1 || die "dropmap_table.sh"
say "PKT_TABLE $Q/ternary_v1/ngram/nll_table.txt"
while read -r l; do say "PKT_ROW $l"; done < "$Q/ternary_v1/ngram/nll_table.txt"
say "PKT_DONE"
