#!/bin/bash
# bm-926 / bm-934 (owner 2026-12-20 09:08 CET: "we also need to compare KTQ3 on the n-gram table, we have selected IQ4_NL
# for the n-gram quality layer, we need to add to the comparison KTQ3 and see if it's better or not"): two n-gram-table
# arms beside the 12 of bs2_ple_kfac_test.sh, on the same model, held-out windows, settings and output dir ($V/ngram),
# so its dropmap_table.sh writes ONE table with the old rows and the new ones:
#   iq4_nl  GGML_TYPE_IQ4_NL encoded + decoded by libggml itself (4.5 bpw, 10.73 GiB / 11.5 GB for 20.48B weights)
#   ktq3    KTQ3_0 r15, omk_qad's encoder of record (3.375 bpw, 8.05 GiB / 8.6 GB)
# (omnimergekit ngram_table_quant.py; for scale: tern 1.71 bpw, q2_0* 2.25, q4 4.125.)
#
#   on solidpc:  bs2_ngram_fmt_test.sh launch GPU[,GPU]
#                  claims bs2/gpuN (claude-hooks-res acquire ...:exclusive --ttl --no-perf, tied to this process) at the
#                  moment of use -- refused while another session holds it --, starts the bs2 side detached, checks it
#                  every 5 min and releases the claim when it has ended (done, drained or failed). Run it as a
#                  background command; it exits 0 on PKT_DONE / a drain, 1 otherwise.
#                bs2_ngram_fmt_test.sh drain | status        (the bs2 side's verbs, over ssh)
#   on bs2:      bs2_ngram_fmt_test.sh run GPU[,GPU]
#                  refuses while a process runs on its GPU (the stage-B trainer) or the GPU has > 1 GiB in use; then
#                  the self-check on the GPU (ngram_table_quant.py --selfcheck: iq4_nl bytes = libggml = omk_qad.iq4's
#                  port, values = ggml's to_float; ktq3 = omk_qad.ternary.grid_quant r15 bit for bit on the CPU, its GPU
#                  values round-trip through omk_qad.ktq3_codec; the encoder speeds), then
#                  ARMS="stock=- iq4_nl=iq4_nl ktq3=ktq3" bs2_ple_kfac_test.sh GPU (the factor file and stock are done:
#                  skipped; drain at will, a rerun of launch / run resumes: finished arms skipped, interrupted ones
#                  continue from their checkpoint).
#                bs2_ngram_fmt_test.sh drain     = bs2_ple_kfac_test.sh drain (every stage stops at its next safe point)
# Env: ARMS (default above), OMNI (the frozen omnimergekit tree), NGRAM_GGML_LIB (default llama.cpp b12386's
#   libggml-base.so), PKT_CORES (default 16-31 for one GPU, "16-31 0-15" for two: the libggml encoder of iq4_nl runs on
#   these cores; 16 cores ~ 7 min for the table, measured 3.2 M weights/s per core on solidpc), BS2_OMK (launch side:
#   the frozen omk tree on bs2 holding this script), TTL (claim, default 4h).
# Lines NGF_* in $V/ngram_fmt_test.log (+ the PKT_* lines of bs2_ple_kfac_test.sh in $V/ple_kfac_test.log).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); OMK=$(cd "$HERE/../../../.." && pwd)
Q=/mnt/sdc/ml/qwen4; V=$Q/ternary_v2; NG=$V/ngram; L=$V/ngram_fmt_test.log; PIDF=$V/ngram_fmt_test.pid
PY=/mnt/sdc/envs/omk-modelopt-q4/bin/python
OMNI=${OMNI:-/mnt/sdc/omk-model-optimizer/code/omnimergekit-8d32cfb}; R=$OMNI/recipes/qwen4_35b_a3b_prune
BS2_OMK=${BS2_OMK:-/mnt/sdc/omk-model-optimizer/code/omk-bm926-ngfmt}; ME=omk_qad/recipes/qwen4_27b_ternary_qad/runhost/$(basename "$0")
ARMS=${ARMS:-"stock=- iq4_nl=iq4_nl ktq3=ktq3"}; TTL=${TTL:-4h}
export NGRAM_GGML_LIB=${NGRAM_GGML_LIB:-/mnt/sdc/ml/llama.cpp-b12386/build/bin/libggml-base.so}
ssh_bs2() { timeout "${2:-60}" ssh -n -o ConnectTimeout=20 bs2 "$1"; }

case ${1:?launch GPUS | run GPUS | drain | status} in
launch)  # ---------------------------------------------------------------- solidpc side
  GPUS=${2:?GPU list, e.g. 1 or 0,1}; IFS=, read -r -a GL <<< "$GPUS"
  lsay() { echo "[$(date -u +%FT%TZ)] $*"; }
  command -v claude-hooks-res > /dev/null || { lsay "NGF_FAIL no claude-hooks-res here: launch runs on solidpc"; exit 1; }
  ssh_bs2 "test -s $BS2_OMK/$ME && test -s $R/ngram_table_quant.py && grep -q 'def ktq3_rows' $R/ngram_table_quant.py" \
    || { lsay "NGF_FAIL bs2 lacks $BS2_OMK/$ME or the iq4_nl/ktq3 tool in $R (deploy first)"; exit 1; }
  claims=()
  release() { for c in "${claims[@]}"; do claude-hooks-res release --claim "$c" > /dev/null 2>&1 \
      && lsay "NGF_RELEASED claim $c" || lsay "NGF_RELEASE_FAILED claim $c (release it from the owning session)"; done; }
  for g in "${GL[@]}"; do
    out=$(claude-hooks-res acquire "bs2/gpu$g:exclusive" -r "bm-926 n-gram table arms iq4_nl + ktq3 (bs2_ngram_fmt_test.sh)" \
          --ttl "$TTL" --no-perf --follow-pid $$ 2>&1) || { lsay "NGF_REFUSED bs2/gpu$g: $out"; release; exit 1; }
    c=$(echo "$out" | grep -oE '[0-9a-f]{12}' | head -1); claims+=("$c"); lsay "NGF_CLAIM bs2/gpu$g $c"
  done
  trap 'release' EXIT
  ssh_bs2 "cd $V && ( setsid nohup bash $BS2_OMK/$ME run $GPUS < /dev/null >> $V/ngram_fmt_test.out 2>&1 & ) > /dev/null 2>&1; sleep 5; cat $PIDF" \
    || { lsay "NGF_FAIL could not start the bs2 side"; exit 1; }
  lsay "NGF_STARTED on bs2 gpus $GPUS (log $L)"
  miss=0
  while :; do
    sleep 300
    claude-hooks-res renew > /dev/null 2>&1
    st=$(ssh_bs2 "p=\$(cat $PIDF 2>/dev/null); if [ -n \"\$p\" ] && kill -0 \"\$p\" 2>/dev/null; then echo RUNNING; else echo ENDED; fi; tail -n 1 $L")
    rc=$?
    if [ $rc -ne 0 ]; then miss=$((miss + 1)); lsay "NGF_SSH_MISS $miss"; [ $miss -lt 36 ] && continue
      lsay "NGF_FAIL bs2 unreachable for 3 h: claim released, the run may still go on"; exit 1; fi
    miss=0
    case $st in RUNNING*) continue;; esac
    last=$(echo "$st" | tail -n 1); lsay "NGF_ENDED $last"
    case $last in *NGF_DONE*|*NGF_DRAINED*) exit 0;; *) exit 1;; esac
  done;;
drain)
  if command -v claude-hooks-res > /dev/null && [ ! -d "$V" ]; then ssh_bs2 "bash $BS2_OMK/$ME drain"; exit $?; fi
  echo drain > "$V/ngram_fmt_test.control"; bash "$HERE/bs2_ple_kfac_test.sh" drain; exit 0;;
status)
  if command -v claude-hooks-res > /dev/null && [ ! -d "$V" ]; then ssh_bs2 "bash $BS2_OMK/$ME status"; exit $?; fi
  p=$(cat "$PIDF" 2>/dev/null); echo "runner: $( [ -n "$p" ] && kill -0 "$p" 2>/dev/null && echo "running pid $p" || echo stopped)"
  tail -n 4 "$L" 2>/dev/null; bash "$HERE/bs2_ple_kfac_test.sh" status; exit 0;;
run) ;;  # ---------------------------------------------------------------- bs2 side, below
*) echo "usage: $0 launch GPUS | run GPUS | drain | status"; exit 2;;
esac

GPUS=${2:?GPU list}; IFS=, read -r -a GL <<< "$GPUS"
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$L"; }
die() { say "NGF_FAIL $*"; exit 1; }
echo $$ > "$PIDF"; rm -f "$V/ngram_fmt_test.control"
[ ${#GL[@]} -le 2 ] || die "one or two GPUs"
if [ ${#GL[@]} = 1 ]; then PKT_CORES=${PKT_CORES:-16-31}; else PKT_CORES=${PKT_CORES:-16-31 0-15}; fi
read -r -a CL <<< "$PKT_CORES"
for g in "${GL[@]}"; do  # a GPU the stage-B trainer (or anything) still holds: refuse
  used=$(CUDA_DEVICE_ORDER=PCI_BUS_ID nvidia-smi --id="$g" --query-gpu=memory.used --format=csv,noheader,nounits)
  apps=$(CUDA_DEVICE_ORDER=PCI_BUS_ID nvidia-smi --id="$g" --query-compute-apps=pid --format=csv,noheader | tr -d ' ' | paste -sd,)
  [ -z "$apps" ] || die "GPU $g runs processes $apps ($(for p in ${apps//,/ }; do ps -o args= -p "$p" | cut -c1-80; done | paste -sd'|'))"
  [ "${used:-99999}" -le 1024 ] || die "GPU $g has ${used} MiB in use"
done
grep -q 'def ktq3_rows' "$R/ngram_table_quant.py" 2>/dev/null || die "$R/ngram_table_quant.py lacks iq4_nl/ktq3 (OMNI=$OMNI)"
[ -s "$NGRAM_GGML_LIB" ] || die "no libggml at $NGRAM_GGML_LIB"
say "NGF_START gpus ${GL[*]} cores ${CL[*]} arms: $ARMS omk $(cut -c1-12 "$OMK/COMMIT" 2>/dev/null) omni $(cut -c1-12 "$R/runhost/COMMIT" 2>/dev/null) ggml $(readlink -f "$NGRAM_GGML_LIB")"
c0=${CL[0]}; n0=$(( ${c0#*-} - ${c0%-*} + 1 ))
out=$(cd "$V" && env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${GL[0]}" TMPDIR=/mnt/sdc/envs/tmp \
      XDG_CACHE_HOME=/mnt/sdc/envs/xdg_cache NGRAM_GGML_THREADS=$n0 OMP_NUM_THREADS=$n0 \
      timeout 1800 nice taskset -c "$c0" "$PY" -I "$R/ngram_table_quant.py" --selfcheck --device cuda --rows 131072 \
      --omk "$OMK" 2>&1)
rc=$?; echo "$out" >> "$V/ngram_fmt_selfcheck.log"
line=$(echo "$out" | grep -a -E '^NGQ_SELFCHECK|Error' | tail -n 1 | cut -c1-900)
[ $rc = 0 ] && [[ $line == NGQ_SELFCHECK_OK* ]] || die "self-check rc $rc: $line"
say "NGF_SELFCHECK $line"
[ -e "$V/ngram_fmt_test.control" ] && { say "NGF_DRAINED before the arms (rerun to start them)"; exit 0; }
trap 'bash "$HERE/bs2_ple_kfac_test.sh" drain; say "NGF_SIGTERM drain requested"' TERM
k0=$(wc -l < "$V/ple_kfac_test.log" 2>/dev/null || echo 0)  # judge this run by its own PKT lines only
ARMS=$ARMS OMNI=$OMNI PKT_CORES=$PKT_CORES bash "$HERE/bs2_ple_kfac_test.sh" "$GPUS" &
child=$!; wait $child; rc=$?; while [ $rc -ge 128 ] && kill -0 $child 2>/dev/null; do wait $child; rc=$?; done
new_lines() { tail -n +$((k0 + 1)) "$V/ple_kfac_test.log"; }
last=$(new_lines | grep -a -E 'PKT_(DONE|DRAINED|FAIL)' | tail -n 1 | cut -c1-300)
case $last in
  *PKT_DONE*)
    new_lines | grep -a -E 'PKT_ROW +(iq4_nl|ktq3|q4|q2_0s|tern) ' | while read -r l; do say "NGF_ROW ${l#*PKT_ROW }"; done
    say "NGF_DONE table $NG/nll_table.txt";;
  *PKT_DRAINED*) say "NGF_DRAINED (rerun launch / run to resume)";;
  *) die "bs2_ple_kfac_test.sh rc $rc: $last";;
esac
