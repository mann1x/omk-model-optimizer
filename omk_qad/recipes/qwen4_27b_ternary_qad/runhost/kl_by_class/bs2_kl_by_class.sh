#!/bin/bash
# bm-926 KL-by-token-class, bs2 side (run by run_after_stageB.sh from solidpc, which holds the GPU claim).
#   bs2_kl_by_class.sh eval    GPU NAME=FILE[@ENGINE] ...  per-position scores on the ternary eval set (cache_27b_razor
#                                                         eval.pt, 305 windows, 1,202,514 positions, torch BF16 teacher)
#   bs2_kl_by_class.sh teacher                            CPU: Q8_0 replay teacher GGUF (BF16 convert + quantize), once
#   bs2_kl_by_class.sh replay  GPU NAME=FILE[@ENGINE] ...  re-teach the replay set with the Q8_0 teacher (once), then
#                                                         per-position scores of each model on it
#   bs2_kl_by_class.sh split                              CPU: class tables for everything scored so far
# ENGINE: oc (default; opencoti c14-r32 llama_topk: PTQ1_0 + qwen4exp) | b12386 (the engine of the IQ2 *.s1.json).
# Same scorer settings as gguf_score/{IQ2_M,IQ2_XXS}.s1.json: topk 256, n_vocab 248320, ngl 999, threads 16, stride 1,
# every window in index order. Results: $W/pos/<set>.<NAME>.pos.npz, logs $W/log/, markers KLC_* in $W/klc.log.
set -uo pipefail
Q=/mnt/sdc/ml/qwen4; V=$Q/ternary_v2; W=${W:-$V/kl_by_class}
OMK=${OMK:-/mnt/sdc/omk-model-optimizer/code/omk-18ae7d41b}        # gguf_score / gguf_teacher of the IQ2 *.s1.json
PY=${PY:-/mnt/sdc/envs/omk-modelopt-q4/bin/python}
EVAL=${EVAL:-$V/cache_27b_razor/eval.pt}
BIN_OC=${BIN_OC:-/mnt/sdc/omk-model-optimizer/opencoti_c14r32_cuda/llama_topk}
BIN_B12386=${BIN_B12386:-$Q/gguf_score/llama_topk_b12386}
CORES=${CORES:-0-15}; THREADS=${THREADS:-16}
G27=$Q/gguf_27b; TEACHER=${TEACHER:-$G27/Qwen4-27B-A3B-Coder-Q8_0.gguf}; BF16=$G27/Qwen4-27B-A3B-Coder-BF16.gguf
REPLAY=$W/replay; RETEACHED=$REPLAY/eval.replay.Q8_0.pt
mkdir -p "$W/pos" "$W/log" "$W/parts" /mnt/sdc/envs/tmp /mnt/sdc/envs/xdg_cache
export PYTHONPATH=$OMK TMPDIR=/mnt/sdc/envs/tmp XDG_CACHE_HOME=/mnt/sdc/envs/xdg_cache HF_HUB_OFFLINE=1 \
  OMP_NUM_THREADS=$THREADS CUDA_DEVICE_ORDER=PCI_BUS_ID
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$W/klc.log"; }
bin_of() { case "$1" in oc) echo "$BIN_OC" ;; b12386) echo "$BIN_B12386" ;; *) echo "" ;; esac; }

score_set() {  # score_set SETNAME EVALFILE GPU NAME=FILE[@ENGINE] ...
  local set=$1 ev=$2 gpu=$3; shift 3
  for spec in "$@"; do
    local n=${spec%%=*} rest=${spec#*=} f eng bin
    f=${rest%@*}; eng=oc; [ "$rest" != "$f" ] && eng=${rest##*@}
    bin=$(bin_of "$eng"); local out=$W/pos/$set.$n.pos.npz
    [ -s "$out" ] && { say "KLC_SKIP $set $n (exists)"; continue; }
    [ -s "$f" ] || { say "KLC_FAIL $set $n no file $f"; return 1; }
    [ -x "$bin" ] || { say "KLC_FAIL $set $n no engine $bin ($eng)"; return 1; }
    say "KLC_START $set $n engine $eng gpu $gpu $f"
    if CUDA_VISIBLE_DEVICES=$gpu nice -n 5 taskset -c "$CORES" "$PY" -W ignore "$W/score_positions.py" --gguf "$f" \
        --eval "$ev" --bin "$bin" --topk 256 --n-vocab 248320 --device cuda:0 --ngl 999 --threads "$THREADS" \
        --parts "$W/parts/$set.$n" --out "$out" > "$W/log/$set.$n.log" 2>&1; then
      say "KLC_RESULT $set $n $(grep SCOREPOS_DONE "$W/log/$set.$n.log" | cut -d' ' -f3-)"
    else
      say "KLC_FAIL $set $n $(tail -n 2 "$W/log/$set.$n.log" | tr '\n' ' ' | cut -c1-240)"; return 1
    fi
  done
}

repro_check() {  # per-window sums of a b12386 rescore vs the IQ2 *.rows.json gguf_score kept (same engine = same numbers)
  local n=$1; local f=$W/pos/eval.$n.pos.npz rows=$V/gguf_score/${2:-$1}.rows.json  # n must be set before f expands (set -u)
  [ -s "$f" ] && [ -s "$rows" ] || return 0
  "$PY" -I - "$f" "$rows" <<'PYC' | tee -a "$W/klc.log"
import json, sys
import numpy as np
p = np.load(sys.argv[1]); rows = json.load(open(sys.argv[2]))["rows"]
dk, dt, dn = [], [], 0
for r, v in rows.items():
    m = p["row"] == int(r)
    dn += abs(int(m.sum()) - v["n"])
    dk.append(abs(p["klk"][m].sum() - v["klk"]) / max(v["n"], 1)); dt.append(abs(p["top1"][m].sum() - v["top1"]))
print(f"KLC_REPRO {sys.argv[1].split('/')[-1]} vs {sys.argv[2].split('/')[-1]}: windows {len(rows)} position-count diff "
      f"{dn} max |d klk|/n {max(dk):.2e} max |d top1 count| {max(dt):.0f} pooled klk {p['klk'].mean():.6f}")
PYC
}

case "${1:-}" in
  eval)
    gpu=${2:?gpu index}; shift 2
    score_set eval "$EVAL" "$gpu" "$@" || exit 1
    for m in IQ2_XXS IQ2_M; do repro_check "${m}_b12386" "$m"; done
    say "KLC_PHASE_DONE eval" ;;
  repro)  # re-run only the b12386 repro checks + mark the eval phase done (after a repro-only failure)
    for m in IQ2_XXS IQ2_M; do repro_check "${m}_b12386" "$m"; done
    say "KLC_PHASE_DONE eval" ;;
  teacher)
    [ -s "$TEACHER" ] && { say "KLC_TEACHER exists $TEACHER"; exit 0; }
    if [ ! -s "$BF16" ]; then
      say "KLC_TEACHER_BF16_START (omk_qad.gguf_dense, as gguf_27b_uw4/convert_bf16.sh)"
      bash "$Q/gguf_27b_uw4/convert_bf16.sh" >> "$W/log/convert_bf16.log" 2>&1
      [ -s "$BF16" ] || { say "KLC_FAIL teacher BF16 convert (log $W/log/convert_bf16.log)"; exit 1; }
    fi
    say "KLC_TEACHER_Q8_START"
    nice -n 10 taskset -c "$CORES" /mnt/sdc/ml/llama.cpp-b12386/build/bin/llama-quantize "$BF16" "$TEACHER.part" Q8_0 \
      "$THREADS" > "$W/log/quantize_q8.log" 2>&1 && mv "$TEACHER.part" "$TEACHER" \
      || { say "KLC_FAIL teacher Q8_0 quantize"; exit 1; }
    ( cd "$G27" && sha256sum "${TEACHER##*/}" > "${TEACHER##*/}.sha256" )
    say "KLC_TEACHER_DONE $TEACHER $(stat -c %s "$TEACHER") (BF16 $BF16 kept, $(stat -c %s "$BF16") bytes; rebuildable)" ;;
  replay)
    gpu=${2:?gpu index}; shift 2
    [ -s "$TEACHER" ] || { say "KLC_FAIL replay: no teacher $TEACHER (run: bs2_kl_by_class.sh teacher)"; exit 1; }
    if [ ! -s "$RETEACHED" ]; then
      say "KLC_RETEACH_START $TEACHER"
      ( cd "$OMK" && CUDA_VISIBLE_DEVICES=$gpu nice -n 5 taskset -c "$CORES" "$PY" -W ignore -m omk_qad.gguf_reteach \
          --gguf "$TEACHER" --eval "$REPLAY/eval.replay.stub.pt" --out "$RETEACHED" --parts "$W/parts/reteach_Q8_0" \
          --bin "$BIN_OC" --n-vocab 248320 --topk 256 --device cuda:0 --ngl 999 --threads "$THREADS" ) \
          > "$W/log/reteach_Q8_0.log" 2>&1 && [ -s "$RETEACHED" ] \
        || { say "KLC_FAIL reteach $(tail -n 2 "$W/log/reteach_Q8_0.log" | tr '\n' ' ' | cut -c1-240)"; exit 1; }
      say "KLC_RETEACH_DONE $RETEACHED"
    fi
    score_set replay "$RETEACHED" "$gpu" "$@" || exit 1
    say "KLC_PHASE_DONE replay" ;;
  split)
    for set in eval replay; do
      cls=$W/classes.$set.npz; [ -s "$cls" ] || continue
      specs=(); for f in "$W"/pos/$set.*.pos.npz; do [ -s "$f" ] || continue
        n=${f##*/$set.}; specs+=("${n%.pos.npz}=$f"); done
      [ ${#specs[@]} -gt 0 ] || continue
      ref=IQ2_XXS; printf '%s\n' "${specs[@]}" | grep -q "^IQ2_XXS=" || ref=${specs[0]%%=*}
      nice -n 10 "$PY" -I "$W/split_by_class.py" --classes "$cls" --ref "$ref" --out "$W/split.$set.json" "${specs[@]}" \
        > "$W/log/split.$set.log" 2>&1 && say "KLC_SPLIT $set $W/split.$set.md" || say "KLC_FAIL split $set"
    done ;;
  *) sed -n 2,11p "$0"; exit 2 ;;
esac
