#!/bin/bash
# bm-934 step 2: KTQ3_0 CPU screening on bs2 (omk_qad/recipes/ktq3/screen.py). CPU only, never a GPU: stage B
# trains on both bs2 GPUs and must not be slowed -> nice 19, ionice idle, CUDA_VISIBLE_DEVICES='', <= 16 threads.
#   bs2_ktq3_screen.sh start [extra screen.py args]   detached run; resumable (finished (tensor, arm) pairs are kept)
#   bs2_ktq3_screen.sh drain                          stop between arms (exit 75); start again to resume
#   bs2_ktq3_screen.sh status                         pid, last log lines, summary
#   bs2_ktq3_screen.sh fg [args]                      foreground (smoke tests)
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
OMK=${OMK:-$(cd "$HERE/../../.." && pwd)}
PY=${PY:-/mnt/sdc/envs/omk-modelopt-q4/bin/python}
OUT=${KTQ3_OUT:-/mnt/sdc/ml/ktq3/screen}
THREADS=${KTQ3_THREADS:-12}
LOG=$OUT/screen.log
mkdir -p "$OUT"
ENVV=(CUDA_VISIBLE_DEVICES= "OMK_GGML_THREADS=$THREADS" "OMP_NUM_THREADS=$THREADS" "MKL_NUM_THREADS=$THREADS"
      TMPDIR=/mnt/sdc/envs/tmp XDG_CACHE_HOME=/mnt/sdc/envs/xdg_cache HF_HUB_OFFLINE=1 "PYTHONPATH=$OMK")
CMD=(nice -n 19 ionice -c3 env "${ENVV[@]}" "$PY" -W ignore -m omk_qad.recipes.ktq3.screen --out "$OUT"
     --threads "$THREADS")
case "${1:-status}" in
  start)
    shift
    if [ -s "$OUT/pid" ] && kill -0 "$(cat "$OUT/pid")" 2>/dev/null; then echo "running: pid $(cat "$OUT/pid")"; exit 1; fi
    rm -f "$OUT/control"
    echo "[$(date -u +%FT%TZ)] START code $(cat "$OMK/COMMIT" 2>/dev/null) args $*" >> "$LOG"
    # shellcheck disable=SC2016  # $0 / $@ belong to the inner shell
    ( cd "$OMK" && setsid nohup bash -c 'echo $$ > "$0/pid"; exec "${@}"' "$OUT" "${CMD[@]}" "$@" \
        >> "$LOG" 2>&1 < /dev/null & ) > /dev/null 2>&1
    sleep 2; echo "pid $(cat "$OUT/pid" 2>/dev/null) log $LOG" ;;
  drain) echo drain > "$OUT/control"; echo "drain requested (stops after the current arm)" ;;
  fg) shift; cd "$OMK" && "${CMD[@]}" "$@" ;;
  status)
    p=$(cat "$OUT/pid" 2>/dev/null); if [ -n "$p" ] && kill -0 "$p" 2>/dev/null; then echo "RUNNING pid $p"; else echo "not running"; fi
    grep -a "KTQ3S_" "$LOG" 2>/dev/null | tail -n 8
    echo "arms done: $(cat "$OUT"/tensors/*.json 2>/dev/null | grep -c '"seconds"')" ;;
  *) echo "usage: $0 start|drain|status|fg"; exit 2 ;;
esac
