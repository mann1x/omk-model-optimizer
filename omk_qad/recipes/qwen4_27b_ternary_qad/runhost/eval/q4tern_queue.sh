#!/bin/bash
# bm-926 eval queue for one bs2 GPU: runs q4tern_eval.sh for each "NAME|GGUF|LCB_MAXGEN|SRV_EXTRA" entry in order.
# Before starting: waits (bounded 6 h) until no omk_eval process still targets PORT (e.g. the 32k LCB run of the smoke),
# then stops any engine left on PORT. Drain: touch results/DRAIN. Lines QQ_* in results/q4tern_queue.log.
#   q4tern_queue.sh GPU PORT ENTRY...
set -u
G=$1; PORT=$2; shift 2; E=/mnt/sdc/ml/qwen4/evals; L=$E/results/q4tern_queue.log; mkdir -p $E/results
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$L"; }
busy() { ps -eo args | awk -v p="--port $PORT " '/[o]mk_eval.py/ && index($0, p)' | grep -q .; }
for i in $(seq 1 720); do busy || break; [ $i = 1 ] && say "QQ_WAIT gpu$G port $PORT: an omk_eval still targets it"; sleep 30; done
busy && { say "QQ_ABORT gpu$G: port $PORT still in use after 6 h"; exit 1; }
e=$(ps -eo pid,args | awk -v p="--port $PORT " '/[o]pencoti-llamafile-0\.10\.5-c14-bare/ && index($0, p) {print $1}'); [ -n "$e" ] && { kill -TERM $e; sleep 15; say "QQ_STOPPED old engine $e on port $PORT"; }
for ent in "$@"; do
  IFS='|' read -r N F MG X <<< "$ent"
  [ -e $E/results/DRAIN ] && { say "QQ_DRAINED before $N"; exit 0; }
  say "QQ_RUN $N gpu$G lcb_maxgen ${MG:-template}"
  env ${MG:+LCB_MAXGEN=$MG} bash $E/q4tern_eval.sh "$N" "$F" "$G" "$PORT" $X
  say "QQ_END $N rc $?"
done
say "QQ_DONE gpu$G"
