#!/bin/bash
# bm-917 item 7a: what the online Hadamard costs in the engine. llama-bench (opencoti c14 r29 tools) on a PTQ1_0 model,
# arms interleaved ROUNDS times: default / OPENCOTI_HADAMARD_OFF=1 (rotation skipped, outputs wrong by design: timing
# only) / GGML_CUDA_FWHT_FUSION=0 (CUDA only: the unfused path of pre-Volta cards). MODE=gpu (GPU1, batch-1 decode +
# prefill; opencoti's native CUDA build -- the r29 tools kit cannot load its CUDA backend, opencoti 2026-12-15) or
# MODE=cpu (no GPU; the r29 kit: the native build stubs tinyBLAS, its CPU numbers are not the engine's).
# Lines AB_*; raw llama-bench JSON lines in $O/<mode>.jsonl. Stop: touch $O/stop
set -uo pipefail
R=/mnt/sdc/omk-model-optimizer/runs/bm917_rot; O=$R/${OUT:-rot_ab}; D=/mnt/sdc/opencoti-tools/tools-c14r29-2612101820001
M=${MODEL:-/mnt/sdc/opencoti-models/bonsai2.5/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf}
MODE=${MODE:?MODE must be gpu or cpu}; ROUNDS=${ROUNDS:-3}; THREADS=${THREADS:-16}
mkdir -p $O; export HOME=$D/home CUDA_DEVICE_ORDER=PCI_BUS_ID LD_LIBRARY_PATH=$D
say(){ echo "$(date -u +%T) $*"; }
if [ "$MODE" = gpu ]; then ARMS="default off unfused"; BA="-ngl 99 -fa 1 -p 512 -n 128 -r 3"; export CUDA_VISIBLE_DEVICES=1
  BENCH=/mnt/sdc/oc-native-cuda/bin/llama-bench; unset LD_LIBRARY_PATH
else ARMS="default off"; BA="-ngl 0 -dev none -p 64 -n 16 -r 2 -t $THREADS"; export CUDA_VISIBLE_DEVICES= GGML_VK_VISIBLE_DEVICES=
  BENCH=$D/llama-bench; fi
say "AB_START mode $MODE model $(basename $M) rounds $ROUNDS load $(cut -d' ' -f1-3 /proc/loadavg)"
for r in $(seq 1 $ROUNDS); do
  for arm in $ARMS; do
    [ -e $O/stop ] && { say "AB_STOPPED"; exit 0; }
    case $arm in default) E="";; off) E="OPENCOTI_HADAMARD_OFF=1";; unfused) E="GGML_CUDA_FWHT_FUSION=0";; esac
    out=$(cd $D && env $E $BENCH -m $M $BA -o jsonl 2>$O/$MODE.$arm.$r.err) || { say "AB_FAIL $arm round $r: $(tail -1 $O/$MODE.$arm.$r.err)"; exit 1; }
    echo "$out" | while read -r line; do [ -n "$line" ] && echo "{\"arm\":\"$arm\",\"round\":$r,\"bench\":$line}" >> $O/$MODE.jsonl; done
    say "AB $MODE $arm r$r $(echo "$out" | python3 -c "
import sys,json
for l in sys.stdin:
    l=l.strip()
    if l.startswith('{'):
        d=json.loads(l); print('pp' if d.get('n_gen',0)==0 else 'tg', '%.2f' % d['avg_ts'], d.get('backends',''), end='  ')
") load $(cut -d' ' -f1 /proc/loadavg)"
  done
done
say "AB_DONE $MODE"
