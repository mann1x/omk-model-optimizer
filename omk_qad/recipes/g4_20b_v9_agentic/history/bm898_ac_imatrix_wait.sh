#!/bin/bash
# bm898_ac_imatrix_wait.sh -- block until the bm-898 AC imatrix chain (bm898_ac_imatrix.sh) writes ACIM_DONE or
# ACIM_FAIL, or until no bm898_ac_imatrix.sh process is left without a sentinel (external kill). Prints the sentinel
# lines and the imatrix progress tail; exit 0 on ACIM_DONE, 1 otherwise. Polls every 60 s, gives up after $1 s
# (default 9000). Run detached from solidpc: ssh bs2 'bash .../bm898_ac_imatrix_wait.sh' < /dev/null (background).
set -u
MAX=${1:-9000}
C=/mnt/sdc/omk-model-optimizer/runs/bm898_f16/ac_imatrix.chain.log
R=/mnt/sdc/ml/v9a_base/mlk8-noa-sft11/gguf/imatrix_run.log
t=0
while [ "$t" -lt "$MAX" ]; do
  if grep -qE "ACIM_DONE|ACIM_FAIL" "$C" 2>/dev/null; then break; fi
  if ! ps -eo args | grep -q "[b]m898_ac_imatrix.sh"; then
    echo "ACIM_WAIT: no bm898_ac_imatrix.sh process and no sentinel -- external kill?"
    break
  fi
  sleep 60; t=$((t + 60))
done
[ "$t" -ge "$MAX" ] && echo "ACIM_WAIT: timeout after $MAX s"
grep -E "ACIM_" "$C" | tail -n 4 | cut -c1-300
tail -c 300 "$R" 2>/dev/null | tr "\r" "\n" | tail -n 1 | cut -c1-200
ls -la /mnt/sdc/ml/v9a_base/mlk8-noa-sft11/gguf/imatrix*.dat 2>/dev/null
grep -q "ACIM_DONE" "$C" 2>/dev/null
