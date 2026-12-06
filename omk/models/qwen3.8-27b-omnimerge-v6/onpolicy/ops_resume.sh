#!/bin/bash
# Resume what ops_drain.sh drained: the v6 stage in active.json (if its state is drained; same command, omk_qad resumes) and every
# cyber chain in the registry that is not running (rerun skips finished steps). Detached: setsid nohup ... < /dev/null.
Q=/mnt/sdc/omk-model-optimizer/runs/v6_qad_onpolicy; R=/mnt/sdc/ml/cybertiel/ops_chains.txt
if [ -s $Q/active.json ]; then
  eval "$(python3 -c "import json,shlex;d=json.load(open('$Q/active.json'));print('stage=%s st=%s rl=%s lg=%s'%tuple(shlex.quote(d[k]) for k in ('stage','state','relaunch','log')))")"
  s=$(python3 -c "import json;print(json.load(open('$st')).get('status'))" 2>/dev/null)
  if [ "$s" = drained ]; then setsid nohup bash -c "$rl" >> "$lg" 2>&1 < /dev/null & echo "V6_RESUMED stage $stage pid $!"
  else echo "V6 stage $stage status $s: not resuming"; fi
fi
[ -s $R ] && while IFS='|' read -r pf rl lg; do
  pid=$(cat "$pf" 2>/dev/null); if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then echo "CYBER $(basename $pf .pid) running"; continue; fi
  grep -q "_DONE$" <(grep -ao "[A-Z]*_DONE" "$lg" | tail -1) && { echo "CYBER $(basename $pf .pid) finished"; continue; }
  setsid nohup bash -c "$rl" >> "$lg" 2>&1 < /dev/null & echo "CYBER_RESUMED $(basename $pf .pid) pid $!"
done < $R
