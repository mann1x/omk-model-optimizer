#!/bin/bash
# Drain everything of ours on bs2 (owner 2026-12-03: "everything you do in these 3 days must be possible to drain it and resume it
# quickly"). v6: the active omk_qad stage (runs/v6_qad_onpolicy/active.json) gets "drain" in its control file and exits at its next
# boundary (cache: 64-window shard ~3.5 min; factors: pass ~8 min; rounding: layer; QAD: step ~35 s + checkpoint). Cyber chains
# (registry /mnt/sdc/ml/cybertiel/ops_chains.txt: pidfile|relaunch|log): process group killed (servers included); lm-eval sqlite +
# CWEval raw files keep finished samples, the chains skip finished steps on rerun. Wait for exit: ops_status (this script prints it).
Q=/mnt/sdc/omk-model-optimizer/runs/v6_qad_onpolicy; R=/mnt/sdc/ml/cybertiel/ops_chains.txt
if [ -s $Q/active.json ]; then
  read -r stage ctl st <<<"$(python3 -c "import json;d=json.load(open('$Q/active.json'));print(d['stage'],d['control'],d['state'])")"
  s=$(python3 -c "import json;print(json.load(open('$st')).get('status'))" 2>/dev/null)
  if [ "$s" = running ] || [ "$s" = paused ]; then echo drain > "$ctl"; echo "V6_DRAIN_REQUESTED stage $stage ($ctl); exits at its next boundary"
  else echo "V6 stage $stage status $s: nothing to drain"; fi
fi
[ -s $R ] && while IFS='|' read -r pf rl lg; do
  pid=$(cat "$pf" 2>/dev/null); [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null || { echo "CYBER $(basename $pf .pid) not running"; continue; }
  pg=$(ps -o pgid= -p "$pid" | tr -d ' ')
  [ "$pg" = "$pid" ] || { echo "CYBER $(basename $pf .pid) pid $pid is not its group leader (pgid $pg): NOT killing, drain by hand"; continue; }
  kill -TERM -- -"$pid" && echo "CYBER_DRAINED $(basename $pf .pid) (group $pid); resume = ops_resume.sh"
done < $R
