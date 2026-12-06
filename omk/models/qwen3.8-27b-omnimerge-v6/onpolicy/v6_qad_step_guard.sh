#!/bin/bash
# v6_qad_step_guard.sh -- drain the v6 QAD before its next 60 GB checkpoint (step AT) unless /mnt/sdc has NEED_G free by then.
# 2026-12-03 20:23Z the disk guard drained QAD at step 101 (ckpt_step100 + last.pt = 120G); keep-2 steady state needs ~240G peak.
# Cancel: touch $B/qsg.off. Failure exit after MAX_H hours.
set -u
S=/mnt/sdc/omk-model-optimizer/runs/v6_qad_onpolicy/qad_v6_onpolicy_e1/stage1
B=/mnt/sdc/omk-model-optimizer/runs/v6_onpolicy; L=$B/v6_qad_step_guard.log
AT=${AT:-190}; NEED_G=${NEED_G:-210}; MAX_H=${MAX_H:-4}
say(){ echo "[$(date -u +%FT%TZ)] $*" >> $L; }
echo $$ > $B/qsg.pid; say "QSG_ARMED pid $$ drain at step>=$AT unless free>=${NEED_G}G"
end=$(( $(date +%s) + MAX_H*3600 ))
while :; do
  [ -e $B/qsg.off ] && { say "QSG_OFF"; exit 0; }
  st=$(grep -a -o "^step [0-9]*" $S/log.txt | tail -1 | tr -dc 0-9)
  free=$(df -BG --output=avail /mnt/sdc | tail -1 | tr -dc 0-9)
  if [ -n "$st" ] && [ "$st" -ge "$AT" ]; then
    if [ "$free" -lt "$NEED_G" ]; then echo drain > $S/control; say "QSG_DRAIN step $st free ${free}G < ${NEED_G}G"; exit 0
    else say "QSG_PASS step $st free ${free}G"; exit 0; fi
  fi
  [ "$(date +%s)" -gt "$end" ] && { say "QSG_TIMEOUT step ${st:-?}"; exit 1; }
  sleep 30
done
