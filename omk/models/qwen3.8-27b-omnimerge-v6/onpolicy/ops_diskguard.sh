#!/bin/bash
# Owner 2026-12-03: "Keep sdc at an healthy level of disk space free".
# Watches /mnt/sdc free space every 2 min. Below WARN_G: logs DISK_WARN (hourly check reports it + proposes cleanup).
# Below DRAIN_G: runs ops_drain.sh once (drains ONLY our registered chains: v6 active.json stage + ops_chains.txt),
# so nothing dies on ENOSPC mid-write; resume later with ops_resume.sh after space is freed. Deletes nothing.
set -u
WARN_G=${WARN_G:?}; DRAIN_G=${DRAIN_G:?}
B=/mnt/sdc/omk-model-optimizer/runs/v6_onpolicy
L=$B/ops_diskguard.log
echo $$ > $B/ops_diskguard.pid
echo "[$(date -u +%FT%TZ)] DISKGUARD_ARMED pid $$ warn<${WARN_G}G drain<${DRAIN_G}G" >> $L
drained=0; last_warn=0
while :; do
  free=$(df -BG --output=avail /mnt/sdc | tail -1 | tr -dc 0-9)
  if [ -z "$free" ]; then echo "[$(date -u +%FT%TZ)] DISKGUARD_FAIL df unreadable" >> $L; exit 1; fi
  now=$(date +%s)
  if [ "$free" -lt "$DRAIN_G" ] && [ $drained -eq 0 ]; then
    echo "[$(date -u +%FT%TZ)] DISK_DRAIN free ${free}G < ${DRAIN_G}G -> ops_drain.sh" >> $L
    bash $B/ops_drain.sh >> $L 2>&1; drained=1
  elif [ "$free" -lt "$WARN_G" ] && [ $((now-last_warn)) -ge 1800 ]; then
    echo "[$(date -u +%FT%TZ)] DISK_WARN free ${free}G < ${WARN_G}G" >> $L; last_warn=$now
  fi
  [ "$free" -ge "$WARN_G" ] && drained=0
  sleep 120
done
