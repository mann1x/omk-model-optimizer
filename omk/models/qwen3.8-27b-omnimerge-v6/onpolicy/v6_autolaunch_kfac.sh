#!/bin/bash
# Owner 2026-12-03 ~11:4x CET: "Approve, auto-launch" -- start v6_kfac_onpolicy.sh on GPU0 when the cache prints V6CACHE_OK.
# Waits through a drain/resume of the cache; exits (no launch) on V6CACHE_FAIL or after 12 h. Lines V6AUTO_* in kfac_chain.log.
Q=/mnt/sdc/omk-model-optimizer/runs/v6_qad_onpolicy; B=/mnt/sdc/omk-model-optimizer/runs/v6_onpolicy; L=$Q/kfac_chain.log
echo $$ > $Q/v6_autolaunch.pid
n0=$(wc -l < $Q/cache.log)
echo "[v6auto $(date -u +%FT%TZ)] V6AUTO_ARMED pid $$ watching $Q/cache.log from line $n0" >> $L
for i in $(seq 1 1440); do
  new=$(tail -n +$((n0 + 1)) $Q/cache.log | grep -a "V6CACHE_OK\|V6CACHE_FAIL" | tail -1)
  case "$new" in
    *V6CACHE_OK*) echo "[v6auto $(date -u +%FT%TZ)] V6AUTO_LAUNCH ($new)" >> $L
                  setsid nohup bash $B/v6_kfac_onpolicy.sh >> $L 2>&1 < /dev/null & exit 0 ;;
    *V6CACHE_FAIL*) echo "[v6auto $(date -u +%FT%TZ)] V6AUTO_ABORT cache failed: $new" >> $L; exit 1 ;;
  esac
  sleep 30
done
echo "[v6auto $(date -u +%FT%TZ)] V6AUTO_TIMEOUT 12 h without V6CACHE_OK" >> $L; exit 1
