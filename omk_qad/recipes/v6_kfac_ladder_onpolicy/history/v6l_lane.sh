#!/bin/bash
# v6l_lane.sh -- bm-914: runs v6l_tier.sh over $TIERS in order on bs2 GPU0, one at a time. A tier that fails or fails the gate is
# logged and the lane goes on; drain (exit 75) stops the lane. Rerun = resume (finished tiers skip). V6LANE_* in ladder.log.
H="$(dirname "$(readlink -f "$0")")"; . $H/v6l_env.sh; mkdir -p $LAD/ollama_pub; LOG=$LAD/ladder.log
echo $$ > $LAD/lane.pid; echo "[v6lane $(date -u +%FT%TZ)] V6LANE_START tiers: $TIERS" >> $LOG
for T in $TIERS; do
  bash $H/v6l_tier.sh $T; rc=$?
  [ $rc -eq 75 ] && { echo "[v6lane $(date -u +%FT%TZ)] V6LANE_DRAINED at $T" >> $LOG; exit 75; }
  [ $rc -ne 0 ] && echo "[v6lane $(date -u +%FT%TZ)] V6LANE_TIER_FAIL $T rc=$rc (continuing)" >> $LOG
done
echo "[v6lane $(date -u +%FT%TZ)] V6LANE_DONE" >> $LOG
