#!/bin/bash
# ct_batch_floor_after_iq2xs.sh -- owner 2026-12-05 07:46: after the IQ2_XS pair, drain the ladder at the tier boundary, run the
#   bm-892 batch-composition floor test on the Coder teacher (4 role windows, batch of 4 vs each alone, KL split assistant /
#   context / pad) alone on GPU1, then relaunch the ladder (resumes at Q4_K_M). Sentinels CTB_* in $LAD/batch_floor.log.
set -uo pipefail
. /mnt/sdc/omk-model-optimizer/runs/ct_coder_qad/ct_env.sh
O=$LAD/batch_floor.log; say(){ echo "[ctb $(date -u +%FT%TZ)] $*" | tee -a $O; }
C=/mnt/sdc/ml/cybertiel/onpolicy_corpus/corpus_v1
for i in $(seq 1 1440); do grep -q "CT_TWIN IQ2_XS size" $LAD/tiers.log 2>/dev/null && break; grep -q "CTL_FAIL" <(sed -n '/CTL_START/h;/CTL_START/!H;${x;p}' $LAD/ladder.log) && { say "CTB_FAIL ladder failed before IQ2_XS"; exit 1; }; sleep 30; done
grep -q "CT_TWIN IQ2_XS size" $LAD/tiers.log || { say "CTB_FAIL no IQ2_XS after 12 h"; exit 1; }
echo drain > $LAD/control; say "CTB_DRAIN requested after IQ2_XS"
for i in $(seq 1 720); do grep -q CTL_DRAINED <(sed -n '/CTL_START/h;/CTL_START/!H;${x;p}' $LAD/ladder.log) && break; sleep 30; done
grep -q CTL_DRAINED <(sed -n '/CTL_START/h;/CTL_START/!H;${x;p}' $LAD/ladder.log) || { say "CTB_FAIL ladder did not drain in 6 h"; exit 1; }
for i in $(seq 1 20); do used=$(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits); [ "${used:-99999}" -lt 2000 ] && break; sleep 15; done
[ "${used:-99999}" -lt 2000 ] || { say "CTB_FAIL GPU1 not free ($used MiB)"; exit 1; }
say "CTB_START"
PYTHONPATH=$OMK $TS $PY $R/ct_batch_floor.py $HF 2048 $C/eval_part1.roles.jsonl $C/eval_part2.roles.jsonl $C/eval_part3.roles.jsonl $C/train.roles.jsonl \
  > $LAD/batch_floor.out 2>&1 < /dev/null; rc=$?
grep -a -E "FLOOR|all-position" $LAD/batch_floor.out | tee -a $O
[ $rc -eq 0 ] && grep -q DIAG4_DONE $LAD/batch_floor.out && say "CTB_DONE" || say "CTB_FAIL diag rc=$rc: $(tail -3 $LAD/batch_floor.out | tr '\n' ' ')"
# vision probe (owner 08:00 "probe, then add vision"): the BF16 GGUF + peculiar-ragdoll's mmproj-BF16 (Ornith's own projector),
# 5 non-guessable colour bands WITH the image and a NO-image control, on GPU1 while the ladder is paused
say "CTB_VISION_START"
VP_TEST=$BASE VP_MMPROJ=/mnt/sdc/ml/cybertiel/mmproj/mmproj-BF16.gguf VP_BIN=$BIN/llama-server VP_NGL=99 VP_PORT=8197 \
  VP_PNG=$LAD/vision_test5.png VP_LOG=$LAD/vision_probe.server.log $PY $R/ct_vision_probe.py > $LAD/vision_probe.out 2>&1 < /dev/null
grep -a -E "answer|matched|server did not" $LAD/vision_probe.out | tee -a $O; say "CTB_VISION_DONE"
( setsid nohup bash $R/ct_ladder.sh > $R/ladder.nohup.out 2>&1 < /dev/null & echo $! > $R/ladder.pid ); say "CTB_RELAUNCHED ladder pid $(cat $R/ladder.pid)"
