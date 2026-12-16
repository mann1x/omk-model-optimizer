#!/bin/bash
# bm-926: full QAD to ternary of the pruned Qwen4-27B-A3B-Coder on bs2, both GPUs. Resume = run this again.
# Drain: run.sh drain, or runs/v6_onpolicy/ops_drain.sh: the run is registered in runs/v6_qad_onpolicy/active.json, so
# the disk guard (ops_diskguard.sh) drains it when /mnt/sdc falls below its limit. W&B: ~/.netrc or WANDB_API_KEY.
set -uo pipefail
T=/mnt/sdc/ml/qwen4/ternary_v1; OMK=/mnt/sdc/omk-model-optimizer/code/omk-qwen4qad
R=$OMK/omk_qad/recipes/qwen4_27b_ternary_qad/run.sh; A=/mnt/sdc/omk-model-optimizer/runs/v6_qad_onpolicy
C=$T/cache_27b_v1; OUTD=$T/run1; TLOG=$T/run1.train.log; LOG=$T/run1.driver.log
export SNAPSHOT_KEEP=${SNAPSHOT_KEEP:-1}
say() { echo "[q4tern $(date -u +%FT%TZ)] $*" | tee -a $LOG; }
fail() { say "Q4TERN_FAIL $*"; exit 1; }
[ -x $R ] || fail "no recipe $R"
[ -n "${WANDB_API_KEY:-}" ] || grep -q "api.wandb.ai" ~/.netrc 2>/dev/null || fail "no W&B credential"
[ -s $C/cache.json ] || fail "cache not complete (no cache.json)"
n=$(ls $C/train_*.pt 2>/dev/null | wc -l); [ "$n" -eq 86 ] || fail "cache has $n shards, 86 expected"
[ -s $C/imatrix.gguf ] && [ -s $C/eval.pt ] || fail "cache lacks imatrix.gguf or eval.pt"
for g in 0 1; do
  used=$(nvidia-smi --id=$g --query-gpu=memory.used --format=csv,noheader,nounits)
  [ "${used:-99999}" -lt 2000 ] || fail "GPU$g not free ($used MiB)"
done
free=$(df --output=avail -BG /mnt/sdc | tail -1 | tr -dc 0-9)
have=$(du -s -BG $OUTD 2>/dev/null | cut -f1 | tr -dc 0-9)
need=$(( 63 * (SNAPSHOT_KEEP + 1) + 55 ))   # checkpoints held during a save + the guard's drain limit
[ $(( free + ${have:-0} )) -ge $need ] || fail "${free}G free + ${have:-0}G in the run < ${need}G for keep $SNAPSHOT_KEEP"
mkdir -p $OUTD/stage1
python3 - "$OUTD" "$R" "$TLOG" "$A/active.json.new" <<'PY'
import json, sys
o, r, l, dst = sys.argv[1:5]
json.dump({"stage": "bm926-q4tern-run1", "control": o + "/stage1/control", "state": o + "/stage1/state.json",
           "relaunch": "bash " + r.replace("run.sh", "runhost/bs2_train.sh"), "log": l, "drain": "bash " + r + " drain"},
          open(dst, "w"))
PY
mv $A/active.json.new $A/active.json
say "Q4TERN_START code $(cat $OMK/COMMIT) keep $SNAPSHOT_KEEP free ${free}G out $OUTD"
bash $R train || fail "trainer rc $?: $(tail -n 3 $TLOG | tr '\n' ' ' | cut -c1-300)"
st=$(python3 -c "import json;print(json.load(open('$OUTD/stage1/state.json')).get('status'))" 2>/dev/null)
[ "$st" = drained ] && { say "Q4TERN_DRAINED (resume = run again)"; exit 0; }
say "Q4TERN_DONE status $st"
