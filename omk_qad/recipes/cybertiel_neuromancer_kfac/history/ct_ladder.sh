#!/bin/bash
# ct_ladder.sh -- the Cyber-Tiel-Coder-27B-A3B K-FAC ladder driver (bm-909), GPU1 (CUDA_VISIBLE_DEVICES=1 in ct_env.sh):
#   0. expected scored-position count of the cache eval rows (role > 0, as the scorer counts) -> $LAD/eval_expect_scored
#   1. base gate: the BF16 GGUF scored against the HF teacher's cached top-k (KL must be ~0: same basis as every tier number)
#   2. ct_tier.sh for each entry of $TIERS (TIER or TIER:arm), in order; a finished tier is skipped.
#   Pause/drain: echo pause|drain > $LAD/control (between stages; kfac_round also drains at its layer boundary via
#   $LAD/<tier>/kfac.control). Rerun = resume. Sentinels CTL_START / CTL_GATE / CTL_TIER / CTL_DONE / CTL_FAIL / CTL_DRAINED.
set -uo pipefail
HERE=$(dirname "$(readlink -f "$0")"); . $HERE/ct_env.sh
mkdir -p $LAD; LOG=$LAD/ladder.log; RELAUNCH="bash $HERE/ct_ladder.sh"
say(){ echo "[ctl $(date -u +%FT%TZ)] $*" | tee -a $LOG; }
fail(){ say "CTL_FAIL $*"; exit 1; }
python3 -c "import json; json.dump(dict(stage='ladder',control='$LAD/control',state='$LOG',relaunch='$RELAUNCH',log='$LOG'),open('$R/active.json.tmp','w'))" && mv $R/active.json.tmp $R/active.json
[ "$(cat $LAD/control 2>/dev/null)" = drain ] && echo run > $LAD/control
used=$(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits); [ "${used:-99999}" -lt 2000 ] || fail "GPU1 not free ($used MiB)"
say "CTL_START tiers: $TIERS"
if [ ! -s $LAD/eval_expect_scored ]; then
  $PY -c "import torch; e=torch.load('$CACHE/eval.pt', map_location='cpu', weights_only=False); print(int((e['role'][:, 1:] > 0).sum()))" > $LAD/eval_expect_scored.tmp \
    && mv $LAD/eval_expect_scored.tmp $LAD/eval_expect_scored || fail "eval_expect_scored"
fi
EXPECT=$(cat $LAD/eval_expect_scored)
G=$LAD/base_gate; mkdir -p $G
if [ ! -s $G/bf16.eval.json ]; then
  PYTHONPATH=$OMK $TS $PY $SCORER --gguf $BASE --eval $CACHE/eval.pt --bin $TOPK --omk $OMK --topk 256 --n-vocab $NVOCAB \
    --expect-scored $EXPECT --device cuda:0 --out $G/bf16.eval.json.tmp > $G/bf16.eval.log 2>&1 < /dev/null \
    && grep -q "GGUF_STUDENT_EVAL OK" $G/bf16.eval.log && mv $G/bf16.eval.json.tmp $G/bf16.eval.json || fail "base gate: $(tail -3 $G/bf16.eval.log | tr '\n' ' ')"
fi
k=$(python3 -c "import json; r=json.load(open('$G/bf16.eval.json')); print('%.5f/%.4f' % (r['klk'], r['top1']))")
# floor, not ~0: on this A3B MoE the BF16 GGUF (bit-identical tensors to the HF teacher, checked 06:45Z) scores 0.00644 against
# the torch teacher (expert routing flips on backend rounding; the release Q8_0 llama-perplexity KLD is 0.0273). The gate
# catches a wrong model / template (>= 0.02), and the floor is recorded next to every tier number.
python3 -c "import json,sys; sys.exit(0 if json.load(open('$G/bf16.eval.json'))['klk'] < 0.02 else 1)" || fail "base gate KL $k (BF16 GGUF != teacher basis)"
say "CTL_GATE BF16 GGUF vs teacher $k (backend floor), scored $EXPECT"
for e in $TIERS; do
  bash $HERE/ct_tier.sh ${e%%:*} $( [[ $e == *:* ]] && echo ${e#*:} ); rc=$?
  [ $rc -eq 75 ] && { say "CTL_DRAINED at $e; resume = $RELAUNCH"; exit 3; }
  [ $rc -eq 0 ] || fail "tier $e rc=$rc (see $LAD/tiers.log)"
  say "CTL_TIER $e $(grep -a CT_TWIN $LAD/tiers.log | tail -1 | cut -d' ' -f4-)"
done
say "CTL_DONE"
