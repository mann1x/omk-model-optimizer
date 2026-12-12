#!/usr/bin/env bash
# bm-892/893/895: GPU0 lane for the K-FAC vs llama.cpp tier twins (the publish decision), sequential:
#   1. wait for the 20B factor collection (KFAC20_DONE) -- it holds GPU0 until then
#   2. 26B Q4_K_M twin (kfac + score)                          -> first publish-tier verdict
#   3. eval_20b.pt (20B F16 GGUF top-64 on the 44 eval rows)   -> the 20B reference
#   4. 20B Q4_K_M twin (ptq + kfac + score)
#   5. the rest: 26B IQ4_XS, IQ3_XXS, Q5_K_M, Q6_K; 20B IQ4_XS, IQ3_XXS, Q5_K_M, Q6_K  (disk-gated)
# Every tier appends an LT_TWIN line to <K>/ladder/twins.log. Stops (TD_DISK) when /mnt/sdc < 45 GB: a scored
# PTQ twin is deleted only on the owner's word (--rm-ptq on the twins script).
# Sentinels: TD_START / TD_STEP / TD_DISK / TD_DONE / TD_FAIL.
set -u
RUNS=/mnt/sdc/omk-model-optimizer/runs
TW=$RUNS/kfac_ladder_twins.sh
K20=$RUNS/g4_20b_kfac; K26=$RUNS/g4_agentic_kfac
LOG=$RUNS/kfac_twins_driver.log
PY=/srv/ml/envs/envs/omk-modelopt/bin/python; OMK=/mnt/sdc/omk-model-optimizer/code/omk-wip-iq2w
say() { echo "[td $(date -u +%FT%TZ)] $*" | tee -a $LOG; }
die() { say "TD_FAIL $*"; exit 1; }
disk() { df --output=avail -BG /mnt/sdc | tail -1 | tr -dc 0-9; }
twin() {  # <26b|20b> <tier>
  local a; a=$(disk); [ "$a" -ge 45 ] || { say "TD_DISK ${a}G free on /mnt/sdc: stopping before $1 $2 (owner's word needed to delete scored PTQ twins)"; exit 2; }
  say "TD_STEP $1 $2 (${a}G free)"
  bash $TW $1 $2 all || die "twin $1 $2"
}
say "TD_START"
L20=$K20/collect_g10.log
until grep -q "KFAC20_DONE\|KFAC20_FAIL" $L20 2>/dev/null; do sleep 60; done
grep -q KFAC20_DONE $L20 || die "20B factors failed: $(grep KFAC20_FAIL $L20 | tail -1)"
say "20B factors ready: $(grep KFAC20_DONE $L20 | cut -c1-160)"
twin 26b Q4_K_M
if [ ! -s $K20/eval_20b.pt ]; then
  say "TD_STEP eval_20b.pt"
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$OMK $PY $RUNS/build_eval_from_gguf.py \
    --gguf /srv/ml/scratch/sft12_ac_imatrix/gemma-4-20B-v9-agentic-sft11-mlk8-noa-sft12-F16.gguf \
    --rows $RUNS/g4_agentic_iq2_r16k/cache/eval.pt --out $K20/eval_20b.pt \
    --bin /mnt/sdc/omk-model-optimizer/llama_topk_b12386/llama_topk --omk $OMK --topk 64 \
    > $K20/eval_20b.log 2>&1 < /dev/null
  grep -q "EVAL_FROM_GGUF OK" $K20/eval_20b.log || { tail -8 $K20/eval_20b.log | tee -a $LOG; die "eval_20b"; }
  say "$(grep EVAL_FROM_GGUF $K20/eval_20b.log)"
fi
twin 20b Q4_K_M
for t in IQ4_XS IQ3_XXS Q5_K_M Q6_K; do twin 26b $t; twin 20b $t; done
say "TD_DONE"
grep LT_TWIN $K26/ladder/twins.log $K20/ladder/twins.log | tee -a $LOG
