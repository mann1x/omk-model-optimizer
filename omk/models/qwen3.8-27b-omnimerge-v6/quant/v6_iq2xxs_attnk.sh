#!/bin/bash
# v6_iq2xxs_attnk.sh -- owner 2026-11-30 09:00 CET: "Why IQ2_XXS is missing it? it's also the source of the QAD... update it and publish it".
#   Step A (this script, GPU1): the same attention K-FAC as the other 22 tiers (v6_attn_kfac.sh stage 2) on the PUBLISHED IQ2_XXS: kfac_round
#   --stems attn --ref <published> -> $LAD/IQ2_XXS/attnk/kfac.gguf (MLP and every non-attention byte kept), gates: no ENCODER_MISMATCH,
#   same size, then scored. Lines AK_* in $LAD/attnk.log (same format as v6_attn_kfac.sh). Publishing is step B (v6_iq2xxs_attnk_pub.sh).
set -uo pipefail
H="$(dirname "$(readlink -f "$0")")"; . $H/v6_env.sh
OMKA=/mnt/sdc/omk-model-optimizer/code/omk-v6attn; FA=$V/factors_attn_w512_s2048; LOG=$LAD/attnk.log
T=IQ2_XXS; D=$LAD/$T; A=$D/attnk; mkdir -p $A; P=/srv/ml/tmp/v6_qad/dl/$STEM-$T.gguf
export CUDA_VISIBLE_DEVICES=1
st(){ echo "[ak $T $(date -u +%FT%TZ)] $*" | tee -a $LOG; }
die(){ st "AK_FAIL $*"; exit 1; }
klk_of(){ python3 -c "import json; r=json.load(open('$1')); print('%.5f/%.4f' % (r['klk'], r['top1']))"; }
[ -s $A/kfac.eval.json ] && { st "AK_SKIP already scored"; exit 0; }
[ "$(sha256sum $P | cut -c1-64)" = "$(cut -c1-64 $D/kfac.gguf.sha256)" ] || die "published file sha != ladder kfac.gguf.sha256"
st "AK_START IQ2_XXS on GPU1 (ref = the published file)"
if [ ! -s $A/kfac.gguf ]; then
  PYTHONPATH=$OMKA taskset -c 0-15 $PY -m omk_qad.kfac_round --factors $FA --base $BASE --imatrix $IMAT --qtype auto --stems attn \
    --ref $P --out $A/kfac.gguf --device cuda:0 --llama-cpp $LC --report $A/kfac.json --control $A/kfac.control >> $A/kfac.log 2>&1 < /dev/null \
    || die "kfac_round rc=$?: $(tail -3 $A/kfac.log | tr '\n' ' ')"
fi
grep -q KFACR_ENCODER_MISMATCH $A/kfac.log && die "an attention tensor's RTN differs from the published bytes (see $A/kfac.log)"
[ "$(stat -c %s $A/kfac.gguf)" = "$(stat -c %s $P)" ] || die "output size != published size"
sha256sum $A/kfac.gguf > $A/kfac.gguf.sha256
EXPECT=$(cat $V/eval_expect_scored)
PYTHONPATH=$OMK taskset -c 0-15 $PY $SCORER --gguf $A/kfac.gguf --eval $CACHE/eval.pt --bin $TOPK --omk $OMK --topk 256 \
  --n-vocab $NVOCAB --expect-scored $EXPECT --device cuda:0 --out $A/kfac.eval.json.tmp > $A/kfac.eval.log 2>&1 < /dev/null \
  && grep -q "GGUF_STUDENT_EVAL OK" $A/kfac.eval.log && mv $A/kfac.eval.json.tmp $A/kfac.eval.json || die "score"
pred=$(grep -a "^KFACR_DONE" $A/kfac.log | grep -oE "\([0-9.]+x\)" | tail -1)
d=$(python3 -c "import json; a=json.load(open('$A/kfac.eval.json'))['klk']; p=json.load(open('$D/kfac.eval.json'))['klk']; print('%+.1f %%' % (100*(a/p-1)))")
st "AK_RESULT $T template (full) $(stat -c %s $P) B | published (MLP K-FAC, attention llama-quantize) $(klk_of $D/kfac.eval.json) | + attention K-FAC $(klk_of $A/kfac.eval.json) | $d | K-FAC predicted $pred"
