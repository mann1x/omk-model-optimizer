#!/bin/bash
# v6_attn_kfac.sh WAITPID TIER... -- owner 2026-11-29 17:15 CET: "When GPU0 is done with the rework we need to work on the attention
#   factors and comparing the results with the MLP only plus template."
#   0. waits for WAITPID (step 3's last batch); refuses if the rework's log ends in RP_FAIL.
#   1. attention K-FAC factors: omk_qad.kfac --groups attn on the SAME cache / 512 windows x 2048 / seed 1 / drop-grow cut as the MLP
#      set (--match-factors refuses otherwise) -> $V/factors_attn_w512_s2048 (resumable per layer; relaunched until 64 layers).
#   2. per TIER: the published file (MLP K-FAC + attention template, or the stock layout for a non-template tier; sha checked) is the
#      --ref; kfac_round --stems attn --qtype auto rounds every attention tensor with GPTQ at the SAME type it has there (MLP bytes and
#      everything else kept) -> $LAD/T/attnk/kfac.gguf, same bytes. Every attention tensor's RTN must equal the published bytes
#      (ENCODER_MATCH), then scored on the same eval as every ladder number. Nothing is published.
#   Lines AK_* in $LAD/attnk.log. Never overwrites: a finished stage is skipped on relaunch.
set -uo pipefail
H="$(dirname "$(readlink -f "$0")")"; . $H/v6_env.sh
WAITPID=${1:?waitpid}; shift
OMKA=/mnt/sdc/omk-model-optimizer/code/omk-v6attn   # omk_qad with --groups attn / attention stems (2026-11-29); $OMK scores
FA=$V/factors_attn_w512_s2048; LOG=$LAD/attnk.log; W=/srv/ml/tmp/v6_attnk; mkdir -p $W
CUT=$(python3 -c "import json; print(json.load(open('$FACT/meta.json'))['args']['drop_grow'])")
EXPECT=$(cat $V/eval_expect_scored)
say(){ echo "[ak $(date -u +%FT%TZ)] $*" | tee -a $LOG; }
die(){ say "AK_FAIL $*"; exit 1; }
klk_of(){ python3 -c "import json; r=json.load(open('$1')); print('%.5f/%.4f' % (r['klk'], r['top1']))"; }
while kill -0 $WAITPID 2>/dev/null; do sleep 60; done
tail -3 $LAD/twins.log | grep -q RP_FAIL && die "the attention rework ended in RP_FAIL: not starting"
say "AK_START GPU0 free (step 3 done); tiers $*"
# 1. factors
LPP=${LPP:-7}; tries=0
while [ $(ls $FA/layer_*.pt 2>/dev/null | wc -l) -lt 64 ]; do
  tries=$((tries + 1)); [ $tries -gt 4 ] && die "factors: 4 launches and still $(ls $FA/layer_*.pt 2>/dev/null | wc -l)/64 layers"
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$OMKA $TS $PY -m omk_qad.kfac --model $HF --cache $CACHE --out $FA --device cuda:0 --windows 512 \
    --seq 2048 --seed 1 --layers-per-pass $LPP --down-g diag --drop-grow $CUT --groups attn --match-factors $FACT \
    >> $V/factors_attn.log 2>&1 < /dev/null; rc=$?
  if [ $rc -ne 0 ]; then
    grep -aq "OutOfMemoryError" <(tail -40 $V/factors_attn.log) && [ $LPP -gt 2 ] && { LPP=$((LPP - 2)); say "AK_OOM factors: retry with $LPP layers per pass"; continue; }
    tail -5 $V/factors_attn.log | tee -a $LOG; die "factors rc=$rc"
  fi
done
grep -aq KFAC_MATCH $V/factors_attn.log || die "factors: no KFAC_MATCH line (positions not checked against the MLP set)"
say "AK_FACTORS 64 layers in $FA ($(du -sh $FA | cut -f1))"
# 2. per tier
NFAIL=0
for T in "$@"; do
  D=$LAD/$T; A=$D/attnk; mkdir -p $A
  st(){ echo "[ak $T $(date -u +%FT%TZ)] $*" | tee -a $LOG; }
  tf(){ st "AK_FAIL $*"; NFAIL=$((NFAIL + 1)); }  # one tier's failure is logged; the other tiers still run
  [ -s $A/kfac.eval.json ] && { st "AK_SKIP already scored"; continue; }
  if [ -e $D/attn/.published_hf ]; then SHAF=$D/attn/kfac.gguf.sha256; PUBEVAL=$D/attn/kfac.eval.json; KIND="template ($(cat $D/attn/mode))"
  else SHAF=$D/kfac.gguf.sha256; PUBEVAL=$D/kfac.eval.json; KIND="as published (step 2)"; fi
  P=$W/$T.pub.gguf; F=$STEM-$T.gguf
  [ -s $P ] || { $PYH -c "from huggingface_hub import hf_hub_download as d; d('$REPO','$F',local_dir='$W/dl')" > $W/dl_$T.log 2>&1 && mv $W/dl/$F $P || { tf "download $F"; continue; }; }
  [ "$(sha256sum $P | cut -c1-64)" = "$(cut -c1-64 $SHAF)" ] || { tf "downloaded file sha != $SHAF"; continue; }
  if [ ! -s $A/kfac.gguf ]; then
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$OMKA $TS $PY -m omk_qad.kfac_round --factors $FA --base $BASE --imatrix $IMAT --qtype auto \
      --stems attn --ref $P --out $A/kfac.gguf --device cuda:0 --llama-cpp $LC --report $A/kfac.json --control $A/kfac.control \
      >> $A/kfac.log 2>&1 < /dev/null; rc=$?
    [ $rc -eq 0 ] && [ -s $A/kfac.gguf ] || { tail -6 $A/kfac.log | tee -a $LOG; tf "kfac_round rc=$rc"; continue; }
  fi
  grep -q KFACR_ENCODER_MISMATCH $A/kfac.log && { tf "an attention tensor's RTN differs from the published bytes (see $A/kfac.log)"; continue; }
  [ "$(stat -c %s $A/kfac.gguf)" = "$(stat -c %s $P)" ] || { tf "output size != published size"; continue; }
  sha256sum $A/kfac.gguf > $A/kfac.gguf.sha256
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$OMK $TS $PY $SCORER --gguf $A/kfac.gguf --eval $CACHE/eval.pt --bin $TOPK --omk $OMK --topk 256 \
    --n-vocab $NVOCAB --expect-scored $EXPECT --device cuda:0 --out $A/kfac.eval.json.tmp > $A/kfac.eval.log 2>&1 < /dev/null \
    && grep -q "GGUF_STUDENT_EVAL OK" $A/kfac.eval.log && mv $A/kfac.eval.json.tmp $A/kfac.eval.json || { tf "score"; continue; }
  pred=$(grep -a "^KFACR_DONE" $A/kfac.log | grep -oE "\([0-9.]+x\)" | tail -1)
  d=$(python3 -c "import json; a=json.load(open('$A/kfac.eval.json'))['klk']; p=json.load(open('$PUBEVAL'))['klk']; print('%+.1f %%' % (100*(a/p-1)))")
  st "AK_RESULT $T $KIND $(stat -c %s $P) B | published (MLP K-FAC, attention llama-quantize) $(klk_of $PUBEVAL) | + attention K-FAC $(klk_of $A/kfac.eval.json) | $d | K-FAC predicted $pred"
  rm -f $P
done
say "AK_ALL_DONE $NFAIL tier failures"
