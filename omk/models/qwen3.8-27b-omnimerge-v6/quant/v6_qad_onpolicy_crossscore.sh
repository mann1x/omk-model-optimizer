#!/bin/bash
# v6_qad_onpolicy_crossscore.sh -- bm-903 (owner 2026-12-06 06:22 CET: "the old K-FAC with wrong recipe was 0.06870 KL, iq2_xs is
#   at 0.05049, didn't improve much"): those two numbers are on the OLD eval set (Gemma-trace corpus, 252,634 scored), the QAD
#   number on the NEW on-policy eval (211,855) -- the same published IQ2_XXS file scores 0.06870 old / 0.11779 new. This fills the
#   two missing cells so the cards compare like with like:
#     1. the QAD IQ2_XXS export on the OLD eval     -> export_final/qad.oldeval.json
#     2. the published IQ2_XS on the on-policy eval -> export_final/pub_iq2xs.eval.json (file sha256 checked = HF 0583e9a3...)
#   GPU0 after the final export (v6_qad_onpolicy_final_export.sh). Never overwrites. Sentinels V6XS_*.
set -uo pipefail
H=/mnt/sdc/omk-model-optimizer/runs/v6_kfac/scripts; CPUS=0-15; . $H/v6_env.sh
Q=/mnt/sdc/omk-model-optimizer/runs/v6_qad_onpolicy; X=$Q/export_final; OMKA=/mnt/sdc/omk-model-optimizer/code/omk-v6attn
G=$X/$STEM-IQ2_XXS-qad.gguf; XS=/srv/ml/tmp/v6_qad/dl/iq2xs/$STEM-IQ2_XS.gguf
XS_SHA=0583e9a3f79209a1; LOG=$X/crossscore.log
export CUDA_VISIBLE_DEVICES=0 PYTORCH_ALLOC_CONF=expandable_segments:True
say(){ echo "[v6xs $(date -u +%FT%TZ)] $*" | tee -a $LOG; }
die(){ say "V6XS_FAIL $*"; exit 1; }
grep -q V6FX_DONE $X/export.driver.log || die "export not done"
score(){  # <gguf> <eval.pt> <expect> <out json>
  [ -s $4 ] && { say "have $4"; return 0; }
  PYTHONPATH=$OMKA taskset -c $CPUS $PY $SCORER --gguf $1 --eval $2 --bin $TOPK --omk $OMKA --topk 256 --n-vocab $NVOCAB \
    --expect-scored $3 --device cuda:0 --out $4.tmp > ${4%.json}.log 2>&1 < /dev/null \
    && grep -q "GGUF_STUDENT_EVAL OK" ${4%.json}.log && mv $4.tmp $4 || { tail -5 ${4%.json}.log | tee -a $LOG; return 1; }; }
kl(){ python3 -c "import json; d=json.load(open('$1')); print('%.5f / %.4f' % (d['klk'], d['top1']))"; }
say "V6XS_START"
score $G $V/cache/eval.pt 252634 $X/qad.oldeval.json || die "QAD on old eval"
say "QAD IQ2_XXS on the OLD eval: $(kl $X/qad.oldeval.json) (published IQ2_XXS 0.06870, IQ2_XS 0.05049 on this eval)"
[ "$(sha256sum $XS | cut -c1-16)" = "$XS_SHA" ] || die "$XS sha != published IQ2_XS $XS_SHA"
score $XS $Q/cache/eval.pt 211855 $X/pub_iq2xs.eval.json || die "IQ2_XS on on-policy eval"
say "V6XS_DONE published IQ2_XS on the ON-POLICY eval: $(kl $X/pub_iq2xs.eval.json); QAD IQ2_XXS $(kl $X/qad.eval.json); published IQ2_XXS 0.11779"
