#!/bin/bash
# v6_qad_seed.sh -- bm-903 seed for the v6 IQ2_XXS QAD (owner 2026-11-30 07:3x: start from the K-FAC quant; "we build KFAC quants
#   with attention and mlp"). GPU1. Never overwrites. Lines SEED_* in /srv/ml/tmp/v6_qad/seed/seed.log.
#  1. MLP: kfac_round --stems dense, the ladder's exact args (factors_w512_s2048, BF16 base, combined imatrix, --qtype auto) with the
#     PUBLISHED IQ2_XXS as --ref (its types); --save-latents. Gate: every MLP payload of the output == the published file's bytes
#     (deterministic GPTQ -> the saved W_adj are the shipped rounding). The RTN check vs --ref is EXPECTED to differ on the MLP (the
#     published MLP is K-FAC), so KFACR_ENCODER_MISMATCH lines are not a failure here; the byte gate is.
#  2. attention: kfac_round --stems attn on top of (1), factors_attn_w512_s2048, --save-latents (same dir). Gate: every attention
#     tensor's RTN == the published bytes (no ENCODER_MISMATCH), same size.
#  3. score (2) on the ladder eval -> the seed's KL (the seeded student's step 0 must reproduce it).
set -uo pipefail
H=/mnt/sdc/omk-model-optimizer/runs/v6_kfac/scripts; . $H/v6_env.sh
OMKA=/mnt/sdc/omk-model-optimizer/code/omk-v6attn; W=/srv/ml/tmp/v6_qad/seed; mkdir -p $W; LOG=$W/seed.log
PUB=/srv/ml/tmp/v6_qad/dl/Qwen3.8-27B-Omnimerge-v6-IQ2_XXS.gguf; FA=$V/factors_attn_w512_s2048; SEED=$W/latents
export CUDA_VISIBLE_DEVICES=1
say(){ echo "[seed $(date -u +%FT%TZ)] $*" | tee -a $LOG; }
die(){ say "SEED_FAIL $*"; exit 1; }
[ "$(sha256sum $PUB | cut -c1-64)" = "$(cut -c1-64 $LAD/IQ2_XXS/Qwen3.8-27B-Omnimerge-v6-IQ2_XXS.gguf.sha256)" ] || die "published file sha != ladder record"
if [ ! -s $W/mlp.gguf ]; then
  PYTHONPATH=$OMKA taskset -c 0-15 $PY -m omk_qad.kfac_round --factors $FACT --base $BASE --imatrix $IMAT --qtype auto --stems dense \
    --ref $PUB --out $W/mlp.gguf --device cuda:0 --llama-cpp $LC --report $W/mlp.json --save-latents $SEED > $W/mlp.log 2>&1 < /dev/null \
    || die "kfac_round mlp: $(tail -3 $W/mlp.log | tr '\n' ' ')"
fi
# 2026-11-30 08:40: byte identity is NOT the gate. --save-latents runs GPTQ with fp16 latents (the seed must re-encode to the payload
# the fp16 QAD student holds), which flips 10-18 % of IQ2 codebook bytes at identical predicted K-FAC loss. Gates instead:
#  (a) predicted loss (KFACR_DONE rtn/final) == the ladder's, (b) the MLP-only seed scores within 1 % of the shipped K-FAC KL.
pl(){ grep -a "^KFACR_DONE" $1 | grep -oE "kfac rtn [0-9.]+ final [0-9.]+"; }
[ -n "$(pl $W/mlp.log)" ] && [ "$(pl $W/mlp.log)" = "$(pl $LAD/IQ2_XXS/kfac.log)" ] || die "predicted loss $(pl $W/mlp.log) != ladder $(pl $LAD/IQ2_XXS/kfac.log)"
say "SEED_MLP_PRED == ladder ($(pl $W/mlp.log))"
EXPECT=$(cat $V/eval_expect_scored)
sc(){ [ -s $2 ] && return 0; PYTHONPATH=$OMK taskset -c 0-15 $PY $SCORER --gguf $1 --eval $CACHE/eval.pt --bin $TOPK --omk $OMK --topk 256 \
  --n-vocab $NVOCAB --expect-scored $EXPECT --device cuda:0 --out $2.tmp > ${2%.json}.log 2>&1 < /dev/null && grep -q "GGUF_STUDENT_EVAL OK" ${2%.json}.log && mv $2.tmp $2; }
kl(){ python3 -c "import json; print('%.5f' % json.load(open('$1'))['klk'])"; }
sc $W/mlp.gguf $W/mlp.eval.json || die "score mlp"
python3 -c "import sys; a=$(kl $W/mlp.eval.json); b=$(kl $LAD/IQ2_XXS/kfac.eval.json); sys.exit(0 if abs(a/b-1) <= 0.01 else 1)" \
  || die "MLP seed KL $(kl $W/mlp.eval.json) not within 1 % of shipped $(kl $LAD/IQ2_XXS/kfac.eval.json)"
say "SEED_MLP_KL $(kl $W/mlp.eval.json) (shipped K-FAC $(kl $LAD/IQ2_XXS/kfac.eval.json))"
n=$(ls $SEED/layer_*.ffn_*.pt | wc -l); say "SEED_MLP_OK latents $n files"
if [ ! -s $W/attnk.gguf ]; then
  PYTHONPATH=$OMKA taskset -c 0-15 $PY -m omk_qad.kfac_round --factors $FA --base $BASE --imatrix $IMAT --qtype auto --stems attn \
    --ref $W/mlp.gguf --out $W/attnk.gguf --device cuda:0 --llama-cpp $LC --report $W/attnk.json --save-latents $SEED > $W/attnk.log 2>&1 < /dev/null \
    || die "kfac_round attn: $(tail -3 $W/attnk.log | tr '\n' ' ')"
fi
grep -q KFACR_ENCODER_MISMATCH $W/attnk.log && die "an attention tensor's RTN differs from the published bytes"
[ "$(stat -c %s $W/attnk.gguf)" = "$(stat -c %s $PUB)" ] || die "attnk size != published"
say "SEED_ATTN_OK latents $(ls $SEED | wc -l) files total; $(grep -a KFACR_DONE $W/attnk.log | cut -c1-200)"
sc $W/attnk.gguf $W/attnk.eval.json || die "score attnk"
python3 -c "import sys; sys.exit(0 if $(kl $W/attnk.eval.json) <= $(kl $W/mlp.eval.json) else 1)" || die "attention K-FAC made it worse: $(kl $W/attnk.eval.json) > $(kl $W/mlp.eval.json)"
say "SEED_DONE attention+MLP K-FAC IQ2_XXS $(python3 -c "import json; r=json.load(open('$W/attnk.eval.json')); print('klk %.5f top1 %.4f' % (r['klk'], r['top1']))") (shipped MLP-only K-FAC 0.07673/0.9186)"
