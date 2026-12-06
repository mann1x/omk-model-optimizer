#!/bin/bash
# v6_qad_onpolicy.sh NAME STEPS STOPAT [SEQ] -- bm-903 step 8: v6 IQ2_XXS QAD on the ON-POLICY corpus v1 cache
#   (runs/v6_qad_onpolicy/cache, 6537 windows, one epoch, --data-order cache = the planned stratified order). Derived from
#   v6_kfac/scripts/v6_qad_iq2xxs.sh (same recipe, layout, seed, imatrix) -- original header follows.
# v6_qad_iq2xxs.sh NAME STEPS STOPAT [SEQ] -- bm-903 v6 IQ2_XXS QAD (owner 2026-11-29 18:02 "IQ2_XXS ... will go QAD"; 2026-11-30 05:35 "run
#   the smoke on GPU0 when free"). Student = the SHIPPED IQ2_XXS layout tensor for tensor (v6_layout_match.py LAYOUT_MATCH: attention template,
#   attn_output IQ2_XXS, dense MLP IQ2_XXS, MTP Q4_K), every quantized tensor trained (attention included, owner 05:51), native GPU encoders
#   byte-identical to llama-quantize, imatrix = the shipped combined one (cache imatrix + AtomicChat, --imatrix-combine).
#   Recipe = bm-892 qad_C (lr 2e-6 cosine -> 1e-7, warmup 50, KL top-64+rest, beta1 0, clip 1, anchor-as-teacher, MTP train 0.3, fp16
#   latents, embedding export-only, refresh 4) on the v6 QAD cache (768 x 16k, teacher top-64, eval.pt = the ladder eval rows).
#   2026-11-30 (owner 07:3x): SPLIT layout (qwen35 merges kept split -> every linear-attention tensor trained; QAD_REFUSED otherwise),
#   seeded from the attention+MLP K-FAC rounding (v6_qad_seed.sh latents), imatrix = the ladder's imatrix_combined.gguf (same file as PTQ,
#   K-FAC and seed; split targets read its fused entries).
#   2026-11-30 14:5x (owner: 2 epochs = 1536 steps, 2 snapshots): EPOCHS=N -> --cache-epochs N (the trainer refused 1536 > 768 rows).
#   GPU0. Sentinels V6QADOP_START / V6QADOP_OK / V6QADOP_FAIL in $LOG.
set -uo pipefail
NAME=${1:?name}; STEPS=${2:?steps}; STOPAT=${3:-0}; SEQ=${4:-16384}
V=/mnt/sdc/omk-model-optimizer/runs/v6_kfac; Q=/mnt/sdc/omk-model-optimizer/runs/v6_qad_onpolicy; mkdir -p $Q
CACHE=$Q/cache; CARD=/mnt/sdc/omk-model-optimizer/runs/v6_onpolicy/corpus_v1/corpus_card.json; SNAP_KEEP=${SNAP_KEEP:-2}
OUT=$Q/$NAME; LOG=$Q/$NAME.train.log; LAYOUT=/srv/ml/tmp/v6_qad/layout_split/layout_iq2xxs_split.pt
SEED=${SEED_DIR:-/srv/ml/tmp/v6_qad/seed/latents}; IMAT=${IMAT:-$V/imatrix_combined.gguf}   # v6_kfac_onpolicy.sh passes the NEW seed + imatrix
PY=/srv/ml/envs/envs/omk-modelopt/bin/python; OMK=/mnt/sdc/omk-model-optimizer/code/omk-v6attn
export PYTHONPATH=$OMK CUDA_HOME=/usr/local/cuda-12.8 PATH=/usr/local/cuda-12.8/bin:$PATH CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=16 PYTORCH_ALLOC_CONF=expandable_segments:True
fail(){ echo "V6QADOP_FAIL $(date -u +%FT%TZ) $*" | tee -a $LOG; exit 1; }
[ -e $OUT/stage1/final.pt ] && fail "$OUT already complete"
[ -s $LAYOUT ] || fail "no layout $LAYOUT"
( cd $OMK && $PY -m omk_qad.corpus_card check $CARD ) || fail "corpus card not approved"
grep -q V6CACHE_OK $Q/cache.log 2>/dev/null || fail "cache not done (V6CACHE_OK)"
NSEQ=$(python3 -c "import json;print(json.load(open('$CACHE/cache.json'))['n_seq'])")
grep -q SEED_DONE ${SEED_LOG:-/srv/ml/tmp/v6_qad/seed/seed.log} 2>/dev/null || [ -n "${NO_SEED_OK:-}" ] || fail "seed not done (v6_qad_seed.sh SEED_DONE)"
[ -n "${WANDB_API_KEY:-}" ] || export WANDB_API_KEY="$(grep -oE 'WANDB_API_KEY=[^ ;]+' /root/.bashrc | tail -1 | cut -d= -f2- | tr -d "\"'")"
used=$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits); [ "$used" -lt 2000 ] || fail "GPU0 not free ($used MiB)"
free=$(df --output=avail -BG /mnt/sdc | tail -1 | tr -dc 0-9); [ "$free" -ge "${MIN_FREE:-$(( (SNAP_KEEP + 1) * 62 ))}" ] || fail "only ${free}G free"
echo "V6QADOP_START $(date -u +%FT%TZ) $NAME steps $STEPS stop-at $STOPAT seq $SEQ" | tee -a $LOG
taskset -c 16-31 $PY -m omk_qad.train --phase train --mode qad --model /mnt/sdc/ml/models/Qwen3.8-27B-Omnimerge-v6 \
  --layout $LAYOUT --cache $CACHE --out $OUT --data-order cache --device cuda:0 --llama-cpp /mnt/sdc/ml/llama.cpp-b12386 \
  --imatrix $IMAT --imatrix-convention msq --init-latents $SEED \
  --seq $SEQ --n-seq $NSEQ --topk 64 --bs 1 --accum 1 --cache-epochs ${EPOCHS:-1} --steps $STEPS --stop-at $STOPAT --lr ${LR:-2e-6} --fp-lr ${LR:-2e-6} --min-lr 1e-7 --warmup 50 \
  --beta1 0 --beta2 0.999 --clip 1.0 --loss kl --anchor-as-teacher --mtp train --mtp-weight 0.3 --latent-dtype fp16 \
  --export-only embedding --refresh 4 --ggml-refresh 4 \
  --eval-every ${EVAL_EVERY:-200} --save-every ${SAVE_EVERY:-100} --snapshot-every 100 --snapshot-keep $SNAP_KEEP --log-every 1 \
  --wandb-project omk-qad-v6-iq2xxs-onpolicy --wandb-name $NAME >> $LOG 2>&1 < /dev/null || fail "train rc $?: $(tail -4 $LOG | tr '\n' ' ' | cut -c1-400)"
echo "V6QADOP_OK $(date -u +%FT%TZ) $NAME" | tee -a $LOG
