#!/bin/bash
# v6_qad_onpolicy_snapshot_export.sh -- bm-903 (QADNAME=qad3: owner 2026-12-05 12:45 "ok go with the qad3 export") (owner 2026-12-04 19:44 CET "take a snapshot, put it on pandorum as iq2xxs-qad2"):
#   mid-run snapshot of the on-policy QAD (qad_v6_onpolicy_e1, numbered ckpt hardlinked to snapshots/) -> GGUF with the run's own
#   code (omk-v6attn), layout, on-policy cache, combined imatrix, MTP head, fp16 latents; scored GGUF-side on the on-policy eval.pt
#   (expect 211,855 scored; trainer eval at that step is the reference). GPU1 (bs2 GPU0 = the running QAD). Never overwrites.
#   Usage: v6_qad_onpolicy_snapshot_export.sh <step> [run-suffix]   (r1 export OOMed at a 9.47 GiB Q2_K decode with 10.4 GiB
#   reserved-unallocated -> fragmentation; expandable_segments set since r2)   Sentinels V6SX_START / V6SX_DONE / V6SX_FAIL.
set -uo pipefail
STEP=${1:?step}; H=/mnt/sdc/omk-model-optimizer/runs/v6_kfac/scripts; CPUS=0-15; . $H/v6_env.sh
Q=/mnt/sdc/omk-model-optimizer/runs/v6_qad_onpolicy; CACHE=$Q/cache; IMAT=$Q/kfac/imatrix_combined.gguf
OMKA=/mnt/sdc/omk-model-optimizer/code/omk-v6attn; LAYOUT=/srv/ml/tmp/v6_qad/layout_split/layout_iq2xxs_split.pt
CK=/srv/ml/runs/v6_qad_onpolicy/snapshots/qad_v6_onpolicy_e1_step$STEP.pt; W=$Q/export_step$STEP${2:+_$2}; mkdir -p $W; LOG=$W/export.driver.log
NAME=${QADNAME:-qad2}; OUT=$W/$STEM-IQ2_XXS-$NAME.gguf; EXPECT=211855
export CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True
say(){ echo "[v6sx $(date -u +%FT%TZ)] $*" | tee -a $LOG; }
die(){ say "V6SX_FAIL $*"; exit 1; }
[ -s $CK ] || die "no $CK"
[ -e $OUT ] && die "$OUT exists (never overwritten)"
used=$(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits); [ "${used:-99999}" -lt 2000 ] || die "GPU1 not free ($used MiB)"
free=$(df --output=avail -BG /mnt/sdc | tail -1 | tr -dc 0-9); [ "${free:-0}" -ge 40 ] || die "only ${free}G free"
say "V6SX_START $CK -> $OUT"
PYTHONPATH=$OMKA taskset -c $CPUS $PY -m omk_qad.train --phase export --mode qad --model $HF --layout $LAYOUT --cache $CACHE \
  --out $W/run --load $CK --gguf $OUT --device cuda:0 --llama-cpp $LC --imatrix $IMAT --imatrix-convention msq \
  --latent-dtype fp16 --mtp train --topk 64 --export-only embedding > $W/export.log 2>&1 < /dev/null \
  || { tail -20 $W/export.log | tee -a $LOG; die "export rc"; }
grep -q '"verify_failures": \[\]' $W/export.log || say "note: verify_failures: $(grep -o '"verify_failures": \[[^]]*' $W/export.log | head -c 300)"
sha256sum $OUT > $OUT.sha256
say "export done $(stat -c %s $OUT | awk '{printf "%.2f GB", $1/1e9}')"
PYTHONPATH=$OMKA taskset -c $CPUS $PY $SCORER --gguf $OUT --eval $CACHE/eval.pt --bin $TOPK --omk $OMKA --topk 256 \
  --n-vocab $NVOCAB --expect-scored $EXPECT --device cuda:0 --out $W/$NAME.eval.json.tmp > $W/eval.log 2>&1 < /dev/null \
  && grep -q "GGUF_STUDENT_EVAL OK" $W/eval.log && mv $W/$NAME.eval.json.tmp $W/$NAME.eval.json || { tail -10 $W/eval.log | tee -a $LOG; die "score"; }
say "V6SX_DONE $(python3 -c "
import json; q=json.load(open('$W/$NAME.eval.json'))
print('GGUF klk %.5f top1 %.4f (trainer eval at step $STEP is the reference)' % (q['klk'], q['top1']))")"
