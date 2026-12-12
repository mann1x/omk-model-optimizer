#!/bin/bash
# bm-892/bm-896 seeded retrain, RESUMED on the CUDA IQ2 encoders (owner 2026-11-16 14:51 "switch the running qad now").
# The first segment (qad_seeded_E_chain.sh, code omk-wip-ggmlenc) encoded IQ2_XXS/IQ2_S through libggml on the CPU
# (~200 s per refresh). omk_qad.iq2 (bm-896) is byte-identical to libggml, so the resumed segment serves the SAME
# payloads from the same last.pt -- only faster: PYTHONPATH -> omk-wip-iq2cuda, --ggml-encode keeps only Q8_0
# (--allow-change ggml_encode: the one declared difference). Everything else is the original command, verbatim --
# including --init-latents, which identity.json checks (the seed itself is skipped when last.pt exists).
# Then the original plateau watcher, export + score. Sentinels QSR_START / QSR_TRAIN / QSE_PLATEAU / QSE_DONE / QSE_FAIL.
# Never overwrites a run or a GGUF. Usage: qad_seeded_E_chain_resume.sh <gpu>
set -uo pipefail
GPU=${1:?gpu index}
R=/mnt/sdc/omk-model-optimizer/runs/g4_agentic_iq2_r16k; K=/mnt/sdc/omk-model-optimizer/runs/g4_agentic_kfac
PY=/srv/ml/envs/envs/omk-modelopt/bin/python; OMK=/mnt/sdc/omk-model-optimizer/code/omk-wip-iq2cuda
LC=/mnt/sdc/ml/llama.cpp-b12386; MODEL=/mnt/sdc/bm889-exports/gemma-4-26B-A4B-agentic
REFJSON=$K/round/E_gptq.eval.json; SEED=$K/round/E_latents  # --init-latents is part of the run identity: repeated verbatim, skipped on resume
LAY_TRAIN=$R/layout_E_attn_Q6_K/layout.pt
OUT=$R/qadE6_kfacseed; W=$R/seedgate_E; STEPS=${STEPS:-600}; REFRESH=${REFRESH:-4}
export PYTHONPATH=$OMK CUDA_HOME=/usr/local/cuda-12.8 PATH=/usr/local/cuda-12.8/bin:$PATH CUDA_VISIBLE_DEVICES=$GPU
LOG=$W/chain.driver.log
say() { echo "[qse $(date -u +%FT%TZ)] $*" | tee -a $LOG; }
die() { say "QSE_FAIL $*"; exit 1; }
COMMON="--mode qad --model $MODEL --cache $R/cache --device cuda:0 --llama-cpp $LC
  --ggml-encode Q8_0 --imatrix $R/cache/imatrix.pt --imatrix-convention msq --train-scope gemma4
  --export-only embedding --latent-dtype fp16 --mtp train --topk 64"
score() {  # <gguf> <json> <log>
  $PY $R/step0_gguf_student_eval.py --gguf $1 --eval $R/cache/eval.pt --bin /mnt/sdc/omk-model-optimizer/llama_topk_b12386/llama_topk \
    --omk $OMK --topk 256 --device cuda:0 --out $2 > $3 2>&1 < /dev/null || { tail -15 $3 | tee -a $LOG; return 1; }
  grep -q "GGUF_STUDENT_EVAL OK" $3
}
klk_of() { python3 -c "import json; r=json.load(open('$1')); print('%.4f %.4f' % (r['klk'], r['top1']))"; }
# preconditions: the first segment is gone, its checkpoint is whole, nothing final exists yet
[ -s $OUT/stage1/last.pt ] && [ -s $OUT/stage1/last.json ] || die "no last.pt/last.json in $OUT/stage1"
[ -e $OUT/stage1/final.pt ] && die "final.pt exists: the run finished, nothing to resume"
[ -e $OUT/qadE6_kfacseed.gguf ] && die "$OUT/qadE6_kfacseed.gguf exists (never overwritten)"
[ -e $OUT/stage1/last.pt.*.tmp ] && die "a checkpoint write is still in flight: $(ls $OUT/stage1/last.pt.*.tmp)"
ps -eo pid,args | grep "[o]mk_qad.train --phase train" | grep -q "$OUT" && die "a trainer on $OUT is still running: $(ps -eo pid,args | grep "[o]mk_qad.train --phase train" | grep "$OUT" | cut -c1-40)"
[ -s $OMK/omk_qad/iq2.py ] && [ -s $OMK/omk_qad/kernels/iq2.cu ] || die "no omk_qad.iq2 in $OMK"
grep -q '"IQ2_XXS": "iq2"' $OMK/omk_qad/fakequant.py || die "$OMK fakequant does not route IQ2_XXS to the kernel"
used=$(nvidia-smi -i $GPU --query-gpu=memory.used --format=csv,noheader,nounits); [ "${used:-99999}" -lt 2000 ] || die "GPU$GPU busy ($used MiB)"
free=$(df --output=avail -BG /mnt/sdc | tail -1 | tr -dc 0-9); [ "${free:-0}" -ge 150 ] || die "only ${free}G free on /mnt/sdc (need 150: last.pt tmp + final)"
CKSTEP=$(python3 -c "import json; print(json.load(open('$OUT/stage1/last.json'))['step'])")
say "QSR_START gpu $GPU resume $OUT from last.pt step $CKSTEP ($(stat -c %s $OUT/stage1/last.pt | awk '{printf "%.1fGB", $1/1e9}')); code $OMK (CUDA IQ2 encoders, bm-896); --ggml-encode Q8_0 only"
echo "===== RESUMED $(date -u +%FT%TZ) from step $CKSTEP on $OMK (CUDA IQ2_XXS/IQ2_S encoders) =====" >> $OUT.train.log
say "QSR_TRAIN $OUT: $STEPS steps, refresh $REFRESH, eval/save every 100, snapshots off, layout E + Q6_K attention"
$PY -m omk_qad.train --phase train $COMMON --layout $LAY_TRAIN --out $OUT --init-latents $SEED \
  --seq 4096 --n-seq 16000 --bs 1 --accum 1 --steps $STEPS --lr 2e-6 --fp-lr 2e-6 --min-lr 1e-7 --warmup 50 \
  --beta1 0 --beta2 0.999 --clip 1.0 --loss kl --anchor-as-teacher --mtp-weight 0.3 \
  --refresh $REFRESH --ggml-refresh $REFRESH --eval-every 100 --save-every 100 --snapshot-every 0 --log-every 10 \
  --allow-change ggml_encode \
  --wandb-project omk-qad-26b-agentic-iq2-qad --wandb-name qadE6_kfacseed_r$REFRESH >> $OUT.train.log 2>&1 < /dev/null &
TP=$!
sleep 420
kill -0 $TP 2>/dev/null || { tail -30 $OUT.train.log | tee -a $LOG; die "trainer died in the first 7 min"; }
SEG=$(grep -n "===== RESUMED" $OUT.train.log | tail -1 | cut -d: -f1)
tail -n +$SEG $OUT.train.log > $OUT.train.resume_head.txt
grep -q "loaded .*last.pt (step $CKSTEP)" $OUT.train.resume_head.txt || { grep -i "RUN_REFUSED\|Traceback\|Error" $OUT.train.resume_head.txt | head -5 | tee -a $LOG; die "resume did not load step $CKSTEP"; }
grep -q "encoders: libggml.*\['Q8_0'\]" $OUT.train.resume_head.txt || die "libggml not restricted to Q8_0: $(grep encoders: $OUT.train.resume_head.txt | head -2)"
grep -q "ALLOWED CHANGE on resume ggml_encode" $OUT.train.resume_head.txt || die "no ALLOWED CHANGE ggml_encode line"
say "trainer pid $TP alive; $(grep -m1 'loaded .*last.pt' $OUT.train.resume_head.txt | cut -c1-120); $(grep -m1 'ALLOWED CHANGE' $OUT.train.resume_head.txt | cut -c1-160)"
# plateau watcher (as the first segment): EVAL lines are JSON with klk; init then step100, step200 ...
drained=0
while kill -0 $TP 2>/dev/null; do
  sleep 300
  n=$(grep -c "^EVAL " $OUT.train.log)
  if [ "$n" -ge 3 ] && [ $drained = 0 ]; then
    gain=$(grep "^EVAL " $OUT.train.log | tail -2 | python3 -c "
import sys, json
r = [json.loads(l.split(' ', 1)[1]) for l in sys.stdin]
print('%.5f' % (r[0]['klk'] - r[1]['klk']))")
    if python3 -c "import sys; sys.exit(0 if $gain < 0.001 else 1)"; then
      say "QSE_PLATEAU last hundred steps gained $gain klk (< 0.001): draining at the next boundary"
      echo drain > $OUT/stage1/control; drained=1
    fi
  fi
done
wait $TP; rc=$?
grep "^EVAL " $OUT.train.log | python3 -c "
import sys, json
for l in sys.stdin:
    r = json.loads(l.split(' ', 1)[1]); print('  eval', r.get('tag', '?'), 'klk %.4f top1 %.4f' % (r['klk'], r['top1']))" | tee -a $LOG
CK=$OUT/stage1/final.pt; [ -s $CK ] || CK=$OUT/stage1/last.pt
[ -s $CK ] || { tail -30 $OUT.train.log | tee -a $LOG; die "trainer exit $rc, no checkpoint"; }
say "trainer exit $rc (drained=$drained); exporting $CK"
# export + score (as the first segment)
$PY -m omk_qad.train --phase export $COMMON --layout $LAY_TRAIN --out $OUT/export_run --load $CK --gguf $OUT/qadE6_kfacseed.gguf \
  > $OUT/export.log 2>&1 < /dev/null || { tail -25 $OUT/export.log | tee -a $LOG; die "final export"; }
sha256sum $OUT/qadE6_kfacseed.gguf | tee $OUT/qadE6_kfacseed.gguf.sha256 | tee -a $LOG
score $OUT/qadE6_kfacseed.gguf $OUT/qadE6_kfacseed.eval.json $OUT/eval.log || die "final score"
read -r bk bt <<< "$(klk_of $W/seed_export_attnQ6K.json)"; read -r rk rt <<< "$(klk_of $REFJSON)"
say "QSE_DONE seeded QAD (Q6_K attn) $(klk_of $OUT/qadE6_kfacseed.eval.json) | K-FAC seed at Q6_K attn $bk/$bt | K-FAC at Q8_0 $rk/$rt | PTQ P6 0.0691 E 0.0675 | kl7 (correct encoders) 0.0731 | $(stat -c %s $OUT/qadE6_kfacseed.gguf | awk '{printf "%.2fGB", $1/1e9}') | checkpoint $CK"
