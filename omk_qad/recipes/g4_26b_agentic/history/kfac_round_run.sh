#!/bin/bash
# bm-895 step 3 production run (owner 2026-11-16 05:32 "ok 1, go to step 3 with g10"): H-aware (GPTQ-by-256-block on
# the g10 K-FAC A, real IQ3/IQ4 encoders) rounding of the routed gate_up for ALL 30 layers, written into a copy of the
# llama-quantize PTQ arm of the same layout (step5_hround_ptq.sh), then scored GGUF-side on the QAD's cached eval set.
# Waits for the PTQ arm's eval (<arm>.json) so the --ref exists. Never overwrites.
# Usage: kfac_round_run.sh <round gpu> <eval gpu> <qtype IQ4_XS|IQ3_XXS> <arm J|K> [extra omk_qad.kfac_round args]
# Sentinels KFACRD_WAIT / KFACRD_START / KFACRD_ROUND_OK / KFACRD_DONE <klk ptq> <klk hround> / KFACRD_FAIL.
set -uo pipefail
GPU=${1:?round gpu}; EGPU=${2:?eval gpu}; QT=${3:?qtype}; ARM=${4:?arm}; shift 4
R=/mnt/sdc/omk-model-optimizer/runs/g4_agentic_iq2_r16k; K=/mnt/sdc/omk-model-optimizer/runs/g4_agentic_kfac
PY=/srv/ml/envs/envs/omk-modelopt/bin/python; OMK=/mnt/sdc/omk-model-optimizer/code/omk-wip-iq2w
EPY=/mnt/sdc/omk-model-optimizer/venv/bin/python; EOMK=/mnt/sdc/omk-model-optimizer/code/omk-qad-g4r16k
BIN=/mnt/sdc/omk-model-optimizer/llama_topk_b12386/llama_topk
TAG=${ARM}_gptq; OUT=$K/round/$TAG.gguf; LOG=$K/round/$TAG.log; mkdir -p $K/round
REFDIR=${REFDIR:-$R/step5}   # the PTQ arm's dir: step5 for J/K; REFDIR=$R/step1 for the 2-bit arm E (bm-892 step 1)
export PYTHONPATH=$OMK CUDA_HOME=/usr/local/cuda-12.8 PATH=/usr/local/cuda-12.8/bin:$PATH
say() { echo "[kfacrd $(date -u +%FT%TZ)] $*" | tee -a $LOG; }
die() { say "KFACRD_FAIL $*"; exit 1; }
[ -e $OUT ] && die "$OUT exists (never overwritten)"
say "KFACRD_WAIT for $REFDIR/$ARM.json (the PTQ arm's eval)"
t0=$(date +%s)
while [ ! -s $REFDIR/$ARM.json ]; do
  [ $(( $(date +%s) - t0 )) -gt 10800 ] && die "no $ARM.json after 3h"
  grep -q "STEP5_FAIL" $R/step5_${ARM}.launcher.out 2>/dev/null && die "PTQ arm $ARM failed: $(grep STEP5_FAIL $R/step5_${ARM}.launcher.out)"
  sleep 30
done
free=$(df --output=avail -BG /mnt/sdc | tail -1 | tr -dc 0-9)
[ "$free" -ge 20 ] || die "only ${free}G free on /mnt/sdc (the output GGUF is a 13 GB copy of $ARM.gguf)"
used=$(nvidia-smi -i $GPU --query-gpu=memory.used --format=csv,noheader,nounits)
[ "$used" -lt 2000 ] || die "GPU$GPU not free ($used MiB)"
say "KFACRD_START $QT arm $ARM gpu $GPU -> $OUT extra [$*]"
CUDA_VISIBLE_DEVICES=$GPU $PY -m omk_qad.kfac_round --factors $K/factors_w512_s2048_g10 \
  --base /mnt/sdc/bm889-exports/gemma-4-26B-A4B-it-bm889-sft11-sfinal-BF16-eos106.gguf \
  --imatrix $R/cache/imatrix.gguf --qtype $QT --ref $REFDIR/$ARM.gguf --out $OUT --report $K/round/$TAG.json \
  --method gptq --device cuda:0 "$@" >> $LOG 2>&1 < /dev/null || die "kfac_round: $(tail -5 $LOG | tr '\n' ' ' | cut -c1-400)"
grep -q "KFACR_DONE" $LOG || die "no KFACR_DONE"
grep -q "KFACR_ENCODER_MISMATCH" $LOG && die "rtn payload != llama-quantize bytes: $(grep -c KFACR_ENCODER_MISMATCH $LOG) layers"
say "KFACRD_ROUND_OK $(grep KFACR_DONE $LOG | tail -1 | cut -c1-200)"
for i in $(seq 1 240); do
  used=$(nvidia-smi -i $EGPU --query-gpu=memory.used --format=csv,noheader,nounits)
  [ "${used:-99999}" -lt 2000 ] && break
  sleep 30
done
[ "${used:-99999}" -lt 2000 ] || die "GPU$EGPU not free for the eval ($used MiB)"
CUDA_VISIBLE_DEVICES=$EGPU $EPY $R/step0_gguf_student_eval.py --gguf $OUT --eval $R/cache/eval.pt --bin $BIN --omk $EOMK \
  --topk 256 --out $K/round/$TAG.eval.json > $K/round/$TAG.eval.log 2>&1 < /dev/null || die "eval: $(tail -5 $K/round/$TAG.eval.log | tr '\n' ' ' | cut -c1-300)"
grep -q "GGUF_STUDENT_EVAL OK" $K/round/$TAG.eval.log || die "eval scored mismatch"
say "KFACRD_DONE $(python3 -c "
import json
p=json.load(open('$REFDIR/$ARM.json')); h=json.load(open('$K/round/$TAG.eval.json'))
fam=lambda r,k: r['families'][k+'.eval.roles']['klk']
print('ptq %s klk %.4f top1 %.4f | hround klk %.4f top1 %.4f (%.1f%%) | agentic %.4f->%.4f opencode %.4f->%.4f hermes %.4f->%.4f kimi31b %.4f->%.4f' % (
  '$ARM', p['klk'], p['top1'], h['klk'], h['top1'], 100*(h['klk']/p['klk']-1), fam(p,'agentic'), fam(h,'agentic'), fam(p,'opencode'), fam(h,'opencode'), fam(p,'hermes'), fam(h,'hermes'), fam(p,'kimi31b'), fam(h,'kimi31b')))")"
