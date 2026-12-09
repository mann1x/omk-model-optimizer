#!/bin/bash
# ct_coder_cache_smoke.sh -- bm-909 Coder quantization, measurement smoke 1 (owner 2026-12-04 17:47 "short measurement smokes first so the
#   end-to-end ETA is measured"; 20:15 "start the coder quantization smokes"): Cyber-Tiel-Coder-27B-A3B (qwen3_5_moe, 184e top-8, 40 L,
#   MTP 1) -> (1) omk_qad.layout probe on CPU (default layout; the layout is NOT part of the cache identity, it only names the imatrix
#   tensors) -> (2) bf16 teacher cache of 64 corpus_v1 windows (one shard) + 16 eval + a 32-seq imatrix on GPU1: s/window, peak memory,
#   omk-ctcoder = omk-v6attn + mtp.py per-expert MTP fusion (smoke 1 failed: the Coder MTP layer is stored per expert).
#   imatrix.gguf written. Scales to the full 6446-window cache. Smoke dir only, never the real cache. Sentinels CTS_OK / CTS_FAIL.
set -uo pipefail
R=/mnt/sdc/omk-model-optimizer/runs/ct_coder_qad; W=$R/smoke_cache; C=/mnt/sdc/ml/cybertiel/onpolicy_corpus/corpus_v1
M=/mnt/sdc/ml/models/Cyber-Tiel-Coder-27B-A3B; LC=/mnt/sdc/ml/llama.cpp-b12386; PY=/srv/ml/envs/envs/omk-modelopt/bin/python
OMK=/mnt/sdc/omk-model-optimizer/code/omk-ctcoder; LAY=$R/layout_default.pt; LOG=$W/smoke.log
export PYTHONPATH=$OMK CUDA_HOME=/usr/local/cuda-12.8 PATH=/usr/local/cuda-12.8/bin:$PATH OMP_NUM_THREADS=16 PYTORCH_ALLOC_CONF=expandable_segments:True
fail(){ echo "CTS_FAIL $(date -u +%FT%TZ) $*" | tee -a $LOG; exit 1; }
[ -e $W ] && { echo "CTS_FAIL $W exists"; exit 1; }; mkdir -p $W
( cd $OMK && $PY -m omk_qad.corpus_card check $C/corpus_card.json ) >> $LOG 2>&1 || fail "corpus card not approved"
[ -s $C/train.roles.jsonl ] || fail "no $C/train.roles.jsonl"
used=$(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits); [ "${used:-99999}" -lt 2000 ] || fail "GPU1 not free ($used MiB)"
echo "CTS_START $(date -u +%FT%TZ)" | tee -a $LOG
if [ ! -s $LAY ]; then
  t0=$(date +%s); CUDA_VISIBLE_DEVICES="" taskset -c 0-15 $PY -m omk_qad.layout --model $M --out $LAY --llama-cpp $LC > $R/layout_default.log 2>&1 < /dev/null \
    || fail "layout: $(tail -4 $R/layout_default.log | tr '\n' ' ' | cut -c1-400)"
  echo "layout ok $(( $(date +%s) - t0 )) s: $(tail -2 $R/layout_default.log | tr '\n' ' ' | cut -c1-300)" | tee -a $LOG
fi
export CUDA_VISIBLE_DEVICES=1
nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits -lms 5000 > $W/gpu_mem.trace 2>/dev/null & MP=$!
t0=$(date +%s)
taskset -c 0-15 $PY -m omk_qad.train --phase cache --mode qad --model $M --cache $W/cache --layout $LAY --data $C/train.roles.jsonl \
  --eval-data $C/eval_part1.roles.jsonl,$C/eval_part2.roles.jsonl,$C/eval_part3.roles.jsonl --eval-roles --n-eval 16 \
  --seq 16384 --n-seq 64 --topk 64 --shard 64 --imatrix-seqs 32 --mtp train --device cuda:0 --llama-cpp $LC > $W/cache.log 2>&1 < /dev/null
rc=$?; kill $MP 2>/dev/null; dt=$(( $(date +%s) - t0 ))
[ $rc -eq 0 ] || fail "cache rc $rc: $(grep -v -E "Warn|^args"  $W/cache.log | tail -4 | tr '\n' ' ' | cut -c1-500)"
[ -s $W/cache/imatrix.gguf ] && [ -s $W/cache/eval.pt ] || fail "cache outputs missing"
peak=$(sort -n $W/gpu_mem.trace | tail -1)
echo "CTS_OK $(date -u +%FT%TZ) 64 train + 16 eval windows in ${dt}s (incl. load), peak GPU ${peak} MiB, cache $(du -sh $W/cache | cut -f1)" | tee -a $LOG
