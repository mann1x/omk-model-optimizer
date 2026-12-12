#!/bin/bash
# ct_coder_cache.sh -- bm-909 Coder quantization stage 1 (owner 2026-12-04 17:47 order: cache -> combined AC+cache imatrix -> K-FAC
#   factors attn+MLP -> ladder): Cyber-Tiel-Coder-27B-A3B bf16 teacher cache (top-64) on the approved on-policy corpus_v1
#   (train.roles.jsonl, n-seq = its 6446 windows = one epoch, no repeat), eval = 16 windows per part, cache imatrix 256 seqs.
#   Smoke (ct_coder_cache_smoke.sh, 2026-12-04 19:30Z): 2.75 s/window, peak 67 GB, 6.4 MB/window -> ~4.9 h, ~41 GB.
#   Code omk-ctcoder (= omk-v6attn + per-expert MTP fusion). GPU1 (claim 576d6021732f). Refuses without the corpus approval.
#   drain: echo drain > $CACHE/control (exits at the next 64-window shard); relaunch = resume from the cached shards.
#   Sentinels CTCACHE_START / CTCACHE_OK / CTCACHE_DRAINED / CTCACHE_FAIL.
set -uo pipefail
R=/mnt/sdc/omk-model-optimizer/runs/ct_coder_qad; C=/mnt/sdc/ml/cybertiel/onpolicy_corpus/corpus_v1; CACHE=$R/cache
M=/mnt/sdc/ml/models/Cyber-Tiel-Coder-27B-A3B; LC=/mnt/sdc/ml/llama.cpp-b12386; PY=/srv/ml/envs/envs/omk-modelopt/bin/python
OMK=/mnt/sdc/omk-model-optimizer/code/omk-ctcoder; LAY=$R/layout_default.pt; LOG=$R/cache.log
export PYTHONPATH=$OMK CUDA_HOME=/usr/local/cuda-12.8 PATH=/usr/local/cuda-12.8/bin:$PATH CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=16 PYTORCH_ALLOC_CONF=expandable_segments:True
fail(){ echo "CTCACHE_FAIL $(date -u +%FT%TZ) $*" | tee -a $LOG; exit 1; }
( cd $OMK && $PY -m omk_qad.corpus_card check $C/corpus_card.json ) >> $LOG 2>&1 || fail "corpus card not approved"
n=$(python3 -c "import json;print(json.load(open('$C/train.roles.stats.json'))['windows'])")
[ -s $LAY ] || fail "no layout $LAY"
used=$(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits); [ "${used:-99999}" -lt 2000 ] || fail "GPU1 not free ($used MiB)"
free=$(df --output=avail -BG /mnt/sdc | tail -1 | tr -dc 0-9); [ "${free:-0}" -ge 70 ] || fail "only ${free}G free (cache ~41G + margin)"
echo "CTCACHE_START $(date -u +%FT%TZ) n_seq $n" | tee -a $LOG
python3 -c "import json,sys;json.dump({'stage':'cache','control':sys.argv[1],'state':sys.argv[2],'relaunch':sys.argv[3],'log':sys.argv[4]},open(sys.argv[5],'w'))" \
  $CACHE/control $CACHE/state.json "bash $R/ct_coder_cache.sh" $LOG $R/active.json
taskset -c 0-15 $PY -m omk_qad.train --phase cache --mode qad --model $M --cache $CACHE --layout $LAY --data $C/train.roles.jsonl \
  --eval-data $C/eval_part1.roles.jsonl,$C/eval_part2.roles.jsonl,$C/eval_part3.roles.jsonl --eval-roles --n-eval 16 \
  --seq 16384 --n-seq $n --topk 64 --shard 64 --imatrix-seqs 256 --mtp train --device cuda:0 --llama-cpp $LC \
  >> $LOG 2>&1 < /dev/null || fail "cache rc $?: $(grep -v -E 'Warn|^args' $LOG | tail -3 | tr '\n' ' ' | cut -c1-400)"
st=$(python3 -c "import json;print(json.load(open('$CACHE/state.json')).get('status'))" 2>/dev/null)
[ "$st" = drained ] && { echo "CTCACHE_DRAINED $(date -u +%FT%TZ) resume = bash $R/ct_coder_cache.sh" | tee -a $LOG; exit 3; }
[ -s $CACHE/cache.json ] && [ -s $CACHE/eval.pt ] && [ -s $CACHE/imatrix.gguf ] || fail "cache outputs missing"
echo "CTCACHE_OK $(date -u +%FT%TZ)" | tee -a $LOG
