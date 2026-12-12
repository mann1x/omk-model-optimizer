#!/bin/bash
# nm_cache.sh -- bm-911 Neuromancer K-FAC ladder stage 1. Owner 2026-12-09 18:47 CET: start Neuromancer on GPU1 once the v6 opt restart
#   is stopped; 18:55 CET: its cache reuses the Coder's approved corpus_v1 as-is (QAD cancelled 12-07, the cache only feeds the combined
#   imatrix + K-FAC factors). (a) re-download the repaired safetensors (ManniX-ITA/Cyber-Tiel-Neuromancer-27B-A3B = release r5s25) into
#   models/<N> (metadata already there, .repair_r5s25 marker), HF LFS sha256 per shard; (b) teacher cache top-64 on corpus_v1, args
#   identical to ct_coder_cache.sh (Coder: 2.75 s/window -> ~4.9 h, ~41 GB). Same arch as the Coder (184 experts, 40 layers + 1 MTP),
#   layout_default.pt copied from the Coder run. drain: echo drain > $CACHE/control; relaunch resumes. Lines NMCACHE_*.
set -uo pipefail
N=Cyber-Tiel-Neuromancer-27B-A3B; R=/mnt/sdc/omk-model-optimizer/runs/ct_neuromancer_qad; C=/mnt/sdc/ml/cybertiel/onpolicy_corpus/corpus_v1
CACHE=$R/cache; M=/mnt/sdc/ml/models/$N; LC=/mnt/sdc/ml/llama.cpp-b12386; PY=/srv/ml/envs/envs/omk-modelopt/bin/python
OMK=/mnt/sdc/omk-model-optimizer/code/omk-ctcoder; LAY=$R/layout_default.pt; LOG=$R/cache.log
fail(){ echo "NMCACHE_FAIL $(date -u +%FT%TZ) $*" | tee -a $LOG; exit 1; }
echo $$ > $R/cache.pid
grep -q "^$R/cache.pid|" /mnt/sdc/ml/cybertiel/ops_chains.txt || echo "$R/cache.pid|bash $R/nm_cache.sh|$LOG" >> /mnt/sdc/ml/cybertiel/ops_chains.txt
[ -f $M/.repair_r5s25 ] || fail "$M is not the repaired (r5s25) build dir"
if [ ! -f $M/.weights_ok ]; then
  free=$(df --output=avail -BG /mnt/sdc | tail -1 | tr -dc 0-9); [ "${free:-0}" -ge 120 ] || fail "only ${free}G free (weights 50G + cache 41G + margin)"
  ( eval "$(grep -m1 '^export HF_TOKEN=' ~/.bashrc)"; export HF_TOKEN="${HF_TOKEN:?HF_TOKEN must be exported}"
    /srv/ml/envs/envs/omnimergekit/bin/python - "$M" <<'PYD' ) >> $LOG 2>&1 || fail "download/verify"
import hashlib, os, sys
from huggingface_hub import HfApi, hf_hub_download
d = sys.argv[1]; repo = "ManniX-ITA/Cyber-Tiel-Neuromancer-27B-A3B"
sib = {s.rfilename: s.lfs.sha256 for s in HfApi().model_info(repo, files_metadata=True).siblings if s.lfs and s.rfilename.endswith(".safetensors")}
for f, want in sorted(sib.items()):
    p = os.path.join(d, f)
    if not os.path.exists(p):
        hf_hub_download(repo, f, local_dir=d)
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""): h.update(b)
    if h.hexdigest() != want: sys.exit(f"SHA_MISMATCH {f}")
    print("OK", f, want[:12], flush=True)
PYD
  touch $M/.weights_ok; echo "NMCACHE_WEIGHTS $(date -u +%FT%TZ) $(ls $M/*.safetensors | wc -l) shards, HF LFS sha256 verified" | tee -a $LOG; fi
export PYTHONPATH=$OMK CUDA_HOME=/usr/local/cuda-12.8 PATH=/usr/local/cuda-12.8/bin:$PATH CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=16 PYTORCH_ALLOC_CONF=expandable_segments:True
( cd $OMK && $PY -m omk_qad.corpus_card check $C/corpus_card.json ) >> $LOG 2>&1 || fail "corpus card not approved"
n=$(python3 -c "import json;print(json.load(open('$C/train.roles.stats.json'))['windows'])")
[ -s $LAY ] || fail "no layout $LAY"
used=$(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits); [ "${used:-99999}" -lt 2000 ] || fail "GPU1 not free ($used MiB)"
free=$(df --output=avail -BG /mnt/sdc | tail -1 | tr -dc 0-9); [ "${free:-0}" -ge 70 ] || fail "only ${free}G free (cache ~41G + margin)"
echo "NMCACHE_START $(date -u +%FT%TZ) n_seq $n corpus Coder corpus_v1 (owner 2026-12-09)" | tee -a $LOG
python3 -c "import json,sys;json.dump({'stage':'cache','control':sys.argv[1],'state':sys.argv[2],'relaunch':sys.argv[3],'log':sys.argv[4]},open(sys.argv[5],'w'))" \
  $CACHE/control $CACHE/state.json "bash $R/nm_cache.sh" $LOG $R/active.json
taskset -c 0-15 $PY -m omk_qad.train --phase cache --mode qad --model $M --cache $CACHE --layout $LAY --data $C/train.roles.jsonl \
  --eval-data $C/eval_part1.roles.jsonl,$C/eval_part2.roles.jsonl,$C/eval_part3.roles.jsonl --eval-roles --n-eval 16 \
  --seq 16384 --n-seq $n --topk 64 --shard 64 --imatrix-seqs 256 --mtp train --device cuda:0 --llama-cpp $LC \
  >> $LOG 2>&1 < /dev/null || fail "cache rc $?: $(grep -v -E 'Warn|^args' $LOG | tail -3 | tr '\n' ' ' | cut -c1-400)"
st=$(python3 -c "import json;print(json.load(open('$CACHE/state.json')).get('status'))" 2>/dev/null)
[ "$st" = drained ] && { echo "NMCACHE_DRAINED $(date -u +%FT%TZ) resume = bash $R/nm_cache.sh" | tee -a $LOG; exit 3; }
[ -s $CACHE/cache.json ] && [ -s $CACHE/eval.pt ] && [ -s $CACHE/imatrix.gguf ] || fail "cache outputs missing"
echo "NMCACHE_OK $(date -u +%FT%TZ)" | tee -a $LOG
