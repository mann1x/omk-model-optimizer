#!/bin/bash
# ct_coder_repaired_cache.sh -- bm-910 Coder K-FAC ladder restart on the REPAIRED weights (owner 2026-12-07 20:43 CET "keep gpu1 free
# until neuromancer is done then start the coder kfac ladder, careful about disk space"; Neuromancer released 2026-12-08 07:40 CET).
# Stage 1 only (fits the current disk, ~89 G): (a) download the repaired BF16 safetensors (ManniX-ITA/Cyber-Tiel-Coder-27B-A3B, the
# published r5s50 merge) into models/<N> (metadata already there, .repair_r5s50 marker), check HF LFS sha256 per shard; (b) move the
# PRE-REPAIR cache.log aside (its CTCACHE_OK would satisfy the chain's wait: stale-sentinel trap, bug-1070); (c) run ct_coder_cache.sh
# unchanged (teacher cache top-64 on corpus_v1, ~4.9 h, ~41 G). BF16 GGUF / imatrix / factors / tiers wait for the disk OK. Lines CRC_*.
set -uo pipefail
N=Cyber-Tiel-Coder-27B-A3B; M=/mnt/sdc/ml/models/$N; R=/mnt/sdc/omk-model-optimizer/runs/ct_coder_qad
PY=/srv/ml/envs/envs/omnimergekit/bin/python; L=$R/repaired_cache.log; ts(){ date -u +%FT%TZ; }
eval "$(grep -m1 '^export HF_TOKEN=' ~/.bashrc)"; export HF_TOKEN="${HF_TOKEN:?HF_TOKEN must be exported}"
echo $$ > $R/repaired_cache.pid
grep -q "^$R/repaired_cache.pid|" /mnt/sdc/ml/cybertiel/ops_chains.txt || echo "$R/repaired_cache.pid|bash $R/ct_coder_repaired_cache.sh|$L" >> /mnt/sdc/ml/cybertiel/ops_chains.txt
[ -f $M/.repair_r5s50 ] || { echo "[$(ts)] CRC_ABORT $M is not the repaired build dir" >> $L; exit 1; }
if [ ! -f $M/.weights_ok ]; then
  $PY - "$M" >> $L 2>&1 <<'PYD' || { echo "[$(ts)] CRC_FAIL download/verify" >> $L; exit 1; }
import hashlib, os, sys
from huggingface_hub import HfApi, hf_hub_download
d = sys.argv[1]; repo = "ManniX-ITA/Cyber-Tiel-Coder-27B-A3B"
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
  touch $M/.weights_ok; echo "[$(ts)] CRC_WEIGHTS $(ls $M/*.safetensors | wc -l) shards, HF LFS sha256 verified" >> $L; fi
[ -f $R/cache.log ] && grep -q CTCACHE_OK $R/cache.log && mv $R/cache.log $R/cache.log.prerepair_20261204 && echo "[$(ts)] CRC_OLDLOG moved" >> $L
echo "[$(ts)] CRC_CACHE_START" >> $L
bash $R/ct_coder_cache.sh; rc=$?
echo "[$(ts)] CRC_CACHE_RC $rc $(tail -1 $R/cache.log)" >> $L
