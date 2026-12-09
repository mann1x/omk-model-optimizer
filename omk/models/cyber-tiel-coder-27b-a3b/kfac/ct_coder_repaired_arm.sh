#!/bin/bash
# ct_coder_repaired_arm.sh -- bm-910 Coder K-FAC restart on the repaired weights, stage 2 (owner 2026-12-08 08:59 CET disk OK):
# (a) move the PRE-REPAIR kfac/ outputs (combined imatrix, grow probe, factors.log; archived assets) to kfac.prerepair_20261204 and
#     kfac_chain.log aside, so the chain cannot skip a stage on stale files (bug-1070 class);
# (b) download the published REPAIRED BF16 GGUF (ManniX-ITA/Cyber-Tiel-Coder-27B-A3B-GGUF) to release/<N>, HF LFS sha256 check;
# (c) run ct_coder_kfac_chain.sh unchanged: waits for CTCACHE_OK, then combined imatrix (repaired AC + new cache) -> grow -> factors.
# Lines CRA_*.
set -uo pipefail
N=Cyber-Tiel-Coder-27B-A3B; R=/mnt/sdc/omk-model-optimizer/runs/ct_coder_qad; REL=/mnt/sdc/ml/cybertiel/release/$N
PY=/srv/ml/envs/envs/omnimergekit/bin/python; L=$R/repaired_arm.log; ts(){ date -u +%FT%TZ; }
eval "$(grep -m1 '^export HF_TOKEN=' ~/.bashrc)"; export HF_TOKEN="${HF_TOKEN:?HF_TOKEN must be exported}"
echo $$ > $R/repaired_arm.pid
grep -q "^$R/repaired_arm.pid|" /mnt/sdc/ml/cybertiel/ops_chains.txt || echo "$R/repaired_arm.pid|bash $R/ct_coder_repaired_arm.sh|$L" >> /mnt/sdc/ml/cybertiel/ops_chains.txt
if [ -f $R/kfac/imatrix_combined.gguf ] && [ ! -f $R/kfac/.repaired ]; then
  [ -e $R/kfac.prerepair_20261204 ] && { echo "[$(ts)] CRA_ABORT kfac.prerepair exists" >> $L; exit 1; }
  mv $R/kfac $R/kfac.prerepair_20261204 && mv $R/kfac_chain.log $R/kfac_chain.log.prerepair_20261204 && mkdir -p $R/kfac && touch $R/kfac/.repaired \
    && echo "[$(ts)] CRA_MOVED pre-repair kfac/ + kfac_chain.log aside" >> $L || { echo "[$(ts)] CRA_FAIL move" >> $L; exit 1; }; fi
mkdir -p $R/kfac; touch $R/kfac/.repaired
if [ ! -s $REL/$N-BF16.gguf ]; then
  $PY - "$REL" "$N" >> $L 2>&1 <<'PYD' || { echo "[$(ts)] CRA_FAIL BF16 download/verify" >> $L; exit 1; }
import hashlib, os, sys
from huggingface_hub import HfApi, hf_hub_download
d, n = sys.argv[1], sys.argv[2]; repo = f"ManniX-ITA/{n}-GGUF"; f = f"{n}-BF16.gguf"
want = next(s.lfs.sha256 for s in HfApi().model_info(repo, files_metadata=True).siblings if s.rfilename == f)
tmp = os.path.join(d, ".dl"); os.makedirs(tmp, exist_ok=True)
p = hf_hub_download(repo, f, local_dir=tmp)
h = hashlib.sha256()
with open(p, "rb") as fh:
    for b in iter(lambda: fh.read(1 << 24), b""): h.update(b)
if h.hexdigest() != want: sys.exit("SHA_MISMATCH")
os.replace(p, os.path.join(d, f)); open(os.path.join(d, f + ".sha256"), "w").write(f"{want}  {f}\n")
print("BF16_OK", want[:12], flush=True)
PYD
  echo "[$(ts)] CRA_BF16 $(cut -c1-12 $REL/$N-BF16.gguf.sha256) (HF LFS verified)" >> $L; fi
echo "[$(ts)] CRA_CHAIN_START (waits for CTCACHE_OK)" >> $L
bash $R/ct_coder_kfac_chain.sh; rc=$?
echo "[$(ts)] CRA_CHAIN_RC $rc $(tail -1 $R/kfac_chain.log)" >> $L
