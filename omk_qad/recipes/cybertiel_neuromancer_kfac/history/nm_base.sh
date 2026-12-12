#!/bin/bash
# nm_base.sh -- bm-911 Neuromancer K-FAC ladder base (CPU, beside the cache): (1) the PUBLISHED repaired Neuromancer BF16 GGUF from
#   ManniX-ITA/Cyber-Tiel-Neuromancer-27B-A3B-GGUF into release/<N>/ (sha256 must equal the release build's 2446aa1413bb, i.e. the
#   exact file the 12-08 release quants came from); (2) the 12-08 owner sampler copy, as the Coder's base_sampler.sh: general.sampling.*
#   = temp 0.8 / top_k 45 / top_p 0.95 / min_p 0 / penalty_last_n 96 / penalty_repeat 1.045, tensors byte-identical (checked). The
#   unmodified BF16 is kept (as for the Coder). Lines NMB_* in nm_base.log.
set -uo pipefail
N=Cyber-Tiel-Neuromancer-27B-A3B; R=/mnt/sdc/omk-model-optimizer/runs/ct_neuromancer_qad; REL=/mnt/sdc/ml/cybertiel/release/$N
P=/srv/ml/envs/envs/omnimergekit/bin/python; GP=/mnt/sdc/ml/llama.cpp-b12386/gguf-py; I=$REL/$N-BF16.gguf; O=$REL/$N-BF16.sampler-20261208.gguf
L=$R/nm_base.log; say(){ echo "[nmb $(date -u +%FT%TZ)] $*" >> $L; }; TS="taskset -c 16-23"
WANT=$(cut -d' ' -f1 $I.sha256); [ ${#WANT} = 64 ] || { say "NMB_FAIL no release sha"; exit 1; }
say "NMB_START want $WANT"
if [ ! -s $I ]; then
  free=$(df --output=avail -BG /mnt/sdc | tail -1 | tr -dc 0-9); [ "$free" -ge 150 ] || { say "NMB_FAIL only ${free}G (BF16 49 + sampler copy 49 + cache growth)"; exit 1; }
  ( eval "$(grep -m1 '^export HF_TOKEN=' ~/.bashrc)"; export HF_TOKEN="${HF_TOKEN:?HF_TOKEN must be exported}"
    $TS $P - "$REL" "$N" "$WANT" <<'PYD' ) >> $L 2>&1 || { say "NMB_FAIL download/sha"; exit 1; }
import hashlib, os, shutil, sys
from huggingface_hub import HfApi, hf_hub_download
rel, n, want = sys.argv[1:4]; repo = f"ManniX-ITA/{n}-GGUF"; fn = f"{n}-BF16.gguf"
lfs = HfApi().get_paths_info(repo, [fn])[0].lfs.sha256
assert lfs == want, f"HF {lfs} != release {want}"
p = hf_hub_download(repo, fn, local_dir=os.path.join(rel, ".dl")); h = hashlib.sha256()
with open(p, "rb") as f:
    for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
assert h.hexdigest() == want, (h.hexdigest(), want)
os.replace(p, os.path.join(rel, fn)); shutil.rmtree(os.path.join(rel, ".dl"), ignore_errors=True); print("BF16_OK", want)
PYD
  say "NMB_BF16 $(du -BG $I | cut -f1) sha == release"; fi
if [ ! -s $O ]; then
  $TS $P /mnt/sdc/omk-model-optimizer/runs/ct_coder_qad/gguf_set_sampling.py $I $O.partial --gguf-py $GP --temp 0.8 --top-k 45 --top-p 0.95 --min-p 0 \
    --penalty-last-n 96 --penalty-repeat 1.045 > $R/nm_base.set.log 2>&1 || { say "NMB_FAIL set: $(tail -2 $R/nm_base.set.log)"; exit 1; }
  id=$($TS $P /srv/ml/repos/omnimergekit/recipes/cyber_tiel_coder_35b_a3b_prune/gguf_tensor_identity.py $I $O.partial 2>&1 | tail -1)
  case "$id" in *differ=0\ only_a=0\ only_b=0*) ;; *) say "NMB_FAIL identity: $id"; exit 1;; esac
  mv $O.partial $O && sha256sum $O > $O.sha256 && say "NMB_SAMPLER $id; $(grep -a '^SET' $R/nm_base.set.log | tr '\n' ' '); sha $(cut -c1-12 $O.sha256)"; fi
say "NMB_DONE base $O"
