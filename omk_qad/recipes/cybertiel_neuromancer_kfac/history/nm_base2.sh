#!/bin/bash
# nm_base2.sh -- bm-911 second half of nm_base.sh (paused before the sampler copy for disk): the 12-08 sampler copy of the published
#   Neuromancer BF16 (sha 2446aa1413bb, verified BF16_OK at download), tensors byte-identical check, then -- owner 2026-12-09 ~21:10 CET
#   "Yes, delete after check" -- the plain BF16 GGUF is deleted (it is on HF, ManniX-ITA/Cyber-Tiel-Neuromancer-27B-A3B-GGUF); the ladder
#   + imatrix combine use the sampler copy (same tensors). Lines NMB_* in nm_base.log.
set -uo pipefail
N=Cyber-Tiel-Neuromancer-27B-A3B; R=/mnt/sdc/omk-model-optimizer/runs/ct_neuromancer_qad; REL=/mnt/sdc/ml/cybertiel/release/$N
P=/srv/ml/envs/envs/omnimergekit/bin/python; GP=/mnt/sdc/ml/llama.cpp-b12386/gguf-py; I=$REL/$N-BF16.gguf; O=$REL/$N-BF16.sampler-20261208.gguf
L=$R/nm_base.log; say(){ echo "[nmb $(date -u +%FT%TZ)] $*" >> $L; }; TS="taskset -c 16-23"
grep -q "^BF16_OK $(cut -d' ' -f1 $I.sha256)" $L || { say "NMB_FAIL no BF16_OK for the release sha"; exit 1; }
if [ ! -s $O ]; then
  [ -s $I ] || { say "NMB_FAIL no plain BF16"; exit 1; }
  $TS $P /mnt/sdc/omk-model-optimizer/runs/ct_coder_qad/gguf_set_sampling.py $I $O.partial --gguf-py $GP --temp 0.8 --top-k 45 --top-p 0.95 --min-p 0 \
    --penalty-last-n 96 --penalty-repeat 1.045 > $R/nm_base.set.log 2>&1 || { say "NMB_FAIL set: $(tail -2 $R/nm_base.set.log)"; exit 1; }
  id=$($TS $P /srv/ml/repos/omnimergekit/recipes/cyber_tiel_coder_35b_a3b_prune/gguf_tensor_identity.py $I $O.partial 2>&1 | tail -1)
  case "$id" in *differ=0\ only_a=0\ only_b=0*) ;; *) say "NMB_FAIL identity: $id"; exit 1;; esac
  mv $O.partial $O && sha256sum $O > $O.sha256 && say "NMB_SAMPLER $id; $(grep -a '^SET' $R/nm_base.set.log | tr '\n' ' '); sha $(cut -c1-12 $O.sha256)"
  s=$(stat -c %s $I); rm -f -- $I && echo "$(date -u +%FT%TZ) deleted $I ($s B, sha 2446aa1413bb = HF ManniX-ITA/$N-GGUF) owner 2026-12-09 ~21:10 CET 'Yes, delete after check' (sampler copy tensors identical)" >> /mnt/sdc/ml/cybertiel/DELETED.log && say "NMB_PLAIN_DELETED $I"; fi
say "NMB_DONE base $O"
