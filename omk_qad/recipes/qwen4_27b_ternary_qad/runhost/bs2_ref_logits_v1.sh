#!/bin/bash
# bm-926 / opencoti 57.127 (#2901, #2952): reference logits of the trained v1 ternary student (run1 final.pt) for the
# runtime gate, all-ternary PTQ1_0 first, then the protected mix (the -prot GGUF's PROTECT). v1 was trained on the
# published-map 27B (Uw4_ml20_ws); since 2026-12-17 the release dir holds the Razor map, so the old map is rebuilt
# (release_build.sh, verified bit-equal to the 35B rows) into release/Qwen4-27B-A3B-Coder-uw4 and deleted after (logged).
#   OMK=<omk-model-optimizer tree> OMNI=<omnimergekit tree> bs2_ref_logits_v1.sh      lines REF1_*
set -u; OMK=${OMK:?tree}; OMNI=${OMNI:?omnimergekit tree}; Q=/mnt/sdc/ml/qwen4; T=$Q/ternary_v1; O=/mnt/sdc/oc-tern
M=$Q/release/Qwen4-27B-A3B-Coder-uw4; L=$T/ref_logits_v1.log; R=$OMK/omk_qad/recipes/qwen4_27b_ternary_qad/run.sh
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$L"; }
say "REF1_START omk $(git -C $OMK log --format=%h -n 1 2>/dev/null)"
MIN_FREE_G=100 bash $OMNI/recipes/qwen4_35b_a3b_prune/runhost/release_build.sh Uw4_ml20_ws Qwen4-27B-A3B-Coder-uw4 >> $L 2>&1
[ -e $M/BUILD_DONE ] && cmp -s $M/drop_map.json $Q/dropmap_v1/Uw4_ml20_ws.json || { say "REF1_ABORT old-map rebuild failed"; exit 1; }
# the rebuild must be the published checkpoint: every shard's sha256 against the SHA256SUMS of the 12-16 upload
( cd $M && grep 'model-.*safetensors' $Q/publish_uw4/Qwen4-27B-A3B-Coder/SHA256SUMS | sha256sum -c --quiet ) >> $L 2>&1 \
  && say "REF1_MODEL rebuild == published shards (sha256)" || { say "REF1_ABORT the rebuild differs from the published shards"; exit 1; }
# the 58 ids of opencoti's mail #2901 (no BOS): "The quick brown fox ... fib(n-2)"
IDS=$T/ref_ids_oc2901.txt
echo "760 3841 13477 37550 33075 888 279 15217 5388 13 733 220 16 24 21 24 11 33986 220 16 16 25286 383 279 16820 26 279 13234 5743 383 5589 220 17 19 13 687 15336 1393 1590 460 307 413 307 361 220 17 745 15336 1393 12 16 8 478 15336 1393 12 17 8" > $IDS
n=$(wc -w < $IDS); [ "$n" = 58 ] || { say "REF1_ABORT $n ids, expected 58"; exit 1; }; say "REF1_IDS $n tokens from $IDS"
for v in ptq1_0 prot; do
  out=$O/backup_models-$v-cpu.npy; [ -s $out ] && { say "REF1_SKIP $v exists"; continue; }
  if [ $v = prot ]; then P=attention=teacher,embedding=teacher,linear_attn=teacher,lm_head=teacher,shared_experts=teacher; PT=Q6_K,shared_experts=Q8_0; else P=; PT=; fi
  MODEL=$M OMK=$OMK PROTECT=$P PROTECT_TYPES=$PT bash $R ref $T/run1/stage1/final.pt $IDS $out >> $T/ref_logits_v1.$v.log 2>&1
  [ -s $out ] || { say "REF1_FAIL $v: $(tail -n 2 $T/ref_logits_v1.$v.log | tr '\n' ' ' | cut -c1-240)"; continue; }
  /mnt/sdc/envs/omk-modelopt-q4/bin/python -c "import numpy as n,sys; a=n.load(sys.argv[1]).astype(n.float32); a.tofile(sys.argv[2]); print(a.shape)" $out ${out%.npy}.f32 >> $L 2>&1
  say "REF1_OK $v $(grep -a REF_LOGITS $T/ref_logits_v1.$v.log | tail -n 1 | cut -c1-200) -> ${out%.npy}.f32"
done
[ -s $O/backup_models-ptq1_0-cpu.f32 ] && [ -s $O/backup_models-prot-cpu.f32 ] || { say "REF1_KEPT $M (a pass failed; fix and rerun, it is reused)"; exit 1; }
rm -rf "${M:?}" && echo "$(date -u +%FT%TZ) removed $M (temporary rebuild of the Uw4_ml20_ws 27B for the v1 ref logits; reproducible with release_build.sh Uw4_ml20_ws)" >> /mnt/sdc/omk-model-optimizer/DELETED.log
say "REF1_DONE temp rebuild removed"
