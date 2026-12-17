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
# VARIANTS: ptq1_0 (bf16 autocast, as trained), prot (the -prot GGUF's layout), ptq1_0-f32 (float32 body, opencoti #2957),
# ptq1_0-f32q8act (float32 + q8_0-rounded ternary matmul inputs, #2960), ptq1_0-f32q8act-dump (the same + per-block dumps, #2963),
# ptq1_0-f32-dump (the plain float32 pass with per-block dumps, #2967), ptq1_0-f32q8gguf-dump (q8act + the
# small Q8_0 / F16 tensors served as the GGUF stores them, Q8_0 ones with q8_0 inputs, #2975).
# Each variant holds $out.running (mkdir) while it runs, so a second instance of this script skips it and waits.
for v in ${VARIANTS:-ptq1_0 prot ptq1_0-f32 ptq1_0-f32q8act}; do
  out=$O/backup_models-$v-cpu.npy
  [ -s $out ] && [ -s ${out%.npy}.f32 ] && { say "REF1_SKIP $v exists"; continue; }
  if [ ! -s $out ]; then
    mkdir $out.running 2>/dev/null || { say "REF1_SKIP $v running elsewhere"; continue; }
    P=; PT=; F=
    [ $v = prot ] && { P=attention=teacher,embedding=teacher,linear_attn=teacher,lm_head=teacher,shared_experts=teacher; PT=Q6_K,shared_experts=Q8_0; }
    [ $v = ptq1_0-f32 ] && F=1
    Q8=; [ $v = ptq1_0-f32q8act ] && { F=1; Q8=1; }   # opencoti #2960: q8_0 activations at every ternary matmul
    D=; [ $v = ptq1_0-f32q8act-dump ] && { F=1; Q8=1; D=$O/backup_models-ptq1_0-f32q8act.ref_dump; }   # #2963: per block
    [ $v = ptq1_0-f32-dump ] && { F=1; D=$O/backup_models-ptq1_0-f32.ref_dump; }   # #2967: the same dump without q8
    GS=; [ $v = ptq1_0-f32q8gguf-dump ] && { F=1; Q8=1; D=$O/backup_models-ptq1_0-f32q8gguf.ref_dump   # #2975: + the
      GS=$T/export/Qwen4-27B-A3B-Coder-Ternary-PTQ1_0.export.json; }   # GGUF's Q8_0 / F16 small tensors as stored
    MODEL=$M OMK=$OMK PROTECT=$P PROTECT_TYPES=$PT REF_FLOAT32=$F REF_Q8_ACT=$Q8 REF_GGUF_SMALL=$GS REF_DUMP=$D bash $R ref $T/run1/stage1/final.pt $IDS $out >> $T/ref_logits_v1.$v.log 2>&1
    rmdir $out.running
    [ -s $out ] || { say "REF1_FAIL $v: $(tail -n 2 $T/ref_logits_v1.$v.log | tr '\n' ' ' | cut -c1-240)"; continue; }
  fi
  /mnt/sdc/envs/omk-modelopt-q4/bin/python -c "import numpy as n,sys; a=n.load(sys.argv[1]).astype(n.float32); a.tofile(sys.argv[2]); print(a.shape)" $out ${out%.npy}.f32 >> $L 2>&1
  if [ -n "${D:-}" ] && [ -d "$D" ]; then  # the runtime's dumps are raw float32: a .f32 beside every .npy
    /mnt/sdc/envs/omk-modelopt-q4/bin/python -c "import numpy as n,sys,pathlib; fs=sorted(pathlib.Path(sys.argv[1]).glob('*.npy')); [n.load(f).astype(n.float32).tofile(f.with_suffix('.f32')) for f in fs]; print(len(fs), 'dump tensors')" "$D" >> $L 2>&1
  fi
  say "REF1_OK $v $(grep -a REF_LOGITS $T/ref_logits_v1.$v.log | tail -n 1 | cut -c1-200) -> ${out%.npy}.f32"
done
# the temporary model goes only when every variant is written and none is still running (another instance)
n=0; while ls -d $O/backup_models-*-cpu.npy.running > /dev/null 2>&1 && [ $n -lt 720 ]; do sleep 10; n=$((n+1)); done
for v in ${VARIANTS:-ptq1_0 prot ptq1_0-f32 ptq1_0-f32q8act}; do [ -s $O/backup_models-$v-cpu.f32 ] || { say "REF1_KEPT $M ($v missing; fix and rerun, it is reused)"; exit 1; }; done
rm -rf "${M:?}" && echo "$(date -u +%FT%TZ) removed $M (temporary rebuild of the Uw4_ml20_ws 27B for the v1 ref logits; reproducible with release_build.sh Uw4_ml20_ws)" >> /mnt/sdc/omk-model-optimizer/DELETED.log
say "REF1_DONE temp rebuild removed"
