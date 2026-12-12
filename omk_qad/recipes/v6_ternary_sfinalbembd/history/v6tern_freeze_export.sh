#!/bin/bash
# v6tern_freeze_export.sh STEP -- bm-905 (owner 2026-12-08 23:39 CET "when step 1000 is ready copy the quant on pandorum"): snapshot of
# the LONG attention-only ternary run (runs/v6_ternary/bonsai_freeze_long_a1.0_fp; stage1 ckpt hard-linked to snapshots/ so
# --snapshot-keep 2 cannot prune it mid-export) -> GGUF with the run's own code (omk-v6bfrz) in both Bonsai packings: PQ2_0 (the trained
# layout, layout_pq2_bonsai_v2.pt) and PTQ1_0 (same layout retyped, same trits, 1.75 bpw). Args = the trainer's minus train-only options
# + --init-from-gguf Bonsai --init-fp-from-gguf: omk 9f278e331 re-seeds the FROZEN fp params (not in checkpoints written before
# that fix) before loading the checkpoint (without it the step-100 export scored 0.1034 vs trainer ~0.083). FMTS (default 'PQ2_0 PTQ1_0'). Each scored GGUF-side (opencoti c14r10 llama_topk, v6 on-policy eval,
# 211,855 positions; refs: Bonsai 2 0.0851 / 0.907, attention-only smoke step100 0.0835). The GGUF must carry
# prism.hadamard.gdn_v_grouped = true. GPU ${GPU:-1} (GPU0 = the running long run; the ladder on GPU1 uses ~8 GB). Never overwrites.
# Lines VFX_* in export_freeze_step<STEP>/export.driver.log.
set -uo pipefail
STEP=${1:?step}; [ "$STEP" = final ] && S=final || S=$(printf %07d $STEP); T=/mnt/sdc/omk-model-optimizer/runs/v6_ternary; W=$T/export_freeze_step$STEP; mkdir -p $W $T/snapshots
RUN=$T/bonsai_freeze_long_a1.0_fp/stage1; GPU=${GPU:-1}
OMK=/mnt/sdc/omk-model-optimizer/code/omk-v6bfrz3;  # = omk-v6bfrz2 + bm-905 ternary general.file_type (omk 2708ba2a3)
 PY=/srv/ml/envs/envs/omk-modelopt/bin/python; Q=/mnt/sdc/omk-model-optimizer/runs/v6_qad_onpolicy
BIN=/mnt/sdc/omk-model-optimizer/opencoti_c14r10_cuda/llama_topk; SCORER=/mnt/sdc/omk-model-optimizer/runs/g4_agentic_iq2_r16k/step0_gguf_student_eval.py
STEM=Qwen3.8-27B-Omnimerge-v6-ternary-bonsai2-attn-step$STEP; LOG=$W/export.driver.log; IMD=$T/bonsai_imatrix
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONPATH=$OMK
say(){ echo "[vfx $(date -u +%FT%TZ)] $*" | tee -a $LOG; }
die(){ say "VFX_FAIL $*"; exit 1; }
CK=$T/snapshots/v6tern_freezelong_step$STEP.pt
SRC=$RUN/ckpt_step$S.pt; [ "$STEP" = final ] && SRC=$RUN/final.pt
[ -s $CK ] || ln $SRC $CK || die "no $SRC"
free=$(nvidia-smi --id=$GPU --query-gpu=memory.free --format=csv,noheader,nounits); [ "${free:-0}" -gt 60000 ] || die "GPU$GPU only ${free} MiB free"
[ -s $T/layout_ptq1_bonsai_v2.pt ] || $PY - $T/layout_pq2_bonsai_v2.pt $T/layout_ptq1_bonsai_v2.pt <<'PYL' || die "layout"
import sys, torch
L = torch.load(sys.argv[1], weights_only=False); n = [0]
def f(x):
    if isinstance(x, dict): return {k: f(v) for k, v in x.items()}
    if isinstance(x, list): return [f(v) for v in x]
    if isinstance(x, tuple): return tuple(f(v) for v in x)
    if isinstance(x, str) and x.upper() == "PQ2_0": n[0] += 1; return "PTQ1_0"
    return x
torch.save(f(L), sys.argv[2]); print("retyped", n[0])
PYL
BONSAI=/mnt/sdc/opencoti-models/bonsai2/Ternary-Bonsai-2-27B-PQ2_0.gguf
for FMT in ${FMTS:-PQ2_0 PTQ1_0}; do
  LAY=$T/layout_pq2_bonsai_v2.pt; [ $FMT = PTQ1_0 ] && LAY=$T/layout_ptq1_bonsai_v2.pt
  OUT=$W/$STEM-$FMT.gguf
  if [ ! -s $OUT ]; then
    say "VFX_START $FMT $CK code $(cat $OMK/GIT_REV | cut -c1-9)"
    taskset -c 16-31 $PY -m omk_qad.train --phase export --mode qad --model /mnt/sdc/ml/models/Qwen3.8-27B-Omnimerge-v6 --layout $LAY \
      --cache $Q/cache --device cuda:0 --llama-cpp /mnt/sdc/ml/llama.cpp-b12386 --imatrix $IMD/imatrix_combined.gguf --imatrix-convention msq \
      --ternary-method top:86 --seq 16384 --topk 64 --mtp train --latent-dtype fp16 --export-only embedding --out $W/run_$FMT \
      --init-from-gguf $BONSAI --init-fp-from-gguf --load $CK --file-type $FMT --gguf $OUT.partial > $W/export_$FMT.log 2>&1 < /dev/null || { tail -15 $W/export_$FMT.log | tee -a $LOG; die "export $FMT"; }
    $PY -c "import sys;from omk_qad.ternary import gguf_kv;sys.exit(0 if gguf_kv(sys.argv[1],('prism.hadamard.gdn_v_grouped',)).get('prism.hadamard.gdn_v_grouped') is True else 1)" $OUT.partial \
      || die "export $FMT: the GGUF lacks prism.hadamard.gdn_v_grouped = true"
    mv $OUT.partial $OUT; sha256sum $OUT > $OUT.sha256
    say "VFX_EXPORTED $FMT $(stat -c %s $OUT | awk '{printf "%.2f GB", $1/1e9}')"; fi
  [ -s $W/$FMT.eval.json ] || { taskset -c 16-31 $PY $SCORER --gguf $OUT --eval $Q/cache/eval.pt --bin $BIN --omk $OMK --topk 256 --n-vocab 248320 \
      --expect-scored 211855 --device cuda:0 --out $W/$FMT.eval.json.tmp > $W/eval_$FMT.log 2>&1 < /dev/null \
      && grep -aq "GGUF_STUDENT_EVAL OK" $W/eval_$FMT.log && mv $W/$FMT.eval.json.tmp $W/$FMT.eval.json || { tail -8 $W/eval_$FMT.log | tee -a $LOG; die "score $FMT"; }; }
  say "VFX_SCORED $FMT $(python3 -c "import json;q=json.load(open('$W/$FMT.eval.json'));print('klk %.4f top1 %.4f miss %.1e' % (q['klk'],q['top1'],q['miss_mass']))")"
done
say "VFX_DONE step $STEP (refs: Bonsai 2 0.0851 / 0.907; smoke step100 0.0835 / 0.9088; trainer evals in bonsai_freeze_long_a1.0_fp/stage1/log.txt)"
