#!/bin/bash
# v6tern_bonsai25_step0.sh [ARM...] -- bm-905 redo, owner 2026-12-11 13:25 CET "start from 2.5": STEP-0 students seeded from PrismML's
# Ternary-Bonsai-2.5-27B (Apache-2.0) through the redo's layout layout_pq2_bonsai25_embd_gatef32.pt (2.5 sign table = Bonsai 2's,
# token_embd ternary PQ2_0, ssm_alpha/ssm_beta F32 fp params = 2.5's shipped format), exported with the run's own exporter (PQ2_0) and
# scored GGUF-side on the v6 on-policy eval (211,855 positions). Arms:
#   A0   init = 2.5 trits x d + 2.5's fp params (--init-fp-from-gguf)        -> MUST reproduce 2.5's own file: klk 0.08451 / top1 0.91308
#   A1   A0 + 1.0 * fold(W_v6 - W_qwen38) (--init-delta-alpha 1.0), the long run's init recipe (bonsai_freeze_long_a1.0_fp)
# MTP = v6's (Q4_K) in both (no effect on the KL score). GPU ${GPU:-0}: CLAIM IT FIRST. Never overwrites. Lines VB25_* in driver.log.
set -uo pipefail
T=/mnt/sdc/omk-model-optimizer/runs/v6_ternary; W=$T/bonsai25_step0; mkdir -p $W; GPU=${GPU:-0}; ARMS=${*:-A0 A1}
OMK=/mnt/sdc/omk-model-optimizer/code/omk-v6bfrz3; PY=/srv/ml/envs/envs/omk-modelopt/bin/python; Q=/mnt/sdc/omk-model-optimizer/runs/v6_qad_onpolicy
B25=/mnt/sdc/opencoti-models/bonsai2.5/Ternary-Bonsai-2.5-27B-PQ2_0.gguf; LAY=$T/layout_pq2_bonsai25_embd_gatef32.pt; IMD=$T/bonsai_imatrix; LOG=$W/driver.log
BASE=/mnt/sdc/ml/models/Qwen3.8-27B
BIN=/mnt/sdc/omk-model-optimizer/opencoti_c14r10_cuda/llama_topk; SCORER=/mnt/sdc/omk-model-optimizer/runs/g4_agentic_iq2_r16k/step0_gguf_student_eval.py
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONPATH=$OMK
say(){ echo "[vb25 $(date -u +%FT%TZ)] $*" | tee -a $LOG; }
die(){ say "VB25_FAIL $*"; exit 1; }
arm_delta(){ case $1 in A0) echo "";; A1) echo "--init-delta-base $BASE --init-delta-alpha 1.0";; *) die "unknown arm $1 (A0|A1)";; esac; }
for f in $B25 $LAY $Q/kfac/imatrix_combined.gguf $Q/cache/eval.pt $BIN $SCORER $BASE/config.json; do [ -s $f ] || die "missing $f"; done
[ -e $IMD/imatrix.folded.pt ] && die "$IMD/imatrix.folded.pt exists: must be absent or computed under the PrismML signs"
need_gpu(){ used=$(nvidia-smi --id=$GPU --query-gpu=memory.used --format=csv,noheader,nounits); [ "${used:-99999}" -lt 2000 ] || die "GPU$GPU not free ($used MiB)"; }
for ARM in $ARMS; do
  WA=$W/$ARM; OUT=$WA/Qwen3.8-27B-Omnimerge-v6-ternary-bonsai25-step0-$ARM-PQ2_0.gguf; mkdir -p $WA
  if [ ! -s $OUT ]; then
    need_gpu
    say "VB25_START $ARM code $(head -1 $OMK/GIT_REV) layout $(basename $LAY) $(sha256sum $LAY | cut -c1-12) delta '$(arm_delta $ARM)'"
    taskset -c 16-31 $PY -m omk_qad.train --phase export --mode qad --model /mnt/sdc/ml/models/Qwen3.8-27B-Omnimerge-v6 --layout $LAY \
      --cache $Q/cache --device cuda:0 --llama-cpp /mnt/sdc/ml/llama.cpp-b12386 --imatrix $IMD/imatrix_combined.gguf --imatrix-convention msq \
      --ternary-method top:86 --seq 16384 --topk 64 --mtp train --latent-dtype fp16 --export-only "" --out $WA/run \
      --init-from-gguf $B25 --init-fp-from-gguf $(arm_delta $ARM) --gguf $OUT.partial > $WA/export.log 2>&1 < /dev/null || { tail -15 $WA/export.log | tee -a $LOG; die "export $ARM"; }
    mv $OUT.partial $OUT; sha256sum $OUT > $OUT.sha256
    say "VB25_EXPORTED $ARM $(grep -ao 'SEED_TERNARY_GGUF.*' $WA/export.log | cut -c1-300)"
    say "VB25_FPSEED $ARM $(grep -ao 'SEED_FP_GGUF.*' $WA/export.log | cut -c1-600)"
    say "VB25_CENSUS $ARM $(grep -ao 'SEED_CENSUS.*' $WA/export.log | cut -c1-600)"
    $PY -c "import sys;from omk_qad.ternary import gguf_kv;sys.exit(0 if gguf_kv(sys.argv[1],('prism.hadamard.gdn_v_grouped',)).get('prism.hadamard.gdn_v_grouped') is True else 1)" $OUT \
      || die "export $ARM: the GGUF lacks prism.hadamard.gdn_v_grouped = true"
    PYTHONPATH=/mnt/sdc/opencoti-tools/gguf-py-c14r28/gguf-py $PY -c "
import sys,collections
from gguf import GGUFReader
r=GGUFReader(sys.argv[1]); c=collections.Counter(t.tensor_type.name for t in r.tensors if t.name.endswith(('ssm_alpha.weight','ssm_beta.weight')))
print('VB25_GATES', dict(c)); sys.exit(0 if set(c)=={'F32'} and sum(c.values())==96 else 1)" $OUT | tee -a $LOG || die "export $ARM: gates are not 96 x F32"
  fi
  [ -s $WA/eval.json ] || need_gpu
  [ -s $WA/eval.json ] || { taskset -c 16-31 $PY $SCORER --gguf $OUT --eval $Q/cache/eval.pt --bin $BIN --omk $OMK --topk 256 --n-vocab 248320 \
      --expect-scored 211855 --device cuda:0 --out $WA/eval.json.tmp > $WA/eval.log 2>&1 < /dev/null \
      && grep -aq "GGUF_STUDENT_EVAL OK" $WA/eval.log && mv $WA/eval.json.tmp $WA/eval.json || { tail -8 $WA/eval.log | tee -a $LOG; die "score $ARM"; }; }
  say "VB25_SCORED $ARM $(python3 -c "import json;q=json.load(open('$WA/eval.json'));print('klk %.5f top1 %.5f miss %.1e' % (q['klk'],q['top1'],q['miss_mass']))") | file $(stat -c %s $OUT | awk '{printf "%.3f GB", $1/1e9}')"
done
say "VB25_REF Bonsai 2.5 (PrismML file, same eval) klk 0.08451 top1 0.91308 | Bonsai 2 0.08514 / 0.9071 | sfinalbembd 0.07914 / 0.9109"
