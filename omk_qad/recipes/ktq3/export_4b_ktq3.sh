#!/usr/bin/env bash
# bm-934: the KTQ3_0 v2 (r15s16) GGUF of a 4B QAD checkpoint + its bit-level check against that checkpoint's F16 export,
# CPU only (no GPU). Owner 2026-12-22 07:03 CET: KTQ3_0 = r15s16 (the r15 54 B v1 block is retired).
#
#   export_4b_ktq3.sh [RC] [STEP]          (default c2 800: runs/r15s16_c2 step 800, the qad_rerun.sh selection)
#
# Source: the same checkpoint and flags qad_rerun.sh `select` exported to F16 (--out-hf -> convert_hf_to_gguf).
#   1. KTQ3_0 GGUF  omk_qad.train --phase export --grid-table r15s16 --ternary-type KTQ3_0 (ternary targets at KTQ3_0 v2,
#                   the rest at the layout's types, prism.hadamard KVs); the export verifies every tensor read back.
#   2. check        ktq3_ref_check.py: every KTQ3_0 tensor numpy-decoded + unfolded vs the dense fp32 export (--hf) and,
#                   after fp16 rounding, vs the F16 GGUF bit for bit; every other tensor dequantized vs the F16 GGUF.
#                   The dense export ran on CUDA, whose torch division by sqrt(block) is a reciprocal multiply:
#                   UNFOLD_RECIP=1 (default) unfolds the same way on the CPU.
#   3. SHA256SUMS   of the GGUF and the check report.
set -euo pipefail
RC=${1:-c2}; STEP=${2:-800}
W=${K4B_W:-/srv/dev-disk-by-uuid-f8b1803e-334f-4f4b-af3b-f802bb6883c5/backup_models/ktq3_4b}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
PY=${PY:-/root/anaconda3/envs/omk-modelopt-q4/bin/python}
LC=${LC:-/opt/llama.cpp}
case $RC in c1) LAY=$W/layout/layout_ptq1.pt;; c2) LAY=$W/layout/layout_c2.pt;; *) echo "recipe c1|c2"; exit 2;; esac
TAG=r15s16-$RC-step$STEP
CK=$W/runs/r15s16_$RC/stage1/$(printf 'ckpt_step%07d.pt' "$STEP")
G=$W/gguf/Qwen3.5-4B-$TAG-KTQ3_0.gguf; F16=$W/gguf/Qwen3.5-4B-$TAG-F16.gguf; HF=$W/export/r15s16_${RC}_step${STEP}_hf
O=$W/ktq3_v2/$TAG; mkdir -p "$O"
[ -s "$CK" ] && [ -s "$F16" ] && [ -s "$HF/config.json" ] || { echo "need $CK, $F16 and $HF (qad_rerun.sh $RC select)"; exit 1; }
export PYTHONPATH=$REPO CUDA_VISIBLE_DEVICES="" WANDB_MODE=disabled OMP_NUM_THREADS=${OMP_NUM_THREADS:-12}
NICE=(nice -n 10)
[ -s "${G%.gguf}.export.json" ] || { "${NICE[@]}" "$PY" -W ignore -m omk_qad.train --phase export --mode qad \
  --model "$W/models/Qwen3.5-4B" --layout "$LAY" --cache "$W/cache" --device cpu --llama-cpp "$LC" \
  --ternary-method top:86 --grid-table r15s16 --load "$CK" --ternary-type KTQ3_0 --gguf "$G" --out "$O/export_out" \
  > "$O/export_ktq3.log" 2>&1 || { rm -f "$G"; echo "export failed: $O/export_ktq3.log"; exit 1; }; }
RECIP=(); [ "${UNFOLD_RECIP:-1}" = 1 ] && RECIP=(--unfold-recip)
"${NICE[@]}" "$PY" -W ignore "$REPO/omk_qad/recipes/ktq3/ktq3_ref_check.py" --gguf "$G" --layout "$LAY" --hf "$HF" \
  --ref-gguf "$F16" "${RECIP[@]}" --llama-cpp "$LC" --out "$O/ref_check.json" > "$O/ref_check.log" 2>&1 \
  || { tail -3 "$O/ref_check.log"; exit 1; }
tail -1 "$O/ref_check.log"
(cd "$(dirname "$G")" && sha256sum "$(basename "$G")") > "$O/SHA256SUMS"
(cd "$O" && sha256sum ref_check.json) >> "$O/SHA256SUMS"
cat "$O/SHA256SUMS"
