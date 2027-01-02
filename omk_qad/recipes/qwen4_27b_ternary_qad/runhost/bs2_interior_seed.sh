#!/bin/bash
# bm-935 (2027-01-02, owner 15:06 "go 1"): the interior-position seed. The polished seeds (seeds_run9_polish) are stored
# as trits x scale -- every weight exactly 0 or ±d, a full d from the point where its trit changes, so a QAD step
# (~0.002-0.005 d) can only reshuffle ties (measured: diag935/seed_margin.py, A16 update_ratio). kfac_round
# --score-latents + --interior-from keeps every expert's payload byte for byte (checked per expert) and stores each
# weight at its continuous position from the K-FAC W_adj latents the trits were searched from (seeds_run9, HF
# Qwen4-27B-A3B-Coder-Ternary-QAD-assets run9/seeds_run9), moved trits --interior-margin d inside the boundary.
#
#   OMK=/mnt/sdc/omk-model-optimizer/code/omk-<commit> [GPU=0] [LAYERS=0-39] [TAG=a] bash bs2_interior_seed.sh
#
# Outputs: $V/seeds_run9_interior (~46 GB, per-layer done markers), $P/interior.$TAG.{json,log} (KFACR_INTERIOR lines:
# groups kept as t x d, share of weights still at 0 / ±d); smoke: SAVE=<scratch> EXPERTS=4 LAYERS=20. Drain: echo drain > $P/interior.control; rerun resumes.
set -u
OMK=${OMK:?OMK code dir}
GPU=${GPU:-0}
Q=/mnt/sdc/ml/qwen4; V=$Q/ternary_v2; P=$V/interiorseed; PY=/mnt/sdc/envs/omk-modelopt-q4/bin/python
POS=${POS:-$V/hf_assets/run9/seeds_run9}
mkdir -p "$P"
cd "$OMK" || exit 1
env PYTHONPATH="$OMK" CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU" TMPDIR=/mnt/sdc/envs/tmp \
    XDG_CACHE_HOME=/mnt/sdc/envs/xdg_cache HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 \
  "$PY" -W ignore -m omk_qad.kfac_round --factors "$V/kfac_run9/hf/run9/factors" --base-hf "$Q/release/Qwen4-27B-A3B-Coder" \
    --imatrix "$V/cache_run9/imatrix.gguf" --imatrix-folded "$V/cache_run9/imatrix.folded.pt" \
    --qtype PTQ1_0 --stems qwen_routed --ternary-layout "$V/layout/layout_v2_experts_ptq1_mtp.pt" --method gptq \
    --ternary-method top:86 --score-latents "$V/seeds_run9_polish" --interior-from "$POS" \
    --interior-margin "${MARGIN:-0.05}" --save-latents "${SAVE:-$V/seeds_run9_interior}" ${EXPERTS:+--experts $EXPERTS} \
    --layers "${LAYERS:-0-39}" --report "$P/interior.${TAG:-a}.json" --control "$P/interior.control" \
    --device cuda:0 >> "$P/interior.${TAG:-a}.log" 2>&1
rc=$?
echo "INTERIOR_RC $rc" >> "$P/interior.${TAG:-a}.log"
exit $rc
