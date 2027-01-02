#!/bin/bash
# bm-935 (2027-01-02, owner 14:15 "yes"; council csl-2027-01-02-1410-8b7a design X1 step 0): the decisive zero-training
# measurement. Exact K-FAC local search (kfac_round --polish, batched CUDA kernels) of the POLISHED seeds
# (seeds_run9_polish, single-move certified for count-keeping moves) with the group's trit COUNT searched too
# (--polish-free-count: DROP a non-zero / ADD a ±1, plus flip / swap / scale), under the same BF16-input factors.
# --ternary-method opt serves a latent of any count (its prefix rule keeps exactly the ±d entries); the script's
# re-encode check (KFACR_FAIL polish ...) proves every saved latent serves its searched trits bit for bit.
#
#   OMK=/mnt/sdc/omk-model-optimizer/code/omk-<commit> [GPU=0] [LAYERS=0-39] [TAG=a] bash bs2_joint_search.sh
#
# Outputs: $V/seeds_run9_joint (~46 GB, per-layer done markers), $P/joint.$TAG.{json,log}.
# Drain: echo drain > $P/joint.control ; resume = rerun (layers with a done marker are skipped).
# Two GPUs: LAYERS=0-19 GPU=0 TAG=a and LAYERS=20-39 GPU=1 TAG=b (same --save-latents dir, same identity).
# Gate (M1, measured afterwards by the per-layer local test with TMETHOD=opt): local error < the polished seed's at
# >= 30/40 layers with >= 3 % of trits changed; no improving move at all = the seed is a joint optimum.
set -u
OMK=${OMK:?OMK code dir}
GPU=${GPU:-0}
Q=/mnt/sdc/ml/qwen4; V=$Q/ternary_v2; P=$V/jointsearch; PY=/mnt/sdc/envs/omk-modelopt-q4/bin/python
mkdir -p "$P"
cd "$OMK" || exit 1
env PYTHONPATH="$OMK" CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU" TMPDIR=/mnt/sdc/envs/tmp \
    XDG_CACHE_HOME=/mnt/sdc/envs/xdg_cache HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 \
  "$PY" -W ignore -m omk_qad.kfac_round --factors "$V/kfac_run9/hf/run9/factors" --base-hf "$Q/release/Qwen4-27B-A3B-Coder" \
    --imatrix "$V/cache_run9/imatrix.gguf" --imatrix-folded "$V/cache_run9/imatrix.folded.pt" \
    --qtype PTQ1_0 --stems qwen_routed --ternary-layout "$V/layout/layout_v2_experts_ptq1_mtp.pt" --method gptq \
    --ternary-method opt --score-latents "$V/seeds_run9_polish" --polish 8000 --polish-cand 512 --polish-free-count \
    --save-latents "$V/seeds_run9_joint" \
    --layers "${LAYERS:-0-39}" --report "$P/joint.${TAG:-a}.json" --control "$P/joint.control" \
    --device cuda:0 >> "$P/joint.${TAG:-a}.log" 2>&1
rc=$?
echo "JOINT_RC $rc" >> "$P/joint.${TAG:-a}.log"
exit $rc
