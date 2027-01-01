#!/bin/bash
# bm-935 (2027-01-01) seed proof on bs2: exact local search (kfac_round --polish, the batched CUDA kernels of
# omk_qad.kfac_polish_cuda) of the plain K-FAC seeds (seeds_run9) under the BF16 K-FAC quadratic, every routed stem
# (gate / up / down) of every layer. No rounding: --score-latents re-encodes the seeds, --polish searches them until
# no single flip / swap / scale move lowers an expert's loss by more than --polish-tol x L (the certificate), and
# --save-latents writes the polished seeds (identity records the polish and the seeds it started from).
#
#   OMK=/mnt/sdc/omk-model-optimizer/code/omk-<commit> [GPU=0] [LAYERS=0-39] [TAG=a] bash bs2_seed_polish.sh
#
# Outputs: $V/seeds_run9_polish (~46 GB, per-layer done markers), $P/polish_full.$TAG.{json,log}.
# Drain: echo drain > $P/polish_full.control ; resume = rerun (layers with a done marker are skipped).
# Two GPUs: LAYERS=0-19 GPU=0 TAG=a and LAYERS=20-39 GPU=1 TAG=b (same --save-latents dir, same identity).
# Time: layer 0 = 372 s on an RTX PRO 6000 (192 experts x 3 stems) -> ~4 h for 40 layers on one GPU.
set -u
OMK=${OMK:?OMK code dir}
GPU=${GPU:-0}
Q=/mnt/sdc/ml/qwen4; V=$Q/ternary_v2; P=$V/seedproof; PY=/mnt/sdc/envs/omk-modelopt-q4/bin/python
mkdir -p "$P"
cd "$OMK" || exit 1
env PYTHONPATH="$OMK" CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU" TMPDIR=/mnt/sdc/envs/tmp \
    XDG_CACHE_HOME=/mnt/sdc/envs/xdg_cache HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 \
  "$PY" -W ignore -m omk_qad.kfac_round --factors "$V/kfac_run9/hf/run9/factors" --base-hf "$Q/release/Qwen4-27B-A3B-Coder" \
    --imatrix "$V/cache_run9/imatrix.gguf" --imatrix-folded "$V/cache_run9/imatrix.folded.pt" \
    --qtype PTQ1_0 --stems qwen_routed --ternary-layout "$V/layout/layout_v2_experts_ptq1_mtp.pt" --method gptq \
    --score-latents "$V/seeds_run9" --polish 8000 --polish-cand 512 --save-latents "$V/seeds_run9_polish" \
    --layers "${LAYERS:-0-39}" --report "$P/polish_full.${TAG:-a}.json" --control "$P/polish_full.control" \
    --device cuda:0 >> "$P/polish_full.${TAG:-a}.log" 2>&1
rc=$?
echo "POLISH_RC $rc" >> "$P/polish_full.${TAG:-a}.log"
exit $rc
