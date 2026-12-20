#!/bin/bash
# bm-934: the fused r15 grid-quant kernel (omk_qad/kernels/ktq3, r15_fused) on bs2's RTX PRO 6000 Blackwell (sm_120).
# ONE GPU, a few minutes; run only in a window where that GPU is free (stage B holds both until it ends).
#   bs2_r15_bench.sh [GPU]      default GPU 1 (bs2 policy: GPU1 is ours). Writes $OUT/{tests,bench,sweep}.{log,json}
# Steps: (1) build the extension for sm_120 (CUDA 12.8) -- first use JIT-compiles, ~1 min;
#        (2) the r15 CUDA tests except the tiny-model export round trip (validity, determinism, per-group error vs
#            torch on random data + seed layers 0-1);
#        (3) r15-bench: kernel seconds per pass over the 176 4B seed latents, lanes per group 4 / 8 / 16, plain +
#            weighted, (q, d) and values, with % of the memory floor (measured streaming-read bandwidth);
#        (4) r15 sweep: torch path vs fused, seconds + error statistics (the 3090 table of docs/formats/ktq3_0.md 7).
# Seeds: the 4B r15 arm's K-FAC seed latents (6.2 GB), copied once from solidpc:
#   rsync -a solidpc:/srv/dev-disk-by-uuid-f8b1803e-334f-4f4b-af3b-f802bb6883c5/backup_models/ktq3_4b/seeds/r15/ \
#         /mnt/sdc/ml/ktq3/seeds_r15/
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
OMK=${OMK:-$(cd "$HERE/../../.." && pwd)}
PY=${PY:-/mnt/sdc/envs/omk-modelopt-q4/bin/python}
SEEDS=${KTQ3_SEEDS:-/mnt/sdc/ml/ktq3/seeds_r15}
OUT=${KTQ3_BENCH_OUT:-/mnt/sdc/ml/ktq3/r15_bench_$(date -u +%Y%m%dT%H%M%SZ)}
GPU=${1:-1}
if ! ls "$SEEDS"/*.pt > /dev/null 2>&1; then echo "no seed latents in $SEEDS (see the rsync line in $0)"; exit 2; fi
mkdir -p "$OUT"
export CUDA_VISIBLE_DEVICES=$GPU CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_HOME=/usr/local/cuda-12.8 TORCH_CUDA_ARCH_LIST=12.0
export PATH=/usr/local/cuda-12.8/bin:$PATH PYTHONPATH=$OMK OMK_KTQ3_SEEDS=$SEEDS WANDB_MODE=disabled HF_HUB_OFFLINE=1
export TMPDIR=/mnt/sdc/envs/tmp XDG_CACHE_HOME=/mnt/sdc/envs/xdg_cache
cd "$OMK" || exit 2
echo "code $(cat COMMIT 2>/dev/null || git rev-parse --short HEAD 2>/dev/null) GPU $GPU seeds $SEEDS out $OUT"
nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader -i "$GPU"
"$PY" -m pytest -c /dev/null -p no:cacheprovider -q omk_qad/tests/test_ktq3_cuda.py -k "not export" \
    > "$OUT/tests.log" 2>&1
tail -n 1 "$OUT/tests.log"
"$PY" -W ignore -m omk_qad.ktq3_cuda r15-bench --seeds "$SEEDS" --lpg 4,8,16 --json "$OUT/bench.json" \
    > "$OUT/bench.log" 2>&1 || { tail -n 20 "$OUT/bench.log"; exit 1; }
"$PY" -W ignore -m omk_qad.ktq3_cuda r15 --seeds "$SEEDS" --json "$OUT/sweep.json" > "$OUT/sweep.log" 2>&1 \
    || { tail -n 20 "$OUT/sweep.log"; exit 1; }
"$PY" - "$OUT" <<'EOF'
import json, sys
o = sys.argv[1]
b, s = json.load(open(f"{o}/bench.json")), json.load(open(f"{o}/sweep.json"))
print(f"{b['device']}  read roofline {b['read_roofline_gbs']} GB/s  {b['weights'] / 1e9:.2f} G weights")
for k, v in b["configs"].items():
    print(f"  {k:24s} {v['s']:8.4f} s  {v['gw_s']:7.1f} Gw/s  {v['pct_of_floor_speed']:5.1f} % of floor")
print("sweep (s):", s["seconds"])
for k, c in s["compare"].items():
    print(f"  {k}: ok {100 * c['ok_frac']:.5f} %  total ratio {c['total_ratio']:.12f}")
EOF
echo "results: $OUT"
