#!/bin/bash
# bm-926 v2 (owner 2026-12-18 18:20 CET "Hold and test"): does rounding against the STUDENT's A factors (sequential:
# down_proj's input h from the already-ternary gate/up, x from the quantized layers before) beat the current seeds?
# Two layers (8, 33), one GPU, nothing else touched. Lines SQT_*.
#
#   1. omk_qad.kfac_seqa collect  gu_A + dn_A of layers 8, 33 in the seeded step-0 student ($V/seeds), same 512 windows
#      x 2048 tokens / seed 1 as the BF16 factors ($K/factors; --match-factors checks rows + cache)  -> $K/seqa_test
#   2. merge                      $K/factors with those A (G, n, meta kept)                         -> $K/factors_seqa_test
#   3. round SEQ                  kfac_round on the merged factors (same method as the seeds: GPTQ + STE 40 @ 0.01),
#                                 seeds -> $V/seeds_seqa_test, scored ALSO under the BF16 factors (--score-factors)
#   4. round BF16                 the current method on $K/factors (= what $V/seeds holds for these layers), scored ALSO
#                                 under the student's factors
# Reading: each rounding wins on its own factors by construction. The question is the cross terms: the BF16-factor
# seeds scored under the student's A (the error the served model actually sees at step 0) against the sequential seeds
# there. The deciding number is still end-to-end: if the sequential seeds win clearly on down, collect all 40 layers
# (--keys dn: one pass; gu,dn: ~6 passes) and run the gate's seeded init eval on the full sequential seed set.
#
# usage: bs2_seqa_test.sh GPU            (refuses a GPU with > 1 GiB in use: the chain's gate / stage B)
set -uo pipefail
GPU=${1:?GPU index (0 or 1)}
Q=/mnt/sdc/ml/qwen4; V=$Q/ternary_v2; K=$V/kfac; MODEL=$Q/release/Qwen4-27B-A3B-Coder; CACHE=$V/cache_27b_razor
LAYOUT=$V/layout/layout_v2_experts_ptq1_mtp.pt; SEEDS=$V/seeds; TABLE=$V/ple_table/Qwen4-27B-A3B-Coder.ple_tern.safetensors
LLAMA_CPP=/mnt/sdc/ml/llama.cpp-b12386; PY=/mnt/sdc/envs/omk-modelopt-q4/bin/python
OMK=$(cd "$(dirname "$0")/../../../.." && pwd); L=$V/seqa_test.log; LAYERS=${LAYERS:-8,33}
HOST_ENV=(CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU" TMPDIR=/mnt/sdc/envs/tmp
          XDG_CACHE_HOME=/mnt/sdc/envs/xdg_cache HF_HUB_OFFLINE=1 "PYTHONPATH=$OMK" OMP_NUM_THREADS=8)
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$L"; }
die() { say "SQT_FAIL $*"; exit 1; }
LLAMA_CPP=$(cd "$LLAMA_CPP" && pwd) || die "no llama.cpp at $LLAMA_CPP"
used=$(CUDA_DEVICE_ORDER=PCI_BUS_ID nvidia-smi --id="$GPU" --query-gpu=memory.used --format=csv,noheader,nounits)
[ "${used:-99999}" -lt 1024 ] || die "GPU $GPU has ${used} MiB in use (the chain's gate / stage B?): not sharing it"
n=$(ls "$SEEDS"/layer_*.pt 2>/dev/null | wc -l)
[ "$n" -ge 120 ] && [ -s "$V/kfac_round.b.json" ] || die "seeds incomplete ($n files, kfac_round.b.json $([ -s "$V/kfac_round.b.json" ] && echo ok || echo missing))"
say "SQT_START tree $(cat "$OMK/COMMIT" 2>/dev/null || echo ?) gpu $GPU layers $LAYERS seeds $SEEDS ($n files)"
cd "$OMK" || die "no tree"
env "${HOST_ENV[@]}" "$PY" -W ignore -m omk_qad.kfac_seqa collect --model "$MODEL" --layout "$LAYOUT" --cache "$CACHE" \
  --llama-cpp "$LLAMA_CPP" --imatrix "$CACHE/imatrix.gguf" --ple-table "$TABLE" --init-latents "$SEEDS" \
  --out "$K/seqa_test" --windows 512 --seq 2048 --seed 1 --layers "$LAYERS" --keys gu,dn --match-factors "$K/factors" \
  >> "$L" 2>&1 < /dev/null || die "collect (log $L)"
say "SQT_COLLECTED $K/seqa_test"
if [ ! -s "$K/factors_seqa_test/meta.json" ]; then
  env "${HOST_ENV[@]}" "$PY" -m omk_qad.kfac_seqa merge --base "$K/factors" --seq-a "$K/seqa_test" \
    --out "$K/factors_seqa_test" >> "$L" 2>&1 < /dev/null || die "merge"
fi
say "SQT_MERGED $K/factors_seqa_test"
KR=(--base-hf "$MODEL" --imatrix "$CACHE/imatrix.gguf" --qtype PTQ1_0 --stems qwen_routed --ternary-layout "$LAYOUT"
    --imatrix-folded "$CACHE/imatrix.folded.pt" --method gptq --ste 40 --lr 0.01 --layers "$LAYERS" --device cuda:0)
if [ ! -s "$V/seqa_test.round_seq.json" ]; then
  env "${HOST_ENV[@]}" "$PY" -W ignore -m omk_qad.kfac_round "${KR[@]}" --factors "$K/factors_seqa_test" \
    --score-factors "$K/factors" --save-latents "$V/seeds_seqa_test" --report "$V/seqa_test.round_seq.json" \
    >> "$L" 2>&1 < /dev/null || die "round SEQ"
fi
if [ ! -s "$V/seqa_test.round_bf16.json" ]; then
  env "${HOST_ENV[@]}" "$PY" -W ignore -m omk_qad.kfac_round "${KR[@]}" --factors "$K/factors" \
    --score-factors "$K/factors_seqa_test" --report "$V/seqa_test.round_bf16.json" >> "$L" 2>&1 < /dev/null \
    || die "round BF16"
fi
"$PY" - "$V/seqa_test.round_bf16.json" "$V/seqa_test.round_seq.json" <<'PY' | tee -a "$L"
import json, sys
b, s = (json.load(open(p)) for p in sys.argv[1:3])
print("SQT_TABLE K-FAC error (lower = better); seeds x factors     under BF16 A     under student A")
for st in b["total_by_stem"]:
    bb, bs = b["total_by_stem"][st]["final"]["kfac"], b["under"]["total_by_stem"][st]["final"]["kfac"]
    sb, ss = s["under"]["total_by_stem"][st]["final"]["kfac"], s["total_by_stem"][st]["final"]["kfac"]
    print(f"SQT_ROW {st:15s} BF16-A seeds {bb:.5f} | {bs:.5f}    student-A seeds {sb:.5f} | {ss:.5f}    "
          f"under student A: {ss / max(bs, 1e-30):.3f}x")
bb, bs = b["total"]["final"]["kfac"], b["under"]["total"]["final"]["kfac"]
sb, ss = s["under"]["total"]["final"]["kfac"], s["total"]["final"]["kfac"]
print(f"SQT_ROW {'all':15s} BF16-A seeds {bb:.5f} | {bs:.5f}    student-A seeds {sb:.5f} | {ss:.5f}    "
      f"under student A: {ss / max(bs, 1e-30):.3f}x")
PY
say "SQT_DONE reports $V/seqa_test.round_{bf16,seq}.json, seeds $V/seeds_seqa_test"
