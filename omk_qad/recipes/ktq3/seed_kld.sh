#!/bin/bash
# bm-934 KTQ3 investigation (agent finding 2026-12-21: the r15 QAD made code/tech/general KL WORSE than its K-FAC seed):
# export the UNTRAINED K-FAC seeds (r15, ptq1) as F16 GGUFs exactly like the chain's EXPORT stage (no --load, the seed
# itself via --init-latents), then llama KLD vs BF16 with kld_compare.sh. Claims the solidpc 3090 (measurement).
# Log: $W/insp/kld/seed_kld.log
W=/srv/dev-disk-by-uuid-f8b1803e-334f-4f4b-af3b-f802bb6883c5/backup_models/ktq3_4b; O=$W/insp/kld; E=$W/insp/seed_export; mkdir -p "$O" "$E"
OMK=$(cd "$(dirname "$0")/../../.." && pwd); D=$OMK/omk_qad/recipes/ktq3; L=$O/seed_kld.log
PY=/root/anaconda3/envs/omk-modelopt-q4/bin/python; EPY=/root/anaconda3/envs/omnimergekit/bin/python; LC=/opt/llama.cpp
GPU_ENV=(CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_HOME=/usr/local/cuda-12.6
         PATH=/usr/local/cuda-12.6/bin:$PATH PYTHONPATH=$OMK OMP_NUM_THREADS=12 MKL_NUM_THREADS=12
         TOKENIZERS_PARALLELISM=false WANDB_MODE=offline)
say(){ echo "[$(date -u +%FT%TZ)] $*" >> "$L"; }
say "SK_START tree $(cat "$OMK/COMMIT" 2>/dev/null)"
out=$(timeout 21600 claude-hooks-res wait solidpc/gpu0:exclusive -r "bm-934 KTQ3 seed KLD: export 2 untrained seeds + llama KLD (~40 min)" --ttl 2h --perf 2>&1) \
  || { say "SK_FAIL claim: $(echo "$out" | tail -1)"; exit 1; }
CID=$(echo "$out" | grep -oE '[0-9a-f]{12}' | head -1); say "SK_CLAIM $CID"
trap 'claude-hooks-res release "$CID" > /dev/null 2>&1; say "SK_RELEASED $CID"' EXIT
cd "$W" || exit 1
for arm in r15 ptq1; do
  g=$W/gguf/Qwen3.5-4B-$arm-seed-F16.gguf; [ -s "$g" ] && continue
  extra=(); [ "$arm" = r15 ] && extra=(--grid-table r15)
  env "${GPU_ENV[@]}" "$PY" -W ignore -m omk_qad.train --phase export --mode qad --model "$W/models/Qwen3.5-4B" \
    --layout "$W/layout/layout_ptq1.pt" --cache "$W/cache" --device cuda:0 --llama-cpp "$LC" --ternary-method top:86 \
    --init-latents "$W/seeds/$arm" --out-hf "$E/${arm}_hf.partial" --out-hf-dtype fp32 --out "$E/$arm" "${extra[@]}" >> "$L" 2>&1 \
    || { say "SK_FAIL export $arm"; exit 1; }
  rm -rf "$E/${arm}_hf"; mv "$E/${arm}_hf.partial" "$E/${arm}_hf"
  nice -n 10 "$EPY" "$LC/convert_hf_to_gguf.py" "$E/${arm}_hf" --outtype f16 --outfile "$g.partial" >> "$L" 2>&1 \
    && mv "$g.partial" "$g" || { say "SK_FAIL gguf $arm"; exit 1; }
  say "SK_GGUF $g"
done
bash "$D/kld_compare.sh" "r15-seed-F16 ptq1-seed-F16" >> "$L" 2>&1
say "SK_DONE"
