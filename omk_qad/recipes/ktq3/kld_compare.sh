#!/bin/bash
# bm-934 KTQ3 investigation (owner 2026-12-21 19:06 CET "investigate why this poor results"): llama.cpp KL divergence of
# every 4B cohort GGUF against the BF16 GGUF on the same held-out text (corpus_v1/eval_code.jsonl, the model's own
# no-think code answers), so the QAD arms' served GGUFs are measured on the same scale as Q3_K_M/Q4_K_M.
# Usage: kld_compare.sh [variants...]   (needs the solidpc 3090; claim solidpc/gpu0 first)
set -u
W=${W:-/srv/dev-disk-by-uuid-f8b1803e-334f-4f4b-af3b-f802bb6883c5/backup_models/ktq3_4b}; O=$W/insp/kld; mkdir -p "$O"
LC=/opt/llama.cpp/build/bin; G=$W/gguf; CHUNKS=${CHUNKS:-48}; CTX=${CTX:-2048}
export CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID
[ -s "$O/eval_code.txt" ] || python3 -I -c "
import json,sys
with open(sys.argv[1]) as f, open(sys.argv[2],'w') as o:
    for l in f: o.write(json.loads(l)['text']+'\n\n')" "$W/data/corpus_v1/eval_code.jsonl" "$O/eval_code.txt"
if [ ! -s "$O/bf16.kld" ]; then
  "$LC/llama-perplexity" -m "$G/Qwen3.5-4B-BF16.gguf" -f "$O/eval_code.txt" -c "$CTX" --chunks "$CHUNKS" -ngl 99 \
    --kl-divergence-base "$O/bf16.kld.partial" > "$O/bf16.log" 2>&1 && mv "$O/bf16.kld.partial" "$O/bf16.kld" || { echo "BASE FAIL"; exit 1; }
fi
for v in "${@:-Q4_K_M Q3_K_M r15-qad-F16 ptq1-qad-F16}"; do
  for x in $v; do
    m="$G/Qwen3.5-4B-$x.gguf"; case $x in */*) m=$x; x=$(basename "$x" .gguf);; esac
    "$LC/llama-perplexity" -m "$m" -c "$CTX" --chunks "$CHUNKS" -ngl 99 \
      --kl-divergence-base "$O/bf16.kld" --kl-divergence > "$O/$x.log" 2>&1
    echo "== $x: $(grep -E '^Mean +KLD|^Same top p|^Mean +PPL\(Q\)' "$O/$x.log" | tr -s ' ' | tr '\n' ' ')"
  done
done
