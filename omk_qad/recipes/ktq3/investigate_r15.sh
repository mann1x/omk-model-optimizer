#!/bin/bash
# bm-934 (owner 2026-12-21 19:06 CET: KTQ3 r15 HE+ 0.476 vs Q3_K_M 0.799 "something is really really wrong"):
# claim the solidpc 3090 (measurement), build class-swap variants of the r15 F16 GGUF (token_embd = tied lm_head,
# attention, linear attention, MLP put back to BF16 values) and measure llama.cpp KLD vs BF16 for the cohort + swaps.
# Log: $W/insp/kld/investigate.log
W=/srv/dev-disk-by-uuid-f8b1803e-334f-4f4b-af3b-f802bb6883c5/backup_models/ktq3_4b; O=$W/insp/kld; S=$W/insp/swap; mkdir -p "$O" "$S"
D=$(cd "$(dirname "$0")" && pwd); PY=/root/anaconda3/envs/omnimergekit/bin/python; L=$O/investigate.log
say(){ echo "[$(date -u +%FT%TZ)] $*" >> "$L"; }
say "INV_START tree $(cat "$D/../../../COMMIT" 2>/dev/null)"
out=$(timeout 21600 claude-hooks-res wait solidpc/gpu0:exclusive -r "bm-934 KTQ3 r15 investigation: llama KLD of 4B GGUFs + class-swap variants (~1 h)" --ttl 3h --perf 2>&1) \
  || { say "INV_FAIL claim: $(echo "$out" | tail -1)"; exit 1; }
CID=$(echo "$out" | grep -oE '[0-9a-f]{12}' | head -1); say "INV_CLAIM $CID"
trap 'claude-hooks-res release "$CID" > /dev/null 2>&1; say "INV_RELEASED $CID"' EXIT
R=$W/gguf/Qwen3.5-4B-r15-qad-F16.gguf; B=$W/gguf/Qwen3.5-4B-BF16.gguf
declare -A SW=([r15_emb]='^token_embd\.weight$'
               [r15_emb_attn]='^token_embd\.weight$ \.attn_(q|k|v|output|qkv|gate)\.weight$'
               [r15_emb_ssm]='^token_embd\.weight$ \.ssm_(out|alpha|beta)\.weight$'
               [r15_emb_mlp]='^token_embd\.weight$ \.ffn_(gate|up|down)\.weight$')
for k in r15_emb r15_emb_attn r15_emb_ssm r15_emb_mlp; do
  [ -s "$S/$k.gguf" ] || { read -r -a pats <<< "${SW[$k]}"; "$PY" -I "$D/swap_from_bf16.py" "$R" "$B" "$S/$k.gguf" "${pats[@]}" >> "$L" 2>&1 || { say "INV_FAIL swap $k"; exit 1; }; }
done
bash "$D/kld_compare.sh" "Q4_K_M Q3_K_M r15-qad-F16 ptq1-qad-F16 $S/r15_emb.gguf $S/r15_emb_attn.gguf $S/r15_emb_ssm.gguf $S/r15_emb_mlp.gguf" >> "$L" 2>&1
say "INV_DONE"
