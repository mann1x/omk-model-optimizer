#!/bin/bash
# bm-934 KTQ3 recipes (owner 2026-12-21 20:37 CET "ok to 1 to 4", step 3): K-FAC seed of the 4B on the r15s16 grid
# (r15 levels, fp16 per 256 x 3-bit per 16), recipes C1 (layout_ptq1: tied embedding Q6_K, every other matrix KTQ3)
# and C2 (embedding Q5_K; ffn_down, attn_v, attn_output Q4_K in class `protected`; the rest KTQ3). GPTQ is per tensor
# on BF16 K-FAC factors, so C2's KTQ3 tensors are C1's seed files minus the protected stems (linked, not re-rounded).
# Each untrained seed is exported as served values (protected tensors through the llama encoder of their type) to an
# F16 GGUF and measured with kld_compare.sh. Log $W/insp/kld/recipe_seeds.log (RS_* lines). Resumable by artifact.
W=/srv/dev-disk-by-uuid-f8b1803e-334f-4f4b-af3b-f802bb6883c5/backup_models/ktq3_4b; O=$W/insp/kld; E=$W/insp/seed_export
OMK=$(cd "$(dirname "$0")/../../.." && pwd); D=$OMK/omk_qad/recipes/ktq3; L=$O/recipe_seeds.log; mkdir -p "$O" "$E"
PY=/root/anaconda3/envs/omk-modelopt-q4/bin/python; EPY=/root/anaconda3/envs/omnimergekit/bin/python; LC=/opt/llama.cpp
K=$W/kfac; FACT=$K/factors_mlp_attn_w512_s1024; BASE=$W/gguf/Qwen3.5-4B-BF16.gguf; CACHE=$W/cache
GPU_ENV=(CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_HOME=/usr/local/cuda-12.6
         PATH=/usr/local/cuda-12.6/bin:$PATH PYTHONPATH=$OMK OMP_NUM_THREADS=12 MKL_NUM_THREADS=12
         TOKENIZERS_PARALLELISM=false WANDB_MODE=offline)
say(){ echo "[$(date -u +%FT%TZ)] $*" >> "$L"; }
claim(){  # $1 perf|no-perf, $2 why
  local out; out=$(timeout 21600 claude-hooks-res wait solidpc/gpu0:exclusive -r "$2" --ttl 3h "--$1" 2>&1) \
    || { say "RS_FAIL claim: $(echo "$out" | tail -1)"; exit 1; }
  CID=$(echo "$out" | grep -oE '[0-9a-f]{12}' | head -1); say "RS_CLAIM $CID ($1)"
}
release(){ [ -n "${CID:-}" ] && claude-hooks-res release "$CID" > /dev/null 2>&1 && say "RS_RELEASED $CID"; CID=""; }
trap release EXIT
say "RS_START tree $(cat "$OMK/COMMIT" 2>/dev/null)"
cd "$W" || exit 1
L1=$W/layout/layout_ptq1.pt; L2=$W/layout/layout_c2.pt
[ -s "$L2" ] || "$PY" -I "$D/recipe_layout.py" "$L1" "$L2" 'token_embd\.weight$=Q5_K' \
  '\.ffn_down\.weight$=Q4_K' '\.attn_v\.weight$=Q4_K' '\.attn_output\.weight$=Q4_K' >> "$L" 2>&1 || { say "RS_FAIL layout"; exit 1; }
S1=$W/seeds/r15s16_c1; S2=$W/seeds/r15s16_c2
if [ ! -s "$S1.report.json" ]; then
  claim no-perf "bm-934 KTQ3 r15s16 K-FAC seed of the 4B (~35 min)"
  env "${GPU_ENV[@]}" "$PY" -W ignore -m omk_qad.kfac_round --factors "$FACT" --base "$BASE" --imatrix "$CACHE/imatrix.gguf" \
    --qtype R15S16 --stems dense_attn --ternary-layout "$L1" --imatrix-folded "$CACHE/imatrix.folded.pt" --method gptq \
    --ste 40 --lr 0.01 --save-latents "$S1" --report "$S1.report.json.partial" --control "$S1.control" --device cuda:0 \
    --llama-cpp "$LC" >> "$O/seed_r15s16_c1.log" 2>&1 && mv "$S1.report.json.partial" "$S1.report.json" \
    || { say "RS_FAIL seed C1 (log $O/seed_r15s16_c1.log)"; exit 1; }
  say "RS_SEED C1 $(ls "$S1"/layer_*.pt | wc -l) files; $(grep KFACR_DONE "$O/seed_r15s16_c1.log" | tail -1 | cut -c1-120)"
fi
if [ ! -d "$S2" ]; then
  mkdir -p "$S2.partial"
  for f in "$S1"/layer_*.pt; do case $f in *.ffn_down.pt|*.attn_v.pt|*.attn_output.pt) continue;; esac; ln -s "$f" "$S2.partial/"; done
  mv "$S2.partial" "$S2"; say "RS_SEED C2 $(ls "$S2" | wc -l) files linked from C1 (protected stems dropped)"
fi
for rc in c1 c2; do
  g=$W/gguf/Qwen3.5-4B-r15s16-$rc-seed-F16.gguf; [ -s "$g" ] && continue
  lay=$L1; sd=$S1; [ $rc = c2 ] && { lay=$L2; sd=$S2; }
  [ -n "${CID:-}" ] || claim no-perf "bm-934 KTQ3 r15s16 seed exports (~15 min)"
  env "${GPU_ENV[@]}" "$PY" -W ignore -m omk_qad.train --phase export --mode qad --model "$W/models/Qwen3.5-4B" \
    --layout "$lay" --cache "$CACHE" --device cuda:0 --llama-cpp "$LC" --ternary-method top:86 --grid-table r15s16 \
    --init-latents "$sd" --out-hf "$E/r15s16_${rc}_hf.partial" --out-hf-dtype fp32 --out "$E/r15s16_$rc" \
    >> "$O/export_r15s16_$rc.log" 2>&1 || { say "RS_FAIL export $rc (log $O/export_r15s16_$rc.log)"; exit 1; }
  rm -rf "$E/r15s16_${rc}_hf"; mv "$E/r15s16_${rc}_hf.partial" "$E/r15s16_${rc}_hf"
  nice -n 10 "$EPY" "$LC/convert_hf_to_gguf.py" "$E/r15s16_${rc}_hf" --outtype f16 --outfile "$g.partial" \
    >> "$O/export_r15s16_$rc.log" 2>&1 && mv "$g.partial" "$g" || { say "RS_FAIL gguf $rc"; exit 1; }
  say "RS_GGUF $g $(grep -a -m1 EXPORT_DENSE "$O/export_r15s16_$rc.log" | cut -c1-200)"
done
release
claim perf "bm-934 KTQ3 r15s16 C1/C2 seed llama KLD (~10 min)"
bash "$D/kld_compare.sh" "r15s16-c1-seed-F16 r15s16-c2-seed-F16" >> "$L" 2>&1
say "RS_DONE"
