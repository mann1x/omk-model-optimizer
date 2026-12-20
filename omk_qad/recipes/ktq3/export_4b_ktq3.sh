#!/usr/bin/env bash
# bm-934: the KTQ3_0 GGUF for opencoti's runtime gate (op-476) + its reference, CPU only (no GPU).
#
#   export_4b_ktq3.sh OUT_DIR
#
# Model: Qwen3.5-4B with the r15 arm's K-FAC seed latents (ktq3_4b/seeds/r15: GPTQ + STE in the folded basis on the
# r15 grid, the step-0 student of the r15 QAD arm), served with the cache imatrix as that arm's training serves it.
#   1. KTQ3_0 GGUF   omk_qad.train --phase export --grid-table r15 --ternary-type KTQ3_0 (ternary targets at KTQ3_0,
#                    the rest at the layout's types, prism.hadamard KVs); the export verifies every tensor read back
#                    through the numpy codec.
#   2. dense ref     the same student, --out-hf (served weights, model basis, fp32) -> F32 GGUF (stock converter).
#   3. check         ktq3_ref_check.py: every KTQ3_0 tensor of (1), numpy-decoded and unfolded, == the tensor of (2).
#   4. reference     stock llama-perplexity on the F32 GGUF (CPU): wikitext-2 test PPL + --kl-divergence-base logits,
#                    the target opencoti's KTQ3_0 kernels must reproduce.
set -euo pipefail
O=${1:?OUT_DIR}
W=${K4B_W:-/srv/dev-disk-by-uuid-f8b1803e-334f-4f4b-af3b-f802bb6883c5/backup_models/ktq3_4b}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
PY=${PY:-/root/anaconda3/envs/omk-modelopt-q4/bin/python}
EPY=${EPY:-/root/anaconda3/envs/omnimergekit/bin/python}
LC=${LC:-/opt/llama.cpp}
CHUNKS=${CHUNKS:-16}
NICE=(nice -n 10)
mkdir -p "$O"
export PYTHONPATH=$REPO CUDA_VISIBLE_DEVICES="" WANDB_MODE=disabled
COMMON=(--mode qad --model "$W/models/Qwen3.5-4B" --layout "$W/layout/layout_ptq1.pt" --cache "$W/cache"
        --device cpu --llama-cpp "$LC" --ternary-method top:86 --init-latents "$W/seeds/r15" --grid-table r15
        --imatrix "$W/cache/imatrix.pt" --latent-dtype fp16)
G=$O/Qwen3.5-4B-r15seed-KTQ3_0.gguf
[ -s "$G" ] || "${NICE[@]}" "$PY" -W ignore -m omk_qad.train --phase export "${COMMON[@]}" --ternary-type KTQ3_0 \
  --gguf "$G" 2>&1 | tee "$O/export_ktq3.log"
[ -s "$O/hf/config.json" ] || "${NICE[@]}" "$PY" -W ignore -m omk_qad.train --phase export "${COMMON[@]}" \
  --out-hf "$O/hf" --out-hf-dtype fp32 2>&1 | tee "$O/export_hf.log"
R=$O/Qwen3.5-4B-r15seed-dense-F32.gguf
[ -s "$R" ] || "${NICE[@]}" "$EPY" "$LC/convert_hf_to_gguf.py" "$O/hf" --outtype f32 --outfile "$R" 2>&1 \
  | tail -5 | tee "$O/convert.log"
"${NICE[@]}" "$PY" -W ignore "$REPO/omk_qad/recipes/ktq3/ktq3_ref_check.py" --gguf "$G" --hf "$O/hf" \
  --layout "$W/layout/layout_ptq1.pt" --out "$O/ref_check.json" 2>&1 | tee "$O/ref_check.log"
T=$O/wiki.test.raw
[ -s "$T" ] || "$EPY" -c "import datasets,sys; d=datasets.load_dataset('wikitext','wikitext-2-raw-v1',split='test'); \
open(sys.argv[1],'w').write(''.join(d['text']))" "$T"
"${NICE[@]}" "$LC/build/bin/llama-perplexity" -m "$R" -f "$T" -c 512 --chunks "$CHUNKS" -ngl 0 -t 8 \
  --kl-divergence-base "$O/ref_logits_wiki2_c512_x$CHUNKS.kld" 2>&1 | tee "$O/ppl_ref.log" | grep -E "Final|estimated PPL|\[1\]"
sha256sum "$G" "$R" "$O/ref_logits_wiki2_c512_x$CHUNKS.kld" > "$O/SHA256SUMS"
