#!/usr/bin/env bash
# bm-934: the small KTQ3_0 v2 (r15s16) GGUF for opencoti's runtime gate (op-476) + its dense reference, CPU only.
#
#   handoff_tiny_ktq3.sh OUT_DIR
#
# Source: the tiny qwen35 student of tests/test_ktq3_codec_cpu.py::test_grid_r15s16_student_exports_ktq3_0_gguf (run
# that test first: it trains 2 steps on --grid-table r15s16 and leaves the checkpoint in $OMK_QAD_WORK/qad/run_tied_ktq3v2).
# (v1, the retired r15 54 B block, was handed off from run_tied_ktq3 / --grid-table r15: docs/formats/ktq3_0_r15_retired.md.)
#   1. KTQ3_0 GGUF  copy of the test's export (26 KTQ3_0 tensors incl. the tied token_embd, prism.hadamard KVs)
#   2. dense ref    --out-hf (served weights, model basis, fp32) of the same checkpoint -> F32 GGUF (stock converter)
#   3. check        ktq3_ref_check.py: KTQ3_0 tensors numpy-decoded + unfolded == the dense tensors
#   4. reference    stock llama-perplexity on the F32 GGUF: wikitext-2 PPL + --kl-divergence-base logits
set -euo pipefail
O=${1:?OUT_DIR}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
WORK=${OMK_QAD_WORK:-/srv/dev-disk-by-uuid-f8b1803e-334f-4f4b-af3b-f802bb6883c5/backup_models/omk_qad_work/pytest}/qad
PY=${PY:-/root/anaconda3/envs/omk-modelopt-q4/bin/python}
EPY=${EPY:-/root/anaconda3/envs/omnimergekit/bin/python}
LC=${LC:-/opt/llama.cpp}
CHUNKS=${CHUNKS:-8}
NICE=(nice -n 10)
export PYTHONPATH=$REPO CUDA_VISIBLE_DEVICES="" WANDB_MODE=disabled OMP_NUM_THREADS=4
mkdir -p "$O"
G=$O/tiny-qwen35-r15s16-KTQ3_0.gguf
cp "$WORK/tied_ktq3_0_v2.gguf" "$G"
cp "$WORK/tied_ktq3_0_v2.export.json" "$O/tiny-qwen35-r15s16-KTQ3_0.export.json"
[ -s "$O/hf/config.json" ] || "${NICE[@]}" "$PY" -W ignore -m omk_qad.train --phase export --mode qad \
  --model "$WORK/tiny_dense_tied_sharp" --layout "$WORK/layout_tied_ktq3.pt" --device cpu --grid-table r15s16 \
  --load "$WORK/run_tied_ktq3v2/stage1/final.pt" --out-hf "$O/hf" --out-hf-dtype fp32 --latent-dtype fp16 \
  --latent-min 65536 2>&1 | tail -5 | tee "$O/export_hf.log"
R=$O/tiny-qwen35-r15s16-dense-F32.gguf
[ -s "$R" ] || "${NICE[@]}" "$EPY" "$LC/convert_hf_to_gguf.py" "$O/hf" --outtype f32 --outfile "$R" 2>&1 \
  | tail -3 | tee "$O/convert.log"
"${NICE[@]}" "$PY" -W ignore "$REPO/omk_qad/recipes/ktq3/ktq3_ref_check.py" --gguf "$G" --hf "$O/hf" \
  --ref-gguf "$R" --layout "$WORK/layout_tied_ktq3.pt" --out "$O/ref_check.json" 2>&1 | tail -3 | tee "$O/ref_check.log"
T=$O/wiki.test.raw
[ -s "$T" ] || "$EPY" -c "import datasets,sys; d=datasets.load_dataset('wikitext','wikitext-2-raw-v1',split='test'); \
open(sys.argv[1],'w').write(''.join(d['text']))" "$T"
"${NICE[@]}" "$LC/build/bin/llama-perplexity" -m "$R" -f "$T" -c 512 --chunks "$CHUNKS" -ngl 0 -t 4 \
  --kl-divergence-base "$O/ref_logits_wiki2_c512_x$CHUNKS.kld" > "$O/ppl_ref.log" 2>&1
grep -E "Final estimate" "$O/ppl_ref.log"
(cd "$O" && sha256sum "$(basename "$G")" "$(basename "$R")" "ref_logits_wiki2_c512_x$CHUNKS.kld" > SHA256SUMS)
