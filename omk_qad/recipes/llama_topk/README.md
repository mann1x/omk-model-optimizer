# llama_topk — the GGUF top-K server behind `gguf_teacher` and `gguf_score`

`omk_qad/llama_topk/llama_topk.cpp` holds one GGUF in libllama and answers, over a pipe, the top-K log-probs of
every requested position. `omk_qad.gguf_teacher` (a GGUF teacher for `--phase cache`) and `omk_qad.gguf_score` (a
GGUF scored on a cache's `eval.pt`) drive it. It must be built against the llama.cpp tree whose kernels the GGUF
is served with: the score is a property of the file AND the engine.

| build | engine | for |
|---|---|---|
| bs2 `opencoti_c14r10_cuda/llama_topk` (this recipe's template) | opencoti-llamafile c14r10 engine source: the PrismML ternary types PQ2_0 / PTQ1_0 and `prism.hadamard` | every ternary GGUF (Bonsai 2 / 2.5, the v6 ternary releases) |
| stock llama.cpp b12386 (`LLAMA_SRC=/mnt/sdc/ml/llama.cpp-b12386`) | upstream kernels | IQ2_XXS / K-quant GGUFs |

## Use

```bash
./run.sh configure && ./run.sh build && ./run.sh topk
```

The opencoti tree is opencoti's (`/mnt/sdc/opencoti-scratch/tbo-c14r10/src`, not a git checkout): it is never
built in place. `LLAMA_SRC` is our copy of it, made once with
`rsync -a --exclude build /mnt/sdc/opencoti-scratch/tbo-c14r10/src/ /mnt/sdc/omk-model-optimizer/opencoti_c14r10_cuda/src/`.
`-DGGML_CUDA_KVARN` and `-include climits` are the flags the current bs2 binary was built with (CUDA 12.8).

`history/build_topk_opencoti.sh` is the script the current bs2 binary was built with (2026-12-07, bm-903).
