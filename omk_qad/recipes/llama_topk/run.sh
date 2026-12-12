#!/bin/bash
# omk_qad recipe: llama_topk (omk_qad/llama_topk/llama_topk.cpp), the top-K log-prob server of omk_qad.gguf_teacher and
# omk_qad.gguf_score, built against the llama.cpp tree whose kernels must score the GGUF (the serving engine). See README.md.
#
#   run.sh configure     cmake the llama.cpp tree (libllama only)
#   run.sh build         build libllama + ggml
#   run.sh topk          compile llama_topk against that build -> $OUT
#
set -euo pipefail

# ---------------------------------------------------------------- template (paths of this host) --
LLAMA_SRC=/mnt/sdc/omk-model-optimizer/opencoti_c14r10_cuda/src   # a llama.cpp tree we own (here: a copy of opencoti's
                                                                  # c14r10 engine source: PQ2_0 / PTQ1_0 + prism.hadamard)
CMAKE=/mnt/sdc/opencoti-scratch/tbo-c14r10/tools/cmake-3.31.6-linux-x86_64/bin/cmake
CUDA_HOME=/usr/local/cuda-12.8
CUDA_ARCH=120                                                     # one arch: sm_120 = RTX PRO 6000 Blackwell (bs2)
JOBS=16
OMK=/mnt/sdc/omk-model-optimizer/code/omk-main                    # git checkout of omk-model-optimizer
OUT=/mnt/sdc/omk-model-optimizer/opencoti_c14r10_cuda/llama_topk
# ------------------------------------------------------------------------------- end of template --

export CUDA_HOME PATH=$CUDA_HOME/bin:$PATH
case "${1:-}" in
  configure) "$CMAKE" -S "$LLAMA_SRC" -B "$LLAMA_SRC/build" -DGGML_CUDA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON \
               -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" -DCMAKE_CUDA_FLAGS="-DGGML_CUDA_KVARN" -DGGML_VULKAN=OFF \
               -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF \
               -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_UI=OFF -DCMAKE_BUILD_TYPE=Release \
               -DCMAKE_CXX_FLAGS="-include climits -DGGML_CUDA_KVARN" ;;
  build)     "$CMAKE" --build "$LLAMA_SRC/build" --target llama -j "$JOBS" ;;
  topk)      g++ -O3 -fopenmp -std=c++17 "$OMK/omk_qad/llama_topk/llama_topk.cpp" -I"$LLAMA_SRC/include" \
               -I"$LLAMA_SRC/ggml/include" -L"$LLAMA_SRC/build/bin" -lllama -lggml -lggml-base \
               -Wl,-rpath,"$LLAMA_SRC/build/bin" -o "$OUT" ;;
  *)         sed -n 4,7p "$0"; exit 2 ;;
esac
