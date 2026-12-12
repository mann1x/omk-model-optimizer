#!/bin/bash
# build_topk_opencoti.sh -- bm-903 / owner 2026-12-07 23:2x "measure our KLD and top-1 on bonsai 2 ... opencoti-llamafile supports bonsai 2 ...
# we score it on the ptq we create with the ternary recovery so why we can't use the same tools". The GGUF scorer's llama_topk is linked
# against stock llama.cpp b12386 (no PQ2_0/PTQ1_0, no prism.hadamard). Build it against the opencoti c14r10 engine source (has
# oc-prism-hadamard.cpp + the ternary types): COPY of /mnt/sdc/opencoti-scratch/tbo-c14r10/src (opencoti's tree untouched), CUDA sm_120,
# libllama only, then g++ llama_topk.cpp as omk_qad/gguf_teacher.py documents. Lines BT_*.
set -uo pipefail
O=/mnt/sdc/omk-model-optimizer/opencoti_c14r10_cuda; S=/mnt/sdc/opencoti-scratch/tbo-c14r10/src; CM=/mnt/sdc/opencoti-scratch/tbo-c14r10/tools/cmake-3.31.6-linux-x86_64/bin/cmake
OMK=/mnt/sdc/omk-model-optimizer/code/omk-v6tern; ts(){ date -u +%FT%TZ; }
export PATH=/usr/local/cuda-12.8/bin:$PATH CUDA_HOME=/usr/local/cuda-12.8
mkdir -p $O; [ -d $O/src ] || rsync -a --exclude build $S/ $O/src/ || { echo "[$(ts)] BT_FAIL copy"; exit 1; }
cd $O/src && $CM -B build -DGGML_CUDA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON -DCMAKE_CUDA_FLAGS="-DGGML_CUDA_KVARN" -DCMAKE_CUDA_ARCHITECTURES=120 -DGGML_VULKAN=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_UI=OFF -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS="-include climits -DGGML_CUDA_KVARN" > $O/cmake.log 2>&1 || { echo "[$(ts)] BT_FAIL cmake $(tail -3 $O/cmake.log | tr '\n' ' ')"; exit 1; }
nice -n 10 taskset -c 0-15 $CM --build build --target llama -j 16 > $O/build.log 2>&1 || { echo "[$(ts)] BT_FAIL build $(grep -m3 -iE 'error' $O/build.log | tr '\n' ' ' | cut -c1-400)"; exit 1; }
L=$O/src; g++ -O3 -fopenmp -std=c++17 $OMK/omk_qad/llama_topk/llama_topk.cpp -I$L/include -I$L/ggml/include -L$L/build/bin -lllama -lggml -lggml-base \
  -Wl,-rpath,$L/build/bin -o $O/llama_topk > $O/topk.log 2>&1 || { echo "[$(ts)] BT_FAIL llama_topk $(tail -3 $O/topk.log | tr '\n' ' ')"; exit 1; }
grep -c "PQ2_0\|PTQ1_0" $L/ggml/include/ggml.h >/dev/null && echo "[$(ts)] BT_OK $O/llama_topk (opencoti c14r10, CUDA 120)"
