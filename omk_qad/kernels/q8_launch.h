// SPDX-License-Identifier: Apache-2.0
// Raw-pointer launcher of omk_qad's Q8_0 CUDA encoder (q8.cu). Shared by q8.cu (nvcc) and q8.cpp (host compiler);
// it must stay free of torch / ATen / c10 headers so q8.cu never pulls them through cudafe++.
#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>

namespace omk_qad::q8 {

constexpr int kBlock = 32;  // values per block
constexpr int kBytes = 34;  // fp16 d + 32 int8 codes

// Encode nblocks contiguous float32 blocks of x (device) to out (device, nblocks * kBytes) on stream; returns the
// launch status (cudaGetLastError). nblocks <= 0 launches nothing.
cudaError_t launch(const float *x, int64_t nblocks, uint8_t *out, cudaStream_t stream);

}  // namespace omk_qad::q8
