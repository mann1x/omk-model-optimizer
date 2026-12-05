// SPDX-License-Identifier: Apache-2.0
// Raw-pointer launcher of omk_qad's IQ4_XS / IQ4_NL CUDA encoder (iq4.cu). Shared by iq4.cu (nvcc) and iq4.cpp (host
// compiler); it must stay free of torch / ATen / c10 headers so iq4.cu never pulls them through cudafe++.
#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>

namespace omk_qad::iq4 {

constexpr int kXsBlock = 256;  // IQ4_XS values per super-block
constexpr int kXsBytes = 136;
constexpr int kNlBlock = 32;   // IQ4_NL values per block
constexpr int kNlBytes = 18;

// Encode nblocks blocks (xs: IQ4_XS super-blocks of 256, else IQ4_NL blocks of 32) of the contiguous float32 rows x
// (device; blocks_per_row blocks per row) to out (device, nblocks * bytes) on stream. importance: float32 [cols] on
// the device, or nullptr. Returns the launch status (cudaGetLastError); nblocks <= 0 launches nothing.
cudaError_t launch(bool xs, const float *x, int64_t nblocks, int64_t blocks_per_row, const float *importance,
                   uint8_t *out, cudaStream_t stream);

}  // namespace omk_qad::iq4
