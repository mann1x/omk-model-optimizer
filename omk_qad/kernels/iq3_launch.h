// SPDX-License-Identifier: Apache-2.0
// Raw-pointer launcher of omk_qad's IQ3_XXS / IQ3_S CUDA encoder (iq3.cu). Shared by iq3.cu (nvcc) and iq3.cpp (host
// compiler); it must stay free of torch / ATen / c10 headers so iq3.cu never pulls them through cudafe++.
#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>

namespace omk_qad::iq3 {

constexpr int kXxsBytes = 98;   // IQ3_XXS bytes per 256-value super-block
constexpr int kSBytes = 110;    // IQ3_S
constexpr int kKmap = 4096;

// Encode nblocks 256-value super-blocks (s: IQ3_S, else IQ3_XXS) of the contiguous float32 rows x (device;
// blocks_per_row per row) into out (device, nblocks * bytes; the caller zero-fills it, as the binding always has) on
// stream. importance: float32 [cols] on the device, or nullptr. grid / kmap / neigh: the int32
// omk_qad.iq3 tables on the device. Returns the launch status (cudaGetLastError); nblocks <= 0 launches nothing.
cudaError_t launch(bool s, const float *x, int64_t nblocks, int64_t blocks_per_row, const float *importance,
                   const int *grid, const int *kmap, const int *neigh, uint8_t *out, cudaStream_t stream);

}  // namespace omk_qad::iq3
