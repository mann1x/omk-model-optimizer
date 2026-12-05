// SPDX-License-Identifier: Apache-2.0
// Raw-pointer launcher of omk_qad's IQ2_XXS / IQ2_XS / IQ2_S CUDA encoder (iq2.cu). Shared by iq2.cu (nvcc) and
// iq2.cpp (host compiler); it must stay free of torch / ATen / c10 headers so iq2.cu never pulls them through cudafe++.
#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>

namespace omk_qad::iq2 {

constexpr int kXxsBytes = 66;  // IQ2_XXS bytes per 256-value super-block
constexpr int kXsBytes = 74;   // IQ2_XS
constexpr int kSBytes = 82;    // IQ2_S
constexpr int kKmap = 43692;   // kmap entries (every 2-bit code of 8 values)

// Encode nblocks 256-value super-blocks (kind 0 IQ2_XXS, 1 IQ2_XS, 2 IQ2_S) of the contiguous float32 rows x (device;
// blocks_per_row per row) into out (device, nblocks * bytes; the caller zero-fills it, as the binding always has) on
// stream. importance: float32 [cols] on the device, or nullptr (IQ2_S only). grid (uint8 [n, 8]) / kmap / neigh
// (int32): the omk_qad.iq2 tables of that kind on the device. Returns the launch status (cudaGetLastError);
// nblocks <= 0 launches nothing.
cudaError_t launch(int kind, const float *x, int64_t nblocks, int64_t blocks_per_row, const float *importance,
                   const uint8_t *grid, const int *kmap, const int *neigh, uint8_t *out, cudaStream_t stream);

}  // namespace omk_qad::iq2
