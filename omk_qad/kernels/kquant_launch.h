// SPDX-License-Identifier: Apache-2.0
// Raw-pointer launcher of omk_qad's Q2_K..Q6_K and Q4_0/Q4_1/Q5_0/Q5_1 CUDA encoders (kquant.cu). Shared by kquant.cu
// (nvcc) and kquant.cpp (host compiler); it must stay free of torch / ATen / c10 headers so kquant.cu never pulls them
// through cudafe++.
#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>

namespace omk_qad::kquant {

constexpr int kQK = 256;       // K-quant super-block
constexpr int kQ2Bytes = 84;
constexpr int kQ3Bytes = 110;
constexpr int kQ4Bytes = 144;
constexpr int kQ5Bytes = 176;
constexpr int kQ6Bytes = 210;
constexpr int kLeg = 32;       // legacy block
constexpr int kQ40Bytes = 18;
constexpr int kQ41Bytes = 20;
constexpr int kQ50Bytes = 22;
constexpr int kQ51Bytes = 24;

// Encode nblocks blocks of the contiguous float32 [rows, cols] x (device; blocks_per_row per row) into out (device,
// nblocks * bytes) on stream. which: 2..6 = Q2_K..Q6_K, 40 / 41 / 50 / 51 = Q4_0 / Q4_1 / Q5_0 / Q5_1. importance:
// float32 [cols] on the device, or nullptr. sigma2: float32 [rows] device scratch, required (non-null) only for a
// legacy type with importance (the per-row sigma2 is computed into it first), else ignored. Returns the first failing
// launch status (cudaGetLastError); nblocks <= 0 launches nothing.
cudaError_t launch(int which, const float *x, int64_t rows, int64_t cols, int64_t nblocks, int64_t blocks_per_row,
                   const float *importance, float *sigma2, uint8_t *out, cudaStream_t stream);

}  // namespace omk_qad::kquant
