// SPDX-License-Identifier: Apache-2.0
// Raw-pointer launchers of omk_qad's ternary (PQ2_0) CUDA kernels (tern.cu). Shared by tern.cu (nvcc) and tern.cpp
// (host compiler); it must stay free of torch / ATen / c10 headers so tern.cu never pulls them through cudafe++.
#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>

namespace omk_qad::tern {

constexpr int kGroup = 128;  // values per ternary group (one fp16 scale)
constexpr int kCodes = 32;   // code bytes per group (4 two-bit codes a byte)
constexpr int kBytes = 34;   // PQ2_0 block: fp16 d + 32 code bytes
constexpr int kMaxBlock = 4096;  // largest Hadamard block (shared memory = 4 bytes a value)

// Per group g of x (n_groups * 128 float32): keep = |x| >= the k-th largest |x| of the group (ties are kept); codes
// (0, 1, 2 = -1, 0, +1; a value not kept or zero is 1), cnt[g] = values kept, t1 = kept ? (imp ? imp * |x| : |x|) : 0,
// and with imp also t2 = kept ? imp : 0. imp: nullptr, or one importance row of nb * 128 values per block of
// groups_per_block groups. Returns the launch status. n_groups <= 0 launches nothing.
cudaError_t launch_mask(const float *x, const float *imp, int64_t n_groups, int64_t groups_per_block, int nb, int k,
                        float *t1, float *t2, int32_t *cnt, uint8_t *codes, cudaStream_t stream);

// payload (rows * cols / 128 PQ2_0 blocks) -> out (rows * cols float32): decode (code - 1) * d, the normalized
// Walsh-Hadamard transform over blocks of `block` columns (butterflies in Sylvester order, then * recip), * signs[c],
// stored at column perm[c] (perm nullptr = c). Returns the launch status.
cudaError_t launch_unfold(const uint8_t *payload, int64_t rows, int cols, int block, const float *signs,
                          const int64_t *perm, float recip, float *out, cudaStream_t stream);

}  // namespace omk_qad::tern
