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
constexpr int kMaxWarpBlock = 1024;  // largest Hadamard block of the one-warp unfold (32 values a lane)
constexpr int kF32 = 0;          // element kinds of launch_encode's input / launch_unfold's output
constexpr int kF16 = 1;
constexpr int kBF16 = 2;

// Per group g of x (n_groups * 128 float32): keep = |x| >= the k-th largest |x| of the group (ties are kept); codes
// (0, 1, 2 = -1, 0, +1; a value not kept or zero is 1), cnt[g] = values kept, t1 = kept ? (imp ? imp * |x| : |x|) : 0,
// and with imp also t2 = kept ? imp : 0. imp: nullptr, or one importance row of nb * 128 values per block of
// groups_per_block groups. Returns the launch status. n_groups <= 0 launches nothing.
cudaError_t launch_mask(const float *x, const float *imp, int64_t n_groups, int64_t groups_per_block, int nb, int k,
                        float *t1, float *t2, int32_t *cnt, uint8_t *codes, cudaStream_t stream);

// payload (rows * cols / 128 PQ2_0 blocks) -> out (rows * cols float32): decode (code - 1) * d, the normalized
// Walsh-Hadamard transform over blocks of `block` columns (butterflies in Sylvester order, then * recip), * signs[c],
// stored at column perm[c] (perm nullptr = c) as out_kind (kF32 / kF16 / kBF16: one round-to-nearest-even of the
// float32 value). warp: one warp a (row, block) for blocks 128..kMaxWarpBlock (the same values; larger blocks keep the
// shared-memory kernel). Returns the launch status.
cudaError_t launch_unfold(const uint8_t *payload, int64_t rows, int cols, int block, const float *signs,
                          const int64_t *perm, float recip, void *out, int out_kind, bool warp, cudaStream_t stream);

// The whole top:K PQ2_0 encode of x (n_groups * 128 values of x_kind kF32 / kF16 / kBF16) into out (n_groups * 34
// bytes): what pack("PQ2_0", *ternarize(x, "top:K", ready=imp)) writes, bit for bit (the scale sums in torch's
// reduction order for a [groups, 128] float32 sum; see tern.cu). imp as launch_mask. Returns the launch status.
cudaError_t launch_encode(const void *x, int x_kind, const float *imp, int64_t n_groups, int64_t groups_per_block,
                          int nb, int k, uint8_t *out, cudaStream_t stream);

}  // namespace omk_qad::tern
