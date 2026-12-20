// SPDX-License-Identifier: Apache-2.0
// Host-side entry points of ktq3.cu (bm-934 KTQ3_0 prototype); see that file for the formats.
#pragma once

#include <cuda_runtime.h>
#include <stdint.h>

namespace omk_qad {
namespace ktq3 {

constexpr int kFmtKTQ3 = 0;  // 54 B / 128 w
constexpr int kFmtPTQ1 = 1;  // 28 B / 128 w
constexpr int kFmtQ40 = 2;   // 4 x Q4_0 = 72 B / 128 w
constexpr int kFmtKTQ3A = 3;  // benchmark-only 4-byte-aligned KTQ3 (56 B), see ktq3.cu
constexpr int kDtF32 = 0;  // r15_fused element types
constexpr int kDtF16 = 1;
constexpr int kDtBF16 = 2;
constexpr int kQ8Bytes = 36;  // activation block per 32: half d, int16 exact sum, int8 qs[32]

cudaError_t launch_mmv(int fmt, const uint8_t *w, const void *y, float *out, int rows, int nitems, int lpr,
                       cudaStream_t s);
cudaError_t launch_quantize_q8x(const float *x, void *y, int nblocks, cudaStream_t s);
cudaError_t launch_dequant_ktq3(const uint8_t *w, void *out, int64_t nitems, cudaStream_t s);
cudaError_t launch_read(const void *p, int64_t n16, uint32_t *sink, int sms, cudaStream_t s);
// fully fused r15 grid quant: w [ngroups, 128] (in_dt), imp float32 [mimp, 128] tiled (nullptr = unweighted);
// starts: bit mask of GRID_STARTS (7 = all); lpg: lanes per group (4, 8, 16);
// q != nullptr: write q float32 [ngroups, 128] + d float32 [ngroups]; else the values q * d [ngroups, 128] (out_dt) to v.
cudaError_t launch_r15_fused(int in_dt, int out_dt, const void *w, const float *imp, int64_t ngroups, int64_t mimp,
                             int iters, int starts, int lpg, float *q, float *d, void *v, cudaStream_t s);

}  // namespace ktq3
}  // namespace omk_qad
