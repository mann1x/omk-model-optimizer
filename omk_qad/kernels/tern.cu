// SPDX-License-Identifier: Apache-2.0
// Ternary (PrismML PQ2_0) CUDA kernels of omk_qad's serve path (bm-930): what omk_qad/ternary.py does with dozens of
// torch ops per call, in two kernels whose results are the torch path's bits.
//
//  tern_mask    the group-wise part of ternarize(): the threshold (the K-th largest |x| of the group, found by
//               counting: an order statistic has no rounding), keep = |x| >= threshold, the two-bit codes, the count
//               kept and the TERMS of the scale sums. The sums themselves stay torch ops: a float32 sum's result
//               depends on its order, and only torch's own reduction gives torch's bits.
//  tern_unfold  decode + HadamardBasis.unfold + the column permutation: (code - 1) * d, the butterflies of fwht() in
//               its order (stage h: lo = a + b, hi = a - b for the pairs h apart), * recip, * sign, scatter.
//
// Every float operation is a single correctly rounded add / sub / mul (the __f*_rn intrinsics; build with
// --fmad=false), in the order of the torch code, so there is nothing to round differently. The fp16 scale is only
// READ here (an exact conversion); torch writes it (the F2I.U8.F16 byte-store miscompile of bug-832 never applies).

// No torch / ATen / c10 header may appear here (see q8.cu); tern.cpp holds the tensor handling.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "tern_launch.h"

namespace {

constexpr int kG = 128;
constexpr int kCodes = 32;
constexpr int kBytes = 34;
constexpr int kWarp = 32;
constexpr int kMaskThreads = 256;    // 8 groups a block: one warp a group, 4 values a thread
constexpr int kUnfoldThreads = 256;  // one block a (row, Hadamard block)

__global__ void tern_mask(const float *__restrict__ x, const float *__restrict__ imp, int64_t n_groups,
                          int64_t groups_per_block, int nb, int k, float *__restrict__ t1, float *__restrict__ t2,
                          int32_t *__restrict__ cnt, uint8_t *__restrict__ codes) {
  __shared__ float mag[kMaskThreads / kWarp][kG];
  const int warp = threadIdx.x / kWarp;
  const int64_t g = static_cast<int64_t>(blockIdx.x) * (kMaskThreads / kWarp) + warp;
  if (g >= n_groups) return;  // a warp holds one group, so it returns as a whole
  const int lane = threadIdx.x % kWarp;
  const float *ig =
      imp ? imp + (g / groups_per_block) * (static_cast<int64_t>(nb) * kG) + (g % nb) * kG + lane * 4 : nullptr;
  const int64_t base = g * kG + lane * 4;
  float val[4], av[4];
  for (int q = 0; q < 4; ++q) {
    val[q] = x[base + q];
    av[q] = fabsf(val[q]);
    mag[warp][lane * 4 + q] = av[q];
  }
  __syncwarp();  // the group is this warp's alone
  // The k-th largest magnitude is the value v with (count > v) < k <= (count >= v): every thread tests its 4 values.
  int gt[4] = {0, 0, 0, 0}, ge[4] = {0, 0, 0, 0};
  for (int j = 0; j < kG; ++j) {
    const float o = mag[warp][j];
    for (int q = 0; q < 4; ++q) {
      gt[q] += o > av[q] ? 1 : 0;
      ge[q] += o >= av[q] ? 1 : 0;
    }
  }
  float th = -1.f;  // magnitudes are >= 0, so a lane without the threshold never wins the maximum
  for (int q = 0; q < 4; ++q) {
    if (gt[q] < k && ge[q] >= k) th = av[q];
  }
  for (int o = kWarp / 2; o > 0; o >>= 1) th = fmaxf(th, __shfl_xor_sync(0xffffffffu, th, o));
  unsigned byte = 0;
  int c = 0;
  for (int q = 0; q < 4; ++q) {
    const float v = val[q];
    const float a = av[q];
    const bool keep = a >= th;  // ties at the threshold are kept
    const unsigned code = keep ? (v > 0.f ? 2u : (v < 0.f ? 0u : 1u)) : 1u;  // sign(v) * keep, + 1
    byte |= code << (2 * q);
    c += keep ? 1 : 0;
    if (ig) {
      const float w = ig[q];
      t1[base + q] = keep ? __fmul_rn(w, a) : 0.f;  // (imp * a) * m
      t2[base + q] = keep ? w : 0.f;                // imp * m
    } else {
      t1[base + q] = keep ? a : 0.f;  // (1 * a) * m
    }
  }
  codes[g * kCodes + lane] = static_cast<uint8_t>(byte);
  for (int o = kWarp / 2; o > 0; o >>= 1) c += __shfl_xor_sync(0xffffffffu, c, o);
  if (lane == 0) cnt[g] = c;
}

__global__ void tern_unfold(const uint8_t *__restrict__ payload, int cols, int block,
                            const float *__restrict__ signs, const int64_t *__restrict__ perm, float recip,
                            float *__restrict__ out) {
  extern __shared__ float sm[];
  const int nhb = cols / block;
  const int nb = cols / kG;
  const int64_t row = blockIdx.x / nhb;
  const int hb = blockIdx.x % nhb;
  const int tid = threadIdx.x;
  const uint8_t *prow = payload + row * (static_cast<int64_t>(nb) * kBytes);
  for (int j = tid; j < block; j += kUnfoldThreads) {
    const int c = hb * block + j;
    const uint8_t *p = prow + (c / kG) * kBytes;
    const float d = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t *>(p)));  // exact
    const int code = (p[2 + ((c % kG) >> 2)] >> (2 * (c & 3))) & 3;
    sm[j] = __fmul_rn(static_cast<float>(code - 1), d);  // trits.float() * d (code 3 = +2, as unpack)
  }
  __syncthreads();
  for (int h = 1; h < block; h <<= 1) {
    for (int k = tid; k < block / 2; k += kUnfoldThreads) {
      const int lo = (k / h) * (2 * h) + (k % h);
      const int hi = lo + h;
      const float a = sm[lo];
      const float b = sm[hi];
      sm[lo] = __fadd_rn(a, b);
      sm[hi] = __fsub_rn(a, b);
    }
    __syncthreads();
  }
  float *orow = out + row * static_cast<int64_t>(cols);
  for (int j = tid; j < block; j += kUnfoldThreads) {
    const int c = hb * block + j;
    orow[perm ? perm[c] : c] = __fmul_rn(__fmul_rn(sm[j], recip), signs[c]);  // (x / sqrt(block)) * s
  }
}

}  // namespace

static_assert(kG == omk_qad::tern::kGroup && kCodes == omk_qad::tern::kCodes && kBytes == omk_qad::tern::kBytes,
              "tern_launch.h out of sync");

cudaError_t omk_qad::tern::launch_mask(const float *x, const float *imp, int64_t n_groups, int64_t groups_per_block,
                                       int nb, int k, float *t1, float *t2, int32_t *cnt, uint8_t *codes,
                                       cudaStream_t stream) {
  if (n_groups <= 0) return cudaSuccess;
  const int per = kMaskThreads / kWarp;
  const int64_t grid = (n_groups + per - 1) / per;
  if (grid > 2147483647LL || k < 1 || k > kG) return cudaErrorInvalidValue;
  tern_mask<<<static_cast<unsigned>(grid), kMaskThreads, 0, stream>>>(x, imp, n_groups, groups_per_block, nb, k, t1,
                                                                       t2, cnt, codes);
  return cudaGetLastError();
}

cudaError_t omk_qad::tern::launch_unfold(const uint8_t *payload, int64_t rows, int cols, int block,
                                         const float *signs, const int64_t *perm, float recip, float *out,
                                         cudaStream_t stream) {
  if (rows <= 0) return cudaSuccess;
  const int64_t grid = rows * (cols / block);
  if (grid > 2147483647LL || block > omk_qad::tern::kMaxBlock) return cudaErrorInvalidValue;
  tern_unfold<<<static_cast<unsigned>(grid), kUnfoldThreads, static_cast<size_t>(block) * sizeof(float), stream>>>(
      payload, cols, block, signs, perm, recip, out);
  return cudaGetLastError();
}
