// SPDX-License-Identifier: Apache-2.0
// Ternary (PrismML PQ2_0) CUDA kernels of omk_qad's serve path (bm-930): what omk_qad/ternary.py does with dozens of
// torch ops per call, in two kernels whose results are the torch path's bits.
//
//  tern_mask    the group-wise part of ternarize(): the threshold (the K-th largest |x| of the group, found by
//               counting: an order statistic has no rounding), keep = |x| >= threshold, the two-bit codes, the count
//               kept and the TERMS of the scale sums. The sums themselves stay torch ops: a float32 sum's result
//               depends on its order, and only torch's own reduction gives torch's bits.
//  tern_unfold  decode + HadamardBasis.unfold + the column permutation: (code - 1) * d, the butterflies of fwht() in
//               its order (stage h: lo = a + b, hi = a - b for the pairs h apart), * recip, * sign, scatter; written
//               as float32, or rounded once to fp16 / bf16 (== torch's `.to(dtype)` of the float32 result).
//               With `warp` (OMK_QAD_TERNARY_FUSED=1) and a Hadamard block of 128..1024: one WARP a (row, block), lane l
//               holding columns l, l + 32, .. in registers -- stages 1..16 by shfl_xor, the rest in the lane (lo = a + b,
//               hi = a - b with the same operands), coalesced loads / stores, no shared memory, no __syncthreads.
//  tern_encode  (OMK_QAD_TERNARY_FUSED=1, bm-934 port of the KTQ3_0 fusion) the WHOLE top:K encode in one kernel:
//               threshold, codes, both scale sums, the division, the fp16 scale and the PQ2_0 block, straight from
//               the latent in its own dtype (fp32 / fp16 / bf16; the conversion to float32 is exact). The sums are
//               formed in the order of torch's own reduction kernel for this shape (a [groups, 128] float32 sum
//               over the last dim: 32 lanes a group, lane l holds elements 4 l .. 4 l + 3 -- one vectorised load into
//               4 accumulators, each 0 + its value, exact -- combined ((a0 + a1) + a2) + a3, then the halving
//               shfl_down tree, offsets 16, 8, 4, 2, 1; measured: python -m omk_qad.tern_cuda order), so the scale
//               is torch's bits.
//               tests/test_tern_cuda.py checks it against ternarize() + pack() bit for bit (1..80 groups and up).
//
// Every float operation is a single correctly rounded add / sub / mul (the __f*_rn intrinsics; build with
// --fmad=false), in the order of the torch code, so there is nothing to round differently. The fp16 scale is only
// READ here (an exact conversion); torch writes it (the F2I.U8.F16 byte-store miscompile of bug-832 never applies).

// No torch / ATen / c10 header may appear here (see q8.cu); tern.cpp holds the tensor handling.
#include <cuda_bf16.h>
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
constexpr int kEncodeThreads = 256;  // 8 groups a block: one warp a group, values 4 lane + q (q = 0..3) a thread
constexpr unsigned kFull = 0xffffffffu;

__device__ __forceinline__ float to_f32(float v) { return v; }
__device__ __forceinline__ float to_f32(__half v) { return __half2float(v); }           // exact
__device__ __forceinline__ float to_f32(__nv_bfloat16 v) { return __bfloat162float(v); }  // exact

// Low bits of |x| (as float32 bits) that are zero for every value of the input type: the radix select stops above
// them (fp16: 23 - 10 mantissa bits, bf16: 23 - 7; a subnormal fp16 is a normal float32 with them zero too).
template <typename T> struct ZeroLowBits { static constexpr int value = 0; };
template <> struct ZeroLowBits<__half> { static constexpr int value = 13; };
template <> struct ZeroLowBits<__nv_bfloat16> { static constexpr int value = 16; };

__device__ __forceinline__ void store(float *p, float v) { *p = v; }
__device__ __forceinline__ void store(__half *p, float v) { *p = __float2half_rn(v); }           // torch .half()
__device__ __forceinline__ void store(__nv_bfloat16 *p, float v) { *p = __float2bfloat16_rn(v); }  // torch .bfloat16()

// torch's sum of one group: this lane's 4 accumulators (elements 4 lane + q, each 0 + its one value: exact)
// combined in order, then the halving tree (offsets 16, 8, 4, 2, 1). Lane 0's tree is the same with shfl_xor
// (a + b == b + a exactly), and every lane ends with lane 0's value.
__device__ __forceinline__ float torch_group_sum(const float (&t)[4]) {
  float v = __fadd_rn(__fadd_rn(__fadd_rn(t[0], t[1]), t[2]), t[3]);
  for (int o = kWarp / 2; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(kFull, v, o));
  return v;
}

template <typename T>
__global__ void tern_encode(const T *__restrict__ x, const float *__restrict__ imp, int64_t n_groups,
                            int64_t groups_per_block, int nb, int k, uint8_t *__restrict__ out) {
  const int warp = threadIdx.x / kWarp;
  const int64_t g = static_cast<int64_t>(blockIdx.x) * (kEncodeThreads / kWarp) + warp;
  if (g >= n_groups) return;  // a warp holds one group, so it returns as a whole
  const int lane = threadIdx.x % kWarp;
  const T *xg = x + g * kG + 4 * lane;
  const float *ig = imp ? imp + (g / groups_per_block) * (static_cast<int64_t>(nb) * kG) + (g % nb) * kG + 4 * lane
                        : nullptr;
  float val[4];
  uint32_t mag[4];  // |x| as bits: for non-negative floats the integer order is the float order
  for (int q = 0; q < 4; ++q) {
    val[q] = to_f32(xg[q]);
    mag[q] = __float_as_uint(fabsf(val[q]));
  }
  // The k-th largest |x| = the largest bit pattern th with count(|x| >= th) >= k (an order statistic: exact), found
  // bit by bit from the top (bit 31 of a magnitude is 0). Bits every value has zero cannot be set in it (th is one
  // of the values), so an fp16 / bf16 latent needs 18 / 15 steps instead of 31.
  uint32_t th = 0;
#pragma unroll
  for (int b = 30; b >= ZeroLowBits<T>::value; --b) {
    const uint32_t c = th | (1u << b);
    int n = 0;
    for (int q = 0; q < 4; ++q) n += __popc(__ballot_sync(kFull, mag[q] >= c));
    if (n >= k) th = c;
  }
  float t1[4], t2[4];
  unsigned keep[4];
  int cnt = 0;
  for (int q = 0; q < 4; ++q) {
    keep[q] = mag[q] >= th ? 1u : 0u;  // ties at the threshold are kept
    cnt += __popc(__ballot_sync(kFull, keep[q] != 0));
    const float a = __uint_as_float(mag[q]);
    if (ig) {
      const float w = ig[q];
      t1[q] = keep[q] ? __fmul_rn(w, a) : 0.f;  // (imp * a) * m
      t2[q] = keep[q] ? w : 0.f;                // imp * m
    } else {
      t1[q] = keep[q] ? a : 0.f;
    }
  }
  const float num = torch_group_sum(t1);
  const float den = ig ? torch_group_sum(t2) : static_cast<float>(cnt);  // unweighted: the count (exact)
  const __half d = __float2half_rn(__fdiv_rn(num, fmaxf(den, 1.17549435e-38f)));  // clamp_min(tiny), .half()
  const bool zero = (__half_as_ushort(d) & 0x7fffu) == 0;  // a zero scale: every trit 0 (code 1)
  // Codes (sign(v) * keep + 1): this lane's 4 elements are exactly code byte `lane` (element 4 lane + q at bits 2 q).
  uint32_t byte = 0;
  for (int q = 0; q < 4; ++q) {
    const unsigned code = (keep[q] && !zero) ? (val[q] > 0.f ? 2u : (val[q] < 0.f ? 0u : 1u)) : 1u;
    byte |= code << (2 * q);
  }
  uint8_t *blk = out + g * kBytes;
  blk[2 + lane] = static_cast<uint8_t>(byte);
  if (lane == 0) *reinterpret_cast<uint16_t *>(blk) = __half_as_ushort(d);  // a 16-bit word store (bug-832)
}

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

template <typename O>
__global__ void tern_unfold(const uint8_t *__restrict__ payload, int cols, int block,
                            const float *__restrict__ signs, const int64_t *__restrict__ perm, float recip,
                            O *__restrict__ out) {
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
  O *orow = out + row * static_cast<int64_t>(cols);
  for (int j = tid; j < block; j += kUnfoldThreads) {
    const int c = hb * block + j;
    store(orow + (perm ? perm[c] : c), __fmul_rn(__fmul_rn(sm[j], recip), signs[c]));  // (x / sqrt(block)) * s
  }
}

// tern_unfold, one warp a (row, Hadamard block of B = 32 * EPL columns): lane l holds the block's columns j * 32 + l,
// j = 0..EPL-1, so every load and store of the warp is 32 consecutive columns (coalesced). Every butterfly is fwht()'s,
// in its order: stage h (1, 2, .., B / 2) pairs the columns lo, lo + h with lo's bit h clear; lo = a + b, hi = a - b.
// Stages 1..16 pair lanes l, l ^ h (shfl_xor), stages 32.. pair registers j, j ^ (h / 32) of one lane.
template <typename O, int EPL>
__global__ void tern_unfold_warp(const uint8_t *__restrict__ payload, int64_t n_items, int cols,
                                 const float *__restrict__ signs, const int64_t *__restrict__ perm, float recip,
                                 O *__restrict__ out) {
  constexpr int kB = kWarp * EPL;
  const int64_t item = static_cast<int64_t>(blockIdx.x) * (kUnfoldThreads / kWarp) + threadIdx.x / kWarp;
  if (item >= n_items) return;  // a warp holds one item, so it returns as a whole
  const int lane = threadIdx.x % kWarp;
  const int nhb = cols / kB;
  const int64_t row = item / nhb;
  const int base = static_cast<int>(item % nhb) * kB + lane;
  const uint8_t *prow = payload + row * (static_cast<int64_t>(cols / kG) * kBytes);
  float v[EPL];
#pragma unroll
  for (int j = 0; j < EPL; ++j) {
    const int c = base + j * kWarp;
    const uint8_t *p = prow + (c / kG) * kBytes;
    const float d = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t *>(p)));  // exact
    const int e = c % kG;
    const int code = (p[2 + (e >> 2)] >> (2 * (e & 3))) & 3;
    v[j] = __fmul_rn(static_cast<float>(code - 1), d);  // trits.float() * d (code 3 = +2, as unpack)
  }
#pragma unroll
  for (int m = 1; m < kWarp; m <<= 1) {  // stages h = 1..16: the partner is lane ^ h, same j
    const bool lo = (lane & m) == 0;
#pragma unroll
    for (int j = 0; j < EPL; ++j) {
      const float o = __shfl_xor_sync(kFull, v[j], m);
      v[j] = lo ? __fadd_rn(v[j], o) : __fsub_rn(o, v[j]);
    }
  }
#pragma unroll
  for (int h = 1; h < EPL; h <<= 1) {  // stages 32 h: registers j, j + h of this lane
#pragma unroll
    for (int j = 0; j < EPL; ++j) {
      if ((j & h) == 0) {
        const float a = v[j];
        const float b = v[j + h];
        v[j] = __fadd_rn(a, b);
        v[j + h] = __fsub_rn(a, b);
      }
    }
  }
  O *orow = out + row * static_cast<int64_t>(cols);
#pragma unroll
  for (int j = 0; j < EPL; ++j) {
    const int c = base + j * kWarp;
    store(orow + (perm ? perm[c] : c), __fmul_rn(__fmul_rn(v[j], recip), signs[c]));  // (x / sqrt(block)) * s
  }
}

template <typename O>
cudaError_t launch_unfold_warp(const uint8_t *payload, int64_t rows, int cols, int block, const float *signs,
                               const int64_t *perm, float recip, O *out, cudaStream_t stream) {
  const int64_t items = rows * (cols / block);
  const int64_t grid = (items + kUnfoldThreads / kWarp - 1) / (kUnfoldThreads / kWarp);
  if (grid > 2147483647LL) return cudaErrorInvalidValue;
  const auto g = static_cast<unsigned>(grid);
  switch (block) {
    case 128: tern_unfold_warp<O, 4><<<g, kUnfoldThreads, 0, stream>>>(payload, items, cols, signs, perm, recip, out); break;
    case 256: tern_unfold_warp<O, 8><<<g, kUnfoldThreads, 0, stream>>>(payload, items, cols, signs, perm, recip, out); break;
    case 512: tern_unfold_warp<O, 16><<<g, kUnfoldThreads, 0, stream>>>(payload, items, cols, signs, perm, recip, out); break;
    case 1024: tern_unfold_warp<O, 32><<<g, kUnfoldThreads, 0, stream>>>(payload, items, cols, signs, perm, recip, out); break;
    default: return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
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
                                         const float *signs, const int64_t *perm, float recip, void *out,
                                         int out_kind, bool warp, cudaStream_t stream) {
  if (rows <= 0) return cudaSuccess;
  if (warp && block >= kG && block <= omk_qad::tern::kMaxWarpBlock) {
    if (out_kind == omk_qad::tern::kF32) {
      return launch_unfold_warp(payload, rows, cols, block, signs, perm, recip, static_cast<float *>(out), stream);
    }
    if (out_kind == omk_qad::tern::kF16) {
      return launch_unfold_warp(payload, rows, cols, block, signs, perm, recip, static_cast<__half *>(out), stream);
    }
    if (out_kind == omk_qad::tern::kBF16) {
      return launch_unfold_warp(payload, rows, cols, block, signs, perm, recip, static_cast<__nv_bfloat16 *>(out),
                                stream);
    }
    return cudaErrorInvalidValue;
  }
  const int64_t grid = rows * (cols / block);
  if (grid > 2147483647LL || block > omk_qad::tern::kMaxBlock) return cudaErrorInvalidValue;
  const auto g = static_cast<unsigned>(grid);
  const size_t sm = static_cast<size_t>(block) * sizeof(float);
  if (out_kind == omk_qad::tern::kF32) {
    tern_unfold<<<g, kUnfoldThreads, sm, stream>>>(payload, cols, block, signs, perm, recip, static_cast<float *>(out));
  } else if (out_kind == omk_qad::tern::kF16) {
    tern_unfold<<<g, kUnfoldThreads, sm, stream>>>(payload, cols, block, signs, perm, recip, static_cast<__half *>(out));
  } else if (out_kind == omk_qad::tern::kBF16) {
    tern_unfold<<<g, kUnfoldThreads, sm, stream>>>(payload, cols, block, signs, perm, recip,
                                                   static_cast<__nv_bfloat16 *>(out));
  } else {
    return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

cudaError_t omk_qad::tern::launch_encode(const void *x, int x_kind, const float *imp, int64_t n_groups,
                                         int64_t groups_per_block, int nb, int k, uint8_t *out, cudaStream_t stream) {
  if (n_groups <= 0) return cudaSuccess;
  const int per = kEncodeThreads / kWarp;
  const int64_t grid = (n_groups + per - 1) / per;
  if (grid > 2147483647LL || k < 1 || k > kG) return cudaErrorInvalidValue;
  const auto g = static_cast<unsigned>(grid);
  if (x_kind == omk_qad::tern::kF32) {
    tern_encode<<<g, kEncodeThreads, 0, stream>>>(static_cast<const float *>(x), imp, n_groups, groups_per_block, nb,
                                                  k, out);
  } else if (x_kind == omk_qad::tern::kF16) {
    tern_encode<<<g, kEncodeThreads, 0, stream>>>(static_cast<const __half *>(x), imp, n_groups, groups_per_block, nb,
                                                  k, out);
  } else if (x_kind == omk_qad::tern::kBF16) {
    tern_encode<<<g, kEncodeThreads, 0, stream>>>(static_cast<const __nv_bfloat16 *>(x), imp, n_groups,
                                                  groups_per_block, nb, k, out);
  } else {
    return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}
