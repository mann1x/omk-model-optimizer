// SPDX-License-Identifier: Apache-2.0
// bm-934 KTQ3_0 CUDA prototype (standalone, omk_qad/ktq3_cuda.py loads it; spec docs/formats/ktq3_0.md):
//
//   * mat-vec (decode phase, like ggml's mmvq) of KTQ3_0 / PTQ1_0 / Q4_0 weights with int8 dp4a on q8_1-style
//     activations, the same thread geometry for all three so the comparison is per byte read;
//   * KTQ3_0 -> fp16 dequant (one warp per 128-block, 4 weights per lane, coalesced 8-byte stores);
//   * q8 activation quantizer (ggml quantize_row_q8_1 values, plus the EXACT integer sum of each 32-block);
//   * a streaming-read kernel (the measured memory roofline);
//   * the fully fused r15 grid quant of ternary._table_quant (8 lanes per 128-group, the whole search in registers).
//
// Activation block (36 B, block_q8_1's size): half d; int16 isum (exact sum of the 32 int8, as opencoti's PT layout
// stores it in the s slot); int8 qs[32].
//
// KTQ3_0 dot algebra. Each trit plane decodes, as PTQ1_0's kernels do, to raw base-3 digits u = t + 1 in {0, 1, 2}.
// With q = 3 t1 + 2 t2 = 3 u1 + 2 u2 - 5:
//     sum_j q_j a_j = sum_j (3 u1_j + 2 u2_j) a_j - 5 sum_j a_j
// p = 3 u1 + 2 u2 is computed on four packed bytes at once (bytes <= 2: 3 * u1 <= 6, 2 * u2 <= 4, sum <= 10, no
// carry between bytes), so one dp4a per 4 weights (PTQ1_0: one dp4a per 4 weights too, minus 1 * isum), and the
// -5 * isum per 32-block is one integer FMA. The integer per 32-block is exact; the float epilogue is
// acc += d_w * d_a * sumi in the order of the 32-blocks, as the block_q8_1 kernels do.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "ktq3_launch.h"

namespace omk_qad {
namespace ktq3 {

struct block_q8x {
  __half d;
  int16_t isum;
  int8_t qs[32];
};
static_assert(sizeof(block_q8x) == 36, "q8x block is 36 B");

// ---------------------------------------------------------------- trit decode (PTQ1_0's ptq1_0_trit_step)

// one base-3 digit step on four bytes held as two 16-bit-lane words (bytes 0, 1 in vlo; 2, 3 in vhi):
// returns the raw digits (0, 1, 2) of the four bytes, byte order kept, and advances the remainders.
__device__ __forceinline__ uint32_t trit_step(uint32_t &vlo, uint32_t &vhi) {
  const uint32_t wlo = vlo * 3;
  const uint32_t whi = vhi * 3;
  vlo = wlo & 0x00FF00FF;
  vhi = whi & 0x00FF00FF;
  return __byte_perm(wlo, whi, 0x7531);
}

__device__ __forceinline__ void split(uint32_t packed, uint32_t &lo, uint32_t &hi) {
  lo = __byte_perm(packed, 0, 0x4140);
  hi = __byte_perm(packed, 0, 0x4342);
}

// 32-bit word of 4 bytes at a 2-byte aligned address (KTQ3_0 blocks are 54 B: 2-byte aligned only)
__device__ __forceinline__ uint32_t ld_u32_a2(const uint8_t *p) {
  const uint16_t *h = reinterpret_cast<const uint16_t *>(p);
  return static_cast<uint32_t>(h[0]) | (static_cast<uint32_t>(h[1]) << 16);
}

__device__ __forceinline__ uint32_t ld_u32_a4(const uint8_t *p) { return *reinterpret_cast<const uint32_t *>(p); }

// The 32 digit words (4 weights each, element order) of one PTQ1_0 plane (26 bytes at p). Word i holds elements
// 4i..4i+3. LOAD = ld_u32_a2 / ld_u32_a4.
template <bool A4>
__device__ __forceinline__ void plane_words(const uint8_t *p, const uint8_t *ph, uint32_t (&u)[32]) {
  // qs[0..15]: digit t of word g -> elements 16 t + 4 g .. +3 -> word 4 t + g
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    uint32_t lo, hi;
    split(A4 ? ld_u32_a4(p + 4 * g) : ld_u32_a2(p + 4 * g), lo, hi);
#pragma unroll
    for (int t = 0; t < 5; ++t) u[4 * t + g] = trit_step(lo, hi);
  }
  // qs[16..23]: digit t of word g -> elements 80 + 8 t + 4 g -> word 20 + 2 t + g
#pragma unroll
  for (int g = 0; g < 2; ++g) {
    uint32_t lo, hi;
    split(A4 ? ld_u32_a4(p + 16 + 4 * g) : ld_u32_a2(p + 16 + 4 * g), lo, hi);
#pragma unroll
    for (int t = 0; t < 5; ++t) u[20 + 2 * t + g] = trit_step(lo, hi);
  }
  // qh[0..1]: digit m of byte h -> element 120 + h + 2 m: words 30 = (m 0, 1), 31 = (m 2, 3)
  const uint32_t qh = static_cast<uint32_t>(*reinterpret_cast<const uint16_t *>(ph));
  uint32_t v = __byte_perm(qh, 0, 0x4140);  // byte h in 16-bit lane h
  uint32_t dm[4];
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    const uint32_t w = v * 3;
    v = w & 0x00FF00FF;
    dm[m] = __byte_perm(w, 0, 0x4431);  // [digit of h0, digit of h1, 0, 0]
  }
  u[30] = dm[0] | (dm[1] << 16);
  u[31] = dm[2] | (dm[3] << 16);
}

// ---------------------------------------------------------------- weight formats (one "item" = 128 weights)

struct KTQ3 {
  static constexpr int kBytes = 54;
  // sumi[k] for the 4 32-blocks of the item; returns the weight scale
  __device__ __forceinline__ static float dot(const uint8_t *b, const block_q8x *y, int (&sumi)[4]) {
    uint32_t u1[32], u2[32];
    plane_words<false>(b, b + 24, u1);
    plane_words<false>(b + 26, b + 50, u2);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int *a = reinterpret_cast<const int *>(y[k].qs);
      int s = -5 * static_cast<int>(y[k].isum);
#pragma unroll
      for (int i = 0; i < 8; ++i) s = __dp4a(static_cast<int>(u1[8 * k + i] * 3 + u2[8 * k + i] * 2), a[i], s);
      sumi[k] = s;
    }
    return __half2float(*reinterpret_cast<const __half *>(b + 52));
  }
};

struct PTQ1 {
  static constexpr int kBytes = 28;
  __device__ __forceinline__ static float dot(const uint8_t *b, const block_q8x *y, int (&sumi)[4]) {
    uint32_t u[32];
    plane_words<true>(b, b + 24, u);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int *a = reinterpret_cast<const int *>(y[k].qs);
      int s = -static_cast<int>(y[k].isum);
#pragma unroll
      for (int i = 0; i < 8; ++i) s = __dp4a(static_cast<int>(u[8 * k + i]), a[i], s);
      sumi[k] = s;
    }
    return __half2float(*reinterpret_cast<const __half *>(b + 26));
  }
};

// Benchmark-only variant "KTQ3A" (56 B): qs1[24] qs2[24] qh1[2] qh2[2] d pad[2] -- every word 4-byte aligned, the
// cost of KTQ3_0's 2-byte alignment measured against it. Same values, same dot.
struct KTQ3A {
  static constexpr int kBytes = 56;
  __device__ __forceinline__ static float dot(const uint8_t *b, const block_q8x *y, int (&sumi)[4]) {
    uint32_t u1[32], u2[32];
    plane_words<true>(b, b + 48, u1);
    plane_words<true>(b + 24, b + 50, u2);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int *a = reinterpret_cast<const int *>(y[k].qs);
      int s = -5 * static_cast<int>(y[k].isum);
#pragma unroll
      for (int i = 0; i < 8; ++i) s = __dp4a(static_cast<int>(u1[8 * k + i] * 3 + u2[8 * k + i] * 2), a[i], s);
      sumi[k] = s;
    }
    return __half2float(*reinterpret_cast<const __half *>(b + 52));
  }
};

// Q4_0 x 4 blocks (72 B per 128 weights, 4.5 bpw): the bandwidth reference. Q4_0 has a scale per 32, so its dot
// returns per-32 scaled sums in fsum and a scale of 1.
struct Q40x4 {
  static constexpr int kBytes = 72;
  __device__ __forceinline__ static void dotf(const uint8_t *b, const block_q8x *y, float &acc) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint8_t *q = b + 18 * k;
      const float d = __half2float(*reinterpret_cast<const __half *>(q));
      const int *a = reinterpret_cast<const int *>(y[k].qs);
      int s = -8 * static_cast<int>(y[k].isum);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint32_t w = ld_u32_a2(q + 2 + 4 * i);
        s = __dp4a(static_cast<int>(w & 0x0F0F0F0F), a[i], s);         // elements 4i..4i+3
        s = __dp4a(static_cast<int>((w >> 4) & 0x0F0F0F0F), a[4 + i], s);  // elements 16 + 4i..
      }
      acc = __fmaf_rn(d * __half2float(y[k].d), static_cast<float>(s), acc);
    }
  }
};

// ---------------------------------------------------------------- mat-vec
// LPR lanes per row (8 / 16 / 32), 4 warps per CTA, each warp 32 / LPR rows. Lane l of a row group reads items
// l, l + LPR, ...; adjacent lanes read adjacent items of the same row (coalesced). Shuffle-reduce at the end.

template <typename W, int LPR>
__global__ void __launch_bounds__(128) mmv_kernel(const uint8_t *__restrict__ w, const block_q8x *__restrict__ y,
                                                  float *__restrict__ out, int rows, int nitems) {
  const int lane = threadIdx.x & 31;
  const int row = (blockIdx.x * 4 + (threadIdx.x >> 5)) * (32 / LPR) + lane / LPR;
  const int l = lane % LPR;
  float acc = 0.0f;
  if (row < rows) {
    const uint8_t *wr = w + static_cast<size_t>(row) * nitems * W::kBytes;
    for (int it = l; it < nitems; it += LPR) {
      const block_q8x *yb = y + 4 * it;
      if constexpr (W::kBytes == 72) {
        W::dotf(wr + static_cast<size_t>(it) * W::kBytes, yb, acc);
      } else {
        int sumi[4];
        const float dw = W::dot(wr + static_cast<size_t>(it) * W::kBytes, yb, sumi);
#pragma unroll
        for (int k = 0; k < 4; ++k) acc = __fmaf_rn(dw * __half2float(yb[k].d), static_cast<float>(sumi[k]), acc);
      }
    }
  }
#pragma unroll
  for (int off = LPR / 2; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off, LPR);
  if (row < rows && l == 0) out[row] = acc;
}

template <typename W>
cudaError_t launch_mmv_t(const uint8_t *w, const void *y, float *out, int rows, int nitems, int lpr,
                         cudaStream_t s) {
  const int rows_per_cta = 4 * (32 / lpr);
  const dim3 grid((rows + rows_per_cta - 1) / rows_per_cta);
  const block_q8x *yy = static_cast<const block_q8x *>(y);
  switch (lpr) {
    case 8: mmv_kernel<W, 8><<<grid, 128, 0, s>>>(w, yy, out, rows, nitems); break;
    case 16: mmv_kernel<W, 16><<<grid, 128, 0, s>>>(w, yy, out, rows, nitems); break;
    default: mmv_kernel<W, 32><<<grid, 128, 0, s>>>(w, yy, out, rows, nitems); break;
  }
  return cudaGetLastError();
}

cudaError_t launch_mmv(int fmt, const uint8_t *w, const void *y, float *out, int rows, int nitems, int lpr,
                       cudaStream_t s) {
  switch (fmt) {
    case kFmtKTQ3: return launch_mmv_t<KTQ3>(w, y, out, rows, nitems, lpr, s);
    case kFmtPTQ1: return launch_mmv_t<PTQ1>(w, y, out, rows, nitems, lpr, s);
    case kFmtKTQ3A: return launch_mmv_t<KTQ3A>(w, y, out, rows, nitems, lpr, s);
    default: return launch_mmv_t<Q40x4>(w, y, out, rows, nitems, lpr, s);
  }
}

// ---------------------------------------------------------------- q8 activations

__global__ void quantize_q8x_kernel(const float *__restrict__ x, block_q8x *__restrict__ y, int nblocks) {
  const int b = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (b >= nblocks) return;
  const float v = x[32 * b + lane];
  float amax = fabsf(v);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
  const float d = amax / 127.0f;
  const float id = d != 0.0f ? 1.0f / d : 0.0f;
  const int q = static_cast<int>(roundf(v * id));
  int s = q;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffff, s, off);
  y[b].qs[lane] = static_cast<int8_t>(q);
  if (lane == 0) {
    y[b].d = __float2half_rn(d);
    y[b].isum = static_cast<int16_t>(s);
  }
}

cudaError_t launch_quantize_q8x(const float *x, void *y, int nblocks, cudaStream_t s) {
  quantize_q8x_kernel<<<(nblocks + 7) / 8, 256, 0, s>>>(x, static_cast<block_q8x *>(y), nblocks);
  return cudaGetLastError();
}

// ---------------------------------------------------------------- dequant KTQ3_0 -> fp16

// digit n (0..4) of each byte of a 4-byte word, returned as 4 bytes
__device__ __forceinline__ uint32_t digits_n(uint32_t packed, int n) {
  uint32_t lo, hi;
  split(packed, lo, hi);
  uint32_t d = 0;
  for (int t = 0; t <= n; ++t) d = trit_step(lo, hi);
  return d;
}

__global__ void __launch_bounds__(256) dequant_ktq3_kernel(const uint8_t *__restrict__ w, __half *__restrict__ out,
                                                            int64_t nitems) {
  const int64_t item = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;  // elements 4 lane .. 4 lane + 3
  if (item >= nitems) return;
  const uint8_t *b = w + item * 54;
  const float d = __half2float(*reinterpret_cast<const __half *>(b + 52));
  uint32_t p[2];
#pragma unroll
  for (int pl = 0; pl < 2; ++pl) {
    const uint8_t *q = b + 26 * pl;
    if (lane < 20) {  // elements 16 t + 4 g + j: t = lane / 4, g = lane % 4
      p[pl] = digits_n(ld_u32_a2(q + 4 * (lane & 3)), lane >> 2);
    } else if (lane < 30) {  // elements 80 + 8 t + 4 g + j: t = (lane - 20) / 2, g = (lane - 20) % 2
      p[pl] = digits_n(ld_u32_a2(q + 16 + 4 * ((lane - 20) & 1)), (lane - 20) >> 1);
    } else {  // elements 120 + h + 2 m: lane 30 -> m 0, 1; lane 31 -> m 2, 3
      const uint32_t qh = static_cast<uint32_t>(*reinterpret_cast<const uint16_t *>(q + 24));
      uint32_t v = __byte_perm(qh, 0, 0x4140), dm0 = 0, dm1 = 0;
      const int m0 = lane == 30 ? 0 : 2;
      for (int m = 0; m <= m0 + 1; ++m) {
        const uint32_t ww = v * 3;
        v = ww & 0x00FF00FF;
        if (m == m0) dm0 = __byte_perm(ww, 0, 0x4431);
        if (m == m0 + 1) dm1 = __byte_perm(ww, 0, 0x4431);
      }
      p[pl] = dm0 | (dm1 << 16);
    }
  }
  const uint32_t qq = p[0] * 3 + p[1] * 2;  // 3 u1 + 2 u2 = q + 5, four bytes
  __half2 h[2];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const float a = static_cast<float>(static_cast<int>((qq >> (16 * j)) & 0xFF) - 5) * d;
    const float c = static_cast<float>(static_cast<int>((qq >> (16 * j + 8)) & 0xFF) - 5) * d;
    h[j] = __halves2half2(__float2half_rn(a), __float2half_rn(c));
  }
  *reinterpret_cast<uint2 *>(out + item * 128 + 4 * lane) = *reinterpret_cast<uint2 *>(h);
}

cudaError_t launch_dequant_ktq3(const uint8_t *w, void *out, int64_t nitems, cudaStream_t s) {
  const int64_t grid = (nitems + 7) / 8;
  dequant_ktq3_kernel<<<static_cast<unsigned>(grid), 256, 0, s>>>(w, static_cast<__half *>(out), nitems);
  return cudaGetLastError();
}

// ---------------------------------------------------------------- streaming read (roofline)

__global__ void read_kernel(const uint4 *__restrict__ p, int64_t n, uint32_t *__restrict__ sink) {
  uint32_t x = 0;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const uint4 v = __ldg(p + i);
    x ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (x == 0x12345678u) sink[0] = x;  // keeps the loads
}

cudaError_t launch_read(const void *p, int64_t n16, uint32_t *sink, int sms, cudaStream_t s) {
  read_kernel<<<sms * 8, 256, 0, s>>>(static_cast<const uint4 *>(p), n16, sink);
  return cudaGetLastError();
}

// ---------------------------------------------------------------- fully fused r15 grid quant (ternary._table_quant)
// One 128-group per 8 lanes (4 groups per warp), 16 weights per lane in registers -- lane `sub` of a group holds the
// 4-weight chunks at elements 32 k + 4 sub (k = 0..3), so every load / store instruction covers whole 128 B lines.
// For each GRID_STARTS start s0:
//   d = max(amax * s0 / 5, tiny); iters + 1 x [q = nearest r15 level of w / d; d = max(sum(imp q w) /
//   max(sum(imp q q), tiny), tiny)]; d = fp16(d); q = 0 where d == 0; e = sum(imp (q d - w)^2)
// and the start with the lowest e is kept (strict <: the first start wins ties).
// Nearest level, ties to the smaller magnitude (torch.bucketize(|a|, {0.5, 1.5, 2.5, 4}), right=False), WITHOUT a
// division: |w| <= m d for the midpoints m (0.5 d, 4 d exact; 1.5 d, 2.5 d correctly rounded) -- the same as
// comparing w / d up to the last ulp at an exact midpoint. The search runs on |w| (q w = lvl |w|, q q = lvl^2) with
// fused multiply-adds (__fmaf_rn: explicit, so --fmad=false does not change them). Every sum: per lane in element
// order, then a fixed
// xor-butterfly over the group's 8 lanes (IEEE add commutes, so the 8 lanes hold the same bits): deterministic, but
// NOT torch's order or division (owner's ruling: the format fixes decode, not encode; the trainer serves and the
// exporter writes whatever this returns). imp: [mimp, 128] tiled over the groups (group g uses row g % mimp), or
// none (= 1, and 1 * q == q).

__device__ __forceinline__ void ld4(const float *p, float (&v)[4]) {
  const float4 t = *reinterpret_cast<const float4 *>(p);
  v[0] = t.x;
  v[1] = t.y;
  v[2] = t.z;
  v[3] = t.w;
}
__device__ __forceinline__ void ld4(const __half *p, float (&v)[4]) {
  const uint2 t = *reinterpret_cast<const uint2 *>(p);
  const float2 a = __half22float2(*reinterpret_cast<const __half2 *>(&t.x));
  const float2 b = __half22float2(*reinterpret_cast<const __half2 *>(&t.y));
  v[0] = a.x;
  v[1] = a.y;
  v[2] = b.x;
  v[3] = b.y;
}
__device__ __forceinline__ void ld4(const __nv_bfloat16 *p, float (&v)[4]) {
  const uint2 t = *reinterpret_cast<const uint2 *>(p);
  v[0] = __uint_as_float(t.x << 16);
  v[1] = __uint_as_float(t.x & 0xFFFF0000u);
  v[2] = __uint_as_float(t.y << 16);
  v[3] = __uint_as_float(t.y & 0xFFFF0000u);
}
__device__ __forceinline__ void st4(float *p, const float (&v)[4]) {
  *reinterpret_cast<float4 *>(p) = make_float4(v[0], v[1], v[2], v[3]);
}
__device__ __forceinline__ void st4(__half *p, const float (&v)[4]) {
  __half2 a = __floats2half2_rn(v[0], v[1]), b = __floats2half2_rn(v[2], v[3]);
  uint2 t;
  t.x = *reinterpret_cast<uint32_t *>(&a);
  t.y = *reinterpret_cast<uint32_t *>(&b);
  *reinterpret_cast<uint2 *>(p) = t;
}
__device__ __forceinline__ void st4(__nv_bfloat16 *p, const float (&v)[4]) {
  __nv_bfloat162 a = __floats2bfloat162_rn(v[0], v[1]), b = __floats2bfloat162_rn(v[2], v[3]);
  uint2 t;
  t.x = *reinterpret_cast<uint32_t *>(&a);
  t.y = *reinterpret_cast<uint32_t *>(&b);
  *reinterpret_cast<uint2 *>(p) = t;
}

constexpr int kR15Lanes = 8;                  // lanes per 128-group
constexpr int kR15Chunks = 128 / 4 / kR15Lanes;  // 4-weight chunks per lane (4)
constexpr int kR15Per = 4 * kR15Chunks;          // weights per lane (16)

__device__ __forceinline__ float group_sum(float v) {
#pragma unroll
  for (int m = kR15Lanes / 2; m > 0; m >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, m));
  return v;
}
__device__ __forceinline__ float group_max(float v) {
#pragma unroll
  for (int m = kR15Lanes / 2; m > 0; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, m));
  return v;
}

// QD: write q (float32 [G, 128]) and d (float32 [G]); else write the values q * d in TOut.
template <typename TIn, typename TOut, bool kWeighted, bool kQD>
__global__ void __launch_bounds__(256) r15_fused_kernel(const TIn *__restrict__ w, const float *__restrict__ imp,
                                                        int64_t ngroups, int64_t mimp, int iters,
                                                        float *__restrict__ q_out, float *__restrict__ d_out,
                                                        TOut *__restrict__ v_out) {
  const int64_t g = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) / kR15Lanes;
  const bool live = g < ngroups;  // dead lanes still shuffle (full-warp masks), never load / store
  const int sub = threadIdx.x % kR15Lanes;
  const int64_t base = g * 128 + 4 * sub;
  float x[kR15Per], im[kR15Per];
#pragma unroll
  for (int k = 0; k < kR15Chunks; ++k) {
    float t[4] = {0.0f, 0.0f, 0.0f, 0.0f}, u[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    if (live) {
      ld4(w + base + 32 * k, t);
      if (kWeighted) ld4(imp + (g % mimp) * 128 + 4 * sub + 32 * k, u);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      x[4 * k + j] = t[j];
      im[4 * k + j] = u[j];
    }
  }
  // the search runs on magnitudes: q w = lvl |w| and q q = lvl lvl, so only the level depends on d; the sign is
  // applied to the kept levels at the store.
  uint32_t neg = 0;
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < kR15Per; ++i) {
    neg |= (x[i] < 0.0f ? 1u : 0u) << i;
    x[i] = fabsf(x[i]);
    amax = fmaxf(amax, x[i]);
  }
  amax = group_max(amax);
  const float tiny = 1.17549435082228750797e-38f;  // torch.finfo(float32).tiny
  float bl[kR15Per], bd = 0.0f, be = 0.0f;
  float l[kR15Per];
#pragma unroll 1
  for (int s = 0; s < 3; ++s) {
    const float s0 = s == 0 ? 1.0f : s == 1 ? 0.9f : 0.8f;  // ternary.GRID_STARTS
    float d = fmaxf(__fdiv_rn(__fmul_rn(amax, s0), 5.0f), tiny);
#pragma unroll 1
    for (int it = 0; it <= iters; ++it) {
      const float t1 = __fmul_rn(0.5f, d), t2 = __fmul_rn(1.5f, d), t3 = __fmul_rn(2.5f, d), t4 = __fmul_rn(4.0f, d);
      float num = 0.0f, den = 0.0f;
#pragma unroll
      for (int i = 0; i < kR15Per; ++i) {
        const float m = x[i];
        l[i] = m <= t1 ? 0.0f : m <= t2 ? 1.0f : m <= t3 ? 2.0f : m <= t4 ? 3.0f : 5.0f;
        const float il = kWeighted ? __fmul_rn(im[i], l[i]) : l[i];
        num = __fmaf_rn(il, m, num);
        den = __fmaf_rn(il, l[i], den);
      }
      num = group_sum(num);
      den = group_sum(den);
      d = fmaxf(__fdiv_rn(num, fmaxf(den, tiny)), tiny);
    }
    d = __half2float(__float2half_rn(d));
    float e = 0.0f;
#pragma unroll
    for (int i = 0; i < kR15Per; ++i) {
      if (d == 0.0f) l[i] = 0.0f;
      const float t = __fmaf_rn(l[i], d, -x[i]);
      e = kWeighted ? __fmaf_rn(__fmul_rn(im[i], t), t, e) : __fmaf_rn(t, t, e);
    }
    e = group_sum(e);
    if (s == 0 || e < be) {
      be = e;
      bd = d;
#pragma unroll
      for (int i = 0; i < kR15Per; ++i) bl[i] = l[i];
    }
  }
  if (!live) return;
#pragma unroll
  for (int k = 0; k < kR15Chunks; ++k) {
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int i = 4 * k + j;
      const float qi = (neg >> i) & 1u ? -bl[i] : bl[i];
      v[j] = kQD ? qi : __fmul_rn(qi, bd);
    }
    if (kQD) st4(q_out + base + 32 * k, v);
    else st4(v_out + base + 32 * k, v);
  }
  if (kQD && sub == 0) d_out[g] = bd;
}

template <typename TIn, typename TOut>
static cudaError_t r15_fused_dispatch(const void *w, const float *imp, int64_t ngroups, int64_t mimp, int iters,
                                      float *q, float *d, void *v, cudaStream_t s) {
  const unsigned blocks = static_cast<unsigned>((ngroups + 256 / kR15Lanes - 1) / (256 / kR15Lanes));
  const TIn *wi = static_cast<const TIn *>(w);
  TOut *vo = static_cast<TOut *>(v);
  if (imp) {
    if (q) r15_fused_kernel<TIn, TOut, true, true><<<blocks, 256, 0, s>>>(wi, imp, ngroups, mimp, iters, q, d, vo);
    else r15_fused_kernel<TIn, TOut, true, false><<<blocks, 256, 0, s>>>(wi, imp, ngroups, mimp, iters, q, d, vo);
  } else {
    if (q) r15_fused_kernel<TIn, TOut, false, true><<<blocks, 256, 0, s>>>(wi, imp, ngroups, 1, iters, q, d, vo);
    else r15_fused_kernel<TIn, TOut, false, false><<<blocks, 256, 0, s>>>(wi, imp, ngroups, 1, iters, q, d, vo);
  }
  return cudaGetLastError();
}

template <typename TIn>
static cudaError_t r15_fused_out(int out_dt, const void *w, const float *imp, int64_t ngroups, int64_t mimp,
                                 int iters, float *q, float *d, void *v, cudaStream_t s) {
  switch (out_dt) {
    case kDtF16: return r15_fused_dispatch<TIn, __half>(w, imp, ngroups, mimp, iters, q, d, v, s);
    case kDtBF16: return r15_fused_dispatch<TIn, __nv_bfloat16>(w, imp, ngroups, mimp, iters, q, d, v, s);
    default: return r15_fused_dispatch<TIn, float>(w, imp, ngroups, mimp, iters, q, d, v, s);
  }
}

cudaError_t launch_r15_fused(int in_dt, int out_dt, const void *w, const float *imp, int64_t ngroups, int64_t mimp,
                             int iters, float *q, float *d, void *v, cudaStream_t s) {
  if (ngroups == 0) return cudaSuccess;
  switch (in_dt) {
    case kDtF16: return r15_fused_out<__half>(out_dt, w, imp, ngroups, mimp, iters, q, d, v, s);
    case kDtBF16: return r15_fused_out<__nv_bfloat16>(out_dt, w, imp, ngroups, mimp, iters, q, d, v, s);
    default: return r15_fused_out<float>(out_dt, w, imp, ngroups, mimp, iters, q, d, v, s);
  }
}

}  // namespace ktq3
}  // namespace omk_qad
