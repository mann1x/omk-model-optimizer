// SPDX-License-Identifier: Apache-2.0
// bm-934 KTQ3_0 CUDA prototype (standalone, omk_qad/ktq3_cuda.py loads it; spec docs/formats/ktq3_0.md):
//
//   * mat-vec (decode phase, like ggml's mmvq) of KTQ3_0 / PTQ1_0 / Q4_0 weights with int8 dp4a on q8_1-style
//     activations, the same thread geometry for all three so the comparison is per byte read;
//   * KTQ3_0 -> fp16 dequant (one warp per 128-block, 4 weights per lane, coalesced 8-byte stores);
//   * q8 activation quantizer (ggml quantize_row_q8_1 values, plus the EXACT integer sum of each 32-block);
//   * a streaming-read kernel (the measured memory roofline);
//   * the fused r15 rounding step of ternary._table_quant (same IEEE ops as the torch expression, no FMA).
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

// ---------------------------------------------------------------- fused r15 rounding step (ternary._table_quant)
// Per element, with the torch expression's ops in its order, each correctly rounded (no contraction):
//   a = w / d;  lvl = bucketize(|a|, mids = {0.5, 1.5, 2.5, 4.0}) -> {0, 1, 2, 3, 5}  (right=False: |a| <= mid -> lower)
//   q = lvl * sign(a);  num = (imp * q) * w;  den = (imp * q) * q
// The two sums stay in torch (a float32 sum depends on its order). imp: [ng_imp, 128] broadcast over rows
// (ng_imp = groups per row, or 0 = unweighted: imp = 1 exactly, and 1 * q == q).

__global__ void r15_round_kernel(const float *__restrict__ w, const float *__restrict__ imp,
                                 const float *__restrict__ d, int64_t n, int ng, float *__restrict__ q_out,
                                 float *__restrict__ num, float *__restrict__ den) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int64_t grp = i >> 7;
  const float x = w[i];
  const float a = __fdiv_rn(x, d[grp]);
  const float m = fabsf(a);
  const float lvl = m <= 0.5f ? 0.0f : m <= 1.5f ? 1.0f : m <= 2.5f ? 2.0f : m <= 4.0f ? 3.0f : 5.0f;
  const float sg = static_cast<float>((0.0f < a) - (a < 0.0f));
  const float q = __fmul_rn(lvl, sg);
  const float im = ng ? imp[(grp % ng) * 128 + (i & 127)] : 1.0f;
  const float iq = __fmul_rn(im, q);
  num[i] = __fmul_rn(iq, x);
  den[i] = __fmul_rn(iq, q);
  if (q_out) q_out[i] = q;
}

// err = imp * ((q * d - w) ** 2): q * d, minus w, squared as t * t (torch's pow(t, 2)), times imp
__global__ void r15_err_kernel(const float *__restrict__ w, const float *__restrict__ imp,
                               const float *__restrict__ q, const float *__restrict__ d, int64_t n, int ng,
                               float *__restrict__ err) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int64_t grp = i >> 7;
  const float t = __fsub_rn(__fmul_rn(q[i], d[grp]), w[i]);
  const float im = ng ? imp[(grp % ng) * 128 + (i & 127)] : 1.0f;
  err[i] = __fmul_rn(im, __fmul_rn(t, t));
}

cudaError_t launch_r15_round(const float *w, const float *imp, const float *d, int64_t n, int ng, float *q,
                             float *num, float *den, cudaStream_t s) {
  if (n == 0) return cudaSuccess;
  r15_round_kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, s>>>(w, imp, d, n, ng, q, num, den);
  return cudaGetLastError();
}

cudaError_t launch_r15_err(const float *w, const float *imp, const float *q, const float *d, int64_t n, int ng,
                           float *err, cudaStream_t s) {
  if (n == 0) return cudaSuccess;
  r15_err_kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, s>>>(w, imp, q, d, n, ng, err);
  return cudaGetLastError();
}

}  // namespace ktq3
}  // namespace omk_qad
