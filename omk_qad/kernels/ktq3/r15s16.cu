// SPDX-License-Identifier: Apache-2.0
// bm-934 KTQ3 "r15s16" grid quant in ONE kernel: ternary._subscale_quant(x, "r15s16", ready, iters), BIT-EXACT with
// the torch path on CUDA (same codes q, served scales d, fp16 super-scales D and 3-bit sub-scales k).
//
// Format: r15 levels {0, +-1, +-2, +-3, +-5}; per 16 weights a scale d_j = D x k_j / 8 (k_j in 1..8), one fp16 D per
// 256 weights. Search (the torch reference, every operation in the same order and rounding):
//   per 16 (one thread): amax = max(max|w|, tiny); best_s = amax / 5; for each start f0 (SUBSCALE_STARTS):
//     s = amax * f0 / 5; iters + 2 x [q = lvl(w / s); s' = sum(imp q w) / max(sum(imp q q), tiny); s = s' > 0 ? s' : s]
//     q = lvl(w / s); e = sum(imp (q s - w)^2); keep (s, e) if e < best_e (strict).
//   per 256 (16 threads): for each f (SUBSCALE_SUPER): D = max(fp16(f x max_j s_j), tiny); k_j = clamp(rint(s_j / D
//     x 8), 1, 8); d_j = D k_j / 8; q = lvl(w / d_j); E = sum256(imp (q d - w)^2); the first f, then strict <.
//   D <= tiny -> q = 0 (d kept).
// lvl(a) = sign(a) x {0, 1, 2, 3, 5}[#{m in (0.5, 1.5, 2.5, 4) : |a| > m}]  (torch.bucketize right=False; sign(+-0)
// = +0, so a negative a below 0.5 gives -0 exactly as lv[0] * -1 does in torch).
// Bit-exactness: every product / quotient / sum is an explicit IEEE round-to-nearest op (__fmul_rn, __fdiv_rn,
// __fadd_rn: no fma contraction whatever --fmad says), and the sums follow torch's CUDA reduce order (Reduce.cuh,
// float, contiguous last dim; checked by omk_qad/tests/test_ktq3_r15s16_cuda.py against torch itself):
//   * 16 values (not vectorized, 16 lanes): leaves 0 + x_i, then the shuffle tree at offsets 8, 4, 2, 1.
//   * 256 values (vectorized by 4): with >= 16 outputs in the tensor, 32 lanes: lane t holds
//     (0 + x[4t+i]) + x[128+4t+i] per i, combined ((v0 + v1) + v2) + v3, then the tree 16..1 ("W32"); with < 16
//     outputs, 64 lanes: lane t = ((0 + x[4t]) + x[4t+1] ...) , then t + (t + 32), then 16..1 ("W64").
// Layout: one thread per 16 weights, 16 consecutive threads (a half warp) per 256; every thread of a warp runs the
// shuffles (a tail half warp works on zeros and stores nothing).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

#include "r15s16_launch.h"

namespace omk_qad {
namespace ktq3 {
namespace {

constexpr float kTiny = 1.17549435082228750797e-38f;  // torch.finfo(float32).tiny

__device__ __forceinline__ void ld16(const float *p, float (&v)[16]) {
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const float4 t = reinterpret_cast<const float4 *>(p)[c];
    v[4 * c] = t.x;
    v[4 * c + 1] = t.y;
    v[4 * c + 2] = t.z;
    v[4 * c + 3] = t.w;
  }
}
__device__ __forceinline__ void ld16(const __half *p, float (&v)[16]) {
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    const uint4 t = reinterpret_cast<const uint4 *>(p)[c];
    const uint32_t u[4] = {t.x, t.y, t.z, t.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __half22float2(*reinterpret_cast<const __half2 *>(&u[j]));
      v[8 * c + 2 * j] = f.x;
      v[8 * c + 2 * j + 1] = f.y;
    }
  }
}
__device__ __forceinline__ void ld16(const __nv_bfloat16 *p, float (&v)[16]) {
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    const uint4 t = reinterpret_cast<const uint4 *>(p)[c];
    const uint32_t u[4] = {t.x, t.y, t.z, t.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      v[8 * c + 2 * j] = __uint_as_float(u[j] << 16);
      v[8 * c + 2 * j + 1] = __uint_as_float(u[j] & 0xFFFF0000u);
    }
  }
}
__device__ __forceinline__ void st16(float *p, const float (&v)[16]) {
#pragma unroll
  for (int c = 0; c < 4; ++c)
    reinterpret_cast<float4 *>(p)[c] = make_float4(v[4 * c], v[4 * c + 1], v[4 * c + 2], v[4 * c + 3]);
}

// torch.sum over 16 contiguous floats (see the header): leaves 0 + x, offsets 8, 4, 2, 1.
__device__ __forceinline__ float tsum16(const float (&x)[16]) {
  float a[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) a[i] = __fadd_rn(__fadd_rn(0.0f, x[i]), __fadd_rn(0.0f, x[i + 8]));
#pragma unroll
  for (int i = 0; i < 4; ++i) a[i] = __fadd_rn(a[i], a[i + 4]);
#pragma unroll
  for (int i = 0; i < 2; ++i) a[i] = __fadd_rn(a[i], a[i + 2]);
  return __fadd_rn(a[0], a[1]);
}

// the signed r15 level of a (torch: lv[bucketize(|a|, mids)] * sign(a))
__device__ __forceinline__ float lvl(float a) {
  const float m = fabsf(a);
  float l = m > 4.0f ? 5.0f : m > 2.5f ? 3.0f : m > 1.5f ? 2.0f : m > 0.5f ? 1.0f : 0.0f;
  const float sg = static_cast<float>(static_cast<int>(0.0f < a) - static_cast<int>(a < 0.0f));
  return __fmul_rn(l, sg);
}

// torch.sum over the 256 values of a super-group held 16 per thread by the 16 lanes of a half warp (lane j: elements
// 16 j .. 16 j + 15). Every lane of the warp must call it; the result is valid in all 16 lanes of each half.
template <bool kW32>
__device__ __forceinline__ float tsum256(const float (&e)[16]) {
  const unsigned full = 0xFFFFFFFFu;
  float a[4];  // this lane's 4 "torch lanes" t = 4 j + u
  if (kW32) {  // lane t: (0 + x[4t+i]) + x[128+4t+i], then ((v0 + v1) + v2) + v3; x[128+..] = lane j + 8's
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      float v[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float o = __shfl_xor_sync(full, e[4 * u + i], 8, 16);
        v[i] = __fadd_rn(__fadd_rn(0.0f, e[4 * u + i]), o);
      }
      a[u] = __fadd_rn(__fadd_rn(__fadd_rn(v[0], v[1]), v[2]), v[3]);
    }
  } else {  // 64 lanes: lane t = quad t, then t + (t + 32) (lane j + 8)
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      float t = __fadd_rn(0.0f, e[4 * u]);
      t = __fadd_rn(t, __fadd_rn(0.0f, e[4 * u + 1]));
      t = __fadd_rn(t, __fadd_rn(0.0f, e[4 * u + 2]));
      a[u] = __fadd_rn(t, __fadd_rn(0.0f, e[4 * u + 3]));
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) a[u] = __fadd_rn(a[u], __shfl_xor_sync(full, a[u], 8, 16));
  }
  // tree over the 32 torch lanes: offsets 16, 8, 4 = lanes j ^ 4, j ^ 2, j ^ 1 (same u); then 2, 1 within the lane
#pragma unroll
  for (int m = 4; m > 0; m >>= 1) {
#pragma unroll
    for (int u = 0; u < 4; ++u) a[u] = __fadd_rn(a[u], __shfl_xor_sync(full, a[u], m, 16));
  }
  const float r = __fadd_rn(__fadd_rn(a[0], a[2]), __fadd_rn(a[1], a[3]));
  return __shfl_sync(full, r, 0, 16);  // lane 0 of the half holds torch's order (the others: garbage from j >= 8)
}

template <typename TIn, bool kWeighted, bool kW32, bool kQD>
__global__ void __launch_bounds__(256) r15s16_kernel(const TIn *__restrict__ w, const float *__restrict__ imp,
                                                     int64_t nsub, int64_t mimp, int iters, R15S16Params p,
                                                     float *__restrict__ q_out, float *__restrict__ d_out,
                                                     float *__restrict__ big_out, uint8_t *__restrict__ k_out,
                                                     float *__restrict__ v_out) {
  const unsigned full = 0xFFFFFFFFu;
  const int64_t sub = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const bool valid = sub < nsub;  // nsub % 16 == 0: a half warp is valid or not as a whole
  float x[16], im[16];
  if (valid) {
    ld16(w + sub * 16, x);
  } else {
#pragma unroll
    for (int i = 0; i < 16; ++i) x[i] = 0.0f;
  }
#pragma unroll
  for (int i = 0; i < 16; ++i) im[i] = 1.0f;
  if (kWeighted && valid) {  // 128-group g = sub / 8 uses imp row g % mimp, columns (sub % 8) * 16 ..
    const int64_t g = sub >> 3;
    ld16(imp + (g % mimp) * 128 + (sub & 7) * 16, im);
  }
  // ---- per 16: the importance-weighted LS scale from each start, the lowest error kept
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(x[i]));
  if (amax < kTiny) amax = kTiny;
  float best_s = __fdiv_rn(amax, 5.0f);
  float best_e = __int_as_float(0x7f800000);
  for (int st = 0; st < p.nstarts; ++st) {
    float s = __fdiv_rn(__fmul_rn(amax, p.starts[st]), 5.0f);
    for (int it = 0; it < iters + 2; ++it) {
      float nu[16], de[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const float q = lvl(__fdiv_rn(x[i], s));
        const float iq = __fmul_rn(im[i], q);
        nu[i] = __fmul_rn(iq, x[i]);
        de[i] = __fmul_rn(iq, q);
      }
      float den = tsum16(de);
      if (den < kTiny) den = kTiny;
      const float sn = __fdiv_rn(tsum16(nu), den);
      s = sn > 0.0f ? sn : s;
    }
    float ee[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float t = __fsub_rn(__fmul_rn(lvl(__fdiv_rn(x[i], s)), s), x[i]);
      ee[i] = __fmul_rn(im[i], __fmul_rn(t, t));
    }
    const float e = tsum16(ee);
    if (e < best_e) {
      best_e = e;
      best_s = s;
    }
  }
  // ---- per 256: fp16 super-scale D, 3-bit k per 16; the super factor with the lowest error kept
  float mx = best_s;
#pragma unroll
  for (int m = 8; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(full, mx, m, 16));
  float o_d = 0.0f, o_big = 0.0f, o_k = 0.0f, o_e = 0.0f;
  for (int f = 0; f < p.nsupers; ++f) {
    float big = __half2float(__float2half_rn(__fmul_rn(mx, p.supers[f])));
    if (big < kTiny) big = kTiny;
    const float kk = fminf(fmaxf(rintf(__fmul_rn(__fdiv_rn(best_s, big), 8.0f)), 1.0f), 8.0f);
    const float d = __fdiv_rn(__fmul_rn(big, kk), 8.0f);
    float ee[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float t = __fsub_rn(__fmul_rn(lvl(__fdiv_rn(x[i], d)), d), x[i]);
      ee[i] = __fmul_rn(im[i], __fmul_rn(t, t));
    }
    const float e = tsum256<kW32>(ee);
    if (f == 0 || e < o_e) {
      o_e = e;
      o_d = d;
      o_big = big;
      o_k = kk;
    }
  }
  if (!valid) return;
  const bool zero = o_big <= kTiny;
  float q[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) q[i] = zero ? 0.0f : lvl(__fdiv_rn(x[i], o_d));
  if (kQD) {
    st16(q_out + sub * 16, q);
    d_out[sub] = o_d;
    k_out[sub] = static_cast<uint8_t>(o_k);
    if ((threadIdx.x & 15) == 0) big_out[sub >> 4] = o_big;
  } else {
#pragma unroll
    for (int i = 0; i < 16; ++i) q[i] = __fmul_rn(q[i], o_d);
    st16(v_out + sub * 16, q);
  }
}

template <typename TIn, bool kWeighted, bool kW32>
cudaError_t launch3(const void *w, const float *imp, int64_t nsub, int64_t mimp, int iters, const R15S16Params &p,
                    float *q, float *d, float *big, uint8_t *k, float *v, cudaStream_t s) {
  const int64_t blocks = (nsub + 255) / 256;
  const TIn *wi = static_cast<const TIn *>(w);
  if (q) r15s16_kernel<TIn, kWeighted, kW32, true><<<blocks, 256, 0, s>>>(wi, imp, nsub, mimp, iters, p, q, d, big, k, v);
  else r15s16_kernel<TIn, kWeighted, kW32, false><<<blocks, 256, 0, s>>>(wi, imp, nsub, mimp, iters, p, q, d, big, k, v);
  return cudaGetLastError();
}

template <typename TIn>
cudaError_t launch2(const void *w, const float *imp, int64_t nsub, int64_t mimp, int iters, const R15S16Params &p,
                    bool w32, float *q, float *d, float *big, uint8_t *k, float *v, cudaStream_t s) {
  if (imp) {
    return w32 ? launch3<TIn, true, true>(w, imp, nsub, mimp, iters, p, q, d, big, k, v, s)
               : launch3<TIn, true, false>(w, imp, nsub, mimp, iters, p, q, d, big, k, v, s);
  }
  return w32 ? launch3<TIn, false, true>(w, imp, nsub, mimp, iters, p, q, d, big, k, v, s)
             : launch3<TIn, false, false>(w, imp, nsub, mimp, iters, p, q, d, big, k, v, s);
}

}  // namespace

cudaError_t launch_r15s16(int in_dt, const void *w, const float *imp, int64_t nsub, int64_t mimp, int iters,
                          const R15S16Params &p, bool w32, float *q, float *d, float *big, uint8_t *k, float *v,
                          cudaStream_t s) {
  switch (in_dt) {
    case kS16DtF16: return launch2<__half>(w, imp, nsub, mimp, iters, p, w32, q, d, big, k, v, s);
    case kS16DtBF16: return launch2<__nv_bfloat16>(w, imp, nsub, mimp, iters, p, w32, q, d, big, k, v, s);
    default: return launch2<float>(w, imp, nsub, mimp, iters, p, w32, q, d, big, k, v, s);
  }
}

}  // namespace ktq3
}  // namespace omk_qad
