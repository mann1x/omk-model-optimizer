// SPDX-License-Identifier: Apache-2.0
// bm-935 (2027-01-01): CUDA kernels of omk_qad.kfac_polish_cuda -- the exact local search of a ternary rounding under
// the K-FAC quadratic L = 1/2 tr(D A D^T G), batched over the experts of a stem.
//
// best_move: for every (expert e, row r, 128-column group g) the most negative EXACT change of L among
//   FLIP  t_i -> -t_i                         d_i = -2 t_i d            gain d_i R_i + 1/2 d_i^2 G_rr A_ii
//   SWAP  t_i (!= 0) -> 0, t_j (== 0) -> s     d_i = -t_i d, d_j = s d  the two singles + d_i d_j G_rr A_ij
//   SCALE d -> fp16(d + eps*), eps* the exact 1-D optimum  gain eps num + 1/2 eps^2 den
//         num = sum_c R_c t_c, den = G_rr t^T A_gg t
//   with free_count (bm-935 2027-01-02, the group's trit COUNT is searched too):
//   DROP  t_i (!= 0) -> 0                     d_i = -t_i d              gain d_i R_i + 1/2 d_i^2 G_rr A_ii
//   ADD   t_j (== 0) -> s                     d_j = s d                 gain d_j R_j + 1/2 d_j^2 G_rr A_jj
// code = kind (bits 0-2: 0 flip, 1 swap, 2 scale, 3 drop, 4 add) | i << 3 | j << 10 | sign(-) << 17; flip / drop /
// add carry their column in the i field (add its sign in bit 17).
// with R = G D A (the caller's gradient). One block per (g, e, chunk of rows), one warp a row (4 columns a lane), the
// group's diagonal block of A in shared memory (float: the factors are float). T = float (search) or double (the
// certificate / the fp64 tail).
//
// greedy_accept: candidates of an expert sorted best first; candidate m is accepted when its gain plus its exact
// interaction with the already accepted ones is negative (I[m, m'] = G[r_m, r_m'] u_m^T A u_m'); the sum over the
// accepted ones of (gain + that interaction) is the exact change of L of applying all of them (a quadratic: singles +
// pairwise terms), returned as the prediction.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <limits>

#include "polish_launch.h"

namespace {

constexpr int TGS = 128;

template <typename T>
__device__ __forceinline__ T inf_of() {
  return std::numeric_limits<T>::infinity();
}

__device__ __forceinline__ float to_fp16_value(float x) { return __half2float(__float2half_rn(x)); }
__device__ __forceinline__ double to_fp16_value(double x) { return (double)__half2float(__double2half(x)); }

constexpr int WARPS = 8;  // best_move: one warp a row, 8 rows of a group in flight per block
constexpr unsigned FULL = 0xffffffffu;

template <typename T>
__device__ __forceinline__ T warp_sum(T v) {  // fixed order (shfl_down), then lane 0's value to every lane
  for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(FULL, v, o);
  return __shfl_sync(FULL, v, 0);
}

template <typename T>
__device__ __forceinline__ void warp_argmin(T &v, int &code) {  // ties -> the smaller code (deterministic)
  for (int o = 16; o > 0; o >>= 1) {
    const T v2 = __shfl_xor_sync(FULL, v, o);
    const int c2 = __shfl_xor_sync(FULL, code, o);
    if (v2 < v || (v2 == v && c2 < code)) {
      v = v2;
      code = c2;
    }
  }
}

template <typename T>
__device__ __forceinline__ void take(T v, int c, T &best, int &code) {
  if (v < best || (v == best && c < code)) {
    best = v;
    code = c;
  }
}

// One block per (group g, expert e, chunk of rpb rows); the group's diagonal block of A in shared memory; each warp
// does whole rows (lane l owns columns 4l..4l+3): singles, the compacted list of the row-group's non-zeros (index, t,
// single "out" gain), then one pass over that list gives for every column the swap partner minimising each sign and
// (A t)_j for the scale step. No block-wide synchronisation after the A load.
template <typename T>
__global__ void best_move_kernel(const T *__restrict__ grad, const int8_t *__restrict__ t, const float *__restrict__ d,
                                 const T *__restrict__ gd, const float *__restrict__ a, int R, int C, int rpb,
                                 int free_count, T *__restrict__ gain_out, int *__restrict__ code_out, float *__restrict__ dnew_out) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  float *As = reinterpret_cast<float *>(smem_raw);                     // [128][128]
  T *s_gi = reinterpret_cast<T *>(As + TGS * TGS);                     // [WARPS][128]
  T *s_tv = s_gi + WARPS * TGS;                                        // [WARPS][128]
  short *s_ix = reinterpret_cast<short *>(s_tv + WARPS * TGS);         // [WARPS][128]

  const int g = blockIdx.x, e = blockIdx.y, ng = C / TGS;
  const int r0 = blockIdx.z * rpb, r1 = min(R, r0 + rpb);
  if (r0 >= R) return;
  const float *ab = a + ((size_t)e * C + (size_t)g * TGS) * C + (size_t)g * TGS;
  for (int q = threadIdx.x; q < TGS * TGS / 4; q += blockDim.x) {
    const int i = q / (TGS / 4), c4 = (q % (TGS / 4)) * 4;
    *reinterpret_cast<float4 *>(As + i * TGS + c4) = *reinterpret_cast<const float4 *>(ab + (size_t)i * C + c4);
  }
  __syncthreads();
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31, j0 = l * 4;
  T *gi_w = s_gi + w * TGS;
  T *tv_w = s_tv + w * TGS;
  short *ix_w = s_ix + w * TGS;
  const T half = (T)0.5;
  T ajj[4];
  for (int k = 0; k < 4; ++k) ajj[k] = (T)As[(j0 + k) * TGS + j0 + k];
  for (int r = r0 + w; r < r1; r += WARPS) {
    const size_t rg = (size_t)e * R + r;
    const size_t base = rg * C + (size_t)g * TGS;
    const char4 t4 = *reinterpret_cast<const char4 *>(t + base + j0);
    const int tj[4] = {t4.x, t4.y, t4.z, t4.w};
    T rj[4];
    for (int k = 0; k < 4; ++k) rj[k] = grad[base + j0 + k];
    const T dd = (T)d[rg * ng + g];
    const T gr = gd[rg];
    // singles + the compacted non-zero list
    T best = std::numeric_limits<T>::infinity();
    int code = 0x7fffffff;
    T gjp[4], gjm[4];
    int cnt = 0;
    for (int k = 0; k < 4; ++k) cnt += tj[k] != 0;
    int off = cnt;  // inclusive scan of the per-lane counts
    for (int o = 1; o < 32; o <<= 1) {
      const int y = __shfl_up_sync(FULL, off, o);
      if (l >= o) off += y;
    }
    const int nnz = __shfl_sync(FULL, off, 31);
    off -= cnt;
    for (int k = 0; k < 4; ++k) {
      const int j = j0 + k;
      if (tj[k] != 0) {
        const T dl = (T)(-2 * tj[k]) * dd;
        take<T>(dl * rj[k] + half * dl * dl * gr * ajj[k], j << 3, best, code);  // FLIP
        const T di = (T)(-tj[k]) * dd;
        gi_w[off] = di * rj[k] + half * di * di * gr * ajj[k];
        if (free_count) take<T>(gi_w[off], 3 | (j << 3), best, code);  // DROP
        tv_w[off] = (T)tj[k];
        ix_w[off] = (short)j;
        ++off;
        gjp[k] = gjm[k] = 0;
      } else {
        const T q = half * dd * dd * gr * ajj[k];
        gjp[k] = dd * rj[k] + q;
        gjm[k] = -dd * rj[k] + q;
        if (free_count) {  // ADD +1 / -1
          take<T>(gjp[k], 4 | (j << 3), best, code);
          take<T>(gjm[k], 4 | (j << 3) | (1 << 17), best, code);
        }
      }
    }
    __syncwarp();
    // one pass over the non-zeros i: c = t_i A_ij; swap(+1) = gi_i - K c + gjp, swap(-1) = gi_i + K c + gjm
    const T kk = dd * dd * gr;
    T s[4] = {0, 0, 0, 0}, m1[4], m2[4];
    int a1[4] = {0, 0, 0, 0}, a2[4] = {0, 0, 0, 0};
    for (int k = 0; k < 4; ++k) m1[k] = m2[k] = std::numeric_limits<T>::infinity();
    for (int q = 0; q < nnz; ++q) {
      const int i = ix_w[q];
      const T ti = tv_w[q], gii = gi_w[q];
      const float4 av = *reinterpret_cast<const float4 *>(As + i * TGS + j0);
      const T c[4] = {ti * (T)av.x, ti * (T)av.y, ti * (T)av.z, ti * (T)av.w};
      for (int k = 0; k < 4; ++k) {
        s[k] += c[k];
        const T v1 = gii - kk * c[k], v2 = gii + kk * c[k];
        if (v1 < m1[k]) {
          m1[k] = v1;
          a1[k] = i;
        }
        if (v2 < m2[k]) {
          m2[k] = v2;
          a2[k] = i;
        }
      }
    }
    T num = 0, tat = 0;
    for (int k = 0; k < 4; ++k) {
      const int j = j0 + k;
      num += rj[k] * (T)tj[k];
      tat += (T)tj[k] * s[k];
      if (tj[k] == 0 && nnz > 0) {
        take<T>(m1[k] + gjp[k], 1 | (a1[k] << 3) | (j << 10), best, code);
        take<T>(m2[k] + gjm[k], 1 | (a2[k] << 3) | (j << 10) | (1 << 17), best, code);
      }
    }
    num = warp_sum<T>(num);
    const T den = gr * warp_sum<T>(tat);
    warp_argmin<T>(best, code);
    if (l == 0) {
      T eps = den > 0 ? -num / den : (T)0;
      const T dn = to_fp16_value(dd + eps);
      eps = dn - dd;
      const T sg = (eps != 0 && dn > 0) ? eps * num + half * eps * eps * den : std::numeric_limits<T>::infinity();
      if (sg < best) {
        best = sg;
        code = 2;
      }
      gain_out[rg * ng + g] = best;
      code_out[rg * ng + g] = code;
      dnew_out[rg * ng + g] = (float)dn;
    }
    __syncwarp();  // the warp's list is rebuilt for its next row
  }
}

template <typename T>
__global__ void greedy_kernel(const T *__restrict__ gain, const T *__restrict__ inter, int K,
                              bool *__restrict__ accept, T *__restrict__ pred) {
  extern __shared__ unsigned char smem_raw[];
  T *acc = reinterpret_cast<T *>(smem_raw);
  const int e = blockIdx.x;
  for (int k = threadIdx.x; k < K; k += blockDim.x) acc[k] = 0;
  __syncthreads();
  T total = 0;
  const T *ge = gain + (size_t)e * K;
  const T *ie = inter + (size_t)e * K * K;
  for (int m = 0; m < K; ++m) {
    const T gm = ge[m];
    const bool ok = gm < 0 && gm + acc[m] < 0;
    if (ok) {
      const T *row = ie + (size_t)m * K;  // I symmetric: row m = column m
      for (int k = m + 1 + threadIdx.x; k < K; k += blockDim.x) acc[k] += row[k];
    }
    if (threadIdx.x == 0) {
      accept[(size_t)e * K + m] = ok;
      if (ok) total += gm + acc[m];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) pred[e] = total;
}

}  // namespace

namespace omk_qad::polish {

template <typename T>
cudaError_t best_move(const T *grad, const int8_t *t, const float *d, const T *gd, const float *a, int E, int R, int C,
                      int rpb, int free_count, T *gain, int *code, float *dnew, cudaStream_t stream) {
  const int ng = C / TGS;
  const dim3 grid(ng, E, (R + rpb - 1) / rpb);
  const size_t sm = TGS * TGS * sizeof(float) + (size_t)WARPS * TGS * (2 * sizeof(T) + sizeof(short));
  cudaError_t err = cudaFuncSetAttribute(best_move_kernel<T>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
  if (err != cudaSuccess) return err;
  best_move_kernel<T><<<grid, WARPS * 32, sm, stream>>>(grad, t, d, gd, a, R, C, rpb, free_count, gain, code, dnew);
  return cudaGetLastError();
}

template <typename T>
cudaError_t greedy_accept(const T *gain, const T *inter, int E, int K, bool *accept, T *pred, cudaStream_t stream) {
  const size_t sm = (size_t)K * sizeof(T);
  cudaError_t err = cudaFuncSetAttribute(greedy_kernel<T>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
  if (err != cudaSuccess) return err;
  greedy_kernel<T><<<E, 512, sm, stream>>>(gain, inter, K, accept, pred);
  return cudaGetLastError();
}

template cudaError_t best_move<float>(const float *, const int8_t *, const float *, const float *, const float *, int,
                                      int, int, int, int, float *, int *, float *, cudaStream_t);
template cudaError_t best_move<double>(const double *, const int8_t *, const float *, const double *, const float *,
                                       int, int, int, int, int, double *, int *, float *, cudaStream_t);
template cudaError_t greedy_accept<float>(const float *, const float *, int, int, bool *, float *, cudaStream_t);
template cudaError_t greedy_accept<double>(const double *, const double *, int, int, bool *, double *, cudaStream_t);

}  // namespace omk_qad::polish
