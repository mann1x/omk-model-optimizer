// SPDX-License-Identifier: Apache-2.0
// Q8_0 CUDA encoder for omk_qad: llama.cpp's quantize_row_q8_0_ref (ggml-quants.c), operation by operation in
// float32, so the payload is byte-identical to libggml's (omk_qad/q8.py has the torch reference). llama-quantize
// ignores the imatrix for Q8_0, so there is no importance argument.
//
// One thread per 32-value block: amax over the block in order, d = amax / 127, id = d ? 1 / d : 0, codes
// roundf(x * id) as int8 (round half away from zero, as roundf). The fp16 scale is written as ONE aligned 16-bit
// store: ptxas (12.6, 12.8) compiles a byte store of a cvt.f16 result to F2I.U8.F16 -- the half's VALUE truncated to
// an integer -- which zeroes the scale's low byte (bug-832 / bug-966; gate the built .so with
// `cuobjdump -sass | grep -c F2I.U8.F16` == 0).

// No torch / ATen / c10 header may appear here: nvcc's front end (cudafe++ 13.x) mangles torch's headers, so all
// tensor handling lives in q8.cpp (host compiler only) and this file exports a raw-pointer launcher (q8_launch.h).
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "q8_launch.h"

namespace {

constexpr int kBlock = 32;
constexpr int kBytes = 34;  // fp16 d + 32 int8 codes
constexpr int kThreads = 256;

__global__ void q8_0_encode(const float *__restrict__ x, int64_t nblocks, uint8_t *__restrict__ out) {
  const int64_t b = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= nblocks) return;
  const float *xb = x + b * kBlock;
  float amax = 0.f;
  for (int j = 0; j < kBlock; ++j) amax = fmaxf(amax, fabsf(xb[j]));  // MAX(amax, fabsf(v))
  const float d = __fdiv_rn(amax, 127.f);                                // amax / ((1 << 7) - 1)
  const float id = d != 0.f ? __fdiv_rn(1.f, d) : 0.f;                  // d ? 1.0f/d : 0.0f
  uint8_t *p = out + b * kBytes;
  *reinterpret_cast<uint16_t *>(p) = __half_as_ushort(__float2half_rn(d));  // GGML_FP32_TO_FP16, one u16 store
  for (int j = 0; j < kBlock; ++j) {
    const float r = roundf(__fmul_rn(xb[j], id));
    // libggml's `(int8_t)roundf(x0)` is a float -> int conversion; on x86 (cvttss2si, what llama-quantize runs) a
    // value that is not finite or out of int32 range becomes INT32_MIN, whose low byte is 0. It happens when d is a
    // float32 SUBNORMAL (amax < ~1.5e-36, e.g. the 7.8e-38 dead rows of merged experts): 1/d overflows to inf, x * inf
    // = inf. CUDA's cvt saturates instead (inf -> 0xFF here), so emulate x86 explicitly (bm-910 Q8_0 mismatch,
    // 2026-12-09). The fp16 scale of such a block is 0, so both payloads DECODE to 0 -- only the bytes differed.
    const int32_t v = (r >= -2147483648.f && r < 2147483648.f) ? static_cast<int32_t>(r) : INT32_MIN;
    p[2 + j] = static_cast<uint8_t>(v);
  }
}

}  // namespace

static_assert(kBlock == omk_qad::q8::kBlock && kBytes == omk_qad::q8::kBytes, "q8_launch.h out of sync");

cudaError_t omk_qad::q8::launch(const float *x, int64_t nblocks, uint8_t *out, cudaStream_t stream) {
  if (nblocks <= 0) return cudaSuccess;
  const int64_t grid = (nblocks + kThreads - 1) / kThreads;
  q8_0_encode<<<static_cast<unsigned>(grid), kThreads, 0, stream>>>(x, nblocks, out);
  return cudaGetLastError();
}
