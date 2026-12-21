// SPDX-License-Identifier: Apache-2.0
// Host-side entry point of r15s16.cu (bm-934 KTQ3 r15s16 grid quant, bit-exact with ternary._subscale_quant).
#pragma once

#include <cuda_runtime.h>
#include <stdint.h>

namespace omk_qad {
namespace ktq3 {

constexpr int kS16DtF32 = 0;  // input element types
constexpr int kS16DtF16 = 1;
constexpr int kS16DtBF16 = 2;

struct R15S16Params {  // float32 values of ternary.SUBSCALE_STARTS / SUBSCALE_SUPER (passed by the wrapper)
  float starts[8];
  float supers[4];
  int nstarts;
  int nsupers;
};

// w [nsub, 16] (in_dt; nsub % 16 == 0, 16-byte aligned), imp float32 [mimp, 128] tiled over the 128-groups
// (nullptr = unweighted); w32: torch's 256-sum order for a tensor of >= 16 super-groups (else the 64-lane order).
// q != nullptr: q float32 [nsub, 16], d float32 [nsub], big float32 [nsub / 16], k uint8 [nsub];
// else v float32 [nsub, 16] = q * d.
cudaError_t launch_r15s16(int in_dt, const void *w, const float *imp, int64_t nsub, int64_t mimp, int iters,
                          const R15S16Params &p, bool w32, float *q, float *d, float *big, uint8_t *k, float *v,
                          cudaStream_t s);

}  // namespace ktq3
}  // namespace omk_qad
