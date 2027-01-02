// SPDX-License-Identifier: Apache-2.0
// Launchers of the K-FAC ternary polish kernels (polish.cu), called from polish.cpp (host compiler only).
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

namespace omk_qad::polish {

template <typename T>
cudaError_t best_move(const T *grad, const int8_t *t, const float *d, const T *gd, const float *a, int E, int R, int C,
                      int rpb, int free_count, T *gain, int *code, float *dnew, cudaStream_t stream);

template <typename T>
cudaError_t greedy_accept(const T *gain, const T *inter, int E, int K, bool *accept, T *pred, cudaStream_t stream);

}  // namespace omk_qad::polish
