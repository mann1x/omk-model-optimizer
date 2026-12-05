// SPDX-License-Identifier: Apache-2.0
// Python binding of omk_qad's Q8_0 CUDA encoder (q8.cu; omk_qad/q8.py loads it). All tensor validation, allocation,
// device guard and stream selection live here (host compiler only); q8.cu holds the kernel and its raw-pointer launcher.

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include "q8_launch.h"

namespace {

using omk_qad::q8::kBlock;
using omk_qad::q8::kBytes;

}  // namespace

at::Tensor q8_0_pack_cuda(at::Tensor input) {
  TORCH_CHECK(input.is_cuda() && input.scalar_type() == at::kFloat && input.dim() == 2 && input.is_contiguous(),
              "q8_0_pack: contiguous float32 CUDA [rows, cols] expected");
  const int64_t rows = input.size(0), cols = input.size(1);
  TORCH_CHECK(cols % kBlock == 0, "q8_0_pack: cols must be a multiple of 32, got ", cols);
  const c10::cuda::CUDAGuard guard(input.device());
  const int64_t nblocks = rows * (cols / kBlock);
  auto out = at::empty({rows, cols / kBlock, kBytes}, input.options().dtype(at::kByte));
  if (nblocks == 0) return out;
  C10_CUDA_CHECK(omk_qad::q8::launch(input.data_ptr<float>(), nblocks, out.data_ptr<uint8_t>(),
                                     c10::cuda::getCurrentCUDAStream()));
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("q8_0_pack", &q8_0_pack_cuda,
             "Encode a contiguous float32 CUDA [rows, cols] tensor (cols a multiple of 32) to Q8_0: uint8 "
             "[rows, cols / 32, 34], byte-identical to llama.cpp's quantize_row_q8_0_ref (llama-quantize ignores the "
             "imatrix for Q8_0).",
             pybind11::arg("input"));
}
