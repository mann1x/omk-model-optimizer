// SPDX-License-Identifier: Apache-2.0
// Python binding of omk_qad's IQ4_XS / IQ4_NL CUDA encoder (iq4.cu; omk_qad/iq4.py loads it). All tensor validation,
// allocation, device guard and stream selection live here (host compiler only); iq4.cu holds the kernels and their
// raw-pointer launcher.

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <optional>

#include "iq4_launch.h"

namespace {

at::Tensor pack(const char *name, int block, int nbytes, bool xs, at::Tensor input,
                std::optional<at::Tensor> importance) {
  TORCH_CHECK(input.is_cuda() && input.scalar_type() == at::kFloat && input.dim() == 2 && input.is_contiguous(),
              name, ": input must be a contiguous float32 CUDA [rows, cols] tensor");
  const int64_t rows = input.size(0), cols = input.size(1);
  TORCH_CHECK(cols % block == 0, name, ": cols must be a multiple of ", block);
  const float *imp = nullptr;
  if (importance.has_value()) {
    const auto &i = *importance;
    TORCH_CHECK(i.is_cuda() && i.scalar_type() == at::kFloat && i.dim() == 1 && i.numel() == cols &&
                    i.is_contiguous() && i.device() == input.device(),
                name, ": importance must be a contiguous float32 [cols] tensor on the input's device");
    imp = i.data_ptr<float>();
  }
  c10::cuda::CUDAGuard guard(input.device());
  const int64_t bpr = cols / block, nblocks = rows * bpr;
  auto out = at::empty({rows, bpr, nbytes}, input.options().dtype(at::kByte));
  if (nblocks == 0) return out;
  C10_CUDA_CHECK(omk_qad::iq4::launch(xs, input.data_ptr<float>(), nblocks, bpr, imp, out.data_ptr<uint8_t>(),
                                      c10::cuda::getCurrentCUDAStream()));
  return out;
}

}  // namespace

at::Tensor iq4_xs_pack_cuda(at::Tensor input, std::optional<at::Tensor> importance) {
  return pack("IQ4_XS", omk_qad::iq4::kXsBlock, omk_qad::iq4::kXsBytes, true, input, importance);
}

at::Tensor iq4_nl_pack_cuda(at::Tensor input, std::optional<at::Tensor> importance) {
  return pack("IQ4_NL", omk_qad::iq4::kNlBlock, omk_qad::iq4::kNlBytes, false, input, importance);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("iq4_xs_pack", &iq4_xs_pack_cuda,
             "Encode a contiguous float32 CUDA [rows, cols] tensor (cols a multiple of 256) to IQ4_XS: uint8 "
             "[rows, cols / 256, 136], byte-identical to llama.cpp's quantize_iq4_xs. importance: optional float32 "
             "[cols] E[x^2] (llama-quantize's imatrix convention).",
             pybind11::arg("input"), pybind11::arg("importance") = pybind11::none());
  module.def("iq4_nl_pack", &iq4_nl_pack_cuda,
             "Encode a contiguous float32 CUDA [rows, cols] tensor (cols a multiple of 32) to IQ4_NL: uint8 "
             "[rows, cols / 32, 18], byte-identical to llama.cpp's quantize_iq4_nl. importance as for iq4_xs_pack.",
             pybind11::arg("input"), pybind11::arg("importance") = pybind11::none());
}
