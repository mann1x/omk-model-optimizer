// SPDX-License-Identifier: Apache-2.0
// Python binding of omk_qad's Q2_K..Q6_K and Q4_0/Q4_1/Q5_0/Q5_1 CUDA encoders (kquant.cu; omk_qad/kquant.py loads
// it). All tensor validation, allocation, device guard and stream selection live here (host compiler only);
// kquant.cu holds the kernels and their raw-pointer launcher.

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <optional>

#include "kquant_launch.h"

namespace {

using namespace omk_qad::kquant;

at::Tensor pack(const char *name, int block, int nbytes, int which, at::Tensor input,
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
  at::Tensor sig;  // legacy types with an imatrix: per-row sigma2 scratch, alive until the encode kernel has run
  if (which >= 40 && imp) sig = at::empty({rows}, input.options());
  C10_CUDA_CHECK(omk_qad::kquant::launch(which, input.data_ptr<float>(), rows, cols, nblocks, bpr, imp,
                                         sig.defined() ? sig.data_ptr<float>() : nullptr, out.data_ptr<uint8_t>(),
                                         c10::cuda::getCurrentCUDAStream()));
  return out;
}

}  // namespace

at::Tensor q2_k_pack_cuda(at::Tensor input, std::optional<at::Tensor> importance) {
  return pack("Q2_K", kQK, kQ2Bytes, 2, input, importance);
}

at::Tensor q3_k_pack_cuda(at::Tensor input, std::optional<at::Tensor> importance) {
  return pack("Q3_K", kQK, kQ3Bytes, 3, input, importance);
}

at::Tensor q4_k_pack_cuda(at::Tensor input, std::optional<at::Tensor> importance) {
  return pack("Q4_K", kQK, kQ4Bytes, 4, input, importance);
}

at::Tensor q5_k_pack_cuda(at::Tensor input, std::optional<at::Tensor> importance) {
  return pack("Q5_K", kQK, kQ5Bytes, 5, input, importance);
}

at::Tensor q6_k_pack_cuda(at::Tensor input, std::optional<at::Tensor> importance) {
  return pack("Q6_K", kQK, kQ6Bytes, 6, input, importance);
}

at::Tensor q4_0_pack_cuda(at::Tensor input, std::optional<at::Tensor> importance) {
  return pack("Q4_0", kLeg, kQ40Bytes, 40, input, importance);
}

at::Tensor q4_1_pack_cuda(at::Tensor input, std::optional<at::Tensor> importance) {
  return pack("Q4_1", kLeg, kQ41Bytes, 41, input, importance);
}

at::Tensor q5_0_pack_cuda(at::Tensor input, std::optional<at::Tensor> importance) {
  return pack("Q5_0", kLeg, kQ50Bytes, 50, input, importance);
}

at::Tensor q5_1_pack_cuda(at::Tensor input, std::optional<at::Tensor> importance) {
  return pack("Q5_1", kLeg, kQ51Bytes, 51, input, importance);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("q4_k_pack", &q4_k_pack_cuda,
             "Encode a contiguous float32 CUDA [rows, cols] tensor (cols a multiple of 256) to Q4_K: uint8 "
             "[rows, cols / 256, 144], byte-identical to llama.cpp's quantize_q4_K. importance: optional float32 "
             "[cols] E[x^2] (llama-quantize's imatrix convention; without it the quantize_row_q4_K_ref path).",
             pybind11::arg("input"), pybind11::arg("importance") = pybind11::none());
  module.def("q5_k_pack", &q5_k_pack_cuda,
             "Encode to Q5_K: uint8 [rows, cols / 256, 176], byte-identical to llama.cpp's quantize_q5_K. "
             "importance as for q4_k_pack.",
             pybind11::arg("input"), pybind11::arg("importance") = pybind11::none());
  module.def("q6_k_pack", &q6_k_pack_cuda,
             "Encode to Q6_K: uint8 [rows, cols / 256, 210], byte-identical to llama.cpp's quantize_q6_K. "
             "importance as for q4_k_pack.",
             pybind11::arg("input"), pybind11::arg("importance") = pybind11::none());
  module.def("q2_k_pack", &q2_k_pack_cuda, "Encode to Q2_K: uint8 [rows, cols / 256, 84] (quantize_q2_K).",
             pybind11::arg("input"), pybind11::arg("importance") = pybind11::none());
  module.def("q3_k_pack", &q3_k_pack_cuda, "Encode to Q3_K: uint8 [rows, cols / 256, 110] (quantize_q3_K).",
             pybind11::arg("input"), pybind11::arg("importance") = pybind11::none());
  module.def("q4_0_pack", &q4_0_pack_cuda, "Encode to Q4_0: uint8 [rows, cols / 32, 18] (quantize_q4_0).",
             pybind11::arg("input"), pybind11::arg("importance") = pybind11::none());
  module.def("q4_1_pack", &q4_1_pack_cuda, "Encode to Q4_1: uint8 [rows, cols / 32, 20] (quantize_q4_1).",
             pybind11::arg("input"), pybind11::arg("importance") = pybind11::none());
  module.def("q5_0_pack", &q5_0_pack_cuda, "Encode to Q5_0: uint8 [rows, cols / 32, 22] (quantize_q5_0).",
             pybind11::arg("input"), pybind11::arg("importance") = pybind11::none());
  module.def("q5_1_pack", &q5_1_pack_cuda, "Encode to Q5_1: uint8 [rows, cols / 32, 24] (quantize_q5_1).",
             pybind11::arg("input"), pybind11::arg("importance") = pybind11::none());
}
