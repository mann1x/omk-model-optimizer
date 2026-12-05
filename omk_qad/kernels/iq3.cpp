// SPDX-License-Identifier: Apache-2.0
// Python binding of omk_qad's IQ3_XXS / IQ3_S CUDA encoder (iq3.cu; omk_qad/iq3.py loads it with its tables). All
// tensor validation, allocation, device guard and stream selection live here (host compiler only); iq3.cu holds the
// kernel and its raw-pointer launcher.

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <optional>

#include "iq3_launch.h"

at::Tensor iq3_pack_cuda(at::Tensor input, std::optional<at::Tensor> importance, bool s, at::Tensor grid,
                         at::Tensor kmap, at::Tensor neigh) {
  const char *name = s ? "IQ3_S" : "IQ3_XXS";
  TORCH_CHECK(input.is_cuda() && input.scalar_type() == at::kFloat && input.dim() == 2 && input.is_contiguous(),
              name, ": input must be a contiguous float32 CUDA [rows, cols] tensor");
  const int64_t rows = input.size(0), cols = input.size(1);
  TORCH_CHECK(cols % 256 == 0, name, ": cols must be a multiple of 256");
  for (const auto *tab : {&grid, &kmap, &neigh})
    TORCH_CHECK(tab->is_cuda() && tab->scalar_type() == at::kInt && tab->is_contiguous() &&
                    tab->device() == input.device(),
                name, ": tables must be contiguous int32 tensors on the input's device");
  TORCH_CHECK(grid.numel() == (s ? 512 : 256) && kmap.numel() == omk_qad::iq3::kKmap, name, ": wrong table sizes");
  const float *imp = nullptr;
  if (importance.has_value()) {
    const auto &i = *importance;
    TORCH_CHECK(i.is_cuda() && i.scalar_type() == at::kFloat && i.dim() == 1 && i.numel() == cols &&
                    i.is_contiguous() && i.device() == input.device(),
                name, ": importance must be a contiguous float32 [cols] tensor on the input's device");
    imp = i.data_ptr<float>();
  }
  c10::cuda::CUDAGuard guard(input.device());
  const int64_t bpr = cols / 256, nblocks = rows * bpr;
  const int nbytes = s ? omk_qad::iq3::kSBytes : omk_qad::iq3::kXxsBytes;
  auto out = at::zeros({rows, bpr, nbytes}, input.options().dtype(at::kByte));
  if (nblocks == 0) return out;
  C10_CUDA_CHECK(omk_qad::iq3::launch(s, input.data_ptr<float>(), nblocks, bpr, imp, grid.data_ptr<int>(),
                                      kmap.data_ptr<int>(), neigh.data_ptr<int>(), out.data_ptr<uint8_t>(),
                                      c10::cuda::getCurrentCUDAStream()));
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("iq3_pack", &iq3_pack_cuda,
             "Encode a contiguous float32 CUDA [rows, cols] tensor (cols a multiple of 256) to IQ3_XXS (s=False: uint8 "
             "[rows, cols / 256, 98]) or IQ3_S (s=True: [.., 110]), byte-identical to llama.cpp's quantize_iq3_xxs / "
             "quantize_iq3_s. importance: optional float32 [cols] E[x^2]; grid / kmap / neigh: omk_qad.iq3 tables.",
             pybind11::arg("input"), pybind11::arg("importance"), pybind11::arg("s"), pybind11::arg("grid"),
             pybind11::arg("kmap"), pybind11::arg("neigh"));
}
