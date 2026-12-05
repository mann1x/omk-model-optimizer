// SPDX-License-Identifier: Apache-2.0
// Python binding of omk_qad's IQ2_XXS / IQ2_XS / IQ2_S CUDA encoder (iq2.cu; omk_qad/iq2.py loads it with its tables).
// All tensor validation, allocation, device guard and stream selection live here (host compiler only); iq2.cu holds
// the kernel and its raw-pointer launcher.

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <optional>

#include "iq2_launch.h"

at::Tensor iq2_pack_cuda(at::Tensor input, std::optional<at::Tensor> importance, int64_t kind, at::Tensor grid,
                         at::Tensor kmap, at::Tensor neigh) {
  using omk_qad::iq2::kKmap;
  TORCH_CHECK(kind >= 0 && kind <= 2, "iq2_pack: kind must be 0 (IQ2_XXS), 1 (IQ2_XS) or 2 (IQ2_S), got ", kind);
  const bool s = kind == 2;
  const char *name = kind == 0 ? "IQ2_XXS" : kind == 1 ? "IQ2_XS" : "IQ2_S";
  const int64_t grid_n = kind == 0 ? 256 : kind == 1 ? 512 : 1024;
  TORCH_CHECK(input.is_cuda() && input.scalar_type() == at::kFloat && input.dim() == 2 && input.is_contiguous(),
              name, ": input must be a contiguous float32 CUDA [rows, cols] tensor");
  const int64_t rows = input.size(0), cols = input.size(1);
  TORCH_CHECK(cols % 256 == 0, name, ": cols must be a multiple of 256");
  TORCH_CHECK(grid.is_cuda() && grid.scalar_type() == at::kByte && grid.is_contiguous() &&
                  grid.device() == input.device() && grid.numel() == grid_n * 8,
              name, ": grid must be a contiguous uint8 [", grid_n, ", 8] tensor on the input's device");
  for (const auto *tab : {&kmap, &neigh})
    TORCH_CHECK(tab->is_cuda() && tab->scalar_type() == at::kInt && tab->is_contiguous() &&
                    tab->device() == input.device(),
                name, ": kmap / neigh must be contiguous int32 tensors on the input's device");
  TORCH_CHECK(kmap.numel() == kKmap, name, ": kmap must have ", kKmap, " entries");
  const float *imp = nullptr;
  if (importance.has_value()) {
    const auto &i = *importance;
    TORCH_CHECK(i.is_cuda() && i.scalar_type() == at::kFloat && i.dim() == 1 && i.numel() == cols &&
                    i.is_contiguous() && i.device() == input.device(),
                name, ": importance must be a contiguous float32 [cols] tensor on the input's device");
    imp = i.data_ptr<float>();
  }
  TORCH_CHECK(s || imp, name, ": requires an importance matrix (llama.cpp: 'missing quantization weights')");
  c10::cuda::CUDAGuard guard(input.device());
  const int64_t bpr = cols / 256, nblocks = rows * bpr;
  const int nbytes = kind == 0 ? omk_qad::iq2::kXxsBytes : kind == 1 ? omk_qad::iq2::kXsBytes : omk_qad::iq2::kSBytes;
  auto out = at::zeros({rows, bpr, nbytes}, input.options().dtype(at::kByte));
  if (nblocks == 0) return out;
  C10_CUDA_CHECK(omk_qad::iq2::launch(static_cast<int>(kind), input.data_ptr<float>(), nblocks, bpr, imp,
                                      grid.data_ptr<uint8_t>(), kmap.data_ptr<int>(), neigh.data_ptr<int>(),
                                      out.data_ptr<uint8_t>(), c10::cuda::getCurrentCUDAStream()));
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("iq2_pack", &iq2_pack_cuda,
             "Encode a contiguous float32 CUDA [rows, cols] tensor (cols a multiple of 256) to IQ2_XXS (kind=0: uint8 "
             "[rows, cols / 256, 66]), IQ2_XS (kind=1: [.., 74]) or IQ2_S (kind=2: [.., 82]), byte-identical to "
             "llama.cpp's quantize_iq2_xxs / quantize_iq2_xs / quantize_iq2_s. importance: float32 [cols] E[x^2] "
             "(mandatory for IQ2_XXS and IQ2_XS); grid / kmap / neigh: omk_qad.iq2 tables of that type.",
             pybind11::arg("input"), pybind11::arg("importance"), pybind11::arg("kind"), pybind11::arg("grid"),
             pybind11::arg("kmap"), pybind11::arg("neigh"));
}
