// SPDX-License-Identifier: Apache-2.0
// Python binding of omk_qad's ternary CUDA kernels (tern.cu; omk_qad/tern_cuda.py loads it). Tensor validation,
// allocation, device guard and stream selection live here (host compiler only).

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <tuple>

#include "tern_launch.h"

namespace {

using omk_qad::tern::kBytes;
using omk_qad::tern::kCodes;
using omk_qad::tern::kGroup;
using omk_qad::tern::kMaxBlock;

bool f32_cuda(const at::Tensor &t) { return t.is_cuda() && t.scalar_type() == at::kFloat && t.is_contiguous(); }

}  // namespace

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> tern_mask_cuda(at::Tensor x, at::Tensor imp,
                                                                           int64_t rows_per_block, int64_t k) {
  TORCH_CHECK(f32_cuda(x) && x.dim() == 2, "tern_mask: contiguous float32 CUDA [rows, cols] expected");
  const int64_t rows = x.size(0), cols = x.size(1);
  TORCH_CHECK(cols % kGroup == 0, "tern_mask: cols must be a multiple of 128, got ", cols);
  const int64_t nb = cols / kGroup, n_groups = rows * nb;
  TORCH_CHECK(k >= 1 && k <= kGroup, "tern_mask: top-K needs 1 <= K <= 128, got ", k);
  const bool weighted = imp.numel() != 0;
  TORCH_CHECK(rows_per_block > 0 && rows % rows_per_block == 0, "tern_mask: ", rows, " rows are not blocks of ",
              rows_per_block);
  if (weighted) {
    TORCH_CHECK(f32_cuda(imp) && imp.device() == x.device() && imp.numel() == (rows / rows_per_block) * cols,
                "tern_mask: imp must be contiguous float32 CUDA [blocks, cols]");
  }
  const c10::cuda::CUDAGuard guard(x.device());
  auto t1 = at::empty({n_groups, kGroup}, x.options());
  auto t2 = weighted ? at::empty({n_groups, kGroup}, x.options()) : at::empty({0}, x.options());
  auto cnt = at::empty({n_groups}, x.options().dtype(at::kInt));
  auto codes = at::empty({n_groups, kCodes}, x.options().dtype(at::kByte));
  if (n_groups == 0) return {t1, t2, cnt, codes};
  C10_CUDA_CHECK(omk_qad::tern::launch_mask(x.data_ptr<float>(), weighted ? imp.data_ptr<float>() : nullptr,
                                            n_groups, rows_per_block * nb, static_cast<int>(nb),
                                            static_cast<int>(k), t1.data_ptr<float>(),
                                            weighted ? t2.data_ptr<float>() : nullptr, cnt.data_ptr<int32_t>(),
                                            codes.data_ptr<uint8_t>(), c10::cuda::getCurrentCUDAStream()));
  return {t1, t2, cnt, codes};
}

at::Tensor tern_unfold_cuda(at::Tensor payload, int64_t rows, int64_t cols, int64_t block, at::Tensor signs,
                            at::Tensor perm, double recip) {
  TORCH_CHECK(payload.is_cuda() && payload.scalar_type() == at::kByte && payload.is_contiguous(),
              "tern_unfold: contiguous uint8 CUDA payload expected");
  TORCH_CHECK(cols > 0 && cols % kGroup == 0 && block >= 1 && block <= kMaxBlock && (block & (block - 1)) == 0 &&
                  cols % block == 0,
              "tern_unfold: cols ", cols, " / block ", block, " (a power of two up to 4096 dividing cols)");
  TORCH_CHECK(rows >= 0 && payload.numel() == rows * (cols / kGroup) * kBytes, "tern_unfold: payload holds ",
              payload.numel(), " bytes, ", rows, " x ", cols, " needs ", rows * (cols / kGroup) * kBytes);
  TORCH_CHECK(f32_cuda(signs) && signs.numel() == cols && signs.device() == payload.device(),
              "tern_unfold: signs must be contiguous float32 CUDA [cols]");
  const bool permuted = perm.numel() != 0;
  if (permuted) {
    TORCH_CHECK(perm.is_cuda() && perm.scalar_type() == at::kLong && perm.is_contiguous() && perm.numel() == cols &&
                    perm.device() == payload.device(),
                "tern_unfold: perm must be contiguous int64 CUDA [cols]");
  }
  const c10::cuda::CUDAGuard guard(payload.device());
  auto out = at::empty({rows, cols}, signs.options());
  if (rows == 0) return out;
  C10_CUDA_CHECK(omk_qad::tern::launch_unfold(payload.data_ptr<uint8_t>(), rows, static_cast<int>(cols),
                                              static_cast<int>(block), signs.data_ptr<float>(),
                                              permuted ? perm.data_ptr<int64_t>() : nullptr,
                                              static_cast<float>(recip), out.data_ptr<float>(),
                                              c10::cuda::getCurrentCUDAStream()));
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("tern_mask", &tern_mask_cuda,
             "Group-wise part of ternarize() top:K: (t1, t2, cnt, codes) of float32 CUDA x [rows, cols]; imp = "
             "stacked floored importance [blocks, cols] or an empty tensor.",
             pybind11::arg("x"), pybind11::arg("imp"), pybind11::arg("rows_per_block"), pybind11::arg("k"));
  module.def("tern_unfold", &tern_unfold_cuda,
             "PQ2_0 payload -> served float32 [rows, cols] in the model's basis and column order: decode, the "
             "blockwise Walsh-Hadamard transform * recip, * signs, scattered by perm (empty = identity).",
             pybind11::arg("payload"), pybind11::arg("rows"), pybind11::arg("cols"), pybind11::arg("block"),
             pybind11::arg("signs"), pybind11::arg("perm"), pybind11::arg("recip"));
}
