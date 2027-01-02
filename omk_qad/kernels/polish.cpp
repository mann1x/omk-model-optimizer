// SPDX-License-Identifier: Apache-2.0
// Python binding of the K-FAC ternary polish kernels (polish.cu; omk_qad/kfac_polish_cuda.py loads it). Tensor
// validation, allocation, device guard and stream selection live here (host compiler only).
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <vector>

#include "polish_launch.h"

namespace {

void ok(cudaError_t e, const char *what) { TORCH_CHECK(e == cudaSuccess, what, ": ", cudaGetErrorString(e)); }

}  // namespace

std::vector<at::Tensor> best_move(at::Tensor grad, at::Tensor t, at::Tensor d, at::Tensor gd, at::Tensor a,
                                  int64_t rpb, bool free_count) {
  TORCH_CHECK(grad.is_cuda() && grad.is_contiguous() && grad.dim() == 3, "grad [E, R, C] contiguous CUDA");
  TORCH_CHECK(grad.scalar_type() == at::kFloat || grad.scalar_type() == at::kDouble, "grad float32 / float64");
  TORCH_CHECK(t.scalar_type() == at::kChar && t.is_contiguous() && t.sizes() == grad.sizes(), "t int8 like grad");
  TORCH_CHECK(d.scalar_type() == at::kFloat && d.is_contiguous() && d.dim() == 3, "d float32 [E, R, C/128]");
  TORCH_CHECK(a.scalar_type() == at::kFloat && a.is_contiguous() && a.dim() == 3, "a float32 [E, C, C]");
  TORCH_CHECK(gd.scalar_type() == grad.scalar_type() && gd.is_contiguous() && gd.dim() == 2, "gd [E, R] grad dtype");
  const int E = grad.size(0), R = grad.size(1), C = grad.size(2);
  TORCH_CHECK(C % 128 == 0 && a.size(0) == E && a.size(1) == C && a.size(2) == C, "a shape");
  TORCH_CHECK(d.size(0) == E && d.size(1) == R && d.size(2) == C / 128 && gd.size(0) == E && gd.size(1) == R, "shapes");
  TORCH_CHECK(rpb >= 1, "rows per block");
  const c10::cuda::CUDAGuard guard(grad.device());
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  auto gain = at::empty({E, R, C / 128}, grad.options());
  auto code = at::empty({E, R, C / 128}, grad.options().dtype(at::kInt));
  auto dnew = at::empty({E, R, C / 128}, grad.options().dtype(at::kFloat));
  if (grad.scalar_type() == at::kFloat)
    ok(omk_qad::polish::best_move<float>(grad.data_ptr<float>(), t.data_ptr<int8_t>(), d.data_ptr<float>(),
                                         gd.data_ptr<float>(), a.data_ptr<float>(), E, R, C, (int)rpb,
                                         (int)free_count, gain.data_ptr<float>(), code.data_ptr<int>(), dnew.data_ptr<float>(), stream),
       "best_move");
  else
    ok(omk_qad::polish::best_move<double>(grad.data_ptr<double>(), t.data_ptr<int8_t>(), d.data_ptr<float>(),
                                          gd.data_ptr<double>(), a.data_ptr<float>(), E, R, C, (int)rpb,
                                          (int)free_count, gain.data_ptr<double>(), code.data_ptr<int>(), dnew.data_ptr<float>(),
                                          stream),
       "best_move");
  return {gain, code, dnew};
}

std::vector<at::Tensor> greedy_accept(at::Tensor gain, at::Tensor inter) {
  TORCH_CHECK(gain.is_cuda() && gain.is_contiguous() && gain.dim() == 2, "gain [E, K] contiguous CUDA");
  TORCH_CHECK(gain.scalar_type() == at::kFloat || gain.scalar_type() == at::kDouble, "gain float32 / float64");
  TORCH_CHECK(inter.scalar_type() == gain.scalar_type() && inter.is_contiguous() && inter.dim() == 3, "inter [E,K,K]");
  const int E = gain.size(0), K = gain.size(1);
  TORCH_CHECK(inter.size(0) == E && inter.size(1) == K && inter.size(2) == K, "inter shape");
  const c10::cuda::CUDAGuard guard(gain.device());
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  auto accept = at::zeros({E, K}, gain.options().dtype(at::kBool));
  auto pred = at::zeros({E}, gain.options());
  if (gain.scalar_type() == at::kFloat)
    ok(omk_qad::polish::greedy_accept<float>(gain.data_ptr<float>(), inter.data_ptr<float>(), E, K,
                                             accept.data_ptr<bool>(), pred.data_ptr<float>(), stream),
       "greedy_accept");
  else
    ok(omk_qad::polish::greedy_accept<double>(gain.data_ptr<double>(), inter.data_ptr<double>(), E, K,
                                              accept.data_ptr<bool>(), pred.data_ptr<double>(), stream),
       "greedy_accept");
  return {accept, pred};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("best_move", &best_move, "best flip / swap / scale (+ drop / add with free_count) move per (expert, row, 128-group)",
        py::arg("grad"), py::arg("t"), py::arg("d"), py::arg("gd"), py::arg("a"), py::arg("rpb"),
        py::arg("free_count") = false);
  m.def("greedy_accept", &greedy_accept, "sequential exact-interaction accept of sorted candidates per expert");
}
