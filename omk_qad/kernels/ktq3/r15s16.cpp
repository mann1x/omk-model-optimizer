// SPDX-License-Identifier: Apache-2.0
// Python binding of r15s16.cu (bm-934 KTQ3 r15s16 grid quant; omk_qad/ktq3_cuda.py loads it as its own extension,
// so the r15 extension's build and bits are untouched).

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <tuple>
#include <vector>

#include "r15s16_launch.h"

namespace k = omk_qad::ktq3;

// ternary._subscale_quant(w, "r15s16", imp, iters) on CUDA. w [rows, n] (n % 256 == 0) float32 / float16 /
// bfloat16, contiguous, 16-byte aligned; imp float32 [M, 128] tiled over the 128-groups (group g uses row g % M) or
// empty; starts / supers: the float32 values of SUBSCALE_STARTS / SUBSCALE_SUPER. want_qd: returns (q float32
// [rows, n / 16, 16], d float32 [rows, n / 16], D float32 [rows, n / 256], k uint8 [rows, n / 16]); else
// (values float32 [rows, n], empty, empty, empty).
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> r15s16_quant(at::Tensor w, at::Tensor imp, int64_t iters,
                                                                         bool want_qd, std::vector<double> starts,
                                                                         std::vector<double> supers) {
  TORCH_CHECK(w.is_cuda() && w.is_contiguous() && w.dim() == 2 && w.size(1) % 256 == 0,
              "r15s16_quant: contiguous CUDA w [rows, n], n % 256 == 0");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0, "r15s16_quant: w must be 16-byte aligned");
  const auto st = w.scalar_type();
  TORCH_CHECK(st == at::kFloat || st == at::kHalf || st == at::kBFloat16, "r15s16_quant: float32 / float16 / bfloat16");
  TORCH_CHECK(iters >= 0, "r15s16_quant: iters >= 0");
  TORCH_CHECK(!starts.empty() && starts.size() <= 8 && !supers.empty() && supers.size() <= 4,
              "r15s16_quant: 1..8 starts, 1..4 super factors");
  const int64_t nsub = w.numel() / 16;
  const int64_t ngroups = w.numel() / 128;
  const bool weighted = imp.numel() != 0;
  if (weighted) {
    TORCH_CHECK(imp.is_cuda() && imp.scalar_type() == at::kFloat && imp.is_contiguous() && imp.numel() % 128 == 0 &&
                    ngroups % (imp.numel() / 128) == 0 && reinterpret_cast<uintptr_t>(imp.data_ptr()) % 16 == 0,
                "r15s16_quant: imp float32 CUDA [M, 128], 16-byte aligned, M dividing the 128-group count");
    TORCH_CHECK(imp.device() == w.device(), "r15s16_quant: imp on w's device");
  }
  k::R15S16Params p{};
  p.nstarts = static_cast<int>(starts.size());
  p.nsupers = static_cast<int>(supers.size());
  for (size_t i = 0; i < starts.size(); ++i) p.starts[i] = static_cast<float>(starts[i]);
  for (size_t i = 0; i < supers.size(); ++i) p.supers[i] = static_cast<float>(supers[i]);
  const c10::cuda::CUDAGuard guard(w.device());
  const auto fo = w.options().dtype(at::kFloat);
  const int64_t rows = w.size(0), n = w.size(1);
  at::Tensor q, d, big, kk, v;
  if (want_qd) {
    q = at::empty({rows, n / 16, 16}, fo);
    d = at::empty({rows, n / 16}, fo);
    big = at::empty({rows, n / 256}, fo);
    kk = at::empty({rows, n / 16}, w.options().dtype(at::kByte));
  } else {
    q = at::empty({rows, n}, fo);
    d = at::empty({0}, fo);
    big = at::empty({0}, fo);
    kk = at::empty({0}, w.options().dtype(at::kByte));
  }
  if (nsub == 0) return {q, d, big, kk};
  const int dt = st == at::kHalf ? k::kS16DtF16 : st == at::kBFloat16 ? k::kS16DtBF16 : k::kS16DtF32;
  const bool w32 = nsub / 16 >= 16;  // torch's block width for a 256-sum over that many outputs (see r15s16.cu)
  C10_CUDA_CHECK(k::launch_r15s16(dt, w.data_ptr(), weighted ? imp.data_ptr<float>() : nullptr, nsub,
                                  weighted ? imp.numel() / 128 : 1, static_cast<int>(iters), p, w32,
                                  want_qd ? q.data_ptr<float>() : nullptr, want_qd ? d.data_ptr<float>() : nullptr,
                                  want_qd ? big.data_ptr<float>() : nullptr, want_qd ? kk.data_ptr<uint8_t>() : nullptr,
                                  want_qd ? nullptr : q.data_ptr<float>(), c10::cuda::getCurrentCUDAStream()));
  return {q, d, big, kk};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("r15s16_quant", &r15s16_quant); }
