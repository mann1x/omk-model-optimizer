// SPDX-License-Identifier: Apache-2.0
// Python binding of the bm-934 KTQ3_0 prototype kernels (ktq3.cu; omk_qad/ktq3_cuda.py loads it).

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <tuple>

#include "ktq3_launch.h"

namespace k = omk_qad::ktq3;

namespace {
bool u8_cuda(const at::Tensor &t) { return t.is_cuda() && t.scalar_type() == at::kByte && t.is_contiguous(); }
bool f32_cuda(const at::Tensor &t) { return t.is_cuda() && t.scalar_type() == at::kFloat && t.is_contiguous(); }
int block_bytes(int64_t fmt) {
  return fmt == k::kFmtKTQ3 ? 54 : fmt == k::kFmtPTQ1 ? 28 : fmt == k::kFmtKTQ3A ? 56 : 72;
}
}  // namespace

// x float32 [K] (K % 128 == 0) -> uint8 [K / 32 * 36]
at::Tensor quantize_q8x(at::Tensor x) {
  TORCH_CHECK(f32_cuda(x) && x.numel() % 128 == 0, "quantize_q8x: contiguous float32 CUDA, K % 128 == 0");
  const c10::cuda::CUDAGuard guard(x.device());
  auto y = at::empty({x.numel() / 32 * k::kQ8Bytes}, x.options().dtype(at::kByte));
  C10_CUDA_CHECK(k::launch_quantize_q8x(x.data_ptr<float>(), y.data_ptr(), static_cast<int>(x.numel() / 32),
                                        c10::cuda::getCurrentCUDAStream()));
  return y;
}

// w uint8 [rows, K / 128 * bytes], y = quantize_q8x(x) -> float32 [rows]
at::Tensor mmv(at::Tensor w, at::Tensor y, int64_t fmt, int64_t lpr) {
  TORCH_CHECK(u8_cuda(w) && w.dim() == 2 && u8_cuda(y), "mmv: contiguous uint8 CUDA weights [rows, bytes], q8 y");
  TORCH_CHECK(fmt >= 0 && fmt <= 3 && (lpr == 8 || lpr == 16 || lpr == 32), "mmv: fmt 0..3, lpr 8/16/32");
  const int bb = block_bytes(fmt);
  TORCH_CHECK(w.size(1) % bb == 0, "mmv: row bytes not a multiple of the block");
  const int64_t nitems = w.size(1) / bb;
  TORCH_CHECK(y.numel() == nitems * 4 * k::kQ8Bytes, "mmv: activation length != K");
  const c10::cuda::CUDAGuard guard(w.device());
  auto out = at::empty({w.size(0)}, w.options().dtype(at::kFloat));
  C10_CUDA_CHECK(k::launch_mmv(static_cast<int>(fmt), w.data_ptr<uint8_t>(), y.data_ptr(), out.data_ptr<float>(),
                               static_cast<int>(w.size(0)), static_cast<int>(nitems), static_cast<int>(lpr),
                               c10::cuda::getCurrentCUDAStream()));
  return out;
}

// KTQ3_0 bytes [rows, K / 128 * 54] -> float16 [rows, K]
at::Tensor dequant_ktq3(at::Tensor w) {
  TORCH_CHECK(u8_cuda(w) && w.dim() == 2 && w.size(1) % 54 == 0, "dequant_ktq3: uint8 CUDA [rows, K/128*54]");
  const c10::cuda::CUDAGuard guard(w.device());
  const int64_t nitems = w.numel() / 54;
  auto out = at::empty({w.size(0), w.size(1) / 54 * 128}, w.options().dtype(at::kHalf));
  C10_CUDA_CHECK(k::launch_dequant_ktq3(w.data_ptr<uint8_t>(), out.data_ptr(), nitems,
                                        c10::cuda::getCurrentCUDAStream()));
  return out;
}

void read_bw(at::Tensor p, at::Tensor sink) {
  TORCH_CHECK(p.is_cuda() && p.is_contiguous() && p.nbytes() % 16 == 0, "read_bw: CUDA tensor, bytes % 16 == 0");
  const c10::cuda::CUDAGuard guard(p.device());
  int sms = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, p.get_device()));
  C10_CUDA_CHECK(k::launch_read(p.data_ptr(), static_cast<int64_t>(p.nbytes() / 16),
                                reinterpret_cast<uint32_t *>(sink.data_ptr()), sms,
                                c10::cuda::getCurrentCUDAStream()));
}

namespace {
int dt_code(at::ScalarType t) {
  TORCH_CHECK(t == at::kFloat || t == at::kHalf || t == at::kBFloat16, "r15_fused: float32 / float16 / bfloat16");
  return t == at::kHalf ? k::kDtF16 : t == at::kBFloat16 ? k::kDtBF16 : k::kDtF32;
}
}  // namespace

// The whole r15 grid search of ternary._table_quant in one kernel. w [rows, n] (n % 128 == 0) float32 / float16 /
// bfloat16, contiguous, 16-byte aligned; imp float32 [M, 128] tiled over the groups (group g uses row g % M) or
// empty = unweighted. starts: bit mask of ternary.GRID_STARTS run (7 = all); lpg: lanes per 128-group (4 / 8 / 16:
// the sum order, so the bits, depend on it). want_qd: returns (q float32 [rows, n / 128, 128], d float32 [rows, n / 128]); else
// (values [rows, n] in out_dtype, empty).
std::tuple<at::Tensor, at::Tensor> r15_fused(at::Tensor w, at::Tensor imp, int64_t iters, bool want_qd,
                                             at::ScalarType out_dtype, int64_t starts, int64_t lpg) {
  TORCH_CHECK(w.is_cuda() && w.is_contiguous() && w.dim() == 2 && w.size(1) % 128 == 0,
              "r15_fused: contiguous CUDA w [rows, n], n % 128 == 0");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0, "r15_fused: w must be 16-byte aligned");
  TORCH_CHECK(iters >= 0, "r15_fused: iters >= 0");
  TORCH_CHECK(starts >= 1 && starts <= 7, "r15_fused: starts = a non-empty bit mask of the 3 GRID_STARTS");
  TORCH_CHECK(lpg == 4 || lpg == 8 || lpg == 16, "r15_fused: lpg 4 / 8 / 16");
  const int64_t ngroups = w.numel() / 128;
  const bool weighted = imp.numel() != 0;
  if (weighted) {
    TORCH_CHECK(f32_cuda(imp) && imp.numel() % 128 == 0 && ngroups % (imp.numel() / 128) == 0 &&
                    reinterpret_cast<uintptr_t>(imp.data_ptr()) % 16 == 0,
                "r15_fused: imp float32 CUDA [M, 128], 16-byte aligned, M dividing the group count");
    TORCH_CHECK(imp.device() == w.device(), "r15_fused: imp on w's device");
  }
  const c10::cuda::CUDAGuard guard(w.device());
  const auto fo = w.options().dtype(at::kFloat);
  at::Tensor a, b;
  if (want_qd) {
    a = at::empty({w.size(0), w.size(1) / 128, 128}, fo);
    b = at::empty({w.size(0), w.size(1) / 128}, fo);
  } else {
    a = at::empty({w.size(0), w.size(1)}, w.options().dtype(out_dtype));
    b = at::empty({0}, fo);
  }
  C10_CUDA_CHECK(k::launch_r15_fused(dt_code(w.scalar_type()), dt_code(out_dtype), w.data_ptr(),
                                     weighted ? imp.data_ptr<float>() : nullptr, ngroups,
                                     weighted ? imp.numel() / 128 : 1, static_cast<int>(iters),
                                     static_cast<int>(starts), static_cast<int>(lpg),
                                     want_qd ? a.data_ptr<float>() : nullptr, want_qd ? b.data_ptr<float>() : nullptr,
                                     want_qd ? nullptr : a.data_ptr(), c10::cuda::getCurrentCUDAStream()));
  return {a, b};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("quantize_q8x", &quantize_q8x);
  m.def("mmv", &mmv);
  m.def("dequant_ktq3", &dequant_ktq3);
  m.def("read_bw", &read_bw);
  m.def("r15_fused", &r15_fused);
}
