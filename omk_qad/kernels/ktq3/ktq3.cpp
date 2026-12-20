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

// w float32 [rows, ng, 128]; imp float32 [M, 128] (M groups, broadcast as grp % M) or empty; d float32 [rows, ng]
std::tuple<at::Tensor, at::Tensor, at::Tensor> r15_round(at::Tensor w, at::Tensor imp, at::Tensor d, bool want_q) {
  TORCH_CHECK(f32_cuda(w) && w.size(-1) == 128 && f32_cuda(d) && d.numel() * 128 == w.numel(),
              "r15_round: float32 CUDA w [.., 128], d [..]");
  const bool weighted = imp.numel() != 0;
  TORCH_CHECK(!weighted || (f32_cuda(imp) && imp.numel() % 128 == 0 && (w.numel() / 128) % (imp.numel() / 128) == 0),
              "r15_round: imp float32 CUDA [M, 128] with M dividing the group count");
  const c10::cuda::CUDAGuard guard(w.device());
  auto num = at::empty_like(w), den = at::empty_like(w);
  auto q = want_q ? at::empty_like(w) : at::empty({0}, w.options());
  C10_CUDA_CHECK(k::launch_r15_round(w.data_ptr<float>(), weighted ? imp.data_ptr<float>() : nullptr,
                                     d.data_ptr<float>(), w.numel(), weighted ? static_cast<int>(imp.numel() / 128) : 0,
                                     want_q ? q.data_ptr<float>() : nullptr, num.data_ptr<float>(),
                                     den.data_ptr<float>(), c10::cuda::getCurrentCUDAStream()));
  return {q, num, den};
}

at::Tensor r15_err(at::Tensor w, at::Tensor imp, at::Tensor q, at::Tensor d) {
  TORCH_CHECK(f32_cuda(w) && f32_cuda(q) && q.numel() == w.numel() && f32_cuda(d) && d.numel() * 128 == w.numel(),
              "r15_err: float32 CUDA w, q [.., 128], d [..]");
  const bool weighted = imp.numel() != 0;
  TORCH_CHECK(!weighted || (f32_cuda(imp) && (w.numel() / 128) % (imp.numel() / 128) == 0), "r15_err: imp");
  const c10::cuda::CUDAGuard guard(w.device());
  auto err = at::empty_like(w);
  C10_CUDA_CHECK(k::launch_r15_err(w.data_ptr<float>(), weighted ? imp.data_ptr<float>() : nullptr,
                                   q.data_ptr<float>(), d.data_ptr<float>(), w.numel(),
                                   weighted ? static_cast<int>(imp.numel() / 128) : 0, err.data_ptr<float>(),
                                   c10::cuda::getCurrentCUDAStream()));
  return err;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("quantize_q8x", &quantize_q8x);
  m.def("mmv", &mmv);
  m.def("dequant_ktq3", &dequant_ktq3);
  m.def("read_bw", &read_bw);
  m.def("r15_round", &r15_round);
  m.def("r15_err", &r15_err);
}
