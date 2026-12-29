// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <torch/csrc/stable/library.h>
#include "../torch_utils.h"
#include <cuda_bf16.h>
#include "gdn_replayssm_verify.h"
namespace gdn_ring {
using T = torch::stable::Tensor;
using S = torch::headeronly::ScalarType;

// Only trusted runner metadata is accepted. Slot indices and cumulative
// lengths are device-resident and must follow the ReplaySSM runner contract.
void apply(const T& x, const T& a, const T& b, const T& a_log, const T& bias,
           T& state, T& d, T& k, T& g, const T& start, const T& live,
           const T& slots, const T& cu, T& out, const T& gate, const T& weight,
           double eps, int64_t pad) {
  STD_TORCH_CHECK(x.is_cuda(), "CUDA inputs required");
  auto dev = x.get_device_index();
  torch::stable::accelerator::DeviceGuard const guard(dev);
  const auto* prop = get_device_prop();
  STD_TORCH_CHECK(prop->major == 9 && prop->minor == 0, "requires SM90");
  const T* tensors[] = {&x,  &a,   &b,    &a_log, &bias, &state,
                        &d,  &k,   &g,    &start, &live, &slots,
                        &cu, &out, &gate, &weight};
  for (const T* t : tensors) {
    STD_TORCH_CHECK(t->is_cuda() && t->get_device_index() == dev,
                    "device mismatch");
  }
  for (const T* t : {&x, &a, &b, &gate, static_cast<const T*>(&out)})
    STD_TORCH_CHECK(t->scalar_type() == S::BFloat16,
                    "expected BF16 activations");
  for (const T* t : {&start, &live, &slots, &cu})
    STD_TORCH_CHECK(
        t->dim() == 1 && t->scalar_type() == S::Int && t->stride(0) > 0,
        "expected int32 vector");
  for (const T* t : {&state, &d, &k, &g})
    STD_TORCH_CHECK(t->scalar_type() == S::Float && t->stride(0) > 0,
                    "expected FP32 cache");
  for (const T* t : {&bias, &weight})
    STD_TORCH_CHECK(t->is_contiguous() && (t->scalar_type() == S::BFloat16 ||
                                           t->scalar_type() == S::Float),
                    "expected contiguous BF16 or FP32 bias and weight");
  STD_TORCH_CHECK(
      state.dim() == 4 && d.dim() == 4 && k.dim() == 4 && g.dim() == 3,
      "invalid page ranks");
  const auto v = state.size(1), h = k.size(1), r = d.size(2), n = slots.size(0);
  STD_TORCH_CHECK(h > 0 && v > 0 && v % h == 0 && v <= 1024 && r >= 24 &&
                      r <= 64 && n <= 65536,
                  "invalid GDN ring dimensions");
  STD_TORCH_CHECK(cu.size(0) == n + 1 && cu.stride(0) == 1 &&
                      live.size(0) == state.size(0) &&
                      start.size(0) == state.size(0),
                  "invalid ring tracker lengths");
  STD_TORCH_CHECK(a_log.numel() == v && a_log.scalar_type() == S::Float &&
                      a_log.is_contiguous() && bias.numel() == v &&
                      weight.numel() == 128,
                  "invalid per-head parameters");
  STD_TORCH_CHECK(g.size(0) == state.size(0) && g.size(1) == v &&
                      g.size(2) == r && g.stride(2) == 1 && g.stride(1) == r &&
                      g.stride(0) >= v * r,
                  "invalid G ring");
  for (const T* t : {&state, &d, &k}) {
    const I rows = t == &state ? 128 : r, heads = t == &k ? h : v;
    STD_TORCH_CHECK(
        t->size(0) == state.size(0) && t->size(1) == heads &&
            t->size(2) == rows && t->size(3) == 128 && t->stride(3) == 1 &&
            t->stride(2) == 128 && t->stride(1) == 128 * rows &&
            t->stride(0) >= heads * 128 * rows && t->stride(0) % 4 == 0 &&
            reinterpret_cast<uintptr_t>(t->data_ptr()) % 16 == 0,
        "bad checkpoint or D/K page layout");
  }
  STD_TORCH_CHECK(x.dim() == 2, "expected a packed QKV matrix");
  const auto tokens = x.size(0);
  STD_TORCH_CHECK(tokens <= n * 8 && tokens * v * 128 < INT32_MAX,
                  "speculative batch too large");
  for (const T* t : {&x, &a, &b})
    STD_TORCH_CHECK(t->dim() == 2 && t->size(0) == tokens &&
                        t->size(1) == (t == &x ? (2 * h + v) * 128 : v) &&
                        t->stride(1) == 1,
                    "invalid packed inputs");
  for (const T* t : {&gate, static_cast<const T*>(&out)})
    STD_TORCH_CHECK(t->dim() == 3 && t->size(0) == tokens && t->size(1) == v &&
                        t->size(2) == 128 && t->stride(1) == 128 &&
                        t->stride(2) == 1,
                    "invalid output shape");
  STD_TORCH_CHECK(out.is_contiguous() && gate.stride(0) % 8 == 0 &&
                      reinterpret_cast<uintptr_t>(gate.data_ptr()) % 16 == 0,
                  "invalid output or unaligned gate");
  Args p{};
  p.x = static_cast<const bf*>(x.data_ptr());
  p.a = static_cast<const bf*>(a.data_ptr());
  p.b = static_cast<const bf*>(b.data_ptr());
  p.a_log = static_cast<const float*>(a_log.data_ptr());
  p.bias = bias.data_ptr();
  p.state = static_cast<float*>(state.data_ptr());
  p.d = static_cast<float*>(d.data_ptr());
  p.k = static_cast<float*>(k.data_ptr());
  p.g = static_cast<float*>(g.data_ptr());
  p.start = static_cast<const int*>(start.data_ptr());
  p.committed = static_cast<const int*>(live.data_ptr());
  p.slot = static_cast<const int*>(slots.data_ptr());
  p.cu = static_cast<const int*>(cu.data_ptr());
  p.out = static_cast<bf*>(out.data_ptr());
  p.gate = static_cast<const bf*>(gate.data_ptr());
  p.weight = weight.data_ptr();
  p.xs = x.stride(0);
  p.as = a.stride(0);
  p.bs = b.stride(0);
  p.ss = state.stride(0);
  p.ds = d.stride(0);
  p.ks = k.stride(0);
  p.gs = g.stride(0);
  p.rs = start.stride(0);
  p.cs = live.stride(0);
  p.is = slots.stride(0);
  p.zs = gate.stride(0);
  p.H = h;
  p.V = v;
  p.R = r;
  p.B = 16;
  p.pad = pad;
  p.bias16 = bias.scalar_type() == S::BFloat16;
  p.w16 = weight.scalar_type() == S::BFloat16;
  p.scale = 1.f / sqrtf(128.f);
  p.eps = eps;
  const auto rc = launch(&p, n, get_current_cuda_stream(dev));
  STD_TORCH_CHECK(rc == cudaSuccess, "GDN ring launch failed ",
                  cudaGetErrorString(rc));
}
}  // namespace gdn_ring
STABLE_TORCH_LIBRARY_FRAGMENT(_C, ops) {
  ops.def(
      "gdn_fp32_ring_verify(Tensor x, Tensor a, Tensor b, Tensor a_log, Tensor "
      "bias, Tensor(a!) state, Tensor(b!) d, Tensor(c!) k, Tensor(d!) g, "
      "Tensor start, Tensor live, Tensor slots, Tensor cu, Tensor(e!) out, "
      "Tensor gate, Tensor weight, float eps, int pad) -> ()");
}
STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, ops) {
  ops.impl("gdn_fp32_ring_verify", TORCH_BOX(&gdn_ring::apply));
}
