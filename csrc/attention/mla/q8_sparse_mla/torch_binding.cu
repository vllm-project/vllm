// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include "core/registration.h"
#include "torch_utils.h"

#include <torch/csrc/stable/library.h>

#include <climits>
#include <cmath>
#include <numbers>

// CUTLASS promotes missing-field warnings in PyModuleDef to errors on GCC.
REGISTER_EXTENSION(_q8_sparse_mla)

#include "upstream/kernel.cuh"

namespace vllm_q8_sparse {
using torch::headeronly::ScalarType;
using torch::stable::Tensor;

struct ByteRange {
  uintptr_t begin, end;

  bool overlaps(ByteRange other) const {
    return begin < other.end && other.begin < end;
  }
};

void prefill(const Tensor& q, const Tensor& kv, const Tensor& indices,
             const Tensor& q_scale, const Tensor& kv_scale,
             const Tensor& topk_length, double sm_scale, const Tensor& out,
             const Tensor& max_logits, const Tensor& lse) {
  STD_TORCH_CHECK(
      q.is_cuda() && q.dim() == 3 && q.size(1) == 64 && q.size(2) == 576,
      "q must be CUDA [Sq,64,576]");
  const auto device = q.get_device_index();
  const auto check = [device](const Tensor& tensor, ScalarType dtype,
                              const char* name) {
    STD_TORCH_CHECK(tensor.is_cuda() && tensor.get_device_index() == device,
                    name, " must share q's CUDA device");
    STD_TORCH_CHECK(tensor.scalar_type() == dtype, name,
                    " has incorrect dtype");
    STD_TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
    auto ptr = reinterpret_cast<uintptr_t>(tensor.data_ptr());
    return ByteRange{ptr, ptr + tensor.numel() * tensor.element_size()};
  };

  const auto output = check(out, ScalarType::BFloat16, "out");
  const auto maxima = check(max_logits, ScalarType::Float, "max_logits");
  const auto logsumexp = check(lse, ScalarType::Float, "lse");
  STD_TORCH_CHECK(!output.overlaps(maxima) && !output.overlaps(logsumexp) &&
                      !maxima.overlaps(logsumexp),
                  "outputs must not overlap");
  const auto queries = check(q, ScalarType::Float8_e4m3fn, "q");
  const auto keys = check(kv, ScalarType::Float8_e4m3fn, "kv");
  STD_TORCH_CHECK((queries.begin | keys.begin | output.begin | maxima.begin |
                   logsumexp.begin) %
                          16 ==
                      0,
                  "q, kv and outputs require 16-byte alignment");
  for (auto input : {queries, keys, check(indices, ScalarType::Int, "indices"),
                     check(q_scale, ScalarType::Float, "q_scale"),
                     check(kv_scale, ScalarType::Float, "kv_scale"),
                     check(topk_length, ScalarType::Int, "topk_length")}) {
    STD_TORCH_CHECK(!output.overlaps(input) && !maxima.overlaps(input) &&
                        !logsumexp.overlaps(input),
                    "outputs must not overlap inputs");
  }

  const auto n = q.size(0);
  STD_TORCH_CHECK(
      indices.dim() == 3 && indices.size(0) == n && indices.size(1) == 1,
      "indices must be [Sq,1,TopK]");
  const auto topk = indices.size(2);
  STD_TORCH_CHECK(
      n > 0 && topk > 0 && topk % 128 == 0 && indices.numel() <= INT_MAX,
      "expected nonempty queries and a multiple of 128 TopK "
      "with int32 offsets");
  STD_TORCH_CHECK(kv.dim() == 3 && kv.size(1) == 1 && kv.size(2) == 576 &&
                      kv.size(0) >= topk && kv.size(0) <= INT_MAX,
                  "kv must be [Skv,1,576] including TopK zero sentinel rows");
  STD_TORCH_CHECK(topk_length.sizes().equals({n}), "topk_length must be [Sq]");
  STD_TORCH_CHECK(q_scale.numel() == 1 && kv_scale.numel() == 1,
                  "expected scalar Q and KV scales");
  STD_TORCH_CHECK(out.sizes().equals({n, 64, 512}) &&
                      max_logits.sizes().equals({n, 64}) &&
                      lse.sizes().equals({n, 64}),
                  "incorrect output shape");
  STD_TORCH_CHECK(std::isfinite(sm_scale) && sm_scale > 0,
                  "sm_scale must be finite and positive");

  torch::stable::accelerator::DeviceGuard guard(device);
  const auto* props = get_device_prop();
  STD_TORCH_CHECK(props->major == 9 && props->minor == 0,
                  "Q8 sparse prefill requires SM90");
  SparseMlaQ8Kv8PrefillParams params{};
  params.s_q = n;
  params.s_kv = kv.size(0);
  params.h_q = 64;
  params.h_kv = 1;
  params.d_qk = 576;
  params.d_v = 512;
  params.topk = topk;
  params.sm_scale_div_log2 =
      static_cast<float>(sm_scale) * std::numbers::log2e_v<float>;
  params.q = static_cast<const uint8_t*>(q.data_ptr());
  params.kv = static_cast<const uint8_t*>(kv.data_ptr());
  params.indices = static_cast<int*>(indices.data_ptr());
  params.topk_length = static_cast<int*>(topk_length.data_ptr());
  params.q_scale_ptr = static_cast<const float*>(q_scale.data_ptr());
  params.kv_scale_ptr = static_cast<const float*>(kv_scale.data_ptr());
  params.stride_q_s_q = 64 * 576;
  params.stride_q_h_q = 576;
  params.stride_kv_s_kv = 576;
  params.stride_kv_h_kv = 576;
  params.stride_indices_s_q = topk;
  params.stride_indices_h_kv = topk;
  params.out = static_cast<cutlass::bfloat16_t*>(out.data_ptr());
  params.max_logits = static_cast<float*>(max_logits.data_ptr());
  params.lse = static_cast<float*>(lse.data_ptr());
  params.stream = get_current_cuda_stream(device);
  sm90::fwd::run_sparse_mla_q8kv8_prefill_kernel<576, true, false>(params);
}
}  // namespace vllm_q8_sparse

STABLE_TORCH_LIBRARY(_vllm_q8_sparse, m) {
  m.def(
      "prefill(Tensor q, Tensor kv, Tensor indices, Tensor q_scale, "
      "Tensor kv_scale, Tensor topk_length, float sm_scale, Tensor(a!) out, "
      "Tensor(b!) max_logits, Tensor(c!) lse) -> ()");
}
STABLE_TORCH_LIBRARY_IMPL(_vllm_q8_sparse, CUDA, m) {
  m.impl("prefill", TORCH_BOX(&vllm_q8_sparse::prefill));
}
