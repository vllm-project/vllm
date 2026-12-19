// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include <limits>
#include <optional>

#include <torch/csrc/stable/library.h>
#include "torch_utils.h"
#include "dispatch.h"

namespace vllm::dsv41_wo_a {
namespace {
using torch::headeronly::ScalarType;
using torch::stable::Tensor;

Launch* select_tile(int rows) {
  if (rows <= 16) return &project<16, true>;
  if (rows <= 32) return &project<32, true>;
  if (rows <= 64) return &project<64, true>;
  if (rows <= 96) return &project<32, true>;
  if (rows <= 128) return &project<128, false>;
  if (rows <= 256) return &project<32, true>;
  return &project<64, true>;
}

void project_out(Tensor& out, const Tensor& x, const Tensor& sx,
                 const Tensor& w, const Tensor& sw) {
  STD_TORCH_CHECK(x.is_cuda() && x.dim() == 3, "expected CUDA X[T,8,4096]");
  torch::stable::accelerator::DeviceGuard guard(x.get_device_index());
  const auto* device = get_device_prop();
  STD_TORCH_CHECK(device->major == 9 && device->minor == 0,
                  "DSV4.1 CUTLASS wo_a requires SM90");
  const int64_t rows = x.size(0);
  const auto shape = [](const Tensor& t, int64_t a, int64_t b, int64_t c) {
    return t.dim() == 3 && t.size(0) == a && t.size(1) == b && t.size(2) == c;
  };
  STD_TORCH_CHECK(shape(x, rows, kGroups, kInput) &&
                      shape(sx, rows, kGroups, kInput / 128) &&
                      shape(w, kGroups, kOutput, kInput) &&
                      shape(sw, kGroups, kOutput / 128, kInput / 128) &&
                      shape(out, rows, kGroups, kOutput),
                  "invalid wo_a shape");
  STD_TORCH_CHECK(x.scalar_type() == ScalarType::Float8_e4m3fn &&
                      w.scalar_type() == ScalarType::Float8_e4m3fn &&
                      sx.scalar_type() == ScalarType::Float &&
                      sw.scalar_type() == ScalarType::Float &&
                      out.scalar_type() == ScalarType::BFloat16,
                  "invalid wo_a dtype");
  STD_TORCH_CHECK(x.is_contiguous() && w.is_contiguous() &&
                      sw.is_contiguous() && out.is_contiguous(),
                  "wo_a operands, weight scales and output must be contiguous");
  for (const Tensor* t : {&x, &sx, &w, &sw, static_cast<const Tensor*>(&out)}) {
    STD_TORCH_CHECK(
        t->device() == x.device() &&
            reinterpret_cast<uintptr_t>(t->data_ptr()) % 16 == 0,
        "wo_a tensors must share a CUDA device and be 16-byte aligned");
  }
  if (!rows) return;
  const int64_t pitch = (rows + 3) / 4 * 4;
  STD_TORCH_CHECK(pitch <= std::numeric_limits<int>::max() / (kInput / 128) &&
                      sx.stride(0) == 1 && sx.stride(2) == pitch &&
                      sx.stride(1) == pitch * (kInput / 128),
                  "expected wo_a scales backed by [8,32,round_up(T,4)]");
  std::optional<Tensor> scratch;
  auto workspace = [&](size_t bytes) {
    scratch = torch::stable::new_empty(x, {static_cast<int64_t>(bytes)},
                                       ScalarType::Byte);
    return scratch->mutable_data_ptr();
  };
  auto error = select_tile(rows)(
      x.data_ptr(), sx.const_data_ptr<float>(), w.data_ptr(),
      sw.const_data_ptr<float>(), out.mutable_data_ptr(), rows,
      x.get_device_index(), device->multiProcessorCount, workspace,
      get_current_cuda_stream(x.get_device_index()));
  STD_TORCH_CHECK(error == nullptr, "CUTLASS DSV4.1 wo_a failed: ", error);
}
}  // namespace

STABLE_TORCH_LIBRARY_FRAGMENT(_C, ops) {
  ops.def(
      "dsv41_cutlass_wo_a(Tensor(a!) out, Tensor x, Tensor x_scale, "
      "Tensor weight, Tensor weight_scale) -> ()");
}
STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, ops) {
  ops.impl("dsv41_cutlass_wo_a", TORCH_BOX(&project_out));
}
}  // namespace vllm::dsv41_wo_a
