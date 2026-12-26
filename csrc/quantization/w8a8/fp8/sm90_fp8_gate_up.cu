// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <cuda.h>
#include <cudaTypedefs.h>
#include <torch/csrc/stable/library.h>

#include "torch_utils.h"
#include "sm90_fp8_gate_up.cuh"

namespace {
using torch::headeronly::ScalarType;
using torch::stable::Tensor;
using vllm::sm90_gate_up::gate_up_kernel;
using vllm::sm90_gate_up::StreamStorage;

CUtensorMap make_map(void* ptr, CUtensorMapDataType type, uint64_t cols,
                     uint64_t rows, uint64_t stride, uint32_t box_cols,
                     uint32_t box_rows, CUtensorMapSwizzle swizzle) {
  static const auto encode = [] {
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult status;
    auto err = cudaGetDriverEntryPointByVersion(
        "cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &status);
    STD_TORCH_CHECK(err == cudaSuccess && status == cudaDriverEntryPointSuccess,
                    "Cannot resolve cuTensorMapEncodeTiled");
    return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(fn);
  }();
  CUtensorMap desc;
  const cuuint64_t dims[] = {cols, rows}, strides[] = {stride};
  const cuuint32_t box[] = {box_cols, box_rows}, steps[] = {1, 1};
  auto result = encode(&desc, type, 2, ptr, dims, strides, box, steps,
                       CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle,
                       CU_TENSOR_MAP_L2_PROMOTION_NONE,
                       CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  STD_TORCH_CHECK(result == CUDA_SUCCESS, "Cannot encode gate/up tensor map: ",
                  static_cast<int>(result));
  return desc;
}

void sm90_fp8_gate_up(Tensor& out, const Tensor& x, const Tensor& w,
                      const Tensor& sx, const Tensor& sw, bool round_silu) {
  for (const auto* t : {&x, &w, &sx, &sw, static_cast<const Tensor*>(&out)}) {
    STD_TORCH_CHECK(t->is_cuda() &&
                        t->get_device_index() == x.get_device_index() &&
                        t->dim() == 2 &&
                        (reinterpret_cast<uintptr_t>(t->data_ptr()) % 16) == 0,
                    "Expected 16-byte aligned matrices on one CUDA device");
  }
  const int64_t m = x.size(0), n = out.size(1);
  STD_TORCH_CHECK(x.scalar_type() == ScalarType::Float8_e4m3fn &&
                      w.scalar_type() == ScalarType::Float8_e4m3fn &&
                      sx.scalar_type() == ScalarType::Float &&
                      sw.scalar_type() == ScalarType::Float &&
                      out.scalar_type() == ScalarType::BFloat16,
                  "Expected E4M3 inputs, FP32 scales and BF16 output");
  STD_TORCH_CHECK(
      m > 0 && m <= INT_MAX - 127 && x.size(1) == 4096 &&
          (n > 0 && n <= 12288 && n % 128 == 0) && out.size(0) == m &&
          w.size(0) == 2 * n && w.size(1) == 4096 && sx.size(0) == m &&
          sx.size(1) == 32 && sw.size(0) == 2 * n / 128 && sw.size(1) == 32,
      "Invalid GLM gate/up shapes");
  STD_TORCH_CHECK(
      x.is_contiguous() && w.is_contiguous() && sw.is_contiguous() &&
          out.is_contiguous() && sx.stride(0) == 1 && sx.stride(1) >= m &&
          sx.stride(1) % 4 == 0,
      "Expected contiguous tensors and column-major TMA-aligned X scales");

  const torch::stable::accelerator::DeviceGuard guard(x.get_device_index());
  const auto* props = get_device_prop();
  STD_TORCH_CHECK(props->major == 9 && props->minor == 0, "Expected SM90");
  auto tx = make_map(x.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8, 4096, m, 4096,
                     128, 128, CU_TENSOR_MAP_SWIZZLE_128B);
  auto tw = make_map(w.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8, 4096, 2 * n,
                     4096, 128, 128, CU_TENSOR_MAP_SWIZZLE_128B);
  auto ts = make_map(sx.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, m, 32,
                     sx.stride(1) * sizeof(float), 128, 1,
                     CU_TENSOR_MAP_SWIZZLE_NONE);
  auto th = make_map(out.mutable_data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
                     n, m, 2 * n, 64, 64, CU_TENSOR_MAP_SWIZZLE_128B);
  auto kernel = round_silu ? gate_up_kernel<true> : gate_up_kernel<false>;
  auto err =
      cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                           sizeof(StreamStorage));
  STD_TORCH_CHECK(err == cudaSuccess, cudaGetErrorString(err));
  const int tasks = ((m + 127) / 128) * (n / 128);
  const auto stream = get_current_cuda_stream(x.get_device_index());
  kernel<<<std::min(tasks, props->multiProcessorCount), 384,
           sizeof(StreamStorage), stream>>>(m, n, sw.const_data_ptr<float>(),
                                            tx, tw, ts, th);
  err = cudaGetLastError();
  STD_TORCH_CHECK(err == cudaSuccess, cudaGetErrorString(err));
}
}  // namespace

STABLE_TORCH_LIBRARY_FRAGMENT(_C, m) {
  m.def(
      "sm90_fp8_gate_up(Tensor! out, Tensor x, Tensor w, Tensor sx, Tensor sw, "
      "bool round_silu) "
      "-> ()");
}

STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, m) {
  m.impl("sm90_fp8_gate_up", TORCH_BOX(&sm90_fp8_gate_up));
}
