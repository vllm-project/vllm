// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Entry-point declarations for the low-SMEM (<48 KiB) bounded radix TopK
// kernel. Each TopK value is instantiated in its own thin translation unit
// (bounded_radix_topk_k{512,1024,2048}.cu) so nvcc compiles them in parallel.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace vllm::bounded_radix_topk {

#define VLLM_DECLARE_BOUNDED_RADIX_TOPK(TOPK)                              \
  void launch_bounded_radix_topk_##TOPK(                                   \
      const float* input, const int32_t* lengths, int32_t* output,         \
      int64_t num_rows, int64_t stride, uint32_t max_cols,                 \
      cudaStream_t stream);                                                \
  void launch_bounded_radix_topk_##TOPK(                                   \
      const __nv_bfloat16* input, const int32_t* lengths, int32_t* output, \
      int64_t num_rows, int64_t stride, uint32_t max_cols,                 \
      cudaStream_t stream)

VLLM_DECLARE_BOUNDED_RADIX_TOPK(512);
VLLM_DECLARE_BOUNDED_RADIX_TOPK(1024);
VLLM_DECLARE_BOUNDED_RADIX_TOPK(2048);

#undef VLLM_DECLARE_BOUNDED_RADIX_TOPK

template <int TopK, typename InT>
inline void launch_bounded_radix_topk(const InT* input, const int32_t* lengths,
                                      int32_t* output, int64_t num_rows,
                                      int64_t stride, uint32_t max_cols,
                                      cudaStream_t stream) {
  if constexpr (TopK == 512) {
    launch_bounded_radix_topk_512(input, lengths, output, num_rows, stride,
                                  max_cols, stream);
  } else if constexpr (TopK == 1024) {
    launch_bounded_radix_topk_1024(input, lengths, output, num_rows, stride,
                                   max_cols, stream);
  } else {
    static_assert(TopK == 2048, "Unsupported TopK for bounded_radix_topk");
    launch_bounded_radix_topk_2048(input, lengths, output, num_rows, stride,
                                   max_cols, stream);
  }
}

}  // namespace vllm::bounded_radix_topk
