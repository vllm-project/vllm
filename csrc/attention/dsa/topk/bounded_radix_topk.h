// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Single source of truth for bounded_radix_topk TopK variants.
// Declarations, C++ dispatch arms, and CMake per-TopK translation units are
// all derived from VLLM_FOR_EACH_BOUNDED_RADIX_TOPK below.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace vllm::bounded_radix_topk {

#define VLLM_FOR_EACH_BOUNDED_RADIX_TOPK(VLLM_BOUNDED_TOPK_VARIANT) \
  VLLM_BOUNDED_TOPK_VARIANT(512)                                    \
  VLLM_BOUNDED_TOPK_VARIANT(1024)                                   \
  VLLM_BOUNDED_TOPK_VARIANT(2048)

#define VLLM_DECLARE_BOUNDED_RADIX_TOPK(TOPK)                              \
  void launch_bounded_radix_topk_##TOPK(                                   \
      const float* input, const int32_t* lengths, int32_t* output,         \
      int64_t num_rows, int64_t stride, uint32_t max_cols,                 \
      cudaStream_t stream);                                                \
  void launch_bounded_radix_topk_##TOPK(                                   \
      const __nv_bfloat16* input, const int32_t* lengths, int32_t* output, \
      int64_t num_rows, int64_t stride, uint32_t max_cols,                 \
      cudaStream_t stream);

VLLM_FOR_EACH_BOUNDED_RADIX_TOPK(VLLM_DECLARE_BOUNDED_RADIX_TOPK)

#undef VLLM_DECLARE_BOUNDED_RADIX_TOPK

template <int TopK>
constexpr bool is_supported_bounded_radix_topk() {
  return false
#define VLLM_CHECK_BOUNDED_RADIX_TOPK(TOPK) || (TopK == (TOPK))
      VLLM_FOR_EACH_BOUNDED_RADIX_TOPK(VLLM_CHECK_BOUNDED_RADIX_TOPK)
#undef VLLM_CHECK_BOUNDED_RADIX_TOPK
          ;
}

template <int TopK, typename InT>
inline void launch_bounded_radix_topk(const InT* input, const int32_t* lengths,
                                      int32_t* output, int64_t num_rows,
                                      int64_t stride, uint32_t max_cols,
                                      cudaStream_t stream) {
  static_assert(is_supported_bounded_radix_topk<TopK>(),
                "TopK missing from VLLM_FOR_EACH_BOUNDED_RADIX_TOPK");
#define VLLM_DISPATCH_BOUNDED_RADIX_TOPK(TOPK)                                 \
  if constexpr (TopK == (TOPK)) {                                              \
    launch_bounded_radix_topk_##TOPK(input, lengths, output, num_rows, stride, \
                                     max_cols, stream);                        \
    return;                                                                    \
  }
  VLLM_FOR_EACH_BOUNDED_RADIX_TOPK(VLLM_DISPATCH_BOUNDED_RADIX_TOPK)
#undef VLLM_DISPATCH_BOUNDED_RADIX_TOPK
}

}  // namespace vllm::bounded_radix_topk
