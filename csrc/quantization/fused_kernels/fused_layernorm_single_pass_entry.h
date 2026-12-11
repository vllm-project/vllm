/*
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright contributors to the vLLM project
 *
 * Declarations for the single-pass register-resident CUDA fast path for fused
 * RMSNorm + FP8/INT8 quantization. Kernels live in
 * fused_layernorm_single_pass_kernel.cuh and are instantiated in four thin
 * CUDA-only units split on (mode, input dtype).
 */

#pragma once

#ifndef USE_ROCM

#include <cstdint>

#include <torch/headeronly/core/ScalarType.h>
#include <torch/headeronly/util/BFloat16.h>
#include <torch/headeronly/util/Half.h>

#include "../../torch_utils.h"

namespace vllm {

inline bool can_use_single_pass_rms_norm_quant(
    int64_t num_tokens, int32_t hidden_size, int32_t input_stride,
    void const* out_ptr, void const* input_ptr, void const* weight_ptr,
    void const* residual_ptr) {
  return num_tokens > 0 && hidden_size >= 512 && hidden_size <= 16384 &&
         (hidden_size % 512 == 0) && (input_stride % 8 == 0) &&
         (reinterpret_cast<std::uintptr_t>(out_ptr) % 16 == 0) &&
         (reinterpret_cast<std::uintptr_t>(input_ptr) % 16 == 0) &&
         (reinterpret_cast<std::uintptr_t>(weight_ptr) % 16 == 0) &&
         (residual_ptr == nullptr ||
          reinterpret_cast<std::uintptr_t>(residual_ptr) % 16 == 0);
}

#define VLLM_RMS_NORM_SP_PER_TOKEN_SIG(IN_T)                                   \
  void* out, torch::headeronly::ScalarType out_dtype, float* scales,           \
      IN_T const* input, IN_T const* weight, float const* scale_ub,            \
      float var_epsilon, int32_t hidden_size, int32_t input_stride,            \
      IN_T* residual, int64_t num_tokens, cudaStream_t stream

#define VLLM_RMS_NORM_SP_PER_BLOCK_SIG(IN_T)                                   \
  void* out, torch::headeronly::ScalarType out_dtype, float* scales,           \
      IN_T const* input, IN_T const* weight, float const* scale_ub,            \
      float var_epsilon, int32_t hidden_size, int32_t input_stride,            \
      IN_T* residual, int32_t group_size, bool is_scale_transposed,            \
      int64_t outer_scale_stride, int64_t num_tokens, cudaStream_t stream

#define VLLM_RMS_NORM_SP_PER_TOKEN_INSTANTIATE(EXT, IN_T)                      \
  EXT template void launch_single_pass_per_token_quant<IN_T>(                  \
      VLLM_RMS_NORM_SP_PER_TOKEN_SIG(IN_T))

#define VLLM_RMS_NORM_SP_PER_BLOCK_INSTANTIATE(EXT, IN_T)                      \
  EXT template void launch_single_pass_per_block_quant<IN_T>(                  \
      VLLM_RMS_NORM_SP_PER_BLOCK_SIG(IN_T))

template <typename scalar_in_t>
void launch_single_pass_per_token_quant(
    VLLM_RMS_NORM_SP_PER_TOKEN_SIG(scalar_in_t));

template <typename scalar_in_t>
void launch_single_pass_per_block_quant(
    VLLM_RMS_NORM_SP_PER_BLOCK_SIG(scalar_in_t));

VLLM_RMS_NORM_SP_PER_TOKEN_INSTANTIATE(extern, c10::Half);
VLLM_RMS_NORM_SP_PER_TOKEN_INSTANTIATE(extern, c10::BFloat16);
VLLM_RMS_NORM_SP_PER_BLOCK_INSTANTIATE(extern, c10::Half);
VLLM_RMS_NORM_SP_PER_BLOCK_INSTANTIATE(extern, c10::BFloat16);

}  // namespace vllm

#endif  // !USE_ROCM
