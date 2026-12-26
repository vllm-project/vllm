/*
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright contributors to the vLLM project
 *
 * Declaration of the int4 skinny GEMM and its fused MoE variant, one
 * instantiation per N_in (1..8; 1, 2 or 4 as block_size_m for the MoE op).
 * The API unit only dispatches on N_in and needs this header; the kernels stay
 * in skinny_gemms_int4.cuh, which the per-N_in units instantiate through
 * VLLM_SKINNY_INT4_INSTANTIATE (dense) and VLLM_SKINNY_INT4_MOE_INSTANTIATE
 * (MoE) below, in separate units so they compile in parallel.
 *
 * The parameter list is spelled once here and reused by the declaration, the
 * `extern template` lines and the instantiations, so they cannot drift apart
 * into different overloads.
 */

#pragma once

#include <torch/csrc/stable/tensor.h>

#include <cstdint>
#include <optional>

#define VLLM_SKINNY_INT4_SIG                                            \
  const torch::stable::Tensor &in_a, const torch::stable::Tensor &in_b, \
      const torch::stable::Tensor &in_scale,                            \
      const std::optional<torch::stable::Tensor>&in_zero_points,        \
      const std::optional<torch::stable::Tensor>&in_bias,               \
      const int64_t CuCount, const int64_t group_size

// The fused MoE variant; its N is block_size_m.
#define VLLM_MOE_SKINNY_INT4_SIG                                     \
  const torch::stable::Tensor &a, const torch::stable::Tensor &w,    \
      const torch::stable::Tensor &scales, torch::stable::Tensor &c, \
      const torch::stable::Tensor &expert_ids,                       \
      const std::optional<torch::stable::Tensor>&sorted_token_ids,   \
      const int64_t top_k, const int64_t CuCount, const int64_t group_size

// One instantiation per supported N_in and kernel family; EXT is `extern` to
// name an instantiation that another unit provides, and empty in the unit that
// provides it.
#define VLLM_SKINNY_INT4_DENSE_DECLARE(EXT, N)                \
  EXT template torch::stable::Tensor wvSplitK_int4_g_impl<N>( \
      VLLM_SKINNY_INT4_SIG)

#define VLLM_SKINNY_INT4_MOE_DECLARE(EXT, N)              \
  EXT template void fused_moe_wvSplitK_int4_gemm_impl<N>( \
      VLLM_MOE_SKINNY_INT4_SIG)

#define VLLM_SKINNY_INT4_EXTERN(N) VLLM_SKINNY_INT4_DENSE_DECLARE(extern, N);
#define VLLM_SKINNY_INT4_MOE_EXTERN(N) VLLM_SKINNY_INT4_MOE_DECLARE(extern, N);
#define VLLM_SKINNY_INT4_INSTANTIATE(N) VLLM_SKINNY_INT4_DENSE_DECLARE(, N);
#define VLLM_SKINNY_INT4_MOE_INSTANTIATE(N) VLLM_SKINNY_INT4_MOE_DECLARE(, N);

template <int N>
torch::stable::Tensor wvSplitK_int4_g_impl(VLLM_SKINNY_INT4_SIG);

template <int N>
void fused_moe_wvSplitK_int4_gemm_impl(VLLM_MOE_SKINNY_INT4_SIG);

VLLM_SKINNY_INT4_EXTERN(1)
VLLM_SKINNY_INT4_EXTERN(2)
VLLM_SKINNY_INT4_EXTERN(3)
VLLM_SKINNY_INT4_EXTERN(4)
VLLM_SKINNY_INT4_EXTERN(5)
VLLM_SKINNY_INT4_EXTERN(6)
VLLM_SKINNY_INT4_EXTERN(7)
VLLM_SKINNY_INT4_EXTERN(8)

VLLM_SKINNY_INT4_MOE_EXTERN(1)
VLLM_SKINNY_INT4_MOE_EXTERN(2)
VLLM_SKINNY_INT4_MOE_EXTERN(4)
