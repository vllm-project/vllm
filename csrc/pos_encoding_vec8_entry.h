/*
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright contributors to the vLLM project
 *
 * Declarations for the 128-bit vectorized 16-bit RoPE fast path. The kernel
 * templates live in pos_encoding_vec8_kernel.cuh and are instantiated one
 * compilation unit per 16-bit query dtype (pos_encoding_vec8_fp16.cu and
 * pos_encoding_vec8_bf16.cu). pos_encoding_kernels.cu includes only this
 * header and dispatches to the instantiations.
 */

#pragma once

#include <cstdint>

#include <torch/headeronly/core/ScalarType.h>
#include <torch/headeronly/util/BFloat16.h>
#include <torch/headeronly/util/Half.h>

#include "torch_utils.h"

namespace vllm {

#define VLLM_ROPE_VEC8_INPLACE_SIG(QUERY_T)                                    \
  const int64_t* positions, QUERY_T* query, QUERY_T* key,                      \
      const void* cos_sin_cache, torch::headeronly::ScalarType cache_dtype,    \
      int rot_dim, int64_t query_stride, int64_t key_stride,                   \
      int64_t head_stride, int num_heads, int num_kv_heads,                    \
      int64_t rope_dim_offset, bool inverse, bool is_neox, int num_tokens,     \
      int sms, cudaStream_t stream

#define VLLM_ROPE_VEC8_OUT_SIG(QUERY_T)                                        \
  const int64_t* positions, const QUERY_T* query, const QUERY_T* key,          \
      QUERY_T* query_out, QUERY_T* key_out, const void* cos_sin_cache,         \
      torch::headeronly::ScalarType cache_dtype, int rot_dim,                  \
      int64_t query_stride, int64_t key_stride, int64_t query_out_stride,      \
      int64_t key_out_stride, int64_t query_head_stride,                       \
      int64_t key_head_stride, int64_t query_out_head_stride,                  \
      int64_t key_out_head_stride, int num_heads, int num_kv_heads,            \
      int head_size, bool is_neox, int num_tokens, int sms,                    \
      cudaStream_t stream

#define VLLM_ROPE_VEC8_INSTANTIATE(EXT, QUERY_T)                               \
  EXT template void launch_rotary_embedding_vec8<QUERY_T>(                     \
      VLLM_ROPE_VEC8_INPLACE_SIG(QUERY_T));                                    \
  EXT template void launch_rotary_embedding_out_vec8<QUERY_T>(                 \
      VLLM_ROPE_VEC8_OUT_SIG(QUERY_T))

template <typename query_t>
void launch_rotary_embedding_vec8(VLLM_ROPE_VEC8_INPLACE_SIG(query_t));

template <typename query_t>
void launch_rotary_embedding_out_vec8(VLLM_ROPE_VEC8_OUT_SIG(query_t));

VLLM_ROPE_VEC8_INSTANTIATE(extern, c10::Half);
VLLM_ROPE_VEC8_INSTANTIATE(extern, c10::BFloat16);

}  // namespace vllm
