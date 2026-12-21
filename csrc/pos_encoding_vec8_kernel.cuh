/*
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright contributors to the vLLM project
 *
 * Include-only 128-bit vectorized 2D (token, head_tile) RoPE kernels for
 * 16-bit query/key tensors. Instantiated per query dtype in
 * pos_encoding_vec8_fp16.cu and pos_encoding_vec8_bf16.cu.
 */

#pragma once

#include <algorithm>
#include <cstdint>

#include "dispatch_utils.h"
#include "pos_encoding_vec8_entry.h"
#include "quantization/vectorization.cuh"

namespace vllm {

template <typename cache_t>
__device__ __forceinline__ void load_cos_sin_vec8(
    const cache_t* __restrict__ ptr, int vec_idx, float (&dst)[8],
    bool negate) {
  if constexpr (sizeof(cache_t) == 2) {
    auto v = reinterpret_cast<const vec_n_t<cache_t, 8>*>(ptr)[vec_idx];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float f = static_cast<float>(v.val[i]);
      dst[i] = negate ? -f : f;
    }
  } else {
    // Load two 16-byte chunks so 4-byte cache_t only needs 16-byte alignment.
    auto v0 = reinterpret_cast<const vec_n_t<cache_t, 4>*>(ptr)[vec_idx * 2];
    auto v1 =
        reinterpret_cast<const vec_n_t<cache_t, 4>*>(ptr)[vec_idx * 2 + 1];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float f0 = static_cast<float>(v0.val[i]);
      float f1 = static_cast<float>(v1.val[i]);
      dst[i] = negate ? -f0 : f0;
      dst[4 + i] = negate ? -f1 : f1;
    }
  }
}

// Vectorized 128-bit in-place RoPE for 16-bit query/key tensors when embed_dim
// and all row/head offsets are multiples of 8 elements (16-byte aligned).
// Parallelizes over both tokens (blockIdx.x) and head tiles (blockIdx.y),
// caching cos/sin in registers across all heads handled by a thread.
template <typename scalar_t, typename cache_t, bool IS_NEOX>
__global__ void rotary_embedding_vec8_kernel(
    const int64_t* __restrict__ positions, scalar_t* __restrict__ query,
    scalar_t* __restrict__ key, const cache_t* __restrict__ cos_sin_cache,
    const int rot_dim, const int64_t query_stride, const int64_t key_stride,
    const int64_t head_stride, const int num_heads, const int num_kv_heads,
    const int64_t rope_dim_offset, const bool inverse,
    const int heads_per_block) {
  static_assert(sizeof(scalar_t) == 2,
                "rotary_embedding_vec8_kernel requires 16-bit scalar_t");
  using vec8_t = vec_n_t<scalar_t, 8>;

  const int embed_dim = rot_dim >> 1;
  const int vec_embed = embed_dim >> 3;
  const int total_heads = num_heads + (key != nullptr ? num_kv_heads : 0);

  const int head_start = blockIdx.y * heads_per_block;
  if (head_start >= total_heads) return;

  const int vec_idx = threadIdx.x % vec_embed;
  const int local_head = threadIdx.x / vec_embed;
  const int local_heads_stride = blockDim.x / vec_embed;
  if (local_head >= local_heads_stride) return;

  const int token_idx = blockIdx.x;
  const int64_t pos = positions[token_idx];
  const cache_t* cos_ptr = cos_sin_cache + pos * rot_dim;
  const cache_t* sin_ptr = cos_ptr + embed_dim;

  float cos_f[8];
  float sin_f[8];
  load_cos_sin_vec8(cos_ptr, vec_idx, cos_f, false);
  load_cos_sin_vec8(sin_ptr, vec_idx, sin_f, inverse);

  const int head_end = min(head_start + heads_per_block, total_heads);
  for (int h = head_start + local_head; h < head_end; h += local_heads_stride) {
    scalar_t* base =
        (h < num_heads)
            ? (query + token_idx * query_stride + h * head_stride +
               rope_dim_offset)
            : (key + token_idx * key_stride + (h - num_heads) * head_stride +
               rope_dim_offset);
    if constexpr (IS_NEOX) {
      vec8_t* px = reinterpret_cast<vec8_t*>(base + vec_idx * 8);
      vec8_t* py = reinterpret_cast<vec8_t*>(base + embed_dim + vec_idx * 8);
      vec8_t vx = *px;
      vec8_t vy = *py;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float xf = static_cast<float>(vx.val[i]);
        const float yf = static_cast<float>(vy.val[i]);
        vx.val[i] = static_cast<scalar_t>(xf * cos_f[i] - yf * sin_f[i]);
        vy.val[i] = static_cast<scalar_t>(yf * cos_f[i] + xf * sin_f[i]);
      }
      *px = vx;
      *py = vy;
    } else {
      vec8_t* p = reinterpret_cast<vec8_t*>(base + vec_idx * 16);
      vec8_t v0 = p[0];
      vec8_t v1 = p[1];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float xf = static_cast<float>(v0.val[2 * i]);
        const float yf = static_cast<float>(v0.val[2 * i + 1]);
        v0.val[2 * i] = static_cast<scalar_t>(xf * cos_f[i] - yf * sin_f[i]);
        v0.val[2 * i + 1] =
            static_cast<scalar_t>(yf * cos_f[i] + xf * sin_f[i]);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float xf = static_cast<float>(v1.val[2 * i]);
        const float yf = static_cast<float>(v1.val[2 * i + 1]);
        v1.val[2 * i] =
            static_cast<scalar_t>(xf * cos_f[4 + i] - yf * sin_f[4 + i]);
        v1.val[2 * i + 1] =
            static_cast<scalar_t>(yf * cos_f[4 + i] + xf * sin_f[4 + i]);
      }
      p[0] = v0;
      p[1] = v1;
    }
  }
}

// Vectorized 128-bit out-of-place RoPE + vectorized non-rotated tail copy.
template <typename scalar_t, typename cache_t, bool IS_NEOX>
__global__ void rotary_embedding_out_vec8_kernel(
    const int64_t* __restrict__ positions, const scalar_t* query,
    const scalar_t* key, scalar_t* query_out, scalar_t* key_out,
    const cache_t* __restrict__ cos_sin_cache, const int rot_dim,
    const int64_t query_stride, const int64_t key_stride,
    const int64_t query_out_stride, const int64_t key_out_stride,
    const int64_t query_head_stride, const int64_t key_head_stride,
    const int64_t query_out_head_stride, const int64_t key_out_head_stride,
    const int num_heads, const int num_kv_heads, const int head_size,
    const int heads_per_block) {
  static_assert(sizeof(scalar_t) == 2,
                "rotary_embedding_out_vec8_kernel requires 16-bit scalar_t");
  using vec8_t = vec_n_t<scalar_t, 8>;

  const int embed_dim = rot_dim >> 1;
  const int vec_embed = embed_dim >> 3;
  const int pass_vecs = (head_size - rot_dim) >> 3;
  const int total_heads = num_heads + (key != nullptr ? num_kv_heads : 0);

  const int head_start = blockIdx.y * heads_per_block;
  if (head_start >= total_heads) return;

  const int vec_idx = threadIdx.x % vec_embed;
  const int local_head = threadIdx.x / vec_embed;
  const int local_heads_stride = blockDim.x / vec_embed;
  if (local_head >= local_heads_stride) return;

  const int token_idx = blockIdx.x;
  const int64_t pos = positions[token_idx];
  const cache_t* cos_ptr = cos_sin_cache + pos * rot_dim;
  const cache_t* sin_ptr = cos_ptr + embed_dim;

  float cos_f[8];
  float sin_f[8];
  load_cos_sin_vec8(cos_ptr, vec_idx, cos_f, false);
  load_cos_sin_vec8(sin_ptr, vec_idx, sin_f, false);

  const int head_end = min(head_start + heads_per_block, total_heads);
  for (int h = head_start + local_head; h < head_end; h += local_heads_stride) {
    const bool is_q = h < num_heads;
    const int lh = is_q ? h : (h - num_heads);
    const scalar_t* src =
        is_q ? (query + token_idx * query_stride + lh * query_head_stride)
             : (key + token_idx * key_stride + lh * key_head_stride);
    scalar_t* dst =
        is_q ? (query_out + token_idx * query_out_stride +
                lh * query_out_head_stride)
             : (key_out + token_idx * key_out_stride +
                lh * key_out_head_stride);

    if constexpr (IS_NEOX) {
      vec8_t vx = reinterpret_cast<const vec8_t*>(src + vec_idx * 8)[0];
      vec8_t vy =
          reinterpret_cast<const vec8_t*>(src + embed_dim + vec_idx * 8)[0];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float xf = static_cast<float>(vx.val[i]);
        const float yf = static_cast<float>(vy.val[i]);
        vx.val[i] = static_cast<scalar_t>(xf * cos_f[i] - yf * sin_f[i]);
        vy.val[i] = static_cast<scalar_t>(yf * cos_f[i] + xf * sin_f[i]);
      }
      reinterpret_cast<vec8_t*>(dst + vec_idx * 8)[0] = vx;
      reinterpret_cast<vec8_t*>(dst + embed_dim + vec_idx * 8)[0] = vy;
    } else {
      const vec8_t* ps = reinterpret_cast<const vec8_t*>(src + vec_idx * 16);
      vec8_t* pd = reinterpret_cast<vec8_t*>(dst + vec_idx * 16);
      vec8_t v0 = ps[0];
      vec8_t v1 = ps[1];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float xf = static_cast<float>(v0.val[2 * i]);
        const float yf = static_cast<float>(v0.val[2 * i + 1]);
        v0.val[2 * i] = static_cast<scalar_t>(xf * cos_f[i] - yf * sin_f[i]);
        v0.val[2 * i + 1] =
            static_cast<scalar_t>(yf * cos_f[i] + xf * sin_f[i]);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float xf = static_cast<float>(v1.val[2 * i]);
        const float yf = static_cast<float>(v1.val[2 * i + 1]);
        v1.val[2 * i] =
            static_cast<scalar_t>(xf * cos_f[4 + i] - yf * sin_f[4 + i]);
        v1.val[2 * i + 1] =
            static_cast<scalar_t>(yf * cos_f[4 + i] + xf * sin_f[4 + i]);
      }
      pd[0] = v0;
      pd[1] = v1;
    }

    if (pass_vecs > 0) {
      const vec8_t* tail_src = reinterpret_cast<const vec8_t*>(src + rot_dim);
      vec8_t* tail_dst = reinterpret_cast<vec8_t*>(dst + rot_dim);
      for (int pv = vec_idx; pv < pass_vecs; pv += vec_embed) {
        tail_dst[pv] = tail_src[pv];
      }
    }
  }
}

inline void compute_rope_vec8_launch(int num_tokens, int total_heads,
                                     int vec_embed, int sms, dim3& grid,
                                     dim3& block, int& heads_per_block) {
  const int target_blocks = sms * 4;
  const int blks_per_token =
      std::max(1, std::min(total_heads,
                           (target_blocks + num_tokens - 1) / num_tokens));
  heads_per_block = (total_heads + blks_per_token - 1) / blks_per_token;
  const int grid_y = (total_heads + heads_per_block - 1) / heads_per_block;
  int block_threads = std::min(256, heads_per_block * vec_embed);
  block_threads = std::max(vec_embed, (block_threads / vec_embed) * vec_embed);
  grid = dim3(num_tokens, grid_y);
  block = dim3(block_threads);
}

template <typename query_t>
void launch_rotary_embedding_vec8(VLLM_ROPE_VEC8_INPLACE_SIG(query_t)) {
  const int total_heads = num_heads + (key != nullptr ? num_kv_heads : 0);
  const int vec_embed = (rot_dim / 2) / 8;
  dim3 vgrid, vblock;
  int heads_per_block = 1;
  compute_rope_vec8_launch(num_tokens, total_heads, vec_embed, sms, vgrid,
                           vblock, heads_per_block);

  VLLM_STABLE_DISPATCH_FLOATING_TYPES(
      cache_dtype, "rotary_embedding_vec8_cache", [&] {
        using cache_t = scalar_t;
        const auto* cs_ptr = static_cast<const cache_t*>(cos_sin_cache);
        if (is_neox) {
          rotary_embedding_vec8_kernel<query_t, cache_t, true>
              <<<vgrid, vblock, 0, stream>>>(
                  positions, query, key, cs_ptr, rot_dim, query_stride,
                  key_stride, head_stride, num_heads, num_kv_heads,
                  rope_dim_offset, inverse, heads_per_block);
        } else {
          rotary_embedding_vec8_kernel<query_t, cache_t, false>
              <<<vgrid, vblock, 0, stream>>>(
                  positions, query, key, cs_ptr, rot_dim, query_stride,
                  key_stride, head_stride, num_heads, num_kv_heads,
                  rope_dim_offset, inverse, heads_per_block);
        }
      });
}

template <typename query_t>
void launch_rotary_embedding_out_vec8(VLLM_ROPE_VEC8_OUT_SIG(query_t)) {
  const int total_heads = num_heads + (key != nullptr ? num_kv_heads : 0);
  const int vec_embed = (rot_dim / 2) / 8;
  dim3 vgrid, vblock;
  int heads_per_block = 1;
  compute_rope_vec8_launch(num_tokens, total_heads, vec_embed, sms, vgrid,
                           vblock, heads_per_block);

  VLLM_STABLE_DISPATCH_FLOATING_TYPES(
      cache_dtype, "rotary_embedding_out_vec8_cache", [&] {
        using cache_t = scalar_t;
        const auto* cs_ptr = static_cast<const cache_t*>(cos_sin_cache);
        auto vkernel =
            is_neox ? rotary_embedding_out_vec8_kernel<query_t, cache_t, true>
                    : rotary_embedding_out_vec8_kernel<query_t, cache_t, false>;
        vkernel<<<vgrid, vblock, 0, stream>>>(
            positions, query, key, query_out, key_out, cs_ptr, rot_dim,
            query_stride, key_stride, query_out_stride, key_out_stride,
            query_head_stride, key_head_stride, query_out_head_stride,
            key_out_head_stride, num_heads, num_kv_heads, head_size,
            heads_per_block);
      });
}

}  // namespace vllm
