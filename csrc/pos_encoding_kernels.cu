#include <algorithm>
#include <cstdint>

#include "torch_utils.h"

#include "core/cuda_compat.h"
#include "dispatch_utils.h"
#include "quantization/vectorization.cuh"

namespace vllm {

template <typename scalar_t, typename cache_t, bool IS_NEOX>
inline __device__ void apply_token_rotary_embedding(
    scalar_t* __restrict__ arr, const cache_t* __restrict__ cos_ptr,
    const cache_t* __restrict__ sin_ptr, int rot_offset, int embed_dim,
    const bool inverse) {
  int x_index, y_index;
  float cos_f, sin_f;
  if (IS_NEOX) {
    x_index = rot_offset;
    y_index = embed_dim + rot_offset;
    cos_f = static_cast<float>(VLLM_LDG(cos_ptr + x_index));
    sin_f = static_cast<float>(VLLM_LDG(sin_ptr + x_index));
  } else {
    x_index = 2 * rot_offset;
    y_index = 2 * rot_offset + 1;
    cos_f = static_cast<float>(VLLM_LDG(cos_ptr + x_index / 2));
    sin_f = static_cast<float>(VLLM_LDG(sin_ptr + x_index / 2));
  }
  if (inverse) {
    sin_f = -sin_f;
  }
  const float x_f = static_cast<float>(arr[x_index]);
  const float y_f = static_cast<float>(arr[y_index]);
  arr[x_index] = static_cast<scalar_t>(x_f * cos_f - y_f * sin_f);
  arr[y_index] = static_cast<scalar_t>(y_f * cos_f + x_f * sin_f);
}

template <typename scalar_t, typename cache_t, bool IS_NEOX>
inline __device__ void apply_rotary_embedding(
    scalar_t* __restrict__ query,  // [batch_size, seq_len, num_heads,
                                   // head_size] or [num_tokens, num_heads,
                                   // head_size]
    scalar_t* __restrict__ key,    // nullptr or
                                   // [batch_size, seq_len, num_kv_heads,
                                   // head_size] or [num_tokens, num_kv_heads,
                                   // head_size]
    const cache_t* cache_ptr, const int head_size, const int num_heads,
    const int num_kv_heads, const int rot_dim, const int token_idx,
    const int64_t query_stride, const int64_t key_stride,
    const int64_t head_stride, const int64_t rope_dim_offset,
    const bool inverse) {
  const int embed_dim = rot_dim / 2;
  const cache_t* cos_ptr = cache_ptr;
  const cache_t* sin_ptr = cache_ptr + embed_dim;

  const int nq = num_heads * embed_dim;
  for (int i = threadIdx.x; i < nq; i += blockDim.x) {
    const int head_idx = i / embed_dim;
    const int64_t token_head =
        token_idx * query_stride + head_idx * head_stride + rope_dim_offset;
    const int rot_offset = i % embed_dim;
    apply_token_rotary_embedding<scalar_t, cache_t, IS_NEOX>(
        query + token_head, cos_ptr, sin_ptr, rot_offset, embed_dim, inverse);
  }

  if (key != nullptr) {
    const int nk = num_kv_heads * embed_dim;
    for (int i = threadIdx.x; i < nk; i += blockDim.x) {
      const int head_idx = i / embed_dim;
      const int64_t token_head =
          token_idx * key_stride + head_idx * head_stride + rope_dim_offset;
      const int rot_offset = i % embed_dim;
      apply_token_rotary_embedding<scalar_t, cache_t, IS_NEOX>(
          key + token_head, cos_ptr, sin_ptr, rot_offset, embed_dim, inverse);
    }
  }
}

template <typename scalar_t, typename cache_t, bool IS_NEOX>
__global__ void rotary_embedding_kernel(
    const int64_t* __restrict__ positions,  // [batch_size, seq_len] or
                                            // [num_tokens]
    scalar_t* __restrict__ query,           // [batch_size, seq_len, num_heads,
                                   // head_size] or [num_tokens, num_heads,
                                   // head_size]
    scalar_t* __restrict__ key,  // nullptr or
                                 // [batch_size, seq_len, num_kv_heads,
                                 // head_size] or [num_tokens, num_kv_heads,
                                 // head_size]
    const cache_t* __restrict__ cos_sin_cache,  // [max_position, rot_dim]
    const int rot_dim, const int64_t query_stride, const int64_t key_stride,
    const int64_t head_stride, const int num_heads, const int num_kv_heads,
    const int head_size, const int64_t rope_dim_offset, const bool inverse) {
  const int token_idx = blockIdx.x;
  int64_t pos = positions[token_idx];
  const cache_t* cache_ptr = cos_sin_cache + pos * rot_dim;

  apply_rotary_embedding<scalar_t, cache_t, IS_NEOX>(
      query, key, cache_ptr, head_size, num_heads, num_kv_heads, rot_dim,
      token_idx, query_stride, key_stride, head_stride, rope_dim_offset,
      inverse);
}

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

}  // namespace vllm

void rotary_embedding(
    torch::stable::Tensor& positions,  // [batch_size, seq_len] or [num_tokens]
    torch::stable::Tensor&
        query,  // [batch_size, seq_len, num_heads * head_size] or
                // [num_tokens, num_heads * head_size] or
                // [batch_size, seq_len, num_heads, head_size] or
                // [num_tokens, num_heads, head_size]
    std::optional<torch::stable::Tensor> key,
    // null or
    // [batch_size, seq_len, num_kv_heads * head_size] or
    // [num_tokens, num_kv_heads * head_size] or
    // [batch_size, seq_len, num_heads, head_size] or
    // [num_tokens, num_heads, head_size]
    int64_t head_size,
    torch::stable::Tensor& cos_sin_cache,  // [max_position, rot_dim]
    bool is_neox, int64_t rope_dim_offset, bool inverse) {
  // num_tokens = batch_size * seq_len
  int64_t num_tokens = positions.numel();
  int positions_ndim = positions.dim();

  // Make sure num_tokens dim is consistent across positions, query, and key
  STD_TORCH_CHECK(
      positions_ndim == 1 || positions_ndim == 2,
      "positions must have shape [num_tokens] or [batch_size, seq_len]");
  if (positions_ndim == 1) {
    STD_TORCH_CHECK(
        query.size(0) == positions.size(0) &&
            (!key.has_value() || key->size(0) == positions.size(0)),
        "query, key and positions must have the same number of tokens");
  }
  if (positions_ndim == 2) {
    STD_TORCH_CHECK(
        query.size(0) == positions.size(0) &&
            (!key.has_value() || key->size(0) == positions.size(0)) &&
            query.size(1) == positions.size(1) &&
            (!key.has_value() || key->size(1) == positions.size(1)),
        "query, key and positions must have the same batch_size and seq_len");
  }

  // Make sure head_size is valid for query and key
  // hidden_size = num_heads * head_size
  int query_hidden_size = query.numel() / num_tokens;
  int key_hidden_size = key.has_value() ? key->numel() / num_tokens : 0;
  STD_TORCH_CHECK(query_hidden_size % head_size == 0,
                  "query hidden size must be a multiple of head_size");
  STD_TORCH_CHECK(key_hidden_size % head_size == 0,
                  "key hidden size must be a multiple of head_size");

  // Make sure query and key have consistent number of heads
  int num_heads = query_hidden_size / head_size;
  int num_kv_heads = key.has_value() ? key_hidden_size / head_size : num_heads;
  STD_TORCH_CHECK(num_heads % num_kv_heads == 0);

  int rot_dim = cos_sin_cache.size(1);
  int seq_dim_idx = positions_ndim - 1;
  int64_t query_stride = query.stride(seq_dim_idx);
  int64_t key_stride = key.has_value() ? key->stride(seq_dim_idx) : 0;

  STD_TORCH_CHECK((rot_dim + rope_dim_offset) <= head_size);
  // Determine head stride: for [*, heads, head_size] use stride of last dim;
  // for flat [*, heads*head_size], heads blocks are contiguous of size
  // head_size
  int query_ndim = query.dim();
  int64_t head_stride =
      (query_ndim == positions_ndim + 2) ? query.stride(-2) : head_size;

  dim3 grid(num_tokens);
  dim3 block(std::min<int64_t>(num_heads * rot_dim / 2, 512));
  const torch::stable::accelerator::DeviceGuard device_guard(
      query.get_device_index());
  const cudaStream_t stream = get_current_cuda_stream();

  const int embed_dim = rot_dim / 2;
  const int vec_embed = embed_dim / 8;
  const int sms = get_device_prop()->multiProcessorCount;
  const int total_heads = num_heads + (key.has_value() ? num_kv_heads : 0);

  VLLM_STABLE_DISPATCH_FLOATING_TYPES(
      query.scalar_type(), "rotary_embedding", [&] {
        using query_t = scalar_t;
        VLLM_STABLE_DISPATCH_FLOATING_TYPES(
            cos_sin_cache.scalar_type(), "rotary_embedding_cache", [&] {
              using cache_t = scalar_t;
              const auto* pos_ptr = positions.const_data_ptr<int64_t>();
              auto* q_ptr = query.mutable_data_ptr<query_t>();
              auto* k_ptr =
                  key.has_value() ? key->mutable_data_ptr<query_t>() : nullptr;
              const auto* cs_ptr = cos_sin_cache.const_data_ptr<cache_t>();

              if constexpr (sizeof(query_t) == 2) {
                const bool can_vec8 =
                    (num_tokens > 0) && (total_heads > 0) && (embed_dim > 0) &&
                    (embed_dim % 8 == 0) && (vec_embed <= 256) &&
                    (head_stride % 8 == 0) && (query_stride % 8 == 0) &&
                    (rope_dim_offset % 8 == 0) &&
                    (!key.has_value() || key_stride % 8 == 0) &&
                    (reinterpret_cast<std::uintptr_t>(q_ptr) % 16 == 0) &&
                    (k_ptr == nullptr ||
                     reinterpret_cast<std::uintptr_t>(k_ptr) % 16 == 0) &&
                    (reinterpret_cast<std::uintptr_t>(cs_ptr) % 16 == 0);
                if (can_vec8) {
                  dim3 vgrid, vblock;
                  int heads_per_block = 1;
                  vllm::compute_rope_vec8_launch(
                      static_cast<int>(num_tokens), total_heads, vec_embed, sms,
                      vgrid, vblock, heads_per_block);
                  if (is_neox) {
                    vllm::rotary_embedding_vec8_kernel<query_t, cache_t, true>
                        <<<vgrid, vblock, 0, stream>>>(
                            pos_ptr, q_ptr, k_ptr, cs_ptr, rot_dim,
                            query_stride, key_stride, head_stride, num_heads,
                            num_kv_heads, rope_dim_offset, inverse,
                            heads_per_block);
                  } else {
                    vllm::rotary_embedding_vec8_kernel<query_t, cache_t, false>
                        <<<vgrid, vblock, 0, stream>>>(
                            pos_ptr, q_ptr, k_ptr, cs_ptr, rot_dim,
                            query_stride, key_stride, head_stride, num_heads,
                            num_kv_heads, rope_dim_offset, inverse,
                            heads_per_block);
                  }
                  return;
                }
              }

              if (is_neox) {
                vllm::rotary_embedding_kernel<query_t, cache_t, true>
                    <<<grid, block, 0, stream>>>(
                        pos_ptr, q_ptr, k_ptr, cs_ptr, rot_dim, query_stride,
                        key_stride, head_stride, num_heads, num_kv_heads,
                        head_size, rope_dim_offset, inverse);
              } else {
                vllm::rotary_embedding_kernel<query_t, cache_t, false>
                    <<<grid, block, 0, stream>>>(
                        pos_ptr, q_ptr, k_ptr, cs_ptr, rot_dim, query_stride,
                        key_stride, head_stride, num_heads, num_kv_heads,
                        head_size, rope_dim_offset, inverse);
              }
            });
      });
}

namespace vllm {

// Out-of-place RoPE: reads heads from src, writes rotated heads to dst and
// copies the non-rotated tail (partial rotary) so dst is fully defined.
template <typename scalar_t, typename cache_t, bool IS_NEOX>
inline __device__ void rotate_heads_out(
    const scalar_t* src, scalar_t* dst, const int num_heads,
    const int64_t src_head_stride, const int64_t dst_head_stride,
    const cache_t* __restrict__ cos_ptr, const cache_t* __restrict__ sin_ptr,
    const int embed_dim, const int rot_dim, const int head_size) {
  for (int i = threadIdx.x; i < num_heads * embed_dim; i += blockDim.x) {
    const int head_idx = i / embed_dim;
    const int rot_offset = i % embed_dim;
    const scalar_t* s = src + head_idx * src_head_stride;
    scalar_t* d = dst + head_idx * dst_head_stride;
    const int x_index = IS_NEOX ? rot_offset : 2 * rot_offset;
    const int y_index = IS_NEOX ? embed_dim + rot_offset : 2 * rot_offset + 1;
    const float cos_f = static_cast<float>(VLLM_LDG(cos_ptr + rot_offset));
    const float sin_f = static_cast<float>(VLLM_LDG(sin_ptr + rot_offset));
    const float x_f = static_cast<float>(s[x_index]);
    const float y_f = static_cast<float>(s[y_index]);
    d[x_index] = static_cast<scalar_t>(x_f * cos_f - y_f * sin_f);
    d[y_index] = static_cast<scalar_t>(y_f * cos_f + x_f * sin_f);
  }
  const int pass_dim = head_size - rot_dim;
  for (int i = threadIdx.x; i < num_heads * pass_dim; i += blockDim.x) {
    const int head_idx = i / pass_dim;
    const int offset = rot_dim + i % pass_dim;
    dst[head_idx * dst_head_stride + offset] =
        src[head_idx * src_head_stride + offset];
  }
}

template <typename scalar_t, typename cache_t, bool IS_NEOX>
__global__ void rotary_embedding_out_kernel(
    const int64_t* __restrict__ positions,  // [num_tokens]
    const scalar_t* query, const scalar_t* key, scalar_t* query_out,
    scalar_t* key_out,
    const cache_t* __restrict__ cos_sin_cache,  // [max_position, rot_dim]
    const int rot_dim, const int64_t query_stride, const int64_t key_stride,
    const int64_t query_out_stride, const int64_t key_out_stride,
    const int64_t query_head_stride, const int64_t key_head_stride,
    const int64_t query_out_head_stride, const int64_t key_out_head_stride,
    const int num_heads, const int num_kv_heads, const int head_size) {
  const int token_idx = blockIdx.x;
  const int64_t pos = positions[token_idx];
  const int embed_dim = rot_dim / 2;
  const cache_t* cos_ptr = cos_sin_cache + pos * rot_dim;
  const cache_t* sin_ptr = cos_ptr + embed_dim;

  rotate_heads_out<scalar_t, cache_t, IS_NEOX>(
      query + token_idx * query_stride,
      query_out + token_idx * query_out_stride, num_heads, query_head_stride,
      query_out_head_stride, cos_ptr, sin_ptr, embed_dim, rot_dim, head_size);
  if (key != nullptr) {
    rotate_heads_out<scalar_t, cache_t, IS_NEOX>(
        key + token_idx * key_stride, key_out + token_idx * key_out_stride,
        num_kv_heads, key_head_stride, key_out_head_stride, cos_ptr, sin_ptr,
        embed_dim, rot_dim, head_size);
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

}  // namespace vllm

void rotary_embedding_out(
    torch::stable::Tensor& positions,  // [num_tokens]
    torch::stable::Tensor& query,      // [num_tokens, num_heads * head_size] or
                                       // [num_tokens, num_heads, head_size]
    std::optional<torch::stable::Tensor> key,
    torch::stable::Tensor& query_out,  // same shape as query
    std::optional<torch::stable::Tensor> key_out, int64_t head_size,
    torch::stable::Tensor& cos_sin_cache,  // [max_position, rot_dim]
    bool is_neox) {
  STD_TORCH_CHECK(positions.dim() == 1, "positions must be [num_tokens]");
  STD_TORCH_CHECK(
      positions.scalar_type() == torch::headeronly::ScalarType::Long,
      "positions must be int64");
  STD_TORCH_CHECK(cos_sin_cache.is_contiguous(),
                  "cos_sin_cache must be contiguous");
  STD_TORCH_CHECK(key.has_value() == key_out.has_value(),
                  "key and key_out must both be given or both be None");
  STD_TORCH_CHECK(
      query_out.scalar_type() == query.scalar_type() &&
          (!key.has_value() || (key->scalar_type() == query.scalar_type() &&
                                key_out->scalar_type() == query.scalar_type())),
      "query, key and their outputs must share a dtype");
  const int64_t num_tokens = positions.size(0);
  STD_TORCH_CHECK(query_out.numel() == query.numel() &&
                      (!key.has_value() || key_out->numel() == key->numel()),
                  "outputs must have as many elements as their inputs");
  STD_TORCH_CHECK(
      query.size(0) == num_tokens && query_out.size(0) == num_tokens &&
          query.dim() == query_out.dim() &&
          (!key.has_value() ||
           (key->size(0) == num_tokens && key_out->size(0) == num_tokens &&
            key->dim() == query.dim() && key_out->dim() == query.dim())),
      "query, key, their outputs and positions must agree");
  STD_TORCH_CHECK(query.dim() == 2 || query.dim() == 3,
                  "query must be [num_tokens, hidden] or "
                  "[num_tokens, heads, head_size]");
  STD_TORCH_CHECK(query.stride(-1) == 1 && query_out.stride(-1) == 1 &&
                      (!key.has_value() ||
                       (key->stride(-1) == 1 && key_out->stride(-1) == 1)),
                  "the last dimension must be contiguous");

  const int query_hidden_size = query.numel() / num_tokens;
  const int key_hidden_size = key.has_value() ? key->numel() / num_tokens : 0;
  STD_TORCH_CHECK(query_hidden_size % head_size == 0);
  STD_TORCH_CHECK(key_hidden_size % head_size == 0);
  const int num_heads = query_hidden_size / head_size;
  const int num_kv_heads =
      key.has_value() ? key_hidden_size / head_size : num_heads;

  const int rot_dim = cos_sin_cache.size(1);
  STD_TORCH_CHECK(rot_dim <= head_size && rot_dim % 2 == 0,
                  "rotary dim must be even and at most head_size");

  // [num_tokens, heads, head_size] tensors may have any head stride (e.g. a
  // slice of wider heads); flat [num_tokens, hidden] heads are contiguous.
  const bool per_head = query.dim() == 3;
  auto head_stride = [&](const torch::stable::Tensor& t) -> int64_t {
    return per_head ? t.stride(1) : head_size;
  };
  STD_TORCH_CHECK(
      !per_head ||
          (query.size(2) == head_size && query_out.size(2) == head_size &&
           (!key.has_value() ||
            (key->size(2) == head_size && key_out->size(2) == head_size))),
      "3D tensors must be [num_tokens, heads, head_size]");
  const int64_t key_head_stride = key.has_value() ? head_stride(*key) : 0;
  const int64_t key_out_head_stride =
      key.has_value() ? head_stride(*key_out) : 0;

  dim3 grid(num_tokens);
  dim3 block(std::min<int64_t>(num_heads * head_size / 2, 512));
  const torch::stable::accelerator::DeviceGuard device_guard(
      query.get_device_index());
  const cudaStream_t stream = get_current_cuda_stream();

  const int embed_dim = rot_dim / 2;
  const int vec_embed = embed_dim / 8;
  const int sms = get_device_prop()->multiProcessorCount;
  const int total_heads = num_heads + (key.has_value() ? num_kv_heads : 0);
  const int64_t q_stride = query.stride(0);
  const int64_t q_out_stride = query_out.stride(0);
  const int64_t q_head_stride = head_stride(query);
  const int64_t q_out_head_stride = head_stride(query_out);

  VLLM_STABLE_DISPATCH_FLOATING_TYPES(
      query.scalar_type(), "rotary_embedding_out", [&] {
        using query_t = scalar_t;
        VLLM_STABLE_DISPATCH_FLOATING_TYPES(
            cos_sin_cache.scalar_type(), "rotary_embedding_out_cache", [&] {
              using cache_t = scalar_t;
              const auto* pos_ptr = positions.const_data_ptr<int64_t>();
              const query_t* q_ptr = query.const_data_ptr<query_t>();
              query_t* q_out_ptr = query_out.mutable_data_ptr<query_t>();
              const query_t* key_ptr =
                  key.has_value() ? key->const_data_ptr<query_t>() : nullptr;
              query_t* key_out_ptr = key.has_value()
                                         ? key_out->mutable_data_ptr<query_t>()
                                         : nullptr;
              const auto* cs_ptr = cos_sin_cache.const_data_ptr<cache_t>();
              const int64_t key_stride = key.has_value() ? key->stride(0) : 0;
              const int64_t key_out_stride =
                  key.has_value() ? key_out->stride(0) : 0;

              if constexpr (sizeof(query_t) == 2) {
                const bool can_vec8 =
                    (num_tokens > 0) && (total_heads > 0) && (embed_dim > 0) &&
                    (embed_dim % 8 == 0) && (vec_embed <= 256) &&
                    ((head_size - rot_dim) % 8 == 0) && (q_stride % 8 == 0) &&
                    (q_out_stride % 8 == 0) &&
                    (q_head_stride % 8 == 0) && (q_out_head_stride % 8 == 0) &&
                    (!key.has_value() ||
                     (key_stride % 8 == 0 && key_out_stride % 8 == 0 &&
                      key_head_stride % 8 == 0 &&
                      key_out_head_stride % 8 == 0)) &&
                    (reinterpret_cast<std::uintptr_t>(q_ptr) % 16 == 0) &&
                    (reinterpret_cast<std::uintptr_t>(q_out_ptr) % 16 == 0) &&
                    (key_ptr == nullptr ||
                     (reinterpret_cast<std::uintptr_t>(key_ptr) % 16 == 0 &&
                      reinterpret_cast<std::uintptr_t>(key_out_ptr) % 16 ==
                          0)) &&
                    (reinterpret_cast<std::uintptr_t>(cs_ptr) % 16 == 0);
                if (can_vec8) {
                  dim3 vgrid, vblock;
                  int heads_per_block = 1;
                  vllm::compute_rope_vec8_launch(
                      static_cast<int>(num_tokens), total_heads, vec_embed, sms,
                      vgrid, vblock, heads_per_block);
                  auto vkernel =
                      is_neox ? vllm::rotary_embedding_out_vec8_kernel<
                                    query_t, cache_t, true>
                              : vllm::rotary_embedding_out_vec8_kernel<
                                    query_t, cache_t, false>;
                  vkernel<<<vgrid, vblock, 0, stream>>>(
                      pos_ptr, q_ptr, key_ptr, q_out_ptr, key_out_ptr, cs_ptr,
                      rot_dim, q_stride, key_stride, q_out_stride,
                      key_out_stride, q_head_stride, key_head_stride,
                      q_out_head_stride, key_out_head_stride, num_heads,
                      num_kv_heads, head_size, heads_per_block);
                  return;
                }
              }

              auto kernel =
                  is_neox ? vllm::rotary_embedding_out_kernel<query_t, cache_t,
                                                              true>
                          : vllm::rotary_embedding_out_kernel<query_t, cache_t,
                                                              false>;
              kernel<<<grid, block, 0, stream>>>(
                  pos_ptr, q_ptr, key_ptr, q_out_ptr, key_out_ptr, cs_ptr,
                  rot_dim, q_stride, key_stride, q_out_stride, key_out_stride,
                  q_head_stride, key_head_stride, q_out_head_stride,
                  key_out_head_stride, num_heads, num_kv_heads, head_size);
            });
      });
}
