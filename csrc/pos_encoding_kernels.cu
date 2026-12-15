#include "torch_utils.h"

#include "core/cuda_compat.h"
#include "dispatch_utils.h"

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
  VLLM_STABLE_DISPATCH_FLOATING_TYPES(
      query.scalar_type(), "rotary_embedding", [&] {
        using query_t = scalar_t;
        VLLM_STABLE_DISPATCH_FLOATING_TYPES(
            cos_sin_cache.scalar_type(), "rotary_embedding_cache", [&] {
              using cache_t = scalar_t;
              if (is_neox) {
                vllm::rotary_embedding_kernel<query_t, cache_t, true>
                    <<<grid, block, 0, stream>>>(
                        positions.const_data_ptr<int64_t>(),
                        query.mutable_data_ptr<query_t>(),
                        key.has_value() ? key->mutable_data_ptr<query_t>()
                                        : nullptr,
                        cos_sin_cache.const_data_ptr<cache_t>(), rot_dim,
                        query_stride, key_stride, head_stride, num_heads,
                        num_kv_heads, head_size, rope_dim_offset, inverse);
              } else {
                vllm::rotary_embedding_kernel<query_t, cache_t, false>
                    <<<grid, block, 0, stream>>>(
                        positions.const_data_ptr<int64_t>(),
                        query.mutable_data_ptr<query_t>(),
                        key.has_value() ? key->mutable_data_ptr<query_t>()
                                        : nullptr,
                        cos_sin_cache.const_data_ptr<cache_t>(), rot_dim,
                        query_stride, key_stride, head_stride, num_heads,
                        num_kv_heads, head_size, rope_dim_offset, inverse);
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
  VLLM_STABLE_DISPATCH_FLOATING_TYPES(
      query.scalar_type(), "rotary_embedding_out", [&] {
        using query_t = scalar_t;
        VLLM_STABLE_DISPATCH_FLOATING_TYPES(
            cos_sin_cache.scalar_type(), "rotary_embedding_out_cache", [&] {
              using cache_t = scalar_t;
              const query_t* key_ptr =
                  key.has_value() ? key->const_data_ptr<query_t>() : nullptr;
              query_t* key_out_ptr = key.has_value()
                                         ? key_out->mutable_data_ptr<query_t>()
                                         : nullptr;
              const int64_t key_stride = key.has_value() ? key->stride(0) : 0;
              const int64_t key_out_stride =
                  key.has_value() ? key_out->stride(0) : 0;
              auto kernel =
                  is_neox ? vllm::rotary_embedding_out_kernel<query_t, cache_t,
                                                              true>
                          : vllm::rotary_embedding_out_kernel<query_t, cache_t,
                                                              false>;
              kernel<<<grid, block, 0, stream>>>(
                  positions.const_data_ptr<int64_t>(),
                  query.const_data_ptr<query_t>(), key_ptr,
                  query_out.mutable_data_ptr<query_t>(), key_out_ptr,
                  cos_sin_cache.const_data_ptr<cache_t>(), rot_dim,
                  query.stride(0), key_stride, query_out.stride(0),
                  key_out_stride, head_stride(query), key_head_stride,
                  head_stride(query_out), key_out_head_stride, num_heads,
                  num_kv_heads, head_size);
            });
      });
}

namespace vllm {

__device__ __forceinline__ int mrope_plane_for_offset(int rot_offset,
                                                      int mrope_section_t,
                                                      int mrope_section_h,
                                                      int mrope_section_w,
                                                      bool is_interleaved) {
  if (is_interleaved) {
    const int mod3 = rot_offset % 3;
    if (mod3 == 1 && rot_offset < 3 * mrope_section_h) {
      return 1;
    }
    if (mod3 == 2 && rot_offset < 3 * mrope_section_w) {
      return 2;
    }
    return 0;
  }
  if (rot_offset < mrope_section_t) {
    return 0;
  }
  if (rot_offset < mrope_section_t + mrope_section_h) {
    return 1;
  }
  return 2;
}

template <typename scalar_t, bool IS_NEOX>
__device__ __forceinline__ void apply_mrope_pair(scalar_t* __restrict__ arr,
                                                 int rot_offset, int embed_dim,
                                                 float cos_f, float sin_f) {
  if constexpr (IS_NEOX) {
    const int x_idx = rot_offset;
    const int y_idx = embed_dim + rot_offset;
    const float x_f = static_cast<float>(arr[x_idx]);
    const float y_f = static_cast<float>(arr[y_idx]);
    arr[x_idx] = static_cast<scalar_t>(x_f * cos_f - y_f * sin_f);
    arr[y_idx] = static_cast<scalar_t>(y_f * cos_f + x_f * sin_f);
  } else {
    struct alignas(2 * sizeof(scalar_t)) Pair {
      scalar_t x;
      scalar_t y;
    };
    if ((reinterpret_cast<uintptr_t>(arr) & (alignof(Pair) - 1)) == 0) {
      Pair* pair_arr = reinterpret_cast<Pair*>(arr);
      Pair p = pair_arr[rot_offset];
      const float x_f = static_cast<float>(p.x);
      const float y_f = static_cast<float>(p.y);
      p.x = static_cast<scalar_t>(x_f * cos_f - y_f * sin_f);
      p.y = static_cast<scalar_t>(y_f * cos_f + x_f * sin_f);
      pair_arr[rot_offset] = p;
    } else {
      const int x_idx = 2 * rot_offset;
      const int y_idx = x_idx + 1;
      const float x_f = static_cast<float>(arr[x_idx]);
      const float y_f = static_cast<float>(arr[y_idx]);
      arr[x_idx] = static_cast<scalar_t>(x_f * cos_f - y_f * sin_f);
      arr[y_idx] = static_cast<scalar_t>(y_f * cos_f + x_f * sin_f);
    }
  }
}

// Vectorized direct-index 2D M-RoPE fast path: each thread processes VEC
// consecutive rotary pairs (4 for FP16/BF16, 2 for FP32 -> 64-bit loads/stores
// for NeoX, 128-bit loads/stores for GPT-J) and keeps cos/sin in registers
// across all assigned Q and K heads.
template <typename scalar_t, typename cache_t, bool IS_NEOX>
__global__ void __launch_bounds__(128) multimodal_rotary_embedding_vec_kernel(
    const int64_t* __restrict__ positions,      // [3, num_tokens]
    scalar_t* __restrict__ query,               // [num_tokens, ...]
    scalar_t* __restrict__ key,                 // nullptr or [num_tokens, ...]
    const cache_t* __restrict__ cos_sin_cache,  // [max_position, rot_dim]
    const int64_t pos_plane_stride, const int64_t pos_tok_stride,
    const int64_t query_stride, const int64_t key_stride,
    const int64_t query_head_stride, const int64_t key_head_stride,
    const int num_heads, const int num_kv_heads, const int rot_dim,
    const int mrope_section_t, const int mrope_section_h,
    const int mrope_section_w, const bool is_interleaved,
    const int heads_per_step, const int heads_per_cta) {
  constexpr int VEC = (sizeof(scalar_t) == 2) ? 4 : 2;
  struct alignas(VEC * sizeof(scalar_t)) VecT {
    scalar_t v[VEC];
  };
  struct alignas(2 * VEC * sizeof(scalar_t)) PairVecT {
    scalar_t v[2 * VEC];
  };

  const int64_t token_idx = blockIdx.x;
  const int embed_dim = rot_dim >> 1;
  const int vecs_per_head = embed_dim / VEC;
  const int total_heads = num_heads + num_kv_heads;
  const int head_begin = static_cast<int>(blockIdx.y) * heads_per_cta;
  if (head_begin >= total_heads) {
    return;
  }
  const int head_end = min(head_begin + heads_per_cta, total_heads);

  const int head_in_step = threadIdx.x / vecs_per_head;
  if (head_in_step >= heads_per_step) {
    return;
  }
  const int vec_idx = threadIdx.x - head_in_step * vecs_per_head;
  const int base_off = vec_idx * VEC;

  const int64_t pos_t =
      VLLM_LDG(positions + 0 * pos_plane_stride + token_idx * pos_tok_stride);
  const int64_t pos_h =
      VLLM_LDG(positions + 1 * pos_plane_stride + token_idx * pos_tok_stride);
  const int64_t pos_w =
      VLLM_LDG(positions + 2 * pos_plane_stride + token_idx * pos_tok_stride);

  float cos_f[VEC];
  float sin_f[VEC];
#pragma unroll
  for (int i = 0; i < VEC; ++i) {
    const int off = base_off + i;
    const int plane = mrope_plane_for_offset(
        off, mrope_section_t, mrope_section_h, mrope_section_w, is_interleaved);
    const int64_t pos = (plane == 0) ? pos_t : ((plane == 1) ? pos_h : pos_w);
    const cache_t* cache_ptr = cos_sin_cache + pos * rot_dim;
    cos_f[i] = static_cast<float>(VLLM_LDG(cache_ptr + off));
    sin_f[i] = static_cast<float>(VLLM_LDG(cache_ptr + embed_dim + off));
  }

  for (int h = head_begin + head_in_step; h < head_end; h += heads_per_step) {
    scalar_t* arr =
        (h < num_heads)
            ? (query + token_idx * query_stride +
               static_cast<int64_t>(h) * query_head_stride)
            : (key + token_idx * key_stride +
               static_cast<int64_t>(h - num_heads) * key_head_stride);
    if constexpr (IS_NEOX) {
      const VecT vx = *reinterpret_cast<const VecT*>(arr + base_off);
      const VecT vy =
          *reinterpret_cast<const VecT*>(arr + embed_dim + base_off);
      VecT ox;
      VecT oy;
#pragma unroll
      for (int i = 0; i < VEC; ++i) {
        const float xf = static_cast<float>(vx.v[i]);
        const float yf = static_cast<float>(vy.v[i]);
        ox.v[i] = static_cast<scalar_t>(xf * cos_f[i] - yf * sin_f[i]);
        oy.v[i] = static_cast<scalar_t>(yf * cos_f[i] + xf * sin_f[i]);
      }
      *reinterpret_cast<VecT*>(arr + base_off) = ox;
      *reinterpret_cast<VecT*>(arr + embed_dim + base_off) = oy;
    } else {
      PairVecT pv = *reinterpret_cast<const PairVecT*>(arr + 2 * base_off);
#pragma unroll
      for (int i = 0; i < VEC; ++i) {
        const float xf = static_cast<float>(pv.v[2 * i]);
        const float yf = static_cast<float>(pv.v[2 * i + 1]);
        pv.v[2 * i] = static_cast<scalar_t>(xf * cos_f[i] - yf * sin_f[i]);
        pv.v[2 * i + 1] = static_cast<scalar_t>(yf * cos_f[i] + xf * sin_f[i]);
      }
      *reinterpret_cast<PairVecT*>(arr + 2 * base_off) = pv;
    }
  }
}

// General fallback direct-index 2D M-RoPE kernel for unaligned pointers,
// non-vector-multiple rotary dims (e.g. rot_dim=78), or embed_dim > 512.
template <typename scalar_t, typename cache_t, bool IS_NEOX>
__global__ void __launch_bounds__(256) multimodal_rotary_embedding_kernel(
    const int64_t* __restrict__ positions,      // [3, num_tokens]
    scalar_t* __restrict__ query,               // [num_tokens, ...]
    scalar_t* __restrict__ key,                 // nullptr or [num_tokens, ...]
    const cache_t* __restrict__ cos_sin_cache,  // [max_position, rot_dim]
    const int64_t pos_plane_stride, const int64_t pos_tok_stride,
    const int64_t query_stride, const int64_t key_stride,
    const int64_t query_head_stride, const int64_t key_head_stride,
    const int num_heads, const int num_kv_heads, const int rot_dim,
    const int mrope_section_t, const int mrope_section_h,
    const int mrope_section_w, const bool is_interleaved,
    const int heads_per_step, const int heads_per_cta) {
  const int64_t token_idx = blockIdx.x;
  const int embed_dim = rot_dim >> 1;
  const int total_heads = num_heads + num_kv_heads;
  const int head_begin = static_cast<int>(blockIdx.y) * heads_per_cta;
  if (head_begin >= total_heads) {
    return;
  }
  const int head_end = min(head_begin + heads_per_cta, total_heads);

  if (heads_per_step > 0) {
    // Each thread pins one rot_offset and reuses cos_f/sin_f in registers
    // across all assigned Q and K heads.
    const int head_in_step = threadIdx.x / embed_dim;
    if (head_in_step >= heads_per_step) {
      return;
    }
    const int rot_offset = threadIdx.x - head_in_step * embed_dim;
    const int plane =
        mrope_plane_for_offset(rot_offset, mrope_section_t, mrope_section_h,
                               mrope_section_w, is_interleaved);
    const int64_t pos = VLLM_LDG(positions + plane * pos_plane_stride +
                                 token_idx * pos_tok_stride);
    const cache_t* cache_ptr = cos_sin_cache + pos * rot_dim;
    const float cos_f = static_cast<float>(VLLM_LDG(cache_ptr + rot_offset));
    const float sin_f =
        static_cast<float>(VLLM_LDG(cache_ptr + embed_dim + rot_offset));

    for (int h = head_begin + head_in_step; h < head_end; h += heads_per_step) {
      scalar_t* arr =
          (h < num_heads)
              ? (query + token_idx * query_stride +
                 static_cast<int64_t>(h) * query_head_stride)
              : (key + token_idx * key_stride +
                 static_cast<int64_t>(h - num_heads) * key_head_stride);
      apply_mrope_pair<scalar_t, IS_NEOX>(arr, rot_offset, embed_dim, cos_f,
                                          sin_f);
    }
  } else {
    // General fallback for embed_dim > 256.
    const int64_t pos_t =
        VLLM_LDG(positions + 0 * pos_plane_stride + token_idx * pos_tok_stride);
    const int64_t pos_h =
        VLLM_LDG(positions + 1 * pos_plane_stride + token_idx * pos_tok_stride);
    const int64_t pos_w =
        VLLM_LDG(positions + 2 * pos_plane_stride + token_idx * pos_tok_stride);
    const int num_cta_heads = head_end - head_begin;
    const int total_pairs = num_cta_heads * embed_dim;
    for (int idx = threadIdx.x; idx < total_pairs; idx += blockDim.x) {
      const int local_h = idx / embed_dim;
      const int rot_offset = idx - local_h * embed_dim;
      const int h = head_begin + local_h;
      const int plane =
          mrope_plane_for_offset(rot_offset, mrope_section_t, mrope_section_h,
                                 mrope_section_w, is_interleaved);
      const int64_t pos = (plane == 0) ? pos_t : ((plane == 1) ? pos_h : pos_w);
      const cache_t* cache_ptr = cos_sin_cache + pos * rot_dim;
      const float cos_f = static_cast<float>(VLLM_LDG(cache_ptr + rot_offset));
      const float sin_f =
          static_cast<float>(VLLM_LDG(cache_ptr + embed_dim + rot_offset));
      scalar_t* arr =
          (h < num_heads)
              ? (query + token_idx * query_stride +
                 static_cast<int64_t>(h) * query_head_stride)
              : (key + token_idx * key_stride +
                 static_cast<int64_t>(h - num_heads) * key_head_stride);
      apply_mrope_pair<scalar_t, IS_NEOX>(arr, rot_offset, embed_dim, cos_f,
                                          sin_f);
    }
  }
}

}  // namespace vllm

void multimodal_rotary_embedding(
    torch::stable::Tensor& positions,  // [3, num_tokens]
    torch::stable::Tensor& query,      // [num_tokens, num_heads * head_size] or
                                       // [num_tokens, num_heads, head_size]
    std::optional<torch::stable::Tensor> key, int64_t head_size,
    torch::stable::Tensor& cos_sin_cache,  // [max_position, rot_dim]
    int64_t mrope_section_t, int64_t mrope_section_h, int64_t mrope_section_w,
    bool mrope_interleaved, bool is_neox) {
  STD_TORCH_CHECK(positions.dim() == 2 && positions.size(0) == 3,
                  "positions must have shape [3, num_tokens]");
  STD_TORCH_CHECK(
      positions.scalar_type() == torch::headeronly::ScalarType::Long,
      "positions must be int64");
  STD_TORCH_CHECK(
      cos_sin_cache.dim() == 2 && cos_sin_cache.is_contiguous(),
      "cos_sin_cache must be contiguous 2D [max_position, rot_dim]");
  STD_TORCH_CHECK(query.dim() == 2 || query.dim() == 3,
                  "query must be [num_tokens, hidden] or "
                  "[num_tokens, num_heads, head_size]");
  STD_TORCH_CHECK(query.stride(-1) == 1,
                  "query last dimension must be contiguous");

  const int64_t num_tokens = positions.size(1);
  STD_TORCH_CHECK(query.size(0) == num_tokens,
                  "query and positions must have the same number of tokens");

  const int rot_dim = static_cast<int>(cos_sin_cache.size(1));
  STD_TORCH_CHECK(rot_dim > 0 && (rot_dim % 2 == 0) && rot_dim <= head_size,
                  "rot_dim must be positive, even, and <= head_size");
  STD_TORCH_CHECK(
      mrope_section_t >= 0 && mrope_section_h >= 0 && mrope_section_w >= 0 &&
          (mrope_section_t + mrope_section_h + mrope_section_w == rot_dim / 2),
      "sum(mrope_section) must equal rot_dim // 2");

  int num_heads;
  int64_t query_head_stride;
  if (query.dim() == 3) {
    STD_TORCH_CHECK(
        query.size(2) == head_size,
        "3D query must have shape [num_tokens, num_heads, head_size]");
    num_heads = static_cast<int>(query.size(1));
    query_head_stride = query.stride(1);
  } else {
    STD_TORCH_CHECK(query.size(1) % head_size == 0,
                    "query hidden size must be a multiple of head_size");
    num_heads = static_cast<int>(query.size(1) / head_size);
    query_head_stride = head_size;
  }

  int num_kv_heads = 0;
  int64_t key_stride = 0;
  int64_t key_head_stride = 0;
  if (key.has_value()) {
    STD_TORCH_CHECK(key->scalar_type() == query.scalar_type(),
                    "key and query must have the same dtype");
    STD_TORCH_CHECK(key->dim() == 2 || key->dim() == 3,
                    "key must be [num_tokens, hidden] or "
                    "[num_tokens, num_kv_heads, head_size]");
    STD_TORCH_CHECK(key->size(0) == num_tokens,
                    "key and positions must have the same number of tokens");
    STD_TORCH_CHECK(key->stride(-1) == 1,
                    "key last dimension must be contiguous");
    key_stride = key->stride(0);
    if (key->dim() == 3) {
      STD_TORCH_CHECK(
          key->size(2) == head_size,
          "3D key must have shape [num_tokens, num_kv_heads, head_size]");
      num_kv_heads = static_cast<int>(key->size(1));
      key_head_stride = key->stride(1);
    } else {
      STD_TORCH_CHECK(key->size(1) % head_size == 0,
                      "key hidden size must be a multiple of head_size");
      num_kv_heads = static_cast<int>(key->size(1) / head_size);
      key_head_stride = head_size;
    }
  }

  const int total_heads = num_heads + num_kv_heads;
  if (num_tokens == 0 || total_heads == 0) {
    return;
  }

  const int embed_dim = rot_dim / 2;
  const int64_t query_stride = query.stride(0);
  constexpr int64_t kTargetCtas = 256;

  const torch::stable::accelerator::DeviceGuard device_guard(
      query.get_device_index());
  const cudaStream_t stream = get_current_cuda_stream();

  VLLM_STABLE_DISPATCH_FLOATING_TYPES(
      query.scalar_type(), "multimodal_rotary_embedding", [&] {
        using query_t = scalar_t;
        VLLM_STABLE_DISPATCH_FLOATING_TYPES(
            cos_sin_cache.scalar_type(), "multimodal_rotary_embedding_cache",
            [&] {
              using cache_t = scalar_t;
              query_t* query_ptr = query.mutable_data_ptr<query_t>();
              query_t* key_ptr =
                  key.has_value() ? key->mutable_data_ptr<query_t>() : nullptr;

              constexpr int VEC = (sizeof(query_t) == 2) ? 4 : 2;
              const int align_elems = is_neox ? VEC : (2 * VEC);
              const size_t align_bytes =
                  static_cast<size_t>(align_elems) * sizeof(query_t);
              const int vecs_per_head = embed_dim / VEC;
              const bool can_vec = ((embed_dim % VEC) == 0) &&
                                   (vecs_per_head <= 128) &&
                                   ((query_head_stride % align_elems) == 0) &&
                                   ((query_stride % align_elems) == 0) &&
                                   ((reinterpret_cast<uintptr_t>(query_ptr) &
                                     (align_bytes - 1)) == 0) &&
                                   (key_ptr == nullptr ||
                                    (((key_head_stride % align_elems) == 0) &&
                                     ((key_stride % align_elems) == 0) &&
                                     ((reinterpret_cast<uintptr_t>(key_ptr) &
                                       (align_bytes - 1)) == 0)));

              if (can_vec) {
                const int heads_per_step =
                    std::min(total_heads, 128 / vecs_per_head);
                const int block_threads =
                    ((heads_per_step * vecs_per_head + 31) / 32) * 32;
                const int max_head_blocks =
                    (total_heads + heads_per_step - 1) / heads_per_step;
                const int64_t desired_y =
                    (kTargetCtas + num_tokens - 1) / num_tokens;
                const int grid_y = static_cast<int>(std::min<int64_t>(
                    desired_y, static_cast<int64_t>(max_head_blocks)));
                const int heads_per_cta = (total_heads + grid_y - 1) / grid_y;
                const dim3 grid(static_cast<unsigned int>(num_tokens),
                                static_cast<unsigned int>(grid_y));
                const dim3 block(static_cast<unsigned int>(block_threads));
                auto kernel =
                    is_neox ? vllm::multimodal_rotary_embedding_vec_kernel<
                                  query_t, cache_t, true>
                            : vllm::multimodal_rotary_embedding_vec_kernel<
                                  query_t, cache_t, false>;
                kernel<<<grid, block, 0, stream>>>(
                    positions.const_data_ptr<int64_t>(), query_ptr, key_ptr,
                    cos_sin_cache.const_data_ptr<cache_t>(),
                    positions.stride(0), positions.stride(1), query_stride,
                    key_stride, query_head_stride, key_head_stride, num_heads,
                    num_kv_heads, rot_dim, static_cast<int>(mrope_section_t),
                    static_cast<int>(mrope_section_h),
                    static_cast<int>(mrope_section_w), mrope_interleaved,
                    heads_per_step, heads_per_cta);
              } else {
                int heads_per_step = 0;
                int block_threads = 256;
                int grid_y = 1;
                int heads_per_cta = total_heads;
                if (embed_dim <= 256) {
                  heads_per_step = std::min(total_heads, 256 / embed_dim);
                  block_threads = ((heads_per_step * embed_dim + 31) / 32) * 32;
                  const int max_head_blocks =
                      (total_heads + heads_per_step - 1) / heads_per_step;
                  const int64_t desired_y =
                      (kTargetCtas + num_tokens - 1) / num_tokens;
                  grid_y = static_cast<int>(std::min<int64_t>(
                      desired_y, static_cast<int64_t>(max_head_blocks)));
                  heads_per_cta = (total_heads + grid_y - 1) / grid_y;
                }
                const dim3 grid(static_cast<unsigned int>(num_tokens),
                                static_cast<unsigned int>(grid_y));
                const dim3 block(static_cast<unsigned int>(block_threads));
                auto kernel = is_neox
                                  ? vllm::multimodal_rotary_embedding_kernel<
                                        query_t, cache_t, true>
                                  : vllm::multimodal_rotary_embedding_kernel<
                                        query_t, cache_t, false>;
                kernel<<<grid, block, 0, stream>>>(
                    positions.const_data_ptr<int64_t>(), query_ptr, key_ptr,
                    cos_sin_cache.const_data_ptr<cache_t>(),
                    positions.stride(0), positions.stride(1), query_stride,
                    key_stride, query_head_stride, key_head_stride, num_heads,
                    num_kv_heads, rot_dim, static_cast<int>(mrope_section_t),
                    static_cast<int>(mrope_section_h),
                    static_cast<int>(mrope_section_w), mrope_interleaved,
                    heads_per_step, heads_per_cta);
              }
            });
      });
}
