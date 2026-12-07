#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>

#include "../torch_utils.h"
#include "../dispatch_utils.h"
#include <torch/headeronly/core/ScalarType.h>

#include "core/vec_dtypes/vec_dtypes.h"
#include "quantization/w8a8/fp8/common.cuh"

namespace vllm {

template <typename scalar_t, uint PACK_SIZE, bool ALIGNED>
__device__ __forceinline__ uint4 load_input_pack(const scalar_t* head_ptr,
                                                 uint pack_idx) {
  if constexpr (ALIGNED) {
    return reinterpret_cast<const uint4*>(head_ptr)[pack_idx];
  } else {
    uint4 pack;
    const scalar_t* src = head_ptr + pack_idx * PACK_SIZE;
    scalar_t* dst = reinterpret_cast<scalar_t*>(&pack);
#pragma unroll
    for (uint i = 0; i < PACK_SIZE; ++i) {
      dst[i] = src[i];
    }
    return pack;
  }
}

template <typename output_t, typename output_pack_t, uint PACK_SIZE,
          bool ALIGNED>
__device__ __forceinline__ void store_output_pack(output_t* head_ptr,
                                                  uint pack_idx,
                                                  output_pack_t pack) {
  if constexpr (ALIGNED) {
    reinterpret_cast<output_pack_t*>(head_ptr)[pack_idx] = pack;
  } else {
    output_t* dst = head_ptr + pack_idx * PACK_SIZE;
    const output_t* src = reinterpret_cast<const output_t*>(&pack);
#pragma unroll
    for (uint i = 0; i < PACK_SIZE; ++i) {
      dst[i] = src[i];
    }
  }
}

// Implements section 2.2 of https://www.arxiv.org/pdf/2501.01005
// can be used to combine partial attention results (in the split-KV case)
template <typename scalar_t, typename output_t, const uint NUM_THREADS,
          bool USE_FP8_OUTPUT, bool ALIGNED>
__global__ void merge_attn_states_kernel(
    output_t* output, float* output_lse, const scalar_t* prefix_output,
    const float* prefix_lse, const scalar_t* suffix_output,
    const float* suffix_lse, const uint num_tokens, const uint num_heads,
    const uint head_size, const int64_t prefix_token_stride,
    const int64_t prefix_head_stride, const int64_t suffix_token_stride,
    const int64_t suffix_head_stride, const int64_t output_token_stride,
    const int64_t output_head_stride, const int64_t prefix_lse_head_stride,
    const int64_t prefix_lse_token_stride, const int64_t suffix_lse_head_stride,
    const int64_t suffix_lse_token_stride, const int64_t output_lse_head_stride,
    const int64_t output_lse_token_stride, const uint prefix_num_tokens,
    const float* output_scale) {
  // Inputs always load 128-bit packs (pack_size elements of scalar_t) when
  // aligned, or scalar elements otherwise.
  // Outputs store pack_size elements of output_t, which is smaller for FP8.
  using input_pack_t = uint4;
  using output_pack_t =
      std::conditional_t<USE_FP8_OUTPUT,
                         std::conditional_t<sizeof(scalar_t) == 4, uint, uint2>,
                         uint4>;
  constexpr uint pack_size = 16 / sizeof(scalar_t);
  const uint threads_per_head = head_size / pack_size;

  const uint global_idx = blockIdx.x * NUM_THREADS + threadIdx.x;
  const uint token_head_threads = num_tokens * num_heads * threads_per_head;

  if (global_idx >= token_head_threads) return;

  // global_idx -> token_idx + head_idx + pack_idx
  const uint token_head_idx = global_idx / threads_per_head;
  const uint pack_idx = global_idx % threads_per_head;

  const uint token_idx = token_head_idx / num_heads;
  const uint head_idx = token_head_idx % num_heads;
  const int64_t token_idx64 = static_cast<int64_t>(token_idx);
  const int64_t head_idx64 = static_cast<int64_t>(head_idx);

  const uint pack_offset = pack_idx * pack_size;  // (0~15)*8, etc.
  const int64_t prefix_head_offset =
      token_idx64 * prefix_token_stride + head_idx64 * prefix_head_stride;
  const int64_t suffix_head_offset =
      token_idx64 * suffix_token_stride + head_idx64 * suffix_head_stride;
  const int64_t dst_head_offset =
      token_idx64 * output_token_stride + head_idx64 * output_head_stride;
  const scalar_t* prefix_head_ptr = prefix_output + prefix_head_offset;
  const scalar_t* suffix_head_ptr = suffix_output + suffix_head_offset;
  output_t* output_head_ptr = output + dst_head_offset;

  // Pre-invert scale: multiplication is faster than division
  float fp8_scale_inv = 1.0f;
  if constexpr (USE_FP8_OUTPUT) {
    fp8_scale_inv = vllm::fp8_reciprocal_scale(*output_scale);
  }

  // If token_idx >= prefix_num_tokens, just copy from suffix
  if (token_idx >= prefix_num_tokens) {
    if (pack_offset < head_size) {
      input_pack_t s_out_pack =
          load_input_pack<scalar_t, pack_size, ALIGNED>(suffix_head_ptr,
                                                        pack_idx);

      if constexpr (USE_FP8_OUTPUT) {
        output_t o_out_pack[pack_size];
        float val[pack_size];
#pragma unroll
        for (uint i = 0; i < pack_size; ++i) {
          val[i] =
              vllm::to_float(reinterpret_cast<const scalar_t*>(&s_out_pack)[i]);
        }
        vllm::scaled_fp8_conversion_vec<true, output_t, pack_size>(
            o_out_pack, val, fp8_scale_inv);
        store_output_pack<output_t, output_pack_t, pack_size, ALIGNED>(
            output_head_ptr, pack_idx,
            *reinterpret_cast<output_pack_t*>(o_out_pack));
      } else {
        store_output_pack<output_t, output_pack_t, pack_size, ALIGNED>(
            output_head_ptr, pack_idx, s_out_pack);
      }
    }
    if (output_lse != nullptr && pack_idx == 0) {
      float s_lse = suffix_lse[head_idx64 * suffix_lse_head_stride +
                               token_idx64 * suffix_lse_token_stride];
      output_lse[head_idx64 * output_lse_head_stride +
                 token_idx64 * output_lse_token_stride] = s_lse;
    }
    return;
  }

  // For tokens within prefix range, merge prefix and suffix
  float p_lse = prefix_lse[head_idx64 * prefix_lse_head_stride +
                           token_idx64 * prefix_lse_token_stride];
  float s_lse = suffix_lse[head_idx64 * suffix_lse_head_stride +
                           token_idx64 * suffix_lse_token_stride];
  p_lse = std::isinf(p_lse) ? -std::numeric_limits<float>::infinity() : p_lse;
  s_lse = std::isinf(s_lse) ? -std::numeric_limits<float>::infinity() : s_lse;

  const float max_lse = fmaxf(p_lse, s_lse);

  /* In certain edge cases, MLA can produce p_lse = s_lse = -inf;
     continuing the pipeline then yields NaN. Root cause: with chunked prefill
     a batch may be split into two chunks; if a request in that batch has no
     prefix hit, every LSE entry for that request's position is -inf, and at
     this moment we merge cross-attention at first. For now we simply emit
     prefix_output (expected to be all zeros) and prefix_lse (-inf) to fix
     this problem.
  */
  if (std::isinf(max_lse)) {
    if (pack_offset < head_size) {
      input_pack_t p_out_pack =
          load_input_pack<scalar_t, pack_size, ALIGNED>(prefix_head_ptr,
                                                        pack_idx);

      if constexpr (USE_FP8_OUTPUT) {
        // Convert prefix values to FP8 (since -inf means no data,
        // prefix_output is expected to be zeros)
        output_t o_out_pack[pack_size];
        float val[pack_size];
#pragma unroll
        for (uint i = 0; i < pack_size; ++i) {
          val[i] =
              vllm::to_float(reinterpret_cast<const scalar_t*>(&p_out_pack)[i]);
        }
        vllm::scaled_fp8_conversion_vec<true, output_t, pack_size>(
            o_out_pack, val, fp8_scale_inv);
        store_output_pack<output_t, output_pack_t, pack_size, ALIGNED>(
            output_head_ptr, pack_idx,
            *reinterpret_cast<output_pack_t*>(o_out_pack));
      } else {
        store_output_pack<output_t, output_pack_t, pack_size, ALIGNED>(
            output_head_ptr, pack_idx, p_out_pack);
      }
    }
    // We only need to write to output_lse once per head.
    if (output_lse != nullptr && pack_idx == 0) {
      output_lse[head_idx64 * output_lse_head_stride +
                 token_idx64 * output_lse_token_stride] = max_lse;
    }
    return;
  }

  p_lse = p_lse - max_lse;
  s_lse = s_lse - max_lse;
  const float p_se = expf(p_lse);
  const float s_se = expf(s_lse);
  const float out_se = p_se + s_se;
  const float p_scale = p_se / out_se;
  const float s_scale = s_se / out_se;

  if (pack_offset < head_size) {
    input_pack_t p_out_pack =
        load_input_pack<scalar_t, pack_size, ALIGNED>(prefix_head_ptr,
                                                      pack_idx);
    input_pack_t s_out_pack =
        load_input_pack<scalar_t, pack_size, ALIGNED>(suffix_head_ptr,
                                                      pack_idx);

    // Compute merged values in float32
    float o_out_f[pack_size];
#pragma unroll
    for (uint i = 0; i < pack_size; ++i) {
      const float p_out_f =
          vllm::to_float(reinterpret_cast<const scalar_t*>(&p_out_pack)[i]);
      const float s_out_f =
          vllm::to_float(reinterpret_cast<const scalar_t*>(&s_out_pack)[i]);
      o_out_f[i] = p_out_f * p_scale + (s_out_f * s_scale);
    }

    // Convert and store
    if constexpr (USE_FP8_OUTPUT) {
      output_t o_out_pack[pack_size];
      vllm::scaled_fp8_conversion_vec<true, output_t, pack_size>(
          o_out_pack, o_out_f, fp8_scale_inv);
      store_output_pack<output_t, output_pack_t, pack_size, ALIGNED>(
          output_head_ptr, pack_idx,
          *reinterpret_cast<output_pack_t*>(o_out_pack));
    } else {
      output_pack_t o_out_pack;
#pragma unroll
      for (uint i = 0; i < pack_size; ++i) {
        vllm::from_float(reinterpret_cast<scalar_t*>(&o_out_pack)[i],
                         o_out_f[i]);
      }
      store_output_pack<output_t, output_pack_t, pack_size, ALIGNED>(
          output_head_ptr, pack_idx, o_out_pack);
    }
  }
  // We only need to write to output_lse once per head.
  if (output_lse != nullptr && pack_idx == 0) {
    float out_lse = logf(out_se) + max_lse;
    output_lse[head_idx64 * output_lse_head_stride +
               token_idx64 * output_lse_token_stride] = out_lse;
  }
}

}  // namespace vllm

// The following macro is used to dispatch the conversion function based on
// the output data type. The FN is a macro that calls a function with
// template<typename scalar_t>.
#define DISPATCH_BY_SCALAR_DTYPE(scalar_dtype, fn)                          \
  {                                                                         \
    if (scalar_dtype == torch::headeronly::ScalarType::Float) {             \
      fn(float);                                                            \
    } else if (scalar_dtype == torch::headeronly::ScalarType::Half) {       \
      fn(uint16_t);                                                         \
    } else if (scalar_dtype == torch::headeronly::ScalarType::BFloat16) {   \
      fn(__nv_bfloat16);                                                    \
    } else {                                                                \
      STD_TORCH_CHECK(false, "Unsupported data type of O: ", scalar_dtype); \
    }                                                                       \
  }

#define LAUNCH_MERGE_ATTN_STATES_IMPL(scalar_t, output_t, NUM_THREADS,       \
                                      USE_FP8_OUTPUT, ALIGNED)               \
  {                                                                          \
    vllm::merge_attn_states_kernel<scalar_t, output_t, NUM_THREADS,          \
                                   USE_FP8_OUTPUT, ALIGNED>                  \
        <<<grid, block, 0, stream>>>(                                        \
            reinterpret_cast<output_t*>(output.data_ptr()), output_lse_ptr,  \
            reinterpret_cast<scalar_t*>(prefix_output.data_ptr()),           \
            reinterpret_cast<float*>(prefix_lse.data_ptr()),                 \
            reinterpret_cast<scalar_t*>(suffix_output.data_ptr()),           \
            reinterpret_cast<float*>(suffix_lse.data_ptr()), num_tokens,     \
            num_heads, head_size, prefix_token_stride, prefix_head_stride,   \
            suffix_token_stride, suffix_head_stride, output_token_stride,    \
            output_head_stride, prefix_lse_head_stride,                      \
            prefix_lse_token_stride, suffix_lse_head_stride,                 \
            suffix_lse_token_stride, output_lse_head_stride,                 \
            output_lse_token_stride, prefix_num_tokens, output_scale_ptr);   \
  }

#define LAUNCH_MERGE_ATTN_STATES(scalar_t, output_t, NUM_THREADS,           \
                                 USE_FP8_OUTPUT)                            \
  {                                                                         \
    if (is_aligned) {                                                       \
      LAUNCH_MERGE_ATTN_STATES_IMPL(scalar_t, output_t, NUM_THREADS,        \
                                    USE_FP8_OUTPUT, true);                  \
    } else {                                                                \
      LAUNCH_MERGE_ATTN_STATES_IMPL(scalar_t, output_t, NUM_THREADS,        \
                                    USE_FP8_OUTPUT, false);                 \
    }                                                                       \
  }

/*@brief Merges the attention states from prefix and suffix
 * into the output tensor. NUM_TOKENS: n, NUM_HEADS: h, HEAD_SIZE: d
 *
 * @param output [n,h,d] The output tensor to store the merged attention states.
 * @param output_lse [h,n] Optional tensor to store the log-sum-exp values.
 * @param prefix_output [n,h,d] The prefix attention states.
 * @param prefix_lse [h,n] The log-sum-exp values for the prefix attention
 * states.
 * @param suffix_output [n,h,d] The suffix attention states.
 * @param suffix_lse [h,n] The log-sum-exp values for the suffix attention
 * states.
 * @param prefill_tokens_with_context Number of prefill tokens with context
 * For the first p tokens (0 <= token_idx < prefill_tokens_with_context), output
 * is computed by merging prefix_output and suffix_output. For remaining tokens
 * (prefill_tokens_with_context <= token_idx < n), output is copied directly
 * from suffix_output.
 * @param output_scale Optional scalar tensor for FP8 static quantization.
 * When provided, output must be FP8 dtype.
 */
template <typename scalar_t>
void merge_attn_states_launcher(
    torch::stable::Tensor& output,
    std::optional<torch::stable::Tensor> output_lse,
    const torch::stable::Tensor& prefix_output,
    const torch::stable::Tensor& prefix_lse,
    const torch::stable::Tensor& suffix_output,
    const torch::stable::Tensor& suffix_lse,
    const std::optional<int64_t> prefill_tokens_with_context,
    const std::optional<torch::stable::Tensor>& output_scale) {
  constexpr uint NUM_THREADS = 128;
  const uint num_tokens = output.size(0);
  const uint num_heads = output.size(1);
  const uint head_size = output.size(2);
  const int64_t prefix_token_stride = prefix_output.stride(0);
  const int64_t prefix_head_stride = prefix_output.stride(1);
  const int64_t suffix_token_stride = suffix_output.stride(0);
  const int64_t suffix_head_stride = suffix_output.stride(1);
  const int64_t output_token_stride = output.stride(0);
  const int64_t output_head_stride = output.stride(1);
  STD_TORCH_CHECK(output.stride(2) == 1,
                  "output must be contiguous in the head dimension");
  STD_TORCH_CHECK(prefix_output.stride(2) == 1,
                  "prefix_output must be contiguous in the head dimension");
  STD_TORCH_CHECK(suffix_output.stride(2) == 1,
                  "suffix_output must be contiguous in the head dimension");
  // lse tensors are [NUM_HEADS, NUM_TOKENS] but may be non-contiguous views
  // (e.g. a transpose of a backend's [NUM_TOKENS, NUM_HEADS] output), so index
  // them by their actual strides rather than assuming a contiguous layout.
  const int64_t prefix_lse_head_stride = prefix_lse.stride(0);
  const int64_t prefix_lse_token_stride = prefix_lse.stride(1);
  const int64_t suffix_lse_head_stride = suffix_lse.stride(0);
  const int64_t suffix_lse_token_stride = suffix_lse.stride(1);
  int64_t output_lse_head_stride = 0;
  int64_t output_lse_token_stride = 0;
  if (output_lse.has_value()) {
    output_lse_head_stride = output_lse.value().stride(0);
    output_lse_token_stride = output_lse.value().stride(1);
  }
  // Thread mapping is based on input BF16 pack_size
  const uint pack_size = 16 / sizeof(scalar_t);
  STD_TORCH_CHECK(head_size % pack_size == 0,
                  "headsize must be multiple of pack_size:", pack_size);

  const uint prefix_num_tokens =
      prefill_tokens_with_context.has_value()
          ? static_cast<uint>(prefill_tokens_with_context.value())
          : num_tokens;
  STD_TORCH_CHECK(prefix_num_tokens <= num_tokens,
                  "prefix_num_tokens must be <= num_tokens");

  // Process one pack elements per thread. for float, the
  // pack_size is 4 for half/bf16, the pack_size is 8.
  const uint threads_per_head = head_size / pack_size;
  const uint total_threads = num_tokens * num_heads * threads_per_head;
  if (total_threads == 0) {
    return;
  }

  const auto is_pack_aligned = [&](const torch::stable::Tensor& t,
                                   size_t pack_bytes) -> bool {
    const int64_t ps = static_cast<int64_t>(pack_size);
    return (reinterpret_cast<uintptr_t>(t.data_ptr()) % pack_bytes == 0) &&
           (num_tokens <= 1 || t.stride(0) % ps == 0) &&
           (num_heads <= 1 || t.stride(1) % ps == 0);
  };
  const size_t output_pack_bytes =
      output_scale.has_value() ? static_cast<size_t>(pack_size) : 16;
  const bool is_aligned = is_pack_aligned(prefix_output, 16) &&
                          is_pack_aligned(suffix_output, 16) &&
                          is_pack_aligned(output, output_pack_bytes);

  float* output_lse_ptr = nullptr;
  if (output_lse.has_value()) {
    output_lse_ptr = output_lse.value().mutable_data_ptr<float>();
  }
  float* output_scale_ptr = nullptr;
  if (output_scale.has_value()) {
    output_scale_ptr = output_scale.value().mutable_data_ptr<float>();
  }

  dim3 block(NUM_THREADS);
  dim3 grid((total_threads + NUM_THREADS - 1) / NUM_THREADS);

  const torch::stable::accelerator::DeviceGuard device_guard(
      prefix_output.get_device_index());
  auto stream = get_current_cuda_stream();

  if (output_scale.has_value()) {
    // FP8 output path - dispatch on output FP8 type
    VLLM_STABLE_DISPATCH_FP8_TYPES(
        output.scalar_type(), "merge_attn_states_fp8",
        [&] { LAUNCH_MERGE_ATTN_STATES(scalar_t, fp8_t, NUM_THREADS, true); });
  } else {
    // Original BF16/FP16/FP32 output path
    LAUNCH_MERGE_ATTN_STATES(scalar_t, scalar_t, NUM_THREADS, false);
  }
}

#define CALL_MERGE_ATTN_STATES_LAUNCHER(scalar_t)                     \
  {                                                                   \
    merge_attn_states_launcher<scalar_t>(                             \
        output, output_lse, prefix_output, prefix_lse, suffix_output, \
        suffix_lse, prefill_tokens_with_context, output_scale);       \
  }

void merge_attn_states(
    torch::stable::Tensor& output,
    std::optional<torch::stable::Tensor> output_lse,
    const torch::stable::Tensor& prefix_output,
    const torch::stable::Tensor& prefix_lse,
    const torch::stable::Tensor& suffix_output,
    const torch::stable::Tensor& suffix_lse,
    const std::optional<int64_t> prefill_tokens_with_context,
    const std::optional<torch::stable::Tensor>& output_scale) {
  if (output_scale.has_value()) {
    STD_TORCH_CHECK(
        output.scalar_type() == torch::headeronly::ScalarType::Float8_e4m3fn ||
            output.scalar_type() ==
                torch::headeronly::ScalarType::Float8_e4m3fnuz,
        "output must be FP8 when output_scale is provided, got: ",
        output.scalar_type());
  } else {
    STD_TORCH_CHECK(
        output.scalar_type() == prefix_output.scalar_type(), "output dtype (",
        output.scalar_type(), ") must match prefix_output dtype (",
        prefix_output.scalar_type(), ") when output_scale is not set");
  }
  // Always dispatch on prefix_output (input) dtype
  DISPATCH_BY_SCALAR_DTYPE(prefix_output.scalar_type(),
                           CALL_MERGE_ATTN_STATES_LAUNCHER);
}
