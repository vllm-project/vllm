#include <optional>
#include <algorithm>
#include <limits>

#include "../torch_utils.h"
#include "../dispatch_utils.h"
#include <torch/headeronly/core/ScalarType.h>

#include "core/vec_dtypes/vec_dtypes.h"
#include "quantization/w8a8/fp8/common.cuh"

namespace vllm {

__device__ __forceinline__ uint merge_attn_divide(uint value, uint divisor,
                                                  uint multiplier) {
#ifdef USE_ROCM
  return value / divisor;
#else
  // The multiplier is floor((2^32 - 1) / divisor). Its high product can
  // underestimate the quotient by at most one, including for divisor == 1.
  const uint quotient = __umulhi(value, multiplier);
  return quotient + (value - quotient * divisor >= divisor);
#endif
}

// Implements section 2.2 of https://www.arxiv.org/pdf/2501.01005
// can be used to combine partial attention results (in the split-KV case)
template <typename scalar_t, typename output_t, const uint NUM_THREADS,
          bool USE_FP8_OUTPUT>
__global__ void merge_attn_states_kernel(
    output_t* output, float* output_lse, const scalar_t* prefix_output,
    const float* prefix_lse, const scalar_t* suffix_output,
    const float* suffix_lse, const uint num_tokens, const uint num_heads,
    const uint head_size, const uint prefix_head_stride,
    const uint output_head_stride, const uint prefix_lse_head_stride,
    const uint prefix_lse_token_stride, const uint suffix_lse_head_stride,
    const uint suffix_lse_token_stride, const uint output_lse_head_stride,
    const uint output_lse_token_stride, const uint prefix_num_tokens,
    const float* output_scale, const uint packs_multiplier,
    const uint heads_multiplier) {
  // Inputs always load 128-bit packs (pack_size elements of scalar_t).
  // Outputs store pack_size elements of output_t, which is smaller for FP8.
  using input_pack_t = uint4;
  using output_pack_t =
      std::conditional_t<USE_FP8_OUTPUT,
                         std::conditional_t<sizeof(scalar_t) == 4, uint, uint2>,
                         uint4>;
  const uint pack_size = 16 / sizeof(scalar_t);
  const uint threads_per_head = head_size / pack_size;

  const uint global_idx = blockIdx.x * NUM_THREADS + threadIdx.x;
  const uint token_head_threads = num_tokens * num_heads * threads_per_head;

  if (global_idx >= token_head_threads) return;

  // global_idx -> token_idx + head_idx + pack_idx
  const uint token_head_idx =
      merge_attn_divide(global_idx, threads_per_head, packs_multiplier);
  const uint pack_idx = global_idx - token_head_idx * threads_per_head;

  const uint token_idx =
      merge_attn_divide(token_head_idx, num_heads, heads_multiplier);
  const uint head_idx = token_head_idx - token_idx * num_heads;

  const uint pack_offset = pack_idx * pack_size;  // (0~15)*8, etc.
  const uint src_head_offset = token_head_idx * prefix_head_stride;
  const uint dst_head_offset = token_head_idx * output_head_stride;
  const scalar_t* prefix_head_ptr = prefix_output + src_head_offset;
  const scalar_t* suffix_head_ptr = suffix_output + src_head_offset;
  output_t* output_head_ptr = output + dst_head_offset;

  // Pre-invert scale: multiplication is faster than division
  float fp8_scale_inv = 1.0f;
  if constexpr (USE_FP8_OUTPUT) {
    fp8_scale_inv = vllm::fp8_reciprocal_scale(*output_scale);
  }

  // If token_idx >= prefix_num_tokens, just copy from suffix
  if (token_idx >= prefix_num_tokens) {
    if (pack_offset < head_size) {
      input_pack_t s_out_pack = reinterpret_cast<const input_pack_t*>(
          suffix_head_ptr)[pack_offset / pack_size];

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
        reinterpret_cast<output_pack_t*>(
            output_head_ptr)[pack_offset / pack_size] =
            *reinterpret_cast<output_pack_t*>(o_out_pack);
      } else {
        reinterpret_cast<output_pack_t*>(
            output_head_ptr)[pack_offset / pack_size] = s_out_pack;
      }
    }
    if (output_lse != nullptr && pack_idx == 0) {
      float s_lse = suffix_lse[head_idx * suffix_lse_head_stride +
                               token_idx * suffix_lse_token_stride];
      output_lse[head_idx * output_lse_head_stride +
                 token_idx * output_lse_token_stride] = s_lse;
    }
    return;
  }

  // For tokens within prefix range, merge prefix and suffix
  float p_lse = prefix_lse[head_idx * prefix_lse_head_stride +
                           token_idx * prefix_lse_token_stride];
  float s_lse = suffix_lse[head_idx * suffix_lse_head_stride +
                           token_idx * suffix_lse_token_stride];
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
      input_pack_t p_out_pack = reinterpret_cast<const input_pack_t*>(
          prefix_head_ptr)[pack_offset / pack_size];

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
        reinterpret_cast<output_pack_t*>(
            output_head_ptr)[pack_offset / pack_size] =
            *reinterpret_cast<output_pack_t*>(o_out_pack);
      } else {
        reinterpret_cast<output_pack_t*>(
            output_head_ptr)[pack_offset / pack_size] = p_out_pack;
      }
    }
    // We only need to write to output_lse once per head.
    if (output_lse != nullptr && pack_idx == 0) {
      output_lse[head_idx * output_lse_head_stride +
                 token_idx * output_lse_token_stride] = max_lse;
    }
    return;
  }

  // With a finite maximum one of the two shifted exponentials is exp(0).
  // If either LSE is NaN, the other weight computation still propagates it.
  const bool prefix_is_max = p_lse == max_lse;
  const float other_se = expf((prefix_is_max ? s_lse : p_lse) - max_lse);
  const float out_se = 1.0f + other_se;
  const float max_scale = 1.0f / out_se;
  const float other_scale = other_se / out_se;
  const float p_scale = prefix_is_max ? max_scale : other_scale;
  const float s_scale = prefix_is_max ? other_scale : max_scale;

  if (pack_offset < head_size) {
    input_pack_t p_out_pack = reinterpret_cast<const input_pack_t*>(
        prefix_head_ptr)[pack_offset / pack_size];
    input_pack_t s_out_pack = reinterpret_cast<const input_pack_t*>(
        suffix_head_ptr)[pack_offset / pack_size];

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
      reinterpret_cast<output_pack_t*>(
          output_head_ptr)[pack_offset / pack_size] =
          *reinterpret_cast<output_pack_t*>(o_out_pack);
    } else {
      output_pack_t o_out_pack;
#pragma unroll
      for (uint i = 0; i < pack_size; ++i) {
        vllm::from_float(reinterpret_cast<scalar_t*>(&o_out_pack)[i],
                         o_out_f[i]);
      }
      reinterpret_cast<output_pack_t*>(
          output_head_ptr)[pack_offset / pack_size] = o_out_pack;
    }
  }
  // We only need to write to output_lse once per head.
  if (output_lse != nullptr && pack_idx == 0) {
    float out_lse = logf(out_se) + max_lse;
    output_lse[head_idx * output_lse_head_stride +
               token_idx * output_lse_token_stride] = out_lse;
  }
}

#ifndef USE_ROCM
// Group adjacent attention states into a CTA and share one set of weights
// across the packs handled by each lane.
template <typename scalar_t, uint LANES, uint THREADS, uint PACKS>
__global__ void merge_attn_states_tiled_kernel(
    scalar_t* output, const scalar_t* prefix, const scalar_t* suffix,
    const float* prefix_lse, const float* suffix_lse, uint rows, uint num_heads,
    uint heads_multiplier, uint prefix_head_stride, uint output_head_stride,
    uint prefix_lse_head_stride, uint prefix_lse_token_stride,
    uint suffix_lse_head_stride, uint suffix_lse_token_stride) {
  constexpr uint PACK_SIZE = 16 / sizeof(scalar_t);
  const uint row = blockIdx.x * (THREADS / LANES) + threadIdx.x / LANES;
  const uint lane = threadIdx.x % LANES;
  if (row >= rows) return;
  const uint token = merge_attn_divide(row, num_heads, heads_multiplier);
  const uint head = row - token * num_heads;
  const uint src = row * prefix_head_stride;
  const uint dst = row * output_head_stride;

  constexpr float NEG_INF = -std::numeric_limits<float>::infinity();
  float p_lse = prefix_lse[head * prefix_lse_head_stride +
                           token * prefix_lse_token_stride];
  float s_lse = suffix_lse[head * suffix_lse_head_stride +
                           token * suffix_lse_token_stride];
  p_lse = p_lse == -NEG_INF ? NEG_INF : p_lse;
  s_lse = s_lse == -NEG_INF ? NEG_INF : s_lse;
  const float max_lse = fmaxf(p_lse, s_lse);
  const bool prefix_is_max = p_lse == max_lse;
  float p_scale = 0.0f;
  float s_scale = 0.0f;
  if (max_lse != NEG_INF) {
    const float other = expf((prefix_is_max ? s_lse : p_lse) - max_lse);
    const float denom = 1.0f + other;
    const float max_scale = 1.0f / denom;
    const float other_scale = other / denom;
    p_scale = prefix_is_max ? max_scale : other_scale;
    s_scale = prefix_is_max ? other_scale : max_scale;
  }
  #pragma unroll
  for (uint pack = lane; pack < PACKS; pack += LANES) {
    const uint offset = pack * PACK_SIZE;
    uint4 merged = *reinterpret_cast<const uint4*>(prefix + src + offset);
    if (max_lse != NEG_INF) {
      const uint4 s = *reinterpret_cast<const uint4*>(suffix + src + offset);
  #pragma unroll
      for (int j = 0; j < PACK_SIZE; ++j) {
        const float p_val =
            to_float(reinterpret_cast<const scalar_t*>(&merged)[j]);
        const float s_val = to_float(reinterpret_cast<const scalar_t*>(&s)[j]);
        from_float(reinterpret_cast<scalar_t*>(&merged)[j],
                   p_val * p_scale + s_val * s_scale);
      }
    }
    *reinterpret_cast<uint4*>(output + dst + offset) = merged;
  }
}
#endif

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

#define LAUNCH_MERGE_ATTN_STATES(scalar_t, output_t, NUM_THREADS,           \
                                 USE_FP8_OUTPUT)                            \
  {                                                                         \
    vllm::merge_attn_states_kernel<scalar_t, output_t, NUM_THREADS,         \
                                   USE_FP8_OUTPUT>                          \
        <<<grid, block, 0, stream>>>(                                       \
            reinterpret_cast<output_t*>(output.data_ptr()), output_lse_ptr, \
            reinterpret_cast<scalar_t*>(prefix_output.data_ptr()),          \
            reinterpret_cast<float*>(prefix_lse.data_ptr()),                \
            reinterpret_cast<scalar_t*>(suffix_output.data_ptr()),          \
            reinterpret_cast<float*>(suffix_lse.data_ptr()), num_tokens,    \
            num_heads, head_size, prefix_head_stride, output_head_stride,   \
            prefix_lse_head_stride, prefix_lse_token_stride,                \
            suffix_lse_head_stride, suffix_lse_token_stride,                \
            output_lse_head_stride, output_lse_token_stride,                \
            prefix_num_tokens, output_scale_ptr, packs_multiplier,          \
            heads_multiplier);                                              \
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
  const uint prefix_head_stride = prefix_output.stride(1);
  const uint output_head_stride = output.stride(1);
  // lse tensors are [NUM_HEADS, NUM_TOKENS] but may be non-contiguous views
  // (e.g. a transpose of a backend's [NUM_TOKENS, NUM_HEADS] output), so index
  // them by their actual strides rather than assuming a contiguous layout.
  const uint prefix_lse_head_stride = prefix_lse.stride(0);
  const uint prefix_lse_token_stride = prefix_lse.stride(1);
  const uint suffix_lse_head_stride = suffix_lse.stride(0);
  const uint suffix_lse_token_stride = suffix_lse.stride(1);
  uint output_lse_head_stride = 0;
  uint output_lse_token_stride = 0;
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

  float* output_lse_ptr = nullptr;
  if (output_lse.has_value()) {
    output_lse_ptr = output_lse.value().mutable_data_ptr<float>();
  }
  float* output_scale_ptr = nullptr;
  if (output_scale.has_value()) {
    output_scale_ptr = output_scale.value().mutable_data_ptr<float>();
  }
  // Process one pack elements per thread. for float, the
  // pack_size is 4 for half/bf16, the pack_size is 8.
  const uint threads_per_head = head_size / pack_size;
  const uint total_threads = num_tokens * num_heads * threads_per_head;

  uint packs_multiplier = 0;
  uint heads_multiplier = 0;
#ifndef USE_ROCM
  if (threads_per_head != 0 && num_heads != 0) {
    packs_multiplier = std::numeric_limits<uint>::max() / threads_per_head;
    heads_multiplier = std::numeric_limits<uint>::max() / num_heads;
  }
#endif

  dim3 block(NUM_THREADS);
  dim3 grid((total_threads + NUM_THREADS - 1) / NUM_THREADS);

  const torch::stable::accelerator::DeviceGuard device_guard(
      prefix_output.get_device_index());
  auto stream = get_current_cuda_stream();

#ifndef USE_ROCM
  const uint64_t rows = static_cast<uint64_t>(num_tokens) * num_heads;
  // SM80 tuning for full merges whose attention buffers fit in A100's L2.
  if (output_lse_ptr == nullptr && output_scale_ptr == nullptr &&
      prefix_num_tokens == num_tokens && rows >= 4096 &&
      (threads_per_head == 8 || threads_per_head == 16 ||
       threads_per_head == 32) &&
      rows * (3 * 16 * threads_per_head) <= 24 * 1024 * 1024) {
    const auto* props = get_device_prop();
    if (props->major == 8 && props->minor == 0) {
      const auto launch = [&]<uint PACKS, uint THREADS>() {
        constexpr uint LANES = 8;
        constexpr uint ROWS_PER_BLOCK = THREADS / LANES;
        vllm::merge_attn_states_tiled_kernel<scalar_t, LANES, THREADS, PACKS>
            <<<(rows + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK, THREADS, 0,
               stream>>>(
                reinterpret_cast<scalar_t*>(output.data_ptr()),
                reinterpret_cast<const scalar_t*>(prefix_output.data_ptr()),
                reinterpret_cast<const scalar_t*>(suffix_output.data_ptr()),
                reinterpret_cast<const float*>(prefix_lse.data_ptr()),
                reinterpret_cast<const float*>(suffix_lse.data_ptr()), rows,
                num_heads, heads_multiplier, prefix_head_stride,
                output_head_stride, prefix_lse_head_stride,
                prefix_lse_token_stride, suffix_lse_head_stride,
                suffix_lse_token_stride);
      };
      switch (threads_per_head) {
        case 8:
          launch.template operator()<8, 256>();
          break;
        case 16:
          launch.template operator()<16, 256>();
          break;
        case 32:
          launch.template operator()<32, 128>();
          break;
      }
      return;
    }
  }
#endif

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
