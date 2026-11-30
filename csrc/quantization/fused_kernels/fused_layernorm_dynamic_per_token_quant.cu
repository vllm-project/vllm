
#include <cstdint>

#include "../../torch_utils.h"

#include "../../dispatch_utils.h"
#include "core/utils.hpp"
#include "layernorm_utils.cuh"
#include "quant_conversions.cuh"

namespace vllm {

#ifndef USE_ROCM
__device__ __forceinline__ float warp_reduce_sum_32(float val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_xor_sync(0xffffffffu, val, offset);
  }
  return val;
}

__device__ __forceinline__ float warp_reduce_max_32(float val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, offset));
  }
  return val;
}

// Single-pass register-resident RMSNorm + dynamic quant (per-token or
// per-block group_size in {64, 128}) for 16-bit inputs. Each thread owns
// 16 elements (2 x 128-bit loads, 1 x 128-bit quantized store), eliminating
// the second and third global memory passes over input, residual, and weight
// as well as the shared-memory group-max staging used by the 3-pass fallback.
// Requires hidden_size in [512, 16384], hidden_size % 512 == 0, 16-byte
// aligned row pointers, and blockDim.x == hidden_size / 16.
template <typename scalar_t, typename scalar_out_t, bool has_residual,
          bool is_scale_transposed, int32_t group_size>
__global__ void rms_norm_quant_single_pass_kernel(
    scalar_out_t* __restrict__ out, float* __restrict__ scales,
    scalar_t const* __restrict__ input, scalar_t const* __restrict__ weight,
    float const* __restrict__ scale_ub, float const var_epsilon,
    int32_t const hidden_size, int32_t const input_stride,
    scalar_t* __restrict__ residual, int64_t const outer_scale_stride) {
  static_assert(sizeof(scalar_t) == 2,
                "single-pass kernel requires 16-bit scalar_t");
  static_assert(group_size == 0 || group_size == 64 || group_size == 128,
                "group_size must be 0, 64, or 128");
  constexpr int ELTS = 16;
  using vec8_t = vec_n_t<scalar_t, 8>;
  using q8x16_t = q8_n_t<scalar_out_t, 16>;
  constexpr scalar_out_t qmax{quant_type_max_v<scalar_out_t>};

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaGridDependencySynchronize();
#endif

  int const tid = threadIdx.x;
  int const lane = tid & 31;
  int const warp = tid >> 5;
  int const num_warps = blockDim.x >> 5;
  int const elem_base = tid * ELTS;
  int64_t const in_row_off =
      static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(input_stride);
  int64_t const row_off =
      static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(hidden_size);

  vec8_t const* in_ptr =
      reinterpret_cast<vec8_t const*>(input + in_row_off + elem_base);
  vec8_t in0 = in_ptr[0];
  vec8_t in1 = in_ptr[1];

  float x[ELTS];
  float ss = 0.0f;

  if constexpr (has_residual) {
    vec8_t* res_ptr = reinterpret_cast<vec8_t*>(residual + row_off + elem_base);
    vec8_t r0 = res_ptr[0];
    vec8_t r1 = res_ptr[1];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float v = static_cast<float>(in0.val[i]) + static_cast<float>(r0.val[i]);
      x[i] = v;
      ss += v * v;
      r0.val[i] = static_cast<scalar_t>(v);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float v = static_cast<float>(in1.val[i]) + static_cast<float>(r1.val[i]);
      x[8 + i] = v;
      ss += v * v;
      r1.val[i] = static_cast<scalar_t>(v);
    }
    res_ptr[0] = r0;
    res_ptr[1] = r1;
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float v = static_cast<float>(in0.val[i]);
      x[i] = v;
      ss += v * v;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float v = static_cast<float>(in1.val[i]);
      x[8 + i] = v;
      ss += v * v;
    }
  }

  // Overlap weight load with block RMS reduction.
  vec8_t const* w_ptr = reinterpret_cast<vec8_t const*>(weight + elem_base);
  vec8_t w0 = w_ptr[0];
  vec8_t w1 = w_ptr[1];

  __shared__ float s_warp[32];
  ss = warp_reduce_sum_32(ss);
  if (lane == 0) s_warp[warp] = ss;
  __syncthreads();
  float total_ss = (lane < num_warps) ? s_warp[lane] : 0.0f;
  total_ss = warp_reduce_sum_32(total_ss);
  float const rms =
      rsqrtf(total_ss / static_cast<float>(hidden_size) + var_epsilon);

  float y[ELTS];
  float local_amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float yf =
        static_cast<float>(static_cast<scalar_t>(x[i] * rms) * w0.val[i]);
    y[i] = yf;
    local_amax = fmaxf(local_amax, fabsf(yf));
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float yf =
        static_cast<float>(static_cast<scalar_t>(x[8 + i] * rms) * w1.val[i]);
    y[8 + i] = yf;
    local_amax = fmaxf(local_amax, fabsf(yf));
  }

  q8x16_t qout;
  if constexpr (group_size > 0) {
    constexpr int THREADS_PER_GRP = group_size / ELTS;  // 4 or 8
#pragma unroll
    for (int off = THREADS_PER_GRP / 2; off > 0; off >>= 1) {
      local_amax = fmaxf(
          local_amax,
          __shfl_xor_sync(0xffffffffu, local_amax, off, THREADS_PER_GRP));
    }
    float sc = scale_ub != nullptr ? fminf(local_amax, *scale_ub) : local_amax;
    float const scale = fmaxf(sc / static_cast<float>(qmax),
                              min_scaling_factor<scalar_out_t>::val());
    if ((tid & (THREADS_PER_GRP - 1)) == 0) {
      int const grp_id = tid / THREADS_PER_GRP;
      int const num_groups = hidden_size / group_size;
      if constexpr (is_scale_transposed) {
        int64_t const scale_rows = (gridDim.x + outer_scale_stride - 1) /
                                   outer_scale_stride * outer_scale_stride;
        scales[static_cast<int64_t>(grp_id) * scale_rows + blockIdx.x] = scale;
      } else {
        scales[static_cast<int64_t>(blockIdx.x) * num_groups + grp_id] = scale;
      }
    }
    float const inv_scale = 1.0f / scale;
    ScaledQuant<scalar_out_t, true>::template quant_vec_fn<ELTS>(qout.val, y,
                                                                 inv_scale);
  } else {
    local_amax = warp_reduce_max_32(local_amax);
    __syncthreads();
    if (lane == 0) s_warp[warp] = local_amax;
    __syncthreads();
    float blk_amax = (lane < num_warps) ? s_warp[lane] : 0.0f;
    blk_amax = warp_reduce_max_32(blk_amax);
    float sc = scale_ub != nullptr ? fminf(blk_amax, *scale_ub) : blk_amax;
    float const scale = fmaxf(sc / static_cast<float>(qmax),
                              min_scaling_factor<scalar_out_t>::val());
    if (tid == 0) {
      scales[blockIdx.x] = scale;
    }
    if constexpr (std::is_same_v<scalar_out_t, int8_t>) {
      float const inv_scale = 1.0f / scale;
      ScaledQuant<scalar_out_t, true>::template quant_vec_fn<ELTS>(qout.val, y,
                                                                   inv_scale);
    } else {
      // Per-token FP8 keeps division for exact FBGemm parity.
      ScaledQuant<scalar_out_t, false>::template quant_vec_fn<ELTS>(qout.val, y,
                                                                    scale);
    }
  }

  *reinterpret_cast<q8x16_t*>(out + row_off + elem_base) = qout;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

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

template <typename scalar_in_t, typename scalar_out_t, bool has_residual,
          bool is_scale_transposed, int32_t group_size>
inline void launch_single_pass_rms_norm_quant(
    scalar_out_t* out, float* scales, scalar_in_t const* input,
    scalar_in_t const* weight, float const* scale_ub, float var_epsilon,
    int32_t hidden_size, int32_t input_stride, scalar_in_t* residual,
    int64_t outer_scale_stride, int64_t num_tokens, cudaStream_t stream) {
  dim3 grid(static_cast<unsigned int>(num_tokens));
  dim3 block(static_cast<unsigned int>(hidden_size / 16));
  auto kernel =
      rms_norm_quant_single_pass_kernel<scalar_in_t, scalar_out_t, has_residual,
                                        is_scale_transposed, group_size>;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
  cudaLaunchConfig_t config = {};
  config.gridDim = grid;
  config.blockDim = block;
  config.dynamicSmemBytes = 0;
  config.stream = stream;
  cudaLaunchAttribute attrs[1];
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = 1;
  config.numAttrs = 1;
  config.attrs = attrs;
  cudaLaunchKernelEx(&config, kernel, out, scales, input, weight, scale_ub,
                     var_epsilon, hidden_size, input_stride, residual,
                     outer_scale_stride);
#else
  kernel<<<grid, block, 0, stream>>>(out, scales, input, weight, scale_ub,
                                     var_epsilon, hidden_size, input_stride,
                                     residual, outer_scale_stride);
#endif
}
#endif  // !USE_ROCM

template <typename scalar_t, typename scalar_out_t, bool has_residual = false>
__device__ void rms_norm_dynamic_per_token_quant_vec(
    scalar_out_t* __restrict__ out,       // [..., hidden_size]
    float* __restrict__ scales,           // [num_tokens]
    scalar_t const* __restrict__ input,   // [..., hidden_size]
    scalar_t const* __restrict__ weight,  // [hidden_size]
    float const* scale_ub, float const var_epsilon, int32_t const hidden_size,
    int32_t const input_stride, scalar_t* __restrict__ residual = nullptr) {
  float rms = 0.0f;
  float token_scale = 0.0f;

  // Compute rms
  vllm::vectorized::compute_rms<scalar_t, has_residual>(
      &rms, input, hidden_size, input_stride, var_epsilon, residual);

  // Compute scale
  vllm::vectorized::compute_dynamic_per_token_scales<scalar_t, scalar_out_t,
                                                     has_residual>(
      &token_scale, scales, input, weight, rms, scale_ub, hidden_size,
      input_stride, residual);

  // RMS Norm + Quant
  if constexpr (std::is_same_v<scalar_out_t, int8_t>) {
    token_scale = 1.0f / token_scale;
    vllm::vectorized::norm_and_quant<scalar_t, scalar_out_t, true,
                                     has_residual>(out, input, weight, rms,
                                                   &token_scale, hidden_size,
                                                   input_stride, residual);
  } else {
    // FP8 - Do not invert token_scale for exact match with FBGemm
    vllm::vectorized::norm_and_quant<scalar_t, scalar_out_t, false,
                                     has_residual>(out, input, weight, rms,
                                                   &token_scale, hidden_size,
                                                   input_stride, residual);
  }
}

// RMS norm + quant kernel
template <typename scalar_t, typename scalar_out_t, bool has_residual = false>
__global__ void rms_norm_dynamic_per_token_quant_kernel(
    scalar_out_t* __restrict__ out,       // [..., hidden_size]
    float* __restrict__ scales,           // [num_tokens]
    scalar_t const* __restrict__ input,   // [..., hidden_size]
    scalar_t const* __restrict__ weight,  // [hidden_size]
    float const* scale_ub, float const var_epsilon, int32_t const hidden_size,
    int32_t const input_stride, scalar_t* __restrict__ residual = nullptr) {
  // For vectorization, token_input and token_output pointers need to be
  // aligned at 8-byte and 4-byte addresses respectively.
  bool const can_vectorize = hidden_size % 4 == 0 and input_stride % 4 == 0;

  if (can_vectorize) {
    return rms_norm_dynamic_per_token_quant_vec<scalar_t, scalar_out_t,
                                                has_residual>(
        out, scales, input, weight, scale_ub, var_epsilon, hidden_size,
        input_stride, residual);
  }

  float rms = 0.0f;
  float token_scale = 0.0f;

  // Compute RMS
  vllm::compute_rms<scalar_t, has_residual>(
      &rms, input, hidden_size, input_stride, var_epsilon, residual);
  // Compute Scale
  vllm::compute_dynamic_per_token_scales<scalar_t, scalar_out_t, has_residual>(
      &token_scale, scales, input, weight, rms, scale_ub, hidden_size,
      input_stride, residual);

  // RMS Norm + Quant
  if constexpr (std::is_same_v<scalar_out_t, int8_t>) {
    token_scale = 1.0f / token_scale;
    vllm::norm_and_quant<scalar_t, scalar_out_t, true, has_residual>(
        out, input, weight, rms, &token_scale, hidden_size, input_stride,
        residual);
  } else {
    // FP8 - Do not invert s_token_scale for exact match with FBGemm
    vllm::norm_and_quant<scalar_t, scalar_out_t, false, has_residual>(
        out, input, weight, rms, &token_scale, hidden_size, input_stride,
        residual);
  }
}

// RMS norm + quant kernel
template <typename scalar_t, typename scalar_out_t, bool has_residual = false,
          bool is_scale_transposed = false, int32_t group_size = 0>
__global__ void rms_norm_per_block_quant_kernel(
    scalar_out_t* __restrict__ out,  // [..., hidden_size]
    float* __restrict__ scales,      // [num_tokens, hidden_size / group_size]
                                     // or
                                     // [hidden_size / group_size, num_tokens]
    scalar_t const* __restrict__ input,   // [..., hidden_size]
    scalar_t const* __restrict__ weight,  // [hidden_size]
    float const* scale_ub, float const var_epsilon, int32_t const hidden_size,
    int32_t const input_stride, scalar_t* __restrict__ residual = nullptr,
    int64_t outer_scale_stride = 1) {
  float rms;
  // Compute RMS
  // Always able to vectorize due to constraints on hidden_size
  vllm::vectorized::compute_rms<scalar_t, has_residual>(
      &rms, input, hidden_size, input_stride, var_epsilon, residual);

  // Compute Scale
  // Always able to vectorize due to constraints on hidden_size and group_size
  vllm::vectorized::compute_dynamic_per_token_scales<
      scalar_t, scalar_out_t, has_residual, is_scale_transposed, group_size>(
      nullptr, scales, input, weight, rms, scale_ub, hidden_size, input_stride,
      residual, outer_scale_stride);

  // RMS Norm + Quant
  // Always able to vectorize due to constraints on hidden_size
  // For int8, don't invert token_scale here: do it inside the norm_and_quant
  // kernel. We do it because particular elements of token_scale can be shared
  // between multiple threads, so this way, we avoid extra synchronization
  // overhead.
  vllm::vectorized::norm_and_quant<
      scalar_t, scalar_out_t, std::is_same_v<scalar_out_t, int8_t>,
      has_residual, is_scale_transposed, group_size>(
      out, input, weight, rms, scales, hidden_size, input_stride, residual,
      outer_scale_stride);
}

}  // namespace vllm

// Residual add + RMS norm + dynamic per token
template <typename scalar_in_t>
void rms_norm_dynamic_per_token_quant_dispatch(
    torch::stable::Tensor& out,           // [..., hidden_size]
    torch::stable::Tensor const& input,   // [..., hidden_size]
    torch::stable::Tensor const& weight,  // [hidden_size]
    torch::stable::Tensor& scales,        // [num_tokens]
    double const var_epsilon,  // Variance epsilon used in norm calculation
    std::optional<torch::stable::Tensor> const& scale_ub,
    std::optional<torch::stable::Tensor>& residual) {
  int32_t hidden_size = input.size(-1);
  int32_t input_stride =
      torch::stable::view(input, {-1, hidden_size}).stride(0);
  auto num_tokens = input.numel() / hidden_size;

  dim3 grid(num_tokens);
  dim3 block(std::min(hidden_size, 1024));
  const torch::stable::accelerator::DeviceGuard device_guard(
      input.get_device_index());
  const cudaStream_t stream = get_current_cuda_stream();

  VLLM_STABLE_DISPATCH_BOOL(residual.has_value(), has_residual, [&] {
    VLLM_STABLE_DISPATCH_QUANT_TYPES(
        out.scalar_type(), "rms_norm_dynamic_per_token_quant_kernel", [&] {
          auto* out_ptr = out.mutable_data_ptr<scalar_t>();
          auto* scales_ptr = scales.mutable_data_ptr<float>();
          auto const* in_ptr = input.const_data_ptr<scalar_in_t>();
          auto const* w_ptr = weight.const_data_ptr<scalar_in_t>();
          auto const* ub_ptr =
              scale_ub.has_value() ? scale_ub->const_data_ptr<float>()
                                   : nullptr;
          auto* res_ptr =
              has_residual ? residual->mutable_data_ptr<scalar_in_t>()
                           : nullptr;
#ifndef USE_ROCM
          if constexpr (sizeof(scalar_in_t) == 2) {
            if (vllm::can_use_single_pass_rms_norm_quant(
                    num_tokens, hidden_size, input_stride, out_ptr, in_ptr,
                    w_ptr, res_ptr)) {
              vllm::launch_single_pass_rms_norm_quant<
                  scalar_in_t, scalar_t, has_residual, false, 0>(
                  out_ptr, scales_ptr, in_ptr, w_ptr, ub_ptr,
                  static_cast<float>(var_epsilon), hidden_size, input_stride,
                  res_ptr, 1, num_tokens, stream);
              return;
            }
          }
#endif
          vllm::rms_norm_dynamic_per_token_quant_kernel<scalar_in_t, scalar_t,
                                                        has_residual>
              <<<grid, block, 0, stream>>>(out_ptr, scales_ptr, in_ptr, w_ptr,
                                           ub_ptr, var_epsilon, hidden_size,
                                           input_stride, res_ptr);
        });
  });
}

void rms_norm_dynamic_per_token_quant(
    torch::stable::Tensor& out,           // [..., hidden_size]
    torch::stable::Tensor const& input,   // [..., hidden_size]
    torch::stable::Tensor const& weight,  // [hidden_size]
    torch::stable::Tensor& scales,        // [num_tokens]
    double const var_epsilon,  // Variance epsilon used in norm calculation
    std::optional<torch::stable::Tensor> scale_ub,
    std::optional<torch::stable::Tensor> residual) {
  static torch::headeronly::ScalarType kFp8Type =
      is_fp8_ocp() ? torch::headeronly::ScalarType::Float8_e4m3fn
                   : torch::headeronly::ScalarType::Float8_e4m3fnuz;
  STD_TORCH_CHECK(out.scalar_type() == kFp8Type ||
                  out.scalar_type() == torch::headeronly::ScalarType::Char);
  STD_TORCH_CHECK(out.is_contiguous());
  STD_TORCH_CHECK(input.stride(-1) == 1,
                  "Input must be contiguous in the last dimension");

  if (scale_ub.has_value()) {
    STD_TORCH_CHECK(out.scalar_type() == kFp8Type);
  }
  STD_TORCH_CHECK(weight.scalar_type() == input.scalar_type());
  STD_TORCH_CHECK(scales.scalar_type() == torch::headeronly::ScalarType::Float);
  if (residual) {
    STD_TORCH_CHECK(residual->scalar_type() == input.scalar_type());
    STD_TORCH_CHECK(residual->is_contiguous());
  }

  VLLM_STABLE_DISPATCH_FLOATING_TYPES(
      input.scalar_type(), "rms_norm_dynamic_per_token_quant_dispatch", [&] {
        rms_norm_dynamic_per_token_quant_dispatch<scalar_t>(
            out, input, weight, scales, var_epsilon, scale_ub, residual);
      });
}

// Residual add + RMS norm + dynamic per token
void rms_norm_per_block_quant_dispatch(
    torch::stable::Tensor& out,           // [..., hidden_size]
    torch::stable::Tensor const& input,   // [..., hidden_size]
    torch::stable::Tensor const& weight,  // [hidden_size]
    torch::stable::Tensor& scales,        // [num_tokens, hidden_size /
                                          // group_size] or
                                          // [hidden_size / group_size,
                                          // num_tokens]
    int32_t group_size,
    double const var_epsilon,  // Variance epsilon used in norm calculation
    std::optional<torch::stable::Tensor> const& scale_ub,
    std::optional<torch::stable::Tensor>& residual, bool is_scale_transposed) {
  int32_t hidden_size = input.size(-1);
  int32_t input_stride =
      torch::stable::view(input, {-1, hidden_size}).stride(0);

  STD_TORCH_CHECK(hidden_size % 4 == 0,
                  "Hidden size must be divisible by 4 for vectorized access");
  STD_TORCH_CHECK(input_stride % 4 == 0,
                  "Input stride must be divisible by 4 for vectorized access");
  STD_TORCH_CHECK(group_size % 4 == 0,
                  "Group size must be divisible by 4 for vectorized access");

  auto num_tokens = input.numel() / hidden_size;

  dim3 grid(num_tokens);
  const bool batch_invariant_launch = vllm::vllm_is_batch_invariant();
  const int max_block_size =
      batch_invariant_launch ? 512 : ((num_tokens <= 256) ? 512 : 256);
  dim3 block(std::min(hidden_size, max_block_size));
  const torch::stable::accelerator::DeviceGuard device_guard(
      input.get_device_index());
  const cudaStream_t stream = get_current_cuda_stream();

  VLLM_STABLE_DISPATCH_FLOATING_TYPES(
      input.scalar_type(), "rms_norm_per_block_quant_fp_dispatch", [&] {
        using scalar_in_t = scalar_t;
        VLLM_STABLE_DISPATCH_GROUP_SIZE(group_size, gs, [&] {
          VLLM_STABLE_DISPATCH_BOOL(residual.has_value(), has_residual, [&] {
            VLLM_STABLE_DISPATCH_BOOL(
                is_scale_transposed, transpose_scale, [&] {
                  VLLM_STABLE_DISPATCH_QUANT_TYPES(
                      out.scalar_type(), "rms_norm_per_block_quant_kernel",
                      [&] {
                        auto* out_ptr = out.mutable_data_ptr<scalar_t>();
                        auto* scales_ptr = scales.mutable_data_ptr<float>();
                        auto const* in_ptr =
                            input.const_data_ptr<scalar_in_t>();
                        auto const* w_ptr =
                            weight.const_data_ptr<scalar_in_t>();
                        auto const* ub_ptr =
                            scale_ub.has_value()
                                ? scale_ub->const_data_ptr<float>()
                                : nullptr;
                        auto* res_ptr =
                            has_residual
                                ? residual->mutable_data_ptr<scalar_in_t>()
                                : nullptr;
#ifndef USE_ROCM
                        if constexpr (sizeof(scalar_in_t) == 2) {
                          if (vllm::can_use_single_pass_rms_norm_quant(
                                  num_tokens, hidden_size, input_stride,
                                  out_ptr, in_ptr, w_ptr, res_ptr)) {
                            vllm::launch_single_pass_rms_norm_quant<
                                scalar_in_t, scalar_t, has_residual,
                                transpose_scale, gs>(
                                out_ptr, scales_ptr, in_ptr, w_ptr, ub_ptr,
                                static_cast<float>(var_epsilon), hidden_size,
                                input_stride, res_ptr, scales.stride(1),
                                num_tokens, stream);
                            return;
                          }
                        }
#endif
                        vllm::rms_norm_per_block_quant_kernel<
                            scalar_in_t, scalar_t, has_residual,
                            transpose_scale, gs><<<grid, block, 0, stream>>>(
                            out_ptr, scales_ptr, in_ptr, w_ptr, ub_ptr,
                            var_epsilon, hidden_size, input_stride, res_ptr,
                            scales.stride(1));
                      });
                });
          });
        });
      });
}

void rms_norm_per_block_quant(torch::stable::Tensor& out,
                              torch::stable::Tensor const& input,
                              torch::stable::Tensor const& weight,
                              torch::stable::Tensor& scales,
                              double const var_epsilon,
                              std::optional<torch::stable::Tensor> scale_ub,
                              std::optional<torch::stable::Tensor> residual,
                              int64_t group_size, bool is_scale_transposed) {
  static torch::headeronly::ScalarType kFp8Type =
      is_fp8_ocp() ? torch::headeronly::ScalarType::Float8_e4m3fn
                   : torch::headeronly::ScalarType::Float8_e4m3fnuz;
  STD_TORCH_CHECK(out.scalar_type() == kFp8Type ||
                  out.scalar_type() == torch::headeronly::ScalarType::Char);
  STD_TORCH_CHECK(out.is_contiguous());
  STD_TORCH_CHECK(input.stride(-1) == 1,
                  "Input must be contiguous in the last dimension");

  if (scale_ub.has_value()) {
    STD_TORCH_CHECK(out.scalar_type() == kFp8Type);
  }
  STD_TORCH_CHECK(weight.scalar_type() == input.scalar_type());
  STD_TORCH_CHECK(scales.scalar_type() == torch::headeronly::ScalarType::Float);
  if (residual) {
    STD_TORCH_CHECK(residual->scalar_type() == input.scalar_type());
    STD_TORCH_CHECK(residual->is_contiguous());
  }

  STD_TORCH_CHECK(group_size == 128 || group_size == 64,
                  "Unsupported group size: ", group_size);

  if (scales.stride(1) > 1) {
    STD_TORCH_CHECK(
        is_scale_transposed,
        "Outer scale stride must be 1 when scales are not transposed");
  }

  int64_t hidden_size = input.size(-1);
  STD_TORCH_CHECK(hidden_size > 0 && hidden_size % group_size == 0,
                  "hidden_size must be a positive multiple of group_size");
  int64_t num_tokens = input.numel() / hidden_size;
  int64_t num_groups = hidden_size / group_size;
  STD_TORCH_CHECK(scales.numel() >= num_tokens * num_groups,
                  "scales buffer too small: need ", num_tokens * num_groups,
                  " elements, got ", scales.numel());

  rms_norm_per_block_quant_dispatch(out, input, weight, scales, group_size,
                                    var_epsilon, scale_ub, residual,
                                    is_scale_transposed);
}
