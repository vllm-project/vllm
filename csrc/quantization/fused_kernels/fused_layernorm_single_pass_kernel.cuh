/*
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright contributors to the vLLM project
 *
 * Include-only single-pass register-resident CUDA kernel for fused RMSNorm +
 * dynamic per-token / per-block (group_size 64/128) FP8/INT8 quantization.
 */

#pragma once

#ifndef USE_ROCM

#include <cstdint>
#include <type_traits>

#include "../../dispatch_utils.h"
#include "fused_layernorm_single_pass_entry.h"
#include "quantization/utils.cuh"
#include "quant_conversions.cuh"

namespace vllm {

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

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && \
    defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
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

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && \
    defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
  cudaTriggerProgrammaticLaunchCompletion();
#endif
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
  // Pre-SM90 GPUs do not support PDL, and attaching the attribute still adds
  // a programmatic edge to captured CUDA graphs.
  if (get_device_prop()->major >= 9) {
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
    cudaError_t err = cudaLaunchKernelEx(
        &config, kernel, out, scales, input, weight, scale_ub, var_epsilon,
        hidden_size, input_stride, residual, outer_scale_stride);
    STD_TORCH_CHECK(err == cudaSuccess,
                    "rms_norm_quant_single_pass_kernel launch failed: ",
                    cudaGetErrorString(err));
    return;
  }
#endif
  kernel<<<grid, block, 0, stream>>>(out, scales, input, weight, scale_ub,
                                     var_epsilon, hidden_size, input_stride,
                                     residual, outer_scale_stride);
}

template <typename scalar_in_t>
void launch_single_pass_per_token_quant(
    VLLM_RMS_NORM_SP_PER_TOKEN_SIG(scalar_in_t)) {
  VLLM_STABLE_DISPATCH_BOOL(residual != nullptr, has_residual, [&] {
    VLLM_STABLE_DISPATCH_QUANT_TYPES(
        out_dtype, "rms_norm_dynamic_per_token_quant_single_pass", [&] {
          launch_single_pass_rms_norm_quant<scalar_in_t, scalar_t, has_residual,
                                            false, 0>(
              static_cast<scalar_t*>(out), scales, input, weight, scale_ub,
              var_epsilon, hidden_size, input_stride, residual, 1, num_tokens,
              stream);
        });
  });
}

template <typename scalar_in_t>
void launch_single_pass_per_block_quant(
    VLLM_RMS_NORM_SP_PER_BLOCK_SIG(scalar_in_t)) {
  VLLM_STABLE_DISPATCH_GROUP_SIZE(group_size, gs, [&] {
    VLLM_STABLE_DISPATCH_BOOL(residual != nullptr, has_residual, [&] {
      VLLM_STABLE_DISPATCH_BOOL(is_scale_transposed, transpose_scale, [&] {
        VLLM_STABLE_DISPATCH_QUANT_TYPES(
            out_dtype, "rms_norm_per_block_quant_single_pass", [&] {
              launch_single_pass_rms_norm_quant<scalar_in_t, scalar_t,
                                                has_residual, transpose_scale,
                                                gs>(
                  static_cast<scalar_t*>(out), scales, input, weight, scale_ub,
                  var_epsilon, hidden_size, input_stride, residual,
                  outer_scale_stride, num_tokens, stream);
            });
      });
    });
  });
}

}  // namespace vllm

#endif  // !USE_ROCM
