/*
 * This file contains the CUDA kernels for the fused quantized layernorm.
 * The kernels correspond to the kernels in layernorm_kernels.cu, except they
 * also produce quantized output directly.
 * Currently, only static fp8 quantization is supported.
 */

#include <cstdint>
#include <numeric>

#include "torch_utils.h"

#include "cub_helpers.h"
#include "core/utils.hpp"
#include "layernorm_fast_utils.cuh"
#include "quantization/w8a8/fp8/common.cuh"
#include "type_convert.cuh"
#include "dispatch_utils.h"
#include "quantization/vectorization_utils.cuh"

namespace vllm {

#ifndef USE_ROCM
namespace layernorm_quant_fast {

using namespace vllm::layernorm_fast;

// Round normalized result through scalar_t and pack 8 FP8 outputs into uint2
// (64-bit coalesced store), matching rms_norm + static_scaled_fp8_quant
// bit-for-bit at E4M3 tie boundaries. Uses hardware cvt.rn.satfinite.e4m3x2
// on SM89+ (4 instructions per 8 elements) with exact fallback on SM75/SM80.
template <typename scalar_t, typename fp8_type>
__device__ __forceinline__ uint2 norm_pack_fp8(uint4 x_raw, float rms,
                                               uint4 w_raw, float scale_inv) {
  uint4 y_raw =
      VecOps16<scalar_t>::template norm_pack<true>(x_raw, rms, w_raw);
  float yf[kVec];
  VecOps16<scalar_t>::unpack_to_float(y_raw, yf);
  uint2 q_packed;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  if constexpr (std::is_same_v<fp8_type, c10::Float8_e4m3fn>) {
    uint16_t* dst16 = reinterpret_cast<uint16_t*>(&q_packed);
  #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float const a = yf[2 * i] * scale_inv;
      float const b = yf[2 * i + 1] * scale_inv;
      uint16_t q2;
      asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
          : "=h"(q2)
          : "f"(b), "f"(a));
      dst16[i] = q2;
    }
    return q_packed;
  }
#endif
  scaled_fp8_conversion_vec<true, fp8_type, kVec>(
      reinterpret_cast<fp8_type*>(&q_packed), yf, scale_inv);
  return q_packed;
}

// Sub-warp multi-row static-FP8 RMSNorm for 16-bit hidden_size <= 512.
// Uses the exact same reduction tree as rms_norm_subwarp_kernel.
template <typename scalar_t, typename fp8_type, int kBlockThreads,
          int kLanesPerRow, int kChunks, bool Aligned>
__global__ __launch_bounds__(kBlockThreads) void rms_norm_subwarp_fp8_kernel(
    fp8_type* __restrict__ out, scalar_t const* __restrict__ input,
    int64_t const input_stride, scalar_t const* __restrict__ weight,
    float const* __restrict__ scale, float const epsilon,
    uint32_t const num_tokens, int32_t const hidden_size,
    float const inv_hidden_size, uint32_t const rows_per_subwarp) {
  static_assert(kBlockThreads % kWarpSize == 0);
  static_assert(kLanesPerRow > 0 && kLanesPerRow <= kWarpSize &&
                (kLanesPerRow & (kLanesPerRow - 1)) == 0);
  constexpr uint32_t kRowsPerCTA =
      static_cast<uint32_t>(kBlockThreads / kLanesPerRow);
  constexpr uint32_t kRowsPerWarp =
      static_cast<uint32_t>(kWarpSize / kLanesPerRow);

  uint32_t const warp_id = static_cast<uint32_t>(threadIdx.x) / kWarpSize;
  uint32_t const cta_row_base =
      static_cast<uint32_t>(blockIdx.x) * kRowsPerCTA * rows_per_subwarp;
  uint32_t const warp_row_base = cta_row_base + warp_id * kRowsPerWarp;
  if (warp_row_base >= num_tokens) {
    return;
  }

  uint32_t const lane_in_warp =
      static_cast<uint32_t>(threadIdx.x) & (kWarpSize - 1u);
  uint32_t const subwarp_in_warp = lane_in_warp / kLanesPerRow;
  int32_t const lane = static_cast<int32_t>(lane_in_warp & (kLanesPerRow - 1u));
  int32_t const num_vecs = hidden_size / kVec;
  float const hidden_f = static_cast<float>(hidden_size);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaGridDependencySynchronize();
#endif

  float const scale_inv = fp8_reciprocal_scale(*scale);
  uint4 w_hoisted{};
  if constexpr (kChunks == 1) {
    if (lane < num_vecs) {
      w_hoisted = load_vec8<scalar_t, Aligned>(weight + lane * kVec);
    }
  }

  uint32_t const n_iters = (kChunks == 1) ? rows_per_subwarp : 1u;
  for (uint32_t iter = 0; iter < n_iters; ++iter) {
    uint32_t const wbase = warp_row_base + iter * kRowsPerCTA;
    if (wbase >= num_tokens) {
      break;
    }
    uint32_t const row_idx = wbase + subwarp_in_warp;
    bool const active = row_idx < num_tokens;

    scalar_t const* input_row =
        input + static_cast<int64_t>(row_idx) * input_stride;
    uint4 x_raw[kChunks];
    float local_ss = 0.0f;

    if (active) {
#pragma unroll
      for (int c = 0; c < kChunks; ++c) {
        int32_t const vec_idx = c * kLanesPerRow + lane;
        if (vec_idx < num_vecs) {
          x_raw[c] = load_vec8<scalar_t, Aligned>(input_row + vec_idx * kVec);
        }
      }
#pragma unroll
      for (int c = 0; c < kChunks; ++c) {
        int32_t const vec_idx = c * kLanesPerRow + lane;
        if (vec_idx < num_vecs) {
          local_ss += VecOps16<scalar_t>::sum_squares(x_raw[c]);
        }
      }
    }

    float const total_ss = subwarp_reduce_sum<kLanesPerRow>(local_ss);

    if (active) {
      float const mean_ss =
          exact_div_via_rcp(total_ss, hidden_f, inv_hidden_size);
      float const rms = rsqrtf(mean_ss + epsilon);
      fp8_type* out_row = out + static_cast<int64_t>(row_idx) *
                                    static_cast<int64_t>(hidden_size);
#pragma unroll
      for (int c = 0; c < kChunks; ++c) {
        int32_t const vec_idx = c * kLanesPerRow + lane;
        if (vec_idx < num_vecs) {
          uint4 w_raw =
              (kChunks == 1)
                  ? w_hoisted
                  : load_vec8<scalar_t, Aligned>(weight + vec_idx * kVec);
          uint2 q_packed =
              norm_pack_fp8<scalar_t, fp8_type>(x_raw[c], rms, w_raw,
                                                scale_inv);
          store_fp8_vec8<fp8_type, Aligned>(out_row + vec_idx * kVec, q_packed);
        }
      }
    }
  }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// Single-pass register-resident static-FP8 RMSNorm for 16-bit
// 512 < hidden_size <= 8192. Matches rms_norm_reg_kernel bit-for-bit.
template <typename scalar_t, typename fp8_type, int kBlockSize, int kMaxChunks,
          bool Aligned>
__global__ __launch_bounds__(kBlockSize) void rms_norm_reg_fp8_kernel(
    fp8_type* __restrict__ out, scalar_t const* __restrict__ input,
    int64_t const input_stride, scalar_t const* __restrict__ weight,
    float const* __restrict__ scale, float const epsilon,
    int32_t const hidden_size, float const inv_hidden_size) {
  constexpr int kNumWarps = kBlockSize / kWarpSize;
  __shared__ float s_sum[kNumWarps];

  int64_t const row_idx = static_cast<int64_t>(blockIdx.x);
  int32_t const tid = static_cast<int32_t>(threadIdx.x);
  int32_t const num_vecs = hidden_size / kVec;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaGridDependencySynchronize();
#endif

  scalar_t const* input_row = input + row_idx * input_stride;
  uint4 x_raw[kMaxChunks];
  float local_ss = 0.0f;

  if constexpr (kMaxChunks <= 2) {
#pragma unroll
    for (int c = 0; c < kMaxChunks; ++c) {
      int32_t const vec_idx = tid + c * kBlockSize;
      if (vec_idx < num_vecs) {
        x_raw[c] = load_vec8<scalar_t, Aligned>(input_row + vec_idx * kVec);
      }
    }
#pragma unroll
    for (int c = 0; c < kMaxChunks; ++c) {
      int32_t const vec_idx = tid + c * kBlockSize;
      if (vec_idx < num_vecs) {
        local_ss += VecOps16<scalar_t>::sum_squares(x_raw[c]);
      }
    }
  } else {
#pragma unroll
    for (int c = 0; c < kMaxChunks; ++c) {
      int32_t const vec_idx = tid + c * kBlockSize;
      if (vec_idx < num_vecs) {
        uint4 v = load_vec8<scalar_t, Aligned>(input_row + vec_idx * kVec);
        x_raw[c] = v;
        local_ss += VecOps16<scalar_t>::sum_squares(v);
      }
    }
  }

  float const total_ss = block_reduce_sum<kBlockSize>(local_ss, s_sum);
  float const mean_ss = exact_div_via_rcp(
      total_ss, static_cast<float>(hidden_size), inv_hidden_size);
  float const rms = rsqrtf(mean_ss + epsilon);
  float const scale_inv = fp8_reciprocal_scale(*scale);

  fp8_type* out_row = out + row_idx * static_cast<int64_t>(hidden_size);

#pragma unroll
  for (int c = 0; c < kMaxChunks; ++c) {
    int32_t const vec_idx = tid + c * kBlockSize;
    if (vec_idx < num_vecs) {
      uint4 w_raw = load_vec8<scalar_t, Aligned>(weight + vec_idx * kVec);
      uint2 q_packed =
          norm_pack_fp8<scalar_t, fp8_type>(x_raw[c], rms, w_raw, scale_inv);
      store_fp8_vec8<fp8_type, Aligned>(out_row + vec_idx * kVec, q_packed);
    }
  }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// Low-register 2-pass vectorized static-FP8 RMSNorm for hidden_size > 8192.
template <typename scalar_t, typename fp8_type, int kBlockSize, bool Aligned>
__global__ __launch_bounds__(kBlockSize) void rms_norm_stream_fp8_kernel(
    fp8_type* __restrict__ out, scalar_t const* __restrict__ input,
    int64_t const input_stride, scalar_t const* __restrict__ weight,
    float const* __restrict__ scale, float const epsilon,
    int32_t const hidden_size, float const inv_hidden_size) {
  constexpr int kNumWarps = kBlockSize / kWarpSize;
  __shared__ float s_sum[kNumWarps];

  int64_t const row_idx = static_cast<int64_t>(blockIdx.x);
  int32_t const tid = static_cast<int32_t>(threadIdx.x);
  int32_t const num_vecs = hidden_size / kVec;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaGridDependencySynchronize();
#endif

  scalar_t const* input_row = input + row_idx * input_stride;
  float local_ss = 0.0f;
  for (int32_t vec_idx = tid; vec_idx < num_vecs; vec_idx += kBlockSize) {
    uint4 v = load_vec8<scalar_t, Aligned>(input_row + vec_idx * kVec);
    local_ss += VecOps16<scalar_t>::sum_squares(v);
  }

  float const total_ss = block_reduce_sum<kBlockSize>(local_ss, s_sum);
  float const mean_ss = exact_div_via_rcp(
      total_ss, static_cast<float>(hidden_size), inv_hidden_size);
  float const rms = rsqrtf(mean_ss + epsilon);
  float const scale_inv = fp8_reciprocal_scale(*scale);

  fp8_type* out_row = out + row_idx * static_cast<int64_t>(hidden_size);

  for (int32_t vec_idx = tid; vec_idx < num_vecs; vec_idx += kBlockSize) {
    uint4 x_raw = load_vec8<scalar_t, Aligned>(input_row + vec_idx * kVec);
    uint4 w_raw = load_vec8<scalar_t, Aligned>(weight + vec_idx * kVec);
    uint2 q_packed =
        norm_pack_fp8<scalar_t, fp8_type>(x_raw, rms, w_raw, scale_inv);
    store_fp8_vec8<fp8_type, Aligned>(out_row + vec_idx * kVec, q_packed);
  }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// Single-pass register-resident fused_add_rms_norm_static_fp8_quant for
// 16-bit hidden_size <= 8192. Matches fused_add_rms_norm_reg_kernel
// bit-for-bit, writes 64-bit packed uint2 FP8 outputs, and eliminates the
// second global residual read.
template <typename scalar_t, typename fp8_type, int kBlockSize, int kMaxChunks,
          bool Aligned>
__global__ __launch_bounds__(kBlockSize) void
fused_add_rms_norm_reg_fp8_kernel(
    fp8_type* __restrict__ out, scalar_t const* __restrict__ input,
    int64_t const input_stride, scalar_t* __restrict__ residual,
    scalar_t const* __restrict__ weight, float const* __restrict__ scale,
    float const epsilon, int32_t const hidden_size,
    float const inv_hidden_size) {
  constexpr int kNumWarps = kBlockSize / kWarpSize;
  __shared__ float s_sum[kNumWarps];

  int64_t const row_idx = static_cast<int64_t>(blockIdx.x);
  int32_t const tid = static_cast<int32_t>(threadIdx.x);
  int32_t const num_vecs = hidden_size / kVec;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaGridDependencySynchronize();
#endif

  scalar_t const* input_row = input + row_idx * input_stride;
  scalar_t* residual_row =
      residual + row_idx * static_cast<int64_t>(hidden_size);

  uint4 sum_raw[kMaxChunks];
  float local_ss = 0.0f;

#pragma unroll
  for (int c = 0; c < kMaxChunks; ++c) {
    int32_t const vec_idx = tid + c * kBlockSize;
    if (vec_idx < num_vecs) {
      uint4 in_v = load_vec8<scalar_t, Aligned>(input_row + vec_idx * kVec);
      uint4 res_v = load_vec8<scalar_t, Aligned>(residual_row + vec_idx * kVec);
      uint4 sum_v = VecOps16<scalar_t>::add_packed_exact(in_v, res_v);
      store_vec8<scalar_t, Aligned>(residual_row + vec_idx * kVec, sum_v);
      sum_raw[c] = sum_v;
      local_ss += VecOps16<scalar_t>::sum_squares(sum_v);
    }
  }

  float const total_ss = block_reduce_sum<kBlockSize>(local_ss, s_sum);
  float const mean_ss = exact_div_via_rcp(
      total_ss, static_cast<float>(hidden_size), inv_hidden_size);
  float const rms = rsqrtf(mean_ss + epsilon);
  float const scale_inv = fp8_reciprocal_scale(*scale);

  fp8_type* out_row = out + row_idx * static_cast<int64_t>(hidden_size);

#pragma unroll
  for (int c = 0; c < kMaxChunks; ++c) {
    int32_t const vec_idx = tid + c * kBlockSize;
    if (vec_idx < num_vecs) {
      uint4 w_raw = load_vec8<scalar_t, Aligned>(weight + vec_idx * kVec);
      uint2 q_packed =
          norm_pack_fp8<scalar_t, fp8_type>(sum_raw[c], rms, w_raw, scale_inv);
      store_fp8_vec8<fp8_type, Aligned>(out_row + vec_idx * kVec, q_packed);
    }
  }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// Low-register 2-pass vectorized fused_add_rms_norm_static_fp8_quant for
// hidden_size > 8192.
template <typename scalar_t, typename fp8_type, int kBlockSize, bool Aligned>
__global__ __launch_bounds__(kBlockSize) void
fused_add_rms_norm_stream_fp8_kernel(
    fp8_type* __restrict__ out, scalar_t const* __restrict__ input,
    int64_t const input_stride, scalar_t* __restrict__ residual,
    scalar_t const* __restrict__ weight, float const* __restrict__ scale,
    float const epsilon, int32_t const hidden_size,
    float const inv_hidden_size) {
  constexpr int kNumWarps = kBlockSize / kWarpSize;
  __shared__ float s_sum[kNumWarps];

  int64_t const row_idx = static_cast<int64_t>(blockIdx.x);
  int32_t const tid = static_cast<int32_t>(threadIdx.x);
  int32_t const num_vecs = hidden_size / kVec;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaGridDependencySynchronize();
#endif

  scalar_t const* input_row = input + row_idx * input_stride;
  scalar_t* residual_row =
      residual + row_idx * static_cast<int64_t>(hidden_size);

  float local_ss = 0.0f;
  for (int32_t vec_idx = tid; vec_idx < num_vecs; vec_idx += kBlockSize) {
    uint4 in_v = load_vec8<scalar_t, Aligned>(input_row + vec_idx * kVec);
    uint4 res_v = load_vec8<scalar_t, Aligned>(residual_row + vec_idx * kVec);
    uint4 sum_v = VecOps16<scalar_t>::add_packed_exact(in_v, res_v);
    store_vec8<scalar_t, Aligned>(residual_row + vec_idx * kVec, sum_v);
    local_ss += VecOps16<scalar_t>::sum_squares(sum_v);
  }

  float const total_ss = block_reduce_sum<kBlockSize>(local_ss, s_sum);
  float const mean_ss = exact_div_via_rcp(
      total_ss, static_cast<float>(hidden_size), inv_hidden_size);
  float const rms = rsqrtf(mean_ss + epsilon);
  float const scale_inv = fp8_reciprocal_scale(*scale);

  fp8_type* out_row = out + row_idx * static_cast<int64_t>(hidden_size);

  for (int32_t vec_idx = tid; vec_idx < num_vecs; vec_idx += kBlockSize) {
    uint4 sum_v = load_vec8<scalar_t, Aligned>(residual_row + vec_idx * kVec);
    uint4 w_raw = load_vec8<scalar_t, Aligned>(weight + vec_idx * kVec);
    uint2 q_packed =
        norm_pack_fp8<scalar_t, fp8_type>(sum_v, rms, w_raw, scale_inv);
    store_fp8_vec8<fp8_type, Aligned>(out_row + vec_idx * kVec, q_packed);
  }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <typename scalar_t, typename fp8_type, bool Aligned>
void dispatch_rms_norm_fp8_fast_16bit(
    fp8_type* out, scalar_t const* input, int64_t input_stride,
    scalar_t const* weight, float const* scale, float epsilon,
    uint32_t num_tokens, int32_t hidden_size, cudaStream_t stream,
    bool use_pdl) {
  int32_t const num_vecs = hidden_size / kVec;
  float const inv_hidden_size = 1.0f / static_cast<float>(hidden_size);

  if (num_vecs <= 64) {
    constexpr int kBlockThreads = 256;
    auto launch_subwarp = [&](auto lanes_tag, auto chunks_tag) {
      constexpr int kLanes = decltype(lanes_tag)::value;
      constexpr int kChunks = decltype(chunks_tag)::value;
      constexpr uint32_t kRowsPerCTA =
          static_cast<uint32_t>(kBlockThreads / kLanes);
      uint32_t rows_per_subwarp = 1u;
      if constexpr (kChunks == 1) {
        if (num_tokens >= kRowsPerCTA * 16384u) {
          rows_per_subwarp = 8u;
        } else if (num_tokens >= kRowsPerCTA * 4096u) {
          rows_per_subwarp = 4u;
        }
      }
      uint32_t const rows_per_block = kRowsPerCTA * rows_per_subwarp;
      uint32_t const grid_x =
          (num_tokens + rows_per_block - 1u) / rows_per_block;
      launch_with_pdl(
          rms_norm_subwarp_fp8_kernel<scalar_t, fp8_type, kBlockThreads, kLanes,
                                      kChunks, Aligned>,
          dim3(grid_x), dim3(kBlockThreads), stream, use_pdl, out, input,
          input_stride, weight, scale, epsilon, num_tokens, hidden_size,
          inv_hidden_size, rows_per_subwarp);
    };
    if (num_vecs <= 4) {
      launch_subwarp(std::integral_constant<int, 4>{},
                     std::integral_constant<int, 1>{});
    } else if (num_vecs <= 8) {
      launch_subwarp(std::integral_constant<int, 8>{},
                     std::integral_constant<int, 1>{});
    } else if (num_vecs <= 16) {
      launch_subwarp(std::integral_constant<int, 16>{},
                     std::integral_constant<int, 1>{});
    } else if (num_vecs <= 32) {
      launch_subwarp(std::integral_constant<int, 32>{},
                     std::integral_constant<int, 1>{});
    } else {
      launch_subwarp(std::integral_constant<int, 32>{},
                     std::integral_constant<int, 2>{});
    }
    return;
  }

  dim3 const grid(num_tokens);
  auto launch_reg = [&](auto block_tag, auto chunks_tag) {
    constexpr int kBlock = decltype(block_tag)::value;
    constexpr int kChunks = decltype(chunks_tag)::value;
    launch_with_pdl(
        rms_norm_reg_fp8_kernel<scalar_t, fp8_type, kBlock, kChunks, Aligned>,
        grid, dim3(kBlock), stream, use_pdl, out, input, input_stride, weight,
        scale, epsilon, hidden_size, inv_hidden_size);
  };
  if (num_vecs <= 128) {
    launch_reg(std::integral_constant<int, 128>{},
               std::integral_constant<int, 1>{});
  } else if (num_vecs <= 256) {
    launch_reg(std::integral_constant<int, 256>{},
               std::integral_constant<int, 1>{});
  } else if (num_vecs <= 512) {
    launch_reg(std::integral_constant<int, 256>{},
               std::integral_constant<int, 2>{});
  } else if (num_vecs <= 768) {
    launch_reg(std::integral_constant<int, 256>{},
               std::integral_constant<int, 3>{});
  } else if (num_vecs <= 1024) {
    launch_reg(std::integral_constant<int, 256>{},
               std::integral_constant<int, 4>{});
  } else {
    launch_with_pdl(
        rms_norm_stream_fp8_kernel<scalar_t, fp8_type, 256, Aligned>, grid,
        dim3(256), stream, use_pdl, out, input, input_stride, weight, scale,
        epsilon, hidden_size, inv_hidden_size);
  }
}

template <typename scalar_t, typename fp8_type, bool Aligned>
void dispatch_fused_add_rms_norm_fp8_fast_16bit(
    fp8_type* out, scalar_t const* input, int64_t input_stride,
    scalar_t* residual, scalar_t const* weight, float const* scale,
    float epsilon, uint32_t num_tokens, int32_t hidden_size,
    bool batch_invariant_launch, cudaStream_t stream, bool use_pdl) {
  int32_t const num_vecs = hidden_size / kVec;
  float const inv_hidden_size = 1.0f / static_cast<float>(hidden_size);
  dim3 const grid(num_tokens);

  auto launch_reg = [&](auto block_tag, auto chunks_tag) {
    constexpr int kBlock = decltype(block_tag)::value;
    constexpr int kChunks = decltype(chunks_tag)::value;
    launch_with_pdl(fused_add_rms_norm_reg_fp8_kernel<scalar_t, fp8_type,
                                                      kBlock, kChunks, Aligned>,
                    grid, dim3(kBlock), stream, use_pdl, out, input,
                    input_stride, residual, weight, scale, epsilon, hidden_size,
                    inv_hidden_size);
  };
  auto launch_stream = [&](auto block_tag) {
    constexpr int kBlock = decltype(block_tag)::value;
    launch_with_pdl(
        fused_add_rms_norm_stream_fp8_kernel<scalar_t, fp8_type, kBlock,
                                             Aligned>,
        grid, dim3(kBlock), stream, use_pdl, out, input, input_stride, residual,
        weight, scale, epsilon, hidden_size, inv_hidden_size);
  };

  bool const prefer_256 =
      !Aligned || batch_invariant_launch || (num_tokens >= 256u);
  if (num_vecs <= 32) {
    launch_reg(std::integral_constant<int, 32>{},
               std::integral_constant<int, 1>{});
  } else if (num_vecs <= 128) {
    launch_reg(std::integral_constant<int, 128>{},
               std::integral_constant<int, 1>{});
  } else if (num_vecs <= 256) {
    launch_reg(std::integral_constant<int, 256>{},
               std::integral_constant<int, 1>{});
  } else if (num_vecs <= 512) {
    if constexpr (Aligned) {
      if (prefer_256) {
        launch_reg(std::integral_constant<int, 256>{},
                   std::integral_constant<int, 2>{});
      } else {
        launch_reg(std::integral_constant<int, 512>{},
                   std::integral_constant<int, 1>{});
      }
    } else {
      launch_reg(std::integral_constant<int, 256>{},
                 std::integral_constant<int, 2>{});
    }
  } else if (num_vecs <= 768) {
    if constexpr (Aligned) {
      if (prefer_256) {
        launch_reg(std::integral_constant<int, 256>{},
                   std::integral_constant<int, 3>{});
      } else {
        launch_reg(std::integral_constant<int, 512>{},
                   std::integral_constant<int, 2>{});
      }
    } else {
      launch_reg(std::integral_constant<int, 256>{},
                 std::integral_constant<int, 3>{});
    }
  } else if (num_vecs <= 1024) {
    launch_reg(std::integral_constant<int, 512>{},
               std::integral_constant<int, 2>{});
  } else {
    if constexpr (Aligned) {
      if (prefer_256) {
        launch_stream(std::integral_constant<int, 256>{});
      } else {
        launch_stream(std::integral_constant<int, 512>{});
      }
    } else {
      launch_stream(std::integral_constant<int, 256>{});
    }
  }
}

}  // namespace layernorm_quant_fast
#endif  // !USE_ROCM

// TODO(woosuk): Further optimize this kernel.
template <typename scalar_t, typename fp8_type, int VEC_SIZE>
__global__ void rms_norm_static_fp8_quant_kernel(
    fp8_type* __restrict__ out,          // [..., hidden_size]
    const scalar_t* __restrict__ input,  // [..., hidden_size]
    const int64_t input_stride,
    const scalar_t* __restrict__ weight,  // [hidden_size]
    const float* __restrict__ scale,      // [1]
    const float epsilon, const int num_tokens, const int hidden_size) {
  __shared__ float s_variance;
  float variance = 0.0f;

  const int64_t token_idx = blockIdx.x;
  const scalar_t* input_row = input + token_idx * input_stride;

  auto vec_op = [&variance](const vec_n_t<scalar_t, VEC_SIZE>& vec) {
#pragma unroll
    for (int i = 0; i < VEC_SIZE; ++i) {
      float x = static_cast<float>(vec.val[i]);
      variance += x * x;
    }
  };
  auto scalar_op = [&variance](const scalar_t& val) {
    float x = static_cast<float>(val);
    variance += x * x;
  };
  vllm::vectorize_read_with_alignment<VEC_SIZE>(
      input_row, hidden_size, threadIdx.x, blockDim.x, vec_op, scalar_op);

  using BlockReduce = cub::BlockReduce<float, 1024>;
  __shared__ typename BlockReduce::TempStorage reduceStore;
  variance = BlockReduce(reduceStore).Reduce(variance, CubAddOp{}, blockDim.x);

  if (threadIdx.x == 0) {
    s_variance = rsqrtf(variance / hidden_size + epsilon);
  }
  __syncthreads();

  // invert scale to avoid division
  float const scale_inv = 1.0f / *scale;

  auto* v_in = reinterpret_cast<const vec_n_t<scalar_t, VEC_SIZE>*>(input_row);
  auto* v_w = reinterpret_cast<const vec_n_t<scalar_t, VEC_SIZE>*>(weight);
  for (int idx = threadIdx.x; idx < hidden_size / VEC_SIZE; idx += blockDim.x) {
    vec_n_t<scalar_t, VEC_SIZE> src1 = v_in[idx];
    vec_n_t<scalar_t, VEC_SIZE> src2 = v_w[idx];
#pragma unroll
    for (int j = 0; j < VEC_SIZE; j++) {
      float x = static_cast<float>(src1.val[j]);
      float w = static_cast<float>(src2.val[j]);
      // Round normalized result through scalar_t to match the precision of the
      // unfused composite (rms_norm writes scalar_t, then
      // static_scaled_fp8_quant re-loads it as float before FP8 conversion).
      // Without this round, the fused path is strictly more accurate and
      // disagrees with the composite at exact E4M3 quantization tie boundaries.
      scalar_t out_norm = static_cast<scalar_t>(x * s_variance * w);
      out[token_idx * hidden_size + idx * VEC_SIZE + j] =
          scaled_fp8_conversion<true, fp8_type>(static_cast<float>(out_norm),
                                                scale_inv);
    }
  }
}

/* Function specialization in the case of FP16/BF16 tensors.
   Additional optimizations we can make in this case are
   packed and vectorized operations, which help with the
   memory latency bottleneck. */
template <typename scalar_t, int width, typename fp8_type>
__global__ std::enable_if_t<(width > 0) && _typeConvert<scalar_t>::exists>
fused_add_rms_norm_static_fp8_quant_kernel(
    fp8_type* __restrict__ out,    // [..., hidden_size]
    scalar_t* __restrict__ input,  // [..., hidden_size]
    const int64_t input_stride,
    scalar_t* __restrict__ residual,      // [..., hidden_size]
    const scalar_t* __restrict__ weight,  // [hidden_size]
    const float* __restrict__ scale,      // [1]
    const float epsilon, const int num_tokens, const int hidden_size) {
  // Sanity checks on our vector struct and type-punned pointer arithmetic
  static_assert(std::is_pod_v<_f16Vec<scalar_t, width>>);
  static_assert(sizeof(_f16Vec<scalar_t, width>) == sizeof(scalar_t) * width);

  const int vec_hidden_size = hidden_size / width;
  const int64_t vec_input_stride = input_stride / width;
  const int64_t token_idx = blockIdx.x;
  __shared__ float s_variance;
  float variance = 0.0f;
  /* These and the argument pointers are all declared `restrict` as they are
     not aliased in practice. Argument pointers should not be dereferenced
     in this kernel as that would be undefined behavior */
  auto* __restrict__ input_v =
      reinterpret_cast<_f16Vec<scalar_t, width>*>(input);
  auto* __restrict__ residual_v =
      reinterpret_cast<_f16Vec<scalar_t, width>*>(residual);
  auto* __restrict__ weight_v =
      reinterpret_cast<const _f16Vec<scalar_t, width>*>(weight);

  for (int idx = threadIdx.x; idx < vec_hidden_size; idx += blockDim.x) {
    int64_t stride_id = token_idx * vec_input_stride + idx;
    int64_t id = token_idx * vec_hidden_size + idx;
    _f16Vec<scalar_t, width> temp = input_v[stride_id];
    temp += residual_v[id];
    variance += temp.sum_squares();
    residual_v[id] = temp;
  }

  using BlockReduce = cub::BlockReduce<float, 1024>;
  __shared__ typename BlockReduce::TempStorage reduceStore;
  variance = BlockReduce(reduceStore).Reduce(variance, CubAddOp{}, blockDim.x);

  if (threadIdx.x == 0) {
    s_variance = rsqrtf(variance / hidden_size + epsilon);
  }
  __syncthreads();

  // invert scale to avoid division
  float const scale_inv = 1.0f / *scale;

  for (int idx = threadIdx.x; idx < vec_hidden_size; idx += blockDim.x) {
    int64_t id = token_idx * vec_hidden_size + idx;
    _f16Vec<scalar_t, width> res = residual_v[id];
    _f16Vec<scalar_t, width> w = weight_v[idx];
    using Converter = _typeConvert<scalar_t>;
    using HipT = typename Converter::hip_type;
#pragma unroll
    for (int i = 0; i < width; ++i) {
      float x = Converter::convert(res.data[i]);
      float wf = Converter::convert(w.data[i]);
      // See note in rms_norm_static_fp8_quant_kernel: round through scalar_t
      // to match the unfused composite path at FP8 boundaries. We use the
      // backend's hip_type for the intermediate since c10::Half/BFloat16 has
      // ambiguous conversions on CUDA and no implicit conversion on ROCm.
      HipT out_norm_h = Converter::convert(x * s_variance * wf);
      out[id * width + i] = scaled_fp8_conversion<true, fp8_type>(
          Converter::convert(out_norm_h), scale_inv);
    }
  }
}

/* Generic fused_add_rms_norm_kernel
   The width field is not used here but necessary for other specializations.
 */
template <typename scalar_t, int width, typename fp8_type>
__global__ std::enable_if_t<(width == 0) || !_typeConvert<scalar_t>::exists>
fused_add_rms_norm_static_fp8_quant_kernel(
    fp8_type* __restrict__ out,    // [..., hidden_size]
    scalar_t* __restrict__ input,  // [..., hidden_size]
    const int64_t input_stride,
    scalar_t* __restrict__ residual,      // [..., hidden_size]
    const scalar_t* __restrict__ weight,  // [hidden_size]
    const float* __restrict__ scale,      // [1]
    const float epsilon, const int num_tokens, const int hidden_size) {
  __shared__ float s_variance;
  float variance = 0.0f;

  const int64_t token_idx = blockIdx.x;
  for (int idx = threadIdx.x; idx < hidden_size; idx += blockDim.x) {
    scalar_t z = input[token_idx * input_stride + idx];
    z += residual[token_idx * hidden_size + idx];
    float x = (float)z;
    variance += x * x;
    residual[token_idx * hidden_size + idx] = z;
  }

  using BlockReduce = cub::BlockReduce<float, 1024>;
  __shared__ typename BlockReduce::TempStorage reduceStore;
  variance = BlockReduce(reduceStore).Reduce(variance, CubAddOp{}, blockDim.x);

  if (threadIdx.x == 0) {
    s_variance = rsqrtf(variance / hidden_size + epsilon);
  }
  __syncthreads();

  // invert scale to avoid division
  float const scale_inv = 1.0f / *scale;

  for (int idx = threadIdx.x; idx < hidden_size; idx += blockDim.x) {
    float x = (float)residual[token_idx * hidden_size + idx];
    float w = (float)weight[idx];
    // See note in rms_norm_static_fp8_quant_kernel: round through scalar_t
    // to match the unfused composite path at FP8 boundaries.
    scalar_t out_norm = static_cast<scalar_t>(x * s_variance * w);
    out[token_idx * hidden_size + idx] = scaled_fp8_conversion<true, fp8_type>(
        static_cast<float>(out_norm), scale_inv);
  }
}

}  // namespace vllm

void rms_norm_static_fp8_quant(
    torch::stable::Tensor& out,     // [..., hidden_size]
    torch::stable::Tensor& input,   // [..., hidden_size]
    torch::stable::Tensor& weight,  // [hidden_size]
    torch::stable::Tensor& scale,   // [1]
    double epsilon) {
  STD_TORCH_CHECK(out.is_contiguous());
  int hidden_size = input.size(-1);
  if (hidden_size == 0 || input.numel() == 0) {
    return;
  }
  int64_t input_stride = input.stride(-2);
  int64_t num_tokens_i64 = input.numel() / hidden_size;
  int num_tokens = static_cast<int>(num_tokens_i64);

  // For large num_tokens, use smaller blocks to increase SM concurrency.
  const bool batch_invariant_launch = vllm::vllm_is_batch_invariant();
  const int device_idx = input.get_device_index();
  const torch::stable::accelerator::DeviceGuard device_guard(device_idx);
  const cudaStream_t stream = get_current_cuda_stream();

#ifndef USE_ROCM
  const auto stype = input.scalar_type();
  const bool is_16bit = (stype == torch::headeronly::ScalarType::BFloat16 ||
                         stype == torch::headeronly::ScalarType::Half);
  const bool shape_fits_fast =
      is_16bit && (input.stride(-1) == 1) && weight.is_contiguous() &&
      (hidden_size > 0) && (hidden_size % vllm::layernorm_fast::kVec == 0) &&
      (num_tokens_i64 > 0) &&
      (num_tokens_i64 <= static_cast<int64_t>(UINT32_MAX));
  if (shape_fits_fast) {
    auto out_ptr_u = reinterpret_cast<std::uintptr_t>(out.data_ptr());
    auto inp_ptr_u = reinterpret_cast<std::uintptr_t>(input.data_ptr());
    auto wt_ptr_u = reinterpret_cast<std::uintptr_t>(weight.data_ptr());
    bool all_aligned = (out_ptr_u % 8 == 0) && (inp_ptr_u % 16 == 0) &&
                       (wt_ptr_u % 16 == 0) &&
                       (input_stride % vllm::layernorm_fast::kVec == 0);
    const bool use_pdl = vllm::layernorm_fast::device_supports_pdl(device_idx);
    const float eps_f = static_cast<float>(epsilon);
    const uint32_t n_tok = static_cast<uint32_t>(num_tokens_i64);
    VLLM_STABLE_DISPATCH_FP8_TYPES(
        out.scalar_type(), "rms_norm_fp8_fast_type", [&] {
          auto launch_typed = [&](auto scalar_tag) {
            using scalar_t = decltype(scalar_tag);
            fp8_t* out_p = out.mutable_data_ptr<fp8_t>();
            scalar_t const* inp_p = input.const_data_ptr<scalar_t>();
            scalar_t const* wt_p = weight.const_data_ptr<scalar_t>();
            float const* sc_p = scale.const_data_ptr<float>();
            if (all_aligned) {
              vllm::layernorm_quant_fast::dispatch_rms_norm_fp8_fast_16bit<
                  scalar_t, fp8_t, true>(out_p, inp_p, input_stride, wt_p, sc_p,
                                         eps_f, n_tok, hidden_size, stream,
                                         use_pdl);
            } else {
              vllm::layernorm_quant_fast::dispatch_rms_norm_fp8_fast_16bit<
                  scalar_t, fp8_t, false>(out_p, inp_p, input_stride, wt_p,
                                          sc_p, eps_f, n_tok, hidden_size,
                                          stream, use_pdl);
            }
          };
          if (stype == torch::headeronly::ScalarType::BFloat16) {
            launch_typed(torch::headeronly::BFloat16{});
          } else {
            launch_typed(torch::headeronly::Half{});
          }
        });
    return;
  }
#endif

  const int max_block_size =
      batch_invariant_launch ? 1024 : ((num_tokens < 256) ? 1024 : 256);
  dim3 grid(num_tokens);
  VLLM_STABLE_DISPATCH_FLOATING_TYPES(
      input.scalar_type(), "rms_norm_kernel_scalar_type", [&] {
        VLLM_STABLE_DISPATCH_FP8_TYPES(
            out.scalar_type(), "rms_norm_kernel_fp8_type", [&] {
              const int calculated_vec_size =
                  std::gcd(16 / sizeof(scalar_t), hidden_size);
              const int block_size =
                  std::min(hidden_size / calculated_vec_size, max_block_size);
              dim3 block(block_size);
              VLLM_STABLE_DISPATCH_VEC_SIZE(calculated_vec_size, [&] {
                vllm::rms_norm_static_fp8_quant_kernel<scalar_t, fp8_t,
                                                       vec_size>
                    <<<grid, block, 0, stream>>>(
                        out.mutable_data_ptr<fp8_t>(),
                        input.const_data_ptr<scalar_t>(), input_stride,
                        weight.const_data_ptr<scalar_t>(),
                        scale.const_data_ptr<float>(), epsilon, num_tokens,
                        hidden_size);
              });
            });
      });
}

#define LAUNCH_FUSED_ADD_RMS_NORM(width)                                     \
  VLLM_STABLE_DISPATCH_FLOATING_TYPES(                                       \
      input.scalar_type(), "fused_add_rms_norm_kernel_scalar_type", [&] {    \
        VLLM_STABLE_DISPATCH_FP8_TYPES(                                      \
            out.scalar_type(), "fused_add_rms_norm_kernel_fp8_type", [&] {   \
              vllm::fused_add_rms_norm_static_fp8_quant_kernel<scalar_t,     \
                                                               width, fp8_t> \
                  <<<grid, block, 0, stream>>>(                              \
                      out.mutable_data_ptr<fp8_t>(),                         \
                      input.mutable_data_ptr<scalar_t>(), input_stride,      \
                      residual.mutable_data_ptr<scalar_t>(),                 \
                      weight.const_data_ptr<scalar_t>(),                     \
                      scale.const_data_ptr<float>(), epsilon, num_tokens,    \
                      hidden_size);                                          \
            });                                                              \
      });
void fused_add_rms_norm_static_fp8_quant(
    torch::stable::Tensor& out,       // [..., hidden_size],
    torch::stable::Tensor& input,     // [..., hidden_size]
    torch::stable::Tensor& residual,  // [..., hidden_size]
    torch::stable::Tensor& weight,    // [hidden_size]
    torch::stable::Tensor& scale,     // [1]
    double epsilon) {
  STD_TORCH_CHECK(out.is_contiguous());
  STD_TORCH_CHECK(residual.is_contiguous());
  STD_TORCH_CHECK(residual.scalar_type() == input.scalar_type());
  STD_TORCH_CHECK(weight.scalar_type() == input.scalar_type());
  int hidden_size = input.size(-1);
  if (hidden_size == 0 || input.numel() == 0) {
    return;
  }
  int64_t input_stride = input.stride(-2);
  int64_t num_tokens_i64 = input.numel() / hidden_size;
  int num_tokens = static_cast<int>(num_tokens_i64);

  dim3 grid(num_tokens);
  /* This kernel is memory-latency bound in many scenarios.
     When num_tokens is large, a smaller block size allows
     for increased block occupancy on CUs and better latency
     hiding on global mem ops. */
  const bool batch_invariant_launch = vllm::vllm_is_batch_invariant();
  const int max_block_size =
      batch_invariant_launch ? 1024 : ((num_tokens < 256) ? 1024 : 256);
  dim3 block(std::min(hidden_size, max_block_size));
  const int device_idx = input.get_device_index();
  const torch::stable::accelerator::DeviceGuard device_guard(device_idx);
  const cudaStream_t stream = get_current_cuda_stream();
  /*If the tensor types are FP16/BF16, try to use the optimized kernel
    with packed + vectorized ops.
    Max optimization is achieved with a width-8 vector of FP16/BF16s
    since we can load at most 128 bits at once in a global memory op.
    However, this requires each tensor's data to be aligned to 16
    bytes.
   */
  auto out_ptr = reinterpret_cast<std::uintptr_t>(out.data_ptr());
  auto inp_ptr = reinterpret_cast<std::uintptr_t>(input.data_ptr());
  auto res_ptr = reinterpret_cast<std::uintptr_t>(residual.data_ptr());
  auto wt_ptr = reinterpret_cast<std::uintptr_t>(weight.data_ptr());
  bool ptrs_are_aligned =
      inp_ptr % 16 == 0 && res_ptr % 16 == 0 && wt_ptr % 16 == 0;

#ifndef USE_ROCM
  const auto stype = input.scalar_type();
  const bool is_16bit = (stype == torch::headeronly::ScalarType::BFloat16 ||
                         stype == torch::headeronly::ScalarType::Half);
  const bool all_aligned = ptrs_are_aligned && (out_ptr % 8 == 0) &&
                           (input_stride % 8 == 0);
  const bool can_use_fast_fused =
      is_16bit && (input.stride(-1) == 1) && weight.is_contiguous() &&
      (hidden_size > 0) && (hidden_size % 8 == 0) && (num_tokens_i64 > 0) &&
      (num_tokens_i64 <= static_cast<int64_t>(UINT32_MAX)) &&
      (all_aligned || batch_invariant_launch);
  if (can_use_fast_fused) {
    const bool use_pdl = vllm::layernorm_fast::device_supports_pdl(device_idx);
    const float eps_f = static_cast<float>(epsilon);
    const uint32_t n_tok = static_cast<uint32_t>(num_tokens_i64);
    VLLM_STABLE_DISPATCH_FP8_TYPES(
        out.scalar_type(), "fused_add_rms_norm_fp8_fast_type", [&] {
          auto launch_typed = [&](auto scalar_tag) {
            using scalar_t = decltype(scalar_tag);
            fp8_t* out_p = out.mutable_data_ptr<fp8_t>();
            scalar_t const* inp_p = input.const_data_ptr<scalar_t>();
            scalar_t* res_p = residual.mutable_data_ptr<scalar_t>();
            scalar_t const* wt_p = weight.const_data_ptr<scalar_t>();
            float const* sc_p = scale.const_data_ptr<float>();
            if (all_aligned) {
              vllm::layernorm_quant_fast::
                  dispatch_fused_add_rms_norm_fp8_fast_16bit<scalar_t, fp8_t,
                                                             true>(
                      out_p, inp_p, input_stride, res_p, wt_p, sc_p, eps_f,
                      n_tok, hidden_size, batch_invariant_launch, stream,
                      use_pdl);
            } else {
              vllm::layernorm_quant_fast::
                  dispatch_fused_add_rms_norm_fp8_fast_16bit<scalar_t, fp8_t,
                                                             false>(
                      out_p, inp_p, input_stride, res_p, wt_p, sc_p, eps_f,
                      n_tok, hidden_size, batch_invariant_launch, stream,
                      use_pdl);
            }
          };
          if (stype == torch::headeronly::ScalarType::BFloat16) {
            launch_typed(torch::headeronly::BFloat16{});
          } else {
            launch_typed(torch::headeronly::Half{});
          }
        });
    return;
  }
#endif

  if (ptrs_are_aligned && hidden_size % 8 == 0 && input_stride % 8 == 0 &&
      !batch_invariant_launch) {
    LAUNCH_FUSED_ADD_RMS_NORM(8);
  } else {
    LAUNCH_FUSED_ADD_RMS_NORM(0);
  }
}
