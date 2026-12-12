#include <cstdint>
#include <numeric>

#include "torch_utils.h"

#include "cub_helpers.h"
#include "core/utils.hpp"
#include "layernorm_fast_utils.cuh"
#include "type_convert.cuh"
#include "dispatch_utils.h"
#include "quantization/vectorization_utils.cuh"

namespace vllm {

#ifndef USE_ROCM
namespace layernorm_fast {

// Kernel 1: Zero-SMEM, zero-barrier, single-pass register-resident sub-warp
// multi-row RMSNorm for 16-bit hidden_size <= 512 (QK-Norm D=32/64/128/192/256
// and MLA kv_a_layernorm D=512). Supports 2D/3D/4D contiguous or strided views
// and 1D/2D batched weights with bitwise-identical reduction across ranks.
// For kChunks == 1 and large grids, loops multiple rows per sub-warp while
// hoisting 1D weight registers once to stay <= 32 regs/thread (100% occupancy)
// and cut L1TEX weight-load traffic by up to 8x.
template <typename scalar_t, int kBlockThreads, int kLanesPerRow, int kChunks,
          bool HasWeight, bool Aligned>
__global__ __launch_bounds__(kBlockThreads) void rms_norm_subwarp_kernel(
    scalar_t* __restrict__ out, scalar_t const* __restrict__ input,
    scalar_t const* __restrict__ weight, RowAddrParams addr,
    float const epsilon, uint32_t const num_tokens, int32_t const hidden_size,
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

  // Hoist 1D weight once across multiple rows for kChunks == 1 (4 extra regs,
  // keeping total <= 32 regs/thread).
  bool const hoisted_weight =
      (kChunks == 1) && HasWeight && (addr.weight_stride == 0);
  uint4 w_hoisted{};
  if constexpr (kChunks == 1 && HasWeight) {
    if (hoisted_weight && lane < num_vecs) {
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

    scalar_t const* input_row = nullptr;
    scalar_t const* weight_row = nullptr;
    uint4 x_raw[kChunks];
    float local_ss = 0.0f;

    if (active) {
      resolve_row_ptrs(row_idx, input, weight, addr, input_row, weight_row);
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
      scalar_t* out_row = out + static_cast<int64_t>(row_idx) *
                                    static_cast<int64_t>(hidden_size);
#pragma unroll
      for (int c = 0; c < kChunks; ++c) {
        int32_t const vec_idx = c * kLanesPerRow + lane;
        if (vec_idx < num_vecs) {
          uint4 w_raw{};
          if constexpr (HasWeight) {
            if constexpr (kChunks == 1) {
              w_raw = hoisted_weight
                          ? w_hoisted
                          : load_vec8<scalar_t, Aligned>(weight_row +
                                                         vec_idx * kVec);
            } else {
              w_raw = load_vec8<scalar_t, Aligned>(weight_row + vec_idx * kVec);
            }
          }
          uint4 y_raw = VecOps16<scalar_t>::template norm_pack<HasWeight>(
              x_raw[c], rms, w_raw);
          store_vec8<scalar_t, Aligned>(out_row + vec_idx * kVec, y_raw);
        }
      }
    }
  }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// Kernel 2: Single-pass register-resident RMSNorm for 16-bit
// 512 < hidden_size <= 8192. Keeps packed uint4 chunks in registers to
// eliminate the second global input read while using a single-barrier
// warp-shuffle reduction (<= 64 B static SMEM).
template <typename scalar_t, int kBlockSize, int kMaxChunks, bool HasWeight,
          bool Aligned>
__global__ __launch_bounds__(kBlockSize) void rms_norm_reg_kernel(
    scalar_t* __restrict__ out, scalar_t const* __restrict__ input,
    scalar_t const* __restrict__ weight, RowAddrParams addr,
    float const epsilon, int32_t const hidden_size,
    float const inv_hidden_size) {
  constexpr int kNumWarps = kBlockSize / kWarpSize;
  __shared__ float s_sum[kNumWarps];

  uint32_t const row_idx = static_cast<uint32_t>(blockIdx.x);
  int32_t const tid = static_cast<int32_t>(threadIdx.x);
  int32_t const num_vecs = hidden_size / kVec;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaGridDependencySynchronize();
#endif

  scalar_t const* input_row = nullptr;
  scalar_t const* weight_row = nullptr;
  resolve_row_ptrs(row_idx, input, weight, addr, input_row, weight_row);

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

  scalar_t* out_row =
      out + static_cast<int64_t>(row_idx) * static_cast<int64_t>(hidden_size);

#pragma unroll
  for (int c = 0; c < kMaxChunks; ++c) {
    int32_t const vec_idx = tid + c * kBlockSize;
    if (vec_idx < num_vecs) {
      uint4 w_raw{};
      if constexpr (HasWeight) {
        w_raw = load_vec8<scalar_t, Aligned>(weight_row + vec_idx * kVec);
      }
      uint4 y_raw = VecOps16<scalar_t>::template norm_pack<HasWeight>(
          x_raw[c], rms, w_raw);
      store_vec8<scalar_t, Aligned>(out_row + vec_idx * kVec, y_raw);
    }
  }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// Kernel 2b: Low-register 2-pass vectorized RMSNorm for very large hidden
// dimensions (hidden_size > 8192). Maintains 100% occupancy (8 CTAs/SM at
// 256 threads, <= 28 regs/thread) with single-barrier warp reduction and PDL.
template <typename scalar_t, int kBlockSize, bool HasWeight, bool Aligned>
__global__ __launch_bounds__(kBlockSize) void rms_norm_stream_kernel(
    scalar_t* __restrict__ out, scalar_t const* __restrict__ input,
    scalar_t const* __restrict__ weight, RowAddrParams addr,
    float const epsilon, int32_t const hidden_size,
    float const inv_hidden_size) {
  constexpr int kNumWarps = kBlockSize / kWarpSize;
  __shared__ float s_sum[kNumWarps];

  uint32_t const row_idx = static_cast<uint32_t>(blockIdx.x);
  int32_t const tid = static_cast<int32_t>(threadIdx.x);
  int32_t const num_vecs = hidden_size / kVec;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaGridDependencySynchronize();
#endif

  scalar_t const* input_row = nullptr;
  scalar_t const* weight_row = nullptr;
  resolve_row_ptrs(row_idx, input, weight, addr, input_row, weight_row);

  float local_ss = 0.0f;
  for (int32_t vec_idx = tid; vec_idx < num_vecs; vec_idx += kBlockSize) {
    uint4 v = load_vec8<scalar_t, Aligned>(input_row + vec_idx * kVec);
    local_ss += VecOps16<scalar_t>::sum_squares(v);
  }

  float const total_ss = block_reduce_sum<kBlockSize>(local_ss, s_sum);
  float const mean_ss = exact_div_via_rcp(
      total_ss, static_cast<float>(hidden_size), inv_hidden_size);
  float const rms = rsqrtf(mean_ss + epsilon);

  scalar_t* out_row =
      out + static_cast<int64_t>(row_idx) * static_cast<int64_t>(hidden_size);

  for (int32_t vec_idx = tid; vec_idx < num_vecs; vec_idx += kBlockSize) {
    uint4 x_raw = load_vec8<scalar_t, Aligned>(input_row + vec_idx * kVec);
    uint4 w_raw{};
    if constexpr (HasWeight) {
      w_raw = load_vec8<scalar_t, Aligned>(weight_row + vec_idx * kVec);
    }
    uint4 y_raw =
        VecOps16<scalar_t>::template norm_pack<HasWeight>(x_raw, rms, w_raw);
    store_vec8<scalar_t, Aligned>(out_row + vec_idx * kVec, y_raw);
  }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// Kernel 3: Single-pass register-resident fused_add_rms_norm for 16-bit
// hidden_size <= 16384. Adds input + residual via exact __hadd2, stores
// residual immediately in Pass 1, caches packed sum in uint4 registers to
// eliminate the second global residual read, and supports vectorized
// batch-invariant execution across both aligned and unaligned pointers.
template <typename scalar_t, int kBlockSize, int kMaxChunks, bool HasWeight,
          bool Aligned>
__global__ __launch_bounds__(kBlockSize) void fused_add_rms_norm_reg_kernel(
    scalar_t* __restrict__ input, int64_t const input_stride,
    scalar_t* __restrict__ residual, int64_t const residual_stride,
    scalar_t const* __restrict__ weight, float const epsilon,
    int32_t const hidden_size, float const inv_hidden_size) {
  constexpr int kNumWarps = kBlockSize / kWarpSize;
  __shared__ float s_sum[kNumWarps];

  int64_t const row_idx = static_cast<int64_t>(blockIdx.x);
  int32_t const tid = static_cast<int32_t>(threadIdx.x);
  int32_t const num_vecs = hidden_size / kVec;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaGridDependencySynchronize();
#endif

  scalar_t* input_row = input + row_idx * input_stride;
  scalar_t* residual_row = residual + row_idx * residual_stride;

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

#pragma unroll
  for (int c = 0; c < kMaxChunks; ++c) {
    int32_t const vec_idx = tid + c * kBlockSize;
    if (vec_idx < num_vecs) {
      uint4 w_raw{};
      if constexpr (HasWeight) {
        w_raw = load_vec8<scalar_t, Aligned>(weight + vec_idx * kVec);
      }
      uint4 y_raw = VecOps16<scalar_t>::template norm_pack<HasWeight>(
          sum_raw[c], rms, w_raw);
      store_vec8<scalar_t, Aligned>(input_row + vec_idx * kVec, y_raw);
    }
  }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// Kernel 3b: Low-register 2-pass vectorized fused_add_rms_norm for very large
// hidden dimensions (hidden_size > 8192). Keeps 100% occupancy (8 CTAs/SM at
// 256 threads) with exact __hadd2 residual, single-barrier warp reduction,
// Hopper PDL, and vectorized batch-invariant execution.
template <typename scalar_t, int kBlockSize, bool HasWeight, bool Aligned>
__global__ __launch_bounds__(kBlockSize) void fused_add_rms_norm_stream_kernel(
    scalar_t* __restrict__ input, int64_t const input_stride,
    scalar_t* __restrict__ residual, int64_t const residual_stride,
    scalar_t const* __restrict__ weight, float const epsilon,
    int32_t const hidden_size, float const inv_hidden_size) {
  constexpr int kNumWarps = kBlockSize / kWarpSize;
  __shared__ float s_sum[kNumWarps];

  int64_t const row_idx = static_cast<int64_t>(blockIdx.x);
  int32_t const tid = static_cast<int32_t>(threadIdx.x);
  int32_t const num_vecs = hidden_size / kVec;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaGridDependencySynchronize();
#endif

  scalar_t* input_row = input + row_idx * input_stride;
  scalar_t* residual_row = residual + row_idx * residual_stride;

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

  for (int32_t vec_idx = tid; vec_idx < num_vecs; vec_idx += kBlockSize) {
    uint4 sum_v = load_vec8<scalar_t, Aligned>(residual_row + vec_idx * kVec);
    uint4 w_raw{};
    if constexpr (HasWeight) {
      w_raw = load_vec8<scalar_t, Aligned>(weight + vec_idx * kVec);
    }
    uint4 y_raw =
        VecOps16<scalar_t>::template norm_pack<HasWeight>(sum_v, rms, w_raw);
    store_vec8<scalar_t, Aligned>(input_row + vec_idx * kVec, y_raw);
  }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <typename scalar_t, bool HasWeight, bool Aligned>
void dispatch_rms_norm_fast_16bit(
    scalar_t* out, scalar_t const* input, scalar_t const* weight,
    RowAddrParams const& addr, float epsilon, uint32_t num_tokens,
    int32_t hidden_size, bool batch_invariant_launch, cudaStream_t stream,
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
      // Use multi-row sub-warp loop only when enough rows exist to keep
      // >= 1024 CTAs in flight across all SMs (preventing wave underfill on
      // medium grids while amortizing weight loads on large prefill QK-Norm).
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
          rms_norm_subwarp_kernel<scalar_t, kBlockThreads, kLanes, kChunks,
                                  HasWeight, Aligned>,
          dim3(grid_x), dim3(kBlockThreads), stream, use_pdl, out, input,
          weight, addr, epsilon, num_tokens, hidden_size, inv_hidden_size,
          rows_per_subwarp);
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
        rms_norm_reg_kernel<scalar_t, kBlock, kChunks, HasWeight, Aligned>,
        grid, dim3(kBlock), stream, use_pdl, out, input, weight, addr, epsilon,
        hidden_size, inv_hidden_size);
  };
  auto launch_stream = [&](auto block_tag) {
    constexpr int kBlock = decltype(block_tag)::value;
    launch_with_pdl(
        rms_norm_stream_kernel<scalar_t, kBlock, HasWeight, Aligned>, grid,
        dim3(kBlock), stream, use_pdl, out, input, weight, addr, epsilon,
        hidden_size, inv_hidden_size);
  };

  // Always select a num_tokens-independent block schedule so rms_norm is
  // bitwise batch-invariant and 3D/4D batched-weight launches match looping
  // over the outermost dimension bit-for-bit across all hidden sizes.
  (void)batch_invariant_launch;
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
    launch_stream(std::integral_constant<int, 256>{});
  }
}

template <typename scalar_t, bool HasWeight, bool Aligned>
void dispatch_fused_add_rms_norm_fast_16bit(
    scalar_t* input, int64_t input_stride, scalar_t* residual,
    int64_t residual_stride, scalar_t const* weight, float epsilon,
    uint32_t num_tokens, int32_t hidden_size, bool batch_invariant_launch,
    cudaStream_t stream, bool use_pdl) {
  int32_t const num_vecs = hidden_size / kVec;
  float const inv_hidden_size = 1.0f / static_cast<float>(hidden_size);
  dim3 const grid(num_tokens);

  auto launch_reg = [&](auto block_tag, auto chunks_tag) {
    constexpr int kBlock = decltype(block_tag)::value;
    constexpr int kChunks = decltype(chunks_tag)::value;
    launch_with_pdl(fused_add_rms_norm_reg_kernel<scalar_t, kBlock, kChunks,
                                                  HasWeight, Aligned>,
                    grid, dim3(kBlock), stream, use_pdl, input, input_stride,
                    residual, residual_stride, weight, epsilon, hidden_size,
                    inv_hidden_size);
  };
  auto launch_stream = [&](auto block_tag) {
    constexpr int kBlock = decltype(block_tag)::value;
    launch_with_pdl(
        fused_add_rms_norm_stream_kernel<scalar_t, kBlock, HasWeight, Aligned>,
        grid, dim3(kBlock), stream, use_pdl, input, input_stride, residual,
        residual_stride, weight, epsilon, hidden_size, inv_hidden_size);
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

}  // namespace layernorm_fast
#endif  // !USE_ROCM

// TODO(woosuk): Further optimize this kernel.
template <typename scalar_t, int VEC_SIZE, int NUM_DIMS, bool HasWeight>
__global__ void rms_norm_kernel(
    scalar_t* __restrict__ out,           // [..., hidden_size]
    const scalar_t* __restrict__ input,   // [..., hidden_size]
    const int64_t input_stride_d2,        // input.stride(-2)
    const int64_t input_stride_d3,        // input.stride(-3)
    const int64_t input_stride_d4,        // input.stride(-4)
    const int64_t input_shape_d2,         // input.size(-2)
    const int64_t input_shape_d3,         // input.size(-3)
    const scalar_t* __restrict__ weight,  // [hidden_size] or
                                          // [num_groups, hidden_size];
                                          // null if !HasWeight
    const int64_t weight_stride,          // 0 or weight.stride(0)
    const float epsilon, const int num_tokens, const int hidden_size) {
  __shared__ float s_variance;
  float variance = 0.0f;
  const scalar_t* input_row;
  const scalar_t* weight_row;
  if constexpr (NUM_DIMS == 2) {
    // 2D for layernorm normal case [batch_size, hidden]
    input_row = input + blockIdx.x * input_stride_d2;
    weight_row = weight + blockIdx.x * weight_stride;
  } else if constexpr (NUM_DIMS == 3) {
    // 3D for q/k norm [batch_size, num_heads, head_size]
    int batch_idx = blockIdx.x / input_shape_d2;
    int head_idx = blockIdx.x % input_shape_d2;
    input_row =
        input + batch_idx * input_stride_d3 + head_idx * input_stride_d2;
    weight_row = weight + batch_idx * weight_stride;
  } else if constexpr (NUM_DIMS == 4) {
    // 4D for transformers model_impl qk norm [batch, seq, head, head_dim]
    int batch_idx = blockIdx.x / (input_shape_d3 * input_shape_d2);
    int remaining = blockIdx.x % (input_shape_d3 * input_shape_d2);
    int seq_idx = remaining / input_shape_d2;
    int head_idx = remaining % input_shape_d2;
    input_row = input + batch_idx * input_stride_d4 +
                seq_idx * input_stride_d3 + head_idx * input_stride_d2;
    weight_row = weight + batch_idx * weight_stride;
  }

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

  const int64_t token_idx = blockIdx.x;
  scalar_t* out_row = out + token_idx * hidden_size;
  auto* v_in = reinterpret_cast<const vec_n_t<scalar_t, VEC_SIZE>*>(input_row);
  auto* v_w = reinterpret_cast<const vec_n_t<scalar_t, VEC_SIZE>*>(weight_row);
  auto* v_out = reinterpret_cast<vec_n_t<scalar_t, VEC_SIZE>*>(out_row);
  for (int i = threadIdx.x; i < hidden_size / VEC_SIZE; i += blockDim.x) {
    vec_n_t<scalar_t, VEC_SIZE> dst;
    vec_n_t<scalar_t, VEC_SIZE> src1 = v_in[i];
    vec_n_t<scalar_t, VEC_SIZE> src2;
    if constexpr (HasWeight) {
      src2 = v_w[i];
    }
#pragma unroll
    for (int j = 0; j < VEC_SIZE; j++) {
      float x = static_cast<float>(src1.val[j]);
      if constexpr (HasWeight) {
        float w = static_cast<float>(src2.val[j]);
        dst.val[j] = static_cast<scalar_t>(x * s_variance * w);
      } else {
        dst.val[j] = static_cast<scalar_t>(x * s_variance);
      }
    }
    v_out[i] = dst;
  }
}

/* Function specialization in the case of FP16/BF16 tensors.
   Additional optimizations we can make in this case are
   packed and vectorized operations, which help with the
   memory latency bottleneck. */
template <typename scalar_t, int width, bool HasWeight>
__global__ std::enable_if_t<(width > 0) && _typeConvert<scalar_t>::exists>
fused_add_rms_norm_kernel(
    scalar_t* __restrict__ input,  // [..., hidden_size]
    const int64_t input_stride,
    scalar_t* __restrict__ residual,      // [..., hidden_size]
    const scalar_t* __restrict__ weight,  // [hidden_size], null if !HasWeight
    const float epsilon, const int num_tokens, const int hidden_size,
    const int64_t residual_stride) {
  // Sanity checks on our vector struct and type-punned pointer arithmetic
  static_assert(std::is_pod_v<_f16Vec<scalar_t, width>>);
  static_assert(sizeof(_f16Vec<scalar_t, width>) == sizeof(scalar_t) * width);

  const int vec_hidden_size = hidden_size / width;
  const int64_t vec_input_stride = input_stride / width;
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
    int64_t id = blockIdx.x * residual_stride / width + idx;
    int64_t strided_id = blockIdx.x * vec_input_stride + idx;
    _f16Vec<scalar_t, width> temp = input_v[strided_id];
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

  for (int idx = threadIdx.x; idx < vec_hidden_size; idx += blockDim.x) {
    int64_t id = blockIdx.x * residual_stride / width + idx;
    int64_t strided_id = blockIdx.x * vec_input_stride + idx;
    _f16Vec<scalar_t, width> res = residual_v[id];
    _f16Vec<scalar_t, width> out;
    using Converter = _typeConvert<scalar_t>;
    if constexpr (HasWeight) {
      _f16Vec<scalar_t, width> w = weight_v[idx];
#pragma unroll
      for (int j = 0; j < width; ++j) {
        float x = Converter::convert(res.data[j]);
        float wf = Converter::convert(w.data[j]);
        out.data[j] = Converter::convert(x * s_variance * wf);
      }
    } else {
#pragma unroll
      for (int j = 0; j < width; ++j) {
        float x = Converter::convert(res.data[j]);
        out.data[j] = Converter::convert(x * s_variance);
      }
    }
    input_v[strided_id] = out;
  }
}

/* Generic fused_add_rms_norm_kernel
   The width field is not used here but necessary for other specializations.
 */
template <typename scalar_t, int width, bool HasWeight>
__global__ std::enable_if_t<(width == 0) || !_typeConvert<scalar_t>::exists>
fused_add_rms_norm_kernel(
    scalar_t* __restrict__ input,  // [..., hidden_size]
    const int64_t input_stride,
    scalar_t* __restrict__ residual,      // [..., hidden_size]
    const scalar_t* __restrict__ weight,  // [hidden_size], null if !HasWeight
    const float epsilon, const int num_tokens, const int hidden_size,
    const int64_t residual_stride) {
  __shared__ float s_variance;
  float variance = 0.0f;

  for (int idx = threadIdx.x; idx < hidden_size; idx += blockDim.x) {
    scalar_t z = input[blockIdx.x * input_stride + idx];
    z += residual[blockIdx.x * residual_stride + idx];
    float x = (float)z;
    variance += x * x;
    residual[blockIdx.x * residual_stride + idx] = z;
  }

  using BlockReduce = cub::BlockReduce<float, 1024>;
  __shared__ typename BlockReduce::TempStorage reduceStore;
  variance = BlockReduce(reduceStore).Reduce(variance, CubAddOp{}, blockDim.x);

  if (threadIdx.x == 0) {
    s_variance = rsqrtf(variance / hidden_size + epsilon);
  }
  __syncthreads();

  for (int idx = threadIdx.x; idx < hidden_size; idx += blockDim.x) {
    float x = (float)residual[blockIdx.x * residual_stride + idx];
    if constexpr (HasWeight) {
      float w = (float)weight[idx];
      input[blockIdx.x * input_stride + idx] = (scalar_t)(x * s_variance * w);
    } else {
      input[blockIdx.x * input_stride + idx] = (scalar_t)(x * s_variance);
    }
  }
}

}  // namespace vllm

void rms_norm(torch::stable::Tensor& out,    // [..., hidden_size]
              torch::stable::Tensor& input,  // [..., hidden_size]
              std::optional<torch::stable::Tensor> weight, double epsilon) {
  STD_TORCH_CHECK(out.is_contiguous());
  if (input.stride(-1) != 1) {
    input = torch::stable::contiguous(input);
  }
  STD_TORCH_CHECK(input.stride(-1) == 1);
  int64_t weight_stride = 0;
  if (weight.has_value()) {
    STD_TORCH_CHECK(weight->is_contiguous());
    if (weight->dim() == 1) {
      STD_TORCH_CHECK(weight->size(0) == input.size(-1));
    } else if (weight->dim() == 2) {
      STD_TORCH_CHECK(weight->size(0) == input.size(0));
      STD_TORCH_CHECK(weight->size(-1) == input.size(-1));
      weight_stride = weight->stride(0);
    } else {
      STD_TORCH_CHECK(false, "rms_norm weight must be 1D or 2D");
    }
  }

  int hidden_size = input.size(-1);
  if (hidden_size == 0 || input.numel() == 0) {
    return;
  }

  int64_t num_tokens_i64 = input.numel() / hidden_size;
  int num_tokens = static_cast<int>(num_tokens_i64);
  int num_dims = input.dim();
  int64_t input_stride_d2 = input.stride(-2);
  int64_t input_stride_d3 = (num_dims >= 3) ? input.stride(-3) : 0;
  int64_t input_stride_d4 = (num_dims >= 4) ? input.stride(-4) : 0;
  int64_t input_shape_d2 = (num_dims >= 3) ? input.size(-2) : 0;
  int64_t input_shape_d3 = (num_dims >= 4) ? input.size(-3) : 0;

  // For large num_tokens, use smaller blocks to increase SM concurrency.
  const bool batch_invariant_launch = vllm::vllm_is_batch_invariant();
  const int device_idx = input.get_device_index();
  const torch::stable::accelerator::DeviceGuard device_guard(device_idx);
  const cudaStream_t stream = get_current_cuda_stream();
  const bool has_weight = weight.has_value();

#ifndef USE_ROCM
  const auto stype = input.scalar_type();
  const bool is_16bit = (stype == torch::headeronly::ScalarType::BFloat16 ||
                         stype == torch::headeronly::ScalarType::Half);
  const bool shape_fits_fast =
      is_16bit && (num_dims >= 2 && num_dims <= 4) && (hidden_size > 0) &&
      (hidden_size % vllm::layernorm_fast::kVec == 0) &&
      (num_tokens_i64 > 0) &&
      (num_tokens_i64 <= static_cast<int64_t>(UINT32_MAX)) &&
      (num_dims < 3 ||
       (input_shape_d2 > 0 && input_shape_d2 <= (int64_t{1} << 30))) &&
      (num_dims < 4 ||
       (input_shape_d3 > 0 && input_shape_d3 <= (int64_t{1} << 30)));
  if (shape_fits_fast) {
    auto out_ptr_u = reinterpret_cast<std::uintptr_t>(out.data_ptr());
    auto inp_ptr_u = reinterpret_cast<std::uintptr_t>(input.data_ptr());
    auto wt_ptr_u = has_weight
                        ? reinterpret_cast<std::uintptr_t>(weight->data_ptr())
                        : std::uintptr_t{0};
    bool strides_aligned =
        (input_stride_d2 % vllm::layernorm_fast::kVec == 0) &&
        (num_dims < 3 || input_stride_d3 % vllm::layernorm_fast::kVec == 0) &&
        (num_dims < 4 || input_stride_d4 % vllm::layernorm_fast::kVec == 0) &&
        (weight_stride % vllm::layernorm_fast::kVec == 0);
    bool all_16b_aligned = (out_ptr_u % 16 == 0) && (inp_ptr_u % 16 == 0) &&
                           (!has_weight || wt_ptr_u % 16 == 0) &&
                           strides_aligned;
    vllm::layernorm_fast::RowAddrParams addr{};
    addr.input_stride_d2 = input_stride_d2;
    addr.input_stride_d3 = input_stride_d3;
    addr.input_stride_d4 = input_stride_d4;
    addr.weight_stride = has_weight ? weight_stride : 0;
    bool is_3d_linear = (num_dims == 3) &&
                        (input_stride_d3 == input_shape_d2 * input_stride_d2);
    bool is_4d_linear =
        (num_dims == 4) &&
        (input_stride_d3 == input_shape_d2 * input_stride_d2) &&
        (input_stride_d4 == input_shape_d3 * input_stride_d3);
    if (num_dims == 2 ||
        ((is_3d_linear || is_4d_linear) && addr.weight_stride == 0)) {
      addr.addr_mode = 0;
    } else if (num_dims == 3) {
      addr.addr_mode = 1;
      addr.d2_divmod = vllm::layernorm_fast::FastDivmodU32::make(
          static_cast<uint32_t>(input_shape_d2));
    } else {
      addr.addr_mode = 2;
      addr.d2_divmod = vllm::layernorm_fast::FastDivmodU32::make(
          static_cast<uint32_t>(input_shape_d2));
      addr.d3_divmod = vllm::layernorm_fast::FastDivmodU32::make(
          static_cast<uint32_t>(input_shape_d3));
    }
    const bool use_pdl = vllm::layernorm_fast::device_supports_pdl(device_idx);
    const float eps_f = static_cast<float>(epsilon);
    const uint32_t n_tok = static_cast<uint32_t>(num_tokens_i64);
    auto launch_typed = [&](auto scalar_tag) {
      using scalar_t = decltype(scalar_tag);
      scalar_t* out_p = out.mutable_data_ptr<scalar_t>();
      scalar_t const* inp_p = input.const_data_ptr<scalar_t>();
      scalar_t const* wt_p =
          has_weight ? weight->const_data_ptr<scalar_t>() : nullptr;
      if (all_16b_aligned) {
        if (has_weight) {
          vllm::layernorm_fast::dispatch_rms_norm_fast_16bit<scalar_t, true,
                                                             true>(
              out_p, inp_p, wt_p, addr, eps_f, n_tok, hidden_size,
              batch_invariant_launch, stream, use_pdl);
        } else {
          vllm::layernorm_fast::dispatch_rms_norm_fast_16bit<scalar_t, false,
                                                             true>(
              out_p, inp_p, wt_p, addr, eps_f, n_tok, hidden_size,
              batch_invariant_launch, stream, use_pdl);
        }
      } else {
        if (has_weight) {
          vllm::layernorm_fast::dispatch_rms_norm_fast_16bit<scalar_t, true,
                                                             false>(
              out_p, inp_p, wt_p, addr, eps_f, n_tok, hidden_size,
              batch_invariant_launch, stream, use_pdl);
        } else {
          vllm::layernorm_fast::dispatch_rms_norm_fast_16bit<scalar_t, false,
                                                             false>(
              out_p, inp_p, wt_p, addr, eps_f, n_tok, hidden_size,
              batch_invariant_launch, stream, use_pdl);
        }
      }
    };
    if (stype == torch::headeronly::ScalarType::BFloat16) {
      launch_typed(torch::headeronly::BFloat16{});
    } else {
      launch_typed(torch::headeronly::Half{});
    }
    return;
  }
#endif

  const int max_block_size =
      batch_invariant_launch ? 1024 : ((num_tokens < 256) ? 1024 : 256);
  dim3 grid(num_tokens);
  VLLM_STABLE_DISPATCH_RANK234(num_dims, [&] {
    VLLM_STABLE_DISPATCH_FLOATING_TYPES(
        input.scalar_type(), "rms_norm_kernel", [&] {
          const scalar_t* weight_ptr =
              has_weight ? weight->const_data_ptr<scalar_t>() : nullptr;
          const int calculated_vec_size =
              std::gcd(16 / sizeof(scalar_t), hidden_size);
          const int block_size =
              std::min(hidden_size / calculated_vec_size, max_block_size);
          dim3 block(block_size);
          VLLM_STABLE_DISPATCH_VEC_SIZE(calculated_vec_size, [&] {
            if (has_weight) {
              vllm::rms_norm_kernel<scalar_t, vec_size, tensor_rank, true>
                  <<<grid, block, 0, stream>>>(
                      out.mutable_data_ptr<scalar_t>(),
                      input.const_data_ptr<scalar_t>(), input_stride_d2,
                      input_stride_d3, input_stride_d4, input_shape_d2,
                      input_shape_d3, weight_ptr, weight_stride, epsilon,
                      num_tokens, hidden_size);
            } else {
              vllm::rms_norm_kernel<scalar_t, vec_size, tensor_rank, false>
                  <<<grid, block, 0, stream>>>(
                      out.mutable_data_ptr<scalar_t>(),
                      input.const_data_ptr<scalar_t>(), input_stride_d2,
                      input_stride_d3, input_stride_d4, input_shape_d2,
                      input_shape_d3, weight_ptr, /*weight_stride=*/0, epsilon,
                      num_tokens, hidden_size);
            }
          });
        });
  });
}

#define LAUNCH_FUSED_ADD_RMS_NORM(width, has_weight)                       \
  VLLM_STABLE_DISPATCH_FLOATING_TYPES(                                     \
      input.scalar_type(), "fused_add_rms_norm_kernel", [&] {              \
        if (has_weight) {                                                  \
          vllm::fused_add_rms_norm_kernel<scalar_t, width, true>           \
              <<<grid, block, 0, stream>>>(                                \
                  input.mutable_data_ptr<scalar_t>(), input_stride,        \
                  residual.mutable_data_ptr<scalar_t>(),                   \
                  weight->const_data_ptr<scalar_t>(), epsilon, num_tokens, \
                  hidden_size, residual_stride);                           \
        } else {                                                           \
          vllm::fused_add_rms_norm_kernel<scalar_t, width, false>          \
              <<<grid, block, 0, stream>>>(                                \
                  input.mutable_data_ptr<scalar_t>(), input_stride,        \
                  residual.mutable_data_ptr<scalar_t>(), nullptr, epsilon, \
                  num_tokens, hidden_size, residual_stride);               \
        }                                                                  \
      });

void fused_add_rms_norm(torch::stable::Tensor& input,     // [..., hidden_size]
                        torch::stable::Tensor& residual,  // [..., hidden_size]
                        std::optional<torch::stable::Tensor> weight,
                        double epsilon) {
  STD_TORCH_CHECK(input.scalar_type() == residual.scalar_type());
  STD_TORCH_CHECK(residual.stride(-1) == 1);
  if (weight.has_value()) {
    STD_TORCH_CHECK(weight->scalar_type() == input.scalar_type());
    STD_TORCH_CHECK(weight->is_contiguous());
  }
  int hidden_size = input.size(-1);
  if (hidden_size == 0 || input.numel() == 0) {
    return;
  }
  int64_t input_stride = input.stride(-2);
  int64_t residual_stride = residual.stride(-2);
  int64_t num_tokens_i64 = input.numel() / hidden_size;
  int num_tokens = static_cast<int>(num_tokens_i64);

  dim3 grid(num_tokens);
  /* This kernel is memory-latency bound in many scenarios.
     When num_tokens is large, a smaller block size allows
     for increased block occupancy on CUs and better latency
     hiding on global mem ops. In batch-invariant mode the block size must
     not depend on num_tokens, otherwise the same token would use a different
     reduction width (and thus a different floating-point summation order)
     across batches; lock it to a fixed schedule to keep results bit-exact. */
  const bool batch_invariant_launch = vllm::vllm_is_batch_invariant();
  const int max_block_size =
      batch_invariant_launch ? 1024 : ((num_tokens < 256) ? 1024 : 256);
  dim3 block(std::min(hidden_size, max_block_size));
  const int device_idx = input.get_device_index();
  const torch::stable::accelerator::DeviceGuard device_guard(device_idx);
  const cudaStream_t stream = get_current_cuda_stream();
  constexpr int vector_width = 8;
  constexpr int req_alignment_bytes = vector_width * 2;
  auto inp_ptr = reinterpret_cast<std::uintptr_t>(input.data_ptr());
  auto res_ptr = reinterpret_cast<std::uintptr_t>(residual.data_ptr());
  bool offsets_are_multiple_of_vector_width =
      hidden_size % vector_width == 0 && input_stride % vector_width == 0 &&
      residual_stride % vector_width == 0;
  const bool has_weight = weight.has_value();
  auto wt_ptr = has_weight
                    ? reinterpret_cast<std::uintptr_t>(weight->data_ptr())
                    : std::uintptr_t{0};
  bool ptrs_are_aligned = inp_ptr % req_alignment_bytes == 0 &&
                          res_ptr % req_alignment_bytes == 0 &&
                          (!has_weight || wt_ptr % req_alignment_bytes == 0);

#ifndef USE_ROCM
  const auto stype = input.scalar_type();
  const bool is_16bit = (stype == torch::headeronly::ScalarType::BFloat16 ||
                         stype == torch::headeronly::ScalarType::Half);
  const bool all_16b_aligned =
      ptrs_are_aligned && offsets_are_multiple_of_vector_width;
  const bool can_use_fast_fused =
      is_16bit && (input.stride(-1) == 1) && (hidden_size > 0) &&
      (hidden_size % vector_width == 0) && (num_tokens_i64 > 0) &&
      (num_tokens_i64 <= static_cast<int64_t>(UINT32_MAX)) &&
      (all_16b_aligned || batch_invariant_launch);
  if (can_use_fast_fused) {
    const bool use_pdl = vllm::layernorm_fast::device_supports_pdl(device_idx);
    const float eps_f = static_cast<float>(epsilon);
    const uint32_t n_tok = static_cast<uint32_t>(num_tokens_i64);
    auto launch_typed = [&](auto scalar_tag) {
      using scalar_t = decltype(scalar_tag);
      scalar_t* inp_p = input.mutable_data_ptr<scalar_t>();
      scalar_t* res_p = residual.mutable_data_ptr<scalar_t>();
      scalar_t const* wt_p =
          has_weight ? weight->const_data_ptr<scalar_t>() : nullptr;
      if (all_16b_aligned) {
        if (has_weight) {
          vllm::layernorm_fast::dispatch_fused_add_rms_norm_fast_16bit<
              scalar_t, true, true>(inp_p, input_stride, res_p, residual_stride,
                                    wt_p, eps_f, n_tok, hidden_size,
                                    batch_invariant_launch, stream, use_pdl);
        } else {
          vllm::layernorm_fast::dispatch_fused_add_rms_norm_fast_16bit<
              scalar_t, false, true>(inp_p, input_stride, res_p,
                                     residual_stride, wt_p, eps_f, n_tok,
                                     hidden_size, batch_invariant_launch,
                                     stream, use_pdl);
        }
      } else {
        if (has_weight) {
          vllm::layernorm_fast::dispatch_fused_add_rms_norm_fast_16bit<
              scalar_t, true, false>(inp_p, input_stride, res_p,
                                     residual_stride, wt_p, eps_f, n_tok,
                                     hidden_size, batch_invariant_launch,
                                     stream, use_pdl);
        } else {
          vllm::layernorm_fast::dispatch_fused_add_rms_norm_fast_16bit<
              scalar_t, false, false>(inp_p, input_stride, res_p,
                                      residual_stride, wt_p, eps_f, n_tok,
                                      hidden_size, batch_invariant_launch,
                                      stream, use_pdl);
        }
      }
    };
    if (stype == torch::headeronly::ScalarType::BFloat16) {
      launch_typed(torch::headeronly::BFloat16{});
    } else {
      launch_typed(torch::headeronly::Half{});
    }
    return;
  }
#endif

  if (has_weight) {
    if (ptrs_are_aligned && offsets_are_multiple_of_vector_width &&
        !batch_invariant_launch) {
      LAUNCH_FUSED_ADD_RMS_NORM(8, true);
    } else {
      LAUNCH_FUSED_ADD_RMS_NORM(0, true);
    }
  } else {
    if (ptrs_are_aligned && offsets_are_multiple_of_vector_width &&
        !batch_invariant_launch) {
      LAUNCH_FUSED_ADD_RMS_NORM(8, false);
    } else {
      LAUNCH_FUSED_ADD_RMS_NORM(0, false);
    }
  }
}
