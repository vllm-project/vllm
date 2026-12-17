// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>

#include "core/cuda_compat.h"
#include "quantization/w8a8/fp8/amd/quant_utils.cuh"
#include "torch_utils.h"

namespace {

using torch::headeronly::ScalarType;

constexpr int kWaveSize = 32;
[[maybe_unused]] constexpr int kAChunk = 16;
constexpr int kGroupK = 128;
constexpr int kMaxTokens = 8;
constexpr std::uintptr_t kVecLoadBytes = 16;

enum class ActivationStaging {
  Direct,
  PackedFP8,
  PreconvertedBF16,
};

struct SkinnyLaunchConfig {
  int waves;
  int y_tile;
  int k_waves;
  int grid_size;
  ActivationStaging staging;
  bool pipeline;
};

using __nv_bfloat162 = __hip_bfloat162;
typedef short __attribute__((ext_vector_type(2))) bf16x2_t;
typedef float __attribute__((ext_vector_type(16))) f32x16_t;

struct bf16_16_t {
  __nv_bfloat162 p0;
  __nv_bfloat162 p1;
  __nv_bfloat162 p2;
  __nv_bfloat162 p3;
  __nv_bfloat162 p4;
  __nv_bfloat162 p5;
  __nv_bfloat162 p6;
  __nv_bfloat162 p7;
};

bool on_gfx1151() {
  const auto* props = get_device_prop();
  return std::string(props->gcnArchName).find("gfx1151") == 0;
}

__host__ __device__ constexpr size_t align_up_bytes(size_t value,
                                                    size_t alignment) {
  return ((value + alignment - 1) / alignment) * alignment;
}

size_t activation_lds_bytes(ActivationStaging storage, int m, int k) {
  const size_t elements = static_cast<size_t>(m) * static_cast<size_t>(k);
  switch (storage) {
    case ActivationStaging::Direct:
      return 0;
    case ActivationStaging::PackedFP8:
      return elements;
    case ActivationStaging::PreconvertedBF16:
      return elements * sizeof(uint16_t);
  }
  return 0;
}

size_t partial_lds_bytes(int waves, int k_waves, int m, int y_tile) {
  if (k_waves <= 1) {
    return 0;
  }
  return static_cast<size_t>(waves) * static_cast<size_t>(m) *
         static_cast<size_t>(y_tile) * sizeof(float);
}

size_t total_lds_bytes(ActivationStaging storage, int waves, int k_waves, int m,
                       int k, int y_tile) {
  return align_up_bytes(activation_lds_bytes(storage, m, k), alignof(float)) +
         partial_lds_bytes(waves, k_waves, m, y_tile);
}

ActivationStaging staging_from_code(int staging_code) {
  switch (staging_code) {
    case 0:
      return ActivationStaging::Direct;
    case 1:
      return ActivationStaging::PackedFP8;
    case 2:
      return ActivationStaging::PreconvertedBF16;
    default:
      STD_TORCH_CHECK(false,
                      "invalid skinny launch staging code=", staging_code);
  }
}

void validate_launch_config(const SkinnyLaunchConfig& config, int m, int n,
                            int k, int launch_budget, size_t lds_capacity) {
  STD_TORCH_CHECK(config.waves == 4 || config.waves == 8 || config.waves == 16,
                  "waves must be 4, 8 or 16, got ", config.waves);
  STD_TORCH_CHECK(
      config.y_tile == 2 || config.y_tile == 4 || config.y_tile == 8,
      "y_tile must be 2, 4 or 8, got ", config.y_tile);
  STD_TORCH_CHECK(
      config.k_waves == 1 || config.k_waves == 2 || config.k_waves == 4,
      "k_waves must be 1, 2 or 4, got ", config.k_waves);
  STD_TORCH_CHECK(config.grid_size > 0 && config.grid_size <= launch_budget,
                  "grid_size must be in [1, launch_budget], got grid_size=",
                  config.grid_size, " launch_budget=", launch_budget);
  STD_TORCH_CHECK(config.waves % config.k_waves == 0,
                  "k_waves must divide waves; got waves=", config.waves,
                  " k_waves=", config.k_waves);
  STD_TORCH_CHECK(
      n % config.y_tile == 0,
      "N must be divisible by y_tile for the uniform persistent tile loop; "
      "got N=",
      n, " y_tile=", config.y_tile);
  STD_TORCH_CHECK(k / kGroupK >= config.k_waves,
                  "k_waves exceeds available 128-wide K groups; got k=", k,
                  " k_waves=", config.k_waves);
  STD_TORCH_CHECK(total_lds_bytes(config.staging, config.waves, config.k_waves,
                                  m, k, config.y_tile) <= lds_capacity,
                  "requested skinny launch staging exceeds LDS capacity: m=", m,
                  " k=", k, " waves=", config.waves, " y_tile=", config.y_tile,
                  " k_waves=", config.k_waves, " requested_bytes=",
                  total_lds_bytes(config.staging, config.waves, config.k_waves,
                                  m, k, config.y_tile),
                  " lds_capacity=", lds_capacity);
}

SkinnyLaunchConfig select_launch_config(int m, int n, int k, int launch_budget,
                                        size_t lds_capacity) {
  SkinnyLaunchConfig config{
      16, 2, 1, launch_budget, ActivationStaging::Direct, false};
  const int groups = k / kGroupK;
  if (activation_lds_bytes(ActivationStaging::PreconvertedBF16, m, k) <=
      lds_capacity) {
    // Conversion is already shared. Keep a small output tile and preserve
    // BF16 staging when split-K partials would otherwise displace it.
    if (groups >= 32 &&
        n >= 2LL * launch_budget * config.waves * config.y_tile &&
        total_lds_bytes(ActivationStaging::PreconvertedBF16, config.waves, 2, m,
                        k, config.y_tile) <= lds_capacity) {
      config.k_waves = 2;
    }
    config.staging = ActivationStaging::PreconvertedBF16;
  } else {
    constexpr int kTargetGroupsPerWave = 16;
    while (config.k_waves < 4 && config.k_waves * 2 <= groups &&
           groups > kTargetGroupsPerWave * config.k_waves) {
      config.k_waves *= 2;
    }
    // Amortize FP8 conversion across output rows without starving the CUs.
    for (const int y_tile : {8, 4, 2}) {
      const int rows_per_group = (config.waves / config.k_waves) * y_tile;
      if (y_tile <= 2 * config.k_waves &&
          n >= static_cast<int64_t>(launch_budget) * rows_per_group) {
        config.y_tile = y_tile;
        break;
      }
    }
    if (total_lds_bytes(ActivationStaging::PackedFP8, config.waves,
                        config.k_waves, m, k, config.y_tile) <= lds_capacity) {
      config.staging = ActivationStaging::PackedFP8;
    }
  }

  validate_launch_config(config, m, n, k, launch_budget, lds_capacity);
  return config;
}

SkinnyLaunchConfig configured_launch_config(
    int m, int n, int k, int launch_budget, size_t lds_capacity, int waves,
    int y_tile, int k_waves, int grid_size, int staging_code, bool pipeline) {
  SkinnyLaunchConfig config{
      waves,   y_tile, k_waves, grid_size, staging_from_code(staging_code),
      pipeline};
  validate_launch_config(config, m, n, k, launch_budget, lds_capacity);
  return config;
}

#if defined(__GFX11__) || defined(__GFX12__)
__device__ __forceinline__ float dot2_bf16(__nv_bfloat162 lhs,
                                           __nv_bfloat162 rhs, float acc) {
  return __builtin_amdgcn_fdot2_f32_bf16(
      *reinterpret_cast<const bf16x2_t*>(&lhs),
      *reinterpret_cast<const bf16x2_t*>(&rhs), acc, false);
}

__device__ __forceinline__ float dot16_bf16(const bf16_16_t& lhs,
                                            const bf16_16_t& rhs) {
  float acc = 0.0f;
  acc = dot2_bf16(lhs.p0, rhs.p0, acc);
  acc = dot2_bf16(lhs.p1, rhs.p1, acc);
  acc = dot2_bf16(lhs.p2, rhs.p2, acc);
  acc = dot2_bf16(lhs.p3, rhs.p3, acc);
  acc = dot2_bf16(lhs.p4, rhs.p4, acc);
  acc = dot2_bf16(lhs.p5, rhs.p5, acc);
  acc = dot2_bf16(lhs.p6, rhs.p6, acc);
  acc = dot2_bf16(lhs.p7, rhs.p7, acc);
  return acc;
}

__device__ __forceinline__ float dot16_f32(f32x16_t lhs, f32x16_t rhs) {
  float acc = 0.0f;
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    acc += lhs[i] * rhs[i];
  }
  return acc;
}

__device__ __forceinline__ float wave32_reduce_sum(float x) {
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    x += __shfl_xor(x, offset, kWaveSize);
  }
  return x;
}

__device__ __forceinline__ float subgroup8_reduce_sum(float x) {
  #pragma unroll
  for (int offset = 4; offset > 0; offset >>= 1) {
    x += __shfl_xor(x, offset, kWaveSize);
  }
  return x;
}

__device__ __forceinline__ bf16_16_t fp8x16_to_bf16(uint4 packed) {
  union packed16_t {
    uint4 u4;
    uint16_t u16[8];
  } tmp;
  tmp.u4 = packed;

  bf16_16_t out;
  out.p0 = vllm::fp8::scaled_vec_conversion<__nv_bfloat162, uint16_t>(
      tmp.u16[0], 1.0f);
  out.p1 = vllm::fp8::scaled_vec_conversion<__nv_bfloat162, uint16_t>(
      tmp.u16[1], 1.0f);
  out.p2 = vllm::fp8::scaled_vec_conversion<__nv_bfloat162, uint16_t>(
      tmp.u16[2], 1.0f);
  out.p3 = vllm::fp8::scaled_vec_conversion<__nv_bfloat162, uint16_t>(
      tmp.u16[3], 1.0f);
  out.p4 = vllm::fp8::scaled_vec_conversion<__nv_bfloat162, uint16_t>(
      tmp.u16[4], 1.0f);
  out.p5 = vllm::fp8::scaled_vec_conversion<__nv_bfloat162, uint16_t>(
      tmp.u16[5], 1.0f);
  out.p6 = vllm::fp8::scaled_vec_conversion<__nv_bfloat162, uint16_t>(
      tmp.u16[6], 1.0f);
  out.p7 = vllm::fp8::scaled_vec_conversion<__nv_bfloat162, uint16_t>(
      tmp.u16[7], 1.0f);
  return out;
}

__device__ __forceinline__ f32x16_t fp8x16_to_f32(uint4 packed) {
  union packed16_t {
    uint4 u4;
    uint8_t u8[16];
  } tmp;
  tmp.u4 = packed;

  f32x16_t out = {};
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    out[i] = vllm::fp8::scaled_vec_conversion<float, uint8_t>(tmp.u8[i], 1.0f);
  }
  return out;
}

template <int TOKENS, int Y_TILE>
struct PipelineIterationState {
  bool active_k;
  bf16_16_t act_frag[TOKENS];
  float as[TOKENS];
  bf16_16_t weight_frag[Y_TILE];
  float ws[Y_TILE];
};

template <int TOKENS, int Y_TILE, ActivationStaging STORAGE>
__device__ __forceinline__ void load_iteration_state(
    PipelineIterationState<TOKENS, Y_TILE>& state, int lane, int logical_k,
    int k_end, int K, int out_n, int k_groups, int64_t weight_stride_n,
    const bool (&active_y)[Y_TILE], const uint8_t* __restrict__ weight,
    const uint8_t* __restrict__ activation,
    const float* __restrict__ activation_scale,
    const float* __restrict__ weight_scale, const uint4* sA_packed,
    const bf16_16_t* sA_bf16) {
  state.active_k = logical_k < k_end;
  const int k_group = state.active_k ? (logical_k / kGroupK) : 0;

  #pragma unroll
  for (int y = 0; y < Y_TILE; ++y) {
    if (active_y[y] && state.active_k) {
      const uint8_t* w = weight +
                         static_cast<int64_t>(out_n + y) * weight_stride_n +
                         logical_k;
      state.weight_frag[y] = fp8x16_to_bf16(*reinterpret_cast<const uint4*>(w));
    } else {
      state.weight_frag[y] = {};
    }
    state.ws[y] = 0.0f;
    if ((lane & 7) == 0 && active_y[y] && state.active_k) {
      const int n_group = (out_n + y) / kGroupK;
      state.ws[y] = weight_scale[n_group * k_groups + k_group];
    }
  }

  #pragma unroll
  for (int token = 0; token < TOKENS; ++token) {
    if (state.active_k) {
      const int act_idx = (token * K + logical_k) / kAChunk;
      if constexpr (STORAGE == ActivationStaging::PackedFP8) {
        state.act_frag[token] = fp8x16_to_bf16(sA_packed[act_idx]);
      } else if constexpr (STORAGE == ActivationStaging::PreconvertedBF16) {
        state.act_frag[token] = sA_bf16[act_idx];
      } else {
        const uint8_t* a =
            activation + static_cast<int64_t>(token) * K + logical_k;
        state.act_frag[token] =
            fp8x16_to_bf16(*reinterpret_cast<const uint4*>(a));
      }
    } else {
      state.act_frag[token] = {};
    }
    state.as[token] = 0.0f;
    if ((lane & 7) == 0 && state.active_k) {
      state.as[token] = activation_scale[token * k_groups + k_group];
    }
  }
}

template <int TOKENS, int Y_TILE>
__device__ __forceinline__ void accumulate_iteration_state(
    const PipelineIterationState<TOKENS, Y_TILE>& state, int lane,
    const bool (&active_y)[Y_TILE], float (&sum)[TOKENS][Y_TILE]) {
  #pragma unroll
  for (int token = 0; token < TOKENS; ++token) {
  #pragma unroll
    for (int y = 0; y < Y_TILE; ++y) {
      float partial =
          (active_y[y] && state.active_k)
              ? dot16_bf16(state.act_frag[token], state.weight_frag[y])
              : 0.0f;
      partial = subgroup8_reduce_sum(partial);
      if (active_y[y] && state.active_k && (lane & 7) == 0) {
        sum[token][y] += (partial * state.as[token]) * state.ws[y];
      }
    }
  }
}

template <int TOKENS, int WAVES, int Y_TILE, int K_WAVES,
          ActivationStaging STORAGE, bool PIPELINED>
__global__
__launch_bounds__(kWaveSize* WAVES) void wvSplitKQBlockScaleGfx1151Kernel(
    const uint8_t* __restrict__ weight, const uint8_t* __restrict__ activation,
    const float* __restrict__ activation_scale,
    const float* __restrict__ weight_scale, __hip_bfloat16* __restrict__ out,
    int N, int K, int64_t weight_stride_n) {
  static_assert(TOKENS >= 1 && TOKENS <= kMaxTokens);
  static_assert(WAVES == 4 || WAVES == 8 || WAVES == 16);
  static_assert(Y_TILE == 2 || Y_TILE == 4 || Y_TILE == 8);
  static_assert(K_WAVES == 1 || K_WAVES == 2 || K_WAVES == 4);
  static_assert(WAVES % K_WAVES == 0);
  constexpr int kThreadsPerWG = kWaveSize * WAVES;
  constexpr int kNWaves = WAVES / K_WAVES;
  const int k_groups = K / kGroupK;
  const int k_activation_fragments = (TOKENS * K) / kAChunk;

  extern __shared__ __align__(16) unsigned char shared_storage[];
  uint4* sA_packed = nullptr;
  bf16_16_t* sA_bf16 = nullptr;
  float* partials = nullptr;
  size_t shared_offset = 0;
  if constexpr (STORAGE == ActivationStaging::PackedFP8) {
    sA_packed = reinterpret_cast<uint4*>(shared_storage);
    shared_offset =
        align_up_bytes(sizeof(uint4) * k_activation_fragments, alignof(float));
  } else if constexpr (STORAGE == ActivationStaging::PreconvertedBF16) {
    sA_bf16 = reinterpret_cast<bf16_16_t*>(shared_storage);
    shared_offset = align_up_bytes(sizeof(bf16_16_t) * k_activation_fragments,
                                   alignof(float));
  }
  if constexpr (K_WAVES > 1) {
    partials = reinterpret_cast<float*>(shared_storage + shared_offset);
  }

  const int lane = threadIdx.x;
  const int wave = threadIdx.y;
  const int n_wave = wave / K_WAVES;
  const int k_wave = wave % K_WAVES;
  const int linear_tid = wave * kWaveSize + lane;
  const int group_begin = (k_groups * k_wave) / K_WAVES;
  const int group_end = (k_groups * (k_wave + 1)) / K_WAVES;
  const int k_begin = group_begin * kGroupK;
  const int k_end = group_end * kGroupK;

  if constexpr (STORAGE == ActivationStaging::PackedFP8) {
    for (int idx = linear_tid; idx < k_activation_fragments;
         idx += kThreadsPerWG) {
      sA_packed[idx] =
          *reinterpret_cast<const uint4*>(activation + idx * kAChunk);
    }
  } else if constexpr (STORAGE == ActivationStaging::PreconvertedBF16) {
    for (int idx = linear_tid; idx < k_activation_fragments;
         idx += kThreadsPerWG) {
      const uint8_t* a = activation + idx * kAChunk;
      sA_bf16[idx] = fp8x16_to_bf16(*reinterpret_cast<const uint4*>(a));
    }
  }
  if constexpr (STORAGE != ActivationStaging::Direct) {
    __syncthreads();
  }

  // Supported N shapes are multiples of 128 and validated y_tile choices are
  // 2 or 4, so every workgroup follows the same persistent tile schedule even
  // though the final store still keeps an in-bounds guard.
  int out_n = (blockIdx.x * kNWaves + n_wave) * Y_TILE;
  while (out_n < N) {
    float sum[TOKENS][Y_TILE] = {};
    bool active_y[Y_TILE];
  #pragma unroll
    for (int y = 0; y < Y_TILE; ++y) {
      active_y[y] = (out_n + y) < N;
    }

    if constexpr (!PIPELINED) {
      for (int k_base = k_begin; k_base < k_end;
           k_base += kWaveSize * kAChunk) {
        const int logical_k = k_base + lane * kAChunk;
        const bool active_k = logical_k < k_end;
        const int k_group = logical_k / kGroupK;

        bf16_16_t weight_frag[Y_TILE];
  #pragma unroll
        for (int y = 0; y < Y_TILE; ++y) {
          if (active_y[y] && active_k) {
            const uint8_t* w =
                weight + static_cast<int64_t>(out_n + y) * weight_stride_n +
                logical_k;
            weight_frag[y] = fp8x16_to_bf16(*reinterpret_cast<const uint4*>(w));
          } else {
            weight_frag[y] = {};
          }
        }

        float ws[Y_TILE] = {};
        if ((lane & 7) == 0 && active_k) {
  #pragma unroll
          for (int y = 0; y < Y_TILE; ++y) {
            if (active_y[y]) {
              const int n_group = (out_n + y) / kGroupK;
              ws[y] = weight_scale[n_group * k_groups + k_group];
            }
          }
        }

  #pragma unroll
        for (int token = 0; token < TOKENS; ++token) {
          bf16_16_t act_frag = {};
          if (active_k) {
            const int act_idx = (token * K + logical_k) / kAChunk;
            if constexpr (STORAGE == ActivationStaging::PackedFP8) {
              act_frag = fp8x16_to_bf16(sA_packed[act_idx]);
            } else if constexpr (STORAGE ==
                                 ActivationStaging::PreconvertedBF16) {
              act_frag = sA_bf16[act_idx];
            } else {
              const uint8_t* a =
                  activation + static_cast<int64_t>(token) * K + logical_k;
              act_frag = fp8x16_to_bf16(*reinterpret_cast<const uint4*>(a));
            }
          }

          float as = 0.0f;
          if ((lane & 7) == 0 && active_k) {
            as = activation_scale[token * k_groups + k_group];
          }

  #pragma unroll
          for (int y = 0; y < Y_TILE; ++y) {
            float partial = (active_y[y] && active_k)
                                ? dot16_bf16(act_frag, weight_frag[y])
                                : 0.0f;
            partial = subgroup8_reduce_sum(partial);
            if (active_y[y] && active_k && (lane & 7) == 0) {
              sum[token][y] += (partial * as) * ws[y];
            }
          }
        }
      }
    } else {
      constexpr int kStep = kWaveSize * kAChunk;
      PipelineIterationState<TOKENS, Y_TILE> state0 = {};
      PipelineIterationState<TOKENS, Y_TILE> state1 = {};
      auto* current_state = &state0;
      auto* next_state = &state1;

      load_iteration_state<TOKENS, Y_TILE, STORAGE>(
          *current_state, lane, k_begin + lane * kAChunk, k_end, K, out_n,
          k_groups, weight_stride_n, active_y, weight, activation,
          activation_scale, weight_scale, sA_packed, sA_bf16);

      for (int k_base = k_begin; k_base < k_end; k_base += kStep) {
        const int next_k_base = k_base + kStep;
        if (next_k_base < k_end) {
          load_iteration_state<TOKENS, Y_TILE, STORAGE>(
              *next_state, lane, next_k_base + lane * kAChunk, k_end, K, out_n,
              k_groups, weight_stride_n, active_y, weight, activation,
              activation_scale, weight_scale, sA_packed, sA_bf16);
        }

        accumulate_iteration_state<TOKENS, Y_TILE>(*current_state, lane,
                                                   active_y, sum);

        if (next_k_base < k_end) {
          auto* tmp = current_state;
          current_state = next_state;
          next_state = tmp;
        }
      }
    }

  #pragma unroll
    for (int token = 0; token < TOKENS; ++token) {
  #pragma unroll
      for (int y = 0; y < Y_TILE; ++y) {
        sum[token][y] = wave32_reduce_sum(sum[token][y]);
      }
    }

    if constexpr (K_WAVES > 1) {
      if (lane == kWaveSize - 1) {
  #pragma unroll
        for (int token = 0; token < TOKENS; ++token) {
  #pragma unroll
          for (int y = 0; y < Y_TILE; ++y) {
            partials[((n_wave * K_WAVES + k_wave) * TOKENS + token) * Y_TILE +
                     y] = sum[token][y];
          }
        }
      }
      __syncthreads();

      if (lane == kWaveSize - 1 && k_wave == 0) {
  #pragma unroll
        for (int token = 0; token < TOKENS; ++token) {
  #pragma unroll
          for (int y = 0; y < Y_TILE; ++y) {
            float total = 0.0f;
  #pragma unroll
            for (int split = 0; split < K_WAVES; ++split) {
              total += partials[((n_wave * K_WAVES + split) * TOKENS + token) *
                                    Y_TILE +
                                y];
            }
            const int n = out_n + y;
            if (n < N) {
              out[token * N + n] = __float2bfloat16(total);
            }
          }
        }
      }
      __syncthreads();
    } else if (lane == kWaveSize - 1) {
  #pragma unroll
      for (int token = 0; token < TOKENS; ++token) {
  #pragma unroll
        for (int y = 0; y < Y_TILE; ++y) {
          const int n = out_n + y;
          if (n < N) {
            out[token * N + n] = __float2bfloat16(sum[token][y]);
          }
        }
      }
    }

    out_n += gridDim.x * kNWaves * Y_TILE;
  }
}
#else
template <int TOKENS, int WAVES, int Y_TILE, int K_WAVES,
          ActivationStaging STORAGE, bool PIPELINED>
__global__ void wvSplitKQBlockScaleGfx1151Kernel(const uint8_t*, const uint8_t*,
                                                 const float*, const float*,
                                                 __hip_bfloat16*, int, int,
                                                 int64_t) {}
#endif

template <int TOKENS, int WAVES, int Y_TILE, int K_WAVES,
          ActivationStaging STORAGE, bool PIPELINED, typename fp8_t>
void launch_skinny(const torch::stable::Tensor& weight,
                   const torch::stable::Tensor& activation,
                   const torch::stable::Tensor& activation_scale,
                   const torch::stable::Tensor& weight_scale,
                   torch::stable::Tensor& out, int grid_size) {
  const torch::stable::accelerator::DeviceGuard device_guard(
      activation.get_device_index());
  const cudaStream_t stream =
      get_current_cuda_stream(activation.get_device_index());

  auto* weight_ptr =
      reinterpret_cast<const uint8_t*>(weight.const_data_ptr<fp8_t>());
  auto* act_ptr =
      reinterpret_cast<const uint8_t*>(activation.const_data_ptr<fp8_t>());
  auto* out_ptr = reinterpret_cast<__hip_bfloat16*>(out.mutable_data_ptr());

  const auto lds_bytes = total_lds_bytes(
      STORAGE, WAVES, K_WAVES, static_cast<int>(activation.size(0)),
      static_cast<int>(activation.size(1)), Y_TILE);
  const dim3 grid(static_cast<unsigned int>(grid_size));
  const dim3 block(kWaveSize, WAVES);
  wvSplitKQBlockScaleGfx1151Kernel<TOKENS, WAVES, Y_TILE, K_WAVES, STORAGE,
                                   PIPELINED>
      <<<grid, block, lds_bytes, stream>>>(
          weight_ptr, act_ptr, activation_scale.const_data_ptr<float>(),
          weight_scale.const_data_ptr<float>(), out_ptr,
          static_cast<int>(weight.size(0)), static_cast<int>(weight.size(1)),
          weight.stride(0));
  STD_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int TOKENS, ActivationStaging STORAGE, bool PIPELINED, typename fp8_t>
bool try_launch_skinny(const SkinnyLaunchConfig& config,
                       const torch::stable::Tensor& weight,
                       const torch::stable::Tensor& activation,
                       const torch::stable::Tensor& activation_scale,
                       const torch::stable::Tensor& weight_scale,
                       torch::stable::Tensor& out) {
#define VLLM_TRY_SKINNY_CASE(_WAVES, _Y_TILE, _K_WAVES)                      \
  if (config.waves == _WAVES && config.y_tile == _Y_TILE &&                  \
      config.k_waves == _K_WAVES) {                                          \
    launch_skinny<TOKENS, _WAVES, _Y_TILE, _K_WAVES, STORAGE, PIPELINED,     \
                  fp8_t>(weight, activation, activation_scale, weight_scale, \
                         out, config.grid_size);                             \
    return true;                                                             \
  }

  VLLM_TRY_SKINNY_CASE(4, 2, 1)
  VLLM_TRY_SKINNY_CASE(4, 2, 2)
  VLLM_TRY_SKINNY_CASE(4, 2, 4)
  VLLM_TRY_SKINNY_CASE(4, 4, 1)
  VLLM_TRY_SKINNY_CASE(4, 4, 2)
  VLLM_TRY_SKINNY_CASE(4, 4, 4)
  VLLM_TRY_SKINNY_CASE(8, 2, 1)
  VLLM_TRY_SKINNY_CASE(8, 2, 2)
  VLLM_TRY_SKINNY_CASE(8, 2, 4)
  VLLM_TRY_SKINNY_CASE(8, 4, 1)
  VLLM_TRY_SKINNY_CASE(8, 4, 2)
  VLLM_TRY_SKINNY_CASE(8, 4, 4)
  VLLM_TRY_SKINNY_CASE(8, 8, 1)
  VLLM_TRY_SKINNY_CASE(8, 8, 2)
  VLLM_TRY_SKINNY_CASE(8, 8, 4)
  VLLM_TRY_SKINNY_CASE(16, 2, 1)
  VLLM_TRY_SKINNY_CASE(16, 2, 2)
  VLLM_TRY_SKINNY_CASE(16, 2, 4)
  VLLM_TRY_SKINNY_CASE(16, 4, 1)
  VLLM_TRY_SKINNY_CASE(16, 4, 2)
  VLLM_TRY_SKINNY_CASE(16, 4, 4)
  VLLM_TRY_SKINNY_CASE(16, 8, 1)
  VLLM_TRY_SKINNY_CASE(16, 8, 2)
  VLLM_TRY_SKINNY_CASE(16, 8, 4)

#undef VLLM_TRY_SKINNY_CASE
  return false;
}

template <int TOKENS, typename fp8_t>
void launch_wvsplitk_blockscale_gfx1151(
    const SkinnyLaunchConfig& config, const torch::stable::Tensor& weight,
    const torch::stable::Tensor& activation,
    const torch::stable::Tensor& activation_scale,
    const torch::stable::Tensor& weight_scale, torch::stable::Tensor& out) {
  if (config.staging == ActivationStaging::PreconvertedBF16) {
    if (config.pipeline) {
      if (try_launch_skinny<TOKENS, ActivationStaging::PreconvertedBF16, true,
                            fp8_t>(config, weight, activation, activation_scale,
                                   weight_scale, out)) {
        return;
      }
    } else {
      if (try_launch_skinny<TOKENS, ActivationStaging::PreconvertedBF16, false,
                            fp8_t>(config, weight, activation, activation_scale,
                                   weight_scale, out)) {
        return;
      }
    }
  } else if (config.staging == ActivationStaging::PackedFP8) {
    if (config.pipeline) {
      if (try_launch_skinny<TOKENS, ActivationStaging::PackedFP8, true, fp8_t>(
              config, weight, activation, activation_scale, weight_scale,
              out)) {
        return;
      }
    } else {
      if (try_launch_skinny<TOKENS, ActivationStaging::PackedFP8, false, fp8_t>(
              config, weight, activation, activation_scale, weight_scale,
              out)) {
        return;
      }
    }
  } else {
    if (config.pipeline) {
      if (try_launch_skinny<TOKENS, ActivationStaging::Direct, true, fp8_t>(
              config, weight, activation, activation_scale, weight_scale,
              out)) {
        return;
      }
    } else {
      if (try_launch_skinny<TOKENS, ActivationStaging::Direct, false, fp8_t>(
              config, weight, activation, activation_scale, weight_scale,
              out)) {
        return;
      }
    }
  }
  STD_TORCH_CHECK(false, "unsupported skinny launch config");
}

template <typename fp8_t>
void dispatch_wvsplitk_blockscale_gfx1151(
    const SkinnyLaunchConfig& config, const torch::stable::Tensor& weight,
    const torch::stable::Tensor& activation,
    const torch::stable::Tensor& activation_scale,
    const torch::stable::Tensor& weight_scale, torch::stable::Tensor& out) {
  switch (activation.size(0)) {
    case 1:
      launch_wvsplitk_blockscale_gfx1151<1, fp8_t>(
          config, weight, activation, activation_scale, weight_scale, out);
      break;
    case 2:
      launch_wvsplitk_blockscale_gfx1151<2, fp8_t>(
          config, weight, activation, activation_scale, weight_scale, out);
      break;
    case 3:
      launch_wvsplitk_blockscale_gfx1151<3, fp8_t>(
          config, weight, activation, activation_scale, weight_scale, out);
      break;
    case 4:
      launch_wvsplitk_blockscale_gfx1151<4, fp8_t>(
          config, weight, activation, activation_scale, weight_scale, out);
      break;
    case 5:
      launch_wvsplitk_blockscale_gfx1151<5, fp8_t>(
          config, weight, activation, activation_scale, weight_scale, out);
      break;
    case 6:
      launch_wvsplitk_blockscale_gfx1151<6, fp8_t>(
          config, weight, activation, activation_scale, weight_scale, out);
      break;
    case 7:
      launch_wvsplitk_blockscale_gfx1151<7, fp8_t>(
          config, weight, activation, activation_scale, weight_scale, out);
      break;
    case 8:
      launch_wvsplitk_blockscale_gfx1151<8, fp8_t>(
          config, weight, activation, activation_scale, weight_scale, out);
      break;
    default:
      STD_TORCH_CHECK(false, "unsupported M=", activation.size(0));
  }
}

void validate_index_domain(int64_t m, int64_t n, int64_t k,
                           int64_t launch_budget) {
  constexpr int64_t limit = std::numeric_limits<int>::max();
  STD_TORCH_CHECK(m >= 1 && m <= kMaxTokens, "M must be in [1,8]");
  STD_TORCH_CHECK(n > 0 && k > 0 && n % kGroupK == 0 && k % kGroupK == 0,
                  "N and K must be positive multiples of 128");
  STD_TORCH_CHECK(n <= limit / m, "M*N exceeds the skinny int index domain");
  STD_TORCH_CHECK(k <= limit / m, "M*K exceeds the skinny int index domain");
  STD_TORCH_CHECK(n / kGroupK <= limit / (k / kGroupK),
                  "block scale count exceeds the skinny int index domain");
  STD_TORCH_CHECK(k <= limit - kWaveSize * kAChunk,
                  "K loop exceeds the skinny int index domain");
  STD_TORCH_CHECK(launch_budget > 0 && launch_budget <= limit,
                  "invalid skinny launch budget");
  STD_TORCH_CHECK(n + 128LL * launch_budget <= limit,
                  "persistent grid stride exceeds the skinny int index domain");
}

SkinnyLaunchConfig prepare_default_launch_config(
    const torch::stable::Tensor& weight,
    const torch::stable::Tensor& activation, int64_t cu_count) {
  const auto lds_capacity =
      static_cast<size_t>(get_device_prop()->sharedMemPerBlock);
  return select_launch_config(static_cast<int>(activation.size(0)),
                              static_cast<int>(weight.size(0)),
                              static_cast<int>(activation.size(1)),
                              static_cast<int>(cu_count), lds_capacity);
}

SkinnyLaunchConfig prepare_configured_launch_config(
    const torch::stable::Tensor& weight,
    const torch::stable::Tensor& activation, int64_t cu_count, int64_t waves,
    int64_t y_tile, int64_t k_waves, int64_t grid_size, int64_t staging_code,
    bool pipeline) {
  STD_TORCH_CHECK(waves == 4 || waves == 8 || waves == 16,
                  "waves must be 4, 8 or 16, got ", waves);
  STD_TORCH_CHECK(y_tile == 2 || y_tile == 4 || y_tile == 8,
                  "y_tile must be 2, 4 or 8, got ", y_tile);
  STD_TORCH_CHECK(k_waves == 1 || k_waves == 2 || k_waves == 4,
                  "k_waves must be 1, 2 or 4, got ", k_waves);
  STD_TORCH_CHECK(grid_size > 0 && grid_size <= cu_count,
                  "grid_size must be in [1, launch_budget], got grid_size=",
                  grid_size, " launch_budget=", cu_count);
  STD_TORCH_CHECK(staging_code >= 0 && staging_code <= 2,
                  "invalid skinny launch staging code=", staging_code);
  const auto lds_capacity =
      static_cast<size_t>(get_device_prop()->sharedMemPerBlock);
  return configured_launch_config(
      static_cast<int>(activation.size(0)), static_cast<int>(weight.size(0)),
      static_cast<int>(activation.size(1)), static_cast<int>(cu_count),
      lds_capacity, static_cast<int>(waves), static_cast<int>(y_tile),
      static_cast<int>(k_waves), static_cast<int>(grid_size),
      static_cast<int>(staging_code), pipeline);
}

}  // namespace

std::vector<int64_t> wvSplitKQBlockScaleConfig(int64_t m, int64_t n, int64_t k,
                                               int64_t launch_budget,
                                               int64_t lds_capacity) {
  validate_index_domain(m, n, k, launch_budget);
  STD_TORCH_CHECK(lds_capacity > 0, "invalid skinny LDS capacity");
  const auto config = select_launch_config(
      static_cast<int>(m), static_cast<int>(n), static_cast<int>(k),
      static_cast<int>(launch_budget), static_cast<size_t>(lds_capacity));
  return {config.waves,
          config.y_tile,
          config.k_waves,
          config.grid_size,
          static_cast<int64_t>(config.staging),
          config.pipeline};
}

void wvSplitKQBlockScale(const torch::stable::Tensor& weight,
                         const torch::stable::Tensor& activation,
                         const torch::stable::Tensor& activation_scale,
                         const torch::stable::Tensor& weight_scale,
                         torch::stable::Tensor& out, const int64_t CuCount) {
  STD_TORCH_CHECK(weight.is_cuda() && activation.is_cuda() &&
                      activation_scale.is_cuda() && weight_scale.is_cuda() &&
                      out.is_cuda(),
                  "wvSplitKQBlockScale expects HIP tensors");
  STD_TORCH_CHECK(weight.device() == activation.device() &&
                      weight.device() == activation_scale.device() &&
                      weight.device() == weight_scale.device() &&
                      weight.device() == out.device(),
                  "wvSplitKQBlockScale tensors must share a device");
  const torch::stable::accelerator::DeviceGuard device_guard(
      activation.get_device_index());
  STD_TORCH_CHECK(on_gfx1151(),
                  "wvSplitKQBlockScale is supported on gfx1151 only");
  const ScalarType fp8_type = ScalarType::Float8_e4m3fn;
  STD_TORCH_CHECK(
      weight.scalar_type() == fp8_type && activation.scalar_type() == fp8_type,
      "weight and activation must use the native ROCm fp8 dtype");
  STD_TORCH_CHECK(activation_scale.scalar_type() == ScalarType::Float &&
                      weight_scale.scalar_type() == ScalarType::Float,
                  "block scales must be float32");
  STD_TORCH_CHECK(out.scalar_type() == ScalarType::BFloat16,
                  "wvSplitKQBlockScale output must be bfloat16");

  STD_TORCH_CHECK(weight.dim() == 2 && activation.dim() == 2 &&
                      activation_scale.dim() == 2 && weight_scale.dim() == 2 &&
                      out.dim() == 2,
                  "wvSplitKQBlockScale expects rank-2 tensors");
  // ROCm's default FP8 padding keeps [N,K] logically row-major, but may
  // give each physical row a physical tail (e.g. stride [4352,1] for K=4096).
  // Do not materialize a contiguous copy: AITER consumes the same view.
  const int64_t M = activation.size(0);
  const int64_t K = activation.size(1);
  const int64_t N = weight.size(0);
  validate_index_domain(M, N, K, CuCount);
  STD_TORCH_CHECK(weight.size(1) == K,
                  "activation K must match weight.size(1); got activation K ",
                  K, " and weight sizes ", dims_str(weight.sizes()));
  const int64_t KGroups = K / kGroupK;
  const int64_t NGroups = N / kGroupK;

  STD_TORCH_CHECK(weight.stride(1) == 1 && weight.stride(0) >= K &&
                      weight.stride(0) % kVecLoadBytes == 0,
                  "weight must have unit K stride and aligned row stride >= K; "
                  "got strides ",
                  dims_str(weight.strides()));
  STD_TORCH_CHECK(activation.is_contiguous(),
                  "activation must be contiguous [M,K]");
  STD_TORCH_CHECK(activation_scale.is_contiguous(),
                  "activation_scale must be contiguous [M,K/128]");
  STD_TORCH_CHECK(weight_scale.is_contiguous(),
                  "weight_scale must be contiguous [N/128,K/128]");
  STD_TORCH_CHECK(out.is_contiguous(), "out must be contiguous [M,N]");

  STD_TORCH_CHECK(
      activation_scale.size(0) == M && activation_scale.size(1) == KGroups,
      "activation_scale must be [M,K/128], got ",
      dims_str(activation_scale.sizes()));
  STD_TORCH_CHECK(
      weight_scale.size(0) == NGroups && weight_scale.size(1) == KGroups,
      "weight_scale must be [N/128,K/128], got ",
      dims_str(weight_scale.sizes()));
  STD_TORCH_CHECK(out.size(0) == M && out.size(1) == N,
                  "out must be [M,N], got ", dims_str(out.sizes()));
  STD_TORCH_CHECK(
      CuCount > 0 && CuCount <= get_device_prop()->multiProcessorCount,
      "CuCount must be in [1, device CU count]");

  STD_TORCH_CHECK(
      reinterpret_cast<std::uintptr_t>(weight.const_data_ptr()) %
                  kVecLoadBytes ==
              0 &&
          reinterpret_cast<std::uintptr_t>(activation.const_data_ptr()) %
                  kVecLoadBytes ==
              0,
      "fp8 inputs must be 16-byte aligned");

  const auto config =
      prepare_default_launch_config(weight, activation, CuCount);
  dispatch_wvsplitk_blockscale_gfx1151<torch::headeronly::Float8_e4m3fn>(
      config, weight, activation, activation_scale, weight_scale, out);
}

void wvSplitKQBlockScaleConfigured(
    const torch::stable::Tensor& weight,
    const torch::stable::Tensor& activation,
    const torch::stable::Tensor& activation_scale,
    const torch::stable::Tensor& weight_scale, torch::stable::Tensor& out,
    const int64_t CuCount, const int64_t waves, const int64_t y_tile,
    const int64_t k_waves, const int64_t grid_size, const int64_t staging_code,
    const bool pipeline) {
  STD_TORCH_CHECK(weight.is_cuda() && activation.is_cuda() &&
                      activation_scale.is_cuda() && weight_scale.is_cuda() &&
                      out.is_cuda(),
                  "wvSplitKQBlockScaleConfigured expects HIP tensors");
  STD_TORCH_CHECK(weight.device() == activation.device() &&
                      weight.device() == activation_scale.device() &&
                      weight.device() == weight_scale.device() &&
                      weight.device() == out.device(),
                  "wvSplitKQBlockScaleConfigured tensors must share a device");
  const torch::stable::accelerator::DeviceGuard device_guard(
      activation.get_device_index());
  STD_TORCH_CHECK(on_gfx1151(),
                  "wvSplitKQBlockScaleConfigured is supported on gfx1151 only");
  const ScalarType fp8_type = ScalarType::Float8_e4m3fn;
  STD_TORCH_CHECK(
      weight.scalar_type() == fp8_type && activation.scalar_type() == fp8_type,
      "weight and activation must use the native ROCm fp8 dtype");
  STD_TORCH_CHECK(activation_scale.scalar_type() == ScalarType::Float &&
                      weight_scale.scalar_type() == ScalarType::Float,
                  "block scales must be float32");
  STD_TORCH_CHECK(out.scalar_type() == ScalarType::BFloat16,
                  "wvSplitKQBlockScaleConfigured output must be bfloat16");
  STD_TORCH_CHECK(weight.dim() == 2 && activation.dim() == 2 &&
                      activation_scale.dim() == 2 && weight_scale.dim() == 2 &&
                      out.dim() == 2,
                  "wvSplitKQBlockScaleConfigured expects rank-2 tensors");
  STD_TORCH_CHECK(
      CuCount > 0 && CuCount <= get_device_prop()->multiProcessorCount,
      "CuCount must be in [1, device CU count]");
  const int64_t M = activation.size(0);
  const int64_t K = activation.size(1);
  const int64_t N = weight.size(0);
  validate_index_domain(M, N, K, CuCount);
  STD_TORCH_CHECK(weight.size(1) == K,
                  "activation K must match weight.size(1); got activation K ",
                  K, " and weight sizes ", dims_str(weight.sizes()));
  const int64_t KGroups = K / kGroupK;
  const int64_t NGroups = N / kGroupK;
  STD_TORCH_CHECK(weight.stride(1) == 1 && weight.stride(0) >= K &&
                      weight.stride(0) % kVecLoadBytes == 0,
                  "weight must have unit K stride and aligned row stride >= K; "
                  "got strides ",
                  dims_str(weight.strides()));
  STD_TORCH_CHECK(activation.is_contiguous(),
                  "activation must be contiguous [M,K]");
  STD_TORCH_CHECK(activation_scale.is_contiguous(),
                  "activation_scale must be contiguous [M,K/128]");
  STD_TORCH_CHECK(weight_scale.is_contiguous(),
                  "weight_scale must be contiguous [N/128,K/128]");
  STD_TORCH_CHECK(out.is_contiguous(), "out must be contiguous [M,N]");
  STD_TORCH_CHECK(
      activation_scale.size(0) == M && activation_scale.size(1) == KGroups,
      "activation_scale must be [M,K/128], got ",
      dims_str(activation_scale.sizes()));
  STD_TORCH_CHECK(
      weight_scale.size(0) == NGroups && weight_scale.size(1) == KGroups,
      "weight_scale must be [N/128,K/128], got ",
      dims_str(weight_scale.sizes()));
  STD_TORCH_CHECK(out.size(0) == M && out.size(1) == N,
                  "out must be [M,N], got ", dims_str(out.sizes()));
  STD_TORCH_CHECK(
      reinterpret_cast<std::uintptr_t>(weight.const_data_ptr()) %
                  kVecLoadBytes ==
              0 &&
          reinterpret_cast<std::uintptr_t>(activation.const_data_ptr()) %
                  kVecLoadBytes ==
              0,
      "fp8 inputs must be 16-byte aligned");

  const auto config = prepare_configured_launch_config(
      weight, activation, CuCount, waves, y_tile, k_waves, grid_size,
      staging_code, pipeline);
  dispatch_wvsplitk_blockscale_gfx1151<torch::headeronly::Float8_e4m3fn>(
      config, weight, activation, activation_scale, weight_scale, out);
}
