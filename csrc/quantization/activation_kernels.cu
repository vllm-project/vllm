#include "torch_utils.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>

#include "core/utils.hpp"
#include "core/cuda_compat.h"
#include "cuda_vec_utils.cuh"
#include "dispatch_utils.h"
#include "quantization/w8a8/fp8/common.cuh"

#ifndef USE_ROCM
  #include <cuda_bf16.h>
  #include <cuda_fp16.h>
  #include <cuda_fp8.h>
#else
  #include <hip/hip_bf16.h>
  #include <hip/hip_fp16.h>
  #include <hip/hip_fp8.h>

typedef __hip_bfloat162 __nv_bfloat162;
typedef __hip_bfloat16 __nv_bfloat16;
typedef __hip_bfloat16_raw __nv_bfloat16_raw;
  #if defined(HIP_FP8_TYPE_OCP)
typedef __hip_fp8_e4m3 __nv_fp8_e4m3;
typedef __hip_fp8x4_e4m3 __nv_fp8x4_e4m3;
  #else
// ROCm 6.2 fallback: only *_fnuz types exist
typedef __hip_fp8_e4m3_fnuz __nv_fp8_e4m3;
typedef __hip_fp8x4_e4m3_fnuz __nv_fp8x4_e4m3;
  #endif
#endif

namespace vllm {

template <typename T>
__device__ __forceinline__ T silu_kernel(const T& x) {
  // x * sigmoid(x)
  return (T)(((float)x) / (1.0f + expf((float)-x)));
}

// Activation and gating kernel template.
template <typename scalar_t, scalar_t (*ACT_FN)(const scalar_t&),
          typename fp8_type>
__global__ void act_and_mul_quant_kernel(
    fp8_type* __restrict__ out,          // [..., d]
    const scalar_t* __restrict__ input,  // [..., 2, d]
    const float* scale, const int d, const bool vectorize) {
  const int32_t blocks_per_token = gridDim.y;

  const int32_t elems_per_128bit_load = (128 / 8) / sizeof(scalar_t);

  // We don't expect the hidden dimension to exceed 32 bits so int32 should
  // be safe here.
  const int32_t tgt_elems_per_block = div_ceil(d, blocks_per_token);
  const int32_t elems_per_block =
      round_to_next_multiple_of(tgt_elems_per_block, elems_per_128bit_load);
  const int32_t block_start = blockIdx.y * elems_per_block;
  int32_t block_end = block_start + elems_per_block;
  block_end = block_end > d ? d : block_end;

  // token_idx is 64 bit to prevent 32 bit overflow when the number of tokens
  // is very large
  const int64_t token_idx = blockIdx.x;
  const scalar_t* __restrict__ x_ptr = input + token_idx * 2 * d;
  const scalar_t* __restrict__ y_ptr = input + token_idx * 2 * d + d;
  fp8_type* __restrict__ out_ptr = out + token_idx * d;

  // 128-bit vectorized code, when d and the data pointers allow 16-byte
  // loads and 8-byte stores on every row; otherwise the cleanup loop below
  // handles the whole block.
  const int32_t vec_loop_end = vectorize ? round_to_previous_multiple_of(
                                               block_end, elems_per_128bit_load)
                                         : block_start;
  const int32_t vec_end_idx = vec_loop_end / elems_per_128bit_load;
  const int32_t vec_start_idx = block_start / elems_per_128bit_load;

  const int4* __restrict__ x_128bit_ptr = reinterpret_cast<const int4*>(x_ptr);
  const int4* __restrict__ y_128bit_ptr = reinterpret_cast<const int4*>(y_ptr);
  int2* __restrict__ out_128bit_ptr = reinterpret_cast<int2*>(out_ptr);

  float inverted_scale = 1 / *scale;
#pragma unroll
  for (int32_t vec_idx = vec_start_idx + threadIdx.x; vec_idx < vec_end_idx;
       vec_idx += blockDim.x) {
    const int4 x_128bit = VLLM_LDG(&x_128bit_ptr[vec_idx]);
    const int4 y_128bit = VLLM_LDG(&y_128bit_ptr[vec_idx]);
    using scalar_128bit_vec_t = std::array<scalar_t, elems_per_128bit_load>;
    using scalar_64bit_vec_t = std::array<fp8_type, elems_per_128bit_load>;

    scalar_64bit_vec_t out_vec;
    const auto x_vec = reinterpret_cast<scalar_128bit_vec_t const&>(x_128bit);
    const auto y_vec = reinterpret_cast<scalar_128bit_vec_t const&>(y_128bit);

#pragma unroll
    for (int i = 0; i < elems_per_128bit_load; i++) {
      out_vec[i] = scaled_fp8_conversion<true, fp8_type>(
          ACT_FN(x_vec[i]) * y_vec[i], inverted_scale);
    }

    out_128bit_ptr[vec_idx] = reinterpret_cast<const int2&>(out_vec);
  }

  // Scalar cleanup code
  if (block_end > vec_loop_end) {
    for (int64_t idx = vec_loop_end + threadIdx.x; idx < block_end;
         idx += blockDim.x) {
      const scalar_t x = VLLM_LDG(&x_ptr[idx]);
      const scalar_t y = VLLM_LDG(&y_ptr[idx]);
      out_ptr[idx] =
          scaled_fp8_conversion<true, fp8_type>(ACT_FN(x) * y, inverted_scale);
    }
  }
}

__device__ __forceinline__ float silu(float x) {
  return __fdividef(x, (1.f + expf(-x)));
}

__device__ __forceinline__ __nv_bfloat162 silu2_v2(float2 x) {
#ifndef USE_ROCM
  return make_bfloat162(__float2bfloat16_rn(silu(x.x)),
                        __float2bfloat16_rn(silu(x.y)));
#else
  return __float22bfloat162_rn(make_float2(silu(x.x), silu(x.y)));
#endif
}

#ifndef USE_ROCM
__device__ __forceinline__ float warp_max(float v) {
  static constexpr unsigned FULL_MASK = 0xffffffffu;
  for (int offset = 1; offset < WARP_SIZE; offset *= 2) {
    v = fmaxf(v, __shfl_xor_sync(FULL_MASK, v, offset));
  }
  return v;
}

__device__ __forceinline__ __nv_bfloat16 warp_max(__nv_bfloat16 v) {
  static constexpr unsigned FULL_MASK = 0xffffffffu;
  for (int offset = 1; offset < WARP_SIZE; offset *= 2) {
    v = __hmax(v, __shfl_xor_sync(FULL_MASK, v, offset));
  }
  return v;
}
#endif

__device__ __forceinline__ float clip(float v, float mmin, float mmax) {
  return fminf(mmax, fmaxf(v, mmin));
}

__device__ __forceinline__ __nv_bfloat16 clip(__nv_bfloat16 v,
                                              __nv_bfloat16 mmin,
                                              __nv_bfloat16 mmax) {
  return __hmin(mmax, __hmax(v, mmin));
}

__device__ __forceinline__ __nv_bfloat162 clip(__nv_bfloat162 v,
                                               __nv_bfloat162 mmin,
                                               __nv_bfloat162 mmax) {
  return __hmin2(mmax, __hmax2(v, mmin));
}

// We use the following values for fp8 min/max:
//  __nv_fp8_e4m3 = (-448, +448)
//  __nv_fp8_e4m3uz = (-240.0, +240.0)
// It is currently assumed that only
template <class T>
constexpr __nv_bfloat16 get_fp8_max() {
  static_assert(std::is_same_v<T, c10::Float8_e4m3fn> ||
                std::is_same_v<T, c10::Float8_e4m3fnuz>);
  if constexpr (std::is_same_v<T, c10::Float8_e4m3fn>) {
    return __nv_bfloat16(__nv_bfloat16_raw{.x = 17376});
  } else {
    return __nv_bfloat16(__nv_bfloat16_raw{.x = 17264});
  }
}

template <class T>
constexpr __nv_bfloat16 get_fp8_min() {
  static_assert(std::is_same_v<T, c10::Float8_e4m3fn> ||
                std::is_same_v<T, c10::Float8_e4m3fnuz>);
  if constexpr (std::is_same_v<T, c10::Float8_e4m3fn>) {
    return __nv_bfloat16(__nv_bfloat16_raw{.x = 50144});
  } else {
    return __nv_bfloat16(__nv_bfloat16_raw{.x = 50032});
  }
}

template <typename Idx_t>
__device__ __forceinline__ int warp_expert_search(
    int idx, int n, const Idx_t* __restrict__ input, Idx_t val) {
  const Idx_t* input_ptr = input + idx;
  int base_offset = 0;

  for (;;) {
    bool move_on = (idx < n && *input_ptr <= val);

    unsigned mask = __ballot_sync(0xffffffff, move_on);

    if (mask != 0xffffffffu) {
      int last_lane = 31 - __clz(mask);
      return base_offset + last_lane;
    }

    input_ptr += 32;
    base_offset += 32;
    idx += 32;
  }
}

__device__ __forceinline__ void work_bounds(int64_t total_work,
                                            int64_t num_workers,
                                            int64_t worker_id,
                                            int64_t& work_lower,
                                            int64_t& work_upper) {
  const int64_t chunk = total_work / num_workers;
  const int64_t rem = total_work - chunk * num_workers;
  if (worker_id < rem) {
    work_lower = worker_id * (chunk + 1);
    work_upper = work_lower + chunk + 1;
  } else {
    work_lower = worker_id * chunk + rem;
    work_upper = work_lower + chunk;
  }
}

#ifndef USE_ROCM
template <bool CONTIGUOUS_H, typename Idx_t>
__device__ __forceinline__ void load_silu_mul_group(
    const __nv_bfloat16* __restrict__ _input, Idx_t in_base, Idx_t H,
    Idx_t stride_i_h, Idx_t h_offset, uint2& gate_vec, uint2& up_vec) {
  if constexpr (CONTIGUOUS_H) {
    const __nv_bfloat16* gate_ptr = _input + in_base + h_offset;
    const __nv_bfloat16* up_ptr = gate_ptr + H;
    gate_vec = VLLM_LDG(reinterpret_cast<const uint2*>(gate_ptr));
    up_vec = VLLM_LDG(reinterpret_cast<const uint2*>(up_ptr));
  } else {
    __nv_bfloat16 g_arr[4];
    __nv_bfloat16 u_arr[4];
    const __nv_bfloat16* gate_ptr = _input + in_base + h_offset * stride_i_h;
    const __nv_bfloat16* up_ptr =
        _input + in_base + (H + h_offset) * stride_i_h;
  #pragma unroll
    for (int k = 0; k < 4; ++k) {
      g_arr[k] = VLLM_LDG(gate_ptr + k * stride_i_h);
      u_arr[k] = VLLM_LDG(up_ptr + k * stride_i_h);
    }
    gate_vec = *reinterpret_cast<const uint2*>(g_arr);
    up_vec = *reinterpret_cast<const uint2*>(u_arr);
  }
}

template <typename fp8_type, typename scale_t, typename Idx_t, bool CEIL_UE8M0,
          bool USE_CLAMP, bool CONTIGUOUS_H>
__device__ __forceinline__ void quantize_silu_mul_group(
    uint2 gate_vec, uint2 up_vec, fp8_type* __restrict__ _y_q,
    scale_t* __restrict__ _y_s, Idx_t yq_base, Idx_t stride_yq_h,
    Idx_t h_offset, Idx_t expert_id, Idx_t token_offset, int group_id,
    Idx_t stride_ys_e, Idx_t stride_ys_t, Idx_t stride_ys_g, Idx_t stride_ys_p,
    int lane_id, float clamp_limit, __nv_bfloat16 fp8_inv,
    __nv_bfloat16 one_bf16) {
  static constexpr __nv_bfloat16 fp8_min = get_fp8_min<fp8_type>();
  static constexpr __nv_bfloat16 fp8_max = get_fp8_max<fp8_type>();
  static constexpr __nv_bfloat16 EPS = (__nv_bfloat16_raw{.x = 11996});

  __nv_bfloat162 res[2];
  const __nv_bfloat162* s_gate_comp =
      reinterpret_cast<const __nv_bfloat162*>(&gate_vec);
  const __nv_bfloat162* s_up_comp =
      reinterpret_cast<const __nv_bfloat162*>(&up_vec);

  #pragma unroll
  for (int32_t k = 0; k < 2; ++k) {
    auto gate_input = s_gate_comp[k];
    auto up_input = s_up_comp[k];
    if constexpr (USE_CLAMP) {
      const auto upper = __float2bfloat162_rn(clamp_limit);
      const auto lower = __float2bfloat162_rn(-clamp_limit);
      gate_input = __hmin2(gate_input, upper);
      up_input = __hmax2(__hmin2(up_input, upper), lower);
    }
    __nv_bfloat162 gate = silu2_v2(__bfloat1622float2(gate_input));
    res[k] = __hmul2(gate, up_input);
  }

  auto _y_max2 = __hmax2(__habs2(res[0]), __habs2(res[1]));
  _y_max2.x = __hmax(__hmax(_y_max2.x, _y_max2.y), EPS);

  __nv_bfloat16 y_s = __hmul(warp_max(_y_max2.x), fp8_inv);
  if constexpr (CEIL_UE8M0) {
    y_s = hexp2(hceil(hlog2(y_s)));
  }

  __nv_bfloat16 inv_y = __hdiv(one_bf16, y_s);
  auto y_s2 = make_bfloat162(inv_y, inv_y);

  #pragma unroll
  for (int32_t k = 0; k < 2; ++k) {
    res[k] = clip(__hmul2(res[k], y_s2), __bfloat162bfloat162(fp8_min),
                  __bfloat162bfloat162(fp8_max));
  }

  const __nv_fp8x4_e4m3 packed = __nv_fp8x4_e4m3(res[0], res[1]);
  if constexpr (CONTIGUOUS_H) {
    *reinterpret_cast<__nv_fp8x4_e4m3*>(_y_q + yq_base + h_offset) = packed;
  } else {
    const fp8_type* packed_elems = reinterpret_cast<const fp8_type*>(&packed);
    fp8_type* yq_out = _y_q + yq_base + h_offset * stride_yq_h;
  #pragma unroll
    for (int k = 0; k < 4; ++k) {
      yq_out[k * stride_yq_h] = packed_elems[k];
    }
  }

  if (!lane_id) {
    if constexpr (std::is_same_v<scale_t, uint8_t>) {
      const Idx_t pack_id = group_id >> 2;
      const Idx_t in_pack = group_id & 3;
      _y_s[expert_id * stride_ys_e + pack_id * stride_ys_p +
           token_offset * stride_ys_t + in_pack * stride_ys_g] =
          static_cast<uint8_t>(reinterpret_cast<int16_t&>(y_s) >> 7);
    } else {
      static_assert(std::is_same_v<scale_t, float>);
      _y_s[expert_id * stride_ys_e + token_offset * stride_ys_t +
           group_id * stride_ys_g] = static_cast<float>(y_s);
    }
  }
}
#endif

template <typename fp8_type, typename scale_t, int THREADS, typename Idx_t,
          bool CEIL_UE8M0, bool USE_CLAMP, bool CONTIGUOUS_H,
          int GROUP_SIZE = 128>
__global__ void silu_mul_fp8_quant_deep_gemm_kernel(
    const __nv_bfloat16* __restrict__ _input, fp8_type* __restrict__ _y_q,
    scale_t* __restrict__ _y_s, const int32_t* __restrict__ tokens_per_expert,
    // sizes
    Idx_t E, Idx_t T, Idx_t H,
    // strides (in elements)
    Idx_t stride_i_e, Idx_t stride_i_t, Idx_t stride_i_h, Idx_t stride_yq_e,
    Idx_t stride_yq_t, Idx_t stride_yq_h, Idx_t stride_ys_e, Idx_t stride_ys_t,
    Idx_t stride_ys_g, Idx_t stride_ys_p, Idx_t stride_counts_e,
    float clamp_limit) {
#ifndef USE_ROCM
  static constexpr int NUM_WARPS = THREADS / WARP_SIZE;

  extern __shared__ __align__(16) int32_t s_expert_offsets[];

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane_id = tid & 0x1f;

  int running_sum = 0;
  if (!warp_id) {
    for (int i = 0; i < E; i += WARP_SIZE) {
      const bool valid = (i + lane_id) < E;
      int value =
          (valid ? tokens_per_expert[static_cast<Idx_t>(i + lane_id) *
                                     stride_counts_e]
                 : 0) +
          (!lane_id ? running_sum : 0);

      for (int offset = 1; offset < 32; offset *= 2) {
        const int n = __shfl_up_sync(0xFFFFFFFFu, value, offset);
        if (lane_id >= offset) value += n;
      }

      if (valid) {
        s_expert_offsets[i + lane_id + 1] = value;
      }

      running_sum = __shfl_sync(0xFFFFFFFFu, value, WARP_SIZE - 1);
    }

    if (!lane_id) {
      s_expert_offsets[0] = 0;
    }
  }

  __syncthreads();

  const int32_t total_tokens = s_expert_offsets[E];
  if (total_tokens == 0) {
    return;
  }

  const int num_groups = static_cast<int>(H / GROUP_SIZE);
  const int64_t total_work = static_cast<int64_t>(total_tokens) * num_groups;
  const int64_t num_workers = static_cast<int64_t>(gridDim.x) * NUM_WARPS;
  // Linear warp mapping preserves per-token L1/cacheline locality and avoids
  // activating idle tail CTA waves on small/medium decode batches.
  const int64_t worker_id =
      static_cast<int64_t>(blockIdx.x) * NUM_WARPS + warp_id;

  int64_t wg_lower, wg_upper;
  work_bounds(total_work, num_workers, worker_id, wg_lower, wg_upper);
  if (wg_lower >= wg_upper) {
    return;
  }

  static constexpr __nv_bfloat16 fp8_max = get_fp8_max<fp8_type>();
  const __nv_bfloat16 fp8_inv = __hdiv(__float2bfloat16(1.f), fp8_max);
  const __nv_bfloat16 one_bf16 = __float2bfloat16_rn(1.f);

  int64_t token_id = wg_lower / num_groups;
  int group_id = static_cast<int>(wg_lower % num_groups);
  int expert_id = warp_expert_search<int>(lane_id, static_cast<int>(E),
                                          s_expert_offsets,
                                          static_cast<int>(token_id));
  int expert_offset = s_expert_offsets[expert_id];
  int next_expert_offset = s_expert_offsets[expert_id + 1];

  const Idx_t lane_h_offset = static_cast<Idx_t>(lane_id) * 4;

  for (int64_t wg = wg_lower; wg < wg_upper;) {
    const Idx_t token_offset = token_id - expert_offset;
    const Idx_t in_base =
        expert_id * stride_i_e + token_offset * stride_i_t;
    const Idx_t yq_base =
        expert_id * stride_yq_e + token_offset * stride_yq_t;

    if (group_id + 1 < num_groups && wg + 1 < wg_upper) {
      // Prefetch two consecutive groups of the same token in registers.
      const Idx_t h0 = static_cast<Idx_t>(group_id) * GROUP_SIZE + lane_h_offset;
      const Idx_t h1 = h0 + GROUP_SIZE;
      uint2 g0, u0, g1, u1;
      load_silu_mul_group<CONTIGUOUS_H>(_input, in_base, H, stride_i_h, h0, g0,
                                        u0);
      load_silu_mul_group<CONTIGUOUS_H>(_input, in_base, H, stride_i_h, h1, g1,
                                        u1);
      quantize_silu_mul_group<fp8_type, scale_t, Idx_t, CEIL_UE8M0, USE_CLAMP,
                              CONTIGUOUS_H>(
          g0, u0, _y_q, _y_s, yq_base, stride_yq_h, h0, expert_id,
          token_offset, group_id, stride_ys_e, stride_ys_t, stride_ys_g,
          stride_ys_p, lane_id, clamp_limit, fp8_inv, one_bf16);
      quantize_silu_mul_group<fp8_type, scale_t, Idx_t, CEIL_UE8M0, USE_CLAMP,
                              CONTIGUOUS_H>(
          g1, u1, _y_q, _y_s, yq_base, stride_yq_h, h1, expert_id,
          token_offset, group_id + 1, stride_ys_e, stride_ys_t, stride_ys_g,
          stride_ys_p, lane_id, clamp_limit, fp8_inv, one_bf16);

      wg += 2;
      if (wg < wg_upper) {
        group_id += 2;
        if (group_id == num_groups) {
          group_id = 0;
          ++token_id;
          while (token_id >= next_expert_offset) {
            ++expert_id;
            expert_offset = next_expert_offset;
            next_expert_offset = s_expert_offsets[expert_id + 1];
          }
        }
      }
    } else {
      const Idx_t h0 = static_cast<Idx_t>(group_id) * GROUP_SIZE + lane_h_offset;
      uint2 g0, u0;
      load_silu_mul_group<CONTIGUOUS_H>(_input, in_base, H, stride_i_h, h0, g0,
                                        u0);
      quantize_silu_mul_group<fp8_type, scale_t, Idx_t, CEIL_UE8M0, USE_CLAMP,
                              CONTIGUOUS_H>(
          g0, u0, _y_q, _y_s, yq_base, stride_yq_h, h0, expert_id,
          token_offset, group_id, stride_ys_e, stride_ys_t, stride_ys_g,
          stride_ys_p, lane_id, clamp_limit, fp8_inv, one_bf16);

      ++wg;
      if (wg < wg_upper) {
        ++group_id;
        if (group_id == num_groups) {
          group_id = 0;
          ++token_id;
          while (token_id >= next_expert_offset) {
            ++expert_id;
            expert_offset = next_expert_offset;
            next_expert_offset = s_expert_offsets[expert_id + 1];
          }
        }
      }
    }
  }
#endif
}

}  // namespace vllm

// Launch activation, gating, and quantize kernel.
#define LAUNCH_ACTIVATION_GATE_KERNEL(KERNEL)                                 \
  int d = input.size(-1) / 2;                                                 \
  int64_t num_tokens = input.numel() / input.size(-1);                        \
  dim3 grid(num_tokens, num_tokens > 16 ? num_tokens > 32 ? 1 : 2 : 4);       \
  dim3 block(std::min(d, 512));                                               \
  const torch::stable::accelerator::DeviceGuard device_guard(                 \
      input.get_device_index());                                              \
  const cudaStream_t stream =                                                 \
      get_current_cuda_stream(input.get_device_index());                      \
  VLLM_STABLE_DISPATCH_FLOATING_TYPES(                                        \
      input.scalar_type(), "act_and_mul_kernel", [&] {                        \
        VLLM_STABLE_DISPATCH_FP8_TYPES(                                       \
            out.scalar_type(), "act_and_mul_quant_kernel_fp8_type", [&] {     \
              const scalar_t* in_ptr = input.const_data_ptr<scalar_t>();      \
              fp8_t* out_ptr = out.mutable_data_ptr<fp8_t>();                 \
              const bool vectorize = d % (16 / sizeof(scalar_t)) == 0 &&      \
                                     vllm::is_16byte_aligned(in_ptr) &&       \
                                     vllm::is_16byte_aligned(out_ptr);        \
              vllm::act_and_mul_quant_kernel<scalar_t, KERNEL<scalar_t>,      \
                                             fp8_t>                           \
                  <<<grid, block, 0, stream>>>(out_ptr, in_ptr,               \
                                               scale.const_data_ptr<float>(), \
                                               d, vectorize);                 \
            });                                                               \
      });

void silu_and_mul_quant(torch::stable::Tensor& out,    // [..., d]
                        torch::stable::Tensor& input,  // [..., 2 * d]
                        torch::stable::Tensor& scale) {
  STD_TORCH_CHECK(
      out.scalar_type() == torch::headeronly::ScalarType::Float8_e4m3fn ||
      out.scalar_type() == torch::headeronly::ScalarType::Float8_e4m3fnuz);
  STD_TORCH_CHECK(
      input.scalar_type() == torch::headeronly::ScalarType::Half ||
          input.scalar_type() == torch::headeronly::ScalarType::BFloat16,
      "Input must be FP16 or BF16");
  STD_TORCH_CHECK(input.size(-1) % 2 == 0);
  LAUNCH_ACTIVATION_GATE_KERNEL(vllm::silu_kernel);
}

void persistent_masked_m_silu_mul_quant(
    const torch::stable::Tensor& input,              // (E, T, 2*H)
    const torch::stable::Tensor& tokens_per_expert,  // (E)
    torch::stable::Tensor& y_q,                      // (E, T, H) [OUT]
    torch::stable::Tensor& y_s,  // (E, T, H//group_size) [OUT]
    bool cast_scale_ue8m0, std::optional<double> clamp_limit) {
#ifndef USE_ROCM

  // This kernel currently only supports H % 128 == 0 and assumes a
  // fixed GROUP_SIZE of 128.
  static constexpr int GROUP_SIZE = 128;

  STD_TORCH_CHECK(input.scalar_type() ==
                  torch::headeronly::ScalarType::BFloat16);
  STD_TORCH_CHECK(
      y_q.scalar_type() == torch::headeronly::ScalarType::Float8_e4m3fn ||
      y_q.scalar_type() == torch::headeronly::ScalarType::Float8_e4m3fnuz);
  STD_TORCH_CHECK(input.size(-1) % (GROUP_SIZE * 2) == 0);

  bool const is_packed_ue8m0 =
      (y_s.scalar_type() == torch::headeronly::ScalarType::Int &&
       cast_scale_ue8m0);
  STD_TORCH_CHECK(y_s.scalar_type() == torch::headeronly::ScalarType::Float ||
                  is_packed_ue8m0);

  using Idx_t = int64_t;

  Idx_t E = input.size(0);
  Idx_t T = input.size(1);
  Idx_t H = input.size(2) / 2;
  if (E == 0 || T == 0 || H == 0) {
    return;
  }

  Idx_t stride_i_e = input.stride(0);
  Idx_t stride_i_t = input.stride(1);
  Idx_t stride_i_h = input.stride(2);
  Idx_t stride_yq_e = y_q.stride(0);
  Idx_t stride_yq_t = y_q.stride(1);
  Idx_t stride_yq_h = y_q.stride(2);

  Idx_t stride_counts_e = tokens_per_expert.stride(0);

  const int64_t num_groups = H / GROUP_SIZE;

  const int device_index = input.get_device_index();
  const torch::stable::accelerator::DeviceGuard device_guard(device_index);
  const cudaStream_t stream = get_current_cuda_stream(device_index);

  static constexpr int THREAD_COUNT = 256;
  static constexpr int NUM_WARPS = THREAD_COUNT / WARP_SIZE;

  const cudaDeviceProp* prop = get_device_prop();
  const int64_t max_blocks_per_sm =
      std::max<int64_t>(1, prop->maxThreadsPerMultiProcessor / THREAD_COUNT);
  const int64_t max_blocks_needed =
      div_ceil<int64_t>(E * T * num_groups, NUM_WARPS);
  const int64_t grid_blocks = std::min<int64_t>(
      std::max<int64_t>(1, max_blocks_needed),
      static_cast<int64_t>(prop->multiProcessorCount) * max_blocks_per_sm);

  const size_t smem_bytes = static_cast<size_t>(E + 1) * sizeof(int32_t);
  const bool contiguous_h =
      stride_i_h == 1 && stride_yq_h == 1 &&
      ((stride_i_e | stride_i_t | stride_yq_e | stride_yq_t) & 3) == 0 &&
      (reinterpret_cast<uintptr_t>(input.const_data_ptr()) & 7) == 0 &&
      (reinterpret_cast<uintptr_t>(y_q.mutable_data_ptr()) & 3) == 0;

  #define LAUNCH_FLAT_KERNEL(scale_t, STRIDE_YS_E, STRIDE_YS_T, STRIDE_YS_G,   \
                             STRIDE_YS_P, CEIL_UE8M0)                          \
    do {                                                                       \
      dim3 grid(static_cast<unsigned int>(grid_blocks));                       \
      dim3 block(THREAD_COUNT);                                                \
      VLLM_STABLE_DISPATCH_BOOL(clamp_limit.has_value(), USE_CLAMP, [&] {      \
        VLLM_STABLE_DISPATCH_BOOL(contiguous_h, CONTIGUOUS_H, [&] {            \
          VLLM_STABLE_DISPATCH_FP8_TYPES(                                      \
              y_q.scalar_type(), "silu_mul_fp8_quant_deep_gemm_kernel", [&] {  \
                auto* kernel_ptr =                                             \
                    &vllm::silu_mul_fp8_quant_deep_gemm_kernel<                \
                        fp8_t, scale_t, THREAD_COUNT, Idx_t, CEIL_UE8M0,       \
                        USE_CLAMP, CONTIGUOUS_H, GROUP_SIZE>;                  \
                if (smem_bytes > 48 * 1024) {                                  \
                  static std::atomic<size_t> configured_smem[64]{};            \
                  if (device_index >= 0 && device_index < 64) {                \
                    size_t prev = configured_smem[device_index].load(          \
                        std::memory_order_relaxed);                            \
                    if (smem_bytes > prev) {                                   \
                      VLLM_DevFuncAttribute_SET_MaxDynamicSharedMemorySize(    \
                          kernel_ptr, static_cast<int>(smem_bytes));           \
                      while (                                                  \
                          smem_bytes > prev &&                                 \
                          !configured_smem[device_index]                       \
                               .compare_exchange_weak(                         \
                                   prev, smem_bytes,                           \
                                   std::memory_order_relaxed)) {               \
                      }                                                        \
                    }                                                          \
                  } else {                                                     \
                    VLLM_DevFuncAttribute_SET_MaxDynamicSharedMemorySize(      \
                        kernel_ptr, static_cast<int>(smem_bytes));             \
                  }                                                            \
                }                                                              \
                kernel_ptr<<<grid, block, smem_bytes, stream>>>(               \
                    reinterpret_cast<const __nv_bfloat16*>(                    \
                        input.const_data_ptr()),                               \
                    y_q.mutable_data_ptr<fp8_t>(),                             \
                    reinterpret_cast<scale_t*>(y_s.mutable_data_ptr()),        \
                    reinterpret_cast<const int32_t*>(                          \
                        tokens_per_expert.const_data_ptr()),                   \
                    E, T, H, stride_i_e, stride_i_t, stride_i_h, stride_yq_e,  \
                    stride_yq_t, stride_yq_h, STRIDE_YS_E, STRIDE_YS_T,        \
                    STRIDE_YS_G, STRIDE_YS_P, stride_counts_e,                 \
                    static_cast<float>(clamp_limit.value_or(0.0)));            \
              });                                                              \
        });                                                                    \
      });                                                                      \
    } while (0)

  Idx_t stride_ys_e = y_s.stride(0);
  Idx_t stride_ys_t = y_s.stride(1);
  Idx_t stride_ys_g = y_s.stride(2);
  Idx_t stride_ys_p = 0;
  if (!cast_scale_ue8m0) {
    STD_TORCH_CHECK(!is_packed_ue8m0);
    LAUNCH_FLAT_KERNEL(float, stride_ys_e, stride_ys_t, stride_ys_g,
                       stride_ys_p, false);
    return;
  }

  if (!is_packed_ue8m0) {
    // UE8M0 but not packed
    LAUNCH_FLAT_KERNEL(float, stride_ys_e, stride_ys_t, stride_ys_g,
                       stride_ys_p, true);
    return;
  }

  STD_TORCH_CHECK(cast_scale_ue8m0 && is_packed_ue8m0);
  STD_TORCH_CHECK(y_s.scalar_type() == torch::headeronly::ScalarType::Int);

  // Int32 packed ue8m0 scales tensor: view as uint8 bytes with packing stride
  // along dim 2 and token stride along dim 1.
  stride_ys_e *= sizeof(int32_t);
  stride_ys_p = y_s.stride(2) * sizeof(int32_t);
  stride_ys_t = y_s.stride(1) * sizeof(int32_t);
  stride_ys_g = 1;

  LAUNCH_FLAT_KERNEL(uint8_t, stride_ys_e, stride_ys_t, stride_ys_g,
                     stride_ys_p, true);
  #undef LAUNCH_FLAT_KERNEL

#endif
}
