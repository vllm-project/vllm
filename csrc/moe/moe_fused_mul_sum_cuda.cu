// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Vectorized 128-bit CUDA kernel for contiguous BF16 top_k=8 moe_fused_mul_sum
// (FP32 accumulation, optional PDL on SM90+).

#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>

#include "../torch_utils.h"
#include "moe_ops.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <climits>
#include <cstdint>
#include <optional>
#include <type_traits>

namespace {

inline void check_cuda_err(cudaError_t err, const char* msg) {
  STD_TORCH_CHECK(err == cudaSuccess, msg, ": ", cudaGetErrorString(err));
}

__device__ __forceinline__ void accum_u4_bf16(float (&acc)[8], uint4 v,
                                              float w) {
  float2 f0 =
      __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
  float2 f1 =
      __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
  float2 f2 =
      __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
  float2 f3 =
      __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
  acc[0] = fmaf(f0.x, w, acc[0]);
  acc[1] = fmaf(f0.y, w, acc[1]);
  acc[2] = fmaf(f1.x, w, acc[2]);
  acc[3] = fmaf(f1.y, w, acc[3]);
  acc[4] = fmaf(f2.x, w, acc[4]);
  acc[5] = fmaf(f2.y, w, acc[5]);
  acc[6] = fmaf(f3.x, w, acc[6]);
  acc[7] = fmaf(f3.y, w, acc[7]);
}

__device__ __forceinline__ uint4 pack_f32_8_to_bf16_u4(const float (&acc)[8]) {
  __nv_bfloat162 b0 = __floats2bfloat162_rn(acc[0], acc[1]);
  __nv_bfloat162 b1 = __floats2bfloat162_rn(acc[2], acc[3]);
  __nv_bfloat162 b2 = __floats2bfloat162_rn(acc[4], acc[5]);
  __nv_bfloat162 b3 = __floats2bfloat162_rn(acc[6], acc[7]);
  uint4 r;
  r.x = *reinterpret_cast<const uint32_t*>(&b0);
  r.y = *reinterpret_cast<const uint32_t*>(&b1);
  r.z = *reinterpret_cast<const uint32_t*>(&b2);
  r.w = *reinterpret_cast<const uint32_t*>(&b3);
  return r;
}

template <bool kStreamLoad>
__device__ __forceinline__ uint4 load_u4(const uint4* ptr) {
  if constexpr (kStreamLoad) {
    return __ldcs(ptr);
  } else {
    return __ldg(ptr);
  }
}

template <typename IdT, typename WtT, bool kHasIds, bool kHasEmap,
          bool kHasValid, bool kStreamLoad, bool kPdl>
__global__ void __launch_bounds__(256, 4) moe_fused_mul_sum_k8_kernel(
    const uint4* __restrict__ inputs, const WtT* __restrict__ topk_weights,
    uint4* __restrict__ outputs, const IdT* __restrict__ topk_ids,
    const int32_t* __restrict__ expert_map, int64_t expert_map_len,
    const int32_t* __restrict__ num_valid_tokens, int H_vec) {
  const int m = static_cast<int>(blockIdx.x);
  const int col = static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.x) +
                  static_cast<int>(threadIdx.x);
  if (col >= H_vec) {
    return;
  }

  if constexpr (kPdl) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
  }

  if constexpr (kHasValid) {
    if (m >= __ldg(num_valid_tokens)) {
      return;
    }
  }

  uint32_t take_mask = 0xFFu;
  if constexpr (kHasIds) {
    const IdT* id_row = topk_ids + static_cast<int64_t>(m) * 8;
    take_mask = 0u;
    bool all_pad = true;
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      IdT id_v = __ldg(id_row + n);
      bool valid_id = (id_v >= 0);
      if (valid_id) {
        all_pad = false;
      }
      bool ok = valid_id;
      if constexpr (kHasEmap) {
        if (ok) {
          // Treat out-of-range expert ids as non-local.
          ok = (static_cast<int64_t>(id_v) < expert_map_len) &&
               (__ldg(expert_map + static_cast<int64_t>(id_v)) >= 0);
        }
      }
      if (ok) {
        take_mask |= (1u << n);
      }
    }
    if (all_pad) {
      return;
    }
    if (take_mask == 0u) {
      if constexpr (kPdl) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
      }
      outputs[static_cast<int64_t>(m) * H_vec + col] =
          make_uint4(0u, 0u, 0u, 0u);
      return;
    }
  }

  const WtT* w_row = topk_weights + static_cast<int64_t>(m) * 8;
  float w[8];
  if constexpr (std::is_same_v<WtT, float>) {
    float4 w0 = __ldg(reinterpret_cast<const float4*>(w_row));
    float4 w1 = __ldg(reinterpret_cast<const float4*>(w_row + 4));
    w[0] = w0.x;
    w[1] = w0.y;
    w[2] = w0.z;
    w[3] = w0.w;
    w[4] = w1.x;
    w[5] = w1.y;
    w[6] = w1.z;
    w[7] = w1.w;
  } else if constexpr (std::is_same_v<WtT, __nv_bfloat16>) {
    uint4 wu = __ldg(reinterpret_cast<const uint4*>(w_row));
    float2 f0 =
        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.x));
    float2 f1 =
        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.y));
    float2 f2 =
        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.z));
    float2 f3 =
        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.w));
    w[0] = f0.x;
    w[1] = f0.y;
    w[2] = f1.x;
    w[3] = f1.y;
    w[4] = f2.x;
    w[5] = f2.y;
    w[6] = f3.x;
    w[7] = f3.y;
  } else {
    uint4 wu = __ldg(reinterpret_cast<const uint4*>(w_row));
    float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&wu.x));
    float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&wu.y));
    float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&wu.z));
    float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&wu.w));
    w[0] = f0.x;
    w[1] = f0.y;
    w[2] = f1.x;
    w[3] = f1.y;
    w[4] = f2.x;
    w[5] = f2.y;
    w[6] = f3.x;
    w[7] = f3.y;
  }

  const uint4* in_base = inputs + (static_cast<int64_t>(m) * 8) * H_vec + col;
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  if (take_mask == 0xFFu) {
    uint4 v0 = load_u4<kStreamLoad>(in_base + static_cast<int64_t>(0) * H_vec);
    uint4 v1 = load_u4<kStreamLoad>(in_base + static_cast<int64_t>(1) * H_vec);
    uint4 v2 = load_u4<kStreamLoad>(in_base + static_cast<int64_t>(2) * H_vec);
    uint4 v3 = load_u4<kStreamLoad>(in_base + static_cast<int64_t>(3) * H_vec);
    accum_u4_bf16(acc, v0, w[0]);
    accum_u4_bf16(acc, v1, w[1]);
    accum_u4_bf16(acc, v2, w[2]);
    accum_u4_bf16(acc, v3, w[3]);

    uint4 v4 = load_u4<kStreamLoad>(in_base + static_cast<int64_t>(4) * H_vec);
    uint4 v5 = load_u4<kStreamLoad>(in_base + static_cast<int64_t>(5) * H_vec);
    uint4 v6 = load_u4<kStreamLoad>(in_base + static_cast<int64_t>(6) * H_vec);
    uint4 v7 = load_u4<kStreamLoad>(in_base + static_cast<int64_t>(7) * H_vec);
    accum_u4_bf16(acc, v4, w[4]);
    accum_u4_bf16(acc, v5, w[5]);
    accum_u4_bf16(acc, v6, w[6]);
    accum_u4_bf16(acc, v7, w[7]);
  } else {
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      if ((take_mask >> n) & 1u) {
        uint4 vn =
            load_u4<kStreamLoad>(in_base + static_cast<int64_t>(n) * H_vec);
        accum_u4_bf16(acc, vn, w[n]);
      }
    }
  }

  if constexpr (kPdl) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
  }

  outputs[static_cast<int64_t>(m) * H_vec + col] = pack_f32_8_to_bf16_u4(acc);
}

template <typename IdT, typename WtT, bool kHasIds, bool kHasEmap,
          bool kHasValid, bool kStreamLoad>
void launch_typed(const uint4* inp, const WtT* wt, uint4* out, const IdT* ids,
                  const int32_t* emap, int64_t emap_len, const int32_t* nvalid,
                  int M, int H_vec, int block_x, bool use_pdl,
                  cudaStream_t stream) {
  dim3 grid(static_cast<unsigned int>(M),
            static_cast<unsigned int>((H_vec + block_x - 1) / block_x), 1);
  dim3 block(static_cast<unsigned int>(block_x), 1, 1);

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
  if (use_pdl) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    check_cuda_err(
        cudaLaunchKernelEx(
            &cfg,
            moe_fused_mul_sum_k8_kernel<IdT, WtT, kHasIds, kHasEmap, kHasValid,
                                        kStreamLoad, true>,
            inp, wt, out, ids, emap, emap_len, nvalid, H_vec),
        "moe_fused_mul_sum_bf16_k8 PDL launch failed");
    return;
  }
#else
  (void)use_pdl;
#endif
  moe_fused_mul_sum_k8_kernel<IdT, WtT, kHasIds, kHasEmap, kHasValid,
                              kStreamLoad, false><<<grid, block, 0, stream>>>(
      inp, wt, out, ids, emap, emap_len, nvalid, H_vec);
  check_cuda_err(cudaGetLastError(), "moe_fused_mul_sum_bf16_k8 launch failed");
}

}  // namespace

void moe_fused_mul_sum_bf16_k8(
    const torch::stable::Tensor& inputs,
    const torch::stable::Tensor& topk_weights, torch::stable::Tensor& outputs,
    const std::optional<torch::stable::Tensor>& topk_ids,
    const std::optional<torch::stable::Tensor>& expert_map,
    const std::optional<torch::stable::Tensor>& num_valid_tokens,
    bool use_pdl) {
  using ScalarType = torch::headeronly::ScalarType;
  STD_TORCH_CHECK(inputs.is_cuda(), "inputs must be a CUDA tensor");
  const int32_t dev = inputs.get_device_index();
  const torch::stable::accelerator::DeviceGuard device_guard(dev);

  STD_TORCH_CHECK(
      inputs.dim() == 3 && inputs.is_contiguous(),
      "inputs must be contiguous 3D (num_tokens, top_k, hidden_size)");
  STD_TORCH_CHECK(inputs.scalar_type() == ScalarType::BFloat16,
                  "inputs must have dtype bfloat16");
  STD_TORCH_CHECK(inputs.size(1) == 8, "inputs top_k must be 8");
  STD_TORCH_CHECK(inputs.size(2) > 0 && (inputs.size(2) % 8 == 0),
                  "hidden_size must be positive and divisible by 8");
  STD_TORCH_CHECK(inputs.size(0) <= INT_MAX && (inputs.size(2) / 8) <= INT_MAX,
                  "tensor dimensions exceed 32-bit grid bounds");

  const int64_t num_tokens = inputs.size(0);
  const int64_t hidden_size = inputs.size(2);

  STD_TORCH_CHECK(
      topk_weights.is_cuda() && topk_weights.get_device_index() == dev &&
          topk_weights.dim() == 2 && topk_weights.size(0) == num_tokens &&
          topk_weights.size(1) == 8 && topk_weights.is_contiguous(),
      "topk_weights must be contiguous [num_tokens, 8] on same CUDA device");
  const auto wt_dt = topk_weights.scalar_type();
  STD_TORCH_CHECK(wt_dt == ScalarType::Float || wt_dt == ScalarType::BFloat16 ||
                      wt_dt == ScalarType::Half,
                  "topk_weights must be float32, bfloat16, or float16");

  STD_TORCH_CHECK(
      outputs.is_cuda() && outputs.get_device_index() == dev &&
          outputs.dim() == 2 && outputs.size(0) == num_tokens &&
          outputs.size(1) == hidden_size && outputs.is_contiguous() &&
          outputs.scalar_type() == ScalarType::BFloat16,
      "outputs must be contiguous bfloat16 [num_tokens, hidden_size]");

  const bool has_ids = topk_ids.has_value();
  const bool has_emap = expert_map.has_value();
  const bool has_valid = num_valid_tokens.has_value();
  STD_TORCH_CHECK(!has_emap || has_ids,
                  "topk_ids is required when expert_map is provided");

  if (has_ids) {
    STD_TORCH_CHECK(
        topk_ids->is_cuda() && topk_ids->get_device_index() == dev &&
            topk_ids->dim() == 2 && topk_ids->size(0) == num_tokens &&
            topk_ids->size(1) == 8 && topk_ids->is_contiguous() &&
            (topk_ids->scalar_type() == ScalarType::Int ||
             topk_ids->scalar_type() == ScalarType::Long),
        "topk_ids must be contiguous int32/int64 [num_tokens, 8]");
  }
  int64_t emap_len = 0;
  if (has_emap) {
    STD_TORCH_CHECK(expert_map->is_cuda() &&
                        expert_map->get_device_index() == dev &&
                        expert_map->dim() == 1 && expert_map->is_contiguous() &&
                        expert_map->scalar_type() == ScalarType::Int,
                    "expert_map must be contiguous 1D int32");
    emap_len = expert_map->numel();
  }
  if (has_valid) {
    STD_TORCH_CHECK(num_valid_tokens->is_cuda() &&
                        num_valid_tokens->get_device_index() == dev &&
                        num_valid_tokens->numel() == 1 &&
                        num_valid_tokens->is_contiguous() &&
                        num_valid_tokens->scalar_type() == ScalarType::Int,
                    "num_valid_tokens must be contiguous 1-element int32");
  }

  const int M = static_cast<int>(num_tokens);
  if (M <= 0) {
    return;
  }

  STD_TORCH_CHECK(
      reinterpret_cast<std::uintptr_t>(inputs.data_ptr()) % 16 == 0 &&
          reinterpret_cast<std::uintptr_t>(outputs.data_ptr()) % 16 == 0 &&
          reinterpret_cast<std::uintptr_t>(topk_weights.data_ptr()) % 16 == 0,
      "inputs, outputs, and topk_weights pointers must be 16-byte aligned");

  const cudaDeviceProp* props = get_device_prop();
  STD_TORCH_CHECK(props->major >= 8,
                  "moe_fused_mul_sum_bf16_k8 requires SM80+, got SM",
                  props->major, ".", props->minor);

  const int H_vec = static_cast<int>(hidden_size / 8);
  const int bx = (M < 128) ? 64 : ((M < 256) ? 128 : 256);
  const bool stream_load = (M >= 256);

  const bool pdl_enabled =
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
      use_pdl && (props->major >= 9);
#else
      false;
#endif

  const cudaStream_t stream = get_current_cuda_stream(dev);
  const uint4* inp = reinterpret_cast<const uint4*>(inputs.data_ptr());
  uint4* out = reinterpret_cast<uint4*>(outputs.data_ptr());
  const int32_t* emap_ptr =
      has_emap ? static_cast<const int32_t*>(expert_map->data_ptr()) : nullptr;
  const int32_t* nvalid_ptr =
      has_valid ? static_cast<const int32_t*>(num_valid_tokens->data_ptr())
                : nullptr;

  auto dispatch_wt = [&](auto id_tag, auto has_ids_c, auto has_emap_c,
                         auto has_valid_c, auto stream_c) {
    using IdT = decltype(id_tag);
    constexpr bool kHasIds = decltype(has_ids_c)::value;
    constexpr bool kHasEmap = decltype(has_emap_c)::value;
    constexpr bool kHasValid = decltype(has_valid_c)::value;
    constexpr bool kStream = decltype(stream_c)::value;

    const IdT* id_ptr = nullptr;
    if constexpr (kHasIds) {
      id_ptr = static_cast<const IdT*>(topk_ids->data_ptr());
    }
    if (wt_dt == ScalarType::Float) {
      launch_typed<IdT, float, kHasIds, kHasEmap, kHasValid, kStream>(
          inp, static_cast<const float*>(topk_weights.data_ptr()), out, id_ptr,
          emap_ptr, emap_len, nvalid_ptr, M, H_vec, bx, pdl_enabled, stream);
    } else if (wt_dt == ScalarType::BFloat16) {
      launch_typed<IdT, __nv_bfloat16, kHasIds, kHasEmap, kHasValid, kStream>(
          inp, reinterpret_cast<const __nv_bfloat16*>(topk_weights.data_ptr()),
          out, id_ptr, emap_ptr, emap_len, nvalid_ptr, M, H_vec, bx,
          pdl_enabled, stream);
    } else {
      launch_typed<IdT, __half, kHasIds, kHasEmap, kHasValid, kStream>(
          inp, reinterpret_cast<const __half*>(topk_weights.data_ptr()), out,
          id_ptr, emap_ptr, emap_len, nvalid_ptr, M, H_vec, bx, pdl_enabled,
          stream);
    }
  };

  auto dispatch_flags = [&](auto id_tag, auto stream_c) {
    if (!has_ids && !has_valid) {
      dispatch_wt(id_tag, std::false_type{}, std::false_type{},
                  std::false_type{}, stream_c);
    } else if (!has_ids && has_valid) {
      dispatch_wt(id_tag, std::false_type{}, std::false_type{},
                  std::true_type{}, stream_c);
    } else if (has_ids && !has_emap && !has_valid) {
      dispatch_wt(id_tag, std::true_type{}, std::false_type{},
                  std::false_type{}, stream_c);
    } else if (has_ids && has_emap && !has_valid) {
      dispatch_wt(id_tag, std::true_type{}, std::true_type{}, std::false_type{},
                  stream_c);
    } else if (has_ids && !has_emap && has_valid) {
      dispatch_wt(id_tag, std::true_type{}, std::false_type{}, std::true_type{},
                  stream_c);
    } else {
      dispatch_wt(id_tag, std::true_type{}, std::true_type{}, std::true_type{},
                  stream_c);
    }
  };

  const bool id64 = has_ids && (topk_ids->scalar_type() == ScalarType::Long);
  if (stream_load) {
    if (id64) {
      dispatch_flags(int64_t{}, std::true_type{});
    } else {
      dispatch_flags(int32_t{}, std::true_type{});
    }
  } else {
    if (id64) {
      dispatch_flags(int64_t{}, std::false_type{});
    } else {
      dispatch_flags(int32_t{}, std::false_type{});
    }
  }
}
