// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// SM12x single-kernel fused inverse-RoPE + grouped MXFP8 wo_a projection for
// DeepSeek-V4 / V4.1 small-batch decode.
//
// At decode batch sizes (T <= 2..4), launching three separate kernels
// (quantize_wo_a_input_inv_rope_mxfp8 + b12x L-grouped MMA + permute/copy) is
// dominated by kernel-launch + intermediate activation quantization/transpose
// overhead while the MXFP8 wo_a weight rows stream once from DRAM/L2.
//
// This kernel reads PackedB12xMxfp8BmmWeight.{values_grd, scale_rows} directly
// in place (zero duplicate VRAM), applies GPT-J inverse RoPE in FP32 registers
// on the 64-dim RoPE tail of each 512-dim head, accumulates against dequantized
// E4M3x32 UE8M0 blocks across all 8 heads of each group, and writes contiguous
// [T, G, out_per_group] BF16 outputs directly with Programmatic Dependent
// Launch (PDL).

#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>

#include "core/registration.h"
#include "torch_utils.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace vllm {
namespace dsv41_wo_a_sm120 {

using torch::headeronly::ScalarType;
using torch::stable::Tensor;

constexpr int kRowsPerCta = 4;
constexpr int kBlockThreads = kRowsPerCta * 32;  // 128
constexpr int kHeadsPerGroup = 8;
constexpr int kNopeDim = 448;
constexpr int kRopeDim = 64;
constexpr int kHalfRope = 32;
constexpr int kHeadDim = kNopeDim + kRopeDim;       // 512
constexpr int kGroupK = kHeadsPerGroup * kHeadDim;  // 4096
constexpr int kMxfp8BlockSize = 32;
constexpr int kScaleBlocksPerGroup = kGroupK / kMxfp8BlockSize;  // 128

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
#endif
}

__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <typename Kernel, typename... Args>
inline void launch_pdl(Kernel kernel, dim3 grid, dim3 block,
                       cudaStream_t stream, Args... args) {
  cudaLaunchConfig_t config = {};
  config.gridDim = grid;
  config.blockDim = block;
  config.dynamicSmemBytes = 0;
  config.stream = stream;
  cudaLaunchAttribute attr = {};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  config.attrs = &attr;
  config.numAttrs = 1;
  cudaError_t err = cudaLaunchKernelEx(&config, kernel, args...);
  STD_TORCH_CHECK(err == cudaSuccess,
                  "dsv41_fused_inv_rope_wo_a_sm120 launch failed: ",
                  cudaGetErrorString(err));
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
__device__ __forceinline__ void unpack_e4m3x4(uint32_t w_packed4,
                                              float (&wf)[4]) {
  uint16_t lo16 = static_cast<uint16_t>(w_packed4 & 0xFFFFu);
  uint16_t hi16 = static_cast<uint16_t>(w_packed4 >> 16);
  __half2_raw h_lo_r = __nv_cvt_fp8x2_to_halfraw2(lo16, __NV_E4M3);
  __half2_raw h_hi_r = __nv_cvt_fp8x2_to_halfraw2(hi16, __NV_E4M3);
  float2 f_lo = __half22float2(*reinterpret_cast<const __half2*>(&h_lo_r));
  float2 f_hi = __half22float2(*reinterpret_cast<const __half2*>(&h_hi_r));
  wf[0] = f_lo.x;
  wf[1] = f_lo.y;
  wf[2] = f_hi.x;
  wf[3] = f_hi.y;
}

__device__ __forceinline__ float dot_bf16x4_plain(const float (&wf)[4],
                                                  uint2 xb4) {
  const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&xb4);
  float2 f0 = __bfloat1622float2(b2[0]);
  float2 f1 = __bfloat1622float2(b2[1]);
  float s = wf[0] * f0.x;
  s = fmaf(wf[1], f0.y, s);
  s = fmaf(wf[2], f1.x, s);
  s = fmaf(wf[3], f1.y, s);
  return s;
}

__device__ __forceinline__ float dot_bf16x4_inv_rope(const float (&wf)[4],
                                                     uint2 xb4, float2 cos2,
                                                     float2 sin2) {
  const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&xb4);
  float2 p0 = __bfloat1622float2(b2[0]);
  float2 p1 = __bfloat1622float2(b2[1]);
  float re0 = fmaf(p0.x, cos2.x, p0.y * sin2.x);
  float ro0 = fmaf(p0.y, cos2.x, -p0.x * sin2.x);
  float re1 = fmaf(p1.x, cos2.y, p1.y * sin2.y);
  float ro1 = fmaf(p1.y, cos2.y, -p1.x * sin2.y);
  float s = wf[0] * re0;
  s = fmaf(wf[1], ro0, s);
  s = fmaf(wf[2], re1, s);
  s = fmaf(wf[3], ro1, s);
  return s;
}

__device__ __forceinline__ int64_t read_position(const void* positions,
                                                 int64_t pos_stride,
                                                 bool pos_is_i64, int idx) {
  if (pos_is_i64) {
    return __ldg(static_cast<const int64_t*>(positions) + idx * pos_stride);
  }
  return static_cast<int64_t>(
      __ldg(static_cast<const int32_t*>(positions) + idx * pos_stride));
}

__device__ __forceinline__ float4 read_cs_float4(const void* cos_sin_cache,
                                                 int64_t cs_stride_pos,
                                                 bool cs_is_bf16, int64_t pos,
                                                 int col4) {
  if (!cs_is_bf16) {
    const float* row =
        static_cast<const float*>(cos_sin_cache) + pos * cs_stride_pos + col4;
    if ((reinterpret_cast<uintptr_t>(row) & 15u) == 0) {
      return __ldg(reinterpret_cast<const float4*>(row));
    }
    return make_float4(__ldg(&row[0]), __ldg(&row[1]), __ldg(&row[2]),
                       __ldg(&row[3]));
  }
  const __nv_bfloat16* row = static_cast<const __nv_bfloat16*>(cos_sin_cache) +
                             pos * cs_stride_pos + col4;
  if ((reinterpret_cast<uintptr_t>(row) & 7u) == 0) {
    uint2 raw = __ldg(reinterpret_cast<const uint2*>(row));
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float2 f0 = __bfloat1622float2(b2[0]);
    float2 f1 = __bfloat1622float2(b2[1]);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
  }
  return make_float4(
      __bfloat162float(__ldg(&row[0])), __bfloat162float(__ldg(&row[1])),
      __bfloat162float(__ldg(&row[2])), __bfloat162float(__ldg(&row[3])));
}

__device__ __forceinline__ void load_bf16x16(const __nv_bfloat16* oh,
                                             uint4& x_lo8, uint4& x_hi8) {
  if ((reinterpret_cast<uintptr_t>(oh) & 15u) == 0) {
    x_lo8 = __ldg(reinterpret_cast<const uint4*>(oh));
    x_hi8 = __ldg(reinterpret_cast<const uint4*>(oh + 8));
    return;
  }
  uint16_t tmp[16];
  const uint16_t* src = reinterpret_cast<const uint16_t*>(oh);
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    tmp[i] = __ldg(&src[i]);
  }
  const uint4* u4 = reinterpret_cast<const uint4*>(tmp);
  x_lo8 = u4[0];
  x_hi8 = u4[1];
}
#endif

// 0-SMEM, 0-barrier 8-CTA/SM specialized register path for T == 1 across
// arbitrary groups & out_per_group.
template <int T_DEC>
__global__
__launch_bounds__(kBlockThreads, 8) void fused_inv_rope_wo_a_small_kernel(
    const __nv_bfloat16* __restrict__ o, int64_t o_stride_t, int64_t o_stride_h,
    const void* __restrict__ positions, int64_t pos_stride, bool pos_is_i64,
    const void* __restrict__ cos_sin_cache, int64_t cs_stride_pos,
    bool cs_is_bf16, const uint8_t* __restrict__ w_q,
    const uint8_t* __restrict__ w_s, __nv_bfloat16* __restrict__ z,
    int32_t n_groups, int32_t out_per_group) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int r_in_group = blockIdx.x * kRowsPerCta + warp_id;
  if (r_in_group >= out_per_group) {
    pdl_wait();
    pdl_trigger();
    return;
  }

  const int g = blockIdx.y;
  const int out_col = g * out_per_group + r_in_group;
  const int out_cols = n_groups * out_per_group;
  const int lane_d = lane * 16;
  const bool is_rope_lane = (lane >= 28);
  const int pair_base = (lane - 28) * 8;

  const uint8_t* wq_row = w_q + static_cast<size_t>(out_col) * kGroupK;
  const uint8_t* ws_row =
      w_s + static_cast<size_t>(out_col) * kScaleBlocksPerGroup;

  // Prefetch head-0 static MXFP8 weight block BEFORE pdl_wait() so weight DRAM
  // streaming overlaps the upstream MLA decode kernel tail.
  uint32_t sb0_even = 0u;
  if ((lane & 1) == 0) {
    sb0_even = static_cast<uint32_t>(__ldg(&ws_row[lane >> 1]));
  }
  const uint4 w16_0 = __ldg(reinterpret_cast<const uint4*>(wq_row + lane_d));

  pdl_wait();

  float4 c_lo[T_DEC], c_hi[T_DEC], s_lo[T_DEC], s_hi[T_DEC];
  #pragma unroll
  for (int t = 0; t < T_DEC; ++t) {
    c_lo[t] = make_float4(1.f, 1.f, 1.f, 1.f);
    c_hi[t] = make_float4(1.f, 1.f, 1.f, 1.f);
    s_lo[t] = make_float4(0.f, 0.f, 0.f, 0.f);
    s_hi[t] = make_float4(0.f, 0.f, 0.f, 0.f);
    if (is_rope_lane) {
      const int64_t pos = read_position(positions, pos_stride, pos_is_i64, t);
      c_lo[t] = read_cs_float4(cos_sin_cache, cs_stride_pos, cs_is_bf16, pos,
                               pair_base);
      c_hi[t] = read_cs_float4(cos_sin_cache, cs_stride_pos, cs_is_bf16, pos,
                               pair_base + 4);
      s_lo[t] = read_cs_float4(cos_sin_cache, cs_stride_pos, cs_is_bf16, pos,
                               kHalfRope + pair_base);
      s_hi[t] = read_cs_float4(cos_sin_cache, cs_stride_pos, cs_is_bf16, pos,
                               kHalfRope + pair_base + 4);
    }
  }

  float acc[T_DEC];
  #pragma unroll
  for (int t = 0; t < T_DEC; ++t) {
    acc[t] = 0.0f;
  }

  #pragma unroll
  for (int h_sub = 0; h_sub < kHeadsPerGroup; ++h_sub) {
    const int k_chunk = h_sub * kHeadDim;
    const int head_idx = g * kHeadsPerGroup + h_sub;

    uint32_t sb_even = sb0_even;
    uint4 w16 = w16_0;
    if (h_sub > 0) {
      if ((lane & 1) == 0) {
        sb_even =
            static_cast<uint32_t>(__ldg(&ws_row[(k_chunk >> 5) + (lane >> 1)]));
      }
      w16 = __ldg(reinterpret_cast<const uint4*>(wq_row + k_chunk + lane_d));
    }
    const uint32_t sb = __shfl_sync(0xffffffffu, sb_even, lane & ~1);
    const float w_scale =
        (sb == 0u) ? __uint_as_float(0x00400000u) : __uint_as_float(sb << 23);

    float wf0[4], wf1[4], wf2[4], wf3[4];
    unpack_e4m3x4(w16.x, wf0);
    unpack_e4m3x4(w16.y, wf1);
    unpack_e4m3x4(w16.z, wf2);
    unpack_e4m3x4(w16.w, wf3);

  #pragma unroll
    for (int t = 0; t < T_DEC; ++t) {
      const __nv_bfloat16* oh = o + static_cast<size_t>(t) * o_stride_t +
                                static_cast<size_t>(head_idx) * o_stride_h +
                                lane_d;
      uint4 x_lo8, x_hi8;
      load_bf16x16(oh, x_lo8, x_hi8);

      float bdot;
      if (!is_rope_lane) {
        bdot = dot_bf16x4_plain(wf0, make_uint2(x_lo8.x, x_lo8.y)) +
               dot_bf16x4_plain(wf1, make_uint2(x_lo8.z, x_lo8.w)) +
               dot_bf16x4_plain(wf2, make_uint2(x_hi8.x, x_hi8.y)) +
               dot_bf16x4_plain(wf3, make_uint2(x_hi8.z, x_hi8.w));
      } else {
        bdot = dot_bf16x4_inv_rope(wf0, make_uint2(x_lo8.x, x_lo8.y),
                                   make_float2(c_lo[t].x, c_lo[t].y),
                                   make_float2(s_lo[t].x, s_lo[t].y)) +
               dot_bf16x4_inv_rope(wf1, make_uint2(x_lo8.z, x_lo8.w),
                                   make_float2(c_lo[t].z, c_lo[t].w),
                                   make_float2(s_lo[t].z, s_lo[t].w)) +
               dot_bf16x4_inv_rope(wf2, make_uint2(x_hi8.x, x_hi8.y),
                                   make_float2(c_hi[t].x, c_hi[t].y),
                                   make_float2(s_hi[t].x, s_hi[t].y)) +
               dot_bf16x4_inv_rope(wf3, make_uint2(x_hi8.z, x_hi8.w),
                                   make_float2(c_hi[t].z, c_hi[t].w),
                                   make_float2(s_hi[t].z, s_hi[t].w));
      }
      acc[t] = fmaf(bdot, w_scale, acc[t]);
    }
  }

  #pragma unroll
  for (int t = 0; t < T_DEC; ++t) {
    float v = acc[t];
  #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    if (lane == 0) {
      z[static_cast<size_t>(t) * out_cols + out_col] = __float2bfloat16_rn(v);
    }
  }
  pdl_trigger();
#endif
}

template <int T_CUR>
__global__
__launch_bounds__(kBlockThreads, 8) void fused_inv_rope_wo_a_v2_kernel(
    const __nv_bfloat16* __restrict__ o, int64_t o_stride_t, int64_t o_stride_h,
    const void* __restrict__ positions, int64_t pos_stride, bool pos_is_i64,
    const void* __restrict__ cos_sin_cache, int64_t cs_stride_pos,
    bool cs_is_bf16, const uint8_t* __restrict__ w_q,
    const uint8_t* __restrict__ w_s, __nv_bfloat16* __restrict__ z, int32_t T,
    int32_t n_groups, int32_t out_per_group) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  __shared__ float smem_cs[T_CUR][kRopeDim];

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int cta_r = blockIdx.x;
  const int g = blockIdx.y;
  const int t_base = blockIdx.z * T_CUR;
  const int out_cols = n_groups * out_per_group;

  pdl_wait();

  for (int idx4 = tid; idx4 < T_CUR * (kRopeDim / 4); idx4 += kBlockThreads) {
    const int t = idx4 >> 4;
    const int c4 = (idx4 & 15) * 4;
    float4 v = make_float4(1.f, 1.f, 1.f, 1.f);
    if ((t_base + t) < T) {
      const int64_t pos =
          read_position(positions, pos_stride, pos_is_i64, t_base + t);
      v = read_cs_float4(cos_sin_cache, cs_stride_pos, cs_is_bf16, pos, c4);
    }
    *reinterpret_cast<float4*>(&smem_cs[t][c4]) = v;
  }
  __syncthreads();

  const int r_in_group = cta_r * kRowsPerCta + warp_id;
  if (r_in_group >= out_per_group) {
    pdl_trigger();
    return;
  }

  const int out_col = g * out_per_group + r_in_group;
  const int lane_d = lane * 16;
  const bool is_rope_lane = (lane >= 28);
  const int pair_base = (lane - 28) * 8;

  float acc[T_CUR];
  #pragma unroll
  for (int t = 0; t < T_CUR; ++t) {
    acc[t] = 0.0f;
  }

  const uint8_t* wq_row = w_q + static_cast<size_t>(out_col) * kGroupK;
  const uint8_t* ws_row =
      w_s + static_cast<size_t>(out_col) * kScaleBlocksPerGroup;

  for (int h_sub = 0; h_sub < kHeadsPerGroup; ++h_sub) {
    const int k_chunk = h_sub * kHeadDim;
    const int head_idx = g * kHeadsPerGroup + h_sub;

    uint32_t sb_even = 0u;
    if ((lane & 1) == 0) {
      sb_even =
          static_cast<uint32_t>(__ldg(&ws_row[(k_chunk >> 5) + (lane >> 1)]));
    }
    const uint32_t sb = __shfl_sync(0xffffffffu, sb_even, lane & ~1);
    const float w_scale =
        (sb == 0u) ? __uint_as_float(0x00400000u) : __uint_as_float(sb << 23);

    const uint4 w16 =
        __ldg(reinterpret_cast<const uint4*>(wq_row + k_chunk + lane_d));
    float wf0[4], wf1[4], wf2[4], wf3[4];
    unpack_e4m3x4(w16.x, wf0);
    unpack_e4m3x4(w16.y, wf1);
    unpack_e4m3x4(w16.z, wf2);
    unpack_e4m3x4(w16.w, wf3);

  #pragma unroll
    for (int t = 0; t < T_CUR; ++t) {
      if ((t_base + t) < T) {
        const __nv_bfloat16* oh =
            o + static_cast<size_t>(t_base + t) * o_stride_t +
            static_cast<size_t>(head_idx) * o_stride_h + lane_d;
        uint4 x_lo8, x_hi8;
        load_bf16x16(oh, x_lo8, x_hi8);

        float bdot;
        if (!is_rope_lane) {
          bdot = dot_bf16x4_plain(wf0, make_uint2(x_lo8.x, x_lo8.y)) +
                 dot_bf16x4_plain(wf1, make_uint2(x_lo8.z, x_lo8.w)) +
                 dot_bf16x4_plain(wf2, make_uint2(x_hi8.x, x_hi8.y)) +
                 dot_bf16x4_plain(wf3, make_uint2(x_hi8.z, x_hi8.w));
        } else {
          const float4 c_lo =
              *reinterpret_cast<const float4*>(&smem_cs[t][pair_base]);
          const float4 c_hi =
              *reinterpret_cast<const float4*>(&smem_cs[t][pair_base + 4]);
          const float4 s_lo = *reinterpret_cast<const float4*>(
              &smem_cs[t][kHalfRope + pair_base]);
          const float4 s_hi = *reinterpret_cast<const float4*>(
              &smem_cs[t][kHalfRope + pair_base + 4]);
          bdot = dot_bf16x4_inv_rope(wf0, make_uint2(x_lo8.x, x_lo8.y),
                                     make_float2(c_lo.x, c_lo.y),
                                     make_float2(s_lo.x, s_lo.y)) +
                 dot_bf16x4_inv_rope(wf1, make_uint2(x_lo8.z, x_lo8.w),
                                     make_float2(c_lo.z, c_lo.w),
                                     make_float2(s_lo.z, s_lo.w)) +
                 dot_bf16x4_inv_rope(wf2, make_uint2(x_hi8.x, x_hi8.y),
                                     make_float2(c_hi.x, c_hi.y),
                                     make_float2(s_hi.x, s_hi.y)) +
                 dot_bf16x4_inv_rope(wf3, make_uint2(x_hi8.z, x_hi8.w),
                                     make_float2(c_hi.z, c_hi.w),
                                     make_float2(s_hi.z, s_hi.w));
        }
        acc[t] = fmaf(bdot, w_scale, acc[t]);
      }
    }
  }

  #pragma unroll
  for (int t = 0; t < T_CUR; ++t) {
    float v = acc[t];
  #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    if (lane == 0 && (t_base + t) < T) {
      z[static_cast<size_t>(t_base + t) * out_cols + out_col] =
          __float2bfloat16_rn(v);
    }
  }
  pdl_trigger();
#endif
}

Tensor dsv41_fused_inv_rope_wo_a_sm120(const Tensor& o, const Tensor& positions,
                                       const Tensor& cos_sin_cache,
                                       const Tensor& values_grd,
                                       const Tensor& scale_rows,
                                       int64_t heads_per_group,
                                       int64_t nope_dim, int64_t rope_dim) {
  STD_TORCH_CHECK(o.is_cuda(), "o must be on CUDA");
  STD_TORCH_CHECK(heads_per_group == kHeadsPerGroup && nope_dim == kNopeDim &&
                      rope_dim == kRopeDim,
                  "dsv41_fused_inv_rope_wo_a_sm120 requires "
                  "(heads_per_group, nope_dim, rope_dim) == (8, 448, 64)");
  STD_TORCH_CHECK(values_grd.is_cuda() && values_grd.dim() == 3 &&
                      values_grd.is_contiguous() &&
                      values_grd.scalar_type() == ScalarType::Float8_e4m3fn &&
                      values_grd.size(2) == kGroupK,
                  "values_grd must be contiguous [G, R, 4096] float8_e4m3fn");
  const int64_t groups = values_grd.size(0);
  const int64_t out_per_group = values_grd.size(1);
  STD_TORCH_CHECK(groups > 0 && out_per_group > 0,
                  "groups and out_per_group must be positive");
  STD_TORCH_CHECK(
      scale_rows.is_cuda() && scale_rows.dim() == 3 &&
          scale_rows.is_contiguous() && scale_rows.element_size() == 1 &&
          scale_rows.size(0) == groups && scale_rows.size(1) == out_per_group &&
          scale_rows.size(2) == kScaleBlocksPerGroup,
      "scale_rows must be contiguous [G, R, 128] 1-byte UE8M0");

  STD_TORCH_CHECK(o.dim() == 3 && o.scalar_type() == ScalarType::BFloat16 &&
                      o.size(1) == groups * kHeadsPerGroup &&
                      o.size(2) == kHeadDim &&
                      (o.size(0) == 0 || o.stride(2) == 1),
                  "o must be [T, G*8, 512] BFloat16 with unit last stride");
  const int64_t num_tokens = o.size(0);

  const auto pos_dtype = positions.scalar_type();
  STD_TORCH_CHECK(
      positions.is_cuda() && positions.dim() == 1 &&
          positions.size(0) == num_tokens &&
          (pos_dtype == ScalarType::Long || pos_dtype == ScalarType::Int),
      "positions must be 1D CUDA int64 or int32 of length T");
  const bool pos_is_i64 = (pos_dtype == ScalarType::Long);

  const auto cs_dtype = cos_sin_cache.scalar_type();
  STD_TORCH_CHECK(
      cos_sin_cache.is_cuda() && cos_sin_cache.dim() == 2 &&
          cos_sin_cache.size(1) == kRopeDim && cos_sin_cache.stride(1) == 1 &&
          (cs_dtype == ScalarType::Float || cs_dtype == ScalarType::BFloat16),
      "cos_sin_cache must be 2D CUDA [max_pos, 64] float32 or bfloat16");
  const bool cs_is_bf16 = (cs_dtype == ScalarType::BFloat16);

  Tensor z = torch::stable::new_empty(o, {num_tokens, groups, out_per_group},
                                      ScalarType::BFloat16);
  if (num_tokens == 0) {
    return z;
  }

  const auto dev_idx = o.get_device_index();
  const torch::stable::accelerator::DeviceGuard device_guard(dev_idx);
  const cudaStream_t stream = get_current_cuda_stream(dev_idx);

  const auto* o_ptr = reinterpret_cast<const __nv_bfloat16*>(o.data_ptr());
  const void* pos_ptr = positions.data_ptr();
  const void* cs_ptr = cos_sin_cache.data_ptr();
  const auto* wq_ptr = reinterpret_cast<const uint8_t*>(values_grd.data_ptr());
  const auto* ws_ptr = reinterpret_cast<const uint8_t*>(scale_rows.data_ptr());
  auto* z_ptr = reinterpret_cast<__nv_bfloat16*>(z.mutable_data_ptr());

  const int32_t T32 = static_cast<int32_t>(num_tokens);
  const int32_t G32 = static_cast<int32_t>(groups);
  const int32_t R32 = static_cast<int32_t>(out_per_group);
  const int32_t row_ctas = (R32 + kRowsPerCta - 1) / kRowsPerCta;
  const int64_t o_stride_t = o.stride(0);
  const int64_t o_stride_h = o.stride(1);
  const int64_t pos_stride = positions.stride(0);
  const int64_t cs_stride_pos = cos_sin_cache.stride(0);

  if (T32 == 1) {
    launch_pdl(fused_inv_rope_wo_a_small_kernel<1>, dim3(row_ctas, G32, 1),
               dim3(kBlockThreads), stream, o_ptr, o_stride_t, o_stride_h,
               pos_ptr, pos_stride, pos_is_i64, cs_ptr, cs_stride_pos,
               cs_is_bf16, wq_ptr, ws_ptr, z_ptr, G32, R32);
  } else if (T32 == 2) {
    launch_pdl(fused_inv_rope_wo_a_v2_kernel<2>, dim3(row_ctas, G32, 1),
               dim3(kBlockThreads), stream, o_ptr, o_stride_t, o_stride_h,
               pos_ptr, pos_stride, pos_is_i64, cs_ptr, cs_stride_pos,
               cs_is_bf16, wq_ptr, ws_ptr, z_ptr, T32, G32, R32);
  } else if (T32 <= 4) {
    launch_pdl(fused_inv_rope_wo_a_v2_kernel<4>, dim3(row_ctas, G32, 1),
               dim3(kBlockThreads), stream, o_ptr, o_stride_t, o_stride_h,
               pos_ptr, pos_stride, pos_is_i64, cs_ptr, cs_stride_pos,
               cs_is_bf16, wq_ptr, ws_ptr, z_ptr, T32, G32, R32);
  } else if (T32 <= 6) {
    launch_pdl(fused_inv_rope_wo_a_v2_kernel<6>, dim3(row_ctas, G32, 1),
               dim3(kBlockThreads), stream, o_ptr, o_stride_t, o_stride_h,
               pos_ptr, pos_stride, pos_is_i64, cs_ptr, cs_stride_pos,
               cs_is_bf16, wq_ptr, ws_ptr, z_ptr, T32, G32, R32);
  } else {
    constexpr int kTileT = 8;
    launch_pdl(fused_inv_rope_wo_a_v2_kernel<kTileT>,
               dim3(row_ctas, G32, (T32 + kTileT - 1) / kTileT),
               dim3(kBlockThreads), stream, o_ptr, o_stride_t, o_stride_h,
               pos_ptr, pos_stride, pos_is_i64, cs_ptr, cs_stride_pos,
               cs_is_bf16, wq_ptr, ws_ptr, z_ptr, T32, G32, R32);
  }
  return z;
}

}  // namespace dsv41_wo_a_sm120
}  // namespace vllm

STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, m) {
  m.impl("dsv41_fused_inv_rope_wo_a_sm120",
         TORCH_BOX(&vllm::dsv41_wo_a_sm120::dsv41_fused_inv_rope_wo_a_sm120));
}
