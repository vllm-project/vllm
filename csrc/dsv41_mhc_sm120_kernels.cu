// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// SM12x native fused shifted-mHC boundary (post + delayed pre + Sinkhorn +
// optional RMSNorm) for DeepSeek-V4.1.
//
// The SM90/SM100 CuTe DSL boundary (mhc_boundary.py) requires ~110 KiB shared
// memory per CTA at 2 CTAs/SM plus 8/16-CTA cluster DSMEM, exceeding SM120's
// 99 KiB/SM shared-memory ceiling and falling back to TileLang.
//
// This two-phase kernel uses <= 12 KiB shared memory per CTA (5-8 CTAs/SM),
// zero cluster DSMEM, 128-bit vectorized float4 weight prefetch before PDL
// synchronization, and single-wave 2-row-group slicing (160 CTAs at H=5120):
//   - Phase 1 (192 threads = 12 half-warps, SLICE_H=64): prefetches static
//     fn[24, 4*H] rows via float4 before cudaGridDependencySynchronize(),
//     applies BF16 post-mix + stream collapse, and projects 12 mix rows/CTA.
//   - Phase 2 (256 threads, 1 CTA/token): prefetches hc_scale, hc_base, and
//     norm_weight before cudaGridDependencySynchronize(), deterministically
//     reduces slice partials, runs warp-shuffle Sinkhorn, and writes BF16
//     RMSNorm outputs.

#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>

#include "core/registration.h"
#include "torch_utils.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <optional>
#include <tuple>

namespace vllm {
namespace dsv41_mhc_sm120 {

using torch::headeronly::ScalarType;
using torch::stable::Tensor;

constexpr int kHcMult = 4;
constexpr int kMixSize = kHcMult * (kHcMult + 2);  // 24
constexpr int kSliceH = 64;
constexpr int kPhase1Threads = 192;  // 12 half-warps (12 mix rows per CTA)
constexpr int kRowGroups = 2;        // 2 * 12 = 24 mix rows
constexpr int kTileT = 12;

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
                  "dsv41_mhc_shifted_post_pre_sm120 launch failed: ",
                  cudaGetErrorString(err));
}

__device__ __forceinline__ float fast_sigmoid(float v) {
  return 1.0f / (1.0f + expf(-v));
}

__device__ __forceinline__ float4 unpack_bf16x4(uint2 raw) {
  const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
  float2 f0 = __bfloat1622float2(b2[0]);
  float2 f1 = __bfloat1622float2(b2[1]);
  return make_float4(f0.x, f0.y, f1.x, f1.y);
}

__device__ __forceinline__ uint2 pack_bf16x4(float4 f) {
  uint2 out;
  __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&out);
  b2[0] = __floats2bfloat162_rn(f.x, f.y);
  b2[1] = __floats2bfloat162_rn(f.z, f.w);
  return out;
}

__device__ __forceinline__ float dot4(float4 a, float4 b) {
  float s = a.x * b.x;
  s = fmaf(a.y, b.y, s);
  s = fmaf(a.z, b.z, s);
  s = fmaf(a.w, b.w, s);
  return s;
}

template <int T_CUR>
__global__ __launch_bounds__(kPhase1Threads, 5) void mhc_phase1_slice64_kernel(
    const __nv_bfloat16* __restrict__ x, int64_t x_stride_t,
    const __nv_bfloat16* __restrict__ residual,
    const float* __restrict__ post_layer_mix,
    const float* __restrict__ comb_res_mix, const float* __restrict__ pre_mix,
    const float* __restrict__ fn, __nv_bfloat16* __restrict__ residual_out,
    __nv_bfloat16* __restrict__ scratch_collapsed,
    __nv_bfloat16* __restrict__ aux_out, float* __restrict__ scratch_mixes,
    float* __restrict__ scratch_sq, int32_t T, int32_t hidden_size) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int num_slices = hidden_size / kSliceH;
  const int input_size = kHcMult * hidden_size;
  __shared__ float4 smem_r4[T_CUR][kHcMult][16];

  const int tid = threadIdx.x;
  const int hw_id = tid >> 4;    // 0..11
  const int hw_lane = tid & 15;  // 0..15
  const uint32_t hw_mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;

  const int s = blockIdx.x;
  const int rg = blockIdx.y;  // 0..1
  const int t_base = blockIdx.z * T_CUR;
  const int h = s * kSliceH + hw_lane * 4;
  const bool write_res = (rg == 0);

  // Prefetch static weight slice fn[m_row, 0..3, h..h+3] BEFORE waiting on the
  // upstream kernel via PDL so DRAM latency overlaps upstream tail + residual
  // reads.
  const int m_row = rg * 12 + hw_id;
  const float* fn_row = fn + static_cast<size_t>(m_row) * input_size + h;
  const float4 w0 =
      __ldg(reinterpret_cast<const float4*>(fn_row + 0 * hidden_size));
  const float4 w1 =
      __ldg(reinterpret_cast<const float4*>(fn_row + 1 * hidden_size));
  const float4 w2 =
      __ldg(reinterpret_cast<const float4*>(fn_row + 2 * hidden_size));
  const float4 w3 =
      __ldg(reinterpret_cast<const float4*>(fn_row + 3 * hidden_size));

  pdl_wait();

  for (int t = hw_id; t < T_CUR; t += 12) {
    const int tok = t_base + t;
    if (tok < T) {
      const __nv_bfloat16* x_ptr_h =
          x + static_cast<size_t>(tok) * x_stride_t + h;
      const float4 xv =
          ((reinterpret_cast<uintptr_t>(x_ptr_h) & 7u) == 0)
              ? unpack_bf16x4(__ldg(reinterpret_cast<const uint2*>(x_ptr_h)))
              : make_float4(__bfloat162float(__ldg(&x_ptr_h[0])),
                            __bfloat162float(__ldg(&x_ptr_h[1])),
                            __bfloat162float(__ldg(&x_ptr_h[2])),
                            __bfloat162float(__ldg(&x_ptr_h[3])));
      const float4 r0 = unpack_bf16x4(__ldg(reinterpret_cast<const uint2*>(
          residual + (static_cast<size_t>(tok) * 4 + 0) * hidden_size + h)));
      const float4 r1 = unpack_bf16x4(__ldg(reinterpret_cast<const uint2*>(
          residual + (static_cast<size_t>(tok) * 4 + 1) * hidden_size + h)));
      const float4 r2 = unpack_bf16x4(__ldg(reinterpret_cast<const uint2*>(
          residual + (static_cast<size_t>(tok) * 4 + 2) * hidden_size + h)));
      const float4 r3 = unpack_bf16x4(__ldg(reinterpret_cast<const uint2*>(
          residual + (static_cast<size_t>(tok) * 4 + 3) * hidden_size + h)));

      const float4 post4 =
          __ldg(reinterpret_cast<const float4*>(post_layer_mix + tok * 4));
      const float4 pre4 =
          (pre_mix != nullptr)
              ? __ldg(reinterpret_cast<const float4*>(pre_mix + tok * 4))
              : make_float4(1.0f, 0.0f, 0.0f, 0.0f);
      const float4 c0 =
          __ldg(reinterpret_cast<const float4*>(comb_res_mix + tok * 16 + 0));
      const float4 c1 =
          __ldg(reinterpret_cast<const float4*>(comb_res_mix + tok * 16 + 4));
      const float4 c2 =
          __ldg(reinterpret_cast<const float4*>(comb_res_mix + tok * 16 + 8));
      const float4 c3 =
          __ldg(reinterpret_cast<const float4*>(comb_res_mix + tok * 16 + 12));

      auto mix_elem4 = [&](float c0v, float c1v, float c2v, float c3v,
                           float pv) {
        return make_float4(
            c0v * r0.x + c1v * r1.x + c2v * r2.x + c3v * r3.x + pv * xv.x,
            c0v * r0.y + c1v * r1.y + c2v * r2.y + c3v * r3.y + pv * xv.y,
            c0v * r0.z + c1v * r1.z + c2v * r2.z + c3v * r3.z + pv * xv.z,
            c0v * r0.w + c1v * r1.w + c2v * r2.w + c3v * r3.w + pv * xv.w);
      };

      const uint2 b0 = pack_bf16x4(mix_elem4(c0.x, c1.x, c2.x, c3.x, post4.x));
      const uint2 b1 = pack_bf16x4(mix_elem4(c0.y, c1.y, c2.y, c3.y, post4.y));
      const uint2 b2 = pack_bf16x4(mix_elem4(c0.z, c1.z, c2.z, c3.z, post4.z));
      const uint2 b3 = pack_bf16x4(mix_elem4(c0.w, c1.w, c2.w, c3.w, post4.w));

      const float4 rc0 = unpack_bf16x4(b0);
      const float4 rc1 = unpack_bf16x4(b1);
      const float4 rc2 = unpack_bf16x4(b2);
      const float4 rc3 = unpack_bf16x4(b3);

      smem_r4[t][0][hw_lane] = rc0;
      smem_r4[t][1][hw_lane] = rc1;
      smem_r4[t][2][hw_lane] = rc2;
      smem_r4[t][3][hw_lane] = rc3;

      if (write_res) {
        *reinterpret_cast<uint2*>(
            residual_out + (static_cast<size_t>(tok) * 4 + 0) * hidden_size +
            h) = b0;
        *reinterpret_cast<uint2*>(
            residual_out + (static_cast<size_t>(tok) * 4 + 1) * hidden_size +
            h) = b1;
        *reinterpret_cast<uint2*>(
            residual_out + (static_cast<size_t>(tok) * 4 + 2) * hidden_size +
            h) = b2;
        *reinterpret_cast<uint2*>(
            residual_out + (static_cast<size_t>(tok) * 4 + 3) * hidden_size +
            h) = b3;

        if (aux_out != nullptr) {
          const float4 af =
              make_float4(0.25f * (rc0.x + rc1.x + rc2.x + rc3.x),
                          0.25f * (rc0.y + rc1.y + rc2.y + rc3.y),
                          0.25f * (rc0.z + rc1.z + rc2.z + rc3.z),
                          0.25f * (rc0.w + rc1.w + rc2.w + rc3.w));
          *reinterpret_cast<uint2*>(
              aux_out + static_cast<size_t>(tok) * hidden_size + h) =
              pack_bf16x4(af);
        }

        float r_sq =
            dot4(rc0, rc0) + dot4(rc1, rc1) + dot4(rc2, rc2) + dot4(rc3, rc3);
        const float4 col_f = make_float4(
            pre4.x * rc0.x + pre4.y * rc1.x + pre4.z * rc2.x + pre4.w * rc3.x,
            pre4.x * rc0.y + pre4.y * rc1.y + pre4.z * rc2.y + pre4.w * rc3.y,
            pre4.x * rc0.z + pre4.y * rc1.z + pre4.z * rc2.z + pre4.w * rc3.z,
            pre4.x * rc0.w + pre4.y * rc1.w + pre4.z * rc2.w + pre4.w * rc3.w);
        const uint2 col_bf = pack_bf16x4(col_f);
        *reinterpret_cast<uint2*>(scratch_collapsed +
                                  static_cast<size_t>(tok) * hidden_size + h) =
            col_bf;
        const float4 col_cbf = unpack_bf16x4(col_bf);
        float c_sq = dot4(col_cbf, col_cbf);

  #pragma unroll
        for (int mask = 8; mask > 0; mask >>= 1) {
          r_sq += __shfl_xor_sync(hw_mask, r_sq, mask);
          c_sq += __shfl_xor_sync(hw_mask, c_sq, mask);
        }
        if (hw_lane == 0) {
          scratch_sq[(static_cast<size_t>(tok) * 2 + 0) * num_slices + s] =
              r_sq;
          scratch_sq[(static_cast<size_t>(tok) * 2 + 1) * num_slices + s] =
              c_sq;
        }
      }
    }
  }
  if constexpr (T_CUR > 1) {
    __syncthreads();
  }

  #pragma unroll
  for (int t = 0; t < T_CUR; ++t) {
    if ((t_base + t) < T) {
      // For T_CUR == 1, hw_id == 0 computed smem_r4[0]; sync before other
      // half-warps read smem_r4[0].
      if constexpr (T_CUR == 1) {
        __syncthreads();
      }
      float v =
          dot4(w0, smem_r4[t][0][hw_lane]) + dot4(w1, smem_r4[t][1][hw_lane]) +
          dot4(w2, smem_r4[t][2][hw_lane]) + dot4(w3, smem_r4[t][3][hw_lane]);
  #pragma unroll
      for (int mask = 8; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(hw_mask, v, mask);
      }
      if (hw_lane == 0) {
        scratch_mixes[(static_cast<size_t>(t_base + t) * num_slices + s) *
                          kMixSize +
                      m_row] = v;
      }
    }
  }
  pdl_trigger();
#endif
}

__global__ __launch_bounds__(256) void mhc_phase2_epilogue_kernel(
    const float* __restrict__ hc_scale, const float* __restrict__ hc_base,
    const __nv_bfloat16* __restrict__ norm_weight,
    const __nv_bfloat16* __restrict__ scratch_collapsed,
    const float* __restrict__ scratch_mixes,
    const float* __restrict__ scratch_sq, float* __restrict__ next_post,
    float* __restrict__ next_comb, __nv_bfloat16* __restrict__ layer_input,
    float* __restrict__ next_pre, int32_t hidden_size, int32_t num_slices,
    float rms_eps, float hc_pre_eps, float hc_sinkhorn_eps,
    float hc_post_mult_value, float norm_eps, int32_t sinkhorn_repeat) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __shared__ float s_r_inv_rms;
  __shared__ float s_c_inv_rms;
  __shared__ float s_mixes[kMixSize];
  __shared__ float s_scale[3];
  __shared__ float s_base[kMixSize];

  const int tok = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int input_size = kHcMult * hidden_size;

  // Prefetch static hc_scale / hc_base BEFORE pdl_wait() so Phase 2 starts
  // executing while Phase 1's tail CTAs drain.
  if (tid < 3) {
    s_scale[tid] = __ldg(&hc_scale[tid]);
  }
  if (tid < kMixSize) {
    s_base[tid] = __ldg(&hc_base[tid]);
  }

  pdl_wait();

  if (warp_id == 0) {
    float r_sq = 0.0f;
    const float* sq_ptr =
        scratch_sq + (static_cast<size_t>(tok) * 2 + 0) * num_slices;
    for (int s = lane; s < num_slices; s += 32) {
      r_sq += sq_ptr[s];
    }
  #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      r_sq += __shfl_down_sync(0xffffffffu, r_sq, offset);
    }
    if (lane == 0) {
      s_r_inv_rms =
          rsqrtf(r_sq * (1.0f / static_cast<float>(input_size)) + rms_eps);
    }
  } else if (warp_id == 1 && norm_weight != nullptr) {
    float c_sq = 0.0f;
    const float* sq_ptr =
        scratch_sq + (static_cast<size_t>(tok) * 2 + 1) * num_slices;
    for (int s = lane; s < num_slices; s += 32) {
      c_sq += sq_ptr[s];
    }
  #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      c_sq += __shfl_down_sync(0xffffffffu, c_sq, offset);
    }
    if (lane == 0) {
      s_c_inv_rms =
          rsqrtf(c_sq * (1.0f / static_cast<float>(hidden_size)) + norm_eps);
    }
  }

  const float* tok_mixes =
      scratch_mixes + static_cast<size_t>(tok) * num_slices * kMixSize;
  #pragma unroll
  for (int sub = 0; sub < 3; ++sub) {
    const int m_row = warp_id * 3 + sub;
    float m_sum = 0.0f;
    for (int s = lane; s < num_slices; s += 32) {
      m_sum += tok_mixes[s * kMixSize + m_row];
    }
  #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      m_sum += __shfl_down_sync(0xffffffffu, m_sum, offset);
    }
    if (lane == 0) {
      s_mixes[m_row] = m_sum;
    }
  }
  __syncthreads();

  if (warp_id == 0) {
    const float r_rms = s_r_inv_rms;
    const float sc0 = s_scale[0];
    const float sc1 = s_scale[1];
    const float sc2 = s_scale[2];

    if (lane < 4) {
      float pm = s_mixes[lane] * r_rms * sc0 + s_base[lane];
      next_pre[tok * 4 + lane] = fast_sigmoid(pm) + hc_pre_eps;

      float pom = s_mixes[4 + lane] * r_rms * sc1 + s_base[4 + lane];
      next_post[tok * 4 + lane] = fast_sigmoid(pom) * hc_post_mult_value;
    }
    if (lane < 16) {
      float cm = s_mixes[8 + lane] * r_rms * sc2 + s_base[8 + lane];
      float rmax = fmaxf(cm, __shfl_xor_sync(0xffffu, cm, 1));
      rmax = fmaxf(rmax, __shfl_xor_sync(0xffffu, rmax, 2));
      cm = expf(cm - rmax);
      float rsum = cm + __shfl_xor_sync(0xffffu, cm, 1);
      rsum += __shfl_xor_sync(0xffffu, rsum, 2);
      cm = cm / rsum + hc_sinkhorn_eps;

      float csum = cm + __shfl_xor_sync(0xffffu, cm, 4);
      csum += __shfl_xor_sync(0xffffu, csum, 8);
      cm = cm / (csum + hc_sinkhorn_eps);

      for (int it = 0; it < sinkhorn_repeat - 1; ++it) {
        float rs = cm + __shfl_xor_sync(0xffffu, cm, 1);
        rs += __shfl_xor_sync(0xffffu, rs, 2);
        cm = cm / (rs + hc_sinkhorn_eps);

        float cs = cm + __shfl_xor_sync(0xffffu, cm, 4);
        cs += __shfl_xor_sync(0xffffu, cs, 8);
        cm = cm / (cs + hc_sinkhorn_eps);
      }
      next_comb[tok * 16 + lane] = cm;
    }
  }

  if (norm_weight != nullptr) {
    const float c_rms = s_c_inv_rms;
    const __nv_bfloat16* col_row =
        scratch_collapsed + static_cast<size_t>(tok) * hidden_size;
    __nv_bfloat16* out_row =
        layer_input + static_cast<size_t>(tok) * hidden_size;

    for (int idx8 = tid * 8; idx8 < hidden_size; idx8 += 256 * 8) {
      const uint4 c_raw = *reinterpret_cast<const uint4*>(col_row + idx8);
      const uint4 w_raw =
          __ldg(reinterpret_cast<const uint4*>(norm_weight + idx8));
      const __nv_bfloat162* cb2 =
          reinterpret_cast<const __nv_bfloat162*>(&c_raw);
      const __nv_bfloat162* wb2 =
          reinterpret_cast<const __nv_bfloat162*>(&w_raw);
      uint4 out_raw;
      __nv_bfloat162* ob2 = reinterpret_cast<__nv_bfloat162*>(&out_raw);
  #pragma unroll
      for (int p = 0; p < 4; ++p) {
        float2 cf = __bfloat1622float2(cb2[p]);
        float2 wf = __bfloat1622float2(wb2[p]);
        ob2[p] =
            __floats2bfloat162_rn(cf.x * c_rms * wf.x, cf.y * c_rms * wf.y);
      }
      *reinterpret_cast<uint4*>(out_row + idx8) = out_raw;
    }
  }
  pdl_trigger();
#endif
}

std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor, Tensor>
dsv41_mhc_shifted_post_pre_sm120(
    const Tensor& x, const Tensor& residual, const Tensor& post_layer_mix,
    const Tensor& comb_res_mix, const Tensor& fn, const Tensor& hc_scale,
    const Tensor& hc_base, double rms_eps, double hc_pre_eps,
    double hc_sinkhorn_eps, double hc_post_mult_value, int64_t sinkhorn_repeat,
    const std::optional<Tensor>& pre_mix,
    const std::optional<Tensor>& norm_weight, double norm_eps,
    bool capture_aux) {
  STD_TORCH_CHECK(residual.is_cuda(), "residual must be on CUDA");
  STD_TORCH_CHECK(residual.dim() == 3 && residual.is_contiguous() &&
                      residual.scalar_type() == ScalarType::BFloat16,
                  "residual must be contiguous 3D BFloat16");
  const int64_t num_tokens = residual.size(0);
  const int64_t hc_mult = residual.size(1);
  const int64_t hidden_size = residual.size(2);
  STD_TORCH_CHECK(hc_mult == kHcMult,
                  "dsv41_mhc_shifted_post_pre_sm120 requires hc_mult == 4");
  STD_TORCH_CHECK(hidden_size >= 64 && hidden_size % 64 == 0,
                  "hidden_size must be a positive multiple of 64");
  STD_TORCH_CHECK(x.dim() == 2 && x.size(0) == num_tokens &&
                      x.size(1) == hidden_size &&
                      x.scalar_type() == ScalarType::BFloat16 &&
                      (num_tokens == 0 || x.stride(1) == 1),
                  "x must be [T, H] BFloat16 with contiguous last dim");
  STD_TORCH_CHECK(post_layer_mix.is_contiguous() &&
                      post_layer_mix.scalar_type() == ScalarType::Float &&
                      post_layer_mix.numel() == num_tokens * kHcMult,
                  "post_layer_mix must be contiguous Float of size T * 4");
  STD_TORCH_CHECK(comb_res_mix.is_contiguous() &&
                      comb_res_mix.scalar_type() == ScalarType::Float &&
                      comb_res_mix.numel() == num_tokens * kHcMult * kHcMult,
                  "comb_res_mix must be contiguous Float of size T * 16");
  STD_TORCH_CHECK(fn.dim() == 2 && fn.is_contiguous() &&
                      fn.scalar_type() == ScalarType::Float &&
                      fn.size(0) == kMixSize &&
                      fn.size(1) == kHcMult * hidden_size,
                  "fn must be contiguous [24, 4*H] Float");
  STD_TORCH_CHECK(hc_scale.is_contiguous() &&
                      hc_scale.scalar_type() == ScalarType::Float &&
                      hc_scale.numel() == 3,
                  "hc_scale must be contiguous Float of size 3");
  STD_TORCH_CHECK(hc_base.is_contiguous() &&
                      hc_base.scalar_type() == ScalarType::Float &&
                      hc_base.numel() == kMixSize,
                  "hc_base must be contiguous Float of size 24");
  STD_TORCH_CHECK(sinkhorn_repeat >= 1, "sinkhorn_repeat must be >= 1");

  const float* pre_ptr = nullptr;
  if (pre_mix.has_value()) {
    STD_TORCH_CHECK(pre_mix->is_contiguous() &&
                        pre_mix->scalar_type() == ScalarType::Float &&
                        pre_mix->numel() == num_tokens * kHcMult,
                    "pre_mix must be contiguous [T, 4] Float");
    pre_ptr = reinterpret_cast<const float*>(pre_mix->data_ptr());
  }

  const __nv_bfloat16* norm_ptr = nullptr;
  if (norm_weight.has_value()) {
    STD_TORCH_CHECK(norm_weight->is_contiguous() &&
                        norm_weight->scalar_type() == ScalarType::BFloat16 &&
                        norm_weight->numel() == hidden_size,
                    "norm_weight must be contiguous [H] BFloat16");
    norm_ptr = reinterpret_cast<const __nv_bfloat16*>(norm_weight->data_ptr());
  }

  Tensor residual_out = torch::stable::new_empty(
      residual, {num_tokens, kHcMult, hidden_size}, ScalarType::BFloat16);
  Tensor next_post = torch::stable::new_empty(
      residual, {num_tokens, kHcMult, 1}, ScalarType::Float);
  Tensor next_comb = torch::stable::new_empty(
      residual, {num_tokens, kHcMult, kHcMult}, ScalarType::Float);
  Tensor layer_input = torch::stable::new_empty(
      residual, {num_tokens, hidden_size}, ScalarType::BFloat16);
  Tensor next_pre = torch::stable::new_empty(residual, {num_tokens, kHcMult},
                                             ScalarType::Float);
  Tensor aux_out = torch::stable::new_empty(
      residual, {capture_aux ? num_tokens : 0, hidden_size},
      ScalarType::BFloat16);

  if (num_tokens == 0) {
    return {residual_out, next_post, next_comb, layer_input, next_pre, aux_out};
  }

  const auto dev_idx = residual.get_device_index();
  const torch::stable::accelerator::DeviceGuard device_guard(dev_idx);
  const cudaStream_t stream = get_current_cuda_stream(dev_idx);

  // When norm_weight is absent, Phase 1 writes collapsed streams directly into
  // layer_input without needing a second buffer or Phase-2 copy.
  Tensor scratch_collapsed =
      (norm_ptr != nullptr)
          ? torch::stable::new_empty(residual, {num_tokens, hidden_size},
                                     ScalarType::BFloat16)
          : layer_input;
  const int32_t T32 = static_cast<int32_t>(num_tokens);
  const int32_t H32 = static_cast<int32_t>(hidden_size);
  const int32_t num_slices = H32 / kSliceH;

  Tensor scratch_mixes = torch::stable::new_empty(
      residual, {num_tokens, num_slices, kMixSize}, ScalarType::Float);
  Tensor scratch_sq = torch::stable::new_empty(
      residual, {num_tokens, 2, num_slices}, ScalarType::Float);

  const auto* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  const auto* res_ptr =
      reinterpret_cast<const __nv_bfloat16*>(residual.data_ptr());
  const auto* post_in_ptr =
      reinterpret_cast<const float*>(post_layer_mix.data_ptr());
  const auto* comb_in_ptr =
      reinterpret_cast<const float*>(comb_res_mix.data_ptr());
  const auto* fn_ptr = reinterpret_cast<const float*>(fn.data_ptr());
  auto* res_out_ptr =
      reinterpret_cast<__nv_bfloat16*>(residual_out.mutable_data_ptr());
  auto* col_ptr =
      reinterpret_cast<__nv_bfloat16*>(scratch_collapsed.mutable_data_ptr());
  auto* aux_ptr =
      capture_aux ? reinterpret_cast<__nv_bfloat16*>(aux_out.mutable_data_ptr())
                  : nullptr;
  auto* mixes_ptr = reinterpret_cast<float*>(scratch_mixes.mutable_data_ptr());
  auto* sq_ptr = reinterpret_cast<float*>(scratch_sq.mutable_data_ptr());

  if (T32 == 1) {
    launch_pdl(mhc_phase1_slice64_kernel<1>, dim3(num_slices, kRowGroups, 1),
               dim3(kPhase1Threads), stream, x_ptr, x.stride(0), res_ptr,
               post_in_ptr, comb_in_ptr, pre_ptr, fn_ptr, res_out_ptr, col_ptr,
               aux_ptr, mixes_ptr, sq_ptr, T32, H32);
  } else if (T32 == 2) {
    launch_pdl(mhc_phase1_slice64_kernel<2>, dim3(num_slices, kRowGroups, 1),
               dim3(kPhase1Threads), stream, x_ptr, x.stride(0), res_ptr,
               post_in_ptr, comb_in_ptr, pre_ptr, fn_ptr, res_out_ptr, col_ptr,
               aux_ptr, mixes_ptr, sq_ptr, T32, H32);
  } else if (T32 <= 4) {
    launch_pdl(mhc_phase1_slice64_kernel<4>, dim3(num_slices, kRowGroups, 1),
               dim3(kPhase1Threads), stream, x_ptr, x.stride(0), res_ptr,
               post_in_ptr, comb_in_ptr, pre_ptr, fn_ptr, res_out_ptr, col_ptr,
               aux_ptr, mixes_ptr, sq_ptr, T32, H32);
  } else if (T32 <= 8) {
    launch_pdl(mhc_phase1_slice64_kernel<8>, dim3(num_slices, kRowGroups, 1),
               dim3(kPhase1Threads), stream, x_ptr, x.stride(0), res_ptr,
               post_in_ptr, comb_in_ptr, pre_ptr, fn_ptr, res_out_ptr, col_ptr,
               aux_ptr, mixes_ptr, sq_ptr, T32, H32);
  } else {
    dim3 grid(num_slices, kRowGroups, (T32 + kTileT - 1) / kTileT);
    launch_pdl(mhc_phase1_slice64_kernel<kTileT>, grid, dim3(kPhase1Threads),
               stream, x_ptr, x.stride(0), res_ptr, post_in_ptr, comb_in_ptr,
               pre_ptr, fn_ptr, res_out_ptr, col_ptr, aux_ptr, mixes_ptr,
               sq_ptr, T32, H32);
  }

  launch_pdl(
      mhc_phase2_epilogue_kernel, dim3(T32), dim3(256), stream,
      reinterpret_cast<const float*>(hc_scale.data_ptr()),
      reinterpret_cast<const float*>(hc_base.data_ptr()), norm_ptr, col_ptr,
      mixes_ptr, sq_ptr, reinterpret_cast<float*>(next_post.mutable_data_ptr()),
      reinterpret_cast<float*>(next_comb.mutable_data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(layer_input.mutable_data_ptr()),
      reinterpret_cast<float*>(next_pre.mutable_data_ptr()), H32, num_slices,
      static_cast<float>(rms_eps), static_cast<float>(hc_pre_eps),
      static_cast<float>(hc_sinkhorn_eps),
      static_cast<float>(hc_post_mult_value), static_cast<float>(norm_eps),
      static_cast<int32_t>(sinkhorn_repeat));

  return {residual_out, next_post, next_comb, layer_input, next_pre, aux_out};
}

}  // namespace dsv41_mhc_sm120
}  // namespace vllm

STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, m) {
  m.impl("dsv41_mhc_shifted_post_pre_sm120",
         TORCH_BOX(&vllm::dsv41_mhc_sm120::dsv41_mhc_shifted_post_pre_sm120));
}
