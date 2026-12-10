// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// SM120 2-CTA/token fused HyperConnection combine + grouped Gemma RMSNorm
// kernel (hc_count=4, hc_dim=2048) with optional PDL.

#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>

#include "../torch_utils.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <limits>
#include <optional>

namespace {

constexpr int kHcCount = 4;
constexpr int kHcDim = 2048;
constexpr int kFullDim = kHcCount * kHcDim;

inline void check_cuda_err(cudaError_t err, const char* msg) {
  STD_TORCH_CHECK(err == cudaSuccess, msg, ": ", cudaGetErrorString(err));
}

__device__ __forceinline__ float warp_sum_32(float v) {
  v += __shfl_xor_sync(0xffffffff, v, 16);
  v += __shfl_xor_sync(0xffffffff, v, 8);
  v += __shfl_xor_sync(0xffffffff, v, 4);
  v += __shfl_xor_sync(0xffffffff, v, 2);
  v += __shfl_xor_sync(0xffffffff, v, 1);
  return v;
}

__device__ __forceinline__ void unpack_u4_bf16_to_f32(uint4 u, float f[8]) {
  const float2 f0 =
      __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
  const float2 f1 =
      __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
  const float2 f2 =
      __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
  const float2 f3 =
      __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
  f[0] = f0.x;
  f[1] = f0.y;
  f[2] = f1.x;
  f[3] = f1.y;
  f[4] = f2.x;
  f[5] = f2.y;
  f[6] = f3.x;
  f[7] = f3.y;
}

__device__ __forceinline__ uint4 pack_f32_to_u4_bf16(const float f[8]) {
  uint4 u;
  const __nv_bfloat162 b0 = __floats2bfloat162_rn(f[0], f[1]);
  const __nv_bfloat162 b1 = __floats2bfloat162_rn(f[2], f[3]);
  const __nv_bfloat162 b2 = __floats2bfloat162_rn(f[4], f[5]);
  const __nv_bfloat162 b3 = __floats2bfloat162_rn(f[6], f[7]);
  u.x = *reinterpret_cast<const uint32_t*>(&b0);
  u.y = *reinterpret_cast<const uint32_t*>(&b1);
  u.z = *reinterpret_cast<const uint32_t*>(&b2);
  u.w = *reinterpret_cast<const uint32_t*>(&b3);
  return u;
}

template <bool kHasShared, bool kHasInj, bool kWShared, bool kPdl>
__global__ void __launch_bounds__(256, 4) hc_combine_norm_2048_2cta_kernel(
    const __nv_bfloat16* __restrict__ block_ptr,
    const __nv_bfloat16* __restrict__ res_ptr,
    const __nv_bfloat16* __restrict__ inj_ptr,
    const __nv_bfloat16* __restrict__ shared_ptr,
    const __nv_bfloat16* __restrict__ gate_ptr,
    const __nv_bfloat16* __restrict__ w_ptr,
    __nv_bfloat16* __restrict__ out_ptr, __nv_bfloat16* __restrict__ y_ptr,
    int64_t stride_block, int64_t stride_res, int64_t stride_inj,
    int64_t stride_shared, int64_t stride_out, int64_t stride_y, float eps) {
  const int64_t row = static_cast<int64_t>(blockIdx.x) >> 1;
  const int s_base = (blockIdx.x & 1) * 2;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;
  const int col = tid * 8;

  // Prefetch read-only norm weights before PDL wait so weight loads overlap
  // with the predecessor kernel.
  uint4 w_u4_0, w_u4_1;
  if constexpr (kWShared) {
    w_u4_0 = *reinterpret_cast<const uint4*>(w_ptr + col);
    w_u4_1 = w_u4_0;
  } else {
    w_u4_0 = *reinterpret_cast<const uint4*>(w_ptr + s_base * kHcDim + col);
    w_u4_1 =
        *reinterpret_cast<const uint4*>(w_ptr + (s_base + 1) * kHcDim + col);
  }

  // Wait for any PDL predecessor before reading dynamic activation inputs.
  if constexpr (kPdl) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
  }

  const __nv_bfloat16* r_row =
      res_ptr + row * stride_res + s_base * kHcDim + col;
  const uint4 r_u4_0 = *reinterpret_cast<const uint4*>(r_row);
  const uint4 r_u4_1 = *reinterpret_cast<const uint4*>(r_row + kHcDim);

  float inj_s[2];
  if constexpr (kHasInj) {
    const __nv_bfloat16* ip = inj_ptr + row * stride_inj + s_base;
    const float v0 = __bfloat162float(ip[0]) * 0.25f;
    const float v1 = __bfloat162float(ip[1]) * 0.25f;
    inj_s[0] = 2.0f / (1.0f + expf(-v0));
    inj_s[1] = 2.0f / (1.0f + expf(-v1));
  }

  const uint4 b_u4 =
      *reinterpret_cast<const uint4*>(block_ptr + row * stride_block + col);
  float blk[8];
  unpack_u4_bf16_to_f32(b_u4, blk);
  if constexpr (kHasShared) {
    const uint4 s_u4 =
        *reinterpret_cast<const uint4*>(shared_ptr + row * stride_shared + col);
    float sh[8];
    unpack_u4_bf16_to_f32(s_u4, sh);
    const float g = __bfloat162float(gate_ptr[row]);
    const float sg = 1.0f / (1.0f + expf(-g));
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      blk[i] = fmaf(sg, sh[i], blk[i]);
    }
  }

  const uint4 r_u4[2] = {r_u4_0, r_u4_1};
  uint4 out_u4[2];
  float sq[2];
  __nv_bfloat16* o_row = out_ptr + row * stride_out + s_base * kHcDim + col;

#pragma unroll
  for (int k = 0; k < 2; ++k) {
    float rf[8];
    unpack_u4_bf16_to_f32(r_u4[k], rf);
    float of[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float b_scaled = kHasInj ? (blk[i] * inj_s[k]) : blk[i];
      of[i] = rf[i] + b_scaled;
    }
    const uint4 ou = pack_f32_to_u4_bf16(of);
    *reinterpret_cast<uint4*>(o_row + k * kHcDim) = ou;
    out_u4[k] = ou;
    unpack_u4_bf16_to_f32(ou, of);
    float ls = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      ls = fmaf(of[i], of[i], ls);
    }
    sq[k] = warp_sum_32(ls);
  }

  __shared__ float smem_sq[2][8];
  if (lane_id == 0) {
    smem_sq[0][warp_id] = sq[0];
    smem_sq[1][warp_id] = sq[1];
  }
  __syncthreads();

  float rrms[2];
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const float tot = smem_sq[k][0] + smem_sq[k][1] + smem_sq[k][2] +
                      smem_sq[k][3] + smem_sq[k][4] + smem_sq[k][5] +
                      smem_sq[k][6] + smem_sq[k][7];
    rrms[k] = rsqrtf(tot * (1.0f / static_cast<float>(kHcDim)) + eps);
  }

  __nv_bfloat16* y_row = y_ptr + row * stride_y + s_base * kHcDim + col;

  if constexpr (kPdl) {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }

  const uint4 w_u4[2] = {w_u4_0, w_u4_1};
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    float of[8];
    unpack_u4_bf16_to_f32(out_u4[k], of);
    float wf[8];
    unpack_u4_bf16_to_f32(w_u4[k], wf);
    float yf[8];
    const float rr = rrms[k];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float v = of[i] * rr;
      yf[i] = fmaf(v, wf[i], v);
    }
    *reinterpret_cast<uint4*>(y_row + k * kHcDim) = pack_f32_to_u4_bf16(yf);
  }
}

template <bool kHasShared, bool kHasInj, bool kWShared>
void launch_2cta(const __nv_bfloat16* bp, const __nv_bfloat16* rp,
                 const __nv_bfloat16* ip, const __nv_bfloat16* sp,
                 const __nv_bfloat16* gp, const __nv_bfloat16* wp,
                 __nv_bfloat16* op, __nv_bfloat16* yp, int64_t sb, int64_t sr,
                 int64_t si, int64_t ss, int64_t so, int64_t sy, float feps,
                 int64_t N, bool use_pdl, cudaStream_t stream) {
  const dim3 grid(static_cast<unsigned int>(N * 2), 1, 1);
  const dim3 block(256, 1, 1);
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
        cudaLaunchKernelEx(&cfg,
                           hc_combine_norm_2048_2cta_kernel<kHasShared, kHasInj,
                                                            kWShared, true>,
                           bp, rp, ip, sp, gp, wp, op, yp, sb, sr, si, ss, so,
                           sy, feps),
        "qwen4_exp_hc_combine_norm_2048_sm120 PDL launch failed");
    return;
  }
  hc_combine_norm_2048_2cta_kernel<kHasShared, kHasInj, kWShared, false>
      <<<grid, block, 0, stream>>>(bp, rp, ip, sp, gp, wp, op, yp, sb, sr, si,
                                   ss, so, sy, feps);
  check_cuda_err(cudaGetLastError(),
                 "qwen4_exp_hc_combine_norm_2048_sm120 launch failed");
}

template <typename... Args>
void dispatch_2cta(bool has_shared, bool has_inj, bool w_shared,
                   Args&&... args) {
  const int mask =
      (has_shared ? 4 : 0) | (has_inj ? 2 : 0) | (w_shared ? 1 : 0);
  switch (mask) {
    case 7:
      launch_2cta<true, true, true>(args...);
      break;
    case 6:
      launch_2cta<true, true, false>(args...);
      break;
    case 3:
      launch_2cta<false, true, true>(args...);
      break;
    case 2:
      launch_2cta<false, true, false>(args...);
      break;
    case 5:
      launch_2cta<true, false, true>(args...);
      break;
    case 4:
      launch_2cta<true, false, false>(args...);
      break;
    case 1:
      launch_2cta<false, false, true>(args...);
      break;
    default:
      launch_2cta<false, false, false>(args...);
      break;
  }
}

inline bool is_16b_aligned(const void* ptr) {
  return (reinterpret_cast<std::uintptr_t>(ptr) & 0xF) == 0;
}

void qwen4_exp_hc_combine_norm_2048_sm120(
    const torch::stable::Tensor& block, const torch::stable::Tensor& res,
    const std::optional<torch::stable::Tensor>& inj,
    const std::optional<torch::stable::Tensor>& shared,
    const std::optional<torch::stable::Tensor>& gate,
    const torch::stable::Tensor& w, torch::stable::Tensor& out,
    torch::stable::Tensor& y, double eps, bool use_pdl) {
  STD_TORCH_CHECK(res.is_cuda(), "res must be a CUDA tensor");
  const int32_t dev = res.get_device_index();
  const torch::stable::accelerator::DeviceGuard device_guard(dev);

  const bool has_shared = shared.has_value();
  const bool has_gate = gate.has_value();
  const bool has_inj = inj.has_value();
  STD_TORCH_CHECK(!has_shared || has_gate,
                  "gate must be provided when shared is provided");

  STD_TORCH_CHECK(block.is_cuda() && block.get_device_index() == dev &&
                      w.is_cuda() && w.get_device_index() == dev &&
                      out.is_cuda() && out.get_device_index() == dev &&
                      y.is_cuda() && y.get_device_index() == dev,
                  "block, res, w, out, and y must be on the same CUDA device");

  const auto bf16 = torch::headeronly::ScalarType::BFloat16;
  STD_TORCH_CHECK(block.scalar_type() == bf16 && res.scalar_type() == bf16 &&
                      w.scalar_type() == bf16 && out.scalar_type() == bf16 &&
                      y.scalar_type() == bf16,
                  "block, res, w, out, and y must have bfloat16 dtype");

  STD_TORCH_CHECK(res.dim() == 2 && res.size(1) == kFullDim,
                  "res must have shape [N, 8192]");
  const int64_t N = res.size(0);
  STD_TORCH_CHECK(
      N <= static_cast<int64_t>(std::numeric_limits<int>::max()) / 2,
      "num_tokens * 2 exceeds CUDA gridDim.x INT_MAX limit");
  STD_TORCH_CHECK(
      block.dim() == 2 && block.size(0) == N && block.size(1) == kHcDim,
      "block must have shape [N, 2048]");
  STD_TORCH_CHECK(out.dim() == 2 && out.size(0) == N && out.size(1) == kFullDim,
                  "out must have shape [N, 8192]");
  STD_TORCH_CHECK(y.dim() == 2 && y.size(0) == N && y.size(1) == kFullDim,
                  "y must have shape [N, 8192]");
  STD_TORCH_CHECK(w.is_contiguous(), "w must be contiguous");
  STD_TORCH_CHECK(w.numel() == kHcDim || w.numel() == kFullDim,
                  "w must have 2048 or 8192 elements");
  STD_TORCH_CHECK(block.stride(1) == 1 && res.stride(1) == 1 &&
                      out.stride(1) == 1 && y.stride(1) == 1,
                  "block, res, out, and y must have unit inner stride");

  if (has_inj) {
    STD_TORCH_CHECK(inj->is_cuda() && inj->get_device_index() == dev,
                    "inj must be on the same CUDA device as res");
    STD_TORCH_CHECK(inj->scalar_type() == bf16, "inj must have bfloat16 dtype");
    STD_TORCH_CHECK(
        inj->dim() == 2 && inj->size(0) == N && inj->size(1) == kHcCount,
        "inj must have shape [N, 4]");
    STD_TORCH_CHECK(inj->stride(1) == 1, "inj must have unit inner stride");
  }

  if (has_shared) {
    STD_TORCH_CHECK(shared->is_cuda() && shared->get_device_index() == dev &&
                        gate->is_cuda() && gate->get_device_index() == dev,
                    "shared and gate must be on the same CUDA device as res");
    STD_TORCH_CHECK(
        shared->scalar_type() == bf16 && gate->scalar_type() == bf16,
        "shared and gate must have bfloat16 dtype");
    STD_TORCH_CHECK(
        shared->dim() == 2 && shared->size(0) == N && shared->size(1) == kHcDim,
        "shared must have shape [N, 2048]");
    STD_TORCH_CHECK(shared->stride(1) == 1,
                    "shared must have unit inner stride");
    STD_TORCH_CHECK(gate->dim() == 2 && gate->size(0) == N &&
                        gate->size(1) == 1 && gate->is_contiguous(),
                    "gate must be contiguous with shape [N, 1]");
  }

  if (N == 0) {
    return;
  }

  STD_TORCH_CHECK(block.stride(0) % 8 == 0 && res.stride(0) % 8 == 0 &&
                      out.stride(0) % 8 == 0 && y.stride(0) % 8 == 0,
                  "block, res, out, and y row strides must be multiples of 8");
  STD_TORCH_CHECK(
      is_16b_aligned(block.data_ptr()) && is_16b_aligned(res.data_ptr()) &&
          is_16b_aligned(w.data_ptr()) && is_16b_aligned(out.data_ptr()) &&
          is_16b_aligned(y.data_ptr()),
      "block, res, w, out, and y pointers must be 16-byte aligned");
  if (has_shared) {
    STD_TORCH_CHECK(
        shared->stride(0) % 8 == 0 && is_16b_aligned(shared->data_ptr()),
        "shared must be 16-byte aligned with row stride multiple of 8");
  }

  const cudaDeviceProp* props = get_device_prop();
  STD_TORCH_CHECK(props->major == 12,
                  "qwen4_exp_hc_combine_norm_2048_sm120 requires SM120, got SM",
                  props->major, ".", props->minor);

  const bool w_shared = (w.numel() == kHcDim);
  const cudaStream_t stream = get_current_cuda_stream(dev);

  const auto* bp = reinterpret_cast<const __nv_bfloat16*>(block.data_ptr());
  const auto* rp = reinterpret_cast<const __nv_bfloat16*>(res.data_ptr());
  const auto* ip = has_inj
                       ? reinterpret_cast<const __nv_bfloat16*>(inj->data_ptr())
                       : nullptr;
  const auto* sp =
      has_shared ? reinterpret_cast<const __nv_bfloat16*>(shared->data_ptr())
                 : nullptr;
  const auto* gp =
      has_shared ? reinterpret_cast<const __nv_bfloat16*>(gate->data_ptr())
                 : nullptr;
  const auto* wp = reinterpret_cast<const __nv_bfloat16*>(w.data_ptr());
  auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  auto* yp = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());

  const int64_t sb = block.stride(0);
  const int64_t sr = res.stride(0);
  const int64_t si = has_inj ? inj->stride(0) : 0;
  const int64_t ss = has_shared ? shared->stride(0) : 0;
  const int64_t so = out.stride(0);
  const int64_t sy = y.stride(0);
  const float feps = static_cast<float>(eps);

  dispatch_2cta(has_shared, has_inj, w_shared, bp, rp, ip, sp, gp, wp, op, yp,
                sb, sr, si, ss, so, sy, feps, N, use_pdl, stream);
}

STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, m) {
  m.impl("qwen4_exp_hc_combine_norm_2048_sm120",
         TORCH_BOX(&qwen4_exp_hc_combine_norm_2048_sm120));
}

}  // namespace
