// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include "../../torch_utils.h"

#include "../../dispatch_utils.h"
#include "../../core/cuda_compat.h"
#include "quant_conversions.cuh"

#include <atomic>
#include <cstdint>
#include <limits>

#ifndef USE_ROCM
  #include <cuda_bf16.h>
  #include <cuda_fp16.h>
#endif

namespace vllm {

namespace silu_bq_fast {

constexpr int kWarpSize = 32;

// Exact unsigned 32-bit divmod for all n in [0, 2^32 - 1] and d >= 1
// (Hacker's Delight Ch. 10), eliminating 64-bit device division / CALL.REL.
struct FastDivmodU32 {
  uint32_t divisor;
  uint32_t multiplier;
  uint32_t shift;

  __host__ FastDivmodU32() : divisor(1), multiplier(0), shift(0) {}

  __host__ explicit FastDivmodU32(uint32_t d) : divisor(d) {
    if (d <= 1) {
      multiplier = 0;
      shift = 0;
      return;
    }
    uint32_t l = 0;
    while ((1ULL << l) < d) {
      ++l;
    }
    if ((d & (d - 1)) == 0) {
      multiplier = 0;
      shift = l;
    } else {
      uint64_t const m = ((1ULL << (32 + l)) / d) + 1;
      multiplier = static_cast<uint32_t>(m - (1ULL << 32));
      shift = l - 1;
    }
  }

  __device__ __forceinline__ void divmod(uint32_t n, uint32_t& q,
                                         uint32_t& r) const {
    if (multiplier == 0) {
      q = n >> shift;
      r = n & (divisor - 1);
    } else {
      uint32_t const t = __umulhi(n, multiplier);
      q = (t + ((n - t) >> 1)) >> shift;
      r = n - q * divisor;
    }
  }
};

// Markstein FMA exact IEEE-754 division v / s given inv_s = 1 / s.
__device__ __forceinline__ float exact_div_via_rcp(float v, float s,
                                                   float inv_s) {
  float q = v * inv_s;
  return fmaf(fmaf(-q, s, v), inv_s, q);
}

// Full-accuracy IEEE-754 reciprocal for positive normal floats
// (group_scale >= min_scaling_factor): 1 MUFU.RCP + 2 NR FMAs, zero CALL.REL.
__device__ __forceinline__ float fast_rcp_ieee(float s) {
#ifndef USE_ROCM
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(s));
  r = fmaf(r, fmaf(-s, r, 1.0f), r);
  r = fmaf(r, fmaf(-s, r, 1.0f), r);
  return r;
#else
  return 1.0f / s;
#endif
}

// Fast hardware SiLU(gate) = gate / (1 + exp(-gate)) using ex2.approx.ftz.f32
// and rcp.approx.ftz.f32 (zero CALL.REL, max relative error ~3e-7 across both
// normal and large negative gates since 1.0f + e absorbs subnormal e).
__device__ __forceinline__ float fast_silu(float gate) {
#ifndef USE_ROCM
  constexpr float kNegLog2E = -1.44269504088896340736f;
  float e;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(gate * kNegLog2E));
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.0f + e));
  return gate * r;
#else
  return gate / (1.0f + expf(-gate));
#endif
}

template <typename scalar_out_t>
__device__ __forceinline__ float compute_group_scale(
    float group_max, float const* __restrict__ scale_ub) {
  constexpr float kQuantRange =
      std::is_same_v<scalar_out_t, int8_t>
          ? 127.0f
          : (std::is_same_v<scalar_out_t, c10::Float8_e4m3fn> ? 448.0f
                                                              : 240.0f);
  constexpr float kInvQuantRange = 1.0f / kQuantRange;
  float group_scale = exact_div_via_rcp(group_max, kQuantRange, kInvQuantRange);
  if (scale_ub != nullptr) {
    group_scale = fminf(group_scale, *scale_ub);
  }
  return fmaxf(group_scale, min_scaling_factor<scalar_out_t>::val());
}

template <typename scalar_out_t>
__device__ __forceinline__ scalar_out_t quant_scalar(float val,
                                                     float inv_scale) {
  float const qf = val * inv_scale;
  if constexpr (std::is_same_v<scalar_out_t, int8_t>) {
#ifndef USE_ROCM
    uint32_t q;
    asm("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(q) : "f"(qf));
    return static_cast<int8_t>(q);
#else
    return float_to_int8_rn(qf);
#endif
  } else {
#if !defined(USE_ROCM) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    static_assert(std::is_same_v<scalar_out_t, c10::Float8_e4m3fn>);
    uint16_t q2;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
        : "=h"(q2)
        : "f"(qf), "f"(qf));
    return scalar_out_t(static_cast<uint8_t>(q2), scalar_out_t::from_bits());
#else
    return float_to_fp8<scalar_out_t>(qf);
#endif
  }
}

template <typename scalar_out_t>
__device__ __forceinline__ uint2 quant_vec8(float const* r, float inv_scale) {
  uint2 out;
  if constexpr (std::is_same_v<scalar_out_t, int8_t>) {
    uint8_t* dst = reinterpret_cast<uint8_t*>(&out);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float const qf = r[i] * inv_scale;
#ifndef USE_ROCM
      uint32_t q;
      asm("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(q) : "f"(qf));
      dst[i] = static_cast<uint8_t>(q);
#else
      int8_t qi = float_to_int8_rn(qf);
      dst[i] = static_cast<uint8_t>(qi);
#endif
    }
  } else {
#if !defined(USE_ROCM) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    static_assert(std::is_same_v<scalar_out_t, c10::Float8_e4m3fn>);
    uint16_t* dst = reinterpret_cast<uint16_t*>(&out);
  #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float const qa = r[2 * i] * inv_scale;
      float const qb = r[2 * i + 1] * inv_scale;
      uint16_t q2;
      asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
          : "=h"(q2)
          : "f"(qb), "f"(qa));
      dst[i] = q2;
    }
#else
    scalar_out_t* dst = reinterpret_cast<scalar_out_t*>(&out);
  #pragma unroll
    for (int i = 0; i < 8; ++i) {
      dst[i] = float_to_fp8<scalar_out_t>(r[i] * inv_scale);
    }
#endif
  }
  return out;
}

template <typename scalar_t>
__device__ __forceinline__ void silu_mul_chunk8(uint4 g_raw, uint4 u_raw,
                                                float* dst, float& local_max) {
#ifndef USE_ROCM
  if constexpr (std::is_same_v<scalar_t, torch::headeronly::BFloat16>) {
  #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __nv_bfloat162 const* gp = reinterpret_cast<__nv_bfloat162 const*>(&g_raw);
    __nv_bfloat162 const* up = reinterpret_cast<__nv_bfloat162 const*>(&u_raw);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 const g2 = __bfloat1622float2(gp[i]);
      float2 const u2 = __bfloat1622float2(up[i]);
      float const r0 = fast_silu(g2.x) * u2.x;
      float const r1 = fast_silu(g2.y) * u2.y;
      dst[2 * i] = r0;
      dst[2 * i + 1] = r1;
      local_max = fmaxf(local_max, fmaxf(fabsf(r0), fabsf(r1)));
    }
    return;
  #endif
  } else if constexpr (std::is_same_v<scalar_t, torch::headeronly::Half>) {
    __half2 const* gp = reinterpret_cast<__half2 const*>(&g_raw);
    __half2 const* up = reinterpret_cast<__half2 const*>(&u_raw);
  #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 const g2 = __half22float2(gp[i]);
      float2 const u2 = __half22float2(up[i]);
      float const r0 = fast_silu(g2.x) * u2.x;
      float const r1 = fast_silu(g2.y) * u2.y;
      dst[2 * i] = r0;
      dst[2 * i + 1] = r1;
      local_max = fmaxf(local_max, fmaxf(fabsf(r0), fabsf(r1)));
    }
    return;
  }
#endif
  scalar_t const* gp = reinterpret_cast<scalar_t const*>(&g_raw);
  scalar_t const* up = reinterpret_cast<scalar_t const*>(&u_raw);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float const r =
        fast_silu(static_cast<float>(gp[i])) * static_cast<float>(up[i]);
    dst[i] = r;
    local_max = fmaxf(local_max, fabsf(r));
  }
}

#ifndef USE_ROCM
inline bool device_supports_pdl(int device_idx) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
  static constexpr int kMaxCachedDevices = 64;
  static std::atomic<int8_t> cached[kMaxCachedDevices]{};
  if (device_idx >= 0 && device_idx < kMaxCachedDevices) {
    int8_t v = cached[device_idx].load(std::memory_order_relaxed);
    if (v != 0) {
      return v > 0;
    }
    int major = 0;
    cudaError_t err = cudaDeviceGetAttribute(
        &major, cudaDevAttrComputeCapabilityMajor, device_idx);
    int8_t res = (err == cudaSuccess && major >= 9) ? 1 : -1;
    cached[device_idx].store(res, std::memory_order_relaxed);
    return res > 0;
  }
  int major = 0;
  cudaError_t err = cudaDeviceGetAttribute(
      &major, cudaDevAttrComputeCapabilityMajor, device_idx);
  return err == cudaSuccess && major >= 9;
#else
  (void)device_idx;
  return false;
#endif
}

template <typename KernelT, typename... Args>
inline void launch_with_pdl(KernelT kernel, dim3 grid, dim3 block,
                            cudaStream_t stream, bool use_pdl, Args... args) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
  if (use_pdl) {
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
    cudaLaunchKernelEx(&config, kernel, args...);
    return;
  }
#else
  (void)use_pdl;
#endif
  kernel<<<grid, block, 0, stream>>>(args...);
}
#endif

}  // namespace silu_bq_fast

// Fallback kernel for unaligned pointers (one thread block per (token, group)).
// Uses single-barrier warp-shuffle reduction and shares exact arithmetic with
// the vectorized kernel so outputs are bitwise identical.
template <typename scalar_t, typename scalar_out_t, bool is_scale_transposed,
          int32_t group_size>
__global__ void __launch_bounds__(group_size)
silu_and_mul_per_block_quant_kernel(
    scalar_out_t* __restrict__ out, float* __restrict__ scales,
    scalar_t const* __restrict__ input, float const* __restrict__ scale_ub,
    int32_t const hidden_size) {
  static_assert((group_size & (group_size - 1)) == 0,
                "group_size must be a power of 2 for correct reduction");
  constexpr int kNumWarps = group_size / silu_bq_fast::kWarpSize;

#if !defined(USE_ROCM) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaGridDependencySynchronize();
#endif

  int64_t const token_idx = blockIdx.x;
  int32_t const group_idx = blockIdx.y;
  int32_t const tid = threadIdx.x;
  int64_t const num_tokens = gridDim.x;
  int32_t const num_groups = gridDim.y;

  int64_t const input_stride = static_cast<int64_t>(hidden_size) * 2;
  int32_t const group_start = group_idx * group_size;

  scalar_t const* token_input_gate =
      input + token_idx * input_stride + group_start;
  scalar_t const* token_input_up = token_input_gate + hidden_size;
  scalar_out_t* token_output = out + token_idx * hidden_size + group_start;

  float const gate = static_cast<float>(token_input_gate[tid]);
  float const up = static_cast<float>(token_input_up[tid]);
  float const result = silu_bq_fast::fast_silu(gate) * up;

  float local_max = fabsf(result);
#pragma unroll
  for (int off = silu_bq_fast::kWarpSize / 2; off > 0; off >>= 1) {
    local_max = fmaxf(local_max, VLLM_SHFL_XOR_SYNC(local_max, off));
  }

  __shared__ float warp_max[kNumWarps];
  int const lane = tid & (silu_bq_fast::kWarpSize - 1);
  int const warp = tid / silu_bq_fast::kWarpSize;
  if (lane == 0) {
    warp_max[warp] = local_max;
  }
  __syncthreads();

  float group_max = warp_max[0];
#pragma unroll
  for (int w = 1; w < kNumWarps; ++w) {
    group_max = fmaxf(group_max, warp_max[w]);
  }

  float const group_scale =
      silu_bq_fast::compute_group_scale<scalar_out_t>(group_max, scale_ub);
  if (tid == 0) {
    float* group_scale_ptr =
        is_scale_transposed
            ? scales + static_cast<int64_t>(group_idx) * num_tokens + token_idx
            : scales + token_idx * num_groups + group_idx;
    *group_scale_ptr = group_scale;
  }

  float const inv_scale = silu_bq_fast::fast_rcp_ieee(group_scale);
  token_output[tid] =
      silu_bq_fast::quant_scalar<scalar_out_t>(result, inv_scale);

#if !defined(USE_ROCM) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// Zero-SMEM, zero-barrier sub-warp vectorized kernel for all aligned 16-bit
// inputs across both decode (kVec=8, adaptive blockDim.x in {32,64,128,256})
// and prefill (kVec=16, 16B uint4 stores, 2x ILP).
template <typename scalar_t, typename scalar_out_t, bool is_scale_transposed,
          int32_t group_size, int32_t kVec>
__global__ void __launch_bounds__(256)
silu_and_mul_per_block_quant_vec_kernel(
    scalar_out_t* __restrict__ out, float* __restrict__ scales,
    scalar_t const* __restrict__ input, float const* __restrict__ scale_ub,
    int32_t const hidden_size, silu_bq_fast::FastDivmodU32 const divmod_groups,
    int64_t const num_tokens, uint32_t const total_groups) {
  constexpr int kChunks = kVec / 8;
  constexpr int kLanes = group_size / kVec;
  static_assert(sizeof(scalar_t) == 2, "expects 16-bit input");
  static_assert(kVec == 8 || kVec == 16);
  static_assert(kLanes > 0 && kLanes <= 32 && (32 % kLanes) == 0);

#if !defined(USE_ROCM) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaGridDependencySynchronize();
#endif

  uint64_t const block_base = static_cast<uint64_t>(blockIdx.x) * blockDim.x;
  uint64_t const warp_gid0 =
      (block_base + (threadIdx.x & ~(silu_bq_fast::kWarpSize - 1))) / kLanes;
  if (warp_gid0 >= total_groups) {
    return;
  }

  uint64_t const gid64 = (block_base + threadIdx.x) / kLanes;
  int32_t const lane = static_cast<int32_t>(threadIdx.x) & (kLanes - 1);
  bool const valid = gid64 < total_groups;

  uint32_t t32 = 0;
  uint32_t g32 = 0;
  if (valid) {
    divmod_groups.divmod(static_cast<uint32_t>(gid64), t32, g32);
  }
  int64_t const token_idx = static_cast<int64_t>(t32);
  int32_t const group_idx = static_cast<int32_t>(g32);

  float r[kVec];
  float local_max = 0.0f;
  if (valid) {
    int64_t const in_off =
        token_idx * (static_cast<int64_t>(hidden_size) * 2) +
        static_cast<int64_t>(group_idx) * group_size + lane * kVec;
    uint4 g_raw[kChunks];
    uint4 u_raw[kChunks];
#pragma unroll
    for (int c = 0; c < kChunks; ++c) {
      g_raw[c] = *reinterpret_cast<uint4 const*>(input + in_off + c * 8);
      u_raw[c] =
          *reinterpret_cast<uint4 const*>(input + in_off + hidden_size + c * 8);
    }
#pragma unroll
    for (int c = 0; c < kChunks; ++c) {
      silu_bq_fast::silu_mul_chunk8<scalar_t>(g_raw[c], u_raw[c], r + c * 8,
                                              local_max);
    }
  }

#pragma unroll
  for (int off = kLanes / 2; off > 0; off >>= 1) {
    local_max =
        fmaxf(local_max, VLLM_SHFL_XOR_SYNC_WIDTH(local_max, off, kLanes));
  }

  if (!valid) {
    return;
  }

  float const group_scale =
      silu_bq_fast::compute_group_scale<scalar_out_t>(local_max, scale_ub);
  float const inv_scale = silu_bq_fast::fast_rcp_ieee(group_scale);

  int64_t const out_off = token_idx * hidden_size +
                          static_cast<int64_t>(group_idx) * group_size +
                          lane * kVec;
  if constexpr (kVec == 8) {
    *reinterpret_cast<uint2*>(out + out_off) =
        silu_bq_fast::quant_vec8<scalar_out_t>(r, inv_scale);
  } else {
    uint2 const lo = silu_bq_fast::quant_vec8<scalar_out_t>(r, inv_scale);
    uint2 const hi = silu_bq_fast::quant_vec8<scalar_out_t>(r + 8, inv_scale);
    *reinterpret_cast<uint4*>(out + out_off) =
        make_uint4(lo.x, lo.y, hi.x, hi.y);
  }

  if (lane == 0) {
    int32_t const num_groups = static_cast<int32_t>(divmod_groups.divisor);
    float* scale_ptr =
        is_scale_transposed
            ? scales + static_cast<int64_t>(group_idx) * num_tokens + token_idx
            : scales + token_idx * num_groups + group_idx;
    *scale_ptr = group_scale;
  }

#if !defined(USE_ROCM) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

}  // namespace vllm

void silu_and_mul_per_block_quant(torch::stable::Tensor& out,
                                  torch::stable::Tensor const& input,
                                  torch::stable::Tensor& scales,
                                  int64_t group_size,
                                  std::optional<torch::stable::Tensor> scale_ub,
                                  bool is_scale_transposed) {
  static torch::headeronly::ScalarType kFp8Type =
      is_fp8_ocp() ? torch::headeronly::ScalarType::Float8_e4m3fn
                   : torch::headeronly::ScalarType::Float8_e4m3fnuz;

  STD_TORCH_CHECK(out.scalar_type() == kFp8Type ||
                  out.scalar_type() == torch::headeronly::ScalarType::Char);
  STD_TORCH_CHECK(out.is_contiguous() && input.is_contiguous());
  STD_TORCH_CHECK(
      input.scalar_type() == torch::headeronly::ScalarType::Half ||
          input.scalar_type() == torch::headeronly::ScalarType::BFloat16,
      "Input must be FP16 or BF16");
  STD_TORCH_CHECK(scales.scalar_type() == torch::headeronly::ScalarType::Float);
  STD_TORCH_CHECK(group_size == 128 || group_size == 64,
                  "Unsupported group size: ", group_size);

  if (scale_ub.has_value()) {
    STD_TORCH_CHECK(out.scalar_type() == kFp8Type);
  }

  int32_t const hidden_size = static_cast<int32_t>(out.size(-1));
  int64_t const num_tokens = input.size(0);
  int32_t const num_groups = hidden_size / static_cast<int32_t>(group_size);

  STD_TORCH_CHECK(input.size(-1) == hidden_size * 2,
                  "input last dim must be 2x output hidden_size");
  STD_TORCH_CHECK(hidden_size % group_size == 0,
                  "hidden_size must be divisible by group_size");

  if (num_tokens == 0 || hidden_size == 0) {
    return;
  }

  int const device_idx = input.get_device_index();
  const torch::stable::accelerator::DeviceGuard device_guard(device_idx);
  const cudaStream_t stream = get_current_cuda_stream(device_idx);
#ifndef USE_ROCM
  bool const use_pdl = vllm::silu_bq_fast::device_supports_pdl(device_idx);
#endif

  int64_t const total_groups = num_tokens * num_groups;
  uintptr_t const in_addr = reinterpret_cast<uintptr_t>(input.const_data_ptr());
  uintptr_t const out_addr = reinterpret_cast<uintptr_t>(out.const_data_ptr());
  bool const fits_u32 =
      total_groups <=
      static_cast<int64_t>(std::numeric_limits<uint32_t>::max());
  bool const use_vec =
      fits_u32 && (in_addr % 16 == 0) && (out_addr % 8 == 0);
  bool const out_16b_aligned = (out_addr % 16 == 0);
  float const* scale_ub_ptr =
      scale_ub.has_value() ? scale_ub->const_data_ptr<float>() : nullptr;

  VLLM_STABLE_DISPATCH_HALF_TYPES(
      input.scalar_type(), "silu_and_mul_per_block_quant", [&] {
        using scalar_in_t = scalar_t;

        VLLM_STABLE_DISPATCH_QUANT_TYPES(
            out.scalar_type(), "silu_and_mul_per_block_quant", [&] {
              using scalar_out_t = scalar_t;

              VLLM_STABLE_DISPATCH_GROUP_SIZE(group_size, gs, [&] {
                VLLM_STABLE_DISPATCH_BOOL(
                    is_scale_transposed, transpose_scale, [&] {
                      if (use_vec) {
                        vllm::silu_bq_fast::FastDivmodU32 const divmod(
                            static_cast<uint32_t>(num_groups));
                        uint32_t const tg32 =
                            static_cast<uint32_t>(total_groups);
                        // Use kVec=16 (16B uint4 stores, 2x ILP) once grid
                        // reaches >= 256 full CTAs (>= 65536 threads).
                        constexpr int kLanes16 = gs / 16;
                        if (out_16b_aligned &&
                            total_groups * kLanes16 >= 65536) {
                          constexpr int kBlock16 = 256;
                          uint64_t const total_threads =
                              static_cast<uint64_t>(total_groups) * kLanes16;
                          dim3 vgrid(static_cast<unsigned>(
                              (total_threads + kBlock16 - 1) / kBlock16));
#ifndef USE_ROCM
                          vllm::silu_bq_fast::launch_with_pdl(
                              vllm::silu_and_mul_per_block_quant_vec_kernel<
                                  scalar_in_t, scalar_out_t, transpose_scale,
                                  gs, 16>,
                              vgrid, dim3(kBlock16), stream, use_pdl,
                              out.mutable_data_ptr<scalar_out_t>(),
                              scales.mutable_data_ptr<float>(),
                              input.const_data_ptr<scalar_in_t>(), scale_ub_ptr,
                              hidden_size, divmod, num_tokens, tg32);
#else
                          vllm::silu_and_mul_per_block_quant_vec_kernel<
                              scalar_in_t, scalar_out_t, transpose_scale, gs,
                              16><<<vgrid, kBlock16, 0, stream>>>(
                              out.mutable_data_ptr<scalar_out_t>(),
                              scales.mutable_data_ptr<float>(),
                              input.const_data_ptr<scalar_in_t>(), scale_ub_ptr,
                              hidden_size, divmod, num_tokens, tg32);
#endif
                          return;
                        }

                        constexpr int kLanes8 = gs / 8;
                        int const block_threads =
                            total_groups <= 256
                                ? 32
                                : (total_groups <= 1024
                                       ? 64
                                       : (total_groups <= 4096 ? 128 : 256));
                        uint64_t const total_threads =
                            static_cast<uint64_t>(total_groups) * kLanes8;
                        dim3 vgrid(static_cast<unsigned>(
                            (total_threads + block_threads - 1) /
                            block_threads));
#ifndef USE_ROCM
                        vllm::silu_bq_fast::launch_with_pdl(
                            vllm::silu_and_mul_per_block_quant_vec_kernel<
                                scalar_in_t, scalar_out_t, transpose_scale, gs,
                                8>,
                            vgrid, dim3(block_threads), stream, use_pdl,
                            out.mutable_data_ptr<scalar_out_t>(),
                            scales.mutable_data_ptr<float>(),
                            input.const_data_ptr<scalar_in_t>(), scale_ub_ptr,
                            hidden_size, divmod, num_tokens, tg32);
#else
                        vllm::silu_and_mul_per_block_quant_vec_kernel<
                            scalar_in_t, scalar_out_t, transpose_scale, gs, 8>
                            <<<vgrid, block_threads, 0, stream>>>(
                                out.mutable_data_ptr<scalar_out_t>(),
                                scales.mutable_data_ptr<float>(),
                                input.const_data_ptr<scalar_in_t>(),
                                scale_ub_ptr, hidden_size, divmod, num_tokens,
                                tg32);
#endif
                        return;
                      }

                      dim3 grid(static_cast<unsigned>(num_tokens),
                                static_cast<unsigned>(num_groups));
                      dim3 block(static_cast<unsigned>(gs));
#ifndef USE_ROCM
                      vllm::silu_bq_fast::launch_with_pdl(
                          vllm::silu_and_mul_per_block_quant_kernel<
                              scalar_in_t, scalar_out_t, transpose_scale, gs>,
                          grid, block, stream, use_pdl,
                          out.mutable_data_ptr<scalar_out_t>(),
                          scales.mutable_data_ptr<float>(),
                          input.const_data_ptr<scalar_in_t>(), scale_ub_ptr,
                          hidden_size);
#else
                      vllm::silu_and_mul_per_block_quant_kernel<
                          scalar_in_t, scalar_out_t, transpose_scale, gs>
                          <<<grid, block, 0, stream>>>(
                              out.mutable_data_ptr<scalar_out_t>(),
                              scales.mutable_data_ptr<float>(),
                              input.const_data_ptr<scalar_in_t>(), scale_ub_ptr,
                              hidden_size);
#endif
                    });
              });
            });
      });
}
