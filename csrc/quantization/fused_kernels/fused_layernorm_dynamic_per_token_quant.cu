
#include "../../torch_utils.h"

#include "../../dispatch_utils.h"
#include "core/cuda_compat.h"
#include "core/utils.hpp"
#include "layernorm_utils.cuh"
#include "quant_conversions.cuh"

#ifndef USE_ROCM
  #include <atomic>
  #include <cuda_bf16.h>
  #include <cuda_fp16.h>
  #include <cuda_fp8.h>
  #include <cstdint>
#endif

namespace vllm {

#ifndef USE_ROCM
namespace rms_quant_reg {

constexpr int kWarpSize = 32;

constexpr int next_pow2(int n) {
  int p = 1;
  while (p < n) p <<= 1;
  return p;
}

// Markstein FMA remainder refinement for exact IEEE-754 division v / s
// given precomputed inv_s = 1 / s (1 FMUL + 2 FFMA, zero MUFU/CALL/branch).
__device__ __forceinline__ float exact_div_via_rcp(float v, float s,
                                                   float inv_s) {
  float q = v * inv_s;
  float rem = fmaf(-q, s, v);
  return fmaf(rem, inv_s, q);
}

// Full-accuracy IEEE-754 reciprocal for positive normal floats
// (s >= min_scale): 1 MUFU.RCP + 1 Newton-Raphson FMA step (<= 0.5 ULP).
__device__ __forceinline__ float fast_rcp_ieee(float s) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(s));
  r = fmaf(r, fmaf(-s, r, 1.0f), r);
  return r;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    val += __shfl_xor_sync(0xffffffffu, val, offset);
  }
  return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
#pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, offset));
  }
  return val;
}

// Single-barrier block reduction supporting any multiple-of-32
// kBlockSize <= 1024. Every thread receives the exact bit-identical value.
template <int kBlockSize>
__device__ __forceinline__ float block_reduce_sum(float val,
                                                  float* __restrict__ s_buf) {
  constexpr int kNumWarps = kBlockSize / kWarpSize;
  static_assert(kBlockSize % kWarpSize == 0 && kNumWarps <= kWarpSize);
  val = warp_reduce_sum(val);
  if constexpr (kNumWarps == 1) {
    return val;
  } else {
    int const lane = threadIdx.x & (kWarpSize - 1);
    int const warp = threadIdx.x / kWarpSize;
    if (lane == 0) {
      s_buf[warp] = val;
    }
    __syncthreads();
    float w = (lane < kNumWarps) ? s_buf[lane] : 0.0f;
    constexpr int kRedPow2 = next_pow2(kNumWarps);
#pragma unroll
    for (int offset = kRedPow2 / 2; offset > 0; offset >>= 1) {
      w += __shfl_xor_sync(0xffffffffu, w, offset);
    }
    return __shfl_sync(0xffffffffu, w, 0);
  }
}

template <int kBlockSize>
__device__ __forceinline__ float block_reduce_max(float val,
                                                  float* __restrict__ s_buf) {
  constexpr int kNumWarps = kBlockSize / kWarpSize;
  static_assert(kBlockSize % kWarpSize == 0 && kNumWarps <= kWarpSize);
  val = warp_reduce_max(val);
  if constexpr (kNumWarps == 1) {
    return val;
  } else {
    int const lane = threadIdx.x & (kWarpSize - 1);
    int const warp = threadIdx.x / kWarpSize;
    if (lane == 0) {
      s_buf[warp] = val;
    }
    __syncthreads();
    float w = (lane < kNumWarps) ? s_buf[lane] : 0.0f;
    constexpr int kRedPow2 = next_pow2(kNumWarps);
#pragma unroll
    for (int offset = kRedPow2 / 2; offset > 0; offset >>= 1) {
      w = fmaxf(w, __shfl_xor_sync(0xffffffffu, w, offset));
    }
    return __shfl_sync(0xffffffffu, w, 0);
  }
}

template <typename scalar_t>
struct VecTraits;

template <>
struct VecTraits<torch::headeronly::BFloat16> {
  static constexpr int kVec = 8;
  using QuantStoreT = uint2;  // 8 bytes

  __device__ __forceinline__ static void unpack_to_float(uint4 raw,
                                                         float dst[8]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __nv_bfloat162 const* p = reinterpret_cast<__nv_bfloat162 const*>(&raw);
  #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 f = __bfloat1622float2(p[i]);
      dst[2 * i] = f.x;
      dst[2 * i + 1] = f.y;
    }
#else
    torch::headeronly::BFloat16 const* p =
        reinterpret_cast<torch::headeronly::BFloat16 const*>(&raw);
  #pragma unroll
    for (int i = 0; i < 8; ++i) {
      dst[i] = static_cast<float>(p[i]);
    }
#endif
  }

  __device__ __forceinline__ static uint4 pack_from_float(float const src[8]) {
    uint4 raw;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&raw);
  #pragma unroll
    for (int i = 0; i < 4; ++i) {
      p[i] = __float22bfloat162_rn(make_float2(src[2 * i], src[2 * i + 1]));
    }
#else
    torch::headeronly::BFloat16* p =
        reinterpret_cast<torch::headeronly::BFloat16*>(&raw);
  #pragma unroll
    for (int i = 0; i < 8; ++i) {
      p[i] = static_cast<torch::headeronly::BFloat16>(src[i]);
    }
#endif
    return raw;
  }

  // Matches static_cast<BFloat16>(x * rms) * w (rounding through BFloat16)
  // and returns unpacked float[8] plus local absmax in one pass.
  __device__ __forceinline__ static float norm_mul_to_float_and_absmax(
      float const x[8], float rms, uint4 w_raw, float y_out[8]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __nv_bfloat162 const* wp = reinterpret_cast<__nv_bfloat162 const*>(&w_raw);
    float m0 = 0.0f;
    float m1 = 0.0f;
  #pragma unroll
    for (int i = 0; i < 4; ++i) {
      __nv_bfloat162 xn = __float22bfloat162_rn(
          make_float2(x[2 * i] * rms, x[2 * i + 1] * rms));
      __nv_bfloat162 yb = __hmul2(xn, wp[i]);
      float2 yf = __bfloat1622float2(yb);
      y_out[2 * i] = yf.x;
      y_out[2 * i + 1] = yf.y;
      m0 = fmaxf(m0, fabsf(yf.x));
      m1 = fmaxf(m1, fabsf(yf.y));
    }
    return fmaxf(m0, m1);
#else
    torch::headeronly::BFloat16 const* wp =
        reinterpret_cast<torch::headeronly::BFloat16 const*>(&w_raw);
    float m = 0.0f;
  #pragma unroll
    for (int i = 0; i < 8; ++i) {
      float v = static_cast<float>(
          static_cast<torch::headeronly::BFloat16>(x[i] * rms) * wp[i]);
      y_out[i] = v;
      m = fmaxf(m, fabsf(v));
    }
    return m;
#endif
  }

  __device__ __forceinline__ static float norm_mul_raw_to_float_and_absmax(
      uint4 x_raw, float rms, uint4 w_raw, float y_out[8]) {
    float x[8];
    unpack_to_float(x_raw, x);
    return norm_mul_to_float_and_absmax(x, rms, w_raw, y_out);
  }

  __device__ __forceinline__ static uint4 norm_mul_packed(float const x[8],
                                                          float rms,
                                                          uint4 w_raw) {
    uint4 out;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __nv_bfloat162 const* wp = reinterpret_cast<__nv_bfloat162 const*>(&w_raw);
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out);
  #pragma unroll
    for (int i = 0; i < 4; ++i) {
      __nv_bfloat162 xn = __float22bfloat162_rn(
          make_float2(x[2 * i] * rms, x[2 * i + 1] * rms));
      op[i] = __hmul2(xn, wp[i]);
    }
#else
    torch::headeronly::BFloat16 const* wp =
        reinterpret_cast<torch::headeronly::BFloat16 const*>(&w_raw);
    torch::headeronly::BFloat16* op =
        reinterpret_cast<torch::headeronly::BFloat16*>(&out);
  #pragma unroll
    for (int i = 0; i < 8; ++i) {
      op[i] = static_cast<torch::headeronly::BFloat16>(x[i] * rms) * wp[i];
    }
#endif
    return out;
  }

  __device__ __forceinline__ static uint4 norm_mul_packed_from_raw(
      uint4 x_raw, float rms, uint4 w_raw) {
    float x[8];
    unpack_to_float(x_raw, x);
    return norm_mul_packed(x, rms, w_raw);
  }

  __device__ __forceinline__ static float sum_sq_from_raw(uint4 x_raw) {
    float x[8];
    unpack_to_float(x_raw, x);
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      ss = fmaf(x[i], x[i], ss);
    }
    return ss;
  }

  __device__ __forceinline__ static float absmax_from_packed(uint4 y_raw) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __nv_bfloat162 const* yp = reinterpret_cast<__nv_bfloat162 const*>(&y_raw);
    __nv_bfloat162 m0 = __hmax2(__habs2(yp[0]), __habs2(yp[1]));
    __nv_bfloat162 m1 = __hmax2(__habs2(yp[2]), __habs2(yp[3]));
    __nv_bfloat162 m = __hmax2(m0, m1);
    float2 mf = __bfloat1622float2(m);
    return fmaxf(mf.x, mf.y);
#else
    float y[8];
    unpack_to_float(y_raw, y);
    float m = 0.0f;
  #pragma unroll
    for (int i = 0; i < 8; ++i) {
      m = fmaxf(m, fabsf(y[i]));
    }
    return m;
#endif
  }
};

template <>
struct VecTraits<torch::headeronly::Half> {
  static constexpr int kVec = 8;
  using QuantStoreT = uint2;  // 8 bytes

  __device__ __forceinline__ static void unpack_to_float(uint4 raw,
                                                         float dst[8]) {
    __half2 const* p = reinterpret_cast<__half2 const*>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 f = __half22float2(p[i]);
      dst[2 * i] = f.x;
      dst[2 * i + 1] = f.y;
    }
  }

  __device__ __forceinline__ static uint4 pack_from_float(float const src[8]) {
    uint4 raw;
    __half2* p = reinterpret_cast<__half2*>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      p[i] = __float22half2_rn(make_float2(src[2 * i], src[2 * i + 1]));
    }
    return raw;
  }

  __device__ __forceinline__ static float norm_mul_to_float_and_absmax(
      float const x[8], float rms, uint4 w_raw, float y_out[8]) {
    __half2 const* wp = reinterpret_cast<__half2 const*>(&w_raw);
    float m0 = 0.0f;
    float m1 = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      __half2 xn =
          __float22half2_rn(make_float2(x[2 * i] * rms, x[2 * i + 1] * rms));
      __half2 yh = __hmul2(xn, wp[i]);
      float2 yf = __half22float2(yh);
      y_out[2 * i] = yf.x;
      y_out[2 * i + 1] = yf.y;
      m0 = fmaxf(m0, fabsf(yf.x));
      m1 = fmaxf(m1, fabsf(yf.y));
    }
    return fmaxf(m0, m1);
  }

  __device__ __forceinline__ static float norm_mul_raw_to_float_and_absmax(
      uint4 x_raw, float rms, uint4 w_raw, float y_out[8]) {
    float x[8];
    unpack_to_float(x_raw, x);
    return norm_mul_to_float_and_absmax(x, rms, w_raw, y_out);
  }

  __device__ __forceinline__ static uint4 norm_mul_packed(float const x[8],
                                                          float rms,
                                                          uint4 w_raw) {
    uint4 out;
    __half2 const* wp = reinterpret_cast<__half2 const*>(&w_raw);
    __half2* op = reinterpret_cast<__half2*>(&out);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      __half2 xn =
          __float22half2_rn(make_float2(x[2 * i] * rms, x[2 * i + 1] * rms));
      op[i] = __hmul2(xn, wp[i]);
    }
    return out;
  }

  __device__ __forceinline__ static uint4 norm_mul_packed_from_raw(
      uint4 x_raw, float rms, uint4 w_raw) {
    float x[8];
    unpack_to_float(x_raw, x);
    return norm_mul_packed(x, rms, w_raw);
  }

  __device__ __forceinline__ static float sum_sq_from_raw(uint4 x_raw) {
    float x[8];
    unpack_to_float(x_raw, x);
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      ss = fmaf(x[i], x[i], ss);
    }
    return ss;
  }

  __device__ __forceinline__ static float absmax_from_packed(uint4 y_raw) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __half2 const* yp = reinterpret_cast<__half2 const*>(&y_raw);
    __half2 m0 = __hmax2(__habs2(yp[0]), __habs2(yp[1]));
    __half2 m1 = __hmax2(__habs2(yp[2]), __habs2(yp[3]));
    __half2 m = __hmax2(m0, m1);
    float2 mf = __half22float2(m);
    return fmaxf(mf.x, mf.y);
#else
    float y[8];
    unpack_to_float(y_raw, y);
    float m = 0.0f;
  #pragma unroll
    for (int i = 0; i < 8; ++i) {
      m = fmaxf(m, fabsf(y[i]));
    }
    return m;
#endif
  }
};

template <typename scalar_out_t, bool kExactDiv>
__device__ __forceinline__ uint32_t quant4_to_u32(float v0, float v1,
                                                  float v2, float v3,
                                                  float scale,
                                                  float scale_inv) {
  auto scale_val = [&](float v) -> float {
    if constexpr (kExactDiv) {
      return exact_div_via_rcp(v, scale, scale_inv);
    } else {
      return v * scale_inv;
    }
  };
  if constexpr (std::is_same_v<scalar_out_t,
                               torch::headeronly::Float8_e4m3fn>) {
  #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    float2 a = make_float2(scale_val(v0), scale_val(v1));
    float2 b = make_float2(scale_val(v2), scale_val(v3));
    uint16_t q01 = __nv_cvt_float2_to_fp8x2(a, __NV_SATFINITE, __NV_E4M3);
    uint16_t q23 = __nv_cvt_float2_to_fp8x2(b, __NV_SATFINITE, __NV_E4M3);
    return static_cast<uint32_t>(q01) | (static_cast<uint32_t>(q23) << 16);
  #else
    scalar_out_t q[4];
    q[0] = scaled_fp8_conversion<true, scalar_out_t>(scale_val(v0), 1.0f);
    q[1] = scaled_fp8_conversion<true, scalar_out_t>(scale_val(v1), 1.0f);
    q[2] = scaled_fp8_conversion<true, scalar_out_t>(scale_val(v2), 1.0f);
    q[3] = scaled_fp8_conversion<true, scalar_out_t>(scale_val(v3), 1.0f);
    uint32_t out;
    memcpy(&out, q, 4);
    return out;
  #endif
  } else {
    auto q_fn = [&](float v) -> uint32_t {
      uint32_t dst;
      asm volatile("cvt.rni.sat.s8.f32 %0, %1;"
                   : "=r"(dst)
                   : "f"(v * scale_inv));
      return dst & 0xffu;
    };
    return q_fn(v0) | (q_fn(v1) << 8) | (q_fn(v2) << 16) | (q_fn(v3) << 24);
  }
}

template <typename scalar_out_t, bool kExactDiv>
__device__ __forceinline__ uint2 quant8_floats(float const y[8], float scale,
                                               float scale_inv) {
  uint2 res;
  res.x = quant4_to_u32<scalar_out_t, kExactDiv>(y[0], y[1], y[2], y[3], scale,
                                                 scale_inv);
  res.y = quant4_to_u32<scalar_out_t, kExactDiv>(y[4], y[5], y[6], y[7], scale,
                                                 scale_inv);
  return res;
}

template <typename scalar_t, typename scalar_out_t, bool kExactDiv>
__device__ __forceinline__ uint2 quant8_packed(uint4 y_raw, float scale,
                                               float scale_inv) {
  float y[8];
  VecTraits<scalar_t>::unpack_to_float(y_raw, y);
  return quant8_floats<scalar_out_t, kExactDiv>(y, scale, scale_inv);
}

// Single-pass register-resident RMSNorm + per-block (64/128) FP8/INT8 quant
// for 16-bit (BF16/FP16) activations.
// Eliminates 2 of 3 global passes over input/residual and 1 of 2 passes over
// weight, reduces per-group absmax in registers via sub-warp shuffles (zero
// extra SMEM/barriers), packs 64-bit stores, and enables Hopper+ PDL.
template <typename scalar_t, typename scalar_out_t, bool has_residual,
          int32_t group_size, int kBlockSize, int kMaxChunks>
__global__ void __launch_bounds__(kBlockSize)
rms_norm_per_block_quant_reg_kernel(
    scalar_out_t* __restrict__ out, float* __restrict__ scales,
    scalar_t const* __restrict__ input, scalar_t const* __restrict__ weight,
    float const* __restrict__ scale_ub, float const var_epsilon,
    float const inv_hidden_size, int32_t const hidden_size,
    int64_t const input_stride, scalar_t* __restrict__ residual,
    int64_t const scale_tok_stride, int64_t const scale_grp_stride) {
  using Traits = VecTraits<scalar_t>;
  constexpr int kVec = 8;
  constexpr int kLanesPerGroup = group_size / kVec;
  static_assert(kLanesPerGroup == 8 || kLanesPerGroup == 16);
  constexpr bool kStoreFp32Cache = (has_residual || kMaxChunks == 1);
  float const kQmax = static_cast<float>(quant_type_max_v<scalar_out_t>);
  float const kInvQmax = 1.0f / kQmax;
  float const kMinScale = min_scaling_factor<scalar_out_t>::val();

  int64_t const token_idx = blockIdx.x;
  int const tid = threadIdx.x;
  int32_t const num_vecs = hidden_size / kVec;

  uint4 const* __restrict__ in_vec =
      reinterpret_cast<uint4 const*>(input + token_idx * input_stride);
  uint4 const* __restrict__ w_vec = reinterpret_cast<uint4 const*>(weight);
  uint2* __restrict__ out_vec =
      reinterpret_cast<uint2*>(out + token_idx * hidden_size);
  uint4* __restrict__ res_vec =
      has_residual
          ? reinterpret_cast<uint4*>(residual + token_idx * hidden_size)
          : nullptr;

  #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaGridDependencySynchronize();
  #endif

  float x_f_cache[kStoreFp32Cache ? kMaxChunks : 1][kStoreFp32Cache ? kVec : 1];
  uint4 x_raw_cache[kStoreFp32Cache ? 1 : kMaxChunks];

  float ss = 0.0f;

#pragma unroll
  for (int c = 0; c < kMaxChunks; ++c) {
    int const idx = tid + c * kBlockSize;
    if (idx < num_vecs) {
      uint4 in_raw = in_vec[idx];
      if constexpr (has_residual) {
        uint4 res_raw = res_vec[idx];
        float xf[kVec];
        float rf[kVec];
        Traits::unpack_to_float(in_raw, xf);
        Traits::unpack_to_float(res_raw, rf);
#pragma unroll
        for (int j = 0; j < kVec; ++j) {
          xf[j] += rf[j];
          ss = fmaf(xf[j], xf[j], ss);
          x_f_cache[c][j] = xf[j];
        }
        res_vec[idx] = Traits::pack_from_float(xf);
      } else if constexpr (kStoreFp32Cache) {
        float xf[kVec];
        Traits::unpack_to_float(in_raw, xf);
#pragma unroll
        for (int j = 0; j < kVec; ++j) {
          ss = fmaf(xf[j], xf[j], ss);
          x_f_cache[c][j] = xf[j];
        }
      } else {
        x_raw_cache[c] = in_raw;
        ss += Traits::sum_sq_from_raw(in_raw);
      }
    }
  }

  __shared__ float s_sum[kBlockSize > kWarpSize ? kWarpSize : 1];
  float const total_ss = block_reduce_sum<kBlockSize>(ss, s_sum);
  float const rms = rsqrtf(
      exact_div_via_rcp(total_ss, static_cast<float>(hidden_size),
                        inv_hidden_size) +
      var_epsilon);

  int const lane_in_group = tid & (kLanesPerGroup - 1);
  // Branchless upper bound (+inf when scale_ub is null).
  float const ub = scale_ub ? *scale_ub : __int_as_float(0x7f800000);

#pragma unroll
  for (int c = 0; c < kMaxChunks; ++c) {
    int const idx = tid + c * kBlockSize;
    bool const active = idx < num_vecs;
    float y[kVec];
    float local_max = 0.0f;

    if (active) {
      uint4 w_raw = w_vec[idx];
      if constexpr (kStoreFp32Cache) {
        local_max =
            Traits::norm_mul_to_float_and_absmax(x_f_cache[c], rms, w_raw, y);
      } else {
        local_max = Traits::norm_mul_raw_to_float_and_absmax(x_raw_cache[c],
                                                             rms, w_raw, y);
      }
    }

    // Unconditional sub-warp reduction (synccheck-safe even on partial tail).
#pragma unroll
    for (int off = kLanesPerGroup / 2; off > 0; off >>= 1) {
      local_max = fmaxf(
          local_max,
          __shfl_xor_sync(0xffffffffu, local_max, off, kLanesPerGroup));
    }

    float scale_inv = 0.0f;
    if (lane_in_group == 0) {
      float s = fmaxf(exact_div_via_rcp(fminf(local_max, ub), kQmax, kInvQmax),
                      kMinScale);
      if (active) {
        int32_t const group_id = idx / kLanesPerGroup;
        scales[token_idx * scale_tok_stride +
               static_cast<int64_t>(group_id) * scale_grp_stride] = s;
      }
      scale_inv = fast_rcp_ieee(s);
    }
    scale_inv = __shfl_sync(0xffffffffu, scale_inv, 0, kLanesPerGroup);

    if (active) {
      out_vec[idx] = quant8_floats<scalar_out_t, false>(y, 0.0f, scale_inv);
    }
  }

  #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaTriggerProgrammaticLaunchCompletion();
  #endif
}

// Single-pass register-resident RMSNorm + dynamic per-token FP8/INT8 quant
// for 16-bit (BF16/FP16) activations.
template <typename scalar_t, typename scalar_out_t, bool has_residual,
          int kBlockSize, int kMaxChunks>
__global__ void __launch_bounds__(kBlockSize)
rms_norm_dynamic_per_token_quant_reg_kernel(
    scalar_out_t* __restrict__ out, float* __restrict__ scales,
    scalar_t const* __restrict__ input, scalar_t const* __restrict__ weight,
    float const* __restrict__ scale_ub, float const var_epsilon,
    float const inv_hidden_size, int32_t const hidden_size,
    int64_t const input_stride, scalar_t* __restrict__ residual) {
  using Traits = VecTraits<scalar_t>;
  constexpr int kVec = 8;
  constexpr bool kStoreFp32Cache = (has_residual || kMaxChunks == 1);
  constexpr bool kDirectFloatY = (kMaxChunks == 1);
  // Keep exact IEEE division semantics for per-token FP8 (FBGemm parity),
  // computed via 3-op Markstein FMA refinement instead of per-element FDIV.
  constexpr bool kExactDiv = !std::is_same_v<scalar_out_t, int8_t>;
  float const kQmax = static_cast<float>(quant_type_max_v<scalar_out_t>);
  float const kInvQmax = 1.0f / kQmax;
  float const kMinScale = min_scaling_factor<scalar_out_t>::val();

  int64_t const token_idx = blockIdx.x;
  int const tid = threadIdx.x;
  int32_t const num_vecs = hidden_size / kVec;

  uint4 const* __restrict__ in_vec =
      reinterpret_cast<uint4 const*>(input + token_idx * input_stride);
  uint4 const* __restrict__ w_vec = reinterpret_cast<uint4 const*>(weight);
  uint2* __restrict__ out_vec =
      reinterpret_cast<uint2*>(out + token_idx * hidden_size);
  uint4* __restrict__ res_vec =
      has_residual
          ? reinterpret_cast<uint4*>(residual + token_idx * hidden_size)
          : nullptr;

  #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaGridDependencySynchronize();
  #endif

  float x_f_cache[kStoreFp32Cache ? kMaxChunks : 1][kStoreFp32Cache ? kVec : 1];
  uint4 y_cache[kDirectFloatY ? 1 : kMaxChunks];

  float ss = 0.0f;

#pragma unroll
  for (int c = 0; c < kMaxChunks; ++c) {
    int const idx = tid + c * kBlockSize;
    if (idx < num_vecs) {
      uint4 in_raw = in_vec[idx];
      if constexpr (has_residual) {
        uint4 res_raw = res_vec[idx];
        float xf[kVec];
        float rf[kVec];
        Traits::unpack_to_float(in_raw, xf);
        Traits::unpack_to_float(res_raw, rf);
#pragma unroll
        for (int j = 0; j < kVec; ++j) {
          xf[j] += rf[j];
          ss = fmaf(xf[j], xf[j], ss);
          x_f_cache[c][j] = xf[j];
        }
        res_vec[idx] = Traits::pack_from_float(xf);
      } else if constexpr (kStoreFp32Cache) {
        float xf[kVec];
        Traits::unpack_to_float(in_raw, xf);
#pragma unroll
        for (int j = 0; j < kVec; ++j) {
          ss = fmaf(xf[j], xf[j], ss);
          x_f_cache[c][j] = xf[j];
        }
      } else {
        y_cache[c] = in_raw;
        ss += Traits::sum_sq_from_raw(in_raw);
      }
    }
  }

  __shared__ float s_sum[kBlockSize > kWarpSize ? kWarpSize : 1];
  __shared__ float s_max[kBlockSize > kWarpSize ? kWarpSize : 1];
  float const total_ss = block_reduce_sum<kBlockSize>(ss, s_sum);
  float const rms = rsqrtf(
      exact_div_via_rcp(total_ss, static_cast<float>(hidden_size),
                        inv_hidden_size) +
      var_epsilon);

  float local_max = 0.0f;
  float y_direct[kDirectFloatY ? kVec : 1];
#pragma unroll
  for (int c = 0; c < kMaxChunks; ++c) {
    int const idx = tid + c * kBlockSize;
    if (idx < num_vecs) {
      uint4 w_raw = w_vec[idx];
      if constexpr (kDirectFloatY) {
        local_max = Traits::norm_mul_to_float_and_absmax(x_f_cache[0], rms,
                                                         w_raw, y_direct);
      } else {
        uint4 y_packed;
        if constexpr (kStoreFp32Cache) {
          y_packed = Traits::norm_mul_packed(x_f_cache[c], rms, w_raw);
        } else {
          y_packed = Traits::norm_mul_packed_from_raw(y_cache[c], rms, w_raw);
        }
        y_cache[c] = y_packed;
        local_max = fmaxf(local_max, Traits::absmax_from_packed(y_packed));
      }
    }
  }

  float const block_max = block_reduce_max<kBlockSize>(local_max, s_max);
  float const ub = scale_ub ? *scale_ub : __int_as_float(0x7f800000);
  float const s = fmaxf(
      exact_div_via_rcp(fminf(block_max, ub), kQmax, kInvQmax), kMinScale);

  if (tid == 0) {
    scales[token_idx] = s;
  }

  float const scale_inv = fast_rcp_ieee(s);

#pragma unroll
  for (int c = 0; c < kMaxChunks; ++c) {
    int const idx = tid + c * kBlockSize;
    if (idx < num_vecs) {
      if constexpr (kDirectFloatY) {
        out_vec[idx] =
            quant8_floats<scalar_out_t, kExactDiv>(y_direct, s, scale_inv);
      } else {
        out_vec[idx] =
            quant8_packed<scalar_t, scalar_out_t, kExactDiv>(y_cache[c], s,
                                                             scale_inv);
      }
    }
  }

  #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaTriggerProgrammaticLaunchCompletion();
  #endif
}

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

inline bool can_use_reg_path_16bit(void const* input, void const* weight,
                                   void const* out, void const* residual,
                                   int32_t hidden_size, int64_t input_stride) {
  constexpr int kVec = 8;
  if (hidden_size <= 0 || (hidden_size % kVec) != 0 ||
      (input_stride % kVec) != 0) {
    return false;
  }
  int32_t const num_vecs = hidden_size / kVec;
  if (num_vecs > 2048) {
    return false;
  }
  auto aligned16 = [](void const* p) {
    return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0;
  };
  if (!aligned16(input) || !aligned16(weight)) {
    return false;
  }
  if (residual != nullptr && !aligned16(residual)) {
    return false;
  }
  if ((reinterpret_cast<std::uintptr_t>(out) & 7u) != 0) {
    return false;
  }
  return true;
}

template <typename LaunchFn>
inline void dispatch_block_schedule(int32_t num_vecs, int64_t num_tokens,
                                    bool batch_invariant, LaunchFn&& launch) {
  if (num_vecs <= 128) {
    launch(std::integral_constant<int, 128>{},
           std::integral_constant<int, 1>{});
  } else if (num_vecs <= 256) {
    launch(std::integral_constant<int, 256>{},
           std::integral_constant<int, 1>{});
  } else if (num_vecs <= 512) {
    if (!batch_invariant && num_tokens < 256) {
      launch(std::integral_constant<int, 512>{},
             std::integral_constant<int, 1>{});
    } else {
      launch(std::integral_constant<int, 256>{},
             std::integral_constant<int, 2>{});
    }
  } else if (num_vecs <= 640) {
    launch(std::integral_constant<int, 320>{},
           std::integral_constant<int, 2>{});
  } else if (num_vecs <= 1024) {
    launch(std::integral_constant<int, 512>{},
           std::integral_constant<int, 2>{});
  } else {
    launch(std::integral_constant<int, 512>{},
           std::integral_constant<int, 4>{});
  }
}

}  // namespace rms_quant_reg
#endif  // !USE_ROCM

template <typename scalar_t, typename scalar_out_t, bool has_residual = false>
__device__ void rms_norm_dynamic_per_token_quant_vec(
    scalar_out_t* __restrict__ out,       // [..., hidden_size]
    float* __restrict__ scales,           // [num_tokens]
    scalar_t const* __restrict__ input,   // [..., hidden_size]
    scalar_t const* __restrict__ weight,  // [hidden_size]
    float const* scale_ub, float const var_epsilon, int32_t const hidden_size,
    int32_t const input_stride, scalar_t* __restrict__ residual = nullptr) {
  float rms = 0.0f;
  float token_scale = 0.0f;

  // Compute rms
  vllm::vectorized::compute_rms<scalar_t, has_residual>(
      &rms, input, hidden_size, input_stride, var_epsilon, residual);

  // Compute scale
  vllm::vectorized::compute_dynamic_per_token_scales<scalar_t, scalar_out_t,
                                                     has_residual>(
      &token_scale, scales, input, weight, rms, scale_ub, hidden_size,
      input_stride, residual);

  // RMS Norm + Quant
  if constexpr (std::is_same_v<scalar_out_t, int8_t>) {
    token_scale = 1.0f / token_scale;
    vllm::vectorized::norm_and_quant<scalar_t, scalar_out_t, true,
                                     has_residual>(out, input, weight, rms,
                                                   &token_scale, hidden_size,
                                                   input_stride, residual);
  } else {
    // FP8 - Do not invert token_scale for exact match with FBGemm
    vllm::vectorized::norm_and_quant<scalar_t, scalar_out_t, false,
                                     has_residual>(out, input, weight, rms,
                                                   &token_scale, hidden_size,
                                                   input_stride, residual);
  }
}

// RMS norm + quant kernel
template <typename scalar_t, typename scalar_out_t, bool has_residual = false>
__global__ void rms_norm_dynamic_per_token_quant_kernel(
    scalar_out_t* __restrict__ out,       // [..., hidden_size]
    float* __restrict__ scales,           // [num_tokens]
    scalar_t const* __restrict__ input,   // [..., hidden_size]
    scalar_t const* __restrict__ weight,  // [hidden_size]
    float const* scale_ub, float const var_epsilon, int32_t const hidden_size,
    int32_t const input_stride, scalar_t* __restrict__ residual = nullptr) {
  // For vectorization, token_input and token_output pointers need to be
  // aligned at 8-byte and 4-byte addresses respectively.
  bool const can_vectorize = hidden_size % 4 == 0 and input_stride % 4 == 0;

  if (can_vectorize) {
    return rms_norm_dynamic_per_token_quant_vec<scalar_t, scalar_out_t,
                                                has_residual>(
        out, scales, input, weight, scale_ub, var_epsilon, hidden_size,
        input_stride, residual);
  }

  float rms = 0.0f;
  float token_scale = 0.0f;

  // Compute RMS
  vllm::compute_rms<scalar_t, has_residual>(
      &rms, input, hidden_size, input_stride, var_epsilon, residual);
  // Compute Scale
  vllm::compute_dynamic_per_token_scales<scalar_t, scalar_out_t, has_residual>(
      &token_scale, scales, input, weight, rms, scale_ub, hidden_size,
      input_stride, residual);

  // RMS Norm + Quant
  if constexpr (std::is_same_v<scalar_out_t, int8_t>) {
    token_scale = 1.0f / token_scale;
    vllm::norm_and_quant<scalar_t, scalar_out_t, true, has_residual>(
        out, input, weight, rms, &token_scale, hidden_size, input_stride,
        residual);
  } else {
    // FP8 - Do not invert s_token_scale for exact match with FBGemm
    vllm::norm_and_quant<scalar_t, scalar_out_t, false, has_residual>(
        out, input, weight, rms, &token_scale, hidden_size, input_stride,
        residual);
  }
}

// RMS norm + quant kernel
template <typename scalar_t, typename scalar_out_t, bool has_residual = false,
          bool is_scale_transposed = false, int32_t group_size = 0>
__global__ void rms_norm_per_block_quant_kernel(
    scalar_out_t* __restrict__ out,  // [..., hidden_size]
    float* __restrict__ scales,      // [num_tokens, hidden_size / group_size]
                                     // or
                                     // [hidden_size / group_size, num_tokens]
    scalar_t const* __restrict__ input,   // [..., hidden_size]
    scalar_t const* __restrict__ weight,  // [hidden_size]
    float const* scale_ub, float const var_epsilon, int32_t const hidden_size,
    int32_t const input_stride, scalar_t* __restrict__ residual = nullptr,
    int64_t outer_scale_stride = 1) {
  float rms;
  // Compute RMS
  // Always able to vectorize due to constraints on hidden_size
  vllm::vectorized::compute_rms<scalar_t, has_residual>(
      &rms, input, hidden_size, input_stride, var_epsilon, residual);

  // Compute Scale
  // Always able to vectorize due to constraints on hidden_size and group_size
  vllm::vectorized::compute_dynamic_per_token_scales<
      scalar_t, scalar_out_t, has_residual, is_scale_transposed, group_size>(
      nullptr, scales, input, weight, rms, scale_ub, hidden_size, input_stride,
      residual, outer_scale_stride);

  // RMS Norm + Quant
  // Always able to vectorize due to constraints on hidden_size
  // For int8, don't invert token_scale here: do it inside the norm_and_quant
  // kernel. We do it because particular elements of token_scale can be shared
  // between multiple threads, so this way, we avoid extra synchronization
  // overhead.
  vllm::vectorized::norm_and_quant<
      scalar_t, scalar_out_t, std::is_same_v<scalar_out_t, int8_t>,
      has_residual, is_scale_transposed, group_size>(
      out, input, weight, rms, scales, hidden_size, input_stride, residual,
      outer_scale_stride);
}

}  // namespace vllm

// Residual add + RMS norm + dynamic per token
template <typename scalar_in_t>
void rms_norm_dynamic_per_token_quant_dispatch(
    torch::stable::Tensor& out,           // [..., hidden_size]
    torch::stable::Tensor const& input,   // [..., hidden_size]
    torch::stable::Tensor const& weight,  // [hidden_size]
    torch::stable::Tensor& scales,        // [num_tokens]
    double const var_epsilon,  // Variance epsilon used in norm calculation
    std::optional<torch::stable::Tensor> const& scale_ub,
    std::optional<torch::stable::Tensor>& residual) {
  int32_t hidden_size = input.size(-1);
  int64_t input_stride =
      torch::stable::view(input, {-1, hidden_size}).stride(0);
  int64_t num_tokens = input.numel() / hidden_size;
  if (num_tokens == 0) {
    return;
  }

  const int device_idx = input.get_device_index();
  const torch::stable::accelerator::DeviceGuard device_guard(device_idx);
  const cudaStream_t stream = get_current_cuda_stream();

#ifndef USE_ROCM
  if constexpr (sizeof(scalar_in_t) == 2) {
    void const* in_ptr = input.const_data_ptr();
    void const* w_ptr = weight.const_data_ptr();
    void* out_ptr = out.mutable_data_ptr();
    void* res_ptr =
        residual.has_value() ? residual->mutable_data_ptr() : nullptr;

    if (vllm::rms_quant_reg::can_use_reg_path_16bit(
            in_ptr, w_ptr, out_ptr, res_ptr, hidden_size, input_stride)) {
      int32_t const num_vecs = hidden_size / 8;
      float const inv_hidden_size = 1.0f / static_cast<float>(hidden_size);
      bool const batch_invariant_launch = vllm::vllm_is_batch_invariant();
      bool const use_pdl = vllm::rms_quant_reg::device_supports_pdl(device_idx);
      dim3 grid(num_tokens);

      vllm::rms_quant_reg::dispatch_block_schedule(
          num_vecs, num_tokens, batch_invariant_launch,
          [&](auto block_tag, auto chunks_tag) {
            constexpr int kBS = decltype(block_tag)::value;
            constexpr int kMC = decltype(chunks_tag)::value;
            VLLM_STABLE_DISPATCH_BOOL(residual.has_value(), has_residual, [&] {
              VLLM_STABLE_DISPATCH_QUANT_TYPES(
                  out.scalar_type(),
                  "rms_norm_dynamic_per_token_quant_reg_kernel", [&] {
                    vllm::rms_quant_reg::launch_with_pdl(
                        vllm::rms_quant_reg::
                            rms_norm_dynamic_per_token_quant_reg_kernel<
                                scalar_in_t, scalar_t, has_residual, kBS, kMC>,
                        grid, dim3(kBS), stream, use_pdl,
                        out.mutable_data_ptr<scalar_t>(),
                        scales.mutable_data_ptr<float>(),
                        input.const_data_ptr<scalar_in_t>(),
                        weight.const_data_ptr<scalar_in_t>(),
                        scale_ub.has_value() ? scale_ub->const_data_ptr<float>()
                                             : nullptr,
                        static_cast<float>(var_epsilon), inv_hidden_size,
                        hidden_size, input_stride,
                        has_residual ? residual->mutable_data_ptr<scalar_in_t>()
                                     : nullptr);
                  });
            });
          });
      return;
    }
  }
#endif

  dim3 grid(num_tokens);
  dim3 block(std::min(hidden_size, 1024));

  VLLM_STABLE_DISPATCH_BOOL(residual.has_value(), has_residual, [&] {
    VLLM_STABLE_DISPATCH_QUANT_TYPES(
        out.scalar_type(), "rms_norm_dynamic_per_token_quant_kernel", [&] {
          vllm::rms_norm_dynamic_per_token_quant_kernel<scalar_in_t, scalar_t,
                                                        has_residual>
              <<<grid, block, 0, stream>>>(
                  out.mutable_data_ptr<scalar_t>(),
                  scales.mutable_data_ptr<float>(),
                  input.const_data_ptr<scalar_in_t>(),
                  weight.const_data_ptr<scalar_in_t>(),
                  scale_ub.has_value() ? scale_ub->const_data_ptr<float>()
                                       : nullptr,
                  var_epsilon, hidden_size, static_cast<int32_t>(input_stride),
                  has_residual ? residual->mutable_data_ptr<scalar_in_t>()
                               : nullptr);
        });
  });
}

void rms_norm_dynamic_per_token_quant(
    torch::stable::Tensor& out,           // [..., hidden_size]
    torch::stable::Tensor const& input,   // [..., hidden_size]
    torch::stable::Tensor const& weight,  // [hidden_size]
    torch::stable::Tensor& scales,        // [num_tokens]
    double const var_epsilon,  // Variance epsilon used in norm calculation
    std::optional<torch::stable::Tensor> scale_ub,
    std::optional<torch::stable::Tensor> residual) {
  static torch::headeronly::ScalarType kFp8Type =
      is_fp8_ocp() ? torch::headeronly::ScalarType::Float8_e4m3fn
                   : torch::headeronly::ScalarType::Float8_e4m3fnuz;
  STD_TORCH_CHECK(out.scalar_type() == kFp8Type ||
                  out.scalar_type() == torch::headeronly::ScalarType::Char);
  STD_TORCH_CHECK(out.is_contiguous());
  STD_TORCH_CHECK(input.stride(-1) == 1,
                  "Input must be contiguous in the last dimension");

  if (scale_ub.has_value()) {
    STD_TORCH_CHECK(out.scalar_type() == kFp8Type);
  }
  STD_TORCH_CHECK(weight.scalar_type() == input.scalar_type());
  STD_TORCH_CHECK(scales.scalar_type() == torch::headeronly::ScalarType::Float);
  if (residual) {
    STD_TORCH_CHECK(residual->scalar_type() == input.scalar_type());
    STD_TORCH_CHECK(residual->is_contiguous());
  }

  VLLM_STABLE_DISPATCH_FLOATING_TYPES(
      input.scalar_type(), "rms_norm_dynamic_per_token_quant_dispatch", [&] {
        rms_norm_dynamic_per_token_quant_dispatch<scalar_t>(
            out, input, weight, scales, var_epsilon, scale_ub, residual);
      });
}

// Residual add + RMS norm + dynamic per block
void rms_norm_per_block_quant_dispatch(
    torch::stable::Tensor& out,           // [..., hidden_size]
    torch::stable::Tensor const& input,   // [..., hidden_size]
    torch::stable::Tensor const& weight,  // [hidden_size]
    torch::stable::Tensor& scales,        // [num_tokens, hidden_size /
                                          // group_size] or
                                          // [hidden_size / group_size,
                                          // num_tokens]
    int32_t group_size,
    double const var_epsilon,  // Variance epsilon used in norm calculation
    std::optional<torch::stable::Tensor> const& scale_ub,
    std::optional<torch::stable::Tensor>& residual, bool is_scale_transposed) {
  int32_t hidden_size = input.size(-1);
  int64_t input_stride =
      torch::stable::view(input, {-1, hidden_size}).stride(0);

  STD_TORCH_CHECK(hidden_size % 4 == 0,
                  "Hidden size must be divisible by 4 for vectorized access");
  STD_TORCH_CHECK(input_stride % 4 == 0,
                  "Input stride must be divisible by 4 for vectorized access");
  STD_TORCH_CHECK(group_size % 4 == 0,
                  "Group size must be divisible by 4 for vectorized access");

  int64_t num_tokens = input.numel() / hidden_size;
  if (num_tokens == 0) {
    return;
  }

  dim3 grid(num_tokens);
  const bool batch_invariant_launch = vllm::vllm_is_batch_invariant();
  const int device_idx = input.get_device_index();
  const torch::stable::accelerator::DeviceGuard device_guard(device_idx);
  const cudaStream_t stream = get_current_cuda_stream();

  VLLM_STABLE_DISPATCH_FLOATING_TYPES(
      input.scalar_type(), "rms_norm_per_block_quant_fp_dispatch", [&] {
        using scalar_in_t = scalar_t;
#ifndef USE_ROCM
        if constexpr (sizeof(scalar_in_t) == 2) {
          void const* in_ptr = input.const_data_ptr();
          void const* w_ptr = weight.const_data_ptr();
          void* out_ptr = out.mutable_data_ptr();
          void* res_ptr =
              residual.has_value() ? residual->mutable_data_ptr() : nullptr;

          if (vllm::rms_quant_reg::can_use_reg_path_16bit(
                  in_ptr, w_ptr, out_ptr, res_ptr, hidden_size, input_stride)) {
            int32_t const num_vecs = hidden_size / 8;
            float const inv_hidden_size =
                1.0f / static_cast<float>(hidden_size);
            bool const use_pdl =
                vllm::rms_quant_reg::device_supports_pdl(device_idx);
            int64_t const outer_scale_stride =
                std::max<int64_t>(scales.stride(1), 1);
            int64_t const scale_rows =
                (num_tokens + outer_scale_stride - 1) / outer_scale_stride *
                outer_scale_stride;
            int64_t const scale_tok_stride =
                is_scale_transposed ? 1 : (hidden_size / group_size);
            int64_t const scale_grp_stride =
                is_scale_transposed ? scale_rows : 1;

            vllm::rms_quant_reg::dispatch_block_schedule(
                num_vecs, num_tokens, batch_invariant_launch,
                [&](auto block_tag, auto chunks_tag) {
                  constexpr int kBS = decltype(block_tag)::value;
                  constexpr int kMC = decltype(chunks_tag)::value;
                  VLLM_STABLE_DISPATCH_GROUP_SIZE(group_size, gs, [&] {
                    VLLM_STABLE_DISPATCH_BOOL(
                        residual.has_value(), has_residual, [&] {
                          VLLM_STABLE_DISPATCH_QUANT_TYPES(
                              out.scalar_type(),
                              "rms_norm_per_block_quant_reg_kernel", [&] {
                                vllm::rms_quant_reg::launch_with_pdl(
                                    vllm::rms_quant_reg::
                                        rms_norm_per_block_quant_reg_kernel<
                                            scalar_in_t, scalar_t, has_residual,
                                            gs, kBS, kMC>,
                                    grid, dim3(kBS), stream, use_pdl,
                                    out.mutable_data_ptr<scalar_t>(),
                                    scales.mutable_data_ptr<float>(),
                                    input.const_data_ptr<scalar_in_t>(),
                                    weight.const_data_ptr<scalar_in_t>(),
                                    scale_ub.has_value()
                                        ? scale_ub->const_data_ptr<float>()
                                        : nullptr,
                                    static_cast<float>(var_epsilon),
                                    inv_hidden_size, hidden_size, input_stride,
                                    has_residual
                                        ? residual->mutable_data_ptr<
                                              scalar_in_t>()
                                        : nullptr,
                                    scale_tok_stride, scale_grp_stride);
                              });
                        });
                  });
                });
            return;
          }
        }
#endif
        const int max_block_size =
            batch_invariant_launch ? 512 : ((num_tokens <= 256) ? 512 : 256);
        dim3 block(std::min(hidden_size, max_block_size));
        VLLM_STABLE_DISPATCH_GROUP_SIZE(group_size, gs, [&] {
          VLLM_STABLE_DISPATCH_BOOL(residual.has_value(), has_residual, [&] {
            VLLM_STABLE_DISPATCH_BOOL(
                is_scale_transposed, transpose_scale, [&] {
                  VLLM_STABLE_DISPATCH_QUANT_TYPES(
                      out.scalar_type(), "rms_norm_per_block_quant_kernel",
                      [&] {
                        vllm::rms_norm_per_block_quant_kernel<
                            scalar_in_t, scalar_t, has_residual,
                            transpose_scale, gs><<<grid, block, 0, stream>>>(
                            out.mutable_data_ptr<scalar_t>(),
                            scales.mutable_data_ptr<float>(),
                            input.const_data_ptr<scalar_in_t>(),
                            weight.const_data_ptr<scalar_in_t>(),
                            scale_ub.has_value()
                                ? scale_ub->const_data_ptr<float>()
                                : nullptr,
                            var_epsilon, hidden_size,
                            static_cast<int32_t>(input_stride),
                            has_residual
                                ? residual->mutable_data_ptr<scalar_in_t>()
                                : nullptr,
                            scales.stride(1));
                      });
                });
          });
        });
      });
}

void rms_norm_per_block_quant(torch::stable::Tensor& out,
                              torch::stable::Tensor const& input,
                              torch::stable::Tensor const& weight,
                              torch::stable::Tensor& scales,
                              double const var_epsilon,
                              std::optional<torch::stable::Tensor> scale_ub,
                              std::optional<torch::stable::Tensor> residual,
                              int64_t group_size, bool is_scale_transposed) {
  static torch::headeronly::ScalarType kFp8Type =
      is_fp8_ocp() ? torch::headeronly::ScalarType::Float8_e4m3fn
                   : torch::headeronly::ScalarType::Float8_e4m3fnuz;
  STD_TORCH_CHECK(out.scalar_type() == kFp8Type ||
                  out.scalar_type() == torch::headeronly::ScalarType::Char);
  STD_TORCH_CHECK(out.is_contiguous());
  STD_TORCH_CHECK(input.stride(-1) == 1,
                  "Input must be contiguous in the last dimension");

  if (scale_ub.has_value()) {
    STD_TORCH_CHECK(out.scalar_type() == kFp8Type);
  }
  STD_TORCH_CHECK(weight.scalar_type() == input.scalar_type());
  STD_TORCH_CHECK(scales.scalar_type() == torch::headeronly::ScalarType::Float);
  if (residual) {
    STD_TORCH_CHECK(residual->scalar_type() == input.scalar_type());
    STD_TORCH_CHECK(residual->is_contiguous());
  }

  STD_TORCH_CHECK(group_size == 128 || group_size == 64,
                  "Unsupported group size: ", group_size);

  if (scales.stride(1) > 1) {
    STD_TORCH_CHECK(
        is_scale_transposed,
        "Outer scale stride must be 1 when scales are not transposed");
  }

  int64_t hidden_size = input.size(-1);
  STD_TORCH_CHECK(hidden_size > 0 && hidden_size % group_size == 0,
                  "hidden_size must be a positive multiple of group_size");
  int64_t num_tokens = input.numel() / hidden_size;
  int64_t num_groups = hidden_size / group_size;
  STD_TORCH_CHECK(scales.numel() >= num_tokens * num_groups,
                  "scales buffer too small: need ", num_tokens * num_groups,
                  " elements, got ", scales.numel());

  rms_norm_per_block_quant_dispatch(out, input, weight, scales, group_size,
                                    var_epsilon, scale_ub, residual,
                                    is_scale_transposed);
}
