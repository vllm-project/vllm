#pragma once

#include <atomic>
#include <cstdint>

#ifndef USE_ROCM
  #include <cuda_bf16.h>
  #include <cuda_fp16.h>
  #include <torch/headeronly/util/BFloat16.h>
  #include <torch/headeronly/util/Half.h>

namespace vllm {
namespace layernorm_fast {

constexpr int kWarpSize = 32;
constexpr int kVec = 8;

constexpr int next_pow2(int n) {
  int p = 1;
  while (p < n) p <<= 1;
  return p;
}

// Unsigned 32-bit Barrett/magic divmod for fast 3D/4D index decomposition
// without 64-bit software integer division on device. Valid for
// 1 <= d <= (1u << 30) and all uint32_t n.
struct FastDivmodU32 {
  uint32_t d;
  uint32_t mul;
  uint32_t shift;

  __host__ static FastDivmodU32 make(uint32_t divisor) {
    FastDivmodU32 f{divisor, 0u, 0u};
    if (divisor <= 1u) {
      return f;
    }
    uint32_t s = 32u - static_cast<uint32_t>(__builtin_clz(divisor - 1u));
    uint64_t rem = (uint64_t{1} << s) - static_cast<uint64_t>(divisor);
    uint64_t m = ((rem << 32) + static_cast<uint64_t>(divisor - 1u)) /
                 static_cast<uint64_t>(divisor);
    f.mul = static_cast<uint32_t>(m);
    f.shift = s;
    return f;
  }

  __device__ __forceinline__ void divmod(uint32_t n, uint32_t& q,
                                         uint32_t& r) const {
    if (d <= 1u) {
      q = n;
      r = 0u;
      return;
    }
    uint32_t t = __umulhi(mul, n);
    q = (t + ((n - t) >> 1)) >> (shift - 1u);
    r = n - q * d;
  }
};

// Markstein FMA remainder refinement for exact IEEE-754 division v / s
// given precomputed inv_s = 1.0f / s (1 FMUL + 2 FFMA, zero CALL/MUFU).
__device__ __forceinline__ float exact_div_via_rcp(float v, float s,
                                                   float inv_s) {
  float q = v * inv_s;
  float rem = fmaf(-q, s, v);
  return fmaf(rem, inv_s, q);
}

template <int kLanes>
__device__ __forceinline__ float subwarp_reduce_sum(float val) {
#pragma unroll
  for (int offset = kLanes / 2; offset > 0; offset >>= 1) {
    val += __shfl_xor_sync(0xffffffffu, val, offset);
  }
  return val;
}

// Single-barrier block reduction supporting any multiple-of-32
// kBlockSize <= 1024. Every thread receives the exact bit-identical sum.
template <int kBlockSize>
__device__ __forceinline__ float block_reduce_sum(float val,
                                                  float* __restrict__ s_buf) {
  constexpr int kNumWarps = kBlockSize / kWarpSize;
  static_assert(kBlockSize % kWarpSize == 0 && kNumWarps <= kWarpSize);
  val = subwarp_reduce_sum<kWarpSize>(val);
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

template <typename scalar_t, bool Aligned>
__device__ __forceinline__ uint4 load_vec8(scalar_t const* ptr) {
  if constexpr (Aligned) {
    return *reinterpret_cast<uint4 const*>(ptr);
  } else {
    uint4 v;
    scalar_t* dst = reinterpret_cast<scalar_t*>(&v);
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      dst[i] = ptr[i];
    }
    return v;
  }
}

template <typename scalar_t, bool Aligned>
__device__ __forceinline__ void store_vec8(scalar_t* ptr, uint4 val) {
  if constexpr (Aligned) {
    *reinterpret_cast<uint4*>(ptr) = val;
  } else {
    scalar_t const* src = reinterpret_cast<scalar_t const*>(&val);
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      ptr[i] = src[i];
    }
  }
}

template <typename fp8_t, bool Aligned>
__device__ __forceinline__ void store_fp8_vec8(fp8_t* ptr, uint2 val) {
  if constexpr (Aligned) {
    *reinterpret_cast<uint2*>(ptr) = val;
  } else {
    fp8_t const* src = reinterpret_cast<fp8_t const*>(&val);
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      ptr[i] = src[i];
    }
  }
}

template <typename scalar_t>
struct VecOps16;

template <>
struct VecOps16<torch::headeronly::BFloat16> {
  __device__ __forceinline__ static float sum_squares(uint4 raw) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __nv_bfloat162 const* p = reinterpret_cast<__nv_bfloat162 const*>(&raw);
    float s0 = 0.0f;
    float s1 = 0.0f;
  #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 f = __bfloat1622float2(p[i]);
      s0 = fmaf(f.x, f.x, s0);
      s1 = fmaf(f.y, f.y, s1);
    }
    return s0 + s1;
#else
    torch::headeronly::BFloat16 const* p =
        reinterpret_cast<torch::headeronly::BFloat16 const*>(&raw);
    float s = 0.0f;
  #pragma unroll
    for (int i = 0; i < 8; ++i) {
      float x = static_cast<float>(p[i]);
      s = fmaf(x, x, s);
    }
    return s;
#endif
  }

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

  __device__ __forceinline__ static uint4 add_packed_exact(uint4 a, uint4 b) {
    uint4 out;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __nv_bfloat162 const* pa = reinterpret_cast<__nv_bfloat162 const*>(&a);
    __nv_bfloat162 const* pb = reinterpret_cast<__nv_bfloat162 const*>(&b);
    __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&out);
  #pragma unroll
    for (int i = 0; i < 4; ++i) {
      po[i] = __hadd2(pa[i], pb[i]);
    }
#else
    torch::headeronly::BFloat16 const* pa =
        reinterpret_cast<torch::headeronly::BFloat16 const*>(&a);
    torch::headeronly::BFloat16 const* pb =
        reinterpret_cast<torch::headeronly::BFloat16 const*>(&b);
    torch::headeronly::BFloat16* po =
        reinterpret_cast<torch::headeronly::BFloat16*>(&out);
  #pragma unroll
    for (int i = 0; i < 8; ++i) {
      po[i] = static_cast<torch::headeronly::BFloat16>(
          static_cast<float>(pa[i]) + static_cast<float>(pb[i]));
    }
#endif
    return out;
  }

  template <bool HasWeight>
  __device__ __forceinline__ static uint4 norm_pack(uint4 x_raw, float rms,
                                                    uint4 w_raw) {
    uint4 out;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __nv_bfloat162 const* px = reinterpret_cast<__nv_bfloat162 const*>(&x_raw);
    __nv_bfloat162 const* pw = reinterpret_cast<__nv_bfloat162 const*>(&w_raw);
    __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&out);
  #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 xf = __bfloat1622float2(px[i]);
      float2 yf;
      if constexpr (HasWeight) {
        float2 wf = __bfloat1622float2(pw[i]);
        yf.x = (xf.x * rms) * wf.x;
        yf.y = (xf.y * rms) * wf.y;
      } else {
        yf.x = xf.x * rms;
        yf.y = xf.y * rms;
      }
      po[i] = __float22bfloat162_rn(yf);
    }
#else
    torch::headeronly::BFloat16 const* px =
        reinterpret_cast<torch::headeronly::BFloat16 const*>(&x_raw);
    torch::headeronly::BFloat16 const* pw =
        reinterpret_cast<torch::headeronly::BFloat16 const*>(&w_raw);
    torch::headeronly::BFloat16* po =
        reinterpret_cast<torch::headeronly::BFloat16*>(&out);
  #pragma unroll
    for (int i = 0; i < 8; ++i) {
      float x = static_cast<float>(px[i]);
      if constexpr (HasWeight) {
        po[i] = static_cast<torch::headeronly::BFloat16>(
            (x * rms) * static_cast<float>(pw[i]));
      } else {
        po[i] = static_cast<torch::headeronly::BFloat16>(x * rms);
      }
    }
#endif
    return out;
  }
};

template <>
struct VecOps16<torch::headeronly::Half> {
  __device__ __forceinline__ static float sum_squares(uint4 raw) {
    __half2 const* p = reinterpret_cast<__half2 const*>(&raw);
    float s0 = 0.0f;
    float s1 = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 f = __half22float2(p[i]);
      s0 = fmaf(f.x, f.x, s0);
      s1 = fmaf(f.y, f.y, s1);
    }
    return s0 + s1;
  }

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

  __device__ __forceinline__ static uint4 add_packed_exact(uint4 a, uint4 b) {
    uint4 out;
    __half2 const* pa = reinterpret_cast<__half2 const*>(&a);
    __half2 const* pb = reinterpret_cast<__half2 const*>(&b);
    __half2* po = reinterpret_cast<__half2*>(&out);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      po[i] = __hadd2(pa[i], pb[i]);
    }
    return out;
  }

  template <bool HasWeight>
  __device__ __forceinline__ static uint4 norm_pack(uint4 x_raw, float rms,
                                                    uint4 w_raw) {
    uint4 out;
    __half2 const* px = reinterpret_cast<__half2 const*>(&x_raw);
    __half2 const* pw = reinterpret_cast<__half2 const*>(&w_raw);
    __half2* po = reinterpret_cast<__half2*>(&out);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 xf = __half22float2(px[i]);
      float2 yf;
      if constexpr (HasWeight) {
        float2 wf = __half22float2(pw[i]);
        yf.x = (xf.x * rms) * wf.x;
        yf.y = (xf.y * rms) * wf.y;
      } else {
        yf.x = xf.x * rms;
        yf.y = xf.y * rms;
      }
      po[i] = __float22half2_rn(yf);
    }
    return out;
  }
};

struct RowAddrParams {
  int64_t input_stride_d2;
  int64_t input_stride_d3;
  int64_t input_stride_d4;
  int64_t weight_stride;
  FastDivmodU32 d2_divmod;
  FastDivmodU32 d3_divmod;
  int addr_mode;  // 0 = linear/2D, 1 = strided/batched 3D,
                  // 2 = strided/batched 4D
};

template <typename scalar_t>
__device__ __forceinline__ void resolve_row_ptrs(
    uint32_t row_idx, scalar_t const* __restrict__ input,
    scalar_t const* __restrict__ weight, RowAddrParams const& p,
    scalar_t const*& input_row, scalar_t const*& weight_row) {
  if (p.addr_mode == 0) {
    input_row = input + static_cast<int64_t>(row_idx) * p.input_stride_d2;
    weight_row = weight + static_cast<int64_t>(row_idx) * p.weight_stride;
  } else if (p.addr_mode == 1) {
    uint32_t batch_idx, head_idx;
    p.d2_divmod.divmod(row_idx, batch_idx, head_idx);
    input_row = input + static_cast<int64_t>(batch_idx) * p.input_stride_d3 +
                static_cast<int64_t>(head_idx) * p.input_stride_d2;
    weight_row = weight + static_cast<int64_t>(batch_idx) * p.weight_stride;
  } else {
    uint32_t tmp, head_idx, batch_idx, seq_idx;
    p.d2_divmod.divmod(row_idx, tmp, head_idx);
    p.d3_divmod.divmod(tmp, batch_idx, seq_idx);
    input_row = input + static_cast<int64_t>(batch_idx) * p.input_stride_d4 +
                static_cast<int64_t>(seq_idx) * p.input_stride_d3 +
                static_cast<int64_t>(head_idx) * p.input_stride_d2;
    weight_row = weight + static_cast<int64_t>(batch_idx) * p.weight_stride;
  }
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

}  // namespace layernorm_fast
}  // namespace vllm
#endif  // !USE_ROCM
