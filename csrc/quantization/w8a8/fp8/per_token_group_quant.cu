#include <torch/csrc/stable/tensor.h>
#include <torch/csrc/stable/ops.h>
#include <torch/headeronly/util/Exception.h>
#include <torch/headeronly/core/ScalarType.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>

#ifdef USE_ROCM
  #include <hip/hip_fp8.h>
#else
  #include <cuda_bf16.h>
  #include <cuda_fp16.h>
  #include <cuda_fp8.h>
#endif

#include "core/cuda_compat.h"
#include "quantization/vectorization.cuh"
#include "quantization/vectorization_utils.cuh"
#include "dispatch_utils.h"
#include "torch_utils.h"

namespace ptg_fast {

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
  float const q = v * inv_s;
  return fmaf(fmaf(-q, s, v), inv_s, q);
}

// Full-accuracy IEEE-754 reciprocal for positive normal floats:
// 1 MUFU.RCP + 2 NR FMAs, zero CALL.REL, 0-ULP exact vs 1.0f / s.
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

// Exact UE8M0 ceiling power-of-2 exponent byte (bit-exact with
// exp2f(ceilf(log2f(fmaxf(fabsf(y_s), 1e-10f))))).
__device__ __forceinline__ uint32_t ue8m0_ceil_exp(float y_s) {
  float const clamped = fmaxf(fabsf(y_s), 1e-10f);
  uint32_t const bits = __float_as_uint(clamped);
  uint32_t const exp_bits = (bits >> 23) & 0xffu;
  uint32_t const mant_bits = bits & 0x7fffffu;
  return exp_bits + (mant_bits != 0u ? 1u : 0u);
}

// Exact reciprocal of a power-of-2 float 2^(exp_bits - 127) in 1 integer op.
__device__ __forceinline__ float ue8m0_rcp_from_exp(uint32_t exp_bits) {
  uint32_t const inv_exp = (exp_bits < 254u) ? (254u - exp_bits) : 0u;
  return __uint_as_float(inv_exp << 23);
}

// Packed hardware absmax over 16 x 16-bit elements (two uint4 loads).
template <typename T>
__device__ __forceinline__ float absmax_vec16(uint4 r0, uint4 r1, float eps) {
#if !defined(USE_ROCM) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  if constexpr (std::is_same_v<T, c10::BFloat16>) {
    __nv_bfloat162 const* p0 = reinterpret_cast<__nv_bfloat162 const*>(&r0);
    __nv_bfloat162 const* p1 = reinterpret_cast<__nv_bfloat162 const*>(&r1);
    __nv_bfloat162 max2 = __habs2(p0[0]);
  #pragma unroll
    for (int i = 1; i < 4; ++i) {
      max2 = __hmax2(max2, __habs2(p0[i]));
    }
  #pragma unroll
    for (int i = 0; i < 4; ++i) {
      max2 = __hmax2(max2, __habs2(p1[i]));
    }
    float2 const f = __bfloat1622float2(max2);
    return fmaxf(eps, fmaxf(f.x, f.y));
  } else if constexpr (std::is_same_v<T, c10::Half>) {
    __half2 const* p0 = reinterpret_cast<__half2 const*>(&r0);
    __half2 const* p1 = reinterpret_cast<__half2 const*>(&r1);
    __half2 max2 = __habs2(p0[0]);
  #pragma unroll
    for (int i = 1; i < 4; ++i) {
      max2 = __hmax2(max2, __habs2(p0[i]));
    }
  #pragma unroll
    for (int i = 0; i < 4; ++i) {
      max2 = __hmax2(max2, __habs2(p1[i]));
    }
    float2 const f = __half22float2(max2);
    return fmaxf(eps, fmaxf(f.x, f.y));
  }
#endif
  T const* p0 = reinterpret_cast<T const*>(&r0);
  T const* p1 = reinterpret_cast<T const*>(&r1);
  float acc = eps;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    acc = fmaxf(acc, fabsf(static_cast<float>(p0[i])));
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    acc = fmaxf(acc, fabsf(static_cast<float>(p1[i])));
  }
  return acc;
}

template <typename DST_DTYPE>
__device__ __forceinline__ DST_DTYPE quant_scalar(float scaled, float min_8bit,
                                                  float max_8bit) {
#if !defined(USE_ROCM) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  if constexpr (std::is_same_v<DST_DTYPE, c10::Float8_e4m3fn>) {
    float q = scaled;
    if (min_8bit > -448.0f || max_8bit < 448.0f) {
      q = fminf(fmaxf(q, min_8bit), max_8bit);
    }
    uint16_t q2;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
        : "=h"(q2)
        : "f"(q), "f"(q));
    return DST_DTYPE(static_cast<uint8_t>(q2), DST_DTYPE::from_bits());
  }
#endif
  float const q = fminf(fmaxf(scaled, min_8bit), max_8bit);
  return DST_DTYPE(q);
}

// Quantize 8 x 16-bit elements (one uint4) to 8 x 8-bit elements (one uint2).
template <typename T, typename DST_DTYPE>
__device__ __forceinline__ uint2 quant_vec8(uint4 raw, float inv_y,
                                            float min_8bit, float max_8bit) {
  float vals[8];
#ifndef USE_ROCM
  if constexpr (std::is_same_v<T, c10::BFloat16>) {
  #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __nv_bfloat162 const* p = reinterpret_cast<__nv_bfloat162 const*>(&raw);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 const f = __bfloat1622float2(p[i]);
      vals[2 * i] = f.x * inv_y;
      vals[2 * i + 1] = f.y * inv_y;
    }
  #else
    T const* p = reinterpret_cast<T const*>(&raw);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      vals[i] = static_cast<float>(p[i]) * inv_y;
    }
  #endif
  } else if constexpr (std::is_same_v<T, c10::Half>) {
    __half2 const* p = reinterpret_cast<__half2 const*>(&raw);
  #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 const f = __half22float2(p[i]);
      vals[2 * i] = f.x * inv_y;
      vals[2 * i + 1] = f.y * inv_y;
    }
  } else
#endif
  {
    T const* p = reinterpret_cast<T const*>(&raw);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      vals[i] = static_cast<float>(p[i]) * inv_y;
    }
  }

  uint2 out;
#if !defined(USE_ROCM) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  if constexpr (std::is_same_v<DST_DTYPE, c10::Float8_e4m3fn>) {
    bool const custom_clamp = (min_8bit > -448.0f || max_8bit < 448.0f);
    uint16_t* dst = reinterpret_cast<uint16_t*>(&out);
  #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float a = vals[2 * i];
      float b = vals[2 * i + 1];
      if (custom_clamp) {
        a = fminf(fmaxf(a, min_8bit), max_8bit);
        b = fminf(fmaxf(b, min_8bit), max_8bit);
      }
      uint16_t q2;
      asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
          : "=h"(q2)
          : "f"(b), "f"(a));
      dst[i] = q2;
    }
    return out;
  }
#endif
  DST_DTYPE* dst = reinterpret_cast<DST_DTYPE*>(&out);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float const q = fminf(fmaxf(vals[i], min_8bit), max_8bit);
    dst[i] = DST_DTYPE(q);
  }
  return out;
}

template <typename T, typename DST_DTYPE>
__device__ __forceinline__ uint4 quant_vec16(uint4 r0, uint4 r1, float inv_y,
                                             float min_8bit, float max_8bit) {
  uint2 const lo = quant_vec8<T, DST_DTYPE>(r0, inv_y, min_8bit, max_8bit);
  uint2 const hi = quant_vec8<T, DST_DTYPE>(r1, inv_y, min_8bit, max_8bit);
  return make_uint4(lo.x, lo.y, hi.x, hi.y);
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
                            size_t smem_bytes, cudaStream_t stream,
                            bool use_pdl, Args... args) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
  if (use_pdl) {
    cudaLaunchConfig_t config = {};
    config.gridDim = grid;
    config.blockDim = block;
    config.dynamicSmemBytes = smem_bytes;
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
  kernel<<<grid, block, smem_bytes, stream>>>(args...);
}
#endif

}  // namespace ptg_fast

__device__ __forceinline__ float GroupReduceMax(float val) {
#ifdef USE_ROCM
  // 16-thread logical groups may pack up to four per 64-lane wavefront; use a
  // 64-bit mask and explicit width so shuffles stay within each group.
  const int lane_in_wave = threadIdx.x % warpSize;
  const unsigned long long mask = 0xFFFFull << ((lane_in_wave / 16) * 16);
  val = fmaxf(val, __shfl_xor_sync(mask, val, 8, 16));
  val = fmaxf(val, __shfl_xor_sync(mask, val, 4, 16));
  val = fmaxf(val, __shfl_xor_sync(mask, val, 2, 16));
  val = fmaxf(val, __shfl_xor_sync(mask, val, 1, 16));
#else
  unsigned mask = threadIdx.x % 32 >= 16 ? 0xffff0000 : 0x0000ffff;

  val = fmaxf(val, __shfl_xor_sync(mask, val, 8));
  val = fmaxf(val, __shfl_xor_sync(mask, val, 4));
  val = fmaxf(val, __shfl_xor_sync(mask, val, 2));
  val = fmaxf(val, __shfl_xor_sync(mask, val, 1));
#endif
  return val;
}

template <typename T, bool SCALE_UE8M0>
__device__ __forceinline__ float ComputeGroupScale(
    const T* __restrict__ group_input, T* __restrict__ smem_group,
    const int group_size, const int lane_id, const int threads_per_group,
    const float eps, const float max_8bit, const float inv_max_8bit) {
  float local_absmax = eps;

  constexpr int vec_size = 16 / sizeof(T);

  // copy global -> shared & compute absmax
  auto scalar_op_cache = [&] __device__(T& dst, const T& src) {
    float abs_v = fabsf(static_cast<float>(src));
    local_absmax = fmaxf(local_absmax, abs_v);
    dst = src;
  };

  vllm::vectorize_with_alignment<vec_size>(
      group_input,        // in
      smem_group,         // out (shared)
      group_size,         // elements per group
      lane_id,            // thread id
      threads_per_group,  // stride in group
      scalar_op_cache);   // scalar handler

  local_absmax = GroupReduceMax(local_absmax);

  float y_s = ptg_fast::exact_div_via_rcp(local_absmax, max_8bit, inv_max_8bit);
  if constexpr (SCALE_UE8M0) {
    uint32_t const exp_bits = ptg_fast::ue8m0_ceil_exp(y_s);
    y_s = __uint_as_float(exp_bits << 23);
  }

  return y_s;
}

template <typename T, typename DST_DTYPE, bool SCALE_UE8M0>
__device__ __forceinline__ void QuantizeGroup(
    const T* __restrict__ smem_group, DST_DTYPE* __restrict__ group_output,
    const int group_size, const int lane_id, const int threads_per_group,
    const float y_s, const float min_8bit, const float max_8bit) {
  constexpr int vec_size = 16 / sizeof(T);

  float inv_y;
  if constexpr (SCALE_UE8M0) {
    uint32_t const exp_bits = (__float_as_uint(y_s) >> 23) & 0xffu;
    inv_y = ptg_fast::ue8m0_rcp_from_exp(exp_bits);
  } else {
    inv_y = ptg_fast::fast_rcp_ieee(y_s);
  }

  // quantize shared -> global 8-bit
  auto scalar_op_quant = [&] __device__(DST_DTYPE& dst, const T& src) {
    dst = ptg_fast::quant_scalar<DST_DTYPE>(static_cast<float>(src) * inv_y,
                                            min_8bit, max_8bit);
  };

  vllm::vectorize_with_alignment<vec_size>(
      smem_group,         // in (shared)
      group_output,       // out (global quant tensor)
      group_size,         // elements
      lane_id,            // tid
      threads_per_group,  // stride
      scalar_op_quant);   // scalar handler
}

template <typename T, typename DST_DTYPE, bool IS_COLUMN_MAJOR = false,
          bool SCALE_UE8M0 = false, typename scale_packed_t = float,
          bool CHECK_BOUNDS = false>
__global__ void per_token_group_quant_8bit_kernel(
    const T* __restrict__ input, void* __restrict__ output_q,
    scale_packed_t* __restrict__ output_s, const int group_size,
    const int64_t num_groups, const int groups_per_block, const float eps,
    const float min_8bit, const float max_8bit, const float inv_max_8bit,
    const int scale_num_rows = 0, const int scale_stride = 0) {
  const int threads_per_group = 16;
  const int64_t local_group_id = threadIdx.x / threads_per_group;
  const int lane_id = threadIdx.x % threads_per_group;

  const int64_t block_group_id =
      static_cast<int64_t>(blockIdx.x) * groups_per_block;
  const int64_t global_group_id = block_group_id + local_group_id;
  const int64_t block_group_offset = global_group_id * group_size;

  using scale_element_t = float;
  static_assert(sizeof(scale_packed_t) % sizeof(scale_element_t) == 0);

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaGridDependencySynchronize();
#endif

  // shared memory to cache each group's data to avoid double DRAM reads.
  extern __shared__ __align__(16) char smem_raw[];
  T* smem = reinterpret_cast<T*>(smem_raw);
  T* smem_group = smem + local_group_id * group_size;
  const bool valid_group = !CHECK_BOUNDS || global_group_id < num_groups;
  float y_s = 1.0f;
  if (valid_group) {
    const T* group_input = input + block_group_offset;
    scale_element_t* scale_output;

    if constexpr (IS_COLUMN_MAJOR) {
      const int num_elems_per_pack =
          static_cast<int>(sizeof(scale_packed_t) / sizeof(scale_element_t));
      const int scale_num_rows_element = scale_num_rows * num_elems_per_pack;
      const int64_t row_idx = global_group_id / scale_num_rows_element;
      const int64_t col_idx_raw = global_group_id % scale_num_rows_element;
      const int64_t col_idx = col_idx_raw / num_elems_per_pack;
      const int64_t pack_idx = col_idx_raw % num_elems_per_pack;
      scale_output = reinterpret_cast<scale_element_t*>(output_s) +
                     (col_idx * scale_stride * num_elems_per_pack +
                      row_idx * num_elems_per_pack + pack_idx);
    } else {
      scale_output = output_s + global_group_id;
    }

    y_s = ComputeGroupScale<T, SCALE_UE8M0>(group_input, smem_group, group_size,
                                            lane_id, threads_per_group, eps,
                                            max_8bit, inv_max_8bit);

    scale_element_t y_s_quant = y_s;

    if (lane_id == 0) {
      *scale_output = y_s_quant;
    }
  }

  __syncthreads();

  if (valid_group) {
    DST_DTYPE* group_output =
        static_cast<DST_DTYPE*>(output_q) + block_group_offset;
    QuantizeGroup<T, DST_DTYPE, SCALE_UE8M0>(smem_group, group_output,
                                             group_size, lane_id,
                                             threads_per_group, y_s, min_8bit,
                                             max_8bit);
  }

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// Register-resident zero-SMEM, zero-barrier fast path for 16-bit inputs with
// group_size in {32, 64, 128} (unpacked float32 or UE8M0 scale layout).
// Each thread holds 16 source elements (32 B = 2 x uint4) in registers across
// packed __habs2/__hmax2 absmax -> sub-warp shuffle -> zero-CALL.REL scale ->
// SM89+ cvt.rn.satfinite.e4m3x2.f32 quant -> 16 B uint4 store.
template <typename T, typename DST_DTYPE, bool IS_COLUMN_MAJOR,
          bool SCALE_UE8M0, int GROUP_SIZE>
__global__ void __launch_bounds__(256)
per_token_group_quant_8bit_register_kernel(
    const T* __restrict__ input, void* __restrict__ output_q,
    float* __restrict__ output_s, const uint32_t num_groups, const float eps,
    const float min_8bit, const float max_8bit, const float inv_max_8bit,
    const ptg_fast::FastDivmodU32 scale_rows_divmod, const int scale_stride) {
  static_assert(GROUP_SIZE == 32 || GROUP_SIZE == 64 || GROUP_SIZE == 128);
  static_assert(sizeof(T) == 2, "register path expects 16-bit input");
  static_assert(sizeof(DST_DTYPE) == 1,
                "the uint4 store packs one byte per element");
  constexpr int VEC_SIZE = 16;
  constexpr int THREADS_PER_GROUP = GROUP_SIZE / VEC_SIZE;
  static_assert(32 % THREADS_PER_GROUP == 0,
                "THREADS_PER_GROUP must divide warp size");

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaGridDependencySynchronize();
#endif

  const uint64_t tid_g =
      static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const uint64_t group_id64 = tid_g / THREADS_PER_GROUP;
  if (group_id64 >= num_groups) {
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    cudaTriggerProgrammaticLaunchCompletion();
#endif
    return;
  }

  const uint32_t group_id32 = static_cast<uint32_t>(group_id64);
  const int64_t group_id = static_cast<int64_t>(group_id32);
  const int lane_id = static_cast<int>(threadIdx.x) & (THREADS_PER_GROUP - 1);

  const T* group_input = input + group_id * GROUP_SIZE + lane_id * VEC_SIZE;
  const uint4* src = reinterpret_cast<const uint4*>(group_input);
  const uint4 r0 = src[0];
  const uint4 r1 = src[1];

  float local_absmax = ptg_fast::absmax_vec16<T>(r0, r1, eps);

#ifdef USE_ROCM
  const int lane_in_wave = threadIdx.x % warpSize;
  const unsigned long long mask = ((1ull << THREADS_PER_GROUP) - 1ull)
                                  << (lane_in_wave & ~(THREADS_PER_GROUP - 1));
  #pragma unroll
  for (int offset = THREADS_PER_GROUP / 2; offset > 0; offset >>= 1) {
    local_absmax =
        fmaxf(local_absmax,
              __shfl_xor_sync(mask, local_absmax, offset, THREADS_PER_GROUP));
  }
#else
  const unsigned mask =
      ((1u << THREADS_PER_GROUP) - 1u)
      << ((static_cast<unsigned>(threadIdx.x) & 31u) &
          ~static_cast<unsigned>(THREADS_PER_GROUP - 1));
  #pragma unroll
  for (int offset = THREADS_PER_GROUP / 2; offset > 0; offset >>= 1) {
    local_absmax =
        fmaxf(local_absmax, __shfl_xor_sync(mask, local_absmax, offset));
  }
#endif

  float y_s = ptg_fast::exact_div_via_rcp(local_absmax, max_8bit, inv_max_8bit);
  float inv_y;
  if constexpr (SCALE_UE8M0) {
    uint32_t const exp_bits = ptg_fast::ue8m0_ceil_exp(y_s);
    y_s = __uint_as_float(exp_bits << 23);
    inv_y = ptg_fast::ue8m0_rcp_from_exp(exp_bits);
  } else {
    inv_y = ptg_fast::fast_rcp_ieee(y_s);
  }

  if (lane_id == 0) {
    if constexpr (IS_COLUMN_MAJOR) {
      uint32_t row_idx = 0;
      uint32_t col_idx = 0;
      scale_rows_divmod.divmod(group_id32, row_idx, col_idx);
      output_s[static_cast<int64_t>(col_idx) * scale_stride + row_idx] = y_s;
    } else {
      output_s[group_id] = y_s;
    }
  }

  DST_DTYPE* group_output = static_cast<DST_DTYPE*>(output_q) +
                            group_id * GROUP_SIZE + lane_id * VEC_SIZE;
  *reinterpret_cast<uint4*>(group_output) =
      ptg_fast::quant_vec16<T, DST_DTYPE>(r0, r1, inv_y, min_8bit, max_8bit);

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// The register path handles group_size in {32, 64, 128} with 16-bit input,
// loading/storing through uint4 so both buffers must be 16 B aligned.
inline bool CanUseRegisterPath(const torch::stable::Tensor& input,
                               const torch::stable::Tensor& output_q,
                               int64_t group_size, int64_t num_groups) {
  if (group_size != 128 && group_size != 64 && group_size != 32) return false;
  if (num_groups > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
    return false;
  }
  const auto dtype = input.scalar_type();
  if (dtype != torch::headeronly::ScalarType::Half &&
      dtype != torch::headeronly::ScalarType::BFloat16) {
    return false;
  }
  if (!input.is_contiguous() || !output_q.is_contiguous()) return false;
  const auto in_addr = reinterpret_cast<uintptr_t>(input.data_ptr());
  const auto out_addr = reinterpret_cast<uintptr_t>(output_q.data_ptr());
  return (in_addr % 16 == 0) && (out_addr % 16 == 0);
}

inline int GetGroupsPerBlock(int64_t num_groups) {
  if (num_groups % 16 == 0) {
    return 16;
  }
  if (num_groups % 8 == 0) {
    return 8;
  }
  if (num_groups % 4 == 0) {
    return 4;
  }
  if (num_groups % 2 == 0) {
    return 2;
  }
  return 1;
}

// Largest divisor of padded_groups_per_row that is <= 16. ry = 16 / kx.
inline int GetGroupsPerBlockX(int64_t padded_groups_per_row) {
  if (padded_groups_per_row % 16 == 0) {
    return 16;
  }
  if (padded_groups_per_row % 8 == 0) {
    return 8;
  }
  return 4;
}

// 8-bit per-token-group quantization helper used by both FP8 and INT8
static void per_token_group_quant_8bit(const torch::stable::Tensor& input,
                                       torch::stable::Tensor& output_q,
                                       torch::stable::Tensor& output_s,
                                       int64_t group_size, double eps,
                                       double min_8bit, double max_8bit,
                                       bool scale_ue8m0 = false) {
  STD_TORCH_CHECK(input.is_contiguous());
  STD_TORCH_CHECK(output_q.is_contiguous());

  const int64_t num_groups = input.numel() / group_size;

  STD_TORCH_CHECK(input.numel() % group_size == 0);
  STD_TORCH_CHECK(output_s.dim() == 2);

  const int device_idx = input.get_device_index();
  const torch::stable::accelerator::DeviceGuard device_guard(device_idx);
  cudaStream_t stream = get_current_cuda_stream();
#ifndef USE_ROCM
  const bool use_pdl = ptg_fast::device_supports_pdl(device_idx);
#endif

  if (num_groups == 0) {
    return;
  }
  STD_TORCH_CHECK(input.size(-1) % group_size == 0);

  auto dst_type = output_q.scalar_type();
  const bool is_column_major = output_s.stride(0) < output_s.stride(1);
  const int scale_num_rows = static_cast<int>(output_s.size(1));
  const int scale_stride = static_cast<int>(output_s.stride(1));
  const float eps_f = static_cast<float>(eps);
  const float min_f = static_cast<float>(min_8bit);
  const float max_f = static_cast<float>(max_8bit);
  const float inv_max_f = 1.0f / max_f;

  if (CanUseRegisterPath(input, output_q, group_size, num_groups)) {
    const int threads_per_group = static_cast<int>(group_size / 16);
    const int64_t total_threads = num_groups * threads_per_group;
    // Adaptive block size keeps small decode batches well distributed across
    // SMs while using 256-thread CTAs for large prefill grids.
    const int reg_block_threads =
        total_threads <= 4096
            ? 32
            : (total_threads <= 16384 ? 64
                                      : (total_threads <= 32768 ? 128 : 256));
    const unsigned int reg_num_blocks = static_cast<unsigned int>(
        (total_threads + reg_block_threads - 1) / reg_block_threads);
    const ptg_fast::FastDivmodU32 scale_rows_dm(
        is_column_major ? static_cast<uint32_t>(scale_num_rows) : 1u);
    const uint32_t num_groups_u32 = static_cast<uint32_t>(num_groups);

#ifndef USE_ROCM
  #define LAUNCH_REGISTER_INST(T, DST_DTYPE, COL_MAJOR, UE8M0, GS)          \
    ptg_fast::launch_with_pdl(                                              \
        per_token_group_quant_8bit_register_kernel<T, DST_DTYPE, COL_MAJOR, \
                                                   UE8M0, GS>,              \
        dim3(reg_num_blocks), dim3(reg_block_threads), 0, stream, use_pdl,  \
        static_cast<const T*>(input.data_ptr()), output_q.data_ptr(),       \
        static_cast<float*>(output_s.data_ptr()), num_groups_u32, eps_f,    \
        min_f, max_f, inv_max_f, scale_rows_dm, scale_stride)
#else
  #define LAUNCH_REGISTER_INST(T, DST_DTYPE, COL_MAJOR, UE8M0, GS)          \
    per_token_group_quant_8bit_register_kernel<T, DST_DTYPE, COL_MAJOR,     \
                                               UE8M0, GS>                   \
        <<<dim3(reg_num_blocks), dim3(reg_block_threads), 0, stream>>>(     \
            static_cast<const T*>(input.data_ptr()), output_q.data_ptr(),   \
            static_cast<float*>(output_s.data_ptr()), num_groups_u32,       \
            eps_f, min_f, max_f, inv_max_f, scale_rows_dm, scale_stride)
#endif

#define LAUNCH_REGISTER_GS(T, DST_DTYPE, COL_MAJOR, UE8M0)     \
  do {                                                         \
    if (group_size == 128) {                                   \
      LAUNCH_REGISTER_INST(T, DST_DTYPE, COL_MAJOR, UE8M0, 128); \
    } else if (group_size == 64) {                             \
      LAUNCH_REGISTER_INST(T, DST_DTYPE, COL_MAJOR, UE8M0, 64);  \
    } else {                                                   \
      LAUNCH_REGISTER_INST(T, DST_DTYPE, COL_MAJOR, UE8M0, 32);  \
    }                                                          \
  } while (0)

#define LAUNCH_REGISTER(T, DST_DTYPE)                 \
  do {                                                \
    if (is_column_major) {                            \
      if (scale_ue8m0) {                              \
        LAUNCH_REGISTER_GS(T, DST_DTYPE, true, true); \
      } else {                                        \
        LAUNCH_REGISTER_GS(T, DST_DTYPE, true, false); \
      }                                               \
    } else {                                          \
      if (scale_ue8m0) {                              \
        LAUNCH_REGISTER_GS(T, DST_DTYPE, false, true); \
      } else {                                        \
        LAUNCH_REGISTER_GS(T, DST_DTYPE, false, false); \
      }                                               \
    }                                                 \
  } while (0)

    VLLM_STABLE_DISPATCH_HALF_TYPES(
        input.scalar_type(), "per_token_group_quant_8bit_register", ([&] {
          if (dst_type == torch::headeronly::ScalarType::Char) {
            LAUNCH_REGISTER(scalar_t, int8_t);
          } else {
            VLLM_STABLE_DISPATCH_FP8_TYPES(
                dst_type, "per_token_group_quant_8bit_register_fp8",
                ([&] { LAUNCH_REGISTER(scalar_t, fp8_t); }));
          }
        }));

#undef LAUNCH_REGISTER
#undef LAUNCH_REGISTER_GS
#undef LAUNCH_REGISTER_INST
    return;
  }

  constexpr int THREADS_PER_GROUP = 16;
  const int64_t groups_per_row = input.size(-1) / group_size;
  const int64_t num_rows = num_groups / groups_per_row;
  // Odd row counts inherit the next even row count's launch geometry.
  const int64_t policy_num_groups =
      (num_rows + (num_rows & 1)) * groups_per_row;
  const int groups_per_block = GetGroupsPerBlock(policy_num_groups);
  const bool needs_bounds_check = num_groups % groups_per_block != 0;
  const unsigned int num_blocks = static_cast<unsigned int>(
      (num_groups + groups_per_block - 1) / groups_per_block);
  const int num_threads = groups_per_block * THREADS_PER_GROUP;

#ifndef USE_ROCM
  #define LAUNCH_KERNEL_IMPL(T, DST_DTYPE, COL_MAJOR, UE8M0, CHECK_BOUNDS,   \
                             SMEM_BYTES)                                     \
    ptg_fast::launch_with_pdl(                                               \
        per_token_group_quant_8bit_kernel<T, DST_DTYPE, COL_MAJOR, UE8M0,    \
                                          float, CHECK_BOUNDS>,              \
        dim3(num_blocks), dim3(num_threads), (SMEM_BYTES), stream, use_pdl,  \
        static_cast<const T*>(input.data_ptr()), output_q.data_ptr(),        \
        static_cast<float*>(output_s.data_ptr()), static_cast<int>(group_size),\
        num_groups, groups_per_block, eps_f, min_f, max_f, inv_max_f,        \
        scale_num_rows, scale_stride)
#else
  #define LAUNCH_KERNEL_IMPL(T, DST_DTYPE, COL_MAJOR, UE8M0, CHECK_BOUNDS,     \
                             SMEM_BYTES)                                       \
    per_token_group_quant_8bit_kernel<T, DST_DTYPE, COL_MAJOR, UE8M0, float,   \
                                      CHECK_BOUNDS>                            \
        <<<dim3(num_blocks), dim3(num_threads), (SMEM_BYTES), stream>>>(       \
            static_cast<const T*>(input.data_ptr()), output_q.data_ptr(),      \
            static_cast<float*>(output_s.data_ptr()),                          \
            static_cast<int>(group_size), num_groups, groups_per_block, eps_f, \
            min_f, max_f, inv_max_f, scale_num_rows, scale_stride)
#endif

#define LAUNCH_KERNEL_INST(T, DST_DTYPE, COL_MAJOR, UE8M0, SMEM_BYTES)       \
  do {                                                                       \
    if (needs_bounds_check) {                                                \
      LAUNCH_KERNEL_IMPL(T, DST_DTYPE, COL_MAJOR, UE8M0, true, SMEM_BYTES);  \
    } else {                                                                 \
      LAUNCH_KERNEL_IMPL(T, DST_DTYPE, COL_MAJOR, UE8M0, false, SMEM_BYTES); \
    }                                                                        \
  } while (0)

#define LAUNCH_KERNEL(T, DST_DTYPE)                                     \
  do {                                                                  \
    size_t smem_bytes =                                                 \
        static_cast<size_t>(groups_per_block) * group_size * sizeof(T); \
    if (is_column_major) {                                              \
      if (scale_ue8m0) {                                                \
        LAUNCH_KERNEL_INST(T, DST_DTYPE, true, true, smem_bytes);       \
      } else {                                                          \
        LAUNCH_KERNEL_INST(T, DST_DTYPE, true, false, smem_bytes);      \
      }                                                                 \
    } else {                                                            \
      if (scale_ue8m0) {                                                \
        LAUNCH_KERNEL_INST(T, DST_DTYPE, false, true, smem_bytes);      \
      } else {                                                          \
        LAUNCH_KERNEL_INST(T, DST_DTYPE, false, false, smem_bytes);     \
      }                                                                 \
    }                                                                   \
  } while (0)

  VLLM_STABLE_DISPATCH_FLOATING_TYPES(
      input.scalar_type(), "per_token_group_quant_8bit", ([&] {
        if (dst_type == torch::headeronly::ScalarType::Char) {
          LAUNCH_KERNEL(scalar_t, int8_t);
        } else {
          VLLM_STABLE_DISPATCH_FP8_TYPES(
              dst_type, "per_token_group_quant_8bit_fp8",
              ([&] { LAUNCH_KERNEL(scalar_t, fp8_t); }));
        }
      }));

#undef LAUNCH_KERNEL
#undef LAUNCH_KERNEL_INST
#undef LAUNCH_KERNEL_IMPL
}

// Register-resident fast path for packed UE8M0 scales (group_size in {32,128}).
// Each thread holds 16 source elements (32 B = 2 x uint4) in registers across
// packed __habs2/__hmax2 absmax -> sub-warp shuffle -> UE8M0 bit-math scale &
// exact integer-subtract reciprocal -> SM89+ cvt.rn.satfinite.e4m3x2.f32 ->
// 16 B uint4 store.
template <typename T, typename DST_DTYPE, int GROUP_SIZE, int kGroupsPerBlockX,
          int kRowsPerBlock>
__global__ void per_token_group_quant_8bit_packed_register_kernel(
    const T* __restrict__ input, void* __restrict__ output_q,
    unsigned int* __restrict__ output_s_packed, const int padded_groups_per_row,
    const int groups_per_row, const int mn, const int output_q_mn_extent,
    const int tma_aligned_mn, const int64_t num_scale_elems, const float eps,
    const float min_8bit, const float max_8bit, const float inv_max_8bit) {
  static_assert(GROUP_SIZE == 32 || GROUP_SIZE == 128);
  constexpr int VEC_SIZE = 32 / sizeof(T);  // 16 for bf16/fp16
  constexpr int THREADS_PER_GROUP = GROUP_SIZE / VEC_SIZE;
  static_assert(GROUP_SIZE == THREADS_PER_GROUP * VEC_SIZE,
                "GROUP_SIZE must equal THREADS_PER_GROUP * VEC_SIZE");
  static_assert(32 % THREADS_PER_GROUP == 0,
                "THREADS_PER_GROUP must divide warp size for the shuffle "
                "mask to be valid");
  static_assert(
      kGroupsPerBlockX > 0 && (kGroupsPerBlockX & (kGroupsPerBlockX - 1)) == 0,
      "kGroupsPerBlockX must be a positive power of 2");
  static_assert(kRowsPerBlock > 0, "kRowsPerBlock must be positive");

  const int local_group_id = threadIdx.x / THREADS_PER_GROUP;
  const int lane_id = threadIdx.x % THREADS_PER_GROUP;

  const int sf_k_local = local_group_id % kGroupsPerBlockX;
  const int row_local = local_group_id / kGroupsPerBlockX;
  // Rows on grid.x: mn scales with tokens and can exceed the 65535 grid.y cap.
  const int sf_k_idx = blockIdx.y * kGroupsPerBlockX + sf_k_local;
  const int mn_idx = blockIdx.x * kRowsPerBlock + row_local;

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaGridDependencySynchronize();
#endif

  if (mn_idx >= tma_aligned_mn) {
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    cudaTriggerProgrammaticLaunchCompletion();
#endif
    return;
  }

  const bool is_valid_group = (mn_idx < mn) && (sf_k_idx < groups_per_row);

  uint4 r0 = make_uint4(0, 0, 0, 0);
  uint4 r1 = make_uint4(0, 0, 0, 0);
  float local_absmax = eps;
  if (is_valid_group) {
    const T* group_input =
        input + static_cast<int64_t>(mn_idx) * groups_per_row * GROUP_SIZE +
        sf_k_idx * GROUP_SIZE + lane_id * VEC_SIZE;
    const uint4* src = reinterpret_cast<const uint4*>(group_input);
    r0 = src[0];
    r1 = src[1];
    local_absmax = ptg_fast::absmax_vec16<T>(r0, r1, eps);
  }

#ifdef USE_ROCM
  const int lane_in_wave = threadIdx.x % warpSize;
  const unsigned long long mask = ((1ull << THREADS_PER_GROUP) - 1)
                                  << (lane_in_wave & ~(THREADS_PER_GROUP - 1));
#else
  const unsigned mask = ((1u << THREADS_PER_GROUP) - 1)
                        << ((threadIdx.x % 32) & ~(THREADS_PER_GROUP - 1));
#endif
#pragma unroll
  for (int offset = THREADS_PER_GROUP / 2; offset > 0; offset /= 2) {
    local_absmax =
        fmaxf(local_absmax,
              __shfl_xor_sync(mask, local_absmax, offset, THREADS_PER_GROUP));
  }

  float const y_s =
      ptg_fast::exact_div_via_rcp(local_absmax, max_8bit, inv_max_8bit);
  uint32_t const exp_u32 = ptg_fast::ue8m0_ceil_exp(y_s);
  uint8_t const exp_byte = static_cast<uint8_t>(exp_u32);

  // Lane 0 writes the packed scale byte.
  if (lane_id == 0) {
    const int sf_k_pack_idx = sf_k_idx / 4;
    const int pos = sf_k_idx % 4;
    const int out_idx = sf_k_pack_idx * tma_aligned_mn + mn_idx;
    if (is_valid_group) {
      reinterpret_cast<uint8_t*>(output_s_packed)[out_idx * 4 + pos] = exp_byte;
    } else if (out_idx < num_scale_elems) {
      reinterpret_cast<uint8_t*>(output_s_packed)[out_idx * 4 + pos] = 0;
    }
  }

  // For padded mn rows that fall within output_q's allocated extent, write
  // a uint4 of zeros to keep the buffer clean for downstream TMA loads.
  // Skip writes for sf_k padding (those positions don't exist in output_q).
  if (!is_valid_group) {
    if (sf_k_idx < groups_per_row && mn_idx >= mn &&
        mn_idx < output_q_mn_extent) {
      DST_DTYPE* group_output =
          static_cast<DST_DTYPE*>(output_q) +
          static_cast<int64_t>(mn_idx) * groups_per_row * GROUP_SIZE +
          sf_k_idx * GROUP_SIZE + lane_id * VEC_SIZE;
      *reinterpret_cast<uint4*>(group_output) = make_uint4(0, 0, 0, 0);
    }
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    cudaTriggerProgrammaticLaunchCompletion();
#endif
    return;
  }

  // Exact reciprocal of 2^(exp_byte - 127) via single integer subtraction.
  float const inv_y =
      ptg_fast::ue8m0_rcp_from_exp(static_cast<uint32_t>(exp_byte));

  DST_DTYPE* group_output =
      static_cast<DST_DTYPE*>(output_q) +
      static_cast<int64_t>(mn_idx) * groups_per_row * GROUP_SIZE +
      sf_k_idx * GROUP_SIZE + lane_id * VEC_SIZE;

  *reinterpret_cast<uint4*>(group_output) =
      ptg_fast::quant_vec16<T, DST_DTYPE>(r0, r1, inv_y, min_8bit, max_8bit);

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// Per-token-group quantization with UE8M0 scales packed 4-per-int32 in
// TMA-aligned column-major layout (as consumed by DeepGEMM).
// Constraints: group_size in {32, 128} and bf16/fp16 input.
void per_token_group_quant_8bit_packed(const torch::stable::Tensor& input,
                                       torch::stable::Tensor& output_q,
                                       torch::stable::Tensor& output_s_packed,
                                       int64_t group_size, double eps,
                                       double min_8bit, double max_8bit) {
  STD_TORCH_CHECK(group_size == 32 || group_size == 128,
                  "per_token_group_quant_8bit_packed only supports "
                  "group_size in {32, 128}, got ",
                  group_size, ".");
  const auto in_dtype = input.scalar_type();
  STD_TORCH_CHECK(
      in_dtype == torch::headeronly::ScalarType::Half ||
          in_dtype == torch::headeronly::ScalarType::BFloat16,
      "per_token_group_quant_8bit_packed only supports bf16/fp16 input.");

  STD_TORCH_CHECK(input.is_contiguous());
  STD_TORCH_CHECK(output_q.is_contiguous());

  const int64_t k = input.size(-1);
  STD_TORCH_CHECK(k % group_size == 0, "input last dim k=", k,
                  " is not divisible by group_size=", group_size, ".");

  const int64_t mn = input.numel() / k;
  const int64_t groups_per_row = k / group_size;
  const int64_t k_num_packed_sfk = (groups_per_row + 3) / 4;
  const int64_t tma_aligned_mn = ((mn + 3) / 4) * 4;

  // output_q may be allocated with extra padded mn rows (e.g.,
  // (tma_aligned_mn, k)) so the kernel can zero-fill them in-line and the
  // caller can use torch.empty instead of torch.zeros. The grid only covers
  // up to tma_aligned_mn, so we cap the extent there.
  const int64_t output_q_mn_actual = output_q.numel() / k;
  STD_TORCH_CHECK(output_q_mn_actual >= mn,
                  "output_q must have at least mn rows; got ",
                  output_q_mn_actual, " rows for mn=", mn, ".");
  const int64_t output_q_mn_extent =
      output_q_mn_actual < tma_aligned_mn ? output_q_mn_actual : tma_aligned_mn;

  STD_TORCH_CHECK(
      output_s_packed.scalar_type() == torch::headeronly::ScalarType::Int,
      "output_s_packed must be int32 for UE8M0-packed scales.");
  STD_TORCH_CHECK(output_s_packed.size(0) == mn &&
                      output_s_packed.size(1) == k_num_packed_sfk,
                  "output_s_packed shape must be [", mn, ", ", k_num_packed_sfk,
                  "]; got [", output_s_packed.size(0), ", ",
                  output_s_packed.size(1), "].");
  STD_TORCH_CHECK(output_s_packed.stride(0) == 1 &&
                      output_s_packed.stride(1) == tma_aligned_mn,
                  "output_s_packed strides must be [1, ", tma_aligned_mn,
                  "]; got [", output_s_packed.stride(0), ", ",
                  output_s_packed.stride(1), "].");

  if (mn == 0) {
    return;
  }

  const int device_idx = input.get_device_index();
  const torch::stable::accelerator::DeviceGuard device_guard(device_idx);
  cudaStream_t stream = get_current_cuda_stream();
#ifndef USE_ROCM
  const bool use_pdl = ptg_fast::device_supports_pdl(device_idx);
#endif

  const int threads_per_group = static_cast<int>(group_size / 16);
  const int64_t padded_groups_per_row = k_num_packed_sfk * 4;
  const int64_t num_scale_elems = mn + (k_num_packed_sfk - 1) * tma_aligned_mn;

  STD_TORCH_CHECK(padded_groups_per_row % 4 == 0,
                  "padded_groups_per_row=", padded_groups_per_row,
                  " is not a multiple of 4.");
  const int kx = GetGroupsPerBlockX(padded_groups_per_row);
  const int ry = 16 / kx;
  const int64_t row_blocks = (tma_aligned_mn + ry - 1) / ry;
  const int64_t sf_k_blocks = padded_groups_per_row / kx;
  const int num_threads = (kx * ry) * threads_per_group;
  // CUDA caps grid.x at 2^31 - 1 and grid.y at 2^16 - 1 (65535).
  constexpr int64_t kMaxGridDimYZ = 65535;
  STD_TORCH_CHECK(row_blocks <= static_cast<int64_t>(INT32_MAX) &&
                      sf_k_blocks <= kMaxGridDimYZ,
                  "per_token_group_quant_8bit_packed grid too large: (",
                  row_blocks, ", ", sf_k_blocks, ").");

  auto dst_type = output_q.scalar_type();
  const float eps_f = static_cast<float>(eps);
  const float min_f = static_cast<float>(min_8bit);
  const float max_f = static_cast<float>(max_8bit);
  const float inv_max_f = 1.0f / max_f;

#ifndef USE_ROCM
  #define LAUNCH_REG_KERNEL_INST(T, DST_DTYPE, GROUP_SIZE, KX, RY)            \
    ptg_fast::launch_with_pdl(                                                \
        per_token_group_quant_8bit_packed_register_kernel<                    \
            T, DST_DTYPE, GROUP_SIZE, KX, RY>,                                \
        dim3(static_cast<unsigned int>(row_blocks),                           \
             static_cast<unsigned int>(sf_k_blocks)),                         \
        dim3(num_threads), 0, stream, use_pdl,                                \
        static_cast<const T*>(input.data_ptr()), output_q.data_ptr(),         \
        reinterpret_cast<unsigned int*>(output_s_packed.data_ptr()),          \
        static_cast<int>(padded_groups_per_row),                              \
        static_cast<int>(groups_per_row), static_cast<int>(mn),               \
        static_cast<int>(output_q_mn_extent),                                 \
        static_cast<int>(tma_aligned_mn), num_scale_elems, eps_f, min_f,      \
        max_f, inv_max_f)
#else
  #define LAUNCH_REG_KERNEL_INST(T, DST_DTYPE, GROUP_SIZE, KX, RY)          \
    do {                                                                    \
      dim3 grid(static_cast<unsigned int>(row_blocks),                      \
                static_cast<unsigned int>(sf_k_blocks));                    \
      dim3 block(num_threads);                                              \
      per_token_group_quant_8bit_packed_register_kernel<T, DST_DTYPE,       \
                                                        GROUP_SIZE, KX, RY> \
          <<<grid, block, 0, stream>>>(                                     \
              static_cast<const T*>(input.data_ptr()), output_q.data_ptr(), \
              reinterpret_cast<unsigned int*>(output_s_packed.data_ptr()),  \
              static_cast<int>(padded_groups_per_row),                      \
              static_cast<int>(groups_per_row), static_cast<int>(mn),       \
              static_cast<int>(output_q_mn_extent),                         \
              static_cast<int>(tma_aligned_mn), num_scale_elems, eps_f,     \
              min_f, max_f, inv_max_f);                                     \
    } while (0)
#endif

#define LAUNCH_REG_KERNEL_GROUP_SIZE(T, DST_DTYPE, GROUP_SIZE) \
  do {                                                         \
    if (kx == 16) {                                            \
      LAUNCH_REG_KERNEL_INST(T, DST_DTYPE, GROUP_SIZE, 16, 1); \
    } else if (kx == 8) {                                      \
      LAUNCH_REG_KERNEL_INST(T, DST_DTYPE, GROUP_SIZE, 8, 2);  \
    } else if (kx == 4) {                                      \
      LAUNCH_REG_KERNEL_INST(T, DST_DTYPE, GROUP_SIZE, 4, 4);  \
    } else {                                                   \
      STD_TORCH_CHECK(false, "Unsupported kx value ", kx);     \
    }                                                          \
  } while (0)

#define LAUNCH_REG_KERNEL(T, DST_DTYPE)                \
  do {                                                 \
    if (group_size == 32) {                            \
      LAUNCH_REG_KERNEL_GROUP_SIZE(T, DST_DTYPE, 32);  \
    } else {                                           \
      LAUNCH_REG_KERNEL_GROUP_SIZE(T, DST_DTYPE, 128); \
    }                                                  \
  } while (0)

  VLLM_STABLE_DISPATCH_HALF_TYPES(
      input.scalar_type(), "per_token_group_quant_8bit_packed_register", ([&] {
        if (dst_type == torch::headeronly::ScalarType::Char) {
          LAUNCH_REG_KERNEL(scalar_t, int8_t);
        } else {
          VLLM_STABLE_DISPATCH_FP8_TYPES(
              dst_type, "per_token_group_quant_8bit_packed_fp8",
              ([&] { LAUNCH_REG_KERNEL(scalar_t, fp8_t); }));
        }
      }));

#undef LAUNCH_REG_KERNEL
#undef LAUNCH_REG_KERNEL_GROUP_SIZE
#undef LAUNCH_REG_KERNEL_INST
}

void per_token_group_quant_fp8(const torch::stable::Tensor& input,
                               torch::stable::Tensor& output_q,
                               torch::stable::Tensor& output_s,
                               int64_t group_size, double eps, double fp8_min,
                               double fp8_max, bool scale_ue8m0,
                               bool dummy_is_scale_transposed = false,
                               bool dummy_is_tma_aligned = false) {
  per_token_group_quant_8bit(input, output_q, output_s, group_size, eps,
                             fp8_min, fp8_max, scale_ue8m0);
}

void per_token_group_quant_int8(const torch::stable::Tensor& input,
                                torch::stable::Tensor& output_q,
                                torch::stable::Tensor& output_s,
                                int64_t group_size, double eps, double int8_min,
                                double int8_max) {
  per_token_group_quant_8bit(input, output_q, output_s, group_size, eps,
                             int8_min, int8_max);
}
