#include "common.cuh"
#include "core/cuda_compat.h"
#include "../../../dispatch_utils.h"
#include "../../../cub_helpers.h"
#include "../../vectorization_utils.cuh"
#include "../../../torch_utils.h"
#include <torch/csrc/stable/macros.h>

#include <algorithm>
#include <atomic>
#include <cstdint>

#ifndef USE_ROCM
  #include <cuda_bf16.h>
  #include <cuda_fp16.h>
#endif

namespace vllm {

namespace {

// 16 fp8 outputs form one 16-byte store; the matching 16-element input load
// is 32 B for 16-bit types and 64 B for fp32.
constexpr int kFp8QuantVecSize = 16;
constexpr int kFp8QuantBlockSize = 256;

template <typename T>
using fp8_quant_vec_t = vec_n_t<T, kFp8QuantVecSize>;

template <typename T>
bool ptr_vec_aligned(const T* ptr) {
  return reinterpret_cast<uintptr_t>(ptr) % alignof(fp8_quant_vec_t<T>) == 0;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
  for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
    v = fmaxf(v, VLLM_SHFL_XOR_SYNC(v, offset));
  }
  return v;
}

// Block-wide max, returned to every thread. Warp partials go through one
// shared-memory exchange, so the whole reduction costs a single
// __syncthreads. blockDim.x must be a multiple of WARP_SIZE and at most
// kFp8QuantBlockSize.
__device__ __forceinline__ float block_reduce_max(float v, float* warp_max) {
  const int lane = threadIdx.x % WARP_SIZE;
  const int warp = threadIdx.x / WARP_SIZE;
  const int num_warps = blockDim.x / WARP_SIZE;
  v = warp_reduce_max(v);
  if (lane == 0) {
    warp_max[warp] = v;
  }
  __syncthreads();
  v = warp_max[0];
  for (int w = 1; w < num_warps; ++w) {
    v = fmaxf(v, warp_max[w]);
  }
  return v;
}

// Scalar and 16-wide ops for vectorize_with_alignment.
template <typename scalar_t, typename fp8_type, bool is_scale_inverted>
struct ScaledFp8QuantOp {
  float scale;

  __device__ __forceinline__ void operator()(fp8_type& dst,
                                             const scalar_t& src) const {
    dst = scaled_fp8_conversion<is_scale_inverted, fp8_type>(
        static_cast<float>(src), scale);
  }

  __device__ __forceinline__ void operator()(
      fp8_quant_vec_t<fp8_type>& dst,
      const fp8_quant_vec_t<scalar_t>& src) const {
    float val[kFp8QuantVecSize];
#pragma unroll
    for (int i = 0; i < kFp8QuantVecSize; ++i) {
      val[i] = static_cast<float>(src.val[i]);
    }
    scaled_fp8_conversion_vec<is_scale_inverted, fp8_type, kFp8QuantVecSize>(
        dst.val, val, scale);
  }
};

}  // namespace

// STRIDE_I_ZERO: true if scale_stride_i == 0 (per-tensor or per-channel)
// STRIDE_J_ZERO: true if scale_stride_j == 0 (per-tensor or per-token)
template <typename scalar_t, typename fp8_type, bool STRIDE_I_ZERO,
          bool STRIDE_J_ZERO>
__global__ void scaled_fp8_quant_kernel_strided_group_shape(
    fp8_type* __restrict__ out, const scalar_t* __restrict__ input,
    const float* __restrict__ scale, int hidden_size, int64_t in_row_stride,
    int64_t out_row_stride, int group_m, int group_n, int64_t scale_stride_i,
    int64_t scale_stride_j) {
  const int64_t token_idx = blockIdx.x;
  const int tid = threadIdx.x;

#if !defined(USE_ROCM) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaGridDependencySynchronize();
#endif

  const scalar_t* token_in = input + token_idx * in_row_stride;
  fp8_type* token_out = out + token_idx * out_row_stride;

  // Precompute row-level base offset for scale access (compile-time eliminated
  // when STRIDE_I_ZERO)
  const int64_t scale_row_base =
      STRIDE_I_ZERO ? 0
                    : static_cast<int>(token_idx) / group_m * scale_stride_i;

  auto get_inv_scale = [&](int gj) {
    return fp8_reciprocal_scale(scale[scale_row_base + gj * scale_stride_j]);
  };

  int cached_gj = -1;
  float cached_inv_scale = 0.0f;
  auto get_inv_scale_cached = [&](int gj) {
    if (gj != cached_gj) {
      cached_inv_scale = 1.0f / scale[scale_row_base + gj * scale_stride_j];
      cached_gj = gj;
    }
    return cached_inv_scale;
  };

  constexpr int VEC_SIZE = 16;  // FP8 so vectorize to 128 bits
  auto scaled_fp8_conversion_vectorized = [&](const scalar_t* in, fp8_type* out,
                                              int size, float inv_scale) {
    const ScaledFp8QuantOp<scalar_t, fp8_type, true> op{inv_scale};
    vectorize_with_alignment<VEC_SIZE>(in, out, size, tid, blockDim.x, op, op);
  };

  if (STRIDE_J_ZERO && hidden_size % VEC_SIZE == 0) {
    // Per-tensor or per-token: single scale per row, vectorize full row
    scaled_fp8_conversion_vectorized(token_in, token_out, hidden_size,
                                     get_inv_scale(0));
  } else if (group_n % VEC_SIZE == 0) {
    // Multiple column groups with vectorization
    const int num_groups_n = hidden_size / group_n;

    for (int gj = 0; gj < num_groups_n; gj++) {
      scaled_fp8_conversion_vectorized(token_in + gj * group_n,
                                       token_out + gj * group_n, group_n,
                                       get_inv_scale(gj));
    }
  } else {
    // Scalar path for small column groups (group_n < VEC_SIZE)
    for (int n = tid; n < hidden_size; n += blockDim.x) {
      const int gj = n / group_n;
      token_out[n] = scaled_fp8_conversion<true, fp8_type>(
          static_cast<float>(token_in[n]), get_inv_scale_cached(gj));
    }
  }
#if !defined(USE_ROCM) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// Per-tensor abs-max of a contiguous tensor viewed as a flat array of
// 16-element vectors: grid-stride loop, one atomic per block.
template <typename scalar_t, typename fp8_type>
__global__ void __launch_bounds__(kFp8QuantBlockSize)
    absmax_reduction_flat(float* __restrict__ scale,
                          const scalar_t* __restrict__ input,
                          int64_t num_vecs) {
  using in_vec_t = fp8_quant_vec_t<scalar_t>;
  const auto* v_in = reinterpret_cast<const in_vec_t*>(input);
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

#if !defined(USE_ROCM) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaGridDependencySynchronize();
#endif

  float thread_max = 0.0f;
#if !defined(USE_ROCM) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  if constexpr (std::is_same_v<scalar_t, torch::headeronly::BFloat16>) {
    __nv_bfloat162 max2 = __float2bfloat162_rn(0.0f);
  #pragma unroll 4
    for (int64_t v =
             static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         v < num_vecs; v += stride) {
      const in_vec_t vec = v_in[v];
      const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&vec);
  #pragma unroll
      for (int i = 0; i < kFp8QuantVecSize / 2; ++i) {
        max2 = __hmax2(max2, __habs2(p[i]));
      }
    }
    float2 f = __bfloat1622float2(max2);
    thread_max = fmaxf(f.x, f.y);
  } else if constexpr (std::is_same_v<scalar_t, torch::headeronly::Half>) {
    __half2 max2 = __float2half2_rn(0.0f);
  #pragma unroll 4
    for (int64_t v =
             static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         v < num_vecs; v += stride) {
      const in_vec_t vec = v_in[v];
      const __half2* p = reinterpret_cast<const __half2*>(&vec);
  #pragma unroll
      for (int i = 0; i < kFp8QuantVecSize / 2; ++i) {
        max2 = __hmax2(max2, __habs2(p[i]));
      }
    }
    float2 f = __half22float2(max2);
    thread_max = fmaxf(f.x, f.y);
  } else
#endif
  {
#pragma unroll 4
    for (int64_t v =
             static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         v < num_vecs; v += stride) {
      const in_vec_t vec = v_in[v];
#pragma unroll
      for (int i = 0; i < kFp8QuantVecSize; ++i) {
        thread_max = fmaxf(thread_max, fabsf(static_cast<float>(vec.val[i])));
      }
    }
  }

  __shared__ float warp_max[kFp8QuantBlockSize / 32];
  const float block_max = block_reduce_max(thread_max, warp_max);
  if (threadIdx.x == 0) {
    atomicMaxFloat(scale, block_max / quant_type_max_v<fp8_type>);
  }
#if !defined(USE_ROCM) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// Per-tensor abs-max for strided or unaligned rows: one block per token.
template <typename scalar_t, typename fp8_type>
__global__ void __launch_bounds__(kFp8QuantBlockSize)
    segmented_max_reduction_strided(float* __restrict__ scale,
                                    const scalar_t* __restrict__ input,
                                    int hidden_size, int64_t in_row_stride,
                                    int64_t num_tokens) {
  const int64_t token_idx = blockIdx.x;
  if (token_idx >= num_tokens) {
    return;
  }
  const scalar_t* row_ptr = input + token_idx * in_row_stride;

  float thread_max = 0.0f;
  vectorize_read_with_alignment<kFp8QuantVecSize>(
      row_ptr, hidden_size, threadIdx.x, blockDim.x,
      [&] __device__(const scalar_t& v) {
        thread_max = fmaxf(thread_max, fabsf(static_cast<float>(v)));
      });

  __shared__ float warp_max[kFp8QuantBlockSize / 32];
  const float block_max = block_reduce_max(thread_max, warp_max);
  if (threadIdx.x == 0) {
    atomicMaxFloat(scale, block_max / quant_type_max_v<fp8_type>);
  }
}

template <typename scalar_t, typename fp8_type>
__global__ void scaled_fp8_quant_kernel_strided_dynamic(
    fp8_type* __restrict__ out, const scalar_t* __restrict__ input,
    const float* __restrict__ scale, int hidden_size, int64_t in_row_stride,
    int64_t out_row_stride) {
  const int64_t token_idx = blockIdx.x;
  const int tid = threadIdx.x;

#if !defined(USE_ROCM) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaGridDependencySynchronize();
#endif

  const scalar_t* token_in = input + token_idx * in_row_stride;
  fp8_type* token_out = out + token_idx * out_row_stride;

  const ScaledFp8QuantOp<scalar_t, fp8_type, true> op{
      fp8_reciprocal_scale(*scale)};
  vectorize_with_alignment<kFp8QuantVecSize>(token_in, token_out, hidden_size,
                                             tid, blockDim.x, op, op);
#if !defined(USE_ROCM) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <typename scalar_t, typename fp8_type>
__global__ void dynamic_per_token_scaled_fp8_quant_kernel_strided(
    fp8_type* __restrict__ out, float* __restrict__ scale,
    const scalar_t* __restrict__ input, const float* __restrict__ scale_ub,
    int hidden_size, int64_t in_row_stride, int64_t out_row_stride) {
  const int64_t token_idx = blockIdx.x;
  const int tid = threadIdx.x;

  // Use int64 to avoid overflowing an int32 when calculating this offset
  int64_t in_offset = static_cast<int64_t>(token_idx) * in_row_stride;
  int64_t out_offset = static_cast<int64_t>(token_idx) * out_row_stride;
  const scalar_t* token_in = input + in_offset;
  fp8_type* token_out = out + out_offset;

  // 1) per-token absmax
  float absmax_val = 0.f;
  vectorize_read_with_alignment<16>(
      token_in, hidden_size, tid, blockDim.x, [&] __device__(scalar_t v) {
        absmax_val = fmaxf(absmax_val, fabsf(static_cast<float>(v)));
      });

  using BlockReduce = cub::BlockReduce<float, 256>;
  __shared__ typename BlockReduce::TempStorage tmp;
  const float block_max =
      BlockReduce(tmp).Reduce(absmax_val, CubMaxOp{}, blockDim.x);

  __shared__ float token_scale;
  if (tid == 0) {
    token_scale = scale_ub ? fminf(block_max, *scale_ub) : block_max;
    token_scale = fmaxf(token_scale / quant_type_max_v<fp8_type>,
                        min_scaling_factor<fp8_type>::val());
    scale[token_idx] = token_scale;
  }
  __syncthreads();

  // 2) quantize
  const ScaledFp8QuantOp<scalar_t, fp8_type, false> op{token_scale};
  vectorize_with_alignment<kFp8QuantVecSize>(token_in, token_out, hidden_size,
                                             tid, blockDim.x, op, op);
}

#ifndef USE_ROCM
namespace fp8_quant_fast {

constexpr int kWarpSize = 32;
constexpr int kVec = 8;

__host__ __device__ constexpr int next_pow2(int n) {
  int p = 1;
  while (p < n) p <<= 1;
  return p;
}

// Markstein FMA exact IEEE-754 division v / s given inv_s = 1 / s
// (1 FMUL + 2 FFMA, zero CALL.REL slowpath, 0-ULP exact for normal s).
__device__ __forceinline__ float exact_div_via_rcp(float v, float s,
                                                   float inv_s) {
  float q = v * inv_s;
  float rem = fmaf(-q, s, v);
  return fmaf(rem, inv_s, q);
}

// Full-accuracy IEEE-754 reciprocal for positive normal floats
// (token_scale >= min_scaling_factor ~4.36e-6): 1 MUFU.RCP + 2 NR FMAs.
__device__ __forceinline__ float fast_rcp_ieee(float s) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(s));
  r = fmaf(r, fmaf(-s, r, 1.0f), r);
  r = fmaf(r, fmaf(-s, r, 1.0f), r);
  return r;
}

template <int kLanes>
__device__ __forceinline__ float subwarp_reduce_max(float val) {
#pragma unroll
  for (int offset = kLanes / 2; offset > 0; offset >>= 1) {
    val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, offset));
  }
  return val;
}

template <int kBlockSize>
__device__ __forceinline__ float block_reduce_max_fast(
    float val, float* __restrict__ s_buf) {
  constexpr int kNumWarps = kBlockSize / kWarpSize;
  static_assert(kBlockSize % kWarpSize == 0 && kNumWarps <= kWarpSize);
  val = subwarp_reduce_max<kWarpSize>(val);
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

template <typename fp8_type>
__device__ __forceinline__ uint16_t cvt_f32x2_to_fp8x2(float a, float b) {
#if VLLM_FP8_CVT_X2
  static_assert(std::is_same_v<fp8_type, c10::Float8_e4m3fn>);
  uint16_t q2;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
      : "=h"(q2)
      : "f"(b), "f"(a));
  return q2;
#else
  constexpr float kMax =
      std::is_same_v<fp8_type, c10::Float8_e4m3fn> ? 448.0f : 240.0f;
  fp8_type qa = fp8::vec_conversion<fp8_type, float>(
      fmaxf(-kMax, fminf(a, kMax)));
  fp8_type qb = fp8::vec_conversion<fp8_type, float>(
      fmaxf(-kMax, fminf(b, kMax)));
  uint8_t ba = *reinterpret_cast<uint8_t const*>(&qa);
  uint8_t bb = *reinterpret_cast<uint8_t const*>(&qb);
  return static_cast<uint16_t>(ba) | (static_cast<uint16_t>(bb) << 8);
#endif
}

template <typename scalar_t>
struct VecOps16;

template <>
struct VecOps16<torch::headeronly::BFloat16> {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  using AccumT = __nv_bfloat162;
  __device__ __forceinline__ static AccumT init_max() {
    return __float2bfloat162_rn(0.0f);
  }
  __device__ __forceinline__ static void update_max(AccumT& acc, uint4 raw) {
    __nv_bfloat162 const* p = reinterpret_cast<__nv_bfloat162 const*>(&raw);
  #pragma unroll
    for (int i = 0; i < 4; ++i) {
      acc = __hmax2(acc, __habs2(p[i]));
    }
  }
  __device__ __forceinline__ static float finalize_max(AccumT acc) {
    float2 f = __bfloat1622float2(acc);
    return fmaxf(f.x, f.y);
  }
#else
  using AccumT = float;
  __device__ __forceinline__ static AccumT init_max() { return 0.0f; }
  __device__ __forceinline__ static void update_max(AccumT& acc, uint4 raw) {
    torch::headeronly::BFloat16 const* p =
        reinterpret_cast<torch::headeronly::BFloat16 const*>(&raw);
  #pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc = fmaxf(acc, fabsf(static_cast<float>(p[i])));
    }
  }
  __device__ __forceinline__ static float finalize_max(AccumT acc) {
    return acc;
  }
#endif

  template <typename fp8_type>
  __device__ __forceinline__ static uint2 quant_div_pack(uint4 raw, float scale,
                                                         float inv_scale) {
    uint2 out;
    uint16_t* dst = reinterpret_cast<uint16_t*>(&out);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __nv_bfloat162 const* p = reinterpret_cast<__nv_bfloat162 const*>(&raw);
  #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 f = __bfloat1622float2(p[i]);
      float qa = exact_div_via_rcp(f.x, scale, inv_scale);
      float qb = exact_div_via_rcp(f.y, scale, inv_scale);
      dst[i] = cvt_f32x2_to_fp8x2<fp8_type>(qa, qb);
    }
#else
    torch::headeronly::BFloat16 const* p =
        reinterpret_cast<torch::headeronly::BFloat16 const*>(&raw);
  #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float qa =
          exact_div_via_rcp(static_cast<float>(p[2 * i]), scale, inv_scale);
      float qb =
          exact_div_via_rcp(static_cast<float>(p[2 * i + 1]), scale, inv_scale);
      dst[i] = cvt_f32x2_to_fp8x2<fp8_type>(qa, qb);
    }
#endif
    return out;
  }
};

template <>
struct VecOps16<torch::headeronly::Half> {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  using AccumT = __half2;
  __device__ __forceinline__ static AccumT init_max() {
    return __float2half2_rn(0.0f);
  }
  __device__ __forceinline__ static void update_max(AccumT& acc, uint4 raw) {
    __half2 const* p = reinterpret_cast<__half2 const*>(&raw);
  #pragma unroll
    for (int i = 0; i < 4; ++i) {
      acc = __hmax2(acc, __habs2(p[i]));
    }
  }
  __device__ __forceinline__ static float finalize_max(AccumT acc) {
    float2 f = __half22float2(acc);
    return fmaxf(f.x, f.y);
  }
#else
  using AccumT = float;
  __device__ __forceinline__ static AccumT init_max() { return 0.0f; }
  __device__ __forceinline__ static void update_max(AccumT& acc, uint4 raw) {
    __half2 const* p = reinterpret_cast<__half2 const*>(&raw);
  #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 f = __half22float2(p[i]);
      acc = fmaxf(acc, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
  }
  __device__ __forceinline__ static float finalize_max(AccumT acc) {
    return acc;
  }
#endif

  template <typename fp8_type>
  __device__ __forceinline__ static uint2 quant_div_pack(uint4 raw, float scale,
                                                         float inv_scale) {
    uint2 out;
    uint16_t* dst = reinterpret_cast<uint16_t*>(&out);
    __half2 const* p = reinterpret_cast<__half2 const*>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 f = __half22float2(p[i]);
      float qa = exact_div_via_rcp(f.x, scale, inv_scale);
      float qb = exact_div_via_rcp(f.y, scale, inv_scale);
      dst[i] = cvt_f32x2_to_fp8x2<fp8_type>(qa, qb);
    }
    return out;
  }
};

template <typename fp8_type>
__device__ __forceinline__ float compute_token_scale(
    float block_max, float const* __restrict__ scale_ub) {
  float const clamped = scale_ub ? fminf(block_max, *scale_ub) : block_max;
  constexpr float kFp8Max =
      std::is_same_v<fp8_type, c10::Float8_e4m3fn> ? 448.0f : 240.0f;
  constexpr float kInvFp8Max = 1.0f / kFp8Max;
  float const raw_scale = exact_div_via_rcp(clamped, kFp8Max, kInvFp8Max);
  return fmaxf(raw_scale, min_scaling_factor<fp8_type>::val());
}

// Kernel 1: Zero-SMEM, zero-barrier sub-warp multi-row dynamic per-token FP8
// quant for 16-bit hidden_size <= 512.
template <typename scalar_t, typename fp8_type, int kBlockThreads,
          int kLanesPerRow, int kChunks>
__global__ __launch_bounds__(kBlockThreads) void
dynamic_per_token_fp8_subwarp_kernel(
    fp8_type* __restrict__ out, float* __restrict__ scale,
    scalar_t const* __restrict__ input, float const* __restrict__ scale_ub,
    int64_t const num_tokens, int32_t const hidden_size,
    int64_t const in_row_stride, int64_t const out_row_stride) {
  static_assert(kBlockThreads % kWarpSize == 0);
  constexpr int64_t kRowsPerCTA = kBlockThreads / kLanesPerRow;
  constexpr int64_t kRowsPerWarp = kWarpSize / kLanesPerRow;

  int64_t const warp_id = static_cast<int64_t>(threadIdx.x / kWarpSize);
  int64_t const warp_row_base =
      static_cast<int64_t>(blockIdx.x) * kRowsPerCTA + warp_id * kRowsPerWarp;
  if (warp_row_base >= num_tokens) {
    return;
  }

  int32_t const lane_in_warp =
      static_cast<int32_t>(threadIdx.x) & (kWarpSize - 1);
  int64_t const subwarp_in_warp = lane_in_warp / kLanesPerRow;
  int32_t const lane = lane_in_warp & (kLanesPerRow - 1);
  int64_t const row_idx = warp_row_base + subwarp_in_warp;
  bool const active = row_idx < num_tokens;
  int32_t const num_vecs = hidden_size / kVec;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaGridDependencySynchronize();
#endif

  scalar_t const* token_in = input + row_idx * in_row_stride;
  uint4 x_raw[kChunks];
  typename VecOps16<scalar_t>::AccumT max_acc = VecOps16<scalar_t>::init_max();

  if (active) {
#pragma unroll
    for (int c = 0; c < kChunks; ++c) {
      int32_t const vec_idx = c * kLanesPerRow + lane;
      if (vec_idx < num_vecs) {
        x_raw[c] = *reinterpret_cast<uint4 const*>(token_in + vec_idx * kVec);
      }
    }
#pragma unroll
    for (int c = 0; c < kChunks; ++c) {
      int32_t const vec_idx = c * kLanesPerRow + lane;
      if (vec_idx < num_vecs) {
        VecOps16<scalar_t>::update_max(max_acc, x_raw[c]);
      }
    }
  }

  float const local_max =
      active ? VecOps16<scalar_t>::finalize_max(max_acc) : 0.0f;
  float const block_max = subwarp_reduce_max<kLanesPerRow>(local_max);

  if (active) {
    float const token_scale =
        compute_token_scale<fp8_type>(block_max, scale_ub);
    if (lane == 0) {
      scale[row_idx] = token_scale;
    }
    float const inv_scale = fast_rcp_ieee(token_scale);
    fp8_type* token_out = out + row_idx * out_row_stride;
#pragma unroll
    for (int c = 0; c < kChunks; ++c) {
      int32_t const vec_idx = c * kLanesPerRow + lane;
      if (vec_idx < num_vecs) {
        uint2 q_packed = VecOps16<scalar_t>::template quant_div_pack<fp8_type>(
            x_raw[c], token_scale, inv_scale);
        *reinterpret_cast<uint2*>(token_out + vec_idx * kVec) = q_packed;
      }
    }
  }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// Kernel 2: Single-pass register-resident dynamic per-token FP8 quant for
// 16-bit 512 < hidden_size <= 16384. Eliminates the second global input read
// and all CALL.REL slowpath divisions while maintaining exact IEEE-754 parity.
template <typename scalar_t, typename fp8_type, int kBlockSize, int kMaxChunks>
__global__ __launch_bounds__(kBlockSize) void dynamic_per_token_fp8_reg_kernel(
    fp8_type* __restrict__ out, float* __restrict__ scale,
    scalar_t const* __restrict__ input, float const* __restrict__ scale_ub,
    int32_t const hidden_size, int64_t const in_row_stride,
    int64_t const out_row_stride) {
  constexpr int kNumWarps = kBlockSize / kWarpSize;
  __shared__ float s_max[kNumWarps];

  int64_t const row_idx = static_cast<int64_t>(blockIdx.x);
  int32_t const tid = static_cast<int32_t>(threadIdx.x);
  int32_t const num_vecs = hidden_size / kVec;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaGridDependencySynchronize();
#endif

  scalar_t const* token_in = input + row_idx * in_row_stride;
  uint4 x_raw[kMaxChunks];
  typename VecOps16<scalar_t>::AccumT max_acc = VecOps16<scalar_t>::init_max();

  if constexpr (kMaxChunks <= 2) {
#pragma unroll
    for (int c = 0; c < kMaxChunks; ++c) {
      int32_t const vec_idx = tid + c * kBlockSize;
      if (vec_idx < num_vecs) {
        x_raw[c] = *reinterpret_cast<uint4 const*>(token_in + vec_idx * kVec);
      }
    }
#pragma unroll
    for (int c = 0; c < kMaxChunks; ++c) {
      int32_t const vec_idx = tid + c * kBlockSize;
      if (vec_idx < num_vecs) {
        VecOps16<scalar_t>::update_max(max_acc, x_raw[c]);
      }
    }
  } else {
#pragma unroll
    for (int c = 0; c < kMaxChunks; ++c) {
      int32_t const vec_idx = tid + c * kBlockSize;
      if (vec_idx < num_vecs) {
        uint4 v = *reinterpret_cast<uint4 const*>(token_in + vec_idx * kVec);
        x_raw[c] = v;
        VecOps16<scalar_t>::update_max(max_acc, v);
      }
    }
  }

  float const local_max = VecOps16<scalar_t>::finalize_max(max_acc);
  float const block_max = block_reduce_max_fast<kBlockSize>(local_max, s_max);
  float const token_scale = compute_token_scale<fp8_type>(block_max, scale_ub);
  if (tid == 0) {
    scale[row_idx] = token_scale;
  }
  float const inv_scale = fast_rcp_ieee(token_scale);

  fp8_type* token_out = out + row_idx * out_row_stride;
#pragma unroll
  for (int c = 0; c < kMaxChunks; ++c) {
    int32_t const vec_idx = tid + c * kBlockSize;
    if (vec_idx < num_vecs) {
      uint2 q_packed = VecOps16<scalar_t>::template quant_div_pack<fp8_type>(
          x_raw[c], token_scale, inv_scale);
      *reinterpret_cast<uint2*>(token_out + vec_idx * kVec) = q_packed;
    }
  }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// Kernel 3: Low-register 2-pass vectorized dynamic per-token FP8 quant for
// very large hidden dimensions (hidden_size > 16384), still zero CALL.REL.
template <typename scalar_t, typename fp8_type, int kBlockSize>
__global__ __launch_bounds__(kBlockSize) void
dynamic_per_token_fp8_stream_kernel(
    fp8_type* __restrict__ out, float* __restrict__ scale,
    scalar_t const* __restrict__ input, float const* __restrict__ scale_ub,
    int32_t const hidden_size, int64_t const in_row_stride,
    int64_t const out_row_stride) {
  constexpr int kNumWarps = kBlockSize / kWarpSize;
  __shared__ float s_max[kNumWarps];

  int64_t const row_idx = static_cast<int64_t>(blockIdx.x);
  int32_t const tid = static_cast<int32_t>(threadIdx.x);
  int32_t const num_vecs = hidden_size / kVec;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaGridDependencySynchronize();
#endif

  scalar_t const* token_in = input + row_idx * in_row_stride;
  typename VecOps16<scalar_t>::AccumT max_acc = VecOps16<scalar_t>::init_max();
  for (int32_t vec_idx = tid; vec_idx < num_vecs; vec_idx += kBlockSize) {
    uint4 v = *reinterpret_cast<uint4 const*>(token_in + vec_idx * kVec);
    VecOps16<scalar_t>::update_max(max_acc, v);
  }

  float const local_max = VecOps16<scalar_t>::finalize_max(max_acc);
  float const block_max = block_reduce_max_fast<kBlockSize>(local_max, s_max);
  float const token_scale = compute_token_scale<fp8_type>(block_max, scale_ub);
  if (tid == 0) {
    scale[row_idx] = token_scale;
  }
  float const inv_scale = fast_rcp_ieee(token_scale);

  fp8_type* token_out = out + row_idx * out_row_stride;
  for (int32_t vec_idx = tid; vec_idx < num_vecs; vec_idx += kBlockSize) {
    uint4 v = *reinterpret_cast<uint4 const*>(token_in + vec_idx * kVec);
    uint2 q_packed = VecOps16<scalar_t>::template quant_div_pack<fp8_type>(
        v, token_scale, inv_scale);
    *reinterpret_cast<uint2*>(token_out + vec_idx * kVec) = q_packed;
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

template <typename scalar_t, typename fp8_type>
void dispatch_dynamic_per_token_fp8_16bit(
    fp8_type* out, float* scale, scalar_t const* input, float const* scale_ub,
    int64_t num_tokens, int32_t hidden_size, int64_t in_row_stride,
    int64_t out_row_stride, cudaStream_t stream, bool use_pdl) {
  int32_t const num_vecs = hidden_size / kVec;
  if (num_vecs <= 64) {
    constexpr int kBlockThreads = 256;
    auto launch_subwarp = [&](auto lanes_tag, auto chunks_tag) {
      constexpr int kLanes = decltype(lanes_tag)::value;
      constexpr int kChunks = decltype(chunks_tag)::value;
      constexpr int64_t kRowsPerCTA = kBlockThreads / kLanes;
      uint32_t const grid_x =
          static_cast<uint32_t>((num_tokens + kRowsPerCTA - 1) / kRowsPerCTA);
      launch_with_pdl(
          dynamic_per_token_fp8_subwarp_kernel<scalar_t, fp8_type,
                                               kBlockThreads, kLanes, kChunks>,
          dim3(grid_x), dim3(kBlockThreads), stream, use_pdl, out, scale, input,
          scale_ub, num_tokens, hidden_size, in_row_stride, out_row_stride);
    };
    if (num_vecs <= 4) {
      launch_subwarp(std::integral_constant<int, 4>{},
                     std::integral_constant<int, 1>{});
    } else if (num_vecs <= 8) {
      launch_subwarp(std::integral_constant<int, 8>{},
                     std::integral_constant<int, 1>{});
    } else if (num_vecs <= 16) {
      launch_subwarp(std::integral_constant<int, 16>{},
                     std::integral_constant<int, 1>{});
    } else if (num_vecs <= 32) {
      launch_subwarp(std::integral_constant<int, 32>{},
                     std::integral_constant<int, 1>{});
    } else {
      launch_subwarp(std::integral_constant<int, 32>{},
                     std::integral_constant<int, 2>{});
    }
    return;
  }

  dim3 const grid(static_cast<uint32_t>(num_tokens));
  auto launch_reg = [&](auto block_tag, auto chunks_tag) {
    constexpr int kBlock = decltype(block_tag)::value;
    constexpr int kChunks = decltype(chunks_tag)::value;
    launch_with_pdl(
        dynamic_per_token_fp8_reg_kernel<scalar_t, fp8_type, kBlock, kChunks>,
        grid, dim3(kBlock), stream, use_pdl, out, scale, input, scale_ub,
        hidden_size, in_row_stride, out_row_stride);
  };
  if (num_vecs <= 128) {
    launch_reg(std::integral_constant<int, 128>{},
               std::integral_constant<int, 1>{});
  } else if (num_vecs <= 256) {
    launch_reg(std::integral_constant<int, 256>{},
               std::integral_constant<int, 1>{});
  } else if (num_vecs <= 512) {
    launch_reg(std::integral_constant<int, 256>{},
               std::integral_constant<int, 2>{});
  } else if (num_vecs <= 768) {
    launch_reg(std::integral_constant<int, 256>{},
               std::integral_constant<int, 3>{});
  } else if (num_vecs <= 1024) {
    launch_reg(std::integral_constant<int, 256>{},
               std::integral_constant<int, 4>{});
  } else if (num_vecs <= 1536) {
    launch_reg(std::integral_constant<int, 512>{},
               std::integral_constant<int, 3>{});
  } else if (num_vecs <= 2048) {
    launch_reg(std::integral_constant<int, 512>{},
               std::integral_constant<int, 4>{});
  } else {
    launch_with_pdl(
        dynamic_per_token_fp8_stream_kernel<scalar_t, fp8_type, 256>, grid,
        dim3(256), stream, use_pdl, out, scale, input, scale_ub, hidden_size,
        in_row_stride, out_row_stride);
  }
}

}  // namespace fp8_quant_fast
#endif  // !USE_ROCM

}  // namespace vllm

void static_scaled_fp8_quant(
    torch::stable::Tensor& out,          // [..., d]
    torch::stable::Tensor const& input,  // [..., d]
    torch::stable::Tensor const& scale,  // various shapes
    std::optional<torch::headeronly::IntHeaderOnlyArrayRef>
        opt_group_shape)  // optional explicit [group_m, group_n]
{
  STD_TORCH_CHECK(input.stride(-1) == 1,
                  "last dimension of input must be contiguous");
  STD_TORCH_CHECK(out.stride(-1) == 1,
                  "last dimension of output must be contiguous");

  const int hidden_size = input.size(-1);  // N (columns)
  if (hidden_size == 0 || input.numel() == 0) {
    return;
  }
  const int num_tokens = input.numel() / hidden_size;  // M (rows)

  // Determine group_m, group_n, and scale strides from scale shape
  // Scale indexing: scale[gi * scale_stride_j + gj * scale_stride_i]
  // where gi = m / group_m, gj = n / group_n
  int group_m, group_n;
  int64_t scale_stride_i, scale_stride_j;

  if (scale.dim() == 0 || scale.numel() == 1) {
    // Per-tensor: one scale for the entire tensor
    group_m = num_tokens;
    group_n = hidden_size;
    scale_stride_i = 0;
    scale_stride_j = 0;
  } else if (scale.dim() == 1) {
    // 1D scale: require explicit group_shape to disambiguate per-channel vs
    // per-token (avoids edge case where num_tokens == hidden_size)
    STD_TORCH_CHECK(
        opt_group_shape.has_value(),
        "1D scale requires explicit group_shape to disambiguate "
        "per-channel vs per-token quantization. "
        "Use group_shape=(-1, 1) for per-channel or group_shape=(1, "
        "-1) for per-token.");
    STD_TORCH_CHECK(opt_group_shape->size() == 2,
                    "group_shape must have exactly 2 elements, got ",
                    opt_group_shape->size());

    const auto opt_group_m = (*opt_group_shape)[0];
    const auto opt_group_n = (*opt_group_shape)[1];
    group_m = opt_group_m == -1 ? num_tokens : static_cast<int>(opt_group_m);
    group_n = opt_group_n == -1 ? hidden_size : static_cast<int>(opt_group_n);

    // Validate the explicit group shape matches the 1D scale
    const int64_t scale_len = scale.numel();
    const int64_t expected_scale_m = num_tokens / group_m;
    const int64_t expected_scale_n = hidden_size / group_n;
    const int64_t expected_scale_numel = expected_scale_m * expected_scale_n;

    STD_TORCH_CHECK(scale_len == expected_scale_numel, "1D scale length (",
                    scale_len, ") does not match expected size (",
                    expected_scale_numel, ") for group_shape (", opt_group_m,
                    ", ", opt_group_n, ") with input shape (", num_tokens, ", ",
                    hidden_size, ")");

    // For 1D scale, determine strides based on which dim is trivial
    // Scale indexing: scale[gi * scale_stride_i + gj * scale_stride_j]
    // where gi = m / group_m (row group), gj = n / group_n (col group)
    if (expected_scale_m == 1) {
      // Per-channel style: one scale in M dim, scale varies along N
      // gi = 0 always, gj varies, so stride_1 traverses the scale
      scale_stride_i = 0;
      scale_stride_j = scale.stride(0);
    } else if (expected_scale_n == 1) {
      // Per-token style: one scale in N dim, scale varies along M
      // gj = 0 always, gi varies, so stride_0 traverses the scale
      scale_stride_i = scale.stride(0);
      scale_stride_j = 0;
    } else {
      STD_TORCH_CHECK(
          false,
          "1D scale can only be used when one of the scale dimensions is 1. "
          "For 2D group scaling, use a 2D scale tensor.");
    }
  } else if (scale.dim() == 2) {
    // 2D scale: infer group sizes from scale dimensions (or use explicit if
    // provided)
    const int64_t scale_size_0 = scale.size(0);
    const int64_t scale_size_1 = scale.size(1);

    STD_TORCH_CHECK(num_tokens % scale_size_0 == 0, "num_tokens (", num_tokens,
                    ") must be divisible by scale.size(0) (", scale_size_0,
                    ")");
    STD_TORCH_CHECK(hidden_size % scale_size_1 == 0, "hidden_size (",
                    hidden_size, ") must be divisible by scale.size(1) (",
                    scale_size_1, ")");

    // Infer from 2D scale shape
    int inferred_group_m = num_tokens / scale_size_0;
    int inferred_group_n = hidden_size / scale_size_1;

    // Use explicit if provided, otherwise use inferred
    if (opt_group_shape.has_value()) {
      STD_TORCH_CHECK(opt_group_shape->size() == 2,
                      "group_shape must have exactly 2 elements, got ",
                      opt_group_shape->size());
      const auto opt_group_m = (*opt_group_shape)[0];
      const auto opt_group_n = (*opt_group_shape)[1];
      group_m = opt_group_m == -1 ? num_tokens : static_cast<int>(opt_group_m);
      group_n = opt_group_n == -1 ? hidden_size : static_cast<int>(opt_group_n);

      // Validate explicit matches inferred
      STD_TORCH_CHECK(
          group_m == inferred_group_m && group_n == inferred_group_n,
          "Explicit group_shape (", opt_group_m, ", ", opt_group_n,
          ") does not match inferred group shape (", inferred_group_m, ", ",
          inferred_group_n, ") from 2D scale tensor shape (", scale_size_0,
          ", ", scale_size_1, ")");
    } else {
      group_m = inferred_group_m;
      group_n = inferred_group_n;
    }

    scale_stride_i = scale.stride(0);
    scale_stride_j = scale.stride(1);
  } else {
    STD_TORCH_CHECK(false, "scale must be 0D, 1D, or 2D tensor, but got ",
                    scale.dim(), "D");
  }

  const int block_size = 256;
  dim3 grid(num_tokens);
  dim3 block(block_size);

  const int64_t in_row_stride = input.stride(-2);
  const int64_t out_row_stride = out.stride(-2);

  const int device_idx = input.get_device_index();
  const torch::stable::accelerator::DeviceGuard device_guard(device_idx);
  const cudaStream_t stream = get_current_cuda_stream();
#ifndef USE_ROCM
  const bool use_pdl = vllm::fp8_quant_fast::device_supports_pdl(device_idx);
#endif

  // Dispatch to template-specialized kernel based on stride pattern
  VLLM_STABLE_DISPATCH_FLOATING_TYPES(
      input.scalar_type(), "scaled_fp8_quant_kernel_scalar_type", [&] {
        VLLM_STABLE_DISPATCH_FP8_TYPES(
            out.scalar_type(), "scaled_fp8_quant_kernel_fp8_type", [&] {
              VLLM_STABLE_DISPATCH_BOOL(scale_stride_i == 0, S0_ZERO, [&] {
                VLLM_STABLE_DISPATCH_BOOL(scale_stride_j == 0, S1_ZERO, [&] {
#ifndef USE_ROCM
                  vllm::fp8_quant_fast::launch_with_pdl(
                      vllm::scaled_fp8_quant_kernel_strided_group_shape<
                          scalar_t, fp8_t, S0_ZERO, S1_ZERO>,
                      grid, block, stream, use_pdl,
                      out.mutable_data_ptr<fp8_t>(),
                      input.const_data_ptr<scalar_t>(),
                      scale.const_data_ptr<float>(), hidden_size, in_row_stride,
                      out_row_stride, group_m, group_n, scale_stride_i,
                      scale_stride_j);
#else
                  vllm::scaled_fp8_quant_kernel_strided_group_shape<
                      scalar_t, fp8_t, S0_ZERO, S1_ZERO>
                      <<<grid, block, 0, stream>>>(
                          out.mutable_data_ptr<fp8_t>(),
                          input.const_data_ptr<scalar_t>(),
                          scale.const_data_ptr<float>(), hidden_size,
                          in_row_stride, out_row_stride, group_m, group_n,
                          scale_stride_i, scale_stride_j);
#endif
                });
              });
            });
      });
}

void dynamic_scaled_fp8_quant(torch::stable::Tensor& out,          // [..., d]
                              torch::stable::Tensor const& input,  // [..., d]
                              torch::stable::Tensor& scale)        // [1]
{
  STD_TORCH_CHECK(input.stride(-1) == 1,
                  "last dimension of input must be contiguous");
  STD_TORCH_CHECK(out.stride(-1) == 1,
                  "last dimension of output must be contiguous");

  const int hidden_size = input.size(-1);
  const int device_idx = input.get_device_index();
  const torch::stable::accelerator::DeviceGuard device_guard(device_idx);
  const cudaStream_t stream = get_current_cuda_stream();

  // scale tensor should be initialised to <=0 before reduction
  STD_CUDA_CHECK(cudaMemsetAsync(scale.mutable_data_ptr<float>(), 0,
                                 sizeof(float), stream));
  if (hidden_size == 0 || input.numel() == 0) {
    return;
  }
  const int num_tokens = input.numel() / hidden_size;
  const int block_size = vllm::kFp8QuantBlockSize;
  dim3 grid(num_tokens);
  dim3 block(block_size);

  const int64_t in_row_stride = input.stride(-2);
  const int64_t out_row_stride = out.stride(-2);

#ifndef USE_ROCM
  const bool use_pdl = vllm::fp8_quant_fast::device_supports_pdl(device_idx);
#endif

  VLLM_STABLE_DISPATCH_FLOATING_TYPES(
      input.scalar_type(), "scaled_fp8_quant_kernel_scalar_type", [&] {
        VLLM_STABLE_DISPATCH_FP8_TYPES(
            out.scalar_type(), "scaled_fp8_quant_kernel_fp8_type", [&] {
              const scalar_t* in_ptr = input.const_data_ptr<scalar_t>();
              const bool flat = in_row_stride == hidden_size &&
                                hidden_size % vllm::kFp8QuantVecSize == 0 &&
                                vllm::ptr_vec_aligned(in_ptr);
              if (flat) {
                const int64_t num_vecs = input.numel() / vllm::kFp8QuantVecSize;
                const int64_t max_blocks =
                    static_cast<int64_t>(
                        get_device_prop()->multiProcessorCount) *
                    8;
                const int64_t num_blocks = std::max<int64_t>(
                    1,
                    std::min<int64_t>(
                        max_blocks, (num_vecs + block_size - 1) / block_size));
#ifndef USE_ROCM
                vllm::fp8_quant_fast::launch_with_pdl(
                    vllm::absmax_reduction_flat<scalar_t, fp8_t>,
                    dim3(num_blocks), block, stream, use_pdl,
                    scale.mutable_data_ptr<float>(), in_ptr, num_vecs);
#else
                vllm::absmax_reduction_flat<scalar_t, fp8_t>
                    <<<num_blocks, block, 0, stream>>>(
                        scale.mutable_data_ptr<float>(), in_ptr, num_vecs);
#endif
              } else {
                vllm::segmented_max_reduction_strided<scalar_t, fp8_t>
                    <<<grid, block, 0, stream>>>(
                        scale.mutable_data_ptr<float>(), in_ptr, hidden_size,
                        in_row_stride, static_cast<int64_t>(num_tokens));
              }

#ifndef USE_ROCM
              vllm::fp8_quant_fast::launch_with_pdl(
                  vllm::scaled_fp8_quant_kernel_strided_dynamic<scalar_t,
                                                                fp8_t>,
                  grid, block, stream, use_pdl, out.mutable_data_ptr<fp8_t>(),
                  input.const_data_ptr<scalar_t>(),
                  scale.const_data_ptr<float>(), hidden_size, in_row_stride,
                  out_row_stride);
#else
              vllm::scaled_fp8_quant_kernel_strided_dynamic<scalar_t, fp8_t>
                  <<<grid, block, 0, stream>>>(out.mutable_data_ptr<fp8_t>(),
                                               input.const_data_ptr<scalar_t>(),
                                               scale.const_data_ptr<float>(),
                                               hidden_size, in_row_stride,
                                               out_row_stride);
#endif
            });
      });
}

void dynamic_per_token_scaled_fp8_quant(
    torch::stable::Tensor& out,          // [..., d]
    torch::stable::Tensor const& input,  // [..., d]
    torch::stable::Tensor& scales,
    std::optional<torch::stable::Tensor> const& scale_ub) {
  STD_TORCH_CHECK(input.stride(-1) == 1,
                  "last dimension of input must be contiguous");
  STD_TORCH_CHECK(out.stride(-1) == 1,
                  "last dimension of output must be contiguous");

  const int hidden_size = input.size(-1);
  if (hidden_size == 0 || input.numel() == 0) {
    return;
  }
  const int64_t num_tokens_i64 = input.numel() / hidden_size;
  const int num_tokens = static_cast<int>(num_tokens_i64);
  const int block_size = 256;
  dim3 grid(num_tokens);
  dim3 block(std::min(hidden_size, block_size));

  const int64_t in_row_stride = input.stride(-2);
  const int64_t out_row_stride = out.stride(-2);

  const int device_idx = input.get_device_index();
  const torch::stable::accelerator::DeviceGuard device_guard(device_idx);
  const cudaStream_t stream = get_current_cuda_stream();

#ifndef USE_ROCM
  const auto stype = input.scalar_type();
  const bool is_16bit = (stype == torch::headeronly::ScalarType::BFloat16 ||
                         stype == torch::headeronly::ScalarType::Half);
  const auto inp_ptr_u = reinterpret_cast<std::uintptr_t>(input.data_ptr());
  const auto out_ptr_u = reinterpret_cast<std::uintptr_t>(out.data_ptr());
  const bool can_use_fast =
      is_16bit && (hidden_size > 0) &&
      (hidden_size % vllm::fp8_quant_fast::kVec == 0) &&
      (in_row_stride % vllm::fp8_quant_fast::kVec == 0) &&
      (out_row_stride % vllm::fp8_quant_fast::kVec == 0) &&
      (inp_ptr_u % 16 == 0) && (out_ptr_u % 8 == 0) &&
      (num_tokens_i64 > 0) &&
      (num_tokens_i64 <= static_cast<int64_t>(UINT32_MAX));
  if (can_use_fast) {
    const bool use_pdl = vllm::fp8_quant_fast::device_supports_pdl(device_idx);
    float const* scale_ub_ptr =
        scale_ub.has_value() ? scale_ub->const_data_ptr<float>() : nullptr;
    VLLM_STABLE_DISPATCH_FP8_TYPES(
        out.scalar_type(), "dynamic_per_token_fp8_fast_type", [&] {
          if (stype == torch::headeronly::ScalarType::BFloat16) {
            vllm::fp8_quant_fast::dispatch_dynamic_per_token_fp8_16bit<
                torch::headeronly::BFloat16, fp8_t>(
                out.mutable_data_ptr<fp8_t>(), scales.mutable_data_ptr<float>(),
                input.const_data_ptr<torch::headeronly::BFloat16>(),
                scale_ub_ptr, num_tokens_i64, hidden_size, in_row_stride,
                out_row_stride, stream, use_pdl);
          } else {
            vllm::fp8_quant_fast::dispatch_dynamic_per_token_fp8_16bit<
                torch::headeronly::Half, fp8_t>(
                out.mutable_data_ptr<fp8_t>(), scales.mutable_data_ptr<float>(),
                input.const_data_ptr<torch::headeronly::Half>(), scale_ub_ptr,
                num_tokens_i64, hidden_size, in_row_stride, out_row_stride,
                stream, use_pdl);
          }
        });
    return;
  }
#endif

  VLLM_STABLE_DISPATCH_FLOATING_TYPES(
      input.scalar_type(),
      "dynamic_per_token_scaled_fp8_quant_kernel_scalar_type", [&] {
        VLLM_STABLE_DISPATCH_FP8_TYPES(
            out.scalar_type(),
            "dynamic_per_token_scaled_fp8_quant_kernel_fp8_type", [&] {
              vllm::dynamic_per_token_scaled_fp8_quant_kernel_strided<scalar_t,
                                                                      fp8_t>
                  <<<grid, block, 0, stream>>>(
                      out.mutable_data_ptr<fp8_t>(),
                      scales.mutable_data_ptr<float>(),
                      input.const_data_ptr<scalar_t>(),
                      scale_ub.has_value() ? scale_ub->const_data_ptr<float>()
                                           : nullptr,
                      hidden_size, in_row_stride, out_row_stride);
            });
      });
}
