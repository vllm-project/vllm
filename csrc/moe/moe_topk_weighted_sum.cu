// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Fused MoE top-k weighted reduction.
//
// Fuses the two steps used after the NVFP4 Marlin GEMM2 path:
//
//   out[m, k] = dtype( sum_t float( dtype( float(x[m, t, k]) * w[m, t] ) ) )
//
// where x is the unweighted GEMM2 output [M, topk, K], w the router weights
// [M, topk] (FP32) and out [M, K], all with matching float16 or bfloat16 x/out
// dtype. Every product is rounded to the element dtype before being
// accumulated in FP32 in ascending top-k order, and the final sum is rounded
// to the element dtype. This matches weighting the unweighted GEMM2 rows in
// FP32 and reducing them with ``ops.moe_sum`` bit for bit while reading x
// only once.
//
// The Triton moe_fused_mul_sum kernel accumulates unrounded float(x) * w
// products and therefore does not match this eager rounding contract.
//
// The kernel is intentionally simple SIMT code: one thread handles eight
// contiguous columns (one 16-byte vector) and one block covers a tile of
// 2048 columns for one token.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <limits>

#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>

#include "torch_utils.h"

namespace vllm {
namespace moe_topk_weighted_sum {

constexpr int kVec = 8;        // elements per thread (one 16-byte uint4)
constexpr int kThreads = 256;  // one block covers 256 * 8 = 2048 elements / row

template <typename T>
struct ElemTraits;

template <>
struct ElemTraits<__half> {
  static __device__ __forceinline__ float to_float(__half v) {
    return __half2float(v);
  }
  static __device__ __forceinline__ __half from_float(float v) {
    return __float2half_rn(v);
  }
};

template <>
struct ElemTraits<__nv_bfloat16> {
  static __device__ __forceinline__ float to_float(__nv_bfloat16 v) {
    return __bfloat162float(v);
  }
  static __device__ __forceinline__ __nv_bfloat16 from_float(float v) {
    return __float2bfloat16_rn(v);
  }
};

template <typename T>
__global__ void topk_weighted_sum_kernel(const T* __restrict__ x,
                                         const float* __restrict__ weights,
                                         T* __restrict__ out, int M, int topk,
                                         int K) {
  const int m = blockIdx.x;
  if (m >= M) return;
  const int col = blockIdx.y * (kThreads * kVec) + threadIdx.x * kVec;
  if (col >= K) return;

  const float* wrow = weights + static_cast<size_t>(m) * topk;
  const T* xrow = x + static_cast<size_t>(m) * topk * K + col;

  float acc[kVec];
#pragma unroll
  for (int i = 0; i < kVec; ++i) acc[i] = 0.0f;

  for (int t = 0; t < topk; ++t) {
    const uint4 raw =
        *reinterpret_cast<const uint4*>(xrow + static_cast<size_t>(t) * K);
    const T* elems = reinterpret_cast<const T*>(&raw);
    const float w = wrow[t];
#pragma unroll
    for (int j = 0; j < kVec; ++j) {
      const float prod = ElemTraits<T>::to_float(elems[j]) * w;
      acc[j] += ElemTraits<T>::to_float(ElemTraits<T>::from_float(prod));
    }
  }

  alignas(16) T packed[kVec];
#pragma unroll
  for (int j = 0; j < kVec; ++j) {
    packed[j] = ElemTraits<T>::from_float(acc[j]);
  }
  *reinterpret_cast<uint4*>(out + static_cast<size_t>(m) * K + col) =
      *reinterpret_cast<const uint4*>(packed);
}

}  // namespace moe_topk_weighted_sum
}  // namespace vllm

void moe_topk_weighted_sum(torch::stable::Tensor const& x,
                           torch::stable::Tensor const& topk_weights,
                           torch::stable::Tensor& out) {
  using torch::headeronly::ScalarType;
  using namespace vllm::moe_topk_weighted_sum;

  STD_TORCH_CHECK(x.device().is_cuda() && topk_weights.device().is_cuda() &&
                      out.device().is_cuda(),
                  "moe_topk_weighted_sum: x, topk_weights and out must be "
                  "CUDA tensors");
  int const device = x.get_device_index();
  STD_TORCH_CHECK(topk_weights.get_device_index() == device &&
                      out.get_device_index() == device,
                  "moe_topk_weighted_sum: all tensors must be on the same "
                  "device");
  STD_TORCH_CHECK(
      (x.scalar_type() == ScalarType::Half ||
       x.scalar_type() == ScalarType::BFloat16) &&
          out.scalar_type() == x.scalar_type() &&
          topk_weights.scalar_type() == ScalarType::Float,
      "moe_topk_weighted_sum: expected matching float16 or bfloat16 x/out "
      "and float32 topk_weights");
  STD_TORCH_CHECK(x.dim() == 3 && topk_weights.dim() == 2 && out.dim() == 2,
                  "moe_topk_weighted_sum: expected x [M, topk, K], "
                  "topk_weights [M, topk] and out [M, K]");
  int64_t const M = x.size(0);
  int64_t const topk = x.size(1);
  int64_t const K = x.size(2);
  STD_TORCH_CHECK(topk_weights.size(0) == M && topk_weights.size(1) == topk,
                  "moe_topk_weighted_sum: topk_weights must have shape "
                  "[M, topk]");
  STD_TORCH_CHECK(out.size(0) == M && out.size(1) == K,
                  "moe_topk_weighted_sum: out must have shape [M, K]");
  if (M == 0) return;

  STD_TORCH_CHECK(topk > 0, "moe_topk_weighted_sum: topk must be positive");
  STD_TORCH_CHECK(K > 0 && K % kVec == 0,
                  "moe_topk_weighted_sum: K must be positive and divisible "
                  "by 8, got ",
                  K);
  STD_TORCH_CHECK(
      x.is_contiguous() && topk_weights.is_contiguous() && out.is_contiguous(),
      "moe_topk_weighted_sum: x, topk_weights and out must be "
      "contiguous");
  constexpr int64_t kMaxInt = std::numeric_limits<int>::max();
  STD_TORCH_CHECK(M <= kMaxInt && topk <= kMaxInt && K <= kMaxInt,
                  "moe_topk_weighted_sum: tensor dimensions exceed int32");

  torch::stable::accelerator::DeviceGuard const device_guard(device);
  cudaDeviceProp const* properties = get_device_prop();
  STD_TORCH_CHECK(properties->major * 10 + properties->minor >= 75,
                  "moe_topk_weighted_sum requires compute capability 7.5 or "
                  "newer");

  constexpr size_t kElemBytes = 2;
  constexpr size_t kWeightBytes = 4;
  uintptr_t const x_begin = reinterpret_cast<uintptr_t>(x.const_data_ptr());
  uintptr_t const w_begin =
      reinterpret_cast<uintptr_t>(topk_weights.const_data_ptr());
  uintptr_t const out_begin =
      reinterpret_cast<uintptr_t>(out.mutable_data_ptr());
  STD_TORCH_CHECK(
      x_begin % 16 == 0 && out_begin % 16 == 0 && w_begin % kWeightBytes == 0,
      "moe_topk_weighted_sum: x and out must be 16-byte aligned "
      "and topk_weights must be 4-byte aligned");
  uintptr_t const x_end =
      x_begin + static_cast<size_t>(M) * topk * K * kElemBytes;
  uintptr_t const w_end =
      w_begin + static_cast<size_t>(M) * topk * kWeightBytes;
  uintptr_t const out_end = out_begin + static_cast<size_t>(M) * K * kElemBytes;
  STD_TORCH_CHECK(x_end <= w_begin || w_end <= x_begin,
                  "moe_topk_weighted_sum: x and topk_weights must not overlap");
  STD_TORCH_CHECK(x_end <= out_begin || out_end <= x_begin,
                  "moe_topk_weighted_sum: x and out must not overlap");
  STD_TORCH_CHECK(
      w_end <= out_begin || out_end <= w_begin,
      "moe_topk_weighted_sum: topk_weights and out must not overlap");

  int64_t const tiles = (K + kThreads * kVec - 1) / (kThreads * kVec);
  // CUDA gridDim.y is limited to 65535 blocks.
  STD_TORCH_CHECK(tiles <= 65535,
                  "moe_topk_weighted_sum: K is too large for the launch grid");
  dim3 const grid(static_cast<unsigned int>(M),
                  static_cast<unsigned int>(tiles));
  cudaStream_t const stream = get_current_cuda_stream(device);
  if (x.scalar_type() == ScalarType::Half) {
    topk_weighted_sum_kernel<__half><<<grid, kThreads, 0, stream>>>(
        static_cast<const __half*>(x.const_data_ptr()),
        static_cast<const float*>(topk_weights.const_data_ptr()),
        static_cast<__half*>(out.mutable_data_ptr()), static_cast<int>(M),
        static_cast<int>(topk), static_cast<int>(K));
  } else {
    topk_weighted_sum_kernel<__nv_bfloat16><<<grid, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.const_data_ptr()),
        static_cast<const float*>(topk_weights.const_data_ptr()),
        static_cast<__nv_bfloat16*>(out.mutable_data_ptr()),
        static_cast<int>(M), static_cast<int>(topk), static_cast<int>(K));
  }
  cudaError_t const err = cudaGetLastError();
  STD_TORCH_CHECK(err == cudaSuccess, "moe_topk_weighted_sum launch failed: ",
                  cudaGetErrorString(err));
}
