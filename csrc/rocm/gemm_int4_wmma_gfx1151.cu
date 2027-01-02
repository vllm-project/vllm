// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Fused dequant + WMMA GEMM for fp16 W4A16 at decode-sized M (up to 64 rows)
// on gfx1151. Each block computes 64 output columns. Its waves split K by
// quantization group, accumulate in fp32 registers and are summed through LDS,
// so the result is deterministic.
//
// Weights are the skinny layout of wvSplitK_int4_g: [N, K/2] bytes, where bits
// 4t and 4t+16 of each int32 hold weights 2t and 2t+1.

#include <cstdint>
#include <optional>

#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>
#include <torch/headeronly/util/Exception.h>

#include <hip/hip_runtime.h>

#include "ops.h"
#include "torch_utils.h"

namespace {

constexpr int BLOCK_N = 64;
constexpr int NT = BLOCK_N / 16;
constexpr int WAVES = 8;
constexpr int MAX_M = 64;

#if defined(__gfx1151__) || !defined(__HIP_DEVICE_COMPILE__)

using fp16x2 = _Float16 __attribute__((ext_vector_type(2)));
using fp16x16 = _Float16 __attribute__((ext_vector_type(16)));
using fp32x8 = float __attribute__((ext_vector_type(8)));

// OR-ing a nibble into fp16 1024.0 gives 1024 + q exactly, so subtracting
// zp = 1024 + z is exact and the product rounds once.
__device__ __forceinline__ fp16x2 dequant2(uint32_t w, int shift, fp16x2 zp,
                                           fp16x2 scale) {
  const uint32_t q = ((w >> shift) & 0x000F000Fu) | 0x64006400u;
  return (__builtin_bit_cast(fp16x2, q) - zp) * scale;
}

// MT: 16-row tiles of M. CHUNKS: 32-wide K chunks per quantization group.
// PREFETCH: K chunks of weights loaded ahead. A whole group is fastest, but
// four M tiles only leave registers for two.
template <int MT, int CHUNKS, int PREFETCH>
__global__ void __launch_bounds__(WAVES * 32)
    gemm_int4_wmma_kernel(const _Float16* __restrict__ a,
                          const uint8_t* __restrict__ w,
                          const _Float16* __restrict__ scales,
                          const uint32_t* __restrict__ zero_points,
                          _Float16* __restrict__ c, int M, int N, int groups,
                          int64_t a_stride, int64_t w_stride,
                          int64_t s_stride) {
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  // WMMA inputs hold the same values in lanes 0-15 and 16-31.
  const int lane16 = lane & 15;
  const int n_base = blockIdx.x * BLOCK_N;

  fp32x8 acc[MT][NT];
  #pragma unroll
  for (int mt = 0; mt < MT; ++mt)
  #pragma unroll
    for (int nt = 0; nt < NT; ++nt) acc[mt][nt] = fp32x8{};

  for (int g = wave; g < groups; g += WAVES) {
    fp16x2 scale[NT], zp[NT];
  #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int n = n_base + nt * 16 + lane16;
      scale[nt] = fp16x2(scales[n * s_stride + g]);
      const uint32_t z =
          zero_points
              ? (zero_points[(n >> 3) * s_stride + g] >> (4 * (n & 7))) & 0xF
              : 8;
      zp[nt] = __builtin_bit_cast(fp16x2, (z | (z << 16)) | 0x64006400u);
    }
  #pragma unroll
    for (int k0 = 0; k0 < CHUNKS; k0 += PREFETCH) {
      uint4 q[PREFETCH][NT];
  #pragma unroll
      for (int p = 0; p < PREFETCH; ++p)
  #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          const int64_t row = (n_base + nt * 16 + lane16) * w_stride;
          q[p][nt] =
              reinterpret_cast<const uint4*>(w + row)[g * CHUNKS + k0 + p];
        }
  #pragma unroll
      for (int p = 0; p < PREFETCH; ++p) {
        const int k = (g * CHUNKS + k0 + p) * 32;
  #pragma unroll
        for (int half = 0; half < 2; ++half) {
          fp16x16 a_frag[MT];
  #pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            const int m = mt * 16 + lane16;
            uint4 v[2] = {};
            if (m < M) {
              const uint4* src = reinterpret_cast<const uint4*>(
                  a + m * a_stride + k + half * 16);
              v[0] = src[0];
              v[1] = src[1];
            }
            a_frag[mt] = __builtin_bit_cast(fp16x16, v);
          }
  #pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            const uint32_t w0 = half ? q[p][nt].z : q[p][nt].x;
            const uint32_t w1 = half ? q[p][nt].w : q[p][nt].y;
            fp16x2 b[8];
  #pragma unroll
            for (int t = 0; t < 4; ++t) {
              b[t] = dequant2(w0, 4 * t, zp[nt], scale[nt]);
              b[4 + t] = dequant2(w1, 4 * t, zp[nt], scale[nt]);
            }
            const fp16x16 b_frag = __builtin_bit_cast(fp16x16, b);
  #pragma unroll
            for (int mt = 0; mt < MT; ++mt)
              acc[mt][nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                  a_frag[mt], b_frag, acc[mt][nt]);
          }
        }
      }
    }
  }

  // Lane l of a WMMA result holds column l % 16 of rows 2i + l / 16.
  __shared__ float partial[WAVES][NT][8][32];
  #pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
  #pragma unroll
    for (int nt = 0; nt < NT; ++nt)
  #pragma unroll
      for (int i = 0; i < 8; ++i) partial[wave][nt][i][lane] = acc[mt][nt][i];
    __syncthreads();
    for (int e = threadIdx.x; e < NT * 256; e += WAVES * 32) {
      const int nt = e >> 8, row = (e >> 4) & 15, col = e & 15;
      const int m = mt * 16 + row;
      if (m >= M) continue;
      float sum = 0.0f;
  #pragma unroll
      for (int i = 0; i < WAVES; ++i)
        sum += partial[i][nt][row >> 1][(row & 1) * 16 + col];
      c[(int64_t)m * N + n_base + nt * 16 + col] = (_Float16)sum;
    }
    __syncthreads();
  }
}

#else

template <int MT, int CHUNKS, int PREFETCH>
__global__ void gemm_int4_wmma_kernel(const _Float16*, const uint8_t*,
                                      const _Float16*, const uint32_t*,
                                      _Float16*, int, int, int, int64_t,
                                      int64_t, int64_t) {}

#endif

template <int CHUNKS, typename... Args>
void launch(int64_t M, dim3 grid, cudaStream_t stream, Args... args) {
  constexpr dim3 block(WAVES * 32);
  if (M <= 16) {
    gemm_int4_wmma_kernel<1, CHUNKS, CHUNKS>
        <<<grid, block, 0, stream>>>(args...);
  } else if (M <= 32) {
    gemm_int4_wmma_kernel<2, CHUNKS, CHUNKS>
        <<<grid, block, 0, stream>>>(args...);
  } else {
    constexpr int PREFETCH = CHUNKS < 2 ? CHUNKS : 2;
    gemm_int4_wmma_kernel<4, CHUNKS, PREFETCH>
        <<<grid, block, 0, stream>>>(args...);
  }
}

}  // namespace

torch::stable::Tensor gemm_int4_wmma_gfx1151(
    const torch::stable::Tensor& a, const torch::stable::Tensor& w,
    const torch::stable::Tensor& scales,
    const std::optional<torch::stable::Tensor>& zero_points,
    const int64_t group_size) {
  const int64_t M = a.size(0), K = a.size(1), N = w.size(0);
  STD_TORCH_CHECK(
      a.scalar_type() == torch::headeronly::ScalarType::Half &&
          scales.scalar_type() == torch::headeronly::ScalarType::Half,
      "a and scales must be fp16");
  STD_TORCH_CHECK(M >= 1 && M <= MAX_M, "M must be in [1, 64], got ", M);
  STD_TORCH_CHECK(N % BLOCK_N == 0, "N must be a multiple of 64, got ", N);
  STD_TORCH_CHECK(group_size == 32 || group_size == 64 || group_size == 128,
                  "group_size must be 32, 64 or 128, got ", group_size);
  STD_TORCH_CHECK(
      K % group_size == 0 && w.size(1) == K / 2 && w.element_size() == 1,
      "w must be [N, K/2] bytes with K a multiple of group_size");
  const int64_t groups = K / group_size;
  STD_TORCH_CHECK(scales.size(0) == N && scales.size(1) == groups,
                  "scales must be [N, K/group_size]");
  STD_TORCH_CHECK(a.stride(1) == 1 && w.stride(1) == 1 && scales.stride(1) == 1,
                  "rows must be contiguous");
  const uint32_t* zp = nullptr;
  if (zero_points.has_value()) {
    STD_TORCH_CHECK(
        zero_points->scalar_type() == torch::headeronly::ScalarType::Int &&
            zero_points->size(0) == N / 8 && zero_points->size(1) == groups &&
            zero_points->stride(0) == scales.stride(0) &&
            zero_points->stride(1) == 1,
        "zero_points must be [N/8, K/group_size] int32 with the row stride of "
        "scales");
    zp = static_cast<const uint32_t*>(zero_points->data_ptr());
  }

  torch::stable::Tensor c =
      torch::stable::empty({M, N}, a.scalar_type(), std::nullopt, a.device());
  const auto run = [&]<int CHUNKS>() {
    launch<CHUNKS>(
        M, dim3(N / BLOCK_N), get_current_cuda_stream(a.get_device_index()),
        static_cast<const _Float16*>(a.data_ptr()),
        static_cast<const uint8_t*>(w.data_ptr()),
        static_cast<const _Float16*>(scales.data_ptr()), zp,
        static_cast<_Float16*>(c.mutable_data_ptr()), static_cast<int>(M),
        static_cast<int>(N), static_cast<int>(groups), a.stride(0), w.stride(0),
        scales.stride(0));
  };
  if (group_size == 32) {
    run.operator()<1>();
  } else if (group_size == 64) {
    run.operator()<2>();
  } else {
    run.operator()<4>();
  }
  return c;
}
