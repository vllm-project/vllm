// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Fused dequant + wave32 WMMA GEMM for symmetric group-128 bf16 W4A16 at
// decode-sized M (up to 32 rows) on RDNA4 (gfx1200/gfx1201).
//
// Weights use the vLLM RDNA hybrid ExLlama-shuffle layout: int8 [N, K/2]
// (reinterpreted as uint32 [N, K/8]), where nibble j of each uint32 word holds
// k = [0, 2, 4, 6, 1, 3, 5, 7][j] of the 8-element K block.
//
// Dequantization builds bf16 pairs `128 + q` directly via
// `((word >> (4 * p)) & 0x000F000F) | 0x43004300` (exact in bf16), feeds them
// to `v_wmma_f32_16x16x16_bf16`, removes the `+136` offset (128 + uint4b8
// zero-point 8) once per group in fp32 using the activation row sum, and
// applies the per-group scale once. Waves split K by quantization group and
// reduce in fp32 through LDS, so the output is deterministic.

#include <cstdint>
#include <optional>

#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>
#include <torch/headeronly/util/Exception.h>

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#include "ops.h"
#include "torch_utils.h"

namespace {

constexpr int WAVES = 4;
constexpr int GROUP_SIZE = 128;
constexpr int MAX_M = 32;

#if defined(__gfx1200__) || defined(__gfx1201__) || \
    !defined(__HIP_DEVICE_COMPILE__)

using bf16x8 = __bf16 __attribute__((ext_vector_type(8)));
using f32x8 = float __attribute__((ext_vector_type(8)));
using u32x4 = uint32_t __attribute__((ext_vector_type(4)));

template <int MT, int NT>
__global__ __launch_bounds__(32 * WAVES) void gemm_int4_wmma_gfx12_kernel(
    const __bf16* __restrict__ A, const uint32_t* __restrict__ W,
    const __bf16* __restrict__ S, __bf16* __restrict__ out_, int M_, int N,
    int K, int64_t lda_, int64_t ldw /* uint32 per row */,
    int64_t lds /* scales per row */) {
  const int mbase = blockIdx.y * 16 * MT;
  const __bf16* __restrict__ Ab = A + static_cast<int64_t>(mbase) * lda_;
  __bf16* __restrict__ out = out_ + static_cast<int64_t>(mbase) * N;
  const int M = min(M_ - mbase, 16 * MT);
  const int64_t lda = lda_;
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  const int nn = lane & 15;
  const int h = lane >> 4;
  const int n0 = blockIdx.x * 16 * NT;
  const int ng = K >> 7;

  f32x8 acc[MT][NT];
#pragma unroll
  for (int a = 0; a < MT; ++a) {
#pragma unroll
    for (int b = 0; b < NT; ++b) {
      acc[a][b] = f32x8{0, 0, 0, 0, 0, 0, 0, 0};
    }
  }
  __shared__ float sbuf[WAVES][MT][32];

  for (int g = wave; g < ng; g += WAVES) {
    bf16x8 af[MT][8];
    float ssum[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int m = mt * 16 + nn;
      float s = 0.0f;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        u32x4 v = u32x4{0, 0, 0, 0};
        if (m < M) {
          v = *reinterpret_cast<const u32x4*>(
              Ab + static_cast<int64_t>(m) * lda + g * GROUP_SIZE + 64 * h +
              8 * j);
        }
        af[mt][j] = __builtin_bit_cast(bf16x8, v);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          s += __uint_as_float(v[e] << 16) +
               __uint_as_float(v[e] & 0xffff0000u);
        }
      }
      ssum[mt] = s;
    }

    float sd[MT][8];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      sbuf[wave][mt][lane] = ssum[mt];
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        sd[mt][i] =
            sbuf[wave][mt][8 * h + i] + sbuf[wave][mt][8 * h + i + 16];
      }
    }
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
    __builtin_amdgcn_wave_barrier();

#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int n = n0 + nt * 16 + nn;
      const uint4* wp = reinterpret_cast<const uint4*>(
          W + static_cast<int64_t>(n) * ldw + g * 16 + h * 8);
      const uint4 w0 = wp[0];
      const uint4 w1 = wp[1];
      const uint32_t x[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
      const float sc = static_cast<float>(S[static_cast<int64_t>(n) * lds + g]);
      f32x8 part[MT];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        part[mt] = f32x8{0, 0, 0, 0, 0, 0, 0, 0};
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        u32x4 d;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          d[p] = ((x[j] >> (4 * p)) & 0x000F000Fu) | 0x43004300u;
        }
        const bf16x8 bw = __builtin_bit_cast(bf16x8, d);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          part[mt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
              af[mt][j], bw, part[mt]);
        }
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          acc[mt][nt][i] += sc * (part[mt][i] - 136.0f * sd[mt][i]);
        }
      }
    }
  }

  __shared__ float red[WAVES][MT * NT * 8][32];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        red[wave][(mt * NT + nt) * 8 + i][lane] = acc[mt][nt][i];
      }
    }
  }
  __syncthreads();

  for (int idx = threadIdx.x; idx < MT * NT * 8 * 32; idx += 32 * WAVES) {
    const int slot = idx >> 5;
    const int l = idx & 31;
    float v = 0.0f;
#pragma unroll
    for (int w = 0; w < WAVES; ++w) {
      v += red[w][slot][l];
    }
    const int i = slot & 7;
    const int nt = (slot >> 3) % NT;
    const int mt = (slot >> 3) / NT;
    const int m = mt * 16 + 8 * (l >> 4) + i;
    const int n = n0 + nt * 16 + (l & 15);
    if (m < M) {
      out[static_cast<int64_t>(m) * N + n] = static_cast<__bf16>(v);
    }
  }
}

#else

template <int MT, int NT>
__global__ void gemm_int4_wmma_gfx12_kernel(const __bf16*, const uint32_t*,
                                            const __bf16*, __bf16*, int, int,
                                            int, int64_t, int64_t, int64_t) {}

#endif

template <int MT, int NT>
void launch_wmma(const torch::stable::Tensor& a, const torch::stable::Tensor& w,
                 const torch::stable::Tensor& scales,
                 torch::stable::Tensor& out) {
  const int M = static_cast<int>(a.size(0));
  const int K = static_cast<int>(a.size(1));
  const int N = static_cast<int>(w.size(0));
  const dim3 grid(N / (16 * NT), (M + 16 * MT - 1) / (16 * MT));
  const dim3 block(32 * WAVES);
  const auto stream = get_current_cuda_stream(a.get_device_index());
  gemm_int4_wmma_gfx12_kernel<MT, NT><<<grid, block, 0, stream>>>(
      static_cast<const __bf16*>(a.data_ptr()),
      static_cast<const uint32_t*>(w.data_ptr()),
      static_cast<const __bf16*>(scales.data_ptr()),
      static_cast<__bf16*>(out.mutable_data_ptr()), M, N, K, a.stride(0),
      w.stride(0) / 4, scales.stride(0));
}

}  // namespace

torch::stable::Tensor gemm_int4_wmma_gfx12(
    const torch::stable::Tensor& a, const torch::stable::Tensor& w,
    const torch::stable::Tensor& scales) {
  const int64_t M = a.size(0);
  const int64_t K = a.size(1);
  const int64_t N = w.size(0);

  STD_TORCH_CHECK(
      a.scalar_type() == torch::headeronly::ScalarType::BFloat16 &&
          scales.scalar_type() == torch::headeronly::ScalarType::BFloat16,
      "a and scales must be bf16");
  STD_TORCH_CHECK(M >= 1 && M <= MAX_M, "M must be in [1, 32], got ", M);
  STD_TORCH_CHECK(K % GROUP_SIZE == 0 && w.size(1) == K / 2 &&
                      w.element_size() == 1,
                  "w must be [N, K/2] bytes with K a multiple of 128");
  STD_TORCH_CHECK(scales.size(0) == N && scales.size(1) == K / GROUP_SIZE,
                  "scales must be [N, K/128]");
  STD_TORCH_CHECK(a.stride(1) == 1 && w.stride(1) == 1 && scales.stride(1) == 1,
                  "rows must be contiguous");
  STD_TORCH_CHECK(a.stride(0) % 8 == 0 && w.stride(0) % 16 == 0,
                  "a and w row strides must be 16-byte aligned");
  STD_TORCH_CHECK(
      reinterpret_cast<uintptr_t>(a.data_ptr()) % 16 == 0 &&
          reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0,
      "a and w pointers must be 16-byte aligned");

  torch::stable::Tensor out =
      torch::stable::empty({M, N}, a.scalar_type(), std::nullopt, a.device());

  if (M <= 16) {
    if (N % 64 == 0) {
      launch_wmma<1, 4>(a, w, scales, out);
    } else {
      STD_TORCH_CHECK(N % 32 == 0, "N must be a multiple of 32, got ", N);
      launch_wmma<1, 2>(a, w, scales, out);
    }
  } else {
    STD_TORCH_CHECK(N % 32 == 0, "N must be a multiple of 32, got ", N);
    launch_wmma<2, 2>(a, w, scales, out);
  }
  return out;
}
