// FP8 skinny GEMM: out[M, N] = (a[M, K] @ b[N, K]^T) * a_scale * b_scale
// (+ bias) for M <= 16, with FP8 E4M3 a and b, per-tensor FP32 scales and BF16
// output.
//
// mma.sync m16n8k32 e4m3 x e4m3 -> f32: token rows are the A rows, eight
// weight rows are one n8 B tile. In each 64-wide K chunk, lane q of a row
// group owns bytes [16q, 16q + 16) of its weight row and of its activation
// row and loads each with one 16-byte load. mma step s (0 or 1) uses words
// 2s and 2s + 1 of those bytes as the fragments of logical K [4q, 4q + 4) and
// [16 + 4q, 20 + 4q). A and B use the same mapping, so no shuffles or weight
// repacking are needed.
//
// One CTA per 8 * NT weight rows; its KS warps split K and are reduced through
// shared memory. TWO: M > 8, tokens 8..15 are loaded too.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace vllm::fp8_skinny_mm {

constexpr int kChunk = 64;

__device__ __forceinline__ void mma_e4m3(float (&d)[4], uint32_t a0,
                                         uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int KS, int NT, int NCW, bool TWO>
__global__ void __launch_bounds__(32 * KS)
    fp8_skinny_mm_kernel(const uint8_t* __restrict__ a,
                         const uint8_t* __restrict__ b,
                         const float* __restrict__ a_scale,
                         const float* __restrict__ b_scale,
                         const __nv_bfloat16* __restrict__ bias,
                         __nv_bfloat16* __restrict__ out, int M, int N, int K,
                         int a_stride) {
  __shared__ float red[KS > 1 ? KS - 1 : 1][NT][4][32];
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int g = lane / 4, q = lane % 4;
  const int n0 = blockIdx.x * 8 * NT;
  const int per_warp = K / kChunk / KS;
  const int kc0 = warp * per_warp;

  float acc[NT][4];
#pragma unroll
  for (int t = 0; t < NT; ++t)
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[t][i] = 0.f;

  for (int base = 0; base < per_warp; base += NCW) {
    uint4 bq[NCW][NT];
#pragma unroll
    for (int c = 0; c < NCW; ++c)
#pragma unroll
      for (int t = 0; t < NT; ++t)
        bq[c][t] = __ldg(reinterpret_cast<const uint4*>(
            b + static_cast<size_t>(n0 + t * 8 + g) * K +
            (kc0 + base + c) * kChunk + q * 16));
    uint4 av[2][NCW];  // tokens g and g + 8
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int c = 0; c < NCW; ++c) {
        const int tok = g + 8 * h;
        av[h][c] = ((h == 0 || TWO) && tok < M)
                       ? *reinterpret_cast<const uint4*>(
                             a + static_cast<size_t>(tok) * a_stride +
                             (kc0 + base + c) * kChunk + q * 16)
                       : make_uint4(0, 0, 0, 0);
      }
#pragma unroll
    for (int c = 0; c < NCW; ++c) {
      const uint32_t a0[4] = {av[0][c].x, av[0][c].y, av[0][c].z, av[0][c].w};
      const uint32_t a1[4] = {av[1][c].x, av[1][c].y, av[1][c].z, av[1][c].w};
#pragma unroll
      for (int t = 0; t < NT; ++t) {
        const uint32_t bw[4] = {bq[c][t].x, bq[c][t].y, bq[c][t].z, bq[c][t].w};
#pragma unroll
        for (int s = 0; s < 2; ++s)
          mma_e4m3(acc[t], a0[2 * s], a1[2 * s], a0[2 * s + 1], a1[2 * s + 1],
                   bw[2 * s], bw[2 * s + 1]);
      }
    }
  }

  if constexpr (KS > 1) {
    if (warp > 0) {
#pragma unroll
      for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int i = 0; i < 4; ++i) red[warp - 1][t][i][lane] = acc[t][i];
    }
    __syncthreads();
    if (warp > 0) return;
#pragma unroll
    for (int v = 0; v < KS - 1; ++v)
#pragma unroll
      for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[t][i] += red[v][t][i][lane];
  }

  const float scale = __ldg(a_scale) * __ldg(b_scale);
#pragma unroll
  for (int t = 0; t < NT; ++t) {
    const int col = n0 + t * 8 + 2 * q;
    float c0 = 0.f, c1 = 0.f;
    if (bias != nullptr) {
      c0 = __bfloat162float(bias[col]);
      c1 = __bfloat162float(bias[col + 1]);
    }
#pragma unroll
    for (int h = 0; h < (TWO ? 2 : 1); ++h) {
      const int tok = 8 * h + g;
      if (tok >= M) continue;
      __nv_bfloat162 o;
      o.x = __float2bfloat16_rn(acc[t][2 * h] * scale + c0);
      o.y = __float2bfloat16_rn(acc[t][2 * h + 1] * scale + c1);
      *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(tok) * N +
                                         col) = o;
    }
  }
}

template <int KS, int NT, int NCW, bool TWO>
cudaError_t launch(const uint8_t* a, const uint8_t* b, const float* a_scale,
                   const float* b_scale, const __nv_bfloat16* bias,
                   __nv_bfloat16* out, int M, int N, int K, int a_stride,
                   cudaStream_t stream) {
  fp8_skinny_mm_kernel<KS, NT, NCW, TWO><<<N / (8 * NT), 32 * KS, 0, stream>>>(
      a, b, a_scale, b_scale, bias, out, M, N, K, a_stride);
  return cudaGetLastError();
}

}  // namespace vllm::fp8_skinny_mm
