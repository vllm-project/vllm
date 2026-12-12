// NVFP4 MoE with BF16 activations (W4A16) for small batches on SM12x: gate_up +
// SiLU, down, top-k combine.
//
// Weights are the NVFP4 tensors b12x runs on
// (vllm/model_executor/layers/fused_moe/b12x.py): w13 uint8 [E, 2I, H/2]
// holding the I up rows, then the I gate rows (b12x's kernel order; two E2M1
// codes per byte, low nibble first), w2 uint8 [E, H, I/2], E4M3 block
// scales (one per 16 K) in the swizzled 128x4 layout, and one FP32 global scale
// per expert. ids are the router's int32 [M, 8] expert ids; slot s = t * 8 + j
// is token t's j-th expert. A slot with id -1 (e.g. padding) contributes zero.
//
// One CTA per (slot, n-tile). A CTA whose expert already appears at an earlier
// slot exits, so every routed expert's weights are read once for all of its
// tokens; the token rows are the A rows of mma.sync m16n8k16 (up to 16 tokens),
// weight rows are the B tiles. K is permuted so that each lane's 16 contiguous
// weight bytes (32 codes) feed its own B fragments: lane q of a row owns K
// [32q, 32q + 32) of each 128-wide chunk, and the activations are read with the
// same permutation. KS warps split K and are reduced through shared memory.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace vllm::nvfp4_moe_w4a16 {

constexpr int kTopK = 8;
constexpr int kChunk = 128;  // K per chunk: 64 weight bytes per row

// Four bytes of E2M1 code pairs -> four bf16x2 (code * scale, exact).
__device__ __forceinline__ void dq_word(uint32_t w, uint32_t s2, uint32_t& o0,
                                        uint32_t& o1, uint32_t& o2,
                                        uint32_t& o3) {
  asm("{\n.reg .b8 b0, b1, b2, b3;\n"
      "mov.b32 {b0, b1, b2, b3}, %4;\n"
      "cvt.rn.bf16x2.e2m1x2 %0, b0;\n"
      "cvt.rn.bf16x2.e2m1x2 %1, b1;\n"
      "cvt.rn.bf16x2.e2m1x2 %2, b2;\n"
      "cvt.rn.bf16x2.e2m1x2 %3, b3;\n"
      "mul.rn.bf16x2 %0, %0, %5;\n"
      "mul.rn.bf16x2 %1, %1, %5;\n"
      "mul.rn.bf16x2 %2, %2, %5;\n"
      "mul.rn.bf16x2 %3, %3, %5;\n}"
      : "=r"(o0), "=r"(o1), "=r"(o2), "=r"(o3)
      : "r"(w), "r"(s2));
}

__device__ __forceinline__ void mma_bf16(float (&d)[4], uint32_t a0,
                                         uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, "
      "{%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// E4M3 byte -> bf16 in both halves (exact).
__device__ __forceinline__ uint32_t scale_bf16x2(uint32_t byte) {
  __nv_fp8_e4m3 f;
  f.__x = static_cast<__nv_fp8_storage_t>(byte);
  const uint32_t u = __bfloat16_as_ushort(__float2bfloat16_rn(float(f)));
  return u | (u << 16);
}

// Byte offset of the E4M3 scale of (row, 16-K group g) in the swizzled 128x4
// layout of [E, rows, k / 16].
__device__ __forceinline__ size_t sf_off(int64_t e, int row, int g, int rows,
                                         int k) {
  return (static_cast<size_t>(e * (rows / 128) + row / 128) * (k / 64) +
          g / 4) *
             512 +
         (row % 32) * 16 + ((row % 128) / 32) * 4 + g % 4;
}

__device__ __forceinline__ float silu(float x) {
  return x / (1.0f + __expf(-x));
}

// Programmatic dependent launch: each of the three kernels may start while the
// previous one runs (see nvfp4_moe_w4a16.cu). Without that launch attribute
// these are no-ops.
__device__ __forceinline__ void wait_previous_kernel() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void launch_next_kernel() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// The expert of slot p, whether p is its first slot, and which of slots 0..127
// route to it.
struct Route {
  int e;
  bool first;
  uint32_t m[4];
};

__device__ __forceinline__ Route route(const int* __restrict__ ids, int p,
                                       int M, int lane) {
  Route r;
  r.e = __ldg(ids + p);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int s = i * 32 + lane;
    r.m[i] = __ballot_sync(0xffffffffu, s < M * kTopK && __ldg(ids + s) == r.e);
  }
  int first = 128;
#pragma unroll
  for (int i = 3; i >= 0; --i)
    if (r.m[i]) first = i * 32 + __ffs(r.m[i]) - 1;
  r.first = first == p && r.e >= 0;
  return r;
}

// Slot through which token t reaches this expert, or -1.
__device__ __forceinline__ int token_slot(const Route& r, int t) {
  const uint32_t bits = (r.m[t / 4] >> ((t % 4) * 8)) & 0xffu;
  return bits ? t * kTopK + __ffs(bits) - 1 : -1;
}

// Loads 32 BF16 activations (K [32q, 32q + 32) of chunk kc) of row `row`, or
// zeros.
__device__ __forceinline__ void load_a(uint4 (&v)[4], const __nv_bfloat16* base,
                                       bool valid) {
  const uint4* p = reinterpret_cast<const uint4*>(base);
#pragma unroll
  for (int i = 0; i < 4; ++i)
    v[i] = valid ? __ldg(p + i) : make_uint4(0, 0, 0, 0);
}

// acc[t] += A (rows: v0 tokens 0..7, v1 tokens 8..15) x dequantized 16-byte
// weight words wq[t] of NTL tiles.
template <int NTL, bool TWO>
__device__ __forceinline__ void mma_chunk(float (&acc)[NTL][4],
                                          const uint4 (&v0)[4],
                                          const uint4 (&v1)[4],
                                          const uint4 (&wq)[NTL],
                                          const uint32_t (&sc)[NTL]) {
  uint32_t xa[16], xb[16];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    xa[4 * i] = v0[i].x, xa[4 * i + 1] = v0[i].y, xa[4 * i + 2] = v0[i].z,
           xa[4 * i + 3] = v0[i].w;
    xb[4 * i] = TWO ? v1[i].x : 0u, xb[4 * i + 1] = TWO ? v1[i].y : 0u;
    xb[4 * i + 2] = TWO ? v1[i].z : 0u, xb[4 * i + 3] = TWO ? v1[i].w : 0u;
  }
#pragma unroll
  for (int t = 0; t < NTL; ++t) {
    const uint32_t sA = scale_bf16x2(sc[t] & 0xffu),
                   sB = scale_bf16x2(sc[t] >> 8);
    const uint32_t wd[4] = {wq[t].x, wq[t].y, wq[t].z, wq[t].w};
#pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
      uint32_t b[4];
      dq_word(wd[wi], wi < 2 ? sA : sB, b[0], b[1], b[2], b[3]);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int s = 2 * wi + h;
        mma_bf16(acc[t], xa[2 * s], xb[2 * s], xa[2 * s + 1], xb[2 * s + 1],
                 b[2 * h], b[2 * h + 1]);
      }
    }
  }
}

// Sums the KS warps' accumulators into warp 0. Returns false in the other
// warps.
template <int KS, int NTL>
__device__ __forceinline__ bool reduce_warps(float (&acc)[NTL][4],
                                             float (*red)[NTL][4][32], int warp,
                                             int lane) {
  if constexpr (KS > 1) {
    if (warp > 0) {
#pragma unroll
      for (int t = 0; t < NTL; ++t)
#pragma unroll
        for (int i = 0; i < 4; ++i) red[warp - 1][t][i][lane] = acc[t][i];
    }
    __syncthreads();
    if (warp > 0) return false;
#pragma unroll
    for (int v = 0; v < KS - 1; ++v)
#pragma unroll
      for (int t = 0; t < NTL; ++t)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[t][i] += red[v][t][i][lane];
  }
  return true;
}

// act[slot, c] = silu(gate) * up for the 8 * NT intermediate columns of this
// CTA. K = H = KS * NC * 128.
template <int KS, int NC, int NT, bool TWO>
__global__ void __launch_bounds__(32 * KS)
    gate_up_kernel(const __nv_bfloat16* __restrict__ x,
                   const int* __restrict__ ids, const uint8_t* __restrict__ w,
                   const uint8_t* __restrict__ sf,
                   const float* __restrict__ alpha,
                   __nv_bfloat16* __restrict__ act, int M, int I) {
  constexpr int H = KS * NC * kChunk;
  constexpr int NTL = 2 * NT;  // NT up tiles, then NT gate tiles
  __shared__ float red[KS > 1 ? KS - 1 : 1][NTL][4][32];
  wait_previous_kernel();  // x and ids
  launch_next_kernel();
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const Route r = route(ids, blockIdx.x, M, lane);
  if (!r.first) return;
  const int64_t e = r.e;
  const int g = lane / 4, q = lane % 4;
  const int c0 = blockIdx.y * 8 * NT;
  int rows[NTL];
#pragma unroll
  for (int j = 0; j < NT; ++j) {
    rows[j] = c0 + 8 * j + g;
    rows[NT + j] = I + c0 + 8 * j + g;
  }
  const bool v0 = g < M && token_slot(r, g) >= 0;
  const bool v1 = TWO && g + 8 < M && token_slot(r, g + 8) >= 0;
  uint4 xv0[NC][4], xv1[NC][4], wq[NC][NTL];
  uint32_t sc[NC][NTL];
#pragma unroll
  for (int c = 0; c < NC; ++c) {
    const int kc = warp * NC + c;
    load_a(xv0[c], x + static_cast<size_t>(g) * H + kc * kChunk + q * 32, v0);
    load_a(xv1[c], x + static_cast<size_t>(g + 8) * H + kc * kChunk + q * 32,
           v1);
#pragma unroll
    for (int t = 0; t < NTL; ++t) {
      wq[c][t] = __ldg(reinterpret_cast<const uint4*>(
          w + (static_cast<size_t>(e) * 2 * I + rows[t]) * (H / 2) + kc * 64 +
          q * 16));
      sc[c][t] = __ldg(reinterpret_cast<const uint16_t*>(
          sf + sf_off(e, rows[t], kc * 8 + 2 * q, 2 * I, H)));
    }
  }
  float acc[NTL][4] = {};
#pragma unroll
  for (int c = 0; c < NC; ++c)
    mma_chunk<NTL, TWO>(acc, xv0[c], xv1[c], wq[c], sc[c]);
  if (!reduce_warps<KS, NTL>(acc, red, warp, lane)) return;

  const float gs = __ldg(alpha + e);
#pragma unroll
  for (int j = 0; j < NT; ++j)
#pragma unroll
    for (int half = 0; half < (TWO ? 2 : 1); ++half) {
      const int tok = g + 8 * half;
      const int slot = tok < M ? token_slot(r, tok) : -1;
      if (slot < 0) continue;
      __nv_bfloat162 o;
      o.x = __float2bfloat16_rn(silu(acc[NT + j][2 * half] * gs) *
                                (acc[j][2 * half] * gs));
      o.y = __float2bfloat16_rn(silu(acc[NT + j][2 * half + 1] * gs) *
                                (acc[j][2 * half + 1] * gs));
      *reinterpret_cast<__nv_bfloat162*>(act + static_cast<size_t>(slot) * I +
                                         c0 + 8 * j + 2 * q) = o;
    }
}

// y[slot, :] = act[slot, :] @ w2[e]^T for the 32 output columns of this CTA. K
// = I = KS * NC * 128.
template <int KS, int NC, bool TWO>
__global__ void __launch_bounds__(32 * KS)
    down_kernel(const __nv_bfloat16* __restrict__ act,
                const int* __restrict__ ids, const uint8_t* __restrict__ w,
                const uint8_t* __restrict__ sf, const float* __restrict__ alpha,
                __nv_bfloat16* __restrict__ y, int M, int H) {
  constexpr int I = KS * NC * kChunk;
  constexpr int NTL = 4;
  __shared__ float red[KS > 1 ? KS - 1 : 1][NTL][4][32];
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const Route r = route(ids, blockIdx.x, M, lane);
  if (!r.first) return;
  const int64_t e = r.e;
  const int g = lane / 4, q = lane % 4;
  const int row0 = blockIdx.y * 32;
  const int sl0 = g < M ? token_slot(r, g) : -1;
  const int sl1 = TWO && g + 8 < M ? token_slot(r, g + 8) : -1;
  uint4 av0[NC][4], av1[NC][4], wq[NC][NTL];
  uint32_t sc[NC][NTL];
  // ids were written before gate_up started, and the weights are constant:
  // load them before waiting for gate_up's act.
#pragma unroll
  for (int c = 0; c < NC; ++c) {
    const int kc = warp * NC + c;
#pragma unroll
    for (int t = 0; t < NTL; ++t) {
      const int row = row0 + t * 8 + g;
      wq[c][t] = __ldg(reinterpret_cast<const uint4*>(
          w + (static_cast<size_t>(e) * H + row) * (I / 2) + kc * 64 + q * 16));
      sc[c][t] = __ldg(reinterpret_cast<const uint16_t*>(
          sf + sf_off(e, row, kc * 8 + 2 * q, H, I)));
    }
  }
  wait_previous_kernel();
  launch_next_kernel();
#pragma unroll
  for (int c = 0; c < NC; ++c) {
    const int kc = warp * NC + c;
    load_a(av0[c],
           act + static_cast<size_t>(max(sl0, 0)) * I + kc * kChunk + q * 32,
           sl0 >= 0);
    load_a(av1[c],
           act + static_cast<size_t>(max(sl1, 0)) * I + kc * kChunk + q * 32,
           sl1 >= 0);
  }
  float acc[NTL][4] = {};
#pragma unroll
  for (int c = 0; c < NC; ++c)
    mma_chunk<NTL, TWO>(acc, av0[c], av1[c], wq[c], sc[c]);
  if (!reduce_warps<KS, NTL>(acc, red, warp, lane)) return;

  const float gs = __ldg(alpha + e);
#pragma unroll
  for (int half = 0; half < (TWO ? 2 : 1); ++half) {
    const int slot = half ? sl1 : sl0;
    if (slot < 0) continue;
#pragma unroll
    for (int t = 0; t < NTL; ++t) {
      __nv_bfloat162 o;
      o.x = __float2bfloat16_rn(acc[t][2 * half] * gs);
      o.y = __float2bfloat16_rn(acc[t][2 * half + 1] * gs);
      *reinterpret_cast<__nv_bfloat162*>(y + static_cast<size_t>(slot) * H +
                                         row0 + t * 8 + 2 * q) = o;
    }
  }
}

// out[t, :] = sum_j topk_weights[t, j] * y[t * 8 + j, :] over the slots that
// have an expert, two columns per thread.
__global__ void combine_kernel(const __nv_bfloat16* __restrict__ y,
                               const int* __restrict__ ids,
                               const float* __restrict__ tw,
                               __nv_bfloat16* __restrict__ out, int H) {
  wait_previous_kernel();  // y
  const int t = blockIdx.y;
  const int c = 2 * (blockIdx.x * blockDim.x + threadIdx.x);
  if (c >= H) return;
  float a0 = 0.f, a1 = 0.f;
#pragma unroll
  for (int j = 0; j < kTopK; ++j) {
    if (__ldg(ids + t * kTopK + j) < 0) continue;
    const float wt = __ldg(tw + t * kTopK + j);
    const __nv_bfloat162 v = *reinterpret_cast<const __nv_bfloat162*>(
        y + static_cast<size_t>(t * kTopK + j) * H + c);
    a0 = fmaf(wt, __bfloat162float(v.x), a0);
    a1 = fmaf(wt, __bfloat162float(v.y), a1);
  }
  *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(t) * H + c) =
      __floats2bfloat162_rn(a0, a1);
}

}  // namespace vllm::nvfp4_moe_w4a16
