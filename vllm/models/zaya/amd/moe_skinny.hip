// ZAYA1 top-1 MoE for a few rows on gfx950 as two GEMVs over the BF16 experts
// in AITER's (16, 16) preshuffled layout (`shuffle_weight`): stage 1
// h = silu(x W_gate^T) * (x W_up^T), stage 2 out = (h W_down^T) * route
// weight. One block of 512 threads per (row, 16 output columns), so a single
// row already spreads over H / 16 blocks; every thread reads whole 16-byte
// pieces of 1 KB preshuffled chunks (non-temporal) before its FMAs.
//
// Accumulation per (row, column): FP32 FMA chains over K, summed in a fixed
// order (in-thread, then a butterfly over the block), so a row's output does
// not depend on the other rows.
#include <hip/hip_runtime.h>

#include "router_tail.hip"

namespace zaya_skinny {

typedef unsigned int u4v __attribute__((ext_vector_type(4)));
typedef float f2 __attribute__((ext_vector_type(2)));
typedef unsigned short bf16_t;

constexpr int THREADS = 512;
constexpr float L2E = 0x1.715476p+0f;

// f32 -> bf16, round to nearest even (NaN stays NaN)
__device__ __forceinline__ bf16_t f2bf(float x) {
  unsigned b = __float_as_uint(x);
  if (((b & 0x7f800000u) == 0x7f800000u) && (b & 0x007fffffu)) return (bf16_t)0x7fffu;
  return (bf16_t)((b + 0x7fffu + ((b >> 16) & 1u)) >> 16);
}
// 1 / (1 + exp2(-g log2 e)), with the denormal range step
__device__ __forceinline__ float sigmoid(float g) {
  float ng = 0.0f - g;
  bool small = (-g * L2E) < -126.0f;
  float xs = __builtin_fmaf(ng, L2E, small ? 64.0f : 0.0f);
  float ex = __builtin_amdgcn_exp2f(xs);
  ex = __builtin_amdgcn_ldexpf(ex, small ? -64 : 0);
  return 1.0f / (ex + 1.0f);
}
__device__ __forceinline__ u4v ldnt(const bf16_t* p) { return __builtin_nontemporal_load((const u4v*)p); }
__device__ __forceinline__ u4v ld16(const bf16_t* p) { return *(const u4v*)p; }
// acc[k] (elements 2k, 2k + 1) += w * x, packed
__device__ __forceinline__ void fma8(f2* acc, u4v w, const f2* xf) {
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    f2 wf = {__uint_as_float(w[k] << 16), __uint_as_float(w[k] & 0xffff0000u)};
    acc[k] = __builtin_elementwise_fma(wf, xf[k], acc[k]);
  }
}
__device__ __forceinline__ void unpack8(u4v x, f2* xf) {
#pragma unroll
  for (int k = 0; k < 4; ++k) xf[k] = (f2){__uint_as_float(x[k] << 16), __uint_as_float(x[k] & 0xffff0000u)};
}
__device__ __forceinline__ float jsum(const f2* a) {
  float t = a[0].x + a[0].y;
  t = t + a[1].x; t = t + a[1].y; t = t + a[2].x; t = t + a[2].y; t = t + a[3].x; t = t + a[3].y;
  return t;
}
// Sum of T[r * 16 + n] over r = 0..31 for column n = lane & 15, in wave 0
__device__ __forceinline__ float rtree(const float* T, int l) {
  const int n = l & 15, q = l >> 4;
  float a0 = T[q * 16 + n] + T[(q + 16) * 16 + n];
  float a4 = T[(q + 4) * 16 + n] + T[(q + 20) * 16 + n];
  float a8 = T[(q + 8) * 16 + n] + T[(q + 24) * 16 + n];
  float a12 = T[(q + 12) * 16 + n] + T[(q + 28) * 16 + n];
  float c = (a0 + a8) + (a4 + a12);
  float d = c + __shfl_xor(c, 32);
  return d + __shfl_xor(d, 16);
}

// The router's split-path head (router_tail.hip `router_head_row`) for stage 1 to run instead of a launch of its
// own: the router's fc2 slices, fc2 bias, out_proj weight and balancing biases, and the routing columns it fills.
struct RouterHead {
  const float* partial; const unsigned short* b2; const unsigned short* wo; const float* bias; int C;
  float* weights; float* ids;   // routing columns [M] (ids as int32 bits)
};

// Block (row m, column tile tr of gate and of up); thread (i = t >> 6, kj4, n)
// accumulates K chunks 8 g + i. With HEAD every block computes its row's expert and route weight itself; the
// row's first block also stores them in the routing columns, which stage 2 reads.
template <int H, int I, bool HEAD = false>
__global__ void __launch_bounds__(THREADS)
    stage1(const bf16_t* __restrict__ x, const bf16_t* __restrict__ w1, bf16_t* __restrict__ h,
           const int* __restrict__ ids, long sxm, long swe, long shm, RouterHead rh = {}) {
  constexpr int KT = H / 32, G = KT / 8, T1 = I / 16;
  __shared__ float red[2 * THREADS];
  const int t = threadIdx.x;
  const int m = blockIdx.x / T1, tr = blockIdx.x % T1;
  const int nl = t & 15, kj4 = (t >> 4) & 3, ii = t >> 6;
  const bf16_t* xr = x + (long)m * sxm + ii * 32 + kj4 * 8;
  u4v xv[G];
#pragma unroll
  for (int g = 0; g < G; ++g) xv[g] = ld16(xr + g * 256);
  int expert;
  if constexpr (HEAD) {
    __shared__ float g2[zaya_router::R], logits[zaya_router::CMAX], s_weight;
    __shared__ int s_index;
    zaya_router::router_head_row(rh.partial, rh.b2, rh.wo, rh.bias, rh.C, m, g2, logits, &s_weight, &s_index);
    expert = s_index;
    if (tr == 0 && t == 0) {
      rh.weights[m] = s_weight;
      rh.ids[m] = __int_as_float(s_index);
    }
  } else {
    expert = ids[m];
  }
  const bf16_t* wg = w1 + (long)expert * swe + ((long)tr * KT + ii) * 512 + kj4 * 128 + nl * 8;
  const bf16_t* wu = wg + (long)T1 * KT * 512;
  u4v a[G], b[G];
#pragma unroll
  for (int g = 0; g < G; ++g) {
    a[g] = ldnt(wg + g * 4096);
    b[g] = ldnt(wu + g * 4096);
  }
  f2 ag[4], au[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    ag[k] = (f2){0.f, 0.f};
    au[k] = (f2){0.f, 0.f};
  }
#pragma unroll
  for (int g = 0; g < G; ++g) {
    f2 xf[4];
    unpack8(xv[g], xf);
    fma8(ag, a[g], xf);
    fma8(au, b[g], xf);
  }
  const int slot = (ii * 4 + kj4) * 16 + nl;
  red[slot] = jsum(ag);
  red[THREADS + slot] = jsum(au);
  __syncthreads();
  if (t < 64) {
    float gs = rtree(red, t);
    float us = rtree(red + THREADS, t);
    if (t < 16) h[(long)m * shm + tr * 16 + t] = f2bf(gs * sigmoid(gs) * us);
  }
}

// Block (row m, output column tile tr); out = sum * route weight
template <int H, int I>
__global__ void __launch_bounds__(THREADS)
    stage2(const bf16_t* __restrict__ h, const bf16_t* __restrict__ w2, const int* __restrict__ ids,
           const float* __restrict__ weights, bf16_t* __restrict__ out, long shm, long swe, long sout) {
  constexpr int KT = I / 32, G = KT / 8, T2 = H / 16;
  __shared__ float red[THREADS];
  const int t = threadIdx.x;
  const int m = blockIdx.x / T2, tr = blockIdx.x % T2;
  const int nl = t & 15, kj4 = (t >> 4) & 3, ii = t >> 6;
  const int expert = ids[m];
  const bf16_t* hr = h + (long)m * shm + ii * 32 + kj4 * 8;
  u4v hv[G];
#pragma unroll
  for (int g = 0; g < G; ++g) hv[g] = ld16(hr + g * 256);
  const bf16_t* wp = w2 + (long)expert * swe + ((long)tr * KT + ii) * 512 + kj4 * 128 + nl * 8;
  u4v a[G];
#pragma unroll
  for (int g = 0; g < G; ++g) a[g] = ldnt(wp + g * 4096);
  f2 ac[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) ac[k] = (f2){0.f, 0.f};
#pragma unroll
  for (int g = 0; g < G; ++g) {
    f2 hf[4];
    unpack8(hv[g], hf);
    fma8(ac, a[g], hf);
  }
  red[(ii * 4 + kj4) * 16 + nl] = jsum(ac);
  __syncthreads();
  if (t < 64) {
    float s = rtree(red, t);
    if (t < 16) out[(long)m * sout + tr * 16 + t] = f2bf(s * weights[m]);
  }
}

}  // namespace zaya_skinny
