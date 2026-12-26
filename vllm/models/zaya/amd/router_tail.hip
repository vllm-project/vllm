// ZAYA1 top-1 router tail on gfx950: EDA mix, RMSNorm, fc1 + GELU, fc2 + GELU,
// out_proj, softmax and the biased top-1 pick in one launch, with the numerics
// of nvidia/router.py's `_router_tail_kernel` (FP32 between layers, BF16 matmul
// inputs).
//
// A workgroup runs one 16-row MFMA tile (16x16x32 BF16) of which ROWS rows are
// live; fewer live rows spread small batches over more CUs. The tile lives in
// LDS and is rewritten in place after each Linear. Each of the 8 waves owns two
// 16-column output tiles of fc1 and fc2 and holds all of their weight fragments
// in registers (W1 issued before the prologue, W2 under fc1), so no weight load
// sits on the dependency chain; waves 0 and 1 run the out_proj columns.
// Weights are pre-packed fragment-major (router_tail.py) for coalesced loads.
#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace zaya_router {

typedef __bf16 bf16;
typedef bf16 v8bf __attribute__((ext_vector_type(8)));
typedef float v4f __attribute__((ext_vector_type(4)));

constexpr int R = 256;         // router hidden size
constexpr int TILE = 16;       // MFMA rows
constexpr int WAVES = 8;
constexpr int THREADS = 64 * WAVES;
constexpr int APAD = R + 8;    // LDS row: 16 B aligned, bank-staggered
constexpr int KSTEP = 32;
constexpr int NK = R / KSTEP;
constexpr int NT = 16 / WAVES; // column tiles per wave
constexpr int CMAX = 32;       // out_proj columns: two MFMA tiles

struct Args {
  const uint16_t* hidden;   // [M, R] bf16 (down_proj output)
  const uint16_t* states;   // [M, R] bf16 or null
  const uint16_t* scale;    // [R] bf16 (with states)
  const uint16_t* norm;     // [R] bf16
  const uint16_t* w1; const uint16_t* b1;   // packed [R, R] bf16, [R] bf16
  const uint16_t* w2; const uint16_t* b2;
  const uint16_t* wo;       // [C, R] bf16
  const float* bias;        // [C] balancing biases
  float* routing;           // [2, M]: weights, then expert ids as int32 bits
  uint16_t* router_hidden;  // [M, R] bf16
  float eps;
  int M, C;
};

__device__ __forceinline__ float bf2f(uint16_t b) { return __uint_as_float((unsigned)b << 16); }
__device__ __forceinline__ uint16_t f2bf(float f) {  // round to nearest even
  unsigned u = __float_as_uint(f);
  if ((u & 0x7f800000u) == 0x7f800000u) return (uint16_t)((u >> 16) | ((u & 0xffffu) ? 0x40u : 0u));
  u += 0x7fffu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}
// Abramowitz-Stegun 7.1.26 (|error| < 1.5e-7, below the BF16 rounding of the
// GELU output that follows)
__device__ __forceinline__ float erf_fast(float x) {
  const float ax = fabsf(x), t = 1.0f / fmaf(0.3275911f, ax, 1.0f);
  const float poly = t * fmaf(t, fmaf(t, fmaf(t, fmaf(t, 1.061405429f, -1.453152027f), 1.421413741f), -0.284496736f), 0.254829592f);
  return copysignf(1.0f - poly * __expf(-ax * ax), x);
}
__device__ __forceinline__ float gelu(float x) { return 0.5f * x * (1.0f + erf_fast(x * 0.70710678118654752f)); }

// A: lane -> row lane % 16, k 8 * (lane / 16) .. +8; B: lane -> column lane % 16,
// same k; C: register i -> row 4 * (lane / 16) + i, column lane % 16
__device__ __forceinline__ v4f mfma16(uint4 a, uint4 b, v4f acc) {
  return __builtin_amdgcn_mfma_f32_16x16x32_bf16(*(const v8bf*)&a, *(const v8bf*)&b, acc, 0, 0, 0);
}

// Slot (t, ks) of a wave holds column tile 16 * NT * wave + 16 * ((t + rt) % NT)
// at k step (ks + rk) % NK. Rotating both per workgroup spreads same-address
// weight reads over the L2 channels while register indices stay static.
__device__ __forceinline__ int tile_col(int wave, int t, int rt) { return 16 * NT * wave + 16 * ((t + rt) & (NT - 1)); }
__device__ __forceinline__ int k_of(int ks, int rk) { return ((ks + rk) & (NK - 1)) * KSTEP; }

__device__ __forceinline__ void load_fragments(uint4 (&fb)[NT][NK], const uint16_t* __restrict__ w, int wave, int lane, int rt, int rk) {
#pragma unroll
  for (int t = 0; t < NT; ++t)
#pragma unroll
    for (int ks = 0; ks < NK; ++ks) {
      const int tile = tile_col(wave, t, rt) / 16, kstep = k_of(ks, rk) / KSTEP;
      fb[t][ks] = *(const uint4*)(w + ((tile * NK + kstep) * 64 + lane) * 8);
    }
}

__device__ __forceinline__ void linear(v4f (&acc)[NT], uint16_t (*tile)[APAD], const uint4 (&fb)[NT][NK], int lane, int rk) {
  const int q = lane >> 4, l16 = lane & 15;
#pragma unroll
  for (int t = 0; t < NT; ++t) acc[t] = (v4f){};
#pragma unroll
  for (int ks = 0; ks < NK; ++ks) {
    const uint4 fa = *(const uint4*)&tile[l16][k_of(ks, rk) + q * 8];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = mfma16(fa, fb[t][ks], acc[t]);
  }
}

// GELU(acc + bias) rounded to BF16, written back over the tile once every wave
// has read it
__device__ __forceinline__ void gelu_store(uint16_t (*tile)[APAD], const v4f (&acc)[NT], const float (&bias)[NT], int wave, int lane, int rt) {
  const int q = lane >> 4, l16 = lane & 15;
  __syncthreads();
  float g[NT][4];
#pragma unroll
  for (int t = 0; t < NT; ++t)
#pragma unroll
    for (int i = 0; i < 4; ++i) g[t][i] = gelu(acc[t][i] + bias[t]);
#pragma unroll
  for (int t = 0; t < NT; ++t)
#pragma unroll
    for (int i = 0; i < 4; ++i) tile[4 * q + i][tile_col(wave, t, rt) + l16] = f2bf(g[t][i]);
  __syncthreads();
}

template <int ROWS>
__global__ void __launch_bounds__(THREADS) router_tail_kernel(Args a) {
  static_assert(ROWS == 4 || ROWS == 16);
  __shared__ __align__(16) uint16_t tile[TILE][APAD];
  __shared__ float logits[TILE][CMAX + 1];
  const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
  const int row0 = blockIdx.x * ROWS, rows_end = min(a.M, row0 + ROWS);

  // Activations first (they gate the prologue), then the W1 and out_proj
  // fragments, which land under the prologue
  const int row = tid >> 4, c0 = (tid & 15) * 16, gr = row0 + row;
  const bool live = row < TILE && gr < rows_end;
  uint4 hv[2], sv[2], scv[2], nv[2];
  if (live) {
    const uint16_t* h = a.hidden + (long)gr * R + c0;
    hv[0] = *(const uint4*)h; hv[1] = *(const uint4*)(h + 8);
    nv[0] = *(const uint4*)(a.norm + c0); nv[1] = *(const uint4*)(a.norm + c0 + 8);
    if (a.states) {
      const uint16_t* s = a.states + (long)gr * R + c0;
      sv[0] = *(const uint4*)s; sv[1] = *(const uint4*)(s + 8);
      scv[0] = *(const uint4*)(a.scale + c0); scv[1] = *(const uint4*)(a.scale + c0 + 8);
    }
  }
  asm volatile("" ::: "memory");  // keep them ahead of the fragment loads (in-order retirement)
  const int l16 = lane & 15, q = lane >> 4;
  const int group = row0 / TILE, rt = group & (NT - 1), rk = (group >> 2) & (NK - 1);
  float bias1[NT], bias2[NT];
#pragma unroll
  for (int t = 0; t < NT; ++t) {
    bias1[t] = bf2f(a.b1[tile_col(wave, t, rt) + l16]);
    bias2[t] = bf2f(a.b2[tile_col(wave, t, rt) + l16]);
  }
  const float class_bias = (lane & 31) < a.C ? a.bias[lane & 31] : 0.f;
  uint4 fb1[NT][NK], fb2[NT][NK], fbo[NK];
  load_fragments(fb1, a.w1, wave, lane, rt, rk);
  {
    const int col = 16 * (wave & 1) + l16;
    const bool ok = wave < 2 && col < a.C;
    const uint16_t* w = a.wo + (long)(ok ? col : 0) * R + q * 8;
#pragma unroll
    for (int ks = 0; ks < NK; ++ks) fbo[ks] = ok ? *(const uint4*)(w + k_of(ks, rk)) : make_uint4(0u, 0u, 0u, 0u);
  }

  // EDA mix, router_hidden, RMSNorm into the tile (16 threads per row)
  if (row < TILE) {
    float x[16];
    float ss = 0.f;
    if (live) {
      uint4 out[2];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const uint16_t *hp = (const uint16_t*)&hv[j], *sp = (const uint16_t*)&sv[j], *cp = (const uint16_t*)&scv[j];
        uint16_t* op = (uint16_t*)&out[j];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          float v = bf2f(hp[e]);
          if (a.states) v = fmaf(bf2f(sp[e]), bf2f(cp[e]), v);
          op[e] = f2bf(v);
          x[8 * j + e] = v;
          ss += v * v;
        }
      }
      uint16_t* dst = a.router_hidden + (long)gr * R + c0;
      *(uint4*)dst = out[0]; *(uint4*)(dst + 8) = out[1];
    }
    ss += __shfl_xor(ss, 1); ss += __shfl_xor(ss, 2); ss += __shfl_xor(ss, 4); ss += __shfl_xor(ss, 8);
    if (live) {
      const float inv = rsqrtf(ss / (float)R + a.eps);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const uint16_t* np = (const uint16_t*)&nv[j];
        uint4 v; uint16_t* vp = (uint16_t*)&v;
#pragma unroll
        for (int e = 0; e < 8; ++e) vp[e] = f2bf(x[8 * j + e] * inv * bf2f(np[e]));
        *(uint4*)&tile[row][c0 + 8 * j] = v;
      }
    } else {
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
      *(uint4*)&tile[row][c0] = z; *(uint4*)&tile[row][c0 + 8] = z;
    }
  }
  __syncthreads();

  v4f acc[NT];
  linear(acc, tile, fb1, lane, rk);
  load_fragments(fb2, a.w2, wave, lane, rt, rk);
  gelu_store(tile, acc, bias1, wave, lane, rt);
  linear(acc, tile, fb2, lane, rk);
  gelu_store(tile, acc, bias2, wave, lane, rt);

  if (wave < 2) {
    const int col = 16 * wave + l16;
    v4f out = {};
#pragma unroll
    for (int ks = 0; ks < NK; ++ks) out = mfma16(*(const uint4*)&tile[l16][k_of(ks, rk) + q * 8], fbo[ks], out);
#pragma unroll
    for (int i = 0; i < 4; ++i) logits[4 * q + i][col] = out[i];
  }
  __syncthreads();

  // Softmax and the biased pick: lanes are classes, one row per half-wave
  if (wave < 4) {
    const int half = lane >> 5, cls = lane & 31;
    const bool valid = cls < a.C;
#pragma unroll
    for (int it = 0; it < TILE / 8; ++it) {
      const int r = 4 * wave + 2 * it + half, m = row0 + r;
      if (r >= ROWS) continue;  // uniform per half-wave
      const float v = valid ? logits[r][cls] : -INFINITY;
      float mx = v;
#pragma unroll
      for (int s = 16; s; s >>= 1) mx = fmaxf(mx, __shfl_xor(mx, s));
      const float e = valid ? __expf(v - mx) : 0.f;
      float sum = e;
#pragma unroll
      for (int s = 16; s; s >>= 1) sum += __shfl_xor(sum, s);
      const float prob = e / sum;
      const float biased = valid ? prob + class_bias : -INFINITY;
      float top = biased;
#pragma unroll
      for (int s = 16; s; s >>= 1) top = fmaxf(top, __shfl_xor(top, s));
      int index = (valid && biased == top) ? cls : CMAX;
#pragma unroll
      for (int s = 16; s; s >>= 1) index = min(index, __shfl_xor(index, s));
      index = min(index, a.C - 1);
      const float weight = __shfl(prob, index + 32 * half);
      if (cls == 0 && m < rows_end) {
        const bool skip = index == a.C - 1;
        a.routing[m] = skip ? 0.f : weight;
        a.routing[a.M + m] = __int_as_float(skip ? 0 : index);
      }
    }
  }
}

// Small batches (at most SPLIT_MAX_ROWS rows): the single-workgroup kernel above walks fc1, fc2 and out_proj
// one after another on one CU. Here SPLITS workgroups each take 32 of fc1's columns for every row (EDA mix and
// RMSNorm recomputed per workgroup), apply bias + GELU, and write that slice's FP32 contribution to fc2; a second
// launch (router_tail_head_kernel) sums the slices in a fixed order and runs fc2 bias + GELU, out_proj, softmax
// and the biased top-1 pick. The BF16 rounding points are the kernel above's; only FP32 accumulation order differs.
constexpr int SPLITS = 8, SLICE = R / SPLITS, SPLIT_MAX_ROWS = 4, SPLIT_THREADS = 256;

struct SplitArgs {
  Args a;
  const uint16_t* w1;  // [R, R] bf16 row-major (out, in)
  const uint16_t* w2;  // [R, R] bf16 row-major (out, in)
  float* partial;      // [SPLITS, SPLIT_MAX_ROWS, R] fp32
};

__global__ void __launch_bounds__(SPLIT_THREADS) router_tail_split_kernel(SplitArgs sa) {
  const Args& a = sa.a;
  const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6, s = blockIdx.x, M = a.M;
  __shared__ float xn_f[SPLIT_MAX_ROWS][R];   // RMSNorm output (BF16 values) per row
  __shared__ float g1[SPLIT_MAX_ROWS][SLICE]; // GELU(fc1) slice, BF16 values
  __shared__ float red[SPLIT_MAX_ROWS][SPLIT_THREADS / 64];
  // EDA mix and RMSNorm: thread tid owns column tid of every row
  const int k = tid;
  float v[SPLIT_MAX_ROWS];
  for (int m = 0; m < M; ++m) {
    float x = bf2f(a.hidden[(long)m * R + k]);
    if (a.states) x = fmaf(bf2f(a.states[(long)m * R + k]), bf2f(a.scale[k]), x);
    v[m] = x;
    if (s == 0) a.router_hidden[(long)m * R + k] = f2bf(x);
    float ss = x * x;
#pragma unroll
    for (int o = 32; o; o >>= 1) ss += __shfl_xor(ss, o);
    if (lane == 0) red[m][wave] = ss;
  }
  __syncthreads();
  const float nw = bf2f(a.norm[k]);
  for (int m = 0; m < M; ++m) {
    const float ss = (red[m][0] + red[m][1]) + (red[m][2] + red[m][3]);
    xn_f[m][k] = bf2f(f2bf(v[m] * rsqrtf(ss / (float)R + a.eps) * nw));
  }
  __syncthreads();
  // fc1 slice, all columns at once: thread t takes column t / 8 of the slice and k = 32 (t % 8) .. + 31, then
  // a 3-step butterfly over its 8 threads (weights issued before the norm's LDS reads)
  {
    const int jl = tid >> 3, part = tid & 7, j = s * SLICE + jl;
    const uint4* wp = (const uint4*)(sa.w1 + (long)j * R + 32 * part);
    uint4 wq[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) wq[q] = wp[q];
    const float b = bf2f(a.b1[j]);
    for (int m = 0; m < M; ++m) {
      float acc = 0.f;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const unsigned uu[4] = {wq[q].x, wq[q].y, wq[q].z, wq[q].w};
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int k = 32 * part + 8 * q + 2 * e;
          acc = fmaf(__uint_as_float(uu[e] << 16), xn_f[m][k], acc);
          acc = fmaf(__uint_as_float(uu[e] & 0xffff0000u), xn_f[m][k + 1], acc);
        }
      }
      acc += __shfl_xor(acc, 1); acc += __shfl_xor(acc, 2); acc += __shfl_xor(acc, 4);
      if (part == 0) g1[m][jl] = bf2f(f2bf(gelu(acc + b)));
    }
  }
  __syncthreads();
  // This slice's contribution to fc2 output i = tid: sum over its 32 fc1 columns
  {
    const int i = tid;
    float wr[SLICE];
    const uint4* wp = (const uint4*)(sa.w2 + (long)i * R + s * SLICE);
#pragma unroll
    for (int q4 = 0; q4 < SLICE / 8; ++q4) {
      const uint4 u = wp[q4];
      const unsigned uu[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        wr[8 * q4 + 2 * e] = __uint_as_float(uu[e] << 16);
        wr[8 * q4 + 2 * e + 1] = __uint_as_float(uu[e] & 0xffff0000u);
      }
    }
    for (int m = 0; m < M; ++m) {
      float acc = 0.f;
#pragma unroll
      for (int j = 0; j < SLICE; ++j) acc = fmaf(wr[j], g1[m][j], acc);
      sa.partial[((long)s * SPLIT_MAX_ROWS + m) * R + i] = acc;
    }
  }
}

// The split path's head for row m (all threads of the workgroup call it; the first SPLIT_THREADS work): the
// slices summed in a fixed order, fc2 bias + GELU, out_proj (16 threads per class), softmax and the biased
// top-1 pick into *weight / *index (0 / 0 for the skip class). g2 [R] and logits [CMAX] are LDS scratch.
// Shared by router_tail_head_kernel and moe_skinny's stage 1, which runs it instead of a launch of its own.
__device__ __forceinline__ void router_head_row(const float* __restrict__ partial, const uint16_t* __restrict__ b2,
                                                const uint16_t* __restrict__ wo, const float* __restrict__ bias,
                                                int C, int m, float* g2, float* logits, float* weight, int* index) {
  const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
  if (tid < R) {
    float z = 0.f;
#pragma unroll
    for (int s = 0; s < SPLITS; ++s) z += partial[((long)s * SPLIT_MAX_ROWS + m) * R + tid];
    g2[tid] = bf2f(f2bf(gelu(z + bf2f(b2[tid]))));
  }
  __syncthreads();
  if (tid < SPLIT_THREADS) {
    for (int c0 = 0; c0 < C; c0 += SPLIT_THREADS / 16) {
      const int c = c0 + (tid >> 4), part = tid & 15;
      const bool ok = c < C;
      const uint4* wp = (const uint4*)(wo + (long)(ok ? c : 0) * R + 16 * part);
      const uint4 wq[2] = {wp[0], wp[1]};
      float acc = 0.f;
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const unsigned uu[4] = {wq[q].x, wq[q].y, wq[q].z, wq[q].w};
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int k = 16 * part + 8 * q + 2 * e;
          acc = fmaf(__uint_as_float(uu[e] << 16), g2[k], acc);
          acc = fmaf(__uint_as_float(uu[e] & 0xffff0000u), g2[k + 1], acc);
        }
      }
      acc += __shfl_xor(acc, 1); acc += __shfl_xor(acc, 2); acc += __shfl_xor(acc, 4); acc += __shfl_xor(acc, 8);
      if (part == 0 && ok) logits[c] = acc;
    }
  }
  __syncthreads();
  // Softmax and the biased pick as router_tail_kernel: lanes 0-31 of wave 0 are the classes
  if (wave == 0) {
    const int cls = lane & 31;
    const bool valid = cls < C;
    const float class_bias = valid ? bias[cls] : 0.f;
    const float val = valid ? logits[cls] : -INFINITY;
    float mx = val;
#pragma unroll
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o));
    const float e = valid ? __expf(val - mx) : 0.f;
    float sum = e;
#pragma unroll
    for (int o = 16; o; o >>= 1) sum += __shfl_xor(sum, o);
    const float prob = e / sum;
    const float biased = valid ? prob + class_bias : -INFINITY;
    float top = biased;
#pragma unroll
    for (int o = 16; o; o >>= 1) top = fmaxf(top, __shfl_xor(top, o));
    int idx = (valid && biased == top) ? cls : CMAX;
#pragma unroll
    for (int o = 16; o; o >>= 1) idx = min(idx, __shfl_xor(idx, o));
    idx = min(idx, C - 1);
    const float w = __shfl(prob, idx);
    if (lane == 0) {
      const bool skip = idx == C - 1;
      *weight = skip ? 0.f : w;
      *index = skip ? 0 : idx;
    }
  }
  __syncthreads();
}

// Second launch of the split path: one workgroup runs the head for each row (the launch boundary orders it
// after the slices)
__global__ void __launch_bounds__(SPLIT_THREADS) router_tail_head_kernel(SplitArgs sa) {
  const Args& a = sa.a;
  __shared__ float g2[R];
  __shared__ float logits[CMAX];
  __shared__ float weight;
  __shared__ int index;
  for (int m = 0; m < a.M; ++m) {
    router_head_row(sa.partial, a.b2, a.wo, a.bias, a.C, m, g2, logits, &weight, &index);
    if (threadIdx.x == 0) {
      a.routing[m] = weight;
      a.routing[a.M + m] = __int_as_float(index);
    }
  }
}

}  // namespace zaya_router
