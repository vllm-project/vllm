// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// W4A4 MXFP4 MoE for a few tokens (decode, speculative verify) on RDNA4
// (gfx1200, gfx1201). It computes what the OCP MX emulation experts compute
// (ocp_mx_emulation_moe.py): the gate_up input and the SiLU-and-mul output go
// through Quark's MXFP4 quantize-dequantize, the GEMM outputs, SiLU and its
// product with up are rounded to bf16, and each top-k slot's down output is
// weighted and rounded to bf16 before the slots are summed in order, as the
// Triton down GEMM and moe_sum do.
//
// Two launches, no sort, no padding, no atomics on the output:
//   1. gate_up: one block per (routed expert, group of 32 intermediate
//               columns). The block finds its expert and that expert's tokens
//               from topk_ids; for each one or two of them it quantize-
//               dequantizes their x into LDS, reads the expert's gate and up
//               rows and writes the quantize-dequantized h = silu(gate) * up in
//               fp32.
//   2. down:    one block per (token, tile of output columns). Lanes cover the
//               token's top_k * I values of h; every output element is
//               written once.
//
// Weights are converted to fp16 in registers and reduced with v_dot2_f32_f16:
// an E2M1 code placed in the fp16 exponent/mantissa bits is exactly its value
// times 2^-14 (code 1 becomes an fp16 subnormal). Each lane holds 64
// consecutive activations, two MXFP4 groups, each scaled by a power of two
// that makes its values exact fp16 values. A group's dot product is then
// exact, and ldexp scales it by the sum of the exponents: the weight's E8M0
// exponent, the 2^14 and the activation group's power of two.
//
// Layouts (the checkpoint layouts, no repack):
//   x           [M, H]          bf16
//   topk_ids    [M, top_k]      int32 / int64 global expert ids
//   topk_w      [M, top_k]      fp32
//   expert_map  [global E]      int32, optional (-1: expert on another rank)
//   w13 [E, 2I, H/2] uint8 (low nibble = even k), w13_scale [E, 2I, H/32]
//   uint8 E8M0; w2 [E, H, I/2], w2_scale [E, H, I/32].
//   Rows [0, I) of w13 are the gate projection, rows [I, 2I) the up one.
//   workspace: at least M * top_k * I * 4 bytes (h in fp32).

#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <hip/hip_runtime.h>

#include <cstring>
#include <optional>

#if defined(__gfx1200__) || defined(__gfx1201__)
  #define __HIP__MOE_MXFP4_RDNA4__
#endif

namespace rdna4_mxfp4_moe {

using bf16 = c10::BFloat16;

constexpr int kWave = 32;
constexpr int kWaves = 4;
constexpr int kThreads = kWave * kWaves;
constexpr int kSlice = 64;                 // values of K per lane
constexpr int kMaxK = 2 * kWave * kSlice;  // largest H and top_k * I
constexpr int kMaxLocalExperts = 1024;
constexpr int kMaxSlots = 8192;  // M * top_k: the LDS slot list, 32 KB
constexpr int kGroup = 32;       // MXFP4 block; h columns per gate_up block
constexpr int kJW = kGroup / kWaves;  // h columns per gate_up wave
constexpr int kJP = 2;                // h columns per gate_up iteration
constexpr int kR = 4;                 // output columns per down iteration

#if defined(__HIP__MOE_MXFP4_RDNA4__) || !defined(__HIP_DEVICE_COMPILE__)

typedef _Float16 f16x2_t __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float dot2(uint32_t w, uint32_t a, float c) {
  return __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2_t, w),
                                __builtin_bit_cast(f16x2_t, a), c, false);
}

__device__ __forceinline__ uint32_t pack_f16x2(float lo, float hi) {
  f16x2_t v;
  v.x = static_cast<_Float16>(lo);
  v.y = static_cast<_Float16>(hi);
  return __builtin_bit_cast(uint32_t, v);
}

// Two E2M1 codes, at bits [12, 16) and [28, 32), to fp16 times 2^-14.
__device__ __forceinline__ uint32_t fp4_pair(uint32_t q) {
  return (q & 0x80008000u) | ((q >> 3) & 0x0E000E00u);
}

__device__ __forceinline__ float wave_sum(float v) {
  #pragma unroll
  for (int o = kWave / 2; o > 0; o >>= 1) v += __shfl_xor(v, o, kWave);
  return v;
}

__device__ __forceinline__ float to_f32(bf16 v) {
  return __uint_as_float(static_cast<uint32_t>(v.x) << 16);
}
__device__ __forceinline__ float to_f32(float v) { return v; }

// Rounds to the nearest bf16, ties to even.
__device__ __forceinline__ float round_bf16(float v) {
  uint32_t b = __float_as_uint(v);
  b += 0x7FFFu + ((b >> 16) & 1u);
  return __uint_as_float(b & 0xFFFF0000u);
}

// MXFP4 quantize-dequantize, bit for bit as Quark's qdq_mxfp4 (scale
// calculation mode "even"): the bf16 group maximum is rounded to a power of
// two (up when its mantissa is at least 0.75), the scale is that power over 4
// (an E8M0 exponent in [-127, 127]), and each value divided by the scale is
// rounded to E2M1, half to even and saturating at 6, then multiplied back.

// Scale exponent of a group of bf16 values whose largest magnitude is `amax`.
__device__ __forceinline__ int mxfp4_scale_exp(float amax) {
  const uint32_t e = (((__float_as_uint(amax) >> 16) + 0x20u) & 0x7F80u) >> 7;
  // A maximum that rounds to zero (zeros, bf16 subnormals) gets 2^-127.
  return e == 0xFFu ? 127 : max(-127, static_cast<int>(e) - 129);
}

// `v` quantized to E2M1 times 2^s and dequantized. |v| / 2^s is rounded to a
// multiple of its E2M1 step (0.5 below 2, then 1, then 2) by adding and
// subtracting 1.5 * 2^23 * step: fp32 addition rounds half to even.
__device__ __forceinline__ float qdq_mxfp4_value(float v, int s) {
  const float a = ldexpf(fabsf(v), -s);
  const uint32_t ea = min(max(__float_as_uint(a) >> 23, 127u), 129u);
  const float c = __uint_as_float((ea << 23) + ((22u << 23) | 0x400000u));
  const float r = fminf((a + c) - c, 6.f);
  return copysignf(ldexpf(r, s), v);
}

// Loads 64 consecutive MXFP4 activations, two groups of 32, and packs them as
// fp16 pairs in the order the weight decoder produces: dword d of 8 values ->
// pairs (0,4), (1,5), (2,6), (3,7). Each group is multiplied by 2^-s[g], which
// puts its maximum in [2^14, 2^15), or, below 2^-113, scales by 2^127: either
// way its values (at most two significant bits, at least 2^-128) become exact
// fp16 values.
template <typename In>
__device__ __forceinline__ void load_act(const In* __restrict__ p,
                                         uint32_t (&a)[32], int (&s)[2]) {
  constexpr int kPerVec = 16 / sizeof(In);
  constexpr int kVecs = kSlice / kPerVec;
  // Keep the raw loads and convert twice: once for the maxima, once for the
  // packed fp16 pairs.
  uint4 u[kVecs];
  #pragma unroll
  for (int v = 0; v < kVecs; ++v) u[v] = reinterpret_cast<const uint4*>(p)[v];
  auto at = [&](int k) -> float {
    return to_f32(reinterpret_cast<const In*>(&u[k / kPerVec])[k % kPerVec]);
  };
  #pragma unroll
  for (int g = 0; g < 2; ++g) {
    float amax = 0.f;
  #pragma unroll
    for (int k = kGroup * g; k < kGroup * (g + 1); ++k)
      amax = fmaxf(amax, fabsf(at(k)));
    s[g] = min(static_cast<int>(__float_as_uint(amax) >> 23) - 127 - 14, 126);
    s[g] = max(s[g], -127);
    const float inv = __uint_as_float(static_cast<uint32_t>(127 - s[g]) << 23);
  #pragma unroll
    for (int d = 4 * g; d < 4 * g + 4; ++d) {
  #pragma unroll
      for (int q = 0; q < 4; ++q)
        a[4 * d + q] = pack_f16x2(at(8 * d + q) * inv, at(8 * d + q + 4) * inv);
    }
  }
}

// The weights of one row that one lane needs: a 64-value slice of K.
struct RowSlice {
  uint4 w[2];
  uint32_t s;  // two E8M0 bytes
};

// `wrow` is the row's first byte, `srow` its first scale, `sl` the slice.
__device__ __forceinline__ void load_row(RowSlice& r,
                                         const uint8_t* __restrict__ wrow,
                                         const uint8_t* __restrict__ srow,
                                         int sl, bool valid) {
  if (!valid) {
    r.w[0] = r.w[1] = make_uint4(0, 0, 0, 0);
    r.s = 0;
    return;
  }
  const uint4* wp = reinterpret_cast<const uint4*>(wrow + sl * (kSlice / 2));
  r.w[0] = wp[0];
  r.w[1] = wp[1];
  r.s = *reinterpret_cast<const uint16_t*>(srow + sl * 2);
}

// acc[c] += dot(row slice, activations of token c), whose groups load_act
// scaled by 2^-a_exp[c][g]
template <int CT>
__device__ __forceinline__ void dot_row(const RowSlice& r,
                                        const uint32_t (&a)[CT][32],
                                        const int (&a_exp)[CT][2],
                                        float (&acc)[CT]) {
  #pragma unroll
  for (int g = 0; g < 2; ++g) {
    float gs[CT];
  #pragma unroll
    for (int c = 0; c < CT; ++c) gs[c] = 0.f;
    const uint32_t q4[4] = {r.w[g].x, r.w[g].y, r.w[g].z, r.w[g].w};
  #pragma unroll
    for (int d = 0; d < 4; ++d) {
      const uint32_t q = q4[d];
      const uint32_t p0 = fp4_pair(q << 12);
      const uint32_t p1 = fp4_pair(q << 8);
      const uint32_t p2 = fp4_pair(q << 4);
      const uint32_t p3 = fp4_pair(q);
      const int ai = 16 * g + 4 * d;
  #pragma unroll
      for (int c = 0; c < CT; ++c) {
        gs[c] = dot2(p0, a[c][ai + 0], gs[c]);
        gs[c] = dot2(p1, a[c][ai + 1], gs[c]);
        gs[c] = dot2(p2, a[c][ai + 2], gs[c]);
        gs[c] = dot2(p3, a[c][ai + 3], gs[c]);
      }
    }
    // The E8M0 exponent, and the 2^14 that undoes fp4_pair's offset.
    const int we = static_cast<int>((r.s >> (8 * g)) & 0xFFu) - 127 + 14;
  #pragma unroll
    for (int c = 0; c < CT; ++c) acc[c] += ldexpf(gs[c], we + a_exp[c][g]);
  }
}

#endif  // __HIP__MOE_MXFP4_RDNA4__ || !__HIP_DEVICE_COMPILE__

// The router outputs, read in the dtypes the router produced.
struct Routing {
  const void* ids;        // [M * top_k] int32 or int64 global expert ids
  const int* expert_map;  // [num_global] int32, or nullptr
  int num_global;         // valid global ids are [0, num_global)
  int num_local;          // experts in w13 / w2
  int MS;                 // M * top_k
  bool ids_int64;

  // Local expert of slot `ms`, or -1 if the slot is skipped.
  __device__ __forceinline__ int expert(int ms) const {
    const int64_t g = ids_int64 ? static_cast<const int64_t*>(ids)[ms]
                                : static_cast<const int*>(ids)[ms];
    if (g < 0 || g >= num_global) return -1;
    const int e = expert_map != nullptr ? expert_map[g] : static_cast<int>(g);
    return e < num_local ? e : -1;
  }
};

struct Args {
  const bf16* x;  // [M, H]
  Routing rt;
  const uint8_t* w13;
  const uint8_t* w13_s;
  const uint8_t* w2;
  const uint8_t* w2_s;
  const float* topk_w;
  float* h;   // [M * top_k, I]
  bf16* out;  // [M, H]
  int H, I, top_k;
  int RW;  // output columns per down wave
};

#if defined(__HIP__MOE_MXFP4_RDNA4__) || !defined(__HIP_DEVICE_COMPILE__)

// One gate_up block: finds the u-th routed expert (ascending) and its tokens
// from topk_ids. The block's threads quantize-dequantize CT tokens' x into
// LDS, one group of 32 each; then each wave computes h for kJW intermediate
// columns j (gate row j and up row I + j), kJP at a time, with lanes covering
// K = H in 64-value slices, NS slices per lane. The block's 32 columns of h
// are one MXFP4 group per token, quantize-dequantized before they are
// written, so down reads h as is.
template <int CT, int NS>
__device__ __forceinline__ void gate_up_block(const Args& a, int bx, int u) {
  extern __shared__ int s_toks[];
  __shared__ uint32_t s_present[kMaxLocalExperts / 32];
  __shared__ int s_e;
  __shared__ int s_cnt;
  __shared__ uint4 s_xq[CT * kMaxK / 8];  // the tokens' qdq x, bf16 bits
  __shared__ float s_hq[CT * kGroup];
  const Routing& rt = a.rt;
  const int H = a.H, I = a.I;
  const int tid = threadIdx.x;
  const int lane = tid % kWave;
  const int wave = tid / kWave;

  for (int w = tid; w < kMaxLocalExperts / 32; w += kThreads) s_present[w] = 0;
  if (tid == 0) s_cnt = 0;
  __syncthreads();
  for (int ms = tid; ms < rt.MS; ms += kThreads) {
    const int e = rt.expert(ms);
    if (e >= 0) atomicOr(&s_present[e >> 5], 1u << (e & 31));
  }
  __syncthreads();
  if (wave == 0) {
    const uint32_t word = s_present[lane];
    const int c = __popc(word);
    int incl = c;
  #pragma unroll
    for (int o = 1; o < kWave; o <<= 1) {
      const int t = __shfl_up(incl, o, kWave);
      if (lane >= o) incl += t;
    }
    const int excl = incl - c;
    if (lane == kWave - 1 && u >= incl) s_e = -1;
    if (u >= excl && u < incl) {
      int k = u - excl;
      for (int b = 0; b < 32; ++b) {
        if ((word >> b) & 1u) {
          if (k == 0) {
            s_e = lane * 32 + b;
            break;
          }
          --k;
        }
      }
    }
  }
  __syncthreads();
  const int e = s_e;
  if (e < 0) return;

  const int n_slices = H / kSlice;
  const int64_t row_bytes = H / 2;
  const int64_t rows2 = 2 * static_cast<int64_t>(I);
  const uint8_t* w_e = a.w13 + e * rows2 * row_bytes;
  const uint8_t* s_e_rows = a.w13_s + e * rows2 * (H / kGroup);
  const int jblk = bx * kGroup;  // the block's first column
  const int j0 = jblk + wave * kJW;

  int sl[NS];
  bool valid[NS];
  #pragma unroll
  for (int i = 0; i < NS; ++i) {
    sl[i] = lane + kWave * i;
    valid[i] = sl[i] < n_slices;
  }

  RowSlice cur[2 * kJP][NS];
  RowSlice nxt[2 * kJP][NS];
  auto load_iter = [&](RowSlice(&rs)[2 * kJP][NS], int jb) {
  #pragma unroll
    for (int p = 0; p < kJP; ++p) {
  #pragma unroll
      for (int gu = 0; gu < 2; ++gu) {
        const int64_t row = jb + p + gu * I;
  #pragma unroll
        for (int i = 0; i < NS; ++i)
          load_row(rs[2 * p + gu][i], w_e + row * row_bytes,
                   s_e_rows + row * (H / kGroup), sl[i], valid[i]);
      }
    }
  };
  // The first rows depend only on the expert: start them before the tokens.
  load_iter(cur, j0);

  for (int ms = tid; ms < rt.MS; ms += kThreads) {
    if (rt.expert(ms) == e) {
      s_toks[atomicAdd(&s_cnt, 1)] = ms;
    }
  }
  __syncthreads();
  const int cnt = s_cnt;

  for (int tc = 0; tc < cnt; tc += CT) {
    if (tc > 0) load_iter(cur, j0);
    int ms[CT];
  #pragma unroll
    for (int c = 0; c < CT; ++c) ms[c] = tc + c < cnt ? s_toks[tc + c] : -1;
    const int gpr = H / kGroup;
    for (int g = tid; g < CT * gpr; g += kThreads) {
      const int c = g / gpr;
      const int q = g - c * gpr;
      const int msg = tc + c < cnt ? s_toks[tc + c] : -1;
      if (msg < 0) continue;
      const uint4* src = reinterpret_cast<const uint4*>(
          a.x + static_cast<int64_t>(msg / a.top_k) * H + q * kGroup);
      uint4 v[4];
      float f[kGroup];
  #pragma unroll
      for (int i = 0; i < 4; ++i) v[i] = src[i];
      float amax = 0.f;
  #pragma unroll
      for (int k = 0; k < kGroup; ++k) {
        f[k] = to_f32(reinterpret_cast<const bf16*>(&v[k / 8])[k % 8]);
        amax = fmaxf(amax, fabsf(f[k]));
      }
      const int s = mxfp4_scale_exp(amax);
      // The results are bf16 values: keep their upper halves.
      uint32_t* w = reinterpret_cast<uint32_t*>(v);
  #pragma unroll
      for (int k = 0; k < kGroup / 2; ++k)
        w[k] =
            (__float_as_uint(qdq_mxfp4_value(f[2 * k], s)) >> 16) |
            (__float_as_uint(qdq_mxfp4_value(f[2 * k + 1], s)) & 0xFFFF0000u);
  #pragma unroll
      for (int i = 0; i < 4; ++i) s_xq[(c * H + q * kGroup) / 8 + i] = v[i];
    }
    __syncthreads();

    uint32_t act[NS][CT][32];
    int a_exp[NS][CT][2];
  #pragma unroll
    for (int c = 0; c < CT; ++c) {
  #pragma unroll
      for (int i = 0; i < NS; ++i) {
        if (ms[c] >= 0 && valid[i]) {
          load_act(reinterpret_cast<const bf16*>(s_xq) + c * H + sl[i] * kSlice,
                   act[i][c], a_exp[i][c]);
        } else {
          a_exp[i][c][0] = a_exp[i][c][1] = 0;
  #pragma unroll
          for (int q = 0; q < 32; ++q) act[i][c][q] = 0;
        }
      }
    }

    for (int jb = j0; jb < j0 + kJW; jb += kJP) {
      // Double-buffer the rows only while registers allow (one token).
      constexpr bool kDB = CT == 1;
      const bool more = jb + kJP < j0 + kJW;
      if constexpr (kDB) {
        if (more) load_iter(nxt, jb + kJP);
      } else {
        if (jb > j0) load_iter(cur, jb);
      }
      float acc[2 * kJP][CT];
  #pragma unroll
      for (int r = 0; r < 2 * kJP; ++r) {
  #pragma unroll
        for (int c = 0; c < CT; ++c) acc[r][c] = 0.f;
  #pragma unroll
        for (int i = 0; i < NS; ++i)
          dot_row<CT>(cur[r][i], act[i], a_exp[i], acc[r]);
      }
  #pragma unroll
      for (int r = 0; r < 2 * kJP; ++r) {
  #pragma unroll
        for (int c = 0; c < CT; ++c) acc[r][c] = wave_sum(acc[r][c]);
      }
      if (lane == 0) {
  #pragma unroll
        for (int p = 0; p < kJP; ++p) {
  #pragma unroll
          for (int c = 0; c < CT; ++c) {
            if (ms[c] < 0) continue;
            // The GEMM outputs and silu_and_mul round to bf16: silu(gate),
            // then its product with up.
            const float g = round_bf16(acc[2 * p][c]);
            const float up = round_bf16(acc[2 * p + 1][c]);
            const float silu = round_bf16(g / (1.f + expf(-g)));
            s_hq[c * kGroup + jb + p - jblk] = round_bf16(silu * up);
          }
        }
      }
      if constexpr (kDB) {
        if (more) {
  #pragma unroll
          for (int r = 0; r < 2 * kJP; ++r) {
  #pragma unroll
            for (int i = 0; i < NS; ++i) cur[r][i] = nxt[r][i];
          }
        }
      }
    }
    // Wave 0 quantize-dequantizes each token's 32 columns, a column per lane.
    __syncthreads();
    if (wave == 0) {
  #pragma unroll
      for (int c = 0; c < CT; ++c) {
        if (ms[c] < 0) continue;
        const float v = s_hq[c * kGroup + lane];
        float amax = fabsf(v);
  #pragma unroll
        for (int o = kWave / 2; o > 0; o >>= 1)
          amax = fmaxf(amax, __shfl_xor(amax, o, kWave));
        a.h[static_cast<int64_t>(ms[c]) * I + jblk + lane] =
            qdq_mxfp4_value(v, mxfp4_scale_exp(amax));
      }
    }
    // s_xq and s_hq are refilled for the next tokens.
    __syncthreads();
  }
}

// One down block: each wave owns RW output columns of token m, kR at a time;
// lanes cover the token's top_k * I values of h in 64-value slices, NS slices
// per lane. A top-k slot's I values are per_slot consecutive slices (a power
// of two dividing the wave).
template <int NS>
__device__ __forceinline__ void down_block(const Args& a, int m, int by) {
  const Routing& rt = a.rt;
  const int H = a.H, I = a.I, top_k = a.top_k;
  const int lane = threadIdx.x % kWave;
  const int wave = threadIdx.x / kWave;
  const int n_slices = top_k * I / kSlice;
  const int per_slot = I / kSlice;
  const int64_t row_bytes = I / 2;
  const int r0 = (by * kWaves + wave) * a.RW;
  const int r1 = r0 + a.RW;

  const uint8_t* w_e[NS];
  const uint8_t* s_e[NS];
  int sl[NS];
  int ms[NS];
  bool valid[NS];
  #pragma unroll
  for (int i = 0; i < NS; ++i) {
    const int t = lane + kWave * i;
    const int slot = t / per_slot;
    sl[i] = t - slot * per_slot;
    ms[i] = m * top_k + slot;
    const int e = t < n_slices ? rt.expert(ms[i]) : -1;
    valid[i] = e >= 0;
    const int64_t ee = valid[i] ? e : 0;
    w_e[i] = a.w2 + ee * H * row_bytes;
    s_e[i] = a.w2_s + ee * H * (I / kGroup);
  }

  RowSlice cur[kR][NS];
  RowSlice nxt[kR][NS];
  auto load_iter = [&](RowSlice(&rs)[kR][NS], int rb) {
  #pragma unroll
    for (int r = 0; r < kR; ++r) {
      const int64_t row = rb + r;
  #pragma unroll
      for (int i = 0; i < NS; ++i)
        load_row(rs[r][i], w_e[i] + row * row_bytes,
                 s_e[i] + row * (I / kGroup), sl[i], valid[i]);
    }
  };
  // Weights first: they depend only on the routing, h on gate_up.
  load_iter(cur, r0);
  // The routing weight of each slice's slot, zero for skipped slots.
  float slot_w[NS];
  uint32_t act[NS][1][32];
  int a_exp[NS][1][2];
  #pragma unroll
  for (int i = 0; i < NS; ++i) {
    slot_w[i] = valid[i] ? a.topk_w[ms[i]] : 0.f;
    if (valid[i]) {
      load_act(a.h + static_cast<int64_t>(ms[i]) * I + sl[i] * kSlice,
               act[i][0], a_exp[i][0]);
    } else {
      a_exp[i][0][0] = a_exp[i][0][1] = 0;
  #pragma unroll
      for (int q = 0; q < 32; ++q) act[i][0][q] = 0;
    }
  }

  for (int rb = r0; rb < r1; rb += kR) {
    const bool more = rb + kR < r1;
    if (more) load_iter(nxt, rb + kR);
    float acc[kR][NS];
  #pragma unroll
    for (int r = 0; r < kR; ++r) {
  #pragma unroll
      for (int i = 0; i < NS; ++i) {
        float d[1] = {0.f};
        dot_row<1>(cur[r][i], act[i], a_exp[i], d);
        for (int o = 1; o < per_slot; o <<= 1)
          d[0] += __shfl_xor(d[0], o, kWave);
        // Every lane of the slot now holds its sum: weight and round it.
        acc[r][i] = round_bf16(d[0] * slot_w[i]);
      }
    }
    float tot[kR];
  #pragma unroll
    for (int r = 0; r < kR; ++r) tot[r] = 0.f;
    for (int k = 0; k < top_k; ++k) {
      const int t = k * per_slot;
  #pragma unroll
      for (int r = 0; r < kR; ++r) {
        float v = 0.f;
  #pragma unroll
        for (int i = 0; i < NS; ++i)
          if (i == t / kWave) v = __shfl(acc[r][i], t % kWave, kWave);
        tot[r] += v;
      }
    }
    if (lane == 0) {
  #pragma unroll
      for (int r = 0; r < kR; ++r) {
        // tot is a sum of bf16 values: round it the same way.
        bf16 o;
        o.x = static_cast<uint16_t>(__float_as_uint(round_bf16(tot[r])) >> 16);
        a.out[static_cast<int64_t>(m) * H + rb + r] = o;
      }
    }
    if (more) {
  #pragma unroll
      for (int r = 0; r < kR; ++r) {
  #pragma unroll
        for (int i = 0; i < NS; ++i) cur[r][i] = nxt[r][i];
      }
    }
  }
}

#endif  // __HIP__MOE_MXFP4_RDNA4__ || !__HIP_DEVICE_COMPILE__

// grid (I / kGroup, min(M * top_k, E)), block kThreads, dynamic LDS M * top_k
// * 4.
template <int CT, int NS>
__global__ void __launch_bounds__(kThreads) gate_up_kernel(const Args a) {
#if defined(__HIP__MOE_MXFP4_RDNA4__) || !defined(__HIP_DEVICE_COMPILE__)
  gate_up_block<CT, NS>(a, blockIdx.x, blockIdx.y);
#endif
}

// grid (M, H / (kWaves * RW)), block kThreads.
template <int NS>
__global__ void __launch_bounds__(kThreads) down_kernel(const Args a) {
#if defined(__HIP__MOE_MXFP4_RDNA4__) || !defined(__HIP_DEVICE_COMPILE__)
  down_block<NS>(a, blockIdx.x, blockIdx.y);
#endif
}

// Whether the current device is one this file compiles device code for (the
// kernels are empty on other targets).
bool on_rdna4() {
  const char* arch = at::cuda::getCurrentDeviceProperties()->gcnArchName;
  return std::strncmp(arch, "gfx1200", 7) == 0 ||
         std::strncmp(arch, "gfx1201", 7) == 0;
}

}  // namespace rdna4_mxfp4_moe

void moe_mxfp4_decode_rdna4(at::Tensor& out, const at::Tensor& x,
                            const at::Tensor& topk_ids,
                            const at::Tensor& topk_weights,
                            const std::optional<at::Tensor>& expert_map,
                            at::Tensor& workspace, const at::Tensor& w13,
                            const at::Tensor& w13_scale, const at::Tensor& w2,
                            const at::Tensor& w2_scale) {
  using namespace rdna4_mxfp4_moe;
  TORCH_CHECK(x.is_cuda(), "moe_mxfp4_decode_rdna4: x must be a GPU tensor");
  const at::cuda::OptionalCUDAGuard guard(device_of(x));
  TORCH_CHECK(on_rdna4(),
              "moe_mxfp4_decode_rdna4 requires an RDNA4 (gfx1200/gfx1201) GPU");
  for (const at::Tensor* t : std::initializer_list<const at::Tensor*>{
           &out, &x, &topk_ids, &topk_weights, &workspace, &w13, &w13_scale,
           &w2, &w2_scale}) {
    TORCH_CHECK(t->device() == x.device() && t->is_contiguous(),
                "moe_mxfp4_decode_rdna4: all tensors must be contiguous and on "
                "x's device");
  }
  TORCH_CHECK(
      x.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16,
      "moe_mxfp4_decode_rdna4: x and out must be bfloat16");
  TORCH_CHECK(
      topk_ids.scalar_type() == at::kInt || topk_ids.scalar_type() == at::kLong,
      "moe_mxfp4_decode_rdna4: topk_ids must be int32 or int64");
  TORCH_CHECK(topk_weights.scalar_type() == at::kFloat,
              "moe_mxfp4_decode_rdna4: topk_weights must be float32");
  TORCH_CHECK(x.dim() == 2 && out.sizes() == x.sizes() && topk_ids.dim() == 2 &&
                  topk_weights.sizes() == topk_ids.sizes() &&
                  topk_ids.size(0) == x.size(0),
              "moe_mxfp4_decode_rdna4: bad x / out / topk shapes");
  TORCH_CHECK(w13.dim() == 3 && w2.dim() == 3 && w13_scale.dim() == 3 &&
                  w2_scale.dim() == 3,
              "moe_mxfp4_decode_rdna4: weights and scales must be 3-D");

  const int M = x.size(0);
  const int H = x.size(1);
  const int top_k = topk_ids.size(1);
  const int E = w13.size(0);
  const int I = w13.size(1) / 2;
  const int per_slot = I / kSlice;
  TORCH_CHECK(E > 0 && H > 0 && I > 0 && top_k > 0 && w13.size(1) == 2 * I,
              "moe_mxfp4_decode_rdna4: E, H, I and top_k must be positive and "
              "w13 must have 2I rows");
  TORCH_CHECK(E <= kMaxLocalExperts, "moe_mxfp4_decode_rdna4: at most ",
              kMaxLocalExperts, " local experts");
  TORCH_CHECK(M * top_k <= kMaxSlots,
              "moe_mxfp4_decode_rdna4: M * top_k at most ", kMaxSlots);
  TORCH_CHECK(
      H % kSlice == 0 && I % kSlice == 0 && H <= kMaxK && top_k * I <= kMaxK,
      "moe_mxfp4_decode_rdna4: H and I must be multiples of 64, H and "
      "top_k * I at most ",
      kMaxK);
  TORCH_CHECK((per_slot & (per_slot - 1)) == 0 && per_slot <= kWave,
              "moe_mxfp4_decode_rdna4: I / 64 must be a power of two of at "
              "most 32");
  TORCH_CHECK(w13.scalar_type() == at::kByte && w2.scalar_type() == at::kByte &&
                  w13.size(2) * 2 == H && w2.size(0) == E && w2.size(1) == H &&
                  w2.size(2) * 2 == I,
              "moe_mxfp4_decode_rdna4: w13 must be uint8 [E, 2I, H/2] and w2 "
              "uint8 [E, H, I/2]");
  TORCH_CHECK(w13_scale.scalar_type() == at::kByte &&
                  w2_scale.scalar_type() == at::kByte &&
                  w13_scale.size(0) == E && w13_scale.size(1) == 2 * I &&
                  w13_scale.size(2) == H / kGroup && w2_scale.size(0) == E &&
                  w2_scale.size(1) == H && w2_scale.size(2) == I / kGroup,
              "moe_mxfp4_decode_rdna4: scales must be uint8 E8M0 "
              "[E, 2I, H/32] and [E, H, I/32]");
  const int64_t need = static_cast<int64_t>(M) * top_k * I * sizeof(float);
  TORCH_CHECK(workspace.nbytes() >= static_cast<size_t>(need),
              "moe_mxfp4_decode_rdna4: workspace needs at least ", need,
              " bytes");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(workspace.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(w13.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(w2.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(w13_scale.data_ptr()) % 2 == 0 &&
                  reinterpret_cast<uintptr_t>(w2_scale.data_ptr()) % 2 == 0,
              "moe_mxfp4_decode_rdna4: x, w13, w2 and workspace must be "
              "16-byte aligned, the scales 2-byte aligned");
  if (expert_map.has_value()) {
    TORCH_CHECK(
        expert_map->device() == x.device() && expert_map->is_contiguous() &&
            expert_map->scalar_type() == at::kInt && expert_map->dim() == 1,
        "moe_mxfp4_decode_rdna4: expert_map must be a contiguous 1-D "
        "int32 tensor on x's device");
  }
  if (M == 0) return;

  const hipStream_t stream = at::cuda::getCurrentCUDAStream();
  Args a;
  a.x = reinterpret_cast<const bf16*>(x.data_ptr());
  a.rt = Routing{
      topk_ids.data_ptr(),
      expert_map.has_value() ? expert_map->data_ptr<int>() : nullptr,
      static_cast<int>(expert_map.has_value() ? expert_map->numel() : E),
      E,
      M * top_k,
      topk_ids.scalar_type() == at::kLong};
  a.w13 = w13.data_ptr<uint8_t>();
  a.w13_s = w13_scale.data_ptr<uint8_t>();
  a.w2 = w2.data_ptr<uint8_t>();
  a.w2_s = w2_scale.data_ptr<uint8_t>();
  a.topk_w = topk_weights.data_ptr<float>();
  a.h = reinterpret_cast<float*>(workspace.data_ptr());
  a.out = reinterpret_cast<bf16*>(out.data_ptr());
  a.H = H;
  a.I = I;
  a.top_k = top_k;
  // Every (token, slot) pair routed to the block's expert gets an LDS entry.
  const size_t lds = static_cast<size_t>(M) * top_k * sizeof(int);
  // Short down waves while M is small, and two tokens per pass over an
  // expert's rows once experts are shared by several tokens.
  const bool small = M <= 16;
  a.RW = small ? 4 : 8;
  const int ns_gu = (H / kSlice + kWave - 1) / kWave;
  const int ns_dn = (top_k * I / kSlice + kWave - 1) / kWave;

  const dim3 gu_grid(I / kGroup, std::min(M * top_k, E));
  if (ns_gu > 1)
    gate_up_kernel<1, 2><<<gu_grid, kThreads, lds, stream>>>(a);
  else if (small)
    gate_up_kernel<1, 1><<<gu_grid, kThreads, lds, stream>>>(a);
  else
    gate_up_kernel<2, 1><<<gu_grid, kThreads, lds, stream>>>(a);

  const dim3 dn_grid(M, H / (kWaves * a.RW));
  if (ns_dn == 1)
    down_kernel<1><<<dn_grid, kThreads, 0, stream>>>(a);
  else
    down_kernel<2><<<dn_grid, kThreads, 0, stream>>>(a);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
