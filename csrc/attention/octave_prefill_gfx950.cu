// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Octave prefill for gfx950 (CDNA4), head size 256, fp16; compiled to empty
// stubs for every other device target, which use octave_prefill_cdna.cu. Same
// contract as octave_prefill_rdna3.cu: reads the packed cache directly,
// everything in the rotated space, phase 1 writes (O, m, l) partials over the
// cached prefix and phase 2 runs causal attention over the chunk and merges.
//
// Both phases compute transposed tiles so that every MFMA result is already in
// the layout the next MFMA consumes (16x16 MFMA, wave64: lane l holds column
// l % 16 and rows 4 (l / 16) .. 4 (l / 16) + 3):
//   S^T[token][q] = K x Q^T      (phase 1: int8 16x16x32, phase 2: fp16)
//   O^T[dim][q]  += V^T x P^T    (fp16 16x16x16)
// so P^T comes straight out of the S^T accumulator, one query per lane.
//
// Phase 1: one block = 128 query vectors (token, head) of one KV head, 8 waves
// of 16 query vectors x 256 dims. Double-buffered LDS (64 tokens / 101 KB)
// with 128-bit conflict-free LDS reads.
// Phase 2: one block = 128 query vectors, 4 waves x 32 query vectors (2 x 16
// tiles per wave, 2x LDS read reuse). Double-buffered swizzled LDS (64 tokens /
// 128.5 KB), 128-bit conflict-free LDS
// ops, single barrier per tile, QK(i) overlapped with Softmax(i-1) and PV(i-1)
// overlapped with the next K/V LDS stores.

#include <algorithm>
#include <cstdint>
#include <type_traits>

#include <torch/all.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>

#if defined(USE_ROCM)
  #include <hip/hip_runtime.h>
  #include <hip/hip_bf16.h>
  #include <hip/hip_fp16.h>

  #include "octave_arch.cuh"
  #include "octave_format.cuh"

  #if defined(__HIP_DEVICE_COMPILE__) && !defined(OCTAVE_GFX950_TARGET)
    #define OCTAVE_GFX950_STUB
  #endif

namespace octave_gfx950 {

using octave::D;
using octave::Format;
using octave::LUT_ONE;

typedef _Float16 h8v __attribute__((ext_vector_type(8)));
typedef float f2v __attribute__((ext_vector_type(2)));
typedef _Float16 h4v __attribute__((ext_vector_type(4)));
typedef _Float16 h2v __attribute__((ext_vector_type(2)));
typedef float f4v __attribute__((ext_vector_type(4)));
typedef int i4v __attribute__((ext_vector_type(4)));
typedef uint32_t u4v __attribute__((ext_vector_type(4)));
typedef uint32_t u2v __attribute__((ext_vector_type(2)));

[[maybe_unused]] constexpr int FR = D / 16;  // 16-dim output fragments
// Phase 1: 8 waves (128 query vectors of one KV head) per block.
constexpr int NW1 = 8;
constexpr int NT1 = NW1 * 64;
constexpr int QB1 = NW1 * 16;
constexpr int KT1 = 64;  // four 16-token sub-tiles (101 KB double-buffered LDS)
[[maybe_unused]] constexpr int NM1 = KT1 / 32;
[[maybe_unused]] constexpr int NJ1 = KT1 / 16;
[[maybe_unused]] constexpr int KROW = D + 16;  // bytes per int8 K row
[[maybe_unused]] constexpr float PSCALE = 4096.0f;

// Phase 2: 4 waves x 32 query vectors (128 per block, 1 wave/SIMD). Double-
// buffered K and V^T fit 64 tokens in 128.5 KB LDS (with 16B pad per 16 V^T
// rows for 0-conflict b128 reads/writes and linear c-stride).
constexpr int NW2 = 4;
constexpr int NT2 = NW2 * 64;
constexpr int QB2 = NW2 * 32;
constexpr int KT2 = 64;
[[maybe_unused]] constexpr int VBLK2 = 16 * KT2 + 8;
[[maybe_unused]] constexpr int VBUF2 = (D / 16) * VBLK2;
[[maybe_unused]] constexpr int NJ2 = KT2 / 16;     // 16-token QK sub-tiles
[[maybe_unused]] constexpr int NT2_PV = KT2 / 32;  // 32-token PV k-steps
[[maybe_unused]] constexpr int K_ITERS2 = KT2 / 8;
[[maybe_unused]] constexpr int V_SLICES2 = KT2 / 8;
// Keep running max fixed until a tile exceeds it by LAZY_THRESH log2 units
// (p <= 2^6 = 64, exact in fp16), skipping nearly all O rescaling.
[[maybe_unused]] constexpr float LAZY_THRESH = 6.0f;

constexpr int kMinSplitTokens = 2048;
__device__ __forceinline__ int used_splits(int ctx, int num_splits) {
  if (ctx <= 0) return 0;
  return min(num_splits, (ctx + kMinSplitTokens - 1) / kMinSplitTokens);
}
__device__ __forceinline__ int split_len(int ctx, int used) {
  return ((ctx + used - 1) / used + 31) / 32 * 32;
}

// Two k-steps of a 16x16 MFMA. CDNA4 issues them as one double-depth MFMA,
// which runs at the rate of one CDNA3 step; A and B pair the same k slots, so
// it sums the same products.
__device__ __forceinline__ f4v mfma_f16x2(h4v a0, h4v a1, h4v b0, h4v b1,
                                          f4v c) {
  return __builtin_amdgcn_mfma_f32_16x16x32_f16(
      __builtin_shufflevector(a0, a1, 0, 1, 2, 3, 4, 5, 6, 7),
      __builtin_shufflevector(b0, b1, 0, 1, 2, 3, 4, 5, 6, 7), c, 0, 0, 0);
}
__device__ __forceinline__ f4v mfma_f16x2(h8v a, h8v b, f4v c) {
  return mfma_f16x2(__builtin_shufflevector(a, a, 0, 1, 2, 3),
                    __builtin_shufflevector(a, a, 4, 5, 6, 7),
                    __builtin_shufflevector(b, b, 0, 1, 2, 3),
                    __builtin_shufflevector(b, b, 4, 5, 6, 7), c);
}
__device__ __forceinline__ i4v mfma_i8x2(long a0, long a1, long b0, long b1,
                                         i4v c) {
  return __builtin_amdgcn_mfma_i32_16x16x64_i8(
      (i4v){(int)a0, (int)(a0 >> 32), (int)a1, (int)(a1 >> 32)},
      (i4v){(int)b0, (int)(b0 >> 32), (int)b1, (int)(b1 >> 32)}, c, 0, 0, 0);
}
__device__ __forceinline__ i4v mfma_i8x2(u4v a, u4v b, i4v c) {
  return __builtin_amdgcn_mfma_i32_16x16x64_i8(
      __builtin_bit_cast(i4v, a), __builtin_bit_cast(i4v, b), c, 0, 0, 0);
}

__device__ __forceinline__ float f4max(f4v v) {
  return fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3]));
}
__device__ __forceinline__ h4v f4_to_h4_rtz(float a, float b, float c,
                                            float d) {
  return __builtin_bit_cast(
      h4v,
      (u2v){__builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pkrtz(a, b)),
            __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pkrtz(c, d))});
}

// Conflict-free 16-byte chunk swizzles for ds_read_b128 / ds_write_b128.
__device__ __forceinline__ int k_sw2(int row, int chunk) {
  return chunk ^ (row & 15);
}
__device__ __forceinline__ int v_sw1(int row) {
  if constexpr (KT1 == 64)
    return (row & 7) ^ (((row >> 3) & 1) * 5);
  else
    return ((row >> 1) & 3) ^ ((row >> 3) & 1);
}

// Reductions over the four lanes of a query (l, l ^ 16, l ^ 32, l ^ 48).
__device__ __forceinline__ float qmax4(float v) {
  v = fmaxf(v, __shfl_xor(v, 16));
  return fmaxf(v, __shfl_xor(v, 32));
}
__device__ __forceinline__ float qsum4(float v) {
  v += __shfl_xor(v, 16);
  return v + __shfl_xor(v, 32);
}

// Codes of dims 4k..4k+3 of a 64-dim block (see octave_prefill_rdna3.cu).
template <int BITS>
__device__ __forceinline__ uint32_t block_codes(const uint32_t* raw,
                                                uint32_t hi, int k) {
  if constexpr (BITS == 4) {
    return (raw[k >> 1] >> (4 * (k & 1))) & 0x0F0F0F0Fu;
  } else {
    return ((raw[0] >> (2 * (k & 3))) & 0x03030303u) |
           (((hi >> (k & 7)) & 0x01010101u) << 2);
  }
}

// 4 dwords, one per token (same 4 dims) -> 4 dwords, one per dim (4 tokens).
__device__ __forceinline__ void tr4(uint32_t a0, uint32_t a1, uint32_t a2,
                                    uint32_t a3, uint32_t o[4]) {
  const uint32_t lo01 = __builtin_amdgcn_perm(a1, a0, 0x05010400u);
  const uint32_t hi01 = __builtin_amdgcn_perm(a1, a0, 0x07030602u);
  const uint32_t lo23 = __builtin_amdgcn_perm(a3, a2, 0x05010400u);
  const uint32_t hi23 = __builtin_amdgcn_perm(a3, a2, 0x07030602u);
  o[0] = __builtin_amdgcn_perm(lo23, lo01, 0x05040100u);
  o[1] = __builtin_amdgcn_perm(lo23, lo01, 0x07060302u);
  o[2] = __builtin_amdgcn_perm(hi23, hi01, 0x05040100u);
  o[3] = __builtin_amdgcn_perm(hi23, hi01, 0x07060302u);
}

// ===========================================================================
// Phase 1: prefix
// ===========================================================================
template <int VB, bool KC>
__global__ __launch_bounds__(NT1, 1) void prefix_attn(
    const __half* __restrict__ q, const uint8_t* __restrict__ cache,
    const int* __restrict__ block_table, const int* __restrict__ cu_seqlens_q,
    const int* __restrict__ seq_lens, float* __restrict__ ws, float sm_scale,
    int num_q_heads, int num_kv_heads, int block_size, int max_blocks,
    int num_splits, int total_q_tokens, int64_t sq_tok, int64_t sq_head,
    int64_t scb, int64_t sch, int64_t sct) {
  #ifndef OCTAVE_GFX950_STUB
  using F = Format<VB, KC>;
  const int seq = blockIdx.x, kvh = blockIdx.y;
  const int rowtile = blockIdx.z / num_splits, split = blockIdx.z % num_splits;
  const int tid = threadIdx.x;
  const int w = tid >> 6, lane = tid & 63;
  const int col = lane & 15, gq = lane >> 4;
  const int hpk = num_q_heads / num_kv_heads;

  const int q0 = cu_seqlens_q[seq];
  const int qlen = cu_seqlens_q[seq + 1] - q0;
  int ctx = seq_lens[seq] - qlen;
  ctx = max(0, min(ctx, max_blocks * block_size));
  const int nqv = qlen * hpk;
  if (rowtile * QB1 >= nqv) return;

  const int used = used_splits(ctx, num_splits);
  if (split >= used) return;
  const int k_len = split_len(ctx, used);
  const int k_begin = min(ctx, split * k_len);
  const int k_stop = min(ctx, k_begin + k_len);
  const int ntiles = k_stop > k_begin ? (k_stop - k_begin + KT1 - 1) / KT1 : 0;

  __shared__ __attribute__((aligned(16))) int8_t sK[2][KT1][KROW];
  __shared__ __attribute__((aligned(16))) _Float16 sV[2][D * KT1];
  __shared__ float sKs[2][4][KT1], sVs[2][KT1];

  // ---- loader mapping. Thread half sub (256 threads each) loads the 16-token
  // sub-tile sub of a tile; within it, K: dims 16 kp .. + 15 of block kq of
  // token tk; V: dims vd + 4 vh .. + 3 of token quad vq.
  const int sub = tid >> 8, lt = tid & 255;
  const int tk = lt >> 4, kq = (lt >> 2) & 3, kp = lt & 3;
  const int vu = lt >> 1, vh = lt & 1, vq = vu & 3, vd = (vu >> 2) * 8;
  const bool k3 = KC || kq > 0;
  const int b3 = KC ? kq : kq - 1;
  const int koff0 = k3 ? F::OFF_KN + 16 * b3 + 4 * kp : 8 * kp;
  const int koff1 =
      k3 ? F::OFF_KN + F::KN / 4 + 8 * b3 + 4 * (kp >> 1) : 8 * kp + 4;
  constexpr int VW = VB == 4 ? 1 : 2;
  const int tlast = k_stop - 1;
  const uint8_t* const head = cache + (int64_t)kvh * sch;
  const int* const bt = block_table + seq * max_blocks;

  struct Stg {
    uint32_t k0, k1;
    uint32_t v[4][VW];
    uint32_t s0, s1;
  };
  // Sub-tiles start 16-aligned and sit in one cache block (block sizes are
  // multiples of 16), so all 16 slots exist: tokens past k_stop are read as
  // they are and masked (K to -inf, P to 0 by selection, never by product).
  // Slot offsets inside a sub-tile are fixed per thread.
  auto sub_start = [&](int i, int mm) {
    return __builtin_amdgcn_readfirstlane(
        min(k_begin + i * KT1 + 32 * mm + 16 * sub, tlast & ~15));
  };
  const uint32_t ok0 = tk * (uint32_t)sct + koff0;
  const uint32_t ok1 = tk * (uint32_t)sct + koff1;
  uint32_t ov[4];
    #pragma unroll
  for (int r = 0; r < 4; ++r) {
    ov[r] = (4 * vq + r) * (uint32_t)sct + F::OFF_V +
            (VB == 4 ? vd / 2 : 4 * (vd >> 4));
  }
  const uint32_t os =
      (lt & 15) * (uint32_t)sct + F::OFF_SC + (!KC && lt >= 16 ? 8 : 0);
  auto fetch = [&](int i, Stg(&S)[NM1]) {
    #pragma unroll
    for (int mm = 0; mm < NM1; ++mm) {
      const int start = sub_start(i, mm);
      const int pb = __builtin_amdgcn_readfirstlane(bt[start / block_size]);
      const uint8_t* base = head + (int64_t)(pb < 0 ? 0 : pb) * scb +
                            (int64_t)(start % block_size) * sct;
      S[mm].k0 = *(const uint32_t*)(base + ok0);
      S[mm].k1 = *(const uint32_t*)(base + ok1);
    #pragma unroll
      for (int r = 0; r < 4; ++r) {
        S[mm].v[r][0] = *(const uint32_t*)(base + ov[r]);
        if constexpr (VB != 4)
          S[mm].v[r][1] = *(const uint32_t*)(base + ov[r] - 4 * (vd >> 4) +
                                             D / 4 + 4 * (vd >> 5));
      }
      if (lt < 32) {
        if constexpr (KC) {
          S[mm].s0 = *(const uint32_t*)(base + os);
        } else {
          const u2v x = *(const u2v*)(base + os);
          S[mm].s0 = x[0];
          S[mm].s1 = x[1];
        }
      }
    }
  };
  auto store = [&](const Stg(&S)[NM1], int bf) {
    // Codebook bytes fed as fp16 1024 + (x + 128), less 1152: exact x.
    const h2v kofs = {(_Float16)1152.0f, (_Float16)1152.0f};
    #pragma unroll
    for (int mm = 0; mm < NM1; ++mm) {
      const int t0 = 32 * mm + 16 * sub;
      {
        const uint32_t r4[2] = {S[mm].k0, S[mm].k1};
        const uint32_t r3[1] = {S[mm].k0};
        const uint32_t hi = S[mm].k1 >> (4 * (kp & 1));
        u4v o;
    #pragma unroll
        for (int x = 0; x < 4; ++x)
          o[x] = k3 ? octave::lut3(block_codes<3>(r3, hi, x))
                    : octave::lut4(block_codes<4>(r4, 0, x));
        *(u4v*)&sK[bf][t0 + tk][64 * kq + 16 * kp] = o;
      }
      uint32_t c[4];
    #pragma unroll
      for (int r = 0; r < 4; ++r) {
        if constexpr (VB == 4) {
          c[r] = (S[mm].v[r][0] >> (4 * vh)) & 0x0F0F0F0Fu;
        } else {
          const int sl = 2 * ((vd & 15) >> 2) + 2 * vh;
          const int sh = ((vd & 31) >> 2) + vh;
          c[r] = ((S[mm].v[r][0] >> sl) & 0x03030303u) |
                 (((S[mm].v[r][1] >> sh) & 0x01010101u) << 2);
        }
        c[r] = octave::lut<VB>(c[r]) ^ 0x80808080u;
      }
      uint32_t t[4];
      tr4(c[0], c[1], c[2], c[3], t);
    #pragma unroll
      for (int d = 0; d < 4; ++d) {
        const int row = vd + 4 * vh + d;
        const h2v p01 = __builtin_bit_cast(
            h2v, __builtin_amdgcn_perm(0x64646464u, t[d], 0x07010700u));
        const h2v p23 = __builtin_bit_cast(
            h2v, __builtin_amdgcn_perm(0x64646464u, t[d], 0x07030702u));
        const int phys = (4 * mm + vq) ^ v_sw1(row);
        *(u2v*)&sV[bf][row * KT1 + 8 * phys + 4 * sub] =
            (u2v){__builtin_bit_cast(uint32_t, p01 - kofs),
                  __builtin_bit_cast(uint32_t, p23 - kofs)};
      }
      if (lt < 16) {
        const h2v a = __builtin_bit_cast(h2v, S[mm].s0);
        sKs[bf][0][t0 + lt] = (float)a[0];
        if constexpr (!KC) {
          const h2v cc = __builtin_bit_cast(h2v, S[mm].s1);
          sKs[bf][1][t0 + lt] = (float)a[1];
          sKs[bf][2][t0 + lt] = (float)cc[0];
          sKs[bf][3][t0 + lt] = (float)cc[1];
        }
      } else if (lt < 32) {
        sVs[bf][t0 + lt - 16] =
            (float)__builtin_bit_cast(
                _Float16, (uint16_t)(KC ? S[mm].s0 >> 16 : S[mm].s0)) *
            (PSCALE / LUT_ONE);
      }
    }
  };

  // ---- this lane's query vector, int8 over dims 64 b + 16 gq .. + 15
  const int qv = rowtile * QB1 + w * 16 + col;
  const bool qlive = qv < nqv;
  u4v Q[4];
  float qsc;
  {
    const int qtok = qlive ? qv / hpk : 0;
    const int qhead = kvh * hpk + (qlive ? qv % hpk : 0);
    const __half* qrow =
        q + (int64_t)(q0 + qtok) * sq_tok + (int64_t)qhead * sq_head;
    _Float16 x[4][16];
    float qmax = 1e-8f;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
      const u4v r0 = qlive ? *(const u4v*)(qrow + 64 * b + 16 * gq) : (u4v){};
      const u4v r1 =
          qlive ? *(const u4v*)(qrow + 64 * b + 16 * gq + 8) : (u4v){};
      __builtin_memcpy(x[b], &r0, 16);
      __builtin_memcpy(x[b] + 8, &r1, 16);
    #pragma unroll
      for (int e = 0; e < 16; ++e) qmax = fmaxf(qmax, fabsf((float)x[b][e]));
    }
    qmax = qmax4(qmax);
    const float qinv = 127.0f / qmax;
    qsc = qmax * (1.0f / 127.0f);
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
    #pragma unroll
      for (int wd = 0; wd < 4; ++wd) {
        uint32_t word = 0;
    #pragma unroll
        for (int e = 0; e < 4; ++e) {
          int v = (int)lrintf((float)x[b][4 * wd + e] * qinv);
          v = max(-127, min(127, v));
          word |= ((uint32_t)(uint8_t)(int8_t)v) << (8 * e);
        }
        Q[b][wd] = word;
      }
    }
  }

  f4v O[FR];
    #pragma unroll
  for (int c = 0; c < FR; ++c) O[c] = (f4v){0, 0, 0, 0};
  const float c1 = sm_scale * qsc * (1.4426950408889634f / LUT_ONE);
  float m = -INFINITY, l = 0.f;

  // Precomputed per-lane swizzled offsets for sV reads (v_sw1 depends only on
  // col, so c = 0..15 uses a constant 16 * c * KT1 immediate).
  int v_off1[NM1];
    #pragma unroll
  for (int th = 0; th < NM1; ++th)
    v_off1[th] = col * KT1 + 8 * ((4 * th + gq) ^ v_sw1(col));

  // Pipeline: iteration i computes tile i from LDS while the loads of tile
  // i + 1 are in flight, then stores them into the other buffer.
  Stg S[NM1];
  if (ntiles > 0) {
    fetch(0, S);
    store(S, 0);
  }
  __syncthreads();
  for (int i = 0; i < ntiles; ++i) {
    const int bf = i & 1;
    if (i + 1 < ntiles) fetch(i + 1, S);

    // S^T = K x Q^T over all sub-tiles first (independent MFMA chains),
    // then one online-softmax step over KT1 tokens, then PV.
    f4v Sf[NJ1];
    #pragma unroll
    for (int j = 0; j < NJ1; ++j) {
      Sf[j] = (f4v){0, 0, 0, 0};
      const int8_t* krow = &sK[bf][16 * j + col][16 * gq];
      const int tq = 16 * j + 4 * gq;
      if constexpr (KC) {
        i4v Si = {0, 0, 0, 0};
    #pragma unroll
        for (int b = 0; b < 4; ++b)
          Si = mfma_i8x2(*(const u4v*)(krow + 64 * b), Q[b], Si);
    #pragma unroll
        for (int e = 0; e < 4; ++e)
          Sf[j][e] = sKs[bf][0][tq + e] * (float)Si[e];
      } else {
    #pragma unroll
        for (int b = 0; b < 4; ++b) {
          const i4v Si =
              mfma_i8x2(*(const u4v*)(krow + 64 * b), Q[b], (i4v){0, 0, 0, 0});
    #pragma unroll
          for (int e = 0; e < 4; ++e)
            Sf[j][e] += sKs[bf][b][tq + e] * (float)Si[e];
        }
      }
    }

    // Online softmax in log2 units; this lane holds tokens 16 j + 4 gq + e.
    h4v pb[NJ1];
    float lsum = 0.f;
    float alpha;
    if (i + 1 < ntiles) {
      float mloc = f4max(Sf[0]);
    #pragma unroll
      for (int j = 1; j < NJ1; ++j) mloc = fmaxf(mloc, f4max(Sf[j]));
      const float mn = fmaxf(m, qmax4(mloc) * c1);
      alpha = m == -INFINITY ? 1.f : __builtin_amdgcn_exp2f(m - mn);
      m = mn;
    #pragma unroll
      for (int j = 0; j < NJ1; ++j) {
        float pv[4];
    #pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float p = __builtin_amdgcn_exp2f(__fmul_rn(Sf[j][e], c1) - mn);
          lsum += p;
          pv[e] = p * sVs[bf][16 * j + 4 * gq + e];
        }
        pb[j] = f4_to_h4_rtz(pv[0], pv[1], pv[2], pv[3]);
      }
    } else {
      float mloc = -INFINITY;
    #pragma unroll
      for (int j = 0; j < NJ1; ++j)
    #pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int t = k_begin + i * KT1 + 16 * j + 4 * gq + e;
          if (t < k_stop) mloc = fmaxf(mloc, Sf[j][e]);
        }
      const float mmax = qmax4(mloc);
      const float mtile = mmax == -INFINITY ? -INFINITY : mmax * c1;
      const float mn = fmaxf(m, mtile);
      alpha = (m == -INFINITY || mn == -INFINITY)
                  ? 1.f
                  : __builtin_amdgcn_exp2f(m - mn);
      m = mn;
    #pragma unroll
      for (int j = 0; j < NJ1; ++j) {
        float pv[4];
    #pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int t = k_begin + i * KT1 + 16 * j + 4 * gq + e;
          const bool live = t < k_stop;
          const float p =
              live ? __builtin_amdgcn_exp2f(__fmul_rn(Sf[j][e], c1) - mn) : 0.f;
          lsum += p;
          pv[e] = live ? p * sVs[bf][16 * j + 4 * gq + e] : 0.f;
        }
        pb[j] = f4_to_h4_rtz(pv[0], pv[1], pv[2], pv[3]);
      }
    }
    l = l * alpha + lsum;
    if (__ballot(alpha != 1.0f)) {
    #pragma unroll
      for (int c = 0; c < FR; ++c) O[c] *= alpha;
    }

    // O^T += V^T x P^T: A = V^T[dim 16 c + col][tokens 32 th + 4 gq..+3, +16].
    {
      h8v pb8[NM1];
    #pragma unroll
      for (int th = 0; th < NM1; ++th)
        pb8[th] = __builtin_shufflevector(pb[2 * th], pb[2 * th + 1], 0, 1, 2,
                                          3, 4, 5, 6, 7);
    #pragma unroll
      for (int c = 0; c < FR; ++c) {
    #pragma unroll
        for (int th = 0; th < NM1; ++th) {
          const h8v vf = *(const h8v*)&sV[bf][v_off1[th] + 16 * c * KT1];
          O[c] = mfma_f16x2(vf, pb8[th], O[c]);
        }
      }
    }

    if (i + 1 < ntiles) store(S, bf ^ 1);
    __syncthreads();
  }

  // ---- partials for the phase-2 merge (natural-log max, unnormalized O)
  l = qsum4(l);
  if (!qlive) return;
  const int qtok = qv / hpk, qhead = kvh * hpk + qv % hpk;
  float* wp = ws + (int64_t)split * total_q_tokens * num_q_heads * (D + 2) +
              ((int64_t)(q0 + qtok) * num_q_heads + qhead) * (D + 2);
    #pragma unroll
  for (int c = 0; c < FR; ++c)
    #pragma unroll
    for (int e = 0; e < 4; ++e)
      wp[16 * c + 4 * gq + e] = O[c][e] * (1.0f / PSCALE);
  if (gq == 0) {
    wp[D] = m * 0.6931471805599453f;
    wp[D + 1] = l;
  }
  #endif  // OCTAVE_GFX950_STUB
}

// ===========================================================================
// Phase 2: the chunk's own K/V (fp16, causal), merged with the prefix
// partials. One block = 128 query vectors of one KV head, 4 waves x 32 query
// vectors (two 16-query tiles per wave so every 128-bit LDS read feeds two
// MFMAs). Pipelined across double-buffered swizzled LDS with one barrier per
// tile: iteration i runs QK(i) overlapped with Softmax(i-1), then PV(i-1)
// overlapped with storing K(i+1) and V(i) into the idle LDS buffers.
// ===========================================================================
__global__ void __launch_bounds__(NT2, 1)
    chunk_attn(__half* __restrict__ out, const float* __restrict__ ws,
               const __half* __restrict__ q, const __half* __restrict__ k,
               const __half* __restrict__ v,
               const int* __restrict__ cu_seqlens_q,
               const int* __restrict__ seq_lens, int num_q_heads,
               int num_kv_heads, int max_ctx, float sm_scale, int num_splits,
               int total_q_tokens, int64_t sq_tok, int64_t sq_head,
               int64_t sk_tok, int64_t sk_head, int64_t sv_tok, int64_t sv_head,
               int64_t so_tok, int64_t so_head) {
  #ifndef OCTAVE_GFX950_STUB
  constexpr float LOG2E = 1.4426950408889634f;
  const int seq = blockIdx.y;
  const int kvh = blockIdx.x % num_kv_heads;
  const int rowtiles = gridDim.x / num_kv_heads;
  // Launch longest causal rowtiles first so short tiles fill the tail.
  const int rowtile = rowtiles - 1 - (blockIdx.x / num_kv_heads);
  const int tid = threadIdx.x, w = tid >> 6, lane = tid & 63;
  const int col = lane & 15, gq = lane >> 4;
  const int hpk = num_q_heads / num_kv_heads;
  const int q0 = cu_seqlens_q[seq];
  const int qlen = cu_seqlens_q[seq + 1] - q0;
  const int nqv = qlen * hpk;
  if (rowtile * QB2 >= nqv) return;
  const int ctx = max(0, min(seq_lens[seq] - qlen, max_ctx));

  // Keys this block and this wave need (causal: up to their last token).
  const int k_end = min(qlen, (min(nqv, (rowtile + 1) * QB2) - 1) / hpk + 1);
  const int ntiles = (k_end + KT2 - 1) / KT2;
  const int wave_first = rowtile * QB2 + w * 32;
  const bool wave_live = wave_first < nqv;
  const bool wave_all_live = wave_first + 31 < nqv;
  const int wave_first_tok = wave_live ? wave_first / hpk : 0;
  const int wave_last_tok =
      wave_live ? min(nqv - 1, wave_first + 31) / hpk : -1;
  const int wave_ntiles =
      wave_live ? min(ntiles, (wave_last_tok + KT2) / KT2) : 0;

  int qtok[2], head[2];
  bool qlive[2];
    #pragma unroll
  for (int q_i = 0; q_i < 2; ++q_i) {
    const int qv = wave_first + 16 * q_i + col;
    qlive[q_i] = qv < nqv;
    qtok[q_i] = qlive[q_i] ? qv / hpk : 0;
    head[q_i] = kvh * hpk + (qlive[q_i] ? qv % hpk : 0);
  }

  // Double-buffered swizzled K and V^T: 128.5 KB (16B pad per 16 V^T rows).
  __shared__ __attribute__((aligned(16))) _Float16 sK[2][KT2 * D];
  __shared__ __attribute__((aligned(16))) _Float16 sV[2][VBUF2];

  // Merge prefix splits (log2 units). O^T fragment c holds dims 16 c + 4 gq + e
  // of this lane's two query vectors; l stays partial per lane.
  f4v acc[2][FR];
    #pragma unroll
  for (int q_i = 0; q_i < 2; ++q_i)
    #pragma unroll
    for (int c = 0; c < FR; ++c) acc[q_i][c] = (f4v){0, 0, 0, 0};
  float m[2] = {-INFINITY, -INFINITY};
  float l[2] = {0.f, 0.f};
  const int64_t split_stride = (int64_t)total_q_tokens * num_q_heads * (D + 2);
  const int used = used_splits(ctx, num_splits);
  if (used > 0) {
    #pragma unroll
    for (int q_i = 0; q_i < 2; ++q_i) {
      if (!qlive[q_i]) continue;
      const float* w0 =
          ws + ((int64_t)(q0 + qtok[q_i]) * num_q_heads + head[q_i]) * (D + 2);
      float mx = -INFINITY;
      for (int s = 0; s < used; ++s)
        mx = fmaxf(mx, w0[s * split_stride + D] * LOG2E);
      float lsum = 0.f;
      for (int s = 0; s < used; ++s) {
        const float* wp = w0 + s * split_stride;
        if (wp[D] == -INFINITY) continue;
        const float wgt = __builtin_amdgcn_exp2f(wp[D] * LOG2E - mx);
        lsum += wp[D + 1] * wgt;
    #pragma unroll
        for (int c = 0; c < FR; ++c)
    #pragma unroll
          for (int e = 0; e < 4; ++e)
            acc[q_i][c][e] += wp[16 * c + 4 * gq + e] * wgt;
      }
      m[q_i] = mx;
      l[q_i] = gq == 0 ? lsum : 0.f;
    }
  }

  // Q^T operands: dims 32 s + 8 gq .. + 7 (contiguous 128-bit slice per MFMA).
  h8v Qh[2][8];
    #pragma unroll
  for (int q_i = 0; q_i < 2; ++q_i) {
    const __half* qrow =
        q + (int64_t)(q0 + qtok[q_i]) * sq_tok + (int64_t)head[q_i] * sq_head;
    #pragma unroll
    for (int s = 0; s < 8; ++s)
      Qh[q_i][s] = qlive[q_i] ? *(const h8v*)(qrow + 32 * s + 8 * gq) : (h8v){};
  }
  const float c2 = sm_scale * LOG2E;

  // K loader: 256 threads, 32 threads per row x K_ITERS2 rows.
  const int kt_row0 = tid >> 5, kt_c = tid & 31;
  const int ks_c0 = k_sw2(kt_row0, kt_c);
  const int ks_c1 = k_sw2(kt_row0 + 8, kt_c);
  const __half* kbase =
      k + (int64_t)q0 * sk_tok + (int64_t)kvh * sk_head + 8 * kt_c;
  const int64_t sk8 = 8 * sk_tok;
  u4v Kr[K_ITERS2];

  // V loader: each thread loads 8 tokens in PV k-order (4 gq..+3, 16+4
  // gq..+3) x V_SLICES2 (8) dims, transposing in
  // registers to write swizzled 128-bit V^T chunks.
  using VrElem = u4v;
  const int vd_grp = tid & 31, vt_grp = tid >> 5;
  const int vt_t0 = 32 * (vt_grp >> 2) + 4 * (vt_grp & 3);
  const int vs_base = (8 * vd_grp) * KT2 + (vd_grp >> 1) * 8;
  const __half* vbase =
      v + (int64_t)q0 * sv_tok + (int64_t)kvh * sv_head + V_SLICES2 * vd_grp;
  const uint32_t vsel0 = (vd_grp & 1) ? 0x07060302u : 0x05040100u;
  const uint32_t vsel1 = (vd_grp & 1) ? 0x05040100u : 0x07060302u;
  VrElem Vr[8];

  auto fetch_K = [&](int n0) {
    if (n0 + KT2 <= qlen) {
      const __half* kp = kbase + (int64_t)(n0 + kt_row0) * sk_tok;
    #pragma unroll
      for (int r = 0; r < K_ITERS2; ++r) {
        Kr[r] = *(const u4v*)kp;
        kp += sk8;
      }
    } else {
    #pragma unroll
      for (int r = 0; r < K_ITERS2; ++r) {
        const int t = n0 + kt_row0 + 8 * r;
        Kr[r] = t < qlen ? *(const u4v*)(kbase + (int64_t)t * sk_tok)
                         : (u4v){0, 0, 0, 0};
      }
    }
  };
  auto store_K_slice = [&](int bf, int r) {
    const int row = kt_row0 + 8 * r;
    const int ch = (r & 1) ? ks_c1 : ks_c0;
    *(u4v*)&sK[bf][row * D + 8 * ch] = Kr[r];
  };
  auto store_K = [&](int bf) {
    #pragma unroll
    for (int r = 0; r < K_ITERS2; ++r) store_K_slice(bf, r);
  };
  auto fetch_V = [&](int n0) {
    if (n0 + KT2 <= qlen) {
      const __half* vp0 = vbase + (int64_t)(n0 + vt_t0) * sv_tok;
      const __half* vp1 = vp0 + 16 * sv_tok;
    #pragma unroll
      for (int r = 0; r < 4; ++r) {
        Vr[r] = *(const VrElem*)(vp0 + (int64_t)r * sv_tok);
        Vr[4 + r] = *(const VrElem*)(vp1 + (int64_t)r * sv_tok);
      }
    } else {
    #pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int t0 = n0 + vt_t0 + r;
        const int t1 = t0 + 16;
        Vr[r] = t0 < qlen ? *(const VrElem*)(vbase + (int64_t)t0 * sv_tok)
                          : VrElem{};
        Vr[4 + r] = t1 < qlen ? *(const VrElem*)(vbase + (int64_t)t1 * sv_tok)
                              : VrElem{};
      }
    }
  };
  auto store_V_slice = [&](int bf, int sl) {
    const int d = sl ^ (vd_grp & 1);
    const int k_idx = sl >> 1;
    const uint32_t sel = (sl & 1) ? vsel1 : vsel0;
    const uint32_t u0 = __builtin_amdgcn_perm(Vr[1][k_idx], Vr[0][k_idx], sel);
    const uint32_t u1 = __builtin_amdgcn_perm(Vr[3][k_idx], Vr[2][k_idx], sel);
    const uint32_t u2 = __builtin_amdgcn_perm(Vr[5][k_idx], Vr[4][k_idx], sel);
    const uint32_t u3 = __builtin_amdgcn_perm(Vr[7][k_idx], Vr[6][k_idx], sel);
    const int off = vs_base + KT2 * d + 8 * (vt_grp ^ sl);
    *(u4v*)&sV[bf][off] = (u4v){u0, u1, u2, u3};
  };
  auto store_V = [&](int bf) {
    #pragma unroll
    for (int sl = 0; sl < V_SLICES2; ++sl) store_V_slice(bf, sl);
  };

  // Precomputed per-lane swizzled offsets: 4 VGPRs for sK (s=4..7 adds +128),
  // 2 VGPRs for sV (c adds a constant c * VBLK2 immediate).
  int k_off[4];
    #pragma unroll
  for (int s = 0; s < 4; ++s) k_off[s] = col * D + 8 * k_sw2(col, 4 * s + gq);
  auto read_sK = [&](int bf, int j, int s) -> h8v {
    return *(const h8v*)&sK[bf][k_off[s & 3] + (s >= 4 ? 128 : 0) + 16 * j * D];
  };
  int v_off[2];
  const int vsw_col = (col & 7) ^ ((col >> 3) & 1);
  v_off[0] = col * KT2 + 8 * (gq ^ vsw_col);
  v_off[1] = col * KT2 + 8 * ((4 + gq) ^ vsw_col);
  auto read_sV = [&](int bf, int c, int th) -> h8v {
    return *(const h8v*)&sV[bf][v_off[th] + c * VBLK2];
  };

  auto do_qk = [&](int bf, f4v(&sc_out)[2][NJ2]) {
    #pragma unroll
    for (int q_i = 0; q_i < 2; ++q_i)
    #pragma unroll
      for (int j = 0; j < NJ2; ++j) sc_out[q_i][j] = (f4v){0, 0, 0, 0};
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
      h8v kf[NJ2];
    #pragma unroll
      for (int j = 0; j < NJ2; ++j) kf[j] = read_sK(bf, j, s);
    #pragma unroll
      for (int j = 0; j < NJ2; ++j) {
        sc_out[0][j] = mfma_f16x2(kf[j], Qh[0][s], sc_out[0][j]);
        sc_out[1][j] = mfma_f16x2(kf[j], Qh[1][s], sc_out[1][j]);
      }
      __builtin_amdgcn_sched_barrier(0);
    }
  };

  auto do_softmax_masked = [&](const f4v(&sp)[2][NJ2], int n0,
                               h8v(&pb)[2][NT2_PV]) {
    #pragma unroll
    for (int q_i = 0; q_i < 2; ++q_i) {
      float sc[NJ2][4];
      float mloc = -INFINITY;
    #pragma unroll
      for (int j = 0; j < NJ2; ++j)
    #pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int kabs = n0 + 16 * j + 4 * gq + e;
          sc[j][e] =
              qlive[q_i] && kabs <= qtok[q_i] ? sp[q_i][j][e] * c2 : -INFINITY;
          mloc = fmaxf(mloc, sc[j][e]);
        }
      const float mtile = qmax4(mloc);
      const bool bump = mtile > m[q_i] + LAZY_THRESH;
      const float mn = bump ? mtile : m[q_i];
      const float al = (bump && m[q_i] != -INFINITY)
                           ? __builtin_amdgcn_exp2f(m[q_i] - mn)
                           : 1.f;
      m[q_i] = mn;
      float lsum = 0.f;
      h4v pb4[NJ2];
    #pragma unroll
      for (int j = 0; j < NJ2; ++j) {
        float p[4];
    #pragma unroll
        for (int e = 0; e < 4; ++e) {
          p[e] = sc[j][e] == -INFINITY ? 0.f
                                       : __builtin_amdgcn_exp2f(sc[j][e] - mn);
          lsum += p[e];
        }
        pb4[j] = f4_to_h4_rtz(p[0], p[1], p[2], p[3]);
      }
      l[q_i] = l[q_i] * al + lsum;
      if (__ballot(al != 1.0f)) {
    #pragma unroll
        for (int c = 0; c < FR; ++c) acc[q_i][c] *= al;
      }
    #pragma unroll
      for (int th = 0; th < NT2_PV; ++th)
        pb[q_i][th] = __builtin_shufflevector(pb4[2 * th], pb4[2 * th + 1], 0,
                                              1, 2, 3, 4, 5, 6, 7);
    }
  };

  auto do_qk_and_softmax_unmasked = [&](int cur, const f4v(&sp)[2][NJ2],
                                        f4v(&sc_out)[2][NJ2],
                                        h8v(&pb)[2][NT2_PV]) {
    float mn[2];
    #pragma unroll
    for (int q_i = 0; q_i < 2; ++q_i) {
      float mloc = f4max(sp[q_i][0]);
    #pragma unroll
      for (int j = 1; j < NJ2; ++j) mloc = fmaxf(mloc, f4max(sp[q_i][j]));
      const float mtile = qmax4(mloc) * c2;
      const bool bump = mtile > m[q_i] + LAZY_THRESH;
      mn[q_i] = bump ? mtile : m[q_i];
      const float al = (bump && m[q_i] != -INFINITY)
                           ? __builtin_amdgcn_exp2f(m[q_i] - mn[q_i])
                           : 1.f;
      m[q_i] = mn[q_i];
      l[q_i] *= al;
      if (__ballot(al != 1.0f)) {
    #pragma unroll
        for (int c = 0; c < FR; ++c) acc[q_i][c] *= al;
      }
    }
    #pragma unroll
    for (int q_i = 0; q_i < 2; ++q_i)
    #pragma unroll
      for (int j = 0; j < NJ2; ++j) sc_out[q_i][j] = (f4v){0, 0, 0, 0};

    float lsum[2] = {0.f, 0.f};
    h4v pb4[2][NJ2];
    auto sm_step = [&](int q_sm, int j_sm) {
      const float neg_m = -mn[q_sm];
      const float p0 =
          __builtin_amdgcn_exp2f(__fmul_rn(sp[q_sm][j_sm][0], c2) + neg_m);
      const float p1 =
          __builtin_amdgcn_exp2f(__fmul_rn(sp[q_sm][j_sm][1], c2) + neg_m);
      const float p2 =
          __builtin_amdgcn_exp2f(__fmul_rn(sp[q_sm][j_sm][2], c2) + neg_m);
      const float p3 =
          __builtin_amdgcn_exp2f(__fmul_rn(sp[q_sm][j_sm][3], c2) + neg_m);
      lsum[q_sm] += (p0 + p1) + (p2 + p3);
      pb4[q_sm][j_sm] = f4_to_h4_rtz(p0, p1, p2, p3);
    };
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
      h8v kf[NJ2];
    #pragma unroll
      for (int j = 0; j < NJ2; ++j) kf[j] = read_sK(cur, j, s);
      if constexpr (KT2 == 64) {
        sm_step(s >> 2, s & (NJ2 - 1));
      } else if ((s & 1) == 0) {
        const int sm = s >> 1;
        sm_step(sm >> 1, sm & (NJ2 - 1));
      }
    #pragma unroll
      for (int j = 0; j < NJ2; ++j) {
        sc_out[0][j] = mfma_f16x2(kf[j], Qh[0][s], sc_out[0][j]);
        sc_out[1][j] = mfma_f16x2(kf[j], Qh[1][s], sc_out[1][j]);
      }
      __builtin_amdgcn_sched_barrier(0);
    }
    #pragma unroll
    for (int q_i = 0; q_i < 2; ++q_i) {
      l[q_i] += lsum[q_i];
    #pragma unroll
      for (int th = 0; th < NT2_PV; ++th)
        pb[q_i][th] = __builtin_shufflevector(
            pb4[q_i][2 * th], pb4[q_i][2 * th + 1], 0, 1, 2, 3, 4, 5, 6, 7);
    }
  };

  auto do_pv = [&](int bf, const h8v(&pb)[2][NT2_PV]) {
    h8v vf[NT2_PV];
    #pragma unroll
    for (int th = 0; th < NT2_PV; ++th) vf[th] = read_sV(bf, 0, th);
    #pragma unroll
    for (int c = 0; c < FR; ++c) {
      h8v vf_next[NT2_PV];
      if (c + 1 < FR) {
    #pragma unroll
        for (int th = 0; th < NT2_PV; ++th)
          vf_next[th] = read_sV(bf, c + 1, th);
      }
    #pragma unroll
      for (int th = 0; th < NT2_PV; ++th) {
        acc[0][c] = mfma_f16x2(vf[th], pb[0][th], acc[0][c]);
        acc[1][c] = mfma_f16x2(vf[th], pb[1][th], acc[1][c]);
      }
      if (c + 1 < FR) {
    #pragma unroll
        for (int th = 0; th < NT2_PV; ++th) vf[th] = vf_next[th];
      }
      __builtin_amdgcn_sched_barrier(0);
    }
  };

  // ---- Prologue: tile 0 K -> sK[0], QK(0) -> sacc_prev, V(0) -> sV[0],
  //      K(1) -> sK[1].
  f4v sacc_prev[2][NJ2];
  fetch_K(0);
  store_K(0);
  __syncthreads();
  if (1 < ntiles) fetch_K(KT2);
  fetch_V(0);
  if (0 < wave_ntiles) do_qk(0, sacc_prev);
  if (1 < ntiles) store_K(1);
  store_V(0);
  __syncthreads();

  // ---- Main pipelined loop: one barrier per tile.
  // Invariant at entry to i: sK[i&1] = K[i], sV[(i-1)&1] = V[i-1], and
  // sacc_prev = S[i-1] (if i - 1 < wave_ntiles).
  for (int i = 1; i < ntiles; ++i) {
    const int cur = i & 1, prev = cur ^ 1;
    const bool has_next_k = i + 1 < ntiles;
    if (has_next_k) fetch_K((i + 1) * KT2);
    fetch_V(i * KT2);

    f4v sacc_cur[2][NJ2];
    h8v pb[2][NT2_PV];
    const bool prev_live = i - 1 < wave_ntiles;
    const bool cur_live = i < wave_ntiles;
    if (cur_live && wave_all_live && i * KT2 - 1 <= wave_first_tok) {
      do_qk_and_softmax_unmasked(cur, sacc_prev, sacc_cur, pb);
    } else {
      if (prev_live) do_softmax_masked(sacc_prev, (i - 1) * KT2, pb);
      if (cur_live) do_qk(cur, sacc_cur);
    }

    if (prev_live) {
      h8v vf[NT2_PV];
    #pragma unroll
      for (int th = 0; th < NT2_PV; ++th) vf[th] = read_sV(prev, 0, th);
    #pragma unroll
      for (int c = 0; c < FR; ++c) {
        h8v vf_next[NT2_PV];
        if (c + 1 < FR) {
    #pragma unroll
          for (int th = 0; th < NT2_PV; ++th)
            vf_next[th] = read_sV(prev, c + 1, th);
        }
    #pragma unroll
        for (int th = 0; th < NT2_PV; ++th) {
          acc[0][c] = mfma_f16x2(vf[th], pb[0][th], acc[0][c]);
          acc[1][c] = mfma_f16x2(vf[th], pb[1][th], acc[1][c]);
        }
        if (c < K_ITERS2) {
          if (has_next_k) store_K_slice(prev, c);
        } else if (c < K_ITERS2 + V_SLICES2) {
          store_V_slice(cur, c - K_ITERS2);
        }
        if (c + 1 < FR) {
    #pragma unroll
          for (int th = 0; th < NT2_PV; ++th) vf[th] = vf_next[th];
        }
        __builtin_amdgcn_sched_barrier(0);
      }
    } else {
      if (has_next_k) store_K(prev);
      store_V(cur);
    }

    if (cur_live) {
    #pragma unroll
      for (int q_i = 0; q_i < 2; ++q_i)
    #pragma unroll
        for (int j = 0; j < NJ2; ++j) sacc_prev[q_i][j] = sacc_cur[q_i][j];
    }
    __syncthreads();
  }

  // ---- Epilogue: Softmax and PV for the last tile (ntiles - 1).
  const int last = ntiles - 1;
  if (last < wave_ntiles) {
    h8v pb[2][NT2_PV];
    do_softmax_masked(sacc_prev, last * KT2, pb);
    do_pv(last & 1, pb);
  }

    #pragma unroll
  for (int q_i = 0; q_i < 2; ++q_i) {
    const float ltot = qsum4(l[q_i]);
    if (!qlive[q_i]) continue;
    const float inv = 1.0f / (ltot + 1e-10f);
    __half* orow =
        out + (int64_t)(q0 + qtok[q_i]) * so_tok + (int64_t)head[q_i] * so_head;
    #pragma unroll
    for (int c = 0; c < FR; ++c) {
      const h4v oh = {
          (_Float16)(acc[q_i][c][0] * inv), (_Float16)(acc[q_i][c][1] * inv),
          (_Float16)(acc[q_i][c][2] * inv), (_Float16)(acc[q_i][c][3] * inv)};
      *(h4v*)(orow + 16 * c + 4 * gq) = oh;
    }
  }
  #endif  // OCTAVE_GFX950_STUB
}

// ===========================================================================
// Fused input rotation + fp16 cast for Q, K, V in one launch.
// 4 waves (256 threads) = 8 32-lane half-waves = 8 vectors per block. Each
// lane owns 8 contiguous dims (128-bit coalesced load/store); FWHT runs
// strictly inside the 32-lane half-wave (3 in-lane stages + 3 or 5 shuffles,
// zero ds_bpermute). Q, K, V occupy disjoint block ranges so every wave is
// uniform across the sign table and K/V layout.
// ===========================================================================
// Scaled Walsh-Hadamard transform of one vector held by a 32-lane half-wave,
// 8 contiguous dims per lane: over each 64-dim block (block_k) or over all
// 256 dims. r[i] holds the lane's dims 2 i and 2 i + 1.
__device__ __forceinline__ void wht(const float x[8], int l32, bool block_k,
                                    f2v r[4]) {
  // In-lane 8-pt FWHT using packed f32x2 ops.
  const f2v p0 = {x[0] + x[1], x[0] - x[1]};
  const f2v p1 = {x[2] + x[3], x[2] - x[3]};
  const f2v p2 = {x[4] + x[5], x[4] - x[5]};
  const f2v p3 = {x[6] + x[7], x[6] - x[7]};
  const f2v q0 = p0 + p1, q1 = p0 - p1;
  const f2v q2 = p2 + p3, q3 = p2 - p3;
  r[0] = q0 + q2;
  r[1] = q1 + q3;
  r[2] = q0 - q2;
  r[3] = q1 - q3;

  // Cross-lane butterflies within the 32-lane half-wave (64-pt: m = 1, 2, 4).
  #pragma unroll
  for (int m = 1; m <= 4; m <<= 1) {
    const bool hi = (l32 & m) != 0;
  #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const f2v o = {__shfl_xor(r[i][0], m), __shfl_xor(r[i][1], m)};
      r[i] = hi ? o - r[i] : r[i] + o;
    }
  }
  if (!block_k) {
  #pragma unroll
    for (int m = 8; m <= 16; m <<= 1) {
      const bool hi = (l32 & m) != 0;
  #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const f2v o = {__shfl_xor(r[i][0], m), __shfl_xor(r[i][1], m)};
        r[i] = hi ? o - r[i] : r[i] + o;
      }
    }
  }

  const float sc = block_k ? 0.125f : 0.0625f;
  const f2v sc2 = {sc, sc};
  #pragma unroll
  for (int i = 0; i < 4; ++i) r[i] *= sc2;
}

constexpr int ROT_NT = 256;
constexpr int ROT_VPB = ROT_NT / 32;

template <typename InT, bool K_BLOCKS>
__global__ __launch_bounds__(ROT_NT) void rotate_qkv_kernel(
    _Float16* __restrict__ q_out, _Float16* __restrict__ k_out,
    _Float16* __restrict__ v_out, const InT* __restrict__ q,
    const InT* __restrict__ k, const InT* __restrict__ v,
    const int* __restrict__ k_signs, const int* __restrict__ v_signs,
    int64_t n_q, int64_t n_kv, int hq, int hkv, int64_t blocks_q,
    int64_t blocks_kv, int64_t sq0, int64_t sq1, int64_t sk0, int64_t sk1,
    int64_t sv0, int64_t sv1, int64_t sqo0, int64_t sqo1, int64_t sko0,
    int64_t sko1, int64_t svo0, int64_t svo1) {
  #ifndef OCTAVE_GFX950_STUB
  const int tid = threadIdx.x;
  const int hw = tid >> 5, l32 = tid & 31;
  const int64_t bx = blockIdx.x;

  const InT* src_base;
  _Float16* dst_base;
  const int* signs;
  int64_t vec, n_lim, s0, s1, so0, so1;
  int h;
  bool blk_k;
  if (bx < blocks_q) {
    vec = bx * ROT_VPB + hw;
    n_lim = n_q;
    h = hq;
    src_base = q;
    dst_base = q_out;
    s0 = sq0;
    s1 = sq1;
    so0 = sqo0;
    so1 = sqo1;
    signs = k_signs;
    blk_k = K_BLOCKS;
  } else if (bx < blocks_q + blocks_kv) {
    vec = (bx - blocks_q) * ROT_VPB + hw;
    n_lim = n_kv;
    h = hkv;
    src_base = k;
    dst_base = k_out;
    s0 = sk0;
    s1 = sk1;
    so0 = sko0;
    so1 = sko1;
    signs = k_signs;
    blk_k = K_BLOCKS;
  } else {
    vec = (bx - blocks_q - blocks_kv) * ROT_VPB + hw;
    n_lim = n_kv;
    h = hkv;
    src_base = v;
    dst_base = v_out;
    s0 = sv0;
    s1 = sv1;
    so0 = svo0;
    so1 = svo1;
    signs = v_signs;
    blk_k = false;
  }
  if (vec >= n_lim) return;

  const uint32_t uvec = (uint32_t)vec, uh = (uint32_t)h;
  const int64_t tok = (int64_t)(uvec / uh);
  const int64_t head = (int64_t)(uvec - (uint32_t)tok * uh);
  const InT* src = src_base + tok * s0 + head * s1 + 8 * l32;
  _Float16* dst = dst_base + tok * so0 + head * so1 + 8 * l32;

  const bool vec16_in = ((reinterpret_cast<uintptr_t>(src_base) & 15) == 0) &&
                        ((s0 & 7) == 0) && ((s1 & 7) == 0);
  const bool vec16_out = ((reinterpret_cast<uintptr_t>(dst_base) & 15) == 0) &&
                         ((so0 & 7) == 0) && ((so1 & 7) == 0);

  float x[8];
  if (vec16_in) {
    const u4v raw = *(const u4v*)src;
    if constexpr (std::is_same_v<InT, _Float16>) {
      const h8v hf = __builtin_bit_cast(h8v, raw);
    #pragma unroll
      for (int i = 0; i < 8; ++i) x[i] = (float)hf[i];
    } else {
    #pragma unroll
      for (int i = 0; i < 4; ++i) {
        x[2 * i] = __builtin_bit_cast(float, raw[i] << 16);
        x[2 * i + 1] = __builtin_bit_cast(float, raw[i] & 0xFFFF0000u);
      }
    }
  } else {
    #pragma unroll
    for (int i = 0; i < 8; ++i) x[i] = (float)src[i];
  }

  const uint32_t sbyte = ((uint32_t)signs[l32 >> 2] >> (8 * (l32 & 3))) & 0xFFu;
    #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint32_t sbit = ((sbyte >> i) & 1u) << 31;
    x[i] = __builtin_bit_cast(float, __builtin_bit_cast(uint32_t, x[i]) ^ sbit);
  }

  f2v r[4];
  wht(x, l32, blk_k, r);

  const h8v out_v = {(_Float16)r[0][0], (_Float16)r[0][1], (_Float16)r[1][0],
                     (_Float16)r[1][1], (_Float16)r[2][0], (_Float16)r[2][1],
                     (_Float16)r[3][0], (_Float16)r[3][1]};
  if (vec16_out) {
    *(h8v*)dst = out_v;
  } else {
    #pragma unroll
    for (int i = 0; i < 8; ++i) dst[i] = out_v[i];
  }
  #endif  // OCTAVE_GFX950_STUB
}

// Inverse of the V rotation for the prefill output: fp16 rotated o ->
// out = signs * WHT(o) / 16 in out's dtype and strides, one vector per
// 32-lane half-wave.
template <typename OutT>
__global__ __launch_bounds__(ROT_NT) void rotate_out_kernel(
    OutT* __restrict__ out, const _Float16* __restrict__ o,
    const int* __restrict__ signs, int64_t n, int h, int64_t so0, int64_t so1,
    int64_t si0, int64_t si1) {
  #ifndef OCTAVE_GFX950_STUB
  const int l32 = threadIdx.x & 31;
  const int64_t vec = (int64_t)blockIdx.x * ROT_VPB + (threadIdx.x >> 5);
  if (vec >= n) return;
  const int64_t tok = vec / h, head = vec % h;
  const h8v in = *(const h8v*)(o + tok * si0 + head * si1 + 8 * l32);
  float x[8];
    #pragma unroll
  for (int i = 0; i < 8; ++i) x[i] = (float)in[i];
  f2v r[4];
  wht(x, l32, false, r);
  const uint32_t sbyte = ((uint32_t)signs[l32 >> 2] >> (8 * (l32 & 3))) & 0xFFu;
  OutT* dst = out + tok * so0 + head * so1 + 8 * l32;
    #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float y = r[i >> 1][i & 1];
    dst[i] = (OutT)((sbyte >> i) & 1u ? -y : y);
  }
  #endif  // OCTAVE_GFX950_STUB
}

}  // namespace octave_gfx950

// Called by octave_prefill (octave_prefill_rdna3.cu) on gfx950;
// same arguments, already validated there.
void octave_prefill_gfx950(torch::Tensor out, torch::Tensor q, torch::Tensor k,
                           torch::Tensor v, torch::Tensor cache,
                           torch::Tensor block_table,
                           torch::Tensor cu_seqlens_q, torch::Tensor seq_lens,
                           int64_t max_query_len, double sm_scale, int64_t fmt,
                           float* ws, int num_splits) {
  using namespace octave_gfx950;
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  const int num_seqs = seq_lens.size(0);
  const int hq = q.size(1), hkv = cache.size(1);
  const int hpk = hq / hkv;
  const int block_size = cache.size(2);
  const int max_blocks = block_table.size(1);
  const int total_q = q.size(0);
  const int rowtiles = (int)((max_query_len * hpk + QB1 - 1) / QB1);

  dim3 grid1(num_seqs, hkv, rowtiles * num_splits);
  #define PREFIX(B, KC)                                                     \
    prefix_attn<B, KC><<<grid1, NT1, 0, stream>>>(                          \
        (const __half*)q.data_ptr(), cache.data_ptr<uint8_t>(),             \
        block_table.data_ptr<int>(), cu_seqlens_q.data_ptr<int>(),          \
        seq_lens.data_ptr<int>(), ws, (float)sm_scale, hq, hkv, block_size, \
        max_blocks, num_splits, total_q, q.stride(0), q.stride(1),          \
        cache.stride(0), cache.stride(1), cache.stride(2))
  if (fmt == 4)
    PREFIX(4, false);
  else if (fmt == 3)
    PREFIX(3, false);
  else
    PREFIX(3, true);
  #undef PREFIX
  const int rowtiles2 = (int)((max_query_len * hpk + QB2 - 1) / QB2);
  dim3 grid2(hkv * rowtiles2, num_seqs);
  chunk_attn<<<grid2, NT2, 0, stream>>>(
      (__half*)out.data_ptr(), ws, (const __half*)q.data_ptr(),
      (const __half*)k.data_ptr(), (const __half*)v.data_ptr(),
      cu_seqlens_q.data_ptr<int>(), seq_lens.data_ptr<int>(), hq, hkv,
      max_blocks * block_size, (float)sm_scale, num_splits, total_q,
      q.stride(0), q.stride(1), k.stride(0), k.stride(1), v.stride(0),
      v.stride(1), out.stride(0), out.stride(1));
}

void octave_rotate_qkv(torch::Tensor q_out, torch::Tensor k_out,
                       torch::Tensor v_out, torch::Tensor q, torch::Tensor k,
                       torch::Tensor v, torch::Tensor k_signs,
                       torch::Tensor v_signs, bool k_layout) {
  using namespace octave_gfx950;
  static const bool is_950 = octave::is_gfx950_arch(
      at::cuda::getCurrentDeviceProperties()->gcnArchName);
  TORCH_CHECK(is_950, "octave_rotate_qkv: gfx950 only");
  TORCH_CHECK(q.dim() == 3 && k.dim() == 3 && v.dim() == 3 &&
                  q_out.dim() == 3 && k_out.dim() == 3 && v_out.dim() == 3,
              "octave_rotate_qkv: tensors must be 3D [T, H, 256]");
  const int64_t T = q.size(0);
  TORCH_CHECK(k.size(0) == T && v.size(0) == T && q_out.sizes() == q.sizes() &&
                  k_out.sizes() == k.sizes() && v_out.sizes() == v.sizes() &&
                  k.size(1) == v.size(1),
              "octave_rotate_qkv: shape mismatch");
  TORCH_CHECK(q.size(2) == D && k.size(2) == D && v.size(2) == D &&
                  q.stride(2) == 1 && k.stride(2) == 1 && v.stride(2) == 1 &&
                  q_out.stride(2) == 1 && k_out.stride(2) == 1 &&
                  v_out.stride(2) == 1,
              "octave_rotate_qkv: head_size must be 256 with contiguous last "
              "dim");
  TORCH_CHECK((q.dtype() == at::kHalf || q.dtype() == at::kBFloat16) &&
                  k.dtype() == q.dtype() && v.dtype() == q.dtype(),
              "octave_rotate_qkv: q, k, v must share dtype fp16 or bf16");
  TORCH_CHECK(q_out.dtype() == at::kHalf && k_out.dtype() == at::kHalf &&
                  v_out.dtype() == at::kHalf,
              "octave_rotate_qkv: outputs must be fp16");
  TORCH_CHECK(k_signs.dtype() == at::kInt && k_signs.is_contiguous() &&
                  k_signs.numel() >= D / 32 && v_signs.dtype() == at::kInt &&
                  v_signs.is_contiguous() && v_signs.numel() >= D / 32,
              "octave_rotate_qkv: signs must be contiguous int32[8]");
  const int hq = (int)q.size(1), hkv = (int)k.size(1);
  const int64_t n_q = T * hq, n_kv = T * hkv;
  TORCH_CHECK(n_q <= UINT32_MAX && n_kv <= UINT32_MAX,
              "octave_rotate_qkv: tensor too large");
  if (n_q == 0 && n_kv == 0) return;

  const at::cuda::OptionalCUDAGuard guard(device_of(q));
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  const int64_t blocks_q = (n_q + ROT_VPB - 1) / ROT_VPB;
  const int64_t blocks_kv = (n_kv + ROT_VPB - 1) / ROT_VPB;
  dim3 grid((unsigned int)(blocks_q + 2 * blocks_kv));

  #define LAUNCH_ROT(T_IN, KB)                                                \
    rotate_qkv_kernel<T_IN, KB><<<grid, ROT_NT, 0, stream>>>(                 \
        (_Float16*)q_out.data_ptr(), (_Float16*)k_out.data_ptr(),             \
        (_Float16*)v_out.data_ptr(), (const T_IN*)q.data_ptr(),               \
        (const T_IN*)k.data_ptr(), (const T_IN*)v.data_ptr(),                 \
        k_signs.data_ptr<int>(), v_signs.data_ptr<int>(), n_q, n_kv, hq, hkv, \
        blocks_q, blocks_kv, q.stride(0), q.stride(1), k.stride(0),           \
        k.stride(1), v.stride(0), v.stride(1), q_out.stride(0),               \
        q_out.stride(1), k_out.stride(0), k_out.stride(1), v_out.stride(0),   \
        v_out.stride(1))
  const bool bf = q.dtype() == at::kBFloat16;
  if (k_layout) {
    if (bf)
      LAUNCH_ROT(__hip_bfloat16, true);
    else
      LAUNCH_ROT(_Float16, true);
  } else {
    if (bf)
      LAUNCH_ROT(__hip_bfloat16, false);
    else
      LAUNCH_ROT(_Float16, false);
  }
  #undef LAUNCH_ROT
}

void octave_rotate_out(torch::Tensor out, torch::Tensor o,
                       torch::Tensor v_signs) {
  using namespace octave_gfx950;
  TORCH_CHECK(octave::is_gfx950_arch(
                  at::cuda::getCurrentDeviceProperties()->gcnArchName),
              "octave_rotate_out: gfx950 only");
  TORCH_CHECK(
      o.dtype() == at::kHalf && o.dim() == 3 && o.size(2) == D &&
          o.stride(2) == 1 && o.stride(1) % 8 == 0 && o.stride(0) % 8 == 0 &&
          out.sizes() == o.sizes() && out.stride(2) == 1 &&
          (out.dtype() == at::kHalf || out.dtype() == at::kBFloat16),
      "octave_rotate_out: o fp16 [T, H, 256], out fp16/bf16 same shape");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(o.data_ptr()) % 16 == 0,
              "octave_rotate_out: o must be 16-byte aligned");
  TORCH_CHECK(v_signs.dtype() == at::kInt && v_signs.is_contiguous() &&
              v_signs.numel() >= D / 32);
  const int64_t n = o.size(0) * o.size(1);
  if (n == 0) return;
  const at::cuda::OptionalCUDAGuard guard(device_of(o));
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  const dim3 grid((unsigned int)((n + ROT_VPB - 1) / ROT_VPB));
  #define LAUNCH_OUT(T)                                            \
    rotate_out_kernel<T><<<grid, ROT_NT, 0, stream>>>(             \
        (T*)out.data_ptr(), (const _Float16*)o.data_ptr(),         \
        v_signs.data_ptr<int>(), n, (int)o.size(1), out.stride(0), \
        out.stride(1), o.stride(0), o.stride(1))
  if (out.dtype() == at::kBFloat16)
    LAUNCH_OUT(__hip_bfloat16);
  else
    LAUNCH_OUT(_Float16);
  #undef LAUNCH_OUT
}

#endif  // USE_ROCM
