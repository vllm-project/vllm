// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// W4A16 MoE (group 32, optional zero points) on CDNA3 (gfx942) with MFMA
// 16x16x16 f16 on wave64: a decode kernel that expands the nibbles straight
// into MFMA fragments, and an LDS-tiled GEMM for prefill. Both read one packed
// layout (w4_cdna_pack):
//
//   wd [E, N/16, K/128, 4, 16] x uint4: for 16 columns and 4 consecutive
//      32-k groups, lane 16 * g + c holds the 32 nibbles of column c in group
//      g, word j covering k = 8j..8j+7 with nibble p at k = 2p (p < 4) or
//      2(p - 4) + 1, so (x >> 4i) & 0x000F000F is the pair k = 8j + 2i, +1.
//   sz [E, N/16, K/128, 4, 16] x uint32: fp16 scale (low half) and
//      fp16(1024 + zero) (high half) of the same column and group.
//
// A nibble q becomes fp16(1024 + q) by OR-ing 0x6400, so
// w = (fp16(1024 + q) - fp16(1024 + z)) * s is exact up to the final multiply.
//
// With ACT the GEMM is gate_up and its columns come interleaved in 16-column
// tiles (gate tile m, then up tile m): the epilogue writes silu(gate) * up,
// [rows, N / 2], so the down GEMM reads the activation directly.

#include <cstdint>

#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>
#include <torch/headeronly/util/Exception.h>

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include "torch_utils.h"

#if defined(__HIPCC__) && defined(__gfx942__)
  #define __HIP__CDNA3__
#endif

namespace w4_cdna {

using v4f16 = _Float16 __attribute__((ext_vector_type(4)));
using v8f16 = _Float16 __attribute__((ext_vector_type(8)));
using v4f32 = float __attribute__((ext_vector_type(4)));

// Pair k = 8j + 2i, 8j + 2i + 1 of word x, dequantized.
__forceinline__ __device__ half2 deq_pair(uint32_t x, int i, half2 z2,
                                          half2 s2) {
  const uint32_t h = ((x >> (4 * i)) & 0x000F000Fu) | 0x64006400u;
  return __hmul2(__hsub2(__builtin_bit_cast(half2, h), z2), s2);
}

__forceinline__ __device__ half silu_mul(half g, half u) {
  const float gf = __half2float(g);
  return __float2half_rn(
      __half2float(__float2half_rn(gf / (1.0f + __expf(-gf)))) *
      __half2float(u));
}

// CDNA3 adds packed fp16 in L2 (global_atomic_pk_add_f16), no CAS loop.
__forceinline__ __device__ void atomic_add_pk4_f16(half* addr, half2 v01,
                                                   half2 v23) {
  unsafeAtomicAdd(reinterpret_cast<__half2*>(addr), v01);
  unsafeAtomicAdd(reinterpret_cast<__half2*>(addr) + 1, v23);
}

// out[0..3] = silu(g) * u, with g and u rounded to fp16 first as the
// unfused GEMM output would be.
__forceinline__ __device__ void store_act4(half* out, const float* g,
                                           const float* u) {
  uint2 o;
  half* h = reinterpret_cast<half*>(&o);
#pragma unroll
  for (int x = 0; x < 4; ++x)
    h[x] = silu_mul(__float2half_rn(g[x]), __float2half_rn(u[x]));
  *reinterpret_cast<uint2*>(out) = o;
}

#if defined(__HIP__CDNA3__) || !defined(__HIP_DEVICE_COMPILE__)

// Decode: BR rows per routing block (1 = one (token, expert) pair per block,
// no moe_align needed; 16 = moe_align_block_size(16) blocks). Each wave owns
// CT 16-column tiles; lane l works on group l / 16 of every 128-k step with
// all 32 of its k (the MFMA k slots are a permutation of the 128 k, the same
// for A and B). U steps of weights and A are loaded before they are used.
// KS > 1 splits K over the block's KS waves (W == KS), which share the tiles
// and are summed through LDS: more loads in flight when there are few rows.
template <int BR, int CT, int W, int U, bool ACT, int KS = 1>
__global__ void __launch_bounds__(W * 64)
    dec_kernel(const half* __restrict__ a, half* __restrict__ c,
               const uint4* __restrict__ wd, const uint32_t* __restrict__ sz,
               const float* __restrict__ topk_weights,
               const int32_t* __restrict__ sorted_token_ids,
               const int32_t* __restrict__ expert_ids,
               const int32_t* __restrict__ num_tokens_post_padded,
               int num_valid, int size_n, int size_k, int a_div,
               int output_topk) {
  const int lane = threadIdx.x & 63;
  const int wave = threadIdx.x >> 6;
  const int lane_lo = lane & 15;
  const int lane_hi = lane >> 4;
  const int m_tile = blockIdx.y;
  // The three index loads go out together; the weight and A loads wait on
  // them, so chaining them would add two memory latencies to every block.
  const int num_post_pad = num_tokens_post_padded[0];
  const int e = expert_ids[m_tile];
  const int tok_a =
      lane_lo < BR ? sorted_token_ids[m_tile * BR + lane_lo] : num_valid;
  if (m_tile * BR >= num_post_pad || e < 0) return;
  static_assert(KS == 1 || KS == W);
  const int t0 = (KS > 1 ? blockIdx.x : blockIdx.x * W + wave) * CT;
  const int tiles = size_n / 16;
  if (t0 >= tiles) return;

  static_assert(!ACT || CT % 2 == 0, "ACT pairs gate and up tiles");
  // A is loaded unconditionally (row 0 for padding lanes, zeroed after the
  // load): a branch per load would drain the weight loads in flight.
  const bool a_ok = tok_a < num_valid;
  const half* a_row =
      a + (a_ok ? (int64_t)(tok_a / a_div) * size_k : 0) + lane_hi * 32;
  const int steps = size_k / 128;
  const int64_t e_off = (int64_t)e * tiles * steps * 64 + lane;
  const uint4* w_e = wd + e_off;
  const uint32_t* s_e = sz + e_off;

  v4f32 acc[CT];
  #pragma unroll
  for (int j = 0; j < CT; ++j)
  #pragma unroll
    for (int r = 0; r < 4; ++r) acc[j][r] = 0.0f;

  const int st_begin = KS > 1 ? wave * (steps / KS) : 0;
  const int st_end = st_begin + steps / KS;
  for (int st0 = st_begin; st0 < st_end; st0 += U) {
    uint4 q[U][CT];
    uint32_t qs[U][CT];
  #pragma unroll
    for (int u = 0; u < U; ++u)
  #pragma unroll
      for (int j = 0; j < CT; ++j) {
        const int64_t o = ((int64_t)(t0 + j) * steps + st0 + u) * 64;
        const bool ok = t0 + j < tiles;
        q[u][j] = ok ? w_e[o] : make_uint4(0, 0, 0, 0);
        qs[u][j] = ok ? s_e[o] : 0u;
      }
    uint4 qa[U][4];
  #pragma unroll
    for (int u = 0; u < U; ++u)
  #pragma unroll
      for (int i = 0; i < 4; ++i)
        qa[u][i] =
            *reinterpret_cast<const uint4*>(a_row + (st0 + u) * 128 + i * 8);
  #pragma unroll
    for (int u = 0; u < U; ++u) {
      v8f16 ra[4];
  #pragma unroll
      for (int i = 0; i < 4; ++i)
        ra[i] = a_ok ? __builtin_bit_cast(v8f16, qa[u][i]) : v8f16{};
  #pragma unroll
      for (int j = 0; j < CT; ++j) {
        const half2 s2 = __half2half2(
            __builtin_bit_cast(half, (unsigned short)(qs[u][j] & 0xffffu)));
        const half2 z2 = __half2half2(
            __builtin_bit_cast(half, (unsigned short)(qs[u][j] >> 16)));
        const uint32_t words[4] = {q[u][j].x, q[u][j].y, q[u][j].z, q[u][j].w};
  #pragma unroll
        for (int k4 = 0; k4 < 8; ++k4) {
          const uint32_t x = words[k4 >> 1];
          const int i0 = (k4 & 1) * 2;
          const half2 h01 = deq_pair(x, i0, z2, s2);
          const half2 h23 = deq_pair(x, i0 + 1, z2, s2);
          const v4f16 b4 = __builtin_bit_cast(
              v4f16, make_uint2(__builtin_bit_cast(uint32_t, h01),
                                __builtin_bit_cast(uint32_t, h23)));
          const v4f16 a4 = (k4 & 1) ? ra[k4 >> 1].hi : ra[k4 >> 1].lo;
          acc[j] =
              __builtin_amdgcn_mfma_f32_16x16x16f16(a4, b4, acc[j], 0, 0, 0);
        }
      }
    }
  }

  if constexpr (KS > 1) {
    __shared__ v4f32 red[KS - 1][CT][64];
    if (wave > 0)
  #pragma unroll
      for (int j = 0; j < CT; ++j) red[wave - 1][j][lane] = acc[j];
    __syncthreads();
    if (wave > 0) return;
  #pragma unroll
    for (int w = 0; w < KS - 1; ++w)
  #pragma unroll
      for (int j = 0; j < CT; ++j) acc[j] += red[w][j][lane];
  }

  // C[4 * (l / 16) + r][l % 16] -> lane l writes row l / 4, columns
  // 4 * (l % 4) + 0..3.
  const int orow = lane >> 2;
  const int ocol = (lane & 3) * 4;
  const int tok = __shfl(tok_a, orow);
  float tw = 1.0f;
  if (topk_weights != nullptr && tok < num_valid) tw = topk_weights[tok];
  float v[CT][4];
  #pragma unroll
  for (int j = 0; j < CT; ++j)
  #pragma unroll
    for (int qq = 0; qq < 4; ++qq) {
      const int src = (orow >> 2) * 16 + ocol + qq;
      float t[4];
  #pragma unroll
      for (int r = 0; r < 4; ++r) t[r] = __shfl(acc[j][r], src);
      const int sel = orow & 3;
      v[j][qq] = sel == 0 ? t[0] : sel == 1 ? t[1] : sel == 2 ? t[2] : t[3];
    }
  if (tok >= num_valid) return;
  if constexpr (ACT) {
    const int n_out = size_n / 2;
  #pragma unroll
    for (int m = 0; m < CT / 2; ++m) {
      if (t0 + 2 * m >= tiles) continue;
      store_act4(c + (int64_t)tok * n_out + (t0 / 2 + m) * 16 + ocol, v[2 * m],
                 v[2 * m + 1]);
    }
    return;
  }
  #pragma unroll
  for (int j = 0; j < CT; ++j) {
    const int n = (t0 + j) * 16 + ocol;
    if (t0 + j >= tiles) continue;
    const half2 v01 = __floats2half2_rn(v[j][0] * tw, v[j][1] * tw);
    const half2 v23 = __floats2half2_rn(v[j][2] * tw, v[j][3] * tw);
    if (output_topk > 0) {
      atomic_add_pk4_f16(c + (int64_t)(tok / output_topk) * size_n + n, v01,
                         v23);
    } else {
      uint2 o;
      o.x = __builtin_bit_cast(uint32_t, v01);
      o.y = __builtin_bit_cast(uint32_t, v23);
      *reinterpret_cast<uint2*>(c + (int64_t)tok * size_n + n) = o;
    }
  }
}

// Prefill: C[out_row, n] (+)= sum_k A[a_row, k] * W_e[k, n] for one BM-token
// block of moe_align_block_size output and BN columns. WM x WN waves, each
// owning a (BM/WM) x (BN/WN) patch of 16x16 MFMA tiles; one 32-k group per
// LDS stage, A and B double-buffered in LDS with a register prefetch.
template <int BM, int BN, int WM, int WN, bool ACT>
__global__ void __launch_bounds__(WM * WN * 64)
    gemm_kernel(const half* __restrict__ a, half* __restrict__ c,
                const uint4* __restrict__ wd, const uint32_t* __restrict__ sz,
                const float* __restrict__ topk_weights,
                const int32_t* __restrict__ sorted_token_ids,
                const int32_t* __restrict__ expert_ids,
                const int32_t* __restrict__ num_tokens_post_padded,
                int num_valid, int size_n, int size_k, int a_div,
                int output_topk) {
  constexpr int NT = WM * WN * 64;
  constexpr int TM = BM / WM / 16;
  constexpr int TN = BN / WN / 16;
  constexpr int KS = 32;
  constexpr int KP = KS + 8;
  constexpr int CP = BN + 4;
  constexpr int P = NT / BN;   // threads per weight column
  constexpr int WPER = 4 / P;  // code words per thread
  static_assert(NT % BN == 0 && (P == 1 || P == 2 || P == 4));
  static_assert(BN % 32 == 0);

  const int t = threadIdx.x;
  const int wave = t >> 6;
  const int lane = t & 63;
  const int lane_lo = lane & 15;
  const int lane_hi = lane >> 4;
  const int wm = wave % WM;
  const int wn = wave / WM;

  const int m_tile = blockIdx.y;
  const int m_base = m_tile * BM;
  const int n_base = blockIdx.x * BN;
  if (m_base >= num_tokens_post_padded[0]) return;
  const int e = expert_ids[m_tile];
  if (e < 0) return;

  const int stages = size_k / KS;
  const int steps = size_k / 128;
  const int tiles = size_n / 16;
  const int64_t e_off = (int64_t)e * tiles * steps * 64;

  constexpr int AB_BYTES = 2 * (BM + BN) * KP * 2;
  constexpr int WS = [] {
    int ws = WM;
    while (ws > 1 && ws * 16 * CP * 4 > AB_BYTES) ws /= 2;
    return ws;
  }();
  constexpr int C_BYTES = WS * 16 * CP * 4;
  constexpr int SMEM = AB_BYTES > C_BYTES ? AB_BYTES : C_BYTES;
  static_assert(SMEM + BM * 4 <= 65536, "LDS budget");
  __shared__ __attribute__((aligned(16))) char smem[SMEM];
  half(*sa)[BM * KP] = reinterpret_cast<half(*)[BM * KP]>(smem);
  half(*sb)[BN * KP] =
      reinterpret_cast<half(*)[BN * KP]>(smem + 2 * BM * KP * 2);
  __shared__ int32_t s_tok[BM];

  for (int i = t; i < BM; i += NT) s_tok[i] = sorted_token_ids[m_base + i];
  __syncthreads();

  constexpr int A_ROW_CHUNKS = KS / 8;
  constexpr int A_CHUNKS = BM * A_ROW_CHUNKS;
  constexpr int A_PER_T = (A_CHUNKS + NT - 1) / NT;
  const half* a_src[A_PER_T];
  int a_dst[A_PER_T];
  #pragma unroll
  for (int i = 0; i < A_PER_T; ++i) {
    const int idx = t + i * NT;
    const int row = idx / A_ROW_CHUNKS;
    const int col = (idx % A_ROW_CHUNKS) * 8;
    a_src[i] = nullptr;
    a_dst[i] = -1;
    if (idx < A_CHUNKS) {
      a_dst[i] = row * KP + col;
      const int tok = s_tok[row];
      if (tok < num_valid) a_src[i] = a + (int64_t)(tok / a_div) * size_k + col;
    }
  }

  const int bcol = t % BN;
  const int bpart = t / BN;
  const int n_glob = n_base + bcol;
  const bool bvalid = n_glob < size_n;

  uint4 ra[A_PER_T];
  uint32_t rw[WPER];
  uint32_t rs;

  auto gload = [&](int st) {
  #pragma unroll
    for (int i = 0; i < A_PER_T; ++i) {
      ra[i] = make_uint4(0, 0, 0, 0);
      if (a_src[i]) ra[i] = *reinterpret_cast<const uint4*>(a_src[i] + st * KS);
    }
    if (bvalid) {
      const int64_t o = e_off +
                        ((int64_t)(n_glob >> 4) * steps + (st >> 2)) * 64 +
                        (st & 3) * 16 + (n_glob & 15);
      const uint32_t* wq = reinterpret_cast<const uint32_t*>(wd + o);
  #pragma unroll
      for (int i = 0; i < WPER; ++i) rw[i] = wq[bpart * WPER + i];
      rs = sz[o];
    } else {
  #pragma unroll
      for (int i = 0; i < WPER; ++i) rw[i] = 0;
      rs = 0;
    }
  };
  auto lstore = [&](int buf) {
  #pragma unroll
    for (int i = 0; i < A_PER_T; ++i)
      if (a_dst[i] >= 0) *reinterpret_cast<uint4*>(&sa[buf][a_dst[i]]) = ra[i];
    const half2 s2 =
        __half2half2(__builtin_bit_cast(half, (unsigned short)(rs & 0xffffu)));
    const half2 z2 =
        __half2half2(__builtin_bit_cast(half, (unsigned short)(rs >> 16)));
  #pragma unroll
    for (int w = 0; w < WPER; ++w) {
      uint32_t o[4];
  #pragma unroll
      for (int i = 0; i < 4; ++i)
        o[i] = __builtin_bit_cast(uint32_t, deq_pair(rw[w], i, z2, s2));
      *reinterpret_cast<uint4*>(&sb[buf][bcol * KP + (bpart * WPER + w) * 8]) =
          make_uint4(o[0], o[1], o[2], o[3]);
    }
  };

  v4f32 acc[TM][TN];
  #pragma unroll
  for (int i = 0; i < TM; ++i)
  #pragma unroll
    for (int j = 0; j < TN; ++j)
  #pragma unroll
      for (int r = 0; r < 4; ++r) acc[i][j][r] = 0.0f;

  gload(0);
  lstore(0);
  __syncthreads();
  for (int st = 0; st < stages; ++st) {
    const int buf = st & 1;
    if (st + 1 < stages) gload(st + 1);
    v8f16 af[TM], bf[TN];
  #pragma unroll
    for (int i = 0; i < TM; ++i)
      af[i] = *reinterpret_cast<const v8f16*>(
          &sa[buf][((wm * TM + i) * 16 + lane_lo) * KP + lane_hi * 8]);
  #pragma unroll
    for (int j = 0; j < TN; ++j)
      bf[j] = *reinterpret_cast<const v8f16*>(
          &sb[buf][((wn * TN + j) * 16 + lane_lo) * KP + lane_hi * 8]);
  #pragma unroll
    for (int h = 0; h < 2; ++h)
  #pragma unroll
      for (int i = 0; i < TM; ++i)
  #pragma unroll
        for (int j = 0; j < TN; ++j) {
          const v4f16 a4 = h ? af[i].hi : af[i].lo;
          const v4f16 b4 = h ? bf[j].hi : bf[j].lo;
          acc[i][j] =
              __builtin_amdgcn_mfma_f32_16x16x16f16(a4, b4, acc[i][j], 0, 0, 0);
        }
    if (st + 1 < stages) lstore(buf ^ 1);
    __syncthreads();
  }

  float* sc = reinterpret_cast<float*>(smem);
  constexpr int SLICE = WS * 16 * BN / 4;
  #pragma unroll
  for (int sl = 0; sl < TM * (WM / WS); ++sl) {
    const int i = sl / (WM / WS);
    const int wg = sl % (WM / WS);
    if (sl > 0) __syncthreads();
    if (wm / WS == wg) {
  #pragma unroll
      for (int j = 0; j < TN; ++j) {
        const int col = (wn * TN + j) * 16 + lane_lo;
  #pragma unroll
        for (int r = 0; r < 4; ++r)
          sc[((wm % WS) * 16 + lane_hi * 4 + r) * CP + col] = acc[i][j][r];
      }
    }
    __syncthreads();
    if constexpr (ACT) {
      // Gate column group cg of tile pair p; its up columns are 16 further.
      const int n_out = size_n / 2;
      for (int idx = t; idx < SLICE / 2; idx += NT) {
        const int lr = idx / (BN / 8);
        const int cg = idx % (BN / 8);
        const int col = (cg / 4) * 32 + (cg % 4) * 4;
        const int row = ((wg * WS + (lr >> 4)) * TM + i) * 16 + (lr & 15);
        const int tok = s_tok[row];
        if (tok >= num_valid || n_base + col >= size_n) continue;
        store_act4(c + (int64_t)tok * n_out + n_base / 2 + (cg / 4) * 16 +
                       (cg % 4) * 4,
                   &sc[lr * CP + col], &sc[lr * CP + col + 16]);
      }
      continue;
    }
    for (int idx = t; idx < SLICE; idx += NT) {
      const int lr = idx / (BN / 4);
      const int col = (idx % (BN / 4)) * 4;
      const int row = ((wg * WS + (lr >> 4)) * TM + i) * 16 + (lr & 15);
      const int tok = s_tok[row];
      if (tok >= num_valid || n_base + col >= size_n) continue;
      const float* v = &sc[lr * CP + col];
      float tw = 1.0f;
      if (topk_weights != nullptr) tw = topk_weights[tok];
      const half2 v01 = __floats2half2_rn(v[0] * tw, v[1] * tw);
      const half2 v23 = __floats2half2_rn(v[2] * tw, v[3] * tw);
      if (output_topk > 0) {
        atomic_add_pk4_f16(
            c + (int64_t)(tok / output_topk) * size_n + n_base + col, v01, v23);
      } else {
        uint2 o;
        o.x = __builtin_bit_cast(uint32_t, v01);
        o.y = __builtin_bit_cast(uint32_t, v23);
        *reinterpret_cast<uint2*>(c + (int64_t)tok * size_n + n_base + col) = o;
      }
    }
  }
}

#else  // non-CDNA3: empty stubs for symbol parity

template <int BR, int CT, int W, int U, bool ACT, int KS = 1>
__global__ void dec_kernel(const half*, half*, const uint4*, const uint32_t*,
                           const float*, const int32_t*, const int32_t*,
                           const int32_t*, int, int, int, int, int) {}

template <int BM, int BN, int WM, int WN, bool ACT>
__global__ void gemm_kernel(const half*, half*, const uint4*, const uint32_t*,
                            const float*, const int32_t*, const int32_t*,
                            const int32_t*, int, int, int, int, int) {}

#endif  // __HIP__CDNA3__ || !__HIP_DEVICE_COMPILE__

}  // namespace w4_cdna

// a: [rows, K], wd/sz from w4_cdna_pack viewed as [E, K/32, 4, N] /
// [E, K/32, N]; c: [rows, N], or [rows, N / 2] silu(gate) * up with act (wd
// packed with interleave=True). block_size_m 1 or 16 runs the decode kernel,
// 32/64/128 the LDS-tiled GEMM.
void moe_w4_gemm_cdna(torch::stable::Tensor a, torch::stable::Tensor c,
                      torch::stable::Tensor wd, torch::stable::Tensor sz,
                      torch::stable::Tensor topk_weights,
                      torch::stable::Tensor sorted_token_ids,
                      torch::stable::Tensor expert_ids,
                      torch::stable::Tensor num_tokens_post_padded,
                      int64_t a_div, int64_t output_topk, int64_t block_size_m,
                      bool act) {
  STD_TORCH_CHECK(a.scalar_type() == torch::headeronly::ScalarType::Half &&
                      c.scalar_type() == torch::headeronly::ScalarType::Half,
                  "W4A16 CDNA MoE runs in float16");
  STD_TORCH_CHECK(
      a.dim() == 2 && a.is_contiguous() && c.dim() == 2 && c.is_contiguous(),
      "a and c must be contiguous 2D");
  STD_TORCH_CHECK(wd.dim() == 4 && wd.size(2) == 4 && wd.is_contiguous() &&
                      wd.scalar_type() == torch::headeronly::ScalarType::Int,
                  "wd must be the packed layout viewed as [E, K/32, 4, N]");
  STD_TORCH_CHECK(sz.dim() == 3 && sz.is_contiguous() &&
                      sz.scalar_type() == torch::headeronly::ScalarType::Int,
                  "sz must be the packed scales viewed as [E, K/32, N]");
  const int size_k = (int)wd.size(1) * 32;
  const int size_n = (int)wd.size(3);
  STD_TORCH_CHECK(a.size(1) == size_k &&
                      c.size(1) == (act ? size_n / 2 : size_n) &&
                      size_k % 512 == 0 && size_n % (act ? 32 : 16) == 0,
                  "unsupported shape for the packed layout");
  STD_TORCH_CHECK(!act || output_topk == 0, "act writes one row per pair");
  const int num_valid = (int)(a.size(0) * a_div);
  const int num_m_tiles = (int)(sorted_token_ids.size(0) / block_size_m);
  if (num_m_tiles == 0) return;
  const float* tw =
      topk_weights.numel() > 0 ? topk_weights.const_data_ptr<float>() : nullptr;
  const torch::stable::accelerator::DeviceGuard device_guard(
      a.get_device_index());
  auto stream = get_current_cuda_stream(a.get_device_index());
  const uint4* wp = (const uint4*)wd.const_data_ptr<int32_t>();
  const uint32_t* sp = (const uint32_t*)sz.const_data_ptr<int32_t>();

#define W4_ARGS                                                             \
  (const half*)a.const_data_ptr(), (half*)c.mutable_data_ptr(), wp, sp, tw, \
      sorted_token_ids.const_data_ptr<int32_t>(),                           \
      expert_ids.const_data_ptr<int32_t>(),                                 \
      num_tokens_post_padded.const_data_ptr<int32_t>(), num_valid, size_n,  \
      size_k, (int)a_div, (int)output_topk
#define W4_DEC(BR, CT, W, U)                                          \
  if (block_size_m == BR) {                                           \
    constexpr int CTA = CT < 2 ? 2 : CT;                              \
    if (act)                                                          \
      hipLaunchKernelGGL(                                             \
          (w4_cdna::dec_kernel<BR, CTA, W, U, true>),                 \
          dim3((size_n / 16 + CTA * W - 1) / (CTA * W), num_m_tiles), \
          dim3(W * 64), 0, stream, W4_ARGS);                          \
    else                                                              \
      hipLaunchKernelGGL(                                             \
          (w4_cdna::dec_kernel<BR, CT, W, U, false>),                 \
          dim3((size_n / 16 + CT * W - 1) / (CT * W), num_m_tiles),   \
          dim3(W * 64), 0, stream, W4_ARGS);                          \
    return;                                                           \
  }
#define W4_GEMM(BMV, BN, WM, WN)                                               \
  if (block_size_m == BMV) {                                                   \
    const dim3 grid((size_n + BN - 1) / BN, num_m_tiles);                      \
    if (act)                                                                   \
      hipLaunchKernelGGL((w4_cdna::gemm_kernel<BMV, BN, WM, WN, true>), grid,  \
                         dim3(WM * WN * 64), 0, stream, W4_ARGS);              \
    else                                                                       \
      hipLaunchKernelGGL((w4_cdna::gemm_kernel<BMV, BN, WM, WN, false>), grid, \
                         dim3(WM * WN * 64), 0, stream, W4_ARGS);              \
    return;                                                                    \
  }
  // One pair per block: K split over 4 waves, U = the steps of each wave.
#define W4_DEC_KS(CT, U)                                                   \
  {                                                                        \
    constexpr int CTA = CT < 2 ? 2 : CT;                                   \
    if (act)                                                               \
      hipLaunchKernelGGL((w4_cdna::dec_kernel<1, CTA, 4, U, true, 4>),     \
                         dim3((size_n / 16 + CTA - 1) / CTA, num_m_tiles), \
                         dim3(256), 0, stream, W4_ARGS);                   \
    else                                                                   \
      hipLaunchKernelGGL((w4_cdna::dec_kernel<1, CT, 4, U, false, 4>),     \
                         dim3((size_n / 16 + CT - 1) / CT, num_m_tiles),   \
                         dim3(256), 0, stream, W4_ARGS);                   \
    return;                                                                \
  }
  const int steps = size_k / 128;
  if (block_size_m == 1) {
    switch (steps / 4) {
      case 1:
        W4_DEC_KS(1, 1)
      case 2:
        W4_DEC_KS(1, 2)
      case 4:
        W4_DEC_KS(1, 4)
      case 8:
        W4_DEC_KS(1, 8)
      default:
        break;
    }
  }
  W4_DEC(1, 1, 2, 4)
  if (steps % 8 == 0) {
    W4_DEC(16, 2, 4, 8)
  } else {
    W4_DEC(16, 2, 4, 4)
  }
  W4_GEMM(32, 128, 2, 2)
  W4_GEMM(64, 256, 2, 4)
  W4_GEMM(128, 128, 4, 2)
#undef W4_GEMM
#undef W4_DEC_KS
#undef W4_DEC
#undef W4_ARGS
  STD_TORCH_CHECK(false, "block_size_m must be 1, 16, 32, 64 or 128, got ",
                  block_size_m);
}
