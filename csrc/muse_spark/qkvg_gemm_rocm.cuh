// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Muse Spark's FP8 qkv(+o-gate) GEMM with the attention pre-processing in its
// epilogue (gfx950), for decode batches:
//   Y[M, N] (bf16) = (X[M, K] * xs[M]) @ (W[N, K] * ws[N])^T,
// then, as fused_muse_spark_qknorm_rope_kv_insert on Y: the weightless RMSNorm
// of every Q and K head, GPT-J interleaved RoPE (rotary_dim == head_dim == 64;
// none without a cos/sin cache), and the FP8 K/V cache insert of the rounded
// K and V heads. Norm and rotation run in FP32 on the BF16-rounded GEMM output
// and round once.
//
// A tile is one 64-row head. Exactly 256 workgroups, one per CU: the 32
// workgroups of XCD x (g % 8 == x) split the K of the heads h == x (mod 8);
// with hx such heads, 32 % hx of them get 32 / hx + 1 splits and the others
// 32 / hx. A split runs the main loop of skinny_fp8_gemm_rocm.cuh over its K
// stages, stores its FP32 partial and takes a ticket of its head; the last
// split adds the partials in split order and runs the epilogue (8 lanes per
// row, 8 columns each). Head h is on XCD h % 8, so the
// partials and the ticket stay in that XCD's L2.
//
// The device code is built for gfx950 only; on other targets the kernel traps.

#pragma once

#include "skinny_fp8_gemm_rocm.cuh"

namespace vllm::muse_qkvg {

using muse_skinny::MAX_TILES;
using muse_skinny::v2i;
using muse_skinny::v4f;
using muse_skinny::v4i;

constexpr int HEAD_DIM = 64;

struct Args {
  const uint8_t* x;      // [m, k] FP8
  const float* xs;       // [m]
  const uint8_t* w;      // [n, k] FP8: nq Q, nkv K, nkv V, then o-gate heads
  const float* ws;       // [n]
  uint16_t* y;           // [m, n] bf16
  uint32_t* tickets;     // MAX_TILES 128-byte lines, one per head, zeroed once
  float* part;           // [n / 64][SKMAX][MB * 4][64][4]
  const int64_t* pos;    // [m]
  const float* cos_sin;  // [max_position, 64] (cos | sin); null: no RoPE
  const int64_t* slot;   // [m]; negative: no insert
  uint8_t* kv;           // [blocks, nkv, block_size, 2 * 64] FP8 (K | V)
  const float* k_scale;
  const float* v_scale;
  int64_t kv_block_stride, kv_head_stride, kv_token_stride;
  int block_size;
  float eps;
  int m, n, k, nq, nkv;
  // Per workgroup, from the host: head | split << 8 | splits << 12 |
  // first K stage << 16 | K stages << 24.
  uint32_t plan[256];
};

#if defined(__gfx950__)

using muse_skinny::bf16x2;
using muse_skinny::bf_hi;
using muse_skinny::bf_lo;
using muse_skinny::MainLoop;
using muse_skinny::OOB;
using muse_skinny::rsrc;
using muse_skinny::uniform;
using muse_skinny::wait_vm;

// LMAX: the most K stages of a split; SKMAX: the most splits of a head.
template <int MB, int SX, int SW, int WM, int WN, int LMAX, int SKMAX>
__device__ __forceinline__ void gemm(const Args& a) {
  constexpr int NT = HEAD_DIM;
  using L0 = MainLoop<NT, MB, SX, SW, WM, WN, LMAX>;
  constexpr int NWV = L0::NWV, NB = L0::NB, MBW = L0::MBW, NBW = L0::NBW;
  constexpr int F = MB * NB, RS = NT + 4, TILE = MB * 16 * RS * 4;
  constexpr int LDSB = L0::LDS_BYTES > TILE ? L0::LDS_BYTES : TILE;
  static_assert(LDSB <= 163840, "LDS");
  __shared__ __attribute__((aligned(16))) uint8_t lds[LDSB];

  const int tid = threadIdx.x, wave = tid / 64, lane = tid % 64;
  const int wm = wave / WN, wn = wave % WN;
  const int r16 = lane % 16, q = lane / 16;
  // Every kernel argument in one batch of scalar loads rather than a chain of
  // dependent ones ahead of the first copy.
  asm volatile("" ::"s"(a.x), "s"(a.w), "s"(a.xs), "s"(a.ws), "s"(a.pos),
               "s"(a.slot), "s"(a.part), "s"(a.tickets), "s"(a.y),
               "s"(a.cos_sin), "s"(a.kv), "s"(a.m), "s"(a.n), "s"(a.k),
               "s"(a.nq), "s"(a.nkv), "s"(a.k_scale), "s"(a.v_scale),
               "s"(a.plan[blockIdx.x]));
  const uint32_t plan = a.plan[blockIdx.x];
  const int head = plan & 255, split = (plan >> 8) & 15;
  const int nsplit = (plan >> 12) & 15, s_lo = (plan >> 16) & 255;
  const int len = plan >> 24;

  // The epilogue's per-row inputs: exactly EX loads per lane, issued after the
  // main loop's prologue (rows past M read zeros).
  constexpr int NTH = 64 * NWV, RPP = NTH / 8, RP = (MB * 16 + RPP - 1) / RPP;
  constexpr int EX = 2 + 3 * RP;
  using L = MainLoop<NT, MB, SX, SW, WM, WN, LMAX, EX>;
  const int u = tid % 8;
  float e_ws[8], e_xs[RP];
  int64_t e_pos[RP], e_slot[RP];
  auto fetch_epilogue_inputs = [&] {
    const auto wsr = rsrc(a.ws, (uint32_t)a.n * 4);
    const v4f w0 =
        __builtin_bit_cast(v4f, __builtin_amdgcn_raw_buffer_load_b128(
                                    wsr, (head * NT + 8 * u) * 4, 0, 0));
    const v4f w1 =
        __builtin_bit_cast(v4f, __builtin_amdgcn_raw_buffer_load_b128(
                                    wsr, (head * NT + 8 * u + 4) * 4, 0, 0));
  #pragma unroll
    for (int e = 0; e < 4; e++) e_ws[e] = w0[e], e_ws[4 + e] = w1[e];
    const auto xsr = rsrc(a.xs, (uint32_t)a.m * 4);
    const auto posr = rsrc(a.pos, (uint32_t)a.m * 8);
    const auto slotr = rsrc(a.slot, (uint32_t)a.m * 8);
  #pragma unroll
    for (int jr = 0; jr < RP; jr++) {
      const int r = tid / 8 + jr * RPP;
      e_xs[jr] = __builtin_bit_cast(
          float, __builtin_amdgcn_raw_buffer_load_b32(xsr, r * 4, 0, 0));
      e_pos[jr] = __builtin_bit_cast(
          int64_t, __builtin_amdgcn_raw_buffer_load_b64(posr, r * 8, 0, 0));
      const int64_t sl = __builtin_bit_cast(
          int64_t, __builtin_amdgcn_raw_buffer_load_b64(slotr, r * 8, 0, 0));
      e_slot[jr] = r < a.m ? sl : -1;
    }
  };

  v4f acc[MBW][NBW];
  #pragma unroll
  for (int i = 0; i < MBW; i++)
  #pragma unroll
    for (int j = 0; j < NBW; j++) acc[i][j] = (v4f){0, 0, 0, 0};
  L::run(lds, a.w, (uint32_t)a.n * a.k, a.x, a.m, a.k, head * NT, s_lo * 128,
         len, acc, fetch_epilogue_inputs);
  // Keep the RoPE table loads, and their wait on the positions, after the
  // main loop.
  #pragma unroll
  for (int jr = 0; jr < RP; jr++)
    asm volatile("" : "+v"(e_pos[jr]), "+v"(e_xs[jr]), "+v"(e_slot[jr]));

  const bool qk = head < a.nq + a.nkv;
  const bool rope = qk && a.cos_sin != nullptr;
  float e_cos[RP][4], e_sin[RP][4];
  if (rope) {
  #pragma unroll
    for (int jr = 0; jr < RP; jr++) {
      const float* cs = a.cos_sin + e_pos[jr] * NT;
  #pragma unroll
      for (int p = 0; p < 4; p++) {
        e_cos[jr][p] = cs[4 * u + p];
        e_sin[jr][p] = cs[NT / 2 + 4 * u + p];
      }
    }
  }

  // Hand-off: FP32 partials in the MFMA lane layout. Plain stores, a relaxed
  // workgroup-scope ticket and non-temporal loads are enough only because
  // every split of a head runs on the same XCD (checked once at load time by
  // muse_xcc_ids), on which: the CU L1 is write-through, so the stores are in
  // the XCD's L2 once vmcnt drains; atomics execute at the L2; and the
  // non-temporal loads of the last split are served by that L2, not by a stale
  // L1 line. The HIP memory model does not promise this across workgroups.
  __syncthreads();  // every wave is done with the rings
  float* pt = a.part + (size_t)head * SKMAX * F * 256;
  auto pidx = [&](int s2, int i, int j) {
    return (
        uint32_t)(((s2 * F + (wm * MBW + i) * NB + wn * NBW + j) * 64 + lane) *
                  16);
  };
  #pragma unroll
  for (int i = 0; i < MBW; i++)
  #pragma unroll
    for (int j = 0; j < NBW; j++)
      *(v4f*)((uint8_t*)pt + pidx(split, i, j)) = acc[i][j];
  wait_vm<0>();  // the partial stores reach the L2 before the ticket
  __syncthreads();
  uint32_t* last = (uint32_t*)lds;
  if (tid == 0) {
    uint32_t* ticket = a.tickets + head * 32;
    const uint32_t old = __hip_atomic_fetch_add(ticket, 1u, __ATOMIC_RELAXED,
                                                __HIP_MEMORY_SCOPE_WORKGROUP);
    *last = old == (uint32_t)(nsplit - 1);
    if (old == (uint32_t)(nsplit - 1))
      __hip_atomic_store(ticket, 0u, __ATOMIC_RELAXED,
                         __HIP_MEMORY_SCOPE_WORKGROUP);
  }
  __syncthreads();
  if (!*last) return;
  // Non-temporal loads: served by the XCD's L2, not a stale L1 line. All are
  // issued before the first is used; the own and absent splits read nothing.
  const auto prs = rsrc(uniform(pt), SKMAX * F * 1024);
  v4f part[SKMAX][MBW][NBW];
  #pragma unroll
  for (int s2 = 0; s2 < SKMAX; s2++)
  #pragma unroll
    for (int i = 0; i < MBW; i++)
  #pragma unroll
      for (int j = 0; j < NBW; j++)
        part[s2][i][j] = __builtin_bit_cast(
            v4f,
            __builtin_amdgcn_raw_buffer_load_b128(
                prs, s2 < nsplit && s2 != split ? pidx(s2, i, j) : OOB, 0, 2));
  v4f sum[MBW][NBW];
  #pragma unroll
  for (int i = 0; i < MBW; i++)
  #pragma unroll
    for (int j = 0; j < NBW; j++) {
      sum[i][j] = (v4f){0, 0, 0, 0};
  #pragma unroll
      for (int s2 = 0; s2 < SKMAX; s2++)
        if (s2 < nsplit) sum[i][j] += s2 == split ? acc[i][j] : part[s2][i][j];
    }
  __syncthreads();  // `last` is read before the tile overwrites it
  float* red = (float*)lds;
  #pragma unroll
  for (int i = 0; i < MBW; i++)
  #pragma unroll
    for (int j = 0; j < NBW; j++)
      *(v4f*)&red[((wm * MBW + i) * 16 + r16) * RS + (wn * NBW + j) * 16 +
                  4 * q] = sum[i][j];
  __syncthreads();

  const bool insert = head >= a.nq && head < a.nq + 2 * a.nkv;
  const bool is_k = head < a.nq + a.nkv;
  #pragma unroll
  for (int jr = 0; jr < RP; jr++) {
    const int r = tid / 8 + jr * RPP;
    if (r >= a.m) break;  // uniform across a row's 8 lanes
    float y[8];
  #pragma unroll
    for (int e = 0; e < 8; e++) {
      const float v = red[r * RS + 8 * u + e] * e_ws[e] * e_xs[jr];
      y[e] = __builtin_bit_cast(float, bf16x2(v, 0.f) << 16);
    }
    if (qk) {
      float ss = 0.f;
  #pragma unroll
      for (int e = 0; e < 8; e++) ss += y[e] * y[e];
      ss += __shfl_xor(ss, 1);
      ss += __shfl_xor(ss, 2);
      ss += __shfl_xor(ss, 4);
      const float rr = __builtin_amdgcn_rsqf(ss / NT + a.eps);
  #pragma unroll
      for (int e = 0; e < 8; e++) y[e] *= rr;
      if (rope) {
  #pragma unroll
        for (int p = 0; p < 4; p++) {
          const float c = e_cos[jr][p], s = e_sin[jr][p];
          const float e0 = y[2 * p], e1 = y[2 * p + 1];
          y[2 * p] = e0 * c - e1 * s;
          y[2 * p + 1] = e0 * s + e1 * c;
        }
      }
    }
    uint32_t ob[4];
  #pragma unroll
    for (int p = 0; p < 4; p++) ob[p] = bf16x2(y[2 * p], y[2 * p + 1]);
    *(v4i*)&a.y[(size_t)r * a.n + head * NT + 8 * u] =
        (v4i){(int)ob[0], (int)ob[1], (int)ob[2], (int)ob[3]};
    if (insert && e_slot[jr] >= 0) {
      const int64_t sl = e_slot[jr];
      const float inv = 1.0f / (is_k ? a.k_scale[0] : a.v_scale[0]);
      const int kvh = is_k ? head - a.nq : head - a.nq - a.nkv;
      uint8_t* dst = a.kv + (sl / a.block_size) * a.kv_block_stride +
                     kvh * a.kv_head_stride +
                     (sl % a.block_size) * a.kv_token_stride + (is_k ? 0 : NT) +
                     8 * u;
      float v[8];
  #pragma unroll
      for (int p = 0; p < 4; p++) {
        v[2 * p] = fminf(fmaxf(bf_lo(ob[p]) * inv, -448.f), 448.f);
        v[2 * p + 1] = fminf(fmaxf(bf_hi(ob[p]) * inv, -448.f), 448.f);
      }
      int pk[2];
      pk[0] = __builtin_amdgcn_cvt_pk_fp8_f32(v[0], v[1], 0, false);
      pk[0] = __builtin_amdgcn_cvt_pk_fp8_f32(v[2], v[3], pk[0], true);
      pk[1] = __builtin_amdgcn_cvt_pk_fp8_f32(v[4], v[5], 0, false);
      pk[1] = __builtin_amdgcn_cvt_pk_fp8_f32(v[6], v[7], pk[1], true);
      *(v2i*)dst = (v2i){pk[0], pk[1]};
    }
  }
}

#endif  // defined(__gfx950__)

template <int MB, int SX, int SW, int WM, int WN, int LMAX, int SKMAX>
__global__ void __launch_bounds__(64 * WM * WN, 1) gemm_kernel(Args a) {
#if defined(__gfx950__)
  gemm<MB, SX, SW, WM, WN, LMAX, SKMAX>(a);
#else
  __builtin_trap();
#endif
}

}  // namespace vllm::muse_qkvg
