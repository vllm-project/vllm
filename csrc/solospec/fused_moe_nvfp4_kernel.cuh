// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// The MoE layer of a SoloSpec draft block in two launches, for shared expert
// routing: every row of a block uses the block's TOPK routed experts, each row
// with its own weights, and the layer's shared expert. The kernels return the
// routed and the shared sum as two outputs and leave the routed scaling factor
// to the caller.
//
// The layer shape is the template parameters HIDDEN, TOPK and WIDTH: hidden
// size, TOPK routed experts of width WIDTH, one shared expert of width 2 WIDTH,
// ReLU^2 without a gate projection. `Shape` of fused_moe_nvfp4_entry.h gives
// the sizes that follow. The comments name the shape (2688, 6, 1856). The
// kernels read the layer's Marlin NVFP4 weights in place:
//   weight  int32 [E][K/16][2N]: for each (k-tile kt, n-tile nt of 64 columns)
//   512 contiguous bytes. Lane L of a warp
//           owns int4 number L. Its int j (0..3) holds the 16 x 16 block of
//           columns 16 j + {g, g + 8} (g = L / 4) and rows k = 16 kt + 2 t +
//           {0, 1, 8, 9} (t = L % 4) as nibbles {0: (g, 2t), 4: (g, 2t+1), 1:
//           (g, 2t+8), 5: (g, 2t+9), 2: (g+8, 2t), 6: (g+8, 2t+1), 3: (g+8,
//           2t+8), 7: (g+8, 2t+9)}.
//   scales  fp8 S0E5M3 [E][K/16][N]: for each (group kt, n-tile nt) 64 bytes.
//   Bytes 8 g .. 8 g + 7 are the scales of
//           columns g + {0, 16, 8, 24, 32, 48, 40, 56}.
//   global  fp32 [E] (routed) or [1] (shared).
//
// Arithmetic:
//   up   For each (block, item = 64 output features of a routed slot or of the
//   shared expert) 8 chains c = 0..7. Chain
//        c holds the k-tiles {c, c + 8, ..., c + 160}, accumulated in k order
//        by mma.sync m16n8k16 (bf16 A = the dequantized weight x scale, B =
//        activations, fp32 accumulator). V = ((c0 + c1) + ...) + c7, act =
//        bf16(r * r), r = max(V * global, 0).
//   down For each (block, 64 output columns, part p) the 116 k-tiles in S
//   splits of 116 / S, each over 8 / S
//        interleaved chains. V_s is the sum of the chains of split s in order,
//        P_{p,s} = V_s * mult (routed parts p < 6: mult = w * global of the
//        expert; shared parts p = 6, 7, the two K halves of the shared expert:
//        its global). The routed output is the bf16 of the fp32 sum of P over
//        the routed (p, s) in order, and the shared output the same over the
//        shared (p, s). Rows <= 8 (CG 1): S = 1. Rows 9..16 (CG 2): S = 2.
// Schedule: each launch is a static stream-K over chains. The chain list of the
// launch is cut into gridDim (the SM
//   count) equal contiguous ranges, one CTA for each range, one chain for each
//   warp at a time. Chain partials (fp32) go to scratch. After its chains a CTA
//   owns every item fully inside its range. An item that spans CTAs is owned by
//   the last of its CTAs to arrive (release / acquire counter, which the owner
//   resets). The owner sums the 8 partials in chain order and applies the
//   epilogue. No CTA waits for another CTA: the up -> down dependency is the
//   kernel boundary (griddepcontrol.wait in the down kernel sits between its
//   weight prologue and its first activation load). Every sum has a fixed
//   order, so the result does not depend on timing.

#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "fused_moe_nvfp4_entry.h"

namespace vllm::solospec::moe {

// ------------------------------------------------------------------------------------------------------------------
// loads
// ------------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ int4 ld_w(const int4* p) {
  int4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p));
  return r;
}
__device__ __forceinline__ uint2 ld_s(const uint8_t* p) {
  uint2 r;
  asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];\n"
               : "=r"(r.x), "=r"(r.y)
               : "l"(p));
  return r;
}
__device__ __forceinline__ uint32_t
ld_x32(const __nv_bfloat16* p) {  // h: read-only during the kernel
  uint32_t r;
  asm volatile("ld.global.nc.u32 %0, [%1];\n" : "=r"(r) : "l"(p));
  return r;
}
__device__ __forceinline__ uint2
ld_cg64(const void* p) {  // act: written by other SMs in this kernel
  uint2 r;
  asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];\n"
               : "=r"(r.x), "=r"(r.y)
               : "l"(p)
               : "memory");
  return r;
}
__device__ __forceinline__ float4 ld_cg_f4(const float* p) {
  float4 r;
  asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];\n"
               : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
               : "l"(p)
               : "memory");
  return r;
}
__device__ __forceinline__ int atom_add_acq_rel(int* p, int v) {
  int old;
  asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n"
               : "=r"(old)
               : "l"(p), "r"(v)
               : "memory");
  return old;
}

// ------------------------------------------------------------------------------------------------------------------
// exact Marlin dequant (the origin checked it bit-identical to Marlin's over
// all 2^32 words)
// ------------------------------------------------------------------------------------------------------------------
// FE2M1 nibble pair (i, i + 4) -> bf16x2 = e2m1 x 2^-126: (nibble x 0x1040) &
// 0x81C0 per 16-bit half puts the sign (nibble bit 3) at bit 15 and e e m
// (bits 2..0) at bits 8..6 (Marlin: (q & 0x80008000) | ((q & 0x70007000) >>
// 6)).
__device__ __forceinline__ void dq_w(uint32_t q, uint32_t& n04, uint32_t& n15,
                                     uint32_t& n26, uint32_t& n37) {
  const uint32_t qb = q >> 8;
  n04 = ((q & 0x000F000Fu) * 0x1040u) & 0x81C081C0u;
  n15 = ((q & 0x00F000F0u) * 0x104u) & 0x81C081C0u;
  n26 = ((qb & 0x000F000Fu) * 0x1040u) & 0x81C081C0u;
  n37 = ((qb & 0x00F000F0u) * 0x104u) & 0x81C081C0u;
}
// S0E5M3 scale bytes -> bf16 ((b & 0x80) << 7) | ((b & 0x7F) << 4) = (b + 7 (b
// & 0x80)) << 4 (Marlin's dequant_fp8_scales<bf16, FE4M3fn>): lo = bytes (0,
// 2), hi = bytes (1, 3)
__device__ __forceinline__ void dq_s(uint32_t q, uint32_t& lo, uint32_t& hi) {
  const uint32_t x = q & 0x00FF00FFu;
  lo = (x + (q & 0x00800080u) * 7u) << 4;
  const uint32_t qb = q >> 8;
  const uint32_t y = qb & 0x00FF00FFu;
  hi = (y + (qb & 0x00800080u) * 7u) << 4;
}
__device__ __forceinline__ uint32_t hmul_lo(uint32_t a, uint32_t s) {
  const __nv_bfloat162 sv = *reinterpret_cast<const __nv_bfloat162*>(&s);
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a),
                             __low2bfloat162(sv));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t hmul_hi(uint32_t a, uint32_t s) {
  const __nv_bfloat162 sv = *reinterpret_cast<const __nv_bfloat162*>(&s);
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a),
                             __high2bfloat162(sv));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1,
                                         uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, "
      "{%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// one k-tile of one lane: 64 columns (4 x 16), CG groups of 8 rows:
// a0 = nibbles (0, 4) x s(col 16 j + g), a1 = (2, 6) x s(col + 8), a2 = (1, 5)
// x s(col), a3 = (3, 7) x s(col + 8)
template <int CG>
__device__ __forceinline__ void ktile(const int4& wq, const uint2& sq,
                                      const uint2 (&xq)[CG],
                                      float (&acc)[CG][4][4]) {
  uint32_t s[4];
  dq_s(sq.x, s[0], s[1]);
  dq_s(sq.y, s[2], s[3]);
  const uint32_t q4[4] = {(uint32_t)wq.x, (uint32_t)wq.y, (uint32_t)wq.z,
                          (uint32_t)wq.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    uint32_t n04, n15, n26, n37;
    dq_w(q4[j], n04, n15, n26, n37);
    const uint32_t a0 = hmul_lo(n04, s[j]);
    const uint32_t a2 = hmul_lo(n15, s[j]);
    const uint32_t a1 = hmul_hi(n26, s[j]);
    const uint32_t a3 = hmul_hi(n37, s[j]);
#pragma unroll
    for (int cg = 0; cg < CG; ++cg)
      mma_bf16(acc[cg][j], a0, a1, a2, a3, xq[cg].x, xq[cg].y);
  }
}

__device__ __forceinline__ void pdl_wait() {
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
}
__device__ __forceinline__ void pdl_trigger() {
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
}

// ------------------------------------------------------------------------------------------------------------------
// one chain of N k-tiles (compile-time), tile i at W + i * WST (int4), S + i *
// SST (bytes), activations at X[cg] + i * XST elements (up: h rows, b0 at +0 /
// b1 at +8, 4 B each; down: act, 8 B = {b0, b1}). Register ring of DS tiles; no
// per-tile branches (phase A: consume + reload, phase B: drain). Down:
// griddepcontrol.wait between the weight prologue and the first activation load
// (PDL: the weights stream while the up kernel finishes).
// ------------------------------------------------------------------------------------------------------------------
template <int CG, int DS, int N, int WST, int SST, int XST, bool DOWN,
          bool WAIT = DOWN>
__device__ __forceinline__ void chain(const int4* __restrict__ W,
                                      const uint8_t* __restrict__ S,
                                      const __nv_bfloat16* const (&X)[CG],
                                      const bool (&xv)[CG],
                                      float (&acc)[CG][4][4]) {
  static_assert(N > DS, "chain shorter than the ring");
  int4 wq[DS];
  uint2 sq[DS];
  uint2 xq[DS][CG];
  auto load_x = [&](int s, int i) {
#pragma unroll
    for (int cg = 0; cg < CG; ++cg) {
      if (xv[cg]) {
        const __nv_bfloat16* p = X[cg] + i * XST;
        if constexpr (DOWN) {
          xq[s][cg] = ld_cg64(p);
        } else {
          xq[s][cg].x = ld_x32(p);
          xq[s][cg].y = ld_x32(p + 8);
        }
      } else {
        xq[s][cg] = make_uint2(0u, 0u);
      }
    }
  };
#pragma unroll
  for (int s = 0; s < DS; ++s) {
    wq[s] = ld_w(W + s * WST);
    sq[s] = ld_s(S + s * SST);
  }
  if constexpr (WAIT) pdl_wait();
#pragma unroll
  for (int s = 0; s < DS; ++s) load_x(s, s);
  // phase A: tiles 0 .. N - DS - 1 (each reloads its slot with tile i + DS)
  constexpr int NA = N - DS;
  constexpr int NAF = NA / DS;  // full rounds
  constexpr int NAR = NA % DS;  // remainder tiles (slots 0 .. NAR - 1)
  const int4* Wn = W + DS * WST;
  const uint8_t* Sn = S + DS * SST;
  int xi = DS;
#pragma unroll 1
  for (int r = 0; r < NAF; ++r) {
#pragma unroll
    for (int s = 0; s < DS; ++s) {
      ktile<CG>(wq[s], sq[s], xq[s], acc);
      wq[s] = ld_w(Wn + s * WST);
      sq[s] = ld_s(Sn + s * SST);
      load_x(s, xi + s);
    }
    Wn += DS * WST;
    Sn += DS * SST;
    xi += DS;
  }
#pragma unroll
  for (int s = 0; s < NAR; ++s) {
    ktile<CG>(wq[s], sq[s], xq[s], acc);
    wq[s] = ld_w(Wn + s * WST);
    sq[s] = ld_s(Sn + s * SST);
    load_x(s, xi + s);
  }
  // phase B: the last DS tiles (tile N - DS + q lives in slot (NAR + q) % DS)
#pragma unroll
  for (int q = 0; q < DS; ++q) {
    const int s = (NAR + q) % DS;
    ktile<CG>(wq[s], sq[s], xq[s], acc);
  }
}

// per-lane partial slot: 16 CG floats, contiguous per lane (a warp writes 2 KB
// CG contiguous)
template <int CG>
__device__ __forceinline__ void store_part(float* dst,
                                           const float (&acc)[CG][4][4]) {
#pragma unroll
  for (int cg = 0; cg < CG; ++cg)
#pragma unroll
    for (int j = 0; j < 4; ++j)
      *reinterpret_cast<float4*>(dst + (cg * 4 + j) * 4) = make_float4(
          acc[cg][j][0], acc[cg][j][1], acc[cg][j][2], acc[cg][j][3]);
}
// slot element e (0 .. 512 CG - 1) = lane * 16 CG + (cg * 4 + j) * 4 + k  ->  n
// (0..63), m (row in the block)
template <int CG>
__device__ __forceinline__ void decode_slot(int e, int& n, int& m) {
  const int lane = e / (16 * CG), idx = e - lane * (16 * CG);
  const int cg = idx >> 4, j = (idx >> 2) & 3, k = idx & 3;
  n = 16 * j + (lane >> 2) + ((k >> 1) << 3);
  m = cg * 8 + 2 * (lane & 3) + (k & 1);
}

__device__ __forceinline__ int clamp_e(int e, int ne) {
  return e < 0 ? 0 : (e >= ne ? ne - 1 : e);
}
__device__ __forceinline__ int cta_of(long long k, long long n, int g) {
  return (int)(((k + 1) * g - 1) / n);
}

// ------------------------------------------------------------------------------------------------------------------
// ownership of the items (8 consecutive chains) overlapping this CTA's chain
// range [k0, k1): an item fully inside is owned; an item that spans CTAs is
// owned by the last of its CTAs to arrive (release / acquire counter,
// self-reset). A CTA without chains (k0 == k1) inside an item arrives on it
// too: `expect` counts every CTA between the CTAs of the item's first and last
// chain. Fills s_own[] with the owned item indices (first n_own entries),
// returns n_own. Caller: all threads.
// ------------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ int own_items(long long k0, long long k1,
                                         long long nchains, int* cnt,
                                         int* s_own, int* s_n) {
  const long long i0 = k0 >> 3, i1 = (k1 - 1) >> 3;
  if (threadIdx.x == 0) *s_n = 0;
  __syncthreads();  // also orders every chain partial store of the CTA before
                    // the releases below
  const int nit = (int)(i1 - i0 + 1);
  for (int q = threadIdx.x; q < nit; q += blockDim.x) {
    const long long it = i0 + q;
    const long long a = it * 8, b = a + 8;
    bool own;
    if (a >= k0 && b <= k1) {
      own = true;
    } else {
      const int expect =
          cta_of(b - 1, nchains, gridDim.x) - cta_of(a, nchains, gridDim.x) + 1;
      const int old = atom_add_acq_rel(cnt + it, 1);
      own = (old == expect - 1);
      if (own) cnt[it] = 0;
    }
    if (own)
      s_own[atomicAdd(s_n, 1)] =
          (int)it;  // smem slot order does not affect any value
  }
  __syncthreads();
  return *s_n;
}

// ------------------------------------------------------------------------------------------------------------------
// up kernel: chains k = 8 * (232 blk + it) + c over the grid in contiguous
// ranges (stream-K at chain granularity)
// ------------------------------------------------------------------------------------------------------------------
template <int HIDDEN, int TOPK, int WIDTH, int CG, int DS>
__global__ void __launch_bounds__(512, 1) up_kernel(Params p) {
  using SH = Shape<HIDDEN, TOPK, WIDTH>;
  constexpr int NT1 = SH::NT1, IPB1 = SH::IPB1, NROUTED1 = SH::NROUTED1;
  constexpr int KTA = SH::KTA, NCH = SH::NCH, CH1_TILES = SH::CH1_TILES;
  constexpr int W13_KT = SH::W13_KT, S13_KT = SH::S13_KT;
  constexpr int WSU_KT = SH::WSU_KT, SSU_KT = SH::SSU_KT;
  constexpr int RP = 8 * CG;
  __shared__ int s_own[MAX_ITEMS];
  __shared__ int s_n;
  // The down kernel may launch now. It reads ids, which come from the kernels
  // before this one, before its own griddepcontrol.wait, which only waits for
  // this kernel. So warp 0 waits for them, then triggers for the CTA.
  if (threadIdx.x < 32) {
    pdl_wait();
    pdl_trigger();
  }
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
  const long long nch = (long long)p.nb * IPB1 * NCH;
  const long long k0 = blockIdx.x * nch / gridDim.x,
                  k1 = (blockIdx.x + 1) * nch / gridDim.x;
  for (long long k = k0 + warp; k < k1; k += nw) {
    const int c = (int)(k & 7);
    const int item = (int)(k >> 3);
    const int blk = item / IPB1, it = item - blk * IPB1;
    const __nv_bfloat16* X[CG];
    bool xv[CG];
#pragma unroll
    for (int cg = 0; cg < CG; ++cg) {
      const int m = cg * 8 + g;
      xv[cg] = m < p.rows;
      X[cg] = p.x + ((long long)blk * p.rows + (xv[cg] ? m : 0)) * p.ldx +
              c * 16 + 2 * t;
    }
    float acc[CG][4][4];
#pragma unroll
    for (int cg = 0; cg < CG; ++cg)
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) acc[cg][j][kk] = 0.f;
    if (it < NROUTED1) {
      const int slot = it / NT1, nt = it - slot * NT1;
      pdl_wait();  // ids / h come from the previous kernel (no-op without PDL,
                   // and after the first wait)
      const int e = clamp_e(p.ids[(long long)blk * p.rows * TOPK + slot], p.ne);
      chain<CG, DS, CH1_TILES, 8 * W13_KT, 8 * S13_KT, 128, false, false>(
          p.w13 + e * p.w13_es + c * W13_KT + nt * 32 + lane,
          p.s13 + e * p.s13_es + c * S13_KT + nt * 64 + 8 * g, X, xv, acc);
    } else {
      // shared expert: its weights do not depend on the previous kernel ->
      // weight prologue before the wait
      const int nt = it - NROUTED1;
      chain<CG, DS, CH1_TILES, 8 * WSU_KT, 8 * SSU_KT, 128, false, true>(
          p.wsu + c * WSU_KT + nt * 32 + lane,
          p.ssu + c * SSU_KT + nt * 64 + 8 * g, X, xv, acc);
    }
    store_part<CG>(p.pu + (k * 32 + lane) * (16 * CG), acc);
  }
  pdl_wait();  // (a CTA without chains must still not read ids / write act
               // before the previous kernel completed)
  const int n_own = own_items(k0, k1, nch, p.cnt_u, s_own, &s_n);
  // owned items: V = c0 + ... + c7 (fp32, chain order); act = bf16(fl(r * r)),
  // r = NaN ? u : max(u, 0), u = fl(V gs)
  for (int q = threadIdx.x; q < n_own * 512 * CG; q += blockDim.x) {
    const int item = s_own[q / (512 * CG)];
    const int e = q - (q / (512 * CG)) * (512 * CG);
    const float* src = p.pu + (long long)item * NCH * 512 * CG + e;
    float pv[NCH];
#pragma unroll
    for (int c = 0; c < NCH; ++c) pv[c] = __ldcg(src + c * 512 * CG);
    float v = pv[0];
#pragma unroll
    for (int c = 1; c < NCH; ++c) v = __fadd_rn(v, pv[c]);
    int n, m;
    decode_slot<CG>(e, n, m);
    if (m < p.rows) {
      const int blk = item / IPB1, it = item - blk * IPB1;
      float gs;
      if (it < NROUTED1) {
        gs = p.g13[clamp_e(p.ids[(long long)blk * p.rows * TOPK + it / NT1],
                           p.ne)];
      } else {
        gs = p.gsu[0];
      }
      const float uu = __fmul_rn(v, gs);
      const float rl = (uu != uu) ? uu : fmaxf(uu, 0.f);
      const int kin = n & 15;
      const int pos = 4 * ((kin & 7) >> 1) + 2 * (kin >> 3) + (kin & 1);
      p.act[(((long long)blk * KTA + 4 * it + (n >> 4)) * RP + m) * 16 + pos] =
          __float2bfloat16_rn(__fmul_rn(rl, rl));
    }
  }
}

// ------------------------------------------------------------------------------------------------------------------
// down kernel: chains k = 8 * (8 * (42 blk + nt) + part) + c; part item pi = k
// / 8; n-tile o = pi / 8
// ------------------------------------------------------------------------------------------------------------------
template <int HIDDEN, int TOPK, int WIDTH, int CG, int DS>
__global__ void __launch_bounds__(576, 1) down_kernel(Params p) {
  using SH = Shape<HIDDEN, TOPK, WIDTH>;
  constexpr int KT2 = SH::KT2, NT2 = SH::NT2, NPART = SH::NPART;
  constexpr int KTA = SH::KTA, NCH = SH::NCH;
  constexpr int W2_KT = SH::W2_KT, S2_KT = SH::S2_KT;
  constexpr int RP = 8 * CG;
  constexpr int SPL =
      CG == 1 ? 1 : 2;            // K splits of a part: S = 1 (CG 1) / 2 (CG 2)
  constexpr int NWC = NCH / SPL;  // chains per split (= ks_kernel warps)
  constexpr int KTP = KT2 / SPL;
  constexpr int NLONG =
      (KTP + NWC - 1) / NWC;  // 15: chains wc < KTP % NWC; else 14
  __shared__ int s_own[MAX_ITEMS];
  __shared__ int s_n;
  __shared__ int s_fin[MAX_ITEMS];
  __shared__ int s_nf;
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
  const long long nch = (long long)p.nb * NT2 * NPART * NCH;
  const long long k0 = blockIdx.x * nch / gridDim.x,
                  k1 = (blockIdx.x + 1) * nch / gridDim.x;
  for (long long k = k0 + warp; k < k1; k += nw) {
    const int c = (int)(k & 7);
    const int pi = (int)(k >> 3);
    const int part = pi & 7;
    const int o = pi >> 3;
    const int blk = o / NT2, nt = o - blk * NT2;
    const int sp = c / NWC, wc = c - (c / NWC) * NWC;
    const int kt0 = sp * KTP + wc;
    const int4* W;
    const uint8_t* S;
    if (part < TOPK) {
      const int e = clamp_e(p.ids[(long long)blk * p.rows * TOPK + part], p.ne);
      W = p.w2 + e * p.w2_es + (long long)kt0 * W2_KT + nt * 32 + lane;
      S = p.s2 + e * p.s2_es + (long long)kt0 * S2_KT + nt * 64 + 8 * g;
    } else {
      const int ktg = (part - TOPK) * KT2 + kt0;
      W = p.wsd + (long long)ktg * W2_KT + nt * 32 + lane;
      S = p.ssd + (long long)ktg * S2_KT + nt * 64 + 8 * g;
    }
    const __nv_bfloat16* X[CG];
    bool xv[CG];
    const __nv_bfloat16* ab =
        p.act + ((long long)blk * KTA + part * KT2 + kt0) * RP * 16 + 4 * t;
#pragma unroll
    for (int cg = 0; cg < CG; ++cg) {
      const int m = cg * 8 + g;
      xv[cg] = m < p.rows;
      X[cg] = ab + m * 16;
    }
    float acc[CG][4][4];
#pragma unroll
    for (int cg = 0; cg < CG; ++cg)
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) acc[cg][j][kk] = 0.f;
    if (wc < KTP % NWC)
      chain<CG, DS, NLONG, NWC * W2_KT, NWC * S2_KT, NWC * RP * 16, true>(
          W, S, X, xv, acc);
    else
      chain<CG, DS, NLONG - 1, NWC * W2_KT, NWC * S2_KT, NWC * RP * 16, true>(
          W, S, X, xv, acc);
    store_part<CG>(p.pd + (k * 32 + lane) * (16 * CG), acc);
  }
  pdl_wait();  // (a CTA without chains must still not read act / write before
               // the up kernel completed)
  const int n_own = own_items(k0, k1, nch, p.cnt_d, s_own, &s_n);
  // owned part items: per split, V = its NWC chains in order; P = fl(V * mult)
  // -> pp[pi][split][RP][64]
  for (int q = threadIdx.x; q < n_own * 512 * CG; q += blockDim.x) {
    const int pi = s_own[q / (512 * CG)];
    const int e = q - (q / (512 * CG)) * (512 * CG);
    const int part = pi & 7, o = pi >> 3, blk = o / NT2;
    int n, m;
    decode_slot<CG>(e, n, m);
    float mult;
    if (part < TOPK) {
      const float wr =
          (m < p.rows) ? p.w[((long long)blk * p.rows + m) * TOPK + part] : 0.f;
      const float g2 =
          p.g2[clamp_e(p.ids[(long long)blk * p.rows * TOPK + part], p.ne)];
      mult = __fmul_rn(wr, g2);
    } else {
      mult = p.gsd[0];
    }
    const float* src = p.pd + (long long)pi * NCH * 512 * CG + e;
#pragma unroll
    for (int s2 = 0; s2 < SPL; ++s2) {
      float pv[NWC];
#pragma unroll
      for (int w = 0; w < NWC; ++w)
        pv[w] = __ldcg(src + (s2 * NWC + w) * 512 * CG);
      float v = pv[0];
#pragma unroll
      for (int w = 1; w < NWC; ++w) v = __fadd_rn(v, pv[w]);
      p.pp[((long long)(pi * SPL + s2) * RP + m) * 64 + n] = __fmul_rn(v, mult);
    }
  }
  // each completed part item arrives once on its n-tile; the 8th arrival owns
  // the final sum
  if (threadIdx.x == 0) s_nf = 0;
  __syncthreads();  // orders the P stores before the releases
  for (int q = threadIdx.x; q < n_own; q += blockDim.x) {
    const int o = s_own[q] >> 3;
    const int old = atom_add_acq_rel(p.cnt_o + o, 1);
    if (old == NPART - 1) {
      p.cnt_o[o] = 0;
      s_fin[atomicAdd(&s_nf, 1)] = o;
    }
  }
  __syncthreads();
  const int nf = s_nf;
  for (int q = threadIdx.x; q < nf * p.rows * 64; q += blockDim.x) {
    const int o = s_fin[q / (p.rows * 64)];
    const int e = q - (q / (p.rows * 64)) * (p.rows * 64);
    const int blk = o / NT2, nt = o - blk * NT2;
    const float* base = p.pp + (long long)o * NPART * SPL * RP * 64 + e;
    float qv[NPART * SPL];
#pragma unroll
    for (int i = 0; i < NPART * SPL; ++i) qv[i] = __ldcg(base + i * RP * 64);
    float v = qv[0];
#pragma unroll
    for (int i = 1; i < TOPK * SPL; ++i) v = __fadd_rn(v, qv[i]);
    float sh = qv[TOPK * SPL];
#pragma unroll
    for (int i = TOPK * SPL + 1; i < NPART * SPL; ++i)
      sh = __fadd_rn(sh, qv[i]);
    const long long at =
        ((long long)blk * p.rows + (e >> 6)) * p.ldo + nt * 64 + (e & 63);
    p.out[at] = __float2bfloat16_rn(v);
    p.out_sh[at] = __float2bfloat16_rn(sh);
  }
}

// Both launches allow programmatic stream serialization: a kernel streams its
// weights while the kernel before it ends, and waits in griddepcontrol.wait
// before it reads that kernel's output.
template <typename Kernel>
cudaError_t launch_pdl(Kernel kernel, const Params& p, int grid, int warps,
                       cudaStream_t stream) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(warps * 32);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  return cudaLaunchKernelEx(&cfg, kernel, p);
}

template <int HIDDEN, int TOPK, int WIDTH, int CG>
cudaError_t launch(const Params& p, int grid, int up_warps, int down_warps,
                   cudaStream_t stream) {
  // The register ring depths (k-tiles in flight for each warp) of the up and
  // the down kernel.
  constexpr int DS_UP = CG == 1 ? 8 : 4, DS_DOWN = CG == 1 ? 6 : 3;
  static_assert(CG == 1 || CG == 2, "CG");
  const cudaError_t err = launch_pdl(up_kernel<HIDDEN, TOPK, WIDTH, CG, DS_UP>,
                                     p, grid, up_warps, stream);
  if (err != cudaSuccess) return err;
  return launch_pdl(down_kernel<HIDDEN, TOPK, WIDTH, CG, DS_DOWN>, p, grid,
                    down_warps, stream);
}

}  // namespace vllm::solospec::moe
