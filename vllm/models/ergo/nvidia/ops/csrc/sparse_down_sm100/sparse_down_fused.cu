// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Activation-sparse GEMM2 + post-expert finalize for FlashInfer's TRT-LLM
// routed MoE, in one kernel. Reads GEMM1's fused ReLU² + MXFP8 output (E4M3
// [rows, K] + R8c4 E8M0 scales, TRT-LLM's permuted row layout) and TRT-LLM's
// routing tensors, and writes the final BF16 [T, N] routed output:
//   out[t] = sum_k tw[t,k] * bf16(x_k * rsqrt(mean(x_k^2) + eps) * nw[e_k]),
//   x_k = act[row(t,k)] @ W2[e_k]^T
//
// Unit = (token with >= 1 local route, 128-column slice): 64 units per token
//   and no K split, so every output element has one writer. A unit runs each
//   local route of its token as one accumulation over the route's nonzero
//   channels (tcgen05.mma kind::mxf8f6f4.block_scale, M = 128 columns, N = 16
//   with token 0 used, K = 32 per packed block).
// Prep (8 warps, one pass per (token, route)): nonzero mask of the K E4M3
//   bytes -> kept list; kept values are dequantized with GEMM1's scales,
//   packed and re-quantized per packed 32-block.
// Loaders (4 warps): per packed block, 32 kept weight rows x 128 B (cp.async,
//   SW128 MN-major A), the B tile and its scale; S stages in flight.
// Epilogue: partial sum of squares per (route, slice) -> sqp (one writer);
//   x * gain parked in tensor memory. After a grid barrier, each CTA reads the
//   partials of its routes, normalizes, rounds each route to BF16 and sums the
//   token's routes.
// PDL: work that depends only on routing runs before griddepcontrol.wait,
//   overlapping GEMM1's tail; only the prep warps wait before reading GEMM1's
//   output.
// Claims: granules of Bg consecutive units; the first is the CTA index, later
//   ones come from a per-launch counter. Counters zc (int64[8], zeroed once):
//   [1] launch counter, [2 + gen % 2] claims, [4] done barrier.
// Capacity: a CTA stops claiming when its result columns could overflow; the
//   host checks T * topk * 64 <= G * CAP.
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cstdio>

namespace {

constexpr int K = 4096, N = 8192, SL = 128, UPT = N / SL, TCH = 16, ATOM = 1024,
              TB = 4 * ATOM, MAXB = K / 32, MAXT = 512;
constexpr int LWARPS = 4, PWARPS = 8, MMA_WARP = 4, LOAD_WARP = 5,
              PREP_WARP = LOAD_WARP + LWARPS;
constexpr int THREADS = (PREP_WARP + PWARPS) * 32, PREP_THREADS = PWARPS * 32;
constexpr int S = 7, NB = 2, PB = 2;
constexpr int SFA0 = NB * TCH, SFB0 = SFA0 + 8, ST0 = SFB0 + 8, CAP = 512 - ST0,
              MAXREC = 256;
static_assert(LWARPS <= S, "empty-barrier parity aliasing");

constexpr int QB = 4;  // packed blocks per stage (one pipeline handshake and
                       // one scale copy per QB blocks)
struct Stage {
  uint8_t a[QB][TB];  // A: per block 32 kept channels x 128 columns, E4M3,
                      // MN-major, 128B swizzle
  uint8_t b[QB][2][TCH][16];  // B: [block][K half][token][16 B], K-major; only
                              // token 0 is ever written
  uint8_t sfb[32][16];  // scales of the 4 blocks of token 0 at row 0 bytes
                        // 0..3; other rows stay zero
  uint8_t sfa[512];  // weight column scales of the 512-column group (tcgen05.cp
                     // layout)
  uint8_t pad[1024];
};
struct alignas(16) Prep {               // one (token, route)
  int16_t kl[K];                        // packed position -> channel
  uint8_t qb[K];                        // packed, re-quantized E4M3 activations
  uint8_t ex[MAXB];                     // e8m0 scale per packed block
  int nb, x, tok, s0, ns, route, last;  // nb < 0: no more work
  float tw;
};
struct Rec {
  int base, ns, s0, tok, route, last;
  float tw, r;
};
static_assert(sizeof(Stage) % 1024 == 0, "alignment");
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return uint32_t(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void mbar_init(uint64_t* b, int n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(b)),
               "r"(n)
               : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, int phase) {
  asm volatile(
      "{ .reg .pred p; W_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], "
      "%1; @!p bra W_%=; }" ::"r"(smem_u32(b)),
      "r"(phase & 1)
      : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(b))
               : "memory");
}
__device__ __forceinline__ void mbar_arrive_expect(uint64_t* b, int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(
                   smem_u32(b)),
               "r"(bytes)
               : "memory");
}
__device__ __forceinline__ uint64_t desc(uint32_t addr, uint32_t lbo,
                                         uint32_t sbo, uint32_t layout) {
  return ((uint64_t(addr) >> 4) & 0x3fff) | (uint64_t(lbo >> 4) << 16) |
         (uint64_t(sbo >> 4) << 32) | (uint64_t(1) << 46) |
         (uint64_t(layout) << 61);
}
__device__ __forceinline__ void tmem_cp_sf(
    uint32_t taddr, uint32_t src) {  // 32 rows x 16 B, unswizzled
  asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(taddr),
               "l"(desc(src, 128, 128, 0))
               : "memory");
}
__device__ __forceinline__ void mma_mx(uint32_t d, uint64_t a, uint64_t b,
                                       uint32_t sfa, uint32_t sfb,
                                       uint32_t idesc, uint32_t accumulate) {
  asm volatile(
      "{ .reg .pred p; setp.ne.b32 p, %4, 0; "
      "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], %1, %2, %3, "
      "[%5], [%6], p; }" ::"r"(d),
      "l"(a), "l"(b), "r"(idesc), "r"(accumulate), "r"(sfa), "r"(sfb)
      : "memory");
}
__device__ __forceinline__ void commit(uint64_t* bar) {
  asm volatile(
      "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 "
      "[%0];" ::"r"(smem_u32(bar))
      : "memory");
}
__device__ __forceinline__ void bulk(uint32_t dst, const void* src, int bytes,
                                     uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], "
      "[%1], %2, [%3];" ::"r"(dst),
      "l"(src), "r"(bytes), "r"(smem_u32(bar))
      : "memory");
}
__device__ __forceinline__ void cpa16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src)
               : "memory");
}
__device__ __forceinline__ void cpa_arrive(uint64_t* bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(
                   smem_u32(bar))
               : "memory");
}
__device__ __forceinline__ void named_sync(int id, int n) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory");
}

__device__ __forceinline__ uint32_t
nz_bits(const uint4& a) {  // bit j: byte j (E4M3) is nonzero (ReLU^2 >= 0)
  const uint32_t w[4] = {a.x, a.y, a.z, a.w};
  uint32_t bits = 0;
#pragma unroll
  for (int j = 0; j < 16; ++j)
    bits |= uint32_t(((w[j / 4] >> (8 * (j % 4))) & 0x7f) != 0) << j;
  return bits;
}
__device__ __forceinline__ int64_t
sf_r8c4(int64_t i, int j) {  // GEMM1 output scales: R8c4 [rows/8, K/32/4, 8, 4]
  return ((i / 8) * (K / 32 / 4) + j / 4) * 32 + (i % 8) * 4 + (j % 4);
}
__device__ __forceinline__ float e8m0_to_f(uint8_t s) {
  return s ? __uint_as_float(uint32_t(s) << 23) : 0x1p-127f;
}
__device__ __forceinline__ void dequant16_e4m3(const uint4& a, float sc,
                                               float* x) {
  const uint32_t w[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
  for (int j = 0; j < 16; j += 2) {
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(
        __nv_fp8x2_storage_t((w[j / 4] >> (8 * (j % 4))) & 0xffff), __NV_E4M3);
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h));
    x[j] = f.x * sc, x[j + 1] = f.y * sc;
  }
}
__device__ __forceinline__ void quant16f(const float* v, uint32_t* q,
                                         uint32_t& ex) {
  float amax = 0.f;
#pragma unroll
  for (int j = 0; j < 16; ++j) amax = fmaxf(amax, v[j]);
  amax = fmaxf(amax, __shfl_xor_sync(~0u, amax, 1));
  const uint32_t sb = __float_as_uint(fmaxf(__fdiv_rn(amax, 448.f), 1e-30f));
  ex = (sb >> 23) + ((sb & 0x7fffff) != 0);
  const float mul = __uint_as_float((254 - ex) << 23);
#pragma unroll
  for (int j = 0; j < 4; ++j) q[j] = 0;
#pragma unroll
  for (int j = 0; j < 16; ++j)
    q[j / 4] |=
        uint32_t(__nv_cvt_float_to_fp8(v[j] * mul, __NV_SATFINITE, __NV_E4M3))
        << (8 * (j % 4));
}

struct Smem {
  alignas(1024) Stage st[S];
  alignas(16) Prep pb[PB];
  alignas(16) float fbuf[K];
  uint64_t full[S], empty[S], acc_full[NB], acc_empty[NB], prep_full[PB],
      prep_empty[PB];
  Rec rec[MAXREC];
  int16_t tl[MAXT];  // tokens that have a local route
  uint8_t has[MAXT];
  int wt[PWARPS];
  int rx[8], rrow[8];  // prep: routes of the current token (expert, permuted
                       // row; expert < 0: not local)
  float rtw[8];
  float red[4];
  int nt, claim;
  uint32_t tmem_base;
};

__device__ __forceinline__ uint32_t tmem_ld1(uint32_t a) {
  uint32_t v;
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%1];"
               : "=r"(v)
               : "r"(a)
               : "memory");
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
  return v;
}
__device__ __forceinline__ void tmem_st1(uint32_t a, uint32_t v) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0], {%1};" ::"r"(a),
               "r"(v)
               : "memory");
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
}

__global__ void __launch_bounds__(THREADS, 1) sparse_down_mxfp8_fused_kernel(
    const uint8_t* __restrict__ g1, const uint8_t* __restrict__ g1sf,
    const int* __restrict__ ids, const int* __restrict__ pidx,
    const float* __restrict__ tw, int T, int topk, int local_offset,
    int experts, const uint8_t* __restrict__ w8,
    const uint8_t* __restrict__ wsf, const float* __restrict__ nw, float eps,
    __nv_bfloat16* __restrict__ out, float* __restrict__ sqp,
    unsigned long long* __restrict__ zc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  extern __shared__ uint8_t smem_raw[];
  Smem& sm = *reinterpret_cast<Smem*>(
      smem_raw + ((1024 - (smem_u32(smem_raw) & 1023)) & 1023));
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const int G = gridDim.x;
  for (int x = tid; x < S * (QB * 32 + 32);
       x += THREADS)  // B / scale tiles: rows of tokens 1..15 stay zero
    reinterpret_cast<uint4*>(sm.st[x / (QB * 32 + 32)].b)[x % (QB * 32 + 32)] =
        make_uint4(0, 0, 0, 0);
  if (warp == MMA_WARP) {
    asm volatile(
        "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;" ::
            "r"(smem_u32(&sm.tmem_base))
        : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::
                     : "memory");
  }
  if (tid == 0) {
    for (int s = 0; s < S; ++s)
      mbar_init(&sm.full[s], 33), mbar_init(&sm.empty[s], 1);
    for (int b = 0; b < NB; ++b)
      mbar_init(&sm.acc_full[b], 1), mbar_init(&sm.acc_empty[b], 128);
    for (int b = 0; b < PB; ++b)
      mbar_init(&sm.prep_full[b], PREP_THREADS),
          mbar_init(&sm.prep_empty[b], 1 + 4 + LWARPS);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  // Routing outputs only (the routing kernel finished before GEMM1 started):
  // which tokens have a local route.
  for (int t = tid; t < T; t += THREADS) {
    int h = 0;
    for (int k = 0; k < topk; ++k) {
      const int e = ids[t * topk + k] - local_offset;
      h |= int(e >= 0 && e < experts && pidx[t * topk + k] >= 0);
    }
    sm.has[t] = uint8_t(h);
  }
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  if (warp == 0) {
    int carry = 0;
    for (int base = 0; base < T; base += 32) {
      const int t = base + lane;
      const bool on = t < T && sm.has[t];
      const uint32_t m = __ballot_sync(~0u, on);
      if (on) sm.tl[carry + __popc(m & ((1u << lane) - 1))] = int16_t(t);
      carry += __popc(m);
    }
    if (lane == 0) sm.nt = carry;
  }
  __syncthreads();
  const uint32_t tmem = sm.tmem_base;
  const int U = sm.nt * UPT;
  const int Bg = min(16, max(1, U / (4 * G)));
  const int NG = (U + Bg - 1) / Bg;

  if (warp >= PREP_WARP) {  // ----------------------------------------------------------------
                            // prep
    const int pw = warp - PREP_WARP, ptid = tid - PREP_WARP * 32;
    unsigned long long launch = 0;
    if (ptid == 0)
      launch = atomicAdd(
          &zc[1], 1ull);  // generation: consumed only for the second claim
    bool have_gen = false, waited = false;
    unsigned long long* wq = nullptr;
    int next = blockIdx.x, pc = 0, used = 0, nrec = 0;
    for (;;) {
      if (ptid == 0) {
        const int c = next;
        sm.claim = c;
        if (c < NG && NG > G && used + 2 * Bg * topk <= CAP &&
            nrec + 4 * topk <= MAXREC) {
          if (!have_gen) {
            const int gen = int(launch / G);
            if (launch % G == 0)
              atomicExch(&zc[2 + (gen + 1) % 2],
                         0ull);  // the next launch's slot (prev. launch done)
            wq = &zc[2 + gen % 2], have_gen = true;
          }
          next =
              G + int(atomicAdd(
                      wq, 1ull));  // in flight while this granule is prepared
        } else {
          next = NG;
        }
      }
      named_sync(1, PREP_THREADS);
      const int c = sm.claim;
      if (c >= NG) {  // no more work: publish the terminator
        const int b = pc % PB;
        if (pc >= PB) mbar_wait(&sm.prep_empty[b], (pc / PB - 1) & 1);
        if (ptid == 0) sm.pb[b].nb = -1;
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        mbar_arrive(&sm.prep_full[b]);
        if (ptid == 0 && !have_gen &&
            launch % G == 0)  // reset duty even when this CTA never claimed
          atomicExch(&zc[2 + (int(launch / G) + 1) % 2], 0ull);
        break;
      }
      for (int u = c * Bg, uend = min(U, u + Bg); u < uend;) {
        const int s0 = u % UPT, ns = min(uend - u, UPT - s0),
                  t = sm.tl[u / UPT];
        u += ns;
        if (ptid < 8) {
          int e = -1, p = 0;
          float g = 0.f;
          if (ptid < topk) {
            e = ids[t * topk + ptid] - local_offset, p = pidx[t * topk + ptid],
            g = tw[t * topk + ptid];
            if (e >= experts || p < 0) e = -1;
          }
          sm.rx[ptid] = e, sm.rrow[ptid] = p, sm.rtw[ptid] = g;
        }
        named_sync(1, PREP_THREADS);
        int lastk = -1;
        for (int k = 0; k < 8; ++k)
          if (sm.rx[k] >= 0) lastk = k;
  #pragma unroll 1
        for (int k = 0; k <= lastk; ++k) {
          const int x = sm.rx[k];
          if (x < 0) continue;
          const int64_t row = sm.rrow[k];
          const int b = pc % PB;
          Prep& P = sm.pb[b];
          if (pc >= PB) mbar_wait(&sm.prep_empty[b], (pc / PB - 1) & 1);
          if (!waited) {
            asm volatile("griddepcontrol.wait;" ::
                             : "memory");  // first read of GEMM1's output
            waited = true;
          }
          const int ch0 = ptid * 16;
          const uint4 a =
              __ldg(reinterpret_cast<const uint4*>(g1 + row * K + ch0));
          const float sc = e8m0_to_f(__ldg(g1sf + sf_r8c4(row, ch0 / 32)));
          const uint32_t bits = nz_bits(a);
          const int cnt = __popc(bits);
          int incl = cnt;
  #pragma unroll
          for (int d = 1; d < 32; d *= 2) {
            const int y = __shfl_up_sync(~0u, incl, d);
            if (lane >= d) incl += y;
          }
          if (lane == 31) sm.wt[pw] = incl;
          named_sync(1, PREP_THREADS);
          int base = incl - cnt, nk = 0;
  #pragma unroll
          for (int w = 0; w < PWARPS; ++w) {
            const int c2 = sm.wt[w];
            nk += c2;
            if (w < pw) base += c2;
          }
          const int np = (nk + 31) / 32 * 32;
          float xv[16];
          dequant16_e4m3(a, sc, xv);
          int rank = 0;
  #pragma unroll
          for (int j = 0; j < 16; ++j)
            if ((bits >> j) & 1)
              P.kl[base + rank] = int16_t(ch0 + j),
                          sm.fbuf[base + rank] = xv[j], ++rank;
          if (nk + ptid < np)
            P.kl[nk + ptid] = 0,
                      sm.fbuf[nk + ptid] =
                          0.f;  // pads: channel 0 with zero activation
          named_sync(1, PREP_THREADS);
          const bool live = 16 * ptid < np;
  #pragma unroll
          for (int j = 0; j < 16; j += 4) {
            const float4 f =
                live ? *reinterpret_cast<const float4*>(&sm.fbuf[16 * ptid + j])
                     : make_float4(0.f, 0.f, 0.f, 0.f);
            xv[j] = f.x, xv[j + 1] = f.y, xv[j + 2] = f.z, xv[j + 3] = f.w;
          }
          uint32_t q[4], ex;
          quant16f(xv, q, ex);
          if (live) {
            *reinterpret_cast<uint4*>(&P.qb[16 * ptid]) =
                make_uint4(q[0], q[1], q[2], q[3]);
            if (!(ptid & 1)) P.ex[ptid / 2] = uint8_t(ex);
          }
          if (ptid == 0)
            P.nb = np / 32, P.x = x, P.tok = t, P.s0 = s0, P.ns = ns,
            P.route = t * topk + k, P.last = int(k == lastk), P.tw = sm.rtw[k];
          named_sync(1,
                     PREP_THREADS);  // fbuf / wt are reused by the next route
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          mbar_arrive(&sm.prep_full[b]);
          ++pc, ++nrec, used += ns;
        }
      }
    }
  } else if (warp >= LOAD_WARP) {  // ------------------------------------------------------
                                   // weight loaders
    const int lw = warp - LOAD_WARP, lr = lane / 8, lc = lane % 8;
    int i = 0;
    for (int pc = 0;; ++pc) {
      const Prep& P = sm.pb[pc % PB];
      mbar_wait(&sm.prep_full[pc % PB], (pc / PB) & 1);
      const int nb = P.nb;
      if (nb < 0) break;
      const uint8_t* wx = w8 + int64_t(P.x) * K * N + 16 * lc;
      const uint8_t* ws = wsf + int64_t(P.x) * N;
      const int s0 = P.s0, s1 = s0 + P.ns;
      for (int s = s0; s < s1; ++s) {
        for (int j = 0; j < nb; j += QB, ++i) {
          if (i % LWARPS != lw) continue;
          const int st = i % S, nq = min(QB, nb - j);
          if (i >= S) mbar_wait(&sm.empty[st], i / S - 1);
          Stage& Tt = sm.st[st];
          if (lane == 0) {
            mbar_arrive_expect(&sm.full[st], j == 0 ? 512 : 0);
            if (j == 0)
              bulk(smem_u32(Tt.sfa), ws + (s / 4) * 512, 512, &sm.full[st]);
            *reinterpret_cast<uint32_t*>(Tt.sfb[0]) =
                *reinterpret_cast<const uint32_t*>(&P.ex[j]);
          }
          if (lane < 2 * nq)
            *reinterpret_cast<uint4*>(Tt.b[lane / 2][lane % 2][0]) =
                *reinterpret_cast<const uint4*>(&P.qb[32 * j + 16 * lane]);
          // one warp instruction = 4 kept rows x 128 contiguous bytes (4 full
          // L2 lines)
          const int16_t* kl = &P.kl[32 * j + lr];
          const uint32_t d0 = smem_u32(Tt.a) + (uint32_t(lc) << 4);
  #pragma unroll 1
          for (int r4 = 0; r4 < nq * 32; r4 += 4) {
            const int r = r4 + lr,
                      rb = r %
                           32;  // row r of the stage = block r / 32, k index rb
            cpa16(d0 + (r / 32) * TB + (rb / 8) * ATOM + (rb % 8) * 128 +
                      ((uint32_t(lc ^ (rb % 8)) << 4) - (uint32_t(lc) << 4)),
                  wx + int64_t(kl[r4]) * N + s * SL);
          }
          cpa_arrive(&sm.full[st]);
        }
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(&sm.prep_empty[pc % PB]);
    }
  } else if (warp == MMA_WARP) {  // -------------------------------------------------------
                                  // MMA issue
    const uint32_t idesc0 =
        (1u << 15) | ((TCH / 8) << 17) | (1u << 23) | (8u << 24);
    int i = 0, jc = 0, cur = 1;
    for (int pc = 0;; ++pc) {
      const Prep& P = sm.pb[pc % PB];
      mbar_wait(&sm.prep_full[pc % PB], (pc / PB) & 1);
      const int nb = P.nb;
      if (nb < 0) break;
      const int s0 = P.s0, s1 = s0 + P.ns;
      for (int s = s0; s < s1; ++s, ++jc) {
        if (jc >= NB) mbar_wait(&sm.acc_empty[jc % NB], (jc / NB - 1) & 1);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        const uint32_t acc = tmem + (jc % NB) * TCH;
        for (int j = 0; j < nb; j += QB, ++i) {
          const int st = i % S, nq = min(QB, nb - j);
          const Stage& Tt = sm.st[st];
          mbar_wait(&sm.full[st], i / S);
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
          cur ^= int(j == 0);
          const uint32_t sf = tmem + SFA0 + cur * 4,
                         sfbc = tmem + SFB0 + (i % 2) * 4;
          if (lane == 0) {
            if (j == 0) tmem_cp_sf(sf, smem_u32(Tt.sfa));
            tmem_cp_sf(sfbc, smem_u32(Tt.sfb));
  #pragma unroll
            for (int q = 0; q < QB; ++q)
              if (q < nq)
                mma_mx(acc, desc(smem_u32(Tt.a[q]), 16384, ATOM, 2),
                       desc(smem_u32(Tt.b[q]), TCH * 16, 128, 0), sf, sfbc,
                       idesc0 | (uint32_t(s % 4) << 29) | (uint32_t(q) << 4),
                       j + q > 0);
            commit(&sm.empty[st]);
          }
          __syncwarp();
        }
        if (lane == 0) commit(&sm.acc_full[jc % NB]);
        __syncwarp();
      }
      if (lane == 0) mbar_arrive(&sm.prep_empty[pc % PB]);
      __syncwarp();
    }
  } else {  // -------------------------------------------------------------------------------
            // epilogue + finalize
    for (int t = blockIdx.x; t < T;
         t += G)  // tokens without a local route: zero row (routing-only,
                  // before GEMM1 ends)
      if (!sm.has[t]) {
        uint4* o = reinterpret_cast<uint4*>(out + int64_t(t) * N);
        for (int x = tid; x < N / 8; x += 128) o[x] = make_uint4(0, 0, 0, 0);
      }
    const uint32_t trow = uint32_t(32 * warp) << 16;
    int slot = 0, nrec = 0, jc = 0;
    for (int pc = 0;; ++pc) {
      const Prep& P = sm.pb[pc % PB];
      mbar_wait(&sm.prep_full[pc % PB], (pc / PB) & 1);
      const int nb = P.nb;
      if (nb < 0) break;
      const int x = P.x, s0 = P.s0, ns = P.ns, route = P.route;
      if (tid == 0) {
        Rec& R = sm.rec[nrec];
        R.base = slot, R.ns = ns, R.s0 = s0, R.tok = P.tok, R.route = route,
        R.last = P.last, R.tw = P.tw;
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(&sm.prep_empty[pc % PB]);
      const float* gp = nw + int64_t(x) * N + tid;
      for (int q = 0; q < ns; ++q, ++jc, ++slot) {
        const int s = s0 + q;
        const float g = __ldg(gp + s * SL);  // in flight while the MMAs run
        mbar_wait(&sm.acc_full[jc % NB], (jc / NB) & 1);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        const uint32_t raw = tmem_ld1(tmem + (jc % NB) * TCH + trow);
        const float xv = nb > 0 ? __uint_as_float(raw) : 0.f;
        tmem_st1(tmem + ST0 + slot + trow, __float_as_uint(xv * g));
        float ss = xv * xv;
  #pragma unroll
        for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(~0u, ss, o);
        if (lane == 0) sm.red[warp] = ss;
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        named_sync(2, 128);
        if (tid == 0)
          sqp[int64_t(route) * UPT + s] =
              (sm.red[0] + sm.red[1]) + (sm.red[2] + sm.red[3]);
        named_sync(2, 128);
        mbar_arrive(&sm.acc_empty[jc % NB]);
      }
      ++nrec;
    }
    // every (unit, route) of this CTA is parked in tensor memory and its
    // partial is written: wait for the grid
    __threadfence();
    named_sync(2, 128);
    if (tid == 0) {
      const unsigned long long old = atomicAdd(&zc[4], 1ull),
                               tgt = (old / G + 1) * G;
      unsigned long long cc;
      do
        asm volatile("ld.acquire.gpu.global.u64 %0, [%1];"
                     : "=l"(cc)
                     : "l"(&zc[4])
                     : "memory");
      while (cc < tgt);
    }
    named_sync(2, 128);
  #pragma unroll 1
    for (int r = 0; r < nrec;
         ++r) {  // per record: rsqrt(mean of squares over the whole row + eps)
      float ss = 0.f;
      if (tid < UPT) ss = sqp[int64_t(sm.rec[r].route) * UPT + tid];
  #pragma unroll
      for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(~0u, ss, o);
      if (lane == 0) sm.red[warp] = ss;
      named_sync(2, 128);
      if (tid == 0)
        sm.rec[r].r = rsqrtf((sm.red[0] + sm.red[1]) / float(N) + eps);
      named_sync(2, 128);
    }
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    int g0 = 0;
  #pragma unroll 1
    for (int r = 0; r < nrec; ++r) {
      if (!sm.rec[r].last) continue;
      const int ns = sm.rec[g0].ns;
      __nv_bfloat16* o =
          out + int64_t(sm.rec[g0].tok) * N + sm.rec[g0].s0 * SL + tid;
  #pragma unroll 1
      for (int q = 0; q < ns; ++q) {
        float acc = 0.f;
  #pragma unroll 1
        for (int rr = g0; rr <= r; ++rr) {
          const float v = __uint_as_float(
              tmem_ld1(tmem + ST0 + sm.rec[rr].base + q + trow));
          acc = fmaf(sm.rec[rr].tw,
                     __bfloat162float(__float2bfloat16(v * sm.rec[rr].r)), acc);
        }
        o[q * SL] = __float2bfloat16(acc);
      }
      g0 = r + 1;
    }
  }
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  if (warp == MMA_WARP) {
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    asm volatile(
        "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" ::"r"(tmem)
        : "memory");
  }
#endif
}

}  // namespace

struct SparseDownFusedArgs {
  const uint8_t *g1, *g1sf;
  const int *ids, *pidx;
  const float* tw;
  int T, topk, local_offset, experts;
  const uint8_t *w8, *wsf;
  const float* nw;
  float eps;
  void* out;
  float* sqp;
  unsigned long long* zc;
  int ctas;
};
int sparse_down_fused_capacity_tokens(int ctas, int topk) {
  return ctas * CAP / (topk * UPT);
}
cudaError_t sparse_down_fused_launch(const SparseDownFusedArgs& a,
                                     cudaStream_t stream, bool pdl) {
  static bool init = false;
  const int smem = int(sizeof(Smem)) + 1024;
  if (!init) {
    cudaError_t e =
        cudaFuncSetAttribute(sparse_down_mxfp8_fused_kernel,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (e != cudaSuccess) return e;
    init = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(a.ctas), cfg.blockDim = dim3(THREADS),
  cfg.dynamicSmemBytes = smem, cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr, cfg.numAttrs = pdl ? 1 : 0;
  return cudaLaunchKernelEx(
      &cfg, sparse_down_mxfp8_fused_kernel, a.g1, a.g1sf, a.ids, a.pidx, a.tw,
      a.T, a.topk, a.local_offset, a.experts, a.w8, a.wsf, a.nw, a.eps,
      reinterpret_cast<__nv_bfloat16*>(a.out), a.sqp, a.zc);
}
