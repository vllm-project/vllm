// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Activation-sparse GEMM2 for FlashInfer's TRT-LLM routed MoE, writing FP32
// route rows (finalized by finalize_rows.cu). Reads GEMM1's fused ReLU² +
// MXFP8 output (E4M3 [rows, K] + R8c4 E8M0 scales) in TRT-LLM's permuted,
// per-expert-padded row layout, and its routing (topk ids,
// expanded_idx_to_permuted_idx); writes FP32 rows at the same permuted
// positions. Only valid route rows are zeroed.
//
// Weights: E4M3 [E, K, N], one E8M0 scale per (expert, column).
// Unit = (chunk of <= 16 tokens of one expert, column slice of SLICE, K-slice
//   of KC channels), K-slices innermost. A piece = (chunk, K-slice): its kept
//   channels are the union over the chunk's tokens, packed in channel order
//   into 32-row blocks and re-quantized per packed block. Consecutive units of
//   one (chunk, slice) accumulate in tensor memory and are written once
//   (red.add where a K range is split, so FP32 summation order varies between
//   runs).
// Claims: the prep warps of each CTA claim units from a per-launch counter and
//   publish the prep (kept list, packed B) in a buffer that the loaders, MMA
//   and epilogue consume in order. Counters zc (int64[8], zeroed once): [0]
//   zero barrier, [1] launch counter (gen = old / G), [2 + gen % 2] claims.
// PDL: everything that depends only on routing (per-expert ranges, chunk
//   prefixes, counters, output zeroing + zero barrier) runs before
//   griddepcontrol.wait; only the prep warps wait, before reading GEMM1's
//   output.
// Warps: 0-3 epilogue, 4 MMA, 5-8 weight loaders, 9-16 prep (one warp per
//   token row, lane = 16 channels). Grid = SMs, one CTA per SM.
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cstdio>

namespace {

constexpr int K = 4096, N = 8192, MAX_EXPERTS = 256;
constexpr int KSL = 8, KC = K / KSL,
              GPS = KC /
                    32;  // K-slices, channels per slice, max blocks per slice
constexpr int SLICE = 1024, SLICES = N / SLICE, TILES = SLICE / 128, TCH = 16,
              ATOM = 1024, TB = 4 * ATOM;
constexpr int LWARPS = 4, PWARPS = 8, MMA_WARP = 4, LOAD_WARP = 5,
              PREP_WARP = LOAD_WARP + LWARPS;
constexpr int THREADS = (PREP_WARP + PWARPS) * 32, PREP_THREADS = PWARPS * 32;
constexpr int ACC_COLS = TILES * TCH, NB = 2, PB = 2;
static_assert(NB * ACC_COLS + 2 * TILES + 8 <= 512 && TILES % 4 == 0,
              "tensor memory");
static_assert(KC / 16 == 32,
              "prep: one warp per token row, lane = 16 channels");

struct Stage {
  uint8_t a[TILES][TB];                      // A: E4M3, MN-major, 128B swizzle
  uint8_t sfa[SLICE < 1024 ? 1024 : SLICE];  // weight column scales (tcgen05.cp
                                             // layout), first SLICE bytes used
};
struct alignas(1024)
    Prep {  // one piece (token chunk x K-slice), built by the prep warps
  uint8_t b[GPS][2][TCH][16];  // packed block j: B tile [K half][token][16 B],
                               // K-major no swizzle
  uint8_t sfb[GPS / 4][32][16];  // block quad j / 4: token t's scale of block j
                                 // at byte j % 4 (rows >= 16 zero)
  int16_t kl[KC];                // packed position -> channel
  int64_t r0;
  int nb, x, sl, tokens, unit;  // unit < 0: no more work
};
static_assert(sizeof(Stage) % 1024 == 0 && sizeof(Prep) % 16 == 0, "alignment");
constexpr int S =
    (227 * 1024 - 1024 - PB * int(sizeof(Prep)) - PWARPS * KC * 4 - 6 * 1024) /
    int(sizeof(Stage));
static_assert(LWARPS <= S, "empty-barrier parity aliasing");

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
  alignas(1024) Prep pb[PB];
  float fbuf[PWARPS][KC];
  uint64_t full[S], empty[S], acc_full[NB], acc_empty[NB], prep_full[PB],
      prep_empty[PB];
  int64_t off[MAX_EXPERTS + 1];  // first permuted row of each expert
  int cn[MAX_EXPERTS];           // valid rows of each expert
  int mn[MAX_EXPERTS];
  int cp[MAX_EXPERTS + 1];  // prefix of token chunks per expert
  uint32_t gmask[GPS];
  unsigned long long zero_target;
  int claim, gen;
  int fp[MAX_EXPERTS + 1];  // prefix of FULL (16-token) chunks per expert
  int part[MAX_EXPERTS];    // experts with a partial last chunk, by remainder
                            // descending
  int nfull, npart;
  int rr[MAX_EXPERTS];  // remainder (tokens of the partial last chunk) per
                        // expert
  float fsq[4][8];
  int frow[8], fe[8];
  float fg[8];
  uint32_t tmem_base;
};

struct Unit {
  int x, chunk, ks, sl, q;
  int64_t r0;
  int tokens;
};
__device__ __forceinline__ Unit unit_at17(const Smem& sm, int u, int experts,
                                          int lane) {
  Unit v;
  const int cq = u / (SLICES * KSL), rem = u % (SLICES * KSL);
  v.sl = rem / KSL, v.ks = rem % KSL, v.q = cq * KSL + v.ks;
  int x;
  if (cq < sm.nfull) {
    x = 0;
    for (int base = 0;; base += 32) {
      const uint32_t m = __ballot_sync(
          ~0u, base + lane < experts && sm.fp[base + lane + 1] <= cq);
      x += __popc(m);
      if (m != ~0u) break;
    }
    v.chunk = cq - sm.fp[x];
  } else {
    x = sm.part[cq - sm.nfull];
    v.chunk = sm.cn[x] / TCH;
  }
  v.x = x;
  v.r0 = sm.off[x] + int64_t(v.chunk) * TCH;
  v.tokens = min(TCH, sm.cn[x] - v.chunk * TCH);
  return v;
}
__device__ __forceinline__ Unit unit_at(const Smem& sm, int u, int experts,
                                        int lane) {
  Unit v;
  // order (chunk, column slice, K-slice), K-slice innermost: a CTA's
  // consecutive units of one (chunk, slice) form a segment that accumulates in
  // tensor memory and is written once (seg = u / KSL)
  const int cq = u / (SLICES * KSL), rem = u % (SLICES * KSL);
  v.sl = rem / KSL, v.ks = rem % KSL, v.q = cq * KSL + v.ks;
  int x = 0;
  for (int base = 0;; base += 32) {
    const uint32_t m = __ballot_sync(
        ~0u, base + lane < experts && sm.cp[base + lane + 1] <= cq);
    x += __popc(m);
    if (m != ~0u) break;
  }
  v.x = x, v.chunk = cq - sm.cp[x];
  v.r0 = sm.off[x] + int64_t(v.chunk) * TCH;
  v.tokens = min(TCH, sm.cn[x] - v.chunk * TCH);
  return v;
}

template <int TT>
__device__ __forceinline__ void tmem_ld(uint32_t a, uint32_t* v) {
  if constexpr (TT == 1)
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%1];"
                 : "=r"(v[0])
                 : "r"(a)
                 : "memory");
  else if constexpr (TT == 2)
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x2.b32 {%0,%1}, [%2];"
                 : "=r"(v[0]), "=r"(v[1])
                 : "r"(a)
                 : "memory");
  else if constexpr (TT == 4)
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x4.b32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3])
                 : "r"(a)
                 : "memory");
  else if constexpr (TT == 8)
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]),
          "=r"(v[5]), "=r"(v[6]), "=r"(v[7])
        : "r"(a)
        : "memory");
  else
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
        : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]),
          "=r"(v[5]), "=r"(v[6]), "=r"(v[7]), "=r"(v[8]), "=r"(v[9]),
          "=r"(v[10]), "=r"(v[11]), "=r"(v[12]), "=r"(v[13]), "=r"(v[14]),
          "=r"(v[15])
        : "r"(a)
        : "memory");
}
template <int TT>
__device__ __forceinline__ void epilogue_r(uint32_t taddr, float* dst,
                                           int tokens) {
  constexpr int BT = 32 / TT < TILES ? 32 / TT : TILES;
#pragma unroll 1
  for (int m0 = 0; m0 < TILES; m0 += BT) {
    uint32_t v[BT][TT];
#pragma unroll
    for (int b = 0; b < BT; ++b) tmem_ld<TT>(taddr + (m0 + b) * TCH, v[b]);
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
    for (int b = 0; b < BT; ++b)
#pragma unroll
      for (int t = 0; t < TT; ++t)
        if (t < tokens)
          asm volatile("red.global.add.f32 [%0], %1;" ::"l"(
                           dst + int64_t(t) * N + (m0 + b) * 128),
                       "f"(__uint_as_float(v[b][t]))
                       : "memory");
  }
}

__global__ void __launch_bounds__(THREADS, 1) sparse_down_mxfp8_rows_kernel(
    const uint8_t* __restrict__ g1, const uint8_t* __restrict__ g1sf,
    const int* __restrict__ ids, const int* __restrict__ pidx, int routes,
    int local_offset, int experts, const uint8_t* __restrict__ w8,
    const uint8_t* __restrict__ wsf, float* __restrict__ out,
    unsigned long long* __restrict__ zc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  extern __shared__ uint8_t smem_raw[];
  Smem& sm = *reinterpret_cast<Smem*>(
      smem_raw + ((1024 - (smem_u32(smem_raw) & 1023)) & 1023));
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const int G = gridDim.x;
  for (int x = tid; x < PB * (GPS / 4) * 32; x += THREADS)
    reinterpret_cast<uint4*>(
        sm.pb[x / ((GPS / 4) * 32)].sfb)[x % ((GPS / 4) * 32)] =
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
  for (int x = tid; x < experts; x += THREADS)
    sm.cn[x] = 0, sm.mn[x] = 0x7fffffff;
  __syncthreads();
  for (int r = tid; r < routes;
       r += THREADS) {  // expert rows are contiguous in TRT's permuted layout
    const int e = ids[r] - local_offset, p = pidx[r];
    if (e >= 0 && e < experts && p >= 0)
      atomicAdd(&sm.cn[e], 1), atomicMin(&sm.mn[e], p);
  }
  __syncthreads();
  for (int x = tid; x < experts; x += THREADS)
    sm.off[x] = sm.cn[x] ? sm.mn[x] : 0;
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  if (warp == 0) {  // token chunks per expert, prefix
    int carry = 0;
    for (int base = 0; base < experts; base += 32) {
      const int x = base + lane;
      const int c = x < experts ? (sm.cn[x] + TCH - 1) / TCH : 0;
      int incl = c;
  #pragma unroll
      for (int d = 1; d < 32; d *= 2) {
        const int y = __shfl_up_sync(~0u, incl, d);
        if (lane >= d) incl += y;
      }
      if (x < experts) sm.cp[x + 1] = carry + incl;
      carry += __shfl_sync(~0u, incl, 31);
    }
    if (lane == 0) sm.cp[0] = 0;
  } else if (warp == 1) {  // full chunks per expert (prefix); partial chunks in
                           // expert order (ranked below if needed)
    int carry = 0, pcarry = 0;
    for (int base = 0; base < experts; base += 32) {
      const int x = base + lane;
      const int64_t n = x < experts ? sm.cn[x] : 0;
      const int c = int(n / TCH), r = int(n % TCH);
      int incl = c;
  #pragma unroll
      for (int d = 1; d < 32; d *= 2) {
        const int y = __shfl_up_sync(~0u, incl, d);
        if (lane >= d) incl += y;
      }
      const uint32_t pm = __ballot_sync(~0u, r > 0);
      if (x < experts) {
        sm.fp[x + 1] = carry + incl, sm.rr[x] = r;
        if (r > 0) sm.part[pcarry + __popc(pm & ((1u << lane) - 1))] = x;
      }
      carry += __shfl_sync(~0u, incl, 31), pcarry += __popc(pm);
    }
    if (lane == 0) sm.fp[0] = 0, sm.nfull = carry, sm.npart = pcarry;
  }
  __syncthreads();
  if ((sm.nfull + sm.npart) * KSL * SLICES >
      G) {  // several units per CTA: claim the expensive ones first
    int x = -1, rank = 0;
    if (tid < sm.npart) {
      x = sm.part[tid];
      const int r = sm.rr[x];
      for (int k = 0; k < sm.npart; ++k) {
        const int y = sm.part[k], ry = sm.rr[y];
        rank += ry > r || (ry == r && y < x);
      }
    }
    __syncthreads();
    if (x >= 0) sm.part[rank] = x;
    __syncthreads();
  }
  const uint32_t tmem = sm.tmem_base;
  const int U = sm.cp[experts] * KSL * SLICES;

  if (warp >= PREP_WARP) {  // ----------------------------------------------------------------
                            // prep
    const int pw = warp - PREP_WARP, ptid = tid - PREP_WARP * 32, gl = lane / 2,
              h = lane & 1;
    unsigned long long launch = 0;
    if (ptid == 0)
      launch = atomicAdd(
          &zc[1], 1ull);  // generation: consumed only for the second claim
    bool have_gen = false;
    unsigned long long* wq = nullptr;
    // first unit static (= CTA index: no claim latency on the critical path;
    // bs1 never touches the counter), later units claimed dynamically from G on
    int next = blockIdx.x;
    for (int pc = 0;; ++pc) {
      const int b = pc % PB;
      Prep& P = sm.pb[b];
      if (ptid == 0) {
        const int c = next;
        sm.claim = c;
        if (c < U && U > G) {
          if (!have_gen) {
            const int gen = int(launch / G);
            if (launch % G == 0)
              atomicExch(&zc[2 + (gen + 1) % 2],
                         0ull);  // the next launch's slot (prev. launch done)
            wq = &zc[2 + gen % 2], have_gen = true;
          }
          next = G + int(atomicAdd(
                         wq, 1ull));  // in flight while this unit is prepared
        } else {
          next = U;
        }
      }
      if (pc >= PB) mbar_wait(&sm.prep_empty[b], (pc / PB - 1) & 1);
      if (ptid < GPS) sm.gmask[ptid] = 0;
      named_sync(1, PREP_THREADS);
      const int u = sm.claim;
      if (u >= U) {  // no more work: publish the terminator
        if (ptid == 0) P.unit = -1;
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        mbar_arrive(&sm.prep_full[b]);
        if (ptid == 0 && !have_gen &&
            launch % G == 0)  // reset duty even when this CTA never claimed
          atomicExch(&zc[2 + (int(launch / G) + 1) % 2], 0ull);
        break;
      }
      const Unit v = unit_at17(sm, u, experts, lane);
      const int ch0 = v.ks * KC + lane * 16;
      const int64_t rx = 0;
      if (pc == 0)
        asm volatile("griddepcontrol.wait;" ::
                         : "memory");  // first read of GEMM1's output
      uint32_t bits = 0;
      for (int t = pw; t < v.tokens; t += PWARPS) {
        bits |= nz_bits(__ldg(
            reinterpret_cast<const uint4*>(g1 + ((v.r0 + t) ^ rx) * K + ch0)));
      }
      const uint32_t other = __shfl_xor_sync(~0u, bits, 1);
      if (!h && (bits | other)) atomicOr(&sm.gmask[gl], bits | (other << 16));
      named_sync(1, PREP_THREADS);
      const uint32_t mw = sm.gmask[gl], mh = h ? mw >> 16 : mw & 0xffff;
      const int cnt = __popc(mh);
      int incl = cnt;
  #pragma unroll
      for (int d = 1; d < 32; d *= 2) {
        const int y = __shfl_up_sync(~0u, incl, d);
        if (lane >= d) incl += y;
      }
      const int base = incl - cnt, nk = __shfl_sync(~0u, incl, 31),
                np = (nk + 31) / 32 * 32;
      if (pw == 0) {
        int rank = 0;
  #pragma unroll
        for (int j = 0; j < 16; ++j)
          if ((mh >> j) & 1) P.kl[base + rank++] = int16_t(ch0 + j);
        if (nk + lane < np) P.kl[nk + lane] = int16_t(v.ks * KC);
        if (lane == 0)
          P.nb = np / 32, P.x = v.x, P.sl = v.sl, P.tokens = v.tokens,
          P.r0 = v.r0, P.unit = u;
      }
      for (int t = pw; t < v.tokens; t += PWARPS) {  // warp = token row
        float x[16];
        const int64_t row = (v.r0 + t) ^ rx;
        const uint4 a =
            __ldg(reinterpret_cast<const uint4*>(g1 + row * K + ch0));
        const float sc = e8m0_to_f(__ldg(g1sf + sf_r8c4(row, ch0 / 32)));
        dequant16_e4m3(a, sc, x);
        int rank = 0;
  #pragma unroll
        for (int j = 0; j < 16; ++j)
          if ((mh >> j) & 1) sm.fbuf[pw][base + rank++] = x[j];
        if (nk + lane < np) sm.fbuf[pw][nk + lane] = 0.f;
        __syncwarp();
        const bool live = 16 * lane < np;
  #pragma unroll
        for (int j = 0; j < 16; j += 4) {
          const float4 f = live ? *reinterpret_cast<const float4*>(
                                      &sm.fbuf[pw][16 * lane + j])
                                : make_float4(0.f, 0.f, 0.f, 0.f);
          x[j] = f.x, x[j + 1] = f.y, x[j + 2] = f.z, x[j + 3] = f.w;
        }
        uint32_t q[4], ex;
        quant16f(x, q, ex);
        if (live) {
          *reinterpret_cast<uint4*>(P.b[gl][h][t]) =
              make_uint4(q[0], q[1], q[2], q[3]);
          if (!h) P.sfb[gl / 4][t][gl % 4] = uint8_t(ex);
        }
        __syncwarp();
      }
      // warp 0 zeroes gmask at the top of the next piece, while a slower prep
      // warp may still read it
      named_sync(1, PREP_THREADS);
      asm volatile("fence.proxy.async.shared::cta;" ::
                       : "memory");  // generic writes -> tensor core reads
      mbar_arrive(&sm.prep_full[b]);
    }
  } else if (warp >= LOAD_WARP) {  // ------------------------------------------------------
                                   // weight loaders
    const int lw = warp - LOAD_WARP, jt = lane / 8, c = lane % 8;
    uint32_t cs[8];
  #pragma unroll
    for (int s8 = 0; s8 < 8; ++s8) cs[s8] = uint32_t((c ^ s8) << 4);
    int i = 0;
    for (int pc = 0;; ++pc) {
      const Prep& P = sm.pb[pc % PB];
      mbar_wait(&sm.prep_full[pc % PB], (pc / PB) & 1);
      if (P.unit < 0) break;
      const int nb = P.nb;
      const uint8_t* we = w8 + int64_t(P.x) * K * N + P.sl * SLICE + 16 * lane;
      const uint8_t* ws = wsf + int64_t(P.x) * N + P.sl * SLICE;
      for (int j = 0; j < nb; ++j, ++i) {
        if (i % LWARPS != lw) continue;
        const int kv = P.kl[j * 32 + lane];
        const int s = i % S;
        if (i >= S) mbar_wait(&sm.empty[s], i / S - 1);
        Stage& T = sm.st[s];
        if (lane == 0) {
          mbar_arrive_expect(&sm.full[s], j == 0 ? SLICE : 0);
          if (j == 0) bulk(smem_u32(T.sfa), ws, SLICE, &sm.full[s]);
        }
        const uint32_t ab = smem_u32(T.a[jt]);
  #pragma unroll
        for (int r = 0; r < 32; ++r) {
          const uint8_t* src = we + int64_t(__shfl_sync(~0u, kv, r)) * N;
          const uint32_t d = ab + (r / 8) * ATOM + (r % 8) * 128 + cs[r % 8];
  #pragma unroll
          for (int hh = 0; hh < SLICE / 512; ++hh)
            cpa16(d + hh * 4 * TB, src + 512 * hh);
        }
        cpa_arrive(&sm.full[s]);
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(&sm.prep_empty[pc % PB]);
    }
  } else if (warp == MMA_WARP) {  // -------------------------------------------------------
                                  // MMA issue
    const uint32_t idesc0 =
        (1u << 15) | ((TCH / 8) << 17) | (1u << 23) | (8u << 24);
    const uint32_t sfa0 = tmem + NB * ACC_COLS, sfb0 = sfa0 + 2 * TILES;
    int i = 0, cur = 1;
    for (int pc = 0;; ++pc) {
      const Prep& P = sm.pb[pc % PB];
      mbar_wait(&sm.prep_full[pc % PB], (pc / PB) & 1);
      if (P.unit < 0) break;
      const int nb = P.nb, sk = pc;
      if (sk >= NB) mbar_wait(&sm.acc_empty[sk % NB], (sk / NB - 1) & 1);
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
      const uint32_t acc = tmem + (sk % NB) * ACC_COLS;
      for (int j = 0; j < nb; ++j, ++i) {
        const int s = i % S;
        const Stage& T = sm.st[s];
        mbar_wait(&sm.full[s], i / S);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        cur ^= int(j == 0);
        const uint32_t sf = sfa0 + cur * TILES, sfbc = sfb0 + (i % 2) * 4;
        const uint32_t idesc = idesc0 | (uint32_t(j & 3) << 4);
        if (lane == 0) {
          if (j == 0)
  #pragma unroll
            for (int cq = 0; cq < TILES / 4; ++cq)
              tmem_cp_sf(sf + 4 * cq, smem_u32(T.sfa) + cq * 512);
          tmem_cp_sf(sfbc, smem_u32(P.sfb[j / 4]));
          const uint64_t bd = desc(smem_u32(P.b[j]), TCH * 16, 128, 0);
  #pragma unroll
          for (int t = 0; t < TILES; ++t)
            mma_mx(acc + t * TCH, desc(smem_u32(T.a[t]), 16384, ATOM, 2), bd,
                   sf + 4 * (t / 4), sfbc, idesc | (uint32_t(t % 4) << 29),
                   j > 0);
          commit(&sm.empty[s]);
        }
        __syncwarp();
      }
      if (lane == 0) {
        commit(&sm.acc_full[sk % NB]);
        commit(&sm.prep_empty[pc % PB]);  // B tiles + scale tiles consumed once
                                          // these MMAs complete
      }
      __syncwarp();
    }
  } else {  // -------------------------------------------------------------------------------
            // epilogue
    {  // zero the output rows of valid local routes (this CTA's share), then
       // count it in the zero barrier
      const int per = (routes + G - 1) / G,
                z0 = min(routes, per * int(blockIdx.x)),
                z1 = min(routes, z0 + per);
      for (int r = z0; r < z1; ++r) {
        const int e = ids[r] - local_offset, p = pidx[r];
        if (e < 0 || e >= experts || p < 0) continue;
        float4* o = reinterpret_cast<float4*>(out + int64_t(p) * N);
        for (int x = tid; x < N / 4; x += 128)
          o[x] = make_float4(0.f, 0.f, 0.f, 0.f);
      }
      __threadfence();
      named_sync(2, 128);
      if (tid == 0) {
        const unsigned long long old = atomicAdd(&zc[0], 1ull);
        sm.zero_target = (old / G + 1) * G;
      }
    }
    bool zero_ok = false;
    for (int pc = 0;; ++pc) {
      const Prep& P = sm.pb[pc % PB];
      mbar_wait(&sm.prep_full[pc % PB], (pc / PB) & 1);
      if (P.unit < 0) break;
      const int nb = P.nb, sl = P.sl, tokens = P.tokens, sk = pc;
      const int64_t r0 = P.r0;
      __syncwarp();
      if (lane == 0) mbar_arrive(&sm.prep_empty[pc % PB]);
      mbar_wait(&sm.acc_full[sk % NB], (sk / NB) & 1);
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
      if (nb > 0) {
        if (!zero_ok) {
          named_sync(2, 128);
          if (tid == 0) {
            const unsigned long long tgt = sm.zero_target;
            unsigned long long cc;
            do
              asm volatile("ld.acquire.gpu.global.u64 %0, [%1];"
                           : "=l"(cc)
                           : "l"(&zc[0])
                           : "memory");
            while (cc < tgt);
          }
          named_sync(2, 128);
          zero_ok = true;
        }
        float* dst = out + r0 * N + sl * SLICE + 32 * warp + lane;
        const uint32_t taddr =
            tmem + (sk % NB) * ACC_COLS + (uint32_t(32 * warp) << 16);
        if (tokens <= 1)
          epilogue_r<1>(taddr, dst, tokens);
        else if (tokens <= 2)
          epilogue_r<2>(taddr, dst, tokens);
        else if (tokens <= 4)
          epilogue_r<4>(taddr, dst, tokens);
        else if (tokens <= 8)
          epilogue_r<8>(taddr, dst, tokens);
        else
          epilogue_r<16>(taddr, dst, tokens);
      }
      asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
      mbar_arrive(&sm.acc_empty[sk % NB]);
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

struct SparseDownRowsArgs {
  const uint8_t *g1, *g1sf;
  const int *ids, *pidx;
  int routes, local_offset, experts;
  const uint8_t *w8, *wsf;
  float* rows;             // FP32 [>= permuted rows, N]
  unsigned long long* zc;  // int64[8], zeroed once, private to this kernel
  int ctas;
};
cudaError_t sparse_down_rows_launch(const SparseDownRowsArgs& a,
                                    cudaStream_t stream, bool pdl) {
  static bool init = false;
  const int smem = int(sizeof(Smem)) + 1024;
  if (!init) {
    cudaError_t e =
        cudaFuncSetAttribute(sparse_down_mxfp8_rows_kernel,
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
  return cudaLaunchKernelEx(&cfg, sparse_down_mxfp8_rows_kernel, a.g1, a.g1sf,
                            a.ids, a.pidx, a.routes, a.local_offset, a.experts,
                            a.w8, a.wsf, a.rows, a.zc);
}
