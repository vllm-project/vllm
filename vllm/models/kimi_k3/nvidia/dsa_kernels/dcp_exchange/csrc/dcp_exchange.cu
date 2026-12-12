// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Kimi K3.1 DSA decode under DCP: NCCL-free exchanges over NVLink symmetric
// memory (Lamport mailboxes, no fences on the fast path).
//
// 1. dcp_topk_merge: exact global top-K over the DCP ranks' local indexer
//    logits by histogram threshold. Each rank histograms its own bf16 logits
//    (16-bit order-preserving keys), the ranks exchange small histogram windows
//    (1 round at 16-bit resolution, or a coarse 1/8-octave round + a 16-key
//    refine round), every rank derives the same K-th key ``tau`` and the same
//    per-rank tie quotas, and each rank emits only its own selected local
//    tokens (as KV slots or local positions) plus their count. The selected
//    set has exactly K tokens: every token with key > tau, plus the ``need``
//    tokens with key == tau that have the smallest GLOBAL token ids (the stock
//    stable merge's rule, independent of the DCP size and interleave). When
//    ties at tau straddle the cut on two or more ranks, one extra round sends
//    each rank's first tied global ids (bounded radix rounds over global ids
//    if a rank has more ties than one message holds). The output is
//    deterministic: tokens above tau in position order, then the selected ties
//    in position order (block scans, no atomics).
//    A rank whose local top-K spans more than the window sends a "below"
//    count; if the boundary falls under such a rank's window the kernel runs
//    further coarse rounds anchored at an agreed top (rare; still exact).
//    Centred 1-round mode (the decode default): each rank's window is centred
//    at its local estimate of tau (its local ceil(K * L / G)-th key) and the
//    message also carries the rank's 256-key bin counts; every CTA of the row
//    resolves tau itself, and a row whose tau falls outside the windows takes
//    one refine round over tau's 256-key bin (2 rounds worst case). With a known
//    rank quota every CTA writes its own tokens and ties (no leader tail).
// 2. dcp_o_exchange: per-row partial outputs [T, H, D] + LSE are pushed to the
//    head owners (rank r owns heads [r*HPR, (r+1)*HPR)) by direct peer stores
//    into sentinel-armed mailboxes; the owner polls, merges the W partials in
//    FP32 with base-2 LSE weights, rounds once to bf16 and re-arms the slots.
//    D = 128 is the post-W_UV design (each rank applies W_UV to its own
//    partial first, 4x fewer bytes than the D = 512 latent design).
//
// Mailbox words carry an 8-bit tag (epoch % 255) in the top byte; 0xFFFFFFFF
// (tag 0xFF) is the armed state. Device epochs make CUDA graph replays carry no
// host state; consumers re-arm what they read. Mailboxes alternate between two
// parities (epoch & 1); a parity may be reused only after every peer finished
// its previous use. topk_merge keeps one epoch per row, advanced by the row's
// leader CTA after each launch that exchanges on the row (consecutive exchanges
// of a row alternate parity, and each one completes only after every peer took
// part in it); it counts modulo 510 = lcm(255, 2), so tag and parity stay
// consistent across the wrap and it never overflows. A (tag, parity) pair thus
// returns every 510 uses of a row: every mailbox word a use may poll is either
// rewritten on every use of the slot or re-armed after it is read. The O exchange
// keeps one parity bit per launch (the last CTA flips it).
// Launches must stay stream-ordered (no PDL overlap between two launches of the
// same exchange).
// A spin timeout (peer missing / desync) records the code in ``err`` and traps:
// it never continues with stale mailbox data.

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include <cstdlib>
#include <map>
#include <utility>

#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

namespace cg = cooperative_groups;

namespace k31dcpx {

constexpr uint32_t kSent = 0xFFFFFFFFu;
constexpr int kMaxW = 16;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kCoarseBins = 4096;  // key >> 4: sign + 8 exponent + 3 mantissa
constexpr int kCoarseWin = 32;     // coarse bins per coarse message (4 octaves)
constexpr int kCoarseWords = 20;   // 2 header + 16 count words, padded to 4
constexpr int kFineWords = 8;      // 16 keys as 8 pair words
constexpr int kG = 1024;           // resolve window (units)
constexpr uint32_t kCountMax = 4095;
// Default cross-rank spin deadline (tests / warmup): a peer that never arrives traps the
// kernel with an error code instead of hanging. Serving raises it (or disables it, 0)
// through set_spin_ns: a peer rank delayed on the host (cold JIT, GC, a P/D handshake)
// must not kill the engine where a stock collective would simply wait.
constexpr long long kSpinNsDefault = 5LL * 1000 * 1000 * 1000;
constexpr int kTieList = 64;     // tied global ids per rank in the tie round
constexpr int kTieBuckets = 64;  // global-id buckets per tie radix round
constexpr int kTieWords = kTieBuckets / 2;
constexpr int kTieStore = kG;    // tied local positions kept in SMEM per row
constexpr int kMaxK = 2048;      // top-k sizes the packed WRITE scan supports
constexpr int kDbgRow = 64;      // per-row dbg stamps (dbg_rows)
constexpr int kPPTile = 16384;   // pre-pass keys per CTA tile (kThreads x 8 x 8)
constexpr int kPPList = 4096;    // pre-pass candidates kept per row
constexpr int kPPCand = 2;       // candidate bound: this many coarse bins below the centre

static __device__ unsigned int g_spin_printed;  // one timeout line per process and GPU
__device__ __forceinline__ void spin_fail(int* err, int code) {
  atomicCAS(err, 0, code);
  __threadfence_system();
  // the trap ends the context before the host can read err: name the kernel family,
  // the code (the wait site) and the SM first (K31_SPIN_TIMEOUT, as k31_spin_guard.cuh)
  if (atomicCAS(&g_spin_printed, 0u, 1u) == 0u) {
    unsigned sm;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    printf("K31_SPIN_TIMEOUT kernel=k31_dcp_exchange site=%d smid=%u block=%d,%d thread=%d\n", code,
           sm, (int)blockIdx.x, (int)blockIdx.y, (int)threadIdx.x);
  }
  __trap();
}

// ------------------------------------------------------------------ memory ops
__device__ __forceinline__ uint4 ld_sys_v4(const uint32_t* p) {
  uint4 v;
  asm volatile("ld.relaxed.sys.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p)
               : "memory");
  return v;
}
__device__ __forceinline__ uint32_t ld_sys(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void st_v4(uint32_t* p, uint4 v) {
  asm volatile("st.relaxed.sys.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(p), "r"(v.x),
               "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}
__device__ __forceinline__ void st_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.relaxed.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void mc_st_v4(uint64_t addr, uint4 v) {
  asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1,%2,%3,%4};" ::"l"(addr),
               "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}
__device__ __forceinline__ long long now_ns() {
  long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
// Whether a spin that started at t0 is past its deadline (spin_ns <= 0: never).
__device__ __forceinline__ bool spin_late(long long spin_ns, long long t0) {
  return spin_ns > 0 && now_ns() - t0 > spin_ns;
}

// bf16 bits -> order-preserving 16-bit key; NaN -> 0 (never selected).
__device__ __forceinline__ uint32_t bf16_key(uint32_t u) {
  u &= 0xFFFFu;
  if ((u & 0x7FFFu) > 0x7F80u) return 0u;
  return (u & 0x8000u) ? (~u & 0xFFFFu) : (u | 0x8000u);
}

__device__ __forceinline__ uint32_t tagw(uint32_t tag, uint32_t payload24) {
  return (tag << 24) | (payload24 & 0xFFFFFFu);
}
__device__ __forceinline__ uint32_t pack2(uint32_t tag, uint32_t a, uint32_t b) {
  a = a > kCountMax ? kCountMax : a;
  b = b > kCountMax ? kCountMax : b;
  return (tag << 24) | (a << 12) | b;
}

// ------------------------------------------------------------------ block scan
// Exclusive prefix over the block (512 threads); returns the total in *total.
__device__ __forceinline__ uint32_t block_excl_scan(uint32_t v, uint32_t* warp_sums,
                                                    uint32_t* total) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  uint32_t x = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    uint32_t y = __shfl_up_sync(0xffffffffu, x, o);
    if (lane >= o) x += y;
  }
  __syncthreads();
  if (lane == 31) warp_sums[warp] = x;
  __syncthreads();
  if (warp == 0) {
    uint32_t s = lane < kWarps ? warp_sums[lane] : 0u;
    uint32_t t = s;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      uint32_t y = __shfl_up_sync(0xffffffffu, t, o);
      if (lane >= o) t += y;
    }
    if (lane < kWarps) warp_sums[lane] = t - s;
    if (lane == kWarps - 1) warp_sums[kWarps] = t;
  }
  __syncthreads();
  uint32_t r = warp_sums[warp] + x - v;
  *total = warp_sums[kWarps];
  __syncthreads();
  return r;
}

// ------------------------------------------------------------------ top-k merge
struct TopkParams {
  const uint16_t* logits;  // bf16 bits [T, lstride]
  int64_t lstride;
  const int* local_len;   // [T]
  const int* global_len;  // [T]
  int* out;               // [T, ostride] (>= K columns)
  int64_t ostride;
  int* out_count;  // [T]
  const int* block_table;  // [B, bt_stride] or null (then out = local positions)
  int64_t bt_stride;
  int block_size, next_n;
  int block_stride;        // slot rows per block-table entry (>= block_size)
  const int* req_of_row;   // [T] request of each row, or null (row / next_n)
  int tie_rank;            // 1: ties at tau to ranks in rank order (no tie round)
  uint32_t* box;          // local mailbox base (u32 words)
  uint64_t mc;            // multicast address of box (0 -> peer stores)
  const uint64_t* peers;  // [W] peer box bases
  int W, rank, K, T, cap, cap1, nw1;  // nw1: 1-round window keys (0 = 2 rounds)
  int w1c;  // 1-round window: 0 ends at the local maximum, 1 centred at the local estimate of tau
  int64_t off_w1, off_c1, off_f1, off_r8, off_r4;
  int64_t off_tl, off_tr, off_tk;  // tie list (kTieList), tie radix (kTieWords), row-0 token (4)
  int interleave;                  // DCP interleave (local position -> global id)
  int small_ctx;
  int* stats;      // optional per-path row counters (see kSt*)
  long long* dbg;  // optional phase timestamps (row 0, leader, tid 0)
  int dbg_rows;     // dbg holds kDbgRow stamps for every row (profiling)
  int pdl;  // launched with programmatic stream serialization: release dependents early
  int* epoch;
  int* ticket;
  int* err;
  int segmax;
  long long spin_ns;  // cross-rank spin deadline (<= 0: none)
  // Pre-pass (pre = 1; see topk_pp_*_kernel): the coarse histogram, centred window
  // counts and candidate list of every row with more than pp_min local keys were
  // computed by the balanced pre-pass kernels; shorter rows run their own passes.
  int pre;
  int pp_min;
  int ring_stages;  // key-streaming ring chunks (segmax == 0)
  uint32_t* pp_hist;  // [cap, kCoarseBins] (zero between uses)
  uint32_t* pp_win;   // [cap, 512] window counts (zero between uses)
  int* pp_lo;         // [cap] window start (written by the last pp_hist tile of a row)
  int* pp_thr;        // [cap] candidate key bound
  int* pp_spare;      // [cap] (reserved)
  int* pp_cn;         // [cap] candidates appended (zero between uses)
  uint32_t* pp_pos;   // [cap, kPPList] candidate local positions
  uint16_t* pp_key;   // [cap, kPPList] candidate keys
};

// A row whose passes come from the pre-pass: more than pp_min local keys (and not
// selected whole). The pre-pass kernels and the merge kernel use this one rule.
__device__ __forceinline__ bool pp_row(const TopkParams& p, int L, int Gl) {
  return p.pre && Gl > p.K && L > p.pp_min;
}

enum Act : int {
  kActNone = 0, kActFine = 1, kActWrite = 3, kActTieHist = 4,
  kActTieWrite = 5, kActDone = 6, kActWriteFast = 7, kActWriteDirect = 8
};
// stats counters (rows)
enum St : int {
  kStRows = 0, kSt1R = 1, kSt2R = 2, kStFallback = 3, kStTieRound = 4, kStTieRadix = 5,
  kStTieWritePass = 6, kStSelectAll = 7
};

struct Ctl {
  int act, lo, n;          // fine histogram request: keys [lo, lo + n)
  int64_t rearm_off;       // WRITE: mailbox words [rearm_off, + rearm_n) to re-arm
  int rearm_n;
  uint32_t tau;            // selected: key > tau, plus the tie quota of key == tau
  int gt, eq;              // this CTA's counts (COUNT / WRITE)
  int gt_off, eq_off;      // this CTA's offsets among the rank's gt tokens / ties
  int tie_lo, tie_w;       // TIEHIST: global-id buckets [tie_lo + b * tie_w, +tie_w)
  int q, gtt;              // TIEWRITE: rank tie quota, rank total of gt tokens
};

// Leader-only resolve state.
struct Res {
  int gtop, glo, f, kstar, status;  // status: 1 resolved, 2 unresolved, 3 select all
  uint32_t above;  // global count strictly above the boundary unit
  uint32_t carry;  // global count at or above F (unresolved)
};


__device__ __forceinline__ void send_msg(const TopkParams& p, const uint32_t* msg, int words,
                                         int64_t rowoff, int tid) {
  for (int j = tid * 4; j < words; j += kThreads * 4) {
    uint4 v = make_uint4(msg[j], msg[j + 1], msg[j + 2], msg[j + 3]);
    int64_t off = rowoff + (int64_t)p.rank * words + j;
    if (p.mc) mc_st_v4(p.mc + off * 4, v);
    else
      for (int d = 0; d < p.W; ++d) st_v4(reinterpret_cast<uint32_t*>(p.peers[d]) + off, v);
  }
}

__device__ __forceinline__ bool tagged(const uint4& v, uint32_t tag) {
  return (v.x >> 24) == tag && (v.y >> 24) == tag && (v.z >> 24) == tag && (v.w >> 24) == tag;
}
// Waits for total (<= NP * kThreads * 4) tagged words at rb and copies them to rx. Every
// thread issues all of its loads before re-polling the ones not yet arrived, so the
// L2 round trips of one thread overlap.
template <int NP>
__device__ __forceinline__ void poll_msg(const TopkParams& p, uint32_t* rx, int64_t rowoff,
                                         int total, uint32_t tag, int tid, int code) {
  const uint32_t* rb = p.box + rowoff;
  uint4 v[NP];
#pragma unroll
  for (int i = 0; i < NP; ++i) {
    const int j = (tid + i * kThreads) * 4;
    if (j < total) v[i] = ld_sys_v4(rb + j);
  }
  const long long t0 = now_ns();
#pragma unroll
  for (int i = 0; i < NP; ++i) {
    const int j = (tid + i * kThreads) * 4;
    if (j >= total) continue;
    while (!tagged(v[i], tag)) {
      if (spin_late(p.spin_ns, t0)) { spin_fail(p.err, code); break; }
      v[i] = ld_sys_v4(rb + j);
    }
    *reinterpret_cast<uint4*>(rx + j) = v[i];
  }
}

// Waits for W ranks x n tagged words (n a multiple of 4; rank r's at rb + r * slot)
// and copies them to rx + r * dst (as poll_msg: every load issued before re-polling).
template <int NP>
__device__ __forceinline__ void poll_ranks(const TopkParams& p, uint32_t* rx, const uint32_t* rb,
                                           int slot, int n, int dst, uint32_t tag, int tid,
                                           int code) {
  uint4 v[NP];
  const int total = p.W * n;
#pragma unroll
  for (int i = 0; i < NP; ++i) {
    const int j = (tid + i * kThreads) * 4;
    if (j < total) v[i] = ld_sys_v4(rb + (j / n) * slot + j % n);
  }
  const long long t0 = now_ns();
#pragma unroll
  for (int i = 0; i < NP; ++i) {
    const int j = (tid + i * kThreads) * 4;
    if (j >= total) continue;
    while (!tagged(v[i], tag)) {
      if (spin_late(p.spin_ns, t0)) { spin_fail(p.err, code); break; }
      v[i] = ld_sys_v4(rb + (j / n) * slot + j % n);
    }
    *reinterpret_cast<uint4*>(rx + (j / n) * dst + j % n) = v[i];
  }
}

// Largest unit u in [0, n) (n even, <= 1024) with sum(G[u..n)) >= need -> res->kstar,
// res->above = sum(G[kstar+1..n)); also res->carry = sum(G[f..n)) for f = res->f - glo
// handled by callers that need it. Caller resets res->kstar = -1 before.
__device__ __forceinline__ void suffix_find(const uint32_t* G, int n, uint32_t need, Res* res,
                                            uint32_t* warp_sums, int tid) {
  // thread t owns units [hi - per, hi), hi = n - t * per (thread 0 owns the top units)
  const int per = (n + kThreads - 1) / kThreads;
  const int hi = n - tid * per, lo = max(0, hi - per);
  uint32_t gs = 0;
  for (int u = lo; u < hi; ++u) gs += G[u];
  uint32_t tot;
  const uint32_t ex = block_excl_scan(gs, warp_sums, &tot);
  uint32_t run = ex;  // count of units above u
  for (int u = hi - 1; u >= lo; --u) {
    if (run < need && run + G[u] >= need) {
      res->kstar = u;  // unique
      res->above = run;
    }
    run += G[u];
  }
  __syncthreads();
}


// Entries of a sorted tagged-id list (24-bit payloads) that are < x.
__device__ __forceinline__ int count_below(const uint32_t* list, int n, uint32_t x) {
  int lo = 0, hi = n;
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if ((list[mid] & 0xFFFFFFu) < x) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

// Whether every rank's tie count at tau fits one tie message, so one round of complete
// ascending tie lists locates the cut (the centred 1R WRITE's in-place tie round).
__device__ __forceinline__ bool c1r_ties_fit(const int* ties, int W) {
  for (int s = 0; s < W; ++s)
    if (ties[s] > kTieList) return false;
  return true;
}

__device__ __forceinline__ void load8_keys(const uint16_t* lrow, int i, int n, bool vec,
                                           uint32_t (&k8)[8]) {
  if (vec && i + 8 <= n) {
    uint4 v = *reinterpret_cast<const uint4*>(lrow + i);
    uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      k8[2 * j] = bf16_key(w[j] & 0xFFFFu);
      k8[2 * j + 1] = bf16_key(w[j] >> 16);
    }
  } else {
#pragma unroll
    for (int j = 0; j < 8; ++j) k8[j] = (i + j < n) ? bf16_key(lrow[i + j]) : 0u;
  }
}
constexpr int kUnroll = 1;  // 16-byte loads in flight per thread (4: slower, reg-capped)

// 8 bf16 logits [i, i+8) as raw words (out-of-range halves read as -NaN 0xFFFF,
// whose key is 0 = never selected).
__device__ __forceinline__ uint4 load8_raw(const uint16_t* lrow, int i, int n, bool vec) {
  if (vec && i + 8 <= n) return *reinterpret_cast<const uint4*>(lrow + i);
  uint32_t w[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    uint32_t lo = (i + 2 * j < n) ? lrow[i + 2 * j] : 0xFFFFu;
    uint32_t hi = (i + 2 * j + 1 < n) ? lrow[i + 2 * j + 1] : 0xFFFFu;
    w[j] = lo | (hi << 16);
  }
  return make_uint4(w[0], w[1], w[2], w[3]);
}
__device__ __forceinline__ uint32_t raw_key(const uint4& v, int j) {
  const uint32_t w = (j >> 1) == 0 ? v.x : (j >> 1) == 1 ? v.y : (j >> 1) == 2 ? v.z : v.w;
  return bf16_key((j & 1) ? (w >> 16) : (w & 0xFFFFu));
}

// ------------------------------------------------------------------ key streaming
// Passes over a CTA's keys in global memory (segmax == 0) are latency-bound with one
// 16-byte load in flight per thread (4 KB per CTA): the longest row's 1-2 CTAs then
// set the kernel time while the rest of the GPU idles. stream_keys instead streams the
// segment through a kRingStages-deep SMEM ring with 1-D bulk async copies (one thread
// issues, an mbarrier per stage), so (kRingStages - 1) chunks stay in flight at no
// register cost. It only changes how the keys reach the threads: every key of the
// segment is visited exactly once, and all the passes it feeds are order-independent
// (histogram / count atomics, bitmap ORs), so the results are bit-identical.
constexpr int kRingCU = 2;                              // 16-byte words per thread per chunk
constexpr int kRingStages = 3;                          // chunks in the ring
constexpr int kChunkWords = kThreads * kRingCU;         // uint4 per chunk
constexpr int kChunkBytes = kChunkWords * 16;           // 8 KB
constexpr int kRingBytes = kRingStages * kChunkBytes;   // dynamic SMEM when segmax == 0

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count)
               : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t phase) {
  asm volatile(
      "{\n\t.reg .pred P1;\n\t"
      "LAB_WAIT:\n\t"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n\t"
      "@P1 bra DONE;\n\t"
      "bra LAB_WAIT;\n\t"
      "DONE:\n\t}" ::"r"(smem_u32(bar)),
      "r"(phase)
      : "memory");
}
// One bulk copy of `bytes` (multiple of 16, both addresses 16-byte aligned) into this
// CTA's SMEM, completing on `bar` (which expects exactly these bytes).
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes,
                                         uint64_t* bar) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)),
               "r"(bytes)
               : "memory");
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::
          "r"(smem_u32(dst)),
      "l"(src), "r"(bytes), "r"(smem_u32(bar))
      : "memory");
}

// Ring state of a CTA: the stage barriers and the number of chunks it consumed so far
// (uniform over the CTA; a chunk's stage is seq % kRingStages, its phase the parity
// of seq / kRingStages).
struct Ring {
  uint4* buf;      // stages x kChunkWords (dynamic SMEM)
  uint64_t* bar;   // stages mbarriers
  uint32_t seq;
  uint32_t stages;  // 1..kRingStages (1 under the pre-pass: rare fallback passes only)
};

// Up to 8 keys [i, i + cnt) read one by one (head / tail of an unaligned segment);
// the other halves read as -NaN 0xFFFF (key 0).
__device__ __forceinline__ uint4 load_part(const uint16_t* lrow, int i, int cnt) {
  uint32_t w[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint32_t lo = 2 * j < cnt ? lrow[i + 2 * j] : 0xFFFFu;
    const uint32_t hi = 2 * j + 1 < cnt ? lrow[i + 2 * j + 1] : 0xFFFFu;
    w[j] = lo | (hi << 16);
  }
  return make_uint4(w[0], w[1], w[2], w[3]);
}

// Visits keys [0, n) of lrow (global memory) as groups of 8 consecutive keys:
// fn(i0, raw, valid) with raw holding the bf16 bits of keys [i0, i0 + 8) and bit j of
// valid set iff key i0 + j is in [0, n) (other halves are 0xFFFF). Every key is in
// exactly one group; groups come in no particular order and i0 need not be a
// multiple of 8 (the 16-byte aligned body starts at the first aligned key). Every
// thread of the CTA must call it (it ends with a CTA barrier).
template <typename F>
__device__ __forceinline__ void stream_keys(Ring& rg, const uint16_t* lrow, int n, int tid,
                                            F fn) {
  const uintptr_t a = reinterpret_cast<uintptr_t>(lrow);
  const int hoff = min(n, (int)(((16u - (uint32_t)(a & 15)) & 15u) >> 1));
  const int ng = (n - hoff) >> 3;  // 16-byte groups of the aligned body
  const int t0 = hoff + ng * 8;    // tail keys [t0, n)
  if (tid == 0 && hoff > 0) fn(0, load_part(lrow, 0, hoff), (1u << hoff) - 1u);
  if (tid == kThreads - 1 && t0 < n) fn(t0, load_part(lrow, t0, n - t0), (1u << (n - t0)) - 1u);
  const char* body = reinterpret_cast<const char*>(lrow + hoff);
  const int64_t bytes = (int64_t)ng * 16;
  const int nch = (int)((bytes + kChunkBytes - 1) / kChunkBytes);
  auto issue = [&](int c) {
    const uint32_t s = (rg.seq + (uint32_t)c) % rg.stages;
    const long long rem = (long long)bytes - (long long)c * kChunkBytes;
    const uint32_t nb = (uint32_t)(rem < kChunkBytes ? rem : (long long)kChunkBytes);
    bulk_g2s(rg.buf + s * kChunkWords, body + (int64_t)c * kChunkBytes, nb, rg.bar + s);
  };
  if (tid == 0)
    for (int c = 0; c < min(nch, (int)rg.stages); ++c) issue(c);
  for (int c = 0; c < nch; ++c) {
    const uint32_t q = rg.seq + (uint32_t)c;
    const uint32_t s = q % rg.stages;
    mbar_wait(rg.bar + s, (q / rg.stages) & 1u);
    const int g0 = c * kChunkWords;
#pragma unroll
    for (int u = 0; u < kRingCU; ++u) {
      const int g = g0 + u * kThreads + tid;
      if (g < ng) fn(hoff + g * 8, rg.buf[s * kChunkWords + u * kThreads + tid], 0xFFu);
    }
    __syncthreads();  // every thread is done with stage s: refill it
    if (tid == 0 && c + (int)rg.stages < nch) issue(c + (int)rg.stages);
  }
  rg.seq += (uint32_t)nch;
  if (nch == 0) __syncthreads();
}

// ORs the 8-bit mask m of keys [i0, i0 + 8) into a position bitmap (i0 need not be a
// multiple of 8: the mask may straddle two words).
__device__ __forceinline__ void or_bits8(uint32_t* bm, int i0, uint32_t m) {
  const int w = i0 >> 5, sh = i0 & 31;
  atomicOr(&bm[w], m << sh);
  if (sh > 24) {
    const uint32_t hi = m >> (32 - sh);
    if (hi) atomicOr(&bm[w + 1], hi);
  }
}

// Two bf16 values (one 32-bit word) -> their order-preserving 16-bit keys (bf16_key
// on both halves at once, plain 32-bit ops: the SIMD video intrinsics are emulated):
// x ^ 0x8000 for x >= 0, x ^ 0xFFFF for x < 0, NaN (|x| bits > 0x7F80) -> 0.
__device__ __forceinline__ uint32_t keys2(uint32_t w) {
  const uint32_t neg = (w >> 15) & 0x00010001u;
  const uint32_t k = w ^ (neg * 0x7FFFu + 0x80008000u);
  // per half: (|x| bits) + 0x7F reaches bit 15 iff |x| bits > 0x7F80 (no carry out)
  const uint32_t nan = (((w & 0x7FFF7FFFu) + 0x007F007Fu) >> 15) & 0x00010001u;
  return k & ~(nan * 0xFFFFu);
}
// Keys of 8 bf16 values as 4 packed words.
struct Keys8 {
  uint32_t w[4];
  __device__ __forceinline__ explicit Keys8(const uint4& r)
      : w{keys2(r.x), keys2(r.y), keys2(r.z), keys2(r.w)} {}
  __device__ __forceinline__ uint32_t key(int j) const {
    return (j & 1) ? (w[j >> 1] >> 16) : (w[j >> 1] & 0xFFFFu);
  }
};
// An upper bound of the largest key of 8 bf16 values from 3 native bf16x2 max ops
// (max.bf16x2 ignores a NaN operand; -0 / +0 compare equal, so the bound adds 1):
// every key of the group is <= the bound, and the bound is 1 when all 8 are NaN.
__device__ __forceinline__ uint32_t max_key_bound(const uint4& r) {
  uint32_t a, b, m;
  asm("max.bf16x2 %0, %1, %2;" : "=r"(a) : "r"(r.x), "r"(r.y));
  asm("max.bf16x2 %0, %1, %2;" : "=r"(b) : "r"(r.z), "r"(r.w));
  asm("max.bf16x2 %0, %1, %2;" : "=r"(m) : "r"(a), "r"(b));
  const uint32_t k = keys2(m);
  return ::max(k & 0xFFFFu, k >> 16) + 1u;
}

// Visits this CTA's keys [0, n) as groups of 8 consecutive keys (unordered):
// fn(i0, raw, valid) as stream_keys, from the SMEM copy (raw bf16 bits, i0 a multiple
// of 8) or streamed from global memory. Every thread of the CTA must call it.
template <typename F>
__device__ __forceinline__ void for_groups(const uint16_t* keys, bool smem, Ring& rg,
                                           const uint16_t* lrow, int n, int tid, F fn) {
  if (smem) {
    for (int b0 = tid * 8; b0 < n; b0 += kThreads * 8) {
      if (b0 + 8 <= n) fn(b0, *reinterpret_cast<const uint4*>(keys + b0), 0xFFu);
      else fn(b0, load_part(keys, b0, n - b0), (1u << (n - b0)) - 1u);
    }
    return;
  }
  stream_keys(rg, lrow, n, tid, fn);
}

// Counts this CTA's keys in [lo, lo + nn) into cnt[] (SMEM atomics) and adds its keys
// >= lo + nn to *above (if given). Most groups lie entirely below the window (it sits
// near the K-th key): one packed max test skips them.
__device__ __forceinline__ void count_window(const uint16_t* keys, bool smem, Ring& rg,
                                             const uint16_t* lrow, int n, int tid, int lo,
                                             int nn, uint32_t* cnt, uint32_t* above) {
  uint32_t myab = 0;
  for_groups(keys, smem, rg, lrow, n, tid, [&](int, const uint4& r, uint32_t valid) {
    if ((int)max_key_bound(r) < lo) return;
    const Keys8 k8(r);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int u = (int)k8.key(j) - lo;
      if ((valid >> j) & 1u) {
        if (u >= 0 && u < nn) atomicAdd(&cnt[u], 1u);
        myab += u >= nn;
      }
    }
  });
  if (above) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) myab += __shfl_xor_sync(0xffffffffu, myab, o);
    if ((tid & 31) == 0 && myab) atomicAdd(above, myab);
  }
}

// Masks of the 8 keys above tau (mg) and tied at tau != 0 (me); 0 / 0 for most groups
// (one packed max test). Keys outside the segment read as key 0: never selected.
__device__ __forceinline__ bool mark_masks(const uint4& r, uint32_t tau, uint32_t& mg,
                                           uint32_t& me) {
  if (max_key_bound(r) < tau) return false;
  const Keys8 k8(r);
  mg = 0, me = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const uint32_t k = k8.key(j);
    mg |= (uint32_t)(k > tau) << j;
    me |= (uint32_t)((k == tau) && (tau != 0u)) << j;
  }
  return (mg | me) != 0u;
}

// Centred 1R window (block of kThreads, hist = a row's 4096 coarse bins in SMEM):
// *s_cq = the coarse bin of the row's local q-th key from the top (of its top key when
// it has fewer than q valid keys; 0 with none). Also leaves s_v8[b] = the keys of
// 256-key bin b and s_x8[b] = the keys above bin b. Ends with a CTA barrier.
__device__ __forceinline__ void c1r_center(const uint32_t* hist, uint32_t q, uint32_t* s_v8,
                                           uint32_t* s_x8, int* s_b8c, int* s_top8,
                                           uint32_t* s_a8c, int* s_cq, uint32_t* warp_sums,
                                           int tid) {
  // thread t: the 256-key bin t = coarse bins [16t, 16t + 16)
  const uint4* lh4 = reinterpret_cast<const uint4*>(hist) + tid * 4;
  uint32_t cb16[16];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint4 v = lh4[i];
    cb16[4 * i] = v.x; cb16[4 * i + 1] = v.y; cb16[4 * i + 2] = v.z; cb16[4 * i + 3] = v.w;
  }
  uint32_t v8 = 0;
#pragma unroll
  for (int i = 0; i < 16; ++i) v8 += cb16[i];
  // exclusive scan from the top: thread t holds bin 255 - t
  if (tid == 0) { *s_b8c = -1; *s_top8 = -1; }
  s_v8[tid] = v8;
  __syncthreads();
  const int bin = 255 - tid;
  const uint32_t vb = s_v8[bin];
  uint32_t tot8;
  const uint32_t ex = block_excl_scan(vb, warp_sums, &tot8);
  s_x8[bin] = ex;
  if (ex < q && ex + vb >= q) { *s_b8c = bin; *s_a8c = ex; }
  if (vb > 0 && ex == 0) *s_top8 = bin;
  __syncthreads();
  int b8 = *s_b8c;
  uint32_t need = q, cum = *s_a8c;
  if (b8 < 0) { b8 = *s_top8; need = 1; cum = 0; }  // fewer than q valid keys: the top
  if (b8 >= 0 && tid == b8) {
    int cq = b8 * 16;
    for (int k = 15; k >= 0; --k) {
      if (cum + cb16[k] >= need) { cq = b8 * 16 + k; break; }
      cum += cb16[k];
    }
    *s_cq = cq;
  }
  if (tid == 0 && b8 < 0) *s_cq = 0;
  __syncthreads();
}

template <int CS_MAX>
__global__ void __launch_bounds__(kThreads, 4) topk_merge_kernel(TopkParams p) {
  cg::cluster_group cl = cg::this_cluster();
  const int crank = (int)cl.block_rank();
  const int cs = (int)cl.num_blocks();
  const int tid = threadIdx.x;
  const bool leader = crank == 0;
#define DBG(i)                                                                \
  if (p.dbg && (p.dbg_rows || row == 0) && crank == 0 && threadIdx.x == 0)   \
    p.dbg[(p.dbg_rows ? (int64_t)row * kDbgRow : 0) + (i)] = now_ns();
  // per-row-only stamps (profiling: dbg_rows): 32 R8 start, 33 R8 polled, 34 R4 start,
  // 35 R4 polled, 36 refine start, 37 refine polled, 38 1R refine-bin round polled
#define DBGX(i) \
  if (p.dbg && p.dbg_rows && crank == 0 && threadIdx.x == 0) p.dbg[(int64_t)row * kDbgRow + (i)] = now_ns();
  // dbg (32 stamps, row 0, leader, thread 0): 0 row start, 1 pass A, 2 S1, 4 1R send
  // start, 16 estimate, 17 window counts, 19 1R header, 20 1R sent, 5 1R polled, 21 1R
  // accumulated, 22 1R resolved, 23 1R done, 6 quota, 7 WRITE, 12 bitmap, 24 offsets,
  // 15 enumerated, 11 ties, 8 row end
#define STAT(i) \
  if (p.stats && tid == 0) atomicAdd(&p.stats[i], 1);

  // [segmax] staged keys, or (segmax == 0) the kRingBytes key-streaming ring
  extern __shared__ __align__(128) uint16_t keys[];
  __shared__ __align__(8) uint64_t s_rbar[kRingStages];
  __shared__ __align__(16) uint32_t hist[kCoarseBins];
  __shared__ uint32_t G[kG];
  __shared__ __align__(16) uint32_t fine[512];
  __shared__ uint32_t fine2[512];
  __shared__ uint32_t msg[264];
  __shared__ __align__(16) uint32_t rx[kMaxW * 260];  // received messages
  __shared__ uint32_t warp_sums[kWarps + 1];
  __shared__ int s_base[kMaxW], s_below[kMaxW], s_adj[kMaxW], s_ties[kMaxW];
  __shared__ Ctl ctl;
  __shared__ Res res;
  __shared__ int s_tag, s_par, s_enext;
  __shared__ uint32_t s_below_tot;
  __shared__ int s_tcnt;  // leader: ties appended to G[] by the fast WRITE
  // leader-only row state
  __shared__ int s_need;         // ties at tau to select over all ranks
  __shared__ int s_tmode, s_q;   // tie mode (0 quota known, 1 tie round), rank quota
  __shared__ int s_gtt, s_eqt;   // this rank's tokens above tau / ties at tau
  __shared__ int s_tlo, s_tw, s_tgb, s_trr;  // tie radix state
  __shared__ int s_tbl[kMaxW];   // per-rank ties below s_tlo
  __shared__ int s_padded;       // leader: the CTAs padded [count, K) in WRITE
  __shared__ int64_t s_rearm_off;  // leader: mailbox words to re-arm in WRITE (centred 1R)
  __shared__ int s_rearm_n;
  __shared__ uint32_t s_seq;     // act broadcasts received (non-leaders)
  __shared__ int s_ag;           // WRITE: this rank's tokens above tau
  __shared__ uint32_t s_x8[256];  // centred 1R: keys above each 256-key bin (cluster sums)
  __shared__ int s_b8c, s_top8, s_cq;
  __shared__ uint32_t s_wlo;  // centred 1R: (row + 1) << 17 | window start, from the leader
  __shared__ uint32_t s_above_c1r;  // centred 1R, leader: keys above the window
  __shared__ int s_fkey_c1r;        // centred 1R fallback: the octave rounds' key bound
  __shared__ int s_cnt2[2 * 16];    // centred 1R: every CTA's (tokens above tau, ties)
  __shared__ uint32_t s_v8[256];    // centred 1R, leader: the 256-key bin counts (sums)
  __shared__ uint32_t s_a8c;
  __shared__ int s_pp_cn, s_pp_thr, s_pp_lo;  // pre-pass: candidates, their bound, window

  // PDL: the launch, CTA placement and the shared-memory carve-out above overlap
  // the logits kernel's tail; every global read (logits, lengths, epoch,
  // mailboxes) follows its completion. Dependents are released only after the
  // row loop (below): an early release at entry let the sparse core launch while
  // this cross-rank lockstep grid ran and hung the B8 step (trtllm-gen, 64 rows;
  // root cause open), so no dependent ever shares the GPU with the lockstep phase.
  // Shared-memory only (overlaps the predecessor under PDL): every CTA's coarse
  // histogram and the leader's fine sums start at zero, and no CTA adds into the
  // leader's before it is cleared. Rows are re-cleared at the end of each row.
  for (int b = tid; b < kCoarseBins; b += kThreads) hist[b] = 0;
  for (int b = tid; b < 512; b += kThreads) fine2[b] = 0;
  if (tid == 0) { s_wlo = 0; s_seq = 0; s_fkey_c1r = 0; }
  Ring ring{reinterpret_cast<uint4*>(keys), s_rbar, 0u, (uint32_t)p.ring_stages};
  if (tid == 0 && p.segmax == 0) {
    for (int i = 0; i < kRingStages; ++i) mbar_init(&s_rbar[i], 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  }
  if (cs > 1) cl.sync();
  else __syncthreads();
  asm volatile("griddepcontrol.wait;" ::: "memory");

  // Persistent grid (host caps gridDim.y at the co-resident cluster count):
  // every rank walks the rows in the same order, so the cross-rank waits of a
  // row never depend on a non-resident CTA.
  bool arrived = false;  // this CTA arrived at a split cluster barrier it has not waited on
  uint32_t bseq = 0;     // act broadcasts sent (leader) / awaited (others)
  for (int row = blockIdx.y; row < p.T; row += gridDim.y) {
  DBG(0);
  const int L = p.local_len[row];
  const int Gl = p.global_len[row];
  const int K = p.K;
  int seg = (L + cs - 1) / cs;
  seg = (seg + 7) & ~7;
  const int s0 = min(L, crank * seg);
  const int s1 = min(L, s0 + seg);
  const bool smem_keys = p.segmax > 0;
  const int n = smem_keys ? min(s1 - s0, p.segmax) : (s1 - s0);
  if (tid == 0 && smem_keys && s1 - s0 > p.segmax) spin_fail(p.err, 5);
  const uint16_t* lseg = p.logits + (int64_t)row * p.lstride + s0;
  int* orow = p.out + (int64_t)row * p.ostride;
  const int req = p.req_of_row != nullptr ? p.req_of_row[row] : row / p.next_n;
  // this row's passes came from the pre-pass (pp_row: the pre-pass kernels' rule)
  const bool rpre = pp_row(p, L, Gl);

  auto slot_of = [&](int pos) -> int {
    if (p.block_table == nullptr) return pos;
    int blk = p.block_table[(int64_t)req * p.bt_stride + pos / p.block_size];
    return blk * p.block_stride + pos % p.block_size;
  };

  if (Gl <= K) {
    // The whole context is selected: no exchange (every rank sees the same
    // global length), and the row's epoch stays (its mailboxes are untouched).
    for (int i = tid; i < n; i += kThreads) orow[s0 + i] = slot_of(s0 + i);
    const int fill = K - L;
    const int per = (fill + cs - 1) / cs;
    for (int i = crank * per + tid; i < min(fill, (crank + 1) * per); i += kThreads)
      orow[L + i] = -1;
    if (leader && tid == 0) p.out_count[row] = L;
    goto next_row;
  }
  if (Gl >= (1 << 24) && tid == 0) spin_fail(p.err, 13);  // global ids are 24-bit
  // Per-row epoch (tag e % 255, mailbox parity e & 1): every rank runs the same
  // rows, and a row's epoch advances once per launch that exchanges on it, so a
  // row's mailbox parity alternates between its consecutive exchanges, and a rank
  // can only write a row's parity p after every peer exchanged on that row at
  // p ^ 1, i.e. finished (and re-armed) the previous use of p. The load overlaps
  // pass A (read after the first barrier).
  if (tid == 0) {  // every CTA (centred 1R: every CTA polls the row's messages)
    const int e = p.epoch[row];
    s_tag = e % 255;
    s_par = e & 1;
    s_enext = e + 1 == 510 ? 0 : e + 1;  // epochs live in [0, 510)
  }

  {
    if (leader) STAT(kStRows);
    // ---- pass A: keys into shared memory, local coarse histogram (zeroed in the
    // prologue / at the previous row's end)
    if (rpre) {
      // pre-pass: the leader takes the row's histogram, window counts' bound and
      // candidate count, and re-zeroes them for the next use (the other CTAs keep
      // zero histograms: the leader's holds the row's sums, as after S1)
      if (leader) {
        uint4* hg = reinterpret_cast<uint4*>(p.pp_hist + (int64_t)row * kCoarseBins);
        uint4* h4 = reinterpret_cast<uint4*>(hist);
        for (int b = tid; b < kCoarseBins / 4; b += kThreads) {
          h4[b] = __ldcg(&hg[b]);
          hg[b] = make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid == 0) {
          s_pp_cn = p.pp_cn[row];
          s_pp_thr = p.pp_thr[row];
          s_pp_lo = p.pp_lo[row];
          p.pp_cn[row] = 0;
        }
      }
    } else if (smem_keys) {
      const bool vec = ((reinterpret_cast<uintptr_t>(lseg) & 15) == 0);
      for (int b0 = tid * 8; b0 < n; b0 += kThreads * 8 * kUnroll) {
        uint4 raw[kUnroll];
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) raw[u] = load8_raw(lseg, b0 + u * kThreads * 8, n, vec);
#pragma unroll
        for (int u = 0; u < kUnroll; ++u)
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const int i = b0 + u * kThreads * 8 + j;
            const uint32_t k = raw_key(raw[u], j);
            if (i < n) {
              const uint32_t w = (j >> 1) == 0 ? raw[u].x : (j >> 1) == 1 ? raw[u].y
                               : (j >> 1) == 2 ? raw[u].z : raw[u].w;
              keys[i] = (uint16_t)((j & 1) ? (w >> 16) : (w & 0xFFFFu));
              if (k != 0u) atomicAdd(&hist[k >> 4], 1u);
            }
          }
      }
    } else {
      stream_keys(ring, lseg, n, tid, [&](int, const uint4& r, uint32_t valid) {
        const Keys8 k8(r);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const uint32_t k = k8.key(j);
          if (((valid >> j) & 1u) && k != 0u) atomicAdd(&hist[k >> 4], 1u);
        }
      });
    }
    DBG(1);
    if (!leader && !rpre) {
      // add this CTA's non-zero bins into the leader's histogram (DSMEM reductions;
      // the leader's own atomics commute with them)
      __syncthreads();
      uint32_t* lh = cl.map_shared_rank(hist, 0);
      for (int b = tid; b < kCoarseBins; b += kThreads)
        if (hist[b]) atomicAdd(&lh[b], hist[b]);
    }
    cl.sync();  // S1: the leader's hist holds the cluster sums
    DBG(2);
    if (rpre && !leader && tid == 0) {  // the row's candidate count / bound
      s_pp_cn = *cl.map_shared_rank(&s_pp_cn, 0);
      s_pp_thr = *cl.map_shared_rank(&s_pp_thr, 0);
    }
    const uint32_t tag = (uint32_t)s_tag;
    const int par = s_par;
    // Centred 1-round window: every CTA derives the same window from the leader's
    // summed histogram (no broadcast barrier) and adds its keys in it to the
    // leader's fine2[]; the leader then starts at the 1R send (stage 11).
    const bool c1r = p.w1c && p.nw1 > 0 && row < p.cap1;
    int c1r_lo = 0;
    if (c1r) {
      // The leader derives the window from its summed histogram (thread t: the
      // 256-key bin t = coarse bins [16t, 16t + 16)) and publishes it to every CTA
      // with one release store each (bulk DSMEM reads of the leader's histogram by
      // every CTA are far slower); the others spin on their own copy.
      if (leader) {
        const uint32_t q = (uint32_t)max(1LL, ((long long)K * L + Gl - 1) / Gl);
        c1r_center(hist, q, s_v8, s_x8, &s_b8c, &s_top8, &s_a8c, &s_cq, warp_sums, tid);
        const int nb = p.nw1 / 16;
        c1r_lo = min(max(0, s_cq - nb / 2), kCoarseBins - nb) * 16;
        if (rpre && L > 0 && tid == 0 && c1r_lo != s_pp_lo) spin_fail(p.err, 21);
        const uint32_t word = ((uint32_t)(row + 1) << 17) | (uint32_t)c1r_lo;
        if (tid > 0 && tid < cs) {
          uint32_t* f = cl.map_shared_rank(&s_wlo, tid);
          asm volatile("st.release.cluster.u32 [%0], %1;" ::"l"(f), "r"(word) : "memory");
        }
        // the 1R header while the CTAs count: keys at or above coarse bin c are
        // s_x8[c / 16] + coarse bins [c, c | 15] (warp 0: every key, 1: >= lo,
        // 2: >= lo + nw1)
        {
          __shared__ uint32_t s_ge[3];
          const int w = tid >> 5, lane = tid & 31;
          if (w < 3) {
            const int c = w == 0 ? 0 : w == 1 ? c1r_lo / 16 : (c1r_lo + p.nw1) / 16;
            uint32_t v = 0;
            if (c < kCoarseBins && lane < 16 && lane >= (c & 15)) v = hist[(c & ~15) + lane];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) s_ge[w] = c < kCoarseBins ? v + s_x8[c >> 4] : 0u;
          }
          __syncthreads();
          if (tid == 0) {
            const uint32_t below = s_ge[0] - s_ge[1];
            msg[0] = tagw(tag, (uint32_t)c1r_lo);
            msg[1] = tagw(tag, below > kCountMax ? kCountMax : below);
            s_above_c1r = s_ge[2];
          }
        }
      } else {
        if (tid == 0) {
          const long long t0 = now_ns();
          uint32_t v;
          while (true) {
            asm volatile("ld.acquire.cluster.u32 %0, [%1];" : "=r"(v) : "l"(&s_wlo) : "memory");
            if ((v >> 17) == (uint32_t)(row + 1)) break;
            if (spin_late(p.spin_ns, t0)) { spin_fail(p.err, 18); break; }
          }
        }
        __syncthreads();
        c1r_lo = (int)(s_wlo & 0x1FFFFu);
      }
      DBG(16);
      if (p.dbg && row == 0 && crank == 1 && tid == 0) p.dbg[30] = now_ns();
      // fine counts of [lo, lo + nw1): every CTA counts its keys locally; the
      // non-leaders store their counts into the leader's rx[] (free until the 1R
      // poll; plain DSMEM stores, which unlike reductions do not serialize at the
      // leader's SM), and the leader sums them.
      const int nn = p.nw1;
      const bool parts = cs <= kMaxW * 260 / 512;
      if (rpre) {
        // pre-pass: the row's window counts (the leader's message; zeroed for reuse)
        if (leader) {
          uint32_t* wg = p.pp_win + (int64_t)row * 512;
          for (int b = tid; b < nn; b += kThreads) {
            fine[b] = __ldcg(&wg[b]);
            wg[b] = 0u;
          }
        }
      } else {
        for (int b = tid; b < nn; b += kThreads) fine[b] = 0;
        __syncthreads();
        count_window(keys, smem_keys, ring, lseg, n, tid, c1r_lo, nn, fine, nullptr);
      }
      DBG(28);
      if (!leader && !rpre) {
        __syncthreads();
        if (parts) {
          uint4* dst = reinterpret_cast<uint4*>(cl.map_shared_rank(rx, 0) + crank * 512);
          const uint4* src4 = reinterpret_cast<const uint4*>(fine);
          for (int j = tid; j < nn / 4; j += kThreads) dst[j] = src4[j];
        } else {
          uint32_t* lf = cl.map_shared_rank(fine2, 0);
          for (int b = tid; b < nn; b += kThreads)
            if (fine[b]) atomicAdd(&lf[b], fine[b]);
        }
      }
      if (p.dbg && row == 0 && crank == 1 && tid == 0) p.dbg[29] = now_ns();
      cl.sync();  // B: every CTA's window counts are in the leader
      if (leader) {
        DBG(17);
        // the 1R message: pair words of the summed window counts, the count above
        // the window in the first pad word
        const int words = 2 + nn / 2, wpad = (words + 3) & ~3;
        for (int j = tid; j < nn / 2; j += kThreads) {
          uint32_t a = fine[2 * j], b = fine[2 * j + 1];
          if (rpre) {
          } else if (parts) {
            for (int c = 1; c < cs; ++c) {
              a += rx[c * 512 + 2 * j];
              b += rx[c * 512 + 2 * j + 1];
            }
          } else {
            a += fine2[2 * j], b += fine2[2 * j + 1];
            fine2[2 * j] = 0, fine2[2 * j + 1] = 0;
          }
          fine[2 * j] = a, fine[2 * j + 1] = b;  // the row's sums (WRITE check)
          msg[2 + j] = pack2(tag, a, b);
        }
        for (int j = words + tid; j < wpad; j += kThreads)
          msg[j] = tagw(tag, j == words ? min(s_above_c1r, 0xFFFFFFu) : 0u);
        if (tid == 0) { ctl.lo = c1r_lo; ctl.act = 0; }
        __syncthreads();
      }
    }

    // ---- centred 1R, every CTA: the leader sends the window counts; every CTA
    // polls the W messages and resolves tau itself (identical on every CTA: no
    // broadcast). With a known quota every CTA then writes its own tokens and ties
    // after one barrier that exchanges the CTAs' counts. Rows whose tau falls
    // outside a window (and global-id ties that straddle ranks) continue in the
    // leader state machine below (stage 20 / 30).
    int c1r_stage = -1;  // -1: row done here
    bool refined = false;  // tau located by the refine round (not the 1R window)
    if (c1r) {
      // Mailbox slot per rank (stride wpad + 260): the window message (wpad words),
      // the 256-key bin counts (128 pair words) and a refine message (132 words).
      const int nwk = p.nw1, words = 2 + nwk / 2, wpad = (words + 3) & ~3, slot = wpad + 260;
      const int64_t rowoff = p.off_w1 + ((int64_t)(par * p.cap1 + row) * p.W) * slot;
      const uint32_t* rbox = p.box + rowoff;
      auto send = [&](const uint32_t* m, int n, int at, bool bins) {  // leader
        for (int j = tid * 4; j < n; j += kThreads * 4) {
          uint4 v;
          if (bins)
            v = make_uint4(pack2(tag, s_v8[2 * j], s_v8[2 * j + 1]),
                           pack2(tag, s_v8[2 * j + 2], s_v8[2 * j + 3]),
                           pack2(tag, s_v8[2 * j + 4], s_v8[2 * j + 5]),
                           pack2(tag, s_v8[2 * j + 6], s_v8[2 * j + 7]));
          else
            v = make_uint4(m[j], m[j + 1], m[j + 2], m[j + 3]);
          const int64_t off = rowoff + (int64_t)p.rank * slot + at + j;
          if (p.mc) mc_st_v4(p.mc + off * 4, v);
          else
            for (int d = 0; d < p.W; ++d) st_v4(reinterpret_cast<uint32_t*>(p.peers[d]) + off, v);
        }
      };
      if (leader) {
        DBG(19);
        send(msg, wpad, 0, false);
        send(nullptr, 128, wpad, true);
        DBG(20);
      }
      for (int b = tid; b < kG; b += kThreads) G[b] = 0;  // while the hop is in flight
      poll_ranks<(kMaxW * 260 + kThreads * 4 - 1) / (kThreads * 4)>(p, rx, rbox, slot, wpad, wpad,
                                                                    tag, tid, 1);
      __syncthreads();
      DBG(5);
      // tau from the W windows (every CTA, identically): the counts of each rank's
      // window keys, its count above the window (placed at the window top) and the
      // bounds F (max window start of the ranks with keys below their window) and
      // ub (min window top of the ranks with keys above it) between which the summed
      // counts are exact. Result in s_cst (1 resolved, 2 not, 3 select all), s_ctau,
      // s_need, s_ties.
      __shared__ int s_cst, s_ctau;
      __shared__ uint32_t s_ctop;
      __shared__ int s_cub;
      auto resolve = [&](int stride, int nw) {
        // G[u] = every rank's count of key glo + u over the top kG keys of the
        // windows (G zeroed by the caller); F / ub bound where the sums are exact
        const int wd = 2 + nw / 2;
        if (tid < p.W) {
          s_base[tid] = (int)(rx[tid * stride] & 0xFFFFu);
          s_below[tid] = (int)(rx[tid * stride + 1] & 0xFFFFFFu);
          s_adj[tid] = 0;
        }
        if (tid == 0) { res.gtop = -1; res.f = -1; res.kstar = -1; s_ctop = 0; s_cub = 1 << 30; }
        __syncthreads();
        if (tid < p.W) atomicMax(&res.gtop, s_base[tid] + nw - 1);
        __syncthreads();
        const int glo = max(0, res.gtop - (kG - 1));
        if (tid < p.W) {
          const uint32_t a = rx[tid * stride + wd] & 0xFFFFFFu;
          if (a) {
            const int pos = max(0, s_base[tid] + nw - glo);
            if (pos < kG) atomicAdd(&G[pos], a);
            else atomicAdd(&s_ctop, a);
            atomicMin(&s_cub, s_base[tid] + nw);
          }
        }
        for (int j = tid; j < p.W * (nw / 2); j += kThreads) {
          const int s2 = j / (nw / 2), w = j % (nw / 2);
          const uint32_t v = rx[s2 * stride + 2 + w];
          const uint32_t a = (v >> 12) & 0xFFFu, b = v & 0xFFFu;
          const int u = s_base[s2] + 2 * w;
          if (a) { if (u >= glo) atomicAdd(&G[u - glo], a); else atomicAdd(&s_adj[s2], (int)a); }
          if (b) { if (u + 1 >= glo) atomicAdd(&G[u + 1 - glo], b); else atomicAdd(&s_adj[s2], (int)b); }
        }
        __syncthreads();
        if (tid < p.W && s_below[tid] + s_adj[tid] > 0) atomicMax(&res.f, max(s_base[tid], glo));
        __syncthreads();
        const uint32_t top = s_ctop;
        if (top < (uint32_t)K) suffix_find(G, kG, (uint32_t)K - top, &res, warp_sums, tid);
        if (tid == 0) {
          const int F = res.f;
          int cst;
          if (top >= (uint32_t)K) cst = 2;
          else if (res.kstar >= 0 && glo + res.kstar >= F && glo + res.kstar < s_cub) cst = 1;
          else if (res.kstar < 0 && F < 0) cst = 3;
          else cst = 2;
          s_cst = cst;
          s_ctau = cst == 1 ? glo + res.kstar : 0;
          s_need = cst == 1 ? K - (int)(res.above + top) : 0;
        }
        __syncthreads();
        if (tid < p.W) {
          uint32_t c = 0;
          const int u = s_ctau - s_base[tid];
          if (s_cst == 1 && u >= 0 && u < nw) {
            const uint32_t v = rx[tid * stride + 2 + u / 2];
            c = (u & 1) ? (v & 0xFFFu) : ((v >> 12) & 0xFFFu);
          }
          s_ties[tid] = (int)c;
        }
        __syncthreads();
      };
      resolve(wpad, nwk);
      if (s_cst == 2) {
        // tau outside the windows: its 256-key bin from every rank's bin counts, then
        // one refine round over that bin (suffix counts; one window for all ranks)
        if (leader) STAT(kStFallback);
        __syncthreads();
        poll_ranks<(kMaxW * 128 + kThreads * 4 - 1) / (kThreads * 4)>(p, rx, rbox + wpad, slot,
                                                                      128, 128, tag, tid, 6);
        __syncthreads();
        uint32_t g8 = 0;  // thread t: bin 255 - t summed over the ranks
        {
          const int b = 255 - tid;
          for (int r = 0; r < p.W; ++r) {
            const uint32_t v = rx[r * 128 + b / 2];
            g8 += (b & 1) ? (v & 0xFFFu) : ((v >> 12) & 0xFFFu);
          }
        }
        uint32_t tot8;
        const uint32_t ab8 = block_excl_scan(g8, warp_sums, &tot8);
        __shared__ int s_rb8;
        if (tid == 0) s_rb8 = -1;
        __syncthreads();
        if (ab8 < (uint32_t)K && ab8 + g8 >= (uint32_t)K) s_rb8 = 255 - tid;
        __syncthreads();
        const int b8 = s_rb8;
        if (b8 < 0) {
          if (tid == 0) { s_cst = 3; s_ctau = 0; s_need = 0; }
          if (tid < p.W) s_ties[tid] = 0;
          __syncthreads();
        } else {
          // every CTA counts its keys of the bin (fine[], the window counts are no
          // longer needed) and above it; the non-leaders store their counts in the
          // leader's hist[] (no longer read in this row)
          const int rlo = b8 * 256;
          for (int b = tid; b < 256; b += kThreads) fine[b] = 0;
          for (int b = tid; b < kG; b += kThreads) G[b] = 0;  // for the refine resolve
          __syncthreads();
          if (rpre && (L == 0 || (s_pp_cn <= kPPList && rlo >= s_pp_thr))) {
            // the pre-pass candidates hold every key of the bin
            const uint32_t* cpos = p.pp_pos + (int64_t)row * kPPList;
            const uint16_t* ckey = p.pp_key + (int64_t)row * kPPList;
            for (int c = tid; c < s_pp_cn; c += kThreads) {
              const int i = (int)cpos[c] - s0;
              const int u = (int)ckey[c] - rlo;
              if (i >= 0 && i < n && u >= 0 && u < 256) atomicAdd(&fine[u], 1u);
            }
          } else {
            count_window(keys, smem_keys, ring, lseg, n, tid, rlo, 256, fine, nullptr);
          }
          __syncthreads();
          if (!leader) {
            uint4* dst = reinterpret_cast<uint4*>(cl.map_shared_rank(hist, 0) + crank * 256);
            const uint4* src4 = reinterpret_cast<const uint4*>(fine);
            if (tid < 64) dst[tid] = src4[tid];
          }
          if (cs > 1) cl.sync();
          else __syncthreads();
          refined = true;
          if (leader) {
            // the bin's counts summed over the CTAs + this rank's keys above the bin
            const uint32_t own_above = s_x8[b8];
            if (tid < 128) {
              uint32_t a = fine[2 * tid], b = fine[2 * tid + 1];
              for (int c = 1; c < cs; ++c) {
                a += hist[c * 256 + 2 * tid];
                b += hist[c * 256 + 2 * tid + 1];
              }
              msg[2 + tid] = pack2(tag, a, b);
            }
            if (tid == 0) {
              msg[0] = tagw(tag, (uint32_t)rlo);
              msg[1] = tagw(tag, 1u);  // F = the bin's bottom (tau is in the bin)
              msg[130] = tagw(tag, min(own_above, 0xFFFFFFu));
              msg[131] = tagw(tag, 0u);
            }
            __syncthreads();
            send(msg, 132, wpad + 128, false);
          }
          poll_ranks<(kMaxW * 132 + kThreads * 4 - 1) / (kThreads * 4)>(
              p, rx, rbox + wpad + 128, slot, 132, 132, tag, tid, 3);
          DBGX(38);
          // Re-arm the refine messages once every CTA of the cluster has its copy.
          // Unlike the window and bin words, a rank writes them only on the rows that
          // take this round, so a word left from this use would carry the current
          // tag again 510 uses later on the same parity and a fast poll would accept
          // it before the peer's new message. Every CTA takes this branch (s_cst and
          // b8 are identical on every CTA), so the barrier is uniform; the next
          // write to this parity follows this rank's next exchange on the row.
          if (cs > 1) cl.sync();
          else __syncthreads();
          {
            const int nre = p.W * 132, per = (nre + cs - 1) / cs;
            const int e1 = min(nre, (crank + 1) * per);
            for (int j = crank * per + tid; j < e1; j += kThreads)
              st_u32(p.box + rowoff + (int64_t)(j / 132) * slot + wpad + 128 + j % 132, kSent);
          }
          resolve(132, 256);
        }
      }
      const int st = s_cst;
      const uint32_t tau = (uint32_t)s_ctau;
      DBG(21);
      if (leader && st == 1) STAT(kSt1R);
      // rank quota (as stage 30): -1 when global-id ties straddle ranks
      __shared__ int s_cq1;
      if (tid == 0) {
        const int need = s_need;
        int tot = 0, nr = 0;
        for (int s2 = 0; s2 < p.W; ++s2) { tot += s_ties[s2]; nr += s_ties[s2] > 0; }
        int q;
        if (tau == 0u || need <= 0) q = 0;
        else if (tot <= need) q = s_ties[p.rank];
        else if (nr == 1) q = s_ties[p.rank] > 0 ? need : 0;
        else if (p.tie_rank) {
          int before = 0;
          for (int s2 = 0; s2 < p.rank; ++s2) before += s_ties[s2];
          q = max(0, min(s_ties[p.rank], need - before));
        } else q = -1;
        s_cq1 = q;
        if (leader) {
          ctl.tau = tau;
          if (st == 3) STAT(kStSelectAll);
        }
      }
      __syncthreads();
      const int q = s_cq1;
      if (st == 2) {
        // tau outside a window: the octave rounds over every key (leader)
        c1r_stage = 20;
        if (leader && tid == 0) s_fkey_c1r = 65536;
      } else if (q < 0 && !c1r_ties_fit(s_ties, p.W)) {
        c1r_stage = 30;  // tie round (leader state machine)
      } else {
        // WRITE: bitmaps of this CTA's tokens above tau and ties, one packed scan
        // (its counts), the CTAs' counts exchanged, then tokens at go + rank and
        // ties of rank < q at gtt + rank. The bitmaps come from the pre-pass
        // candidates when they hold every key >= tau, else from the keys.
        const int nw = (n + 31) >> 5;
        if (nw > kCoarseBins && tid == 0) spin_fail(p.err, 17);
        uint32_t* bmg = hist;
        uint32_t* bme = rx;
        for (int i = tid; i < nw; i += kThreads) { bmg[i] = 0; bme[i] = 0; }
        __syncthreads();
        if (rpre && (L == 0 || (s_pp_cn <= kPPList && tau >= (uint32_t)s_pp_thr))) {
          const uint32_t* cpos = p.pp_pos + (int64_t)row * kPPList;
          const uint16_t* ckey = p.pp_key + (int64_t)row * kPPList;
          for (int c = tid; c < s_pp_cn; c += kThreads) {
            const int i = (int)cpos[c] - s0;
            if (i < 0 || i >= n) continue;
            const uint32_t k = ckey[c];
            if (k > tau) atomicOr(&bmg[i >> 5], 1u << (i & 31));
            else if (k == tau && tau != 0u) atomicOr(&bme[i >> 5], 1u << (i & 31));
          }
        } else {
          for_groups(keys, smem_keys, ring, lseg, n, tid, [&](int i0, const uint4& r, uint32_t) {
            uint32_t mg, me;
            if (!mark_masks(r, tau, mg, me)) return;
            if (mg) or_bits8(bmg, i0, mg);
            if (me) or_bits8(bme, i0, me);
          });
        }
        __syncthreads();
        DBG(12);
        const int wpt = (nw + kThreads - 1) / kThreads;
        const int w0 = min(nw, tid * wpt), w1 = min(nw, w0 + wpt);
        uint32_t cgt = 0, ce = 0;
        for (int w = w0; w < w1; ++w) { cgt += __popc(bmg[w]); ce += __popc(bme[w]); }
        // gt in the low 12 bits (a CTA holds < K <= 2048 tokens above tau), ties in
        // the high 20 bits, clamped per thread at kMaxK (tie ranks >= K are never
        // written, so every rank that is used stays exact)
        uint32_t tot;
        const uint32_t pre = block_excl_scan(cgt | (min(ce, (uint32_t)kMaxK) << 12), warp_sums, &tot);
        if (tid < cs) {
          int* dst = tid == crank ? s_cnt2 : cl.map_shared_rank(s_cnt2, tid);
          dst[2 * crank] = (int)(tot & 0xFFFu);
          dst[2 * crank + 1] = (int)(tot >> 12);
        }
        if (cs > 1) cl.sync();  // every CTA's counts in every CTA
        else __syncthreads();
        DBG(24);
        int go = 0, eo = 0, gtt = 0, eqt = 0;
        for (int c = 0; c < cs; ++c) {
          if (c < crank) { go += s_cnt2[2 * c]; eo += s_cnt2[2 * c + 1]; }
          gtt += s_cnt2[2 * c];
          eqt += s_cnt2[2 * c + 1];
        }
        if (leader && tid == 0 && !refined) {
          // the row's counts above tau and at tau agree with its window counts
          // (fine[] = the row's sums; keys above the window from the histogram)
          const int d0 = (int)tau - c1r_lo;
          if (d0 >= 0 && d0 < p.nw1) {
            uint32_t eg = s_above_c1r;
            for (int u = d0 + 1; u < p.nw1; ++u) eg += fine[u];
            const uint32_t ee = tau != 0u ? fine[d0] : 0u;
            if ((uint32_t)gtt != eg || (ee < (uint32_t)kMaxK && (uint32_t)eqt != ee))
              spin_fail(p.err, 20);
          }
        }
        // Ties straddling >= 2 ranks, every rank's ties fit one tie message
        // (c1r_ties_fit): the tie round runs here on the row's bitmaps (no key
        // pass, no leader state machine). Each CTA puts its first tied local
        // positions (position order) into the leader's G[]; the leader sends this
        // rank's tied global ids, polls every rank's (each is its rank's complete
        // ascending tie list), finds the need-th smallest id g* and this rank's
        // quota (its ties <= g*), and hands the quota to the cluster.
        int qw = q;
        if (q < 0) {
          {
            uint32_t* gl = leader ? G : cl.map_shared_rank(G, 0);
            int e = eo + (int)(pre >> 12);
            for (int w = w0; w < w1 && e < kTieList; ++w) {
              uint32_t m = bme[w];
              while (m && e < kTieList) {
                const int bit = __ffs(m) - 1;
                m &= m - 1;
                gl[e++] = (uint32_t)(s0 + w * 32 + bit);
              }
            }
          }
          __shared__ int s_tq;
          if (cs > 1) cl.sync();  // the tie positions in the leader's G[]
          else __syncthreads();
          if (leader) {
            DBG(9);
            STAT(kStTieRound);
            const int Wn = p.W, IL = p.interleave, nm = s_ties[p.rank];
            if (tid == 0 && eqt != nm) spin_fail(p.err, 20);
            const int64_t trow = p.off_tl + ((int64_t)(par * p.cap + row) * Wn) * kTieList;
            const int nmp = (nm + 3) & ~3;
            for (int j = tid; j < nmp; j += kThreads) {
              uint32_t gid = 0;
              if (j < nm) {
                const int l = (int)G[j];
                gid = (uint32_t)(((l / IL) * Wn + p.rank) * IL + l % IL);
              }
              msg[j] = tagw(tag, gid);
            }
            if (tid == 0) res.kstar = -1;
            __syncthreads();
            for (int j = tid * 4; j < nmp; j += kThreads * 4) {
              const uint4 v = make_uint4(msg[j], msg[j + 1], msg[j + 2], msg[j + 3]);
              const int64_t off = trow + (int64_t)p.rank * kTieList + j;
              if (p.mc) mc_st_v4(p.mc + off * 4, v);
              else
                for (int d = 0; d < Wn; ++d) st_v4(reinterpret_cast<uint32_t*>(p.peers[d]) + off, v);
            }
            // every rank's list into fine[] (the window sums are no longer read)
            {
              const long long t0 = now_ns();
              for (int j = tid * 4; j < Wn * kTieList; j += kThreads * 4) {
                const int s = j / kTieList;
                if (j % kTieList >= ((s_ties[s] + 3) & ~3)) continue;
                uint4 v = ld_sys_v4(p.box + trow + j);
                while (!tagged(v, tag)) {
                  if (spin_late(p.spin_ns, t0)) { spin_fail(p.err, 14); break; }
                  v = ld_sys_v4(p.box + trow + j);
                }
                *reinterpret_cast<uint4*>(fine + j) = v;
              }
            }
            __syncthreads();
            DBG(10);
            // g*: the id with exactly need - 1 smaller ids over the W ascending lists
            // (ids are distinct)
            const int need = s_need;
            for (int c = tid; c < Wn * kTieList; c += kThreads) {
              const int s = c / kTieList, j = c % kTieList;
              if (j >= s_ties[s]) continue;
              const uint32_t x = fine[c] & 0xFFFFFFu;
              int r = j;
              for (int s2 = 0; s2 < Wn; ++s2)
                if (s2 != s) r += count_below(fine + s2 * kTieList, s_ties[s2], x);
              if (r == need - 1) res.kstar = (int)x;
            }
            for (int j = tid; j < Wn * kTieList; j += kThreads)
              if (j % kTieList < ((s_ties[j / kTieList] + 3) & ~3)) st_u32(p.box + trow + j, kSent);
            __syncthreads();
            if (tid == 0) {
              const int gs = res.kstar;
              if (gs < 0) spin_fail(p.err, 16);
              const int qq = count_below(fine + p.rank * kTieList, nm, (uint32_t)gs + 1u);
              for (int c = 0; c < cs; ++c) *(c == 0 ? &s_tq : cl.map_shared_rank(&s_tq, c)) = qq;
            }
            DBG(14);
          }
          if (cs > 1) cl.sync();  // the quota in every CTA
          else __syncthreads();
          qw = s_tq;
        }
        int gp = go + (int)(pre & 0xFFFu), ep = eo + (int)(pre >> 12);
        for (int w = w0; w < w1; ++w) {
          uint32_t m = bmg[w];
          while (m) {
            const int bit = __ffs(m) - 1;
            m &= m - 1;
            orow[gp++] = slot_of(s0 + w * 32 + bit);
          }
          m = bme[w];
          while (m && ep < qw) {
            const int bit = __ffs(m) - 1;
            m &= m - 1;
            orow[gtt + ep] = slot_of(s0 + w * 32 + bit);
            ++ep;
          }
        }
        const int count = gtt + qw, per = (K - count + cs - 1) / cs;
        for (int i = count + crank * per + tid; i < min(K, count + (crank + 1) * per); i += kThreads)
          orow[i] = -1;
        if (leader && tid == 0) p.out_count[row] = count;
        // (no re-arm of the window and bin words: every use of a row's slot rewrites
        // them with the use's tag, and the poll accepts only that tag; the refine
        // words, written only on refine rows, are re-armed after their poll)
        DBG(15);
      }
    }

    // Leader state machine. Every CTA runs the same sequence of cl.sync().
    // stage: 0 init, 1 after 1R fine, 2 after refine fine, 3 after count.
    int stage = c1r ? c1r_stage : 0;
    if (tid == 0) s_rearm_n = 0;
    // After WRITE the non-leader CTAs exit; the leader runs the rare tie paths
    // (TIEHIST / TIEWRITE) alone over the whole row from global memory.
    bool solo = false;
    uint32_t coarse_above = 0;
    int cb = -1;
    // Leader: send this rank's first min(ties, kTieList) tied global ids (G[]
    // holds the tied local positions in position order).
    // words of a tie message holding n ids
    auto tie_words = [](int n) -> int { return (n + 3) & ~3; };
    auto send_ties = [&]() {
      DBG(9);
      STAT(kStTieRound);
      const int Wn = p.W, IL = p.interleave;
      const int64_t rowoff = p.off_tl + ((int64_t)(par * p.cap + row) * Wn) * kTieList;
      const int nm = min(s_ties[p.rank], kTieList);
      const int nmp = tie_words(nm);
      for (int j = tid; j < nmp; j += kThreads) {
        uint32_t gid = 0;
        if (j < nm) {
          const int l = (int)G[j];
          gid = (uint32_t)(((l / IL) * Wn + p.rank) * IL + l % IL);
        }
        msg[j] = tagw(tag, gid);
      }
      __syncthreads();
      for (int j = tid * 4; j < nmp; j += kThreads * 4) {
        const uint4 v = make_uint4(msg[j], msg[j + 1], msg[j + 2], msg[j + 3]);
        const int64_t off = rowoff + (int64_t)p.rank * kTieList + j;
        if (p.mc) mc_st_v4(p.mc + off * 4, v);
        else
          for (int d = 0; d < Wn; ++d) st_v4(reinterpret_cast<uint32_t*>(p.peers[d]) + off, v);
      }
    };
    while (!(c1r && c1r_stage < 0)) {
      if (leader) {
        const int ncs = solo ? 1 : cs;
        // -------------------------------------------------- leader decides
        __shared__ int s_m;
        __shared__ int s_mode;  // 0 coarse rounds, 1 1R window
        __shared__ int s_fkey, s_b8, s_kt;
        if (stage == 20 && c1r && tid == 0 && s_fkey_c1r) { s_fkey = s_fkey_c1r; s_fkey_c1r = 0; }
        if (stage == 0) {
          // the local maximum's coarse bin (one shared atomic per warp)
          if (tid == 0) s_m = -1;
          __syncthreads();
          int m = -1;
          for (int b = tid; b < kCoarseBins; b += kThreads)
            if (hist[b]) m = b;
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) m = max(m, __shfl_xor_sync(0xffffffffu, m, o));
          if ((tid & 31) == 0) atomicMax(&s_m, m);
          __syncthreads();
          if (p.nw1 > 0 && row < p.cap1) {
            // 1-round mode: fine counts for an nw1-key window, either ending at the
            // local maximum's coarse bin or centred at the coarse bin of this rank's
            // local q-th key, q = ceil(K * L / Gl) (its share of the global top-K:
            // an estimate of tau; the exchange stays exact wherever tau falls).
            const int nb = p.nw1 / 16;
            int mb;
            if (p.w1c) {
              const uint32_t q = (uint32_t)max(1LL, ((long long)K * L + Gl - 1) / Gl);
              if (tid == 0) res.kstar = -1;
              __syncthreads();
              suffix_find(hist, kCoarseBins, q, &res, warp_sums, tid);
              const int cq = res.kstar >= 0 ? res.kstar : max(s_m, 0);
              mb = min(max(0, cq - nb / 2), kCoarseBins - nb);
            } else {
              mb = max(0, max(s_m, 0) - (nb - 1));
            }
            if (tid == 0) { s_mode = 1; }
            DBG(16);
            for (int c = tid; c < cs; c += kThreads) {
              Ctl* pc = cl.map_shared_rank(&ctl, c);
              pc->act = kActFine;
              pc->lo = mb * 16;
              pc->n = p.nw1;
            }
            stage = 1;
          } else if (Gl < p.small_ctx) {
            if (tid == 0) s_fkey = 65536;
            coarse_above = 0;
            stage = 20;
          } else {
            if (tid == 0) { s_mode = 0; }
            stage = 10;  // coarse round 1 (no fine request needed)
          }
        }
        __syncthreads();

        // ---------------------------------------- 1R: send window, resolve
        if (stage == 11) {
          DBG(4);
          // fine[] holds the cluster-summed nw1 window counts (summed below)
          const int nwk = p.nw1;
          const int words = 2 + nwk / 2;
          const int wpad = (words + 3) & ~3;
          int lo = ctl.lo;
          __shared__ uint32_t s_above_tot;
          if (!c1r) {
            // (centred mode: header and message built while the CTAs counted)
            // keys below the window and keys above it (the first pad word)
            uint32_t pb = 0, pa = 0;
            for (int b = tid; b < kCoarseBins; b += kThreads) {
              if (b < lo / 16) pb += hist[b];
              else if (b >= (lo + nwk) / 16) pa += hist[b];
            }
            uint32_t tot;
            block_excl_scan(pb, warp_sums, &tot);
            if (tid == 0) s_below_tot = tot;
            block_excl_scan(pa, warp_sums, &tot);
            if (tid == 0) s_above_tot = tot;
            __syncthreads();
          }
          DBG(19);
          if (!c1r) {
            if (tid == 0) {
              uint32_t below = s_below_tot;
              msg[0] = tagw(tag, (uint32_t)lo);
              msg[1] = tagw(tag, below > kCountMax ? kCountMax : below);
            }
            for (int j = tid; j < nwk / 2; j += kThreads)
              msg[2 + j] = pack2(tag, fine[2 * j], fine[2 * j + 1]);
            for (int j = words + tid; j < wpad; j += kThreads)
              msg[j] = tagw(tag, j == words ? min(s_above_tot, 0xFFFFFFu) : 0u);
            __syncthreads();
          }
          // rows are spaced as in the centred layout (W slots of wpad + 260 words): a
          // row's region never overlaps another row's (their epochs are independent)
          const int64_t rowoff = p.off_w1 + ((int64_t)(par * p.cap1 + row) * p.W) * (wpad + 260);
          // send
          for (int j = tid * 4; j < wpad; j += kThreads * 4) {
            uint4 v = make_uint4(msg[j], msg[j + 1], msg[j + 2], msg[j + 3]);
            int64_t off = rowoff + (int64_t)p.rank * wpad + j;
            if (p.mc) mc_st_v4(p.mc + off * 4, v);
            else
              for (int d = 0; d < p.W; ++d)
                st_v4(reinterpret_cast<uint32_t*>(p.peers[d]) + off, v);
          }
          DBG(20);
          poll_msg<(kMaxW * 260 + kThreads * 4 - 1) / (kThreads * 4)>(p, rx, rowoff, p.W * wpad,
                                                                      tag, tid, 1);
          __syncthreads();
          DBG(5);
          // resolve at key level
          if (tid < p.W) {
            uint32_t h0 = rx[tid * wpad], h1 = rx[tid * wpad + 1];
            s_base[tid] = (int)(h0 & 0xFFFFu);
            s_below[tid] = (int)(h1 & 0xFFFFFFu);
            s_adj[tid] = 0;
          }
          // s_top: keys above every G unit; s_ub: tau must be below every rank's
          // first key above its window that the rank has keys at or above
          __shared__ uint32_t s_top;
          __shared__ int s_ub;
          if (tid == 0) { res.gtop = -1; res.f = -1; res.kstar = -1; s_top = 0; s_ub = 1 << 30; }
          for (int b = tid; b < kG; b += kThreads) G[b] = 0;
          __syncthreads();
          DBG(25);
          if (tid < p.W) atomicMax(&res.gtop, s_base[tid] + nwk - 1);
          __syncthreads();
          DBG(26);
          const int glo = max(0, res.gtop - (kG - 1));
          if (tid < p.W) {
            const uint32_t a = rx[tid * wpad + words] & 0xFFFFFFu;
            if (a) {
              // a window entirely below glo puts s_ub <= glo: never resolved
              const int pos = max(0, s_base[tid] + nwk - glo);
              if (pos < kG) atomicAdd(&G[pos], a);
              else atomicAdd(&s_top, a);
              atomicMin(&s_ub, s_base[tid] + nwk);
            }
          }
          for (int j = tid; j < p.W * (nwk / 2); j += kThreads) {
            int s = j / (nwk / 2), w = j % (nwk / 2);
            uint32_t v = rx[s * wpad + 2 + w];
            uint32_t a = (v >> 12) & 0xFFFu, b = v & 0xFFFu;
            int u = s_base[s] + 2 * w;
            if (a) { if (u >= glo) atomicAdd(&G[u - glo], a); else atomicAdd(&s_adj[s], (int)a); }
            if (b) { if (u + 1 >= glo) atomicAdd(&G[u + 1 - glo], b); else atomicAdd(&s_adj[s], (int)b); }
          }
          __syncthreads();
          DBG(27);
          if (tid < p.W) {
            int bot = max(s_base[tid], glo);
            if (s_below[tid] + s_adj[tid] > 0) atomicMax(&res.f, bot);
          }
          __syncthreads();
          const uint32_t top = s_top;
          DBG(21);
          if (top < (uint32_t)K) suffix_find(G, kG, (uint32_t)K - top, &res, warp_sums, tid);
          DBG(22);
          if (res.f >= 0 && !c1r) {
            uint32_t part = 0;
            for (int u = res.f - glo + tid; u < kG; u += kThreads) part += G[u];
            uint32_t tot;
            block_excl_scan(part, warp_sums, &tot);
            if (tid == 0) res.carry = tot + top;
            __syncthreads();
          }
          if (tid == 0) {
            int F = res.f;
            if (top >= (uint32_t)K) res.status = 2;
            else if (res.kstar >= 0 && glo + res.kstar >= F && glo + res.kstar < s_ub) res.status = 1;
            else if (res.kstar < 0 && F < 0) res.status = 3;
            else res.status = 2;
            res.above += top;
          }
          __syncthreads();
          if (res.status == 1) {
            uint32_t tau = (uint32_t)(glo + res.kstar);
            if (tid < p.W) {
              int u = (int)tau - s_base[tid];
              uint32_t c = 0;
              if (u >= 0 && u < nwk) {
                uint32_t v = rx[tid * wpad + 2 + u / 2];
                c = (u & 1) ? (v & 0xFFFu) : ((v >> 12) & 0xFFFu);
              }
              s_ties[tid] = (int)c;
            }
            __syncthreads();
            if (tid == 0) {
              s_need = K - (int)res.above;
              ctl.tau = tau;
            }
            STAT(kSt1R);
            stage = 30;
          } else if (res.status == 3) {
            if (tid == 0) { ctl.tau = 0; s_need = 0; }
            stage = 30;
          } else if (s_ub < (1 << 30) || top > 0) {
            // tau may lie above a window: the octave rounds over every key
            if (tid == 0) s_fkey = 65536;
            __syncthreads();
            coarse_above = 0;
            stage = 20;
          } else {
            // bounded fallback over the keys below F (aligned to 16 keys)
            if (tid == 0) s_fkey = res.f;
            __syncthreads();
            coarse_above = res.carry;
            stage = 20;
          }
          __syncthreads();
          // re-arm the consumed 1R slots (centred mode: spread over the CTAs in WRITE,
          // off the critical path)
          if (c1r) {
            if (tid == 0) { s_rearm_off = rowoff; s_rearm_n = p.W * wpad; }
          } else {
            for (int j = tid; j < p.W * wpad; j += kThreads) st_u32(p.box + rowoff + j, kSent);
          }
          __syncthreads();
          DBG(23);
        }

        // --------------------------------------------- coarse round (2R mode)
        if (stage == 10) {
          int top = max(s_m, 0);
          const int base = max(0, top - (kCoarseWin - 1));
          top = base + kCoarseWin - 1;
          {
            uint32_t part = 0;
            for (int b = tid; b < base; b += kThreads) part += hist[b];
            uint32_t tot;
            block_excl_scan(part, warp_sums, &tot);
            if (tid == 0) s_below_tot = tot;
            __syncthreads();
          }
          if (tid == 0) {
            uint32_t below = s_below_tot;
            msg[0] = tagw(tag, (uint32_t)base);
            msg[1] = tagw(tag, below > kCountMax ? kCountMax : below);
            msg[18] = tagw(tag, 0);
            msg[19] = tagw(tag, 0);
          }
          for (int j = tid; j < 16; j += kThreads)
            msg[2 + j] = pack2(tag, hist[base + 2 * j], hist[base + 2 * j + 1]);
          __syncthreads();
          const int64_t rowoff = p.off_c1 + ((int64_t)(par * p.cap + row) * p.W) * kCoarseWords;
          send_msg(p, msg, kCoarseWords, rowoff, tid);
          poll_msg<1>(p, rx, rowoff, p.W * kCoarseWords, tag, tid, 2);
          __syncthreads();
          if (tid < p.W) {
            s_base[tid] = (int)(rx[tid * kCoarseWords] & 0xFFFFu);
            s_below[tid] = (int)(rx[tid * kCoarseWords + 1] & 0xFFFFFFu);
            s_adj[tid] = 0;
          }
          if (tid == 0) { res.gtop = -1; res.f = -1; res.kstar = -1; }
          for (int b = tid; b < kG; b += kThreads) G[b] = 0;
          __syncthreads();
          if (tid < p.W) atomicMax(&res.gtop, s_base[tid] + kCoarseWin - 1);
          __syncthreads();
          const int glo = max(0, res.gtop - (kG - 1));
          for (int j = tid; j < p.W * 16; j += kThreads) {
            int s = j / 16, w = j % 16;
            uint32_t v = rx[s * kCoarseWords + 2 + w];
            uint32_t a = (v >> 12) & 0xFFFu, b = v & 0xFFFu;
            int u = s_base[s] + 2 * w;
            if (a) { if (u >= glo) atomicAdd(&G[u - glo], a); else atomicAdd(&s_adj[s], (int)a); }
            if (b) { if (u + 1 >= glo) atomicAdd(&G[u + 1 - glo], b); else atomicAdd(&s_adj[s], (int)b); }
          }
          __syncthreads();
          if (tid < p.W) {
            int bot = max(s_base[tid], glo);
            if (s_below[tid] + s_adj[tid] > 0) atomicMax(&res.f, bot);
          }
          __syncthreads();
          suffix_find(G, kG, (uint32_t)K, &res, warp_sums, tid);
          if (tid == 0) {
            if (res.kstar >= 0 && glo + res.kstar >= res.f) res.status = 1;
            else if (res.f < 0) res.status = 3;
            else res.status = 2;
          }
          __syncthreads();
          if (res.status == 2) {
            uint32_t part = 0;
            for (int u = res.f - glo + tid; u < kG; u += kThreads) part += G[u];
            uint32_t tot;
            block_excl_scan(part, warp_sums, &tot);
            if (tid == 0) res.carry = tot;
            __syncthreads();
          }
          for (int j = tid; j < p.W * kCoarseWords; j += kThreads) st_u32(p.box + rowoff + j, kSent);
          if (res.status == 1) {
            cb = glo + res.kstar;
            coarse_above = res.above;
            for (int c = tid; c < cs; c += kThreads) {
              Ctl* pc = cl.map_shared_rank(&ctl, c);
              pc->act = kActFine;
              pc->lo = cb * 16;
              pc->n = 16;
            }
            stage = 2;
          } else if (res.status == 3) {
            if (tid == 0) { ctl.tau = 0; s_need = 0; }
            stage = 30;
          } else {
            if (tid == 0) s_fkey = res.f * 16;
            coarse_above = res.carry;
            stage = 20;
          }
          __syncthreads();
        }

        // ------------------- R8: 256 bins (key >> 8) of the keys below s_fkey
        // Bounded fallback (and the path of short contexts): covers every key, so
        // R8 -> R4 -> refine always resolves (3 rounds).
        if (stage == 20) {
          STAT(kStFallback);
          const int fk = s_fkey;
          if (tid < 256) {
            uint32_t a = 0;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
              const int c = 16 * tid + i;
              if (c * 16 < fk) a += hist[c];
            }
            G[tid] = a;  // local, reused below
          }
          __syncthreads();
          if (tid < 128) msg[tid] = pack2(tag, G[2 * tid], G[2 * tid + 1]);
          __syncthreads();
          DBGX(32);
          const int64_t rowoff = p.off_r8 + ((int64_t)(par * p.cap + row) * p.W) * 128;
          send_msg(p, msg, 128, rowoff, tid);
          poll_msg<2>(p, rx, rowoff, p.W * 128, tag, tid, 6);
          __syncthreads();
          DBGX(33);
          if (tid < 256) {
            uint32_t a = 0;
            for (int s2 = 0; s2 < p.W; ++s2) {
              uint32_t v = rx[s2 * 128 + tid / 2];
              a += (tid & 1) ? (v & 0xFFFu) : ((v >> 12) & 0xFFFu);
            }
            G[tid] = a;
          }
          if (tid == 0) { res.kstar = -1; }
          __syncthreads();
          suffix_find(G, 256, (uint32_t)K - coarse_above, &res, warp_sums, tid);
          for (int j = tid; j < p.W * 128; j += kThreads) st_u32(p.box + rowoff + j, kSent);
          if (res.kstar < 0) {
            if (tid == 0) { ctl.tau = 0; s_need = 0; }  // fewer than K valid keys
            stage = 30;
          } else {
            if (tid == 0) s_b8 = res.kstar;
            coarse_above += res.above;
            stage = 22;
          }
          __syncthreads();
        }

        // --------------------------------- R4: the 16 coarse bins inside b8
        if (stage == 22) {
          const int fk = s_fkey, b8 = s_b8;
          if (tid < 8) {
            uint32_t c0 = 16 * b8 + 2 * tid, c1 = c0 + 1;
            msg[tid] = pack2(tag, ((int)c0 * 16 < fk) ? hist[c0] : 0u,
                             ((int)c1 * 16 < fk) ? hist[c1] : 0u);
          }
          __syncthreads();
          DBGX(34);
          const int64_t rowoff = p.off_r4 + ((int64_t)(par * p.cap + row) * p.W) * 8;
          send_msg(p, msg, 8, rowoff, tid);
          poll_msg<1>(p, rx, rowoff, p.W * 8, tag, tid, 7);
          __syncthreads();
          DBGX(35);
          if (tid == 0) {
            uint32_t g[16];
            for (int k = 0; k < 16; ++k) g[k] = 0;
            for (int s2 = 0; s2 < p.W; ++s2)
              for (int w = 0; w < 8; ++w) {
                uint32_t v = rx[s2 * 8 + w];
                g[2 * w] += (v >> 12) & 0xFFFu;
                g[2 * w + 1] += v & 0xFFFu;
              }
            uint32_t cum = coarse_above;
            int kt = -1;
            for (int k = 15; k >= 0; --k) {
              if (cum + g[k] >= (uint32_t)K) { kt = k; break; }
              cum += g[k];
            }
            if (kt < 0) { kt = 0; spin_fail(p.err, 8); }
            s_kt = kt;
            res.above = cum;
          }
          __syncthreads();
          for (int j = tid; j < p.W * 8; j += kThreads) st_u32(p.box + rowoff + j, kSent);
          cb = 16 * b8 + s_kt;
          coarse_above = res.above;
          for (int c = tid; c < cs; c += kThreads) {
            Ctl* pc = cl.map_shared_rank(&ctl, c);
            pc->act = kActFine;
            pc->lo = cb * 16;
            pc->n = 16;
          }
          stage = 2;
          __syncthreads();
        }

        // ---------------------------------------------------- refine round
        if (stage == 21) {
          STAT(kSt2R);
          if (tid < 4) {
            // fine[0..15] summed; 8 pair words + pad none
            msg[2 * tid] = pack2(tag, fine[4 * tid], fine[4 * tid + 1]);
            msg[2 * tid + 1] = pack2(tag, fine[4 * tid + 2], fine[4 * tid + 3]);
          }
          __syncthreads();
          DBGX(36);
          const int64_t rowoff = p.off_f1 + ((int64_t)(par * p.cap + row) * p.W) * kFineWords;
          if (tid < 2) {
            int j = tid * 4;
            uint4 v = make_uint4(msg[j], msg[j + 1], msg[j + 2], msg[j + 3]);
            int64_t off = rowoff + (int64_t)p.rank * kFineWords + j;
            if (p.mc) mc_st_v4(p.mc + off * 4, v);
            else
              for (int d = 0; d < p.W; ++d)
                st_v4(reinterpret_cast<uint32_t*>(p.peers[d]) + off, v);
          }
          poll_msg<1>(p, rx, rowoff, p.W * kFineWords, tag, tid, 3);
          __syncthreads();
          DBGX(37);
          if (tid == 0) {
            uint32_t g[16];
            for (int k = 0; k < 16; ++k) g[k] = 0;
            for (int s = 0; s < p.W; ++s)
              for (int w = 0; w < 8; ++w) {
                uint32_t v = rx[s * kFineWords + w];
                g[2 * w] += (v >> 12) & 0xFFFu;
                g[2 * w + 1] += v & 0xFFFu;
              }
            uint32_t cum = coarse_above;
            int kt = -1;
            for (int k = 15; k >= 0; --k) {
              if (cum + g[k] >= (uint32_t)K) { kt = k; break; }
              cum += g[k];
            }
            if (kt < 0) { kt = 0; spin_fail(p.err, 4); }
            s_need = K - (int)cum;
            for (int s = 0; s < p.W; ++s) {
              uint32_t v = rx[s * kFineWords + kt / 2];
              s_ties[s] = (int)((kt & 1) ? (v & 0xFFFu) : ((v >> 12) & 0xFFFu));
            }
            ctl.tau = (uint32_t)(cb * 16 + kt);
          }
          __syncthreads();
          for (int j = tid; j < p.W * kFineWords; j += kThreads) st_u32(p.box + rowoff + j, kSent);
          stage = 30;
          __syncthreads();
        }

        if (stage == 30) {
          DBG(6);
          // tau, need and every rank's tie count at tau are identical on all
          // ranks. Ties are selected in global-id order; the rank quota is known
          // without another round unless ties straddle the cut on >= 2 ranks.
          if (tid == 0) {
            const uint32_t tau = ctl.tau;
            const int need = s_need;
            int tot = 0, nr = 0;
            for (int s = 0; s < p.W; ++s) { tot += s_ties[s]; nr += s_ties[s] > 0; }
            int mode = 0, q = 0;
            if (tau == 0u || need <= 0) q = 0;
            else if (tot <= need) q = s_ties[p.rank];
            else if (nr == 1) q = s_ties[p.rank] > 0 ? need : 0;
            else if (p.tie_rank) {
              // ties by (rank, position): the quota is known without a round
              // (tie_order="rank")
              int before = 0;
              for (int s = 0; s < p.rank; ++s) before += s_ties[s];
              q = max(0, min(s_ties[p.rank], need - before));
            } else { mode = 1; q = -1; }
            s_tmode = mode;
            s_q = q;
            s_gtt = 0;
            s_eqt = 0;
            if (tau == 0u) STAT(kStSelectAll);
          }
          __syncthreads();
          const uint32_t tau = ctl.tau;
          // fast path: two-pass write, ties collected unordered (<= kTieList,
          // sorted by the leader) and the tie message sent before pass 2
          const bool fast = tau == 0u || s_ties[p.rank] <= kTieList;
          if (tid == 0) s_tcnt = 0;
          for (int c = tid; c < cs; c += kThreads) {
            Ctl* pc = cl.map_shared_rank(&ctl, c);
            pc->tau = tau;
            pc->gt_off = 0;
            pc->eq_off = 0;
            pc->q = s_tmode == 0 ? s_q : -1;  // known quota: every CTA pads its share
            pc->rearm_off = s_rearm_off;
            pc->rearm_n = s_rearm_n;
            // known quota: every CTA writes its own ties (tie bitmaps + one scan)
            pc->act = s_tmode == 0 ? kActWriteDirect : fast ? kActWriteFast : kActWrite;
          }
          stage = fast ? 34 : 33;
        } else if (stage == 34) {
          stage = s_tmode == 1 ? 43 : 50;
        } else if (stage == 33) {
          // WRITE done: tokens above tau are at [0, s_gtt) in position order and
          // G[] holds the first kTieStore tied local positions in position order
          // s_gtt / s_eqt were set by the leader in WRITE
          stage = s_tmode == 1 ? 40 : 50;
        }
        __syncthreads();

        // ---------------- tie round: every rank's first tied global ids
        if (stage == 40) {
          send_ties();
          stage = 43;
        }
        if (stage == 43) {
          const int Wn = p.W;
          const int64_t rowoff = p.off_tl + ((int64_t)(par * p.cap + row) * Wn) * kTieList;
          const int nm = min(s_ties[p.rank], kTieList);
          {
            const long long t0 = now_ns();
            for (int j = tid * 4; j < Wn * kTieList; j += kThreads * 4) {
              const int s = j / kTieList, jj = j % kTieList;
              if (jj >= tie_words(min(s_ties[s], kTieList))) continue;
              while (true) {
                const uint4 v = ld_sys_v4(p.box + rowoff + j);
                if ((v.x >> 24) == tag && (v.y >> 24) == tag && (v.z >> 24) == tag &&
                    (v.w >> 24) == tag) {
                  *reinterpret_cast<uint4*>(rx + j) = v;
                  break;
                }
                if (spin_late(p.spin_ns, t0)) spin_fail(p.err, 14);
              }
              if (p.dbg && row == 0 && crank == 0)  // last poll completion (profiling)
                atomicMax(reinterpret_cast<unsigned long long*>(p.dbg + 13),
                          (unsigned long long)now_ns());
            }
          }
          if (tid == 0) res.kstar = -1;  // the need-th smallest tied global id
          __syncthreads();
          DBG(10);
          // compact every rank's ids into hist[] (free after WRITE; rank order), then the
          // need-th smallest id g* by a linear rank count (ids are distinct)
          const int need = s_need;
          if (tid < 32) {
            int n_ = tid < Wn ? min(s_ties[tid], kTieList) : 0, x_ = n_;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
              const int y = __shfl_up_sync(0xffffffffu, x_, o);
              if (tid >= o) x_ += y;
            }
            if (tid < Wn) s_base[tid] = x_ - n_;  // offset of rank tid's ids
            if (tid == 31) s_adj[0] = x_;         // total
          }
          __syncthreads();
          const int ncand = s_adj[0];
          for (int c = tid; c < Wn * kTieList; c += kThreads) {
            const int s = c / kTieList, j = c % kTieList;
            if (j < min(s_ties[s], kTieList)) hist[s_base[s] + j] = rx[c] & 0xFFFFFFu;
          }
          __syncthreads();
          for (int i = tid; i < ncand; i += kThreads) {
            const uint32_t x = hist[i];
            int less = 0;
            for (int k = 0; k < ncand; ++k) less += hist[k] < x;
            if (less == need - 1) res.kstar = (int)x;
          }
          __syncthreads();
          DBG(12);
          if (tid == 0) {
            const int gs = res.kstar;
            bool ok = gs >= 0;
            // a rank that sent only its first kTieList ties must not hide one <= g*
            for (int s = 0; s < Wn && ok; ++s)
              if (s_ties[s] > kTieList && (int)(rx[s * kTieList + kTieList - 1] & 0xFFFFFFu) < gs)
                ok = false;
            int q = 0;
            if (ok)
              for (int j = 0; j < nm; ++j) q += (int)(rx[p.rank * kTieList + j] & 0xFFFFFFu) <= gs;
            s_q = ok ? q : -1;
          }
          for (int j = tid; j < Wn * kTieList; j += kThreads) {
            const int s = j / kTieList, jj = j % kTieList;
            if (jj < tie_words(min(s_ties[s], kTieList))) st_u32(p.box + rowoff + j, kSent);
          }
          DBG(14);
          __syncthreads();
          if (s_q >= 0) {
            stage = 50;
          } else {
            // bounded radix rounds over global ids (kTieBuckets per round); the
            // tie-list region is reused by odd rounds: our re-arm must land first
            __threadfence_system();
            STAT(kStTieRadix);
            if (tid == 0) {
              s_tlo = 0;
              s_tw = (Gl + kTieBuckets - 1) / kTieBuckets;
              s_tgb = 0;
              s_trr = 0;
            }
            if (tid < Wn) s_tbl[tid] = 0;
            __syncthreads();
            for (int c = tid; c < ncs; c += kThreads) {
              Ctl* pc = cl.map_shared_rank(&ctl, c);
              pc->tie_lo = s_tlo;
              pc->tie_w = s_tw;
              pc->act = kActTieHist;
            }
            stage = 41;  // wait for TIEHIST
          }
          __syncthreads();
        }

        // ---------------- tie radix round (fine[] = this rank's bucket counts)
        if (stage == 42) {
          const int Wn = p.W, rr = s_trr;
          const int stride = (rr & 1) ? kTieList : kTieWords;  // alternate regions
          const int64_t rowoff =
              ((rr & 1) ? p.off_tl : p.off_tr) + ((int64_t)(par * p.cap + row) * Wn) * stride;
          if (tid < kTieWords) msg[tid] = pack2(tag, fine[2 * tid], fine[2 * tid + 1]);
          __syncthreads();
          if (tid < kTieWords / 4) {
            const int j = tid * 4;
            const uint4 v = make_uint4(msg[j], msg[j + 1], msg[j + 2], msg[j + 3]);
            const int64_t off = rowoff + (int64_t)p.rank * stride + j;
            if (p.mc) mc_st_v4(p.mc + off * 4, v);
            else
              for (int d = 0; d < Wn; ++d) st_v4(reinterpret_cast<uint32_t*>(p.peers[d]) + off, v);
          }
          {
            const long long t0 = now_ns();
            for (int j = tid * 4; j < Wn * kTieWords; j += kThreads * 4) {
              const int s = j / kTieWords, jj = j % kTieWords;
              const uint32_t* q = p.box + rowoff + (int64_t)s * stride + jj;
              while (true) {
                const uint4 v = ld_sys_v4(q);
                if ((v.x >> 24) == tag && (v.y >> 24) == tag && (v.z >> 24) == tag &&
                    (v.w >> 24) == tag) {
                  *reinterpret_cast<uint4*>(rx + j) = v;
                  break;
                }
                if (spin_late(p.spin_ns, t0)) spin_fail(p.err, 15);
              }
            }
          }
          __syncthreads();
          auto cnt_at = [&](int s, int b) -> int {
            const uint32_t v = rx[s * kTieWords + b / 2];
            return (int)((b & 1) ? (v & 0xFFFu) : ((v >> 12) & 0xFFFu));
          };
          if (tid == 0) {
            const int need = s_need;
            int cum = s_tgb, bstar = -1;
            for (int b = 0; b < kTieBuckets; ++b) {
              int cb_ = 0;
              for (int s = 0; s < Wn; ++s) cb_ += cnt_at(s, b);
              if (cum + cb_ >= need) { bstar = b; break; }
              cum += cb_;
            }
            if (bstar < 0) spin_fail(p.err, 16);
            // buckets below bstar sum to < need <= K < kCountMax: exact counts
            for (int s = 0; s < Wn; ++s)
              for (int b = 0; b < bstar; ++b) s_tbl[s] += cnt_at(s, b);
            s_tgb = cum;
            s_tlo += bstar * s_tw;
            if (s_tw == 1) {
              s_q = s_tbl[p.rank] + cnt_at(p.rank, bstar);
            } else {
              s_tw = (s_tw + kTieBuckets - 1) / kTieBuckets;
              s_trr = rr + 1;
            }
          }
          for (int j = tid; j < Wn * kTieWords; j += kThreads) {
            const int s = j / kTieWords, jj = j % kTieWords;
            st_u32(p.box + rowoff + (int64_t)s * stride + jj, kSent);
          }
          __threadfence_system();
          __syncthreads();
          if (s_q >= 0) {
            stage = 50;
          } else {
            for (int c = tid; c < ncs; c += kThreads) {
              Ctl* pc = cl.map_shared_rank(&ctl, c);
              pc->tie_lo = s_tlo;
              pc->tie_w = s_tw;
              pc->act = kActTieHist;
            }
            stage = 41;
          }
          __syncthreads();
        }

        // ---------------- emit this rank's first s_q ties after its s_gtt tokens
        if (stage == 50) {
          DBG(11);
          const int q = s_q, gtt = s_gtt;
          if (q <= min(s_eqt, kTieStore)) {
            for (int e = tid; e < q; e += kThreads) orow[gtt + e] = slot_of((int)G[e]);
            stage = 51;
          } else {
            STAT(kStTieWritePass);
            for (int c = tid; c < ncs; c += kThreads) {
              Ctl* pc = cl.map_shared_rank(&ctl, c);
              pc->q = q;
              pc->gtt = gtt;
              pc->act = kActTieWrite;
            }
            stage = 52;  // wait for TIEWRITE
          }
        }
        if (stage == 51) {
          const int count = s_gtt + s_q;
          if (tid == 0) p.out_count[row] = count;
          if (!s_padded)
            for (int i = count + tid; i < K; i += kThreads) orow[i] = -1;
          for (int c = tid; c < ncs; c += kThreads) cl.map_shared_rank(&ctl, c)->act = kActDone;
        }
        __syncthreads();
      }  // leader decides

      // A: the leader's ctl writes reach every CTA. Every act ends at a cluster
      // barrier, so a release-store of the broadcast count per CTA (and a spin on
      // it) replaces the cluster barrier here.
      if (solo || cs == 1) {
        __syncthreads();
      } else if (leader) {
        __syncthreads();
        ++bseq;
        if (tid > 0 && tid < cs) {
          asm volatile("fence.acq_rel.cluster;" ::: "memory");
          uint32_t* f = cl.map_shared_rank(&s_seq, tid);
          asm volatile("st.relaxed.cluster.u32 [%0], %1;" ::"l"(f), "r"(bseq) : "memory");
        }
      } else {
        ++bseq;
        if (tid == 0) {
          const long long t0 = now_ns();
          uint32_t v;
          while (true) {
            asm volatile("ld.acquire.cluster.u32 %0, [%1];" : "=r"(v) : "l"(&s_seq) : "memory");
            if (v == bseq) break;
            if (spin_late(p.spin_ns, t0)) { spin_fail(p.err, 19); break; }
          }
        }
        __syncthreads();
      }
      const int act = ctl.act;
      if (act == kActDone) break;
      if (act == kActFine) {
        // every CTA adds its keys in [lo, lo + nn) into the leader's fine2[] (zero
        // between uses; DSMEM reductions), which the leader moves to fine[]
        const int lo = ctl.lo, nn = ctl.n;
        uint32_t* cnt = leader ? fine2 : fine;  // non-leaders count locally, then push
        if (!leader) {
          for (int b = tid; b < nn; b += kThreads) fine[b] = 0;
          __syncthreads();
        }
        count_window(keys, smem_keys, ring, lseg, n, tid, lo, nn, cnt, nullptr);
        if (!leader) {
          __syncthreads();
          uint32_t* lf = cl.map_shared_rank(fine2, 0);
          for (int b = tid; b < nn; b += kThreads)
            if (fine[b]) atomicAdd(&lf[b], fine[b]);
        }
        cl.sync();  // B: sums complete
        if (leader) {
          DBG(17);
          for (int b = tid; b < nn; b += kThreads) {
            fine[b] = fine2[b];
            fine2[b] = 0;
          }
          if (tid == 0) ctl.act = 0;
          stage = (stage == 1) ? 11 : 21;
          __syncthreads();
        }
        continue;
      }

      // ---- ordered passes over this CTA's keys (16 consecutive keys per
      // thread per step; block scans keep position order, no atomics)
      if (act == kActWrite || act == kActWriteFast || act == kActWriteDirect) {
        // WRITE: one coalesced pass over this CTA's keys sets SMEM bitmaps of the
        // tokens above tau (and of the ties, except on the fast path, which
        // collects its <= kTieList ties unordered on the leader). Popcounts of
        // contiguous word ranges + one block scan + the earlier CTAs' totals give
        // every thread its output offset; enumerating the bitmap words writes the
        // tokens in position order (deterministic, no second read of the logits).
        // The fast path sends the tie message before the enumeration, so the
        // NVLink hop overlaps it.
        DBG(7);
        const bool fastw = act == kActWriteFast;
        // direct: the rank quota q is known; every CTA writes its tokens above tau and
        // its ties of rank < q (tie ranks from the tie bitmaps and the CTA offsets),
        // the leader the count: no tie list and no leader tail
        const bool direct = act == kActWriteDirect;
        const uint32_t tau = ctl.tau;
        const int nw = (n + 31) >> 5;
        if (nw > kCoarseBins && tid == 0) spin_fail(p.err, 17);  // host keeps n <= 131072
        uint32_t* bmg = hist;  // tokens above tau
        uint32_t* bme = rx;    // ties (ordered path)
        for (int i = tid; i < nw; i += kThreads) {
          bmg[i] = 0;
          if (!fastw) bme[i] = 0;
        }
        __syncthreads();
        int* tc = leader ? &s_tcnt : cl.map_shared_rank(&s_tcnt, 0);
        uint32_t* tl = leader ? G : cl.map_shared_rank(G, 0);
        uint32_t neq_fast = 0;
        for_groups(keys, smem_keys, ring, lseg, n, tid, [&](int i0, const uint4& r, uint32_t) {
          uint32_t mg, me;
          if (!mark_masks(r, tau, mg, me)) return;
          if (mg) or_bits8(bmg, i0, mg);
          if (me) {
            if (fastw) {
              neq_fast += __popc(me);
              for (int j = 0; j < 8; ++j)
                if ((me >> j) & 1u) {
                  const int idx = atomicAdd(tc, 1);
                  if (idx < kTieList) tl[idx] = (uint32_t)(s0 + i0 + j);
                }
            } else {
              or_bits8(bme, i0, me);
            }
          }
        });
        __syncthreads();
        DBG(12);
        const int wpt = (nw + kThreads - 1) / kThreads;
        const int w0 = min(nw, tid * wpt), w1 = min(nw, w0 + wpt);
        uint32_t cg = 0, ce = fastw ? neq_fast : 0u;
        for (int w = w0; w < w1; ++w) {
          cg += __popc(bmg[w]);
          if (!fastw) ce += __popc(bme[w]);
        }
        // one packed scan: gt in the low 12 bits (a CTA holds < K <= 2048 tokens
        // above tau), ties in the high 20 bits, clamped per thread at kMaxK (tie
        // ranks >= K are never written, so every rank that is used stays exact)
        uint32_t tot;
        const uint32_t pre =
            block_excl_scan(cg | (min(ce, (uint32_t)kMaxK) << 12), warp_sums, &tot);
        if (tid == 0) { ctl.gt = (int)(tot & 0xFFFu); ctl.eq = (int)(tot >> 12); }
        __shared__ int s_go, s_eo;
        if (cs > 1) cl.sync();  // every CTA's totals (and the leader's tie list) visible
        else __syncthreads();
        DBG(24);
        if (tid < 32) {
          int go = 0, eo = 0, ag = 0, ae = 0;
          if (tid < cs) {
            const Ctl* pc = leader && tid == 0 ? &ctl : cl.map_shared_rank(&ctl, tid);
            ag = pc->gt;
            ae = pc->eq;
            if (tid < crank) { go = ag; eo = ae; }
          }
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) {
            go += __shfl_xor_sync(0xffffffffu, go, o);
            eo += __shfl_xor_sync(0xffffffffu, eo, o);
            ag += __shfl_xor_sync(0xffffffffu, ag, o);
            ae += __shfl_xor_sync(0xffffffffu, ae, o);
          }
          if (tid == 0) {
            s_go = go;
            s_eo = eo;
            s_ag = ag;
            ctl.gt_off = go;
            ctl.eq_off = eo;
            if (leader) {
              s_gtt = ag;
              // fast path: G[] holds min(ties, kTieList) ties, sorted below
              s_eqt = fastw ? min(s_tcnt, kTieList) : ae;
            }
          }
        }
        if (fastw && leader) {
          const int nt = min(s_tcnt, kTieList);
          uint32_t mine = 0;
          int rk = 0;
          if (tid < nt) {
            mine = G[tid];
            for (int j = 0; j < nt; ++j) rk += G[j] < mine;
          }
          __syncthreads();
          if (tid < nt) fine2[rk] = mine;
          __syncthreads();
          if (tid < nt) {
            G[tid] = fine2[tid];
            fine2[tid] = 0;
          }
          __syncthreads();
          if (s_tmode == 1) send_ties();
        }
        __syncthreads();
        {
          int gp = s_go + (int)(pre & 0xFFFu), ep = s_eo + (int)(pre >> 12);
          for (int w = w0; w < w1; ++w) {
            uint32_t m = bmg[w];
            while (m) {
              const int bit = __ffs(m) - 1;
              m &= m - 1;
              orow[gp++] = slot_of(s0 + w * 32 + bit);
            }
            if (direct) {
              m = bme[w];
              const int q = ctl.q, gtt = s_ag;
              while (m && ep < q) {
                const int bit = __ffs(m) - 1;
                m &= m - 1;
                orow[gtt + ep] = slot_of(s0 + w * 32 + bit);
                ++ep;
              }
            } else if (!fastw) {
              m = bme[w];
              while (m) {
                const int bit = __ffs(m) - 1;
                m &= m - 1;
                if (ep < kTieStore) tl[ep] = (uint32_t)(s0 + w * 32 + bit);
                ++ep;
              }
            }
          }
        }
        // Known quota (fast path): every CTA pads its share of [count, K) with -1.
        const bool pad = (fastw || direct) && ctl.q >= 0;
        if (pad) {
          const int count = s_ag + ctl.q, per = (K - count + cs - 1) / cs;
          const int e1 = min(K, count + (crank + 1) * per);
          for (int i = count + crank * per + tid; i < e1; i += kThreads) orow[i] = -1;
          if (direct && leader && tid == 0) p.out_count[row] = count;
        }
        if (leader && tid == 0) s_padded = pad;
        if (ctl.rearm_n > 0) {
          const int per = (ctl.rearm_n + cs - 1) / cs;
          const int e1 = min(ctl.rearm_n, (crank + 1) * per);
          for (int j = crank * per + tid; j < e1; j += kThreads)
            st_u32(p.box + ctl.rearm_off + j, kSent);
        }
        DBG(15);
        if ((fastw || direct) && cs > 1) {
          // The tie list was complete at the offsets barrier and no peer SMEM is read
          // after the offsets: arrive now, wait before this CTA's SMEM is reused or
          // released (next row / exit).
          asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
          arrived = true;
        } else if (cs > 1) {
          cl.sync();  // tokens and tie list complete: no peer SMEM access after this
        } else {
          __syncthreads();
        }
        if (!leader || direct) break;
        solo = true;
        stage = fastw ? 34 : 33;
        continue;
      }
      {
        // TIEHIST / TIEWRITE (leader alone, whole row from global memory):
        // ordered passes (per-step block scans), rare paths
        const uint32_t tau = ctl.tau;
        const uint16_t* src = p.logits + (int64_t)row * p.lstride;
        const bool vec = ((reinterpret_cast<uintptr_t>(src) & 15) == 0);
        const int n = L, s0 = 0;
        const int gto = 0, eqo = 0;
        const int tq = ctl.q, tgtt = ctl.gtt, tlo = ctl.tie_lo, tw = ctl.tie_w;
        const int Wn = p.W, IL = p.interleave;
        if (act == kActTieHist) {
          for (int b = tid; b < kTieBuckets; b += kThreads) fine[b] = 0;
          __syncthreads();
        }
        int run_gt = 0, run_eq = 0;
        for (int b = 0; b < n; b += kThreads * 16) {
          const int i0 = b + tid * 16;
          const uint4 r0 = load8_raw(src, i0, n, vec);
          const uint4 r1 = load8_raw(src, i0 + 8, n, vec);
          int ngt = 0, neq = 0;
#pragma unroll
          for (int j = 0; j < 16; ++j) {
            const uint32_t k = raw_key(j < 8 ? r0 : r1, j & 7);
            ngt += k > tau;
            neq += (k == tau) && (tau != 0u);
          }
          if (act == kActTieHist) {
            if (neq) {
              for (int j = 0; j < 16; ++j) {
                const uint32_t k = raw_key(j < 8 ? r0 : r1, j & 7);
                if (k != tau) continue;
                const int l = s0 + i0 + j;
                const long long u = (long long)(((l / IL) * Wn + p.rank) * IL + l % IL) - tlo;
                if (u >= 0 && u < (long long)kTieBuckets * tw) atomicAdd(&fine[u / tw], 1u);
              }
            }
            continue;
          }
          if (!__syncthreads_or(ngt | neq)) continue;
          uint32_t tot;
          const uint32_t pre =
              block_excl_scan((uint32_t)ngt | ((uint32_t)neq << 16), warp_sums, &tot);
          int gp = gto + run_gt + (int)(pre & 0xFFFFu);
          int ep = eqo + run_eq + (int)(pre >> 16);
          if (ngt | neq) {
            for (int j = 0; j < 16; ++j) {
              const uint32_t k = raw_key(j < 8 ? r0 : r1, j & 7);
              const int l = s0 + i0 + j;
              if (k > tau) {
                ++gp;
              } else if (k == tau && tau != 0u) {
                if (ep < tq) orow[tgtt + ep] = slot_of(l);
                ++ep;
              }
            }
          }
          run_gt += (int)(tot & 0xFFFFu);
          run_eq += (int)(tot >> 16);
        }
        __syncthreads();  // fine[] (TIEHIST) complete
        stage = act == kActTieHist ? 42 : 51;
        continue;
      }
    }  // while
  }

  // the leader's last mailbox use of this row is behind it
  if (leader && tid == 0) p.epoch[row] = s_enext;
next_row:
  DBG(8);
  if (arrived) {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    arrived = false;
  }
  if (row + (int)gridDim.y < p.T) {
    // the cluster's SMEM is reused by its next row: histograms start at zero again
    // (after every thread of this CTA is done with this row's bitmaps in hist[])
    __syncthreads();
    for (int b = tid; b < kCoarseBins; b += kThreads) hist[b] = 0;
    cl.sync();
  }
  }  // rows

  if (p.pdl) {
    // Every row of this CTA is done: make its outputs visible, then let the
    // dependents (the sparse core) launch while the grid retires. The fence is
    // required: trtllm-gen's sparse MLA kernels read their KV lengths (our
    // counts) BEFORE griddepcontrol.wait (SASS: LDG ahead of ACQBULK in two warp
    // roles of the persistent 2-CTA variant), so the counts must be final and
    // visible when the dependent launches. A release at kernel entry let those
    // roles read stale counts of the previous layer and disagree on the tile
    // count: the B8 hang of the b1-pdl-fusion track.
    // This is NOT a programming-model guarantee: a load issued before
    // griddepcontrol.wait has no happens-before edge to our stores. It holds in
    // practice because the dependent grid launches only after every CTA of this
    // grid triggered (i.e. after the fence below); a consumer cubin or launch
    // behaviour change can break it, so the merge kernel never launches with PDL
    // (topk_merge: s_pdl_rows = 0). The robust fix is a consumer that reads its lengths
    // after its wait (or lengths produced by an earlier kernel).
    // A CTA counts as triggered as soon as one of its threads issues the release,
    // so every thread's outputs (the leader's count is written by one thread just
    // before this point on the centred 1R path) must be fenced before any thread
    // releases: barrier, fence, barrier.
    __syncthreads();
    __threadfence();
    __syncthreads();
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
}


// ------------------------------------------------------------------ top-k pre-pass
// Large launches without staged keys (segmax == 0) spent most of the merge streaming
// each row's keys three times through the row's 1-2 CTAs: a CTA streams at ~10 GB/s
// (its bytes in flight / memory latency, with or without peers), and the longest row
// (~4x the mean) set the time while the rest of the GPU idled. The pre-pass reads every
// row twice over the whole GPU instead, in kPPTile tiles, and leaves per row exactly
// what the merge kernel's passes A and B computed: the coarse histogram (pp_hist), the
// centred 1R window (pp_lo, derived with the merge kernel's own c1r_center; the merge
// kernel checks it against its own) and its counts (pp_win), plus every key >= pp_thr
// with its position (pp_pos / pp_key). The merge kernel's WRITE bitmaps then come from
// the candidates when tau >= pp_thr and the list did not overflow, else from the keys
// (the same bits either way).
// Kernels 1 and 3 walk a flat list of (row, tile) items with a persistent grid: every CTA
// builds the rows' tile prefix (rows with Gl <= K have none) in SMEM, takes items
// blockIdx.x, + gridDim.x, ... and keeps the next item's keys in flight while it works
// on the current one.
constexpr int kPPMaxRows = 2048;
struct PPSched {
  int* pre;  // [T + 1] SMEM: first item of each row
  int total;
};
__device__ __forceinline__ void pp_sched(const TopkParams& p, int* s_pre, uint32_t* warp_sums,
                                         int tid, PPSched& ps) {
  // rows [tid * per, (tid + 1) * per) per thread, then one block scan
  const int per = (p.T + kThreads - 1) / kThreads;
  const int r0 = min(p.T, tid * per), r1 = min(p.T, r0 + per);
  int cnt[8];
  uint32_t sum = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int r = r0 + i;
    int c = 0;
    if (r < r1) {
      const int L = p.local_len[r], Gl = p.global_len[r];
      c = pp_row(p, L, Gl) ? (L + kPPTile - 1) / kPPTile : 0;
    }
    cnt[i] = c;
    sum += (uint32_t)c;
  }
  uint32_t tot;
  uint32_t ex = block_excl_scan(sum, warp_sums, &tot);
#pragma unroll
  for (int i = 0; i < 8; ++i)
    if (r0 + i < r1) { s_pre[r0 + i] = (int)ex; ex += (uint32_t)cnt[i]; }
  if (tid == 0) s_pre[p.T] = (int)tot;
  __syncthreads();
  ps.pre = s_pre;
  ps.total = (int)tot;
}
// item -> (row, first key of its tile)
__device__ __forceinline__ void pp_item(const TopkParams& p, const PPSched& ps, int it, int& row,
                                        int& t0) {
  int lo = 0, hi = p.T;  // last row with pre[row] <= it
  while (hi - lo > 1) {
    const int mid = (lo + hi) >> 1;
    if (ps.pre[mid] <= it) lo = mid;
    else hi = mid;
  }
  row = lo;
  t0 = (it - ps.pre[lo]) * kPPTile;
}
// The kPPG x kThreads groups of 8 keys of an item (keys beyond the row read as 0xFFFF).
constexpr int kPPG = kPPTile / (kThreads * 8);
__device__ __forceinline__ void pp_load(const TopkParams& p, int row, int t0, int tid,
                                        uint4 (&r)[kPPG]) {
  const uint16_t* lrow = p.logits + (int64_t)row * p.lstride;
  const bool vec = ((reinterpret_cast<uintptr_t>(lrow) & 15) == 0);
  const int e = min(p.local_len[row], t0 + kPPTile);
#pragma unroll
  for (int u = 0; u < kPPG; ++u) {
    const int i = t0 + (u * kThreads + tid) * 8;
    r[u] = i < e ? load8_raw(lrow, i, e, vec) : make_uint4(~0u, ~0u, ~0u, ~0u);
  }
}

// Kernel 1: the rows' coarse histograms.
__global__ void __launch_bounds__(kThreads) topk_pp_hist_kernel(TopkParams p) {
  __shared__ __align__(16) uint32_t h[kCoarseBins];
  __shared__ uint32_t warp_sums[kWarps + 1];
  __shared__ int s_pre[kPPMaxRows + 1];
  const int tid = threadIdx.x;
  // PDL: the window kernel may launch now; it waits for this grid's completion
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  PPSched ps;
  pp_sched(p, s_pre, warp_sums, tid, ps);
  int it = blockIdx.x;
  if (it >= ps.total) return;
  int row, t0;
  pp_item(p, ps, it, row, t0);
  uint4 r[kPPG];
  pp_load(p, row, t0, tid, r);
  for (; it < ps.total; it += gridDim.x) {
    for (int b = tid; b < kCoarseBins; b += kThreads) h[b] = 0;
    __syncthreads();
#pragma unroll
    for (int u = 0; u < kPPG; ++u) {
      const Keys8 k8(r[u]);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const uint32_t k = k8.key(j);  // keys beyond the row read as 0xFFFF: key 0
        if (k != 0u) atomicAdd(&h[k >> 4], 1u);
      }
    }
    const int crow = row;
    const int nit = it + (int)gridDim.x;
    if (nit < ps.total) {  // the next item's keys in flight during the flush
      pp_item(p, ps, nit, row, t0);
      pp_load(p, row, t0, tid, r);
    }
    __syncthreads();
    uint32_t* hg = p.pp_hist + (int64_t)crow * kCoarseBins;
    for (int b = tid; b < kCoarseBins; b += kThreads)
      if (h[b]) atomicAdd(&hg[b], h[b]);
    __syncthreads();
  }
}

// Kernel 2 (one CTA per row): the centred window (c1r_center, as the merge kernel's
// leader does: it checks pp_lo against its own) and the candidate bound.
__global__ void __launch_bounds__(kThreads) topk_pp_window_kernel(TopkParams p) {
  __shared__ __align__(16) uint32_t h[kCoarseBins];
  __shared__ uint32_t warp_sums[kWarps + 1];
  __shared__ uint32_t s_v8[256], s_x8[256], s_a8c;
  __shared__ int s_b8c, s_top8, s_cq;
  const int row = blockIdx.x, tid = threadIdx.x;
  // PDL (launched behind the histogram kernel): every CTA waits for its completion
  // (and so for its pp_hist sums) before any read of them or exit, then releases the
  // window-count kernel's launch
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int L = p.local_len[row], Gl = p.global_len[row];
  if (!pp_row(p, L, Gl)) return;
  const uint4* hg = reinterpret_cast<const uint4*>(p.pp_hist + (int64_t)row * kCoarseBins);
  for (int b = tid; b < kCoarseBins / 4; b += kThreads) reinterpret_cast<uint4*>(h)[b] = hg[b];
  __syncthreads();
  const uint32_t q = (uint32_t)max(1LL, ((long long)p.K * L + Gl - 1) / Gl);
  c1r_center(h, q, s_v8, s_x8, &s_b8c, &s_top8, &s_a8c, &s_cq, warp_sums, tid);
  if (tid == 0) {
    const int nb = p.nw1 / 16;
    const int lo = min(max(0, s_cq - nb / 2), kCoarseBins - nb) * 16;
    p.pp_lo[row] = lo;
    p.pp_thr[row] = max(lo, (s_cq - kPPCand) * 16);
  }
}

// Kernel 3: window counts [lo, lo + nw1) and the candidate list (keys >= thr). A tile
// gathers its candidates in SMEM, then appends them with one global atomic and
// coalesced stores; a tile with more than kPPTileCand marks the row's list overflowed.
constexpr int kPPTileCand = 2048;
__global__ void __launch_bounds__(kThreads) topk_pp_win_kernel(TopkParams p) {
  // window counts per warp (no cross-warp contention on the dense window bins)
  __shared__ uint32_t cntw[kWarps][512];
  __shared__ uint32_t warp_sums[kWarps + 1];
  __shared__ int s_pre[kPPMaxRows + 1];
  __shared__ uint32_t s_cpos[kPPTileCand];
  __shared__ uint16_t s_ckey[kPPTileCand];
  __shared__ int s_cn, s_base;
  const int tid = threadIdx.x, lane = tid & 31, nn = p.nw1;
  uint32_t* cnt = cntw[tid >> 5];
  PPSched ps;
  pp_sched(p, s_pre, warp_sums, tid, ps);
  int it = blockIdx.x;
  if (it >= ps.total) {
    asm volatile("griddepcontrol.wait;" ::: "memory");  // no exit before the window kernel's
    return;
  }
  int row, t0;
  pp_item(p, ps, it, row, t0);
  uint4 r[kPPG];
  pp_load(p, row, t0, tid, r);  // the logits precede the pre-pass (stream order)
  // PDL (launched behind the window kernel): its pp_lo / pp_thr after its completion
  asm volatile("griddepcontrol.wait;" ::: "memory");
  int lo = p.pp_lo[row], thr = p.pp_thr[row];
  for (; it < ps.total; it += gridDim.x) {
    const int crow = row, ct0 = t0, clo = lo, cthr = thr;
    const int e = min(p.local_len[crow], ct0 + kPPTile);
    for (int b = tid; b < kWarps * 512; b += kThreads) (&cntw[0][0])[b] = 0;
    if (tid == 0) s_cn = 0;
    __syncthreads();
    uint64_t cms = 0;  // candidate masks, 8 bits per group
#pragma unroll
    for (int u = 0; u < kPPG; ++u) {
      if ((int)max_key_bound(r[u]) < clo) continue;
      const Keys8 k8(r[u]);
      const int i0 = ct0 + (u * kThreads + tid) * 8;
      // keys of the group inside the row (key 0 beyond it: below any window but lo = 0)
      const int nv = ::min(8, e - i0);
      uint32_t cm = 0;  // bit j: key j is a candidate
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        if (j >= nv) break;
        const int k = (int)k8.key(j);
        if ((unsigned)(k - clo) < (unsigned)nn) atomicAdd(&cnt[k - clo], 1u);
        cm |= (uint32_t)(k >= cthr) << j;
      }
      cms |= (uint64_t)cm << (8 * u);
    }
    // gather the candidates in SMEM (one SMEM atomic per warp)
    {
      const uint32_t nc = __popcll(cms);
      uint32_t incl = nc;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const uint32_t y = __shfl_up_sync(0xffffffffu, incl, o);
        if (lane >= o) incl += y;
      }
      const uint32_t wtot = __shfl_sync(0xffffffffu, incl, 31);
      int base = 0;
      if (lane == 31 && wtot) base = atomicAdd(&s_cn, (int)wtot);
      int c = __shfl_sync(0xffffffffu, base, 31) + (int)(incl - nc);
#pragma unroll
      for (int u = 0; u < kPPG; ++u) {
        uint32_t cm = (uint32_t)(cms >> (8 * u)) & 0xFFu;
        if (!cm) continue;
        const Keys8 k8(r[u]);
        const int i0 = ct0 + (u * kThreads + tid) * 8;
        while (cm) {
          const int j = __ffs(cm) - 1;
          cm &= cm - 1;
          if (c < kPPTileCand) { s_cpos[c] = (uint32_t)(i0 + j); s_ckey[c] = (uint16_t)k8.key(j); }
          ++c;
        }
      }
    }
    const int nit = it + (int)gridDim.x;
    if (nit < ps.total) {  // the next item's keys in flight during the append and flush
      pp_item(p, ps, nit, row, t0);
      pp_load(p, row, t0, tid, r);
      lo = p.pp_lo[row];
      thr = p.pp_thr[row];
    }
    __syncthreads();
    const int nc = s_cn;
    if (tid == 0 && nc)  // an overflowing tile pushes the row's count past kPPList
      s_base = atomicAdd(&p.pp_cn[crow], nc > kPPTileCand ? nc + kPPList : nc);
    uint32_t* wg = p.pp_win + (int64_t)crow * 512;
    for (int b = tid; b < nn; b += kThreads) {
      uint32_t v = 0;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) v += cntw[w][b];
      if (v) atomicAdd(&wg[b], v);
    }
    __syncthreads();
    if (nc) {
      const int base = s_base, m = min(min(nc, kPPTileCand), kPPList - base);
      uint32_t* pos = p.pp_pos + (int64_t)crow * kPPList + base;
      uint16_t* key = p.pp_key + (int64_t)crow * kPPList + base;
      for (int c = tid; c < m; c += kThreads) { pos[c] = s_cpos[c]; key[c] = s_ckey[c]; }
    }
    __syncthreads();
  }
}

struct OxParams {
  const __nv_bfloat16* y;  // [T, H, D] strided, D contiguous
  int64_t ys_row, ys_head;
  const float* lse;  // [T, H] strided
  int64_t ls_row, ls_head;
  int lse_base_e;
  __nv_bfloat16* out;  // [T, HPR, D]
  int64_t os_row, os_head;
  float* out_lse;  // [T, HPR] base-e, or null
  uint32_t* box;
  const uint64_t* peers;
  int W, rank, T, HPR, D, cap;
  int64_t off_data, off_lse;  // u32 words
  int* epoch;
  int* ticket;
  int* err;
  long long spin_ns;  // cross-rank spin deadline (<= 0: none)
};

__device__ __forceinline__ uint32_t canon(uint32_t w) { return w == kSent ? 0x7FFF7FFFu : w; }

template <int D>
__global__ void __launch_bounds__(256) o_exchange_kernel(OxParams p) {
  const int lane = threadIdx.x & 31;
  const int gw = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
  const int nw = gridDim.x * (blockDim.x / 32);
  __shared__ int s_par;
  if (threadIdx.x == 0) s_par = (*((volatile int*)p.epoch)) & 1;
  __syncthreads();
  const int par = s_par;
  const int HPR = p.HPR, W = p.W;
  constexpr int CPH = D / 8;  // uint4 chunks per head
  const int item_words = HPR * D / 2;
  const float kLog2e = 1.4426950408889634f;

  // ---- phase 1: push this rank's partial rows to the head owners
  for (int it = gw; it < p.T * W; it += nw) {
    const int row = it / W, dst = it % W;
    uint32_t* peer = reinterpret_cast<uint32_t*>(p.peers[dst]);
    uint32_t* dd = peer + p.off_data + ((int64_t)(par * p.cap + row) * W + p.rank) * item_words;
    for (int c = lane; c < HPR * CPH; c += 32) {
      const int h = c / CPH, part = c % CPH;
      const __nv_bfloat16* src = p.y + (int64_t)row * p.ys_row + (int64_t)(dst * HPR + h) * p.ys_head + part * 8;
      uint4 v = *reinterpret_cast<const uint4*>(src);
      v.x = canon(v.x); v.y = canon(v.y); v.z = canon(v.z); v.w = canon(v.w);
      st_v4(dd + h * (D / 2) + part * 4, v);
    }
    // HPR can exceed a warp (DCP2: 48 heads per rank)
    for (int h = lane; h < HPR; h += 32) {
      float l = p.lse[(int64_t)row * p.ls_row + (int64_t)(dst * HPR + h) * p.ls_head];
      if (p.lse_base_e) l *= kLog2e;
      uint32_t b = __float_as_uint(l);
      if (b == kSent) b = 0x7FC00000u;
      uint32_t* dl = peer + p.off_lse + ((int64_t)(par * p.cap + row) * W + p.rank) * HPR;
      st_u32(dl + h, b);
    }
  }

  // ---- phase 2: merge the W partials of this rank's heads
  for (int it = gw; it < p.T * HPR; it += nw) {
    const int row = it / HPR, h = it % HPR;
    uint32_t* lb = p.box + p.off_lse + ((int64_t)(par * p.cap + row) * W) * HPR;
    float l = -INFINITY;
    long long t0 = now_ns();
    if (lane < W) {
      uint32_t b;
      while ((b = ld_sys(lb + lane * HPR + h)) == kSent) {
        if (spin_late(p.spin_ns, t0)) { spin_fail(p.err, 10); break; }
      }
      l = __uint_as_float(b);
    }
    float m = l;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    float w = (lane < W && m != -INFINITY && l != -INFINITY) ? exp2f(l - m) : 0.f;
    float sum = w;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    const float inv = sum > 0.f ? 1.f / sum : 0.f;
    const float wn = w * inv;

    const uint32_t* db = p.box + p.off_data + ((int64_t)(par * p.cap + row) * W) * item_words + h * (D / 2);
    constexpr int LPC = CPH >= 32 ? 1 : 32 / CPH;  // lanes per chunk
    constexpr int CPL = CPH >= 32 ? CPH / 32 : 1;  // chunks per lane
    constexpr int NS = (kMaxW + LPC - 1) / LPC;    // sources per lane
    const int sub = lane / (CPH >= 32 ? 32 : CPH);
    float ws[NS];
#pragma unroll
    for (int i = 0; i < NS; ++i) ws[i] = __shfl_sync(0xffffffffu, wn, (sub + i * LPC) & 31);
    float acc[CPL][8];
#pragma unroll
    for (int a = 0; a < CPL; ++a)
#pragma unroll
      for (int j = 0; j < 8; ++j) acc[a][j] = 0.f;
#pragma unroll
    for (int a = 0; a < CPL; ++a) {
      const int c = (CPH >= 32) ? (lane + 32 * a) : (lane % CPH);
      uint4 v[NS];
      // issue every source's load first, then re-poll only the ones still armed
#pragma unroll
      for (int i = 0; i < NS; ++i) {
        const int s = sub + i * LPC;
        if (s < W) v[i] = ld_sys_v4(db + (int64_t)s * item_words + c * 4);
      }
#pragma unroll
      for (int i = 0; i < NS; ++i) {
        const int s = sub + i * LPC;
        if (s >= W) continue;
        const uint32_t* q = db + (int64_t)s * item_words + c * 4;
        while (v[i].x == kSent || v[i].y == kSent || v[i].z == kSent || v[i].w == kSent) {
          if (spin_late(p.spin_ns, t0)) { spin_fail(p.err, 11); break; }
          v[i] = ld_sys_v4(q);
        }
        st_v4(const_cast<uint32_t*>(q), make_uint4(kSent, kSent, kSent, kSent));
        const float w_ = ws[i];
        if (w_ == 0.f) continue;  // empty partial (LSE -inf): its rows may hold NaN
        uint32_t ww[4] = {v[i].x, v[i].y, v[i].z, v[i].w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          acc[a][2 * j] += w_ * __uint_as_float(ww[j] << 16);
          acc[a][2 * j + 1] += w_ * __uint_as_float(ww[j] & 0xFFFF0000u);
        }
      }
    }
    if (LPC > 1) {
#pragma unroll
      for (int o = CPH; o < 32; o <<= 1)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[0][j] += __shfl_xor_sync(0xffffffffu, acc[0][j], o);
    }
    if (lane < (CPH >= 32 ? 32 : CPH)) {
#pragma unroll
      for (int a = 0; a < CPL; ++a) {
        const int c = (CPH >= 32) ? (lane + 32 * a) : lane;
        __nv_bfloat16* o = p.out + (int64_t)row * p.os_row + (int64_t)h * p.os_head + c * 8;
        uint4 r;
        uint32_t rr[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          __nv_bfloat162 t = __floats2bfloat162_rn(acc[a][2 * j], acc[a][2 * j + 1]);
          rr[j] = *reinterpret_cast<uint32_t*>(&t);
        }
        r = make_uint4(rr[0], rr[1], rr[2], rr[3]);
        *reinterpret_cast<uint4*>(o) = r;
      }
    }
    if (p.out_lse && lane == 0)
      p.out_lse[(int64_t)row * HPR + h] = (m == -INFINITY) ? -INFINITY : (m + log2f(sum)) / kLog2e;
    __syncwarp();
    if (lane < W) st_u32(lb + lane * HPR + h, kSent);
  }

  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    if (atomicAdd(p.ticket, 1) == (int)gridDim.x - 1) {
      *p.ticket = 0;
      __threadfence();
      atomicXor(p.epoch, 1);  // only the parity is used: flip it (never overflows)
    }
  }
}

}  // namespace k31dcpx

#include "topk_v2.cuh"

// A second copy of the top-k device code (namespace k31dcpx_st) serves only
// topk_v2_static_kernel. Sharing the __noinline__ helpers (v2_complete, v2_cg, ...) with a new
// caller changes their ptxas calling convention and so the SASS of topk_v2_kernel<512> (measured
// +1.3..+5.3 us/layer on the ticket walk at B56/B64); with its own copies, topk_v2_kernel<512>
// and its callees keep the development branch's caller set.
namespace k31dcpx_st {
using namespace k31dcpx;
}
#define k31dcpx k31dcpx_st
#define K31_TOPK_ST_COPY 1  // TRUNC compiles in this copy only
#include "topk_v2.cuh"
#undef K31_TOPK_ST_COPY
#undef k31dcpx

// A fourth copy (namespace k31dcpx_lr) holds the long-row candidate-pass variant of the static
// kernel (TRUNC as in the st copy). The main and st copies compile from the development branch's text: set_topk_lr(0) (the default)
// launches the development branch's kernels.
namespace k31dcpx_lr {
using namespace k31dcpx;
}
#define k31dcpx k31dcpx_lr
#define K31_TOPK_ST_COPY 1
#define K31_TOPK_LR_COPY 1
#include "topk_v2.cuh"
#undef K31_TOPK_LR_COPY
#undef K31_TOPK_ST_COPY
#undef k31dcpx

// RowPipe port onto the static walk: a fifth copy (namespace k31dcpx_rp) = the LR copy plus the
// RowPipe publication (early PDL release + per-row ready queue) in topk_v2_static_kernel. Launched only with RowPipe
// on and the LR knob set; every other copy compiles from the development branch's text (off: its kernels and SASS).
namespace k31dcpx_rp {
using namespace k31dcpx;
}
#define k31dcpx k31dcpx_rp
#define K31_TOPK_ST_COPY 1
#define K31_TOPK_LR_COPY 1
#define K31_TOPK_RP_COPY 1
#include "topk_v2.cuh"
#undef K31_TOPK_RP_COPY
#undef K31_TOPK_LR_COPY
#undef K31_TOPK_ST_COPY
#undef k31dcpx

// RowPipe on the ticket walk: a sixth copy (namespace k31dcpx_rpt) = the development branch's main-copy device code
// (no TRUNC, no LR) plus the RowPipe helpers; only topk_v2_ticket_kernel<512> is instantiated from it (own
// __noinline__ helpers: the main copy's topk_v2_kernel<512> keeps the development branch's caller set and SASS).
namespace k31dcpx_rpt {
using namespace k31dcpx;
}
#define k31dcpx k31dcpx_rpt
#define K31_TOPK_RP_COPY 1
#include "topk_v2.cuh"
#undef K31_TOPK_RP_COPY
#undef k31dcpx

// ------------------------------------------------------------------ host side
using namespace k31dcpx;

static int g_num_sms = 0;
// Captured by value into each launch (CUDA graphs keep the value at capture time).
static long long g_spin_ns = kSpinNsDefault;

void set_spin_ns(int64_t ns) { g_spin_ns = (long long)ns; }
int64_t get_spin_ns() { return (int64_t)g_spin_ns; }

// int32 words of a DcpExchange's top-k pre-pass buffer for ``cap`` rows (zeroed once).
int64_t topk_pp_words(int64_t cap) {
  return cap * (kCoarseBins + 512 + 4 + kPPList + kPPList / 2);
}

// Dynamic SMEM of a top-k CTA: the staged keys, or the key-streaming ring.
static size_t topk_dyn_smem(int64_t segmax, bool pre) {
  return segmax > 0 ? (size_t)segmax * 2 : pre ? (size_t)kChunkBytes : (size_t)kRingBytes;
}

// Co-resident top-k clusters of ``cluster`` CTAs with ``segmax`` staged keys each
// (cudaOccupancyMaxActiveClusters; cached per shape). A launch walks rows beyond it in
// turns, so the decode policy (``DcpxDecode.launch_params``) keeps a step's rows within
// it: cluster packing per GPC makes it smaller than SMs x CTAs per SM / cluster.
// ``pre``: a pre-pass launch (segmax == 0, a ``pp`` buffer and every row on the centred
// 1R path; ops.topk_prepass decides), whose ring is one chunk.
static int resident_clusters_for(int64_t cluster, int64_t segmax, bool pre) {
  TORCH_CHECK(cluster >= 1 && cluster <= 16 && segmax >= 0);
  static std::map<std::pair<int64_t, int64_t>, int> resident;
  const size_t dyn = topk_dyn_smem(segmax, pre);
  auto key = std::make_pair(cluster, (int64_t)dyn);
  auto itr = resident.find(key);
  if (itr != resident.end()) return itr->second;
  auto kern = topk_merge_kernel<16>;
  static bool configured = false;
  if (!configured) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
    cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    configured = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)cluster, 1, 1);
  cfg.blockDim = dim3(kThreads, 1, 1);
  cfg.dynamicSmemBytes = dyn;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = (unsigned)cluster;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  int nres = 0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveClusters(&nres, (void*)kern, &cfg));
  TORCH_CHECK(nres >= 1, "topk_merge: no co-resident cluster");
  resident[key] = nres;
  return nres;
}
int64_t topk_resident_clusters(int64_t cluster, int64_t segmax, bool pre) {
  return resident_clusters_for(cluster, segmax, pre && segmax == 0);
}

void topk_merge(torch::Tensor logits, torch::Tensor local_len, torch::Tensor global_len,
                torch::Tensor out, torch::Tensor out_count,
                c10::optional<torch::Tensor> block_table, int64_t block_size, int64_t next_n,
                int64_t block_stride, c10::optional<torch::Tensor> req_of_row, int64_t tie_rank,
                int64_t box, int64_t mc, torch::Tensor peers, int64_t W, int64_t rank,
                int64_t K, int64_t cap, int64_t cap1, int64_t nw1, int64_t w1c, int64_t off_w1,
                int64_t off_c1, int64_t off_f1, int64_t off_r8, int64_t off_r4,
                int64_t off_tl, int64_t off_tr, int64_t off_tk, int64_t interleave,
                int64_t small_ctx, torch::Tensor epoch,
                torch::Tensor ticket, torch::Tensor err, int64_t cluster, int64_t segmax,
                c10::optional<torch::Tensor> dbg, c10::optional<torch::Tensor> stats,
                c10::optional<torch::Tensor> pp, int64_t pp_min) {
  TORCH_CHECK(logits.dtype() == torch::kBFloat16 && logits.stride(1) == 1);
  TORCH_CHECK(W <= kMaxW && cluster >= 1 && cluster <= 16);
  TORCH_CHECK(K >= 1 && K <= kMaxK, "topk_merge: K must be in [1, 2048]");
  TORCH_CHECK(nw1 == 0 || nw1 == 256 || nw1 == 512);
  const int T = (int)logits.size(0);
  if (T == 0) return;
  const c10::cuda::CUDAGuard guard(logits.device());
  TopkParams p{};
  p.logits = reinterpret_cast<const uint16_t*>(logits.data_ptr());
  p.lstride = logits.stride(0);
  p.local_len = local_len.data_ptr<int>();
  p.global_len = global_len.data_ptr<int>();
  p.out = out.data_ptr<int>();
  p.ostride = out.stride(0);
  p.out_count = out_count.data_ptr<int>();
  p.block_table = block_table.has_value() ? block_table->data_ptr<int>() : nullptr;
  p.bt_stride = block_table.has_value() ? block_table->stride(0) : 0;
  p.block_size = (int)block_size;
  p.next_n = (int)next_n;
  p.block_stride = block_stride > 0 ? (int)block_stride : (int)block_size;
  p.req_of_row = req_of_row.has_value() ? req_of_row->data_ptr<int>() : nullptr;
  p.tie_rank = (int)tie_rank;
  p.box = reinterpret_cast<uint32_t*>(box);
  p.mc = (uint64_t)mc;
  p.peers = reinterpret_cast<const uint64_t*>(peers.data_ptr<int64_t>());
  p.W = (int)W; p.rank = (int)rank; p.K = (int)K; p.T = T;
  p.cap = (int)cap; p.cap1 = (int)cap1; p.nw1 = (int)nw1; p.w1c = (int)w1c;
  p.off_w1 = off_w1; p.off_c1 = off_c1; p.off_f1 = off_f1; p.off_r8 = off_r8;
  p.off_r4 = off_r4; p.small_ctx = (int)small_ctx;
  p.off_tl = off_tl; p.off_tr = off_tr; p.off_tk = off_tk;
  p.interleave = (int)interleave;
  TORCH_CHECK(interleave >= 1);
  p.stats = stats.has_value() ? stats->data_ptr<int>() : nullptr;
  TORCH_CHECK(!dbg.has_value() || dbg->numel() >= 32, "topk_merge: dbg needs 32 int64");
  p.dbg = dbg.has_value() ? reinterpret_cast<long long*>(dbg->data_ptr<int64_t>()) : nullptr;
  // profiling: one kDbgRow-stamp record per row when dbg is large enough
  p.dbg_rows = dbg.has_value() && dbg->numel() >= (int64_t)kDbgRow * logits.size(0) ? 1 : 0;
  p.epoch = epoch.data_ptr<int>();
  p.ticket = ticket.data_ptr<int>();
  p.err = err.data_ptr<int>();
  p.segmax = (int)segmax;
  p.spin_ns = g_spin_ns;
  TORCH_CHECK(T <= cap);
  // Pre-pass: launches whose rows all take the centred 1R path with keys in global
  // memory (the large batches) get their key passes from the two balanced kernels.
  p.pre = pp.has_value() && segmax == 0 && w1c && nw1 > 0 && T <= cap1 ? 1 : 0;
  TORCH_CHECK(pp_min >= 0 && pp_min < (1LL << 30));
  p.pp_min = (int)pp_min;
  // The key-streaming ring: every chunk for launches that stream keys (no pre-pass, or
  // rows of at most pp_min keys when the deeper ring keeps the rows co-resident), one
  // chunk when only the pre-pass's rare fallback passes stream (4 CTAs per SM).
  const bool deep_ring = !p.pre || (p.pp_min > 0 && T <= resident_clusters_for(cluster, segmax, false));
  p.ring_stages = deep_ring ? kRingStages : 1;
  if (p.pre) {
    TORCH_CHECK(pp->dtype() == torch::kInt32 && pp->is_contiguous() &&
                    pp->numel() >= topk_pp_words(cap),
                "topk_merge: pre-pass buffer too small");
    uint32_t* b = reinterpret_cast<uint32_t*>(pp->data_ptr<int>());
    p.pp_hist = b;
    b += cap * kCoarseBins;
    p.pp_win = b;
    b += cap * 512;
    p.pp_lo = reinterpret_cast<int*>(b);
    b += cap;
    p.pp_thr = reinterpret_cast<int*>(b);
    b += cap;
    p.pp_spare = reinterpret_cast<int*>(b);
    b += cap;
    p.pp_cn = reinterpret_cast<int*>(b);
    b += cap;
    p.pp_pos = b;
    b += cap * kPPList;
    p.pp_key = reinterpret_cast<uint16_t*>(b);
  }
  TORCH_CHECK(epoch.numel() >= T, "topk_merge: one epoch per row");

  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)cluster, 1, 1);
  cfg.blockDim = dim3(kThreads, 1, 1);
  cfg.dynamicSmemBytes = topk_dyn_smem(segmax, !deep_ring);
  cfg.stream = c10::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = (unsigned)cluster;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  // Programmatic dependent launch: never (stream-serialized launches). The decode's
  // DSA sparse core polls its q tiles before its PDL wait, so the kernel before it
  // must not release it early; a PDL top-k measured neutral (16-rank B1 step, PDL at
  // <= 16 rows vs never: 2 us per 9 layers). With the release at kernel entry (since
  // removed) the 16-rank step hung at 64 rows (B8 q8, trtllm-gen).
  constexpr int s_pdl_rows = 0;
  const bool s_pdl = T <= s_pdl_rows;
  attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  auto kern = topk_merge_kernel<16>;
  // Persistent rows: at most the co-resident cluster count (identical on every
  // rank, so all ranks walk the rows in the same order).
  const int nres = resident_clusters_for(cluster, segmax, !deep_ring);
  cfg.gridDim = dim3((unsigned)cluster, (unsigned)std::min(T, nres), 1);
  cfg.numAttrs = s_pdl ? 2 : 1;
  p.pdl = s_pdl ? 1 : 0;
  if (p.pre) {
    TORCH_CHECK(T <= kPPMaxRows, "topk_merge: pre-pass rows > ", kPPMaxRows);
    // persistent: every co-resident CTA (no more than the items' upper bound)
    static int s_grid1 = 0, s_grid3 = 0;
    if (!s_grid1) {
      int dev, sms, occ1 = 0, occ3 = 0;
      C10_CUDA_CHECK(cudaGetDevice(&dev));
      C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
      C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ1, topk_pp_hist_kernel, kThreads, 0));
      C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ3, topk_pp_win_kernel, kThreads, 0));
      s_grid1 = sms * std::max(1, occ1);
      s_grid3 = sms * std::max(1, occ3);
    }
    const int64_t items = (int64_t)T * ((logits.size(1) + kPPTile - 1) / kPPTile);
    const dim3 g((unsigned)std::max<int64_t>(1, std::min<int64_t>(s_grid1, items)), 1, 1);
    const dim3 g3((unsigned)std::max<int64_t>(1, std::min<int64_t>(s_grid3, items)), 1, 1);
    topk_pp_hist_kernel<<<g, kThreads, 0, cfg.stream>>>(p);
    C10_CUDA_CHECK(cudaGetLastError());
    // the window and window-count kernels launch programmatically behind their
    // predecessor (each waits on griddepcontrol for its predecessor's results); the
    // merge kernel keeps its own launch rule below
    cudaLaunchAttribute pa[1];
    pa[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    pa[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t c2 = {};
    c2.blockDim = dim3(kThreads, 1, 1);
    c2.stream = cfg.stream;
    c2.attrs = pa;
    c2.numAttrs = 1;
    c2.gridDim = dim3((unsigned)T, 1, 1);
    C10_CUDA_CHECK(cudaLaunchKernelEx(&c2, topk_pp_window_kernel, p));
    c2.gridDim = g3;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&c2, topk_pp_win_kernel, p));
  }
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, p));
}

void o_exchange(torch::Tensor y, torch::Tensor lse, bool lse_base_e, torch::Tensor out,
                c10::optional<torch::Tensor> out_lse, int64_t box, torch::Tensor peers,
                int64_t W, int64_t rank, int64_t HPR, int64_t cap, int64_t off_data,
                int64_t off_lse, torch::Tensor epoch, torch::Tensor ticket, torch::Tensor err,
                int64_t grid) {
  TORCH_CHECK(y.dtype() == torch::kBFloat16 && y.stride(2) == 1);
  const int T = (int)y.size(0);
  if (T == 0) return;
  const int D = (int)y.size(2);
  TORCH_CHECK(D == 128 || D == 512);
  TORCH_CHECK(T <= cap);
  const c10::cuda::CUDAGuard guard(y.device());
  OxParams p;
  p.y = reinterpret_cast<const __nv_bfloat16*>(y.data_ptr());
  p.ys_row = y.stride(0); p.ys_head = y.stride(1);
  p.lse = lse.data_ptr<float>();
  p.ls_row = lse.stride(0); p.ls_head = lse.stride(1);
  p.lse_base_e = lse_base_e ? 1 : 0;
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.os_row = out.stride(0); p.os_head = out.stride(1);
  p.out_lse = out_lse.has_value() ? out_lse->data_ptr<float>() : nullptr;
  p.box = reinterpret_cast<uint32_t*>(box);
  p.peers = reinterpret_cast<const uint64_t*>(peers.data_ptr<int64_t>());
  p.W = (int)W; p.rank = (int)rank; p.T = T; p.HPR = (int)HPR; p.D = D; p.cap = (int)cap;
  p.off_data = off_data; p.off_lse = off_lse;
  p.epoch = epoch.data_ptr<int>(); p.ticket = ticket.data_ptr<int>(); p.err = err.data_ptr<int>();
  p.spin_ns = g_spin_ns;
  auto stream = c10::cuda::getCurrentCUDAStream();
  const int items = max(T * (int)W, T * (int)HPR);
  int g = (int)std::min<int64_t>(grid, (items + 7) / 8);
  g = std::max(g, 1);
  if (D == 128) o_exchange_kernel<128><<<g, 256, 0, stream>>>(p);
  else o_exchange_kernel<512><<<g, 256, 0, stream>>>(p);
  C10_CUDA_CHECK(cudaGetLastError());
}

int64_t max_coresident_ox(int64_t D) {
  int dev;
  cudaGetDevice(&dev);
  int sms;
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  int occ = 0;
  if (D == 128)
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, o_exchange_kernel<128>, 256, 0);
  else
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, o_exchange_kernel<512>, 256, 0);
  return (int64_t)sms * occ;
}

// ------------------------------------------------------------------ top-k v2 (host)
// u32 words of the v2 mailboxes: round 1, tie round, radix rounds, R2 round (2 parities each).
std::vector<int64_t> topk_v2_layout(int64_t cap, int64_t W) {
  const int64_t r1 = 2 * cap * W * kV2Msg, tie = 2 * cap * W * kV2Tie,
                rad = 2 * cap * kV2RadR * W * 256,
                r2 = 2 * std::min<int64_t>(cap, kR2Rows) * W * kR2W;
  // {round 1, tie round, radix rounds, total words, the R2 round}
  return {0, r1, r1 + tie, r1 + tie + rad + r2, r1 + tie + rad};
}

static constexpr size_t kV2Dyn = 0;

// Co-resident topk_v2 CTAs (a launch walks rows beyond it in turns, NVLink rounds included).
// resident CTAs of the 512-thread top-k variant (two per SM); *wide: of the 1024-thread
// variant (one per SM), used when every row fits in it
int64_t topk_v2_resident_of(int* wide) {
  static int v = 0, w = 0;
  if (!v) {
    int dev, sms, occ = 0, occw = 0, occ2 = 0;
    C10_CUDA_CHECK(cudaGetDevice(&dev));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    // ~110 KB CTAs (one row each): the largest SMEM carveout
    C10_CUDA_CHECK(cudaFuncSetAttribute(topk_v2_kernel<kV2T>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    C10_CUDA_CHECK(cudaFuncSetAttribute(k31dcpx_st::topk_v2_static_kernel<kV2T>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    C10_CUDA_CHECK(cudaFuncSetAttribute(topk_v2_kernel<1024>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    C10_CUDA_CHECK(cudaFuncSetAttribute(topk_v2_redo_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ2, topk_v2_redo_kernel, kV2T, kV2Dyn));
    TORCH_CHECK(occ2 >= 1, "topk_v2: the complete row body does not fit");
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, topk_v2_kernel<kV2T>, kV2T, kV2Dyn));
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occw, topk_v2_kernel<1024>, 1024, kV2Dyn));
    int occs = 0;  // the static-walk kernel walks rows by the same resident count
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occs, k31dcpx_st::topk_v2_static_kernel<kV2T>, kV2T, kV2Dyn));
    TORCH_CHECK(occs == occ, "topk_v2: static-walk kernel residency ", occs, " != ", occ);
    v = sms * occ;
    w = sms * occw;
  }
  if (wide) *wide = w;
  return v;
}
int64_t topk_v2_resident() { return topk_v2_resident_of(nullptr); }

// LS2 helper slots (topk_v2.cuh): one zeroed buffer per process and device, allocated at the first eager
// launch (never inside a stream capture: a capturing first call runs without helpers). The redo kernel keeps
// the control words zero between launches. Shared by every DcpExchange of the process on that device:
// top-k launches on one device must stay stream-ordered (as the v2 mailboxes already require).
static uint32_t* topk_v2_ls2_buf(cudaStream_t stream) {
  static uint32_t* buf = nullptr;
  static int buf_dev = -1;
  int dev;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  if (buf) {
    TORCH_CHECK(dev == buf_dev, "topk_v2: LS2 slots belong to another device");
    return buf;
  }
  if (!K31_LS2 || kLs2HMax <= 0) return nullptr;
  cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
  C10_CUDA_CHECK(cudaStreamIsCapturing(stream, &st));
  if (st != cudaStreamCaptureStatusNone) return nullptr;
  const size_t bytes = ((size_t)kLs2Ctl + (size_t)kLs2HMax * kLs2SlotW) * sizeof(uint32_t);
  C10_CUDA_CHECK(cudaMalloc(&buf, bytes));
  C10_CUDA_CHECK(cudaMemsetAsync(buf, 0, bytes, stream));
  buf_dev = dev;
  return buf;
}

// TKDYN: row tickets for 512-thread launches with T > resident CTAs. One zeroed
// 2-word buffer per process and device, allocated at the first eager launch that needs it
// (never inside a stream capture: a capturing first call runs the static walk). The launch's
// last CTA re-zeroes it. set_topk_dyn(0) keeps the static walk (A/B control, same binary).
static bool g_tk_dyn = true;
void set_topk_dyn(int64_t on) { g_tk_dyn = on != 0; }
int64_t get_topk_dyn() { return g_tk_dyn ? 1 : 0; }
static unsigned int* g_tk_buf_ptr = nullptr;  // the RowPipe tickets, once allocated (topk_v2_rp_ptr)
static unsigned int* topk_v2_tk_buf_if_any() { return g_tk_buf_ptr; }
static unsigned int* topk_v2_tk_buf(cudaStream_t stream) {
  static unsigned int* buf = nullptr;
  static int buf_dev = -1;
  int dev;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  if (buf) {
    TORCH_CHECK(dev == buf_dev, "topk_v2: TKDYN tickets belong to another device");
    return buf;
  }
  cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
  C10_CUDA_CHECK(cudaStreamIsCapturing(stream, &st));
  if (st != cudaStreamCaptureStatusNone) return nullptr;
  C10_CUDA_CHECK(cudaMalloc(&buf, 2 * sizeof(unsigned int)));
  C10_CUDA_CHECK(cudaMemsetAsync(buf, 0, 2 * sizeof(unsigned int), stream));
  buf_dev = dev;
  g_tk_buf_ptr = buf;
  return buf;
}

// Long-row candidate-pass knob: 0 the development branch's kernels (default); m > 0 the LR static kernel with mode bits m (1 branch-free mask
// loop, 2 per-warp chunk copies). The host sets it (set_topk_lr; DcpxDecode: 1 on Rubin). Static walk (512
// threads) only.
static int g_lr_mode = 0, g_lr_dev_mode = -1;
static int64_t g_lr_launches = 0;
static int lr_mode_now() { return g_lr_mode; }
void set_topk_lr(int64_t m) { g_lr_mode = (int)m; }
int64_t get_topk_lr() { return lr_mode_now(); }
int64_t get_topk_lr_fired() { return g_lr_launches; }
// RowPipe: per-row hand-off topk_v2 -> SparseMlaDecodeTS (topk_v2.cuh V2Params::rp). One zeroed buffer per
// process and device (header + queue + flags, kRpCap rows), allocated at the first eager launch with the mode on (never
// in a capture). Mode 0 off, 1 ready queue (ticketed consumer), 2 per-row flags (fixed row map), 3 early PDL release only.
// The 512-thread variant only (T > the wide 1024-thread grid); topk_v2_rp_ptr(T) says whether a launch of T rows
// publishes, so the consumer is launched in the matching mode (a published launch whose consumer does not reset the
// flags leaves them set: the caller pairs them).
static int g_rp_mode = 0;
static unsigned int* g_rp_buf = nullptr;
static int g_rp_dev = -1;
static constexpr size_t kRpWords = (size_t)kRpQ + 2 * (size_t)kRpCap;
void set_topk_rowpipe(int64_t mode) {
  TORCH_CHECK(mode >= 0 && mode <= 3, "topk_v2 RowPipe mode must be 0-3");
  g_rp_mode = (int)mode;
}
int64_t get_topk_rowpipe() { return g_rp_mode; }
// RowPipe ticket-walk launches (T > resident CTAs, TKDYN): 0 = the development branch's topk_v2_kernel<512> (no publication),
// 1 = k31dcpx_rpt::topk_v2_ticket_kernel without publication (one-body control), 2 = that kernel publishing when
// RowPipe is on (topk_v2_rp_ptr(T) != 0). Default 0.
static int g_rp_tk = 0;
static long long g_rp_tk_launches = 0;
void set_topk_rowpipe_tk(int64_t m) {
  TORCH_CHECK(m >= 0 && m <= 2, "topk_v2 RowPipe ticket mode must be 0-2");
  g_rp_tk = (int)m;
}
int64_t get_topk_rowpipe_tk() { return g_rp_tk; }
int64_t get_topk_rowpipe_tk_fired() { return g_rp_tk_launches; }
static unsigned int* topk_v2_rp_buf(cudaStream_t stream) {
  int dev;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  if (g_rp_buf) {
    TORCH_CHECK(dev == g_rp_dev, "topk_v2: RowPipe words belong to another device");
    return g_rp_buf;
  }
  cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
  C10_CUDA_CHECK(cudaStreamIsCapturing(stream, &st));
  if (st != cudaStreamCaptureStatusNone) return nullptr;
  C10_CUDA_CHECK(cudaMalloc(&g_rp_buf, kRpWords * sizeof(unsigned int)));
  C10_CUDA_CHECK(cudaMemsetAsync(g_rp_buf, 0, kRpWords * sizeof(unsigned int), stream));
  g_rp_dev = dev;
  return g_rp_buf;
}
// The RowPipe words a topk_v2 launch of T rows publishes into (0: that launch does not publish).
int64_t topk_v2_rp_ptr(int64_t T) {
  if (g_rp_mode == 0 || g_rp_buf == nullptr || T > kRpCap) return 0;
  int nwide = 0;
  const int nres = (int)topk_v2_resident_of(&nwide);
  // RowPipe: only the static LR walk publishes (nwide < T <= resident CTAs, K31_TOPK_LR > 0); ticket
  // launches (T > resident) and the wide variant run the development branch's kernels without publication.
  if (T <= nwide) return 0;
  if (T > nres) {
    // the ticket walk publishes in ticket mode 2 (TKDYN on and its tickets allocated)
    if (g_rp_tk != 2 || !g_tk_dyn || topk_v2_tk_buf_if_any() == nullptr) return 0;
    return (int64_t)reinterpret_cast<uintptr_t>(g_rp_buf);
  }
  if (lr_mode_now() <= 0) return 0;
  return (int64_t)reinterpret_cast<uintptr_t>(g_rp_buf);
}
// Tests / benches: zero the RowPipe words (stream-ordered).
void topk_v2_rp_reset() {
  if (g_rp_buf)
    C10_CUDA_CHECK(cudaMemsetAsync(g_rp_buf, 0, kRpWords * sizeof(unsigned int), c10::cuda::getCurrentCUDAStream()));
}
// Tests / benches: copy the RowPipe words (header, queue, flags) into an int32 tensor (stream-ordered).
void topk_v2_rp_read(torch::Tensor dst) {
  TORCH_CHECK(dst.is_cuda() && dst.dtype() == torch::kInt32 && dst.is_contiguous());
  if (!g_rp_buf) return;
  const size_t n = std::min((size_t)dst.numel(), kRpWords);
  C10_CUDA_CHECK(cudaMemcpyAsync(dst.data_ptr<int>(), g_rp_buf, n * sizeof(unsigned int), cudaMemcpyDeviceToDevice,
                                 c10::cuda::getCurrentCUDAStream()));
}
// K34 residency check: {registers, static smem, max threads} of the 512-thread top-k kernel.
std::vector<int64_t> topk_v2_func_attrs() {
  cudaFuncAttributes a;
  C10_CUDA_CHECK(cudaFuncGetAttributes(&a, k31dcpx_rp::topk_v2_static_kernel<kV2T>));
  return {a.numRegs, (int64_t)a.sharedSizeBytes, a.maxThreadsPerBlock, (int64_t)a.localSizeBytes};
}

void topk_v2(torch::Tensor logits, torch::Tensor local_len, torch::Tensor global_len,
             torch::Tensor out, torch::Tensor out_count, c10::optional<torch::Tensor> block_table,
             int64_t block_size, int64_t block_stride, int64_t next_n,
             c10::optional<torch::Tensor> req_of_row, int64_t box, int64_t mc, torch::Tensor peers,
             int64_t W, int64_t rank, int64_t K, int64_t cap, int64_t interleave,
             torch::Tensor epoch, torch::Tensor err,
             c10::optional<torch::Tensor> stats, c10::optional<torch::Tensor> dbg) {
  TORCH_CHECK(logits.dtype() == torch::kBFloat16 && logits.stride(1) == 1);
  TORCH_CHECK(W >= 1 && W <= kV2MaxW, "topk_v2: DCP size must be in [1, 8]");
  TORCH_CHECK(K >= 1 && K <= kMaxK, "topk_v2: K must be in [1, 2048]");
  TORCH_CHECK(interleave >= 1);
  const int T = (int)logits.size(0);
  if (T == 0) return;
  TORCH_CHECK(T <= cap && epoch.numel() >= 2 * cap, "topk_v2: rows > cap or epoch < 2 cap");
  const c10::cuda::CUDAGuard guard(logits.device());
  V2Params p{};
  p.logits = reinterpret_cast<const uint16_t*>(logits.data_ptr());
  p.lstride = logits.stride(0);
  p.lcols = (int)logits.size(1);
  p.local_len = local_len.data_ptr<int>();
  p.global_len = global_len.data_ptr<int>();
  p.out = out.data_ptr<int>();
  p.ostride = out.stride(0);
  p.out_count = out_count.data_ptr<int>();
  p.block_table = block_table.has_value() ? block_table->data_ptr<int>() : nullptr;
  p.bt_stride = block_table.has_value() ? block_table->stride(0) : 0;
  p.block_size = (int)block_size;
  p.block_stride = block_stride > 0 ? (int)block_stride : (int)block_size;
  p.next_n = (int)next_n;
  p.req_of_row = req_of_row.has_value() ? req_of_row->data_ptr<int>() : nullptr;
  p.box = reinterpret_cast<uint32_t*>(box);
  p.mc = (uint64_t)mc;
  p.peers = reinterpret_cast<const uint64_t*>(peers.data_ptr<int64_t>());
  p.W = (int)W; p.rank = (int)rank; p.K = (int)K; p.T = T; p.cap = (int)cap;
  p.interleave = (int)interleave;
  const auto lay = topk_v2_layout(cap, W);
  p.off_r1 = lay[0]; p.off_tie = lay[1]; p.off_rad = lay[2]; p.off_r2 = lay[4];
  p.epoch = epoch.data_ptr<int>();
  p.redo = p.epoch + cap;  // the epoch buffer's second half
  p.err = err.data_ptr<int>();
  p.spin_ns = g_spin_ns;
  p.stats = stats.has_value() ? stats->data_ptr<int>() : nullptr;
  TORCH_CHECK(!dbg.has_value() || dbg->numel() >= (int64_t)kV2Dbg * T, "topk_v2: dbg too small");
  p.dbg = dbg.has_value() ? reinterpret_cast<long long*>(dbg->data_ptr<int64_t>()) : nullptr;
  int nwide = 0;
  const int nres = (int)topk_v2_resident_of(&nwide);
  if (g_tk_dyn) (void)topk_v2_tk_buf(c10::cuda::getCurrentCUDAStream());  // TKDYN: allocate at the first eager call
  if (g_rp_mode) (void)topk_v2_rp_buf(c10::cuda::getCurrentCUDAStream());  // RowPipe: allocate at the first eager call
  TORCH_CHECK(nres >= 1, "topk_v2: no resident CTA");
  // per shape: 1024 threads per row when every row gets an SM of its own (r1/r8:
  // the row's front end over twice the threads), else 512 (two rows per SM)
  const bool wide = T <= nwide;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)std::min(T, wide ? nwide : nres), 1, 1);
  cfg.blockDim = dim3(wide ? 1024 : kV2T, 1, 1);
  cfg.dynamicSmemBytes = kV2Dyn;
  cfg.stream = c10::cuda::getCurrentCUDAStream();
  // PDL: the prologue (barrier init) overlaps the logits kernel; the kernel never
  // releases its dependents early (they start at its completion).
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  if (!wide) {  // rows that need the complete body run it in their CTA (v2_complete)
    p.tk = nullptr;
    if (g_tk_dyn && T > nres) {  // TKDYN: second-turn rows by ticket
      p.tk = topk_v2_tk_buf(cfg.stream);
      static bool said = false;  // served-path evidence (M29): one line per process
      if (!said) {
        said = true;
        fprintf(stderr, "K31 topk_v2 TKDYN: first T %d > %d resident launch, tickets %s\n", T, nres,
                p.tk ? "on" : "OFF (no eager launch before capture)");
      }
    }
    if (p.tk) {
      if (g_rp_tk != 0) {  // the one-body ticket kernel (rpt copy), publishing in mode 2
        static bool tattr = false;
        const bool pub = g_rp_tk == 2 && g_rp_mode != 0 && topk_v2_rp_ptr(T);
        if (!tattr) {
          tattr = true;
          int occt = 0, occd = 0;
          C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occt, k31dcpx_rpt::topk_v2_ticket_kernel<kV2T>, kV2T, kV2Dyn));
          C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occd, topk_v2_kernel<kV2T>, kV2T, kV2Dyn));
          TORCH_CHECK(occt == occd, "topk_v2: RowPipe ticket kernel residency ", occt, " != ", occd);
          fprintf(stderr, "K31 topk_v2 RowPipe ticket kernel: mode %d (first T %d, publishes %d), residency %d/SM\n",
                  g_rp_tk, T, (int)pub, occt);
        }
        static_assert(sizeof(k31dcpx_rpt::V2Params) == sizeof(V2Params), "topk_v2: V2Params copies differ");
        p.rp = pub ? g_rp_buf : nullptr;
        p.rp_mode = pub ? g_rp_mode : 0;
        k31dcpx_rpt::V2Params pt;
        memcpy(&pt, &p, sizeof(pt));
        ++g_rp_tk_launches;
        C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, k31dcpx_rpt::topk_v2_ticket_kernel<kV2T>, pt));
        return;
      }
      C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, topk_v2_kernel<kV2T>, p));
      return;
    }
    if (const int lrm = lr_mode_now(); lrm > 0) {
      static bool attr = false;
      if (!attr) {
        attr = true;
        C10_CUDA_CHECK(cudaFuncSetAttribute(k31dcpx_lr::topk_v2_static_kernel<kV2T>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        int occl = 0, occs = 0;
        C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occl, k31dcpx_lr::topk_v2_static_kernel<kV2T>, kV2T, kV2Dyn));
        C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occs, k31dcpx_st::topk_v2_static_kernel<kV2T>, kV2T, kV2Dyn));
        TORCH_CHECK(occl == occs, "topk_v2: LR static kernel residency ", occl, " != ", occs);
        fprintf(stderr, "K31 topk_v2 LR: mode %d residency %d/SM\n", lrm, occl);
      }
      static_assert(sizeof(k31dcpx_lr::V2Params) == sizeof(V2Params), "topk_v2: V2Params copies differ");
      ++g_lr_launches;
      // RowPipe: the publishing copy (its consumer, sparse_mla_ts rp 1, is launched next)
      if (g_rp_mode != 0 && topk_v2_rp_ptr(T)) {
        static bool rattr = false;
        if (!rattr) {
          rattr = true;
          C10_CUDA_CHECK(cudaFuncSetAttribute(k31dcpx_rp::topk_v2_static_kernel<kV2T>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
          int occr = 0, occs = 0;
          C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occr, k31dcpx_rp::topk_v2_static_kernel<kV2T>, kV2T, kV2Dyn));
          C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occs, k31dcpx_st::topk_v2_static_kernel<kV2T>, kV2T, kV2Dyn));
          TORCH_CHECK(occr == occs, "topk_v2: RowPipe static kernel residency ", occr, " != ", occs);
          fprintf(stderr, "K31 topk_v2 RowPipe: static LR copy publishes (mode %d), residency %d/SM\n", g_rp_mode, occr);
        }
        static_assert(sizeof(k31dcpx_rp::V2Params) == sizeof(V2Params), "topk_v2: V2Params copies differ");
        p.rp = g_rp_buf;
        p.rp_mode = g_rp_mode;
        k31dcpx_rp::V2Params pr;
        memcpy(&pr, &p, sizeof(pr));
        C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, k31dcpx_rp::topk_v2_static_kernel<kV2T>, pr));
        return;
      }
      k31dcpx_lr::V2Params pl;
      memcpy(&pl, &p, sizeof(pl));
      C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, k31dcpx_lr::topk_v2_static_kernel<kV2T>, pl));
      return;
    }
    // The static walk runs the one-body kernel (its own device-code copy, same layout)
    static_assert(sizeof(k31dcpx_st::V2Params) == sizeof(V2Params), "topk_v2: V2Params copies differ");
    k31dcpx_st::V2Params ps;
    memcpy(&ps, &p, sizeof(ps));
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, k31dcpx_st::topk_v2_static_kernel<kV2T>, ps));
    return;
  }
  // LS2: helper CTAs on the SMs the rows leave (the plan on device picks the split rows; none: they exit)
  if (uint32_t* ls2 = topk_v2_ls2_buf(cfg.stream)) {
    p.ls2 = ls2;
    p.nh = std::max(0, std::min(kLs2HMax, nwide - T));
    cfg.gridDim = dim3((unsigned)(T + p.nh), 1, 1);
  }
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, topk_v2_kernel<1024>, p));
  // the wide variant leaves those rows to the redo kernel (most CTAs exit after the PDL wait)
  cfg.gridDim = dim3((unsigned)std::min(T, kV2RedoCtas), 1, 1);
  cfg.blockDim = dim3(kV2T, 1, 1);
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, topk_v2_redo_kernel, p));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("topk_v2", &topk_v2);
  m.def("topk_v2_layout", &topk_v2_layout);
  m.def("topk_v2_resident", &topk_v2_resident);
  m.def("topk_merge", &topk_merge);
  m.def("o_exchange", &o_exchange);
  m.def("max_coresident_ox", &max_coresident_ox);
  m.def("topk_resident_clusters", &topk_resident_clusters);
  m.def("topk_pp_words", &topk_pp_words);
  m.def("set_spin_ns", &set_spin_ns);
  m.def("set_topk_dyn", &set_topk_dyn);
  m.def("get_topk_dyn", &get_topk_dyn);
  m.def("set_topk_lr", &set_topk_lr);
  m.def("get_topk_lr", &get_topk_lr);
  m.def("get_topk_lr_fired", &get_topk_lr_fired);
  m.def("set_topk_rowpipe", &set_topk_rowpipe);
  m.def("get_topk_rowpipe", &get_topk_rowpipe);
  m.def("topk_v2_rp_ptr", &topk_v2_rp_ptr);
  m.def("set_topk_rowpipe_tk", &set_topk_rowpipe_tk);
  m.def("get_topk_rowpipe_tk", &get_topk_rowpipe_tk);
  m.def("get_topk_rowpipe_tk_fired", &get_topk_rowpipe_tk_fired);
  m.def("topk_v2_rp_reset", &topk_v2_rp_reset);
  m.def("topk_v2_rp_read", &topk_v2_rp_read);
  m.def("topk_v2_func_attrs", &topk_v2_func_attrs);
  m.def("get_spin_ns", &get_spin_ns);
}
