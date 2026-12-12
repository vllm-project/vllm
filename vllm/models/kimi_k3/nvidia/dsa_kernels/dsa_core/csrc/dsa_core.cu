// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Kimi K3.1 DSA sparse core under DCP (= TP), small M (<= 64 rows): one kernel from
// the gathered q mailbox and this rank's DcpExchange top-k slots to the head
// owners' DcpBox O mailboxes. It replaces FlashInfer's sparse decode (trtllm-gen +
// its reduction / LSE glue) and DcpValue's push; DcpValue(pushed=True) merges.
//
// CTA (split s, head group g, row t), 512 threads, 32 query heads (2 MMA tiles of 16):
//
//  * before the PDL wait: polls its [32, 576] FP8 query tile out of the q mailbox
//    (MlaQuery multicasts it; 0xFFFFFFFF words are the armed state, a published FP8
//    word never is), so MlaQuery needs no gather poll of its own. The mailbox of this
//    parity was re-armed by the DcpValue two DSA layers back, which completed before
//    this grid could start (every kernel between them waits on its predecessor
//    before triggering its dependents).
//  * after the wait (the top-k kernel's slots and counts, the current token's KV
//    insert): the row's local count n and the slots of this split's 128-key tiles
//    (tiles s, s + S, .., two 64-row chunks each), KV rows gathered with cp.async (2
//    chunks deep), FP8 QK (mma.sync e4m3, FP32 accumulation) and the stock FP8 MLA
//    decode's precision (trtllm-gen's multi-CTA KV split; probed bitwise on VR200 at
//    rows 1-64 and local counts 100-2048, probe_split3): the batch's trtllm-gen KV CTA
//    count C (``kv_ctas``, its host heuristic for this many rows) splits a row's
//    T = ceil(n / 128) tiles into pieces of k = ceil(T / C) consecutive tiles (one
//    trtllm-gen CTA each). Per piece, base-2 softmax in FP32 with one running max
//    step m per 128-key tile, P = E4M3(448 x 2^(s - m)), the piece's FP32 P V and row
//    sum (from the unquantized P) rescaled by 2^(m_old - m) at each step, P x V with
//    both operands as exactly converted FP16 (E4M3 values; FP32 accumulation: the
//    products and accumulator precision of an E4M3 x E4M3 MMA), the piece's partial
//    O = P V x vscale / 448 rounded to BF16 unnormalized (C > 1; C == 1: no split,
//    no partial rounding); the pieces merged in FP32 (weights 2^(m_p - M), sum
//    L = sum l_p 2^(m_p - M)), O = merged / L rounded to BF16.
//  * S == 1: the normalized partial O (bf16, no negative zero: 0x8000 halves are the
//    mailbox sentinel's) and its base-2 LSE go straight to the head owners'
//    DcpBox.partial / DcpBox.lse (slot ((parity * W + rank) * cap + t) * H + h).
//    Rows without local entries push zeros and the EMPTY LSE (DcpValue's rule).
//  * S > 1 (2, 4, 8): the S splits of (t, g) are one cluster (pieces s, s + S, ..).
//    Each leaves its FP32 O (its pieces' BF16 partials merged at its running max) and (max, sum) in its shared
//    memory; after one cluster barrier split s merges latent dims [512 s / S, +512 /
//    S) of all splits through distributed shared memory (FP32 weights 2^(m_s - M) /
//    L, one BF16 rounding) and pushes them (split 0: the LSE).
//
// Every row's whole query tile is polled by every CTA of the row whatever its local
// count, so when this grid completes every rank's publish of rows < T has landed
// here, and the DcpValue after it may re-arm the mailbox (after its own PDL wait).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include <algorithm>
#include <type_traits>

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

namespace k31dsac {

constexpr int kThreads = 512;
constexpr uint32_t kSent = 0xFFFFFFFFu;  // q mailbox armed word
constexpr int kMaxK = 2048;
constexpr int kChunk = 64;  // KV rows per chunk (two per 128-key softmax tile)
constexpr int kTile = 2 * kChunk;  // keys per running-max step (trtllm-gen's tile)
constexpr float kPScale = 448.f;   // P = E4M3(kPScale x 2^(s - m)) (E4M3's largest)
constexpr int kRowB = 576;  // FP8 KV / Q row bytes
constexpr int kRowS = 592;  // padded shared row stride (conflict-free ldmatrix)
constexpr int kSStr = kTile + 4;   // S tile stride (floats)
constexpr int kPStr = kTile + 8;   // P tile stride (halves)
constexpr int kOStr = 520;  // O staging stride (bf16)
constexpr float kEmptyLse = -3.0e38f;

constexpr int kVStr = 520;  // FP16 V row stride (halves; conflict-free ldmatrix.trans)

// Shared memory plan of a CTA of HG query heads (16 or 32), bytes.
template <int HG>
struct Plan {
  static constexpr int kQ = 0;                              // [HG][kRowS] FP8
  static constexpr int kKV = kQ + HG * kRowS;               // 2 x [64][kRowS] FP8 rows
  static constexpr int kVh = kKV + 2 * kChunk * kRowS;      // [64][kVStr] FP16 V
  static constexpr int kS = kVh + kChunk * kVStr * 2;       // 2 x [16][kSStr] / [32][kSStr]
                                                            // (one 128-key tile)
  static constexpr int kP = kS + 32 * kSStr * 4;            // [HG][kPStr] FP16
  static constexpr int kIdx = kP + HG * kPStr * 2;          // [kMaxK] slots
  static constexpr int kStat = kIdx + kMaxK * 4;            // m, l, alpha, beta, piece m, l, alpha [HG]
  static constexpr int kSmem = kStat + 7 * HG * 4;
  static constexpr int kQChunks = HG * kRowB / 16;          // 16 B chunks per Q tile
  static constexpr int kQPer = (kQChunks + kThreads - 1) / kThreads;
  static_assert(kSmem + 2048 <= 227 * 1024, "dsa_core shared memory");
  static_assert(HG * 512 * 4 <= 2 * kChunk * kRowS, "FP32 O staging over the KV buffers");
};

// SSC: the core over this rank's local top-N candidates. Shared-memory plan (bytes; the
// stock Plan<HG> stays the base of the CTA's allocation, and its m / l statistics at
// Plan<HG>::kStat are kept). S = 2 solo rows (HG 16, dsplit) convert V in place; S = 1
// rows stage FP16 V per 64-key chunk into 64 rows of kVStr halves: the dead S tile, the
// gap below the statistics, then past the stock plan (kSmem1).
constexpr int kSscMax = 192;            // candidates per row (3 chunks)
constexpr int kSscSat = 256;            // a row's saturation word: kSscSat words after its cut word
constexpr int kCStr = kSscMax + 4;      // candidate S stride (floats)
constexpr int kP1Str = kChunk + 8;      // tile 1's P stride (halves), as one_pass
template <int HG>
struct SscPlan {
  static constexpr int kC = HG * kRowS;                     // [kSscMax + 1][kRowS] FP8 (row kSscMax: zeros)
  static constexpr int kCS = kC + (kSscMax + 1) * kRowS;    // [32][kCStr] FP32 S (HG 16: two k-halves)
  static constexpr int kPa = kCS + 32 * kCStr * 4;          // [HG][kPStr] FP16 P of tile 0
  static constexpr int kPb = kPa + HG * kPStr * 2;          // [HG][kP1Str] FP16 P of tile 1
  static constexpr int kKey = kPb + HG * kP1Str * 2;        // [kSscMax] u64 select keys
  static constexpr int kRow = kKey + kSscMax * 8;           // [kSscMax] flat KV rows (-1: not owned)
  static constexpr int kPerm = kRow + kSscMax * 4;          // [kSscMax + 64] candidate of each position
  static constexpr int kEnd = kPerm + (kSscMax + 64) * 4;
  static constexpr int kVRow = kVStr * 2;                   // one staged FP16 V row (bytes)
  static constexpr int nS = (32 * kCStr * 4) / kVRow;       // rows in the dead S tile
  static constexpr int nG = (Plan<HG>::kStat - kEnd) / kVRow;  // rows below the statistics
  static constexpr int nX = kChunk - nS - nG > 0 ? kChunk - nS - nG : 0;
  static constexpr int kSmem1 = Plan<HG>::kSmem + nX * kVRow;  // the S = 1 allocation
  static_assert(kEnd <= Plan<HG>::kStat, "SSC plan below the stock statistics");
  static_assert(kCS % 16 == 0 && kPa % 16 == 0 && kPb % 16 == 0 && kKey % 8 == 0 && kEnd % 16 == 0 &&
                    Plan<HG>::kSmem % 16 == 0, "SSC alignment");
  static_assert(kSmem1 + 2048 <= 227 * 1024, "SSC S = 1 shared memory");
};

struct Params {
  const uint8_t* q;       // q mailbox of this parity [rows, q_heads, 576] FP8 bytes
  int64_t q_row_stride;   // bytes per row
  const int* sel;         // [T, sel_stride] this rank's KV slots (flat rows)
  int64_t sel_stride;
  int width;              // slots per row (<= kMaxK)
  const int* cnt;         // [T] local counts
  const uint8_t* kv;      // flat KV rows (576 B)
  float s2scale;          // softmax scale x q scale x k scale x log2(e)
  float vscale;           // k scale (V dequant)
  const uint64_t* part_peers;  // [W] DcpBox.partial bases
  const uint64_t* lse_peers;   // [W] DcpBox.lse bases
  int lse_wide;  // DcpBox.lse as [2, CAP, H, W] (DcpValue's wide / spread merge)
  int split_min;  // S > 1: rows of at most this many 64-key chunks run on split 0 alone
  int kv_ctas;    // trtllm-gen's KV CTAs per row at this batch (pieces of ceil(T / kv_ctas) tiles)
  int box_cap, hpr, parity, rank, W, T, splits;
  int* err;
  long long spin_ns;
  long long* dbg;         // optional [T * G * S, 16] timestamps (ns): start, q polled,
                          // slots, loop done, pushed, after the PDL wait
  // SSC (``dsac_kernel<16, true>``): the core over this rank's local candidates
  const int* cand;        // [T, cand_stride] this rank's published round-1 rows (the pack's copy)
  int cand_stride;
  int ssc_n;              // N: candidates per row (<= kSscMax, a multiple of 32)
  int gid_bits;
  unsigned long long* cut;  // [2 kSscSat] the select's cut words (valid << 63 | key), then at
                            // kSscSat its saturation words (valid << 63 | saturated << 62)
  int* ctr;               // [T] readers of the row's words so far (the last one re-arms them)
  const int* req_id;      // [T] request of each row
  const int* block_table; // [R, bt_stride] (MLA blocks)
  int64_t bt_stride;
  int bt_width;
  int block_size, stride_rows;
};

// ------------------------------------------------------------------ primitives
__device__ __forceinline__ long long now_ns() {
  long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
static __device__ unsigned int g_fail_printed;  // one timeout line per process and GPU
__device__ __noinline__ void fail(int* err, int code) {
  atomicCAS(err, 0, code);
  __threadfence_system();
  // the trap ends the context before the host can read err: name it first
  if (atomicCAS(&g_fail_printed, 0u, 1u) == 0u) {
    unsigned sm;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    printf("K31_SPIN_TIMEOUT kernel=k31_dsa_core site=%d smid=%u block=%d,%d thread=%d\n", code, sm,
           (int)blockIdx.x, (int)blockIdx.y, (int)threadIdx.x);
  }
  __trap();
}
__device__ __forceinline__ uint4 ld_sys_v4(const void* p) {
  uint4 v;
  asm volatile("ld.relaxed.sys.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p)
               : "memory");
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
__device__ __forceinline__ int ld_cg(const int* p) {
  int v;
  asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ unsigned long long ld_acquire_u64(const unsigned long long* p) {
  unsigned long long v;
  asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
  uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(s), "l"(gmem) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_launch() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
__device__ __forceinline__ void ldsm_x4(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d,
                                        const void* p) {
  uint32_t s = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
               : "r"(s));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d,
                                          const void* p) {
  uint32_t s = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
               : "r"(s));
}
__device__ __forceinline__ void ldsm_x2(uint32_t& a, uint32_t& b, const void* p) {
  uint32_t s = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
               : "=r"(a), "=r"(b)
               : "r"(s));
}
__device__ __forceinline__ void mma_fp8(float* c, uint32_t a0, uint32_t a1, uint32_t a2,
                                        uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, "
      "{%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_f16(float* c, uint32_t a0, uint32_t a1, uint32_t a2,
                                        uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, "
      "{%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// two E4M3 bytes (lo, hi) -> f16x2 (exact)
__device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint32_t two) {
  uint32_t out;
  uint16_t in = (uint16_t)two;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(in));
  return out;
}
__device__ __forceinline__ bool armed(uint4 v) {
  return v.x == kSent || v.y == kSent || v.z == kSent || v.w == kSent;
}
__device__ __forceinline__ void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
// a float / float4 at the same shared address of cluster CTA ``rank``
__device__ __forceinline__ float ld_dsmem(const float* p, int rank) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p), r;
  asm("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  float v;
  asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(r));
  return v;
}
__device__ __forceinline__ float4 ld_dsmem_v4(const float* p, int rank) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p), r;
  asm("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "r"(r));
  return v;
}
__device__ __forceinline__ uint32_t bits(__nv_bfloat162 v) {
  return *reinterpret_cast<uint32_t*>(&v);
}
// index of (row t, gathered head gh) from this rank in the owner's DcpBox.lse
__device__ __forceinline__ int64_t lse_slot(const Params& p, int t, int gh) {
  const int H = p.hpr;
  if (p.lse_wide) return (((int64_t)p.parity * p.box_cap + t) * H + gh % H) * p.W + p.rank;
  return (((int64_t)p.parity * p.W + p.rank) * p.box_cap + t) * H + gh % H;
}
// a bf16 pair without negative zeros (0x8000 halves: DcpBox.partial's sentinel)
__device__ __forceinline__ uint32_t no_neg_zero(uint32_t w) {
  if ((w & 0xFFFFu) == 0x8000u) w &= 0xFFFF0000u;
  if ((w >> 16) == 0x8000u) w &= 0xFFFFu;
  return w;
}

// ------------------------------------------------------------------ kernel
// HG = 32: warp (m-tile hg, n-tile wl) of QK, 2 heads of softmax, latent dims
// [32 w, +32) of both m-tiles in PV. HG = 16: warp (n-tile w & 7, k-half w >> 3) of
// QK (the halves summed by the softmax), 1 head of softmax, dims [32 w, +32) in PV.
template <int HG, bool SSC = false>
__global__ void __launch_bounds__(kThreads, 1) dsac_kernel(const __grid_constant__ Params p) {
  using PL = Plan<HG>;
  constexpr int MT = HG / 16;  // MMA m-tiles (16 heads each)
  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g8 = lane >> 2, q4 = lane & 3;
  const int S = p.splits, sp = blockIdx.x, grp = blockIdx.y, t = blockIdx.z;
  const int G = gridDim.y;
  const int h0 = grp * HG;  // first gathered head
  uint8_t* sQ = smem + PL::kQ;
  uint8_t* sKV = smem + PL::kKV;
  __half* sVh = reinterpret_cast<__half*>(smem + PL::kVh);
  float* sSall = reinterpret_cast<float*>(smem + PL::kS);
  __half* sP = reinterpret_cast<__half*>(smem + PL::kP);
  int* sIdx = reinterpret_cast<int*>(smem + PL::kIdx);
  float* sM = reinterpret_cast<float*>(smem + PL::kStat);
  float* sL = sM + HG;
  float* sA = sL + HG;
  float* sB = sA + HG;
  float* sMp = sB + HG;  // the current piece's running max, sum and rescale
  float* sLp = sMp + HG;
  float* sAp = sLp + HG;
  __shared__ int s_n;
  long long* dbg = p.dbg ? p.dbg + ((int64_t)(t * G + grp) * S + sp) * 24 : nullptr;
  if (dbg && tid == 0) dbg[0] = now_ns();

  // ---- query tile [HG, 576] FP8 from the q mailbox (polled: no PDL dependency). Split
  // 0 loads it before its PDL wait; the other splits only once their row needs them.
  auto load_q = [&]() {
    const uint8_t* qrow = p.q + (int64_t)t * p.q_row_stride + (int64_t)h0 * kRowB;
    uint4 v[PL::kQPer];
#pragma unroll
    for (int j = 0; j < PL::kQPer; ++j) {
      const int i = tid + j * kThreads;
      if (i < PL::kQChunks) v[j] = ld_sys_v4(qrow + 16 * i);
    }
#pragma unroll
    for (int j = 0; j < PL::kQPer; ++j) {
      const int i = tid + j * kThreads;
      if (i < PL::kQChunks) {
        if (armed(v[j])) {
          const long long ts = now_ns();
          do {
            __nanosleep(32);
            if (now_ns() - ts > p.spin_ns) fail(p.err, 1);
            v[j] = ld_sys_v4(qrow + 16 * i);
          } while (armed(v[j]));
        }
        const int h = i / (kRowB / 16), c = i % (kRowB / 16);
        *reinterpret_cast<uint4*>(sQ + h * kRowS + 16 * c) = v[j];
      }
    }
  };
  load_q();  // (every split: S = 2 rows all need it, solo ones split the latent dims)
  if (tid < HG) {
    sM[tid] = -INFINITY;
    sL[tid] = 0.f;
  }
  if (dbg && tid == 0) dbg[1] = now_ns();
  // ======================================================================== SSC
  // The core over this rank's local top-N (the select's candidates from this rank,
  // a superset of the rows it emits for this rank), resident while the merge round
  // flies (the select launches it before its poll; this grid's launch implies the
  // pack completed, so its row copy is readable). Before the cut: the candidates'
  // keys (merge_b's _decode_key) and flat KV rows (its emit_rows: owned, block in
  // the table), their KV rows gathered, Q K^T of all of them. At the cut word (the
  // select writes it before its emission): the survivors (key >= the threshold
  // key) in the select's emission order (its (thread, key) order: this rank's
  // candidate j at flat rank N + j, thread flat % 512, distinct for N <= 512), and
  // one_pass's arithmetic over them (same S values, P tiles, V rows: bitwise the
  // stock core over the select's rows). A saturated row (the cut word's bit 62:
  // the select's rescue may add rows beyond the candidates) takes the stock path
  // below on the select's rows.
  if constexpr (SSC) {
    using SP = SscPlan<HG>;
    uint8_t* sC = smem + SP::kC;
    float* sCS = reinterpret_cast<float*>(smem + SP::kCS);
    __half* sPa = reinterpret_cast<__half*>(smem + SP::kPa);
    __half* sPb = reinterpret_cast<__half*>(smem + SP::kPb);
    unsigned long long* sKey = reinterpret_cast<unsigned long long*>(smem + SP::kKey);
    int* sRow = reinterpret_cast<int*>(smem + SP::kRow);
    int* sPerm = reinterpret_cast<int*>(smem + SP::kPerm);
    __shared__ unsigned long long s_cut;
    __shared__ int s_wsum[kThreads / 32];
    const int N = p.ssc_n;
    {
      const int req = ld_cg(p.req_id + t);
      if (tid < N) {
        const int* crow = p.cand + (int64_t)t * p.cand_stride;
        const uint32_t w = (uint32_t)ld_cg(crow + tid);
        const uint32_t lo = (uint32_t)ld_cg(crow + N + 2 * (tid >> 5));
        const uint32_t hi = (uint32_t)ld_cg(crow + N + 2 * (tid >> 5) + 1);
        const uint32_t high = (lo & 0xFFFFu) | (hi << 16);
        unsigned long long key = 0;
        int row = -1;
        if (w != 0u) {
          const uint32_t local = (0xFFFFu - (w & 0xFFFFu)) | (((high >> (tid & 31)) & 1u) << 16);
          const uint32_t gid = local * (uint32_t)p.W + (uint32_t)p.rank;
          const uint32_t gmask = (uint32_t)((1ull << p.gid_bits) - 1);
          key = ((unsigned long long)(w >> 16) << p.gid_bits) | (unsigned long long)(gmask - gid);
          const int lc = (int)local, block = lc / p.block_size;
          if (block < p.bt_width) {
            const int entry = ld_cg(p.block_table + (int64_t)req * p.bt_stride + block);
            row = entry * p.stride_rows + (lc - block * p.block_size);
          }
        }
        sKey[tid] = key;
        sRow[tid] = row;
      }
      for (int i = tid; i < kRowS / 16; i += kThreads)
        reinterpret_cast<uint4*>(sC + kSscMax * kRowS)[i] = make_uint4(0, 0, 0, 0);
      __syncthreads();
      // every candidate's KV row (not owned / empty: zeros, never a survivor)
      for (int i = tid; i < N * (kRowB / 16); i += kThreads) {
        const int r = i / (kRowB / 16), pc = i % (kRowB / 16);
        const int slot = sRow[r];
        if (slot >= 0) {
          cp_async16(sC + r * kRowS + 16 * pc, p.kv + (int64_t)slot * kRowB + 16 * pc);
        } else {
          *reinterpret_cast<uint4*>(sC + r * kRowS + 16 * pc) = make_uint4(0, 0, 0, 0);
        }
      }
      cp_commit();
      cp_wait<0>();
      __syncthreads();
      if (dbg && tid == 0) dbg[15] = now_ns();
      // ---- S = Q K^T of every candidate, the stock core's fragments and chains: HG 16 warp
      // (n-tile w & 7, k-half w >> 3) into rows kh * 16 + head; HG 32 warp (m-tile w >> 3,
      // n-tile w & 7, all of K) into rows = heads
      {
        const int nt = warp & 7;
        const int mt = HG == 32 ? (warp >> 3) : 0;
        const int kh = HG == 32 ? 0 : (warp >> 3);
        constexpr int KS = HG == 32 ? kRowB / 32 : kRowB / 64;
        for (int h = 0; h < N / kChunk + (N % kChunk ? 1 : 0); ++h) {
          if (8 * nt >= min(kChunk, N - h * kChunk)) continue;
          const uint8_t* buf = sC + h * kChunk * kRowS;
          float sacc[3][4] = {};
          const uint8_t* qa = sQ + (mt * 16 + (lane & 15)) * kRowS + (lane >> 4) * 16 + kh * KS * 32;
          const uint8_t* kb = buf + (8 * nt + (lane & 7)) * kRowS + ((lane >> 3) & 1) * 16 + kh * KS * 32;
          uint32_t fa[3][4], fb[3][2];
          ldsm_x4(fa[0][0], fa[0][1], fa[0][2], fa[0][3], qa);
          ldsm_x2(fb[0][0], fb[0][1], kb);
          ldsm_x4(fa[1][0], fa[1][1], fa[1][2], fa[1][3], qa + 32);
          ldsm_x2(fb[1][0], fb[1][1], kb + 32);
#pragma unroll
          for (int ks = 0; ks < KS; ++ks) {
            if (ks + 2 < KS) {
              ldsm_x4(fa[(ks + 2) % 3][0], fa[(ks + 2) % 3][1], fa[(ks + 2) % 3][2],
                      fa[(ks + 2) % 3][3], qa + 32 * (ks + 2));
              ldsm_x2(fb[(ks + 2) % 3][0], fb[(ks + 2) % 3][1], kb + 32 * (ks + 2));
            }
            mma_fp8(sacc[ks % 3], fa[ks % 3][0], fa[ks % 3][1], fa[ks % 3][2], fa[ks % 3][3],
                    fb[ks % 3][0], fb[ks % 3][1]);
          }
          float* sS = sCS + (mt + kh) * 16 * kCStr + h * kChunk;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int r = 8 * nt + 2 * q4 + (i & 1);
            sS[(g8 + 8 * (i >> 1)) * kCStr + r] = (sacc[0][i] + sacc[1][i]) + sacc[2][i];
          }
        }
      }
      __syncthreads();
      if (dbg && tid == 0) dbg[16] = now_ns();
      if constexpr (HG == 16) {
        if (S == 2) {
          // ---- S = 2 (dsplit): V (this CTA's latent dims [256 sp, +256)) -> FP16 in place of
          // every candidate row while the round flies (the survivors are a subset; QK is done
          // with K). A half-warp per row, every lane's 16 bytes read before any store.
          for (int rr = 2 * warp + (lane >> 4); rr < N; rr += 2 * (kThreads / 32)) {
            const int jl = lane & 15;
            uint8_t* row = sC + rr * kRowS;
            const uint4 w = *reinterpret_cast<const uint4*>(row + 256 * sp + 16 * jl);
            __syncwarp();
            const uint32_t ws[4] = {w.x, w.y, w.z, w.w};
            uint32_t hv[8];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              hv[2 * k] = e4m3x2_to_f16x2(ws[k] & 0xFFFFu);
              hv[2 * k + 1] = e4m3x2_to_f16x2(ws[k] >> 16);
            }
            uint4* dst = reinterpret_cast<uint4*>(row + 32 * jl);
            dst[0] = make_uint4(hv[0], hv[1], hv[2], hv[3]);
            dst[1] = make_uint4(hv[4], hv[5], hv[6], hv[7]);
          }
        }
      }
      // ---- the cut word (one thread polls)
      if (tid == 0) {
        unsigned long long c = ld_acquire_u64(p.cut + t);
        if (!(c >> 63)) {
          const long long ts = now_ns();
          do {
            __nanosleep(32);
            if (now_ns() - ts > p.spin_ns) fail(p.err, 2);
            c = ld_acquire_u64(p.cut + t);
          } while (!(c >> 63));
        }
        s_cut = c;
      }
      __syncthreads();
      if (dbg && tid == 0) dbg[14] = now_ns();
    }
    const unsigned long long cw = s_cut;
    {
      // DcpValue(pushed) only stages W_UV before its own wait: let it become resident
      pdl_launch();
      const unsigned long long thr = cw & ((1ull << 40) - 1);
      // ---- the survivors in the select's emission order (thread m: candidate j with
      // (rank N + j) % 512 == m)
      const int base = (int)(((int64_t)p.rank * N) % kThreads);
      const int j = (tid - base + kThreads) % kThreads;
      bool keep = false;
      if (j < N) {
        const unsigned long long k = sKey[j];
        keep = k != 0ull && k >= thr && sRow[j] >= 0;
      }
      const unsigned bal = __ballot_sync(0xffffffffu, keep);
      if (lane == 0) s_wsum[warp] = __popc(bal);
      __syncthreads();
      int off = 0, n = 0;
#pragma unroll
      for (int w2 = 0; w2 < kThreads / 32; ++w2) {
        const int c = s_wsum[w2];
        off += w2 < warp ? c : 0;
        n += c;
      }
      if (keep) sPerm[off + __popc(bal & ((1u << lane) - 1u))] = j;
      for (int i = n + tid; i < kSscMax + 64; i += kThreads) sPerm[i] = kSscMax;  // zero row
      __syncthreads();
      n = min(n, p.width);
      if (dbg && tid == 0) dbg[17] = now_ns();
      // S = 2 (HG 16): every row of N <= 192 keys is a solo dsplit row (one_pass); S = 1:
      // the stock per-tile loop's arithmetic (the host checks the variant)
      const bool ds = S == 2;
      float acc[4 * MT][4];
#pragma unroll
      for (int jj = 0; jj < 4 * MT; ++jj) acc[jj][0] = acc[jj][1] = acc[jj][2] = acc[jj][3] = 0.f;
      if (n > 0) {
        float tacc[4 * MT][4];
        const int nchunks = (n + kChunk - 1) / kChunk;
        const int ntiles = (n + kTile - 1) / kTile;
        const int kp = ntiles > p.kv_ctas ? (ntiles + p.kv_ctas - 1) / p.kv_ctas : 1;
        auto validc = [&](int c) { return min(kChunk, n - c * kChunk); };
        auto piece_fold = [&](int h, float mp, float lp, float* A, float* B) {
          const float mold = sM[h], mnew = fmaxf(mold, mp);
          const float alpha = mold == -INFINITY ? 0.f : exp2f(mold - mnew);
          const float beta = mp == -INFINITY ? 0.f : exp2f(mp - mnew);
          A[h] = alpha;
          B[h] = beta;
          sL[h] = sL[h] * alpha + lp * beta;
          sM[h] = mnew;
        };
        auto acc_fold = [&](const float* A, const float* B) {
          const float vs = p.vscale / kPScale;
          const bool split = p.kv_ctas > 1;
          auto bf16r = [split](float x) {
            return split ? __bfloat162float(__float2bfloat16_rn(x)) : x;
          };
#pragma unroll
          for (int m2 = 0; m2 < MT; ++m2) {
            const float a0 = A[16 * m2 + g8], a1 = A[16 * m2 + g8 + 8];
            const float b0 = B[16 * m2 + g8], b1 = B[16 * m2 + g8 + 8];
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
              acc[4 * m2 + jj][0] = acc[4 * m2 + jj][0] * a0 + bf16r(tacc[4 * m2 + jj][0] * vs) * b0;
              acc[4 * m2 + jj][1] = acc[4 * m2 + jj][1] * a0 + bf16r(tacc[4 * m2 + jj][1] * vs) * b0;
              acc[4 * m2 + jj][2] = acc[4 * m2 + jj][2] * a1 + bf16r(tacc[4 * m2 + jj][2] * vs) * b1;
              acc[4 * m2 + jj][3] = acc[4 * m2 + jj][3] * a1 + bf16r(tacc[4 * m2 + jj][3] * vs) * b1;
            }
          }
        };
        auto zero_tacc = [&]() {
#pragma unroll
          for (int jj = 0; jj < 4 * MT; ++jj) tacc[jj][0] = tacc[jj][1] = tacc[jj][2] = tacc[jj][3] = 0.f;
        };
        auto scale_tacc = [&]() {  // (kp == 2: tile 0's P V to the piece's running max)
#pragma unroll
          for (int m2 = 0; m2 < MT; ++m2) {
            const float r0 = sAp[16 * m2 + g8], r1 = sAp[16 * m2 + g8 + 8];
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
              tacc[4 * m2 + jj][0] *= r0;
              tacc[4 * m2 + jj][1] *= r0;
              tacc[4 * m2 + jj][2] *= r1;
              tacc[4 * m2 + jj][3] *= r1;
            }
          }
        };
        // ---- softmax of tile 0 and tile 1 (the per-tile arithmetic over the permuted S):
        // warp w heads w * HG / 16 .., lane l keys l + 32 k
#pragma unroll
        for (int hh = 0; hh < HG / 16; ++hh) {
          const int h = warp * (HG / 16) + hh;
          const int nh0 = min(2, nchunks);
          float x[4];
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const int pos = 32 * k + lane, c = sPerm[pos];
            x[k] = sCS[h * kCStr + c];
            if (HG == 16) x[k] += sCS[(16 + h) * kCStr + c];
            x[k] *= p.s2scale;
            if ((k >> 1) >= nh0 || pos >= n) x[k] = -INFINITY;
          }
          float mx = fmaxf(fmaxf(x[0], x[1]), fmaxf(x[2], x[3]));
#pragma unroll
          for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
          const float mp = fmaxf(-INFINITY, mx);
          const float base0 = mp == -INFINITY ? 0.f : mp;
          float sum = 0.f;
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const float e = exp2f(x[k] - base0);
            sum += e;
            const __nv_fp8_storage_t q8 = __nv_cvt_float_to_fp8(kPScale * e, __NV_SATFINITE, __NV_E4M3);
            sPa[h * kPStr + 32 * k + lane] = __half(__nv_cvt_fp8_to_halfraw(q8, __NV_E4M3));
          }
#pragma unroll
          for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
          float mp1 = -INFINITY, sum1 = 0.f;
          if (nchunks == 3) {
            float y[2];
#pragma unroll
            for (int k = 0; k < 2; ++k) {
              const int pos = 2 * kChunk + 32 * k + lane, c = sPerm[pos];
              y[k] = sCS[h * kCStr + c];
              if (HG == 16) y[k] += sCS[(16 + h) * kCStr + c];
              y[k] *= p.s2scale;
              if (pos >= n) y[k] = -INFINITY;
            }
            float my = fmaxf(y[0], y[1]);
#pragma unroll
            for (int o = 16; o; o >>= 1) my = fmaxf(my, __shfl_xor_sync(0xffffffffu, my, o));
            mp1 = fmaxf(kp == 2 ? mp : -INFINITY, my);
            const float base1 = mp1 == -INFINITY ? 0.f : mp1;
#pragma unroll
            for (int k = 0; k < 2; ++k) {
              const float e = exp2f(y[k] - base1);
              sum1 += e;
              const __nv_fp8_storage_t q8 = __nv_cvt_float_to_fp8(kPScale * e, __NV_SATFINITE, __NV_E4M3);
              sPb[h * kP1Str + 32 * k + lane] = __half(__nv_cvt_fp8_to_halfraw(q8, __NV_E4M3));
            }
#pragma unroll
            for (int o = 16; o; o >>= 1) sum1 += __shfl_xor_sync(0xffffffffu, sum1, o);
          }
          __syncwarp();
          if (lane == 0) {
            if (kp == 1) {
              piece_fold(h, mp, 0.f + sum, sA, sB);
              if (nchunks == 3) piece_fold(h, mp1, 0.f + sum1, sMp, sLp);
            } else {
              const float lp0 = 0.f + sum;
              if (nchunks == 3) {
                const float ap = mp == -INFINITY ? 0.f : exp2f(mp - mp1);
                sAp[h] = ap;
                piece_fold(h, mp1, __fadd_rn(__fmul_rn(lp0, ap), sum1), sA, sB);
              } else {
                piece_fold(h, mp, lp0, sA, sB);
              }
            }
          }
        }
        if constexpr (HG == 16) {
          if (ds) {
            // ---- S = 2: V is FP16 in place already (before the cut)
            __syncthreads();
            // ---- P V of tile 0 then tile 1 (V rows by position through the permutation)
            auto pv1 = [&](int c, const __half* pb, int pstr) {
              if ((warp >> 3) != sp) return;
              const int valid = validc(c);
#pragma unroll
              for (int ks = 0; ks < kChunk / 16; ++ks) {
                if (16 * ks >= valid) break;
                const int pos = c * kChunk + 16 * ks + ((lane >> 3) & 1) * 8 + (lane & 7);
                const __half* vb = reinterpret_cast<const __half*>(sC + sPerm[pos] * kRowS) +
                                   32 * (warp & 7) + (lane >> 4) * 8;
                uint32_t b[8];
                ldsm_x4_t(b[0], b[1], b[2], b[3], vb);
                ldsm_x4_t(b[4], b[5], b[6], b[7], vb + 16);
                uint32_t a0, a1, a2, a3;
                ldsm_x4(a0, a1, a2, a3, pb + (lane & 15) * pstr + 16 * ks + (lane >> 4) * 8);
                mma_f16(tacc[0], a0, a1, a2, a3, b[0], b[1]);
                mma_f16(tacc[1], a0, a1, a2, a3, b[2], b[3]);
                mma_f16(tacc[2], a0, a1, a2, a3, b[4], b[5]);
                mma_f16(tacc[3], a0, a1, a2, a3, b[6], b[7]);
              }
            };
            zero_tacc();
            pv1(0, sPa, kPStr);
            if (nchunks > 1) pv1(1, sPa + kChunk, kPStr);
            if (kp == 2 && nchunks == 3) {
              scale_tacc();
              pv1(2, sPb, kP1Str);
              acc_fold(sA, sB);
            } else {
              acc_fold(sA, sB);
            }
            if (kp == 1 && nchunks == 3) {
              zero_tacc();
              pv1(2, sPb, kP1Str);
              acc_fold(sMp, sLp);
            }
          }
        }
        if (!ds) {
          // ---- S = 1: per 64-key chunk, its V (all 512 dims) -> FP16 into the staging rows,
          // then the stock per-tile P V (warp w latent dims [32 w, +32) of every m-tile)
          __syncthreads();  // (the S tile is read by every warp's softmax; staging reuses it)
          auto vrow = [&](int r) -> uint8_t* {
            return r < SP::nS ? smem + SP::kCS + r * SP::kVRow
                   : r < SP::nS + SP::nG ? smem + SP::kEnd + (r - SP::nS) * SP::kVRow
                                         : smem + Plan<HG>::kSmem + (r - SP::nS - SP::nG) * SP::kVRow;
          };
          auto stage_v = [&](int c) {
            constexpr int kItems = kChunk * 32 / kThreads;  // 4
            const int vrows = (validc(c) + 15) & ~15;
            uint4 w[kItems];
#pragma unroll
            for (int jj = 0; jj < kItems; ++jj) {
              const int i = tid + jj * kThreads, r = i >> 5, c16 = i & 31;
              if (r < vrows)
                w[jj] = *reinterpret_cast<const uint4*>(sC + sPerm[c * kChunk + r] * kRowS + 16 * c16);
            }
#pragma unroll
            for (int jj = 0; jj < kItems; ++jj) {
              const int i = tid + jj * kThreads, r = i >> 5, c16 = i & 31;
              if (r >= vrows) continue;
              const uint32_t ws[4] = {w[jj].x, w[jj].y, w[jj].z, w[jj].w};
              uint32_t hv[8];
#pragma unroll
              for (int k = 0; k < 4; ++k) {
                hv[2 * k] = e4m3x2_to_f16x2(ws[k] & 0xFFFFu);
                hv[2 * k + 1] = e4m3x2_to_f16x2(ws[k] >> 16);
              }
              uint4* dst = reinterpret_cast<uint4*>(vrow(r) + 32 * c16);
              dst[0] = make_uint4(hv[0], hv[1], hv[2], hv[3]);
              dst[1] = make_uint4(hv[4], hv[5], hv[6], hv[7]);
            }
          };
          auto pvs = [&](int c, const __half* pb, int pstr) {
            const int valid = validc(c);
#pragma unroll
            for (int ks = 0; ks < kChunk / 16; ++ks) {
              if (16 * ks >= valid) break;
              const int kr = 16 * ks + ((lane >> 3) & 1) * 8 + (lane & 7);
              const __half* vb = reinterpret_cast<const __half*>(vrow(kr)) + 32 * warp + (lane >> 4) * 8;
              uint32_t b[8];
              ldsm_x4_t(b[0], b[1], b[2], b[3], vb);
              ldsm_x4_t(b[4], b[5], b[6], b[7], vb + 16);
#pragma unroll
              for (int m2 = 0; m2 < MT; ++m2) {
                uint32_t a0, a1, a2, a3;
                ldsm_x4(a0, a1, a2, a3, pb + (16 * m2 + (lane & 15)) * pstr + 16 * ks + (lane >> 4) * 8);
                mma_f16(tacc[4 * m2 + 0], a0, a1, a2, a3, b[0], b[1]);
                mma_f16(tacc[4 * m2 + 1], a0, a1, a2, a3, b[2], b[3]);
                mma_f16(tacc[4 * m2 + 2], a0, a1, a2, a3, b[4], b[5]);
                mma_f16(tacc[4 * m2 + 3], a0, a1, a2, a3, b[6], b[7]);
              }
            }
          };
          zero_tacc();
          for (int c = 0; c < nchunks; ++c) {
            if (c == 2) {
              if (kp == 1) {
                acc_fold(sA, sB);  // tile 0 done (its own piece)
                zero_tacc();
              } else {
                scale_tacc();
              }
            }
            stage_v(c);
            __syncthreads();
            pvs(c, c < 2 ? sPa + (c & 1) * kChunk : sPb, c < 2 ? kPStr : kP1Str);
            __syncthreads();
          }
          if (nchunks < 3 || kp == 2) {
            acc_fold(sA, sB);
          } else {
            acc_fold(sMp, sLp);
          }
        }
      }
      if (dbg && tid == 0) dbg[3] = now_ns();
      // ---- the row's saturation word (the select's exact block writes it after the
      // emission, off this chain unless the round saturated); the row's last reader of
      // both words re-arms them
      __shared__ int s_sat;
      if (tid == 0) {
        const unsigned long long* sw = p.cut + kSscSat + t;
        unsigned long long c = ld_acquire_u64(sw);
        if (!(c >> 63)) {
          const long long ts = now_ns();
          do {
            __nanosleep(32);
            if (now_ns() - ts > p.spin_ns) fail(p.err, 2);
            c = ld_acquire_u64(sw);
          } while (!(c >> 63));
        }
        s_sat = (int)((c >> 62) & 1ull);
        if (atomicAdd(p.ctr + t, 1) == (int)(gridDim.x * gridDim.y) - 1) {
          p.ctr[t] = 0;
          p.cut[t] = 0ull;
          p.cut[kSscSat + t] = 0ull;
        }
      }
      __syncthreads();
      if (dbg && tid == 0) dbg[19] = now_ns();
      if (s_sat) {
        // a saturated row (the rescue may add rows past the candidates): the stock path on
        // the select's rows, from the stock statistics' initial state
        if (tid < HG) {
          sM[tid] = -INFINITY;
          sL[tid] = 0.f;
        }
        __syncthreads();
        goto ssc_fallback;
      }
      {
      // ---- epilogue (the stock one-split epilogue; S = 2: this CTA's dsplit half)
      const int H = p.hpr;
      __syncthreads();
      __nv_bfloat16* sO = reinterpret_cast<__nv_bfloat16*>(sKV);  // [HG, kOStr]
#pragma unroll
      for (int m2 = 0; m2 < MT; ++m2) {
        const float l0 = sL[16 * m2 + g8], l1 = sL[16 * m2 + g8 + 8];
        const float r0 = (n > 0 && l0 > 0.f) ? 1.f / l0 : 0.f;
        const float r1 = (n > 0 && l1 > 0.f) ? 1.f / l1 : 0.f;
        __nv_bfloat16* o = sO + 16 * m2 * kOStr;
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
          const int col = 32 * warp + 8 * jj + 2 * q4;
          *reinterpret_cast<__nv_bfloat162*>(o + g8 * kOStr + col) =
              __floats2bfloat162_rn(acc[4 * m2 + jj][0] * r0, acc[4 * m2 + jj][1] * r0);
          *reinterpret_cast<__nv_bfloat162*>(o + (g8 + 8) * kOStr + col) =
              __floats2bfloat162_rn(acc[4 * m2 + jj][2] * r1, acc[4 * m2 + jj][3] * r1);
        }
      }
      __syncthreads();
      for (int i = tid; i < HG * (ds ? 32 : 64); i += kThreads) {
        const int h = ds ? i >> 5 : i >> 6, ch = ds ? 32 * sp + (i & 31) : i & 63;
        const int gh = h0 + h;
        const uint4 v = *reinterpret_cast<const uint4*>(sO + h * kOStr + 8 * ch);
        const int64_t slot = (((int64_t)p.parity * p.W + p.rank) * p.box_cap + t) * H + gh % H;
        uint32_t* dst = reinterpret_cast<uint32_t*>(p.part_peers[gh / H]) + slot * 256 + 4 * ch;
        st_v4(dst, make_uint4(no_neg_zero(v.x), no_neg_zero(v.y), no_neg_zero(v.z),
                              no_neg_zero(v.w)));
      }
      if (tid < HG && sp == 0) {
        const int gh = h0 + tid;
        const float l = sL[tid], m = sM[tid];
        float lse = kEmptyLse;
        if (n > 0 && l > 0.f && m != -INFINITY) {
          lse = m + log2f(l);
          if (!(lse > kEmptyLse) || !(lse < -kEmptyLse)) lse = kEmptyLse;
        }
        st_u32(reinterpret_cast<uint32_t*>(p.lse_peers[gh / H]) + lse_slot(p, t, gh), __float_as_uint(lse));
      }
      if (dbg && tid == 0) dbg[4] = now_ns();
      // the select (this grid's PDL predecessor, which launched it early) completes
      // before this grid does: its later writes (rows, re-arm, rescue state) stay
      // ordered before every kernel after the core
      pdl_wait();
      return;
      }
    }
  }
ssc_fallback:
  // ---- the top-k slots / counts and the KV insert of this step are ours from here
  pdl_wait();
  // DcpValue(pushed) only stages W_UV before its own wait: let it become resident
  pdl_launch();
  if (dbg && tid == 0) dbg[5] = now_ns();
  // the count and the row's whole slot list in one round trip (past the count: -1)
  const int* selrow = p.sel + (int64_t)t * p.sel_stride;
  int v[kMaxK / kThreads];
#pragma unroll
  for (int b = 0; b < kMaxK / kThreads; ++b) {
    const int k = b * kThreads + tid;
    v[b] = k < p.width ? ld_cg(selrow + k) : -1;
  }
  if (tid == 0) s_n = ld_cg(p.cnt + t);
  __syncthreads();
  const int n = min(s_n, p.width);
  const int nall = (n + kChunk - 1) / kChunk;
  // rows of at most split_min chunks run on split 0 alone (no merge across the cluster;
  // the other splits leave), longer ones on every split: chunks sp, sp + S, ..
  const bool solo = S > 1 && nall <= p.split_min;
  // S = 2 solo rows: both CTAs walk every key of the row (QK and softmax computed
  // alike, so the same P), each converts and multiplies only its half of the latent
  // dims [256 sp, +256) in P V and pushes them (split 0: the LSE). Per dim the same
  // arithmetic: bitwise the same partial, half the V conversion per CTA.
  const bool dsplit = solo && S == 2;
  if (solo && !dsplit && sp > 0) return;
  const int Se = solo ? 1 : S;
  const int kspl = solo ? 0 : sp;  // this CTA's key split
  // The row's pieces (trtllm-gen's KV CTAs): kp consecutive 128-key tiles each. This
  // split's pieces: kspl, kspl + Se, ..; its local tile i is tile i % kp of its piece
  // i / kp, each tile two 64-key chunks; local chunk c is chunk c & 1 of local tile
  // c >> 1 (a row's last tile may hold one chunk)
  const int ntiles = (n + kTile - 1) / kTile;
  // (kp == 1, the common case, takes the per-tile mapping without the divisions)
  const int kp = ntiles > p.kv_ctas ? (ntiles + p.kv_ctas - 1) / p.kv_ctas : 1;
  // global 64-key chunk of local chunk c when kp > 1 (a table: no division in the loop)
  __shared__ int s_gch[kMaxK / kChunk];
  int mytiles, last;  // this split's tiles, the global tile of its last one
  if (kp == 1) {
    mytiles = ntiles > kspl ? (ntiles - kspl + Se - 1) / Se : 0;
    last = (mytiles - 1) * Se + kspl;
  } else {
    const int npieces = (ntiles + kp - 1) / kp;
    const int mypieces = npieces > kspl ? (npieces - kspl + Se - 1) / Se : 0;
    mytiles =
        mypieces > 0 ? (mypieces - 1) * kp + min(kp, ntiles - ((mypieces - 1) * Se + kspl) * kp) : 0;
    if (tid < 2 * mytiles) {
      const int i = tid >> 1;
      s_gch[tid] = 2 * (((i / kp) * Se + kspl) * kp + i % kp) + (tid & 1);
    }
    const int i = mytiles - 1;
    last = ((i / kp) * Se + kspl) * kp + i % kp;
  }
  int nchunks = 2 * mytiles;
  // (the row's last tile may hold one chunk: only a split's last local one)
  if (nchunks > 0 && 2 * last + 1 >= nall) --nchunks;
#pragma unroll
  for (int b = 0; b < kMaxK / kThreads; ++b) {
    const int k = b * kThreads + tid;
    sIdx[k] = k < n ? v[b] : -1;
  }
  __syncthreads();
  if (dbg && tid == 0) {
    dbg[2] = now_ns();
    dbg[18] = clock64();
  }
  // acc: the row's O so far (FP32, x vscale / 448, relative to the running max sM);
  // tacc: the current piece's P V (relative to the piece's running max sMp)
  float acc[4 * MT][4], tacc[4 * MT][4];
#pragma unroll
  for (int j = 0; j < 4 * MT; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
  // a finished piece (running max mp, sum lp) joins the row's running max sM / sum sL
  // (head h; alpha = 2^(M_old - M) -> A[h], beta = 2^(m_p - M) -> B[h])
  auto piece_fold = [&](int h, float mp, float lp, float* A, float* B) {
    const float mold = sM[h], mnew = fmaxf(mold, mp);
    const float alpha = mold == -INFINITY ? 0.f : exp2f(mold - mnew);
    const float beta = mp == -INFINITY ? 0.f : exp2f(mp - mnew);
    A[h] = alpha;
    B[h] = beta;
    sL[h] = sL[h] * alpha + lp * beta;
    sM[h] = mnew;
  };
  // the piece's partial O (unnormalized, rounded to BF16: trtllm-gen's multi-CTA
  // partial; kv_ctas == 1: no split, no rounding) joins the row's FP32 O
  auto acc_fold = [&](const float* A, const float* B) {
    const float vs = p.vscale / kPScale;
    const bool split = p.kv_ctas > 1;
    auto bf16r = [split](float x) {
      return split ? __bfloat162float(__float2bfloat16_rn(x)) : x;
    };
#pragma unroll
    for (int m2 = 0; m2 < MT; ++m2) {
      const float a0 = A[16 * m2 + g8], a1 = A[16 * m2 + g8 + 8];
      const float b0 = B[16 * m2 + g8], b1 = B[16 * m2 + g8 + 8];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        acc[4 * m2 + j][0] = acc[4 * m2 + j][0] * a0 + bf16r(tacc[4 * m2 + j][0] * vs) * b0;
        acc[4 * m2 + j][1] = acc[4 * m2 + j][1] * a0 + bf16r(tacc[4 * m2 + j][1] * vs) * b0;
        acc[4 * m2 + j][2] = acc[4 * m2 + j][2] * a1 + bf16r(tacc[4 * m2 + j][2] * vs) * b1;
        acc[4 * m2 + j][3] = acc[4 * m2 + j][3] * a1 + bf16r(tacc[4 * m2 + j][3] * vs) * b1;
      }
    }
  };
  // The main loop, compiled twice: P (pieces of more than one tile: the row has more
  // tiles than trtllm-gen's KV CTAs) keeps the piece's running state across its
  // tiles; !P (every piece one tile, the common case) is the per-tile form.
  auto mainloop = [&](auto pieces) {
    constexpr bool P = decltype(pieces)::value;
    auto gchunk = [&](int c) { return P ? s_gch[c] : 2 * ((c >> 1) * Se + kspl) + (c & 1); };
    // slot of row r of this CTA's chunk c
    auto slot_of = [&](int c, int r) { return sIdx[gchunk(c) * kChunk + r]; };

    // chunk c -> KV buffer c & 1 (cp.async, the two chunks of a tile); rows past the
    // count are zeroed (P = 0 must not meet a NaN code)
    auto issue = [&](int c) {
      uint8_t* buf = sKV + (c & 1) * kChunk * kRowS;
      for (int i = tid; i < kChunk * (kRowB / 16); i += kThreads) {
        const int r = i / (kRowB / 16), pc = i % (kRowB / 16);
        const int slot = slot_of(c, r);
        if (slot >= 0) {
          cp_async16(buf + r * kRowS + 16 * pc, p.kv + (int64_t)slot * kRowB + 16 * pc);
        } else {
          *reinterpret_cast<uint4*>(buf + r * kRowS + 16 * pc) = make_uint4(0, 0, 0, 0);
        }
      }
      cp_commit();
    };
    // keys of chunk c below the count (a partial last chunk skips its empty key tiles in
    // QK, the V cast and PV; the softmax masks them)
    auto valid_of = [&](int c) { return min(kChunk, n - gchunk(c) * kChunk); };
    // ---- V of chunk c -> FP16 (exact) for the PV fragments: 64 rows x 512 dims
    auto cast_v = [&](int c) {
      const uint8_t* buf = sKV + (c & 1) * kChunk * kRowS;
      constexpr int kItems = kChunk * 32 / kThreads;  // 4
      const int vrows = (valid_of(c) + 15) & ~15;  // (PV's 16-key steps)
      uint4 w[kItems];
#pragma unroll
      for (int j = 0; j < kItems; ++j) {
        const int i = tid + j * kThreads;  // (dsplit: this CTA's 16 of the 32 16-B columns)
        const int r = dsplit ? i >> 4 : i >> 5, c16 = dsplit ? 16 * sp + (i & 15) : i & 31;
        if (r < vrows) w[j] = *reinterpret_cast<const uint4*>(buf + r * kRowS + 16 * c16);
      }
#pragma unroll
      for (int j = 0; j < kItems; ++j) {
        const int i = tid + j * kThreads;
        const int r = dsplit ? i >> 4 : i >> 5, c16 = dsplit ? 16 * sp + (i & 15) : i & 31;
        if (r >= vrows) continue;
        const uint32_t ws[4] = {w[j].x, w[j].y, w[j].z, w[j].w};
        uint32_t h[8];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          h[2 * k] = e4m3x2_to_f16x2(ws[k] & 0xFFFFu);
          h[2 * k + 1] = e4m3x2_to_f16x2(ws[k] >> 16);
        }
        uint4* dst = reinterpret_cast<uint4*>(sVh + r * kVStr + 16 * c16);
        dst[0] = make_uint4(h[0], h[1], h[2], h[3]);
        dst[1] = make_uint4(h[4], h[5], h[6], h[7]);
      }
    };
    // ---- tile O += P V of chunk c (P columns [64 (c & 1), +64) of the tile; FP16
    // operands, FP32 accumulation): warp w owns latent dims [32 w, +32)
    auto pv = [&](int c) {
      if (dsplit && (warp >> 3) != sp) return;  // (the other CTA's latent dims)
      const int valid = valid_of(c);
      // ldmatrix.trans rows: lane l -> key 16 ks + 8 ((l >> 3) & 1) + (l & 7), dims
      // 32 w + 8 (l >> 4) (+ 16 for the second x4)
      const __half* vb = sVh + (((lane >> 3) & 1) * 8 + (lane & 7)) * kVStr + 32 * warp +
                         (lane >> 4) * 8;
      const __half* pb = sP + (c & 1) * kChunk;
#pragma unroll
      for (int ks = 0; ks < kChunk / 16; ++ks) {
        if (16 * ks >= valid) break;  // (empty key steps of a partial chunk)
        uint32_t b[8];
        ldsm_x4_t(b[0], b[1], b[2], b[3], vb + 16 * ks * kVStr);
        ldsm_x4_t(b[4], b[5], b[6], b[7], vb + 16 * ks * kVStr + 16);
#pragma unroll
        for (int m2 = 0; m2 < MT; ++m2) {
          uint32_t a0, a1, a2, a3;
          ldsm_x4(a0, a1, a2, a3, pb + (16 * m2 + (lane & 15)) * kPStr + 16 * ks + (lane >> 4) * 8);
          // x4.trans matrices: (k 0-7, n 0-7), (k 8-15, n 0-7), (k 0-7, n 8-15), (k 8-15, n 8-15)
          mma_f16(tacc[4 * m2 + 0], a0, a1, a2, a3, b[0], b[1]);
          mma_f16(tacc[4 * m2 + 1], a0, a1, a2, a3, b[2], b[3]);
          mma_f16(tacc[4 * m2 + 2], a0, a1, a2, a3, b[4], b[5]);
          mma_f16(tacc[4 * m2 + 3], a0, a1, a2, a3, b[6], b[7]);
        }
      }
    };
    if (nchunks > 0) issue(0);
    if (nchunks > 1) issue(1);
    for (int c = 0; c < nchunks; c += 2) {
      const int nh = min(2, nchunks - c);  // chunks of this tile
      cp_wait<0>();
      __syncthreads();
      if (dbg && tid == 0 && c == 0) dbg[10] = clock64();
      // ---- S = Q K^T of the tile's chunks (FP8, FP32 accumulation, 3 chains; fragments
      // loaded 2 steps ahead) into S columns [64 h, +64); HG = 32: warp (m-tile w >> 3,
      // n-tile w & 7); HG = 16: (n-tile w & 7, k-half w >> 3)
      for (int h = 0; h < nh; ++h) {
        const uint8_t* buf = sKV + h * kChunk * kRowS;
        const int valid = valid_of(c + h);
        const int nt = warp & 7;
        const int mt = HG == 32 ? (warp >> 3) : 0;
        const int kh = HG == 32 ? 0 : (warp >> 3);
        constexpr int KS = HG == 32 ? kRowB / 32 : kRowB / 64;  // m16n8k32 steps
        if (8 * nt < valid) {
        float sacc[3][4] = {};
        const uint8_t* qa = sQ + (mt * 16 + (lane & 15)) * kRowS + (lane >> 4) * 16 + kh * KS * 32;
        const uint8_t* kb =
            buf + (8 * nt + (lane & 7)) * kRowS + ((lane >> 3) & 1) * 16 + kh * KS * 32;
        uint32_t fa[3][4], fb[3][2];
        ldsm_x4(fa[0][0], fa[0][1], fa[0][2], fa[0][3], qa);
        ldsm_x2(fb[0][0], fb[0][1], kb);
        ldsm_x4(fa[1][0], fa[1][1], fa[1][2], fa[1][3], qa + 32);
        ldsm_x2(fb[1][0], fb[1][1], kb + 32);
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          if (ks + 2 < KS) {
            ldsm_x4(fa[(ks + 2) % 3][0], fa[(ks + 2) % 3][1], fa[(ks + 2) % 3][2],
                    fa[(ks + 2) % 3][3], qa + 32 * (ks + 2));
            ldsm_x2(fb[(ks + 2) % 3][0], fb[(ks + 2) % 3][1], kb + 32 * (ks + 2));
          }
          mma_fp8(sacc[ks % 3], fa[ks % 3][0], fa[ks % 3][1], fa[ks % 3][2], fa[ks % 3][3],
                  fb[ks % 3][0], fb[ks % 3][1]);
        }
        float* sS = sSall + (mt + kh) * 16 * kSStr + h * kChunk;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int r = 8 * nt + 2 * q4 + (i & 1);
          sS[(g8 + 8 * (i >> 1)) * kSStr + r] = (sacc[0][i] + sacc[1][i]) + sacc[2][i];
        }
        }  // (8 nt < valid)
      }
      cast_v(c);  // (chunk c's V while the softmax waits for every warp's S)
      __syncthreads();
      if (dbg && tid == 0 && c == 0) dbg[11] = clock64();
      // ---- softmax of the tile's 128 keys (base 2), one running max step of the piece
      // (trtllm-gen's KV CTA): m = max(m_piece, tile max), P = E4M3(448 x 2^(s - m)),
      // the piece's sum from the unquantized P (l_p = l_p 2^(m_old - m) + sum, P V
      // rescaled alike, sAp); at the piece's last tile the row's running max M and sum
      // L take the piece in (alpha = 2^(M_old - M), beta = 2^(m_p - M)). Warp w owns
      // heads w * HG / 16 .., lane l keys l, 32 + l, 64 + l, 96 + l
      const int jt = P ? (c >> 1) % kp : 0;  // tile of the piece
      const bool piece_end = !P || jt == kp - 1 || c + 2 >= nchunks;
#pragma unroll
      for (int hh = 0; hh < HG / 16; ++hh) {
        const int h = warp * (HG / 16) + hh;
        const int r0 = (h >> 4) * 16 + (h & 15);  // row of the [2][16] / [32] S tiles
        float x[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          x[k] = sSall[r0 * kSStr + 32 * k + lane];
          if (HG == 16) x[k] += sSall[(16 + h) * kSStr + 32 * k + lane];  // the second k-half
          x[k] *= p.s2scale;
          if ((k >> 1) >= nh || slot_of(c + (k >> 1), 32 * (k & 1) + lane) < 0) x[k] = -INFINITY;
        }
        float mx = fmaxf(fmaxf(x[0], x[1]), fmaxf(x[2], x[3]));
#pragma unroll
        for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        const float mpold = (!P || jt == 0) ? -INFINITY : sMp[h];
        const float mp = fmaxf(mpold, mx);
        const float base = mp == -INFINITY ? 0.f : mp;
        float sum = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float e = exp2f(x[k] - base);
          sum += e;  // (l from the unquantized P, as trtllm-gen)
          // P = E4M3(448 e), then exactly to FP16 for the FP16 MMA
          const __nv_fp8_storage_t q8 = __nv_cvt_float_to_fp8(kPScale * e, __NV_SATFINITE, __NV_E4M3);
          sP[h * kPStr + 32 * k + lane] = __half(__nv_cvt_fp8_to_halfraw(q8, __NV_E4M3));
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        __syncwarp();
        if (lane == 0) {
          const float ap = mpold == -INFINITY ? 0.f : exp2f(mpold - mp);
          const float lp = ((!P || jt == 0) ? 0.f : sLp[h] * ap) + sum;
          if (P) {
            sAp[h] = ap;
            sMp[h] = mp;
            sLp[h] = lp;
          }
          if (piece_end) piece_fold(h, mp, lp, sA, sB);
        }
      }
      __syncthreads();
      if (dbg && tid == 0 && c == 0) dbg[12] = clock64();
      // the piece's P V: zero at its first tile, else rescaled to the new running max
      if (!P || jt == 0) {
#pragma unroll
        for (int j = 0; j < 4 * MT; ++j) tacc[j][0] = tacc[j][1] = tacc[j][2] = tacc[j][3] = 0.f;
      } else {
#pragma unroll
        for (int m2 = 0; m2 < MT; ++m2) {
          const float r0 = sAp[16 * m2 + g8], r1 = sAp[16 * m2 + g8 + 8];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            tacc[4 * m2 + j][0] *= r0;
            tacc[4 * m2 + j][1] *= r0;
            tacc[4 * m2 + j][2] *= r1;
            tacc[4 * m2 + j][3] *= r1;
          }
        }
      }
      pv(c);
      __syncthreads();
      if (c + 2 < nchunks) issue(c + 2);
      if (nh > 1) {
        cast_v(c + 1);
        __syncthreads();
        pv(c + 1);
        __syncthreads();
        if (c + 3 < nchunks) issue(c + 3);
      }
      // ---- at the piece's last tile: its partial O, unnormalized and rounded to BF16
      // (trtllm-gen's multi-CTA partial; kv_ctas == 1: no split, no rounding), joins the
      // row's FP32 O at its running max
      if (piece_end) acc_fold(sA, sB);
      if (dbg && tid == 0 && c == 0) dbg[13] = clock64();
    }
  };
  // ---- the one-pass form of S = 2 solo rows (dsplit, kp == 1, <= 3 chunks); HG = 16
  auto one_pass = [&]() {
    constexpr int kS2Str = kChunk + 4;  // chunk 2's S [32][kS2Str] floats
    constexpr int kP1Str = kChunk + 8;  // tile 1's P [16][kP1Str] halves
    uint8_t* const xb = reinterpret_cast<uint8_t*>(sVh);  // chunk 2's KV, S, tile 1's P
    float* const sS2 = reinterpret_cast<float*>(xb + kChunk * kRowS);
    __half* const sP1 = reinterpret_cast<__half*>(xb + kChunk * kRowS + 32 * kS2Str * 4);
    static_assert(kChunk * kRowS + 32 * kS2Str * 4 + 16 * kP1Str * 2 <= kChunk * kVStr * 2,
                  "one-pass chunk 2 in the V buffer's space");
    auto bufc = [&](int c) { return c < 2 ? sKV + c * kChunk * kRowS : xb; };
    auto validc = [&](int c) { return min(kChunk, n - c * kChunk); };
    for (int c = 0; c < nchunks; ++c) {
      uint8_t* buf = bufc(c);
      for (int i = tid; i < kChunk * (kRowB / 16); i += kThreads) {
        const int r = i / (kRowB / 16), pc = i % (kRowB / 16);
        const int slot = sIdx[c * kChunk + r];
        if (slot >= 0) {
          cp_async16(buf + r * kRowS + 16 * pc, p.kv + (int64_t)slot * kRowB + 16 * pc);
        } else {
          *reinterpret_cast<uint4*>(buf + r * kRowS + 16 * pc) = make_uint4(0, 0, 0, 0);
        }
      }
    }
    cp_commit();
    cp_wait<0>();
    __syncthreads();
    if (dbg && tid == 0) dbg[10] = clock64();
    // ---- S = Q K^T of every chunk: warp (n-tile w & 7, k-half w >> 3), as the loop
    {
      const int nt = warp & 7, kh = warp >> 3;
      constexpr int KS = kRowB / 64;
      for (int h = 0; h < nchunks; ++h) {
        if (8 * nt >= validc(h)) continue;
        const uint8_t* buf = bufc(h);
        float sacc[3][4] = {};
        const uint8_t* qa = sQ + (lane & 15) * kRowS + (lane >> 4) * 16 + kh * KS * 32;
        const uint8_t* kb = buf + (8 * nt + (lane & 7)) * kRowS + ((lane >> 3) & 1) * 16 + kh * KS * 32;
        uint32_t fa[3][4], fb[3][2];
        ldsm_x4(fa[0][0], fa[0][1], fa[0][2], fa[0][3], qa);
        ldsm_x2(fb[0][0], fb[0][1], kb);
        ldsm_x4(fa[1][0], fa[1][1], fa[1][2], fa[1][3], qa + 32);
        ldsm_x2(fb[1][0], fb[1][1], kb + 32);
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          if (ks + 2 < KS) {
            ldsm_x4(fa[(ks + 2) % 3][0], fa[(ks + 2) % 3][1], fa[(ks + 2) % 3][2],
                    fa[(ks + 2) % 3][3], qa + 32 * (ks + 2));
            ldsm_x2(fb[(ks + 2) % 3][0], fb[(ks + 2) % 3][1], kb + 32 * (ks + 2));
          }
          mma_fp8(sacc[ks % 3], fa[ks % 3][0], fa[ks % 3][1], fa[ks % 3][2], fa[ks % 3][3],
                  fb[ks % 3][0], fb[ks % 3][1]);
        }
        float* sS = h < 2 ? sSall + kh * 16 * kSStr + h * kChunk : sS2 + kh * 16 * kS2Str;
        const int str = h < 2 ? kSStr : kS2Str;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int r = 8 * nt + 2 * q4 + (i & 1);
          sS[(g8 + 8 * (i >> 1)) * str + r] = (sacc[0][i] + sacc[1][i]) + sacc[2][i];
        }
      }
    }
    __syncthreads();
    if (dbg && tid == 0) dbg[11] = clock64();
    // ---- softmax of tile 0 (chunks 0, 1) and tile 1 (chunk 2), each its own piece:
    // warp w head w, lane l keys l + 32 k (the loop's per-tile arithmetic)
    {
      const int h = warp;
      const int nh0 = min(2, nchunks);
      float x[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        x[k] = sSall[h * kSStr + 32 * k + lane];
        x[k] += sSall[(16 + h) * kSStr + 32 * k + lane];
        x[k] *= p.s2scale;
        if ((k >> 1) >= nh0 || sIdx[(k >> 1) * kChunk + 32 * (k & 1) + lane] < 0) x[k] = -INFINITY;
      }
      float mx = fmaxf(fmaxf(x[0], x[1]), fmaxf(x[2], x[3]));
#pragma unroll
      for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
      const float mp = fmaxf(-INFINITY, mx);
      const float base = mp == -INFINITY ? 0.f : mp;
      float sum = 0.f;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float e = exp2f(x[k] - base);
        sum += e;
        const __nv_fp8_storage_t q8 = __nv_cvt_float_to_fp8(kPScale * e, __NV_SATFINITE, __NV_E4M3);
        sP[h * kPStr + 32 * k + lane] = __half(__nv_cvt_fp8_to_halfraw(q8, __NV_E4M3));
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
      float mp1 = -INFINITY, sum1 = 0.f;
      if (nchunks == 3) {
        float y[2];
#pragma unroll
        for (int k = 0; k < 2; ++k) {
          y[k] = sS2[h * kS2Str + 32 * k + lane];
          y[k] += sS2[(16 + h) * kS2Str + 32 * k + lane];
          y[k] *= p.s2scale;
          if (sIdx[2 * kChunk + 32 * k + lane] < 0) y[k] = -INFINITY;
        }
        float my = fmaxf(y[0], y[1]);
#pragma unroll
        for (int o = 16; o; o >>= 1) my = fmaxf(my, __shfl_xor_sync(0xffffffffu, my, o));
        // kp == 2: tile 1 continues tile 0's piece (running max max(m_0, tile max))
        mp1 = fmaxf(kp == 2 ? mp : -INFINITY, my);
        const float base1 = mp1 == -INFINITY ? 0.f : mp1;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
          const float e = exp2f(y[k] - base1);
          sum1 += e;
          const __nv_fp8_storage_t q8 = __nv_cvt_float_to_fp8(kPScale * e, __NV_SATFINITE, __NV_E4M3);
          sP1[h * kP1Str + 32 * k + lane] = __half(__nv_cvt_fp8_to_halfraw(q8, __NV_E4M3));
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) sum1 += __shfl_xor_sync(0xffffffffu, sum1, o);
      }
      __syncwarp();
      if (lane == 0) {
        if (kp == 1) {
          piece_fold(h, mp, 0.f + sum, sA, sB);
          if (nchunks == 3) piece_fold(h, mp1, 0.f + sum1, sMp, sLp);
        } else {  // one piece of two tiles: the loop's piece state at its second tile
          const float lp0 = 0.f + sum;
          if (nchunks == 3) {
            const float ap = mp == -INFINITY ? 0.f : exp2f(mp - mp1);
            sAp[h] = ap;
            // (the loop's l_p = select(0, l_p x a_p) + sum: product and sum rounded apart)
            piece_fold(h, mp1, __fadd_rn(__fmul_rn(lp0, ap), sum1), sA, sB);
          } else {
            piece_fold(h, mp, lp0, sA, sB);
          }
        }
      }
    }
    // ---- V (this CTA's latent dims [256 sp, +256)) -> FP16 in place of each KV row's
    // first 512 bytes: a half-warp per row, every lane's 16 bytes read before any store
    for (int i = 0; i < 3 * kChunk / 32; ++i) {
      const int rr = 2 * warp + (lane >> 4) + 32 * i, c = rr / kChunk, r = rr % kChunk;
      const int j = lane & 15;
      const bool on = c < nchunks && r < ((validc(c) + 15) & ~15);
      uint8_t* row = on ? bufc(c) + r * kRowS : nullptr;
      uint4 w = make_uint4(0, 0, 0, 0);
      if (on) w = *reinterpret_cast<const uint4*>(row + 256 * sp + 16 * j);
      __syncwarp();
      if (on) {
        const uint32_t ws[4] = {w.x, w.y, w.z, w.w};
        uint32_t hh[8];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          hh[2 * k] = e4m3x2_to_f16x2(ws[k] & 0xFFFFu);
          hh[2 * k + 1] = e4m3x2_to_f16x2(ws[k] >> 16);
        }
        uint4* dst = reinterpret_cast<uint4*>(row + 32 * j);
        dst[0] = make_uint4(hh[0], hh[1], hh[2], hh[3]);
        dst[1] = make_uint4(hh[4], hh[5], hh[6], hh[7]);
      }
    }
    __syncthreads();
    if (dbg && tid == 0) dbg[12] = clock64();
    // ---- P V: tile 0 then tile 1, each folded into the row as the loop does
    auto pv1 = [&](int c, const __half* pb, int pstr) {
      if ((warp >> 3) != sp) return;  // (the other CTA's latent dims)
      const int valid = validc(c);
      const __half* vb = reinterpret_cast<const __half*>(bufc(c)) +
                         (((lane >> 3) & 1) * 8 + (lane & 7)) * (kRowS / 2) + 32 * (warp & 7) +
                         (lane >> 4) * 8;
#pragma unroll
      for (int ks = 0; ks < kChunk / 16; ++ks) {
        if (16 * ks >= valid) break;
        uint32_t b[8];
        ldsm_x4_t(b[0], b[1], b[2], b[3], vb + 16 * ks * (kRowS / 2));
        ldsm_x4_t(b[4], b[5], b[6], b[7], vb + 16 * ks * (kRowS / 2) + 16);
        uint32_t a0, a1, a2, a3;
        ldsm_x4(a0, a1, a2, a3, pb + (lane & 15) * pstr + 16 * ks + (lane >> 4) * 8);
        mma_f16(tacc[0], a0, a1, a2, a3, b[0], b[1]);
        mma_f16(tacc[1], a0, a1, a2, a3, b[2], b[3]);
        mma_f16(tacc[2], a0, a1, a2, a3, b[4], b[5]);
        mma_f16(tacc[3], a0, a1, a2, a3, b[6], b[7]);
      }
    };
#pragma unroll
    for (int j = 0; j < 4; ++j) tacc[j][0] = tacc[j][1] = tacc[j][2] = tacc[j][3] = 0.f;
    pv1(0, sP, kPStr);
    if (nchunks > 1) pv1(1, sP + kChunk, kPStr);
    if (kp == 2 && nchunks == 3) {  // tile 0's P V rescaled to the piece's max, tile 1 added
      const float r0 = sAp[g8], r1 = sAp[g8 + 8];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        tacc[j][0] *= r0;
        tacc[j][1] *= r0;
        tacc[j][2] *= r1;
        tacc[j][3] *= r1;
      }
      pv1(2, sP1, kP1Str);
      acc_fold(sA, sB);
    } else {
      acc_fold(sA, sB);
    }
    if (kp == 1 && nchunks == 3) {
#pragma unroll
      for (int j = 0; j < 4; ++j) tacc[j][0] = tacc[j][1] = tacc[j][2] = tacc[j][3] = 0.f;
      pv1(2, sP1, kP1Str);
      acc_fold(sMp, sLp);
    }
    if (dbg && tid == 0) dbg[13] = clock64();
  };
  // S = 2 solo rows of at most 3 chunks (2 tiles; each its own piece, kp == 1, or one
  // piece, kp == 2: trtllm-gen's single KV CTA): one pass instead of the per-tile loop.
  // The chunks are gathered at once (chunk 2 into the V buffer's space), QK of all of them, the two tiles' softmax
  // (each piece's own running max and sum) in one step, V cast to FP16 in place of the
  // KV rows (this CTA's 256 dims; QK is done with them), then P V of tile 0 and of tile
  // 1 back to back and the two pieces folded into the row in the per-tile loop's order
  // with its arithmetic: bitwise the per-tile loop's partial and LSE.
  if constexpr (HG == 16) {
    if (dsplit && kp <= 2 && nchunks >= 1 && nchunks <= 3) {
      one_pass();
    } else if (kp > 1) {
      mainloop(std::true_type{});
    } else {
      mainloop(std::false_type{});
    }
  } else {
    if (kp > 1) {
      mainloop(std::true_type{});
    } else {
      mainloop(std::false_type{});
    }
  }
  if (dbg && tid == 0) dbg[3] = now_ns();
  constexpr int kGroupHeads = HG;
  const int H = p.hpr;
  if (S > 1 && !solo) {
    // ---- the S splits of (t, grp) are one cluster: each leaves its FP32 O (the sum
    // of its tiles' BF16 partials at its running max; shared [32, 512], the KV buffers'
    // space) and (max, sum); after one cluster barrier split s merges latent dims
    // [512 s / S, +512 / S) of all of them through distributed shared memory (FP32
    // weights 2^(m_s - M) / L, one BF16 rounding) and pushes them
    float* sOf = reinterpret_cast<float*>(sKV);
    __shared__ float s_w[8][kGroupHeads], s_lse[kGroupHeads];
#pragma unroll
    for (int m2 = 0; m2 < MT; ++m2) {
      const int h = 16 * m2 + g8;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int col = 32 * warp + 8 * j + 2 * q4;
        *reinterpret_cast<float2*>(sOf + h * 512 + col) =
            make_float2(acc[4 * m2 + j][0], acc[4 * m2 + j][1]);
        *reinterpret_cast<float2*>(sOf + (h + 8) * 512 + col) =
            make_float2(acc[4 * m2 + j][2], acc[4 * m2 + j][3]);
      }
    }
    if (nchunks == 0 && tid < kGroupHeads) sM[tid] = -INFINITY;  // (an empty split)
    if (dbg && tid == 0) dbg[6] = now_ns();
    cluster_sync();
    if (dbg && tid == 0) dbg[7] = now_ns();
    if (tid < kGroupHeads) {
      float m[8], l[8];
#pragma unroll
      for (int s2 = 0; s2 < 8; ++s2) {
        m[s2] = s2 < S ? ld_dsmem(sM + tid, s2) : -INFINITY;
        l[s2] = s2 < S ? ld_dsmem(sL + tid, s2) : 0.f;
      }
      float M = -INFINITY;
#pragma unroll
      for (int s2 = 0; s2 < 8; ++s2) M = fmaxf(M, m[s2]);
      float L = 0.f;
#pragma unroll
      for (int s2 = 0; s2 < 8; ++s2) {
        m[s2] = m[s2] == -INFINITY ? 0.f : exp2f(m[s2] - M);
        L += l[s2] * m[s2];
      }
      const bool live = n > 0 && L > 0.f && M != -INFINITY;
      const float r = live ? 1.f / L : 0.f;
#pragma unroll
      for (int s2 = 0; s2 < 8; ++s2) s_w[s2][tid] = m[s2] * r;
      float lse = kEmptyLse;
      if (live) {  // DcpValue's rule
        lse = M + log2f(L);
        if (!(lse > kEmptyLse) || !(lse < -kEmptyLse)) lse = kEmptyLse;  // NaN / inf
      }
      s_lse[tid] = lse;
    }
    __syncthreads();
    if (dbg && tid == 0) dbg[8] = now_ns();
    const int span = 512 / S, per = span / 8;  // 8-float groups per head
    for (int i = tid; i < kGroupHeads * per; i += kThreads) {
      const int h = i / per, d = sp * span + 8 * (i % per);
      float4 x[8][2];
#pragma unroll
      for (int s2 = 0; s2 < 8; ++s2) {
        if (s2 < S) {
          x[s2][0] = ld_dsmem_v4(sOf + h * 512 + d, s2);
          x[s2][1] = ld_dsmem_v4(sOf + h * 512 + d + 4, s2);
        }
      }
      float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int s2 = 0; s2 < 8; ++s2) {
        if (s2 < S) {
          const float w = s_w[s2][h];
          a[0] = fmaf(x[s2][0].x, w, a[0]);
          a[1] = fmaf(x[s2][0].y, w, a[1]);
          a[2] = fmaf(x[s2][0].z, w, a[2]);
          a[3] = fmaf(x[s2][0].w, w, a[3]);
          a[4] = fmaf(x[s2][1].x, w, a[4]);
          a[5] = fmaf(x[s2][1].y, w, a[5]);
          a[6] = fmaf(x[s2][1].z, w, a[6]);
          a[7] = fmaf(x[s2][1].w, w, a[7]);
        }
      }
      const int gh = h0 + h;
      const int64_t slot = (((int64_t)p.parity * p.W + p.rank) * p.box_cap + t) * H + gh % H;
      uint32_t* dst = reinterpret_cast<uint32_t*>(p.part_peers[gh / H]) + slot * 256 + d / 2;
      st_v4(dst, make_uint4(no_neg_zero(bits(__floats2bfloat162_rn(a[0], a[1]))),
                            no_neg_zero(bits(__floats2bfloat162_rn(a[2], a[3]))),
                            no_neg_zero(bits(__floats2bfloat162_rn(a[4], a[5]))),
                            no_neg_zero(bits(__floats2bfloat162_rn(a[6], a[7])))));
    }
    if (dbg && tid == 0) dbg[9] = now_ns();
    if (sp == 0 && tid < kGroupHeads) {
      const int gh = h0 + tid;
      const int64_t slot = (((int64_t)p.parity * p.W + p.rank) * p.box_cap + t) * H + gh % H;
      st_u32(reinterpret_cast<uint32_t*>(p.lse_peers[gh / H]) + lse_slot(p, t, gh), __float_as_uint(s_lse[tid]));
    }
    cluster_sync();  // (no CTA exits while a peer may still read its shared memory)
    if (dbg && tid == 0) dbg[4] = now_ns();
    return;
  }

  // ---- epilogue (one split): normalized partial (bf16) + base-2 LSE -> head owners
  __syncthreads();
  __nv_bfloat16* sO = reinterpret_cast<__nv_bfloat16*>(sKV);  // [32, kOStr]
#pragma unroll
  for (int m2 = 0; m2 < MT; ++m2) {
    const float l0 = sL[16 * m2 + g8], l1 = sL[16 * m2 + g8 + 8];
    const float r0 = (n > 0 && l0 > 0.f) ? 1.f / l0 : 0.f;  // (acc: x vscale / 448)
    const float r1 = (n > 0 && l1 > 0.f) ? 1.f / l1 : 0.f;
    __nv_bfloat16* o = sO + 16 * m2 * kOStr;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int col = 32 * warp + 8 * j + 2 * q4;
      *reinterpret_cast<__nv_bfloat162*>(o + g8 * kOStr + col) =
          __floats2bfloat162_rn(acc[4 * m2 + j][0] * r0, acc[4 * m2 + j][1] * r0);
      *reinterpret_cast<__nv_bfloat162*>(o + (g8 + 8) * kOStr + col) =
          __floats2bfloat162_rn(acc[4 * m2 + j][2] * r1, acc[4 * m2 + j][3] * r1);
    }
  }
  __syncthreads();
  for (int i = tid; i < kGroupHeads * (dsplit ? 32 : 64); i += kThreads) {
    const int h = dsplit ? i >> 5 : i >> 6, ch = dsplit ? 32 * sp + (i & 31) : i & 63;
    const int gh = h0 + h;
    const uint4 v = *reinterpret_cast<const uint4*>(sO + h * kOStr + 8 * ch);
    const int64_t slot = (((int64_t)p.parity * p.W + p.rank) * p.box_cap + t) * H + gh % H;
    uint32_t* dst = reinterpret_cast<uint32_t*>(p.part_peers[gh / H]) + slot * 256 + 4 * ch;
    st_v4(dst, make_uint4(no_neg_zero(v.x), no_neg_zero(v.y), no_neg_zero(v.z),
                          no_neg_zero(v.w)));
  }
  if (tid < kGroupHeads && sp == 0) {  // (S = 2 solo rows: split 0's)
    const int gh = h0 + tid;
    const float l = sL[tid], m = sM[tid];
    float lse = kEmptyLse;
    if (n > 0 && l > 0.f && m != -INFINITY) {  // DcpValue's rule
      lse = m + log2f(l);
      if (!(lse > kEmptyLse) || !(lse < -kEmptyLse)) lse = kEmptyLse;  // NaN / inf
    }
    const int64_t slot = (((int64_t)p.parity * p.W + p.rank) * p.box_cap + t) * H + gh % H;
    st_u32(reinterpret_cast<uint32_t*>(p.lse_peers[gh / H]) + lse_slot(p, t, gh), __float_as_uint(lse));
  }
  if (dbg && tid == 0) dbg[4] = now_ns();
}

// ------------------------------------------------------------------ host

void run(torch::Tensor q, torch::Tensor sel, torch::Tensor cnt, torch::Tensor kv,
         double s2scale, double vscale, torch::Tensor part_peers, torch::Tensor lse_peers,
         int64_t box_cap, int64_t hpr, int64_t parity, int64_t rank, int64_t T, int64_t lse_wide,
         int64_t splits, int64_t split_min, int64_t kv_ctas, int64_t heads_per_cta, torch::Tensor err,
         int64_t spin_ns, int64_t pdl,
         c10::optional<torch::Tensor> dbg) {
  if (T == 0) return;
  const int W = (int)part_peers.numel();
  const int heads = (int)(W * hpr);
  TORCH_CHECK(heads_per_cta == 16 || heads_per_cta == 32, "dsa_core: 16 or 32 heads per CTA");
  TORCH_CHECK(heads % heads_per_cta == 0, "dsa_core: gathered heads not a multiple of the CTA's");
  TORCH_CHECK(q.dim() == 3 && q.size(-1) == kRowB && q.element_size() == 1 && q.size(1) >= heads,
              "dsa_core: q mailbox [rows, q_heads >= W * hpr, 576] bytes");
  TORCH_CHECK(T <= q.size(0) && T <= box_cap && T <= sel.size(0) && T <= cnt.numel());
  TORCH_CHECK(sel.dtype() == torch::kInt32 && sel.stride(1) == 1 && cnt.dtype() == torch::kInt32);
  TORCH_CHECK(kv.element_size() == 1 && kv.size(-1) == kRowB);
  const c10::cuda::CUDAGuard guard(q.device());
  Params p{};
  p.q = reinterpret_cast<const uint8_t*>(q.data_ptr());
  p.q_row_stride = q.stride(0);
  p.sel = sel.data_ptr<int>();
  p.sel_stride = sel.stride(0);
  p.width = (int)std::min<int64_t>(sel.size(1), kMaxK);
  p.cnt = cnt.data_ptr<int>();
  p.kv = reinterpret_cast<const uint8_t*>(kv.data_ptr());
  p.s2scale = (float)s2scale;
  p.vscale = (float)vscale;
  p.part_peers = reinterpret_cast<const uint64_t*>(part_peers.data_ptr<int64_t>());
  p.lse_peers = reinterpret_cast<const uint64_t*>(lse_peers.data_ptr<int64_t>());
  p.box_cap = (int)box_cap;
  p.lse_wide = (int)lse_wide;
  p.split_min = (int)split_min;
  TORCH_CHECK(kv_ctas >= 1 && kv_ctas <= kMaxK / kTile, "dsa_core: kv_ctas in [1, 16]");
  p.kv_ctas = (int)kv_ctas;
  p.hpr = (int)hpr;
  p.parity = (int)parity;
  p.rank = (int)rank;
  p.W = W;
  p.T = (int)T;
  p.splits = (int)splits;
  TORCH_CHECK(splits == 1 || splits == 2 || splits == 4 || splits == 8,
              "dsa_core: splits 1, 2, 4 or 8 (one cluster per (row, group))");
  p.err = err.data_ptr<int>();
  p.spin_ns = spin_ns;
  p.dbg = dbg.has_value() ? reinterpret_cast<long long*>(dbg->data_ptr<int64_t>()) : nullptr;
  const int HG = (int)heads_per_cta;
  auto kernel = HG == 16 ? dsac_kernel<16> : dsac_kernel<32>;
  const int smem_bytes = HG == 16 ? Plan<16>::kSmem : Plan<32>::kSmem;
  static bool attr16 = false, attr32 = false;
  bool& attr = HG == 16 ? attr16 : attr32;
  if (!attr) {
    C10_CUDA_CHECK(
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)splits, (unsigned)(heads / HG), (unsigned)T);
  cfg.blockDim = dim3(kThreads, 1, 1);
  cfg.dynamicSmemBytes = smem_bytes;
  cfg.stream = c10::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attrs[2];
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
  attrs[1].id = cudaLaunchAttributeClusterDimension;
  attrs[1].val.clusterDim.x = (unsigned)splits;
  attrs[1].val.clusterDim.y = 1;
  attrs[1].val.clusterDim.z = 1;
  cfg.attrs = attrs;
  cfg.numAttrs = 2;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, p));
}

// SSC: the core over this rank's local candidates (``dsac_kernel<HG, true>``), the
// variant the stock core runs at this batch: splits 2 with 16 heads per CTA (rows of at
// most split_min >= 3 chunks: every row of N <= 192 candidates is a solo S = 2 row), or
// splits 1 with 16 or 32 heads per CTA (V staged per chunk). The stock arguments as
// ``run``, plus the pack's
// row copy ``cand`` [T, >= N + 2 N / 32] int32, the select's cut words ``cut`` [T]
// int64, their reader counts ``ctr`` [T] int32 (zero), and merge_b's row mapping
// (``req_id`` [T], ``block_table`` [R, W] int32 rows, ``block_size``, ``stride_rows``).
void run_ssc(torch::Tensor q, torch::Tensor sel, torch::Tensor cnt, torch::Tensor kv,
             double s2scale, double vscale, torch::Tensor part_peers, torch::Tensor lse_peers,
             int64_t box_cap, int64_t hpr, int64_t parity, int64_t rank, int64_t T, int64_t lse_wide,
             int64_t splits, int64_t split_min, int64_t kv_ctas, int64_t heads_per_cta,
             torch::Tensor err, int64_t spin_ns, int64_t pdl,
             c10::optional<torch::Tensor> dbg, torch::Tensor cand, torch::Tensor cut,
             torch::Tensor ctr, torch::Tensor req_id, torch::Tensor block_table, int64_t block_size,
             int64_t stride_rows, int64_t ssc_n, int64_t gid_bits) {
  if (T == 0) return;
  const int W = (int)part_peers.numel();
  const int heads = (int)(W * hpr);
  TORCH_CHECK((splits == 2 && heads_per_cta == 16) ||
                  (splits == 1 && (heads_per_cta == 16 || heads_per_cta == 32)),
              "dsa_core ssc: variant 2x16 or 1x16 / 1x32");
  TORCH_CHECK(heads % heads_per_cta == 0, "dsa_core ssc: gathered heads not a multiple of the CTA's");
  TORCH_CHECK(q.dim() == 3 && q.size(-1) == kRowB && q.element_size() == 1 && q.size(1) >= heads,
              "dsa_core: q mailbox [rows, q_heads >= W * hpr, 576] bytes");
  TORCH_CHECK(T <= q.size(0) && T <= box_cap && T <= sel.size(0) && T <= cnt.numel());
  TORCH_CHECK(sel.dtype() == torch::kInt32 && sel.stride(1) == 1 && cnt.dtype() == torch::kInt32);
  TORCH_CHECK(kv.element_size() == 1 && kv.size(-1) == kRowB);
  TORCH_CHECK(ssc_n > 0 && ssc_n <= kSscMax && ssc_n % 32 == 0, "dsa_core ssc: N in (0, 192], x32");
  TORCH_CHECK(splits == 1 || (ssc_n + kChunk - 1) / kChunk <= split_min,
              "dsa_core ssc: S = 2 needs N candidates to be a solo row");
  TORCH_CHECK(cand.dtype() == torch::kInt32 && cand.is_contiguous() && cand.size(0) >= T &&
                  cand.size(1) >= ssc_n + 2 * (ssc_n / 32),
              "dsa_core ssc: cand int32 [>= T, >= N + 2 N / 32]");
  TORCH_CHECK(cut.dtype() == torch::kInt64 && cut.is_contiguous() && cut.numel() >= 2 * kSscSat &&
                  T <= kSscSat,
              "dsa_core ssc: cut words int64 [2 x 256] (cut, then saturation)");
  TORCH_CHECK(ctr.dtype() == torch::kInt32 && ctr.is_contiguous() && ctr.numel() >= T);
  TORCH_CHECK(req_id.dtype() == torch::kInt32 && req_id.is_contiguous() && req_id.numel() >= T);
  TORCH_CHECK(block_table.dtype() == torch::kInt32 && block_table.dim() == 2 &&
              block_table.stride(1) == 1);
  TORCH_CHECK(gid_bits > 0 && gid_bits <= 31 && block_size > 0);
  const c10::cuda::CUDAGuard guard(q.device());
  Params p{};
  p.q = reinterpret_cast<const uint8_t*>(q.data_ptr());
  p.q_row_stride = q.stride(0);
  p.sel = sel.data_ptr<int>();
  p.sel_stride = sel.stride(0);
  p.width = (int)std::min<int64_t>(sel.size(1), kMaxK);
  p.cnt = cnt.data_ptr<int>();
  p.kv = reinterpret_cast<const uint8_t*>(kv.data_ptr());
  p.s2scale = (float)s2scale;
  p.vscale = (float)vscale;
  p.part_peers = reinterpret_cast<const uint64_t*>(part_peers.data_ptr<int64_t>());
  p.lse_peers = reinterpret_cast<const uint64_t*>(lse_peers.data_ptr<int64_t>());
  p.box_cap = (int)box_cap;
  p.lse_wide = (int)lse_wide;
  p.split_min = (int)split_min;
  TORCH_CHECK(kv_ctas >= 1 && kv_ctas <= kMaxK / kTile, "dsa_core: kv_ctas in [1, 16]");
  p.kv_ctas = (int)kv_ctas;
  p.hpr = (int)hpr;
  p.parity = (int)parity;
  p.rank = (int)rank;
  p.W = W;
  p.T = (int)T;
  p.splits = (int)splits;
  p.err = err.data_ptr<int>();
  p.spin_ns = spin_ns;
  p.dbg = dbg.has_value() ? reinterpret_cast<long long*>(dbg->data_ptr<int64_t>()) : nullptr;
  p.cand = cand.data_ptr<int>();
  p.cand_stride = (int)cand.size(1);
  p.ssc_n = (int)ssc_n;
  p.gid_bits = (int)gid_bits;
  p.cut = reinterpret_cast<unsigned long long*>(cut.data_ptr<int64_t>());
  p.ctr = ctr.data_ptr<int>();
  p.req_id = req_id.data_ptr<int>();
  p.block_table = block_table.data_ptr<int>();
  p.bt_stride = block_table.stride(0);
  p.bt_width = (int)block_table.size(1);
  p.block_size = (int)block_size;
  p.stride_rows = (int)stride_rows;
  const int HG = (int)heads_per_cta;
  auto kernel = HG == 16 ? dsac_kernel<16, true> : dsac_kernel<32, true>;
  const int smem_bytes = splits == 2 ? Plan<16>::kSmem
                         : HG == 16  ? SscPlan<16>::kSmem1
                                     : SscPlan<32>::kSmem1;
  static bool attr16 = false, attr32 = false;
  bool& attr = HG == 16 ? attr16 : attr32;
  if (!attr) {  // (the larger of the two forms of each kernel)
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        HG == 16 ? SscPlan<16>::kSmem1 : SscPlan<32>::kSmem1));
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)splits, (unsigned)(heads / HG), (unsigned)T);
  cfg.blockDim = dim3(kThreads, 1, 1);
  cfg.dynamicSmemBytes = smem_bytes;
  cfg.stream = c10::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attrs[2];
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
  attrs[1].id = cudaLaunchAttributeClusterDimension;
  attrs[1].val.clusterDim.x = (unsigned)splits;
  attrs[1].val.clusterDim.y = 1;
  attrs[1].val.clusterDim.z = 1;
  cfg.attrs = attrs;
  cfg.numAttrs = 2;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, p));
}

// Shared-memory opt-ins of every variant, outside any CUDA graph capture.
void prepare() {
  C10_CUDA_CHECK(cudaFuncSetAttribute(dsac_kernel<16, true>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, SscPlan<16>::kSmem1));
  C10_CUDA_CHECK(cudaFuncSetAttribute(dsac_kernel<32, true>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, SscPlan<32>::kSmem1));
  C10_CUDA_CHECK(cudaFuncSetAttribute(dsac_kernel<16>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      Plan<16>::kSmem));
  C10_CUDA_CHECK(cudaFuncSetAttribute(dsac_kernel<32>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      Plan<32>::kSmem));
}

int64_t smem_bytes(int64_t heads_per_cta) {
  return heads_per_cta == 16 ? Plan<16>::kSmem : Plan<32>::kSmem;
}

// the SSC S = 1 allocation of each head group (dry pass)
int64_t ssc_smem_bytes(int64_t heads_per_cta) {
  return heads_per_cta == 16 ? SscPlan<16>::kSmem1 : SscPlan<32>::kSmem1;
}

}  // namespace k31dsac

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("run", &k31dsac::run);
  m.def("run_ssc", &k31dsac::run_ssc);
  m.def("smem_bytes", &k31dsac::smem_bytes);
  m.def("ssc_smem_bytes", &k31dsac::ssc_smem_bytes);
  m.def("prepare", [] { k31dsac::prepare(); });
}
