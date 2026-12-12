// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Octave decode stage 1 on NVIDIA tensor cores (sm_80+ mma.sync), CUDA
// counterpart of decode_kernel in csrc/attention/octave_attn.cu (same packed
// format, same query-group idea).
//
// One block per (query group, KV head, split). A query group is up to qg
// consecutive query tokens; together with the G query heads of the KV head
// they form ROWS = 16 * MT rows (padded) that share every K/V load:
//   a/b. raw slot words of a chunk of CH tokens -> shared memory; the next
//      chunk's words are loaded into registers one chunk ahead (32-bit loads
//      when the cache is 4-byte aligned, byte loads otherwise),
//   c. unpack K and V codes once into fp16 codebook values (exact integers),
//   d. S = Q K^T with mma.sync m16n8k16 (fp16 in, fp32 accumulate); the query
//      row is rotated like K in fp32 and stored as fp16 normalised by its
//      absmax (scale reapplied in fp32), K scales applied per 64-dim block,
//   e. online softmax per row in fp32 (log2 domain), per-row causal length,
//   f. O += P V with mma.sync; P carries the V scale relative to the chunk's
//      largest V scale, O is kept in units of a running block-wide factor U.
// Rows of one group may belong to different requests: the block processes the
// requests of its group one after another (segments), each segment with its
// own token range; rows outside the segment are masked. Padding queries get
// the empty-split output (o = 0, m = -inf, l = 0), which the split merge
// (reduce_kernel in decode.cu) writes as exact 0.

#include <cstdint>
#include <cstdlib>

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "format.cuh"
#include "warp.cuh"

namespace octave {
namespace mma {

constexpr int THREADS = 256;
constexpr int NWARPS = THREADS / 32;
// Tokens per chunk CH: 64 (2 per lane in the softmax, ~85 KB shared memory,
// one block per SM) or, 32 for many-query launches (prefill):
// ~43 KB and <= 128 registers, two blocks per SM, so one block's unpack
// overlaps the other's barriers; the QK step then splits the 256 dims over
// KS = 2 warps per 8-token tile (half the query fragments per warp), the
// partial scores are summed in the softmax.
constexpr int QSTR = D + 8;  // fp16 row stride of q/k/v tiles (bank spread)

template <int VB, bool KC, int MT, int CH, int TQ = 0>
struct __align__(16) Smem {
  static constexpr int ROWS = 16 * MT;
  static constexpr int W = Format<VB, KC>::SLOT / 4;
  static constexpr int PSTR = CH + 8;         // fp16 row stride of P
  static constexpr int SSTR = CH + 1;         // fp32 row stride of S
  static constexpr int KS = NWARPS * 8 / CH;  // warps per 8-token QK tile
  static_assert(CH == 64 || (CH == 32 && MT == 1), "chunk 32 only with MT 1");
  static_assert(ROWS <= CH, "query rows reuse the K tile");
  half kq[CH][QSTR];  // query rows during setup (-> registers), then K
  half v[CH][QSTR];
  half p[ROWS][PSTR];
  union {  // raw is consumed (unpack) before s is written (scores)
    float s[KS][ROWS][SSTR];  // partial scores per dim slice
    uint32_t raw[CH][W];
  } u;
  float tks[CH][NKB];
  float tvs[CH];
  float fac[ROWS], qsc[ROWS];
  // softmax state m / l of MT 4 (8 rows per warp) lives here
  // instead of 16 registers per thread (the instance spilled at 255 registers)
  static constexpr bool MLS = MT == 4;
  float mrow[MLS ? ROWS : 1], lrow[MLS ? ROWS : 1];
  int rreq[ROWS], klen[ROWS];
  // byte offset of each column's slot (page * block stride + row *
  // token stride, KV head added at use), -1 = column reads nothing.
  // triple buffered (current chunk, next chunk being loaded, the
  // chunk after it being resolved in stages over the current chunk).
  int64_t coff[3][CH];
  // tile mode only: logical token and query-token mask of each
  // column (same three buffers as coff).
  int ctk[TQ > 0 ? 3 : 1][CH];
  uint32_t cm[TQ > 0 ? 3 : 1][CH];
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm_x2(uint32_t (&r)[2], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm_x2_t(uint32_t (&r)[2], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(smem_u32(p)));
}
// c += a * b, m16n8k16, fp16 inputs, fp32 accumulators.
__device__ __forceinline__ void mma16816(float (&c)[4], const uint32_t (&a)[4],
                                         const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// Four int8 codebook values (one per byte) -> four halves at dst (8 B aligned).
// no integer->half conversions (16 per clock and SM on sm_86,
// the unpack bottleneck in prefill): byte b ^ 0x80 = b + 128 in [0, 255] is
// put under the exponent byte 0x64, i.e. the half 1024 + (b + 128), and
// 1152 is subtracted in fp16 — exact for every int8 (integers <= 2048 are
// exact halves), so the tile is bit-identical to the conversion path.
__device__ __forceinline__ void put4(half* dst, uint32_t vals) {
  const uint32_t x = vals ^ 0x80808080u;
  uint32_t lo = __byte_perm(x, 0x64646464u, 0x4140);  // bytes 0, 1
  uint32_t hi = __byte_perm(x, 0x64646464u, 0x4342);  // bytes 2, 3
  const half2 bias = __halves2half2(__ushort_as_half(0x6480),
                                    __ushort_as_half(0x6480));  // 1152
  const half2 a = __hsub2(*reinterpret_cast<const half2*>(&lo), bias);
  const half2 b = __hsub2(*reinterpret_cast<const half2*>(&hi), bias);
  uint2 u;
  u.x = *reinterpret_cast<const uint32_t*>(&a);
  u.y = *reinterpret_cast<const uint32_t*>(&b);
  *reinterpret_cast<uint2*>(dst) = u;
}
// 32 dims (d0 multiple of 32) of a 3-bit stream of n dims starting at word w.
__device__ __forceinline__ void unpack3_32(half* dst, const uint32_t* w, int n,
                                           int d0) {
  const uint32_t lo0 = w[d0 / 16], lo1 = w[d0 / 16 + 1];
  const uint32_t hi = w[n / 16 + d0 / 32];
#pragma unroll
  for (int e = 0; e < 32; e += 4) {
    const uint32_t lo = e < 16 ? lo0 : lo1;
    const int k = (e & 15) >> 2, kh = e >> 2;
    const uint32_t c =
        ((lo >> (2 * k)) & 0x03030303u) | (((hi >> kh) & 0x01010101u) << 2);
    put4(dst + e, lut3(c));
  }
}
// 32 dims (d0 multiple of 32) of a 4-bit stream.
__device__ __forceinline__ void unpack4_32(half* dst, const uint32_t* w,
                                           int d0) {
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    const uint32_t x = w[d0 / 8 + u];
    put4(dst + 8 * u, lut4(x & 0x0F0F0F0Fu));
    put4(dst + 8 * u + 4, lut4((x >> 4) & 0x0F0F0F0Fu));
  }
}

// Sparse QSA selection. In sparse mode a query token's key columns
// are the logical tokens of vLLM's `qsa_selected_tokens` (qwen4_exp/nvidia
// ops/qsa_indexer.py at the pin): column c < expanded = min(visible, topk) * cr
// is token c % cr of the indexer's (c / cr)-th selected compressed block
// (ids[qi, c / cr], -1 = none), then the open group's causal tail. Duplicate
// block ids are kept (read twice, as upstream). The kernel resolves each
// column to its physical slot through the request's block table; no index
// or K/V buffer is materialized. ids == nullptr: dense mode.
struct Sel {
  const int* ids;  // [num_q, topk] int32 block ids, row stride sid
  const int* pos;  // [num_q] query positions: int32, or int64 read as its low
                   // word (pstr 2, little endian; saves vLLM's cast)
  int64_t sid;
  int topk, cr;
  int pstr;
  // Tile mode (TQ query tokens per block): union of the tile's
  // selections from qsa_union_kernel. eb/em: entry block id / query-token mask
  // ([tiles, ecap]); es: entry start and count per segment head ([tiles, 2
  // TQ]).
  const int* eb = nullptr;
  const uint32_t* em = nullptr;
  const int* es = nullptr;
  int ecap = 0;
};
// Number of selection columns of query qi (expanded blocks + causal tail).
__device__ __forceinline__ int sel_len(const Sel& s, int qi) {
  const int seq = max(__ldg(s.pos + (int64_t)qi * s.pstr) + 1, 0);
  const int vis = seq / s.cr;
  return min(vis, s.topk) * s.cr + (seq - vis * s.cr);
}
// Logical token of column col of query qi, -1 if the column selects nothing or
// its page is outside the block table / physical cache.
__device__ __forceinline__ int sel_token(const Sel& s, int qi, int col,
                                         const int* __restrict__ bt_row,
                                         int block_size, int max_blocks,
                                         int num_phys_blocks) {
  const int seq = max(__ldg(s.pos + (int64_t)qi * s.pstr) + 1, 0);
  const int vis = seq / s.cr;
  const int expd = min(vis, s.topk) * s.cr;
  int64_t t;
  if (col < expd) {
    const int b = __ldg(s.ids + (int64_t)qi * s.sid + col / s.cr);
    if (b < 0) return -1;
    t = (int64_t)b * s.cr + col % s.cr;
  } else {
    if (col - expd >= seq - vis * s.cr) return -1;
    t = (int64_t)vis * s.cr + (col - expd);
  }
  if (t >= (int64_t)max_blocks * block_size) return -1;
  const int pb = __ldg(bt_row + (int)t / block_size);
  if (pb < 0 || pb >= num_phys_blocks) return -1;
  return (int)t;
}

// column -> slot offset of one chunk, one thread per column (tid <
// CH), so the dependent index loads (position, block id, block table) run once
// per column instead of once per slot word and score; written to coff
// (barrier before use). Tokens at or past `end` read nothing (-1). Sparse
// mode: column -> logical token through sel_token (unselected columns -1, and
// masked in the scores).
template <int CH>
__device__ __forceinline__ void resolve_cols(
    int64_t* __restrict__ coff, const int* __restrict__ bt_row, int base,
    int end, int block_size, int num_phys_blocks, int64_t scb, int64_t sct,
    int tid, const Sel& sel, int qi, int max_blocks) {
  if (tid >= CH) return;
  int tok = base + tid;
  bool in = tok < end;
  if (in && sel.ids != nullptr) {
    tok = sel_token(sel, qi, tok, bt_row, block_size, max_blocks,
                    num_phys_blocks);
    in = tok >= 0;
  }
  int64_t off = -1;
  if (in) {
    const int lb = tok / block_size;
    int pb = bt_row[lb];
    if (pb < 0 || pb >= num_phys_blocks) pb = 0;  // as upstream
    off = (int64_t)pb * scb + (int64_t)(tok - lb * block_size) * sct;
  }
  coff[tid] = off;
}

// the same resolution in three stages spread over a chunk so the
// dependent index loads (block id, then block table) overlap the unpack and
// QK phases instead of stalling the barrier: col_token (block id load),
// tok_page (block-table load), tok_off (offset; same result as resolve_cols).
template <int CH>
__device__ __forceinline__ int col_token(const Sel& sel, int qi, int base,
                                         int end, int tid, int block_size,
                                         int max_blocks) {
  if (tid >= CH) return -1;
  int tok = base + tid;
  if (tok >= end) return -1;
  if (sel.ids != nullptr) {
    const int seq = max(__ldg(sel.pos + (int64_t)qi * sel.pstr) + 1, 0);
    const int vis = seq / sel.cr;
    const int expd = min(vis, sel.topk) * sel.cr;
    int64_t t;
    if (tok < expd) {
      const int b = __ldg(sel.ids + (int64_t)qi * sel.sid + tok / sel.cr);
      if (b < 0) return -1;
      t = (int64_t)b * sel.cr + tok % sel.cr;
    } else {
      if (tok - expd >= seq - vis * sel.cr) return -1;
      t = (int64_t)vis * sel.cr + (tok - expd);
    }
    if (t >= (int64_t)max_blocks * block_size) return -1;
    tok = (int)t;
  }
  return tok;
}
__device__ __forceinline__ int tok_page(const int* __restrict__ bt_row, int tok,
                                        int block_size) {
  return tok >= 0 ? __ldg(bt_row + tok / block_size) : -1;
}
__device__ __forceinline__ int64_t tok_off(int tok, int pb, bool sparse,
                                           int block_size, int num_phys_blocks,
                                           int64_t scb, int64_t sct) {
  if (tok < 0) return -1;
  if (pb < 0 || pb >= num_phys_blocks) {
    if (sparse) return -1;  // sel_token: page outside the table / cache
    pb = 0;                 // dense: as upstream
  }
  const int lb = tok / block_size;
  return (int64_t)pb * scb + (int64_t)(tok - lb * block_size) * sct;
}
// tile mode: column col of a segment = token col % cr of union
// entry ebase + col / cr; m = mask of the tile's query tokens that selected it
// (bit j = query token q0 + j), -1 / 0 past the end or the block table.
template <int CH>
__device__ __forceinline__ int col_tile(const Sel& s, int64_t ebase, int base,
                                        int end, int tid, int max_tok,
                                        uint32_t& m) {
  m = 0;
  if (tid >= CH) return -1;
  const int col = base + tid;
  if (col >= end) return -1;
  const int64_t e = ebase + col / s.cr;
  const int64_t t = (int64_t)__ldg(s.eb + e) * s.cr + col % s.cr;
  if (t >= max_tok) return -1;
  m = __ldg(s.em + e);
  return (int)t;
}

// Raw slot words of one chunk, NPT words per thread (word idx = tid + THREADS *
// k of the chunk's CH * W words) from the resolved column offsets; columns with
// offset -1 read as 0.
template <int W, int NPT, int CH>
__device__ __forceinline__ void load_chunk(uint32_t (&pre)[NPT],
                                           const uint8_t* __restrict__ cache,
                                           const int64_t* __restrict__ coff,
                                           int kvh, int64_t sch, int aligned4,
                                           int tid) {
#pragma unroll
  for (int k = 0; k < NPT; ++k) {
    const int idx = tid + THREADS * k;
    const int t = idx / W, w = idx - t * W;
    uint32_t val = 0;
    const int64_t off = idx < CH * W ? coff[t] : -1;
    if (off >= 0) {
      const uint8_t* p = cache + off + kvh * sch;
      if (aligned4)
        val = __ldg(reinterpret_cast<const uint32_t*>(p) + w);
      else
        val = (uint32_t)p[4 * w] | ((uint32_t)p[4 * w + 1] << 8) |
              ((uint32_t)p[4 * w + 2] << 16) | ((uint32_t)p[4 * w + 3] << 24);
    }
    pre[k] = val;
  }
}

template <int VB, bool KC, int G, int MT, int CH, typename QT, int TQ = 0>
__global__ void __launch_bounds__(THREADS, CH == 32 ? 2 : 1) decode_mma_kernel(
    const QT* __restrict__ Q, const uint8_t* __restrict__ cache,
    const int* __restrict__ block_table, const int* __restrict__ q_to_req,
    const int* __restrict__ q_to_klen, float* __restrict__ mid_o,
    const int* __restrict__ k_signs, float sm_scale_log2, int block_size,
    int max_blocks, int64_t sbt, int num_reqs, int num_phys_blocks,
    int num_splits, int num_q, int qg, int aligned4, int64_t sq0, int64_t sq1,
    int64_t sq2, int64_t scb, int64_t sch, int64_t sct, int64_t smo,
    int64_t smh, int64_t sms, Sel sel) {
  using F = Format<VB, KC>;
  using S = Smem<VB, KC, MT, CH, TQ>;
  static_assert(TQ == 0 || (TQ * G == 16 * MT && TQ <= 16), "tile = all rows");
  constexpr int KS = S::KS;
  constexpr int ROWS = S::ROWS;
  constexpr int W = S::W;
  constexpr int NPT = (CH * W + THREADS - 1) / THREADS;
  constexpr int RPW =
      ROWS / NWARPS;  // softmax rows per warp: warp + NWARPS * i
  constexpr int NG = MT > 2 ? 2 : MT;  // QK token tiles per group
  extern __shared__ __align__(16) unsigned char smem_bytes[];
  S& sm = *reinterpret_cast<S*>(smem_bytes);

  const int gi = blockIdx.x, kvh = blockIdx.y, si = blockIdx.z;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int q0 = gi * qg;
  const int nrows = min(qg, num_q - q0) * G;

  // ---- per-row request / causal length ----
  if (tid < ROWS) {
    int req = -1, kl = 0;
    if (tid < nrows) {
      const int qi = q0 + tid / G;
      const int rq = q_to_req[qi];
      if constexpr (TQ > 0) {
        // segment = first query token of the tile with the same
        // request (as qsa_union_kernel), kl = sequence length (causal mask)
        const int seq = max(__ldg(sel.pos + (int64_t)qi * sel.pstr) + 1, 0);
        if (rq >= 0 && rq < num_reqs && seq > 0) {
          for (int j = 0; j <= tid / G; ++j) {
            const int qj = q0 + j;
            if (q_to_req[qj] == rq &&
                __ldg(sel.pos + (int64_t)qj * sel.pstr) >= 0) {
              req = j;
              break;
            }
          }
          kl = seq;
        }
      } else if (rq >= 0 && rq < num_reqs) {
        if (sel.ids != nullptr) {  // segment = query token (own selection)
          kl = sel_len(sel, qi);
          if (kl > 0) req = qi;
        } else {
          kl = min(max(q_to_klen[qi], 0), max_blocks * block_size);
          if (kl > 0) req = rq;
        }
      }
    }
    sm.rreq[tid] = req;
    sm.klen[tid] = req >= 0 ? kl : 0;
  }
  // ---- query rows: rotate like K (fp32), store fp16 / absmax ----
  for (int r = warp; r < ROWS; r += NWARPS) {
    float x[DPL];
    if (r < nrows) {
      const QT* qp = Q + (q0 + r / G) * sq0 + (kvh * G + r % G) * sq1;
#pragma unroll
      for (int i = 0; i < DPL; ++i) x[i] = to_f<QT>(qp[(lane * DPL + i) * sq2]);
      if constexpr (KC)
        rotate<16>(x, lane, k_signs);
      else
        rotate<4>(x, lane, k_signs);
    } else {
#pragma unroll
      for (int i = 0; i < DPL; ++i) x[i] = 0.f;
    }
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < DPL; ++i) amax = fmaxf(amax, fabsf(x[i]));
    amax = xor_max<16>(amax);
    const float sc = amax > 0.f ? amax : 1.f;
    const float inv = 1.f / sc;
#pragma unroll
    for (int i = 0; i < DPL; i += 2)
      *reinterpret_cast<half2*>(&sm.kq[r][lane * DPL + i]) =
          __floats2half2_rn(x[i] * inv, x[i + 1] * inv);
    if (lane == 0) sm.qsc[r] = sc * sm_scale_log2 * (1.0f / LUT_ONE);
  }

  __syncthreads();
  // QK tiling: warp -> row tile qrt (query A fragments kept in registers for
  // the whole block), 8-token tiles [qtg * MT, qtg * MT + MT) of the chunk
  // (KS = 2: warp -> 8-token tile qtg and dim slice ks of D / 2)
  const int qrt = warp % MT;
  const int qtg = KS == 1 ? warp / MT : warp % (CH / 8);
  const int ks = KS == 1 ? 0 : warp / (CH / 8);
  uint32_t qa[D / 16 / KS][4];
#pragma unroll
  for (int kk = 0; kk < D / 16 / KS; ++kk)
    ldsm_x4(qa[kk], &sm.kq[qrt * 16 + (lane & 15)]
                          [16 * (ks * (D / 16 / KS) + kk) + (lane >> 4) * 8]);

  // PV tiling: warp -> row tile prt, dims [pd0, pd0 + 32 * MT)
  constexpr int NT = 4 * MT;
  const int prt = warp % MT;
  const int pd0 = (warp / MT) * (32 * MT);

  for (;;) {
    __syncthreads();
    int seg = -1;
    for (int r = 0; r < ROWS; ++r)
      if (seg < 0 && sm.rreq[r] >= 0) seg = sm.rreq[r];
    if (seg < 0) break;
    int maxk = 0;
    int64_t ebase = 0;
    if constexpr (TQ > 0) {
      const int* es = sel.es + (int64_t)gi * (2 * TQ) + 2 * seg;
      ebase = (int64_t)gi * sel.ecap + es[0];
      maxk = es[1] * sel.cr;
    } else {
      for (int r = 0; r < ROWS; ++r)
        if (sm.rreq[r] == seg) maxk = max(maxk, sm.klen[r]);
    }
    // several splits get whole chunks (tokens per split rounded
    // up to CH), so a split never ends in a nearly empty chunk and short
    // selections leave the surplus splits empty (the merge skips them); one
    // split keeps the exact range (prefill launches unchanged)
    const int tps =
        num_splits > 1
            ? ((maxk + num_splits - 1) / num_splits + CH - 1) / CH * CH
            : maxk;
    const int start = si * tps;
    const int end = min(start + tps, maxk);

    // softmax state of this warp's rows (all lanes; MT 4: shared memory, lane
    // 0 writes)
    constexpr bool MLS = S::MLS;
    float m_r[MLS ? 1 : RPW], l_r[MLS ? 1 : RPW];
#pragma unroll
    for (int i = 0; i < RPW; ++i) {
      if constexpr (MLS) {
        if (lane == 0) {
          sm.mrow[warp + NWARPS * i] = -INFINITY;
          sm.lrow[warp + NWARPS * i] = 0.f;
        }
      } else {
        m_r[i] = -INFINITY;
        l_r[i] = 0.f;
      }
    }
    const int* bt_row =
        block_table + (int64_t)(TQ > 0               ? q_to_req[q0 + seg]
                                : sel.ids != nullptr ? q_to_req[seg]
                                                     : seg) *
                          sbt;
    uint32_t pre[NPT];  // next chunk's raw words, loaded one chunk ahead
    if constexpr (TQ > 0) {
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        uint32_t m;
        const int t = col_tile<CH>(sel, ebase, start + c * CH, end, tid,
                                   max_blocks * block_size, m);
        if (tid < CH) {
          sm.coff[c][tid] = tok_off(t, tok_page(bt_row, t, block_size), true,
                                    block_size, num_phys_blocks, scb, sct);
          sm.ctk[c][tid] = t;
          sm.cm[c][tid] = m;
        }
      }
    } else {
      resolve_cols<CH>(sm.coff[0], bt_row, start, end, block_size,
                       num_phys_blocks, scb, sct, tid, sel, seg, max_blocks);
      resolve_cols<CH>(sm.coff[1], bt_row, start + CH, end, block_size,
                       num_phys_blocks, scb, sct, tid, sel, seg, max_blocks);
    }
    __syncthreads();
    load_chunk<W, NPT, CH>(pre, cache, sm.coff[0], kvh, sch, aligned4, tid);
    int cb = 0;  // coff buffer of the current chunk (chunk index mod 3)
    float o[NT][4];
#pragma unroll
    for (int j = 0; j < NT; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    float U = 1.f;  // o_true = o * U

    for (int base = start; base < end; base += CH) {
      // a. raw words of this chunk -> shared; b. issue the next chunk's loads
#pragma unroll
      for (int k = 0; k < NPT; ++k) {
        const int idx = tid + THREADS * k;
        if (idx < CH * W) (&sm.u.raw[0][0])[idx] = pre[k];
      }
      const int nx = cb == 2 ? 0 : cb + 1, n2 = nx == 2 ? 0 : nx + 1;
      // stage 1 of the columns of the chunk after next (buffer n2 was last
      // read in the previous chunk's scores, before its softmax barrier)
      uint32_t rmask = 0;
      const int rtok = TQ > 0
                           ? col_tile<CH>(sel, ebase, base + 2 * CH, end, tid,
                                          max_blocks * block_size, rmask)
                           : col_token<CH>(sel, seg, base + 2 * CH, end, tid,
                                           block_size, max_blocks);
      __syncthreads();
      if (base + CH < end)
        load_chunk<W, NPT, CH>(pre, cache, sm.coff[nx], kvh, sch, aligned4,
                               tid);
      // c. unpack: thread = (token, 32-dim part), CH / 32 tokens per thread
#pragma unroll
      for (int i = 0; i < CH / 32; ++i) {
        const int t = (tid >> 3) + 32 * i, part = tid & 7;
        const uint32_t* rw = sm.u.raw[t];
        if constexpr (KC) {
          unpack3_32(&sm.kq[t][32 * part], rw, D, 32 * part);
        } else {
          if (part < 2)
            unpack4_32(&sm.kq[t][32 * part], rw, 32 * part);
          else
            unpack3_32(&sm.kq[t][32 * part], rw + F::OFF_KN / 4, F::KN,
                       32 * (part - 2));
        }
        if constexpr (VB == 4)
          unpack4_32(&sm.v[t][32 * part], rw + F::OFF_V / 4, 32 * part);
        else
          unpack3_32(&sm.v[t][32 * part], rw + F::OFF_V / 4, D, 32 * part);
        if (part == 0) {
          const uint8_t* sc = reinterpret_cast<const uint8_t*>(rw) + F::OFF_SC;
#pragma unroll
          for (int b = 0; b < NKB; ++b) sm.tks[t][b] = scale_at(sc, KC ? 0 : b);
          sm.tvs[t] = scale_at(sc, F::NUM_KSC);
        }
      }
      const int rpg = tok_page(bt_row, rtok, block_size);  // stage 2
      __syncthreads();
      // d. S = Q K^T: warp = (row tile qrt, MT 8-token tiles of group qtg)
      // the MT token tiles in groups of NG (MT 4: 2 x 2, fewer live
      // accumulators; each tile's arithmetic unchanged)
#pragma unroll
      for (int n0 = 0; n0 < MT; n0 += NG) {
        float acc[NG][4];
#pragma unroll
        for (int n = 0; n < NG; ++n)
          acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
#pragma unroll
        for (int bl = 0; bl < NKB / KS; ++bl) {
          const int b = ks * (NKB / KS) + bl;
          float part[NG][4];
#pragma unroll
          for (int n = 0; n < NG; ++n)
            part[n][0] = part[n][1] = part[n][2] = part[n][3] = 0.f;
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
            const int k0 = 64 * b + 16 * kk;
#pragma unroll
            for (int n = 0; n < NG; ++n) {
              uint32_t bb[2];
              ldsm_x2(bb, &sm.kq[(qtg * MT + n0 + n) * 8 + (lane & 7)]
                                [k0 + ((lane >> 3) & 1) * 8]);
              mma16816(part[n], qa[4 * bl + kk], bb);
            }
          }
#pragma unroll
          for (int n = 0; n < NG; ++n) {
            const int c0 = (qtg * MT + n0 + n) * 8 + 2 * (lane & 3);
            const float k0s = sm.tks[c0][b], k1s = sm.tks[c0 + 1][b];
            acc[n][0] += part[n][0] * k0s;
            acc[n][1] += part[n][1] * k1s;
            acc[n][2] += part[n][2] * k0s;
            acc[n][3] += part[n][3] * k1s;
          }
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int r = qrt * 16 + (lane >> 2) + 8 * h;
          const bool act = sm.rreq[r] == seg;
          const int kl = min(sm.klen[r], end);
          const float qs = sm.qsc[r];
#pragma unroll
          for (int n = 0; n < NG; ++n) {
            const int c0 = (qtg * MT + n0 + n) * 8 + 2 * (lane & 3);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
              const int tok = base + c0 + j;
              bool on;
              if constexpr (TQ > 0)  // selected by this row's token, causal
                on = act && sm.coff[cb][c0 + j] >= 0 &&
                     sm.ctk[cb][c0 + j] < sm.klen[r] &&
                     ((sm.cm[cb][c0 + j] >> (r / G)) & 1u);
              else
                on = act && tok < kl &&
                     (sel.ids == nullptr || sm.coff[cb][c0 + j] >= 0);
              sm.u.s[ks][r][c0 + j] = on ? acc[n][2 * h + j] * qs : -INFINITY;
            }
          }
        }
      }
      __syncthreads();
      // e. online softmax: warp owns rows warp + NWARPS * i, lane = tokens
      // lane and lane + 32; the RPW rows are interleaved for ILP, m/l stay in
      // registers (MT 4: shared memory).
      // (CH 32: one token per lane; partial scores of the KS dim slices summed)
      {
        constexpr bool TWO = CH == 64;
        float tv1 = 0.f;
        const float tv0 = sm.tvs[lane];
        if constexpr (TWO) tv1 = sm.tvs[lane + 32];
        const float vmax = xor_max<16>(fmaxf(tv0, tv1));
        const float vr0 = vmax > 0.f ? tv0 / vmax : 0.f;
        const float vr1 = vmax > 0.f ? tv1 / vmax : 0.f;
        float x0[RPW], x1[RPW], mx[RPW], ps[RPW], mo[RPW], lo[RPW];
        // rows outside the segment (the 8 padding rows of G 8, query
        // group 1) skip the reductions; warp-uniform, their P is 0
        bool act[RPW];
#pragma unroll
        for (int i = 0; i < RPW; ++i) {
          const int r = warp + NWARPS * i;
          // m / l read before the shuffles, written by lane 0 after them
          if constexpr (MLS) {
            mo[i] = sm.mrow[r];
            lo[i] = sm.lrow[r];
          } else {
            mo[i] = m_r[i];
            lo[i] = l_r[i];
          }
          act[i] = sm.rreq[r] == seg;
          x0[i] = sm.u.s[0][r][lane];
          x1[i] = -INFINITY;
          if constexpr (TWO) x1[i] = sm.u.s[0][r][lane + 32];
#pragma unroll
          for (int k = 1; k < KS; ++k) x0[i] += sm.u.s[k][r][lane];
          mx[i] = fmaxf(x0[i], x1[i]);
        }
#pragma unroll
        for (int off = 1; off < 32; off <<= 1)
#pragma unroll
          for (int i = 0; i < RPW; ++i)
            if (act[i])
              mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], off));
#pragma unroll
        for (int i = 0; i < RPW; ++i) {
          const float m_new = fmaxf(mo[i], mx[i]);
          const float p0 = x0[i] == -INFINITY ? 0.f : exp2f(x0[i] - m_new);
          const float p1 = x1[i] == -INFINITY ? 0.f : exp2f(x1[i] - m_new);
          sm.p[warp + NWARPS * i][lane] = __float2half_rn(p0 * vr0);
          if constexpr (TWO)
            sm.p[warp + NWARPS * i][lane + 32] = __float2half_rn(p1 * vr1);
          ps[i] = __fadd_rn(p0, p1);
          mx[i] = m_new;
        }
#pragma unroll
        for (int off = 1; off < 32; off <<= 1)
#pragma unroll
          for (int i = 0; i < RPW; ++i)
            if (act[i])
              ps[i] =
                  __fadd_rn(ps[i], __shfl_xor_sync(0xffffffffu, ps[i], off));
        // all lanes read m / l (rows outside the segment: no shuffle)
        if constexpr (MLS) __syncwarp();
#pragma unroll
        for (int i = 0; i < RPW; ++i) {
          const int r = warp + NWARPS * i;
          const float a = mo[i] == -INFINITY ? 0.f : exp2f(mo[i] - mx[i]);
          const float ln = lo[i] * a + ps[i];
          if (lane == 0) sm.fac[r] = a;
          if constexpr (MLS) {
            if (lane == 0) {
              sm.mrow[r] = mx[i];
              sm.lrow[r] = ln;
            }
          } else {
            l_r[i] = ln;
            m_r[i] = mx[i];
          }
        }
      }
      if (tid < CH) {  // stage 3 (read by the load two chunks on)
        sm.coff[n2][tid] = tok_off(rtok, rpg, sel.ids != nullptr, block_size,
                                   num_phys_blocks, scb, sct);
        if constexpr (TQ > 0) {
          sm.ctk[n2][tid] = rtok;
          sm.cm[n2][tid] = rmask;
        }
      }
      __syncthreads();  // P and fac complete before PV; S read before raw
      // f. O += P V (O in units of U = largest V scale of the chunk / LUT_ONE)
      {
        float tvb = 0.f;
        if constexpr (CH == 64) tvb = sm.tvs[lane + 32];
        const float vmax = xor_max<16>(fmaxf(sm.tvs[lane], tvb));
        const float Un = vmax > 0.f ? vmax * (1.0f / LUT_ONE) : U;
        const float ru = U / Un;
        U = Un;
        const float f0 = sm.fac[prt * 16 + (lane >> 2)] * ru;
        const float f1 = sm.fac[prt * 16 + (lane >> 2) + 8] * ru;
#pragma unroll
        for (int j = 0; j < NT; ++j) {
          o[j][0] *= f0;
          o[j][1] *= f0;
          o[j][2] *= f1;
          o[j][3] *= f1;
        }
#pragma unroll
        for (int kk = 0; kk < CH / 16; ++kk) {
          uint32_t a[4];
          ldsm_x4(a, &sm.p[prt * 16 + (lane & 15)][16 * kk + (lane >> 4) * 8]);
#pragma unroll
          for (int j = 0; j < NT; ++j) {
            uint32_t bb[2];
            ldsm_x2_t(bb, &sm.v[16 * kk + (lane & 15)][pd0 + 8 * j]);
            mma16816(o[j], a, bb);
          }
        }
      }
      // next chunk: a writes raw (union with S, read in e: barrier above).
      cb = nx;
    }

    // write this split's partial result for the rows of the segment
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int r = prt * 16 + (lane >> 2) + 8 * h;
      if (sm.rreq[r] == seg) {
        float* op = mid_o + (int64_t)(q0 + r / G) * smo +
                    (int64_t)(kvh * G + r % G) * smh + (int64_t)si * sms;
#pragma unroll
        for (int j = 0; j < NT; ++j) {
          const int d = pd0 + 8 * j + 2 * (lane & 3);
          op[d] = o[j][2 * h] * U;
          op[d + 1] = o[j][2 * h + 1] * U;
        }
      }
    }
    if constexpr (MLS) {  // thread = row (one row pointer per thread instead
                          // of RPW)
      const int r = tid;
      if (r < ROWS && sm.rreq[r] == seg) {
        float* op = mid_o + (int64_t)(q0 + r / G) * smo +
                    (int64_t)(kvh * G + r % G) * smh + (int64_t)si * sms;
        op[D] = sm.mrow[r];
        op[D + 1] = sm.lrow[r];
      }
    } else {
#pragma unroll
      for (int i = 0; i < RPW; ++i) {
        const int r = warp + NWARPS * i;
        if (lane == 0 && sm.rreq[r] == seg) {
          float* op = mid_o + (int64_t)(q0 + r / G) * smo +
                      (int64_t)(kvh * G + r % G) * smh + (int64_t)si * sms;
          op[D] = m_r[i];
          op[D + 1] = l_r[i];
        }
      }
    }
    __syncthreads();
    if (tid < ROWS && sm.rreq[tid] == seg) sm.rreq[tid] = -2;  // done
  }

  // padding rows (invalid request or klen <= 0): empty-split output
  for (int r = 0; r < nrows; ++r) {
    if (sm.rreq[r] != -1) continue;
    float* op = mid_o + (int64_t)(q0 + r / G) * smo +
                (int64_t)(kvh * G + r % G) * smh + (int64_t)si * sms;
    for (int d = tid; d < D; d += THREADS) op[d] = 0.f;
    if (tid == 0) {
      op[D] = -INFINITY;
      op[D + 1] = 0.f;
    }
  }
}

// union of the QSA selections of the TQ consecutive query
// tokens of one tile (prefill: neighbouring tokens pick mostly the same
// compressed blocks), so the tile kernel unpacks each selected slot once for
// all of them. One block per tile. Element = (segment head h, block id b,
// occurrence k, query token j): every valid id of token j (first min(visible,
// topk) of its row, -1 skipped) and its open group (block `visible`, if the
// causal tail is not empty). h = first token of the tile with the same valid
// request and a position >= 0 (as the tile kernel). Sorted by (h, b, j), the
// k-th repeat of (b, j) gets occurrence k (upstream attends a repeated id
// twice); sorted again by (h, b, k, j), every distinct (h, b, k) is one entry
// with the mask of its tokens. Output per tile: eb/em [ecap] entries ordered
// by (h, b, k), es [2 TQ] = (first entry, entry count) per head.
constexpr int UNION_THREADS = 256;
__device__ __forceinline__ unsigned long long ukey(int h, int b, int k, int j) {
  return ((unsigned long long)h << 46) |
         ((unsigned long long)(unsigned)b << 14) |
         ((unsigned long long)k << 4) | (unsigned long long)j;
}
constexpr unsigned long long UKEY_NONE = ~0ull;
__device__ __forceinline__ void bitonic(unsigned long long* key, int np,
                                        int tid) {
  for (int k = 2; k <= np; k <<= 1)
    for (int j = k >> 1; j > 0; j >>= 1) {
      for (int i = tid; i < np; i += UNION_THREADS) {
        const int x = i ^ j;
        if (x > i) {
          const unsigned long long a = key[i], b = key[x];
          if ((a > b) == ((i & k) == 0)) {
            key[i] = b;
            key[x] = a;
          }
        }
      }
      __syncthreads();
    }
}
template <int TQ>
__global__ void __launch_bounds__(UNION_THREADS)
    qsa_union_kernel(const int* __restrict__ q_to_req, int num_reqs, int num_q,
                     Sel sel, int* __restrict__ eb, uint32_t* __restrict__ em,
                     int* __restrict__ es, int np) {
  extern __shared__ __align__(16) unsigned char ubytes[];
  unsigned long long* key = reinterpret_cast<unsigned long long*>(ubytes);
  uint32_t* msk = reinterpret_cast<uint32_t*>(key + np);
  __shared__ int head[TQ], kept[TQ], vis[TQ], tail[TQ], sbeg[TQ], send[TQ];
  __shared__ int part[UNION_THREADS];
  const int tile = blockIdx.x, tid = threadIdx.x, q0 = tile * TQ;
  const int w1 = sel.topk + 1;
  if (tid < TQ) {
    const int qi = q0 + tid;
    int h = -1, seq = 0;
    if (qi < num_q) {
      const int rq = q_to_req[qi];
      seq = max(__ldg(sel.pos + (int64_t)qi * sel.pstr) + 1, 0);
      if (rq >= 0 && rq < num_reqs && seq > 0)
        for (int j = 0; j <= tid; ++j)
          if (q_to_req[q0 + j] == rq &&
              __ldg(sel.pos + (int64_t)(q0 + j) * sel.pstr) >= 0) {
            h = j;
            break;
          }
    }
    head[tid] = h;
    vis[tid] = seq / sel.cr;
    kept[tid] = min(seq / sel.cr, sel.topk);
    tail[tid] = seq - (seq / sel.cr) * sel.cr;
    sbeg[tid] = send[tid] = 0;
  }
  __syncthreads();
  for (int i = tid; i < np; i += UNION_THREADS) {
    unsigned long long k = UKEY_NONE;
    if (i < TQ * w1) {
      const int j = i / w1, c = i - j * w1;
      if (head[j] >= 0) {
        if (c < kept[j]) {
          const int b = __ldg(sel.ids + (int64_t)(q0 + j) * sel.sid + c);
          if (b >= 0) k = ukey(head[j], b, 0, j);
        } else if (c == sel.topk && tail[j] > 0) {
          k = ukey(head[j], vis[j], 0, j);
        }
      }
    }
    key[i] = k;
    msk[i] = 0;
  }
  __syncthreads();
  bitonic(key, np, tid);
  // occurrence of each element among equal (h, b, j)
  constexpr int MAXE = 2048 / UNION_THREADS;
  int occ[MAXE];
#pragma unroll
  for (int e = 0; e < MAXE; ++e) {
    const int i = tid + UNION_THREADS * e;
    occ[e] = 0;
    if (i < np && key[i] != UKEY_NONE)
      while (i - 1 - occ[e] >= 0 && key[i - 1 - occ[e]] == key[i]) ++occ[e];
  }
  __syncthreads();
#pragma unroll
  for (int e = 0; e < MAXE; ++e) {
    const int i = tid + UNION_THREADS * e;
    if (i < np && key[i] != UKEY_NONE)
      key[i] |= (unsigned long long)occ[e] << 4;
  }
  __syncthreads();
  bitonic(key, np, tid);
  // entry index = number of (h, b, k) heads up to i, minus 1 (scan over
  // EPT contiguous elements per thread)
  const int ept = np / UNION_THREADS, i0 = tid * ept;
  int cnt = 0;
  for (int i = i0; i < i0 + ept; ++i)
    cnt +=
        key[i] != UKEY_NONE && (i == 0 || (key[i] >> 4) != (key[i - 1] >> 4));
  part[tid] = cnt;
  __syncthreads();
  for (int off = 1; off < UNION_THREADS; off <<= 1) {
    const int v = tid >= off ? part[tid - off] : 0;
    __syncthreads();
    part[tid] += v;
    __syncthreads();
  }
  int e = part[tid] - cnt - 1;
  const int64_t ob = (int64_t)tile * sel.ecap;
  for (int i = i0; i < i0 + ept; ++i) {
    const unsigned long long k = key[i];
    if (k == UKEY_NONE) break;
    const bool hd = i == 0 || (k >> 4) != (key[i - 1] >> 4);
    e += hd;
    const int h = (int)(k >> 46);
    if (hd) eb[ob + e] = (int)((k >> 14) & 0xffffffffull);
    atomicOr(&msk[e], 1u << (k & 15));
    if (i == 0 || (int)(key[i - 1] >> 46) != h) sbeg[h] = e;
    if (i + 1 == np || (int)(key[i + 1] >> 46) != h) send[h] = e + 1;
  }
  __syncthreads();
  const int total = part[UNION_THREADS - 1];
  for (int i = tid; i < total; i += UNION_THREADS) em[ob + i] = msk[i];
  if (tid < TQ) {
    es[(int64_t)tile * 2 * TQ + 2 * tid] = sbeg[tid];
    es[(int64_t)tile * 2 * TQ + 2 * tid + 1] = send[tid] - sbeg[tid];
  }
}

template <int VB, bool KC, int G, int MT, int CH, typename QT, int TQ = 0>
static void launch(const QT* q, const uint8_t* cache, const int* bt,
                   const int* q_to_req, const int* q_to_klen, float* mid_o,
                   const int* k_signs, float sl2, int block_size,
                   int max_blocks, int64_t sbt, int num_reqs, int nphys, int ns,
                   int num_q, int qg, int aligned4, int hkv, const int64_t* st,
                   const Sel& sel, cudaStream_t stream) {
  auto* kern = decode_mma_kernel<VB, KC, G, MT, CH, QT, TQ>;
  const int bytes = (int)sizeof(Smem<VB, KC, MT, CH, TQ>);
  static bool attr = false;  // per instantiation
  if (!attr) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         bytes);
    attr = true;
  }
  dim3 grid((num_q + qg - 1) / qg, hkv, ns);
  kern<<<grid, THREADS, bytes, stream>>>(
      q, cache, bt, q_to_req, q_to_klen, mid_o, k_signs, sl2, block_size,
      max_blocks, sbt, num_reqs, nphys, ns, num_q, qg, aligned4, st[0], st[1],
      st[2], st[3], st[4], st[5], st[6], st[7], st[8], sel);
}

// chunk 32 (two blocks per SM) when the launch has at least two
// blocks per SM to give (prefill: many query tokens); G 8, MT 1 (Qwen4 QSA).
// OCTAVE_CHUNK32=0 / 1 forces it off / on (tests, A/B measurements).
static bool use_ch32(int g, int mt, long long blocks) {
  if (g != 8 || mt != 1) return false;
  const char* e = std::getenv("OCTAVE_CHUNK32");
  if (e != nullptr && e[0] == '0') return false;
  if (e != nullptr && e[0] == '1') return true;
  static int sms = 0;
  if (sms == 0) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    if (sms <= 0) sms = 1;
  }
  return blocks >= 2LL * sms;
}

template <int VB, bool KC, typename QT>
static void dispatch(int g, int mt, const QT* q, const uint8_t* cache,
                     const int* bt, const int* q_to_req, const int* q_to_klen,
                     float* mid_o, const int* k_signs, float sl2,
                     int block_size, int max_blocks, int64_t sbt, int num_reqs,
                     int nphys, int ns, int num_q, int qg, int aligned4,
                     int hkv, const int64_t* st, const Sel& sel, int tq,
                     cudaStream_t stream) {
  if (tq == 2 && g == 8) {  // tile of 2 query tokens = the 16 rows
    launch<VB, KC, 8, 1, 32, QT, 2>(q, cache, bt, q_to_req, q_to_klen, mid_o,
                                    k_signs, sl2, block_size, max_blocks, sbt,
                                    num_reqs, nphys, ns, num_q, 2, aligned4,
                                    hkv, st, sel, stream);
    return;
  }
#define OCT_MMA_CH(GG, MM, CC)                                                \
  if (g == GG && mt == MM) {                                                  \
    launch<VB, KC, GG, MM, CC, QT>(q, cache, bt, q_to_req, q_to_klen, mid_o,  \
                                   k_signs, sl2, block_size, max_blocks, sbt, \
                                   num_reqs, nphys, ns, num_q, qg, aligned4,  \
                                   hkv, st, sel, stream);                     \
    return;                                                                   \
  }
#define OCT_MMA(GG, MM) OCT_MMA_CH(GG, MM, 64)
  if (use_ch32(g, mt, (num_q + qg - 1) / qg * hkv * ns)) {
    OCT_MMA_CH(8, 1, 32);
  }
  OCT_MMA(1, 1);
  OCT_MMA(2, 1);
  OCT_MMA(4, 1);
  OCT_MMA(4, 2);
  OCT_MMA(8, 1);
  OCT_MMA(8, 2);
  OCT_MMA(8, 4);
#undef OCT_MMA
#undef OCT_MMA_CH
}

}  // namespace mma
}  // namespace octave

// sort width of qsa_union_kernel (power of 2, >= 256), 0 if the
// tile's selections do not fit (then no tile mode).
int octave_qsa_union_np(int tq, int topk) {
  const long long n = (long long)tq * (topk + 1);
  int np = 256;
  while (np < n) np <<= 1;
  return np <= 2048 && topk + 1 <= 1023 ? np : 0;
}
// Tokens per tile for a sparse launch: 2 (two query tokens fill the 16 rows of
// G 8) for prefill-sized launches (query group 1, at least two tile blocks per
// SM, the 32-token chunk kernel), else 0. OCTAVE_QSA_TILE=0 / 2 forces off /
// on.
int octave_qsa_tile(int g, int qg, int num_q, int hkv, int ns, int topk) {
  if (g != 8 || octave_qsa_union_np(2, topk) == 0) return 0;
  const char* e = std::getenv("OCTAVE_QSA_TILE");
  if (e != nullptr && e[0] == '0') return 0;
  if (e != nullptr && e[0] == '2') return 2;
  if (qg != 1) return 0;
  return octave::mma::use_ch32(8, 1, (long long)(num_q + 1) / 2 * hkv * ns) ? 2
                                                                            : 0;
}

// Host entry used by octave_decode / octave_decode_sparse (decode.cu).
// Returns false for an unsupported combination.
bool octave_decode_mma(const void* q, int qdtype, const uint8_t* cache,
                       const int* bt, const int* q_to_req, const int* q_to_klen,
                       float* mid_o, const int* k_signs, float sl2,
                       int block_size, int max_blocks, int64_t sbt,
                       int num_reqs, int nphys, int ns, int num_q, int qg,
                       int aligned4, int hkv, int g, int fmt, const int64_t* st,
                       const int* sel_ids, int64_t sel_stride,
                       const int* sel_pos, int sel_pstr, int sel_topk,
                       int sel_cr, int tq, int* ws_b, uint32_t* ws_m, int* ws_s,
                       cudaStream_t stream) {
  using namespace octave;
  mma::Sel sel{sel_ids, sel_pos, sel_stride, sel_topk, sel_cr, sel_pstr};
  if (tq > 0) {  // union of each tile's selections first
    if (tq != 2 || g != 8 || sel_ids == nullptr) return false;
    const int np = octave_qsa_union_np(tq, sel_topk);
    sel.eb = ws_b;
    sel.em = ws_m;
    sel.es = ws_s;
    sel.ecap = tq * (sel_topk + 1);
    const int bytes = np * 12;
    static bool attr = false;
    if (!attr) {
      cudaFuncSetAttribute(mma::qsa_union_kernel<2>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize,
                           2048 * 12);
      attr = true;
    }
    mma::qsa_union_kernel<2>
        <<<(num_q + 1) / 2, mma::UNION_THREADS, bytes, stream>>>(
            q_to_req, num_reqs, num_q, sel, ws_b, ws_m, ws_s, np);
  }
  qg = qg < 1 ? 1 : qg;
  if (qg * g > 64) qg = 64 / g;
  const int rows = qg * g;
  const int mt = rows <= 16 ? 1 : rows <= 32 ? 2 : 4;
  if (g != 1 && g != 2 && g != 4 && g != 8) return false;
#define OCT_Q(VB, KC)                                                          \
  {                                                                            \
    if (qdtype == 0)                                                           \
      mma::dispatch<VB, KC, half>(g, mt, (const half*)q, cache, bt, q_to_req,  \
                                  q_to_klen, mid_o, k_signs, sl2, block_size,  \
                                  max_blocks, sbt, num_reqs, nphys, ns, num_q, \
                                  qg, aligned4, hkv, st, sel, tq, stream);     \
    else if (qdtype == 1)                                                      \
      mma::dispatch<VB, KC, __nv_bfloat16>(                                    \
          g, mt, (const __nv_bfloat16*)q, cache, bt, q_to_req, q_to_klen,      \
          mid_o, k_signs, sl2, block_size, max_blocks, sbt, num_reqs, nphys,   \
          ns, num_q, qg, aligned4, hkv, st, sel, tq, stream);                  \
    else                                                                       \
      mma::dispatch<VB, KC, float>(                                            \
          g, mt, (const float*)q, cache, bt, q_to_req, q_to_klen, mid_o,       \
          k_signs, sl2, block_size, max_blocks, sbt, num_reqs, nphys, ns,      \
          num_q, qg, aligned4, hkv, st, sel, tq, stream);                      \
  }
  if (fmt == 4)
    OCT_Q(4, false)
  else if (fmt == 3)
    OCT_Q(3, false)
  else
    OCT_Q(3, true)
#undef OCT_Q
  return true;
}
