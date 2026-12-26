// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Fused DSA sparse-attention decode core for DCP16 with 8 query rows: the
// default kernels' SparseDcpDecodePx + DcpValue in one kernel, bit for bit.
//
// Grid: 112 CTAs of 512 threads, in clusters of 8. The 96 attention CTAs form
// 12 clusters, each with two independent groups of four key splits. Two merge
// clusters each handle three local heads, one row per CTA.
//
// Attention CTA (SparseDcpDecodePx numerics):
//   Before the PDL wait: barrier init and a cp.async of the owners' mailbox
//   addresses on their own mbarrier, waited only at the push. After it: the
//   tile's q rows (cp.async), then the dependent grid is released. valid[b] and
//   a speculative rows[b, tid] are loaded together, then the KV gather (16-byte
//   cp.async: this split's full rows, the other splits' 128 columns of this
//   CTA). Meanwhile each QK warp loads its six FP8 q k-steps with ldmatrix and
//   keeps them in registers as F16 pairs (the operands of the two F16 MMAs of
//   each FP8 k-step). QK runs the three FP32 chains in separate warps, summed
//   in the default kernels' order; the softmax quantizes P to E4M3 at 448 of
//   the running max, with FP32 sums in the default kernels' tree. P (its exact
//   E4M3 bytes in natural key order) and the per-row statistics go to every CTA
//   of the split group with st.async; the statistics ride in each P row's
//   16-byte pad. Once the group's P has landed, every reader of the tile's q
//   rows is done and the q mailbox is re-armed.
//   Single-chunk rows: warp = (split pair pp, 32 columns cb, m-tile t) runs PV
//   for splits 2 pp and 2 pp + 1. Pair-0 warps fold splits 0, 1 into the split
//   merge (fma from +0, split order) and hand those 16 values per lane to their
//   pair-1 partner through shared memory (bar.arrive / bar.sync); pair-1 warps
//   fold splits 2, 3, scale, round and push. Warp 15 computes the split
//   statistics once P has landed and publishes them on an mbarrier. Multichunk
//   rows keep the PV accumulators in a shared-memory inbox (rescaled across
//   chunks) and merge the four splits after the last chunk.
// Merge CTA (16 warps): after the PDL wait (earlier grids re-armed the
//   mailboxes), warps 0-5 poll three heads' LSEs and partial rows; each warp
//   computes the source weights cooperatively, each thread
//   merges eight latent columns in source order, rounds to BF16 and sends them
//   to the CTAs that need those heads. Warps 6-11 apply transposed W_UV to all
//   eight rows for three (head, 16-value-column) tiles, one of the two HMMA
//   chains per warp with its W_UV fragments held in registers, then the gate.
//   Warps 12-15 re-arm each partial chunk as soon as the polling warps have
//   read it complete. The merge and projection code runs a warm-up pass (no
//   waits, no stores) before the real one.
#include <cuda_runtime.h>
#include <stdint.h>
#include <type_traits>

#define DEVI __device__ __forceinline__

namespace {

#ifndef DCP_BOX_CAP
  #define DCP_BOX_CAP 64  // DcpBox rows (mailbox capacity)
#endif
constexpr int B = 8, DCP = 16, H = 6, QH = 128, TOPK = 2048, CAP = DCP_BOX_CAP;
constexpr int ROW = 576, LATENT = 512, SPLIT = 4, CHUNK = 64, COLS = 128,
              PITCH = 3040, GATE_COL = 2112;
constexpr int THREADS = 512;
constexpr int TILES = 3;                // 32-head tiles per row
constexpr int ATT = B * TILES * SPLIT;  // 96 attention CTAs
#ifndef MCL
  #define MCL 2
#endif
constexpr int HPC = H / MCL;  // local heads per merge cluster
constexpr int MRG = B * MCL;  // merge CTAs: MCL clusters of 8 (CTA rank = row)
#ifndef SDCP_REQS
  #define SDCP_REQS 1  // independent 8-row blocks per launch
#endif
#ifndef SDCP_Q
  #define SDCP_Q 8  // verify rows per request
#endif
constexpr int REQS = SDCP_REQS, Q = SDCP_Q;
// One request: one grid in clusters of 8 (attention: two split groups each).
// More: an attention grid with one split group per cluster, so more of the
// producers are resident at once, then a merge grid in clusters of 8.
constexpr int CL = 8, ACL = REQS > 1 ? SPLIT : CL;
constexpr int GRID = ATT + MRG;
static_assert(B == 8 && ATT == 96 && MRG == 16 && CAP >= REQS * B,
              "whole q8 requests");
static_assert(Q % 2 == 0 && REQS * B % Q == 0, "whole requests of row pairs");
static_assert(ATT % ACL == 0 && MRG % CL == 0, "independent request clusters");

constexpr uint32_t NEG_LOG2_448 = 0xC10CEAEDu;  // -Float32(log2(448))
constexpr uint32_t EMPTY_BITS = 0xFF61B1E6u;    // Float32(-3.0e38)
constexpr uint32_t PAIR_SENT = 0x80000000u;
constexpr uint32_t LSE_SENT = 0xFFFFFFFFu;
constexpr uint32_t Q_SENT_WORD = 0xFFFFFFFFu;

// ---- attention CTA shared memory (bytes) ----
constexpr int QSP =
    ROW + 16;  // FP8 q row (staged as copied; ldmatrix rows conflict-free)
constexpr int KPITCH = ROW + 16;  // FP8 kv row
constexpr int VPITCH =
    COLS;  // other-split V: 128 B, with swizzled 16-byte slots
constexpr int PPITCH =
    CHUNK + 16;  // FP8 P row (64 keys) + 16-byte statistics pad
constexpr int SPITCH = CHUNK + 4;  // floats per partial-score row
constexpr int IPITCH =
    COLS;  // floats per inbox row (16-byte slots swizzled: inbox_slot)
constexpr int OFF_Q = 0;
constexpr int OFF_K = OFF_Q + 32 * QSP;
constexpr int OFF_V = OFF_K + CHUNK * KPITCH;
constexpr int OFF_P = OFF_V + 3 * CHUNK * VPITCH;
constexpr int OFF_ST =
    OFF_P +
    SPLIT * 32 * PPITCH;  // (unused: the statistics ride in the P rows' pad)
constexpr int P_STATS = CHUNK;  // byte offset of a P row's (m, l, rescale, 0):
                                // the row's 16-byte pad
constexpr int OFF_S = OFF_ST + SPLIT * 32 * 16;
constexpr int OFF_IN = OFF_S + 3 * 32 * SPITCH * 4;
constexpr int OFF_BAR = OFF_IN + SPLIT * 32 * IPITCH * 4;
constexpr int OFF_PEERS = OFF_BAR + 64;
constexpr int OFF_SROW = OFF_PEERS + 256;  // this chunk's flat rows [split][64]
constexpr int OFF_HST =
    OFF_SROW + SPLIT * CHUNK * 4;  // per head: (top, inverse, value, 0)
constexpr int SMEM = OFF_HST + 32 * 32;
static_assert(OFF_BAR + 48 <= OFF_PEERS, "barriers");
// ---- merge CTA shared memory ----
constexpr int LPITCH =
    544 * 2;  // BF16 latent row padded to 544: conflict-free A loads
constexpr int M_OFF_W =
    0;  // W_UV fragments [12 n-tiles][16 k-chunks][32 lanes] x 16 B
constexpr int M_OFF_LAT =
    M_OFF_W + HPC * 16 * 32 * 2 * 16;  // merged latent [HPC heads][8 rows]
constexpr int M_OFF_BAR = M_OFF_LAT + H * B * LPITCH;
constexpr int M_OFF_X =
    M_OFF_BAR + 64;  // chain-1 W_UV sums [HPC m-tiles][32 lanes] x 16 B
constexpr int M_OFF_D =
    M_OFF_X +
    HPC * 32 * 16;  // per merge warp: sources read complete (bit 31: final)
static_assert(M_OFF_D + 2 * HPC * 4 <= SMEM, "merge smem");

struct Params {
  const uint8_t* q;        // the whole q mailbox [2][CAP][QH][ROW]
  const uint8_t* kv;       // [N][ROW]
  const int* rows;         // [B][TOPK]
  const int* valid;        // [B]
  const uint16_t* proj;    // BF16 [B][PITCH]
  const int* lens;         // [1]
  uint16_t* out;           // BF16 [B][H * 128]
  const long long* peers;  // [DCP]
  const long long* lse_peers;
  uint32_t* box_partial;  // this rank's partial mailbox [2][DCP][CAP][H][512]
                          // BF16 (as words)
  uint32_t* box_lse;      // [2][DCP][CAP][H] FP32 bits
  const uint16_t* w_uv;   // BF16, element [h][l][v] at h * 131072 + l + v * 512
  float scale_log2, out_scale;
  int parity, rank;
};

// ---------------------------------------------------------------------------------------------------------------
// primitives
// ---------------------------------------------------------------------------------------------------------------
DEVI uint32_t smem_addr(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}
DEVI float u2f(uint32_t u) { return __uint_as_float(u); }
DEVI uint32_t f2u(float f) { return __float_as_uint(f); }

DEVI float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
DEVI float fadd(float a, float b) { return __fadd_rn(a, b); }
DEVI float fsub(float a, float b) { return __fsub_rn(a, b); }
DEVI float fmul(float a, float b) { return __fmul_rn(a, b); }
DEVI float ffma(float a, float b, float c) { return __fmaf_rn(a, b, c); }
// cute's max(a, b): (a <= b) ? b : a, NaN b propagated (no NaN reaches it here;
// kept for the exact form)
DEVI float bmax(float a, float b) {
  float r;
  asm("{ .reg .pred le, nan; .reg .f32 t; setp.le.f32 le, %1, %2; setp.nan.f32 "
      "nan, %2, %2; "
      "selp.f32 t, %2, %1, le; selp.f32 %0, %2, t, nan; }"
      : "=f"(r)
      : "f"(a), "f"(b));
  return r;
}

// cute.math.log2(x, fastmath=False), exactly as the default kernels compute it.
DEVI float log2_base(float x) {
  float r;
  asm("{\n\t"
      ".reg .b32 a, m, e0, ib, mb, fe, t, p, q1, q2, q3, res, inf;\n\t"
      ".reg .pred den, big, zero;\n\t"
      "setp.lt.f32 den, %1, 0f00800000;\n\t"
      "mul.rn.f32 m, %1, 0f4B000000;\n\t"
      "selp.f32 a, m, %1, den;\n\t"
      "selp.f32 e0, 0fC1B80000, 0f00000000, den;\n\t"
      "add.s32 ib, a, -1060439283;\n\t"
      "and.b32 ib, ib, -8388608;\n\t"
      "sub.s32 mb, a, ib;\n\t"
      "cvt.rn.f32.s32 fe, ib;\n\t"
      "fma.rn.f32 fe, fe, 0f34000000, e0;\n\t"
      "add.rn.f32 t, mb, 0fBF800000;\n\t"
      "fma.rn.f32 p, t, 0f3DC6B27F, 0fBE2C7F30;\n\t"
      "fma.rn.f32 p, p, t, 0f3E2FCF2A;\n\t"
      "fma.rn.f32 p, p, t, 0fBE374E43;\n\t"
      "fma.rn.f32 p, p, t, 0f3E520BF4;\n\t"
      "fma.rn.f32 p, p, t, 0fBE763C8B;\n\t"
      "fma.rn.f32 p, p, t, 0f3E93BF99;\n\t"
      "fma.rn.f32 p, p, t, 0fBEB8AA49;\n\t"
      "fma.rn.f32 p, p, t, 0f3EF6384A;\n\t"
      "fma.rn.f32 p, p, t, 0fBF38AA3B;\n\t"
      "mul.rn.f32 q1, t, p;\n\t"
      "mul.rn.f32 q2, t, q1;\n\t"
      "fma.rn.f32 q3, t, 0f3FB8AA3B, q2;\n\t"
      "add.rn.f32 res, fe, q3;\n\t"
      "setp.gt.u32 big, a, 2139095039;\n\t"
      "fma.rn.f32 inf, a, 0f7F800000, 0f7F800000;\n\t"
      "selp.f32 res, inf, res, big;\n\t"
      "setp.eq.f32 zero, a, 0f00000000;\n\t"
      "selp.f32 %0, 0fFF800000, res, zero;\n\t"
      "}"
      : "=f"(r)
      : "f"(x));
  return r;
}

// sigmoid(g) without fastmath, exactly as the default kernels compute it.
DEVI float sigmoid_base(float g) {
  float r;
  asm("{\n\t"
      ".reg .b32 t, e, d, rc, err, nerr, bits;\n\t"
      ".reg .pred regular;\n\t"
      "mul.rn.f32 t, %1, 0fBFB8AA3B;\n\t"
      "ex2.approx.ftz.f32 e, t;\n\t"
      "add.rn.f32 d, e, 0f3F800000;\n\t"
      "mov.b32 bits, d;\n\t"
      "add.u32 bits, bits, 0x01800000;\n\t"
      "and.b32 bits, bits, 0x7f800000;\n\t"
      "setp.gt.u32 regular, bits, 0x01ffffff;\n\t"
      "rcp.approx.ftz.f32 rc, d;\n\t"
      "fma.rn.f32 err, d, rc, 0fbf800000;\n\t"
      "neg.f32 nerr, err;\n\t"
      "fma.rn.f32 %0, rc, nerr, rc;\n\t"
      "@!regular div.rn.f32 %0, 0f3f800000, d;\n\t"
      "}"
      : "=f"(r)
      : "f"(g));
  return r;
}

DEVI uint32_t bf16x2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(lo), "f"(hi));
  return r;
}
DEVI float bf16_round(float x) {
  float r;
  asm("{ .reg .b16 h; cvt.rn.bf16.f32 h, %1; cvt.f32.bf16 %0, h; }"
      : "=f"(r)
      : "f"(x));
  return r;
}
DEVI uint32_t no_neg_zero(uint32_t w) {
  // Independent 16-bit lanes: magnitude + 0x7fff has its sign bit set iff
  // magnitude is nonzero. Each lane is <= 0xfffe, so no carry crosses lanes.
  const uint32_t nonzero = (w & 0x7FFF7FFFu) + 0x7FFF7FFFu;
  return w & (nonzero | 0x7FFF7FFFu);
}
// two E4M3 (low / high half of w) -> F16x2
DEVI uint32_t e4m3_lo(uint32_t w) {
  uint32_t r;
  asm("{ .reg .b16 l, h; mov.b32 {l, h}, %1; cvt.rn.f16x2.e4m3x2 %0, l; }"
      : "=r"(r)
      : "r"(w));
  return r;
}
DEVI uint32_t e4m3_hi(uint32_t w) {
  uint32_t r;
  asm("{ .reg .b16 l, h; mov.b32 {l, h}, %1; cvt.rn.f16x2.e4m3x2 %0, h; }"
      : "=r"(r)
      : "r"(w));
  return r;
}
// FP32 pair -> two E4M3 bytes (satfinite, RN), exactly the default kernels' P
// quantization.
DEVI uint32_t p_fp8x2(float lo, float hi) {
  uint32_t r;
  asm("{ .reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, %2, %1; cvt.u32.u16 %0, "
      "t; }"
      : "=r"(r)
      : "f"(lo), "f"(hi));
  return r;
}

// Packed FP32 operations are independent IEEE RN operations per lane, without
// FTZ. Pair adjacent outputs, preserving every scalar chain and rounding point
// of the default kernels.
DEVI void fadd2(float& a0, float& a1, float b0,
                float b1) {  // a += b, per lane add.rn.f32
  asm("{ .reg .b64 x, y; mov.b64 x, {%0, %1}; mov.b64 y, {%2, %3}; "
      "add.rn.f32x2 x, x, y; mov.b64 {%0, %1}, x; }"
      : "+f"(a0), "+f"(a1)
      : "f"(b0), "f"(b1));
}
DEVI void ffma2s(float& a0, float& a1, float s, float b0,
                 float b1) {  // a = fma(s, b, a), per lane fma.rn.f32
  asm("{ .reg .b64 x, y, z; mov.b64 x, {%0, %1}; mov.b64 y, {%2, %2}; mov.b64 "
      "z, {%3, %4}; "
      "fma.rn.f32x2 x, y, z, x; mov.b64 {%0, %1}, x; }"
      : "+f"(a0), "+f"(a1)
      : "f"(s), "f"(b0), "f"(b1));
}
DEVI void fmul2s(float& a0, float& a1, float s) {
  asm("{ .reg .b64 x, y; mov.b64 x, {%0, %1}; mov.b64 y, {%2, %2}; "
      "mul.rn.f32x2 x, x, y; mov.b64 {%0, %1}, x; }"
      : "+f"(a0), "+f"(a1)
      : "f"(s));
}
DEVI void fsub2s(float& a0, float& a1, float s) {
  asm("{ .reg .b64 x, y; mov.b64 x, {%0, %1}; mov.b64 y, {%2, %2}; "
      "sub.rn.f32x2 x, x, y; mov.b64 {%0, %1}, x; }"
      : "+f"(a0), "+f"(a1)
      : "f"(s));
}
DEVI void hmma(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2,
               uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, "
      "{%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// One FP8 m16n8k32 k-step, computed as in the default kernels: the product from
// a zero accumulator in two F16 MMAs (low / high byte pairs of the k-step),
// then an FP32 add into the accumulator.
DEVI void fp8_mma(float (&acc)[4], const uint32_t (&a1)[4],
                  const uint32_t (&a2)[4], uint32_t b1lo, uint32_t b2lo,
                  uint32_t b1hi, uint32_t b2hi) {
  float t[4] = {0.f, 0.f, 0.f, 0.f};
  hmma(t, a1[0], a1[1], a1[2], a1[3], b1lo, b2lo);
  hmma(t, a2[0], a2[1], a2[2], a2[3], b1hi, b2hi);
  fadd2(acc[0], acc[1], t[0], t[1]);
  fadd2(acc[2], acc[3], t[2], t[3]);
}
// two n-tiles (ldmatrix registers 0, 1 and 2, 3) of one k-step: fp8_mma on
// each, the HMMAs interleaved
DEVI void fp8_mma2(float (&acc0)[4], float (&acc1)[4], const uint32_t (&a1)[4],
                   const uint32_t (&a2)[4], const uint32_t (&bf)[4]) {
  float t0[4] = {0.f, 0.f, 0.f, 0.f}, t1[4] = {0.f, 0.f, 0.f, 0.f};
  hmma(t0, a1[0], a1[1], a1[2], a1[3], e4m3_lo(bf[0]), e4m3_lo(bf[1]));
  hmma(t1, a1[0], a1[1], a1[2], a1[3], e4m3_lo(bf[2]), e4m3_lo(bf[3]));
  hmma(t0, a2[0], a2[1], a2[2], a2[3], e4m3_hi(bf[0]), e4m3_hi(bf[1]));
  hmma(t1, a2[0], a2[1], a2[2], a2[3], e4m3_hi(bf[2]), e4m3_hi(bf[3]));
  fadd2(acc0[0], acc0[1], t0[0], t0[1]);
  fadd2(acc0[2], acc0[3], t0[2], t0[3]);
  fadd2(acc1[0], acc1[1], t1[0], t1[1]);
  fadd2(acc1[2], acc1[3], t1[2], t1[3]);
}
DEVI void hmma_bf16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2,
                    uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, "
      "{%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEVI void ldsm4(uint32_t addr, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}

DEVI uint4 ld_cg_v4(const void* p) {
  uint4 r;
  asm volatile("ld.global.cg.v4.b32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p));
  return r;
}
DEVI void ld2_s32(const void* p0, const void* p1, int& a, int& b) {
  asm volatile("ld.global.b32 %0, [%2];\n\tld.global.b32 %1, [%3];"
               : "=r"(a), "=r"(b)
               : "l"(p0), "l"(p1));
}
DEVI void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src)
               : "memory");
}
DEVI void cp_async_arrive_noinc(uint32_t bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(bar)
               : "memory");
}
DEVI int ld_s32(const void* p) {
  int r;
  asm volatile("ld.global.b32 %0, [%1];" : "=r"(r) : "l"(p));
  return r;
}
DEVI uint32_t ld_cg(const void* p) {
  uint32_t r;
  asm volatile("ld.global.cg.b32 %0, [%1];" : "=r"(r) : "l"(p));
  return r;
}
DEVI uint2 ld_volatile_v2(const void* p) {
  uint2 r;
  asm volatile("ld.volatile.global.v2.u32 {%0,%1}, [%2];"
               : "=r"(r.x), "=r"(r.y)
               : "l"(p)
               : "memory");
  return r;
}
DEVI uint4 ld_volatile_v4(const void* p) {
  uint4 r;
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p)
               : "memory");
  return r;
}
DEVI uint32_t ld_volatile(const void* p) {
  uint32_t r;
  asm volatile("ld.volatile.global.u32 %0, [%1];"
               : "=r"(r)
               : "l"(p)
               : "memory");
  return r;
}
// Mailbox stores (pushes and re-arms) are relaxed.sys: peer GPUs store to the
// same words, and a weak store there would be a data race in the PTX ISA
// memory consistency model.
DEVI void st_relaxed_v4(uint64_t p, uint32_t a, uint32_t b, uint32_t c,
                        uint32_t d) {
  asm volatile("st.relaxed.sys.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(p),
               "r"(a), "r"(b), "r"(c), "r"(d)
               : "memory");
}
DEVI void st_relaxed_v2(uint64_t p, uint32_t a, uint32_t b) {
  asm volatile("st.relaxed.sys.global.v2.u32 [%0], {%1,%2};" ::"l"(p), "r"(a),
               "r"(b)
               : "memory");
}
DEVI void st_relaxed(uint64_t p, uint32_t a) {
  asm volatile("st.relaxed.sys.global.u32 [%0], %1;" ::"l"(p), "r"(a)
               : "memory");
}
// Mailbox reuse across calls (PTX ISA memory consistency model): a system-scope
// release before a thread's LSE pushes and acquire on the LSE polls, so the
// next call's LSE exchange orders each re-arm before the peers' next stores
// into that mailbox; and the merge CTAs' PDL wait, so their polls follow the
// earlier grids' re-arms. SDCP_UNORDERED_UNSAFE drops all three: that order is
// then not guaranteed by the PTX memory model.
DEVI void lse_release() {
#ifndef SDCP_UNORDERED_UNSAFE
  asm volatile("fence.acq_rel.sys;" ::: "memory");
#endif
}
DEVI uint32_t ld_lse(const void* p) {
#ifdef SDCP_UNORDERED_UNSAFE
  return ld_volatile(p);
#else
  uint32_t r;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
               : "=r"(r)
               : "l"(p)
               : "memory");
  return r;
#endif
}
DEVI void st_shared_v4(uint32_t a, uint32_t x, uint32_t y, uint32_t z,
                       uint32_t w) {
  asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" ::"r"(a), "r"(x), "r"(y),
               "r"(z), "r"(w)
               : "memory");
}
DEVI uint4 ld_shared_v4(uint32_t a) {
  uint4 r;
  asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "r"(a));
  return r;
}
// Merge-warp completion masks: release / acquire at CTA scope, so a re-arm is
// ordered after the polls that read its chunk complete.
DEVI void st_release_shared(uint32_t a, uint32_t v) {
  asm volatile("st.release.cta.shared.u32 [%0], %1;" ::"r"(a), "r"(v)
               : "memory");
}
DEVI uint32_t ld_acquire_shared(uint32_t a) {
  uint32_t r;
  asm volatile("ld.acquire.cta.shared.u32 %0, [%1];"
               : "=r"(r)
               : "r"(a)
               : "memory");
  return r;
}
DEVI uint2 ld_shared_v2(uint32_t a) {
  uint2 r;
  asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
               : "=r"(r.x), "=r"(r.y)
               : "r"(a));
  return r;
}
DEVI uint32_t ld_shared(uint32_t a) {
  uint32_t r;
  asm volatile("ld.shared.b32 %0, [%1];" : "=r"(r) : "r"(a));
  return r;
}

// mbarriers / cluster
DEVI void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count)
               : "memory");
}
DEVI void fence_mbar_init() {
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile(
      "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar),
      "r"(bytes)
      : "memory");
}
DEVI void mbar_wait(
    uint32_t bar,
    uint32_t phase) {  // data from other CTAs of the cluster (st.async)
  asm volatile(
      "{\n\t.reg .pred p;\n\tWAIT_%=:\n\t"
      "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], "
      "%1;\n\t"
      "@!p bra WAIT_%=;\n\t}" ::"r"(bar),
      "r"(phase)
      : "memory");
}
DEVI void mbar_wait_cta(uint32_t bar,
                        uint32_t phase) {  // this CTA's bulk copies
  asm volatile(
      "{\n\t.reg .pred p;\n\tWAIT_%=:\n\t"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t"
      "@!p bra WAIT_%=;\n\t}" ::"r"(bar),
      "r"(phase)
      : "memory");
}
DEVI void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes,
                   uint32_t bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], "
      "[%1], %2, [%3];" ::"r"(dst),
      "l"(src), "r"(bytes), "r"(bar)
      : "memory");
}
DEVI uint32_t mapa(uint32_t addr, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
               : "=r"(r)
               : "r"(addr), "r"(rank));
  return r;
}
DEVI void st_async_v4(uint32_t raddr, uint32_t rbar, uint32_t a, uint32_t b,
                      uint32_t c, uint32_t d) {
  asm volatile(
      "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], "
      "{%2,%3,%4,%5}, [%1];" ::"r"(raddr),
      "r"(rbar), "r"(a), "r"(b), "r"(c), "r"(d)
      : "memory");
}
DEVI void st_async_v2(uint32_t raddr, uint32_t rbar, uint32_t a, uint32_t b) {
  asm volatile(
      "st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], "
      "{%2,%3}, [%1];" ::"r"(raddr),
      "r"(rbar), "r"(a), "r"(b)
      : "memory");
}
DEVI void st_async_v4_if(bool pred, uint32_t raddr, uint32_t rbar, uint32_t a,
                         uint32_t b, uint32_t c, uint32_t d) {
  asm volatile(
      "{ .reg .pred q; setp.ne.u32 q, %6, 0; @q "
      "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 "
      "[%0], {%2,%3,%4,%5}, [%1]; }" ::"r"(raddr),
      "r"(rbar), "r"(a), "r"(b), "r"(c), "r"(d), "r"((uint32_t)pred)
      : "memory");
}
DEVI void st_cluster_v2(uint32_t raddr, uint32_t a, uint32_t b) {
  asm volatile("st.shared::cluster.v2.b32 [%0], {%1,%2};" ::"r"(raddr), "r"(a),
               "r"(b)
               : "memory");
}
DEVI void cluster_arrive() {
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
}
DEVI void cluster_arrive_relaxed() {
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
}
DEVI void cluster_wait() {
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}
DEVI void named_sync(int id, int count) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(count) : "memory");
}
DEVI void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
DEVI void pdl_launch() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
DEVI void merge_pdl_wait() {
#ifndef SDCP_UNORDERED_UNSAFE
  pdl_wait();
#endif
}

DEVI float shfl_xor(float v, int m) {
  return __shfl_xor_sync(0xffffffffu, v, m);
}
DEVI float shfl(float v, int l) { return __shfl_sync(0xffffffffu, v, l); }

// chunk c of split j over n keys split `per` per split: (first key, count >= 0)
DEVI void split_chunk(int n, int per, int j, int c, int& base, int& count) {
  // An empty range's base may exceed n: all callers guard index loads by count.
  // Nonempty ranges keep the same base and count, without clamping the base
  // first.
  base = j * per + c * CHUNK;
  count = max(min(min(n - j * per, per) - c * CHUNK, CHUNK), 0);
}

// ---------------------------------------------------------------------------------------------------------------
// attention CTA
// ---------------------------------------------------------------------------------------------------------------
// P exchange: hh=0 lanes send sixteen consecutive FP8 keys, combining their
// hh=1 partner's pairs. Single-chunk groups whose first key is past the count
// are +0; the receiver fills those groups where PV reads.
DEVI int p_lanes(int jc) { return (jc + 15) / 16; }
DEVI uint32_t vslot_addr(uint32_t sbase, int j, int s,
                         int i) {  // V rows of split j (this CTA's columns)
  return j == s ? sbase + OFF_K + i * KPITCH + s * COLS
                : sbase + OFF_V +
                      (((j - s + SPLIT) % SPLIT) - 1) * CHUNK * VPITCH +
                      i * VPITCH;
}

// Inbox float offset of the 4 columns 4 (2 l + e) .. + 3 of inbox row `row`:
// the slot of (l, e) is 16 e + (l ^ 4 (row & 1)). The merge (thread l reads
// slots l and 16 + l of one row) and the PV stores (rows g and g + 1 side by
// side) are then both conflict-free.
DEVI int inbox_off(int row, int l, int e) {
  return row * IPITCH + 4 * (16 * e + (l ^ (4 * (row & 1))));
}

DEVI void rearm_q(const uint8_t* qrows, int s,
                  int tid) {  // this CTA's quarter of the tile's q mailbox rows
  constexpr int PART = 32 * (ROW / 16) / SPLIT;
  if (tid < PART) {
    const int f = s * PART + tid;
    st_relaxed_v4(
        (uint64_t)(qrows + (f / (ROW / 16)) * ROW + (f % (ROW / 16)) * 16),
        Q_SENT_WORD, Q_SENT_WORD, Q_SENT_WORD, Q_SENT_WORD);
  }
}

// Per-head split statistics (one warp, lane = head) from the final chunk's
// exchanged (m, l) of the 4 splits: the split weights, 1 / total and the LSE
// pushed, into hst[head] = (w0, w1, w2, w3, inverse, value).
DEVI void head_stats(const Params& p, uint8_t* smem, int h, bool has) {
  float* hst = reinterpret_cast<float*>(smem + OFF_HST);
  const float NEG_INF = u2f(0xFF800000u);
  float mj[SPLIT], lj[SPLIT];
#pragma unroll
  for (int j = 0; j < SPLIT; ++j) {
    const float* st = reinterpret_cast<const float*>(
        smem + OFF_P + (j * 32 + h) * PPITCH + P_STATS);
    mj[j] = has ? st[0] : NEG_INF;
    lj[j] = has ? st[1] : 0.f;
  }
  float top = mj[0];
#pragma unroll
  for (int j = 1; j < SPLIT; ++j) top = bmax(top, mj[j]);
  float total = 0.f, w[SPLIT];
#pragma unroll
  for (int j = 0; j < SPLIT; ++j) {
    w[j] = mj[j] != NEG_INF ? ex2(fsub(mj[j], top)) : 0.f;
    total = ffma(lj[j], w[j], total);
  }
  float lse2 = NEG_INF, inverse = 0.f;
  if (total > 0.f) {
    lse2 = fadd(fadd(top, u2f(NEG_LOG2_448)), log2_base(total));
    inverse = __fdiv_rn(p.out_scale, total);
  }
  float value = lse2;
  if (value != value || fabsf(value) >= u2f(0x7F61B1E6u))
    value = u2f(EMPTY_BITS);
  *reinterpret_cast<float4*>(hst + h * 8) = make_float4(w[0], w[1], w[2], w[3]);
  *reinterpret_cast<float2*>(hst + h * 8 + 4) = make_float2(inverse, value);
}

DEVI void attention(const Params& p, uint8_t* smem, int cta) {
  const int tid = threadIdx.x, lane = tid & 31;
  const int warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int g = lane >> 2, qd = lane & 3;
  const int b = cta / (TILES * SPLIT), ht = (cta / SPLIT) % TILES,
            s = cta % SPLIT;
  const uint32_t sbase = smem_addr(smem);
  const uint32_t kvbar = sbase + OFF_BAR, pbar = sbase + OFF_BAR + 8,
                 abar = sbase + OFF_BAR + 16;
  const uint32_t qbar = sbase + OFF_BAR + 32;  // the q rows' FP8 copies
  const uint32_t peerbar =
      sbase + OFF_BAR +
      40;  // the owners' mailbox addresses (needed at the push only)
  const uint32_t hbar =
      sbase + OFF_BAR +
      24;  // single-chunk rows: warp 15's split statistics in hst
  const int r0 =
      (cta % ACL) & ~(SPLIT - 1);  // cluster rank of this group's split 0
  long long* speers = reinterpret_cast<long long*>(smem + OFF_PEERS);
  if (tid == 0) {
    mbar_init(kvbar,
              THREADS);  // one cp.async arrive (noinc) per thread per chunk
    mbar_init(pbar,
              SPLIT);  // warps 12 + j: split j's expected P bytes, every chunk
    mbar_init(
        abar,
        SPLIT);  // multi-chunk rows: the group's CTAs done reading a chunk's P
    mbar_init(qbar, THREADS);
    mbar_init(peerbar, DCP);
    mbar_init(hbar, 32);
    fence_mbar_init();
  }
  const uint8_t* qrows =
      p.q + ((size_t)(p.parity * CAP + b) * QH + ht * 32) * ROW;
  constexpr int QN = 32 * (ROW / 16);  // 16-byte chunks of the tile's q rows
  constexpr int QK = (QN + THREADS - 1) / THREADS;
  __syncthreads();  // qbar initialized
  // the owners' mailbox addresses, needed only at the push: on their own
  // barrier
  if (tid < DCP) {
    cp_async16(sbase + OFF_PEERS + tid * 16,
               tid < DCP / 2
                   ? (const void*)(p.peers + 2 * tid)
                   : (const void*)(p.lse_peers + 2 * (tid - DCP / 2)));
    cp_async_arrive_noinc(peerbar);
  }
  cluster_arrive_relaxed();  // barriers armed: matched by the wait before the
                             // first P exchange
  pdl_wait();
  // q rows -> FP8 at OFF_Q (row pitch QSP), issued after the PDL wait: the q
  // mailbox is written by every rank and is complete only once the preceding
  // grid is. The QK warps convert their own A fragments into registers (no F16
  // copy of q in shared memory).
#pragma unroll
  for (int k = 0; k < QK; ++k) {
    const int i = tid + k * THREADS;
    if (i < QN)
      cp_async16(sbase + OFF_Q + (i / (ROW / 16)) * QSP + (i % (ROW / 16)) * 16,
                 qrows + (i / (ROW / 16)) * ROW + (i % (ROW / 16)) * 16);
  }
  cp_async_arrive_noinc(qbar);
  // Release the dependent grid; its griddepcontrol.wait still waits for this
  // whole grid.
  pdl_launch();
  // QK warps (< 12): tile t, chain ch (FP8 k-steps ch + 3 k), n-tile parity np.
  // Their six k-steps' A fragments are kept in registers as F16 (qa1: bytes 4i
  // + {0,1} of the k-step, HMMA 1; qa2: 4i + {2,3}, HMMA 2), converted from one
  // FP8 ldmatrix per k-step (the FP8 m16n8k32 A fragment).
  const int qk_t = warp / 6, qk_ch = (warp % 6) >> 1;
  uint32_t qa1[6][4], qa2[6][4];
  auto load_q = [&]() {
    const int arow = lane % 8 + 8 * ((lane / 8) % 2);
    const uint32_t qa = sbase + OFF_Q + (16 * qk_t + arow) * QSP +
                        16 * (lane / 16) + 32 * qk_ch;
#pragma unroll
    for (int k = 0; k < 6; ++k) {
      uint32_t f[4];
      ldsm4(qa + 96 * k, f);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        qa1[k][i] = e4m3_lo(f[i]);
        qa2[k][i] = e4m3_hi(f[i]);
      }
    }
  };
  int n, rv;  // rv: speculative rows[b][tid], loaded together with the count
  ld2_s32(p.valid + b, p.rows + b * TOPK + tid, n, rv);
  // The QK warps convert their A fragments while the count / rows loads are in
  // flight.
  mbar_wait_cta(qbar, 0);
  if (warp < 12) load_q();
  n = __shfl_sync(0xffffffffu, max(min(n, TOPK), 0), 0);
  const int per = (n + SPLIT - 1) / SPLIT;
  const int chunks = (per + CHUNK - 1) / CHUNK;
  // Prefetch this split's KV rows while the row indices are still being
  // redistributed for cp.async. Only the single-chunk path uses the speculative
  // rows[tid] indices.
  if (chunks == 1 && tid >= s * per && tid < min(n, (s + 1) * per)) {
    const uint8_t* row = p.kv + (int64_t)rv * ROW;
#pragma unroll
    for (int line = 0; line < 5; ++line)
      asm volatile("prefetch.global.L2 [%0];" ::"l"(row + 128 * line)
                   : "memory");
  }
  float m_run = u2f(0xFF800000u), l_run = 0.f;  // the softmax threads' head
  // The chunk body has two compile-time QK schedules: register-resident and
  // unrolled for single-chunk rows, compact and rolled for multichunk rows.
  // Both keep each score's six-step FADD chain and FP8 product grouping.
  auto chunk = [&](const int c, auto multichunk) {
    constexpr bool MULTI = decltype(multichunk)::value;
    if (c > 0) __syncthreads();  // this CTA done with the previous chunk's KV
    int cb_, cnt_s;
    split_chunk(n, per, s, c, cb_, cnt_s);
    // this chunk's flat rows -> srow[split][i]
    int* srow = reinterpret_cast<int*>(smem + OFF_SROW);
    if (chunks ==
        1) {  // every key index < 4 * 64 <= THREADS: the speculative rows[tid]
      if (tid < n) {
        // There are exactly four ranges; avoid a runtime integer division by
        // per.
        const int j =
            int(tid >= per) + int(tid >= 2 * per) + int(tid >= 3 * per);
        srow[j * CHUNK + tid - j * per] = rv;
      }
    } else if (tid < SPLIT * CHUNK) {
      const int j = tid / CHUNK, i = tid % CHUNK;
      int jb, jc;
      split_chunk(n, per, j, c, jb, jc);
      if (i < jc) srow[tid] = ld_s32(p.rows + b * TOPK + jb + i);
    }
    __syncthreads();
    // Other-split V XORs row bits 2:3 into 16-byte slot bits 1:2. PV undoes it
    // below, reducing its shared-load conflicts: each PV lane reads four rows
    // with the same row bits 2:3. This split's rows (576 B) and the other
    // splits' 128 columns of this CTA: 16-byte copies, consecutive threads on
    // consecutive chunks of a row. Every row index is read first (the copies'
    // memory clobber would otherwise order each shared load after the previous
    // copy).
    {
      constexpr int OWN = (CHUNK * (ROW / 16) + THREADS - 1) /
                          THREADS;  // own-split copies per thread (<= 5)
      int own_row[OWN], oth_row[SPLIT - 1], oth_cnt[SPLIT - 1];
#pragma unroll
      for (int k = 0; k < OWN; ++k) {
        const int key = (tid + k * THREADS) / (ROW / 16);
        own_row[k] = key < cnt_s ? srow[s * CHUNK + key] : 0;
      }
#pragma unroll
      for (int o = 1; o < SPLIT; ++o) {  // jc <= 64: one 16-byte copy per
                                         // thread at most (key tid / 8)
        const int j = (s + o) % SPLIT;
        int jb;
        split_chunk(n, per, j, c, jb, oth_cnt[o - 1]);
        oth_row[o - 1] =
            (tid >> 3) < oth_cnt[o - 1] ? srow[j * CHUNK + (tid >> 3)] : 0;
      }
#pragma unroll
      for (int k = 0; k < OWN; ++k) {
        const int f = tid + k * THREADS, key = f / (ROW / 16),
                  part = f - key * (ROW / 16);
        if (key < cnt_s)
          cp_async16(sbase + OFF_K + key * KPITCH + part * 16,
                     p.kv + (int64_t)own_row[k] * ROW + part * 16);
      }
#pragma unroll
      for (int o = 1; o < SPLIT; ++o) {
        const int key = tid >> 3, part = tid & 7;
        if (key < oth_cnt[o - 1])
          cp_async16(
              sbase + OFF_V + (o - 1) * CHUNK * VPITCH + key * VPITCH +
                  ((part ^ ((key >> 2 & 3) << 1)) * 16),
              p.kv + (int64_t)oth_row[o - 1] * ROW + s * COLS + part * 16);
      }
    }
    cp_async_arrive_noinc(kvbar);
    // V past the count up to its 32-key step: zero (P is zero there)
    if (tid < SPLIT * CHUNK) {
      const int j = tid / CHUNK, i = tid % CHUNK;
      int jb, jc;
      split_chunk(n, per, j, c, jb, jc);
      if (i >= jc && i < ((jc + 31) & ~31)) {
        const uint32_t dst = vslot_addr(sbase, j, s, i);
#pragma unroll
        for (int k = 0; k < COLS / 16; ++k)
          st_shared_v4(dst + 16 * (k ^ (j == s ? 0 : ((i >> 2 & 3) << 1))), 0,
                       0, 0, 0);
      }
    }
    if (c == 0) {
      cluster_wait();  // every CTA of the cluster armed its barriers
    }
    mbar_wait_cta(kvbar, c & 1);
    // ---- QK (warps < 12: tile t, chain ch = FP8 k-steps ch + 3 k, n-tiles np
    // + 2 nn) -> partial scores ----
    if (warp < 12) {
      // Alternate n-tile parity by warp group to balance the five-tile case.
      const int qk_np = (warp ^ (warp >> 2)) & 1;
      float sc[4][4] = {};
      if constexpr (MULTI) {
        // The rare multichunk path keeps a rolled k loop and loads Q at each
        // step. Each score preserves the six FADDs and the two-HMMA FP8 product
        // order.
        const int arow = lane % 8 + 8 * ((lane / 8) % 2);
        const uint32_t qa = sbase + OFF_Q + (16 * qk_t + arow) * QSP +
                            16 * (lane / 16) + 32 * qk_ch;
        const uint32_t kb =
            sbase + OFF_K +
            (8 * (qk_np + 2 * (lane / 16)) + lane % 8) * KPITCH +
            16 * ((lane / 8) % 2);
#pragma unroll 1
        for (int k = 0; k < 6; ++k) {
          uint32_t f[4], a1[4], a2[4], bf[4];
          ldsm4(qa + 96 * k, f);
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            a1[i] = e4m3_lo(f[i]);
            a2[i] = e4m3_hi(f[i]);
          }
          ldsm4(kb + 32 * (qk_ch + 3 * k), bf);
          fp8_mma2(sc[0], sc[1], a1, a2, bf);
          if (8 * (qk_np + 4) < cnt_s) {
            ldsm4(kb + 32 * KPITCH + 32 * (qk_ch + 3 * k), bf);
            fp8_mma2(sc[2], sc[3], a1, a2, bf);
          }
        }
      } else {
        const uint32_t kb =
            sbase + OFF_K +
            (8 * (qk_np + 2 * (lane / 16)) + lane % 8) * KPITCH +
            16 * ((lane / 8) % 2);
        // Each tile's FADD chain runs over its k-steps in order; tiles are
        // independent, each in its own loop. A: n-tiles np and np + 2, always
        // (np + 2 past the keys only for splits of <= 16 / 24 keys: its scores
        // are never read).
#pragma unroll
        for (int k = 0; k < 6; ++k) {
          uint32_t bf[4];
          ldsm4(kb + 32 * (qk_ch + 3 * k), bf);
          fp8_mma2(sc[0], sc[1], qa1[k], qa2[k], bf);
        }
        // B / C: n-tiles np + 4 and np + 6 (33..48 keys: B only)
        if (8 * (qk_np + 4) < cnt_s) {
#pragma unroll
          for (int k = 0; k < 6; ++k) {
            uint32_t bf[4];
            ldsm4(kb + 32 * KPITCH + 32 * (qk_ch + 3 * k), bf);
            fp8_mma(sc[2], qa1[k], qa2[k], e4m3_lo(bf[0]), e4m3_lo(bf[1]),
                    e4m3_hi(bf[0]), e4m3_hi(bf[1]));
          }
          if (8 * (qk_np + 6) < cnt_s) {
            // Fourth n-tile is rare at DCP16 (over 48 keys per split).
            // Reloading Q here keeps this branch compact and leaves each
            // score's product and addition order unchanged.
            const int arow = lane % 8 + 8 * ((lane / 8) % 2);
            const uint32_t qa = sbase + OFF_Q + (16 * qk_t + arow) * QSP +
                                16 * (lane / 16) + 32 * qk_ch;
#pragma unroll 1
            for (int k = 0; k < 6; ++k) {
              uint32_t bf[4], f[4], a1[4], a2[4];
              ldsm4(qa + 96 * k, f);
#pragma unroll
              for (int i = 0; i < 4; ++i) {
                a1[i] = e4m3_lo(f[i]);
                a2[i] = e4m3_hi(f[i]);
              }
              ldsm4(kb + 32 * KPITCH + 32 * (qk_ch + 3 * k), bf);
              fp8_mma(sc[3], a1, a2, e4m3_lo(bf[2]), e4m3_lo(bf[3]),
                      e4m3_hi(bf[2]), e4m3_hi(bf[3]));
            }
          }
        }
      }
      float* sp = reinterpret_cast<float*>(smem + OFF_S) + qk_ch * 32 * SPITCH;
#pragma unroll
      for (int nn = 0; nn < 4; ++nn) {
        const int nt = qk_np + 2 * nn;
        if (8 * nt < cnt_s) {
          const int key = 8 * nt + 2 * qd;
          const int h0 = 16 * qk_t + g;
          *reinterpret_cast<float2*>(sp + h0 * SPITCH + key) =
              make_float2(sc[nn][0], sc[nn][1]);
          *reinterpret_cast<float2*>(sp + (h0 + 8) * SPITCH + key) =
              make_float2(sc[nn][2], sc[nn][3]);
        }
      }
    } else {
      // warps 12 + j (idle during QK): split j's P. Single-chunk rows: the +0
      // words no lane sends (all keys past the count) but PV reads (below the
      // split's 32-key span), then the bytes that will arrive (statistics + the
      // sending lanes). Multichunk rows send every lane.
      const int j = warp - 12;
      int jb, jc;
      split_chunk(n, per, j, c, jb, jc);
      if constexpr (!MULTI) {
        const uint32_t prow = sbase + OFF_P + (j * 32 + lane) * PPITCH;
#pragma unroll
        for (int seg = 1; seg < 4; ++seg)
          if (16 * seg >= jc && 16 * seg < ((jc + 31) & ~31))
            st_shared_v4(prow + 16 * seg, 0, 0, 0, 0);
      }
      if (lane == 0)
        mbar_expect_tx(pbar, 32 * 16 * (1 + (MULTI ? 4 : p_lanes(jc))));
    }
    __syncthreads();
    // ---- softmax (warps 0..7): head h = 4 w + lane / 8; lane % 8 = (ks, bb,
    // hh) ----
    if (warp < 8) {
      const int h = warp * 4 + (lane >> 3), sub = lane & 7;
      const int hh = sub & 1, bb = (sub >> 1) & 1, kst = sub >> 2;
      const float* sp = reinterpret_cast<const float*>(smem + OFF_S);
      const float NEG_INF = u2f(0xFF800000u);
      float v[8];
      float mx = NEG_INF;
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const int key = 32 * kst + 16 * bb + 4 * kk + 2 * hh;
        float2 c0 = make_float2(0.f, 0.f), c1 = c0, c2 = c0;
        if (key < cnt_s) {
          c0 = *reinterpret_cast<const float2*>(sp + h * SPITCH + key);
          c1 = *reinterpret_cast<const float2*>(sp + 32 * SPITCH + h * SPITCH +
                                                key);
          c2 = *reinterpret_cast<const float2*>(sp + 64 * SPITCH + h * SPITCH +
                                                key);
        }
        float s0 = c0.x, s1 = c0.y;
        fadd2(s0, s1, c1.x, c1.y);
        fadd2(s0, s1, c2.x, c2.y);
        fmul2s(s0, s1, p.scale_log2);
        v[2 * kk] = key < cnt_s ? s0 : NEG_INF;
        v[2 * kk + 1] = key + 1 < cnt_s ? s1 : NEG_INF;
        mx = fmaxf(mx, fmaxf(v[2 * kk], v[2 * kk + 1]));
      }
      mx = fmaxf(mx, shfl_xor(mx, 1));
      mx = fmaxf(mx, shfl_xor(mx, 2));
      mx = fmaxf(mx, shfl_xor(mx, 4));
      const float m_new = bmax(m_run, mx);
      const float alpha = m_run != NEG_INF ? ex2(fsub(m_run, m_new)) : 1.f;
      const float bias = fadd(m_new, u2f(NEG_LOG2_448));
      float pr[8];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float a = v[2 * i], b = v[2 * i + 1];
        fsub2s(a, b, bias);
        pr[2 * i] = v[2 * i] != NEG_INF ? ex2(a) : 0.f;
        pr[2 * i + 1] = v[2 * i + 1] != NEG_INF ? ex2(b) : 0.f;
      }
      // pair sums (a quarter's two keys), the n-tile tree with the hh partner,
      // then the n-tiles in order
      const float A0 = fadd(pr[0], pr[1]),
                  C0 = fadd(pr[2], pr[3]);  // n-tile 2 (2 kst + bb), kk 0, 1
      const float A1 = fadd(pr[4], pr[5]),
                  C1 =
                      fadd(pr[6], pr[7]);  // n-tile 2 (2 kst + bb) + 1, kk 2, 3
      const float T0 =
          fadd(fadd(A0, shfl_xor(A0, 1)), fadd(C0, shfl_xor(C0, 1)));
      const float T1 =
          fadd(fadd(A1, shfl_xor(A1, 1)), fadd(C1, shfl_xor(C1, 1)));
      const int hb = lane & ~7;
      float total = fadd(shfl(T0, hb), shfl(T1, hb));
      total = fadd(total, shfl(T0, hb + 2));
      total = fadd(total, shfl(T1, hb + 2));
      total = fadd(total, shfl(T0, hb + 4));
      total = fadd(total, shfl(T1, hb + 4));
      total = fadd(total, shfl(T0, hb + 6));
      total = fadd(total, shfl(T1, hb + 6));
      l_run = ffma(l_run, alpha, total);
      m_run = m_new;
      // P in natural key order, starting at key 32*kst + 16*bb, in every CTA of
      // the group. Each hh=0 lane assembles sixteen consecutive E4M3 keys using
      // its hh=1 partner.
      uint32_t pw[4];
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const uint32_t pair = p_fp8x2(pr[2 * kk], pr[2 * kk + 1]);
        pw[kk] = pair | (__shfl_xor_sync(0xffffffffu, pair, 1) << 16);
      }
      const uint32_t w0 = pw[0], w1 = pw[1], w2 = pw[2], w3 = pw[3];
      const uint32_t pdst =
          sbase + OFF_P + (s * 32 + h) * PPITCH + 32 * kst + 16 * bb;
      const uint32_t stdst = sbase + OFF_P + (s * 32 + h) * PPITCH + P_STATS;
      // Statistics: single-chunk rows up to 50 keys send them from idle lane 7
      // in the same st.async instruction as P; other cases send them from lane
      // 0. Warp-uniform.
      const bool fold = !MULTI && cnt_s <= 50;
      const bool lane_st = fold && sub == 7;
      const uint32_t sdst = lane_st ? stdst : pdst;
      const uint32_t v0 = lane_st ? f2u(m_new) : w0,
                     v1 = lane_st ? f2u(l_run) : w1;
      const uint32_t v2 = lane_st ? f2u(alpha) : w2, v3 = lane_st ? 0u : w3;
      if (c > 0)
        mbar_wait(
            abar,
            (c - 1) &
                1);  // every CTA of the group done reading chunk c - 1's P
#pragma unroll
      for (int r = 0; r < SPLIT; ++r) {
        const uint32_t rb = mapa(pbar, r0 + r);
        st_async_v4_if(
            (hh == 0 && (MULTI || 32 * kst + 16 * bb < cnt_s)) || lane_st,
            mapa(sdst, r0 + r), rb, v0, v1, v2, v3);
        if (!fold && sub == 0)
          st_async_v4(mapa(stdst, r0 + r), rb, f2u(m_new), f2u(l_run),
                      f2u(alpha), 0u);
      }
    }
    // release for the single-chunk LSE pushes (warps 8, 9; qd 0; split 0)
    if (!MULTI && s == 0 && (warp >> 1) == 4 && qd == 0) lse_release();
    mbar_wait(pbar, c & 1);
    // every CTA of the group sent chunk 0's P, so it finished QK and read its q
    // rows: re-arm this CTA's quarter
    if (c == 0) rearm_q(qrows, s, tid);
    // the final chunk's split statistics: warp 0 computes the merge weights
    // while the other warps start PV
    if (MULTI && warp == 0 && c + 1 == chunks) head_stats(p, smem, lane, true);
    if (!MULTI &&
        warp == 15) {  // (pair 1: waits for its pair-0 partner after PV anyway)
      head_stats(p, smem, lane, true);
      asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(hbar)
                   : "memory");
    }
    if constexpr (!MULTI) {
      // ---- PV (single chunk): warp = (pair pp, 32 columns cb, m-tile t),
      // splits 2 pp and 2 pp + 1 ----
      const int pp = warp >> 3, pcb = (warp >> 1) & 3, pt = warp & 1;
      float acc[2][4][4];  // [split of the pair][jn][2 r + e]: column 32 cb + 8
                           // qd + 4 e + jn of head 16 t + g + 8 r
#pragma unroll
      for (int sp = 0; sp < 2; ++sp) {
        const int pv_j = 2 * pp + sp;
#pragma unroll
        for (int jn = 0; jn < 4; ++jn)
#pragma unroll
          for (int e = 0; e < 4; ++e) acc[sp][jn][e] = 0.f;
        int jb, jc;
        split_chunk(n, per, pv_j, c, jb, jc);
        const int pspan = (jc + 31) & ~31;
        const uint32_t vbase = vslot_addr(sbase, pv_j, s, 0) +
                               ((32 * pcb + 4 * g) ^ (pv_j == s ? 0 : 32 * qd));
        const int vpitch = pv_j == s ? KPITCH : VPITCH;
        const int arow = lane % 8 + 8 * ((lane / 8) % 2);
        const uint32_t pa = sbase + OFF_P +
                            (pv_j * 32 + 16 * pt + arow) * PPITCH +
                            16 * (lane / 16);
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          if (ks == 1 && jc > 32 &&
              jc <= 34) {  // keys 32, 33 only: one HMMA per n-tile (see the
                           // inbox path)
            const uint32_t w0 = ld_shared(vbase + (32 + 4 * qd) * vpitch),
                           w1 = ld_shared(vbase + (33 + 4 * qd) * vpitch);
            const uint32_t lo01 = __byte_perm(w0, w1, 0x5140),
                           hi01 = __byte_perm(w0, w1, 0x7362);
            const uint32_t bb[4] = {e4m3_lo(lo01), e4m3_hi(lo01), e4m3_lo(hi01),
                                    e4m3_hi(hi01)};
            uint32_t a1[4], pf[4];
            ldsm4(pa + 32, pf);
#pragma unroll
            for (int i = 0; i < 4; ++i) a1[i] = e4m3_lo(pf[i]);
#pragma unroll
            for (int jn = 0; jn < 4; ++jn) {
              float tt[4] = {0.f, 0.f, 0.f, 0.f};
              hmma(tt, a1[0], a1[1], a1[2], a1[3], bb[jn], 0u);
#pragma unroll
              for (int e = 0; e < 2; ++e)
                fadd2(acc[sp][jn][2 * e], acc[sp][jn][2 * e + 1], tt[2 * e],
                      tt[2 * e + 1]);
            }
          } else if (32 * ks < pspan) {
            uint32_t b1[2][4], b2[2][4];
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
              uint32_t w[4];
#pragma unroll
              for (int i = 0; i < 4; ++i)
                w[i] = ld_shared(vbase +
                                 (32 * ks + 16 * hf + 4 * qd + i) * vpitch);
              const uint32_t lo01 = __byte_perm(w[0], w[1], 0x5140),
                             hi01 = __byte_perm(w[0], w[1], 0x7362);
              const uint32_t lo23 = __byte_perm(w[2], w[3], 0x5140),
                             hi23 = __byte_perm(w[2], w[3], 0x7362);
              b1[hf][0] = e4m3_lo(lo01);
              b1[hf][1] = e4m3_hi(lo01);
              b1[hf][2] = e4m3_lo(hi01);
              b1[hf][3] = e4m3_hi(hi01);
              b2[hf][0] = e4m3_lo(lo23);
              b2[hf][1] = e4m3_hi(lo23);
              b2[hf][2] = e4m3_lo(hi23);
              b2[hf][3] = e4m3_hi(hi23);
            }
            uint32_t a1[4], a2[4], pf[4];
            ldsm4(pa + ks * 32, pf);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              a1[i] = e4m3_lo(pf[i]);
              a2[i] = e4m3_hi(pf[i]);
            }
#pragma unroll
            for (int jn = 0; jn < 4; ++jn)
              fp8_mma(acc[sp][jn], a1, a2, b1[0][jn], b1[1][jn], b2[0][jn],
                      b2[1][jn]);
          }
        }
      }
      mbar_wait_cta(hbar, 0);  // warp 15's split statistics
      const float* hst = reinterpret_cast<const float*>(smem + OFF_HST);
      // handoff: pair (cb, t) slot, 16 floats per lane as four 16-byte words
      // [k][lane]
      const uint32_t xa =
          sbase + OFF_IN + ((pcb * 2 + pt) * 4 * 32 + lane) * 16;
      float mg[4][4];  // [jn][2 r + e]
      if (pp == 0) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          const float2 w01 =
              *reinterpret_cast<const float2*>(hst + (16 * pt + g + 8 * r) * 8);
#pragma unroll
          for (int jn = 0; jn < 4; ++jn) {
            mg[jn][2 * r] = 0.f;
            mg[jn][2 * r + 1] = 0.f;
            ffma2s(mg[jn][2 * r], mg[jn][2 * r + 1], w01.x, acc[0][jn][2 * r],
                   acc[0][jn][2 * r + 1]);
            ffma2s(mg[jn][2 * r], mg[jn][2 * r + 1], w01.y, acc[1][jn][2 * r],
                   acc[1][jn][2 * r + 1]);
          }
        }
#pragma unroll
        for (int jn = 0; jn < 4; ++jn)
          st_shared_v4(xa + jn * 32 * 16, f2u(mg[jn][0]), f2u(mg[jn][1]),
                       f2u(mg[jn][2]), f2u(mg[jn][3]));
        asm volatile("bar.arrive %0, 64;" ::"r"(1 + pcb * 2 + pt) : "memory");
      } else {
        float2 w23[2], iv[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          w23[r] = *reinterpret_cast<const float2*>(
              hst + (16 * pt + g + 8 * r) * 8 + 2);
          iv[r] = *reinterpret_cast<const float2*>(
              hst + (16 * pt + g + 8 * r) * 8 + 4);
        }
        named_sync(1 + pcb * 2 + pt, 64);
#pragma unroll
        for (int jn = 0; jn < 4; ++jn) {
          const uint4 v = ld_shared_v4(xa + jn * 32 * 16);
          mg[jn][0] = u2f(v.x);
          mg[jn][1] = u2f(v.y);
          mg[jn][2] = u2f(v.z);
          mg[jn][3] = u2f(v.w);
        }
        uint32_t push_cta;
        asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(push_cta));
        const int pht = (push_cta / SPLIT) % TILES;
        mbar_wait_cta(peerbar, 0);
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          const int h = 16 * pt + g + 8 * r;
#pragma unroll
          for (int jn = 0; jn < 4; ++jn) {
            ffma2s(mg[jn][2 * r], mg[jn][2 * r + 1], w23[r].x,
                   acc[0][jn][2 * r], acc[0][jn][2 * r + 1]);
            ffma2s(mg[jn][2 * r], mg[jn][2 * r + 1], w23[r].y,
                   acc[1][jn][2 * r], acc[1][jn][2 * r + 1]);
          }
          // columns 8 qd + 2 i, + 1: (e, jn) = (i >> 1, 2 (i & 1)), (i >> 1, 2
          // (i & 1) + 1)
          uint32_t wds[4];
#pragma unroll
          for (int i = 0; i < 4; ++i)
            wds[i] =
                bf16x2(fmul(mg[2 * (i & 1)][2 * r + (i >> 1)], iv[r].x),
                       fmul(mg[2 * (i & 1) + 1][2 * r + (i >> 1)], iv[r].x));
          const int gh = pht * 32 + h, owner = gh / H, jj = gh % H;
          const int slotw = ((p.parity * DCP + p.rank) * CAP + b) * H + jj;
          if (iv[r].y > u2f(EMPTY_BITS)) {
            const uint64_t dst =
                (uint64_t)speers[owner] +
                ((uint64_t)slotw * LATENT + s * COLS + 32 * pcb + 8 * qd) * 2;
            st_relaxed_v4(dst, no_neg_zero(wds[0]), no_neg_zero(wds[1]),
                          no_neg_zero(wds[2]), no_neg_zero(wds[3]));
          }
          if (s == 0 && pcb == 0 && qd == 0)
            st_relaxed((uint64_t)speers[DCP + owner] + (uint64_t)slotw * 4,
                       f2u(iv[r].y));
        }
      }
    } else {
      // ---- PV: split j, columns 32 cb .. + 31 of this CTA; accumulators kept
      // in the inbox between chunks ----
      {
        const int pv_j = warp >> 2, pv_cb = warp & 3;
        float* in = reinterpret_cast<float*>(smem + OFF_IN);
        float acc[2][4][4];
        if (c == 0) {
#pragma unroll
          for (int t = 0; t < 2; ++t)
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
              for (int e = 0; e < 4; ++e) acc[t][j][e] = 0.f;
        } else {
#pragma unroll
          for (int t = 0; t < 2; ++t)
#pragma unroll
            for (int r = 0; r < 2; ++r) {
              const int row = 16 * t + g + 8 * r;
              const float f = reinterpret_cast<const float*>(
                  smem + OFF_P + (pv_j * 32 + row) * PPITCH + P_STATS)[2];
#pragma unroll
              for (int e = 0; e < 2; ++e) {
                const float4 x = *reinterpret_cast<const float4*>(
                    in + inbox_off(pv_j * 32 + row, 4 * pv_cb + qd, e));
                acc[t][0][2 * r + e] = fmul(x.x, f);
                acc[t][1][2 * r + e] = fmul(x.y, f);
                acc[t][2][2 * r + e] = fmul(x.z, f);
                acc[t][3][2 * r + e] = fmul(x.w, f);
              }
            }
        }
        int jb, jc;
        split_chunk(n, per, pv_j, c, jb, jc);
        const int pspan = (jc + 31) & ~31;
        const uint32_t vbase =
            vslot_addr(sbase, pv_j, s, 0) +
            ((32 * pv_cb + 4 * g) ^ (pv_j == s ? 0 : 32 * qd));
        const int vpitch = pv_j == s ? KPITCH : VPITCH;
        const int arow = lane % 8 + 8 * ((lane / 8) % 2);
        const uint32_t pa =
            sbase + OFF_P + (pv_j * 32 + arow) * PPITCH + 16 * (lane / 16);
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          if (ks == 1 && jc > 32 &&
              jc <= 34) {  // a second k-step exists (pspan 64) and holds 1 or 2
                           // keys
            // Keys 32 and 33 only (k-step-relative 0, 1): they sit in HMMA 1's
            // half-0 words (rows 4 qd + {0, 1}, qd = 0). HMMA 2 (relative keys
            // 4 i + {2, 3}) and every half-1 word multiply P = +0 by
            // zero-filled V: the k-step's product from a +0 accumulator is
            // never -0 (nor denormal: E4M3 x E4M3 >= 2^-18), so adding those +0
            // products leaves it unchanged. One HMMA per n-tile, B words of
            // half 1 = +0: the same bits.
            const uint32_t w0 = ld_shared(vbase + (32 + 4 * qd) * vpitch),
                           w1 = ld_shared(vbase + (33 + 4 * qd) * vpitch);
            const uint32_t lo01 = __byte_perm(w0, w1, 0x5140),
                           hi01 = __byte_perm(w0, w1, 0x7362);
            const uint32_t bb[4] = {e4m3_lo(lo01), e4m3_hi(lo01), e4m3_lo(hi01),
                                    e4m3_hi(hi01)};
#pragma unroll
            for (int t = 0; t < 2; ++t) {
              uint32_t a1[4], pf[4];
              ldsm4(pa + 16 * t * PPITCH + 32, pf);
#pragma unroll
              for (int i = 0; i < 4; ++i) a1[i] = e4m3_lo(pf[i]);
#pragma unroll
              for (int jn = 0; jn < 4; ++jn) {
                float tt[4] = {0.f, 0.f, 0.f, 0.f};
                hmma(tt, a1[0], a1[1], a1[2], a1[3], bb[jn], 0u);
#pragma unroll
                for (int e = 0; e < 2; ++e)
                  fadd2(acc[t][jn][2 * e], acc[t][jn][2 * e + 1], tt[2 * e],
                        tt[2 * e + 1]);
              }
            }
          } else if (32 * ks < pspan) {
            uint32_t b1[2][4], b2[2][4];  // [hf][jn]: HMMA 1 / 2 B registers of
                                          // n-tile jn, half hf
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
              uint32_t w[4];
#pragma unroll
              for (int i = 0; i < 4; ++i)
                w[i] = ld_shared(vbase +
                                 (32 * ks + 16 * hf + 4 * qd + i) * vpitch);
              const uint32_t lo01 = __byte_perm(w[0], w[1], 0x5140),
                             hi01 = __byte_perm(w[0], w[1], 0x7362);
              const uint32_t lo23 = __byte_perm(w[2], w[3], 0x5140),
                             hi23 = __byte_perm(w[2], w[3], 0x7362);
              b1[hf][0] = e4m3_lo(lo01);
              b1[hf][1] = e4m3_hi(lo01);
              b1[hf][2] = e4m3_lo(hi01);
              b1[hf][3] = e4m3_hi(hi01);
              b2[hf][0] = e4m3_lo(lo23);
              b2[hf][1] = e4m3_hi(lo23);
              b2[hf][2] = e4m3_lo(hi23);
              b2[hf][3] = e4m3_hi(hi23);
            }
#pragma unroll
            for (int t = 0; t < 2; ++t) {
              uint32_t a1[4], a2[4], pf[4];
              ldsm4(pa + 16 * t * PPITCH + ks * 32, pf);
#pragma unroll
              for (int i = 0; i < 4; ++i) {
                a1[i] = e4m3_lo(pf[i]);
                a2[i] = e4m3_hi(pf[i]);
              }
#pragma unroll
              for (int jn = 0; jn < 4; ++jn)
                fp8_mma(acc[t][jn], a1, a2, b1[0][jn], b1[1][jn], b2[0][jn],
                        b2[1][jn]);
            }
          }
        }
        // -> inbox: acc[t][jn][2 r + e] is column 32 cb + 8 q + 4 e + jn of row
        // 16 t + g + 8 r
#pragma unroll
        for (int t = 0; t < 2; ++t)
#pragma unroll
          for (int r = 0; r < 2; ++r)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              const int row = 16 * t + g + 8 * r;
              *reinterpret_cast<float4*>(
                  in + inbox_off(pv_j * 32 + row, 4 * pv_cb + qd, e)) =
                  make_float4(acc[t][0][2 * r + e], acc[t][1][2 * r + e],
                              acc[t][2][2 * r + e], acc[t][3][2 * r + e]);
            }
      }
    }
    if (c + 1 <
        chunks) {  // tell the group this CTA is done reading chunk c's P
      __syncthreads();
      if (tid < SPLIT)
        asm volatile(
            "mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" ::
                "r"(mapa(abar, r0 + tid))
            : "memory");
    }
  };
  if (chunks == 1) {
    chunk(0, std::false_type{});
    return;
  } else {
#pragma unroll 1
    for (int c = 0; c < chunks; ++c) chunk(c, std::true_type{});
  }
  if (chunks == 0) {
    // the q re-arm needs the q copies of the group's four CTAs landed: one
    // remote arrive per CTA on each abar
    cluster_wait();
    mbar_wait_cta(qbar, 0);
    __syncthreads();
    if (tid < SPLIT)
      asm volatile(
          "mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" ::"r"(
              mapa(abar, r0 + tid))
          : "memory");
    mbar_wait(abar, 0);
    rearm_q(qrows, s, tid);
    if (warp == 0) head_stats(p, smem, lane, false);
  }
  __syncthreads();
  const float* hst = reinterpret_cast<const float*>(smem + OFF_HST);
  // ---- merge the 4 splits (FP32, split order) and push: thread = (head h, 8
  // columns) ----
  {
    const int h = tid >> 4, c8 = (tid & 15) * 8;
    const float* in = reinterpret_cast<const float*>(smem + OFF_IN);
    const float4 wv = *reinterpret_cast<const float4*>(hst + h * 8);
    const float2 iv = *reinterpret_cast<const float2*>(hst + h * 8 + 4);
    const float w[SPLIT] = {wv.x, wv.y, wv.z, wv.w};
    float merged[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) merged[e] = 0.f;
#pragma unroll
    for (int j = 0; j < SPLIT; ++j) {
      float4 x0 = make_float4(0.f, 0.f, 0.f, 0.f), x1 = x0;
      if (chunks > 0) {
        x0 = *reinterpret_cast<const float4*>(
            in + inbox_off(j * 32 + h, tid & 15, 0));
        x1 = *reinterpret_cast<const float4*>(
            in + inbox_off(j * 32 + h, tid & 15, 1));
      }
      ffma2s(merged[0], merged[1], w[j], x0.x, x0.y);
      ffma2s(merged[2], merged[3], w[j], x0.z, x0.w);
      ffma2s(merged[4], merged[5], w[j], x1.x, x1.y);
      ffma2s(merged[6], merged[7], w[j], x1.z, x1.w);
    }
    const float inverse = iv.x, value = iv.y;
    uint32_t wds[4];
#pragma unroll
    for (int e = 0; e < 4; ++e)
      wds[e] = bf16x2(fmul(merged[2 * e], inverse),
                      fmul(merged[2 * e + 1], inverse));
    // Rematerialize the tile here instead of keeping ht live across the chunk
    // body.
    uint32_t push_cta;
    asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(push_cta));
    const int gh = ((push_cta / SPLIT) % TILES) * 32 + h, owner = gh / H,
              jj = gh % H;
    const int slotw = ((p.parity * DCP + p.rank) * CAP + b) * H + jj;
    mbar_wait_cta(peerbar, 0);
    if (s == 0 && (tid & 15) == 0) lse_release();  // before its LSE push
    if (value > u2f(EMPTY_BITS)) {
      const uint64_t dst = (uint64_t)speers[owner] +
                           ((uint64_t)slotw * LATENT + s * COLS + c8) * 2;
      st_relaxed_v4(dst, no_neg_zero(wds[0]), no_neg_zero(wds[1]),
                    no_neg_zero(wds[2]), no_neg_zero(wds[3]));
    }
    if (s == 0 && (tid & 15) == 0)
      st_relaxed((uint64_t)speers[DCP + owner] + (uint64_t)slotw * 4,
                 f2u(value));
  }
}

// ---------------------------------------------------------------------------------------------------------------
// merge CTA
// ---------------------------------------------------------------------------------------------------------------
// W_UV^T (m-tile mt: 16 value columns of head mh) x latent^T (8 rows) + gate.
// The default kernels' two HMMA chains per output run in two warps (ch 0:
// k-words 0, 1 of each 32-column step; ch 1: words 2, 3) whose 16 W_UV
// fragments were loaded into registers during setup; after the latent wait only
// the latent is read. Chain 1 hands its sums to chain 0 through shared memory;
// chain 0 adds them in the default kernels' order (p0 + p1), applies the gate
// and stores.
DEVI void mma_gate(const Params& p, uint32_t sbase, uint32_t lbar, int t,
                   int ch, int lane, int mt, int mh, int vb,
                   const uint32_t (&wr)[16][4], const float (&sig)[2][2],
                   bool active, bool real) {
  const int g = lane >> 2, qd = lane & 3;
  if (real) mbar_wait(lbar, 0);
  const uint32_t la =
      sbase + M_OFF_LAT + ((mt >> 3) * B + g) * LPITCH + 16 * qd + 8 * ch;
  uint2 x[16];
#pragma unroll
  for (int c = 0; c < 16; ++c)
    x[c] = ld_shared_v2(la + 64 * c);  // latent row g: the B words
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int c = 0; c < 16; ++c)
    hmma_bf16(acc, wr[c][0], wr[c][1], wr[c][2], wr[c][3], x[c].x, x[c].y);
  const uint32_t xa = sbase + M_OFF_X + (t * 32 + lane) * 16;
  if (ch == 1)
    st_shared_v4(xa, f2u(acc[0]), f2u(acc[1]), f2u(acc[2]), f2u(acc[3]));
  named_sync(4 + t, 64);
  if (ch == 1) return;
  const uint4 q1 = ld_shared_v4(xa);
  const float p1[4] = {u2f(q1.x), u2f(q1.y), u2f(q1.z), u2f(q1.w)};
  // acc[0], acc[1]: rows 2 q, 2 q + 1 of column vb + g; acc[2], acc[3]: of
  // column vb + 8 + g
#pragma unroll
  for (int vh = 0; vh < 2; ++vh)
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const float sum = fadd(acc[2 * vh + e], p1[2 * vh + e]);
      float o = 0.f;
      if (active) o = fmul(sig[vh][e], bf16_round(sum));
      const uint32_t ob = bf16x2(o, 0.f) & 0xFFFFu;
      if (real)
        p.out[(2 * qd + e) * (H * 128) + 128 * mh + vb + 8 * vh + g] =
            (uint16_t)ob;
    }
}

DEVI void merge(const Params& p, uint8_t* smem, int cta, int row0 = 0) {
  // CTA m merges row m for HPC heads using two warps per head (warps 0 .. 2 HPC
  // - 1). Warps 2 HPC .. 4 HPC - 1 project all eight rows for m-tiles HPC*m ..
  // HPC*m+HPC-1, computed transposed: out^T = W_UV^T latent^T. Each output
  // keeps the products and k order of the default kernels' two BF16 HMMA
  // chains.
  const int tid = threadIdx.x, lane = tid & 31;
  const int warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int g = lane >> 2, qd = lane & 3;
  const int m = (cta - ATT) % B, b = m,
            hb = (cta - ATT) / B * HPC;  // row; this cluster's first head
  const uint32_t sbase = smem_addr(smem);
  const uint32_t lbar =
      sbase +
      M_OFF_BAR;  // the 8 x 6 merged latent rows (st.async from the 8 CTAs)
  const uint32_t wbar =
      sbase + M_OFF_BAR +
      8;  // the W_UV fragment copies (issued by warps 2 HPC .. 15)
  constexpr int WTHREADS = THREADS - 64 * HPC;
  pdl_launch();
  if (tid == 0) {
    mbar_init(lbar, 1);
    mbar_init(wbar, WTHREADS);
    fence_mbar_init();
    // the cluster's heads of this CTA's m-tiles HPC m .. HPC m + HPC - 1: (HPC
    // m) / 8 .. (HPC m + HPC - 1) / 8
    mbar_expect_tx(
        lbar,
        B * (((HPC * m + HPC - 1) >> 3) - ((HPC * m) >> 3) + 1) * LATENT * 2);
  }
  // MMA warps 2 HPC + mw: m-tile HPC m + mw % HPC, chain mw / HPC.
  const int mw = warp - 2 * HPC;
  const bool mma_warp = mw >= 0 && mw < 2 * HPC;
  const int mtw = mma_warp ? mw % HPC : 0, mchunk = mma_warp ? mw / HPC : 0;
  const int mt = HPC * m + mtw, mh = hb + (mt >> 3), vb = 16 * (mt & 7);
  // merge warps (< 2 HPC): thread = (head hb + hm, latent columns c8 .. c8 + 7)
  // of row b
  const int hm = tid >> 6, c8 = (tid & 63) * 8, hg = hb + hm;
  constexpr int SRC_STRIDE4 =
      CAP * H * LATENT * 2 / 16;  // uint4 between sources
  constexpr int LSE_STRIDE = CAP * H;
  uint4* const src =
      reinterpret_cast<uint4*>(p.box_partial) +
      ((((size_t)p.parity * DCP * CAP + b) * H + hg) * LATENT + c8) / 8;
  uint4 val[DCP];
  if (warp < 2 * HPC) {
    merge_pdl_wait();  // the earlier grids' re-arms of these mailboxes
    // Every source's chunk first: the warm-up pass and the early re-arm wait on
    // these loads, not on W_UV's.
#pragma unroll
    for (int s = 0; s < DCP; ++s)
      val[s] = ld_volatile_v4(src + s * SRC_STRIDE4);
  } else {
    // W_UV^T fragments of the 6 m-tiles: [mt][c][lane][v-half] 16 B =
    // W_UV[h][32 c + 8 q .. + 7][vbase + 8 vh + g]. Only the MMA warps read
    // them (after wbar), long after; the merge warps do not wait for them.
    for (int f = tid - 64 * HPC; f < HPC * 16 * 32 * 2; f += WTHREADS) {
      const int vh = f & 1, L = (f >> 1) & 31, c = (f >> 6) & 15, t = f >> 10;
      const int mt = HPC * m + t, h = hb + (mt >> 3),
                v = 16 * (mt & 7) + 8 * vh + (L >> 2);
      cp_async16(sbase + M_OFF_W + f * 16, p.w_uv + (size_t)h * 131072 +
                                               (32 * c + 8 * (L & 3)) +
                                               (size_t)v * 512);
    }
    cp_async_arrive_noinc(wbar);
    merge_pdl_wait();  // proj and lens
  }
  if (tid < 2 * HPC) st_release_shared(sbase + M_OFF_D + 4 * tid, 0u);
  __syncthreads();           // barriers initialized, completion masks zeroed
  cluster_arrive_relaxed();  // barrier armed (matched before the st.async into
                             // this CTA)
  if (warp >= 4 * HPC) {
    cluster_wait();
    // Re-arm warps: merge warps rw and rw + 4 publish (shared memory) the
    // sources whose chunks they have read complete; these warps store the
    // sentinel there, so the polling / merging warps issue no re-arm stores.
    const int rw = warp - 4 * HPC;
    constexpr int SRC_STRIDE4 = CAP * H * LATENT * 2 / 16;
    uint4* rsrc[2];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int w = rw + 4 * k, hm = (w >> 1) % HPC,
                c8 = ((w & 1) * 32 + lane) * 8;
      rsrc[k] =
          reinterpret_cast<uint4*>(p.box_partial) +
          ((((size_t)p.parity * DCP * CAP + b) * H + hb + hm) * LATENT + c8) /
              8;
    }
    const int nk = rw + 4 < 2 * HPC ? 2 : 1;
    uint32_t armed[2] = {0u, 0u};
    bool fin[2] = {false, nk < 2};
    while (!(fin[0] && fin[1])) {
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        if (k < nk && !fin[k]) {
          const uint32_t d = __shfl_sync(
              0xffffffffu,
              ld_acquire_shared(sbase + M_OFF_D + 4 * (rw + 4 * k)), 0);
          __syncwarp();  // lane 0's acquire, for every lane's re-arm
          uint32_t fresh = d & 0xFFFFu & ~armed[k];
          armed[k] |= fresh;
          while (fresh) {
            const int s = __ffs(fresh) - 1;
            fresh &= fresh - 1;
            st_relaxed_v4((uint64_t)(rsrc[k] + s * SRC_STRIDE4), PAIR_SENT,
                          PAIR_SENT, PAIR_SENT, PAIR_SENT);
          }
          fin[k] = d >> 31;
        }
      }
      if (!(fin[0] && fin[1])) __nanosleep(64);
    }
    return;
  }
  if (mma_warp) {
    // gate sigmoids of the chain-0 warps: outputs (row 2 q + e, value column
    // vbase + 8 vh + g)
    float sig[2][2] = {{0.f, 0.f}, {0.f, 0.f}};  // [vh][e]
    bool active = false;
    if (mchunk == 0) {
#pragma unroll
      for (int vh = 0; vh < 2; ++vh)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const uint16_t gb = p.proj[(2 * qd + e) * PITCH + GATE_COL +
                                     128 * mh + vb + 8 * vh + g];
          sig[vh][e] = sigmoid_base(u2f((uint32_t)gb << 16));
        }
      active = ld_s32(p.lens + (row0 + 2 * qd) / Q) > 0;
    }
    cluster_wait();
    mbar_wait_cta(wbar, 0);  // the W_UV fragments landed
    // this chain's 16 W_UV fragments -> registers, long before the latent lands
    const uint32_t wa =
        sbase + M_OFF_W + (mtw * 16 * 32 * 2 + lane * 2) * 16 + 8 * mchunk;
    uint32_t wr[16][4];
#pragma unroll
    for (int c = 0; c < 16; ++c) {
      const uint2 w0 = ld_shared_v2(
          wa + c * 32 * 2 * 16);  // value column vb + g: the A words
      const uint2 w8 =
          ld_shared_v2(wa + c * 32 * 2 * 16 + 16);  // value column vb + 8 + g
      wr[c][0] = w0.x;
      wr[c][1] = w8.x;
      wr[c][2] = w0.y;
      wr[c][3] = w8.y;
    }
    // a warm-up pass (no wait, no store), then the real one
    int npass;
    asm volatile("mov.u32 %0, 2;" : "=r"(npass));
#pragma unroll 1
    for (int pass = 0; pass < npass; ++pass)
      mma_gate(p, sbase, lbar, mtw, mchunk, lane, mt, mh, vb, wr, sig, active,
               pass != 0);
    return;
  }
  // ---- merge: thread = (head hb + hm, latent columns c8 .. c8 + 7) of row b
  // ---- Preloads the row chunks, polls LSEs cooperatively, then polls
  // unfinished chunks. DcpValue's weights retain the warp-butterfly order; the
  // latent FMAs retain source order. A source without a partial gets weight +0
  // on its armed chunk (finite words): fma(+0, x, m) == m, as skipping.
  {
    uint32_t* const lse0 =
        p.box_lse + ((size_t)p.parity * DCP * CAP + b) * H + hg;
    const float EMPTY = u2f(EMPTY_BITS);
    // The tail after the polls runs twice in one loop: a warm-up pass right
    // away (no waits, no stores), then the real one. Every source's chunk was
    // read at the CTA start; the complete ones are published before the warm-up
    // pass, so the re-arm warps start on them early. Only a source with keys
    // writes its row, so a complete chunk is a live source's.
    const uint32_t dmask = sbase + M_OFF_D + 4 * warp;
    auto complete = [&]() {
      uint32_t cm = 0u;
#pragma unroll
      for (int s = 0; s < DCP; ++s) {
        // Four exact sentinel comparisons, held in one predicate until the
        // source bit is set.
        asm("{ .reg .pred q; setp.ne.u32 q, %1, 0x80000000; "
            "setp.ne.and.u32 q, %2, 0x80000000, q; "
            "setp.ne.and.u32 q, %3, 0x80000000, q; "
            "setp.ne.and.u32 q, %4, 0x80000000, q; "
            "@q or.b32 %0, %0, %5; }"
            : "+r"(cm)
            : "r"(val[s].x), "r"(val[s].y), "r"(val[s].z), "r"(val[s].w),
              "r"(1u << s));
      }
      return cm;
    };
    // val is unchanged by the warm-up pass. Cache its completion mask until a
    // poll reloads a chunk; mailbox re-arm stores do not affect the register
    // copy.
    uint32_t cm = complete();
    {
      const uint32_t wcm = __reduce_and_sync(0xffffffffu, cm);
      __syncwarp();  // every lane's polls, before lane 0's release
      if (lane == 0) st_release_shared(dmask, wcm);
    }
    unsigned live = 0u;
    float scale = 0.f;
    uint32_t lw = EMPTY_BITS;
    int npass;
    asm volatile("mov.u32 %0, 2;"
                 : "=r"(npass));  // opaque: keep one copy of the tail
#pragma unroll 1
    for (int pass = 0; pass < npass; ++pass) {
      const bool real = pass != 0;
      if (real) {
        // Each warp handles half of one head's latent row; the LSE work is
        // distributed across lanes (one source per lane) as in the default
        // kernels.
        if (lane < DCP) {
          do {
            lw = ld_lse(lse0 + lane * LSE_STRIDE);
          } while (lw == LSE_SENT);
        }
        live = __ballot_sync(0xffffffffu, u2f(lw) > EMPTY);
        float top = u2f(lw);
#pragma unroll
        for (int shift = 16; shift > 0; shift >>= 1)
          top = fmaxf(top, shfl_xor(top, shift));
        const float weight = u2f(lw) > EMPTY ? ex2(fsub(u2f(lw), top)) : 0.f;
        float total = weight;
#pragma unroll
        for (int shift = 16; shift > 0; shift >>= 1)
          total = fadd(shfl_xor(total, shift), total);
        // The sum at lane 0 has exactly the default kernels' source tree.
        // Broadcast it so all source weights use that same FP32 sum,
        // independent of the lane's tree.
        total = shfl(total, 0);
        const float inverse = total > 0.f ? __fdiv_rn(1.f, total) : 0.f;
        scale = fmul(weight, inverse);
        while (true) {
          const uint32_t pend = live & ~cm;
          const bool fin = __all_sync(0xffffffffu, pend == 0);
          const uint32_t wcm = __reduce_and_sync(0xffffffffu, cm);
          __syncwarp();
          if (lane == 0)
            st_release_shared(dmask, wcm | (fin ? 0x80000000u : 0u));
          if (fin) break;
#pragma unroll
          for (int s = 0; s < DCP; ++s)
            if (pend & (1u << s))
              val[s] = ld_volatile_v4(src + s * SRC_STRIDE4);
          cm = complete();  // only the loads above can change a chunk's
                            // completeness
        }
      }
      float mg[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) mg[e] = 0.f;
#pragma unroll
      for (int s = 0; s < DCP; ++s) {
        const float sc = shfl(scale, s);  // +0 for a source without a partial
        const uint32_t x[4] = {val[s].x, val[s].y, val[s].z, val[s].w};
#pragma unroll
        for (int e = 0; e < 4; ++e)
          ffma2s(mg[2 * e], mg[2 * e + 1], sc, u2f(x[e] << 16),
                 u2f(x[e] & 0xFFFF0000u));
      }
      const uint32_t x0 = bf16x2(mg[0], mg[1]), x1 = bf16x2(mg[2], mg[3]);
      const uint32_t x2 = bf16x2(mg[4], mg[5]), x3 = bf16x2(mg[6], mg[7]);
      if (real) cluster_wait();  // every CTA of the cluster armed its barrier
      const uint32_t dst = sbase + M_OFF_LAT + (hm * B + b) * LPITCH + c8 * 2;
#pragma unroll
      for (int r = 0; r < 8;
           ++r)  // the CTAs whose m-tiles use head hm (warp-uniform)
        if (real && ((HPC * r) >> 3) <= hm && hm <= ((HPC * r + HPC - 1) >> 3))
          st_async_v4(mapa(dst, r), mapa(lbar, r), x0, x1, x2, x3);
      // the chunks were re-armed as they were read; the LSEs once both warps of
      // the head are done with them
      named_sync(1 + hm, 64);
      if (real && (tid & 63) < DCP)
        st_relaxed((uint64_t)(lse0 + (tid & 63) * LSE_STRIDE), LSE_SENT);
    }
  }
}

}  // namespace

#if SDCP_REQS > 1
// Producer b is global (0 .. 8 REQS - 1), so its mailbox & remote slot pitch and
// %ctaid.x tile match one request's. It never polls the mergers.
__global__ void __cluster_dims__(ACL, 1, 1) __launch_bounds__(THREADS, 1)
    dsa_sparse_core(const Params p) {
  extern __shared__ __align__(1024) uint8_t smem[];
  attention(p, smem, blockIdx.x);
}

// Launched once every producer CTA of this rank is resident, so its polls never
// wait for a producer that is not dispatched. It keeps the one-request merge's
// scratch, registers and FP arithmetic and shifts only each request's global
// bases, preserving all CAP strides.
__global__ void __cluster_dims__(CL, 1, 1) __launch_bounds__(THREADS, 1)
    dsa_sparse_merge(const Params p) {
  extern __shared__ __align__(1024) uint8_t smem[];
  const int req = blockIdx.x / MRG;
  const int start = req * B;
  Params m = p;
  m.box_partial += start * H * LATENT / 2;  // two BF16 values per word
  m.box_lse += start * H;
  m.proj += start * PITCH;
  m.out += start * H * 128;
  merge(m, smem, ATT + blockIdx.x % MRG, start);
}
#else
__global__ void __cluster_dims__(CL, 1, 1) __launch_bounds__(THREADS, 1)
    dsa_sparse_core(const Params p) {
  extern __shared__ __align__(1024) uint8_t smem[];
  const int cta = blockIdx.x;
  if (cta < ATT)
    attention(p, smem, cta);
  else
    merge(p, smem, cta);
}
#endif

template <class Kernel>
static cudaError_t launch(Kernel kernel, int grid, const Params& p,
                          void* stream) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid, 1, 1);
  cfg.blockDim = dim3(THREADS, 1, 1);
  cfg.dynamicSmemBytes = SMEM;
  cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute attrs[1];
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attrs;
  cfg.numAttrs = 1;
  return cudaLaunchKernelEx(&cfg, kernel, p);
}

extern "C" int dsa_setup() {
  cudaError_t e = cudaFuncSetAttribute(
      dsa_sparse_core, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
#if SDCP_REQS > 1
  if (e == cudaSuccess)
    e = cudaFuncSetAttribute(
        dsa_sparse_merge, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
#endif
  return (int)e;
}

extern "C" int dsa_launch(const void* params, void* stream) {
  const Params& p = *static_cast<const Params*>(params);
#if SDCP_REQS > 1
  cudaError_t e = launch(dsa_sparse_core, REQS * ATT, p, stream);
  if (e == cudaSuccess) e = launch(dsa_sparse_merge, REQS * MRG, p, stream);
#else
  cudaError_t e = launch(dsa_sparse_core, GRID, p, stream);
#endif
  return (int)e;
}

extern "C" int dsa_smem() { return SMEM; }
