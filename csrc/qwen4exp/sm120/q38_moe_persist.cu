// Round 17 (2026-11-18) v3: r24-style persistent decode MoE for the Qwen3.8 NVFP4 routed experts on SM120 (W4A16).
//
// Replaces P21's FC1 / FC2 Triton pair (kernels/q38_nvfp4_moe.py, CB11 configuration) with one launch:
//  - one CTA per SM: warp 0 lane 0 is the producer, warps 1..NCW are consumers; a ring of NS shared-memory slots;
//  - the producer claims work units from one global counter in address order (FC1 units of the distinct experts in
//    ascending id order, then their FC2 units) and copies each unit's weight rows into a slot with ONE or TWO large
//    cp.async.bulk copies (L2 evict_first; probe: per-row or fragmented copies stream at 1.1-1.2 TB/s, 10-20 KB
//    contiguous copies at 1.50-1.52 TB/s = 98 % of the measured read ceiling), keeping at most `cap` slots in flight.
//    It never waits for a data dependency, so it runs across the FC1 -> FC2 boundary while the consumers finish FC1;
//  - FC1 unit = up rows [8u, 8u + 8) and gate rows [I + 8u, I + 8u + 8) of one expert (2 x 10 KB copies, act columns
//    [8u, 8u + 8)): two mma chains (up, gate) per consumer warp; FC2 unit = rows [32u, 32u + 32) of one expert (one
//    10 KB copy): four chains;
//  - consumer warp w takes ring positions w, w + NCW, ...; it learns its unit from a position-tagged meta word written
//    when the producer issues the copies, so the unit's block scales (128x4-swizzled layout, read as 4-byte words into
//    registers) and its first activation tiles are requested while the weights are still in flight;
//  - activations: only the tokens routed to the unit's expert are loaded (compacted into mma rows 0..v-1; every output
//    element depends on its own row only, so this is bit-identical to P21's zero-masked rows);
//  - FC1 -> FC2 hand-off per expert (counter released by each FC1 unit, acquired by the FC2 units of that expert);
//    FC2 writes per-slot fp32 partials, and the last of the D units of each 32-row block sums them in k order.
// Numerics are P21's (bit-identical, checked by scripts/r17_moe_fixture.py): x and act bf16 -> fp16, weights
// e2m1 * e4m3 in fp16 (exact), mma.m16n8k16 f16 -> f32 with P21's operand order (Triton dot operand kWidth 8: in every
// 64-wide k tile, mma j takes logical k {8t + 2j, +1} and {32 + 8t + 2j, +1} in its slots {2t, 2t+1} and {2t+8, 2t+9}),
// one accumulation chain over K, act = silu(g) * u with ex2.approx / div.full, FC2 partial (acc * gs) * tw, reduction
// 0 + p0 + ... + p9 in fp32, rounded once to bf16. The shared-expert add is not done here (late join: the next HC
// combine adds it, P35).
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

#define DEVI __device__ __forceinline__

namespace {
constexpr int H = 2560, I = 640, TOPK = 10;
constexpr int KT1 = H / 64, KT2 = I / 64;   // 64-wide k tiles (= 512-byte scale blocks per 128-row group): 40, 10
constexpr int NU1 = I / 8;                  // FC1 units per expert (80)
constexpr int NU2 = H / 32;                 // FC2 units per expert (80)
constexpr int R1 = H / 2, R2 = I / 2;       // weight row bytes: 1280, 320
constexpr int B1 = 16 * R1, B2 = 32 * R2;   // unit bytes: 20480, 10240
constexpr int SLOT = B1;
constexpr int NS = 4;                       // ring slots
constexpr int NCW = 4;                      // consumer warps
constexpr int NT = 32 * (1 + NCW);
constexpr int MAXS = 16 * TOPK;             // routing slots (M <= 16)
constexpr int PD = 4;                       // activation tiles in flight per consumer lane (FC1)
// workspace words (int32, zero between launches; every counter is reset by its last user)
constexpr int WS_CLAIM = 0, WS_FC1 = 32, WS_FC2 = 32 + MAXS, WS_RB = 32 + 2 * MAXS, WS_ERR = WS_RB + NU2;
constexpr int WS_WORDS = 512;
constexpr long long POLL_LIMIT = 4000000000LL;   // ~2 s of clock64 before a hang is turned into a trap

struct Smem {
  uint64_t full[NS], empty[NS];
  unsigned long long meta[NS];   // (ring position << 32) | unit (0xFFFFFFFF = end marker)
  int nd;
  uint32_t bits[16];
  int wpre[16];
  short experts[MAXS];
  unsigned char tok[MAXS][16];   // routing slot of token t for expert rank d, 0xFF if none
  unsigned char ctok[MAXS][16];  // tokens routed to expert rank d, ascending (mma rows 0..v-1)
  unsigned char vcnt[MAXS];
};
constexpr int RING_OFF = (sizeof(Smem) + 127) / 128 * 128;
}  // namespace

static_assert(WS_ERR < WS_WORDS, "workspace layout");

struct Params {
  const __nv_bfloat16* x; long long sx;
  const int* ids; const float* tw;
  const uint8_t* w13; const uint8_t* s13; const float* gs13;
  const uint8_t* w2; const uint8_t* s2; const float* gs2;
  __nv_bfloat16* act;            // [MAXS, I]
  float* part;                   // [MAXS, H]
  __nv_bfloat16* out; long long so;
  int* ws;
  int M, cap, flags, pad;        // flags: 1 griddepcontrol.wait at entry, 2 launch_dependents once claims run out,
                                 //        4 consumers skip the math (streaming probe; outputs garbage)
  int* errh;                     // host-mapped error record (code, block, thread, position, unit, T, D) or null
};

__device__ int g_errinfo[4];

DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

DEVI void trap_err(const Params& p, int code) {
  atomicExch(p.ws + WS_ERR, code);
  if (p.errh) {
    p.errh[0] = code; p.errh[1] = blockIdx.x; p.errh[2] = threadIdx.x;
    p.errh[3] = g_errinfo[0]; p.errh[4] = g_errinfo[1]; p.errh[5] = g_errinfo[2]; p.errh[6] = g_errinfo[3];
  }
  __threadfence_system();
  asm volatile("trap;");
}

DEVI void mbar_init(uint64_t* b, int n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(b)), "r"(n) : "memory");
}

DEVI bool mbar_try(uint64_t* b, int parity) {
  uint32_t ok;
  asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n\tselp.u32 %0, 1, 0, p;\n\t}"
               : "=r"(ok) : "r"(smem_u32(b)), "r"(parity) : "memory");
  return ok != 0;
}

DEVI void mbar_wait(uint64_t* b, int parity, const Params& p, int code) {
  if (mbar_try(b, parity)) return;
  const long long t0 = clock64();
  while (!mbar_try(b, parity))
    if (clock64() - t0 > POLL_LIMIT) trap_err(p, code);
}

DEVI void mbar_arrive(uint64_t* b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(b)) : "memory");
}

DEVI void mbar_expect(uint64_t* b, int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(b)), "r"(bytes) : "memory");
}

DEVI void bulk_g2s(void* dst, const void* src, int bytes, uint64_t* bar, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
      ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol) : "memory");
}

DEVI unsigned long long lds_v64(const unsigned long long* p) {
  unsigned long long v;
  asm volatile("ld.volatile.shared.u64 %0, [%1];" : "=l"(v) : "r"(smem_u32(p)) : "memory");
  return v;
}

DEVI void sts_v64(unsigned long long* p, unsigned long long v) {
  asm volatile("st.volatile.shared.u64 [%0], %1;" ::"r"(smem_u32(p)), "l"(v) : "memory");
}

DEVI int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

DEVI int atom_add_acqrel(int* p, int v) {
  int old;
  asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
  return old;
}

DEVI uint4 ldg_nc16(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

DEVI uint4 ldg_cg16(const void* p) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

DEVI uint32_t ldg_nc4(const void* p) {
  uint32_t v;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

DEVI float ldg_cg_f(const float* p) {
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
  return v;
}

// four 8x8 b16 matrices: lane l supplies the address of row l % 8 of matrix l / 8; lane (g, t) receives bytes
// [4t, 4t + 4) of row g of each matrix (= the 8 e2m1 values of logical k 8t.. of that 16-byte row piece)
DEVI void ldsm4(const void* rowaddr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32(rowaddr)));
}

// bf16 pair (low half = lower k) -> f16x2 rounded to nearest (Triton: bf16 -> f32 -> cvt.rn.f16x2.f32)
DEVI uint32_t bf2_to_h2(uint32_t w) {
  float lo = __uint_as_float(w << 16), hi = __uint_as_float(w & 0xFFFF0000u);
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}

DEVI void bf8_to_h8(uint4 a, uint32_t (&h)[4]) {
  h[0] = bf2_to_h2(a.x); h[1] = bf2_to_h2(a.y); h[2] = bf2_to_h2(a.z); h[3] = bf2_to_h2(a.w);
}

// 4 bytes of e2m1 pairs (low nibble = lower k) -> 4 f16x2 (P21 _cvt_e2m1x2)
DEVI void e2m1x8(uint32_t w, uint32_t (&r)[4]) {
  asm("{\n\t.reg .b8 t0, t1, t2, t3;\n\tmov.b32 {t0, t1, t2, t3}, %4;\n\t"
      "cvt.rn.f16x2.e2m1x2 %0, t0;\n\tcvt.rn.f16x2.e2m1x2 %1, t1;\n\t"
      "cvt.rn.f16x2.e2m1x2 %2, t2;\n\tcvt.rn.f16x2.e2m1x2 %3, t3;\n\t}"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(w));
}

// e4m3 byte -> f16 in both halves (exact)
DEVI uint32_t e4m3_h2(uint32_t byte) {
  uint32_t r;
  asm("{\n\t.reg .b16 s;\n\tcvt.u16.u32 s, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, s;\n\t}" : "=r"(r) : "r"(byte));
  return (r & 0xFFFFu) | (r << 16);
}

DEVI uint32_t hmul2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}

DEVI void mma_f16(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

DEVI float ex2_approx(float x) {
  float r;
  asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

DEVI float div_full(float a, float b) {
  float r;
  asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

// the 4 mma of one 64-wide k tile for one 8-row weight tile. A: mma rows g (lo = k 8t.., hi = k 32 + 8t..) and g + 8;
// B: this lane's weight words (bytes 4t.. of the tile's two 16-byte row pieces) and the row's scale word for the tile
// (byte t/2 scales the low piece, byte 2 + t/2 the high piece)
DEVI void tile_mma(float* acc, const uint32_t (&a0lo)[4], const uint32_t (&a0hi)[4], const uint32_t (&a1lo)[4],
                   const uint32_t (&a1hi)[4], uint32_t wlo, uint32_t whi, uint32_t sw, int t) {
  const uint32_t slo = e4m3_h2((sw >> (8 * (t >> 1))) & 0xFF), shi = e4m3_h2((sw >> (8 * (2 + (t >> 1)))) & 0xFF);
  uint32_t b0[4], b1[4];
  e2m1x8(wlo, b0);
  e2m1x8(whi, b1);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    b0[j] = hmul2(b0[j], slo);
    b1[j] = hmul2(b1[j], shi);
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) mma_f16(acc, a0lo[j], a1lo[j], a0hi[j], a1hi[j], b0[j], b1[j]);
}

// 4-byte scale word of weight row r for k tile 0: ((r / 128) * KP) * 512 + (r % 32) * 16 + ((r % 128) / 32) * 4;
// tile T adds T * 512
template <int KP>
DEVI const uint8_t* sc_row(const uint8_t* s_e, int r) {
  return s_e + (size_t)((r >> 7) * KP) * 512 + (r & 31) * 16 + ((r & 127) >> 5) * 4;
}

extern "C" __global__ void q38_moe_layout(long long* out) {
  out[0] = RING_OFF + NS * SLOT;
  out[1] = sizeof(Params);
  out[2] = offsetof(Params, x);
  out[3] = offsetof(Params, ws);
  out[4] = offsetof(Params, M);
  out[5] = NT;
  out[6] = WS_WORDS;
  out[7] = WS_ERR;
}

extern "C" __global__ void __launch_bounds__(NT, 1) q38_moe_persist(const __grid_constant__ Params p) {
  extern __shared__ __align__(128) uint8_t smem_raw[];
  Smem& sm = *reinterpret_cast<Smem*>(smem_raw);
  uint8_t* ring = smem_raw + RING_OFF;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int M = p.M;
  int* ws = p.ws;

  if (tid == 0) {
    for (int s = 0; s < NS; ++s) {
      mbar_init(&sm.full[s], 1);
      mbar_init(&sm.empty[s], 1);
      sm.meta[s] = 0xFFFFFFFF00000000ull;   // tag -1: matches no ring position
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (tid < 16) sm.bits[tid] = 0;
  for (int i = tid; i < MAXS * 16 / 4; i += NT) reinterpret_cast<uint32_t*>(sm.tok)[i] = 0xFFFFFFFFu;
  if (p.flags & 1) asm volatile("griddepcontrol.wait;" ::: "memory");
  __syncthreads();
  // routing tables: distinct experts in ascending id order (= weight address order), slot of each (expert, token)
  const int nslot = M * TOPK;
  // padded rows (CUDA-graph batch padding) carry expert id -1 (q38_topk_softmax): no unit, no slot; their outputs are
  // don't-care (P21 leaves them garbage as well)
  for (int i = tid; i < nslot; i += NT) {
    const int e = p.ids[i];
    if (e >= 0 && e < 512) atomicOr(&sm.bits[e >> 5], 1u << (e & 31));
  }
  __syncthreads();
  if (tid == 0) {
    int a = 0;
    for (int w = 0; w < 16; ++w) {
      sm.wpre[w] = a;
      a += __popc(sm.bits[w]);
    }
    sm.nd = a;
  }
  __syncthreads();
  for (int i = tid; i < nslot; i += NT) {
    const int e = p.ids[i];
    if (e < 0 || e >= 512) continue;
    const int r = sm.wpre[e >> 5] + __popc(sm.bits[e >> 5] & ((1u << (e & 31)) - 1u));
    sm.experts[r] = (short)e;
    sm.tok[r][i / TOPK] = (unsigned char)i;
  }
  __syncthreads();
  const int D = sm.nd;
  for (int d = tid; d < D; d += NT) {
    int v = 0;
    for (int t2 = 0; t2 < M; ++t2)
      if (sm.tok[d][t2] != 0xFF) sm.ctok[d][v++] = (unsigned char)t2;
    sm.vcnt[d] = (unsigned char)v;
  }
  __syncthreads();
  const int n1 = D * NU1, T = D * (NU1 + NU2);

  if (warp == 0) {
    if (lane != 0) return;
    // ---------------- producer ----------------
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    const int cap = p.cap < 1 ? 1 : (p.cap > NS ? NS : p.cap);
    int it = 0;
    // the next claim is made as soon as the current one is known (its round trip overlaps the current unit's issue);
    // every producer makes exactly one failing claim (>= T), and the last of those resets the counter
    int c = atomicAdd(ws + WS_CLAIM, 1);
    int nxt = c < T ? atomicAdd(ws + WS_CLAIM, 1) : 0;
    while (true) {
      const int s = it % NS;
      if (it >= NS) mbar_wait(&sm.empty[s], ((it / NS) - 1) & 1, p, 1);
      if (c >= T) {
        if (c == T + (int)gridDim.x - 1) atomicExch(ws + WS_CLAIM, 0);
        for (int m = 0; m < NCW; ++m) {   // one end marker per consumer warp
          const int s2 = it % NS;
          if (m > 0 && it >= NS) mbar_wait(&sm.empty[s2], ((it / NS) - 1) & 1, p, 2);
          sts_v64(&sm.meta[s2], ((unsigned long long)(unsigned)it << 32) | 0xFFFFFFFFull);
          mbar_arrive(&sm.full[s2]);
          ++it;
        }
        if (p.flags & 2) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        break;
      }
      if (it >= cap) mbar_wait(&sm.full[(it - cap) % NS], ((it - cap) / NS) & 1, p, 3);
      uint8_t* dst = ring + s * SLOT;
      g_errinfo[0] = it; g_errinfo[1] = c; g_errinfo[2] = T; g_errinfo[3] = D;
      sts_v64(&sm.meta[s], ((unsigned long long)(unsigned)it << 32) | (unsigned)c);
      if (c < n1) {
        const int d = c / NU1, u = c - d * NU1;
        const uint8_t* base = p.w13 + (size_t)sm.experts[d] * (2 * I) * R1;
        mbar_expect(&sm.full[s], B1);
        bulk_g2s(dst, base + (size_t)(8 * u) * R1, 8 * R1, &sm.full[s], pol);
        bulk_g2s(dst + 8 * R1, base + (size_t)(I + 8 * u) * R1, 8 * R1, &sm.full[s], pol);
      } else {
        const int v = c - n1, d = v / NU2, u = v - d * NU2;
        mbar_expect(&sm.full[s], B2);
        bulk_g2s(dst, p.w2 + ((size_t)sm.experts[d] * H + 32 * u) * R2, B2, &sm.full[s], pol);
      }
      ++it;
      c = nxt;
      if (c < T) nxt = atomicAdd(ws + WS_CLAIM, 1);
    }
    return;
  }

  // ---------------- consumers ----------------
  const int cw = warp - 1, g = lane >> 2, t = lane & 3;
  const bool math = !(p.flags & 4);
  for (int it = cw;; it += NCW) {
    const int s = it % NS;
    // the unit of this position: known once the producer issues its copies (before they land)
    unsigned long long mv = lds_v64(&sm.meta[s]);
    if ((int)(mv >> 32) != it) {
      const long long t0 = clock64();
      do {
        mv = lds_v64(&sm.meta[s]);
        if (clock64() - t0 > POLL_LIMIT) trap_err(p, 4);
      } while ((int)(mv >> 32) != it);
    }
    const int c = (int)(unsigned)mv;
    if (c < 0) break;
    const uint8_t* sl = ring + s * SLOT;
    if (!math) {
      mbar_wait(&sm.full[s], (it / NS) & 1, p, 6);
    } else if (c < n1) {
      // ---- FC1: act columns [8u, 8u + 8): n8 tile U = up rows 8u.., n8 tile G = gate rows I + 8u.. ----
      const int d = c / NU1, u = c - d * NU1, e = sm.experts[d], v = sm.vcnt[d];
      const uint8_t* s_e = p.s13 + (size_t)e * (2 * I) * (H / 16);
      const uint8_t* su_p = sc_row<KT1>(s_e, 8 * u + g);
      const uint8_t* sg_p = sc_row<KT1>(s_e, I + 8 * u + g);
      uint32_t su[KT1], sg[KT1];
#pragma unroll
      for (int T2 = 0; T2 < KT1; ++T2) {
        su[T2] = ldg_nc4(su_p + T2 * 512);
        sg[T2] = ldg_nc4(sg_p + T2 * 512);
      }
      const bool r0 = g < v, r1 = g + 8 < v;
      const __nv_bfloat16* x0 = p.x + (size_t)sm.ctok[d][r0 ? g : 0] * p.sx + 8 * t;
      const __nv_bfloat16* x1 = p.x + (size_t)sm.ctok[d][r1 ? g + 8 : 0] * p.sx + 8 * t;
      uint4 xa[PD][2], xb[PD][2];
#pragma unroll
      for (int k = 0; k < PD; ++k) {
        xa[k][0] = xa[k][1] = xb[k][0] = xb[k][1] = make_uint4(0u, 0u, 0u, 0u);
        if (r0) { xa[k][0] = ldg_nc16(x0 + 64 * k); xa[k][1] = ldg_nc16(x0 + 64 * k + 32); }
        if (r1) { xb[k][0] = ldg_nc16(x1 + 64 * k); xb[k][1] = ldg_nc16(x1 + 64 * k + 32); }
      }
      // ldmatrix rows: lane l -> matrix l / 8 (0 up lo, 1 up hi, 2 gate lo, 3 gate hi), row l % 8
      const uint8_t* lrow = sl + (lane >> 4) * (8 * R1) + (lane & 7) * R1 + ((lane >> 3) & 1) * 16;
      mbar_wait(&sm.full[s], (it / NS) & 1, p, 6);
      float au[4] = {0.f, 0.f, 0.f, 0.f}, ag[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int T2 = 0; T2 < KT1; ++T2) {
        uint32_t a0lo[4], a0hi[4], a1lo[4], a1hi[4];
        bf8_to_h8(xa[T2 % PD][0], a0lo);
        bf8_to_h8(xa[T2 % PD][1], a0hi);
        bf8_to_h8(xb[T2 % PD][0], a1lo);
        bf8_to_h8(xb[T2 % PD][1], a1hi);
        if (T2 + PD < KT1) {
          if (r0) { xa[T2 % PD][0] = ldg_nc16(x0 + 64 * (T2 + PD)); xa[T2 % PD][1] = ldg_nc16(x0 + 64 * (T2 + PD) + 32); }
          if (r1) { xb[T2 % PD][0] = ldg_nc16(x1 + 64 * (T2 + PD)); xb[T2 % PD][1] = ldg_nc16(x1 + 64 * (T2 + PD) + 32); }
        }
        uint32_t ulo, uhi, glo, ghi;
        ldsm4(lrow + 32 * T2, ulo, uhi, glo, ghi);
        tile_mma(au, a0lo, a0hi, a1lo, a1hi, ulo, uhi, su[T2], t);
        tile_mma(ag, a0lo, a0hi, a1lo, a1hi, glo, ghi, sg[T2], t);
      }
      const float gsv = p.gs13[e];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int j = g + 8 * h;
        if (j >= v) continue;
        const int slot = sm.tok[d][sm.ctok[d][j]];
        float a[2];
#pragma unroll
        for (int k = 0; k < 2; ++k) {
          const float gg = __fmul_rn(ag[2 * h + k], gsv), uu = __fmul_rn(au[2 * h + k], gsv);
          const float ex = ex2_approx(__fmul_rn(gg, -1.44269502162933349609375f));
          a[k] = __fmul_rn(uu, div_full(gg, __fadd_rn(ex, 1.0f)));
        }
        *reinterpret_cast<__nv_bfloat162*>(p.act + (size_t)slot * I + 8 * u + 2 * t) = __floats2bfloat162_rn(a[0], a[1]);
      }
      __syncwarp();
      if (lane == 0) {
        __threadfence();
        atomicAdd(ws + WS_FC1 + d, 1);
      }
    } else {
      // ---- FC2: rows [32u, 32u + 32) = n8 tiles r (rows 32u + 8r + g), four chains ----
      const int v2 = c - n1, d = v2 / NU2, u = v2 - d * NU2, e = sm.experts[d], v = sm.vcnt[d];
      const uint8_t* s_e = p.s2 + (size_t)e * H * (I / 16);
      uint32_t sw[4][KT2];
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const uint8_t* sp = sc_row<KT2>(s_e, 32 * u + 8 * r + g);
#pragma unroll
        for (int T2 = 0; T2 < KT2; ++T2) sw[r][T2] = ldg_nc4(sp + T2 * 512);
      }
      if (lane == 0) {
        if (ld_acquire(ws + WS_FC1 + d) < NU1) {
          const long long t0 = clock64();
          while (ld_acquire(ws + WS_FC1 + d) < NU1) {
            __nanosleep(32);
            if (clock64() - t0 > POLL_LIMIT) trap_err(p, 5);
          }
        }
        // the last FC2 unit of this expert past the wait resets both counters for the next launch
        if (atomicAdd(ws + WS_FC2 + d, 1) == NU2 - 1) {
          atomicExch(ws + WS_FC2 + d, 0);
          atomicExch(ws + WS_FC1 + d, 0);
        }
      }
      __syncwarp();
      const bool r0 = g < v, r1 = g + 8 < v;
      const int sl0 = r0 ? sm.tok[d][sm.ctok[d][g]] : 0, sl1 = r1 ? sm.tok[d][sm.ctok[d][g + 8]] : 0;
      const __nv_bfloat16* a0p = p.act + (size_t)sl0 * I + 8 * t;
      const __nv_bfloat16* a1p = p.act + (size_t)sl1 * I + 8 * t;
      // the unit's activation rows (10 tiles) up front: one L2 round trip
      uint4 xa[KT2][2];
#pragma unroll
      for (int T2 = 0; T2 < KT2; ++T2) {
        xa[T2][0] = xa[T2][1] = make_uint4(0u, 0u, 0u, 0u);
        if (r0) { xa[T2][0] = ldg_cg16(a0p + 64 * T2); xa[T2][1] = ldg_cg16(a0p + 64 * T2 + 32); }
      }
      // ldmatrix rows: lane l -> matrix l / 8 (0: tile 2q lo, 1: tile 2q hi, 2: tile 2q+1 lo, 3: tile 2q+1 hi), row l % 8
      const uint8_t* lrow = sl + (lane >> 4) * (8 * R2) + (lane & 7) * R2 + ((lane >> 3) & 1) * 16;
      mbar_wait(&sm.full[s], (it / NS) & 1, p, 6);
      float acc[4][4];
#pragma unroll
      for (int r = 0; r < 4; ++r) acc[r][0] = acc[r][1] = acc[r][2] = acc[r][3] = 0.f;
#pragma unroll
      for (int T2 = 0; T2 < KT2; ++T2) {
        uint32_t a0lo[4], a0hi[4], a1lo[4] = {0u, 0u, 0u, 0u}, a1hi[4] = {0u, 0u, 0u, 0u};
        bf8_to_h8(xa[T2][0], a0lo);
        bf8_to_h8(xa[T2][1], a0hi);
        if (r1) {   // more than 8 tokens on this expert (M > 8 only): rows g + 8 loaded per tile
          bf8_to_h8(ldg_cg16(a1p + 64 * T2), a1lo);
          bf8_to_h8(ldg_cg16(a1p + 64 * T2 + 32), a1hi);
        }
#pragma unroll
        for (int q = 0; q < 2; ++q) {
          uint32_t w0, w1, w2, w3;
          ldsm4(lrow + q * (16 * R2) + 32 * T2, w0, w1, w2, w3);
          tile_mma(acc[2 * q], a0lo, a0hi, a1lo, a1hi, w0, w1, sw[2 * q][T2], t);
          tile_mma(acc[2 * q + 1], a0lo, a0hi, a1lo, a1hi, w2, w3, sw[2 * q + 1][T2], t);
        }
      }
      const float gsv = p.gs2[e];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int j = g + 8 * h;
        if (j >= v) continue;
        const int slot = h ? sl1 : sl0;
        const float twv = p.tw[slot];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          float2 y;
          y.x = __fmul_rn(__fmul_rn(acc[r][2 * h], gsv), twv);
          y.y = __fmul_rn(__fmul_rn(acc[r][2 * h + 1], gsv), twv);
          *reinterpret_cast<float2*>(p.part + (size_t)slot * H + 32 * u + 8 * r + 2 * t) = y;
        }
      }
      __syncwarp();
      int last = 0;
      if (lane == 0) {
        __threadfence();
        last = atom_add_acqrel(ws + WS_RB + u, 1) == D - 1;
      }
      last = __shfl_sync(0xFFFFFFFFu, last, 0);
      if (last) {
        // all D experts' partials of rows [32u, 32u + 32) are written: sum each token's slots in k order
        __threadfence();
        const int row = 32 * u + lane;
        for (int t0 = 0; t0 < M; t0 += 4) {
          float pv[4][TOPK];
#pragma unroll
          for (int w = 0; w < 4; ++w)
#pragma unroll
            for (int k = 0; k < TOPK; ++k)
              pv[w][k] = t0 + w < M ? ldg_cg_f(p.part + (size_t)((t0 + w) * TOPK + k) * H + row) : 0.f;
#pragma unroll
          for (int w = 0; w < 4; ++w) {
            if (t0 + w >= M) break;
            float sum = 0.f;
#pragma unroll
            for (int k = 0; k < TOPK; ++k) sum = __fadd_rn(sum, pv[w][k]);
            p.out[(size_t)(t0 + w) * p.so + row] = __float2bfloat16_rn(sum);
          }
        }
        __syncwarp();
        if (lane == 0) atomicExch(ws + WS_RB + u, 0);
      }
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(&sm.empty[s]);
  }
}
