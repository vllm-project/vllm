// r21 dense2: q38_reshc_m16z.cu = q38_reshc_m16y.cu with HC down and the router at M = 5..8 also on the from-global
// kernels (hcdown16 / router16 generalised to one token tile; same reduce-scatter as hcdown_rs / rgemv_f32_rs).
// q38_reshc_m16y.cu = q38_reshc_m16x.cu with HC up 9..16 back to q38_reshc_m16.cu (lowrank staged once in
// smem and shared by the 4 warps: from-global B fragments made HC up slower, M = 12 warm tail 2.68 -> 3.38 us).
// q38_reshc_m16x.cu = q38_reshc_m16.cu with the M = 9..16 HC down x operand loaded straight from global
// memory into registers after griddepcontrol.wait (both token tiles, all 40 B fragments per lane in flight: one L2
// round trip; HC up / router likewise for lowrank / x), instead of two sequential cp.async stages of an [8][1280] smem tile; one CTA per SM (168 CTAs), so the
// extra registers do not cost residency. Same MMA order and reductions (bit-identical). Original header:
// r21 (round 21 dense): q38_reshc_m16.cu = q38_reshc_m8.cu (unchanged M = 1..8 kernels) + M = 9..16 at the end of the file.
// R4-2: register-resident hyper-connection GEMVs for decode (SM120, M <= 4, bf16 weights), extended to M <= 8
// (round 19, tree verify of 5..8 tokens; versioned copy of q38_reshc.cu, which stays the deployed source). The
// templates were already written for up to 8 tokens (mma n = 8: token = lane / 4; reductions over 16 rows x 8 tokens
// per 128 threads). M = 1..4 are the unchanged instantiations. M = 5..8: hcup as is; hc_down and the router use the
// *_rs variants at the end of the file, whose cluster exchange is a reduce-scatter (a phase probe showed the gather of
// all partials into rank 0 dominating the HC down tail: 2.9 of 4.3 us at M = 5; its DSMEM stores clred[rank][r][m] are
// scattered 4-byte stores into one CTA); same summation order (bit-identical). Same-process A/B (r19_probe_m8rs.py):
// HC down -1.7..-2.5 us, router -0.6..-0.9 us at M = 5..8.
//
// hcdown: out[M, N] = x[M, K] @ W[N, K]^T (N = rank + hc + pad = 336, K = 10240), then the mHC epilogue of vLLM's
//         hc_down_silu: the fp32 sum is rounded to bf16; columns < rank get SiLU(v / hc), the rest pass through.
// hcup:   out[M, D] = (1 / hc) * sum_i sigmoid(bf16(lowrank[M, R] . W[i * D + d, R])) * xn[M, i * D + d]
//         (the P13 hc_up_mix contract, R = 320, D = 2560, hc = 4).
//
// Both load their whole weight slice into registers before griddepcontrol.wait. hcdown releases its dependent (hcup or
// the P13 kernel, both wait) at entry, so when combine_norm triggers early both weight streams overlap combine_norm and
// only the activation loads, the MMAs and the reductions remain after each dependency resolves. hcup does not trigger
// early: its successor may be a PDL launch that relies on the implicit trigger at grid exit. Same dtypes as the kernels they replace; fp32 summation order
// differs. No dynamic shared memory; 32 KB carveout preference (co-residency with the neighbouring kernels).
//
// Weight fragments (bf16, mma.m16n8k16): lane (g = lane/4, t = lane%4) holds rows {g, g+8} of a 16-row tile and, in
// every 32-column pair of k16 steps, the 8 physical columns [8t, 8t+8) (one 16-byte load per row). In step h of the
// pair, its logical columns {2t, 2t+1, 2t+8, 2t+9} are physical 8t + 4h + {0, 1, 2, 3}; the activation fragment
// uses the same mapping.
#include <cuda_bf16.h>
#include <stdint.h>

#define DEVI __device__ __forceinline__

DEVI uint4 ldg_w16(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

DEVI void mma_bf16(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

DEVI void cp16(void* smem, const void* gmem) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"((uint32_t)__cvta_generic_to_shared(smem)),
               "l"(gmem) : "memory");
}

DEVI void cp_wait() { asm volatile("cp.async.commit_group;\n\tcp.async.wait_group 0;" ::: "memory"); }

// all loaded words feed a predicate on the wait: keeps every weight load ahead of griddepcontrol.wait (ptxas would
// otherwise hoist the wait and sink the loads into the MMA loop)
template <int NP>
DEVI void pinned_wait(const uint4 (&w)[2][NP]) {
  uint32_t dep = 0;
#pragma unroll
  for (int h = 0; h < 2; ++h)
#pragma unroll
    for (int p = 0; p < NP; ++p) dep ^= w[h][p].x ^ w[h][p].y ^ w[h][p].z ^ w[h][p].w;
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.u32 p, %0, 0x5bd1e995;\n\t@p griddepcontrol.wait;\n\t"
               "@!p griddepcontrol.wait;\n\t}" ::"r"(dep) : "memory");
}

// NP pairs of k16 steps over a 16-row tile; xrow = this lane's activation row in smem at column 8t of the warp range
template <int NP>
DEVI void mma_tile(float* acc, const uint4 (&w)[2][NP], const __nv_bfloat16* xrow, bool tok) {
#pragma unroll
  for (int p = 0; p < NP; ++p)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint32_t b0 = 0, b1 = 0;
      if (tok) {
        const uint2 xv = *reinterpret_cast<const uint2*>(xrow + 32 * p + 4 * h);
        b0 = xv.x;
        b1 = xv.y;
      }
      const uint32_t a0 = h ? w[0][p].z : w[0][p].x, a2 = h ? w[0][p].w : w[0][p].y;
      const uint32_t a1 = h ? w[1][p].z : w[1][p].x, a3 = h ? w[1][p].w : w[1][p].y;
      mma_bf16(acc, a0, a1, a2, a3, b0, b1);
    }
}

// NP pairs of k16 steps with the activation B fragments loaded from global memory first (all 2 NP 8-byte loads of the
// lane in flight), then the MMAs in mma_tile's order; xrow = this lane's activation row at its column 8t
template <int NP>
DEVI void mma_tile_g(float* acc, const uint4 (&w)[2][NP], const __nv_bfloat16* xrow, bool tok) {
  uint2 xb[NP][2];
#pragma unroll
  for (int p = 0; p < NP; ++p)
#pragma unroll
    for (int h = 0; h < 2; ++h) xb[p][h] = tok ? *reinterpret_cast<const uint2*>(xrow + 32 * p + 4 * h) : make_uint2(0, 0);
#pragma unroll
  for (int p = 0; p < NP; ++p)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint32_t a0 = h ? w[0][p].z : w[0][p].x, a2 = h ? w[0][p].w : w[0][p].y;
      const uint32_t a1 = h ? w[1][p].z : w[1][p].x, a3 = h ? w[1][p].w : w[1][p].y;
      mma_bf16(acc, a0, a1, a2, a3, xb[p][h].x, xb[p][h].y);
    }
}

DEVI float sigmoid_approx(float z) {  // rcp.approx(1 + exp(-z)), as the CuTe epilogue
  float e = __expf(-z), r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.0f + e));
  return r;
}

// ---------------------------------------------------------------------------------------------------------------
// hcdown: grid (N/16, 8) with cluster (1, 8, 1); CTA = 16 rows x K/8 columns; warp q = column quarter (NP pairs)
template <int MT, int NP>
DEVI void hcdown(const __nv_bfloat16* __restrict__ x, int ldx, const __nv_bfloat16* __restrict__ w, int ldw,
                 __nv_bfloat16* __restrict__ y, int ldy, int rank, float inv_hc, int flags) {
  constexpr int QK = NP * 32, KS = 4 * QK;
  __shared__ __align__(16) __nv_bfloat16 xs[MT][KS];
  __shared__ float red[4][16][MT];
  __shared__ float clred[8][16][MT];
  // flags bit 0: release dependents at entry; bit 1: cluster arrive at entry, wait before the first DSMEM store
  // (all CTAs of the cluster must have started before distributed shared memory is accessed)
  if (flags & 1) asm volatile("griddepcontrol.launch_dependents;");
  if (flags & 2) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  const int tid = threadIdx.x, q = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int n0 = blockIdx.x * 16, kc = blockIdx.y * KS, kq = kc + q * QK;
  uint4 wr[2][NP];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const __nv_bfloat16* wp = w + (size_t)(n0 + g + 8 * h) * ldw + kq + 8 * t;
#pragma unroll
    for (int p = 0; p < NP; ++p) wr[h][p] = ldg_w16(wp + 32 * p);
  }
  pinned_wait(wr);
  constexpr int XV = MT * KS / 8, XPT = (XV + 127) / 128;
#pragma unroll
  for (int i = 0; i < XPT; ++i) {
    const int v = tid + 128 * i;
    if (XV % 128 == 0 || v < XV) {
      const int m = v / (KS / 8), c = (v % (KS / 8)) * 8;
      cp16(&xs[m][c], x + (size_t)m * ldx + kc + c);
    }
  }
  cp_wait();
  __syncthreads();
  float acc[4] = {};
  const bool tok = g < MT;
  mma_tile<NP>(acc, wr, &xs[tok ? g : 0][q * QK + 8 * t], tok);
  // acc: {0,1} -> row g, tokens 2t, 2t+1; {2,3} -> row g+8
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const int r = g + 8 * (e >> 1), m = 2 * t + (e & 1);
    if (m < MT) red[q][r][m] = acc[e];
  }
  __syncthreads();
  const int r = tid & 15, m = tid >> 4;  // 16 rows x up to 8 tokens per 128 threads
  if (flags & 2) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  uint32_t rank_c;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank_c));
  if (m < MT) {
    const float part = ((red[0][r][m] + red[1][r][m]) + red[2][r][m]) + red[3][r][m];
    uint32_t dst;
    asm volatile("mapa.shared::cluster.u32 %0, %1, 0;"
                 : "=r"(dst) : "r"((uint32_t)__cvta_generic_to_shared(&clred[rank_c][r][m])));
    asm volatile("st.shared::cluster.f32 [%0], %1;" ::"r"(dst), "f"(part) : "memory");
  }
  asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
  if (rank_c == 0 && m < MT) {
    float v = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) v += clred[k][r][m];
    const int n = n0 + r;
    const __nv_bfloat16 vb = __float2bfloat16_rn(v);
    if (n < rank) {
      const float z = __bfloat162float(vb) * inv_hc;
      y[(size_t)m * ldy + n] = __float2bfloat16_rn(z * sigmoid_approx(z));
    } else {
      y[(size_t)m * ldy + n] = vb;
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------
// hcup: grid D/16; CTA = 4 warps, warp i = stream i: rows i*D + d0 + [0, 16) over all R columns (NP pairs)
template <int MT, int NP>
DEVI void hcup(const __nv_bfloat16* __restrict__ lr, int ldl, const __nv_bfloat16* __restrict__ w,
               const __nv_bfloat16* __restrict__ xn, int ldxn, __nv_bfloat16* __restrict__ y, int ldy, int D,
               int flags) {
  constexpr int R = NP * 32;
  __shared__ __align__(16) __nv_bfloat16 ls[MT][R];
  __shared__ float red[4][16][MT];
  // early launch_dependents only on request (flags bit 0, set when the next kernel is the resident router, which
  // waits): other successors (an LM head, an in_proj) may be PDL launches relying on the implicit trigger at exit
  if (flags & 1) asm volatile("griddepcontrol.launch_dependents;");
  const int tid = threadIdx.x, q = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int d0 = blockIdx.x * 16;
  uint4 wr[2][NP];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const __nv_bfloat16* wp = w + (size_t)(q * D + d0 + g + 8 * h) * R + 8 * t;
#pragma unroll
    for (int p = 0; p < NP; ++p) wr[h][p] = ldg_w16(wp + 32 * p);
  }
  pinned_wait(wr);
  // epilogue operands first (independent of the MMAs): xn for rows g, g+8 and tokens 2t, 2t+1
  float xv[4];
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const int r = g + 8 * (e >> 1), m = 2 * t + (e & 1);
    xv[e] = m < MT ? __bfloat162float(xn[(size_t)m * ldxn + q * D + d0 + r]) : 0.f;
  }
  constexpr int XV = MT * R / 8, XPT = (XV + 127) / 128;
#pragma unroll
  for (int i = 0; i < XPT; ++i) {
    const int v = tid + 128 * i;
    if (XV % 128 == 0 || v < XV) {
      const int m = v / (R / 8), c = (v % (R / 8)) * 8;
      cp16(&ls[m][c], lr + (size_t)m * ldl + c);
    }
  }
  cp_wait();
  __syncthreads();
  float acc[4] = {};
  const bool tok = g < MT;
  mma_tile<NP>(acc, wr, &ls[tok ? g : 0][8 * t], tok);
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const int r = g + 8 * (e >> 1), m = 2 * t + (e & 1);
    if (m < MT) {
      const float gb = __bfloat162float(__float2bfloat16_rn(acc[e]));
      red[q][r][m] = (1.0f / (1.0f + __expf(-gb))) * xv[e];
    }
  }
  __syncthreads();
  const int r = tid & 15, m = tid >> 4;
  if (m < MT)
    y[(size_t)m * ldy + d0 + r] =
        __float2bfloat16_rn((((red[0][r][m] + red[1][r][m]) + red[2][r][m]) + red[3][r][m]) * 0.25f);
}

// ---------------------------------------------------------------------------------------------------------------
// rgemv_f32 (R5-3 router): y[M, N] = x[M, K] @ W[N, K]^T in fp32 (bf16 in, fp32 out, as vLLM's ll_bf16 GEMM path).
// grid (N/16, CS), cluster (1, CS, 1); CTA = 16 rows x K/CS columns; warp q = column quarter (NP pairs of k16 steps).
// Releases its dependent (the top-k kernel, which waits) at entry.
template <int MT, int NP, int CS>
DEVI void rgemv_f32(const __nv_bfloat16* __restrict__ x, int ldx, const __nv_bfloat16* __restrict__ w, int ldw,
                    float* __restrict__ y, int ldy) {
  constexpr int QK = NP * 32, KS = 4 * QK;
  __shared__ __align__(16) __nv_bfloat16 xs[MT][KS];
  __shared__ float red[4][16][MT];
  __shared__ float clred[CS][16][MT];
  asm volatile("griddepcontrol.launch_dependents;");
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  const int tid = threadIdx.x, q = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int n0 = blockIdx.x * 16, kc = blockIdx.y * KS, kq = kc + q * QK;
  uint4 wr[2][NP];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const __nv_bfloat16* wp = w + (size_t)(n0 + g + 8 * h) * ldw + kq + 8 * t;
#pragma unroll
    for (int p = 0; p < NP; ++p) wr[h][p] = ldg_w16(wp + 32 * p);
  }
  pinned_wait(wr);
  constexpr int XV = MT * KS / 8, XPT = (XV + 127) / 128;
#pragma unroll
  for (int i = 0; i < XPT; ++i) {
    const int v = tid + 128 * i;
    if (XV % 128 == 0 || v < XV) {
      const int m = v / (KS / 8), c = (v % (KS / 8)) * 8;
      cp16(&xs[m][c], x + (size_t)m * ldx + kc + c);
    }
  }
  cp_wait();
  __syncthreads();
  float acc[4] = {};
  const bool tok = g < MT;
  mma_tile<NP>(acc, wr, &xs[tok ? g : 0][q * QK + 8 * t], tok);
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const int r = g + 8 * (e >> 1), m = 2 * t + (e & 1);
    if (m < MT) red[q][r][m] = acc[e];
  }
  __syncthreads();
  const int r = tid & 15, m = tid >> 4;
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  uint32_t rank_c;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank_c));
  if (m < MT) {
    const float part = ((red[0][r][m] + red[1][r][m]) + red[2][r][m]) + red[3][r][m];
    uint32_t dst;
    asm volatile("mapa.shared::cluster.u32 %0, %1, 0;"
                 : "=r"(dst) : "r"((uint32_t)__cvta_generic_to_shared(&clred[rank_c][r][m])));
    asm volatile("st.shared::cluster.f32 [%0], %1;" ::"r"(dst), "f"(part) : "memory");
  }
  asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
  if (rank_c == 0 && m < MT) {
    float v = 0.f;
#pragma unroll
    for (int k = 0; k < CS; ++k) v += clred[k][r][m];
    y[(size_t)m * ldy + n0 + r] = v;
  }
}

#define INST(MT)                                                                                              \
  extern "C" __global__ void __launch_bounds__(128, 3)                                                       \
      q38_hcdown_m##MT(const __nv_bfloat16* x, int ldx, const __nv_bfloat16* w, int ldw, __nv_bfloat16* y,     \
                       int ldy, int rank, float inv_hc, int flags) {                                         \
    hcdown<MT, 10>(x, ldx, w, ldw, y, ldy, rank, inv_hc, flags);                                             \
  }                                                                                                           \
  extern "C" __global__ void __launch_bounds__(128, 3)                                                       \
      q38_hcup_m##MT(const __nv_bfloat16* lr, int ldl, const __nv_bfloat16* w, const __nv_bfloat16* xn,       \
                     int ldxn, __nv_bfloat16* y, int ldy, int D, int flags) {                                \
    hcup<MT, 10>(lr, ldl, w, xn, ldxn, y, ldy, D, flags);                                                    \
  }                                                                                                           \
  extern "C" __global__ void __launch_bounds__(128, 3)                                                       \
      q38_router_m##MT(const __nv_bfloat16* x, int ldx, const __nv_bfloat16* w, int ldw, float* y, int ldy) {  \
    rgemv_f32<MT, 5, 4>(x, ldx, w, ldw, y, ldy);                                                             \
  }
INST(1)
INST(2)
INST(3)
INST(4)

// ---------------------------------------------------------------------------------------------------------------
// M = 5..8 (round 19): cluster exchange as a reduce-scatter. CTA rank k of the (1, CS, 1) cluster owns R = 16 / CS rows
// (n0 + R k .. n0 + R k + R - 1): every CTA stores its partial of row r into rank r / R's slots rs[source rank][r % R][m]
// (16 * MT remote stores per CTA, spread over the cluster, instead of CS * 16 * MT into rank 0), and each owner sums its
// rows over the sources in rank order, from 0 as the gather variants do (bit-identical), then runs the epilogue for them.
// hcdown_rs is hcdown with this exchange (flags as hcdown: bit 0 early trigger, bit 1 cluster arrive at entry / wait
// before the first DSMEM store).
template <int MT, int NP>
DEVI void hcdown_rs(const __nv_bfloat16* __restrict__ x, int ldx, const __nv_bfloat16* __restrict__ w, int ldw,
                    __nv_bfloat16* __restrict__ y, int ldy, int rank, float inv_hc, int flags) {
  constexpr int QK = NP * 32, KS = 4 * QK;
  __shared__ __align__(16) __nv_bfloat16 xs[MT][KS];
  __shared__ float red[4][16][MT];
  __shared__ float rs[8][2][MT];  // [source rank][own row][token]
  if (flags & 1) asm volatile("griddepcontrol.launch_dependents;");
  if (flags & 2) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  const int tid = threadIdx.x, q = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int n0 = blockIdx.x * 16, kc = blockIdx.y * KS, kq = kc + q * QK;
  uint4 wr[2][NP];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const __nv_bfloat16* wp = w + (size_t)(n0 + g + 8 * h) * ldw + kq + 8 * t;
#pragma unroll
    for (int p = 0; p < NP; ++p) wr[h][p] = ldg_w16(wp + 32 * p);
  }
  pinned_wait(wr);
  constexpr int XV = MT * KS / 8, XPT = (XV + 127) / 128;
#pragma unroll
  for (int i = 0; i < XPT; ++i) {
    const int v = tid + 128 * i;
    if (XV % 128 == 0 || v < XV) {
      const int m = v / (KS / 8), c = (v % (KS / 8)) * 8;
      cp16(&xs[m][c], x + (size_t)m * ldx + kc + c);
    }
  }
  cp_wait();
  __syncthreads();
  float acc[4] = {};
  const bool tok = g < MT;
  mma_tile<NP>(acc, wr, &xs[tok ? g : 0][q * QK + 8 * t], tok);
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const int r = g + 8 * (e >> 1), m = 2 * t + (e & 1);
    if (m < MT) red[q][r][m] = acc[e];
  }
  __syncthreads();
  const int r = tid & 15, m = tid >> 4;
  if (flags & 2) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  uint32_t rank_c;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank_c));
  if (m < MT) {
    const float part = ((red[0][r][m] + red[1][r][m]) + red[2][r][m]) + red[3][r][m];
    uint32_t dst;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
                 : "=r"(dst) : "r"((uint32_t)__cvta_generic_to_shared(&rs[rank_c][r & 1][m])), "r"(r >> 1));
    asm volatile("st.shared::cluster.f32 [%0], %1;" ::"r"(dst), "f"(part) : "memory");
  }
  asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
  if (tid < 2 * MT) {
    const int rr = tid & 1, mm = tid >> 1;
    float v = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) v += rs[k][rr][mm];
    const int n = n0 + 2 * rank_c + rr;
    const __nv_bfloat16 vb = __float2bfloat16_rn(v);
    if (n < rank) {
      const float z = __bfloat162float(vb) * inv_hc;
      y[(size_t)mm * ldy + n] = __float2bfloat16_rn(z * sigmoid_approx(z));
    } else {
      y[(size_t)mm * ldy + n] = vb;
    }
  }
}

// rgemv_f32_rs: rgemv_f32 (router) with the reduce-scatter exchange (R = 16 / CS rows per CTA).
template <int MT, int NP, int CS>
DEVI void rgemv_f32_rs(const __nv_bfloat16* __restrict__ x, int ldx, const __nv_bfloat16* __restrict__ w, int ldw,
                       float* __restrict__ y, int ldy) {
  constexpr int QK = NP * 32, KS = 4 * QK, R = 16 / CS;
  static_assert(16 % CS == 0, "");
  __shared__ __align__(16) __nv_bfloat16 xs[MT][KS];
  __shared__ float red[4][16][MT];
  __shared__ float rs[CS][R][MT];  // [source rank][own row][token]
  asm volatile("griddepcontrol.launch_dependents;");
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  const int tid = threadIdx.x, q = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int n0 = blockIdx.x * 16, kc = blockIdx.y * KS, kq = kc + q * QK;
  uint4 wr[2][NP];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const __nv_bfloat16* wp = w + (size_t)(n0 + g + 8 * h) * ldw + kq + 8 * t;
#pragma unroll
    for (int p = 0; p < NP; ++p) wr[h][p] = ldg_w16(wp + 32 * p);
  }
  pinned_wait(wr);
  constexpr int XV = MT * KS / 8, XPT = (XV + 127) / 128;
#pragma unroll
  for (int i = 0; i < XPT; ++i) {
    const int v = tid + 128 * i;
    if (XV % 128 == 0 || v < XV) {
      const int m = v / (KS / 8), c = (v % (KS / 8)) * 8;
      cp16(&xs[m][c], x + (size_t)m * ldx + kc + c);
    }
  }
  cp_wait();
  __syncthreads();
  float acc[4] = {};
  const bool tok = g < MT;
  mma_tile<NP>(acc, wr, &xs[tok ? g : 0][q * QK + 8 * t], tok);
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const int r = g + 8 * (e >> 1), m = 2 * t + (e & 1);
    if (m < MT) red[q][r][m] = acc[e];
  }
  __syncthreads();
  const int r = tid & 15, m = tid >> 4;
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  uint32_t rank_c;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank_c));
  if (m < MT) {
    const float part = ((red[0][r][m] + red[1][r][m]) + red[2][r][m]) + red[3][r][m];
    uint32_t dst;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
                 : "=r"(dst) : "r"((uint32_t)__cvta_generic_to_shared(&rs[rank_c][r % R][m])), "r"(r / R));
    asm volatile("st.shared::cluster.f32 [%0], %1;" ::"r"(dst), "f"(part) : "memory");
  }
  asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
  if (tid < R * MT) {
    const int rr = tid % R, mm = tid / R;
    float v = 0.f;
#pragma unroll
    for (int k = 0; k < CS; ++k) v += rs[k][rr][mm];
    y[(size_t)mm * ldy + n0 + R * rank_c + rr] = v;
  }
}

#define INST_BIG(MT)                                                                                          \
  extern "C" __global__ void __launch_bounds__(128, 3)                                                       \
      q38_hcdown_m##MT(const __nv_bfloat16* x, int ldx, const __nv_bfloat16* w, int ldw, __nv_bfloat16* y,     \
                       int ldy, int rank, float inv_hc, int flags) {                                         \
    hcdown16<MT, 10>(x, ldx, w, ldw, y, ldy, rank, inv_hc, flags);                                           \
  }                                                                                                           \
  extern "C" __global__ void __launch_bounds__(128, 3)                                                       \
      q38_hcup_m##MT(const __nv_bfloat16* lr, int ldl, const __nv_bfloat16* w, const __nv_bfloat16* xn,       \
                     int ldxn, __nv_bfloat16* y, int ldy, int D, int flags) {                                \
    hcup<MT, 10>(lr, ldl, w, xn, ldxn, y, ldy, D, flags);                                                    \
  }                                                                                                           \
  extern "C" __global__ void __launch_bounds__(128, 3)                                                       \
      q38_router_m##MT(const __nv_bfloat16* x, int ldx, const __nv_bfloat16* w, int ldw, float* y, int ldy) {  \
    router16<MT, 5, 4>(x, ldx, w, ldw, y, ldy);                                                              \
  }

// ---------------------------------------------------------------------------------------------------------------
// M = 9..16 (round 21, tree verify of 9..16 nodes): a second n = 8 MMA tile over the same register-resident weights
// (tokens 8..15), so each weight is still read once. Per token the summation order is that of the M = 5..8 kernels
// (same k16 order, same 4-warp sum, same cluster reduce-scatter in rank order), so token m of an M = 9..16 launch is
// bit-identical to the same token in an M = 8 launch over rows {8 * (m / 8) ...}.
// hcdown16: the x tile stays [8][KS] (20 KB, as M = 8): tokens 0..7 are staged and multiplied, then tokens 8..MT-1
// overwrite the same tile (one extra L2 round trip instead of 40 KB of shared memory; the 32 KB carveout and one-wave
// residency of the 168 CTAs are kept). hcup16 / router16 stage all MT rows at once (10 / 20 KB).
template <int MT, int NP>
DEVI void hcdown16(const __nv_bfloat16* __restrict__ x, int ldx, const __nv_bfloat16* __restrict__ w, int ldw,
                   __nv_bfloat16* __restrict__ y, int ldy, int rank, float inv_hc, int flags) {
  static_assert(MT > 4 && MT <= 16, "");
  constexpr int NT = (MT + 7) / 8;
  constexpr int QK = NP * 32, KS = 4 * QK;
  __shared__ float red[4][16][MT];
  __shared__ float rs[8][2][MT];  // [source rank][own row][token]
  if (flags & 1) asm volatile("griddepcontrol.launch_dependents;");
  if (flags & 2) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  const int tid = threadIdx.x, q = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int n0 = blockIdx.x * 16, kc = blockIdx.y * KS, kq = kc + q * QK;
  uint4 wr[2][NP];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const __nv_bfloat16* wp = w + (size_t)(n0 + g + 8 * h) * ldw + kq + 8 * t;
#pragma unroll
    for (int p = 0; p < NP; ++p) wr[h][p] = ldg_w16(wp + 32 * p);
  }
  pinned_wait(wr);
  // x B fragments of both token tiles straight from global (tokens g and 8 + g; zero beyond MT)
  uint2 xb[NT][NP][2];
#pragma unroll
  for (int tt = 0; tt < NT; ++tt) {
    const int tok = 8 * tt + g;
    const __nv_bfloat16* xp = x + (size_t)(tok < MT ? tok : 0) * ldx + kq + 8 * t;
#pragma unroll
    for (int p = 0; p < NP; ++p)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        xb[tt][p][h] = tok < MT ? *reinterpret_cast<const uint2*>(xp + 32 * p + 4 * h) : make_uint2(0, 0);
      }
  }
  float acc[2][4] = {};
#pragma unroll
  for (int tt = 0; tt < NT; ++tt)
#pragma unroll
    for (int p = 0; p < NP; ++p)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const uint32_t a0 = h ? wr[0][p].z : wr[0][p].x, a2 = h ? wr[0][p].w : wr[0][p].y;
        const uint32_t a1 = h ? wr[1][p].z : wr[1][p].x, a3 = h ? wr[1][p].w : wr[1][p].y;
        mma_bf16(acc[tt], a0, a1, a2, a3, xb[tt][p][h].x, xb[tt][p][h].y);
      }
#pragma unroll
  for (int tt = 0; tt < 2; ++tt)
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int r = g + 8 * (e >> 1), m = 8 * tt + 2 * t + (e & 1);
      if (m < MT) red[q][r][m] = acc[tt][e];
    }
  __syncthreads();
  const int r = tid & 15, mb = tid >> 4;
  if (flags & 2) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  uint32_t rank_c;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank_c));
#pragma unroll
  for (int tt = 0; tt < 2; ++tt) {
    const int m = mb + 8 * tt;
    if (m < MT) {
      const float part = ((red[0][r][m] + red[1][r][m]) + red[2][r][m]) + red[3][r][m];
      uint32_t dst;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
                   : "=r"(dst) : "r"((uint32_t)__cvta_generic_to_shared(&rs[rank_c][r & 1][m])), "r"(r >> 1));
      asm volatile("st.shared::cluster.f32 [%0], %1;" ::"r"(dst), "f"(part) : "memory");
    }
  }
  asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
  if (tid < 2 * MT) {
    const int rr = tid & 1, mm = tid >> 1;
    float v = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) v += rs[k][rr][mm];
    const int n = n0 + 2 * rank_c + rr;
    const __nv_bfloat16 vb = __float2bfloat16_rn(v);
    if (n < rank) {
      const float z = __bfloat162float(vb) * inv_hc;
      y[(size_t)mm * ldy + n] = __float2bfloat16_rn(z * sigmoid_approx(z));
    } else {
      y[(size_t)mm * ldy + n] = vb;
    }
  }
}

template <int MT, int NP>
DEVI void hcup16(const __nv_bfloat16* __restrict__ lr, int ldl, const __nv_bfloat16* __restrict__ w,
                 const __nv_bfloat16* __restrict__ xn, int ldxn, __nv_bfloat16* __restrict__ y, int ldy, int D,
                 int flags) {
  static_assert(MT > 8 && MT <= 16, "");
  constexpr int R = NP * 32;
  __shared__ __align__(16) __nv_bfloat16 ls[MT][R];
  __shared__ float red[4][16][MT];
  if (flags & 1) asm volatile("griddepcontrol.launch_dependents;");
  const int tid = threadIdx.x, q = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int d0 = blockIdx.x * 16;
  uint4 wr[2][NP];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const __nv_bfloat16* wp = w + (size_t)(q * D + d0 + g + 8 * h) * R + 8 * t;
#pragma unroll
    for (int p = 0; p < NP; ++p) wr[h][p] = ldg_w16(wp + 32 * p);
  }
  pinned_wait(wr);
  float xv[2][4];
#pragma unroll
  for (int tt = 0; tt < 2; ++tt)
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int r = g + 8 * (e >> 1), m = 8 * tt + 2 * t + (e & 1);
      xv[tt][e] = m < MT ? __bfloat162float(xn[(size_t)m * ldxn + q * D + d0 + r]) : 0.f;
    }
  constexpr int XV = MT * R / 8, XPT = (XV + 127) / 128;
#pragma unroll
  for (int i = 0; i < XPT; ++i) {
    const int v = tid + 128 * i;
    if (XV % 128 == 0 || v < XV) {
      const int m = v / (R / 8), c = (v % (R / 8)) * 8;
      cp16(&ls[m][c], lr + (size_t)m * ldl + c);
    }
  }
  cp_wait();
  __syncthreads();
  float acc[2][4] = {};
  mma_tile<NP>(acc[0], wr, &ls[g][8 * t], true);
  const bool tok1 = 8 + g < MT;
  mma_tile<NP>(acc[1], wr, &ls[tok1 ? 8 + g : 0][8 * t], tok1);
#pragma unroll
  for (int tt = 0; tt < 2; ++tt)
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int r = g + 8 * (e >> 1), m = 8 * tt + 2 * t + (e & 1);
      if (m < MT) {
        const float gb = __bfloat162float(__float2bfloat16_rn(acc[tt][e]));
        red[q][r][m] = (1.0f / (1.0f + __expf(-gb))) * xv[tt][e];
      }
    }
  __syncthreads();
  const int r = tid & 15, mb = tid >> 4;
#pragma unroll
  for (int tt = 0; tt < 2; ++tt) {
    const int m = mb + 8 * tt;
    if (m < MT)
      y[(size_t)m * ldy + d0 + r] =
          __float2bfloat16_rn((((red[0][r][m] + red[1][r][m]) + red[2][r][m]) + red[3][r][m]) * 0.25f);
  }
}

template <int MT, int NP, int CS>
DEVI void router16(const __nv_bfloat16* __restrict__ x, int ldx, const __nv_bfloat16* __restrict__ w, int ldw,
                   float* __restrict__ y, int ldy) {
  static_assert(MT > 4 && MT <= 16 && 16 % CS == 0, "");
  constexpr int QK = NP * 32, KS = 4 * QK, R = 16 / CS;
  __shared__ float red[4][16][MT];
  __shared__ float rs[CS][R][MT];
  asm volatile("griddepcontrol.launch_dependents;");
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  const int tid = threadIdx.x, q = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int n0 = blockIdx.x * 16, kc = blockIdx.y * KS, kq = kc + q * QK;
  uint4 wr[2][NP];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const __nv_bfloat16* wp = w + (size_t)(n0 + g + 8 * h) * ldw + kq + 8 * t;
#pragma unroll
    for (int p = 0; p < NP; ++p) wr[h][p] = ldg_w16(wp + 32 * p);
  }
  pinned_wait(wr);
  float acc[2][4] = {};
  const bool tok1 = 8 + g < MT;
  mma_tile_g<NP>(acc[0], wr, x + (size_t)g * ldx + kq + 8 * t, true);
  if constexpr (MT > 8) mma_tile_g<NP>(acc[1], wr, x + (size_t)(tok1 ? 8 + g : 0) * ldx + kq + 8 * t, tok1);
#pragma unroll
  for (int tt = 0; tt < 2; ++tt)
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int r = g + 8 * (e >> 1), m = 8 * tt + 2 * t + (e & 1);
      if (m < MT) red[q][r][m] = acc[tt][e];
    }
  __syncthreads();
  const int r = tid & 15, mb = tid >> 4;
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  uint32_t rank_c;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank_c));
#pragma unroll
  for (int tt = 0; tt < 2; ++tt) {
    const int m = mb + 8 * tt;
    if (m < MT) {
      const float part = ((red[0][r][m] + red[1][r][m]) + red[2][r][m]) + red[3][r][m];
      uint32_t dst;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
                   : "=r"(dst) : "r"((uint32_t)__cvta_generic_to_shared(&rs[rank_c][r % R][m])), "r"(r / R));
      asm volatile("st.shared::cluster.f32 [%0], %1;" ::"r"(dst), "f"(part) : "memory");
    }
  }
  asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
  if (tid < R * MT) {
    const int rr = tid % R, mm = tid / R;
    float v = 0.f;
#pragma unroll
    for (int k = 0; k < CS; ++k) v += rs[k][rr][mm];
    y[(size_t)mm * ldy + n0 + R * rank_c + rr] = v;
  }
}

#define INST_16(MT)                                                                                           \
  extern "C" __global__ void __launch_bounds__(128, 2)                                                       \
      q38_hcdown_m##MT(const __nv_bfloat16* x, int ldx, const __nv_bfloat16* w, int ldw, __nv_bfloat16* y,     \
                       int ldy, int rank, float inv_hc, int flags) {                                         \
    hcdown16<MT, 10>(x, ldx, w, ldw, y, ldy, rank, inv_hc, flags);                                           \
  }                                                                                                           \
  extern "C" __global__ void __launch_bounds__(128, 3)                                                       \
      q38_hcup_m##MT(const __nv_bfloat16* lr, int ldl, const __nv_bfloat16* w, const __nv_bfloat16* xn,       \
                     int ldxn, __nv_bfloat16* y, int ldy, int D, int flags) {                                \
    hcup16<MT, 10>(lr, ldl, w, xn, ldxn, y, ldy, D, flags);                                                  \
  }                                                                                                           \
  extern "C" __global__ void __launch_bounds__(128, 3)                                                       \
      q38_router_m##MT(const __nv_bfloat16* x, int ldx, const __nv_bfloat16* w, int ldw, float* y, int ldy) {  \
    router16<MT, 5, 4>(x, ldx, w, ldw, y, ldy);                                                              \
  }
INST_16(9)
INST_16(10)
INST_16(11)
INST_16(12)
INST_16(13)
INST_16(14)
INST_16(15)
INST_16(16)
INST_BIG(5)
INST_BIG(6)
INST_BIG(7)
INST_BIG(8)
