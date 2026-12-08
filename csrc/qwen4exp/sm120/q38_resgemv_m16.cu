// r21 (round 21 dense): q38_resgemv_m16.cu = q38_resgemv_m8.cu (unchanged M = 1..8 kernels) + M = 9..16 at the end.
// R4-1: register-resident MXFP8 W8A16 GEMV for the decode o_proj (SM120, M <= 4), extended to M <= 8 (round 19,
// tree verify of 5..8 tokens; versioned copy of q38_resgemv.cu, which stays the deployed source). The M = 1..4
// kernels are the unchanged resgemv() template below (same template arguments, same SASS as the deployed cubin);
// M = 5..8 use resgemv_big() at the end of the file.
//
// y[M, N] = x[M, K] (bf16) @ dequant(w[N, K] e4m3, s[N, K/32] e8m0)^T, fp32 accumulation, bf16 output.
// Dequant is the same exact bf16 value as q38_mxfp8_gemv (e4m3 -> f32, times 2^(s-127) built as (s << 23),
// rounded to bf16 without error); only the fp32 summation order differs (tensor-core k16 steps, fixed-order reductions).
//
// Each CTA loads its whole weight slice into registers BEFORE griddepcontrol.wait, so when launched with programmatic
// stream serialization behind a producer that triggers early (the GDN core kernel), the weight stream overlaps the
// producer and only the x load, the MMAs and the reductions remain after the dependency resolves. No dynamic shared
// memory and a 32 KB carveout preference, so CTAs co-reside with the GDN core and the P17 warm kernel.
//
// Tiling: CTA = 4 warps, 32 output rows x KS = 4 * NBLK * 64 input columns (grid = N/32 x K/KS, fixed-order split-K
// reduction by the last-arriving CTA). Warp q owns columns [q*NBLK*64, (q+1)*NBLK*64) of the CTA slice and both 16-row
// MMA tiles. Lane (g = lane/4, t = lane%4) holds rows {g, g+8} of each tile and, in every 64-column block, the 16
// physical columns [16t, 16t+16): one 16-byte load per row and block. In k16 step st of a block, the lane's logical
// mma.m16n8k16 columns {2t, 2t+1, 2t+8, 2t+9} map to physical columns 16t + 4st + {0, 1, 2, 3}; the x fragment uses the
// same mapping, so the dot product is over the right pairs. MMA "columns" are tokens (n = 8, tokens >= M are zero).
#include <cuda_bf16.h>
#include <stdint.h>

#define DEVI __device__ __forceinline__

DEVI uint4 ldg_w(const uint8_t* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

DEVI uint2 ldg_w8(const uint8_t* p) {
  uint2 v;
  asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}

DEVI uint32_t ldg_u32(const uint8_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

// two e4m3 (low 16 bits of `two`) -> bf16x2 (exact)
DEVI uint32_t cvt2(uint32_t two) {
  uint32_t h2, r;
  float lo, hi;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"((unsigned short)(two & 0xFFFF)));
  asm("{.reg .f16 a, b;\n\tmov.b32 {a, b}, %2;\n\tcvt.f32.f16 %0, a;\n\tcvt.f32.f16 %1, b;}"
      : "=f"(lo), "=f"(hi) : "r"(h2));
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}

// two e4m3 (low 16 bits of `two`) -> bf16x2 of e4m3 * sc (exact: sc is a power of two)
DEVI uint32_t deq2(uint32_t two, float sc) {
  uint32_t h2, r;
  float lo, hi;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"((unsigned short)(two & 0xFFFF)));
  asm("{.reg .f16 a, b;\n\tmov.b32 {a, b}, %2;\n\tcvt.f32.f16 %0, a;\n\tcvt.f32.f16 %1, b;}"
      : "=f"(lo), "=f"(hi) : "r"(h2));
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi * sc), "f"(lo * sc));
  return r;
}

DEVI void mma_bf16(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

DEVI long long gtimer() {
  long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

DEVI uint32_t word_of(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }

template <int MT, int NBLK, bool CL, bool DBG = false>
DEVI void resgemv(const __nv_bfloat16* __restrict__ x, int ldx, const uint8_t* __restrict__ w, int ldw,
                  const uint8_t* __restrict__ s, int lds, __nv_bfloat16* __restrict__ y, int ldy,
                  float* __restrict__ ws, int* __restrict__ cnt, int N) {
  constexpr int QK = NBLK * 64;  // columns per warp
  constexpr int KS = 4 * QK;     // columns per CTA
  constexpr int SW = NBLK / 2;   // scale words per row and warp (2 * NBLK bytes)
  __shared__ __align__(16) __nv_bfloat16 xs[MT][KS];
  float(*red)[32][MT] = reinterpret_cast<float(*)[32][MT]>(&xs[0][0]);  // reused after the MMAs (2 KB <= xs)
  __shared__ int last;
  __shared__ float clred[CL ? 4 : 1][MT][32];  // cluster variant: the leader CTA's slots for the 4 split-K partials
  const int tid = threadIdx.x, q = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int n0 = blockIdx.x * 32, kc = blockIdx.y * KS, kq = kc + q * QK;
  // DBG: per-CTA globaltimer stamps into ws (int64 [CTA][8]): entry, weights in, wait done, x staged, MMAs done, end
  long long* dbg = reinterpret_cast<long long*>(ws) + 8 * (blockIdx.y * gridDim.x + blockIdx.x);
  if constexpr (DBG) if (tid == 0) dbg[0] = gtimer();
  // all CTAs of a cluster must have started before distributed shared memory is accessed: arrive here, wait before
  // the first DSMEM store (without it, the cluster reduction faulted under PDL early launch in the HC down kernel)
  if constexpr (CL) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");

  // ---- independent of the producer: this lane's weights and scales into registers ----
  // per 64-column block j and 32-column half hb (= one MX scale block): bytes [8t, 8t+8) of the half
  uint2 wr[2][2][NBLK][2];
  uint32_t sw[2][2][SW];
#pragma unroll
  for (int T = 0; T < 2; ++T)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const size_t row = n0 + 16 * T + 8 * h + g;
      const uint8_t* wp = w + row * ldw + kq + 8 * t;
#pragma unroll
      for (int j = 0; j < NBLK; ++j)
#pragma unroll
        for (int hb = 0; hb < 2; ++hb) wr[T][h][j][hb] = ldg_w8(wp + 64 * j + 32 * hb);
      const uint8_t* sp = s + row * lds + kq / 32;
#pragma unroll
      for (int i = 0; i < SW; ++i) sw[T][h][i] = ldg_u32(sp + 4 * i);
    }
  // ptxas hoists a bare griddepcontrol.wait above the loads and sinks the loads into the MMA loop; a predicate computed
  // from every loaded word pins the order: all weights in registers, then the dependency wait.
  uint32_t dep = 0;
#pragma unroll
  for (int T = 0; T < 2; ++T)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
      for (int j = 0; j < NBLK; ++j) dep ^= wr[T][h][j][0].x ^ wr[T][h][j][0].y ^ wr[T][h][j][1].x ^ wr[T][h][j][1].y;
#pragma unroll
      for (int i = 0; i < SW; ++i) dep ^= sw[T][h][i];
    }
  if constexpr (DBG) if (tid == 0) dbg[1] = gtimer() + (dep == 0x5bd1e995);
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.u32 p, %0, 0x5bd1e995;\n\t@p griddepcontrol.wait;\n\t"
               "@!p griddepcontrol.wait;\n\t}" ::"r"(dep) : "memory");
  if constexpr (DBG) if (tid == 0) dbg[2] = gtimer();

  // ---- dependent part: x slice [MT, KS] -> shared memory ----
  constexpr int XV = MT * KS / 8, XPT = (XV + 127) / 128;
#pragma unroll
  for (int i = 0; i < XPT; ++i) {
    const int v = tid + 128 * i;
    if (XV % 128 == 0 || v < XV) {
      const int m = v / (KS / 8), c = (v % (KS / 8)) * 8;
      const uint32_t sa = (uint32_t)__cvta_generic_to_shared(&xs[m][c]);
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(sa), "l"(x + (size_t)m * ldx + kc + c) : "memory");
    }
  }
  asm volatile("cp.async.commit_group;\n\tcp.async.wait_group 0;" ::: "memory");
  __syncthreads();
  if constexpr (DBG) if (tid == 0) dbg[3] = gtimer();

  float acc[2][4] = {};
  const bool tok = g < MT;
  // step sub of half hb in block j: lane t's logical k {2t, 2t+1, 2t+8, 2t+9} = physical columns
  // 64j + 32hb + 8t + 4sub + {0, 1, 2, 3}: all 16 columns of a step lie in one MX block, so the scale is per row
  const __nv_bfloat16* xrow = &xs[tok ? g : 0][q * QK + 8 * t];
#pragma unroll
  for (int j = 0; j < NBLK; ++j)
#pragma unroll
    for (int hb = 0; hb < 2; ++hb) {
      const int sh = 8 * (2 * (j & 1) + hb);  // scale byte of block 2j + hb: word j/2
      float d[2][4] = {};
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        uint32_t b0 = 0, b1 = 0;
        if (tok) {
          const uint2 xv = *reinterpret_cast<const uint2*>(xrow + 64 * j + 32 * hb + 4 * sub);
          b0 = xv.x;
          b1 = xv.y;
        }
#pragma unroll
        for (int T = 0; T < 2; ++T) {
          const uint32_t w0 = sub ? wr[T][0][j][hb].y : wr[T][0][j][hb].x;
          const uint32_t w1 = sub ? wr[T][1][j][hb].y : wr[T][1][j][hb].x;
          mma_bf16(d[T], cvt2(w0), cvt2(w1), cvt2(w0 >> 16), cvt2(w1 >> 16), b0, b1);
        }
      }
#pragma unroll
      for (int T = 0; T < 2; ++T) {
        const float s0 = __uint_as_float(((sw[T][0][j >> 1] >> sh) & 0xFF) << 23);
        const float s1 = __uint_as_float(((sw[T][1][j >> 1] >> sh) & 0xFF) << 23);
        acc[T][0] = fmaf(d[T][0], s0, acc[T][0]);
        acc[T][1] = fmaf(d[T][1], s0, acc[T][1]);
        acc[T][2] = fmaf(d[T][2], s1, acc[T][2]);
        acc[T][3] = fmaf(d[T][3], s1, acc[T][3]);
      }
    }
  asm volatile("griddepcontrol.launch_dependents;");
  __syncthreads();  // xs is reused as the reduction buffer
  if constexpr (DBG) if (tid == 0) dbg[4] = gtimer();

  // ---- reductions in fixed order: 4 warps (column quarters), then the split-K CTAs ----
  // acc[T]: {0,1} -> row g, tokens 2t, 2t+1; {2,3} -> row g+8, tokens 2t, 2t+1
#pragma unroll
  for (int T = 0; T < 2; ++T)
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int r = 16 * T + g + 8 * (e >> 1), m = 2 * t + (e & 1);
      if (m < MT) red[q][r][m] = acc[T][e];
    }
  __syncthreads();
  const int r = tid & 31, m = tid >> 5;
  float part = 0.f;
  if (m < MT) part = ((red[0][r][m] + red[1][r][m]) + red[2][r][m]) + red[3][r][m];
  if (gridDim.y == 1) {
    if (m < MT) y[(size_t)m * ldy + n0 + r] = __float2bfloat16_rn(part);
    return;
  }
  if constexpr (CL) {
    // cluster (1, 4, 1) = the 4 split-K CTAs of this N tile: partials into rank 0's shared memory, one cluster barrier
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    uint32_t rank, dst;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
    const uint32_t local = (uint32_t)__cvta_generic_to_shared(&clred[rank][m < MT ? m : 0][r]);
    asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(dst) : "r"(local));
    if (m < MT) asm volatile("st.shared::cluster.f32 [%0], %1;" ::"r"(dst), "f"(part) : "memory");
    asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (rank == 0 && m < MT)
      y[(size_t)m * ldy + n0 + r] =
          __float2bfloat16_rn(((clred[0][m][r] + clred[1][m][r]) + clred[2][m][r]) + clred[3][m][r]);
    if constexpr (DBG) if (tid == 0) dbg[5] = gtimer();
    return;
  }
  if (m < MT) ws[((size_t)blockIdx.y * MT + m) * N + n0 + r] = part;
  __threadfence();
  __syncthreads();
  if (tid == 0) last = atomicAdd(&cnt[blockIdx.x], 1) == (int)gridDim.y - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  if (m < MT) {
    float tot = 0.f;
    for (int k = 0; k < (int)gridDim.y; ++k) tot += __ldcg(&ws[((size_t)k * MT + m) * N + n0 + r]);
    y[(size_t)m * ldy + n0 + r] = __float2bfloat16_rn(tot);
  }
  if (tid == 0) cnt[blockIdx.x] = 0;
}

#define INST(MT, NBLK)                                                                                         \
  extern "C" __global__ void __launch_bounds__(128, 3)                                                        \
      q38_resgemv_m##MT##_b##NBLK(const __nv_bfloat16* x, int ldx, const uint8_t* w, int ldw, const uint8_t* s, \
                                  int lds, __nv_bfloat16* y, int ldy, float* ws, int* cnt, int N) {           \
    resgemv<MT, NBLK, false>(x, ldx, w, ldw, s, lds, y, ldy, ws, cnt, N);                                      \
  }                                                                                                            \
  extern "C" __global__ void __launch_bounds__(128, 3)                                                        \
      q38_resgemv_cl_m##MT##_b##NBLK(const __nv_bfloat16* x, int ldx, const uint8_t* w, int ldw,                \
                                     const uint8_t* s, int lds, __nv_bfloat16* y, int ldy, float* ws, int* cnt, \
                                     int N) {                                                                 \
    resgemv<MT, NBLK, true>(x, ldx, w, ldw, s, lds, y, ldy, ws, cnt, N);                                       \
  }
INST(1, 6)
INST(2, 6)
INST(3, 6)
INST(4, 6)
// phase probe (cluster variant, M = 4): Q38_RESGEMV_DBG=1
extern "C" __global__ void __launch_bounds__(128, 3)
    q38_resgemv_dbg_cl_m4_b6(const __nv_bfloat16* x, int ldx, const uint8_t* w, int ldw, const uint8_t* s, int lds,
                            __nv_bfloat16* y, int ldy, float* ws, int* cnt, int N) {
  resgemv<4, 6, true, true>(x, ldx, w, ldw, s, lds, y, ldy, ws, cnt, N);
}

// ---------------------------------------------------------------------------------------------------------------
// M = 5..8 (round 19). The MMA already spans 8 tokens (n = 8, token = lane / 4), so the weight registers, the dequant
// and the MMAs are those of resgemv(); what grows with M is the x tile, the reduction buffers and the outputs per
// thread. A plain M = 8 instance of resgemv() would need 28 KB of shared memory per CTA (x 24 KB + cluster slots 4 KB),
// i.e. one CTA per SM under the 32 KB carveout: the 320 CTAs would no longer be resident in one wave, and the weights of
// the second wave could not stream while the producer runs. resgemv_big keeps the M <= 4 budget (<= 15 KB, two CTAs
// per SM next to the producer):
// - x is staged per warp in two K halves (warp q's [MT][QK/2] slice, 12 KB per CTA at M = 8) and consumed by the same
//   warp (cp.async + __syncwarp; no CTA barrier between the passes);
// - the per-warp partial sums (red) and the leader's cluster slots (clr) alias the x tile once the MMAs are done. The
//   cluster barrier is arrived on after this CTA's MMAs (instead of at entry) and waited on before the first DSMEM
//   store, so every CTA of the cluster has started (DSMEM rule of round 4) and no CTA writes into the leader's x tile
//   while the leader still reads it;
// - each thread reduces and stores tokens m and m + 4.
// Per token, the summation order is that of resgemv() (MX blocks in order, the 4 warps, then the split-K CTAs in
// order), so a token's outputs are bit-identical whatever M is.
// Measured alternatives (r19_probe_m8*.py, same-process A/B behind an early-triggering producer, warm L2): cluster
// arrive at entry with separate slots (fits M <= 7 only): -0.0..-0.4 us at M = 5; one K pass (16 KB at M = 5): +2 us
// (no longer two CTAs per SM next to the producer); reduce-scatter exchange (kernels/q38_resgemv_m8b.cu): +1.0..+1.8 us
// (its DSMEM stores are scattered 4-byte stores to 4 CTAs, while the gather below writes 128-byte rows).
template <int MT, int NBLK, bool CL>
DEVI void resgemv_big(const __nv_bfloat16* __restrict__ x, int ldx, const uint8_t* __restrict__ w, int ldw,
                      const uint8_t* __restrict__ s, int lds, __nv_bfloat16* __restrict__ y, int ldy,
                      float* __restrict__ ws, int* __restrict__ cnt, int N) {
  static_assert(MT > 4 && MT <= 8 && NBLK % 2 == 0, "resgemv_big: 4 < M <= 8, even NBLK");
  constexpr int QK = NBLK * 64;  // columns per warp
  constexpr int KS = 4 * QK;     // columns per CTA
  constexpr int SW = NBLK / 2;   // scale words per row and warp (2 * NBLK bytes)
  constexpr int HB = NBLK / 2;   // 64-column blocks per pass
  constexpr int QH = QK / 2;     // columns per warp and pass
  __shared__ __align__(16) __nv_bfloat16 xs[4][MT][QH];
  static_assert(2 * 4 * 32 * MT * sizeof(float) <= sizeof(xs), "red + clr must fit in the x tile");
  float(*red)[32][MT] = reinterpret_cast<float(*)[32][MT]>(&xs[0][0][0]);
  float(*clr)[MT][32] =
      reinterpret_cast<float(*)[MT][32]>(reinterpret_cast<char*>(&xs[0][0][0]) + 4 * 32 * MT * sizeof(float));
  __shared__ int last;
  const int tid = threadIdx.x, q = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int n0 = blockIdx.x * 32, kc = blockIdx.y * KS, kq = kc + q * QK;

  // ---- independent of the producer: this lane's weights and scales into registers (as resgemv) ----
  uint2 wr[2][2][NBLK][2];
  uint32_t sw[2][2][SW];
#pragma unroll
  for (int T = 0; T < 2; ++T)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const size_t row = n0 + 16 * T + 8 * h + g;
      const uint8_t* wp = w + row * ldw + kq + 8 * t;
#pragma unroll
      for (int j = 0; j < NBLK; ++j)
#pragma unroll
        for (int hb = 0; hb < 2; ++hb) wr[T][h][j][hb] = ldg_w8(wp + 64 * j + 32 * hb);
      const uint8_t* sp = s + row * lds + kq / 32;
#pragma unroll
      for (int i = 0; i < SW; ++i) sw[T][h][i] = ldg_u32(sp + 4 * i);
    }
  uint32_t dep = 0;
#pragma unroll
  for (int T = 0; T < 2; ++T)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
      for (int j = 0; j < NBLK; ++j) dep ^= wr[T][h][j][0].x ^ wr[T][h][j][0].y ^ wr[T][h][j][1].x ^ wr[T][h][j][1].y;
#pragma unroll
      for (int i = 0; i < SW; ++i) dep ^= sw[T][h][i];
    }
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.u32 p, %0, 0x5bd1e995;\n\t@p griddepcontrol.wait;\n\t"
               "@!p griddepcontrol.wait;\n\t}" ::"r"(dep) : "memory");

  // ---- dependent part, per warp and K half: x[MT, QH] -> this warp's tile, MMAs of its NBLK / 2 blocks ----
  float acc[2][4] = {};
  const bool tok = g < MT;
  constexpr int XV = MT * QH / 8, XPL = (XV + 31) / 32;  // 16-byte chunks per warp and pass; per lane
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    if (p) __syncwarp();  // every lane of the warp is done reading the first half before it is overwritten
#pragma unroll
    for (int i = 0; i < XPL; ++i) {
      const int v = lane + 32 * i;
      if (XV % 32 == 0 || v < XV) {
        const int m = v / (QH / 8), c = (v % (QH / 8)) * 8;
        const uint32_t sa = (uint32_t)__cvta_generic_to_shared(&xs[q][m][c]);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(sa), "l"(x + (size_t)m * ldx + kq + p * QH + c)
                     : "memory");
      }
    }
    asm volatile("cp.async.commit_group;\n\tcp.async.wait_group 0;" ::: "memory");
    __syncwarp();
    const __nv_bfloat16* xrow = &xs[q][tok ? g : 0][8 * t];
#pragma unroll
    for (int jj = 0; jj < HB; ++jj)
#pragma unroll
      for (int hb = 0; hb < 2; ++hb) {
        const int j = p * HB + jj;              // same block order as resgemv()
        const int sh = 8 * (2 * (j & 1) + hb);  // scale byte of block 2j + hb: word j/2
        float d[2][4] = {};
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          uint32_t b0 = 0, b1 = 0;
          if (tok) {
            const uint2 xv = *reinterpret_cast<const uint2*>(xrow + 64 * jj + 32 * hb + 4 * sub);
            b0 = xv.x;
            b1 = xv.y;
          }
#pragma unroll
          for (int T = 0; T < 2; ++T) {
            const uint32_t w0 = sub ? wr[T][0][j][hb].y : wr[T][0][j][hb].x;
            const uint32_t w1 = sub ? wr[T][1][j][hb].y : wr[T][1][j][hb].x;
            mma_bf16(d[T], cvt2(w0), cvt2(w1), cvt2(w0 >> 16), cvt2(w1 >> 16), b0, b1);
          }
        }
#pragma unroll
        for (int T = 0; T < 2; ++T) {
          const float s0 = __uint_as_float(((sw[T][0][j >> 1] >> sh) & 0xFF) << 23);
          const float s1 = __uint_as_float(((sw[T][1][j >> 1] >> sh) & 0xFF) << 23);
          acc[T][0] = fmaf(d[T][0], s0, acc[T][0]);
          acc[T][1] = fmaf(d[T][1], s0, acc[T][1]);
          acc[T][2] = fmaf(d[T][2], s1, acc[T][2]);
          acc[T][3] = fmaf(d[T][3], s1, acc[T][3]);
        }
      }
  }
  asm volatile("griddepcontrol.launch_dependents;");
  __syncthreads();  // all warps are done with the x tile: it becomes red / clr
  // cluster arrive only now (release: this CTA's reads of its x tile are ordered before any remote store into it)
  if constexpr (CL) asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");

  // ---- reductions in fixed order: 4 warps (column quarters), then the split-K CTAs ----
#pragma unroll
  for (int T = 0; T < 2; ++T)
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int r = 16 * T + g + 8 * (e >> 1), m = 2 * t + (e & 1);
      if (m < MT) red[q][r][m] = acc[T][e];
    }
  __syncthreads();
  const int r = tid & 31, m0 = tid >> 5, m1 = m0 + 4;  // tokens m0 (< 4 < MT) and m1 (when < MT)
  const bool has1 = m1 < MT;
  const float p0 = ((red[0][r][m0] + red[1][r][m0]) + red[2][r][m0]) + red[3][r][m0];
  const float p1 = has1 ? ((red[0][r][m1] + red[1][r][m1]) + red[2][r][m1]) + red[3][r][m1] : 0.f;
  if (gridDim.y == 1) {
    y[(size_t)m0 * ldy + n0 + r] = __float2bfloat16_rn(p0);
    if (has1) y[(size_t)m1 * ldy + n0 + r] = __float2bfloat16_rn(p1);
    return;
  }
  if constexpr (CL) {
    // cluster (1, 4, 1) = the 4 split-K CTAs of this N tile: partials into rank 0's clr slots, one cluster barrier
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    uint32_t rank, dst;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
    asm volatile("mapa.shared::cluster.u32 %0, %1, 0;"
                 : "=r"(dst) : "r"((uint32_t)__cvta_generic_to_shared(&clr[rank][m0][r])));
    asm volatile("st.shared::cluster.f32 [%0], %1;" ::"r"(dst), "f"(p0) : "memory");
    if (has1) {
      asm volatile("mapa.shared::cluster.u32 %0, %1, 0;"
                   : "=r"(dst) : "r"((uint32_t)__cvta_generic_to_shared(&clr[rank][m1][r])));
      asm volatile("st.shared::cluster.f32 [%0], %1;" ::"r"(dst), "f"(p1) : "memory");
    }
    asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (rank == 0) {
      y[(size_t)m0 * ldy + n0 + r] =
          __float2bfloat16_rn(((clr[0][m0][r] + clr[1][m0][r]) + clr[2][m0][r]) + clr[3][m0][r]);
      if (has1)
        y[(size_t)m1 * ldy + n0 + r] =
            __float2bfloat16_rn(((clr[0][m1][r] + clr[1][m1][r]) + clr[2][m1][r]) + clr[3][m1][r]);
    }
    return;
  }
  ws[((size_t)blockIdx.y * MT + m0) * N + n0 + r] = p0;
  if (has1) ws[((size_t)blockIdx.y * MT + m1) * N + n0 + r] = p1;
  __threadfence();
  __syncthreads();
  if (tid == 0) last = atomicAdd(&cnt[blockIdx.x], 1) == (int)gridDim.y - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  float tot0 = 0.f, tot1 = 0.f;
  for (int k = 0; k < (int)gridDim.y; ++k) {
    tot0 += __ldcg(&ws[((size_t)k * MT + m0) * N + n0 + r]);
    if (has1) tot1 += __ldcg(&ws[((size_t)k * MT + m1) * N + n0 + r]);
  }
  y[(size_t)m0 * ldy + n0 + r] = __float2bfloat16_rn(tot0);
  if (has1) y[(size_t)m1 * ldy + n0 + r] = __float2bfloat16_rn(tot1);
  if (tid == 0) cnt[blockIdx.x] = 0;
}

#define INST_BIG(MT, NBLK)                                                                                     \
  extern "C" __global__ void __launch_bounds__(128, 3)                                                        \
      q38_resgemv_m##MT##_b##NBLK(const __nv_bfloat16* x, int ldx, const uint8_t* w, int ldw, const uint8_t* s, \
                                  int lds, __nv_bfloat16* y, int ldy, float* ws, int* cnt, int N) {           \
    resgemv_big<MT, NBLK, false>(x, ldx, w, ldw, s, lds, y, ldy, ws, cnt, N);                                  \
  }                                                                                                            \
  extern "C" __global__ void __launch_bounds__(128, 3)                                                        \
      q38_resgemv_cl_m##MT##_b##NBLK(const __nv_bfloat16* x, int ldx, const uint8_t* w, int ldw,                \
                                     const uint8_t* s, int lds, __nv_bfloat16* y, int ldy, float* ws, int* cnt, \
                                     int N) {                                                                 \
    resgemv_big<MT, NBLK, true>(x, ldx, w, ldw, s, lds, y, ldy, ws, cnt, N);                                   \
  }
INST_BIG(5, 6)
INST_BIG(6, 6)
INST_BIG(7, 6)
INST_BIG(8, 6)

// ---------------------------------------------------------------------------------------------------------------
// M = 9..16 (round 21): resgemv_big run over two token tiles (tokens 0..7, then 8..MT-1) with the same register-resident
// weights (read once). Shared memory stays that of M = 8 (x tile [4][8][QH] = 12 KB, red / clr aliased into it), so two
// CTAs per SM under the 32 KB carveout and all 320 CTAs resident in one wave, as for M <= 8. Cost: two more per-warp x
// staging passes and a second cluster exchange. Per token the summation order is that of resgemv_big (MX blocks in
// order, 4 warps, split-K CTAs in order): token m of an M = 9..16 launch is bit-identical to the same token computed by
// the M = 8 kernel.
template <int MT, int NBLK, bool CL>
DEVI void resgemv16(const __nv_bfloat16* __restrict__ x, int ldx, const uint8_t* __restrict__ w, int ldw,
                    const uint8_t* __restrict__ s, int lds, __nv_bfloat16* __restrict__ y, int ldy,
                    float* __restrict__ ws, int* __restrict__ cnt, int N) {
  static_assert(MT > 8 && MT <= 16 && NBLK % 2 == 0, "resgemv16: 8 < M <= 16, even NBLK");
  constexpr int QK = NBLK * 64, KS = 4 * QK, SW = NBLK / 2, HB = NBLK / 2, QH = QK / 2;
  __shared__ __align__(16) __nv_bfloat16 xs[4][8][QH];
  static_assert(2 * 4 * 32 * 8 * sizeof(float) <= sizeof(xs), "red + clr (8 tokens) must fit in the x tile");
  float(*red)[32][8] = reinterpret_cast<float(*)[32][8]>(&xs[0][0][0]);
  float(*clr)[8][32] =
      reinterpret_cast<float(*)[8][32]>(reinterpret_cast<char*>(&xs[0][0][0]) + 4 * 32 * 8 * sizeof(float));
  __shared__ int last;
  const int tid = threadIdx.x, q = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int n0 = blockIdx.x * 32, kc = blockIdx.y * KS, kq = kc + q * QK;

  uint2 wr[2][2][NBLK][2];
  uint32_t sw[2][2][SW];
#pragma unroll
  for (int T = 0; T < 2; ++T)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const size_t row = n0 + 16 * T + 8 * h + g;
      const uint8_t* wp = w + row * ldw + kq + 8 * t;
#pragma unroll
      for (int j = 0; j < NBLK; ++j)
#pragma unroll
        for (int hb = 0; hb < 2; ++hb) wr[T][h][j][hb] = ldg_w8(wp + 64 * j + 32 * hb);
      const uint8_t* sp = s + row * lds + kq / 32;
#pragma unroll
      for (int i = 0; i < SW; ++i) sw[T][h][i] = ldg_u32(sp + 4 * i);
    }
  uint32_t dep = 0;
#pragma unroll
  for (int T = 0; T < 2; ++T)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
      for (int j = 0; j < NBLK; ++j) dep ^= wr[T][h][j][0].x ^ wr[T][h][j][0].y ^ wr[T][h][j][1].x ^ wr[T][h][j][1].y;
#pragma unroll
      for (int i = 0; i < SW; ++i) dep ^= sw[T][h][i];
    }
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.u32 p, %0, 0x5bd1e995;\n\t@p griddepcontrol.wait;\n\t"
               "@!p griddepcontrol.wait;\n\t}" ::"r"(dep) : "memory");

  float acc[2][2][4] = {};  // [token tile][row tile][frag]
#pragma unroll
  for (int tt = 0; tt < 2; ++tt) {
    const int mt = tt ? MT - 8 : 8;
    const bool tok = g < mt;
    const int XV = mt * QH / 8;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      if (tt || p) __syncwarp();  // every lane of the warp is done reading the previous pass
#pragma unroll
      for (int i = 0; i < (8 * QH / 8 + 31) / 32; ++i) {
        const int v = lane + 32 * i;
        if (v < XV) {
          const int m = v / (QH / 8), c = (v % (QH / 8)) * 8;
          const uint32_t sa = (uint32_t)__cvta_generic_to_shared(&xs[q][m][c]);
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                       ::"r"(sa), "l"(x + (size_t)(8 * tt + m) * ldx + kq + p * QH + c) : "memory");
        }
      }
      asm volatile("cp.async.commit_group;\n\tcp.async.wait_group 0;" ::: "memory");
      __syncwarp();
      const __nv_bfloat16* xrow = &xs[q][tok ? g : 0][8 * t];
#pragma unroll
      for (int jj = 0; jj < HB; ++jj)
#pragma unroll
        for (int hb = 0; hb < 2; ++hb) {
          const int j = p * HB + jj;
          const int sh = 8 * (2 * (j & 1) + hb);
          float d[2][4] = {};
#pragma unroll
          for (int sub = 0; sub < 2; ++sub) {
            uint32_t b0 = 0, b1 = 0;
            if (tok) {
              const uint2 xv = *reinterpret_cast<const uint2*>(xrow + 64 * jj + 32 * hb + 4 * sub);
              b0 = xv.x;
              b1 = xv.y;
            }
#pragma unroll
            for (int T = 0; T < 2; ++T) {
              const uint32_t w0 = sub ? wr[T][0][j][hb].y : wr[T][0][j][hb].x;
              const uint32_t w1 = sub ? wr[T][1][j][hb].y : wr[T][1][j][hb].x;
              mma_bf16(d[T], cvt2(w0), cvt2(w1), cvt2(w0 >> 16), cvt2(w1 >> 16), b0, b1);
            }
          }
#pragma unroll
          for (int T = 0; T < 2; ++T) {
            const float s0 = __uint_as_float(((sw[T][0][j >> 1] >> sh) & 0xFF) << 23);
            const float s1 = __uint_as_float(((sw[T][1][j >> 1] >> sh) & 0xFF) << 23);
            acc[tt][T][0] = fmaf(d[T][0], s0, acc[tt][T][0]);
            acc[tt][T][1] = fmaf(d[T][1], s0, acc[tt][T][1]);
            acc[tt][T][2] = fmaf(d[T][2], s1, acc[tt][T][2]);
            acc[tt][T][3] = fmaf(d[T][3], s1, acc[tt][T][3]);
          }
        }
    }
  }
  asm volatile("griddepcontrol.launch_dependents;");
  __syncthreads();  // all warps are done with the x tile: it becomes red / clr
  if constexpr (CL) asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");

  // ---- reductions per token tile, in the fixed order of resgemv_big ----
  const int r = tid & 31, m0 = tid >> 5, m1 = m0 + 4;  // tile-local tokens
  uint32_t rank = 0;
  if constexpr (CL) asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
#pragma unroll
  for (int tt = 0; tt < 2; ++tt) {
    const int mt = tt ? MT - 8 : 8;
    if (tt) __syncthreads();  // red of tile 0 consumed by every thread
#pragma unroll
    for (int T = 0; T < 2; ++T)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int rr = 16 * T + g + 8 * (e >> 1), m = 2 * t + (e & 1);
        if (m < mt) red[q][rr][m] = acc[tt][T][e];
      }
    __syncthreads();
    const bool has0 = m0 < mt, has1 = m1 < mt;
    const float p0 = has0 ? ((red[0][r][m0] + red[1][r][m0]) + red[2][r][m0]) + red[3][r][m0] : 0.f;
    const float p1 = has1 ? ((red[0][r][m1] + red[1][r][m1]) + red[2][r][m1]) + red[3][r][m1] : 0.f;
    const int g0 = 8 * tt + m0, g1 = 8 * tt + m1;  // global tokens
    if (gridDim.y == 1) {
      if (has0) y[(size_t)g0 * ldy + n0 + r] = __float2bfloat16_rn(p0);
      if (has1) y[(size_t)g1 * ldy + n0 + r] = __float2bfloat16_rn(p1);
      continue;
    }
    if constexpr (CL) {
      // tile 0: the arrive after the MMAs pairs with this wait (every CTA started, x tiles no longer read);
      // tile 1: the barrier closing tile 0 (leader done reading clr) precedes the new stores
      asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
      uint32_t dst;
      if (has0) {
        asm volatile("mapa.shared::cluster.u32 %0, %1, 0;"
                     : "=r"(dst) : "r"((uint32_t)__cvta_generic_to_shared(&clr[rank][m0][r])));
        asm volatile("st.shared::cluster.f32 [%0], %1;" ::"r"(dst), "f"(p0) : "memory");
      }
      if (has1) {
        asm volatile("mapa.shared::cluster.u32 %0, %1, 0;"
                     : "=r"(dst) : "r"((uint32_t)__cvta_generic_to_shared(&clr[rank][m1][r])));
        asm volatile("st.shared::cluster.f32 [%0], %1;" ::"r"(dst), "f"(p1) : "memory");
      }
      asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
      if (rank == 0) {
        if (has0)
          y[(size_t)g0 * ldy + n0 + r] =
              __float2bfloat16_rn(((clr[0][m0][r] + clr[1][m0][r]) + clr[2][m0][r]) + clr[3][m0][r]);
        if (has1)
          y[(size_t)g1 * ldy + n0 + r] =
              __float2bfloat16_rn(((clr[0][m1][r] + clr[1][m1][r]) + clr[2][m1][r]) + clr[3][m1][r]);
      }
      if (tt == 0) asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");  // leader done reading clr
      continue;
    }
    if (has0) ws[((size_t)blockIdx.y * MT + g0) * N + n0 + r] = p0;
    if (has1) ws[((size_t)blockIdx.y * MT + g1) * N + n0 + r] = p1;
  }
  if (gridDim.y == 1) return;
  if constexpr (CL) return;
  __threadfence();
  __syncthreads();
  if (tid == 0) last = atomicAdd(&cnt[blockIdx.x], 1) == (int)gridDim.y - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
#pragma unroll
  for (int mm = m0; mm < MT; mm += 4) {
    float tot = 0.f;
    for (int k = 0; k < (int)gridDim.y; ++k) tot += __ldcg(&ws[((size_t)k * MT + mm) * N + n0 + r]);
    y[(size_t)mm * ldy + n0 + r] = __float2bfloat16_rn(tot);
  }
  if (tid == 0) cnt[blockIdx.x] = 0;
}

#define INST_16(MT, NBLK)                                                                                      \
  extern "C" __global__ void __launch_bounds__(128, 3)                                                        \
      q38_resgemv_m##MT##_b##NBLK(const __nv_bfloat16* x, int ldx, const uint8_t* w, int ldw, const uint8_t* s, \
                                  int lds, __nv_bfloat16* y, int ldy, float* ws, int* cnt, int N) {           \
    resgemv16<MT, NBLK, false>(x, ldx, w, ldw, s, lds, y, ldy, ws, cnt, N);                                    \
  }                                                                                                            \
  extern "C" __global__ void __launch_bounds__(128, 3)                                                        \
      q38_resgemv_cl_m##MT##_b##NBLK(const __nv_bfloat16* x, int ldx, const uint8_t* w, int ldw,                \
                                     const uint8_t* s, int lds, __nv_bfloat16* y, int ldy, float* ws, int* cnt, \
                                     int N) {                                                                 \
    resgemv16<MT, NBLK, true>(x, ldx, w, ldw, s, lds, y, ldy, ws, cnt, N);                                     \
  }
INST_16(9, 6)
INST_16(10, 6)
INST_16(11, 6)
INST_16(12, 6)
INST_16(13, 6)
INST_16(14, 6)
INST_16(15, 6)
INST_16(16, 6)
