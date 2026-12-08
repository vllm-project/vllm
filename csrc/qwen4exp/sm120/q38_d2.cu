// q38_d2.cu (round 21 dense2, 2026-12-01): dense target GEMMs of the Qwen3.8 tree verify, M = 1..16, SM120 (sm_120a:
// warp mma.sync only). New kernels next to the deployed resident ones (kernels/q38_resgemv_m16c.cu, q38_reshc_m16.cu),
// same dtypes, same dequantisation, same fp32 summation tree per output (bit-identical per token).
//
// Why: in the model the resident kernels load their weight slice into registers before griddepcontrol.wait (while the
// producer runs), so what remains on the critical path after the dependency resolves is the activation (x) load, the
// MMAs and the split-K reduction. In the deployed kernels every CTA covers few output rows over a long K range, so x is
// re-read from L2 once per row tile: o_proj 80 row tiles x [M][1536] per CTA = 15.7 MB of L2 reads at M = 16 (as much
// as the weights), loaded per warp into registers (228 registers at M = 16). Here a CTA covers 4 x more rows over a
// 4 x shorter K chunk (the same weight bytes per CTA and per lane), so the x chunk is staged ONCE per CTA in shared
// memory (12 KB at M = 16, read by all 4 warps through conflict-free 8-byte LDS) and x L2 traffic drops 4 x; registers
// and shared memory no longer grow with M (x is not held in registers).
//
// d2_oproj (y[M, 2560] = x[M, 6144] bf16 @ dequant(w e4m3, s e8m0 per 32)^T, fp32 accumulation, bf16 out):
//   chunk c = blockIdx.y (0..15) = columns [384 c, 384 c + 384); old kernel: rank r = c / 4 (1536 columns), warp q = c % 4.
//   CTA = 4 warps, warp w = rows n0 + 32 w + [0, 32) (two 16-row MMA tiles), n0 = 128 blockIdx.x; grid (20, 16).
//   Per lane: identical weight fragments, k16 order and per-32-column scale FMA as resgemv16c / resgemv_big, so the
//   chunk partial of every output is bit-identical. Reduction tree as deployed: rank partial = ((q0 + q1) + q2) + q3,
//   output = ((p0 + p1) + p2) + p3, rounded to bf16 once.
//   CS = 16: one cluster (1, 16, 1) holds all 16 chunks of a 128-row group; CTA k owns rows 8k .. 8k + 7 and pulls
//            their partials from the 16 CTAs (DSMEM v4 loads), no global round trip. CS = 4: cluster = the 4 quarters of a rank (DSMEM, CTA k owns
//            32 rows), then the 4 rank partials through a global workspace, summed in rank order by the last-arriving
//            rank (counter per 32-row block, reset by that CTA).
//   Weights + scales in registers before griddepcontrol.wait (pinned by a predicate on every loaded word, as deployed);
//   launch_dependents after the MMAs (as deployed). Shared memory 12 KB (x chunk, reused as the reduce buffer after a
//   cluster barrier); two CTAs per SM (320 CTAs, one wave), within the 32 KB carveout.
#include <cuda_bf16.h>
#include <stdint.h>

#define DEVI __device__ __forceinline__

DEVI uint2 ldg_w8(const void* p) {
  uint2 v;
  asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}

DEVI uint4 ldg_w16(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

DEVI uint32_t ldg_u32(const void* p) {
  uint32_t v;
  asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

// two e4m3 (low 16 bits of `two`) -> bf16x2 (exact), as q38_resgemv_m16c.cu
DEVI uint32_t cvt2(uint32_t two) {
  uint32_t h2, r;
  float lo, hi;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"((unsigned short)(two & 0xFFFF)));
  asm("{.reg .f16 a, b;\n\tmov.b32 {a, b}, %2;\n\tcvt.f32.f16 %0, a;\n\tcvt.f32.f16 %1, b;}"
      : "=f"(lo), "=f"(hi) : "r"(h2));
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}

DEVI void mma_bf16(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

DEVI void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}

DEVI uint32_t cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

DEVI void st_cluster(const float* local, uint32_t rank, float v) {
  uint32_t dst;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
               : "=r"(dst) : "r"((uint32_t)__cvta_generic_to_shared(local)), "r"(rank));
  asm volatile("st.shared::cluster.f32 [%0], %1;" ::"r"(dst), "f"(v) : "memory");
}

// x chunk in shared memory as 8-byte units (4 bf16); unit s of each 16-unit (128-byte) line of row r is stored at
// s ^ swz(r): lane (g, t) of an MMA step reads units 8hb + 2t + sub of rows g / 8 + g -> two wavefronts, no conflict.
DEVI int swz(int row) { return (row & 1) | ((row & 2) << 2); }

// stage x[0 .. MT-1][k0 .. k0 + 4 * UNITS) into xs (rows MT .. 8 * NT - 1 zero); plain 8-byte loads (all in flight)
template <int MT, int NT, int UNITS>
DEVI void stage_x(uint2* xs, const __nv_bfloat16* __restrict__ x, int ldx, int k0, int tid) {
  constexpr int TOT = 8 * NT * UNITS, PT = (TOT + 127) / 128;
  uint2 v[PT];
#pragma unroll
  for (int i = 0; i < PT; ++i) {
    const int idx = tid + 128 * i, row = idx / UNITS, u = idx % UNITS;
    v[i] = make_uint2(0, 0);
    if ((TOT % 128 == 0 || idx < TOT) && row < MT)
      v[i] = *reinterpret_cast<const uint2*>(x + (size_t)row * ldx + k0 + 4 * u);
  }
#pragma unroll
  for (int i = 0; i < PT; ++i) {
    const int idx = tid + 128 * i, row = idx / UNITS, u = idx % UNITS;
    if (TOT % 128 == 0 || idx < TOT) xs[row * UNITS + (u ^ swz(row))] = v[i];
  }
}

DEVI uint2 lds_x(const uint2* xs, int row, int units, int u) {
  return xs[row * units + (u ^ swz(row))];
}

// ================================================================================================= o_proj
DEVI long long gtimer() {
  long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

// DBG: per-CTA globaltimer stamps into ws (int64 [CTA][8]): entry, weights in registers, wait done, x staged, MMAs
// done (warp 0), partials visible cluster-wide, reduced + stored, end (CS = 16 only: ws is unused there)
template <int MT, int CS, bool DBG = false>
DEVI void d2_oproj(const __nv_bfloat16* __restrict__ x, int ldx, const uint8_t* __restrict__ w, int ldw,
                   const uint8_t* __restrict__ s, int lds, __nv_bfloat16* __restrict__ y, int ldy,
                   float* __restrict__ ws, int* __restrict__ cnt) {
  static_assert(MT >= 1 && MT <= 16 && (CS == 4 || CS == 16), "");
  constexpr int NBLK = 6, QK = NBLK * 64, SW = NBLK / 2, NT = (MT + 7) / 8, UNITS = QK / 4;  // 96 units per row
  __shared__ __align__(16) uint2 xs[8 * NT * UNITS];   // 6 / 12 KB; reused for the partials after the MMAs
  const int tid = threadIdx.x, wq = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int n0 = blockIdx.x * 128 + 32 * wq, c = blockIdx.y, kq = c * QK;
  long long* dbg = reinterpret_cast<long long*>(ws) + 8 * (blockIdx.y * gridDim.x + blockIdx.x);
  if constexpr (DBG) if (tid == 0) dbg[0] = gtimer();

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
  if constexpr (DBG) if (tid == 0) dbg[1] = gtimer() + (dep == 0x5bd1e995);
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.u32 p, %0, 0x5bd1e995;\n\t@p griddepcontrol.wait;\n\t"
               "@!p griddepcontrol.wait;\n\t}" ::"r"(dep) : "memory");
  if constexpr (DBG) if (tid == 0) dbg[2] = gtimer();

  stage_x<MT, NT, UNITS>(xs, x, ldx, kq, tid);
  __syncthreads();
  if constexpr (DBG) if (tid == 0) dbg[3] = gtimer();

  float acc[NT][2][4] = {};
#pragma unroll
  for (int j = 0; j < NBLK; ++j)
#pragma unroll
    for (int hb = 0; hb < 2; ++hb) {
      const int sh = 8 * (2 * (j & 1) + hb);
      float d[NT][2][4] = {};
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int u = 16 * j + 8 * hb + 2 * t + sub;
        uint2 xb[NT];
#pragma unroll
        for (int tt = 0; tt < NT; ++tt) xb[tt] = lds_x(xs, 8 * tt + g, UNITS, u);
#pragma unroll
        for (int T = 0; T < 2; ++T) {
          const uint32_t w0 = sub ? wr[T][0][j][hb].y : wr[T][0][j][hb].x;
          const uint32_t w1 = sub ? wr[T][1][j][hb].y : wr[T][1][j][hb].x;
          const uint32_t a0 = cvt2(w0), a1 = cvt2(w1), a2 = cvt2(w0 >> 16), a3 = cvt2(w1 >> 16);
#pragma unroll
          for (int tt = 0; tt < NT; ++tt) mma_bf16(d[tt][T], a0, a1, a2, a3, xb[tt].x, xb[tt].y);
        }
      }
#pragma unroll
      for (int tt = 0; tt < NT; ++tt)
#pragma unroll
        for (int T = 0; T < 2; ++T) {
          const float s0 = __uint_as_float(((sw[T][0][j >> 1] >> sh) & 0xFF) << 23);
          const float s1 = __uint_as_float(((sw[T][1][j >> 1] >> sh) & 0xFF) << 23);
          acc[tt][T][0] = fmaf(d[tt][T][0], s0, acc[tt][T][0]);
          acc[tt][T][1] = fmaf(d[tt][T][1], s0, acc[tt][T][1]);
          acc[tt][T][2] = fmaf(d[tt][T][2], s1, acc[tt][T][2]);
          acc[tt][T][3] = fmaf(d[tt][T][3], s1, acc[tt][T][3]);
        }
    }
  asm volatile("griddepcontrol.launch_dependents;");
  if constexpr (DBG) if (tid == 0) dbg[4] = gtimer() + (acc[0][0][0] == 1.2345f);

  // Cluster reduction by remote LOADS (v1 pushed every partial with a 4-byte st.shared::cluster: 16 x more DSMEM
  // transactions, and the kernel slowed down ~3 us per token). Each CTA stores its [128 rows][MP] partials locally (in
  // the x chunk, after all its warps finished the MMAs), then the owner of each row slice pulls the 16-byte quads of
  // every source CTA (ld.shared::cluster.v4) and sums them in the deployed tree order with width-16 / width-4 shuffles.
  constexpr int MP = 8 * NT;
  static_assert(128 * MP * 4 <= (int)sizeof(xs), "partials must fit in the x chunk");
  float* part = reinterpret_cast<float*>(xs);  // [128 rows][MP]
  __syncthreads();
#pragma unroll
  for (int tt = 0; tt < NT; ++tt)
#pragma unroll
    for (int T = 0; T < 2; ++T)
#pragma unroll
      for (int e = 0; e < 4; ++e)
        part[(32 * wq + 16 * T + g + 8 * (e >> 1)) * MP + 8 * tt + 2 * t + (e & 1)] = acc[tt][T][e];
  cluster_sync();  // partials of every CTA visible cluster-wide
  if constexpr (DBG) if (tid == 0) dbg[5] = gtimer();
  const uint32_t me = cluster_rank();  // == c % CS
  const uint32_t pbase = (uint32_t)__cvta_generic_to_shared(part);
  constexpr int QPR = MP / 4;  // 16-byte quads per row
  if constexpr (CS == 16) {
    // owner of rows 8 me .. 8 me + 7: groups (row i, quad j); 16 lanes per group, lane = source chunk
    const int src = tid & 15, grp = tid >> 4;
    constexpr int NP = 8 * QPR / 8;  // passes
    float v[NP][4];
#pragma unroll
    for (int pass = 0; pass < NP; ++pass) {  // all remote loads in flight before the first use
      const int G = 8 * pass + grp, i = G / QPR, j = G % QPR;
      uint32_t ra;
      asm("mapa.shared::cluster.u32 %0, %1, %2;"
          : "=r"(ra) : "r"(pbase + (uint32_t)(((8 * me + i) * MP + 4 * j) * 4)), "r"(src));
      asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];"
                   : "=f"(v[pass][0]), "=f"(v[pass][1]), "=f"(v[pass][2]), "=f"(v[pass][3]) : "r"(ra));
    }
#pragma unroll
    for (int pass = 0; pass < NP; ++pass) {
      const int G = 8 * pass + grp, i = G / QPR, j = G % QPR;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float q1 = __shfl_down_sync(0xffffffffu, v[pass][k], 1, 16);
        const float q2 = __shfl_down_sync(0xffffffffu, v[pass][k], 2, 16);
        const float q3 = __shfl_down_sync(0xffffffffu, v[pass][k], 3, 16);
        const float p = ((v[pass][k] + q1) + q2) + q3;  // rank partial at src % 4 == 0
        const float p1 = __shfl_down_sync(0xffffffffu, p, 4, 16);
        const float p2 = __shfl_down_sync(0xffffffffu, p, 8, 16);
        const float p3 = __shfl_down_sync(0xffffffffu, p, 12, 16);
        const int m = 4 * j + k;
        if (src == 0 && m < MT)
          y[(size_t)m * ldy + blockIdx.x * 128 + 8 * me + i] = __float2bfloat16_rn(((p + p1) + p2) + p3);
      }
    }
    if constexpr (DBG) if (tid == 0) dbg[6] = gtimer();
    // no CTA may exit while others still read its shared memory
    asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
    if constexpr (DBG) if (tid == 0) dbg[7] = gtimer();
  } else {
    // owner of rows 32 me .. 32 me + 31 of rank r = c / 4: rank partial (4 lanes per group, lane = quarter), then the
    // 4 ranks through global memory, summed in rank order by the last-arriving rank
    __shared__ int last;
    const int src = tid & 3, grp = tid >> 2, r = c / 4, rowblk = blockIdx.x * 4 + me;
    constexpr int NP = 32 * QPR / 32;
    float v[NP][4];
#pragma unroll
    for (int pass = 0; pass < NP; ++pass) {
      const int G = 32 * pass + grp, i = G / QPR, j = G % QPR;
      uint32_t ra;
      asm("mapa.shared::cluster.u32 %0, %1, %2;"
          : "=r"(ra) : "r"(pbase + (uint32_t)(((32 * me + i) * MP + 4 * j) * 4)), "r"(src));
      asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];"
                   : "=f"(v[pass][0]), "=f"(v[pass][1]), "=f"(v[pass][2]), "=f"(v[pass][3]) : "r"(ra));
    }
#pragma unroll
    for (int pass = 0; pass < NP; ++pass) {
      const int G = 32 * pass + grp, i = G / QPR, j = G % QPR;
      float o[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float q1 = __shfl_down_sync(0xffffffffu, v[pass][k], 1, 4);
        const float q2 = __shfl_down_sync(0xffffffffu, v[pass][k], 2, 4);
        const float q3 = __shfl_down_sync(0xffffffffu, v[pass][k], 3, 4);
        o[k] = ((v[pass][k] + q1) + q2) + q3;
      }
      if (src == 0)
        *reinterpret_cast<float4*>(ws + ((size_t)rowblk * 4 + r) * (32 * 16) + i * 16 + 4 * j) =
            make_float4(o[0], o[1], o[2], o[3]);
    }
    asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
    __threadfence();
    __syncthreads();
    if (tid == 0) last = atomicAdd(&cnt[rowblk], 1) == 3;
    __syncthreads();
    if (!last) return;
    __threadfence();
    for (int o = tid; o < 32 * MT; o += 128) {
      const int i = o / MT, m = o % MT;
      const float* b = ws + (size_t)rowblk * 4 * (32 * 16) + i * 16 + m;
      const float v = ((__ldcg(b) + __ldcg(b + 32 * 16)) + __ldcg(b + 2 * 32 * 16)) + __ldcg(b + 3 * 32 * 16);
      y[(size_t)m * ldy + 32 * rowblk + i] = __float2bfloat16_rn(v);
    }
    if (tid == 0) cnt[rowblk] = 0;
  }
}

#ifndef D2_OPROJ_MINB
#define D2_OPROJ_MINB 3  // <= 168 registers: two o_proj CTAs leave room for a co-resident producer CTA (PDL)
#endif
#define INST_OPROJ(MT)                                                                                         \
  extern "C" __global__ void __launch_bounds__(128, D2_OPROJ_MINB)                                                        \
      q38_d2_oproj_cs16_m##MT(const __nv_bfloat16* x, int ldx, const uint8_t* w, int ldw, const uint8_t* s,     \
                              int lds, __nv_bfloat16* y, int ldy, float* ws, int* cnt) {                      \
    d2_oproj<MT, 16>(x, ldx, w, ldw, s, lds, y, ldy, ws, cnt);                                                 \
  }                                                                                                            \
  extern "C" __global__ void __launch_bounds__(128, D2_OPROJ_MINB)                                                        \
      q38_d2_oproj_cs4_m##MT(const __nv_bfloat16* x, int ldx, const uint8_t* w, int ldw, const uint8_t* s,      \
                             int lds, __nv_bfloat16* y, int ldy, float* ws, int* cnt) {                       \
    d2_oproj<MT, 4>(x, ldx, w, ldw, s, lds, y, ldy, ws, cnt);                                                  \
  }
INST_OPROJ(1)
INST_OPROJ(2)
INST_OPROJ(3)
INST_OPROJ(4)
INST_OPROJ(5)
INST_OPROJ(6)
INST_OPROJ(7)
INST_OPROJ(8)
INST_OPROJ(9)
INST_OPROJ(10)
INST_OPROJ(11)
INST_OPROJ(12)
INST_OPROJ(13)
INST_OPROJ(14)
INST_OPROJ(15)
INST_OPROJ(16)
#define INST_OPROJ_DBG(MT)                                                                                     \
  extern "C" __global__ void __launch_bounds__(128, D2_OPROJ_MINB)                                                        \
      q38_d2_oproj_dbg_cs16_m##MT(const __nv_bfloat16* x, int ldx, const uint8_t* w, int ldw, const uint8_t* s, \
                                  int lds, __nv_bfloat16* y, int ldy, float* ws, int* cnt) {                  \
    d2_oproj<MT, 16, true>(x, ldx, w, ldw, s, lds, y, ldy, ws, cnt);                                           \
  }
INST_OPROJ_DBG(1)
INST_OPROJ_DBG(8)
INST_OPROJ_DBG(16)
