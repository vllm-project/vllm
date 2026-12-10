// SPDX-License-Identifier: Apache-2.0
#pragma once

// Each HC variant defines its MMA and load helpers before including these kernels.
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
// Router GEMV: y[M, N] = x[M, K] @ W[N, K]^T with BF16 inputs and FP32 accumulation and output.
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
// M = 5..8 uses cluster reduce-scatter. CTA rank k of the (1, CS, 1) cluster owns R = 16 / CS rows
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
