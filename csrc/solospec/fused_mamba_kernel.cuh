// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// The Mamba-2 mixer of a SoloSpec draft block between its input and its output
// projection, in one launch.
//
// For each request: causal conv1d (width 4, SiLU, bias) over [committed window
// | ROWS new rows], the ROWS-step selective scan from the committed SSM state,
// the D skip, and the gated RMSNorm (norm(y * silu(z)) over groups of HPG heads
// x 64 channels, then the weight) -> BF16 output. The kernel writes only that
// output. It reads the SSM state block srows[i, max(na_i - 1, 0)] (the null
// block 0 gives a zero state) and the conv window of block rows[i, 0] at token
// offset na_i - 1 (a null block gives a zero window). srows is rows unless the
// caller gives other SSM state blocks.
//
// The layer shape is the template parameters NH heads of P channels, state
// size NS, NG groups and conv width KW. The thread layout below holds for 64
// channels in a head, state size 128, HPG = NH / NG = 8 or 16 heads in a group
// and conv width 4, which the kernel asserts; the comments name the shape of
// 64 heads (Nemotron-3.5-Lightning; Nemotron-3.5-Super has 128 heads).
//
// grid = (NH heads, b requests), block = NT = 320 threads (one CTA for each
// SM, one conv channel for each thread; used when all NG b clusters fit at
// once) or 256 threads (2 CTAs for each SM), cluster = HPG CTAs along x = the
// heads of one norm group (a cluster of 16 is a non-portable size, which SM100
// allows). The CTAs of a cluster exchange the group's partial sums of squares
// for each row through distributed shared memory and sum them in a fixed rank
// order, so the result does not depend on timing.
//
// Scan in the SSD (chunked) form, because a draft pass needs y only, never the
// new state:
//   y_r = exp(A cum_r) (C_r . s0) + sum_{s<=r} (C_r . B_s) exp(A (cum_r -
//   cum_s)) dt_s x_s + D x_r, cum_r = dt_0 + ... + dt_r (sequential fp32 sum),
//   dt = softplus(dt_raw + dt_bias) (identity above 20).
// All arithmetic is fp32, with no BF16 rounding before the output, and every
// sum has a fixed order.
//
// Programmatic dependent launch: the CTAs can start while the kernel before
// this one (the input projection) runs. They read the rows, the weights, the
// window and the SSM state, then griddepcontrol.wait, then the projection.

#pragma once

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "fused_mamba_entry.h"

namespace vllm::solospec::mamba {

namespace cg = cooperative_groups;

__device__ __forceinline__ float bf(const __nv_bfloat16* p) {
  return __bfloat162float(*p);
}
__device__ __forceinline__ float par(const void* p, int bf16, int h) {
  return bf16 ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(p)[h])
              : reinterpret_cast<const float*>(p)[h];
}
__device__ __forceinline__ void cl_arrive_relaxed() {
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
}
__device__ __forceinline__ void cl_arrive_release() {
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
}
__device__ __forceinline__ void cl_wait() {
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}

__device__ __forceinline__ float silu_f(float x) {
  return __fdividef(x, 1.f + __expf(-x));
}

// Butterfly reduce-scatter of 32 per-lane values across the 32 lanes of a warp
// (fixed order -> deterministic): afterwards v[0] of lane l holds sum over
// lanes of the inputs' element l.
__device__ __forceinline__ void reduce_scatter32(float (&v)[32], int lane) {
#pragma unroll
  for (int o = 16, L = 32; o >= 1; o >>= 1, L >>= 1) {
    const bool hi = (lane & o) != 0;
    const int half = L >> 1;
#pragma unroll
    for (int k = 0; k < 16; k++) {
      if (k < half) {
        const float send = hi ? v[k] : v[k + half];
        const float keep = hi ? v[k + half] : v[k];
        v[k] = keep + __shfl_xor_sync(0xffffffffu, send, o);
      }
    }
  }
}

// The cluster size (HPG) is a launch attribute (see configure below), so that
// the kernel can allow the non-portable size 16 before its launch.
template <int NH, int P, int NS, int NG, int KW, int ROWS, int NT>
__global__ void __launch_bounds__(NT, 1) mixer_kernel(Args a) {
  constexpr int HPG = NH / NG;               // heads per group = cluster size
  constexpr int INTER = NH * P;              // 4096
  constexpr int CONV = INTER + 2 * NG * NS;  // 6144
  constexpr int DTC = INTER + CONV;  // proj column of dt (after z | xBC)
  constexpr int WIN = KW - 1;        // conv width - 1
  constexpr int CST = NS + 4;        // padded fp32 row stride of the B / C conv
                               // outputs in smem (16 B aligned, conflict-free)
  static_assert(P == 64 && NS == 128 && (HPG == 8 || HPG == 16) && KW == 4,
                "the thread layout holds these shapes");
  static_assert(NT == 256 || NT == 320, "NT");
  constexpr int NTH = NT;
  static_assert(ROWS % 4 == 0 && ROWS >= 4 && ROWS <= 16, "ROWS");
  static_assert(HPG * ROWS <= NT, "one thread for each pushed partial sum");
  constexpr int KR = ROWS / 4;  // rows per thread in the output phase
  __shared__ __align__(16) float Bs[ROWS][CST];
  __shared__ __align__(16) float Cs[ROWS][CST];
  __shared__ float xs[ROWS][P];
  __shared__ float yin[ROWS][P];  // C_r . s0[p]
  __shared__ float Ms[ROWS][ROWS];
  __shared__ float dts[ROWS], cums[ROWS], ecum[ROWS];
  __shared__ float sqw[ROWS][2];
  __shared__ float allpart[HPG][ROWS];  // per-row partial sums of squares of
                                        // every CTA of the cluster (pushed)
  const int h = blockIdx.x, i = blockIdx.y, g = h / HPG;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  cl_arrive_relaxed();  // cluster barrier phase 0: this CTA has started (DSMEM
                        // usable after wait)

  // ------------------------------------------------ (1) every load that does
  // not depend on the Mamba rows, issued first
  const int na_i = __ldg(a.na + i);
  const int my_srow =
      lane < ROWS
          ? __ldg(a.srows + (int64_t)i * a.s_srows + (int64_t)lane * a.s_scol)
          : 0;
  const int64_t cblk = __ldg(a.rows + (int64_t)i * a.s_rows);  // conv block
  const __nv_bfloat16* prow = a.proj + (int64_t)i * ROWS * a.s_proj;
  // conv tasks: 0..63 x channels of the head, 64..191 the group's B channels,
  // 192..319 its C channels. NT 320: thread t runs task t; NT 256: thread t
  // runs task t, threads 128..191 also task t + 128 (256..319)
  constexpr int NU = NT == 320 ? 1 : 2;
  const bool two = NT == 256 && tid >= 128 && tid < 192;
  int ch[2];
  float cw[2][4], cbv[2], xr[2][ROWS], win[2][WIN];
#pragma unroll
  for (int u = 0; u < NU; u++) {
    const int task = u == 0 ? tid : tid + 128;
    int c;
    if (task < P)
      c = h * P + task;
    else if (task < P + NS)
      c = INTER + g * NS + (task - P);
    else
      c = INTER + NG * NS + g * NS + (task - P - NS);
    ch[u] = c;
    if (u == 0 || two) {
      const uint2 wv = __ldg(reinterpret_cast<const uint2*>(a.conv_w) + c);
      cw[u][0] = __uint_as_float(wv.x << 16);
      cw[u][1] = __uint_as_float(wv.x & 0xffff0000u);
      cw[u][2] = __uint_as_float(wv.y << 16);
      cw[u][3] = __uint_as_float(wv.y & 0xffff0000u);
      cbv[u] = bf(a.conv_b + c);
    }
  }
  const int op = tid & 63, r0 = tid >> 6;  // output phase (tid < 256): rows r0
                                           // + 4k, channel op of the head
  const bool outer = tid < 256;
  float zv[KR];
  const float A_h = __ldg(a.A + h);
  const float D_h = par(a.D, a.d_bf16, h);
  const float nw = outer ? bf(a.norm_w + h * P + op) : 0.f;
  const bool dt_lane = warp == NTH / 32 - 1 && lane < ROWS;
  const float dtb = dt_lane ? par(a.dt_bias, a.dtb_bf16, h) : 0.f;
  float dtr = 0.f;

  // ------------------------------------------------ (2) Mamba rows -> SSM
  // state (coalesced) and conv window
  const int kk = min(max(na_i - 1, 0), ROWS - 1);
  const int64_t blk =
      (int64_t)__shfl_sync(0xffffffffu, my_srow, kk);  // SSM read block
  const bool s_ok = blk != 0, c_ok = cblk != 0;
  float4 sreg[8];  // s0[8 warp + j][4 lane .. 4 lane + 3], j = 0..7
  if (s_ok && warp < 8) {
    const float* base =
        a.ssm + blk * a.s_sblk + (int64_t)h * a.s_shead + 4 * lane;
#pragma unroll
    for (int j = 0; j < 8; j++)
      sreg[j] = __ldg(reinterpret_cast<const float4*>(
          base + (int64_t)(8 * warp + j) * a.s_sp));
  } else {
#pragma unroll
    for (int j = 0; j < 8; j++) sreg[j] = make_float4(0.f, 0.f, 0.f, 0.f);
  }
  {
    const int64_t wofs =
        cblk * a.s_wblk +
        (int64_t)min(max(na_i - 1, 0), a.slen - WIN) * a.s_wtok;
#pragma unroll
    for (int u = 0; u < NU; u++) {
      if (u == 0 || two) {
#pragma unroll
        for (int t = 0; t < WIN; t++)
          win[u][t] =
              c_ok ? bf(a.win + wofs + (int64_t)ch[u] * a.s_wdim + t * a.s_wtok)
                   : 0.f;
      }
    }
  }

  // programmatic dependent launch: everything above may run while the previous
  // kernel (the in_proj GEMM) is still running (it reads nothing that kernel
  // writes); the in_proj output is read only after its completion
  asm volatile("griddepcontrol.wait;" ::: "memory");
#pragma unroll
  for (int u = 0; u < NU; u++) {
    if (u == 0 || two) {
#pragma unroll
      for (int r = 0; r < ROWS; r++)
        xr[u][r] = bf(prow + (int64_t)r * a.s_proj + INTER + ch[u]);
    }
  }
  if (outer) {
#pragma unroll
    for (int k = 0; k < KR; k++)
      zv[k] = bf(prow + (int64_t)(r0 + 4 * k) * a.s_proj + h * P + op);
  }
  if (dt_lane) dtr = bf(prow + (int64_t)lane * a.s_proj + DTC + h) + dtb;

  // ------------------------------------------------ (3) conv1d + SiLU -> smem
  // (fp32); dt softplus / prefix sums
#pragma unroll
  for (int u = 0; u < NU; u++) {
    if (u == 0 || two) {
      const int task = u == 0 ? tid : tid + 128;
      float s0 = c_ok ? win[u][0] : 0.f, s1 = c_ok ? win[u][1] : 0.f,
            s2 = c_ok ? win[u][2] : 0.f;
#pragma unroll
      for (int r = 0; r < ROWS; r++) {
        float acc = cbv[u];
        acc = fmaf(s0, cw[u][0], acc);
        acc = fmaf(s1, cw[u][1], acc);
        acc = fmaf(s2, cw[u][2], acc);
        acc = fmaf(xr[u][r], cw[u][3], acc);
        const float o = silu_f(acc);
        if (task < P)
          xs[r][task] = o;
        else if (task < P + NS)
          Bs[r][task - P] = o;
        else
          Cs[r][task - P - NS] = o;
        s0 = s1;
        s1 = s2;
        s2 = xr[u][r];
      }
    }
  }
  if (dt_lane) {
    const float dtv = dtr <= 20.f ? log1pf(expf(dtr)) : dtr;
    dts[lane] = dtv;
    float run = 0.f, mine = 0.f;
#pragma unroll
    for (int j = 0; j < ROWS; j++) {  // every lane runs the same add sequence:
                                      // cum_r = ((dt_0 + dt_1) + ...)
      run += __shfl_sync((1u << ROWS) - 1u, dtv, j);
      mine = j == lane ? run : mine;
    }
    cums[lane] = mine;
    ecum[lane] = __expf(A_h * mine);
  }
  __syncthreads();

  if constexpr (NT == 320) {
    // ------------------------------------------------ (4a) M[r][s] = (C_r .
    // B_s) exp(A (cum_r - cum_s)) dt_s, s <= r: 4 lanes per pair (32 d_state
    // entries each, 4 accumulators), quarters combined by xor-shuffles in a
    // fixed order
    for (int pi = tid >> 2;
         pi < ((ROWS * ROWS + NTH / 4 - 1) / (NTH / 4)) * (NTH / 4);
         pi += NTH / 4) {
      const int q = tid & 3;
      const int r = pi / ROWS, s = pi % ROWS;
      const bool live = pi < ROWS * ROWS && s <= r;
      float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
      if (live) {
#pragma unroll
        for (int n = 32 * q; n < 32 * q + 32; n += 4) {
          const float4 cv = *reinterpret_cast<const float4*>(&Cs[r][n]);
          const float4 bv = *reinterpret_cast<const float4*>(&Bs[s][n]);
          d0 = fmaf(cv.x, bv.x, d0);
          d1 = fmaf(cv.y, bv.y, d1);
          d2 = fmaf(cv.z, bv.z, d2);
          d3 = fmaf(cv.w, bv.w, d3);
        }
      }
      float d = (d0 + d1) + (d2 + d3);
      d += __shfl_xor_sync(0xffffffffu, d, 1);
      d += __shfl_xor_sync(0xffffffffu, d, 2);
      if (pi < ROWS * ROWS && q == 0)
        Ms[r][s] = live ? d * __expf(A_h * (cums[r] - cums[s])) * dts[s] : 0.f;
    }
  }
  // ------------------------------------------------ (4b) y_init[r][p] = C_r .
  // s0[p] (warps 0-7): per lane 4 d_state entries of the warp's 8 rows p, 4
  // rows r at a time (32 partials), butterfly reduce-scatter -> lane l owns (p
  // = 8w + l/4, r = 4c + l%4)
  if (warp < 8) {
#pragma unroll
    for (int rc = 0; rc < ROWS / 4; rc++) {
      float pv[32];
#pragma unroll
      for (int rr = 0; rr < 4; rr++) {
        const float4 cv =
            *reinterpret_cast<const float4*>(&Cs[4 * rc + rr][4 * lane]);
#pragma unroll
        for (int j = 0; j < 8; j++) {
          const float4 sv = sreg[j];
          pv[4 * j + rr] =
              fmaf(sv.w, cv.w, fmaf(sv.z, cv.z, fmaf(sv.y, cv.y, sv.x * cv.x)));
        }
      }
      reduce_scatter32(pv, lane);
      yin[4 * rc + (lane & 3)][8 * warp + (lane >> 2)] = pv[0];
    }
  }
  if constexpr (NT == 256) {
    // M[r][s] = (C_r . B_s) exp(A (cum_r - cum_s)) dt_s, s <= r: one pair per
    // thread, 4 accumulators
    if (tid < ROWS * ROWS) {
      const int r = tid / ROWS, s = tid % ROWS;
      float m = 0.f;
      if (s <= r) {
        float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
#pragma unroll 8
        for (int n = 0; n < NS; n += 4) {
          const float4 cv = *reinterpret_cast<const float4*>(&Cs[r][n]);
          const float4 bv = *reinterpret_cast<const float4*>(&Bs[s][n]);
          d0 = fmaf(cv.x, bv.x, d0);
          d1 = fmaf(cv.y, bv.y, d1);
          d2 = fmaf(cv.z, bv.z, d2);
          d3 = fmaf(cv.w, bv.w, d3);
        }
        m = ((d0 + d1) + (d2 + d3)) * __expf(A_h * (cums[r] - cums[s])) *
            dts[s];
      }
      Ms[r][s] = m;
    }
  }
  __syncthreads();

  // ------------------------------------------------ (5) y, gate, per-row
  // partial sum of squares of this head
  float v[KR];
#pragma unroll
  for (int k = 0; k < KR; k++) {
    if (!outer) break;
    const int r = r0 + 4 * k;
    float yv = ecum[r] * yin[r][op];
#pragma unroll
    for (int s = 0; s < ROWS; s++)
      if (s <= r) yv = fmaf(Ms[r][s], xs[s][op], yv);
    yv = fmaf(D_h, xs[r][op], yv);
    v[k] = yv * silu_f(zv[k]);
    float sq = v[k] * v[k];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    if (lane == 0) sqw[r][(tid >> 5) & 1] = sq;
  }
  __syncthreads();

  // ------------------------------------------------ (6) group reduction
  // through the cluster (fixed rank order)
  {
    cg::cluster_group cluster = cg::this_cluster();
    cl_wait();  // every CTA of the cluster has started -> DSMEM accessible
    const int me = (int)cluster.block_rank();
    if (tid < HPG * ROWS) {
      const int dst = tid / ROWS, r = tid % ROWS;
      float* p = cluster.map_shared_rank(&allpart[me][r], dst);
      *p = sqw[r][0] + sqw[r][1];
    }
    cl_arrive_release();
    cl_wait();
  }

  // ------------------------------------------------ (7) normalize, BF16 output
#pragma unroll
  for (int k = 0; k < KR; k++) {
    if (!outer) break;
    const int r = r0 + 4 * k;
    float tot = 0.f;
#pragma unroll
    for (int rk = 0; rk < HPG; rk++) tot += allpart[rk][r];
    const float rstd = 1.f / sqrtf(tot / (float)(HPG * P) + a.eps);
    const __nv_bfloat16 o = __float2bfloat16_rn((v[k] * rstd) * nw);
    const int64_t row = (int64_t)i * ROWS + r;
    a.y[row * a.s_y + h * P + op] = o;
  }
}

// A launch configuration of the kernel for `threads` threads: a cluster of the
// heads of one norm group, and programmatic dependent launch. A cluster larger
// than 8 CTAs needs the kernel's permission for a non-portable size first.
template <int NH, int P, int NS, int NG, int KW, int ROWS, int NT>
cudaError_t configure(cudaLaunchConfig_t* cfg, cudaLaunchAttribute (&attr)[2],
                      int num_blocks, cudaStream_t stream) {
  if constexpr (NH / NG > 8) {
    const cudaError_t e =
        cudaFuncSetAttribute(mixer_kernel<NH, P, NS, NG, KW, ROWS, NT>,
                             cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    if (e != cudaSuccess) return e;
  }
  *cfg = {};
  cfg->gridDim = dim3(NH, num_blocks);
  cfg->blockDim = dim3(NT);
  cfg->dynamicSmemBytes = 0;
  cfg->stream = stream;
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = NH / NG;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[1].val.programmaticStreamSerializationAllowed = 1;
  cfg->attrs = attr;
  cfg->numAttrs = 2;
  return cudaSuccess;
}

template <int NH, int P, int NS, int NG, int KW, int ROWS, int NT>
cudaError_t launch_nt(const Args& a, int num_blocks, cudaStream_t stream) {
  cudaLaunchConfig_t cfg;
  cudaLaunchAttribute attr[2];
  cudaError_t e =
      configure<NH, P, NS, NG, KW, ROWS, NT>(&cfg, attr, num_blocks, stream);
  if (e != cudaSuccess) return e;
  return cudaLaunchKernelEx(&cfg, mixer_kernel<NH, P, NS, NG, KW, ROWS, NT>, a);
}

template <int NH, int P, int NS, int NG, int KW, int ROWS, int NT>
cudaError_t max_active_clusters_nt(int* clusters) {
  cudaLaunchConfig_t cfg;
  cudaLaunchAttribute attr[2];
  cudaError_t e = configure<NH, P, NS, NG, KW, ROWS, NT>(&cfg, attr, 64, 0);
  if (e != cudaSuccess) return e;
  cfg.numAttrs = 1;  // the cluster only
  return cudaOccupancyMaxActiveClusters(
      clusters, mixer_kernel<NH, P, NS, NG, KW, ROWS, NT>, &cfg);
}

template <int NH, int P, int NS, int NG, int KW, int ROWS>
cudaError_t launch(const Args& a, int num_blocks, int threads,
                   cudaStream_t stream) {
  if (threads == 320)
    return launch_nt<NH, P, NS, NG, KW, ROWS, 320>(a, num_blocks, stream);
  if (threads == 256)
    return launch_nt<NH, P, NS, NG, KW, ROWS, 256>(a, num_blocks, stream);
  return cudaErrorInvalidValue;
}

template <int NH, int P, int NS, int NG, int KW, int ROWS>
cudaError_t max_active_clusters(int threads, int* clusters) {
  if (threads == 320)
    return max_active_clusters_nt<NH, P, NS, NG, KW, ROWS, 320>(clusters);
  if (threads == 256)
    return max_active_clusters_nt<NH, P, NS, NG, KW, ROWS, 256>(clusters);
  return cudaErrorInvalidValue;
}

}  // namespace vllm::solospec::mamba
