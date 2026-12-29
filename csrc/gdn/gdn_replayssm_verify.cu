// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

// FP32 GDN ReplaySSM verification, Hopper, K=V=128, T<=8.
// One CTA per value head. Page stride may include other tensors and padding.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include "gdn_replayssm_verify.h"
namespace gdn_ring {
namespace {
__device__ __forceinline__ void cp(float* dst, const float* src) {
  unsigned a = __cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(a), "l"(src)
               : "memory");
}
template <int L>
__device__ __forceinline__ float reduce(float x) {
#pragma unroll
  for (int i = L / 2; i; i >>= 1) x += __shfl_xor_sync(0xffffffffu, x, i);
  return x;
}
__device__ __forceinline__ float read(const void* x, int i, int half) {
  return half ? float(static_cast<const bf*>(x)[i])
              : static_cast<const float*>(x)[i];
}
__device__ __forceinline__ int wrap(int i, int r) { return i >= r ? i - r : i; }
// A warp projects 16 value rows against 8 keys or queries. The Q and K
// inputs are raw BF16. Apply normalization after the dot so no normalized
// FP32 key needs requantization. Only the state operand needs two terms.
__device__ __forceinline__ void mma(float* z, unsigned a, unsigned b,
                                    unsigned c, unsigned d, unsigned e,
                                    unsigned f) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(z[0]), "+f"(z[1]), "+f"(z[2]), "+f"(z[3])
      : "r"(a), "r"(b), "r"(c), "r"(d), "r"(e), "r"(f));
}
__device__ __forceinline__ unsigned cvt(float2 v) {
  unsigned a;
  asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(a) : "f"(v.y), "f"(v.x));
  return a;
}
__device__ __forceinline__ unsigned residual(float2 v, unsigned a) {
  return cvt(make_float2(v.x - __uint_as_float(a << 16),
                         v.y - __uint_as_float(a & 0xffff0000u)));
}

__global__ __launch_bounds__(256,
                             2) void verify(const __grid_constant__ Args p) {
  constexpr int N = 256, W = 8;
  int t = threadIdx.x, w = t / 32, lane = t % 32, j = lane % 4, r0 = lane / 4;
  int n = blockIdx.x / p.V, h = blockIdx.x % p.V, kh = h / (p.V / p.H);
  int lo = p.cu[n], len = p.cu[n + 1] - lo;
  I s = p.slot[n * p.is];
  if (len <= 0) return;
  if (s == p.pad) {
    for (int i = t; i < len * 128; i += N)
      p.out[((lo + i / 128) * p.V + h) * 128 + i % 128] = bf(0.f);
    return;
  }
  int start = p.start[s * p.rs], count = p.committed[s * p.cs];
  float* K = p.k + s * p.ks + kh * p.R * 128;
  float* D = p.d + s * p.ds + h * p.R * 128;
  float* G = p.g + s * p.gs + h * p.R;
  float* H = p.state + s * p.ss + h * 128 * 128;
  bool flush = count + len > p.B;
  __shared__ __align__(16) float histK[16][128], histD[16][128];
  __shared__ __align__(16) bf raw[16][136];
  __shared__ float delta[8][128], v[8][128], out[8][128];
  __shared__ float beta[8], logg[8], old[16], cum[8], norm[16];
  __shared__ float coeff[8][16];
  for (int i = t; i < count * 32; i += N) {
    int r = i / 32, b = wrap(start + r, p.R), col = 4 * (i % 32);
    cp(&histK[r][col], K + b * 128 + col);
    cp(&histD[r][col], D + b * 128 + col);
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
  if (t < count) old[t] = G[wrap(start + t, p.R)];
  __shared__ __align__(16) bf zcache[8][128];
  {
    if (t < len * 16 && p.gate) {
      cp(reinterpret_cast<float*>(&zcache[t / 16][8 * (t % 16)]),
         reinterpret_cast<const float*>(p.gate + (lo + t / 16) * p.zs +
                                        h * 128 + 8 * (t % 16)));
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  }
  float2 a[8][2][2];
#pragma unroll
  for (int i = 0; i < 8; i++) {
#pragma unroll
    for (int m = 0; m < 2; m++) {
#pragma unroll
      for (int b = 0; b < 2; b++)
        a[i][m][b] = reinterpret_cast<float2*>(H + (w * 16 + r0 + 8 * m) *
                                                       128)[i * 8 + b * 4 + j];
    }
  }
  if (t < len) {
    float z = float(p.a[(lo + t) * p.as + h]) + read(p.bias, h, p.bias16);
    logg[t] = -__expf(p.a_log[h]) * (z > 20.f ? z : log1pf(__expf(z)));
    beta[t] = 1.f / (1.f + __expf(-float(p.b[(lo + t) * p.bs + h])));
  }
  float uu = 0, yy = 0;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    int c = lane + 32 * i;
    const bf* X = p.x + (lo + w) * p.xs;
    float u = w < len ? float(X[kh * 128 + c]) : 0.f;
    float y = w < len ? float(X[(p.H + kh) * 128 + c]) : 0.f;
    v[w][c] = w < len ? float(X[(2 * p.H + h) * 128 + c]) : 0.f;
    raw[w][c] = bf(y);
    raw[w + 8][c] = bf(u);
    uu += u * u;
    yy += y * y;
  }
  uu = rsqrtf(reduce<32>(uu) + 1.e-6f) * p.scale;
  yy = rsqrtf(reduce<32>(yy) + 1.e-6f);
  if (!lane) {
    norm[w] = yy;
    norm[w + 8] = uu;
  }
  asm volatile("cp.async.wait_all;" ::: "memory");
  __syncthreads();
  // Use the same cumulative log decays as ReplaySSM. At a flush the
  // checkpoint covers exactly the old committed rows. The new token rows
  // still start at start+count, with decays relative to that checkpoint.
  float last = count ? old[count - 1] : 0.f;
  if (t < 8) {
    float g = 0;
    for (int i = 0; i <= t && i < len; i++) g += logg[i];
    cum[t] = g;
    if (t < len) G[wrap(start + count + t, p.R)] = flush ? g : last + g;
  }
  if (w < len && h % (p.V / p.H) == 0) {
#pragma unroll
    for (int i = 0; i < 4; i++) {
      int c = lane + 32 * i;
      K[128 * wrap(start + count + w, p.R) + c] = float(raw[w][c]) * yy;
    }
  }
  // Each warp can reconstruct its checkpoint tile without cross-CTA atomics.
  float f = __expf(last);
#pragma unroll
  for (int i = 0; i < 8; i++) {
#pragma unroll
    for (int m = 0; m < 2; m++) {
#pragma unroll
      for (int b = 0; b < 2; b++) {
        a[i][m][b].x *= f;
        a[i][m][b].y *= f;
      }
    }
  }
#pragma unroll 1
  for (int r = 0; r < count; r++) {
    float df = __expf(last - old[r]);
    float d0 = histD[r][w * 16 + r0] * df, d1 = histD[r][w * 16 + r0 + 8] * df;
#pragma unroll
    for (int i = 0; i < 8; i++) {
#pragma unroll
      for (int b = 0; b < 2; b++) {
        float2 z = reinterpret_cast<float2*>(histK[r])[i * 8 + b * 4 + j];
        a[i][0][b].x += d0 * z.x;
        a[i][0][b].y += d0 * z.y;
        a[i][1][b].x += d1 * z.x;
        a[i][1][b].y += d1 * z.y;
      }
    }
  }
  // A contains the complete FP32 state. Only project with tensor cores.
  float kd[4] = {}, qd[4] = {}, cc[4] = {};
#pragma unroll
  for (int i = 0; i < 8; i++) {
    unsigned hi[4], low[4];
#pragma unroll
    for (int m = 0; m < 2; m++) {
#pragma unroll
      for (int b = 0; b < 2; b++) {
        float2 u = a[i][m][b];
        if (flush)
          reinterpret_cast<float2*>(H + (w * 16 + r0 + 8 * m) *
                                            128)[i * 8 + b * 4 + j] = u;
        hi[b * 2 + m] = cvt(u);
        low[b * 2 + m] = residual(u, hi[b * 2 + m]);
      }
    }
    unsigned* ks = reinterpret_cast<unsigned*>(raw[r0]) + i * 8 + j;
    unsigned* qs = reinterpret_cast<unsigned*>(raw[r0 + 8]) + i * 8 + j;
    unsigned k0 = ks[0], k1 = ks[4], q0 = qs[0], q1 = qs[4];
    mma(kd, hi[0], hi[1], hi[2], hi[3], k0, k1);
    mma(kd, low[0], low[1], low[2], low[3], k0, k1);
    mma(qd, hi[0], hi[1], hi[2], hi[3], q0, q1);
    mma(qd, low[0], low[1], low[2], low[3], q0, q1);
    if (w == 0) mma(cc, k0, q0, k1, q1, k0, k1);
  }
  // Warp 0 wrote cum[0:8] and is its sole reader before the next CTA barrier.
  // Columns of cc correspond to previous tokens. Rows are K_i and Q_i.
  __syncwarp();
  if (w == 0) {
#pragma unroll
    for (int b = 0; b < 2; b++) {
      int l = j * 2 + b;
      float z = l <= r0 ? norm[l] * __expf(cum[r0] - cum[l]) : 0;
      coeff[l][r0] = (l < r0 ? cc[b] * norm[r0] * z : 0.f);
      coeff[l][r0 + 8] = cc[2 + b] * norm[r0 + 8] * z;
    }
  }
  __syncthreads();
#pragma unroll
  for (int b = 0; b < 2; b++) {
    int l = 2 * j + b;
    float f = __expf(cum[l]);
#pragma unroll
    for (int m = 0; m < 2; m++) {
      int z = 2 * m + b;
      kd[z] = v[l][w * 16 + r0 + 8 * m] - kd[z] * (norm[l] * f);
      qd[z] *= norm[l + 8] * f;
    }
  }
#pragma unroll
  for (int i = 0; i < 8; i++) {
#pragma unroll
    for (int m = 0; m < 2; m++) {
      // Broadcast the solved update across each four-lane row group.
      // Earlier rows have zero coefficients, so rejected tails cannot
      // affect any accepted prefix.
      float di = __shfl_sync(0xffffffffu, kd[m * 2 + (i % 2)], i / 2, 4) *
                 (i < len ? beta[i] : 0.f);
      if (j == i / 2) delta[i][w * 16 + r0 + m * 8] = di;
#pragma unroll
      for (int b = 0; b < 2; b++) {
        kd[m * 2 + b] -= coeff[i][2 * j + b] * di;
        qd[m * 2 + b] += coeff[i][8 + 2 * j + b] * di;
      }
    }
  }
#pragma unroll
  for (int m = 0; m < 2; m++) {
#pragma unroll
    for (int b = 0; b < 2; b++)
      out[2 * j + b][w * 16 + r0 + 8 * m] = float(bf(qd[m * 2 + b]));
  }
  float gate_w[4];
  {
    if (w < len && p.gate) {
#pragma unroll
      for (int i = 0; i < 4; i++) {
        int c = lane + 32 * i;
        float z = float(zcache[w][c]);
        gate_w[i] = z / (1.f + __expf(-z)) * read(p.weight, c, p.w16);
      }
    }
  }
  __syncthreads();
  for (int i = t; i < len * 128; i += N) {
    int r = i / 128, c = i % 128;
    D[128 * wrap(start + count + r, p.R) + c] = delta[r][c];
    if (!p.gate) p.out[((lo + r) * p.V + h) * 128 + c] = bf(out[r][c]);
  }
  if (p.gate) {
    for (int r = w; r < len; r += W) {
      float ss = 0, o[4], g[4];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        int c = lane + 32 * i;
        g[i] = gate_w[i];
        o[i] = out[r][c];
        ss += o[i] * o[i];
      }
      float f = rsqrtf(reduce<32>(ss) / 128.f + p.eps);
#pragma unroll
      for (int i = 0; i < 4; i++)
        p.out[((lo + r) * p.V + h) * 128 + lane + 32 * i] = bf(o[i] * f * g[i]);
    }
  }
}
}  // namespace

cudaError_t launch(const Args* p, int n, cudaStream_t st) {
  if (!n) return cudaSuccess;

  verify<<<n * p->V, 256, 0, st>>>(*p);
  return cudaGetLastError();
}
}  // namespace gdn_ring
