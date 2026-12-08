// q38_fp4gemv.cu (r22 S3-1, 2026-12-01): NVFP4 W4A16 GEMV / skinny GEMM for the DFlash2 drafter linears, M = 1..16,
// SM120 (sm_120a: warp mma.sync). Replaces Marlin for the drafter's small-M calls with the SAME arithmetic class:
// weights dequantised exactly to bf16 (E2M1 x E4M3 has <= 5 significant bits), bf16 x bf16 MMA with fp32 accumulation,
// fp32 global scale on the accumulator, one rounding to bf16 (only the fp32 summation order differs from Marlin).
//
// Swap-AB: C^T[n][m] = W[n][:] . X[m][:]; A = 16 weight rows (mma M dim), B = up to 8 tokens (mma N dim).
// K permutation (applied to A and B alike, so the dot product is unchanged): lane t of a 128-k tile owns natural
// k = 32 t .. 32 t + 31; MMA step j (0..7) uses natural k 32 t + 4 j + {0, 1} as logical {2t, 2t+1} and
// 32 t + 4 j + {2, 3} as logical {2t+8, 2t+9}. So the B fragment of a step is ONE 8-byte load X[m][32t + 4j ..+3],
// and a lane's weight bytes for a row and a 128-k tile are 16 contiguous bytes (scale groups 2t, 2t+1 of the tile).
//
// Repacked weights (vllm/q38_fp4gemv.py: repack): W2[nt = N/16][kt = K/128][h = 0,1][lane = 4g + t][4 words] (row
// 16 nt + 8 h + g), word v = natural k 32 t + 8 v .. + 7 with element 2p in bits 15-4p..12-4p and element 2p+1 in bits
// 31-4p..28-4p (Marlin-style: pair p -> bf16x2 by shift / mask). Every warp load is 512 contiguous bytes.
// Repacked scales: S2[nt][S = K/512][lane][16 bytes], byte 4 ktl + 2 h + grp = scale of row 16 nt + 8 h + g, group
// 32 S + 8 ktl + 2 t + grp (E4M3).
// Dequant: nibble -> bf16 bit placement gives w * 2^-126 (subnormal for |w| = 0.5, exact), times bf16 (s * 2^118)
// -> w * s * 2^-8 exactly (normal, >= 2^-18); the accumulator is multiplied by global_scale * 2^8 (exact power of 2).
//
// CTA = 4 warps; warp w owns MTW 16-row tiles: rows 64 MTW bx + 16 MTW w + [0, 16 MTW); CTA k range = super tiles
// [ks * KT / KS, (ks + 1) * KT / KS) of 512 (grid (N / (64 MTW), KS)). KS > 1: fp32 partials to ws[ks][m][n], the
// last-arriving CTA of a row block (counter, reset by that CTA) sums them in ks order (deterministic).
// v2 (S3-1b): weights of the first super tile are loaded BEFORE griddepcontrol.wait (programmatic stream serialization:
// the weight stream overlaps the previous kernel's tail), next super tile prefetched while computing the current one,
// launch_dependents after the MMAs; CL = 1: the KS (<= 8) K-split CTAs of a row block form a (1, KS, 1) cluster and
// rank 0 sums the partials from distributed shared memory in ks order (no global workspace / counter round trip).
// v4: the activation super tile (M rows x 512 k) is staged once per CTA in shared memory with L2-coherent (.cg)
// loads and read by the 4 warps from there (v3 read it per warp from L2: 4x the L2 traffic, -0.2 ms in the model).
#include <cuda_bf16.h>
#include <stdint.h>

#define DEVI __device__ __forceinline__

DEVI uint4 ldg_stream(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

DEVI uint4 ldg_x(const void* p) {
  uint4 v;
  // v3: L2-coherent load (.cg). The activations are written by the previous kernel, and under programmatic stream
  // serialization this CTA can be resident before that kernel ends: a non-coherent (.nc / L1-allocating) load could hit
  // a stale L1 line of a reused activation buffer (suspected cause of occasional low acceptance with v2).
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}

DEVI void mma_bf16(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

DEVI uint32_t bmul2(uint32_t a, uint32_t b) {   // bf16x2 multiply, round-to-nearest (exact here)
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}

// pair p (0..3) of a repacked word -> bf16x2 of w * 2^-126
template <int P>
DEVI uint32_t deq(uint32_t q) {
  const uint32_t t = q << (4 * P);
  return (t & 0x80008000u) | ((t >> 6) & 0x01C001C0u);
}

// E4M3 byte -> bf16x2 broadcast of s * 2^118 (exact)
DEVI uint32_t smul(uint32_t b) {
  float f = __uint_as_float(((b & 0x80u) << 24) | ((b & 0x7Fu) << 20));   // s * 2^-120 (fp32 subnormal if e = 0)
  f = f * 0x1p119f;
  f = f * 0x1p119f;
  const uint32_t h = __float_as_uint(f) >> 16;                            // exact: <= 4 significant bits
  return h | (h << 16);
}

template <int MTW, int NT, bool CL>
DEVI void fp4gemv(const __nv_bfloat16* __restrict__ x, int ldx, int M, const uint4* __restrict__ w2,
                  const uint4* __restrict__ s2, const float* __restrict__ gsp, __nv_bfloat16* __restrict__ y,
                  int ldy, float* __restrict__ ws, int* __restrict__ cnt, int N, int K) {
  const int tid = threadIdx.x, wq = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int KT = K >> 9, KS = gridDim.y, ks = blockIdx.y;
  const int s_beg = ks * KT / KS, s_end = (ks + 1) * KT / KS;
  const int nt0 = (blockIdx.x * 4 + wq) * MTW;   // first 16-row tile of this warp
  float acc[MTW][NT][4];
#pragma unroll
  for (int T = 0; T < MTW; ++T)
#pragma unroll
    for (int tt = 0; tt < NT; ++tt)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[T][tt][e] = 0.f;

  uint4 wv[MTW][4][2];
  uint4 sv[MTW];
  auto load_w = [&](int s, uint4 (&wd)[MTW][4][2], uint4 (&sd)[MTW]) {
#pragma unroll
    for (int T = 0; T < MTW; ++T) {
      const size_t nt = nt0 + T;
      const uint4* wp = w2 + ((nt * (size_t)(KT * 4) + 4 * s) * 2) * 32 + lane;
#pragma unroll
      for (int kt = 0; kt < 4; ++kt)
#pragma unroll
        for (int h = 0; h < 2; ++h) wd[T][kt][h] = ldg_stream(wp + (kt * 2 + h) * 32);
      sd[T] = ldg_stream(s2 + (nt * KT + s) * 32 + lane);
    }
  };
  if (s_beg < s_end) load_w(s_beg, wv, sv);
  asm volatile("griddepcontrol.wait;" ::: "memory");
  constexpr int XS = 66;                       // uint4 per staged row (64 + 2 pad: 2-way bank conflicts at most)
  __shared__ uint4 xs[8 * NT * XS];
  for (int s = s_beg; s < s_end; ++s) {
    uint4 wn[MTW][4][2];
    uint4 sn[MTW];
    if (s + 1 < s_end) load_w(s + 1, wn, sn);
    __syncthreads();                           // previous super tile's reads done
#pragma unroll
    for (int i = 0; i < 4 * NT; ++i) {
      const int idx = tid + 128 * i, r = idx >> 6, c = idx & 63;
      xs[r * XS + c] = r < M ? ldg_x(x + (size_t)r * ldx + 512 * s + 8 * c) : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();
#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
      uint4 xv[NT][4];
#pragma unroll
      for (int tt = 0; tt < NT; ++tt)
#pragma unroll
        for (int i = 0; i < 4; ++i) xv[tt][i] = xs[(8 * tt + g) * XS + 16 * kt + 4 * t + i];
#pragma unroll
      for (int T = 0; T < MTW; ++T) {
        const uint32_t sw = kt == 0 ? sv[T].x : kt == 1 ? sv[T].y : kt == 2 ? sv[T].z : sv[T].w;
        const uint32_t m00 = smul(sw & 0xFF), m01 = smul((sw >> 8) & 0xFF);     // row g: groups 0, 1
        const uint32_t m10 = smul((sw >> 16) & 0xFF), m11 = smul(sw >> 24);     // row g + 8
#pragma unroll
        for (int v = 0; v < 4; ++v) {
          const uint32_t q0 = v == 0 ? wv[T][kt][0].x : v == 1 ? wv[T][kt][0].y : v == 2 ? wv[T][kt][0].z : wv[T][kt][0].w;
          const uint32_t q1 = v == 0 ? wv[T][kt][1].x : v == 1 ? wv[T][kt][1].y : v == 2 ? wv[T][kt][1].z : wv[T][kt][1].w;
          const uint32_t mg = v < 2 ? m00 : m01, mh = v < 2 ? m10 : m11;
#pragma unroll
          for (int jj = 0; jj < 2; ++jj) {
            const int j = 2 * v + jj;
            uint32_t a0, a1, a2, a3;
            if (jj == 0) {
              a0 = bmul2(deq<0>(q0), mg); a2 = bmul2(deq<1>(q0), mg);
              a1 = bmul2(deq<0>(q1), mh); a3 = bmul2(deq<1>(q1), mh);
            } else {
              a0 = bmul2(deq<2>(q0), mg); a2 = bmul2(deq<3>(q0), mg);
              a1 = bmul2(deq<2>(q1), mh); a3 = bmul2(deq<3>(q1), mh);
            }
#pragma unroll
            for (int tt = 0; tt < NT; ++tt) {
              const uint4 xx = xv[tt][j >> 1];
              const uint32_t b0 = (j & 1) ? xx.z : xx.x, b1 = (j & 1) ? xx.w : xx.y;
              mma_bf16(acc[T][tt], a0, a1, a2, a3, b0, b1);
            }
          }
        }
      }
    }
    if (s + 1 < s_end) {
#pragma unroll
      for (int T = 0; T < MTW; ++T) {
        sv[T] = sn[T];
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) { wv[T][kt][0] = wn[T][kt][0]; wv[T][kt][1] = wn[T][kt][1]; }
      }
    }
  }
  asm volatile("griddepcontrol.launch_dependents;");

  const float gs = __ldg(gsp) * 256.f;
  if (KS == 1) {
#pragma unroll
    for (int T = 0; T < MTW; ++T)
#pragma unroll
      for (int tt = 0; tt < NT; ++tt)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int m = 8 * tt + 2 * t + (e & 1), n = 16 * (nt0 + T) + g + 8 * (e >> 1);
          if (m < M) y[(size_t)m * ldy + n] = __float2bfloat16_rn(acc[T][tt][e] * gs);
        }
    return;
  }
  if constexpr (CL) {
    constexpr int RB = 64 * MTW, MP = 8 * NT;
    __shared__ float part[RB * MP];   // [row in block][m]
#pragma unroll
    for (int T = 0; T < MTW; ++T)
#pragma unroll
      for (int tt = 0; tt < NT; ++tt)
#pragma unroll
        for (int e = 0; e < 4; ++e)
          part[(16 * (wq * MTW + T) + g + 8 * (e >> 1)) * MP + 8 * tt + 2 * t + (e & 1)] = acc[T][tt][e];
    asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
    uint32_t rank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
    if (rank == 0) {
      const uint32_t pb = (uint32_t)__cvta_generic_to_shared(part);
      const int n0 = blockIdx.x * RB;
      for (int o = tid; o < RB * MP; o += 128) {
        const int row = o / MP, m = o % MP;
        if (m >= M) continue;
        float v = 0.f;
        for (int k = 0; k < KS; ++k) {
          uint32_t ra;
          float pv;
          asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(pb + 4u * o), "r"(k));
          asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(pv) : "r"(ra));
          v = k == 0 ? pv : v + pv;
        }
        y[(size_t)m * ldy + n0 + row] = __float2bfloat16_rn(v * gs);
      }
    }
    asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
    return;
  }
#pragma unroll
  for (int T = 0; T < MTW; ++T)
#pragma unroll
    for (int tt = 0; tt < NT; ++tt)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int m = 8 * tt + 2 * t + (e & 1), n = 16 * (nt0 + T) + g + 8 * (e >> 1);
        if (m < M) __stcg(ws + ((size_t)ks * M + m) * N + n, acc[T][tt][e]);
      }
  __shared__ int last;
  __threadfence();
  __syncthreads();
  if (tid == 0) last = atomicAdd(&cnt[blockIdx.x], 1) == KS - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  constexpr int RB = 64 * MTW;
  const int n0 = blockIdx.x * RB;
  for (int o = tid; o < RB * M; o += 128) {
    const int m = o / RB, n = n0 + o % RB;
    const float* b = ws + (size_t)m * N + n;
    float v = __ldcg(b);
    for (int k = 1; k < KS; ++k) v += __ldcg(b + (size_t)k * M * N);
    y[(size_t)m * ldy + n] = __float2bfloat16_rn(v * gs);
  }
  if (tid == 0) cnt[blockIdx.x] = 0;
}

#define INST(MTW, NT, CL)                                                                                       \
  extern "C" __global__ void __launch_bounds__(128) q38_fp4gemv_w##MTW##_n##NT##_c##CL(                         \
      const __nv_bfloat16* x, int ldx, int M, const uint4* w2, const uint4* s2, const float* gsp,               \
      __nv_bfloat16* y, int ldy, float* ws, int* cnt, int N, int K) {                                           \
    fp4gemv<MTW, NT, CL>(x, ldx, M, w2, s2, gsp, y, ldy, ws, cnt, N, K);                                        \
  }
INST(1, 1, 0)
INST(1, 2, 0)
INST(2, 1, 0)
INST(2, 2, 0)
INST(1, 1, 1)
INST(1, 2, 1)
INST(2, 1, 1)
INST(2, 2, 1)

// exhaustive dequant probe: out[256 * 128 + ...]: for every byte value b (two nibbles) and every scale byte s (0..126):
// bf16x2 of the kernel's dequant (pair 0 of a word whose low / high nibble slots 0 hold the byte's nibbles) times smul
extern "C" __global__ void q38_fp4gemv_probe(uint32_t* out) {
  const int b = blockIdx.x, s = threadIdx.x;   // grid 256, block 128
  const uint32_t lo = b & 0xF, hi = b >> 4;
  const uint32_t q = (lo << 12) | (hi << 28);
  out[b * 128 + s] = s < 127 ? bmul2(deq<0>(q), smul(s)) : 0u;
}
