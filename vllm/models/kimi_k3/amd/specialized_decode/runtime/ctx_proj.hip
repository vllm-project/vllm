// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

// K31_CTX_PROJ: the DSpark context K/V projection of the C1 side stream (the GEMM after the context
// RMSNorm) as a latency-optimised launch, replacing hipBLASLt's MT16x16x1024 stream-K kernel.
//
//   out [8, 1280] = normed [8, 7168] @ W^T   (W [1280, 7168] bf16; FP32 accumulation, one BF16 rounding)
//
// The GEMM is only 18.4 MB but hipBLASLt runs it on 80 workgroups with a latency-bound chain (11.8 us
// unloaded, ~15 us after the target head ends). Here 160 workgroups (one 16-row output tile x one half of
// K = 3584) of eight waves issue every weight load first (14 x 1 KiB a wave, non-temporal, all in flight),
// read their normalised x fragments (ordinary loads: the RMSNorm ran in an earlier launch) and run 14 MFMA
// 16x16x32 a wave. The waves' partials meet in LDS; the K-half 1 workgroup publishes its 16 x 8 partial as
// tagged words, the K-half 0 workgroup adds it and stores the BF16 result.
//
// The launch reserves ~98 KiB of LDS a workgroup (unused): with the NF12 target head's 124,288 B a CU it
// then cannot run next to a head CTA, exactly like the stock GEMM (66,560 B). It starts on the CUs the
// head's CTAs free, in the head's low-bandwidth tail, instead of stealing HBM from the head (a co-resident
// version slowed the head by 6 us). All 160 workgroups must be resident together (the K-half 0 workgroup
// polls its partner's partial; the polls are bounded; partners have adjacent ids). The summation order
// differs from hipBLASLt's (FP32 throughout).
#include <hip/hip_runtime.h>
namespace {
using V = unsigned __attribute__((ext_vector_type(4)));
using F = float __attribute__((ext_vector_type(4)));
using B = __bf16 __attribute__((ext_vector_type(8)));
using U = unsigned;
using U16 = unsigned short;
using U64 = unsigned long long;
#define DI __device__ __forceinline__
constexpr int K = 7168, NOUT = 1280;
constexpr int NTILE = NOUT / 16;  // 80
constexpr int GEMM_WG = 2 * NTILE;
constexpr int KH = K / 2;  // 3584 columns of K a workgroup
constexpr int STEPS = 14;  // 32-wide K steps a wave: 8 waves x 14 x 32 = KH
constexpr int POLLS = 1 << 22;

DI U16 rbf(float f) {
  // round to nearest even (finite inputs)
  U u = __float_as_uint(f);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return (U16)(u >> 16);
}
DI U64 load_sys64(const U64* p) {
  return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
DI void store_sys64(U64* p, U64 v) {
  __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

__global__ __launch_bounds__(512) void k31_ctx_proj(const U16* __restrict__ x,
                                                    const U16* __restrict__ w, U16* out, U64* part,
                                                    U gen) {
  __shared__ float lds[8 * 128];
  const int t = threadIdx.x, wv = t / 64, l = t % 64;
  const int g = blockIdx.x;
  const int ntile = g >> 1, kh = g & 1;
  const int n = ntile * 16 + (l & 15);
  const long kbase = (long)kh * KH + wv * (STEPS * 32) + 8 * (l >> 4);
  const V* wp = reinterpret_cast<const V*>(w + (long)n * K + kbase);
  V wr[STEPS];
#pragma unroll
  for (int s = 0; s < STEPS; s++)
    wr[s] = __builtin_nontemporal_load(wp + s * 4);  // 32 bf16 = 64 B = 4 V
  const V* xp = reinterpret_cast<const V*>(x + (long)(l & 7) * K + kbase);
  V xr[STEPS];
#pragma unroll
  for (int s = 0; s < STEPS; s++) xr[s] = xp[s * 4];
  // Every load is issued before the first MFMA (the scheduler otherwise interleaves them to
  // save registers, ~8 loads in flight, two round trips).
  __builtin_amdgcn_sched_barrier(0);
  F c = {};
#pragma unroll
  for (int s = 0; s < STEPS; s++)
    c = __builtin_amdgcn_mfma_f32_16x16x32_bf16((B)wr[s], (B)xr[s], c, 0, 0, 0);
  // C[i = 4 * (l >> 4) + r][j = l & 15]: weight row i, token j (< 8 real)
  if ((l & 15) < 8) {
#pragma unroll
    for (int r = 0; r < 4; r++) lds[wv * 128 + (4 * (l >> 4) + r) * 8 + (l & 15)] = c[r];
  }
  __syncthreads();
  if (t < 128) {
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) s += lds[i * 128 + t];
    U64* slot = part + (long)ntile * 128 + t;
    if (kh == 1) {
      store_sys64(slot, ((U64)gen << 32) | __float_as_uint(s));
    } else {
      U64 v;
      int spin = 0;
      for (;;) {
        v = load_sys64(slot);
        if ((U)(v >> 32) == gen) break;
        if (++spin > POLLS) __builtin_trap();
        __builtin_amdgcn_s_sleep(1);
      }
      s += __uint_as_float((U)(v & 0xFFFFFFFFu));
      const int nl = t >> 3, tok = t & 7;
      out[(long)tok * NOUT + ntile * 16 + nl] = rbf(s);
    }
  }
}
}  // namespace

extern "C" int k31_ctx_proj_run(const void* x, const void* w, void* out, void* part, unsigned gen,
                                int lds_pad_bytes, hipStream_t s) {
  k31_ctx_proj<<<GEMM_WG, 512, lds_pad_bytes, s>>>((const U16*)x, (const U16*)w, (U16*)out,
                                                   (U64*)part, gen);
  return hipGetLastError();
}
