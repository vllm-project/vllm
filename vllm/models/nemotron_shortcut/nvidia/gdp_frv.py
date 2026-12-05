# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FRV: the exact GDP MTP verify with factor records (the two-slot verify).

A variant of `gdp_recur.py`'s kernel (exact gates, IEEE FP32 chain). The
per-token verify stores a full FP32 state snapshot after every window token
so that the next step can resume from the last accepted one. FRV stores

* the snapshot after the window's first token (always accepted) into the
  row's state slot (spec column 0, the slot the step read), and
* for the draft tokens t = 1 .. T-1 only the operands of the state update
  the kernel already computed: alpha_t, the normalized keys kq_tj [3, 128]
  and the per-row coefficients c_tj = (v_tj - S kq_tj) * beta_tj [3, 64],
  into the row's record slot (spec column 1).

The next step loads the snapshot, replays the n = num_accepted - 1 accepted
draft tokens from the records with the kernel's own instructions,
`S = mul.rn.f32x2(S, alpha)` and `S = fma.rn.f32x2(kq, c, S)` (no dot
products: they were recorded), and then runs its window. The replayed state
is bitwise the snapshot the per-token verify stores at the accepted position,
and every output is bitwise the per-token verify's.

Record layout per (record slot, head), in floats from the head's state base
(the head's [64, 128] FP32 block must be contiguous):
`kq [T-1][3][128]` at 0, `c [T-1][3][64]` at `REC_C`, `alpha [T-1]`
at `REC_A` (T = 6: 2,885 floats of the 8,192).

`nemotron_shortcut_gdp_frv_replay` materializes `state[dst] = replay(state[src],
records of state[rec], n)` for consumers that need the full accepted state
(the prefix-cache block-boundary copies, tests); `dst` may be `rec`.

The deferred-replay idea is Ido Goldberg's and Harris Nover's.
"""

# CUDA sources: their lines keep the kernels' own layout.
# ruff: noqa: E501

import ctypes

import torch

from vllm.models.nemotron_shortcut.nvidia.gdp_recur import (
    HEAD_K,
    HEAD_V,
    cake_lanes,
    load_kernels,
)

ROWS_PER_CTA = 64  # one CTA per (request, head): it reads its records before
# it overwrites them, so no other CTA may read them (no cross-CTA race).
REPLAY_THREADS = 256

_FRV_SRC = r"""
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;
#define NHH 3
#define DK 128
#define DV 64
#define NVEC (T_STEPS * NHH)
#define NREC (T_STEPS - 1)
#define THREADS (ROWS_PER_CTA / RPL * LANES)
#define NCH (DK / (4 * LANES))
#define NPR (2 * NCH)
#define REC_C (NREC * NHH * DK)
#define REC_A (REC_C + NREC * NHH * DV)
#define REC_FLOATS (REC_A + NREC)
#define REC_SMEM (((REC_FLOATS) + 3) / 4 * 4 + 4)

__device__ __forceinline__ float bf_lo(u32 x) { return __uint_as_float(x << 16); }
__device__ __forceinline__ float bf_hi(u32 x) { return __uint_as_float(x & 0xffff0000u); }
__device__ __forceinline__ u16 f2bf(float f) {
  u32 u = __float_as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (u16)((u >> 16) | 0x40u);
  u += 0x7fffu + ((u >> 16) & 1u);
  return (u16)(u >> 16);
}
// IEEE FP32 chain (as gdp_recur.py's kernel): denormals kept.
__device__ __forceinline__ float2 ffma2(float2 a, float2 b, float2 c) {
#if __CUDA_ARCH__ >= 1000
  float2 r;
  asm("fma.rn.f32x2 %0, %1, %2, %3;" : "=l"(*(u64*)&r)
      : "l"(*(const u64*)&a), "l"(*(const u64*)&b), "l"(*(const u64*)&c));
  return r;
#else
  return make_float2(__fmaf_rn(a.x, b.x, c.x), __fmaf_rn(a.y, b.y, c.y));
#endif
}
__device__ __forceinline__ float2 fmul2(float2 a, float2 b) {
#if __CUDA_ARCH__ >= 1000
  float2 r;
  asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(u64*)&r)
      : "l"(*(const u64*)&a), "l"(*(const u64*)&b));
  return r;
#else
  return make_float2(__fmul_rn(a.x, b.x), __fmul_rn(a.y, b.y));
#endif
}
__device__ __forceinline__ void cp16(float* smem, const float* gmem) {
  const unsigned s = (unsigned)__cvta_generic_to_shared(smem);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(gmem) : "memory");
}
__device__ __forceinline__ void cp_wait_all() { asm volatile("cp.async.wait_all;\n" ::: "memory"); }

// Stage the first np tokens' records of one head (base rp) into sRec (same layout).
__device__ __forceinline__ void stage_records(float* sRec, const float* rp, int np, int tid, int nthr) {
  for (int i = tid; i < np * NHH * DK / 4; i += nthr) cp16(&sRec[i * 4], rp + i * 4);
  for (int i = tid; i < np * NHH * DV / 4; i += nthr) cp16(&sRec[REC_C + i * 4], rp + REC_C + i * 4);
  if (tid < np) sRec[REC_A + tid] = rp[REC_A + tid];
}

#ifndef REPLAY_ONLY
// gdp_recur.py's kernel with FRV state I/O (rows per CTA pinned to 64). Per row
// the window's arithmetic is that kernel's, op for op.
extern "C" __global__ void __launch_bounds__(THREADS) nemotron_shortcut_gdp_frv_verify(
    const u16* __restrict__ q, const u16* __restrict__ k, const u16* __restrict__ v,
    const u16* __restrict__ a, const u16* __restrict__ b,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    float* __restrict__ state, const int* __restrict__ read_idx,
    const int* __restrict__ rec_idx, const int* __restrict__ npend,
    const int* __restrict__ snap_idx,
    u16* __restrict__ out, int heads, long long pool_size, float scale,
    long long sq_n, long long sq_t, long long sq_h,
    long long sk_n, long long sk_t, long long sk_j, long long sk_h,
    long long sv_n, long long sv_t, long long sv_j, long long sv_h,
    long long sa_n, long long sa_t, long long sa_h,
    long long sb_n, long long sb_t, long long sb_j, long long sb_h,
    long long ss_p, long long ss_h, long long ss_v,
    long long so_n, long long so_t, long long so_h) {
  __shared__ __align__(16) float sK[NVEC][DK];
  __shared__ __align__(16) float sQ[T_STEPS][DK];
  __shared__ float sV[NVEC][ROWS_PER_CTA];
  __shared__ float sBeta[NVEC];
  __shared__ float sAlpha[T_STEPS];
  __shared__ __align__(16) float sRec[REC_SMEM];

  const int tid = threadIdx.x;
  const int n = blockIdx.x / heads;
  const int h = blockIdx.x - n * heads;
  const int row_base = blockIdx.y * ROWS_PER_CTA;
  const long long r = read_idx[n];
  if (r < 0 || r >= pool_size) return;
  const long long rs = rec_idx[n];
  const bool rec_ok = rs >= 0 && rs < pool_size;
  int np = rec_ok ? npend[n] : 0;
  np = np < 0 ? 0 : (np > NREC ? NREC : np);
  const long long ws = snap_idx[n];
  const int g = tid / LANES, u = tid % LANES;
  const long long head_off = (long long)h * ss_h + (long long)(row_base + g * RPL) * ss_v + u * 4;
  float* const rp = state + (rec_ok ? rs : 0) * ss_p + (long long)h * ss_h;

  float2 S[RPL][NPR];
  {
    const float* sp = state + r * ss_p + head_off;
#pragma unroll
    for (int i = 0; i < RPL; ++i)
#pragma unroll
      for (int c = 0; c < NCH; ++c) {
        const float4 x = *reinterpret_cast<const float4*>(sp + i * ss_v + c * 4 * LANES);
        S[i][2 * c] = make_float2(x.x, x.y);
        S[i][2 * c + 1] = make_float2(x.z, x.w);
      }
  }
  // The previous step's records (read before this CTA overwrites them).
  if (np > 0) stage_records(sRec, rp, np, tid, THREADS);

  const int warp = tid >> 5, lane = tid & 31;
  constexpr int NWARPS = THREADS / 32;
  constexpr int NV_ALL = NVEC + T_STEPS;
  constexpr int PER_WARP = (NV_ALL + NWARPS - 1) / NWARPS;
  constexpr int VPER = (NVEC * ROWS_PER_CTA + THREADS - 1) / THREADS;
  uint2 raw[PER_WARP];
#pragma unroll
  for (int p = 0; p < PER_WARP; ++p) {
    const int vec = warp + p * NWARPS;
    if (vec < NVEC) {
      const int t = vec / NHH, j = vec - t * NHH;
      raw[p] = *reinterpret_cast<const uint2*>(k + n * sk_n + t * sk_t + j * sk_j + h * sk_h + lane * 4);
    } else if (vec < NV_ALL) {
      raw[p] = *reinterpret_cast<const uint2*>(q + n * sq_n + (vec - NVEC) * sq_t + h * sq_h + lane * 4);
    }
  }
  u16 vraw[VPER];
#pragma unroll
  for (int p = 0; p < VPER; ++p) {
    const int idx = tid + p * THREADS;
    if (idx < NVEC * ROWS_PER_CTA) {
      const int vec = idx / ROWS_PER_CTA, rr = idx - vec * ROWS_PER_CTA;
      const int t = vec / NHH, j = vec - t * NHH;
      vraw[p] = v[n * sv_n + t * sv_t + j * sv_j + h * sv_h + row_base + rr];
    }
  }
  u16 braw = 0, araw = 0;
  float dtb = 0.0f, a_log = 0.0f;
  if (tid < NVEC) {
    const int t = tid / NHH, j = tid - t * NHH;
    braw = b[n * sb_n + t * sb_t + j * sb_j + h * sb_h];
  }
  if (tid < T_STEPS) {
    araw = a[n * sa_n + tid * sa_t + h * sa_h];
    dtb = dt_bias[h];
    a_log = A_log[h];
  }
#pragma unroll
  for (int p = 0; p < PER_WARP; ++p) {
    const int vec = warp + p * NWARPS;
    if (vec < NV_ALL) {
      const float x0 = bf_lo(raw[p].x), x1 = bf_hi(raw[p].x), x2 = bf_lo(raw[p].y), x3 = bf_hi(raw[p].y);
      const float2 sq = ffma2(make_float2(x2, x3), make_float2(x2, x3),
                              ffma2(make_float2(x0, x1), make_float2(x0, x1), make_float2(0.0f, 0.0f)));
      float ss = sq.x + sq.y;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
      float nrm = rsqrtf(ss + 1e-6f);
      float* dst;
      if (vec < NVEC) {
        dst = &sK[vec][lane * 4];
      } else {
        nrm = nrm * scale;
        dst = &sQ[vec - NVEC][lane * 4];
      }
      *reinterpret_cast<float4*>(dst) = make_float4(x0 * nrm, x1 * nrm, x2 * nrm, x3 * nrm);
    }
  }
#pragma unroll
  for (int p = 0; p < VPER; ++p) {
    const int idx = tid + p * THREADS;
    if (idx < NVEC * ROWS_PER_CTA) {
      const int vec = idx / ROWS_PER_CTA, rr = idx - vec * ROWS_PER_CTA;
      sV[vec][rr] = __uint_as_float((u32)vraw[p] << 16);
    }
  }
  // IEEE-accurate gates (gdp_recur.py's).
  if (tid < NVEC) sBeta[tid] = 1.0f / (1.0f + expf(-__uint_as_float((u32)braw << 16)));
  if (tid < T_STEPS) {
    const float x = __uint_as_float((u32)araw << 16) + dtb;
    float sp = x;
    if (x <= 20.0f) sp = log1pf(expf(x));
    sAlpha[tid] = expf((-expf(a_log)) * sp);
  }
  cp_wait_all();
  __syncthreads();

  // This step's key and alpha records (the old ones are staged in sRec).
  if (rec_ok) {
    for (int i = tid; i < NREC * NHH * DK / 4; i += THREADS)
      *reinterpret_cast<float4*>(rp + i * 4) = *reinterpret_cast<const float4*>(&sK[NHH + i / (DK / 4)][(i % (DK / 4)) * 4]);
    if (tid < NREC) rp[REC_A + tid] = sAlpha[tid + 1];
  }

  // Replay the previous window's accepted draft tokens (bitwise its snapshots).
  for (int p = 0; p < np; ++p) {
    const float2 al = make_float2(sRec[REC_A + p], sRec[REC_A + p]);
#pragma unroll
    for (int i = 0; i < RPL; ++i)
#pragma unroll
      for (int c = 0; c < NPR; ++c) S[i][c] = fmul2(S[i][c], al);
#pragma unroll
    for (int j = 0; j < NHH; ++j) {
      const int vec = p * NHH + j;
      float2 kk[NPR];
#pragma unroll
      for (int c = 0; c < NCH; ++c) {
        const float4 x = *reinterpret_cast<const float4*>(&sRec[vec * DK + u * 4 + 4 * LANES * c]);
        kk[2 * c] = make_float2(x.x, x.y);
        kk[2 * c + 1] = make_float2(x.z, x.w);
      }
#pragma unroll
      for (int i = 0; i < RPL; ++i) {
        const float cf = sRec[REC_C + vec * DV + row_base + g * RPL + i];
        const float2 cf2 = make_float2(cf, cf);
#pragma unroll
        for (int c = 0; c < NPR; ++c) S[i][c] = ffma2(kk[c], cf2, S[i][c]);
      }
    }
  }

#pragma unroll
  for (int t = 0; t < T_STEPS; ++t) {
    const float2 al = make_float2(sAlpha[t], sAlpha[t]);
#pragma unroll
    for (int i = 0; i < RPL; ++i)
#pragma unroll
      for (int c = 0; c < NPR; ++c) S[i][c] = fmul2(S[i][c], al);
#pragma unroll
    for (int j = 0; j < NHH; ++j) {
      const int vec = t * NHH + j;
      float2 kk[NPR];
#pragma unroll
      for (int c = 0; c < NCH; ++c) {
        const float4 x = *reinterpret_cast<const float4*>(&sK[vec][u * 4 + 4 * LANES * c]);
        kk[2 * c] = make_float2(x.x, x.y);
        kk[2 * c + 1] = make_float2(x.z, x.w);
      }
      const float beta = sBeta[vec];
      float dot[RPL];
#pragma unroll
      for (int i = 0; i < RPL; ++i) {
        float2 a0 = make_float2(0.0f, 0.0f);
#pragma unroll
        for (int c = 0; c < NPR; ++c) a0 = ffma2(S[i][c], kk[c], a0);
        dot[i] = a0.x + a0.y;
      }
#pragma unroll
      for (int off = 1; off < LANES; off <<= 1)
#pragma unroll
        for (int i = 0; i < RPL; ++i) dot[i] += __shfl_xor_sync(0xffffffffu, dot[i], off);
      float cfs[RPL];
#pragma unroll
      for (int i = 0; i < RPL; ++i) {
        const float cf = (sV[vec][g * RPL + i] - dot[i]) * beta;
        cfs[i] = cf;
        const float2 cf2 = make_float2(cf, cf);
#pragma unroll
        for (int c = 0; c < NPR; ++c) S[i][c] = ffma2(kk[c], cf2, S[i][c]);
      }
      if (t >= 1 && rec_ok && u < RPL) {
        float cv = cfs[0];
#pragma unroll
        for (int i = 1; i < RPL; ++i) cv = (u == i) ? cfs[i] : cv;
        rp[REC_C + ((t - 1) * NHH + j) * DV + row_base + g * RPL + u] = cv;
      }
    }
    if (t == 0 && ws >= 0 && ws < pool_size) {
      float* dp = state + ws * ss_p + head_off;
#pragma unroll
      for (int i = 0; i < RPL; ++i)
#pragma unroll
        for (int c = 0; c < NCH; ++c)
          *reinterpret_cast<float4*>(dp + i * ss_v + c * 4 * LANES) =
              make_float4(S[i][2 * c].x, S[i][2 * c].y, S[i][2 * c + 1].x, S[i][2 * c + 1].y);
    }
    float2 qq[NPR];
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      const float4 x = *reinterpret_cast<const float4*>(&sQ[t][u * 4 + 4 * LANES * c]);
      qq[2 * c] = make_float2(x.x, x.y);
      qq[2 * c + 1] = make_float2(x.z, x.w);
    }
    float o[RPL];
#pragma unroll
    for (int i = 0; i < RPL; ++i) {
      float2 a0 = make_float2(0.0f, 0.0f);
#pragma unroll
      for (int c = 0; c < NPR; ++c) a0 = ffma2(S[i][c], qq[c], a0);
      o[i] = a0.x + a0.y;
    }
#pragma unroll
    for (int off = 1; off < LANES; off <<= 1)
#pragma unroll
      for (int i = 0; i < RPL; ++i) o[i] += __shfl_xor_sync(0xffffffffu, o[i], off);
    if (u < RPL) {
      float ov = o[0];
#pragma unroll
      for (int i = 1; i < RPL; ++i) ov = (u == i) ? o[i] : ov;
      out[n * so_n + t * so_t + h * so_h + row_base + g * RPL + u] = f2bf(ov);
    }
  }
}
#endif

// state[dst] = replay(state[src], np records of state[rec]); one CTA per
// (item, head), RTHREADS threads, 4 consecutive columns of one row per float4.
// dst may be rec (records are staged first) or src (each thread rewrites what
// it read).
extern "C" __global__ void __launch_bounds__(RTHREADS) nemotron_shortcut_gdp_frv_replay(
    float* __restrict__ state, const int* __restrict__ src_idx, const int* __restrict__ rec_idx,
    const int* __restrict__ npend, const int* __restrict__ dst_idx, int heads, long long pool_size,
    long long ss_p, long long ss_h, long long ss_v) {
  __shared__ __align__(16) float sRec[REC_SMEM];
  constexpr int PER = DV * DK / 4 / RTHREADS;
  const int tid = threadIdx.x;
  const int n = blockIdx.x / heads;
  const int h = blockIdx.x - n * heads;
  const long long s = src_idx[n], d = dst_idx[n], rs = rec_idx[n];
  if (s < 0 || s >= pool_size || d < 0 || d >= pool_size) return;
  int np = (rs >= 0 && rs < pool_size) ? npend[n] : 0;
  np = np < 0 ? 0 : (np > NREC ? NREC : np);
  float2 S[PER][2];
  const float* sp = state + s * ss_p + (long long)h * ss_h;
#pragma unroll
  for (int m = 0; m < PER; ++m) {
    const int f = tid + m * RTHREADS, row = f / (DK / 4), col = (f % (DK / 4)) * 4;
    const float4 x = *reinterpret_cast<const float4*>(sp + row * ss_v + col);
    S[m][0] = make_float2(x.x, x.y);
    S[m][1] = make_float2(x.z, x.w);
  }
  if (np > 0) stage_records(sRec, state + rs * ss_p + (long long)h * ss_h, np, tid, RTHREADS);
  cp_wait_all();
  __syncthreads();
  for (int p = 0; p < np; ++p) {
    const float2 al = make_float2(sRec[REC_A + p], sRec[REC_A + p]);
#pragma unroll
    for (int m = 0; m < PER; ++m) {
      S[m][0] = fmul2(S[m][0], al);
      S[m][1] = fmul2(S[m][1], al);
    }
#pragma unroll
    for (int j = 0; j < NHH; ++j) {
      const int vec = p * NHH + j;
#pragma unroll
      for (int m = 0; m < PER; ++m) {
        const int f = tid + m * RTHREADS, row = f / (DK / 4), col = (f % (DK / 4)) * 4;
        const float4 x = *reinterpret_cast<const float4*>(&sRec[vec * DK + col]);
        const float cf = sRec[REC_C + vec * DV + row];
        const float2 cf2 = make_float2(cf, cf);
        S[m][0] = ffma2(make_float2(x.x, x.y), cf2, S[m][0]);
        S[m][1] = ffma2(make_float2(x.z, x.w), cf2, S[m][1]);
      }
    }
  }
  __syncthreads();
  float* dp = state + d * ss_p + (long long)h * ss_h;
#pragma unroll
  for (int m = 0; m < PER; ++m) {
    const int f = tid + m * RTHREADS, row = f / (DK / 4), col = (f % (DK / 4)) * 4;
    *reinterpret_cast<float4*>(dp + row * ss_v + col) = make_float4(S[m][0].x, S[m][0].y, S[m][1].x, S[m][1].y);
  }
}
"""

VERIFY_KERNEL = "nemotron_shortcut_gdp_frv_verify"
REPLAY_KERNEL = "nemotron_shortcut_gdp_frv_replay"
_FRV_FUNCS: dict[tuple, tuple] = {}


def frv_config(num_tokens: int) -> tuple[int, int, int]:
    """(rows per CTA, rows per lane, lanes per row): 64 rows per CTA at every
    batch; lanes as gdp_recur.py's kernel (CAKE's program for T), so every dot
    product is summed in the same order (per-row results do not depend on the
    rows per CTA)."""
    lanes = cake_lanes(num_tokens)
    return ROWS_PER_CTA, (2 if lanes == 4 else 4), lanes


def record_floats(num_tokens: int) -> int:
    """Floats of one head's record block at window length `num_tokens`."""
    n = num_tokens - 1
    return n * 3 * HEAD_K + n * 3 * HEAD_V + n


def frv_supported(num_tokens: int) -> bool:
    """A window of `num_tokens` has a record block that fits in one state
    slot of a head."""
    return num_tokens >= 2 and record_floats(num_tokens) <= HEAD_K * HEAD_V


def defines(num_tokens: int, replay_only: bool = False) -> list[str]:
    """The NVRTC defines of the FRV kernels for a window of `num_tokens`."""
    rows, rpl, lanes = frv_config(num_tokens)
    out = [
        f"-DT_STEPS={num_tokens}",
        f"-DROWS_PER_CTA={rows}",
        f"-DRPL={rpl}",
        f"-DLANES={lanes}",
        f"-DRTHREADS={REPLAY_THREADS}",
    ]
    if replay_only:
        out.append("-DREPLAY_ONLY=1")
    return out


def _frv_func(device: torch.device, num_tokens: int, name: str):
    key = (device.index, num_tokens, name)
    fn = _FRV_FUNCS.get(key)
    if fn is None:
        names = (VERIFY_KERNEL, REPLAY_KERNEL)
        loaded = load_kernels(
            device,
            _FRV_SRC,
            "nemotron_shortcut_gdp_frv.cu",
            defines(num_tokens),
            names,
        )
        for kname, entry in zip(names, loaded):
            _FRV_FUNCS[(device.index, num_tokens, kname)] = entry
        fn = _FRV_FUNCS[key]
    return fn


def precompile(num_tokens: int, device: torch.device) -> None:
    """Load both FRV kernels for `num_tokens` ahead of a graph capture."""
    if frv_supported(num_tokens):
        _frv_func(device, num_tokens, VERIFY_KERNEL)


def _check_pool(state: torch.Tensor) -> None:
    assert state.dtype == torch.float32 and state.dim() == 4
    assert state.shape[2:] == (HEAD_V, HEAD_K), state.shape
    # Records index a head's [64, 128] block as flat floats.
    assert state.stride(3) == 1 and state.stride(2) == HEAD_K, state.stride()
    assert state.stride(1) >= HEAD_V * HEAD_K and state.stride(1) % 4 == 0
    assert state.stride(0) % 4 == 0 and state.data_ptr() % 16 == 0


def _i32(t: torch.Tensor, batch: int) -> torch.Tensor:
    assert t.dtype == torch.int32 and t.dim() == 1 and t.size(0) >= batch, (
        t.dtype,
        t.shape,
    )
    assert t.stride(0) == 1
    return t


def gdp_frv_verify(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    state: torch.Tensor,
    read_idx: torch.Tensor,
    rec_idx: torch.Tensor,
    npend: torch.Tensor,
    snap_idx: torch.Tensor,
    A_log: torch.Tensor,
    a: torch.Tensor,
    dt_bias: torch.Tensor,
    b: torch.Tensor,
    scale: float | None = None,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """FRV verify of a [B, T] window (q [B, T, H, 128], k [B, T, 3, H, 128],
    v [B, T, 3, H, 64], a [B, T, H], b [B, T, 3, H], BF16; state FP32
    [P, H, 64, 128]). Per row n: read the snapshot `state[read_idx[n]]`,
    replay `npend[n]` records of `state[rec_idx[n]]`, run the window,
    write the snapshot after token 0 to `state[snap_idx[n]]` and this
    window's records to `state[rec_idx[n]]`. A negative read slot skips the
    row (no output store, no write); a negative snapshot slot skips that write
    only. Returns the BF16 output [B, T, H, 64]."""
    from cuda.bindings import driver as cu

    B, T, H, DK = q.shape
    assert frv_supported(T), T
    assert (
        k.shape[2] == 3
        and DK == HEAD_K
        and v.shape[-1] == HEAD_V
        and k.shape[-1] == HEAD_K
    )
    assert (
        q.dtype == torch.bfloat16
        and k.dtype == v.dtype == a.dtype == b.dtype == q.dtype
    )
    assert A_log.dtype == dt_bias.dtype == torch.float32
    _check_pool(state)
    for t in (q, k):
        assert t.stride(-1) == 1 and t.data_ptr() % 8 == 0
        assert all(x % 4 == 0 for x in t.stride()[:-1])
    assert v.stride(-1) == 1
    if output is None:
        output = torch.zeros((B, T, H, HEAD_V), dtype=q.dtype, device=q.device)
    assert output.dtype == torch.bfloat16 and output.stride(-1) == 1
    if B == 0:
        return output
    scale = HEAD_K**-0.5 if scale is None else float(scale)
    idx = [_i32(x, B) for x in (read_idx, rec_idx, npend, snap_idx)]
    rows, rpl, lanes = frv_config(T)
    threads = rows // rpl * lanes
    fn, _ = _frv_func(q.device, T, VERIFY_KERNEL)
    P = ctypes.c_void_p
    L = ctypes.c_longlong
    # fmt: off
    vals = (
        q.data_ptr(), k.data_ptr(), v.data_ptr(), a.data_ptr(), b.data_ptr(),
        A_log.data_ptr(), dt_bias.data_ptr(), state.data_ptr(),
        *(x.data_ptr() for x in idx), output.data_ptr(),
        H, state.size(0), scale,
        *q.stride()[:3], *k.stride()[:4], *v.stride()[:4], *a.stride()[:3], *b.stride()[:4],
        *state.stride()[:3], *output.stride()[:3],
    )
    # fmt: on
    types = (P,) * 13 + (ctypes.c_int, L, ctypes.c_float) + (L,) * 24
    stream = cu.CUstream(torch.cuda.current_stream(q.device).cuda_stream)
    (err,) = cu.cuLaunchKernel(
        fn, B * H, HEAD_V // rows, 1, threads, 1, 1, 0, stream, (vals, types), 0
    )
    assert err == cu.CUresult.CUDA_SUCCESS, err
    return output


def gdp_frv_replay(
    state: torch.Tensor,
    src_idx: torch.Tensor,
    rec_idx: torch.Tensor,
    npend: torch.Tensor,
    dst_idx: torch.Tensor,
    num_tokens: int,
) -> None:
    """`state[dst_idx[n]] = replay(state[src_idx[n]], npend[n] records of
    state[rec_idx[n]])` for every n, all heads (records written by an FRV
    verify of window length `num_tokens`). Negative src / dst: skipped."""
    from cuda.bindings import driver as cu

    _check_pool(state)
    n = src_idx.size(0)
    idx = [_i32(x, n) for x in (src_idx, rec_idx, npend, dst_idx)]
    if n == 0:
        return
    H = state.size(1)
    fn, _ = _frv_func(state.device, num_tokens, REPLAY_KERNEL)
    P = ctypes.c_void_p
    L = ctypes.c_longlong
    vals = (
        state.data_ptr(),
        *(x.data_ptr() for x in idx),
        H,
        state.size(0),
        *state.stride()[:3],
    )
    types = (P,) * 5 + (ctypes.c_int, L) + (L,) * 3
    stream = cu.CUstream(torch.cuda.current_stream(state.device).cuda_stream)
    (err,) = cu.cuLaunchKernel(
        fn, n * H, 1, 1, REPLAY_THREADS, 1, 1, 0, stream, (vals, types), 0
    )
    assert err == cu.CUresult.CUDA_SUCCESS, err
