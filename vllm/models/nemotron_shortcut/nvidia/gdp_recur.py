# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CUDA recurrence kernel for the GDP MTP verify.

A drop-in for `flashinfer.cake_gdp.cake_gated_delta_product_mtp` with the
arguments the GDP mixer passes: q / k L2 norm in the kernel, an FP32 state
pool `[P, HV, 64, 128]`, three Householder steps, and a per-token scatter of
the state or one write slot. Per batch row `n` and head `h`::

    alpha_t = exp(-exp(A_log) * softplus(a_t + dt_bias))   # softplus threshold 20
    S = alpha_t * S
    for j < num_householder:
        kq = k_tj * rsqrt(|k_tj|^2 + 1e-6);  u = S kq;  S += sigmoid(b_tj) (v_tj - u) (x) kq
    out_t = S (q_t * rsqrt(|q_t|^2 + 1e-6) * scale)
    state[ssm_state_indices[n, t]] = S        (a negative slot skips the write)

One NVRTC-compiled kernel per (T, tile). State rows are independent, so a
head's 64 rows are split over `64 / rows` CTAs (more CTAs for small batches,
where CAKE runs one CTA per head); short Blackwell windows overlap projection
loads with the state index lookup. Snapshots use coalesced 16-byte stores.
Any T compiles to a static program. CAKE has static programs only for T = 1,
4 and 8, so a six-token window runs its generic program. Per row the arithmetic is
CAKE's lane-owns-rows body, op for op: the lane width of the CAKE program the
call would select, the same FP32 FMA chains and the same shuffle order.

Two things differ from CAKE: the gates are computed with IEEE-accurate math
(beta = 1 / (1 + expf(-b)) with IEEE division, softplus = log1pf(expf(x)),
alpha = expf(-expf(A_log) * softplus); no fast-math build) where CAKE uses
approximate intrinsics, and the state chain's FP32 FMA and multiply keep
denormals where CAKE flushes them. The state stays FP32 and the output BF16;
results differ from CAKE's in the last bits.
"""

# CUDA sources: their lines keep the kernels' own layout.
# ruff: noqa: E501

import ctypes

import torch

from vllm.platforms import current_platform

HEAD_K = 128
HEAD_V = 64
NUM_HOUSEHOLDER = 3

_CUDA_SRC = r"""
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;
#define NHH 3
#define DK 128
#define NVEC (T_STEPS * NHH)
#define THREADS (ROWS_PER_CTA / RPL * LANES)
#define NCH (DK / (4 * LANES))
#define NPR (2 * NCH)

__device__ __forceinline__ float bf_lo(u32 x) { return __uint_as_float(x << 16); }
__device__ __forceinline__ float bf_hi(u32 x) { return __uint_as_float(x & 0xffff0000u); }
__device__ __forceinline__ u16 f2bf(float f) {
  u32 u = __float_as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (u16)((u >> 16) | 0x40u);
  u += 0x7fffu + ((u >> 16) & 1u);
  return (u16)(u >> 16);
}
// The state chain's f32x2 FMA / multiply in IEEE FP32 (denormals kept).
#define F32X2_FMA "fma.rn.f32x2"
#define F32X2_MUL "mul.rn.f32x2"
__device__ __forceinline__ float2 ffma2(float2 a, float2 b, float2 c) {
#if __CUDA_ARCH__ >= 1000
  float2 r;
  asm(F32X2_FMA " %0, %1, %2, %3;" : "=l"(*(u64*)&r)
      : "l"(*(const u64*)&a), "l"(*(const u64*)&b), "l"(*(const u64*)&c));
  return r;
#else
  return make_float2(__fmaf_rn(a.x, b.x, c.x), __fmaf_rn(a.y, b.y, c.y));
#endif
}
__device__ __forceinline__ float2 fmul2(float2 a, float2 b) {
#if __CUDA_ARCH__ >= 1000
  float2 r;
  asm(F32X2_MUL " %0, %1, %2;" : "=l"(*(u64*)&r)
      : "l"(*(const u64*)&a), "l"(*(const u64*)&b));
  return r;
#else
  return make_float2(__fmul_rn(a.x, b.x), __fmul_rn(a.y, b.y));
#endif
}

// NVRTC 13.0 fits four CTAs per SM at 128 registers per thread.
// Forcing that limit on 13.2 and 13.5 spills state to local memory.
#define LARGE_VERIFY (T_STEPS == 3 && ROWS_PER_CTA == 64 && RPL == 2 && LANES == 4)
#if (__CUDA_ARCH__ == 1000 || __CUDA_ARCH__ == 1030) && LARGE_VERIFY && \
    __CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ == 0
#define GDP_LAUNCH_BOUNDS __launch_bounds__(THREADS, 4)
#else
#define GDP_LAUNCH_BOUNDS __launch_bounds__(THREADS)
#endif

// One CTA = ROWS_PER_CTA state rows of one (batch row, head); LANES lanes per
// row, lane u owns columns u*4 + 4*LANES*c + {0..3} (c < NCH) of RPL rows. Per
// row the op sequence is CAKE's lane-owns-rows body with the same lane width:
// one f32x2 FMA chain over the lane's columns, then xor-shuffle sums 1, 2(, 4).
extern "C" __global__ void GDP_LAUNCH_BOUNDS nemotron_shortcut_gdp_recur(
    const u16* __restrict__ q, const u16* __restrict__ k, const u16* __restrict__ v,
    const u16* __restrict__ a, const u16* __restrict__ b,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    float* __restrict__ state, const int* __restrict__ read_idx,
    const int* __restrict__ write_idx, const int* __restrict__ scatter,
    u16* __restrict__ out, int heads, long long pool_size, float scale, int use_scatter,
    long long sq_n, long long sq_t, long long sq_h,
    long long sk_n, long long sk_t, long long sk_j, long long sk_h,
    long long sv_n, long long sv_t, long long sv_j, long long sv_h,
    long long sa_n, long long sa_t, long long sa_h,
    long long sb_n, long long sb_t, long long sb_j, long long sb_h,
    long long ss_p, long long ss_h, long long ss_v,
    long long sc_n, long long sc_t,
    long long so_n, long long so_t, long long so_h) {
  __shared__ __align__(16) float sK[NVEC][DK];
  __shared__ __align__(16) float sQ[T_STEPS][DK];
  __shared__ float sV[NVEC][ROWS_PER_CTA];
  __shared__ float sBeta[NVEC];
  __shared__ float sAlpha[T_STEPS];
  __shared__ long long sSlot[T_STEPS];

  const int tid = threadIdx.x;
  const int n = blockIdx.x / heads;
  const int h = blockIdx.x - n * heads;
  const int row_base = blockIdx.y * ROWS_PER_CTA;
  const long long r = read_idx[n];
  // Issue the independent projection loads while read_idx is in
  // flight. Only the state access depends on the slot being in range.
  // On the two-warp verify tile SM100 also benefits at seven tokens.
  // Keep larger tiles on their existing schedule.
  constexpr bool short_verify =
      (T_STEPS == 6 || (__CUDA_ARCH__ == 1000 && T_STEPS == 7)) &&
      ROWS_PER_CTA == 16 && RPL == 1 && LANES == 4;
  constexpr bool overlap = (__CUDA_ARCH__ == 1000 || __CUDA_ARCH__ == 1030) &&
                           ((T_STEPS >= 3 && T_STEPS <= 5) || short_verify);
  const bool valid = r >= 0 && r < pool_size;
  if (!overlap && !valid) return;
  const int g = tid / LANES, u = tid % LANES;
  // On the large SM100 three-token tile a warp owns 16 rows. Group g
  // takes row g within each of two contiguous eight-row stripes so the
  // groups of a warp access adjacent rows at each snapshot store.
  constexpr bool striped = __CUDA_ARCH__ == 1000 && LARGE_VERIFY;
  constexpr int row_step = striped ? 32 / LANES : 1;
  const int row = (g / row_step) * (RPL * row_step) + g % row_step;
  const long long head_off = (long long)h * ss_h + (long long)(row_base + row) * ss_v + u * 4;

  float2 S[RPL][NPR];
  auto load_state = [&]() {
    const float* sp = state + r * ss_p + head_off;
#pragma unroll
    for (int i = 0; i < RPL; ++i)
#pragma unroll
      for (int c = 0; c < NCH; ++c) {
        const float4 x = *reinterpret_cast<const float4*>(sp + i * row_step * ss_v + c * 4 * LANES);
        S[i][2 * c] = make_float2(x.x, x.y);
        S[i][2 * c + 1] = make_float2(x.z, x.w);
      }
  };
  if (!overlap) load_state();

  // Issue independent projection loads before evaluating the gates.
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
  int sraw = -1;
  float dtb = 0.0f, a_log = 0.0f;
  // Let another warp evaluate beta alongside warp zero's decay gate.
  const unsigned bi = overlap && NWARPS > 1 ? tid - (striped ? 64 : 32) : tid;
  if (bi < NVEC) {
    const int t = bi / NHH, j = bi - t * NHH;
    braw = b[n * sb_n + t * sb_t + j * sb_j + h * sb_h];
  }
  if (tid < T_STEPS) {
    araw = a[n * sa_n + tid * sa_t + h * sa_h];
    dtb = dt_bias[h];
    a_log = A_log[h];
    if (use_scatter) sraw = scatter[n * sc_n + tid * sc_t];
  }
  if (overlap && !valid) return;
  auto eval_gates = [&]() {
    // IEEE-accurate gates (libdevice expf / log1pf, IEEE division; built
    // without --use_fast_math).
    if (bi < NVEC) sBeta[bi] = 1.0f / (1.0f + expf(-__uint_as_float((u32)braw << 16)));
    if (tid < T_STEPS) {
      const float x = __uint_as_float((u32)araw << 16) + dtb;
      float sp = x;
      if (x <= 20.0f) sp = log1pf(expf(x));
      sAlpha[tid] = expf((-expf(a_log)) * sp);
      sSlot[tid] = (long long)sraw;
    }
  };
  // Evaluate gates before normalizing Q/K on the striped tile and
  // shorten the live range of the 64 state floats per thread.
  if constexpr (striped) eval_gates();
  else if (overlap) load_state();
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
  if constexpr (striped) load_state();
  else eval_gates();
  __syncthreads();

#pragma unroll
  for (int t = 0; t < T_STEPS; ++t) {
    // Let the gated norm set up its indices during the final token. On
    // SM103 signaling at entry instead costs throughput on large grids.
    if constexpr (overlap) {
      if (t == T_STEPS - 1 && tid == 0)
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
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
#pragma unroll
      for (int i = 0; i < RPL; ++i) {
        const float cf = (sV[vec][row + i * row_step] - dot[i]) * beta;
        const float2 cf2 = make_float2(cf, cf);
#pragma unroll
        for (int c = 0; c < NPR; ++c) S[i][c] = ffma2(kk[c], cf2, S[i][c]);
      }
    }
    const long long slot = sSlot[t];
    if (slot >= 0 && slot < pool_size) {
      float* dp = state + slot * ss_p + head_off;
      // Write the same columns of both stripes together on SM100.
#pragma unroll
      for (int p = 0; p < RPL * NCH; ++p) {
        const int i = striped ? p % RPL : p / NCH;
        const int c = striped ? p / RPL : p % NCH;
        *reinterpret_cast<float4*>(dp + i * row_step * ss_v + c * 4 * LANES) =
            make_float4(S[i][2 * c].x, S[i][2 * c].y, S[i][2 * c + 1].x, S[i][2 * c + 1].y);
      }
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
      out[n * so_n + t * so_t + h * so_h + row_base + row + u * row_step] = f2bf(ov);
    }
  }
  if (!use_scatter) {
    const long long w = write_idx[n];
    if (w >= 0 && w < pool_size) {
      float* dp = state + w * ss_p + head_off;
#pragma unroll
      for (int i = 0; i < RPL; ++i)
#pragma unroll
        for (int c = 0; c < NCH; ++c)
          *reinterpret_cast<float4*>(dp + i * row_step * ss_v + c * 4 * LANES) =
              make_float4(S[i][2 * c].x, S[i][2 * c].y, S[i][2 * c + 1].x, S[i][2 * c + 1].y);
    }
  }
}
"""

KERNEL_NAME = "nemotron_shortcut_gdp_recur"
_CUDA_FUNCS: dict[tuple, tuple] = {}


def supported(num_householder: int, key_dim: int, value_dim: int) -> bool:
    """Whether these kernels serve a GDP layer of these shapes here: three
    Householder steps, 128-wide keys and 64-wide values, on a CUDA device.

    NVRTC compiles the kernels at startup through the CUDA Python bindings
    (`cuda.bindings`, which PyTorch's CUDA wheels install), imported where
    they are used: a missing binding or a failed build raises."""
    return (
        num_householder == NUM_HOUSEHOLDER
        and key_dim == HEAD_K
        and value_dim == HEAD_V
        and current_platform.is_cuda()
    )


def load_kernels(
    device: torch.device,
    src: str,
    filename: str,
    defines: list[str],
    names: tuple[str, ...],
) -> list[tuple]:
    """Compile `src` with NVRTC for `device` and load the kernels `names`
    from it: one (function, module) pair per name.

    NVRTC's defaults apply (no fast math: --ftz=false --prec-div=true
    --prec-sqrt=true; --fmad=true). Module loading is not allowed during a CUDA
    graph capture, so callers load their kernels ahead of one.
    """
    from cuda.bindings import driver as cu
    from cuda.bindings import nvrtc

    major, minor = torch.cuda.get_device_capability(device)
    arch = f"sm_{major}{minor}" + ("a" if major >= 9 else "")
    opts = [f"--gpu-architecture={arch}", "-std=c++17", *defines]
    err, prog = nvrtc.nvrtcCreateProgram(src.encode(), filename.encode(), 0, [], [])
    assert err == nvrtc.nvrtcResult.NVRTC_SUCCESS, err
    (err,) = nvrtc.nvrtcCompileProgram(prog, len(opts), [o.encode() for o in opts])
    if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
        _, size = nvrtc.nvrtcGetProgramLogSize(prog)
        log = b" " * size
        nvrtc.nvrtcGetProgramLog(prog, log)
        raise RuntimeError(
            f"{filename}: NVRTC compile failed ({opts}):\n{log.decode()}"
        )
    _, size = nvrtc.nvrtcGetCUBINSize(prog)
    cubin = b" " * size
    (err,) = nvrtc.nvrtcGetCUBIN(prog, cubin)
    assert err == nvrtc.nvrtcResult.NVRTC_SUCCESS, err
    nvrtc.nvrtcDestroyProgram(prog)
    loaded = []
    with torch.accelerator.device_index(device.index):
        torch.cuda.init()
        err, module = cu.cuModuleLoadData(cubin)
        assert err == cu.CUresult.CUDA_SUCCESS, err
        for name in names:
            err, fn = cu.cuModuleGetFunction(module, name.encode())
            assert err == cu.CUresult.CUDA_SUCCESS, (name, err)
            loaded.append((fn, module))
    return loaded


def _cuda_func(device: torch.device, T: int, rows: int, rpl: int, lanes: int):
    key = (device.index, T, rows, rpl, lanes)
    fn = _CUDA_FUNCS.get(key)
    if fn is None:
        defines = [
            f"-DT_STEPS={T}",
            f"-DROWS_PER_CTA={rows}",
            f"-DRPL={rpl}",
            f"-DLANES={lanes}",
        ]
        fn = _CUDA_FUNCS[key] = load_kernels(
            device, _CUDA_SRC, f"{KERNEL_NAME}.cu", defines, (KERNEL_NAME,)
        )[0]
    return fn


def cake_lanes(num_tokens: int) -> int:
    """Lanes per state row of the CAKE program the call would run (static
    T = 1 / 4 / 8 programs: 8; the runtime-T program: 4), so that the CUDA
    kernel sums every dot product in CAKE's order."""
    return 8 if num_tokens in (1, 4, 8) else 4


def precompile(num_tokens: int, device: torch.device) -> None:
    """Load every program the verify can launch for a window of
    `num_tokens` ahead of use (module loading is not allowed while a CUDA
    graph is captured)."""
    for batch in (1, 32, 320, 4096):
        _cuda_func(device, num_tokens, *default_cuda_config(batch, 1, num_tokens))


def default_cuda_config(
    batch: int, heads: int, num_tokens: int
) -> tuple[int, int, int]:
    """(state rows per CTA, rows per lane, lanes per row) per problem size."""
    state_heads = batch * heads
    lanes = cake_lanes(num_tokens)
    if lanes == 4:
        if state_heads <= 64:
            return 16, 1, 4
        if state_heads <= 640:
            return 32, 2, 4
        return 64, 2, 4
    if state_heads <= 16:
        return 16, 1, 8
    if state_heads <= 64:
        return 32, 1, 8
    if state_heads <= 640:
        return 16, 2, 8
    return 64, 4, 8


def gdp_recur_mtp_cuda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    initial_state: torch.Tensor,
    initial_state_indices: torch.Tensor,
    A_log: torch.Tensor,
    a: torch.Tensor,
    dt_bias: torch.Tensor,
    b: torch.Tensor,
    scale: float | None = None,
    output: torch.Tensor | None = None,
    ssm_state_indices: torch.Tensor | None = None,
    output_state_indices: torch.Tensor | None = None,
    config: tuple[int, ...] | None = None,
    disable_state_update: bool | None = False,
    use_qk_l2norm: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`cake_gated_delta_product_mtp(..., use_qk_l2norm=True,
    disable_state_update=False)` semantics: q `[B, T, H, 128]`, k
    `[B, T, 3, H, 128]`, v `[B, T, 3, H, 64]`, a `[B, T, H]`, b
    `[B, T, 3, H]` (BF16 views, last dim dense), FP32 A_log / dt_bias
    `[H]`, FP32 state pool. Rows with a negative read slot are skipped (their
    output keeps its value). `config`: (rows per CTA, rows per lane[, lanes
    per row]) instead of the default; a row's results do not depend on it."""
    assert use_qk_l2norm and not disable_state_update, "the GDP mixer's calls only"
    B, T, H, DK = q.shape
    NH = k.shape[2]
    assert NH == NUM_HOUSEHOLDER and DK == HEAD_K
    assert v.shape[-1] == HEAD_V and k.shape[-1] == HEAD_K
    assert q.dtype == torch.bfloat16
    assert k.dtype == v.dtype == a.dtype == b.dtype == q.dtype
    assert initial_state.dtype == torch.float32 and initial_state.stride(-1) == 1
    assert A_log.dtype == dt_bias.dtype == torch.float32
    assert all(x % 4 == 0 for x in initial_state.stride()[:3])
    assert initial_state.data_ptr() % 16 == 0
    for t in (q, k):
        assert t.stride(-1) == 1 and t.data_ptr() % 8 == 0
        assert all(x % 4 == 0 for x in t.stride()[:-1])
    assert v.stride(-1) == 1
    if output is None:
        output = torch.zeros((B, T, H, HEAD_V), dtype=q.dtype, device=q.device)
    assert output.dtype == torch.bfloat16 and output.stride(-1) == 1
    if B == 0 or T == 0:
        return output, initial_state
    scale = HEAD_K**-0.5 if scale is None else float(scale)
    scatter = ssm_state_indices is not None
    read = initial_state_indices
    assert read.dtype == torch.int32
    write = read if output_state_indices is None else output_state_indices
    sc = ssm_state_indices if ssm_state_indices is not None else read.view(B, 1)
    assert write.dtype == torch.int32 and sc.dtype == torch.int32
    if config is None:
        config = default_cuda_config(B, H, T)
    elif len(config) == 2:
        config = (*config, cake_lanes(T))
    rows, rpl, lanes = config
    threads = rows // rpl * lanes
    assert lanes in (4, 8) and HEAD_V % rows == 0 and rows % rpl == 0 and rpl <= lanes
    assert threads % 32 == 0 and 3 * T <= threads <= 1024, (config, T)
    fn, _ = _cuda_func(q.device, T, rows, rpl, lanes)
    from cuda.bindings import driver as cu

    P = ctypes.c_void_p
    L = ctypes.c_longlong
    # fmt: off
    vals = (
        q.data_ptr(), k.data_ptr(), v.data_ptr(), a.data_ptr(), b.data_ptr(),
        A_log.data_ptr(), dt_bias.data_ptr(), initial_state.data_ptr(), read.data_ptr(),
        write.data_ptr(), sc.data_ptr(), output.data_ptr(),
        H, initial_state.size(0), scale, int(scatter),
        *q.stride()[:3], *k.stride()[:4], *v.stride()[:4], *a.stride()[:3], *b.stride()[:4],
        *initial_state.stride()[:3], *sc.stride()[:2], *output.stride()[:3],
    )
    # fmt: on
    types = (P,) * 12 + (ctypes.c_int, L, ctypes.c_float, ctypes.c_int) + (L,) * 26
    stream = cu.CUstream(torch.cuda.current_stream(q.device).cuda_stream)
    (err,) = cu.cuLaunchKernel(
        fn, B * H, HEAD_V // rows, 1, threads, 1, 1, 0, stream, (vals, types), 0
    )
    assert err == cu.CUresult.CUDA_SUCCESS, err
    return output, initial_state
