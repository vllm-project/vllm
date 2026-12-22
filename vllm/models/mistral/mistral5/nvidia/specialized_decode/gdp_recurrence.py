# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Gated DeltaProduct mixer between its two GEMMs in one CUDA kernel: the width-4
causal convolution and its state, the L2 norms, the decay and beta gates, the delta rule
over a verify window with a state snapshot per token, and the gated output RMSNorm.

One CTA runs one (request, head). `LANES` threads share a state row, as in FlashInfer's
Cake kernel, and every step is the instruction sequence of the stock kernel it replaces
(`gdn_decode_prep`'s convolution, Cake, `layer_norm_fwd_kernel`), so for the same
projections the states and outputs are Cake's bit for bit. `lower_bound` clamps the log
decay, which released FlashInfer's Cake cannot.

Before the PDL wait the kernel reads weights, the slot table and this layer's states,
which the previous step's graph wrote. So the kernel before it must start its dependents
only after its own wait. The mixer's GEMMs do: split-K waits first, cuBLAS never starts
them early.
"""

# CUDA sources: their lines keep the kernel's own layout.
# ruff: noqa: E501

import ctypes
import math
from functools import cache

import torch

from vllm.models.nemotron_shortcut.nvidia.gdp_recur import load_kernels
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

TOKENS = 4  # per request
HOUSEHOLDER = 3
KEY = 128
VALUE = 64
# Projection columns of a head: q, k, v, output gate.
HEAD_COLUMNS = KEY + HOUSEHOLDER * (KEY + VALUE) + VALUE
HEAD_LOGITS = 1 + HOUSEHOLDER  # decay, betas

_NAME = "mistral5_gdp_recurrence"
_THREADS = 256
_HALF_SM_BYTES = 110_000  # with the static arrays, over half of an SM's shared memory
_SOURCE = r"""
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;
#define T 4
#define NHH 3
#define DK 128
#define DV 64
#define LANES 8
#define RPL 2  // state rows per lane
#define NCH (DK / (4 * LANES))
#define NPR (2 * NCH)
#define THREADS (DV / RPL * LANES)
#define NWARPS (THREADS / 32)
#define QK_VECS (T * (1 + NHH))
#define V_CHANNELS (NHH * DV)

__device__ __forceinline__ float bf(u16 x) { return __uint_as_float((u32)x << 16); }
__device__ __forceinline__ float bf_lo(u32 x) { return __uint_as_float(x << 16); }
__device__ __forceinline__ float bf_hi(u32 x) { return __uint_as_float(x & 0xffff0000u); }
__device__ __forceinline__ u16 to_bf(float x) {
  u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x)); return r;
}
__device__ __forceinline__ float2 fma2(float2 a, float2 b, float2 c) {
  float2 r;
  asm("fma.rn.ftz.f32x2 %0, %1, %2, %3;" : "=l"(*(u64*)&r)
      : "l"(*(const u64*)&a), "l"(*(const u64*)&b), "l"(*(const u64*)&c));
  return r;
}
__device__ __forceinline__ float2 mul2(float2 a, float2 b) {
  float2 r;
  asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(u64*)&r)
      : "l"(*(const u64*)&a), "l"(*(const u64*)&b));
  return r;
}
__device__ __forceinline__ float rcp(float x) {
  float r; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r;
}
// Triton's tl.exp, fp32 division and tl.rsqrt.
__device__ __forceinline__ float tl_exp(float x) {
  float r; asm("{ .reg .f32 t; mul.f32 t, %1, 0f3FB8AA3B; ex2.approx.f32 %0, t; }" : "=f"(r) : "f"(x)); return r;
}
__device__ __forceinline__ float tl_div(float a, float b) {
  float r; asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r;
}
__device__ __forceinline__ float tl_rsqrt(float x) {
  float r; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r;
}
// The convolution and SiLU of one channel, rounded to BF16.
__device__ __forceinline__ u16 conv(u16 x0, u16 x1, u16 x2, u16 x3, const u16* w) {
  // PyTorch's promotion rounds each BF16 product before the FP32 sum.
  float acc = 0.0f + bf(to_bf(bf(x0) * bf(w[0])));
  acc += bf(to_bf(bf(x1) * bf(w[1])));
  acc += bf(to_bf(bf(x2) * bf(w[2])));
  acc += bf(to_bf(bf(x3) * bf(w[3])));
  return to_bf(tl_div(acc, 1.0f + tl_exp(-acc)));
}

struct Args {
  const u16* x; long long x_row;            // [R, 768 heads]: q, k, v, gate
  const u16* logits; long long logits_row;  // [R, 4 heads]: decay, betas (head-major)
  const u16* conv_weight;                   // [704 heads, 4]
  const u16* norm_weight;                   // [64 heads]
  const float* a_log; const float* dt_bias;
  u16* conv_state; long long cs_slot, cs_dim, cs_tok;
  float* state; long long st_slot, st_head, st_row;
  const int* slots; long long slots_row;    // [B, >= T]
  const int* accepted;                      // [B]
  u16* out; long long out_row;              // [R, 64 heads]
  int heads, null_slot;
  float scale, lower_bound, eps;
};

extern "C" __global__ void __launch_bounds__(THREADS) mistral5_gdp_recurrence(Args p) {
  __shared__ __align__(16) float sK[T * NHH][DK];
  __shared__ __align__(16) float sQ[T][DK];
  __shared__ __align__(16) float sV[T * NHH][DV];
  __shared__ float sO[T][DV];
  __shared__ float sBeta[T * NHH], sAlpha[T];

  asm volatile("griddepcontrol.launch_dependents;");
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int b = blockIdx.x / p.heads, h = blockIdx.x - b * p.heads;
  const int H = p.heads;
  const long long token0 = (long long)b * T;
  const int* slots = p.slots + b * p.slots_row;
  const int offset = p.accepted[b] - 1;
  const int conv_slot = slots[0];
  const int read_slot = conv_slot > p.null_slot ? slots[offset] : p.null_slot;
  u16* out = p.out + token0 * p.out_row + h * DV;
  // CUDA-graph padding: no state, zero outputs.
  if (read_slot <= p.null_slot) {
    asm volatile("griddepcontrol.wait;");
    for (int i = tid; i < T * DV; i += THREADS) out[(i / DV) * p.out_row + i % DV] = 0;
    return;
  }

  const int g = tid / LANES, u = tid % LANES;
  const long long rows_at = h * p.st_head + (long long)(g * RPL) * p.st_row + u * 4;
  float2 S[RPL][NPR];
  {
    const float* sp = p.state + read_slot * p.st_slot + rows_at;
#pragma unroll
    for (int i = 0; i < RPL; ++i)
#pragma unroll
      for (int c = 0; c < NCH; ++c) {
        const float4 s = *reinterpret_cast<const float4*>(sp + i * p.st_row + c * 4 * LANES);
        S[i][2 * c] = make_float2(s.x, s.y);
        S[i][2 * c + 1] = make_float2(s.z, s.w);
      }
  }

  // q and k: one warp per (token, vector), four channels per lane; v: one channel per
  // thread. Each reads the three prior inputs and the filter before the wait.
  constexpr int QK_PER_WARP = (QK_VECS + NWARPS - 1) / NWARPS;
  constexpr int V_PER_THREAD = (V_CHANNELS + THREADS - 1) / THREADS;
  u16* cs = p.conv_state + conv_slot * p.cs_slot;
  u16 taps[QK_PER_WARP][4][3], vtaps[V_PER_THREAD][3];
  u32 filter[QK_PER_WARP][8], vfilter[V_PER_THREAD][2];
#pragma unroll
  for (int n = 0; n < QK_PER_WARP; ++n) {
    const int vec = warp + n * NWARPS, s = vec / T;
    if (vec < QK_VECS) {
      const int ch = (s == 0 ? h * DK : H * DK + (h * NHH + s - 1) * DK) + 4 * lane;
#pragma unroll
      for (int e = 0; e < 4; ++e)
#pragma unroll
        for (int i = 0; i < 3; ++i) taps[n][e][i] = cs[(ch + e) * p.cs_dim + (offset + i) * p.cs_tok];
      const uint4 lo = *reinterpret_cast<const uint4*>(p.conv_weight + ch * 4);
      const uint4 hi = *reinterpret_cast<const uint4*>(p.conv_weight + ch * 4 + 8);
      filter[n][0] = lo.x; filter[n][1] = lo.y; filter[n][2] = lo.z; filter[n][3] = lo.w;
      filter[n][4] = hi.x; filter[n][5] = hi.y; filter[n][6] = hi.z; filter[n][7] = hi.w;
    }
  }
  const int v_base = H * DK * (1 + NHH) + h * NHH * DV;
#pragma unroll
  for (int n = 0; n < V_PER_THREAD; ++n) {
    const int c = tid + n * THREADS;
    if (c < V_CHANNELS) {
#pragma unroll
      for (int i = 0; i < 3; ++i) vtaps[n][i] = cs[(v_base + c) * p.cs_dim + (offset + i) * p.cs_tok];
      const uint2 w = *reinterpret_cast<const uint2*>(p.conv_weight + (v_base + c) * 4);
      vfilter[n][0] = w.x; vfilter[n][1] = w.y;
    }
  }
  float a_log = 0.0f, dt = 0.0f, nw0 = 0.0f, nw1 = 0.0f;
  if (tid < T) { a_log = p.a_log[h]; dt = p.dt_bias[h]; }
  if (warp < T) { nw0 = bf(p.norm_weight[h * DV + 2 * lane]); nw1 = bf(p.norm_weight[h * DV + 2 * lane + 1]); }

  asm volatile("griddepcontrol.wait;");

  const u16* x = p.x + token0 * p.x_row;
  uint2 in[QK_PER_WARP][T];
  u16 vin[V_PER_THREAD][T];
#pragma unroll
  for (int n = 0; n < QK_PER_WARP; ++n) {
    const int vec = warp + n * NWARPS, s = vec / T;
    if (vec < QK_VECS) {
      const int ch = (s == 0 ? h * DK : H * DK + (h * NHH + s - 1) * DK) + 4 * lane;
#pragma unroll
      for (int i = 0; i < T; ++i) in[n][i] = *reinterpret_cast<const uint2*>(x + i * p.x_row + ch);
    }
  }
#pragma unroll
  for (int n = 0; n < V_PER_THREAD; ++n) {
    const int c = tid + n * THREADS;
    if (c < V_CHANNELS)
#pragma unroll
      for (int i = 0; i < T; ++i) vin[n][i] = x[i * p.x_row + v_base + c];
  }
  const u16* logits = p.logits + token0 * p.logits_row;
  u16 braw = 0, araw = 0, zraw[RPL] = {};
  if (tid < T * NHH) braw = logits[(tid / NHH) * p.logits_row + H + h * NHH + tid % NHH];
  if (tid < T) araw = logits[tid * p.logits_row + h];
  if (u < T)
#pragma unroll
    for (int i = 0; i < RPL; ++i) zraw[i] = x[u * p.x_row + H * (HEAD_COLUMNS - DV) + h * DV + g * RPL + i];

#pragma unroll
  for (int n = 0; n < QK_PER_WARP; ++n) {
    const int vec = warp + n * NWARPS, s = vec / T, t = vec % T;
    if (vec < QK_VECS) {
      float y[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        u16 win[3 + T];
        win[0] = taps[n][e][0]; win[1] = taps[n][e][1]; win[2] = taps[n][e][2];
#pragma unroll
        for (int i = 0; i < T; ++i) {
          const u32 pair = e < 2 ? in[n][i].x : in[n][i].y;
          win[3 + i] = (u16)(e & 1 ? pair >> 16 : pair);
        }
        const u16 w[4] = {(u16)filter[n][2 * e], (u16)(filter[n][2 * e] >> 16),
                          (u16)filter[n][2 * e + 1], (u16)(filter[n][2 * e + 1] >> 16)};
        u16 a0 = win[0], a1 = win[1], a2 = win[2], a3 = win[3];
#pragma unroll
        for (int i = 1; i < T; ++i)
          if (t == i) { a0 = win[i]; a1 = win[i + 1]; a2 = win[i + 2]; a3 = win[i + 3]; }
        y[e] = bf(conv(a0, a1, a2, a3, w));
      }
      const float2 y0 = make_float2(y[0], y[1]), y1 = make_float2(y[2], y[3]);
      const float2 sq = fma2(y1, y1, fma2(y0, y0, make_float2(0.0f, 0.0f)));
      float sum = sq.x + sq.y;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
      float norm = rsqrtf(sum + 1e-06f);
      if (s == 0) norm = norm * p.scale;
      const float2 norm2 = make_float2(norm, norm);
      const float2 z0 = mul2(y0, norm2), z1 = mul2(y1, norm2);
      float* dst = s == 0 ? &sQ[t][4 * lane] : &sK[t * NHH + s - 1][4 * lane];
      *reinterpret_cast<float4*>(dst) = make_float4(z0.x, z0.y, z1.x, z1.y);
    }
  }
#pragma unroll
  for (int n = 0; n < V_PER_THREAD; ++n) {
    const int c = tid + n * THREADS;
    if (c < V_CHANNELS) {
      const u16 w[4] = {(u16)vfilter[n][0], (u16)(vfilter[n][0] >> 16), (u16)vfilter[n][1], (u16)(vfilter[n][1] >> 16)};
      const u16 win[3 + T] = {vtaps[n][0], vtaps[n][1], vtaps[n][2], vin[n][0], vin[n][1], vin[n][2], vin[n][3]};
#pragma unroll
      for (int t = 0; t < T; ++t)
        sV[t * NHH + c / DV][c % DV] = bf(conv(win[t], win[t + 1], win[t + 2], win[t + 3], w));
    }
  }
  if (tid < T * NHH) sBeta[tid] = rcp(1.0f + __expf(-bf(braw)));
  if (tid < T) {
    const float xv = bf(araw) + dt;
    float softplus = xv;
    if (xv <= 20.0f) {
      float lg; asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(lg) : "f"(1.0f + __expf(xv)));
      softplus = lg * 0.6931472f;
    }
    sAlpha[tid] = __expf(fmaxf(-__expf(a_log) * softplus, p.lower_bound));
  }
  __syncthreads();

  // Every thread has read the old window: store [c1, c2, x0, .., x3].
#pragma unroll
  for (int n = 0; n < QK_PER_WARP; ++n) {
    const int vec = warp + n * NWARPS, s = vec / T;
    if (vec < QK_VECS && vec % T == 0) {
      const int ch = (s == 0 ? h * DK : H * DK + (h * NHH + s - 1) * DK) + 4 * lane;
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        u16* row = cs + (ch + e) * p.cs_dim;
        row[0] = taps[n][e][1];
        row[p.cs_tok] = taps[n][e][2];
#pragma unroll
        for (int i = 0; i < T; ++i) {
          const u32 pair = e < 2 ? in[n][i].x : in[n][i].y;
          row[(2 + i) * p.cs_tok] = (u16)(e & 1 ? pair >> 16 : pair);
        }
      }
    }
  }
#pragma unroll
  for (int n = 0; n < V_PER_THREAD; ++n) {
    const int c = tid + n * THREADS;
    if (c < V_CHANNELS) {
      u16* row = cs + (v_base + c) * p.cs_dim;
      row[0] = vtaps[n][1];
      row[p.cs_tok] = vtaps[n][2];
#pragma unroll
      for (int i = 0; i < T; ++i) row[(2 + i) * p.cs_tok] = vin[n][i];
    }
  }

  float o_own[RPL] = {};
#pragma unroll 1
  for (int t = 0; t < T; ++t) {
    const float2 alpha = make_float2(sAlpha[t], sAlpha[t]);
#pragma unroll
    for (int i = 0; i < RPL; ++i)
#pragma unroll
      for (int c = 0; c < NPR; ++c) S[i][c] = mul2(S[i][c], alpha);
    // The updates (j < NHH), then the readout with q.
#pragma unroll
    for (int j = 0; j <= NHH; ++j) {
      const float* vecs = j < NHH ? &sK[t * NHH + j][0] : &sQ[t][0];
      float2 kk[NPR];
#pragma unroll
      for (int c = 0; c < NCH; ++c) {
        const float4 k = *reinterpret_cast<const float4*>(vecs + u * 4 + 4 * LANES * c);
        kk[2 * c] = make_float2(k.x, k.y);
        kk[2 * c + 1] = make_float2(k.z, k.w);
      }
      float dot[RPL];
#pragma unroll
      for (int i = 0; i < RPL; ++i) {
        float2 acc = make_float2(0.0f, 0.0f);
#pragma unroll
        for (int c = 0; c < NPR; ++c) acc = fma2(S[i][c], kk[c], acc);
        dot[i] = acc.x + acc.y;
      }
#pragma unroll
      for (int o = 1; o < LANES; o <<= 1)
#pragma unroll
        for (int i = 0; i < RPL; ++i) dot[i] = dot[i] + __shfl_xor_sync(0xffffffffu, dot[i], o);
      if (j < NHH) {
#pragma unroll
        for (int i = 0; i < RPL; ++i) {
          const float vn = (sV[t * NHH + j][g * RPL + i] - dot[i]) * sBeta[t * NHH + j];
          const float2 vn2 = make_float2(vn, vn);
#pragma unroll
          for (int c = 0; c < NPR; ++c) S[i][c] = fma2(kk[c], vn2, S[i][c]);
        }
      } else if (u == t) {
#pragma unroll
        for (int i = 0; i < RPL; ++i) o_own[i] = bf(to_bf(dot[i]));
      }
    }
    if (slots[t] > p.null_slot) {
      float* dp = p.state + slots[t] * p.st_slot + rows_at;
#pragma unroll
      for (int i = 0; i < RPL; ++i)
#pragma unroll
        for (int c = 0; c < NCH; ++c)
          *reinterpret_cast<float4*>(dp + i * p.st_row + c * 4 * LANES) =
              make_float4(S[i][2 * c].x, S[i][2 * c].y, S[i][2 * c + 1].x, S[i][2 * c + 1].y);
    }
  }

  if (u < T)
#pragma unroll
    for (int i = 0; i < RPL; ++i) {
      const float z = bf(zraw[i]);
      sO[u][g * RPL + i] = o_own[i] * (z * tl_div(1.0f, 1.0f + tl_exp(-z)));
    }
  __syncthreads();
  if (warp < T) {
    const float x0 = sO[warp][2 * lane], x1 = sO[warp][2 * lane + 1];
    float sum = __fmaf_rn(x0, x0, __fmul_rn(x1, x1));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    const float rstd = tl_rsqrt(tl_div(sum, DV) + p.eps);
    u16* row = out + warp * p.out_row + 2 * lane;
    row[0] = to_bf(x0 * rstd * nw0);
    row[1] = to_bf(x1 * rstd * nw1);
  }
}
"""


class _Args(ctypes.Structure):
    _P, _L, _I, _F = ctypes.c_void_p, ctypes.c_longlong, ctypes.c_int, ctypes.c_float
    _fields_ = [
        ("x", _P), ("x_row", _L), ("logits", _P), ("logits_row", _L),
        ("conv_weight", _P), ("norm_weight", _P), ("a_log", _P), ("dt_bias", _P),
        ("conv_state", _P), ("cs_slot", _L), ("cs_dim", _L), ("cs_tok", _L),
        ("state", _P), ("st_slot", _L), ("st_head", _L), ("st_row", _L),
        ("slots", _P), ("slots_row", _L), ("accepted", _P), ("out", _P), ("out_row", _L),
        ("heads", _I), ("null_slot", _I), ("scale", _F), ("lower_bound", _F), ("eps", _F),
    ]  # fmt: skip


@cache
def compile_recurrence(device: torch.device):
    from cuda.bindings import driver as cu

    defines = [f"-DHEAD_COLUMNS={HEAD_COLUMNS}"]
    ((function, module),) = load_kernels(
        device, _SOURCE, f"{_NAME}.cu", defines, (_NAME,)
    )
    attribute = cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
    (status,) = cu.cuFuncSetAttribute(function, attribute, _HALF_SM_BYTES)
    assert status == cu.CUresult.CUDA_SUCCESS, status
    return function, module


def gdp_recurrence(
    x: torch.Tensor,  # [R, 768 * heads] BF16: q, k, v and the output gate
    logits: torch.Tensor,  # [R, 4 * heads] BF16: decay, head-major betas
    conv_weight: torch.Tensor,  # [704 * heads, 4] BF16
    norm_weight: torch.Tensor,  # [64 * heads] BF16
    a_log: torch.Tensor,  # [heads] FP32
    dt_bias: torch.Tensor,  # [heads] FP32
    lower_bound: float | None,
    eps: float,
    conv_state: torch.Tensor,  # [slots, 704 * heads, >= 6] BF16
    state: torch.Tensor,  # [slots, heads, 64, 128] FP32
    slots: torch.Tensor,  # [requests, 4] int32: token t's state goes to slots[:, t]
    # [requests] int32: a window starts from slots[accepted - 1]; if that is the null
    # slot, the request is graph padding and gets zeros.
    accepted: torch.Tensor,
    out: torch.Tensor,  # [R, 64 * heads] BF16
) -> torch.Tensor:
    from cuda.bindings import driver as cu

    heads = a_log.shape[0]
    requests = slots.shape[0]
    assert x.shape == (requests * TOKENS, heads * HEAD_COLUMNS), x.shape
    assert logits.shape == (x.shape[0], heads * HEAD_LOGITS), logits.shape
    assert conv_state.shape[1:] == (heads * (HEAD_COLUMNS - VALUE), TOKENS + 2)
    assert state.shape[1:] == (heads, VALUE, KEY) and state.stride(3) == 1
    assert conv_weight.is_contiguous() and norm_weight.is_contiguous()
    assert slots.dtype == accepted.dtype == torch.int32 and slots.stride(1) == 1
    assert accepted.stride(0) == 1 and out.stride(1) == 1
    assert state.dtype == a_log.dtype == dt_bias.dtype == torch.float32
    bf16 = (x, logits, conv_weight, norm_weight, conv_state, out)
    assert all(t.dtype == torch.bfloat16 for t in bf16)
    assert x.data_ptr() % 8 == 0 and x.stride(0) % 4 == 0
    assert conv_weight.data_ptr() % 16 == 0 and state.data_ptr() % 16 == 0
    args = _Args(
        x.data_ptr(), x.stride(0), logits.data_ptr(), logits.stride(0),
        conv_weight.data_ptr(), norm_weight.data_ptr(), a_log.data_ptr(), dt_bias.data_ptr(),
        conv_state.data_ptr(), *conv_state.stride(),
        state.data_ptr(), *state.stride()[:3],
        slots.data_ptr(), slots.stride(0), accepted.data_ptr(), out.data_ptr(), out.stride(0),
        heads, NULL_BLOCK_ID, KEY**-0.5, -math.inf if lower_bound is None else lower_bound, eps,
    )  # fmt: skip
    function, _ = compile_recurrence(x.device)
    pdl = cu.CUlaunchAttribute()
    pdl.id = (
        cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
    )
    pdl.value.programmaticStreamSerializationAllowed = 1
    config = cu.CUlaunchConfig()
    ctas = requests * heads
    config.gridDimX, config.gridDimY, config.gridDimZ = ctas, 1, 1
    config.blockDimX, config.blockDimY, config.blockDimZ = _THREADS, 1, 1
    config.hStream = cu.CUstream(torch.cuda.current_stream(x.device).cuda_stream)
    # Two CTAs fit an SM. Up to one per SM, unused shared memory keeps them apart.
    sms = torch.cuda.get_device_properties(x.device).multi_processor_count
    config.sharedMemBytes = _HALF_SM_BYTES if sms // 2 < ctas <= sms else 0
    config.attrs, config.numAttrs = [pdl], 1
    pointers = (ctypes.c_void_p * 1)(ctypes.addressof(args))
    (status,) = cu.cuLaunchKernelEx(config, function, ctypes.addressof(pointers), 0)
    if status != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"{_NAME} launch failed: {status}")
    return out
