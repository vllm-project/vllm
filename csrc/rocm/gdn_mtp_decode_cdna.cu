// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Gated DeltaNet speculative decode on CDNA3 (gfx942, wave64): the recurrent
// update of every draft token of a request. It writes the
// raw output and per-wave sums of its squares; the gated RMSNorm kernel of the
// Triton port (_gdn_mtp_gated_rmsnorm_kernel) finishes it. Same state and
// output layouts as fused_gdn_decode_post_conv_mtp.
//
// The 128 rows of a value head are split over 2, 4 or 8 blocks of 4 waves, so
// few requests reach more CUs than their value heads alone. A state row (one
// v, all 128 k) lives in 16 lanes, 8 k per lane, in registers for all the
// tokens; row dot products reduce over the 16 lanes with DPP. Every input of
// every token is loaded up front: for few requests the kernel is a few
// dependent memory round trips, each of them microseconds. For many it
// streams the states: an fp32 lane holds k 4j..4j+3 and 64+4j..64+4j+3 so
// that each store covers whole rows, and the states bypass the caches.

#include <cstdint>

#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>
#include <torch/headeronly/util/Exception.h>

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>

#include "torch_utils.h"

namespace gdn_mtp_cdna {

constexpr int kK = 128;
constexpr int kV = 128;
constexpr int kWaves = 4;
constexpr int kMaxTokens = 4;

template <typename T>
__device__ __forceinline__ float to_f(T x) {
  return (float)x;
}
template <>
__device__ __forceinline__ float to_f<half>(half x) {
  return __half2float(x);
}
template <>
__device__ __forceinline__ float to_f<__hip_bfloat16>(__hip_bfloat16 x) {
  return __bfloat162float(x);
}
template <typename T>
__device__ __forceinline__ T from_f(float x) {
  return (T)x;
}
template <>
__device__ __forceinline__ half from_f<half>(float x) {
  return __float2half_rn(x);
}
template <>
__device__ __forceinline__ __hip_bfloat16 from_f<__hip_bfloat16>(float x) {
  return __float2bfloat16(x);
}

// 0: float32, 1: float16, 2: bfloat16.
__device__ __forceinline__ float load_any(const void* p, int code, int i) {
  if (code == 0) return reinterpret_cast<const float*>(p)[i];
  if (code == 1) return __half2float(reinterpret_cast<const half*>(p)[i]);
  return __bfloat162float(reinterpret_cast<const __hip_bfloat16*>(p)[i]);
}

template <int CTRL>
__device__ __forceinline__ float dpp(float x) {
  return __builtin_bit_cast(
      float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, x), CTRL,
                                         0xf, 0xf, false));
}

// Sum over the 16 lanes of a DPP row; every lane gets the total.
__device__ __forceinline__ float row_sum(float x) {
  x += dpp<0x128>(x);  // row_ror:8
  x += dpp<0x124>(x);  // row_ror:4
  x += dpp<0x4E>(x);   // quad_perm [2, 3, 0, 1]
  x += dpp<0xB1>(x);   // quad_perm [1, 0, 3, 2]
  return x;
}

typedef float f4v __attribute__((ext_vector_type(4)));
typedef unsigned u4v __attribute__((ext_vector_type(4)));

// An fp32 state row is read as k0..k0+3 and k0+64..k0+67.
template <typename ST>
__device__ __forceinline__ void load_state8(const ST* p, float* x) {
  if constexpr (sizeof(ST) == 4) {
    const f4v a = __builtin_nontemporal_load(reinterpret_cast<const f4v*>(p));
    const f4v b =
        __builtin_nontemporal_load(reinterpret_cast<const f4v*>(p + 64));
    x[0] = a.x, x[1] = a.y, x[2] = a.z, x[3] = a.w;
    x[4] = b.x, x[5] = b.y, x[6] = b.z, x[7] = b.w;
  } else {
    const u4v u = __builtin_nontemporal_load(reinterpret_cast<const u4v*>(p));
    const ST* h = reinterpret_cast<const ST*>(&u);
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] = to_f<ST>(h[i]);
  }
}

template <typename ST>
__device__ __forceinline__ void store_state8(ST* p, const float* x) {
  if constexpr (sizeof(ST) == 4) {
    __builtin_nontemporal_store(f4v{x[0], x[1], x[2], x[3]},
                                reinterpret_cast<f4v*>(p));
    __builtin_nontemporal_store(f4v{x[4], x[5], x[6], x[7]},
                                reinterpret_cast<f4v*>(p + 64));
  } else {
    u4v u;
    ST* h = reinterpret_cast<ST*>(&u);
#pragma unroll
    for (int i = 0; i < 8; ++i) h[i] = from_f<ST>(x[i]);
    __builtin_nontemporal_store(u, reinterpret_cast<u4v*>(p));
  }
}

// Grid (HV * splits, requests), kWaves waves; a wave holds 4 rows per pass.
template <typename T, typename ST, int PASSES>
__global__ void __launch_bounds__(kWaves * 64)
    gdn_mtp_kernel(const T* __restrict__ qkv, int64_t s_qkv,
                   const T* __restrict__ a, int64_t s_a,
                   const T* __restrict__ b, int64_t s_b, const void* A_log,
                   int a_log_code, const void* dt_bias, int dt_bias_code,
                   ST* __restrict__ state, int64_t s_state,
                   const int32_t* __restrict__ state_indices, int64_t s_idx,
                   int num_idx, const int32_t* __restrict__ cu_seqlens,
                   const int32_t* __restrict__ num_accepted,
                   T* __restrict__ out, float* __restrict__ sum_sq, float scale,
                   int H, int HV) {
  constexpr int kRows = kWaves * 4 * PASSES;
  constexpr int kSplits = kV / kRows;
  constexpr int kSums = kSplits * kWaves;  // sum_sq entries per (token, head)
  const int hv = blockIdx.x / kSplits, split = blockIdx.x % kSplits;
  const int n = blockIdx.y;
  const int h = hv / (HV / H);
  const int lane = threadIdx.x & 63, w = threadIdx.x >> 6;
  const int j = lane & 15;
  constexpr bool kSplitK = sizeof(ST) == 4;
  const int k0 = kSplitK ? 4 * j : 8 * j;
  // Row of pass p: row0 + 4 p.
  const int row0 = split * kRows + w * (4 * PASSES) + (lane >> 4);

  // The metadata, the whole index row included, in one round trip; the
  // state and the token inputs in the next.
  const int bos = cu_seqlens[n];
  const int end = cu_seqlens[n + 1];
  const int acc = num_accepted[n];
  const int32_t* idx = state_indices + (int64_t)n * s_idx;
  int dst[kMaxTokens];
#pragma unroll
  for (int t = 0; t < kMaxTokens; ++t) dst[t] = t < num_idx ? idx[t] : 0;
  const int nt = min(end - bos, kMaxTokens);
  int src = 0;
#pragma unroll
  for (int t = 0; t < kMaxTokens; ++t)
    if (t == acc - 1 && acc <= num_idx) src = dst[t];

  // q and k stay packed until used.
  uint4 q[kMaxTokens], k[kMaxTokens];
  float v[kMaxTokens][PASSES], xa[kMaxTokens], xb[kMaxTokens];
#pragma unroll
  for (int t = 0; t < kMaxTokens; ++t) {
    if (t < nt) {
      const T* p = qkv + (int64_t)(bos + t) * s_qkv;
      const T* pq = p + h * kK + k0;
      const T* pk = p + (H + h) * kK + k0;
      if constexpr (kSplitK) {
        const uint2 q0 = *reinterpret_cast<const uint2*>(pq);
        const uint2 q1 = *reinterpret_cast<const uint2*>(pq + 64);
        const uint2 k0v = *reinterpret_cast<const uint2*>(pk);
        const uint2 k1v = *reinterpret_cast<const uint2*>(pk + 64);
        q[t] = make_uint4(q0.x, q0.y, q1.x, q1.y);
        k[t] = make_uint4(k0v.x, k0v.y, k1v.x, k1v.y);
      } else {
        q[t] = *reinterpret_cast<const uint4*>(pq);
        k[t] = *reinterpret_cast<const uint4*>(pk);
      }
#pragma unroll
      for (int pp = 0; pp < PASSES; ++pp)
        v[t][pp] = to_f<T>(p[2 * H * kK + hv * kV + row0 + 4 * pp]);
      xa[t] = to_f<T>(a[(int64_t)(bos + t) * s_a + hv]);
      xb[t] = to_f<T>(b[(int64_t)(bos + t) * s_b + hv]);
    }
  }
  const float neg_A = -__expf(load_any(A_log, a_log_code, hv));
  const float bias = load_any(dt_bias, dt_bias_code, hv);

  T* o_base = out + (int64_t)bos * HV * kV + hv * kV;
  float* sq_base =
      sum_sq + ((int64_t)bos * HV + hv) * kSums + split * kWaves + w;
  if (src <= 0) {
#pragma unroll
    for (int t = 0; t < kMaxTokens; ++t) {
      if (t >= nt) break;
      if (j == 0)
#pragma unroll
        for (int pp = 0; pp < PASSES; ++pp)
          o_base[(int64_t)t * HV * kV + row0 + 4 * pp] = from_f<T>(0.0f);
      if (lane == 0) sq_base[(int64_t)t * HV * kSums] = 0.0f;
    }
    return;
  }

  const int64_t head_off = (int64_t)hv * kV * kK + k0;
  float S[PASSES][8];
  {
    const ST* ps = state + (int64_t)src * s_state + head_off;
#pragma unroll
    for (int pp = 0; pp < PASSES; ++pp)
      load_state8(ps + (int64_t)(row0 + 4 * pp) * kK, S[pp]);
  }

#pragma unroll
  for (int t = 0; t < kMaxTokens; ++t) {
    if (t >= nt) break;
    float qf[8], kf[8];
    {
      const T* qh = reinterpret_cast<const T*>(&q[t]);
      const T* kh = reinterpret_cast<const T*>(&k[t]);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        qf[i] = to_f<T>(qh[i]);
        kf[i] = to_f<T>(kh[i]);
      }
    }
    float qq = 0.0f, kk = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      qq += qf[i] * qf[i];
      kk += kf[i] * kf[i];
    }
    const float qs = rsqrtf(row_sum(qq) + 1e-6f) * scale;
    const float ks = rsqrtf(row_sum(kk) + 1e-6f);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      qf[i] *= qs;
      kf[i] *= ks;
    }
    const float x = xa[t] + bias;
    const float decay =
        __expf(neg_A * (x <= 20.0f ? __logf(1.0f + __expf(x)) : x));
    const float beta = 1.0f / (1.0f + __expf(-xb[t]));

    float d[PASSES], o[PASSES];
#pragma unroll
    for (int pp = 0; pp < PASSES; ++pp) {
      d[pp] = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        S[pp][i] *= decay;
        d[pp] += S[pp][i] * kf[i];
      }
    }
#pragma unroll
    for (int pp = 0; pp < PASSES; ++pp) d[pp] = row_sum(d[pp]);
#pragma unroll
    for (int pp = 0; pp < PASSES; ++pp) {
      const float u = (v[t][pp] - d[pp]) * beta;
      o[pp] = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        S[pp][i] += u * kf[i];
        o[pp] += S[pp][i] * qf[i];
      }
    }
    if (dst[t] > 0) {
      ST* pd = state + (int64_t)dst[t] * s_state + head_off;
#pragma unroll
      for (int pp = 0; pp < PASSES; ++pp)
        store_state8(pd + (int64_t)(row0 + 4 * pp) * kK, S[pp]);
    }
    // The norm sums the output rounded to T, as the unfused path stores it.
    float sq = 0.0f;
#pragma unroll
    for (int pp = 0; pp < PASSES; ++pp) {
      const T ob = from_f<T>(row_sum(o[pp]));
      const float of = to_f<T>(ob);
      sq += of * of;
      if (j == 0) o_base[(int64_t)t * HV * kV + row0 + 4 * pp] = ob;
    }
    // sq is the same on the 16 lanes of a row: add the 4 rows of the wave.
    sq += __shfl_xor(sq, 16);
    sq += __shfl_xor(sq, 32);
    if (lane == 0) sq_base[(int64_t)t * HV * kSums] = sq;
  }
}

}  // namespace gdn_mtp_cdna

static int dtype_code(torch::headeronly::ScalarType t) {
  using torch::headeronly::ScalarType;
  if (t == ScalarType::Float) return 0;
  if (t == ScalarType::Half) return 1;
  STD_TORCH_CHECK(t == ScalarType::BFloat16, "gdn_mtp_decode_cdna: dtype");
  return 2;
}

// mixed_qkv [tokens, 2 H K + HV V], a/b [tokens, HV], state [slots, HV, V, K],
// state_indices [requests, <= 4] int32, cu_seqlens [requests + 1] int32,
// num_accepted [requests] int32, out [tokens, HV, V] (raw, before the norm),
// sum_sq [tokens, HV, 4 num_splits] fp32.
void gdn_mtp_decode_cdna(
    torch::stable::Tensor mixed_qkv, torch::stable::Tensor a,
    torch::stable::Tensor b, torch::stable::Tensor A_log,
    torch::stable::Tensor dt_bias, torch::stable::Tensor state_indices,
    torch::stable::Tensor cu_seqlens, torch::stable::Tensor num_accepted,
    torch::stable::Tensor state, torch::stable::Tensor out,
    torch::stable::Tensor sum_sq, int64_t num_splits, double scale) {
  using namespace gdn_mtp_cdna;
  using torch::headeronly::ScalarType;
  const int HV = out.size(1);
  const int num_requests = cu_seqlens.size(0) - 1;
  const int max_t = state_indices.size(1);
  STD_TORCH_CHECK(out.size(2) == kV && state.dim() == 4 &&
                      state.size(1) == HV && state.size(2) == kV &&
                      state.size(3) == kK && state.stride(3) == 1 &&
                      state.stride(2) == kK && state.stride(1) == kV * kK,
                  "gdn_mtp_decode_cdna: state [slots, HV, 128, 128]");
  const int H = (mixed_qkv.size(1) - HV * kV) / (2 * kK);
  STD_TORCH_CHECK(
      H > 0 && HV % H == 0 && mixed_qkv.size(1) == 2 * H * kK + HV * kV &&
          mixed_qkv.stride(1) == 1 && mixed_qkv.stride(0) % 8 == 0 &&
          reinterpret_cast<uintptr_t>(mixed_qkv.const_data_ptr()) % 16 == 0,
      "gdn_mtp_decode_cdna: mixed_qkv layout");
  const ScalarType dt = mixed_qkv.scalar_type();
  STD_TORCH_CHECK((dt == ScalarType::Half || dt == ScalarType::BFloat16) &&
                      a.scalar_type() == dt && b.scalar_type() == dt &&
                      out.scalar_type() == dt,
                  "gdn_mtp_decode_cdna: activations fp16 or bf16");
  STD_TORCH_CHECK(a.stride(1) == 1 && b.stride(1) == 1 && out.is_contiguous(),
                  "gdn_mtp_decode_cdna: layouts");
  STD_TORCH_CHECK(state_indices.scalar_type() == ScalarType::Int &&
                      state_indices.stride(1) == 1 &&
                      cu_seqlens.scalar_type() == ScalarType::Int &&
                      cu_seqlens.is_contiguous() &&
                      num_accepted.scalar_type() == ScalarType::Int &&
                      num_accepted.is_contiguous() && max_t <= kMaxTokens,
                  "gdn_mtp_decode_cdna: int32 metadata, at most 4 tokens");
  STD_TORCH_CHECK((num_splits == 2 || num_splits == 4 || num_splits == 8) &&
                      sum_sq.scalar_type() == ScalarType::Float &&
                      sum_sq.is_contiguous() &&
                      sum_sq.numel() == out.size(0) * HV * kWaves * num_splits,
                  "gdn_mtp_decode_cdna: sum_sq [tokens, HV, 4 num_splits], "
                  "2, 4 or 8 splits");
  if (num_requests <= 0) return;
  const int ac = dtype_code(A_log.scalar_type());
  const int dc = dtype_code(dt_bias.scalar_type());
  const ScalarType st = state.scalar_type();

  const torch::stable::accelerator::DeviceGuard device_guard(
      out.get_device_index());
  auto stream = get_current_cuda_stream(out.get_device_index());
  const dim3 grid(HV * num_splits, num_requests);

#define GDN_LAUNCH(T, ST, P)                                                   \
  hipLaunchKernelGGL(                                                          \
      (gdn_mtp_kernel<T, ST, P>), grid, dim3(kWaves * 64), 0, stream,          \
      (const T*)mixed_qkv.const_data_ptr(), mixed_qkv.stride(0),               \
      (const T*)a.const_data_ptr(), a.stride(0), (const T*)b.const_data_ptr(), \
      b.stride(0), A_log.const_data_ptr(), ac, dt_bias.const_data_ptr(), dc,   \
      (ST*)state.mutable_data_ptr(), state.stride(0),                          \
      state_indices.const_data_ptr<int32_t>(), state_indices.stride(0), max_t, \
      cu_seqlens.const_data_ptr<int32_t>(),                                    \
      num_accepted.const_data_ptr<int32_t>(), (T*)out.mutable_data_ptr(),      \
      sum_sq.mutable_data_ptr<float>(), (float)scale, H, HV)
#define GDN_ST(T, ST)         \
  do {                        \
    if (num_splits == 8)      \
      GDN_LAUNCH(T, ST, 1);   \
    else if (num_splits == 4) \
      GDN_LAUNCH(T, ST, 2);   \
    else                      \
      GDN_LAUNCH(T, ST, 4);   \
  } while (0)
#define GDN_T(T)                     \
  do {                               \
    if (st == ScalarType::Float)     \
      GDN_ST(T, float);              \
    else if (st == ScalarType::Half) \
      GDN_ST(T, half);               \
    else                             \
      GDN_ST(T, __hip_bfloat16);     \
  } while (0)
  if (dt == ScalarType::Half)
    GDN_T(half);
  else
    GDN_T(__hip_bfloat16);
#undef GDN_T
#undef GDN_ST
#undef GDN_LAUNCH
}
