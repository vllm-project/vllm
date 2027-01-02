// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Prefill path for the W4A16 GPTQ MoE on RDNA3 (gfx110x): WMMA over tiles of
// one expert's tokens. moe_q_gemm_rdna3.cu (fdot2, up to 8 tokens per block)
// stays the decode path; it re-decodes the expert weights every few tokens,
// which dominates once an expert sees tens of tokens.
//
// Gather-A x dequant-B, both through double-buffered LDS, one 32-wide K step
// per iteration. Weights are
// dequantised to fp16 ((q - z) * s) into LDS; the group size must be 32.
//
// Weight layout as in moe_q_gemm_rdna3.cu: w [E, K/8, N] uint32 after
// gptq_shuffle (word nibbles: k0 k2 k4 k6 in bits 0-15, k1 k3 k5 k7 in
// 16-31), scales [E, K/32, N] fp16, qzeros [E, K/32, N/8] packed 4-bit.

#include <cstdint>

#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>
#include <torch/headeronly/util/Exception.h>

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include "torch_utils.h"

#if defined(__HIPCC__) && (defined(__gfx1100__) || defined(__gfx1101__) || \
                           defined(__gfx1102__) || defined(__gfx1103__))
  #define __HIP__RDNA3__
#endif

namespace vllm {
namespace moe_q4_wmma_rdna3 {

#if defined(__HIP__RDNA3__) || !defined(__HIP_DEVICE_COMPILE__)

using v16fp16 = _Float16 __attribute__((ext_vector_type(16)));
using v8fp32 = float __attribute__((ext_vector_type(8)));

__forceinline__ __device__ half silu_mul(half g, half u) {
  const float gf = __half2float(g);
  return __float2half_rn(
      __half2float(__float2half_rn(gf / (1.0f + __expf(-gf)))) *
      __half2float(u));
}

__forceinline__ __device__ void atomic_add_pk4_f16(half* addr, half2 v01,
                                                   half2 v23) {
  unsigned long long* addr_u = reinterpret_cast<unsigned long long*>(addr);
  unsigned long long old = *addr_u;
  while (true) {
    union {
      unsigned long long u;
      half2 h2[2];
    } cur, sum;
    cur.u = old;
    sum.h2[0] = __hadd2(cur.h2[0], v01);
    sum.h2[1] = __hadd2(cur.h2[1], v23);
    unsigned long long prev = atomicCAS(addr_u, old, sum.u);
    if (prev == old) break;
    old = prev;
  }
}

// Eight fp16 weights (k0..k7) of one shuffled word: (q - z) * s.
// (qa >> 4i) & 0x000F000F holds k_{2i} low and k_{2i+1} high; 1024 + q is
// exact in fp16, so subtracting 1024 + z leaves q - z exactly.
__forceinline__ __device__ uint4 dequant8(uint32_t qa, half2 bias, half2 s2) {
  uint32_t o[4];
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t m = ((qa >> (4 * i)) & 0x000F000Fu) | 0x64006400u;
    const half2 v = __hsub2(__builtin_bit_cast(half2, m), bias);
    o[i] = __builtin_bit_cast(uint32_t, __hmul2(v, s2));
  }
  return make_uint4(o[0], o[1], o[2], o[3]);
}

// C[out_row, n] (+)= sum_k A[a_row, k] * W_e[k, n] for one BM-token block of
// moe_align_block_size output (all rows share expert e) and BN columns.
// a_row = token_id / a_div; with silu, A is [gate | up] and loads
// silu(gate) * up. Without output_topk the row is stored as is; with it,
// rows are atomically summed into token_id / output_topk. Rows are scaled by
// topk_weights when given.
template <int BM, int BN, int WM, int WN>
__global__ void __launch_bounds__(WM * WN * 32)
    gemm_kernel(const half* __restrict__ a, half* __restrict__ c,
                const uint32_t* __restrict__ w, const half* __restrict__ scales,
                const uint32_t* __restrict__ qzeros, int zero_offset,
                const float* __restrict__ topk_weights,
                const int32_t* __restrict__ sorted_token_ids,
                const int32_t* __restrict__ expert_ids,
                const int32_t* __restrict__ num_tokens_post_padded,
                int num_valid, int size_n, int size_k, int a_stride, int a_div,
                bool silu, int output_topk) {
  constexpr int NT = WM * WN * 32;
  constexpr int TM = BM / WM / 16;
  constexpr int TN = BN / WN / 16;
  constexpr int KP = 32 + 8;  // padded LDS row of one group
  constexpr int CP = BN + 4;
  constexpr int P = NT / BN;   // threads per weight column
  constexpr int WPER = 4 / P;  // shuffled words per thread and group
  static_assert(NT % BN == 0 && (P == 1 || P == 2 || P == 4));

  const int t = threadIdx.x;
  const int wave = t >> 5;
  const int lane = t & 31;
  const int lane_lo = lane & 15;
  const int lane_hi = lane >> 4;
  const int wm = wave % WM;
  const int wn = wave / WM;

  const int m_tile = blockIdx.y;
  const int m_base = m_tile * BM;
  const int n_base = blockIdx.x * BN;
  if (m_base >= num_tokens_post_padded[0]) return;
  const int e = expert_ids[m_tile];
  if (e < 0) return;

  const int groups = size_k / 32;
  const uint32_t* w_e = w + (int64_t)e * (size_k / 8) * size_n;
  const half* s_e = scales + (int64_t)e * groups * size_n;
  const uint32_t* z_e = qzeros + (int64_t)e * groups * (size_n / 8);

  constexpr int AB_BYTES = 2 * (BM + BN) * KP * 2;
  constexpr int C_BYTES = BM * CP * 4;
  __shared__ __attribute__((
      aligned(16))) char smem[AB_BYTES > C_BYTES ? AB_BYTES : C_BYTES];
  half(*sa)[BM * KP] = reinterpret_cast<half(*)[BM * KP]>(smem);
  half(*sb)[BN * KP] =
      reinterpret_cast<half(*)[BN * KP]>(smem + 2 * BM * KP * 2);
  __shared__ int32_t s_tok[BM];

  if (t < BM) s_tok[t] = sorted_token_ids[m_base + t];
  __syncthreads();

  // A: BM rows x four 16-byte chunks per group.
  constexpr int A_CHUNKS = BM * 4;
  constexpr int A_PER_T = (A_CHUNKS + NT - 1) / NT;
  const half* a_src[A_PER_T];
  int a_dst[A_PER_T];
  #pragma unroll
  for (int i = 0; i < A_PER_T; ++i) {
    const int idx = t + i * NT;
    const int row = idx >> 2;
    a_src[i] = nullptr;
    a_dst[i] = -1;
    if (idx < A_CHUNKS) {
      a_dst[i] = row * KP + (idx & 3) * 8;
      const int tok = s_tok[row];
      if (tok < num_valid)
        a_src[i] = a + (int64_t)(tok / a_div) * a_stride + (idx & 3) * 8;
    }
  }

  // Weights: thread -> (column, part); a part covers WPER words (8 k each).
  const int bcol = t % BN;
  const int bpart = t / BN;
  const int n_glob = n_base + bcol;
  const bool bvalid = n_glob < size_n;
  const int z_shift = (n_glob & 7) * 4;

  uint4 ra[A_PER_T], ru[A_PER_T];
  uint32_t rw[WPER];
  half rs;
  uint32_t rz;

  auto gload = [&](int g) {
  #pragma unroll
    for (int i = 0; i < A_PER_T; ++i) {
      ra[i] = ru[i] = make_uint4(0, 0, 0, 0);
      if (a_src[i]) {
        ra[i] = *reinterpret_cast<const uint4*>(a_src[i] + g * 32);
        if (silu)
          ru[i] = *reinterpret_cast<const uint4*>(a_src[i] + g * 32 + size_k);
      }
    }
    if (bvalid) {
      const uint32_t* wp =
          w_e + (int64_t)(g * 4 + bpart * WPER) * size_n + n_glob;
  #pragma unroll
      for (int q = 0; q < WPER; ++q) rw[q] = wp[(int64_t)q * size_n];
      rs = s_e[(int64_t)g * size_n + n_glob];
      rz = z_e[(int64_t)g * (size_n / 8) + n_glob / 8];
    } else {
  #pragma unroll
      for (int q = 0; q < WPER; ++q) rw[q] = 0;
      rs = __float2half_rn(0.0f);
      rz = 0;
    }
  };
  auto lstore = [&](int buf) {
  #pragma unroll
    for (int i = 0; i < A_PER_T; ++i) {
      if (a_dst[i] < 0) continue;
      uint4 v = ra[i];
      if (silu) {
        half* hv = reinterpret_cast<half*>(&v);
        const half* hu = reinterpret_cast<const half*>(&ru[i]);
  #pragma unroll
        for (int j = 0; j < 8; ++j) hv[j] = silu_mul(hv[j], hu[j]);
      }
      *reinterpret_cast<uint4*>(&sa[buf][a_dst[i]]) = v;
    }
    const int z = (int)((rz >> z_shift) & 0xF) + zero_offset;
    const half zb = __float2half_rn(1024.0f + (float)z);
    const half2 bias = __halves2half2(zb, zb);
    const half2 s2 = __half2half2(rs);
    uint4* dst =
        reinterpret_cast<uint4*>(&sb[buf][bcol * KP + bpart * WPER * 8]);
  #pragma unroll
    for (int q = 0; q < WPER; ++q) dst[q] = dequant8(rw[q], bias, s2);
  };

  v8fp32 acc[TM][TN];
  #pragma unroll
  for (int i = 0; i < TM; ++i)
  #pragma unroll
    for (int j = 0; j < TN; ++j)
  #pragma unroll
      for (int r = 0; r < 8; ++r) acc[i][j][r] = 0.0f;

  gload(0);
  lstore(0);
  __syncthreads();
  for (int g = 0; g < groups; ++g) {
    const int buf = g & 1;
    if (g + 1 < groups) gload(g + 1);
  #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      v16fp16 af[TM], bf[TN];
  #pragma unroll
      for (int i = 0; i < TM; ++i)
        af[i] = *reinterpret_cast<const v16fp16*>(
            &sa[buf][((wm * TM + i) * 16 + lane_lo) * KP + ks * 16]);
  #pragma unroll
      for (int j = 0; j < TN; ++j)
        bf[j] = *reinterpret_cast<const v16fp16*>(
            &sb[buf][((wn * TN + j) * 16 + lane_lo) * KP + ks * 16]);
  #pragma unroll
      for (int i = 0; i < TM; ++i)
  #pragma unroll
        for (int j = 0; j < TN; ++j)
          acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af[i], bf[j],
                                                                 acc[i][j]);
    }
    if (g + 1 < groups) lstore(buf ^ 1);
    __syncthreads();
  }

  // C fragment: lane holds column lane_lo, rows 2 * r + lane_hi. Restage
  // through LDS so each thread writes four adjacent columns.
  float* sc = reinterpret_cast<float*>(smem);
  #pragma unroll
  for (int i = 0; i < TM; ++i)
  #pragma unroll
    for (int j = 0; j < TN; ++j) {
      const int col = (wn * TN + j) * 16 + lane_lo;
  #pragma unroll
      for (int r = 0; r < 8; ++r)
        sc[((wm * TM + i) * 16 + 2 * r + lane_hi) * CP + col] = acc[i][j][r];
    }
  __syncthreads();
  for (int idx = t; idx < BM * BN / 4; idx += NT) {
    const int row = idx / (BN / 4);
    const int col = (idx % (BN / 4)) * 4;
    const int tok = s_tok[row];
    if (tok >= num_valid || n_base + col >= size_n) continue;
    const float* v = &sc[row * CP + col];
    float tw = 1.0f;
    if (topk_weights != nullptr) tw = topk_weights[tok];
    const half2 v01 = __floats2half2_rn(v[0] * tw, v[1] * tw);
    const half2 v23 = __floats2half2_rn(v[2] * tw, v[3] * tw);
    if (output_topk > 0) {
      atomic_add_pk4_f16(
          c + (int64_t)(tok / output_topk) * size_n + n_base + col, v01, v23);
    } else {
      uint2 u;
      u.x = __builtin_bit_cast(uint32_t, v01);
      u.y = __builtin_bit_cast(uint32_t, v23);
      *reinterpret_cast<uint2*>(c + (int64_t)tok * size_n + n_base + col) = u;
    }
  }
}

#else  // non-RDNA3: empty stubs for symbol parity

template <int BM, int BN, int WM, int WN>
__global__ void gemm_kernel(const half*, half*, const uint32_t*, const half*,
                            const uint32_t*, int, const float*, const int32_t*,
                            const int32_t*, const int32_t*, int, int, int, int,
                            int, bool, int) {}

#endif  // __HIP__RDNA3__ || !__HIP_DEVICE_COMPILE__

}  // namespace moe_q4_wmma_rdna3
}  // namespace vllm

// Inputs:
//   a            [rows_a, K] half, or [rows_a, 2K] = [gate | up] (SiLU-and-mul
//                applied on load)
//   c            output_topk == 0: [M*top_k, N], every valid row written;
//                output_topk > 0:  [M, N], pre-zeroed, rows summed into
//   w            [E, K/8, N] int32 (gptq_shuffle'd)
//   scales       [E, K/32, N] half (group size 32)
//   qzeros       [E, K/32, N/8] int32
//   topk_weights [M*top_k] float32 or empty
//   sorted_token_ids, expert_ids, num_tokens_post_padded:
//                moe_align_block_size with block_size_m (32 or 64)
//   a_div        A row of token id t is t / a_div
void moe_q4_wmma_gemm_rdna3(
    torch::stable::Tensor a, torch::stable::Tensor c, torch::stable::Tensor w,
    torch::stable::Tensor scales, torch::stable::Tensor qzeros,
    torch::stable::Tensor topk_weights, torch::stable::Tensor sorted_token_ids,
    torch::stable::Tensor expert_ids,
    torch::stable::Tensor num_tokens_post_padded, int64_t a_div,
    int64_t output_topk, int64_t block_size_m, bool use_v2_format) {
  STD_TORCH_CHECK(
      a.scalar_type() == torch::headeronly::ScalarType::Half &&
          c.scalar_type() == torch::headeronly::ScalarType::Half &&
          scales.scalar_type() == torch::headeronly::ScalarType::Half,
      "W4A16 WMMA MoE runs in float16");
  STD_TORCH_CHECK(
      a.dim() == 2 && a.stride(1) == 1 && c.dim() == 2 && c.is_contiguous(),
      "a must have unit column stride, c must be contiguous 2D");
  STD_TORCH_CHECK(w.dim() == 3 && scales.dim() == 3 && qzeros.dim() == 3,
                  "w [E, K/8, N], scales [E, K/32, N], qzeros [E, K/32, N/8]");
  const int size_k = (int)w.size(1) * 8;
  const int size_n = (int)w.size(2);
  STD_TORCH_CHECK(scales.size(1) * 32 == size_k, "group size must be 32");
  const bool silu = a.size(1) == 2 * size_k;
  STD_TORCH_CHECK(a.size(1) == size_k || silu, "a must have K or 2K columns");
  STD_TORCH_CHECK(a.stride(0) % 8 == 0 && size_k % 32 == 0,
                  "a row stride must be a multiple of 8, K of 32");
  STD_TORCH_CHECK(c.size(1) == size_n && size_n % 8 == 0,
                  "c must have N columns, N a multiple of 8");

  const torch::stable::accelerator::DeviceGuard device_guard(
      a.get_device_index());
  auto stream = get_current_cuda_stream(a.get_device_index());
  const int num_valid = (int)(a.size(0) * a_div);
  const int num_m_tiles = (int)(sorted_token_ids.size(0) / block_size_m);
  const float* tw =
      topk_weights.numel() > 0 ? topk_weights.const_data_ptr<float>() : nullptr;

#define Q4_WMMA_LAUNCH(BM, BN, WM, WN)                                         \
  vllm::moe_q4_wmma_rdna3::gemm_kernel<BM, BN, WM, WN>                         \
      <<<dim3((size_n + BN - 1) / BN, num_m_tiles), WM * WN * 32, 0,           \
         stream>>>(                                                            \
          (const half*)a.const_data_ptr(), (half*)c.mutable_data_ptr(),        \
          (const uint32_t*)w.const_data_ptr<int32_t>(),                        \
          (const half*)scales.const_data_ptr(),                                \
          (const uint32_t*)qzeros.const_data_ptr<int32_t>(),                   \
          use_v2_format ? 0 : 1, tw,                                           \
          sorted_token_ids.const_data_ptr<int32_t>(),                          \
          expert_ids.const_data_ptr<int32_t>(),                                \
          num_tokens_post_padded.const_data_ptr<int32_t>(), num_valid, size_n, \
          size_k, (int)a.stride(0), (int)a_div, silu, (int)output_topk)

  switch (block_size_m) {
    case 32:
      Q4_WMMA_LAUNCH(32, 64, 2, 2);
      break;
    case 64:
      Q4_WMMA_LAUNCH(64, 64, 2, 2);
      break;
    default:
      STD_TORCH_CHECK(false, "block_size_m must be 32 or 64, got ",
                      block_size_m);
  }
#undef Q4_WMMA_LAUNCH
}
