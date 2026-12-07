// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Fused MoE decode for 128x128 block-scaled FP8 experts on RDNA4 (gfx1200,
// gfx1201), for small token counts.
//
// Two launches, no expert sort, no padding, no atomics (deterministic):
//   1. gate_up: one wave per (token, slot, 1 intermediate column per lane
//               group). The gate and up rows are reduced with
//               v_dot4_f32_fp8_fp8 against the FP8 activations that the
//               modular kernel already quantized per 128 values, scaled by
//               a_scale * w_scale per 128-wide block. Like TritonExperts,
//               gate and up are rounded to the output dtype and
//               h = silu(gate) * up is kept in fp32.
//   2. down:    one block per (token, 4 output columns), one wave per top-k
//               slot. Each wave quantizes its slot's h to FP8 per 128 values
//               as silu_and_mul_per_block_quant does and reduces it with
//               v_dot4_f32_fp8_fp8 against w2. Each slot's output is weighted
//               and rounded to the output dtype, and the slots are summed in
//               LDS in slot order, as the Triton down GEMM and moe_sum do.
//
// Each row of w13 / w2 is read in 16-byte chunks. A row has C = K / 16 chunks;
// LPR lanes (32, 16 or 8, the largest dividing C) share a row, so a wave
// covers 32 / LPR rows, and each lane reads KI = C / LPR chunks.
//
// Layouts (the TritonExperts block-FP8 tensors, no repack):
//   x          [M, K]             float8_e4m3fn
//   x_scale    [M, K/128]         fp32, per token and 128 values
//   w13        [E, 2I, K]         float8_e4m3fn; rows [0, I) gate, [I, 2I) up
//   w13_scale  [E, 2I/128, K/128] fp32
//   w2         [E, K, I]          float8_e4m3fn
//   w2_scale   [E, K/128, I/128]  fp32
//   topk_ids   [M, top_k] int32 or int64 global expert ids, top_k <= 16
//   topk_w     [M, top_k] fp32
//   expert_map [global E] int32, optional: global -> local expert id, -1 for
//              experts on other ranks. Slots whose local id is outside [0, E)
//              are skipped.
//   workspace  at least M * top_k * I fp32 values (h)
//   out        [M, K]             bf16 or fp16

#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/macros.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>
#include <torch/headeronly/util/BFloat16.h>
#include <torch/headeronly/util/Exception.h>
#include <torch/headeronly/util/Half.h>

#include <cuda_runtime.h>

#include <initializer_list>
#include <optional>
#include <type_traits>

#include "core/cuda_compat.h"
#include "torch_utils.h"

#if defined(__gfx1200__) || defined(__gfx1201__)
  #define __HIP__MOE_FP8_BLOCK_GFX12__
#endif

#if defined(NDEBUG)
  #undef NDEBUG
  #include <assert.h>
  #define UNREACHABLE_CODE assert(false);
  #define NDEBUG
#else
  #define UNREACHABLE_CODE assert(false);
#endif

namespace {

constexpr int kWave = 32;
constexpr int kBlock = 128;      // quantization block
constexpr int kChunkBytes = 16;  // one 128-bit load
[[maybe_unused]] constexpr int kChunksPerBlock = kBlock / kChunkBytes;
constexpr int kMaxTopK = 16;  // one wave per slot
constexpr int kGateUpWaves = 4;
constexpr int kDownRows = 4;       // output columns per block
constexpr float kFp8Max = 448.0f;  // float8_e4m3fn

typedef int u128 __attribute__((ext_vector_type(4)));

// The router outputs, read in the dtypes the router produced.
struct Routing {
  const void* ids;        // [M * top_k] int32 or int64 global expert ids
  const int* expert_map;  // [num_global] int32, or nullptr
  const float* weights;   // [M * top_k]
  int num_global;         // valid global ids are [0, num_global)
  int num_local;          // experts in w13 / w2
  bool ids_int64;

  // Local expert of slot `ms`, or -1 if the slot is skipped.
  __device__ __forceinline__ int expert(int ms) const {
    const int64_t g = ids_int64 ? static_cast<const int64_t*>(ids)[ms]
                                : static_cast<const int*>(ids)[ms];
    if (g < 0 || g >= num_global) return -1;
    const int e = expert_map != nullptr ? expert_map[g] : static_cast<int>(g);
    return e < num_local ? e : -1;
  }
};

// grid (ceil(I / (kGateUpWaves * 32 / LPR)), M * top_k), block kGateUpWaves
// waves. A wave covers 32 / LPR intermediate columns, LPR lanes per column.
template <typename T, int LPR, int KI>
__global__ void __launch_bounds__(kGateUpWaves* kWave)
    moe_fp8_block_gate_up_kernel(const uint8_t* __restrict__ x,
                                 const float* __restrict__ x_scale,
                                 const uint8_t* __restrict__ w13,
                                 const float* __restrict__ w13_scale,
                                 const Routing routing, float* __restrict__ h,
                                 int I, int K, int top_k) {
#if defined(__HIP__MOE_FP8_BLOCK_GFX12__) || !defined(__HIP_DEVICE_COMPILE__)
  constexpr int kCols = kWave / LPR;
  const int ms = blockIdx.y;
  const int lane = threadIdx.x % kWave;
  const int wave = threadIdx.x / kWave;
  const int col_in_wave = lane / LPR;
  const int sub = lane % LPR;
  const int n =
      min((blockIdx.x * kGateUpWaves + wave) * kCols + col_in_wave, I - 1);
  const int e = routing.expert(ms);
  if (e < 0) return;

  const int kb = K / kBlock;
  const int row = ms / top_k;
  const uint8_t* xr = x + (int64_t)row * K;
  const float* xs = x_scale + (int64_t)row * kb;
  const uint8_t* we = w13 + (int64_t)e * 2 * I * K;
  const float* ws = w13_scale + (int64_t)e * (2 * I / kBlock) * kb;

  // Issue every weight load before the first use.
  u128 w[2][KI];
  #pragma unroll
  for (int part = 0; part < 2; ++part) {
    const u128* wr =
        reinterpret_cast<const u128*>(we + (int64_t)(n + part * I) * K);
  #pragma unroll
    for (int i = 0; i < KI; ++i)
      w[part][i] = __builtin_nontemporal_load(wr + sub + i * LPR);
  }

  float acc[2] = {0.f, 0.f};
  #pragma unroll
  for (int i = 0; i < KI; ++i) {
    const int c = sub + i * LPR;
    const u128 a = *(reinterpret_cast<const u128*>(xr) + c);
    const float a_s = xs[c / kChunksPerBlock];
  #pragma unroll
    for (int part = 0; part < 2; ++part) {
      float d = 0.f;
  #pragma unroll
      for (int j = 0; j < 4; ++j)
        d = __builtin_amdgcn_dot4_f32_fp8_fp8(a[j], w[part][i][j], d);
      const float w_s =
          ws[(int64_t)((n + part * I) / kBlock) * kb + c / kChunksPerBlock];
      acc[part] += d * (a_s * w_s);
    }
  }

  #pragma unroll
  for (int part = 0; part < 2; ++part) {
  #pragma unroll
    for (int o = LPR / 2; o >= 1; o >>= 1)
      acc[part] += VLLM_SHFL_XOR_SYNC_WIDTH(acc[part], o, kWave);
  }
  const int col = (blockIdx.x * kGateUpWaves + wave) * kCols + col_in_wave;
  if (sub == 0 && col < I) {
    const float g = static_cast<float>(static_cast<T>(acc[0]));
    const float up = static_cast<float>(static_cast<T>(acc[1]));
    const float sigmoid = 1.0f / (1.0f + expf(-g));
    h[(int64_t)ms * I + col] = g * sigmoid * up;
  }
#else
  UNREACHABLE_CODE
#endif
}

// grid (ceil(K / kDownRows), M), block top_k waves: wave s handles slot s of
// the token and kDownRows / (32 / LPR) rows per column group.
template <typename T, int LPR, int KI>
__global__ void __launch_bounds__(kMaxTopK* kWave)
    moe_fp8_block_down_kernel(const float* __restrict__ h,
                              const uint8_t* __restrict__ w2,
                              const float* __restrict__ w2_scale,
                              const Routing routing, T* __restrict__ out, int K,
                              int I, int top_k) {
#if defined(__HIP__MOE_FP8_BLOCK_GFX12__) || !defined(__HIP_DEVICE_COMPILE__)
  constexpr int kGroups = kWave / LPR;
  constexpr int YT = kDownRows / kGroups;
  static_assert(YT >= 1 && YT * kGroups == kDownRows, "rows per block");
  __shared__ float part[kMaxTopK][kDownRows];

  const int m = blockIdx.y;
  const int lane = threadIdx.x % kWave;
  const int s = threadIdx.x / kWave;
  const int g = lane / LPR;
  const int sub = lane % LPR;
  const int nb = blockIdx.x * kDownRows;
  const int p = m * top_k + s;
  const int e = routing.expert(p);
  // Read next to the expert id: loaded after the reductions it adds a cold
  // memory round trip to the tail of every block (8 -> 20 us at M = 1).
  const float weight = e >= 0 ? routing.weights[p] : 0.f;

  float acc[YT];
  #pragma unroll
  for (int y = 0; y < YT; ++y) acc[y] = 0.f;

  if (e >= 0) {
    const int ib = I / kBlock;
    u128 w[YT][KI];
  #pragma unroll
    for (int y = 0; y < YT; ++y) {
      const int n = min(nb + g * YT + y, K - 1);
      const u128* wr =
          reinterpret_cast<const u128*>(w2 + ((int64_t)e * K + n) * I);
  #pragma unroll
      for (int i = 0; i < KI; ++i)
        w[y][i] = __builtin_nontemporal_load(wr + sub + i * LPR);
    }
    const float* hp = h + (int64_t)p * I;
  #pragma unroll
    for (int i = 0; i < KI; ++i) {
      const int c = sub + i * LPR;
      float hv[16];
  #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float4 v = *(reinterpret_cast<const float4*>(hp + c * 16) + q);
        hv[4 * q] = v.x;
        hv[4 * q + 1] = v.y;
        hv[4 * q + 2] = v.z;
        hv[4 * q + 3] = v.w;
      }
      // silu_and_mul_per_block_quant: the 128 values of a block are the
      // chunks of 8 consecutive lanes (LPR is a multiple of 8).
      float amax = 0.f;
  #pragma unroll
      for (int q = 0; q < 16; ++q) amax = fmaxf(amax, fabsf(hv[q]));
  #pragma unroll
      for (int o = 1; o < kChunksPerBlock; o <<= 1)
        amax = fmaxf(amax, VLLM_SHFL_XOR_SYNC_WIDTH(amax, o, kWave));
      const float a_s = fmaxf(amax / kFp8Max, 1.0f / (kFp8Max * 512.0f));
      // h / a_s rounded as the IEEE division (Markstein: the correctly
      // rounded reciprocal, then one FMA correction of the quotient), and
      // converted to FP8 by the hardware, round to nearest even like c10.
      const float rcp = 1.0f / a_s;
      int hq[4];
  #pragma unroll
      for (int j = 0; j < 4; ++j) {
        float v[4];
  #pragma unroll
        for (int b = 0; b < 4; ++b) {
          const float x = hv[4 * j + b];
          const float q0 = x * rcp;
          const float q = fmaf(fmaf(-q0, a_s, x), rcp, q0);
          v[b] = fmaxf(-kFp8Max, fminf(q, kFp8Max));
        }
        int packed = __builtin_amdgcn_cvt_pk_fp8_f32(v[0], v[1], 0, false);
        hq[j] = __builtin_amdgcn_cvt_pk_fp8_f32(v[2], v[3], packed, true);
      }
  #pragma unroll
      for (int y = 0; y < YT; ++y) {
        const int n = min(nb + g * YT + y, K - 1);
        float d = 0.f;
  #pragma unroll
        for (int j = 0; j < 4; ++j)
          d = __builtin_amdgcn_dot4_f32_fp8_fp8(hq[j], w[y][i][j], d);
        acc[y] += d * a_s *
                  w2_scale[((int64_t)e * (K / kBlock) + n / kBlock) * ib +
                           c / kChunksPerBlock];
      }
    }
  }

  #pragma unroll
  for (int y = 0; y < YT; ++y) {
  #pragma unroll
    for (int o = LPR / 2; o >= 1; o >>= 1)
      acc[y] += VLLM_SHFL_XOR_SYNC_WIDTH(acc[y], o, kWave);
  }
  if (sub == 0) {
  #pragma unroll
    for (int y = 0; y < YT; ++y)
      part[s][g * YT + y] = static_cast<float>(static_cast<T>(acc[y] * weight));
  }
  __syncthreads();

  if (threadIdx.x < kDownRows && nb + (int)threadIdx.x < K) {
    float r = 0.f;
    for (int k = 0; k < top_k; ++k) r += part[k][threadIdx.x];
    out[(int64_t)m * K + nb + threadIdx.x] = static_cast<T>(r);
  }
#else
  UNREACHABLE_CODE
#endif
}

// `ki` is chunks-per-lane. Lane group 32 supports {1,2,3,4,6,8}; lane
// groups 16 and 8 support {1,3,5} (mirrors `_CHUNKS_PER_LANE_GROUP` in
// rdna4_fp8_moe.py). The two sets only share {1,3}, so the LPR == 32 arms
// below must not accept 5 and the others must not accept 2/4/6/8.
template <int LPR, typename F>
bool dispatch_ki(int64_t ki, F&& f) {
  using L = std::integral_constant<int, LPR>;
  switch (ki) {
    case 1:
      f(L{}, std::integral_constant<int, 1>{});
      return true;
    case 2:
      if constexpr (LPR == 32) {
        f(L{}, std::integral_constant<int, 2>{});
        return true;
      }
      return false;
    case 3:
      f(L{}, std::integral_constant<int, 3>{});
      return true;
    case 4:
      if constexpr (LPR == 32) {
        f(L{}, std::integral_constant<int, 4>{});
        return true;
      }
      return false;
    case 5:
      if constexpr (LPR != 32) {
        f(L{}, std::integral_constant<int, 5>{});
        return true;
      }
      return false;
    case 6:
      if constexpr (LPR == 32) {
        f(L{}, std::integral_constant<int, 6>{});
        return true;
      }
      return false;
    case 8:
      if constexpr (LPR == 32) {
        f(L{}, std::integral_constant<int, 8>{});
        return true;
      }
      return false;
    default:
      return false;
  }
}

// `chunks` = row length / 16. Lanes per row: the largest of 32, 16, 8 that
// divides it. Mirrored by `_chunk_layout_supported` in
// rdna4_fp8_moe.py.
template <typename F>
bool dispatch_chunks(int64_t chunks, F&& f) {
  if (chunks % 32 == 0) return dispatch_ki<32>(chunks / 32, f);
  if (chunks % 16 == 0) return dispatch_ki<16>(chunks / 16, f);
  if (chunks % 8 == 0) return dispatch_ki<8>(chunks / 8, f);
  return false;
}

bool aligned16(const torch::stable::Tensor& t) {
  return reinterpret_cast<uintptr_t>(t.const_data_ptr()) % 16 == 0;
}

template <typename T>
void launch(torch::stable::Tensor& out, const torch::stable::Tensor& x,
            const torch::stable::Tensor& x_scale, const Routing& routing,
            float* h, const torch::stable::Tensor& w13,
            const torch::stable::Tensor& w13_scale,
            const torch::stable::Tensor& w2,
            const torch::stable::Tensor& w2_scale, int M, int K, int I,
            int top_k) {
  const cudaStream_t stream = get_current_cuda_stream(x.get_device_index());

  const bool gate_up_ok =
      dispatch_chunks(K / kChunkBytes, [&](auto lpr, auto ki) {
        constexpr int LPR = decltype(lpr)::value;
        constexpr int KI = decltype(ki)::value;
        constexpr int cols = kGateUpWaves * (kWave / LPR);
        const dim3 grid((I + cols - 1) / cols, M * top_k);
        moe_fp8_block_gate_up_kernel<T, LPR, KI>
            <<<grid, kGateUpWaves * kWave, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(x.const_data_ptr()),
                x_scale.const_data_ptr<float>(),
                reinterpret_cast<const uint8_t*>(w13.const_data_ptr()),
                w13_scale.const_data_ptr<float>(), routing, h, I, K, top_k);
      });
  STD_TORCH_CHECK(gate_up_ok,
                  "moe_fp8_block_decode_rdna4: unsupported hidden size ", K);

  const bool down_ok = dispatch_chunks(I / kChunkBytes, [&](auto lpr, auto ki) {
    constexpr int LPR = decltype(lpr)::value;
    constexpr int KI = decltype(ki)::value;
    const dim3 grid((K + kDownRows - 1) / kDownRows, M);
    moe_fp8_block_down_kernel<T, LPR, KI><<<grid, top_k * kWave, 0, stream>>>(
        h, reinterpret_cast<const uint8_t*>(w2.const_data_ptr()),
        w2_scale.const_data_ptr<float>(), routing, out.mutable_data_ptr<T>(), K,
        I, top_k);
  });
  STD_TORCH_CHECK(down_ok,
                  "moe_fp8_block_decode_rdna4: unsupported intermediate size ",
                  I);
}

}  // namespace

void moe_fp8_block_decode_rdna4(
    torch::stable::Tensor& out, const torch::stable::Tensor& x,
    const torch::stable::Tensor& x_scale, const torch::stable::Tensor& topk_ids,
    const torch::stable::Tensor& topk_weights,
    const std::optional<torch::stable::Tensor>& expert_map,
    torch::stable::Tensor& workspace, const torch::stable::Tensor& w13,
    const torch::stable::Tensor& w13_scale, const torch::stable::Tensor& w2,
    const torch::stable::Tensor& w2_scale) {
  using torch::headeronly::ScalarType;
  for (const torch::stable::Tensor* t :
       std::initializer_list<const torch::stable::Tensor*>{
           &out, &x, &x_scale, &topk_ids, &topk_weights, &workspace, &w13,
           &w13_scale, &w2, &w2_scale}) {
    STD_TORCH_CHECK(t->is_cuda() && t->is_contiguous(),
                    "moe_fp8_block_decode_rdna4: all tensors must be "
                    "contiguous and on the GPU");
  }
  STD_TORCH_CHECK(x.scalar_type() == ScalarType::Float8_e4m3fn &&
                      w13.scalar_type() == ScalarType::Float8_e4m3fn &&
                      w2.scalar_type() == ScalarType::Float8_e4m3fn,
                  "moe_fp8_block_decode_rdna4: x, w13 and w2 must be "
                  "float8_e4m3fn");
  STD_TORCH_CHECK(x_scale.scalar_type() == ScalarType::Float &&
                      w13_scale.scalar_type() == ScalarType::Float &&
                      w2_scale.scalar_type() == ScalarType::Float,
                  "moe_fp8_block_decode_rdna4: scales must be float32");
  STD_TORCH_CHECK(
      out.scalar_type() == ScalarType::BFloat16 ||
          out.scalar_type() == ScalarType::Half,
      "moe_fp8_block_decode_rdna4: out must be bfloat16 or float16");
  STD_TORCH_CHECK(
      topk_ids.scalar_type() == ScalarType::Int ||
          topk_ids.scalar_type() == ScalarType::Long,
      "moe_fp8_block_decode_rdna4: topk_ids must be int32 or int64");
  STD_TORCH_CHECK(topk_weights.scalar_type() == ScalarType::Float,
                  "moe_fp8_block_decode_rdna4: topk_weights must be float32");
  STD_TORCH_CHECK(x.dim() == 2 && x_scale.dim() == 2 && out.dim() == 2 &&
                      topk_ids.dim() == 2 && topk_weights.dim() == 2 &&
                      w13.dim() == 3 && w13_scale.dim() == 3 && w2.dim() == 3 &&
                      w2_scale.dim() == 3,
                  "moe_fp8_block_decode_rdna4: unexpected tensor rank");

  const int64_t M = x.size(0);
  const int64_t K = x.size(1);
  const int64_t E = w13.size(0);
  const int64_t I = w13.size(1) / 2;
  const int64_t top_k = topk_ids.size(1);
  STD_TORCH_CHECK(M >= 1, "moe_fp8_block_decode_rdna4: empty input");
  STD_TORCH_CHECK(top_k >= 1 && top_k <= kMaxTopK,
                  "moe_fp8_block_decode_rdna4: top_k must be in [1, ", kMaxTopK,
                  "], got ", top_k);
  STD_TORCH_CHECK(M * top_k <= 65535,
                  "moe_fp8_block_decode_rdna4: too many (token, slot) pairs");
  STD_TORCH_CHECK(K % kBlock == 0 && I % kBlock == 0 && I > 0,
                  "moe_fp8_block_decode_rdna4: hidden and intermediate sizes "
                  "must be multiples of ",
                  kBlock, ", got K=", K, ", I=", I);
  STD_TORCH_CHECK(out.size(0) == M && out.size(1) == K,
                  "moe_fp8_block_decode_rdna4: out must be [M, K]");
  STD_TORCH_CHECK(x_scale.size(0) == M && x_scale.size(1) == K / kBlock,
                  "moe_fp8_block_decode_rdna4: x_scale must be [M, K/", kBlock,
                  "]");
  STD_TORCH_CHECK(topk_ids.size(0) == M && topk_weights.size(0) == M &&
                      topk_weights.size(1) == top_k,
                  "moe_fp8_block_decode_rdna4: topk_ids and topk_weights must "
                  "be [M, top_k]");
  STD_TORCH_CHECK(w13.size(1) == 2 * I && w13.size(2) == K,
                  "moe_fp8_block_decode_rdna4: w13 must be [E, 2I, K]");
  STD_TORCH_CHECK(w2.size(0) == E && w2.size(1) == K && w2.size(2) == I,
                  "moe_fp8_block_decode_rdna4: w2 must be [E, K, I]");
  STD_TORCH_CHECK(w13_scale.size(0) == E &&
                      w13_scale.size(1) == 2 * I / kBlock &&
                      w13_scale.size(2) == K / kBlock,
                  "moe_fp8_block_decode_rdna4: w13_scale must be "
                  "[E, 2I/128, K/128]");
  STD_TORCH_CHECK(w2_scale.size(0) == E && w2_scale.size(1) == K / kBlock &&
                      w2_scale.size(2) == I / kBlock,
                  "moe_fp8_block_decode_rdna4: w2_scale must be "
                  "[E, K/128, I/128]");
  STD_TORCH_CHECK(
      aligned16(x) && aligned16(w13) && aligned16(w2) && aligned16(workspace),
      "moe_fp8_block_decode_rdna4: x, w13, w2 and workspace must be "
      "16-byte aligned");
  const int64_t workspace_bytes = M * top_k * I * (int64_t)sizeof(float);
  STD_TORCH_CHECK(
      static_cast<int64_t>(workspace.numel() * workspace.element_size()) >=
          workspace_bytes,
      "moe_fp8_block_decode_rdna4: workspace must hold at least ",
      workspace_bytes, " bytes");
  if (expert_map.has_value()) {
    STD_TORCH_CHECK(expert_map->is_cuda() && expert_map->is_contiguous() &&
                        expert_map->scalar_type() == ScalarType::Int &&
                        expert_map->dim() == 1,
                    "moe_fp8_block_decode_rdna4: expert_map must be a "
                    "contiguous 1-D int32 GPU tensor");
  }

  const Routing routing{
      topk_ids.const_data_ptr(),
      expert_map.has_value() ? expert_map->const_data_ptr<int>() : nullptr,
      topk_weights.const_data_ptr<float>(),
      static_cast<int>(expert_map.has_value() ? expert_map->numel() : E),
      static_cast<int>(E),
      topk_ids.scalar_type() == ScalarType::Long};

  const torch::stable::accelerator::DeviceGuard device_guard(
      x.get_device_index());
  float* h = reinterpret_cast<float*>(workspace.mutable_data_ptr());
  if (out.scalar_type() == ScalarType::Half) {
    launch<c10::Half>(out, x, x_scale, routing, h, w13, w13_scale, w2, w2_scale,
                      M, K, I, top_k);
  } else {
    launch<c10::BFloat16>(out, x, x_scale, routing, h, w13, w13_scale, w2,
                          w2_scale, M, K, I, top_k);
  }
  STD_CUDA_KERNEL_LAUNCH_CHECK();
}
