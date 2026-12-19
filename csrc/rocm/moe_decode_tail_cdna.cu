// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Decode tail of a Qwen3-Next style MoE block on CDNA3 (gfx942, wave64), one
// launch:
//   - softmax top-k routing of the router logits (one wave per token),
//   - shared expert: SiLU-and-mul of its gate_up, down projection and sigmoid
//     gate, written to `out` (fp16), on top of which the W4A16 expert kernels
//     accumulate the routed experts with fp16 atomics. The gate logit comes
//     from the same GEMM as the router logits and the shared gate_up.
// Replaces the top-k, the shared expert's SiLU, down GEMM and gate, the zero
// fill of the routed output and the shared + routed add.

#include <cstdint>

#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>
#include <torch/headeronly/util/Exception.h>

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include "torch_utils.h"

namespace moe_tail_cdna {

constexpr int kThreads = 256;
constexpr int kMaxI = 512;
constexpr int kMaxTopK = 16;

// Down projection: 16 lanes per output row, 16 rows per block.
constexpr int kLanesPerRow = 16;
constexpr int kRowsPerBlock = kThreads / kLanesPerRow;
// 16-byte weight chunks per lane, all loaded before the dot products.
constexpr int kChunksPerLane = kMaxI / 8 / kLanesPerRow;

struct alignas(16) half8 {
  half v[8];
};

// Softmax over E fp16 logits and top-k by repeated arg-max, ties to the lower
// expert id; 64 lanes hold two adjacent experts per 128-column slice.
template <int E>
__device__ __forceinline__ void topk_row(const half* __restrict__ logits,
                                         float* __restrict__ topk_w,
                                         int32_t* __restrict__ topk_ids, int k,
                                         bool renormalize, int lane) {
  constexpr int kCols = 128, kLdg = E / kCols, kVpt = 2 * kLdg;
  static_assert(E % kCols == 0);
  float v[kVpt];
#pragma unroll
  for (int ii = 0; ii < kLdg; ++ii) {
    const float2 f = __half22float2(
        *reinterpret_cast<const __half2*>(logits + lane * 2 + ii * kCols));
    v[2 * ii] = f.x;
    v[2 * ii + 1] = f.y;
  }
  float mx = v[0];
#pragma unroll
  for (int i = 1; i < kVpt; ++i) mx = fmaxf(mx, v[i]);
#pragma unroll
  for (int s = 32; s > 0; s >>= 1) mx = fmaxf(mx, __shfl_xor(mx, s, 64));
  float sum = 0.f;
#pragma unroll
  for (int i = 0; i < kVpt; ++i) {
    v[i] = expf(v[i] - mx);
    sum += v[i];
  }
#pragma unroll
  for (int s = 32; s > 0; s >>= 1) sum += __shfl_xor(sum, s, 64);
  const float rs = 1.f / sum;
  float choice[kVpt];
#pragma unroll
  for (int i = 0; i < kVpt; ++i) {
    v[i] *= rs;
    choice[i] = v[i];
  }

  float sel[kMaxTopK];
  float selected_sum = 0.f;
#pragma unroll 1
  for (int kk = 0; kk < k; ++kk) {
    float best_c = choice[0], best = v[0];
    int expert = lane * 2;
#pragma unroll
    for (int i = 1; i < kVpt; ++i)
      if (choice[i] > best_c) {
        best_c = choice[i];
        best = v[i];
        expert = lane * 2 + (i >> 1) * kCols + (i & 1);
      }
#pragma unroll
    for (int s = 32; s > 0; s >>= 1) {
      const float oc = __shfl_xor(best_c, s, 64);
      const float ov = __shfl_xor(best, s, 64);
      const int oe = __shfl_xor(expert, s, 64);
      if (oc > best_c || (oc == best_c && oe < expert)) {
        best_c = oc;
        best = ov;
        expert = oe;
      }
    }
    // Every lane holds the winner, so `sel` stays in registers.
#pragma unroll
    for (int j = 0; j < kMaxTopK; ++j)
      if (j == kk) sel[j] = best;
    if (lane == 0) topk_ids[kk] = expert;
    selected_sum += best;
    if (lane == (expert & (kCols - 1)) >> 1) {
      const int slot = (expert / kCols) * 2 + (expert & 1);
#pragma unroll
      for (int i = 0; i < kVpt; ++i)
        if (i == slot) choice[i] = -INFINITY;
    }
  }
  const float scale =
      renormalize ? 1.f / (selected_sum > 0.f ? selected_sum : 1.f) : 1.f;
#pragma unroll
  for (int j = 0; j < kMaxTopK; ++j)
    if (j < k && lane == j) topk_w[j] = sel[j] * scale;
}

template <int MT, int E>
__global__ void __launch_bounds__(kThreads)
    tail_kernel(const half* __restrict__ logits, int64_t s_logits,
                const half* __restrict__ gu, int64_t s_gu,
                const half* __restrict__ w_down, half* __restrict__ out,
                float* __restrict__ topk_w, int32_t* __restrict__ topk_ids,
                int M, int H, int I, int k, bool renormalize, int down_blocks) {
  const int t = threadIdx.x;
  const int lane = t & 63;
  const int wave = t >> 6;

  if (blockIdx.x >= down_blocks) {
    const int m = blockIdx.x - down_blocks;
    if (wave == 0)
      topk_row<E>(logits + m * s_logits, topk_w + m * k, topk_ids + m * k, k,
                  renormalize, lane);
    return;
  }

  __shared__ __align__(16) half h[MT][kMaxI];
  __shared__ float gate[MT];

  const int q = lane & (kLanesPerRow - 1);
  const int n = blockIdx.x * kRowsPerBlock + t / kLanesPerRow;
  const int i8 = I / 8;
  uint4 wv[kChunksPerLane];
#pragma unroll
  for (int j = 0; j < kChunksPerLane; ++j) {
    const int c = q + j * kLanesPerRow;
    wv[j] =
        n < H && c < i8
            ? *reinterpret_cast<const uint4*>(w_down + (int64_t)n * I + c * 8)
            : make_uint4(0, 0, 0, 0);
  }

  // SiLU-and-mul of the shared gate_up rows, rounded to fp16 like the
  // activation tensor it replaces; 8 columns per thread and step.
  constexpr int kSteps = (MT * kMaxI / 8 + kThreads - 1) / kThreads;
#pragma unroll
  for (int st = 0; st < kSteps; ++st) {
    const int e = t + st * kThreads;
    if (e < M * i8) {
      const int m = e / i8, c = e - m * i8;
      const half8 g = *reinterpret_cast<const half8*>(gu + m * s_gu + c * 8);
      const half8 u =
          *reinterpret_cast<const half8*>(gu + m * s_gu + I + c * 8);
      half8 r;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float gf = __half2float(g.v[i]);
        r.v[i] =
            __float2half_rn(gf / (1.f + __expf(-gf)) * __half2float(u.v[i]));
      }
      *reinterpret_cast<half8*>(&h[m][c * 8]) = r;
    }
  }
  if (t < M) {
    const float gl = __half2float(gu[t * s_gu + 2 * I]);
    gate[t] = __half2float(__float2half_rn(1.f / (1.f + expf(-gl))));
  }
  __syncthreads();

  float d[MT];
#pragma unroll
  for (int m = 0; m < MT; ++m) d[m] = 0.f;
#pragma unroll
  for (int j = 0; j < kChunksPerLane; ++j) {
    const int c = q + j * kLanesPerRow;
    if (c < i8) {
      const half2* w2 = reinterpret_cast<const half2*>(&wv[j]);
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        if (m < M) {
          const uint4 hv = *reinterpret_cast<const uint4*>(&h[m][c * 8]);
          const half2* h2 = reinterpret_cast<const half2*>(&hv);
#pragma unroll
          for (int jj = 0; jj < 4; ++jj)
            d[m] = __builtin_amdgcn_fdot2(w2[jj], h2[jj], d[m], false);
        }
      }
    }
  }
#pragma unroll
  for (int m = 0; m < MT; ++m)
#pragma unroll
    for (int s = 1; s < kLanesPerRow; s <<= 1) d[m] += __shfl_xor(d[m], s, 64);
  if (n < H) {
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      if (m < M && (m & (kLanesPerRow - 1)) == q) {
        const float o = __half2float(__float2half_rn(d[m]));
        out[m * H + n] = __float2half_rn(o * gate[m]);
      }
    }
  }
}

}  // namespace moe_tail_cdna

// logits   [M, E] fp16, E = 256 or 512, unit column stride
// gate_up  [M, >=2I+1] fp16: shared expert [gate | up], then the logit of
//          its sigmoid gate
// w_down   [H, I] fp16
// out      [M, H] fp16 contiguous <- sigmoid(gate logit) * down(silu(gate) *
// up) topk_w   [M, k] fp32, topk_ids [M, k] int32
void moe_decode_tail_cdna(torch::stable::Tensor logits,
                          torch::stable::Tensor gate_up,
                          torch::stable::Tensor w_down,
                          torch::stable::Tensor out,
                          torch::stable::Tensor topk_w,
                          torch::stable::Tensor topk_ids, bool renormalize) {
  using namespace moe_tail_cdna;
  using torch::headeronly::ScalarType;
  const int M = gate_up.size(0), H = w_down.size(0), I = w_down.size(1);
  const int k = topk_w.size(1);
  for (const auto* p : {&logits, &gate_up, &w_down})
    STD_TORCH_CHECK(
        p->scalar_type() == ScalarType::Half && p->stride(-1) == 1 &&
            reinterpret_cast<uintptr_t>(p->const_data_ptr()) % 16 == 0,
        "moe_decode_tail_cdna: fp16, unit column stride, aligned");
  const int E = logits.size(1);
  STD_TORCH_CHECK(logits.size(0) == M && (E == 256 || E == 512) &&
                      logits.stride(0) % 2 == 0,
                  "moe_decode_tail_cdna: logits [M, 256 or 512]");
  STD_TORCH_CHECK(gate_up.size(1) > 2 * I && gate_up.stride(0) % 8 == 0,
                  "moe_decode_tail_cdna: gate_up [M, 2I + 1]");
  STD_TORCH_CHECK(w_down.is_contiguous(),
                  "moe_decode_tail_cdna: w_down [H, I] contiguous");
  STD_TORCH_CHECK(out.scalar_type() == ScalarType::Half &&
                      out.is_contiguous() && out.size(0) == M &&
                      out.size(1) == H,
                  "moe_decode_tail_cdna: out [M, H] fp16 contiguous");
  STD_TORCH_CHECK(I % 8 == 0 && I <= kMaxI && H % 8 == 0,
                  "moe_decode_tail_cdna: unsupported sizes");
  STD_TORCH_CHECK(topk_w.scalar_type() == ScalarType::Float &&
                      topk_ids.scalar_type() == ScalarType::Int &&
                      topk_w.is_contiguous() && topk_ids.is_contiguous() &&
                      topk_w.size(0) == M && topk_ids.size(0) == M &&
                      topk_ids.size(1) == k && k <= kMaxTopK,
                  "moe_decode_tail_cdna: topk outputs [M, k] fp32 / int32");
  if (M == 0) return;
  STD_TORCH_CHECK(M <= 32, "moe_decode_tail_cdna: at most 32 rows");

  const torch::stable::accelerator::DeviceGuard device_guard(
      gate_up.get_device_index());
  auto stream = get_current_cuda_stream(gate_up.get_device_index());

#define TAIL_LAUNCH_T(MT, E)                                                 \
  do {                                                                       \
    const int down_blocks = (H + kRowsPerBlock - 1) / kRowsPerBlock;         \
    hipLaunchKernelGGL(                                                      \
        (tail_kernel<MT, E>), dim3(down_blocks + M), dim3(kThreads), 0,      \
        stream, (const half*)logits.const_data_ptr(), logits.stride(0),      \
        (const half*)gate_up.const_data_ptr(), gate_up.stride(0),            \
        (const half*)w_down.const_data_ptr(), (half*)out.mutable_data_ptr(), \
        topk_w.mutable_data_ptr<float>(),                                    \
        topk_ids.mutable_data_ptr<int32_t>(), M, H, I, k, renormalize,       \
        down_blocks);                                                        \
  } while (0)
#define TAIL_LAUNCH(MT)       \
  do {                        \
    if (E == 256)             \
      TAIL_LAUNCH_T(MT, 256); \
    else                      \
      TAIL_LAUNCH_T(MT, 512); \
  } while (0)

  if (M <= 1)
    TAIL_LAUNCH(1);
  else if (M <= 2)
    TAIL_LAUNCH(2);
  else if (M <= 4)
    TAIL_LAUNCH(4);
  else if (M <= 8)
    TAIL_LAUNCH(8);
  else if (M <= 16)
    TAIL_LAUNCH(16);
  else
    TAIL_LAUNCH(32);
#undef TAIL_LAUNCH
#undef TAIL_LAUNCH_T
}
