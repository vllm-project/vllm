// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Kimi K3.1 single-group sigmoid routing for hybrid TP8+DCP8 graphs.
// The FP32 selection order and normalization follow grouped_topk_kernels.cu.
#include "torch_utils.h"
#include <torch/headeronly/util/Exception.h>
#include <tuple>
#include <cuda_runtime.h>
#include <cmath>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cuda/std/cmath>
#include <cstdint>
namespace cg = cooperative_groups;
namespace k31_route {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
constexpr int kE = 896, kK = 16, kW = 7, kPL = 4, kPW = 128;
constexpr float kInvalid = -INFINITY;
__device__ __forceinline__ float sigmoid_accurate(float x) {
  return 0.5f * tanhf(0.5f * x) + 0.5f;
}
__device__ __forceinline__ void preprocess(float input, float bias, float& u,
                                           float& s) {
  u = 0.0F;
  s = kInvalid;
  if (!cuda::std::isfinite(input) || !cuda::std::isfinite(bias)) return;
  float const un = sigmoid_accurate(input);
  float const b = un + bias;
  u = un;
  s = b == 0.0F ? 0.0F : b;
}
__device__ __forceinline__ uint32_t twiddle_in(uint32_t b) {
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
__device__ __forceinline__ uint32_t twiddle_out(uint32_t b) {
  return (b & 0x80000000u) ? (b & 0x7fffffffu) : ~b;
}
__device__ __forceinline__ uint64_t make_key(float v, int idx) {
  return ((uint64_t)twiddle_in(__float_as_uint(v)) << 32) |
         (uint64_t)(0xFFFF & (65535 - idx));
}
__device__ __forceinline__ uint64_t warp_max(uint64_t v) {
  uint32_t hi = (uint32_t)(v >> 32), lo = (uint32_t)(v & 0xffffffffu), mhi, mlo;
  asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;\n"
               : "=r"(mhi)
               : "r"(hi));
  uint32_t lc = hi == mhi ? lo : 0u;
  asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;\n"
               : "=r"(mlo)
               : "r"(lc));
  return ((uint64_t)mhi << 32) | (uint64_t)mlo;
}
template <int N>
__device__ __forceinline__ void sort_desc(uint64_t (&k)[N]) {
  #pragma unroll
  for (int r = 0; r < N; ++r) {
  #pragma unroll
    for (int i = r & 1; i + 1 < N; i += 2) {
      uint64_t const a = k[i], b = k[i + 1];
      k[i] = a > b ? a : b;
      k[i + 1] = a > b ? b : a;
    }
  }
}
template <int N>
__device__ __forceinline__ uint64_t warp_top16(uint64_t (&k)[N], int lane) {
  uint64_t mine = 0;
  #pragma unroll
  for (int kk = 0; kk < kK; ++kk) {
    uint64_t const m = warp_max(k[0]);
    mine = lane == kk ? m : mine;
    bool const pop = k[0] == m;
  #pragma unroll
    for (int i = 0; i + 1 < N; ++i) k[i] = pop ? k[i + 1] : k[i];
    k[N - 1] = pop ? 0ull : k[N - 1];
  }
  return mine;
}
#endif
__global__ void __launch_bounds__(224)
    packed(float const* logits, float const* __restrict__ bias,
           float* __restrict__ w_out, int32_t* __restrict__ i_out,
           bool const* __restrict__ is_padding, bool renormalize, float scale,
           bool pdl) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  __shared__ uint64_t cand[kW * kK];
  __shared__ uint64_t fin[kK];
  __shared__ float unb[kE];
  int const lane = threadIdx.x & 31, wid = threadIdx.x >> 5, token = blockIdx.x;
  float bv[kPL];
  #pragma unroll
  for (int j = 0; j < kPL; ++j) bv[j] = __ldg(bias + wid * kPW + j * 32 + lane);
  #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  if (pdl) cudaGridDependencySynchronize();
  #endif
  // The split-K producer can still be storing while bias loads run.
  // Keep the volatile read after the PDL wait: the compiler may move
  // const-restrict loads above it.
  float const volatile* row = logits + (int64_t)token * kE;
  float lv[kPL];
  #pragma unroll
  for (int j = 0; j < kPL; ++j) lv[j] = row[wid * kPW + j * 32 + lane];
  uint64_t key[kPL];
  #pragma unroll
  for (int j = 0; j < kPL; ++j) {
    float u, s;
    int const e = wid * kPW + j * 32 + lane;
    preprocess(lv[j], bv[j], u, s);
    unb[e] = u;
    key[j] = make_key(s, e);
  }
  // Ordered FP32 keys in a moving window fit in 25 bits, leaving all
  // seven intra-warp expert bits intact. Zero is reserved for a popped key.
  uint32_t score[kPL];
  uint32_t hi = 0;
  #pragma unroll
  for (int j = 0; j < kPL; j++) {
    score[j] = uint32_t(key[j] >> 32);
    hi = max(hi, score[j]);
  }
  uint32_t ceiling = __reduce_max_sync(0xffffffffu, hi);
  uint32_t floor = ceiling - 0x1ffffffu;
  uint64_t top;
  if (__popc(__ballot_sync(0xffffffffu, hi > floor)) >= 16) {
    uint32_t small[kPL];
  #pragma unroll
    for (int j = 0; j < kPL; j++)
      small[j] = score[j] > floor
                     ? ((score[j] - floor) << 7) | (127 - j * 32 - lane)
                     : 0u;
  #pragma unroll
    for (int i = 0; i < 4; i++) {
  #pragma unroll
      for (int j = (i & 1); j < 3; j += 2) {
        uint32_t x = small[j], y = small[j + 1];
        small[j] = max(x, y);
        small[j + 1] = min(x, y);
      }
    }
    uint32_t winner = 0;
  #pragma unroll
    for (int k = 0; k < 16; k++) {
      uint32_t m = __reduce_max_sync(0xffffffffu, small[0]);
      if (lane == k) winner = m;
      bool pop = small[0] == m;
  #pragma unroll
      for (int j = 0; j < 3; j++) small[j] = pop ? small[j + 1] : small[j];
      if (pop) small[3] = 0;
    }
    top = (uint64_t(floor + (winner >> 7)) << 32) |
          uint64_t(65535 - wid * 128 - 127 + (winner & 127u));
  } else {
    sort_desc(key);
    top = warp_top16(key, lane);
  }

  if (lane < kK) cand[wid * kK + lane] = top;
  __syncthreads();
  int const t = threadIdx.x;
  if (t < kW * kK) {
    // v2 merge: level-major branch-free binary search in all 7 lists at once
    // (own list included: keys are distinct, so it returns this key's own
    // position); 5 dependent SMEM rounds with 7 independent loads each.
    uint64_t const me = cand[t];
    int c[kW];
  #pragma unroll
    for (int l = 0; l < kW; ++l) c[l] = (cand[l * kK + 7] > me) ? 8 : 0;
  #pragma unroll
    for (int l = 0; l < kW; ++l) c[l] += (cand[l * kK + c[l] + 3] > me) ? 4 : 0;
  #pragma unroll
    for (int l = 0; l < kW; ++l) c[l] += (cand[l * kK + c[l] + 1] > me) ? 2 : 0;
  #pragma unroll
    for (int l = 0; l < kW; ++l) c[l] += (cand[l * kK + c[l]] > me) ? 1 : 0;
    int rank = 0;
  #pragma unroll
    for (int l = 0; l < kW; ++l)
      rank += c[l] + ((c[l] == 15 && cand[l * kK + 15] > me) ? 1 : 0);
    if (rank < kK) fin[rank] = me;
  }
  __syncthreads();
  // Form the tile collectively before the other warps exit.
  auto warp = cg::tiled_partition<32>(cg::this_thread_block());
  if (wid != 0) return;
  int32_t lane_expert = -1;
  float lane_score = kInvalid;
  if (lane < kK) {
    uint64_t const mine = fin[lane];
    lane_expert = 65535 - (int32_t)(mine & 0xFFFF);
    lane_score = __uint_as_float(twiddle_out((uint32_t)(mine >> 32)));
  }
  float lane_unbiased = 0.0F;
  if (lane < kK && lane_expert >= 0 && lane_expert < kE)
    lane_unbiased = unb[lane_expert];
  bool const padded = is_padding != nullptr && is_padding[token];
  bool const finite_selection = lane < kK && lane_score != kInvalid;
  lane_unbiased = finite_selection ? lane_unbiased : 0.0F;
  unsigned const finite_mask = __ballot_sync(0xffffffffu, finite_selection);
  float const sum = cg::reduce(warp, lane_unbiased, cg::plus<float>{});
  if (lane < kK) {
    float output = 0.0F;
    if (finite_mask == 0) {
      if (renormalize) output = 1.0F / static_cast<float>(kK);
    } else if (finite_selection) {
      float sc = scale;
      if (renormalize) sc /= sum + 1e-20F;
      output = lane_unbiased * sc;
    }
    int64_t const o = (int64_t)token * kK + lane;
    w_out[o] = padded ? 0.0F : output;
    i_out[o] = padded ? -1 : lane_expert;
  }
  #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  if (pdl) cudaTriggerProgrammaticLaunchCompletion();
  #endif
#else
  asm volatile("trap;");
#endif
}

}  // namespace k31_route

std::tuple<torch::stable::Tensor, torch::stable::Tensor> k31_packed_topk(
    const torch::stable::Tensor& logits, const torch::stable::Tensor& bias) {
  using torch::headeronly::ScalarType;
  STD_TORCH_CHECK(
      logits.device().is_cuda() && logits.dim() == 2 && logits.size(1) == 896 &&
          logits.size(0) >= 6 && logits.size(0) <= 16 &&
          logits.is_contiguous() && logits.scalar_type() == ScalarType::Float,
      "K31 routing requires 6-16 contiguous FP32 CUDA rows of 896 experts");
  STD_TORCH_CHECK(bias.device() == logits.device() && bias.dim() == 1 &&
                      bias.size(0) == 896 &&
                      bias.scalar_type() == ScalarType::Float &&
                      bias.is_contiguous(),
                  "Invalid K31 correction bias");
  torch::stable::accelerator::DeviceGuard guard(logits.get_device_index());
  const auto* props = get_device_prop();
  STD_TORCH_CHECK(props->major == 10 && props->minor == 3, "Requires SM103");
  const auto n = logits.size(0);
  auto w = torch::stable::new_empty(logits, {n, 16}, ScalarType::Float);
  auto ids = torch::stable::new_empty(logits, {n, 16}, ScalarType::Int);
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{};
  cfg.stream = get_current_cuda_stream(logits.get_device_index());
  cfg.gridDim = dim3(n);
  cfg.blockDim = dim3(224);
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  const auto err = cudaLaunchKernelEx(
      &cfg, k31_route::packed, static_cast<const float*>(logits.data_ptr()),
      static_cast<const float*>(bias.data_ptr()),
      static_cast<float*>(w.data_ptr()), static_cast<int32_t*>(ids.data_ptr()),
      static_cast<const bool*>(nullptr), true, 1.0f, true);
  STD_TORCH_CHECK(err == cudaSuccess, cudaGetErrorString(err));
  return {w, ids};
}
