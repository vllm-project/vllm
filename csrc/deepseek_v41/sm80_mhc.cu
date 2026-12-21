// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// In shifted mHC, the collapse consumes the previous sublayer's pre-mix.
// Produce the rounded streams, the normalized input and (for DSpark) the
// stream mean before the next projection, in one CTA per token.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/csrc/stable/library.h>
#include <torch/headeronly/core/ScalarType.h>

#include "torch_utils.h"

namespace {
using torch::headeronly::ScalarType;
using torch::stable::Tensor;

constexpr int hidden = 5120;
constexpr int vec = 8;
constexpr int threads = hidden / (2 * vec);
using B = __nv_bfloat16;
struct alignas(16) Eight {
  B v[8];
};
struct alignas(16) Four {
  float v[4];
};

__device__ __forceinline__ float warp_total(float value) {
#pragma unroll
  for (int i = 1; i < 32; i *= 2) {
    value = __fadd_rn(value, __shfl_xor_sync(0xffffffffu, value, i));
  }
  return value;
}

// Two contiguous vectors of eight per thread. All four source streams and
// both BF16 rounding boundaries stay in registers. No cross-CTA semaphore.
template <bool Aux>
__global__ __launch_bounds__(threads) void post_norm(
    const Eight* __restrict__ x, const Eight* __restrict__ res,
    const Four* __restrict__ post, const Four* __restrict__ mix,
    const Four* __restrict__ pre, const Eight* __restrict__ weight,
    Eight* __restrict__ res_out, Eight* __restrict__ layer_in,
    Eight* __restrict__ aux, float eps) {
  constexpr int span = hidden / vec, warps = threads / 32;
  static_assert(threads == 320);
  __shared__ float sums[warps];
  const int row = blockIdx.x, tid = threadIdx.x;
  const Four p = post[row], prev = pre[row];
  Four m[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    m[k] = mix[row * 4 + k];
  }
  Eight collapsed[2];
  float sum = 0;
#pragma unroll 2
  for (int part = 0; part < 2; ++part) {
    const int col = tid + part * threads, pos = row * span + col;
    const int r0 = row * 4 * span + col;
    const Eight current = x[pos];
    Eight r[4], out[4], mean;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      r[i] = res[r0 + i * span];
    }
#pragma unroll
    for (int t = 0; t < vec; ++t) {
      float src[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        src[i] = __bfloat162float(r[i].v[t]);
      }
      float merged = 0.f, value = 0.f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float z = __fmul_rn(p.v[j], __bfloat162float(current.v[t]));
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          z = __fmaf_rn(m[k].v[j], src[k], z);
        }
        const B u = __float2bfloat16_rn(z);
        out[j].v[t] = u;
        const float y = __bfloat162float(u);
        merged = __fmaf_rn(prev.v[j], y, merged);
        if constexpr (Aux) {
          value = __fadd_rn(value, y);
        }
      }
      if constexpr (Aux) {
        mean.v[t] = __float2bfloat16_rn(value * 0.25f);
      }
      const B rounded = __float2bfloat16_rn(merged);
      collapsed[part].v[t] = rounded;
      const float a = __bfloat162float(rounded);
      sum = __fmaf_rn(a, a, sum);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      res_out[r0 + j * span] = out[j];
    }
    if constexpr (Aux) {
      aux[pos] = mean;
    }
  }
  sum = warp_total(sum);
  if ((tid & 31) == 0) {
    sums[tid / 32] = sum;
  }
  __syncthreads();
  const int lane = tid & 31;
  const float total = warp_total(lane < warps ? sums[lane] : 0.f);
  // Broadcast lane 0 to avoid lane-dependent rounding, even for mixed zeros.
  const float inv =
      rsqrtf(__shfl_sync(0xffffffffu, total, 0) / float(hidden) + eps);
#pragma unroll
  for (int part = 0; part < 2; ++part) {
    const int col = tid + part * threads;
    const Eight w = weight[col];
    Eight input;
#pragma unroll
    for (int j = 0; j < vec; ++j) {
      const float y = __bfloat162float(collapsed[part].v[j]) * inv;
      input.v[j] = __float2bfloat16_rn(y * __bfloat162float(w.v[j]));
    }
    layer_in[row * span + col] = input;
  }
}

std::tuple<Tensor, Tensor, Tensor> mhc_post_norm(
    const Tensor& x, const Tensor& residual, const Tensor& post,
    const Tensor& comb, const Tensor& pre, const Tensor& weight, double eps,
    bool capture_aux) {
  STD_TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.size(1) == hidden &&
                      x.size(0) > 256 && x.size(0) <= 4096,
                  "expected SM80 prefill input [257..4096, 5120]");
  const auto rows = x.size(0);
  const auto device = x.device();
  const torch::stable::accelerator::DeviceGuard guard(x.get_device_index());
  auto check = [&](const Tensor& t, ScalarType dtype,
                   torch::headeronly::IntHeaderOnlyArrayRef shape,
                   const char* name) {
    STD_TORCH_CHECK(t.device() == device && t.scalar_type() == dtype &&
                        t.sizes().equals(shape) && t.is_contiguous() &&
                        reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
                    "invalid SM80 mHC tensor ", name);
  };
  check(x, ScalarType::BFloat16, {rows, hidden}, "x");
  check(residual, ScalarType::BFloat16, {rows, 4, hidden}, "residual");
  if (post.dim() == 3) {
    check(post, ScalarType::Float, {rows, 4, 1}, "post");
  } else {
    check(post, ScalarType::Float, {rows, 4}, "post");
  }
  check(comb, ScalarType::Float, {rows, 4, 4}, "comb");
  check(pre, ScalarType::Float, {rows, 4}, "pre");
  check(weight, ScalarType::BFloat16, {hidden}, "weight");

  auto allocate = [&](torch::headeronly::IntHeaderOnlyArrayRef shape) {
    return torch::stable::empty(shape, ScalarType::BFloat16, std::nullopt,
                                device);
  };
  auto streams = allocate(residual.sizes());
  auto input = allocate(x.sizes());
  auto aux = allocate({capture_aux ? rows : 0, hidden});
  auto stream = get_current_cuda_stream();

  auto launch = [&]<bool Aux>() {
    post_norm<Aux><<<rows, threads, 0, stream>>>(
        static_cast<const Eight*>(x.data_ptr()),
        static_cast<const Eight*>(residual.data_ptr()),
        static_cast<const Four*>(post.data_ptr()),
        static_cast<const Four*>(comb.data_ptr()),
        static_cast<const Four*>(pre.data_ptr()),
        static_cast<const Eight*>(weight.data_ptr()),
        static_cast<Eight*>(streams.mutable_data_ptr()),
        static_cast<Eight*>(input.mutable_data_ptr()),
        Aux ? static_cast<Eight*>(aux.mutable_data_ptr()) : nullptr,
        static_cast<float>(eps));
  };
  if (capture_aux) {
    launch.operator()<true>();
  } else {
    launch.operator()<false>();
  }
  auto err = cudaGetLastError();
  STD_TORCH_CHECK(err == cudaSuccess,
                  "SM80 mHC launch failed: ", cudaGetErrorString(err));
  return {streams, input, aux};
}
}  // namespace

STABLE_TORCH_LIBRARY_FRAGMENT(_C, ops) {
  ops.def(
      "dsv41_sm80_mhc_post_norm(Tensor x, Tensor residual, Tensor post, "
      "Tensor comb, Tensor pre, Tensor weight, float eps, bool capture_aux) "
      "-> (Tensor, Tensor, Tensor)");
}

STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, ops) {
  ops.impl("dsv41_sm80_mhc_post_norm", TORCH_BOX(&mhc_post_norm));
}
