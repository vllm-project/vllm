// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Ragged MXFP4 prefill. Expand each key once and reuse a warp's B
// fragments across four queries with the same request-local origin.
#include <torch/csrc/stable/library.h>
#include "torch_utils.h"
#include "sm80_mxfp4.cuh"

namespace {
using torch::headeronly::ScalarType;
using torch::stable::Tensor;
using vllm::dsv41::Pair;
using vllm::dsv41::unpack;
constexpr int G = 4;

// [octet][MMA step][row within octet][lane within quad].
__device__ __forceinline__ int fragment(int row, int step, int t) {
  return (row / 8 * 8 + step) * 32 + (row % 8) * 4 + t;
}

// An octet per CTA, one 16-dim K step per warp. The two halves go
// straight to the lane which will consume them as a B fragment.
__global__ void expand(const uint8_t* __restrict__ v,
                       const uint8_t* __restrict__ s, Pair* __restrict__ out,
                       int n) {
  const int lane = threadIdx.x & 31, k = threadIdx.x / 32;
  const int row = blockIdx.x * 8 + lane / 4, t = lane & 3;
  Pair p{0, 0};
  if (row < n) {
    const uint32_t scale = uint32_t(s[row * 4 + k / 2]) * 0x00800080u;
    const uint8_t* src = v + int64_t(row) * 64 + k * 8 + t;
    p = {unpack(src[0], scale), unpack(src[4], scale)};
  }
  out[fragment(row, k, t)] = p;
}

__device__ __forceinline__ void mac(float* acc, Pair a0, Pair a1, Pair b) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
      : "r"(a0.lo), "r"(a1.lo), "r"(a0.hi), "r"(a1.hi), "r"(b.lo), "r"(b.hi));
}

__global__ __launch_bounds__(256, 2) void grouped(
    const Pair* __restrict__ queries, const Pair* __restrict__ keys,
    const float* __restrict__ w, const int* starts, const int* ends,
    float* __restrict__ out, int m, int total, int width) {
  __shared__ Pair q[G][4][8][32];
  constexpr int words = 32 * 8 * 4;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid / 32;
  const int row0 = blockIdx.x * G, col0 = blockIdx.y * 128 + warp * 16;
  int end[G];
  int first = starts[row0], limit = 0;
  bool common = true;
#pragma unroll
  for (int r = 0; r < G; ++r) {
    const int origin = row0 + r < m ? starts[row0 + r] : first;
    const int e = row0 + r < m ? ends[row0 + r] : first;
    // vLLM supplies valid metadata. Bound all loads even on malformed input.
    end[r] =
        (origin >= 0 && e >= origin && e <= total) ? min(width, e - origin) : 0;
    limit = max(limit, end[r]);
    common &= (origin == first);
  }
  if (int(blockIdx.y) * 128 >= limit) {
    return;  // block-uniform
  }
  // 8-byte copies preserve the row-major MMA-fragment layout.
#pragma unroll
  for (int r = 0; r < G; ++r) {
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      q[r][h][warp][lane] = row0 + r < m
                                ? queries[(row0 + r) * words + h * 256 + tid]
                                : Pair{0, 0};
    }
  }
  __syncthreads();
  // In a mixed-start group, handle each row separately. No host scalar
  // fetch and no cross-request key reuse, including at a ragged boundary.
  for (int pass = 0; pass < (common ? 1 : G); ++pass) {
    if (!common && row0 + pass >= m) {
      break;
    }
    const int base = common ? first : starts[row0 + pass];
    int len = limit;
    if (!common) {
      const int e = ends[row0 + pass];
      len = base >= 0 && e >= base && e <= total ? min(width, e - base) : 0;
    }
    if (col0 >= len) {
      continue;
    }
    float acc[G][2][8] = {};
#pragma unroll 4
    for (int k = 0; k < 8; ++k) {
      Pair b[2];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int c = col0 + j * 8 + lane / 4;
        b[j] = c < len ? keys[fragment(base + c, k, lane & 3)] : Pair{0, 0};
      }
#pragma unroll
      for (int r = 0; r < G; ++r) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const Pair a0 = q[r][2 * i][k][lane], a1 = q[r][2 * i + 1][k][lane];
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            mac(acc[r][j] + i * 4, a0, a1, b[j]);
          }
        }
      }
    }
#pragma unroll
    for (int r = 0; r < G; ++r) {
      if ((common || r == pass) && row0 + r < m && col0 < end[r]) {
        const float* weight = w + (row0 + r) * 32 + lane / 4;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
#pragma unroll
          for (int x = 0; x < 2; ++x) {
            float result = 0.0f;
            // Same four FMAs and three butterflies as the CuTe scorer.
#pragma unroll
            for (int h = 0; h < 4; ++h) {
              result = __fmaf_rn(fmaxf(acc[r][j][2 * h + x], 0.0f),
                                 weight[h * 8], result);
            }
#pragma unroll
            for (int d = 4; d <= 16; d *= 2) {
              result =
                  __fadd_rn(result, __shfl_xor_sync(0xffffffffu, result, d));
            }
            const int c = col0 + j * 8 + (lane & 3) * 2 + x;
            if (lane < 4 && c < end[r]) {
              out[int64_t(row0 + r) * width + c] = result;
            }
          }
        }
      }
    }
  }
}

Tensor grouped_mqa(const Tensor& q, const Tensor& qs, const Tensor& k,
                   const Tensor& ks, const Tensor& w, const Tensor& starts,
                   const Tensor& ends, int64_t width) {
  const auto device = q.device();
  STD_TORCH_CHECK(device.is_cuda() && q.dim() == 3 && k.dim() == 2,
                  "expected CUDA queries [M,32,64] and keys [N,64]");
  const int64_t m = q.size(0), n = k.size(0);
  STD_TORCH_CHECK(m > 0 && m <= 4096 && n > 0 && n <= (1 << 20) && width > 0 &&
                      width <= (1 << 20),
                  "invalid SM80 MQA dimensions");
  auto check = [&](const Tensor& x, ScalarType type,
                   torch::headeronly::IntHeaderOnlyArrayRef shape,
                   const char* name) {
    STD_TORCH_CHECK(x.device() == device && x.is_contiguous() &&
                        x.scalar_type() == type && x.sizes().equals(shape),
                    "invalid SM80 MQA tensor ", name);
  };
  check(q, ScalarType::Byte, {m, 32, 64}, "q");
  check(qs, ScalarType::Byte, {m, 32, 4}, "q_scales");
  check(k, ScalarType::Byte, {n, 64}, "k");
  check(ks, ScalarType::Byte, {n, 4}, "k_scales");
  check(w, ScalarType::Float, {m, 32}, "weights");
  check(starts, ScalarType::Int, {m}, "row_starts");
  check(ends, ScalarType::Int, {m}, "row_ends");

  const torch::stable::accelerator::DeviceGuard guard(q.get_device_index());
  const auto stream = get_current_cuda_stream();
  auto out = torch::stable::new_empty(w, {m, width});
  auto packed = torch::stable::new_empty(q, {m * 32 + (n + 7) / 8 * 8, 256});
  auto* pq = static_cast<Pair*>(packed.mutable_data_ptr());
  auto* pk = pq + m * 32 * 32;
  expand<<<m * 4, 256, 0, stream>>>(q.const_data_ptr<uint8_t>(),
                                    qs.const_data_ptr<uint8_t>(), pq, m * 32);
  expand<<<(n + 7) / 8, 256, 0, stream>>>(k.const_data_ptr<uint8_t>(),
                                          ks.const_data_ptr<uint8_t>(), pk, n);
  const dim3 grid((m + G - 1) / G, (width + 127) / 128);
  grouped<<<grid, 256, 0, stream>>>(pq, pk, w.const_data_ptr<float>(),
                                    starts.const_data_ptr<int32_t>(),
                                    ends.const_data_ptr<int32_t>(),
                                    out.mutable_data_ptr<float>(), m, n, width);
  const auto error = cudaGetLastError();
  STD_TORCH_CHECK(error == cudaSuccess,
                  "SM80 MQA launch failed: ", cudaGetErrorString(error));
  return out;
}
}  // namespace

STABLE_TORCH_LIBRARY_FRAGMENT(_C, ops) {
  ops.def(
      "dsv41_sm80_mqa_logits(Tensor q, Tensor q_scales, Tensor k, Tensor "
      "k_scales, "
      "Tensor weights, Tensor row_starts, Tensor row_ends, int width) -> "
      "Tensor");
}
STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, ops) {
  ops.impl("dsv41_sm80_mqa_logits", TORCH_BOX(&grouped_mqa));
}
