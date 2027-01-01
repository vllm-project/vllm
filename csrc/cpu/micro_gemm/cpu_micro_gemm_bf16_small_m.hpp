// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#pragma once

#include "cpu/micro_gemm/cpu_micro_gemm_neon.hpp"

namespace cpu_micro_gemm {

// BA4b4a stores four columns per panel, in groups of four K values.
template <int Rows>
inline void bf16_small_m(const uint16_t* input, const uint16_t* weights,
                         const uint16_t* bias, uint16_t* output, int64_t n,
                         int64_t k, int64_t lda) {
  constexpr int pairs = (Rows + 1) / 2;
  const int threads = at::get_num_threads();
#pragma omp parallel for schedule(static) num_threads(threads) if (threads > 1)
  for (int64_t col = 0; col < n; col += 8) {
    const uint16_t* b0 = weights + col * k;
    const uint16_t* b1 = b0 + 4 * k;
    float32x4_t acc[pairs][4]{};

    auto step = [&](int64_t i) __attribute__((always_inline)) {
      const auto w01 = vreinterpretq_bf16_u16(vld1q_u16(b0 + 4 * i));
      const auto w23 = vreinterpretq_bf16_u16(vld1q_u16(b0 + 4 * i + 8));
      const auto w45 = vreinterpretq_bf16_u16(vld1q_u16(b1 + 4 * i));
      const auto w67 = vreinterpretq_bf16_u16(vld1q_u16(b1 + 4 * i + 8));
      vec_op::unroll_loop<int, pairs>([&](int p) {
        const auto* row = input + (2 * p) * lda + i;
        auto lo = vld1_u16(row);
        auto hi = 2 * p + 1 < Rows ? vld1_u16(row + lda) : vdup_n_u16(0);
        auto a = vreinterpretq_bf16_u16(vcombine_u16(lo, hi));
        acc[p][0] = vbfmmlaq_f32(acc[p][0], a, w01);
        acc[p][1] = vbfmmlaq_f32(acc[p][1], a, w23);
        acc[p][2] = vbfmmlaq_f32(acc[p][2], a, w45);
        acc[p][3] = vbfmmlaq_f32(acc[p][3], a, w67);
      });
    };

    int64_t i = 0;
    for (; i + 16 <= k; i += 16) {
      step(i);
      step(i + 4);
      step(i + 8);
      step(i + 12);
    }
    for (; i < k; i += 4) {
      step(i);
    }

    vec_op::unroll_loop<int, 2>([&](int j) {
      const auto offset = col + 4 * j;
      const auto add = bias ? vreinterpretq_f32_u32(vshlq_n_u32(
                                  vmovl_u16(vld1_u16(bias + offset)), 16))
                            : vdupq_n_f32(0);
      vec_op::unroll_loop<int, Rows>([&](int r) {
        const auto a = acc[r / 2][2 * j];
        const auto b = acc[r / 2][2 * j + 1];
        auto sum = (r & 1) ? zip2_f32x4(a, b) : zip1_f32x4(a, b);
        if (bias) sum = vaddq_f32(sum, add);
        vst1_u16(output + r * n + offset,
                 vreinterpret_u16_bf16(vcvt_bf16_f32(sum)));
      });
    });
  }
}

}  // namespace cpu_micro_gemm
