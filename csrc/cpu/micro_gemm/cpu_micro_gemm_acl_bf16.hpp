// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "arm_compute/runtime/NEON/NEScheduler.h"
#include "common/memory_desc.hpp"
#include "cpu/micro_gemm/cpu_micro_gemm_neon.hpp"
#include "oneapi/dnnl/dnnl.hpp"
#include "src/cpu/kernels/assembly/arm_gemm.hpp"
#include "support/Bfloat16.h"

namespace cpu_micro_gemm {

inline int64_t acl_bf16_small_m_k_block(const dnnl::matmul::primitive_desc& pd,
                                        int64_t m, int64_t n, int64_t k) {
  // Target large-K projections and let ACL handle smaller K.
  if (m < 1 || m > 4 || n < 8 || n % 8 || k <= 4096 || k % 4 ||
      n > std::numeric_limits<unsigned int>::max() ||
      k > std::numeric_limits<unsigned int>::max() ||
      std::strcmp(pd.impl_info_str(), "gemm:acl") != 0) {
    return 0;
  }

  // The kernel borrows the two four-column panels of a BA4b4a pack.
  const auto weight_desc = pd.weights_desc();
  const auto& md = *weight_desc.get();
  if (md.ndims != 2 || md.data_type != dnnl_bf16 ||
      md.format_kind != dnnl_blocked || md.dims[0] != k || md.dims[1] != n ||
      md.padded_dims[0] != k || md.padded_dims[1] != n ||
      md.padded_offsets[0] || md.padded_offsets[1] || md.offset0 ||
      md.extra.flags) {
    return 0;
  }
  const auto& blocking = md.format_desc.blocking;
  if (blocking.strides[0] != 16 || blocking.strides[1] != 4 * k ||
      blocking.inner_nblks != 2 || blocking.inner_blks[0] != 4 ||
      blocking.inner_blks[1] != 4 || blocking.inner_idxs[0] != 1 ||
      blocking.inner_idxs[1] != 0) {
    return 0;
  }

  using BF16 = arm_compute::bfloat16;
  auto& scheduler = arm_compute::NEScheduler::get();
  arm_gemm::GemmConfig config;
  config.weight_format = arm_gemm::WeightFormat::OHWIo4i4;
  const arm_gemm::GemmArgs args(&scheduler.cpu_info(), m, n, k, 1, 1, 1, false,
                                {}, scheduler.num_threads(), true, false, false,
                                &config);
  auto kernel = arm_gemm::gemm<BF16, BF16, BF16>(args);
  if (!kernel) {
    return 0;
  }
  const auto selected = kernel->get_config();
  const int64_t k_block = selected.inner_block_size;
  if (selected.method != arm_gemm::GemmMethod::GEMM_INTERLEAVED ||
      selected.filter != "a64_ffinterleaved_bf16fp32_mmla_8x12" ||
      selected.weight_format != config.weight_format || k_block <= 0 ||
      k_block % 4 != 0) {
    return 0;
  }
  return k_block;
}

template <int RowPairs>
inline void acl_bf16_small_m_tile(const uint16_t* input,
                                  const uint16_t* weights, uint16_t* output,
                                  int64_t m, int64_t n, int64_t k,
                                  int64_t column, int64_t k_block) {
  constexpr int64_t columns = 8;
  float accumulators[2 * RowPairs * columns];
  for (int64_t start = 0; start < k; start += k_block) {
    float32x4_t sums[RowPairs][columns / 2];
    for (auto& row_pair : sums) {
      for (auto& sum : row_pair) {
        sum = vdupq_n_f32(0);
      }
    }

    const int64_t end = std::min(k, start + k_block);
    for (int64_t inner = start; inner < end; inner += 4) {
      bfloat16x8_t activations[RowPairs];
      for (int pair = 0; pair < RowPairs; ++pair) {
        activations[pair] = vreinterpretq_bf16_u16(
            vld1q_u16(input + inner * (2 * RowPairs) + pair * 8));
      }
      for (int pair_col = 0; pair_col < columns / 2; ++pair_col) {
        const auto* panel = weights + (column / 4 + pair_col / 2) * k * 4;
        const auto b = vreinterpretq_bf16_u16(
            vld1q_u16(panel + inner * 4 + (pair_col % 2) * 8));
        for (int pair = 0; pair < RowPairs; ++pair) {
          sums[pair][pair_col] =
              vbfmmlaq_f32(sums[pair][pair_col], activations[pair], b);
        }
      }
    }

    for (int pair = 0; pair < RowPairs; ++pair) {
      store_acc_rowpair(sums[pair][0], sums[pair][1], sums[pair][2],
                        sums[pair][3], accumulators + pair * 2 * columns,
                        columns, std::min<int64_t>(2, m - pair * 2));
    }
    for (int64_t row = 0; row < m; ++row) {
      for (int64_t offset = 0; offset < columns; offset += 4) {
        auto* dst = output + row * n + column + offset;
        auto value = vld1q_f32(accumulators + row * columns + offset);
        // ACL merges each K block back into the BF16 destination.
        if (start != 0) {
          const auto previous =
              vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vld1_u16(dst)), 16));
          value = vaddq_f32(value, previous);
        }
        vst1_u16(dst, vreinterpret_u16_bf16(vcvt_bf16_f32(value)));
      }
    }
  }
}

inline void acl_bf16_small_m(const void* a, const void* b, void* c, int64_t m,
                             int64_t n, int64_t k, int64_t k_block) {
  const auto* input = static_cast<const uint16_t*>(a);
  const auto* weights = static_cast<const uint16_t*>(b);
  auto* output = static_cast<uint16_t*>(c);
  const int64_t packed_rows = m <= 2 ? 2 : 4;
  thread_local std::vector<uint16_t> packed_input;
  if (packed_input.size() < static_cast<size_t>(packed_rows * k)) {
    packed_input.resize(packed_rows * k);
  }
  auto* packed = packed_input.data();
  for (int64_t inner = 0; inner < k; inner += 4) {
    for (int64_t row = 0; row < packed_rows; ++row) {
      const auto values =
          row < m ? vld1_u16(input + row * k + inner) : vdup_n_u16(0);
      vst1_u16(packed + inner * packed_rows + row * 4, values);
    }
  }

  const int threads = at::get_num_threads();
#pragma omp parallel for schedule(static) num_threads(threads) if (threads > 1)
  for (int64_t column = 0; column < n; column += 8) {
    if (packed_rows == 2) {
      acl_bf16_small_m_tile<1>(packed, weights, output, m, n, k, column,
                               k_block);
    } else {
      acl_bf16_small_m_tile<2>(packed, weights, output, m, n, k, column,
                               k_block);
    }
  }
}

}  // namespace cpu_micro_gemm
