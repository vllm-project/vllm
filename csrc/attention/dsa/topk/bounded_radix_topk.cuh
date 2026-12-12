// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Low-shared-memory (<48 KiB), single-CTA-per-row bounded radix TopK kernel
// for devices whose per-block opt-in shared memory is below 128 KiB (e.g.,
// SM120 workstation/consumer Blackwell, SM89 Ada, SM86 Ampere).
//
// Scans strictly [0, min(lengths[row], max_cols)) independent of row stride,
// requires no external workspace tensor, and uses only two global reads on
// non-adversarial rows by staging the threshold 11-bit bin in shared memory.

#ifndef BOUNDED_RADIX_TOPK_CUH_
#define BOUNDED_RADIX_TOPK_CUH_

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

#include "bounded_radix_topk.h"
#include "topk_histogram_4096.cuh"
#include "topk_histogram_4096_overflow.cuh"

namespace vllm {
namespace bounded_radix_topk {

using namespace vllm::topk_histogram_4096;

constexpr uint32_t kThreads = 1024;
constexpr uint32_t kNumWarps = kThreads / kWarpSize;  // 32
constexpr uint32_t kHistBins = 2048;
constexpr uint32_t kFinalBins = 1024;
constexpr uint32_t kMaxSmemCands = 4096;

struct BoundedRadixSmem {
  uint32_t hist[kHistBins];          //  8 KiB
  uint32_t cand_val[kMaxSmemCands];  // 16 KiB
  int32_t cand_idx[kMaxSmemCands];   // 16 KiB
  uint32_t warp_sum[kNumWarps];      // 128 B
  uint32_t selected_bin;
  uint32_t count_above;
  uint32_t out_pos;
  uint32_t cand_cnt;
  uint32_t eq_pos;
};

static_assert(sizeof(BoundedRadixSmem) <= 44 * 1024,
              "BoundedRadixSmem must fit comfortably within 48 KiB SMEM");

// Parallel descending suffix-sum over `NumBins` (1024 or 2048) bins using
// 1024 threads (1 or 2 bins/thread). Selects the unique highest bin whose
// suffix sum reaches or crosses `target_k`.
template <uint32_t NumBins>
__device__ __forceinline__ void find_radix_bin(BoundedRadixSmem* smem,
                                               uint32_t target_k, uint32_t tx) {
  static_assert(NumBins == 1024 || NumBins == 2048);
  constexpr uint32_t kBinsPerThread = NumBins / kThreads;

  uint32_t counts[kBinsPerThread];
  uint32_t local_sum = 0;
#pragma unroll
  for (uint32_t i = 0; i < kBinsPerThread; ++i) {
    counts[i] = smem->hist[tx * kBinsPerThread + i];
    local_sum += counts[i];
  }

  const uint32_t lane = tx % kWarpSize;
  const uint32_t warp = tx / kWarpSize;
  const uint32_t warp_inclusive = warp_inclusive_sum(lane, local_sum);
  if (lane == kWarpSize - 1) smem->warp_sum[warp] = warp_inclusive;
  __syncthreads();

  const uint32_t warp_total = smem->warp_sum[lane];
  uint32_t count_above =
      warp_reduce_sum_full(lane > warp ? warp_total : 0) +
      VLLM_SHFL_SYNC_WIDTH(warp_inclusive, kWarpSize - 1, kWarpSize) -
      warp_inclusive;

#pragma unroll
  for (int i = static_cast<int>(kBinsPerThread) - 1; i >= 0; --i) {
    const uint32_t count = counts[i];
    if (count_above < target_k && count_above + count >= target_k) {
      smem->selected_bin = tx * kBinsPerThread + static_cast<uint32_t>(i);
      smem->count_above = count_above;
    }
    count_above += count;
  }
  __syncthreads();
}

template <int TopK, uint32_t VecSize, typename InT>
__global__ void bounded_radix_topk_kernel(const InT* __restrict__ logits,
                                          const int32_t* __restrict__ lengths,
                                          int32_t* __restrict__ output,
                                          int64_t stride, uint32_t max_cols) {
  const uint32_t row = blockIdx.x;
  const uint32_t tx = threadIdx.x;

  const int32_t raw_len = lengths[row];
  const uint32_t non_neg_len =
      raw_len > 0 ? static_cast<uint32_t>(raw_len) : 0u;
  const uint32_t seq_len = non_neg_len < max_cols ? non_neg_len : max_cols;

  int32_t* row_output = output + static_cast<int64_t>(row) * TopK;
  if (seq_len <= static_cast<uint32_t>(TopK)) {
    for (uint32_t i = tx; i < static_cast<uint32_t>(TopK); i += kThreads) {
      row_output[i] = (i < seq_len) ? static_cast<int32_t>(i) : -1;
    }
    return;
  }

  const InT* row_input = logits + static_cast<int64_t>(row) * stride;

  __shared__ BoundedRadixSmem smem;

  // ---- Pass 1 (global read #1): 11-bit coarse histogram (bits 31..21) ----
  for (uint32_t i = tx; i < kHistBins; i += kThreads) smem.hist[i] = 0u;
  __syncthreads();

  scan_scores<kThreads, VecSize>(
      row_input, seq_len, [&](uint32_t /*idx*/, float score) {
        const uint32_t ord = convert_to_uint32_v2(score);
        atomicAdd(&smem.hist[ord >> 21], 1u);
      });
  __syncthreads();

  find_radix_bin<kHistBins>(&smem, static_cast<uint32_t>(TopK), tx);
  const uint32_t bin1 = smem.selected_bin;
  const uint32_t gt1 = smem.count_above;
  const uint32_t bin1_cnt = smem.hist[bin1];
  const uint32_t rem1 = static_cast<uint32_t>(TopK) - gt1;
  __syncthreads();

  // ---- Adversarial tie overflow (>4096 items in bin1): exact rescan ----
  if (bin1_cnt > kMaxSmemCands) {
    exact_topk_rescan<static_cast<uint32_t>(TopK), kThreads, VecSize, 1, 0,
                      InT>(row_input, row_output, seq_len, &smem, bin1 << 21,
                           rem1);
    return;
  }

  // ---- Fast path (global read #2): emit (> bin1) and stage (== bin1) ----
  for (uint32_t i = tx; i < kHistBins; i += kThreads) smem.hist[i] = 0u;
  if (tx == 0) {
    smem.out_pos = 0u;
    smem.cand_cnt = 0u;
  }
  __syncthreads();

  scan_scores<kThreads, VecSize>(
      row_input, seq_len, [&](uint32_t idx, float score) {
        const uint32_t ord = convert_to_uint32_v2(score);
        const uint32_t b1 = ord >> 21;
        if (b1 > bin1) {
          const uint32_t pos = atomicAdd(&smem.out_pos, 1u);
          row_output[pos] = static_cast<int32_t>(idx);
        } else if (b1 == bin1) {
          const uint32_t cpos = atomicAdd(&smem.cand_cnt, 1u);
          smem.cand_val[cpos] = ord;
          smem.cand_idx[cpos] = static_cast<int32_t>(idx);
          atomicAdd(&smem.hist[(ord >> 10) & 0x7FFu], 1u);
        }
      });
  __syncthreads();

  const uint32_t n_cand = smem.cand_cnt;

  // ---- Pass 2 (SMEM only): 11-bit middle radix (bits 20..10) ----
  find_radix_bin<kHistBins>(&smem, rem1, tx);
  const uint32_t bin2 = smem.selected_bin;
  const uint32_t gt2 = smem.count_above;
  const uint32_t rem2 = rem1 - gt2;
  __syncthreads();

  // ---- Pass 3 (SMEM only): 10-bit low radix (bits 9..0) ----
  smem.hist[tx] = 0u;  // kFinalBins == kThreads == 1024
  __syncthreads();

  for (uint32_t i = tx; i < n_cand; i += kThreads) {
    const uint32_t ord = smem.cand_val[i];
    const uint32_t b2 = (ord >> 10) & 0x7FFu;
    if (b2 > bin2) {
      const uint32_t pos = atomicAdd(&smem.out_pos, 1u);
      row_output[pos] = smem.cand_idx[i];
    } else if (b2 == bin2) {
      atomicAdd(&smem.hist[ord & 0x3FFu], 1u);
    }
  }
  __syncthreads();

  find_radix_bin<kFinalBins>(&smem, rem2, tx);
  const uint32_t bin3 = smem.selected_bin;
  const uint32_t gt3 = smem.count_above;
  const uint32_t eq_needed = rem2 - gt3;
  const uint32_t thresh = (bin1 << 21) | (bin2 << 10) | bin3;
  const uint32_t eq_base = static_cast<uint32_t>(TopK) - eq_needed;
  if (tx == 0) smem.eq_pos = 0u;
  __syncthreads();

  for (uint32_t i = tx; i < n_cand; i += kThreads) {
    const uint32_t ord = smem.cand_val[i];
    if (((ord >> 10) & 0x7FFu) == bin2) {
      if (ord > thresh) {
        const uint32_t pos = atomicAdd(&smem.out_pos, 1u);
        row_output[pos] = smem.cand_idx[i];
      } else if (ord == thresh) {
        const uint32_t slot = atomicAdd(&smem.eq_pos, 1u);
        if (slot < eq_needed) {
          row_output[eq_base + slot] = smem.cand_idx[i];
        }
      }
    }
  }
}

template <int TopK, typename InT>
void launch_bounded_radix_impl(const InT* input, const int32_t* lengths,
                               int32_t* output, int64_t num_rows,
                               int64_t stride, uint32_t max_cols,
                               cudaStream_t stream) {
  if (num_rows == 0) return;
  const auto base = reinterpret_cast<uintptr_t>(input);
  uint32_t vec_size = 1;
  if (stride % 4 == 0 && base % (4 * sizeof(InT)) == 0)
    vec_size = 4;
  else if (stride % 2 == 0 && base % (2 * sizeof(InT)) == 0)
    vec_size = 2;
  if (vec_size == 4) {
    bounded_radix_topk_kernel<TopK, 4, InT><<<num_rows, kThreads, 0, stream>>>(
        input, lengths, output, stride, max_cols);
  } else if (vec_size == 2) {
    bounded_radix_topk_kernel<TopK, 2, InT><<<num_rows, kThreads, 0, stream>>>(
        input, lengths, output, stride, max_cols);
  } else {
    bounded_radix_topk_kernel<TopK, 1, InT><<<num_rows, kThreads, 0, stream>>>(
        input, lengths, output, stride, max_cols);
  }
}

#define VLLM_DEFINE_BOUNDED_RADIX_TOPK(TOPK)                                 \
  namespace vllm::bounded_radix_topk {                                       \
  void launch_bounded_radix_topk_##TOPK(const float* input,                  \
                                        const int32_t* lengths,              \
                                        int32_t* output, int64_t num_rows,   \
                                        int64_t stride, uint32_t max_cols,   \
                                        cudaStream_t stream) {               \
    launch_bounded_radix_impl<TOPK, float>(input, lengths, output, num_rows, \
                                           stride, max_cols, stream);        \
  }                                                                          \
  void launch_bounded_radix_topk_##TOPK(const __nv_bfloat16* input,          \
                                        const int32_t* lengths,              \
                                        int32_t* output, int64_t num_rows,   \
                                        int64_t stride, uint32_t max_cols,   \
                                        cudaStream_t stream) {               \
    launch_bounded_radix_impl<TOPK, __nv_bfloat16>(                          \
        input, lengths, output, num_rows, stride, max_cols, stream);         \
  }                                                                          \
  }

}  // namespace bounded_radix_topk
}  // namespace vllm

#endif  // BOUNDED_RADIX_TOPK_CUH_
