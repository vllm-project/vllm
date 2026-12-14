/*
 * Adapted from https://github.com/NVIDIA/TensorRT-LLM/blob/v0.7.1/cpp/tensorrt_llm/kernels/mixtureOfExperts/moe_kernels.cu
 * Copyright (c) 2024, The vLLM team.
 * SPDX-FileCopyrightText: Copyright (c) 1993-2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include <type_traits>

#include <cuda_runtime.h>
#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>
#include <torch/headeronly/util/Exception.h>

#include "core/cuda_compat.h"
#include "../cub_helpers.h"
#include "torch_utils.h"

#ifndef USE_ROCM
    #include <cuda_bf16.h>
    #include <cuda_fp16.h>
#else
    #include <hip/hip_bf16.h>
    #include <hip/hip_fp16.h>
    typedef __hip_bfloat16 __nv_bfloat16;
    typedef __hip_bfloat162 __nv_bfloat162;
#endif

#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define MIN(a, b) ((a) < (b) ? (a) : (b))

namespace vllm {
namespace moe {

/// Aligned array type
template <
    typename T,
    /// Number of elements in the array
    int N,
    /// Alignment requirement in bytes
    int Alignment = sizeof(T) * N
>
struct alignas(Alignment) AlignedArray {
    T data[N];
};

template <typename T>
__device__ __forceinline__ float toFloat(T value) {
    if constexpr (std::is_same_v<T, float>) {
        return value;
    } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        return __bfloat162float(value);
    } else if constexpr (std::is_same_v<T, __half>) {
        return __half2float(value);
    }
}

// Scoring function enums
enum ScoringFunc {
  SCORING_SOFTMAX = 0, // apply softmax
  SCORING_SIGMOID = 1  // apply sigmoid
};

// ====================== Softmax things ===============================
// We have our own implementation of softmax here so we can support transposing the output
// in the softmax kernel when we extend this module to support expert-choice routing.
template <int TPB, typename InputType>
__launch_bounds__(TPB) __global__
    void moeSoftmax(const InputType* input, const bool* finished, float* output, const int num_cols,
        const int64_t input_row_stride)
{
    using BlockReduce = cub::BlockReduce<float, TPB>;
    __shared__ typename BlockReduce::TempStorage tmpStorage;

    __shared__ float normalizing_factor;
    __shared__ float float_max;

    const int64_t input_row_offset = static_cast<int64_t>(blockIdx.x) * input_row_stride;
    const int64_t output_row_offset = static_cast<int64_t>(blockIdx.x) * num_cols;

    float threadData(-FLT_MAX);

    // Don't touch finished rows.
    if ((finished != nullptr) && finished[blockIdx.x])
    {
        return;
    }

    for (int ii = threadIdx.x; ii < num_cols; ii += TPB)
    {
        const float val = toFloat(input[input_row_offset + ii]);
        threadData = max(val, threadData);
    }

    const float maxElem = BlockReduce(tmpStorage).Reduce(threadData, CubMaxOp());
    if (threadIdx.x == 0)
    {
        float_max = maxElem;
    }
    __syncthreads();

    threadData = 0;

    for (int ii = threadIdx.x; ii < num_cols; ii += TPB)
    {
        const float val = toFloat(input[input_row_offset + ii]);
        threadData += expf(val - float_max);
    }

    const auto Z = BlockReduce(tmpStorage).Reduce(threadData, CubAddOp());

    if (threadIdx.x == 0)
    {
        normalizing_factor = 1.f / Z;
    }
    __syncthreads();

    for (int ii = threadIdx.x; ii < num_cols; ii += TPB)
    {
        const float val = toFloat(input[input_row_offset + ii]);
        float softmax_val = expf(val - float_max) * normalizing_factor;
        // Clamp NaN/Inf to 0 to prevent duplicate expert IDs downstream.
        if (isnan(softmax_val) || isinf(softmax_val)) softmax_val = 0.f;
        output[output_row_offset + ii] = softmax_val;
    }
}

template <int TPB, typename InputType>
__launch_bounds__(TPB) __global__
    void moeSigmoid(const InputType* input, const bool* finished, float* output, const int num_cols,
        const int64_t input_row_stride)
{
    const int64_t input_row_offset = static_cast<int64_t>(blockIdx.x) * input_row_stride;
    const int64_t output_row_offset = static_cast<int64_t>(blockIdx.x) * num_cols;

    // Don't touch finished rows.
    if ((finished != nullptr) && finished[blockIdx.x])
    {
        return;
    }

    for (int ii = threadIdx.x; ii < num_cols; ii += TPB)
    {
        const float val = toFloat(input[input_row_offset + ii]);
        float sigmoid_val = 1.0f / (1.0f + __expf(-val));
        // Clamp NaN/Inf to 0 to prevent duplicate expert IDs downstream.
        if (isnan(sigmoid_val) || isinf(sigmoid_val)) sigmoid_val = 0.f;
        output[output_row_offset + ii] = sigmoid_val;
    }
}

template <int TPB, typename IndType>
__launch_bounds__(TPB) __global__ void moeTopK(
    const float* inputs_after_softmax,
    const bool* finished,
    float* output,
    IndType* indices,
    int* source_rows,
    const int num_experts,
    const int k,
    const int start_expert,
    const int end_expert,
    const bool renormalize,
    const float* bias,
    const double routed_scaling_factor,
    const bool* is_padding)
{

    using cub_kvp = cub::KeyValuePair<int, float>;
    using BlockReduce = cub::BlockReduce<cub_kvp, TPB>;
    __shared__ typename BlockReduce::TempStorage tmpStorage;

    cub_kvp thread_kvp;
    cub::ArgMax arg_max;

    const int num_rows = gridDim.x;
    const int block_row = blockIdx.x;

    const bool row_is_active = finished ? !finished[block_row] : true;
    const int64_t thread_read_offset = static_cast<int64_t>(blockIdx.x) * num_experts;
    float selected_sum = 0.f;
    for (int k_idx = 0; k_idx < k; ++k_idx)
    {
        thread_kvp.key = 0;
        thread_kvp.value = -1.f; // This is OK because inputs are probabilities

        cub_kvp inp_kvp;
        for (int expert = threadIdx.x; expert < num_experts; expert += TPB)
        {
            const int64_t idx = thread_read_offset + expert;
            inp_kvp.key = expert;

            // Apply correction bias if provided
            if (bias != nullptr) {
              inp_kvp.value = inputs_after_softmax[idx] + bias[expert];
            } else {
              inp_kvp.value = inputs_after_softmax[idx];
            }

            for (int prior_k = 0; prior_k < k_idx; ++prior_k)
            {
                const int prior_winning_expert = indices[k * block_row + prior_k];

                if (prior_winning_expert == expert)
                {
                    inp_kvp = thread_kvp;
                }
            }

            thread_kvp = arg_max(inp_kvp, thread_kvp);
        }

        const cub_kvp result_kvp = BlockReduce(tmpStorage).Reduce(thread_kvp, arg_max);
        if (threadIdx.x == 0)
        {
            // Ignore experts the node isn't responsible for with expert parallelism
            const int expert = result_kvp.key;
            const bool node_uses_expert = expert >= start_expert && expert < end_expert;
            const bool should_process_row = row_is_active && node_uses_expert;
            const bool is_pad_row = is_padding != nullptr && is_padding[block_row];

            const int idx = k * block_row + k_idx;
            // Return the unbiased scores for output weights
            output[idx] = inputs_after_softmax[thread_read_offset + expert];
            indices[idx] = is_pad_row ? static_cast<IndType>(-1)
                                       : (should_process_row ? (expert - start_expert) : num_experts);
            assert(is_pad_row || indices[idx] >= 0);
            source_rows[idx] = k_idx * num_rows + block_row;
            if (renormalize) {
                selected_sum += inputs_after_softmax[thread_read_offset + expert];
            }
        }
        __syncthreads();
    }

    // Apply renormalization and routed scaling factor to final weights.
    if (threadIdx.x == 0) {
        float scale = static_cast<float>(routed_scaling_factor);
        if (renormalize) {
            const float denom = selected_sum > 0.f ? selected_sum : 1.f;
            scale /= denom;
        }
        for (int k_idx = 0; k_idx < k; ++k_idx) {
            const int idx = k * block_row + k_idx;
            output[idx] = output[idx] * scale;
        }
    }
}

// ====================== TopK softmax things ===============================

/*
  A Top-K gating softmax written to exploit when the number of experts in the MoE layers
  are a small power of 2. This allows us to cleanly share the rows among the threads in
  a single warp and eliminate communication between warps (so no need to use shared mem).

  It fuses the softmax, max and argmax into a single kernel.

  Limitations:
  1) This implementation is optimized for when the number of experts is a small power of 2.
     Additionally it also supports when number of experts is multiple of 64 which is still
     faster than the computing softmax and topK separately (only tested on CUDA yet).
  2) This implementation assumes k is small, but will work for any k.
*/

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(USE_ROCM)
  #define VLLM_TOPK_HAS_WARP_REDUX 1
#else
  #define VLLM_TOPK_HAS_WARP_REDUX 0
#endif

template <int THREADS_PER_ROW, typename T>
__device__ __forceinline__ T rowGroupShflXor(uint32_t row_mask, T var, int lane_mask)
{
#ifndef USE_ROCM
    return __shfl_xor_sync(row_mask, var, lane_mask, THREADS_PER_ROW);
#else
    (void)row_mask;
    return VLLM_SHFL_XOR_SYNC_WIDTH(var, lane_mask, THREADS_PER_ROW);
#endif
}

#ifndef USE_ROCM
// The selections of one row that one warp or sub-warp group owns. Lane i holds selection i.
struct RowTopkSelection
{
    float score;        // Score of selection `lane`; 0 for lanes >= k.
    int expert;         // Expert of selection `lane`; 0 for lanes >= k.
    float selected_sum; // Sum of the k selected scores in selection order; the same on all lanes.
};

template <typename IndType>
__device__ __forceinline__ void writeTopkSelection(
    const RowTopkSelection& selection, float* output, IndType* indices, int* source_rows,
    const int thread_row, const int thread_group_idx, const int num_rows, const int k,
    const int ncols, const int start_expert, const int end_expert, const bool row_is_active,
    const bool renormalize, const double routed_scaling_factor, const bool* is_padding)
{
    if (thread_group_idx < k) {
        // Same weight arithmetic as the loop below: score * (routed_scaling_factor / renormalization sum).
        float scale = static_cast<float>(routed_scaling_factor);
        if (renormalize) {
            const float denom = selection.selected_sum > 0.f ? selection.selected_sum : 1.f;
            scale /= denom;
        }
        const bool node_uses_expert = selection.expert >= start_expert && selection.expert < end_expert;
        const bool should_process_row = row_is_active && node_uses_expert;
        const bool is_pad_row = is_padding != nullptr && is_padding[thread_row];
        // Lane i writes selection i, so the k results of the row are one coalesced store.
        const int idx = k * thread_row + thread_group_idx;
        output[idx] = selection.score * scale;
        indices[idx] = is_pad_row ? static_cast<IndType>(-1)
                                   : (should_process_row ? (selection.expert - start_expert) : ncols);
        source_rows[idx] = thread_group_idx * num_rows + thread_row;
    }
}

/*
  Register-resident top-k selection for a sub-warp row group (THREADS_PER_ROW < 32), without a
  correction bias. Packs (key, ~expert) into uint64_t so one 64-bit butterfly max per stage breaks
  ties in favor of the lowest expert with bitwise equivalence to the fallback loop. Only the lane
  owning the winning expert updates its keys via predicated unrolled scan (no dynamic indexing),
  and the caller writes the k outputs in one coalesced pass.
*/
template <int VPT, int ELTS_PER_LDG, int THREADS_PER_ROW>
__device__ __forceinline__ RowTopkSelection selectTopkSubWarp(
    const float (&scores)[VPT], const uint32_t row_mask, const int lane_in_row,
    const int first_col, const int k)
{
    static_assert(THREADS_PER_ROW >= 4 && THREADS_PER_ROW < 32,
                  "selectTopkSubWarp requires a sub-warp row group with at least 4 lanes");
    constexpr uint32_t kSelectedKey = 0u;
    constexpr int COLS_PER_GROUP_LDG = ELTS_PER_LDG * THREADS_PER_ROW;

    // A finite score >= +0 has bits <= 0x7f7fffff, so +1 cannot overflow and keeps +0 above kSelectedKey.
    uint32_t keys[VPT];
#pragma unroll
    for (int slot = 0; slot < VPT; ++slot) {
        keys[slot] = __float_as_uint(scores[slot]) + 1u;
    }

    uint32_t best_key;
    int best_slot;
    uint32_t best_expert;
    unsigned long long best_packed;
    const auto scan_lane = [&]() {
        best_key = keys[0];
        best_slot = 0;
#pragma unroll
        for (int slot = 1; slot < VPT; ++slot) {
            if (keys[slot] > best_key) {
                best_key = keys[slot];
                best_slot = slot;
            }
        }
        best_expert = first_col + (best_slot / ELTS_PER_LDG) * COLS_PER_GROUP_LDG + best_slot % ELTS_PER_LDG;
        best_packed = (static_cast<unsigned long long>(best_key) << 32) |
                      static_cast<unsigned long long>(0xffffffffu - best_expert);
    };
    scan_lane();

    RowTopkSelection result{0.f, 0, 0.f};
    for (int k_idx = 0; k_idx < k; ++k_idx) {
        unsigned long long max_packed = best_packed;
#pragma unroll
        for (int mask = THREADS_PER_ROW / 2; mask > 0; mask /= 2) {
            const unsigned long long other =
                __shfl_xor_sync(row_mask, max_packed, mask, THREADS_PER_ROW);
            max_packed = other > max_packed ? other : max_packed;
        }
        const uint32_t max_key = static_cast<uint32_t>(max_packed >> 32);
        const uint32_t expert = 0xffffffffu - static_cast<uint32_t>(max_packed);
        const float score = __uint_as_float(max_key - 1u);
        result.selected_sum += score;
        if (lane_in_row == k_idx) {
            result.score = score;
            result.expert = static_cast<int>(expert);
        }
        // Only the lane owning the winning expert clears its slot and rescans.
        if (k_idx + 1 < k && best_expert == expert) {
#pragma unroll
            for (int slot = 0; slot < VPT; ++slot) {
                keys[slot] = (slot == best_slot) ? kSelectedKey : keys[slot];
            }
            scan_lane();
        }
    }
    return result;
}
#endif

#if VLLM_TOPK_HAS_WARP_REDUX
/*
  Top-k selection for a row that one full warp owns, without a correction bias. The result is bitwise identical
  to the shuffle butterfly in topkGating: scores are >= +0 after the NaN/Inf clamp, so their bits order like the
  values, and ties go to the lowest expert. Each round is two redux.sync ops (max key, then min expert among the
  lanes that hold it), and only the lane that owned the winner rescans its slots. The selections stay in
  registers, so the caller writes the row once. Needs k <= WARP_SIZE_PARAM and all lanes of the warp active.
*/
template <int VPT, int ELTS_PER_LDG, int WARP_SIZE_PARAM>
__device__ __forceinline__ RowTopkSelection selectTopkFullWarp(
    const float (&scores)[VPT], const int lane, const int first_col, const int k)
{
    static_assert(WARP_SIZE_PARAM == 32, "redux.sync reduces a 32-lane warp");
    constexpr uint32_t kFullWarpMask = 0xffffffffu;
    constexpr uint32_t kSelectedKey = 0u;
    constexpr uint32_t kNoCandidate = 0xffffffffu;
    constexpr int COLS_PER_GROUP_LDG = ELTS_PER_LDG * WARP_SIZE_PARAM;

    // A finite score >= +0 has bits <= 0x7f7fffff, so the +1 cannot overflow and keeps a +0 score above
    // kSelectedKey.
    uint32_t keys[VPT];
#pragma unroll
    for (int slot = 0; slot < VPT; ++slot) {
        keys[slot] = __float_as_uint(scores[slot]) + 1u;
    }

    // Slots are scanned in increasing expert order and only a larger key replaces, so ties keep the lowest expert.
    uint32_t best_key;
    int best_slot;
    uint32_t best_expert;
    const auto scan_lane = [&]() {
        best_key = keys[0];
        best_slot = 0;
#pragma unroll
        for (int slot = 1; slot < VPT; ++slot) {
            if (keys[slot] > best_key) {
                best_key = keys[slot];
                best_slot = slot;
            }
        }
        best_expert = first_col + (best_slot / ELTS_PER_LDG) * COLS_PER_GROUP_LDG + best_slot % ELTS_PER_LDG;
    };
    scan_lane();

    RowTopkSelection result{0.f, 0, 0.f};
    for (int k_idx = 0; k_idx < k; ++k_idx) {
        const uint32_t max_key = __reduce_max_sync(kFullWarpMask, best_key);
        const uint32_t expert = __reduce_min_sync(kFullWarpMask, best_key == max_key ? best_expert : kNoCandidate);
        const float score = __uint_as_float(max_key - 1u);
        result.selected_sum += score;
        if (lane == k_idx) {
            result.score = score;
            result.expert = static_cast<int>(expert);
        }
        // Each expert belongs to one lane, so only the owner of the winner matches.
        if (k_idx + 1 < k && best_expert == expert) {
#pragma unroll
            for (int slot = 0; slot < VPT; ++slot) {
                keys[slot] = slot == best_slot ? kSelectedKey : keys[slot];
            }
            scan_lane();
        }
    }
    return result;
}
#endif

// PADDED rows have fewer than NUM_EXPERTS columns or a padded row stride: each thread loads its columns one at a
// time and the missing ones score -FLT_MAX, so they are never selected.
template <int VPT, int NUM_EXPERTS, int WARPS_PER_CTA, int BYTES_PER_LDG, int WARP_SIZE_PARAM, typename IndType,
          typename InputType = float, ScoringFunc SF, bool REGISTER_SELECT = false, bool PADDED = false>
__launch_bounds__(WARPS_PER_CTA* WARP_SIZE_PARAM) __global__
    void topkGating(const InputType* input, const bool* finished, float* output, const int num_rows, IndType* indices,
        int* source_rows, const int k, const int start_expert, const int end_expert, const bool renormalize,
        const float* bias, const double routed_scaling_factor, const bool* is_padding, const int num_cols,
        const int64_t row_stride)
{
    static_assert(std::is_same_v<InputType, float> || std::is_same_v<InputType, __nv_bfloat16> ||
                      std::is_same_v<InputType, __half>,
                  "InputType must be float, __nv_bfloat16, or __half");

    // We begin by enforcing compile time assertions and setting up compile time constants.
    static_assert(BYTES_PER_LDG == (BYTES_PER_LDG & -BYTES_PER_LDG), "BYTES_PER_LDG must be power of 2");
    static_assert(BYTES_PER_LDG <= 16, "BYTES_PER_LDG must be leq 16");

    // Number of bytes each thread pulls in per load
    static constexpr int ELTS_PER_LDG = BYTES_PER_LDG / sizeof(InputType);
    static constexpr int ELTS_PER_ROW = NUM_EXPERTS;
    static constexpr int THREADS_PER_ROW = ELTS_PER_ROW / VPT;
    static constexpr int LDG_PER_THREAD = VPT / ELTS_PER_LDG;

    if constexpr (std::is_same_v<InputType, __nv_bfloat16> || std::is_same_v<InputType, __half>) {
        static_assert(ELTS_PER_LDG == 1 || ELTS_PER_LDG % 2 == 0,
            "ELTS_PER_LDG must be 1 or even for 16-bit conversion");
    }

    // Restrictions based on previous section.
    static_assert(VPT % ELTS_PER_LDG == 0, "The elements per thread must be a multiple of the elements per ldg");
    static_assert(!PADDED || ELTS_PER_LDG == 1, "Padded rows are loaded one element at a time");
    static_assert(WARP_SIZE_PARAM % THREADS_PER_ROW == 0, "The threads per row must cleanly divide the threads per warp");
    static_assert(THREADS_PER_ROW == (THREADS_PER_ROW & -THREADS_PER_ROW), "THREADS_PER_ROW must be power of 2");
    static_assert(THREADS_PER_ROW <= WARP_SIZE_PARAM, "THREADS_PER_ROW can be at most warp size");

    // We have NUM_EXPERTS elements per row. We specialize for small #experts
    static constexpr int ELTS_PER_WARP = WARP_SIZE_PARAM * VPT;
    static constexpr int ROWS_PER_WARP = ELTS_PER_WARP / ELTS_PER_ROW;
    static constexpr int ROWS_PER_CTA = WARPS_PER_CTA * ROWS_PER_WARP;

    // Restrictions for previous section.
    static_assert(ELTS_PER_WARP % ELTS_PER_ROW == 0, "The elts per row must cleanly divide the total elt per warp");

    // ===================== From this point, we finally start computing run-time variables. ========================

    // Compute CTA and warp rows. We pack multiple rows into a single warp, and a block contains WARPS_PER_CTA warps.
    // This, each block processes a chunk of rows. We start by computing the start row for each block.
    const int cta_base_row = blockIdx.x * ROWS_PER_CTA;

    // Now, using the base row per thread block, we compute the base row per warp.
    const int warp_base_row = cta_base_row + threadIdx.y * ROWS_PER_WARP;

    // The threads in a warp are split into sub-groups that will work on a row.
    // We compute row offset for each thread sub-group
    const int thread_row_in_warp = threadIdx.x / THREADS_PER_ROW;
    const int thread_row = warp_base_row + thread_row_in_warp;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    // PDL permits early launch, but logits/metadata still depend on the producer.
    cudaGridDependencySynchronize();
    cudaTriggerProgrammaticLaunchCompletion();
#endif

    // Threads with indices out of bounds should early exit here.
    if (thread_row >= num_rows)
    {
        return;
    }
#ifndef USE_ROCM
    // Warp-uniform convergent mask of all surviving lanes in this warp (exact
    // union of active sub-warp row groups). Uniform across all active lanes so
    // SM90+ executes a single warp-wide SHFL.BFLY without per-mask peel loops,
    // while excluding out-of-bounds lanes on partial warps.
    const int active_rows = min(ROWS_PER_WARP, num_rows - warp_base_row);
    const uint32_t row_mask =
        (active_rows >= ROWS_PER_WARP)
            ? 0xffffffffu
            : ((1u << (active_rows * THREADS_PER_ROW)) - 1u);
#else
    const uint32_t row_mask = 0u;
#endif
    (void)row_mask;
    const bool row_is_active = finished ? !finished[thread_row] : true;

    // We finally start setting up the read pointers for each thread. First, each thread jumps to the start of the
    // row it will read.
    const int ncols = PADDED ? num_cols : NUM_EXPERTS;
    const InputType* thread_row_ptr = input + (PADDED ? thread_row * row_stride : thread_row * ELTS_PER_ROW);

    // Now, we compute the group each thread belong to in order to determine the first column to start loads.
    const int thread_group_idx = threadIdx.x % THREADS_PER_ROW;
    const int first_elt_read_by_thread = thread_group_idx * ELTS_PER_LDG;
    const InputType* thread_read_ptr = thread_row_ptr + first_elt_read_by_thread;

    // Finally, we pull in the data from global mem
    float row_chunk[VPT];

    if constexpr (PADDED) {
#pragma unroll
        for (int ii = 0; ii < VPT; ++ii) {
            const int col = first_elt_read_by_thread + ii * THREADS_PER_ROW;
            float val = -FLT_MAX;
            if (col < ncols) {
                if constexpr (std::is_same_v<InputType, float>) {
                    val = thread_row_ptr[col];
                } else if constexpr (std::is_same_v<InputType, __nv_bfloat16>) {
                    val = __bfloat162float(thread_row_ptr[col]);
                } else {
                    val = __half2float(thread_row_ptr[col]);
                }
            }
            row_chunk[ii] = val;
        }
    // NOTE(zhuhaoran): dispatch different input types loading, BF16/FP16 convert to float
    } else if constexpr (std::is_same_v<InputType, float>) {
        using VecType = AlignedArray<float, ELTS_PER_LDG>;
        VecType* row_chunk_vec_ptr = reinterpret_cast<VecType*>(&row_chunk);
        const VecType* vec_thread_read_ptr = reinterpret_cast<const VecType*>(thread_read_ptr);
#pragma unroll
        for (int ii = 0; ii < LDG_PER_THREAD; ++ii) {
            row_chunk_vec_ptr[ii] = vec_thread_read_ptr[ii * THREADS_PER_ROW];
        }
    } else if constexpr (std::is_same_v<InputType, __nv_bfloat16>) {
        if constexpr (ELTS_PER_LDG >= 2) {
            using VecType = AlignedArray<__nv_bfloat16, ELTS_PER_LDG>;
            float2* row_chunk_f2 = reinterpret_cast<float2*>(row_chunk);
            const VecType* vec_thread_read_ptr = reinterpret_cast<const VecType*>(thread_read_ptr);
#pragma unroll
            for (int ii = 0; ii < LDG_PER_THREAD; ++ii) {
                VecType vec = vec_thread_read_ptr[ii * THREADS_PER_ROW];
                int base_idx_f2 = ii * ELTS_PER_LDG / 2;
#pragma unroll
                for (int jj = 0; jj < ELTS_PER_LDG / 2; ++jj) {
                    row_chunk_f2[base_idx_f2 + jj] = __bfloat1622float2(
                        *reinterpret_cast<const __nv_bfloat162*>(vec.data + jj * 2)
                    );
                }
            }
        } else { // ELTS_PER_LDG == 1
#pragma unroll
            for (int ii = 0; ii < LDG_PER_THREAD; ++ii) {
                const __nv_bfloat16* scalar_ptr = thread_read_ptr + ii * THREADS_PER_ROW;
                row_chunk[ii] = __bfloat162float(*scalar_ptr);
            }
        }
    } else if constexpr (std::is_same_v<InputType, __half>) {
        if constexpr (ELTS_PER_LDG >= 2) {
            using VecType = AlignedArray<__half, ELTS_PER_LDG>;
            float2* row_chunk_f2 = reinterpret_cast<float2*>(row_chunk);
            const VecType* vec_thread_read_ptr = reinterpret_cast<const VecType*>(thread_read_ptr);
#pragma unroll
            for (int ii = 0; ii < LDG_PER_THREAD; ++ii) {
                VecType vec = vec_thread_read_ptr[ii * THREADS_PER_ROW];
                int base_idx_f2 = ii * ELTS_PER_LDG / 2;
#pragma unroll
                for (int jj = 0; jj < ELTS_PER_LDG / 2; ++jj) {
                    row_chunk_f2[base_idx_f2 + jj] = __half22float2(
                        *reinterpret_cast<const __half2*>(vec.data + jj * 2)
                    );
                }
            }
        } else { // ELTS_PER_LDG == 1
#pragma unroll
            for (int ii = 0; ii < LDG_PER_THREAD; ++ii) {
                const __half* scalar_ptr = thread_read_ptr + ii * THREADS_PER_ROW;
                row_chunk[ii] = __half2float(*scalar_ptr);
            }
        }
    }

    if constexpr (SF == SCORING_SOFTMAX) {
      // First, we perform a max reduce within the thread.
      float thread_max = row_chunk[0];
#pragma unroll
      for (int ii = 1; ii < VPT; ++ii) {
        thread_max = max(thread_max, row_chunk[ii]);
      }

// Now, we find the max within the thread group and distribute among the threads. We use a butterfly reduce.
#pragma unroll
      for (int mask = THREADS_PER_ROW / 2; mask > 0; mask /= 2)
      {
        thread_max = max(thread_max, rowGroupShflXor<THREADS_PER_ROW>(row_mask, thread_max, mask));
      }

      // From this point, thread max in all the threads have the max within the row.
      // Now, we subtract the max from each element in the thread and take the exp. We also compute the thread local sum.
      float row_sum = 0;
#pragma unroll
      for (int ii = 0; ii < VPT; ++ii)
      {
        row_chunk[ii] = expf(row_chunk[ii] - thread_max);
        row_sum += row_chunk[ii];
      }

// Now, we perform the sum reduce within each thread group. Similar to the max reduce, we use a bufferfly pattern.
#pragma unroll
      for (int mask = THREADS_PER_ROW / 2; mask > 0; mask /= 2)
      {
        row_sum += rowGroupShflXor<THREADS_PER_ROW>(row_mask, row_sum, mask);
      }

      // From this point, all threads have the max and the sum for their rows in the thread_max and thread_sum variables
      // respectively. Finally, we can scale the rows for the softmax. Technically, for top-k gating we don't need to
      // compute the entire softmax row. We can likely look at the maxes and only compute for the top-k values in the row.
      // However, this kernel will likely not be a bottle neck and it seems better to closer match torch and find the
      // argmax after computing the softmax.
      const float reciprocal_row_sum = 1.f / row_sum;

#pragma unroll
      for (int ii = 0; ii < VPT; ++ii)
      {
        row_chunk[ii] = row_chunk[ii] * reciprocal_row_sum;
      }
    } else if constexpr (SF == SCORING_SIGMOID) {
#pragma unroll
      for (int ii = 0; ii < VPT; ++ii)
      {
        row_chunk[ii] = 1.0f / (1.0f + __expf(-row_chunk[ii]));
      }
    }

    // Fix: clamp NaN/Inf values to 0 to prevent duplicate expert IDs.
    // NaN gating (from degenerate hidden states in CUDA graph padding) causes
    // softmax to produce all-NaN, which makes the argmax loop always pick
    // expert 0 for every top-k slot, producing duplicate expert IDs that
    // crash FlashInfer's three-step MoE sort.
    // With 0s, the argmax uses index tie-breaking to pick [0,1,2,...,k-1].
#pragma unroll
    for (int ii = 0; ii < VPT; ++ii) {
      if (isnan(row_chunk[ii]) || isinf(row_chunk[ii])) {
        row_chunk[ii] = 0.f;
      }
    }

#if VLLM_TOPK_HAS_WARP_REDUX
    // The launcher sets REGISTER_SELECT only for non-padded rows without a bias and with k <= THREADS_PER_ROW.
    if constexpr (REGISTER_SELECT && THREADS_PER_ROW == WARP_SIZE_PARAM) {
      static_assert(!PADDED, "REGISTER_SELECT requires non-padded rows");
      const RowTopkSelection selection = selectTopkFullWarp<VPT, ELTS_PER_LDG, WARP_SIZE_PARAM>(
          row_chunk, thread_group_idx, first_elt_read_by_thread, k);
      writeTopkSelection(selection, output, indices, source_rows, thread_row, thread_group_idx,
                         num_rows, k, ncols, start_expert, end_expert, row_is_active, renormalize,
                         routed_scaling_factor, is_padding);
      return;
    }
#endif

#ifndef USE_ROCM
    if constexpr (REGISTER_SELECT && !PADDED && THREADS_PER_ROW >= 4 && THREADS_PER_ROW < WARP_SIZE_PARAM) {
      const RowTopkSelection selection = selectTopkSubWarp<VPT, ELTS_PER_LDG, THREADS_PER_ROW>(
          row_chunk, row_mask, thread_group_idx, first_elt_read_by_thread, k);
      writeTopkSelection(selection, output, indices, source_rows, thread_row, thread_group_idx,
                         num_rows, k, ncols, start_expert, end_expert, row_is_active, renormalize,
                         routed_scaling_factor, is_padding);
      return;
    }
#endif

    static constexpr int COLS_PER_GROUP_LDG = ELTS_PER_LDG * THREADS_PER_ROW;

    // If bias is not null, use biased value for selection
    float row_chunk_for_choice[VPT];
    // Apply correction bias
    if (bias != nullptr) {
#pragma unroll
      for (int ldg = 0; ldg < LDG_PER_THREAD; ++ldg) {
#pragma unroll
        for (int ii = 0; ii < ELTS_PER_LDG; ++ii) {
          const int expert = first_elt_read_by_thread + ldg * COLS_PER_GROUP_LDG + ii;
          // A masked column must lose even to a negatively biased expert.
          float bias_val = expert < ncols ? bias[expert] : -FLT_MAX;
          row_chunk_for_choice[ldg * ELTS_PER_LDG + ii] = row_chunk[ldg * ELTS_PER_LDG + ii] + bias_val;
        }
      }
    } else {
#pragma unroll
      for (int ii = 0; ii < VPT; ++ii) {
        row_chunk_for_choice[ii] = row_chunk[ii];
      }
    }

    // Now, row_chunk contains the softmax / sigmoid of the row chunk. Now, I want to find the topk elements in each row, along
    // with the max index.
    int start_col = first_elt_read_by_thread;

    float selected_sum = 0.f;
    for (int k_idx = 0; k_idx < k; ++k_idx)
    {
        // First, each thread does the local argmax
        float max_val_for_choice = row_chunk_for_choice[0];
        float max_val = row_chunk[0];
        int expert = start_col;
#pragma unroll
        for (int ldg = 0, col = start_col; ldg < LDG_PER_THREAD; ++ldg, col += COLS_PER_GROUP_LDG)
        {
#pragma unroll
            for (int ii = 0; ii < ELTS_PER_LDG; ++ii)
            {
                float val_for_choice = row_chunk_for_choice[ldg * ELTS_PER_LDG + ii];
                float val = row_chunk[ldg * ELTS_PER_LDG + ii];

                // No check on the experts here since columns with the smallest index are processed first and only
                // updated if > (not >=)
                if (val_for_choice > max_val_for_choice)
                {
                    max_val_for_choice = val_for_choice;
                    max_val = val;
                    expert = col + ii;
                }
            }
        }

// Now, we perform the argmax reduce. We use the butterfly pattern so threads reach consensus about the max.
// This will be useful for K > 1 so that the threads can agree on "who" had the max value. That thread can
// then blank out their max with -inf and the warp can run more iterations...
#pragma unroll
        for (int mask = THREADS_PER_ROW / 2; mask > 0; mask /= 2)
        {
            float other_max_for_choice = rowGroupShflXor<THREADS_PER_ROW>(row_mask, max_val_for_choice, mask);
            float other_max = rowGroupShflXor<THREADS_PER_ROW>(row_mask, max_val, mask);
            int other_expert = rowGroupShflXor<THREADS_PER_ROW>(row_mask, expert, mask);

            // We want lower indices to "win" in every thread so we break ties this way
            if (other_max_for_choice > max_val_for_choice || (other_max_for_choice == max_val_for_choice && other_expert < expert))
            {
                max_val_for_choice = other_max_for_choice;
                max_val = other_max;
                expert = other_expert;
            }
        }

        // Write the max for this k iteration to global memory.
        if (thread_group_idx == 0)
        {
            // Add a guard to ignore experts not included by this node
            const bool node_uses_expert = expert >= start_expert && expert < end_expert;
            const bool should_process_row = row_is_active && node_uses_expert;
            const bool is_pad_row = is_padding != nullptr && is_padding[thread_row];

            // The lead thread from each sub-group will write out the final results to global memory. (This will be a
            // single) thread per row of the input/output matrices.
            const int idx = k * thread_row + k_idx;
            output[idx] = max_val;
            indices[idx] = is_pad_row ? static_cast<IndType>(-1)
                                       : (should_process_row ? (expert - start_expert) : ncols);
            source_rows[idx] = k_idx * num_rows + thread_row;
            if (renormalize) {
                selected_sum += max_val;
            }
        }

        // Finally, we clear the value in the thread with the current max if there is another iteration to run.
        if (k_idx + 1 < k)
        {
            const int ldg_group_for_expert = expert / COLS_PER_GROUP_LDG;
            const int thread_to_clear_in_group = (expert / ELTS_PER_LDG) % THREADS_PER_ROW;

            // Only the thread in the group which produced the max will reset the "winning" value to -inf.
            if (thread_group_idx == thread_to_clear_in_group)
            {
                const int offset_for_expert = expert % ELTS_PER_LDG;
                // Safe to set to any negative value since row_chunk values must be between 0 and 1.
                row_chunk_for_choice[ldg_group_for_expert * ELTS_PER_LDG + offset_for_expert] = -10000.f;
            }
        }
    }

    // Apply renormalization and routed scaling factor to final weights.
    if (thread_group_idx == 0) {
      float scale = static_cast<float>(routed_scaling_factor);
      if (renormalize) {
        const float denom = selected_sum > 0.f ? selected_sum : 1.f;
        scale /= denom;
      }
      for (int k_idx = 0; k_idx < k; ++k_idx) {
        const int idx = k * thread_row + k_idx;
        output[idx] = output[idx] * scale;
      }
    }
}

namespace detail
{
// Constructs some constants needed to partition the work across threads at compile time.
template <int EXPERTS, int BYTES_PER_LDG, int WARP_SIZE_PARAM, typename InputType>
struct TopkConstants
{
    static constexpr int ELTS_PER_LDG = BYTES_PER_LDG / sizeof(InputType);
    static_assert(EXPERTS / (ELTS_PER_LDG * WARP_SIZE_PARAM) == 0 || EXPERTS % (ELTS_PER_LDG * WARP_SIZE_PARAM) == 0, "");
    static constexpr int VECs_PER_THREAD = MAX(1, EXPERTS / (ELTS_PER_LDG * WARP_SIZE_PARAM));
    static constexpr int VPT = VECs_PER_THREAD * ELTS_PER_LDG;
    static constexpr int THREADS_PER_ROW = EXPERTS / VPT;
    static const int ROWS_PER_WARP = WARP_SIZE_PARAM / THREADS_PER_ROW;
};
} // namespace detail

template <int EXPERTS, int WARPS_PER_TB, int WARP_SIZE_PARAM, int MAX_BYTES_PER_LDG, typename IndType, typename InputType, ScoringFunc SF,
          bool PADDED = false>
void topkGatingLauncherHelper(const InputType* input, const bool* finished, float* output, IndType* indices,
    int* source_row, const int num_rows, const int k, const int start_expert, const int end_expert, const bool renormalize,
    const float* bias, const double routed_scaling_factor, cudaStream_t stream, const bool* is_padding,
    const int num_cols, const int64_t row_stride)
{
    static constexpr int BYTES_PER_LDG = MIN(MAX_BYTES_PER_LDG, sizeof(InputType) * EXPERTS);
    using Constants = detail::TopkConstants<EXPERTS, BYTES_PER_LDG, WARP_SIZE_PARAM, InputType>;
    static constexpr int VPT = Constants::VPT;
    static constexpr int ROWS_PER_WARP = Constants::ROWS_PER_WARP;
    const int num_warps = (num_rows + ROWS_PER_WARP - 1) / ROWS_PER_WARP;
    const int num_blocks = (num_warps + WARPS_PER_TB - 1) / WARPS_PER_TB;

    dim3 block_dim(WARP_SIZE_PARAM, WARPS_PER_TB);
#ifndef USE_ROCM
    // Pre-SM90 cannot use PDL, but the attribute still adds a programmatic edge to captured CUDA graphs.
    static const bool use_pdl = get_device_prop()->major >= 9;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(num_blocks);
    config.blockDim = block_dim;
    config.stream = stream;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    config.attrs = &attr;
    config.numAttrs = use_pdl ? 1 : 0;
    // A separate instantiation for register-resident top-k selection (full-warp redux.sync or sub-warp butterfly
    // with THREADS_PER_ROW >= 4) leaves the code generation of the existing loop (used with a bias,
    // k > THREADS_PER_ROW, tiny sub-warp rows, or masked rows) unchanged. Before SM80 the full-warp instantiation
    // runs the existing loop.
    auto kernel =
        topkGating<VPT, EXPERTS, WARPS_PER_TB, BYTES_PER_LDG, WARP_SIZE_PARAM, IndType, InputType, SF, false, PADDED>;
    if constexpr (!PADDED && Constants::THREADS_PER_ROW >= 4) {
        if (bias == nullptr && k <= Constants::THREADS_PER_ROW) {
            kernel = topkGating<VPT, EXPERTS, WARPS_PER_TB, BYTES_PER_LDG, WARP_SIZE_PARAM, IndType, InputType, SF,
                                true, false>;
        }
    }
    auto err = cudaLaunchKernelEx(
        &config,
        kernel,
        input, finished, output, num_rows, indices, source_row, k, start_expert,
        end_expert, renormalize, bias, routed_scaling_factor, is_padding, num_cols, row_stride);
    STD_TORCH_CHECK(err == cudaSuccess, "PDL topkGating launch failed: ", cudaGetErrorString(err));
#else
    topkGating<VPT, EXPERTS, WARPS_PER_TB, BYTES_PER_LDG, WARP_SIZE_PARAM, IndType, InputType, SF, false, PADDED><<<num_blocks, block_dim, 0, stream>>>(
        input, finished, output, num_rows, indices, source_row, k, start_expert, end_expert, renormalize, bias, routed_scaling_factor, is_padding,
        num_cols, row_stride);
#endif
}

#ifndef USE_ROCM
  #define LAUNCH_TOPK(NUM_EXPERTS, WARPS_PER_TB, MAX_BYTES)                   \
    static_assert(WARP_SIZE == 32,                                            \
                  "Unsupported warp size. Only 32 is supported for CUDA");    \
    topkGatingLauncherHelper<NUM_EXPERTS, WARPS_PER_TB, WARP_SIZE, MAX_BYTES, \
                             IndType, InputType, SF>(                         \
        gating_output, nullptr, topk_weights, topk_indices,                   \
        token_expert_indices, num_tokens, topk, 0, num_experts, renormalize,  \
        bias, routed_scaling_factor, stream, is_padding, num_experts,         \
        num_experts);
  // Masked rows: one element per load, real column count and row stride.
  #define LAUNCH_TOPK_PADDED(NUM_EXPERTS)                                     \
    topkGatingLauncherHelper<NUM_EXPERTS, WARPS_PER_TB, WARP_SIZE,            \
                             sizeof(InputType), IndType, InputType, SF,       \
                             true>(                                           \
        gating_output, nullptr, topk_weights, topk_indices,                   \
        token_expert_indices, num_tokens, topk, 0, num_experts, renormalize,  \
        bias, routed_scaling_factor, stream, is_padding, num_experts,         \
        input_row_stride);
#else
  #define LAUNCH_TOPK(NUM_EXPERTS, WARPS_PER_TB, MAX_BYTES)                    \
    if (WARP_SIZE == 64) {                                                     \
      topkGatingLauncherHelper<NUM_EXPERTS, WARPS_PER_TB, 64, MAX_BYTES,       \
                               IndType, InputType, SF>(                        \
          gating_output, nullptr, topk_weights, topk_indices,                  \
          token_expert_indices, num_tokens, topk, 0, num_experts, renormalize, \
          bias, routed_scaling_factor, stream, is_padding, num_experts,        \
          num_experts);                                                        \
    } else if (WARP_SIZE == 32) {                                              \
      topkGatingLauncherHelper<NUM_EXPERTS, WARPS_PER_TB, 32, MAX_BYTES,       \
                               IndType, InputType, SF>(                        \
          gating_output, nullptr, topk_weights, topk_indices,                  \
          token_expert_indices, num_tokens, topk, 0, num_experts, renormalize, \
          bias, routed_scaling_factor, stream, is_padding, num_experts,        \
          num_experts);                                                        \
    } else {                                                                   \
      assert(false &&                                                          \
             "Unsupported warp size. Only 32 and 64 are supported for ROCm");  \
    }
#endif

// The packed-row topkGating instantiation for num_experts, or 0 if none.
template <ScoringFunc SF>
inline int topkExactExperts(const int num_experts) {
#ifndef USE_ROCM
    for (const int experts : {1, 2, 4, 8, 16, 32, 64, 128, 192, 256, 320, 384, 448, 512, 576}) {
        if (experts == num_experts) {
            return experts;
        }
    }
    return SF == SCORING_SIGMOID && num_experts == 352 ? 352 : 0;
#else
    // Only the power-of-two sizes exist for ROCm's 64-lane warps.
    const bool is_pow_2 = num_experts > 0 && (num_experts & (num_experts - 1)) == 0;
    return is_pow_2 && num_experts <= 512 ? num_experts : 0;
#endif
}

// The masked topkGating instantiation for rows with no packed one (e.g.
// expert-pruned models, or Inductor padding a [M, 60] GEMM output to a stride
// of 64), or 0 if the unfused kernels must run.
inline int topkPaddedExperts(const int num_experts) {
#ifndef USE_ROCM
    for (const int experts : {16, 64, 128, 256, 384, 512}) {
        if (experts >= num_experts) {
            return experts;
        }
    }
#endif
    return 0;
}

template <ScoringFunc SF>
inline bool topkNeedsWorkspace(const int num_experts, const int64_t row_stride) {
    const bool exact = row_stride == num_experts && topkExactExperts<SF>(num_experts) != 0;
    return !exact && topkPaddedExperts(num_experts) == 0;
}

template <typename IndType, typename InputType, ScoringFunc SF>
void topkGatingKernelLauncher(
    const InputType* gating_output,
    float* topk_weights,
    IndType* topk_indices,
    int* token_expert_indices,
    float* workspace,
    const int num_tokens,
    const int num_experts,
    const int64_t input_row_stride,
    const int topk,
    const bool renormalize,
    const float* bias,
    const double routed_scaling_factor,
    cudaStream_t stream,
    const bool* is_padding) {
    static constexpr int WARPS_PER_TB = 4;
    static constexpr int BYTES_PER_LDG_POWER_OF_2 = 16;
#ifndef USE_ROCM
    // Non-power-of-two fast paths below are CUDA-only: ROCm uses 64-lane warps.
    // for bfloat16 dtype, we need 4 bytes loading to make sure num_experts
    // elements can be loaded by a warp
    static constexpr int BYTES_PER_LDG_MULTIPLE_64 =
    (std::is_same_v<InputType, __nv_bfloat16> || std::is_same_v<InputType, __half>) ? 4 : 8;
#endif
    switch (input_row_stride == num_experts ? topkExactExperts<SF>(num_experts) : 0) {
        case 1:
            LAUNCH_TOPK(1, WARPS_PER_TB, BYTES_PER_LDG_POWER_OF_2);
            return;
        case 2:
            LAUNCH_TOPK(2, WARPS_PER_TB, BYTES_PER_LDG_POWER_OF_2);
            return;
        case 4:
            LAUNCH_TOPK(4, WARPS_PER_TB, BYTES_PER_LDG_POWER_OF_2);
            return;
        case 8:
            LAUNCH_TOPK(8, WARPS_PER_TB, BYTES_PER_LDG_POWER_OF_2);
            return;
        case 16:
            LAUNCH_TOPK(16, WARPS_PER_TB, BYTES_PER_LDG_POWER_OF_2);
            return;
        case 32:
            LAUNCH_TOPK(32, WARPS_PER_TB, BYTES_PER_LDG_POWER_OF_2);
            return;
        case 64:
            LAUNCH_TOPK(64, WARPS_PER_TB, BYTES_PER_LDG_POWER_OF_2);
            return;
        case 128:
            LAUNCH_TOPK(128, WARPS_PER_TB, BYTES_PER_LDG_POWER_OF_2);
            return;
#ifndef USE_ROCM
        case 192:
            LAUNCH_TOPK(192, WARPS_PER_TB, BYTES_PER_LDG_MULTIPLE_64);
            return;
#endif
        case 256:
            LAUNCH_TOPK(256, WARPS_PER_TB, BYTES_PER_LDG_POWER_OF_2);
            return;
#ifndef USE_ROCM
        case 320:
            LAUNCH_TOPK(320, WARPS_PER_TB, BYTES_PER_LDG_MULTIPLE_64);
            return;
        case 352:
            if constexpr (SF == SCORING_SIGMOID) {
                // Eleven scalar loads per lane cover this 32-expert multiple.
                LAUNCH_TOPK(352, WARPS_PER_TB, sizeof(InputType));
                return;
            }
            break;
        case 384:
            LAUNCH_TOPK(384, WARPS_PER_TB, BYTES_PER_LDG_MULTIPLE_64);
            return;
        case 448:
            LAUNCH_TOPK(448, WARPS_PER_TB, BYTES_PER_LDG_MULTIPLE_64);
            return;
#endif
        case 512:
            LAUNCH_TOPK(512, WARPS_PER_TB, BYTES_PER_LDG_POWER_OF_2);
            return;
#ifndef USE_ROCM
        case 576:
            LAUNCH_TOPK(576, WARPS_PER_TB, BYTES_PER_LDG_MULTIPLE_64);
            return;
#endif
        default:
            break;
    }
#ifndef USE_ROCM
    switch (topkPaddedExperts(num_experts)) {
        case 16:
            LAUNCH_TOPK_PADDED(16);
            return;
        case 64:
            LAUNCH_TOPK_PADDED(64);
            return;
        case 128:
            LAUNCH_TOPK_PADDED(128);
            return;
        case 256:
            LAUNCH_TOPK_PADDED(256);
            return;
        case 384:
            LAUNCH_TOPK_PADDED(384);
            return;
        case 512:
            LAUNCH_TOPK_PADDED(512);
            return;
        default:
            break;
    }
#endif

    STD_TORCH_CHECK(workspace != nullptr,
        "workspace must be provided when no topkGating instantiation fits num_experts.");
    static constexpr int TPB = 256;
    if constexpr (SF == SCORING_SOFTMAX) {
      moeSoftmax<TPB, InputType><<<num_tokens, TPB, 0, stream>>>(
        gating_output, nullptr, workspace, num_experts, input_row_stride);
    } else if constexpr (SF == SCORING_SIGMOID) {
      moeSigmoid<TPB, InputType><<<num_tokens, TPB, 0, stream>>>(
        gating_output, nullptr, workspace, num_experts, input_row_stride);
    } else {
        STD_TORCH_CHECK(false, "Unsupported scoring func");
    }
    moeTopK<TPB><<<num_tokens, TPB, 0, stream>>>(
        workspace, nullptr, topk_weights, topk_indices, token_expert_indices,
        num_experts, topk, 0, num_experts, renormalize, bias, routed_scaling_factor, is_padding);
}

} // namespace moe
} // namespace vllm


template<typename ComputeType, vllm::moe::ScoringFunc SF>
void dispatch_topk_launch(
    torch::stable::Tensor& gating_output,
    torch::stable::Tensor& topk_weights,
    torch::stable::Tensor& topk_indices,
    torch::stable::Tensor& token_expert_indices,
    torch::stable::Tensor& softmax_workspace,
    int num_tokens, int num_experts, int topk, bool renormalize,
    std::optional<torch::stable::Tensor> bias,
    double routed_scaling_factor,
    cudaStream_t stream,
    std::optional<torch::stable::Tensor> is_padding)
 {
    const float* bias_ptr = nullptr;
    if (bias.has_value()) {
      const torch::stable::Tensor& bias_tensor = bias.value();
      STD_TORCH_CHECK(bias_tensor.scalar_type() == torch::headeronly::ScalarType::Float,
                      "bias tensor must be float32");
      STD_TORCH_CHECK(bias_tensor.dim() == 1, "bias tensor must be 1D");
      STD_TORCH_CHECK(bias_tensor.size(0) == num_experts,
                      "bias size mismatch, expected: ", num_experts);
      STD_TORCH_CHECK(bias_tensor.is_contiguous(), "bias tensor must be contiguous");
      bias_ptr = bias_tensor.const_data_ptr<float>();
    }

    const bool* is_padding_ptr = nullptr;
    if (is_padding.has_value()) {
      const torch::stable::Tensor& is_padding_tensor = is_padding.value();
      STD_TORCH_CHECK(is_padding_tensor.scalar_type() == torch::headeronly::ScalarType::Bool,
                      "is_padding tensor must be bool");
      STD_TORCH_CHECK(is_padding_tensor.dim() == 1, "is_padding tensor must be 1D");
      STD_TORCH_CHECK(is_padding_tensor.size(0) == num_tokens,
                      "is_padding size mismatch, expected: ", num_tokens);
      STD_TORCH_CHECK(is_padding_tensor.is_contiguous(), "is_padding tensor must be contiguous");
      is_padding_ptr = is_padding_tensor.const_data_ptr<bool>();
    }

    if (topk_indices.scalar_type() == torch::headeronly::ScalarType::Int) {
        vllm::moe::topkGatingKernelLauncher<int, ComputeType, SF>(
            reinterpret_cast<const ComputeType*>(gating_output.const_data_ptr()),
            topk_weights.mutable_data_ptr<float>(),
            topk_indices.mutable_data_ptr<int>(),
            token_expert_indices.mutable_data_ptr<int>(),
            softmax_workspace.mutable_data_ptr<float>(),
            num_tokens, num_experts, gating_output.stride(0), topk, renormalize,
            bias_ptr, routed_scaling_factor, stream, is_padding_ptr);
    } else if (topk_indices.scalar_type() == torch::headeronly::ScalarType::UInt32) {
        vllm::moe::topkGatingKernelLauncher<uint32_t, ComputeType, SF>(
            reinterpret_cast<const ComputeType*>(gating_output.const_data_ptr()),
            topk_weights.mutable_data_ptr<float>(),
            topk_indices.mutable_data_ptr<uint32_t>(),
            token_expert_indices.mutable_data_ptr<int>(),
            softmax_workspace.mutable_data_ptr<float>(),
            num_tokens, num_experts, gating_output.stride(0), topk, renormalize,
            bias_ptr, routed_scaling_factor, stream, is_padding_ptr);
    } else {
        STD_TORCH_CHECK(topk_indices.scalar_type() == torch::headeronly::ScalarType::Long);
        vllm::moe::topkGatingKernelLauncher<int64_t, ComputeType, SF>(
            reinterpret_cast<const ComputeType*>(gating_output.const_data_ptr()),
            topk_weights.mutable_data_ptr<float>(),
            topk_indices.mutable_data_ptr<int64_t>(),
            token_expert_indices.mutable_data_ptr<int>(),
            softmax_workspace.mutable_data_ptr<float>(),
            num_tokens, num_experts, gating_output.stride(0), topk, renormalize,
            bias_ptr, routed_scaling_factor, stream, is_padding_ptr);
    }
}

void topk_softmax(
    torch::stable::Tensor& topk_weights,                // [num_tokens, topk]
    torch::stable::Tensor& topk_indices,                // [num_tokens, topk]
    torch::stable::Tensor& token_expert_indices,        // [num_tokens, topk]
    torch::stable::Tensor& gating_output,               // [num_tokens, num_experts]
    bool renormalize,
    std::optional<torch::stable::Tensor> bias,
    std::optional<torch::stable::Tensor> is_padding)
{
    STD_TORCH_CHECK(gating_output.dim() == 2,
                    "gating_output must be a 2D tensor");
    const int num_experts = gating_output.size(-1);
    STD_TORCH_CHECK(num_experts == 1 || gating_output.stride(1) == 1,
                    "gating_output's last dimension must be contiguous");
    const auto num_tokens = gating_output.numel() / num_experts;
    const int topk = topk_weights.size(-1);

    const bool needs_workspace =
        vllm::moe::topkNeedsWorkspace<vllm::moe::SCORING_SOFTMAX>(num_experts, gating_output.stride(0));
    const int64_t workspace_size = needs_workspace ? num_tokens * num_experts : 0;

    torch::stable::accelerator::DeviceGuard guard(gating_output.get_device_index());
    const cudaStream_t stream =
        get_current_cuda_stream(gating_output.get_device_index());
    auto softmax_workspace = torch::stable::new_empty(
        gating_output, {workspace_size}, torch::headeronly::ScalarType::Float);

    if (gating_output.scalar_type() == torch::headeronly::ScalarType::Float) {
        dispatch_topk_launch<float, vllm::moe::SCORING_SOFTMAX>(gating_output, topk_weights, topk_indices,
            token_expert_indices, softmax_workspace, num_tokens, num_experts, topk, renormalize,
            bias, 1.0, stream, is_padding);
    } else if (gating_output.scalar_type() == torch::headeronly::ScalarType::Half) {
        dispatch_topk_launch<__half, vllm::moe::SCORING_SOFTMAX>(gating_output, topk_weights, topk_indices,
            token_expert_indices, softmax_workspace, num_tokens, num_experts, topk, renormalize,
            bias, 1.0, stream, is_padding);
    } else if (gating_output.scalar_type() == torch::headeronly::ScalarType::BFloat16) {
        dispatch_topk_launch<__nv_bfloat16, vllm::moe::SCORING_SOFTMAX>(gating_output, topk_weights, topk_indices,
            token_expert_indices, softmax_workspace, num_tokens, num_experts, topk, renormalize,
            bias, 1.0, stream, is_padding);
    } else {
        STD_TORCH_CHECK(false, "Unsupported gating_output data type: ", gating_output.scalar_type());
    }
}

void topk_sigmoid(
    torch::stable::Tensor& topk_weights,                // [num_tokens, topk]
    torch::stable::Tensor& topk_indices,                // [num_tokens, topk]
    torch::stable::Tensor& token_expert_indices,        // [num_tokens, topk]
    torch::stable::Tensor& gating_output,               // [num_tokens, num_experts]
    bool renormalize,
    std::optional<torch::stable::Tensor> bias,
    double routed_scaling_factor,
    std::optional<torch::stable::Tensor> is_padding)
{
    STD_TORCH_CHECK(gating_output.dim() == 2,
                    "gating_output must be a 2D tensor");
    const int num_experts = gating_output.size(-1);
    STD_TORCH_CHECK(num_experts == 1 || gating_output.stride(1) == 1,
                    "gating_output's last dimension must be contiguous");
    const auto num_tokens = gating_output.numel() / num_experts;
    const int topk = topk_weights.size(-1);

    const bool needs_workspace =
        vllm::moe::topkNeedsWorkspace<vllm::moe::SCORING_SIGMOID>(num_experts, gating_output.stride(0));
    const int64_t workspace_size = needs_workspace ? num_tokens * num_experts : 0;

    torch::stable::accelerator::DeviceGuard guard(gating_output.get_device_index());
    const cudaStream_t stream =
        get_current_cuda_stream(gating_output.get_device_index());
    auto workspace = torch::stable::new_empty(
        gating_output, {workspace_size}, torch::headeronly::ScalarType::Float);

    if (gating_output.scalar_type() == torch::headeronly::ScalarType::Float) {
        dispatch_topk_launch<float, vllm::moe::SCORING_SIGMOID>(gating_output, topk_weights, topk_indices,
            token_expert_indices, workspace, num_tokens, num_experts, topk, renormalize,
            bias, routed_scaling_factor, stream, is_padding);
    } else if (gating_output.scalar_type() == torch::headeronly::ScalarType::Half) {
        dispatch_topk_launch<__half, vllm::moe::SCORING_SIGMOID>(gating_output, topk_weights, topk_indices,
            token_expert_indices, workspace, num_tokens, num_experts, topk, renormalize,
            bias, routed_scaling_factor, stream, is_padding);
    } else if (gating_output.scalar_type() == torch::headeronly::ScalarType::BFloat16) {
        dispatch_topk_launch<__nv_bfloat16, vllm::moe::SCORING_SIGMOID>(gating_output, topk_weights, topk_indices,
            token_expert_indices, workspace, num_tokens, num_experts, topk, renormalize,
            bias, routed_scaling_factor, stream, is_padding);
    } else {
        STD_TORCH_CHECK(false, "Unsupported gating_output data type: ", gating_output.scalar_type());
    }
}
