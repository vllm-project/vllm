/*
 * Adapted from
 * https://github.com/NVIDIA/TensorRT-LLM/blob/v1.3.0rc2/cpp/tensorrt_llm/kernels/noAuxTcKernels.cu
 * Copyright (c) 2025, The vLLM team.
 * SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION &
 * AFFILIATES. All rights reserved. SPDX-License-Identifier: Apache-2.0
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
#include "moeTopKFuncs.cuh"

#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>

#include "torch_utils.h"

#include <cmath>
#include <cstdint>
#include <tuple>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda/std/limits>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
namespace cg = cooperative_groups;

namespace vllm {
namespace moe {

constexpr unsigned FULL_WARP_MASK = 0xffffffff;
static constexpr int WARP_SIZE = 32;
static constexpr int NumNemotronExperts = 512;
static constexpr int NumKimiK2Experts = 384;
static constexpr int NumDeepseekExperts = 256;
static constexpr int MaxSupportedExpertCount =
    std::max({NumNemotronExperts, NumKimiK2Experts, NumDeepseekExperts});
static constexpr int MaxNumExpertsUnit = 128;
static constexpr int NumTopGroupScores = 2;
static constexpr int DefaultMaxNumTopExperts = 8;
static constexpr int MaxSupportedTopExperts = 22;
static constexpr int MaxNumTopGroups = 4;
// The empirical value for small batch
static constexpr int PDLEnableTokens = 16;
namespace warp_topk {

template <int size, typename T>
__host__ __device__ constexpr T round_up_to_multiple_of(T len) {
  if (len == 0) {
    return 0;
  }
  return ((len - 1) / size + 1) * size;
}

template <typename T>
constexpr __host__ __device__ bool isPowerOf2(T v) {
  return (v && !(v & (v - 1)));
}

template <bool greater, typename T>
__forceinline__ __device__ bool is_better_than(T val, T baseline) {
  return (val > baseline && greater) || (val < baseline && !greater);
}

template <bool greater, typename T, typename idxT>
__forceinline__ __device__ bool is_better_than(T val, T baseline, idxT index,
                                               idxT baseline_index) {
  bool res = (val > baseline && greater) || (val < baseline && !greater);
  if (val == baseline) {
    res = (index < baseline_index && greater) ||
          (index < baseline_index && !greater);
  }
  return res;
}

template <int size, bool ascending, bool reverse, typename T, typename idxT,
          bool is_stable>
struct BitonicMerge {
  // input should be a bitonic sequence, and sort it to be a monotonic sequence
  __device__ static void merge(T* __restrict__ val_arr,
                               idxT* __restrict__ idx_arr) {
    static_assert(isPowerOf2(size));
    static_assert(size >= 2 * WARP_SIZE);
    constexpr int arr_len = size / WARP_SIZE;

    constexpr int stride = arr_len / 2;
    for (int i = 0; i < stride; ++i) {
      int const other_i = i + stride;
      T& val = val_arr[i];
      T& other_val = val_arr[other_i];
      bool is_better;
      if constexpr (is_stable) {
        is_better = is_better_than<ascending>(val, other_val, idx_arr[i],
                                              idx_arr[other_i]);
      } else {
        is_better = is_better_than<ascending>(val, other_val);
      }

      if (is_better) {
        T tmp = val;
        val = other_val;
        other_val = tmp;

        idxT tmp2 = idx_arr[i];
        idx_arr[i] = idx_arr[other_i];
        idx_arr[other_i] = tmp2;
      }
    }

    BitonicMerge<size / 2, ascending, reverse, T, idxT, is_stable>::merge(
        val_arr, idx_arr);
    BitonicMerge<size / 2, ascending, reverse, T, idxT, is_stable>::merge(
        val_arr + arr_len / 2, idx_arr + arr_len / 2);
  }
};

template <int size, bool ascending, typename T, typename idxT, bool is_stable>
struct BitonicSort {
  __device__ static void sort(T* __restrict__ val_arr,
                              idxT* __restrict__ idx_arr) {
    static_assert(isPowerOf2(size));
    static_assert(size >= 2 * WARP_SIZE);
    constexpr int arr_len = size / WARP_SIZE;

    BitonicSort<size / 2, true, T, idxT, is_stable>::sort(val_arr, idx_arr);
    BitonicSort<size / 2, false, T, idxT, is_stable>::sort(
        val_arr + arr_len / 2, idx_arr + arr_len / 2);
    BitonicMerge<size, ascending, ascending, T, idxT, is_stable>::merge(
        val_arr, idx_arr);
  }
};

template <bool ascending, typename T, typename idxT, bool is_stable>
struct BitonicSort<32, ascending, T, idxT, is_stable> {
  __device__ static void sort(T* __restrict__ val_arr,
                              idxT* __restrict__ idx_arr) {
    int const lane = threadIdx.x % WARP_SIZE;

    // ascending doesn't matter before merging since all we need is a bitonic
    // sequence
    for (int stage = 0; stage < 4; ++stage) {
      for (int stride = (1 << stage); stride > 0; stride /= 2) {
        bool reverse = (lane >> stage) & 2;
        bool is_second = lane & stride;

        T other = __shfl_xor_sync(FULL_WARP_MASK, *val_arr, stride);
        idxT other_idx = __shfl_xor_sync(FULL_WARP_MASK, *idx_arr, stride);

        bool is_better;
        if constexpr (is_stable) {
          if constexpr (ascending) {
            is_better = ((*val_arr > other) ||
                         ((*val_arr == other) && (*idx_arr < other_idx))) !=
                        (reverse != is_second);
          } else {
            is_better = ((*val_arr > other) ||
                         ((*val_arr == other) && (*idx_arr > other_idx))) !=
                        (reverse != is_second);
          }
        } else {
          is_better = (*val_arr != other &&
                       (*val_arr > other) != (reverse != is_second));
        }
        if (is_better) {
          *val_arr = other;
          *idx_arr = other_idx;
        }
      }
    }

    BitonicMerge<32, ascending, ascending, T, idxT, is_stable>::merge(val_arr,
                                                                      idx_arr);
  }
};

template <bool ascending, bool reverse, typename T, typename idxT,
          bool is_stable>
struct BitonicMerge<32, ascending, reverse, T, idxT, is_stable> {
  __device__ static void merge(T* __restrict__ val_arr,
                               idxT* __restrict__ idx_arr) {
    int const lane = threadIdx.x % WARP_SIZE;
    for (int stride = WARP_SIZE / 2; stride > 0; stride /= 2) {
      bool is_second = lane & stride;
      T& val = *val_arr;
      T other = __shfl_xor_sync(FULL_WARP_MASK, val, stride);
      idxT& idx = *idx_arr;
      idxT other_idx = __shfl_xor_sync(FULL_WARP_MASK, idx, stride);

      bool is_better;
      if constexpr (is_stable) {
        if constexpr (ascending) {
          is_better = ((*val_arr > other) ||
                       ((*val_arr == other) && (*idx_arr < other_idx))) ==
                      (reverse != is_second);  // for min
        } else {
          is_better = ((*val_arr > other) ||
                       ((*val_arr == other) && (*idx_arr > other_idx))) ==
                      (reverse != is_second);  // for max
        }
      } else {
        is_better =
            (val != other && ((val > other) == (ascending != is_second)));
      }

      if (is_better) {
        val = other;
        idx = other_idx;
      }
    }
  }
};

template <int capacity, bool greater, typename T, typename idxT, bool is_stable>
class WarpSort {
 public:
  __device__ WarpSort(idxT k, T dummy)
      : lane_(threadIdx.x % WARP_SIZE), k_(k), dummy_(dummy) {
    static_assert(capacity >= WARP_SIZE && isPowerOf2(capacity));

    for (int i = 0; i < max_arr_len_; ++i) {
      val_arr_[i] = dummy_;
      idx_arr_[i] = 0;
    }
  }

  // Accessors for per-lane selected value/index.
  // NOTE: For the common case `capacity == WARP_SIZE`, `max_arr_len_ == 1`
  // and callers should use `i == 0`.
  __device__ __forceinline__ idxT get_idx(int i = 0) const {
    return idx_arr_[i];
  }

  __device__ __forceinline__ T get_val(int i = 0) const { return val_arr_[i]; }

 protected:
  static constexpr int max_arr_len_ = capacity / WARP_SIZE;

  T val_arr_[max_arr_len_];
  idxT idx_arr_[max_arr_len_];

  int const lane_;
  idxT const k_;
  T const dummy_;

};  // end class WarpSort

template <int capacity, bool greater, typename T, typename idxT, bool is_stable>
class WarpSelect : public WarpSort<capacity, greater, T, idxT, is_stable> {
 public:
  __device__ WarpSelect(idxT k, T dummy)
      : WarpSort<capacity, greater, T, idxT, is_stable>(k, dummy),
        k_th_(dummy),
        k_th_idx_(0),
        k_th_lane_((k - 1) % WARP_SIZE) {
    extern __shared__ char smem_buf[];  // extern __shared__ T smem_buf[];

    int const num_of_warp = blockDim.x / WARP_SIZE;
    int const warp_id = threadIdx.x / WARP_SIZE;
    val_smem_ = reinterpret_cast<T*>(smem_buf);
    val_smem_ += warp_id * WARP_SIZE;
    idx_smem_ = reinterpret_cast<idxT*>(
        smem_buf +
        round_up_to_multiple_of<256>(num_of_warp * sizeof(T) * WARP_SIZE));
    idx_smem_ += warp_id * WARP_SIZE;
  }

  __device__ void add(T const* in, idxT start, idxT end) {
    idxT const end_for_fullwarp =
        round_up_to_multiple_of<WARP_SIZE>(end - start) + start;
    for (idxT i = start + lane_; i < end_for_fullwarp; i += WARP_SIZE) {
      T val = (i < end) ? in[i] : dummy_;
      add(val, i);
    }
  }

  __device__ void add(T val, idxT idx) {
    bool do_add;
    if constexpr (is_stable) {
      do_add = is_better_than<greater>(val, k_th_, idx, k_th_idx_);
    } else {
      do_add = is_better_than<greater>(val, k_th_);
    }

    uint32_t mask = __ballot_sync(FULL_WARP_MASK, do_add);
    if (mask == 0) {
      return;
    }

    int pos = smem_buf_len_ + __popc(mask & ((0x1u << lane_) - 1));
    if (do_add && pos < WARP_SIZE) {
      val_smem_[pos] = val;
      idx_smem_[pos] = idx;
      do_add = false;
    }
    smem_buf_len_ += __popc(mask);
    if (smem_buf_len_ >= WARP_SIZE) {
      __syncwarp();
      merge_buf_(val_smem_[lane_], idx_smem_[lane_]);
      smem_buf_len_ -= WARP_SIZE;
    }
    if (do_add) {
      pos -= WARP_SIZE;
      val_smem_[pos] = val;
      idx_smem_[pos] = idx;
    }
    __syncwarp();
  }

  __device__ void done() {
    if (smem_buf_len_) {
      T val = (lane_ < smem_buf_len_) ? val_smem_[lane_] : dummy_;
      idxT idx = (lane_ < smem_buf_len_) ? idx_smem_[lane_] : 0;
      merge_buf_(val, idx);
    }
  }

 private:
  __device__ void set_k_th_() {
    k_th_ = __shfl_sync(FULL_WARP_MASK, val_arr_[max_arr_len_ - 1], k_th_lane_);
    if constexpr (is_stable) {
      k_th_idx_ =
          __shfl_sync(FULL_WARP_MASK, idx_arr_[max_arr_len_ - 1], k_th_lane_);
    }
  }

  __device__ void merge_buf_(T val, idxT idx) {
    BitonicSort<WARP_SIZE, greater, T, idxT, is_stable>::sort(&val, &idx);

    T& old = val_arr_[max_arr_len_ - 1];

    bool is_better;
    if constexpr (is_stable) {
      is_better =
          is_better_than<greater>(val, old, idx, idx_arr_[max_arr_len_ - 1]);
    } else {
      is_better = is_better_than<greater>(val, old);
    }

    if (is_better) {
      old = val;
      idx_arr_[max_arr_len_ - 1] = idx;
    }

    BitonicMerge<capacity, greater, !greater, T, idxT, is_stable>::merge(
        val_arr_, idx_arr_);

    set_k_th_();
  }

  using WarpSort<capacity, greater, T, idxT, is_stable>::max_arr_len_;
  using WarpSort<capacity, greater, T, idxT, is_stable>::val_arr_;
  using WarpSort<capacity, greater, T, idxT, is_stable>::idx_arr_;
  using WarpSort<capacity, greater, T, idxT, is_stable>::lane_;
  using WarpSort<capacity, greater, T, idxT, is_stable>::k_;
  using WarpSort<capacity, greater, T, idxT, is_stable>::dummy_;

  T* val_smem_;
  idxT* idx_smem_;
  int smem_buf_len_ = 0;

  T k_th_;
  idxT k_th_idx_;
  int const k_th_lane_;
};  // end class WarpSelect
}  // namespace warp_topk

template <typename T_OUT, typename T_IN>
__device__ inline T_OUT cuda_cast(T_IN val) {
  return val;
}

template <>
__device__ inline float cuda_cast<float, __nv_bfloat16>(__nv_bfloat16 val) {
  return __bfloat162float(val);
}

template <typename T>
__device__ inline T neg_inf() {
  // cuda::std::numeric_limits<T>::infinity() returns `0` for [T=bf16 or fp16]
  // so we need to cast from fp32
  return cuda_cast<T, float>(-cuda::std::numeric_limits<float>::infinity());
}

template <typename T>
__device__ inline bool is_finite(const T val) {
#if (__CUDACC_VER_MAJOR__ * 10000 + __CUDACC_VER_MINOR__ * 100 >= 120800)
  return cuda::std::isfinite(val);
#else
  return isfinite(cuda_cast<float, T>(val));
#endif
}

// Scoring function enums
enum ScoringFunc {
  SCORING_NONE = 0,    // no activation function
  SCORING_SIGMOID = 1  // apply sigmoid
};

// Adapted from
// https://github.com/NVIDIA/TensorRT-LLM/blob/v1.3.0rc2/cpp/tensorrt_llm/kernels/noAuxTcKernels.cu
__device__ inline float sigmoid_accurate(float x) {
  return 0.5f * tanhf(0.5f * x) + 0.5f;
}

template <typename T>
__device__ inline T apply_sigmoid(T val) {
  float f = cuda_cast<float, T>(val);
  return cuda_cast<T, float>(sigmoid_accurate(f));
}

template <ScoringFunc SF, typename T>
__device__ inline T apply_scoring(T val) {
  if constexpr (SF == SCORING_NONE) {
    return val;
  } else if constexpr (SF == SCORING_SIGMOID) {
    return apply_sigmoid(val);
  } else {
    static_assert(SF == SCORING_NONE || SF == SCORING_SIGMOID,
                  "Unsupported ScoringFunc in apply_scoring");
    return val;
  }
}

template <typename T, typename BiasT, ScoringFunc SF>
__device__ void topk_with_k2(T* output, T const* input, BiasT const* bias,
                             cg::thread_block_tile<32> const& tile,
                             int32_t const lane_id,
                             int const num_experts_per_group) {
  // Get the top2 per thread
  T largest = neg_inf<T>();
  T second_largest = neg_inf<T>();

  if (num_experts_per_group > WARP_SIZE) {
    for (int i = lane_id; i < num_experts_per_group; i += WARP_SIZE) {
      T value = apply_scoring<SF>(input[i]);
      value = value + static_cast<T>(bias[i]);

      if (value > largest) {
        second_largest = largest;
        largest = value;
      } else if (value > second_largest) {
        second_largest = value;
      }
    }
  } else {
    for (int i = lane_id; i < num_experts_per_group; i += WARP_SIZE) {
      T value = apply_scoring<SF>(input[i]);
      value = value + static_cast<T>(bias[i]);
      largest = value;
    }
  }
  // Get the top2 warpwise
  T max1 = cg::reduce(tile, largest, cg::greater<T>());

  T max2 = max1;
  bool equal_to_max1 = (max1 == largest);

  int count_max1 = __popc(__ballot_sync(FULL_WARP_MASK, equal_to_max1));

  if (count_max1 == 1) {
    largest = (largest == max1) ? second_largest : largest;
    max2 = cg::reduce(tile, largest, cg::greater<T>());
  }

  if (lane_id == 0) {
    *output = max1 + max2;
  }
}

template <typename T, typename BiasT, typename IdxT, ScoringFunc SF>
__global__ void grouped_topk_fused_kernel(
    T* scores, float* topk_values, IdxT* topk_indices, BiasT const* bias,
    bool const* is_padding, int64_t const num_tokens, int64_t const num_experts,
    int64_t const n_group, int64_t const topk_group, int64_t const topk,
    bool renormalize, double routed_scaling_factor) {
  int32_t const token_id = static_cast<int32_t>(blockIdx.x);
  if (token_id >= num_tokens) {
    return;
  }

  int32_t const warp_id = threadIdx.x / WARP_SIZE;
  int32_t const lane_id = threadIdx.x % WARP_SIZE;

  int32_t const n_group_i32 = static_cast<int32_t>(n_group);
  int32_t const topk_group_i32 = static_cast<int32_t>(topk_group);
  int32_t const topk_i32 = static_cast<int32_t>(topk);
  int32_t const num_experts_i32 = static_cast<int32_t>(num_experts);

  int32_t const num_warps = blockDim.x / WARP_SIZE;
  if (warp_id >= n_group_i32 || num_warps < n_group_i32) {
    return;
  }

  int32_t const num_experts_per_group = num_experts_i32 / n_group_i32;

  T* scores_token = scores + static_cast<int64_t>(token_id) * num_experts;

  cg::thread_block block = cg::this_thread_block();
  cg::thread_block_tile<32> tile = cg::tiled_partition<32>(block);

  extern __shared__ char smem_buf[];
  // warpSelect internal staging buffer layout
  size_t const val_bytes =
      static_cast<size_t>(num_warps) * WARP_SIZE * sizeof(T);
  size_t const val_bytes_aligned =
      warp_topk::round_up_to_multiple_of<256>(val_bytes);
  size_t const idx_bytes =
      static_cast<size_t>(num_warps) * WARP_SIZE * sizeof(int32_t);
  size_t const internal_bytes = val_bytes_aligned + idx_bytes;

  // user-managed shared memory starts after warpSelect internal staging.
  uintptr_t ptr_u = reinterpret_cast<uintptr_t>(smem_buf + internal_bytes);
  ptr_u = (ptr_u + 15) & ~static_cast<uintptr_t>(15);  // align to 16B
  T* s_group_scores = reinterpret_cast<T*>(ptr_u);

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaGridDependencySynchronize();  // I think all prolog can be put before
                                    // acqbulk because it's ptr arithmetic
#endif

  // phase 1: per-group scan
  int32_t const group_offset = warp_id * num_experts_per_group;
  topk_with_k2<T, BiasT, SF>(s_group_scores + warp_id,
                             scores_token + group_offset, bias + group_offset,
                             tile, lane_id, num_experts_per_group);

  __syncthreads();

  // phase 2: warp0 selects groups + merges candidates to final topk
  if (warp_id != 0) {
    return;
  }

  topk_values += static_cast<int64_t>(token_id) * topk;
  topk_indices += static_cast<int64_t>(token_id) * topk;

  // select topk_group groups by group score
  warp_topk::WarpSelect</*capability*/ WARP_SIZE, /*greater*/ true, T, int32_t,
                        /* is_stable */ true>
      group_sel(static_cast<int32_t>(topk_group_i32), neg_inf<T>());

  // all lanes must participate in WarpSelect::add().
  T gscore = (lane_id < n_group_i32) ? s_group_scores[lane_id] : neg_inf<T>();
  group_sel.add(gscore, lane_id);
  group_sel.done();

  // proceed only if the k-th selected group score is not -inf
  bool proceed = false;
  if (topk_group_i32 > 0) {
    int const kth_lane = topk_group_i32 - 1;
    // broadcast the k-th selected group score to all lanes
    T kth_val = __shfl_sync(FULL_WARP_MASK, group_sel.get_val(0), kth_lane);
    proceed = (kth_val != neg_inf<T>());
  }

  if (!proceed) {
    for (int i = lane_id; i < topk_i32; i += WARP_SIZE) {
      topk_indices[i] =
          is_padding && is_padding[token_id] ? -1 : static_cast<IdxT>(i);
      topk_values[i] = is_padding && is_padding[token_id]
                           ? 0.0f
                           : 1.0f / static_cast<float>(topk_i32);
    }
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    cudaTriggerProgrammaticLaunchCompletion();
#endif
    return;
  }

  // merge per-group topk candidates for selected groups, then select topk
  warp_topk::WarpSelect</*capability*/ WARP_SIZE, /*greater*/ true, T, int32_t,
                        /* is_stable */ true>
      expert_sel(static_cast<int32_t>(topk_i32), neg_inf<T>());

  // selected group ids reside in lanes [0, topk_group)
  int32_t sel_gid_lane = (lane_id < topk_group_i32) ? group_sel.get_idx(0) : 0;

  // add candidates from selected groups to expert_sel
  for (int32_t g = 0; g < topk_group_i32; ++g) {
    int32_t gid = __shfl_sync(FULL_WARP_MASK, sel_gid_lane, g);
    int32_t const offset = gid * num_experts_per_group;
    int32_t const align_num_experts_per_group =
        warp_topk::round_up_to_multiple_of<WARP_SIZE>(num_experts_per_group);
    for (int32_t i = lane_id; i < align_num_experts_per_group; i += WARP_SIZE) {
      // all lanes must call `add()` the same number of times.
      T cand = neg_inf<T>();
      int32_t idx = 0;
      if (i < num_experts_per_group) {
        idx = offset + i;
        T input = scores_token[idx];
        if (is_finite(input)) {
          T score = apply_scoring<SF>(input);
          cand = score + static_cast<T>(bias[idx]);
        }
      }
      expert_sel.add(cand, idx);
    }
  }
  expert_sel.done();

  // compute unbiased routing weights + optional renorm.
  float lane_unbiased = 0.0f;
  IdxT lane_idx = 0;
  if (lane_id < topk_i32) {
    lane_idx = static_cast<IdxT>(expert_sel.get_idx(0));
    T in = scores_token[static_cast<int32_t>(lane_idx)];
    lane_unbiased = cuda_cast<float, T>(apply_scoring<SF>(in));
  }

  float topk_sum = 1e-20f;
  if (renormalize) {
    topk_sum += cg::reduce(tile, lane_unbiased, cg::plus<float>());
  }

  float scale = static_cast<float>(routed_scaling_factor);
  if (renormalize) {
    scale /= topk_sum;
  }

  if (lane_id < topk_i32) {
    topk_indices[lane_id] = is_padding && is_padding[token_id] ? -1 : lane_idx;
    topk_values[lane_id] =
        is_padding && is_padding[token_id] ? 0.0f : lane_unbiased * scale;
  }

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <typename T, typename BiasT, typename IdxT, ScoringFunc SF,
          int MaxNumExperts, bool UseGroups,
          int MaxNumTopExperts = DefaultMaxNumTopExperts>
__global__ void grouped_topk_fused_small_expert_count_kernel(
    T* scores, float* topkValues, IdxT* topkIndices, BiasT const* routingBias,
    bool const* is_padding, int64_t const numTokens, int64_t const numGroup,
    int64_t const topkGroup, int64_t const topk, int64_t const numExperts,
    int64_t const numExpertsPerGroup, bool const renormalize,
    double const routedScalingFactor) {
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaGridDependencySynchronize();
#endif
  // declare shared memory structure
  // number of experts is bounded by number of threads
  __shared__ float __attribute((aligned(128))) smemScoreSigmoid[MaxNumExperts];
  __shared__ float __attribute((aligned(128))) smemScoreBias[MaxNumExperts];
  // number of expert groups is bounded by number of warps
  int constexpr NumWarps = MaxNumExperts / WARP_SIZE;
  __shared__ float __attribute((aligned(128))) smemGroupScores[NumWarps];

  // needed for warp reduce
  auto block = cg::this_thread_block();
  auto warp = cg::tiled_partition<WARP_SIZE>(block);

  // for the final reduction of weight norm, only some lanes need to participate
  int32_t laneIdx = threadIdx.x % WARP_SIZE;
  int32_t warpIdx = __shfl_sync(0xffffffff, threadIdx.x / WARP_SIZE, 0);

  if constexpr (UseGroups) {
    if (warpIdx >= numGroup) {
      return;
    }
  }
  // note that for invalid scores, we simply use a negative value:
  // they work well even with the compacted format used in topK, and
  // sigmoid / bias activated scores cannot be negative
  const float invalidScoreFloat = float{-INFINITY};

  // load bias already; each warp represents one expert group
  auto threadExpert = threadIdx.x;
  bool expertSelected = threadExpert < numExperts;
  if constexpr (UseGroups) {
    threadExpert = warpIdx * numExpertsPerGroup + laneIdx;
    expertSelected = laneIdx < numExpertsPerGroup;
  }

  auto scoreIdx = int64_t{blockIdx.x} * int64_t{numExperts} + threadExpert;
  auto biasVal = expertSelected ? static_cast<float>(routingBias[threadExpert])
                                : invalidScoreFloat;
  topkValues += blockIdx.x * topk;
  topkIndices += blockIdx.x * topk;

  // get our assigned thread score; each warp represents one expert group
  float score =
      expertSelected ? static_cast<float>(scores[scoreIdx]) : invalidScoreFloat;
  auto scoreSigmoid = apply_scoring<SF>(score);
  // write the sigmoid score to shared for later use
  if (expertSelected) {
    smemScoreSigmoid[threadExpert] = scoreSigmoid;
  }

  // get the score with bias
  // note that with invalid values, because sigmoid is < 1 and bias is -1,
  // we must get a negative value, which is smaller than any valid value
  auto scoreBias = float{scoreSigmoid + float{biasVal}};

  if (expertSelected) {
    smemScoreBias[threadExpert] = scoreBias;
  }

  // registers for top group score reduction
  float topExpGroupScores[NumTopGroupScores];
  [[maybe_unused]] int32_t topExpGroupIdx[NumTopGroupScores];
  float topGroups[MaxNumTopGroups];  // bound of numGroup
  int32_t topGroupIdx[MaxNumTopGroups];
  float expertScoreGroup[MaxNumTopGroups];
  int32_t expertIdxGroup[MaxNumTopGroups];
  float topScores[MaxNumTopExperts];  // bound of topk
  int32_t topExperts[MaxNumTopExperts];

  if constexpr (UseGroups) {
    reduce_topk::reduceTopK(warp, topExpGroupScores, topExpGroupIdx, scoreBias,
                            threadExpert,
                            /* minValue */ invalidScoreFloat);

    // get the final group score and write it to shared
    if (warp.thread_rank() == 0) {
      auto groupScore = topExpGroupScores[0] + topExpGroupScores[1];
      smemGroupScores[warpIdx] = groupScore;
    }
  }

  // make group scores available to all warps
  __syncthreads();

  if constexpr (UseGroups) {
    if (warpIdx == 0) {
      // a single warp performs the selection of top groups, and goes on to
      // select the final experts
      float groupScore =
          laneIdx < numGroup ? smemGroupScores[laneIdx] : invalidScoreFloat;

      reduce_topk::reduceTopK(warp, topGroups, topGroupIdx, groupScore, laneIdx,
                              /* minValue */ invalidScoreFloat);
      // final expert selection: get relevant indexes and scores from shared
#pragma unroll
      for (int ii = 0; ii < MaxNumTopGroups; ++ii) {  // bound of numGroup
        auto groupIdx = topGroupIdx[ii];
        expertIdxGroup[ii] = groupIdx * numExpertsPerGroup + laneIdx;

        expertScoreGroup[ii] = (ii < topkGroup) && expertSelected
                                   ? smemScoreBias[expertIdxGroup[ii]]
                                   : invalidScoreFloat;
      }

      reduce_topk::reduceTopK(warp, topScores, topExperts, expertScoreGroup,
                              expertIdxGroup, /* minValue */ invalidScoreFloat,
                              topk);
    }
  } else if constexpr (MaxNumExperts > MaxNumExpertsUnit) {
    // without groups, and the expert number is larger than MaxNumExpertsUnit,
    // we need to use multiple warps to calculate the intermediate topk results

    int constexpr NumExpertWarps = (MaxNumExperts - 1) / MaxNumExpertsUnit + 1;
    int constexpr NumInterTopK = NumExpertWarps * MaxNumTopExperts;
    __shared__ float
        __attribute((aligned(128))) smemInterTopScores[NumInterTopK];
    __shared__ int32_t
        __attribute((aligned(128))) smemInterTopExperts[NumInterTopK];
    if (warpIdx < NumExpertWarps) {
      int offset = warpIdx * WARP_SIZE * MaxNumTopGroups;
#pragma unroll
      for (int ii = 0; ii < MaxNumTopGroups; ++ii) {
        auto expertIdx = ii * WARP_SIZE + laneIdx;
        expertIdxGroup[ii] = offset + expertIdx;
        expertScoreGroup[ii] = offset + expertIdx < numExperts
                                   ? smemScoreBias[offset + expertIdx]
                                   : invalidScoreFloat;
      }
      reduce_topk::reduceTopK(warp, topScores, topExperts, expertScoreGroup,
                              expertIdxGroup,
                              /* minValue */ invalidScoreFloat, topk);

      if (laneIdx < topk) {
        smemInterTopScores[warpIdx * MaxNumTopExperts + laneIdx] =
            topScores[laneIdx];
        smemInterTopExperts[warpIdx * MaxNumTopExperts + laneIdx] =
            topExperts[laneIdx];
      } else if (laneIdx >= topk && laneIdx < MaxNumTopExperts) {
        smemInterTopScores[warpIdx * MaxNumTopExperts + laneIdx] =
            invalidScoreFloat;
        smemInterTopExperts[warpIdx * MaxNumTopExperts + laneIdx] =
            MaxNumExperts - 1;
      }
    }
    __syncthreads();
    if (warpIdx == 0) {
      int constexpr NumInterTopKPerThread = (NumInterTopK - 1) / WARP_SIZE + 1;
      float intermediateScore[NumInterTopKPerThread];
      int32_t intermediateExpert[NumInterTopKPerThread];
      for (int i = laneIdx; i < NumInterTopKPerThread * WARP_SIZE;
           i += WARP_SIZE) {
        int ii = i / WARP_SIZE;
        if (i < NumInterTopK) {
          intermediateScore[ii] = smemInterTopScores[i];
          intermediateExpert[ii] = smemInterTopExperts[i];
        } else {
          intermediateScore[ii] = invalidScoreFloat;
          intermediateExpert[ii] = MaxNumExperts - 1;
        }
      }
      reduce_topk::reduceTopK(warp, topScores, topExperts, intermediateScore,
                              intermediateExpert,
                              /* minValue */ invalidScoreFloat, topk);
    }
  } else {
    // without groups, and the expert number is smaller than MaxNumExpertsUnit
    // each thread just takes `MaxNumTopGroups` experts
    if (warpIdx == 0) {
#pragma unroll
      for (int ii = 0; ii < MaxNumTopGroups; ++ii) {
        auto expertIdx = ii * WARP_SIZE + laneIdx;
        expertIdxGroup[ii] = expertIdx;
        expertScoreGroup[ii] = expertIdx < numExperts ? smemScoreBias[expertIdx]
                                                      : invalidScoreFloat;
      }
      reduce_topk::reduceTopK(warp, topScores, topExperts, expertScoreGroup,
                              expertIdxGroup,
                              /* minValue */ invalidScoreFloat, topk);
    }
  }

  if (warpIdx == 0) {
    // determine our lane's expert index and write to output
    int32_t expertIdx =
        laneIdx < topk ? topExperts[laneIdx] : MaxNumExperts - 1;
    float scoreNorm = laneIdx < topk ? smemScoreSigmoid[expertIdx] : 0.F;
    float finalScore = static_cast<float>(scoreNorm * routedScalingFactor);
    // norm the value
    if (renormalize) {
      auto redNorm = cg::reduce(warp, scoreNorm, cg::plus<float>{});
      finalScore /= (redNorm + 1e-20);
    }
    // store the topk scores and experts to output
    if (laneIdx < topk) {
      topkValues[laneIdx] =
          is_padding && is_padding[blockIdx.x] ? 0.0f : finalScore;
      topkIndices[laneIdx] =
          is_padding && is_padding[blockIdx.x] ? -1 : expertIdx;
    }
  }

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// Adapted from
// https://github.com/flashinfer-ai/flashinfer/blob/06400d062a2d51564bbe781f6f811d0b75ca593e/include/flashinfer/trtllm/fused_moe/RoutingKernelTopK.cuh
namespace single_group_topk {
namespace detail {

static constexpr int BlockDim = 256;
static constexpr uint32_t FullWarpMask = 0xffffffffU;
static constexpr float InvalidScore = -INFINITY;

// TopK-only tuning: use wider workers and keep these tiers on the block path.
template <int MaxNumExperts, int MaxNumTopExperts>
static constexpr bool UseTunedBlockPath =
    MaxNumTopExperts == 16 && (MaxNumExperts == 896 || MaxNumExperts == 1024);

template <typename T, typename BiasT, ScoringFunc SF>
__device__ __forceinline__ void preprocess_score(T input, BiasT correction_bias,
                                                 float& unbiased_score,
                                                 float& selection_score) {
  unbiased_score = 0.0F;
  selection_score = InvalidScore;
  float const input_float = cuda_cast<float, T>(input);
  float const bias = cuda_cast<float, BiasT>(correction_bias);
  if (!is_finite(input_float) || !is_finite(bias)) {
    return;
  }

  float const unbiased = apply_scoring<SF>(input_float);
  float const biased = unbiased + bias;
  if constexpr (SF == SCORING_NONE) {
    if (!is_finite(biased)) {
      return;
    }
  }
  unbiased_score = unbiased;
  selection_score = biased == 0.0F ? 0.0F : biased;
}

template <typename IdxT>
__device__ __forceinline__ void write_outputs(
    cg::thread_block_tile<WARP_SIZE> const& warp, float lane_selection_score,
    float lane_unbiased, int32_t lane_expert, int32_t lane, int32_t token,
    int32_t topk, float* topk_values, IdxT* topk_indices, bool renormalize,
    float routed_scaling_factor, bool const* is_padding) {
  bool const padded = is_padding && is_padding[token];
  bool const finite_selection =
      lane < topk && lane_selection_score != InvalidScore;
  lane_unbiased = finite_selection ? lane_unbiased : 0.0F;
  unsigned const finite_mask = __ballot_sync(FullWarpMask, finite_selection);
  float const sum = cg::reduce(warp, lane_unbiased, cg::plus<float>{});

  if (lane < topk) {
    float output = 0.0F;
    if (finite_mask == 0) {
      if (renormalize) {
        output = 1.0F / static_cast<float>(topk);
      }
    } else if (finite_selection) {
      float scale = routed_scaling_factor;
      if (renormalize) {
        scale /= sum + 1e-20F;
      }
      output = lane_unbiased * scale;
    }

    int64_t const output_index = int64_t{token} * topk + lane;
    topk_values[output_index] = padded ? 0.0F : output;
    topk_indices[output_index] = static_cast<IdxT>(padded ? -1 : lane_expert);
  }
}

template <typename T, typename BiasT, typename IdxT, ScoringFunc SF,
          int MaxNumExperts, int MaxNumTopExperts>
__global__ void __launch_bounds__(BlockDim)
    single_group_topk_block_kernel(T const* scores, float* topk_values,
                                   IdxT* topk_indices, BiasT const* bias,
                                   bool const* is_padding, int64_t num_experts,
                                   int64_t topk, bool renormalize,
                                   float routed_scaling_factor,
                                   bool enable_pdl) {
  static constexpr int NumChunks = (MaxNumExperts + WARP_SIZE - 1) / WARP_SIZE;
  static constexpr int WorkerValuesPerLane =
      UseTunedBlockPath<MaxNumExperts, MaxNumTopExperts> ? 8 : 4;
  static constexpr int ExpertsPerWorkerWarp = WorkerValuesPerLane * WARP_SIZE;
  using LaneOwnedRange =
      reduce_topk::HighExpertLaneOwnedTopKRange<MaxNumExperts,
                                                MaxNumTopExperts>;
  static constexpr int NumWorkerWarps =
      (MaxNumExperts + ExpertsPerWorkerWarp - 1) / ExpertsPerWorkerWarp;
  static constexpr int NumIntermediate = NumWorkerWarps * MaxNumTopExperts;
  static constexpr int MergeValuesPerLane =
      (NumIntermediate + WARP_SIZE - 1) / WARP_SIZE;
  static constexpr bool LaneOwnedResourcesFit =
      NumWorkerWarps <= BlockDim / WARP_SIZE && MergeValuesPerLane <= 64;
  static constexpr bool UseHierarchicalLaneTopK =
      LaneOwnedRange::kEnabled && LaneOwnedResourcesFit;

  static_assert(NumChunks <= 64);
  static_assert(MaxNumTopExperts <= WARP_SIZE);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  if (enable_pdl) {
    cudaGridDependencySynchronize();
  }
#endif

  __shared__ float __attribute((aligned(128))) biased_scores[MaxNumExperts];
  __shared__ float __attribute((aligned(128))) unbiased_scores[MaxNumExperts];

  int32_t const token = static_cast<int32_t>(blockIdx.x);
  int32_t const lane = static_cast<int32_t>(threadIdx.x) % WARP_SIZE;
  int32_t const warp_id = static_cast<int32_t>(threadIdx.x) / WARP_SIZE;
  int32_t const num_experts_i32 = static_cast<int32_t>(num_experts);
  int32_t const topk_i32 = static_cast<int32_t>(topk);
  T const* token_scores = scores + int64_t{token} * num_experts;

  for (int32_t expert = static_cast<int32_t>(threadIdx.x);
       expert < num_experts_i32; expert += BlockDim) {
    preprocess_score<T, BiasT, SF>(token_scores[expert], bias[expert],
                                   unbiased_scores[expert],
                                   biased_scores[expert]);
  }
  __syncthreads();

  auto warp = cg::tiled_partition<WARP_SIZE>(cg::this_thread_block());

  if constexpr (UseHierarchicalLaneTopK) {
    __shared__ float
        __attribute((aligned(128))) intermediate_scores[NumIntermediate];
    __shared__ int32_t
        __attribute((aligned(128))) intermediate_indices[NumIntermediate];

    if (warp_id < NumWorkerWarps) {
      float local_scores[WorkerValuesPerLane];
      int32_t local_indices[WorkerValuesPerLane];
#pragma unroll
      for (int index = 0; index < WorkerValuesPerLane; ++index) {
        int32_t const expert =
            warp_id * ExpertsPerWorkerWarp + index * WARP_SIZE + lane;
        local_scores[index] =
            expert < num_experts_i32 ? biased_scores[expert] : InvalidScore;
        local_indices[index] = expert;
      }

      float lane_score;
      int32_t lane_expert;
      reduce_topk::reduceTopKForLane<MaxNumTopExperts>(
          warp, lane_score, lane_expert, local_scores, local_indices,
          InvalidScore, lane);
      if (lane < MaxNumTopExperts) {
        int32_t const intermediate = warp_id * MaxNumTopExperts + lane;
        bool const active = lane < topk_i32;
        intermediate_scores[intermediate] = active ? lane_score : InvalidScore;
        intermediate_indices[intermediate] =
            active ? lane_expert : MaxNumExperts;
      }
    }
    __syncthreads();

    if (warp_id != 0) {
      return;
    }

    float merge_scores[MergeValuesPerLane];
    int32_t merge_indices[MergeValuesPerLane];
#pragma unroll
    for (int index = 0; index < MergeValuesPerLane; ++index) {
      int32_t const intermediate = index * WARP_SIZE + lane;
      bool const active = intermediate < NumIntermediate;
      merge_scores[index] =
          active ? intermediate_scores[intermediate] : InvalidScore;
      merge_indices[index] =
          active ? intermediate_indices[intermediate] : MaxNumExperts;
    }

    float lane_score;
    int32_t lane_expert;
    reduce_topk::reduceTopKForLane<MaxNumTopExperts>(
        warp, lane_score, lane_expert, merge_scores, merge_indices,
        InvalidScore, lane);
    float const lane_unbiased =
        lane < topk_i32 && lane_expert >= 0 && lane_expert < num_experts_i32
            ? unbiased_scores[lane_expert]
            : 0.0F;
    write_outputs(warp, lane_score, lane_unbiased, lane_expert, lane, token,
                  topk_i32, topk_values, topk_indices, renormalize,
                  routed_scaling_factor, is_padding);
  } else {
    if (warp_id != 0) {
      return;
    }

    float local_scores[NumChunks];
    int32_t local_indices[NumChunks];
#pragma unroll
    for (int index = 0; index < NumChunks; ++index) {
      int32_t const expert = index * WARP_SIZE + lane;
      local_scores[index] =
          expert < num_experts_i32 ? biased_scores[expert] : InvalidScore;
      local_indices[index] = expert;
    }

    float top_scores[MaxNumTopExperts];
    int32_t top_experts[MaxNumTopExperts];
    reduce_topk::reduceTopK(warp, top_scores, top_experts, local_scores,
                            local_indices, InvalidScore, topk_i32);
    float const lane_score = lane < topk_i32 ? top_scores[lane] : InvalidScore;
    int32_t const lane_expert = lane < topk_i32 ? top_experts[lane] : -1;
    float const lane_unbiased =
        lane < topk_i32 && lane_expert >= 0 && lane_expert < num_experts_i32
            ? unbiased_scores[lane_expert]
            : 0.0F;
    write_outputs(warp, lane_score, lane_unbiased, lane_expert, lane, token,
                  topk_i32, topk_values, topk_indices, renormalize,
                  routed_scaling_factor, is_padding);
  }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  if (enable_pdl) {
    cudaTriggerProgrammaticLaunchCompletion();
  }
#endif
}

template <int MaxNumExperts>
struct WarpTopKLaunchConfig {
  static constexpr int DefaultBlockDim =
      MaxNumExperts <= 1024 ? MaxNumExperts : 1024;
  static constexpr int BlockDim = DefaultBlockDim > 256 ? 256 : DefaultBlockDim;
  static constexpr int NumWarps = BlockDim / WARP_SIZE;
  static constexpr int MaxBlockScale =
      (DefaultBlockDim + BlockDim - 1) / BlockDim;
  static constexpr int MaxBlocks = 1024 * MaxBlockScale;

  static_assert(BlockDim % WARP_SIZE == 0);

  static uint32_t grid_dim(int64_t num_tokens) {
    int64_t const token_blocks = (num_tokens + NumWarps - 1) / NumWarps;
    int64_t const selected =
        token_blocks < MaxBlocks ? token_blocks : MaxBlocks;
    return static_cast<uint32_t>(selected > 0 ? selected : 1);
  }
};

template <typename T, typename BiasT, typename IdxT, ScoringFunc SF,
          int MaxNumExperts, int MaxNumTopExperts>
__global__ void __launch_bounds__(WarpTopKLaunchConfig<MaxNumExperts>::BlockDim)
    single_group_topk_warp_kernel(T const* scores, float* topk_values,
                                  IdxT* topk_indices, BiasT const* bias,
                                  bool const* is_padding, int64_t num_tokens,
                                  int64_t num_experts, int64_t topk,
                                  bool renormalize, float routed_scaling_factor,
                                  bool enable_pdl) {
  static constexpr int NumChunks = (MaxNumExperts + WARP_SIZE - 1) / WARP_SIZE;
  static constexpr int WarpBlockDim =
      WarpTopKLaunchConfig<MaxNumExperts>::BlockDim;
  using LaneOwnedRange =
      reduce_topk::HighExpertLaneOwnedTopKRange<MaxNumExperts,
                                                MaxNumTopExperts>;

  static_assert(NumChunks <= 64);
  static_assert(MaxNumTopExperts <= WARP_SIZE);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  if (enable_pdl) {
    cudaGridDependencySynchronize();
  }
#endif

  int32_t const lane = static_cast<int32_t>(threadIdx.x) % WARP_SIZE;
  int32_t const warp_id = static_cast<int32_t>(threadIdx.x) / WARP_SIZE;
  int32_t const global_warp =
      static_cast<int32_t>(blockIdx.x) * WarpBlockDim / WARP_SIZE + warp_id;
  int32_t const global_warp_stride =
      static_cast<int32_t>(gridDim.x) * WarpBlockDim / WARP_SIZE;
  int32_t const num_experts_i32 = static_cast<int32_t>(num_experts);
  int32_t const topk_i32 = static_cast<int32_t>(topk);
  auto warp = cg::tiled_partition<WARP_SIZE>(cg::this_thread_block());

  for (int32_t token = global_warp; token < num_tokens;
       token += global_warp_stride) {
    T const* token_scores = scores + int64_t{token} * num_experts;
    float local_scores[NumChunks];
    int32_t local_indices[NumChunks];
#pragma unroll
    for (int index = 0; index < NumChunks; ++index) {
      int32_t const expert = index * WARP_SIZE + lane;
      float unbiased;
      float selection;
      if (expert < num_experts_i32) {
        preprocess_score<T, BiasT, SF>(token_scores[expert], bias[expert],
                                       unbiased, selection);
      } else {
        selection = InvalidScore;
      }
      local_scores[index] = selection;
      local_indices[index] = expert;
    }

    float lane_score;
    int32_t lane_expert;
    if constexpr (LaneOwnedRange::kEnabled) {
      reduce_topk::reduceTopKForLane<MaxNumTopExperts>(
          warp, lane_score, lane_expert, local_scores, local_indices,
          InvalidScore, lane);
    } else {
      float top_scores[MaxNumTopExperts];
      int32_t top_experts[MaxNumTopExperts];
      reduce_topk::reduceTopK(warp, top_scores, top_experts, local_scores,
                              local_indices, InvalidScore, topk_i32);
      lane_score = lane < topk_i32 ? top_scores[lane] : InvalidScore;
      lane_expert = lane < topk_i32 ? top_experts[lane] : -1;
    }

    float lane_unbiased = 0.0F;
    if (lane < topk_i32 && lane_expert >= 0 && lane_expert < num_experts_i32) {
      lane_unbiased = lane_score - cuda_cast<float, BiasT>(bias[lane_expert]);
    }
    write_outputs(warp, lane_score, lane_unbiased, lane_expert, lane, token,
                  topk_i32, topk_values, topk_indices, renormalize,
                  routed_scaling_factor, is_padding);
  }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  if (enable_pdl) {
    cudaTriggerProgrammaticLaunchCompletion();
  }
#endif
}

template <int Experts, int TopK>
struct Tier {
  static constexpr int kExperts = Experts;
  static constexpr int kTopK = TopK;
};

template <typename... Tiers>
struct TierList {};

using SigmoidBiasTiers =
    TierList<Tier<128, 8>, Tier<256, 8>, Tier<384, 8>, Tier<512, 8>,
             Tier<512, 22>, Tier<768, 16>, Tier<896, 16>, Tier<1024, 16>>;

using PrecomputedSoftmaxBiasTiers =
    TierList<Tier<128, 4>, Tier<128, 8>, Tier<160, 8>, Tier<256, 8>,
             Tier<256, 16>, Tier<512, 8>, Tier<512, 16>, Tier<512, 22>,
             Tier<512, 32>, Tier<576, 8>, Tier<768, 16>, Tier<896, 16>,
             Tier<1024, 16>>;

template <typename T, typename BiasT, typename IdxT, ScoringFunc SF,
          int MaxNumExperts, int MaxNumTopExperts>
void launch(T* scores, float* topk_values, IdxT* topk_indices,
            BiasT const* bias, bool const* is_padding, int64_t num_tokens,
            int64_t num_experts, int64_t topk, bool renormalize,
            double routed_scaling_factor, bool enable_pdl,
            cudaLaunchConfig_t& config) {
  config.dynamicSmemBytes = 0;
  bool const use_block_kernel =
      UseTunedBlockPath<MaxNumExperts, MaxNumTopExperts> ||
      MaxNumExperts > 1024 || num_experts >= 1024 ||
      (num_experts >= 256 && num_tokens <= 1024);
  if (use_block_kernel) {
    config.gridDim = static_cast<uint32_t>(num_tokens);
    config.blockDim = BlockDim;
    cudaLaunchKernelEx(
        &config,
        &single_group_topk_block_kernel<T, BiasT, IdxT, SF, MaxNumExperts,
                                        MaxNumTopExperts>,
        scores, topk_values, topk_indices, bias, is_padding, num_experts, topk,
        renormalize, static_cast<float>(routed_scaling_factor), enable_pdl);
  } else {
    using WarpConfig = WarpTopKLaunchConfig<MaxNumExperts>;
    config.gridDim = WarpConfig::grid_dim(num_tokens);
    config.blockDim = WarpConfig::BlockDim;
    cudaLaunchKernelEx(
        &config,
        &single_group_topk_warp_kernel<T, BiasT, IdxT, SF, MaxNumExperts,
                                       MaxNumTopExperts>,
        scores, topk_values, topk_indices, bias, is_padding, num_tokens,
        num_experts, topk, renormalize,
        static_cast<float>(routed_scaling_factor), enable_pdl);
  }
}

template <typename T, typename BiasT, typename IdxT, ScoringFunc SF>
bool dispatch(TierList<>*, T*, float*, IdxT*, BiasT const*, bool const*,
              int64_t, int64_t, int64_t, bool, double, bool,
              cudaLaunchConfig_t&) {
  return false;
}

template <typename T, typename BiasT, typename IdxT, ScoringFunc SF,
          typename First, typename... Rest>
bool dispatch(TierList<First, Rest...>*, T* scores, float* topk_values,
              IdxT* topk_indices, BiasT const* bias, bool const* is_padding,
              int64_t num_tokens, int64_t num_experts, int64_t topk,
              bool renormalize, double routed_scaling_factor, bool enable_pdl,
              cudaLaunchConfig_t& config) {
  if (num_experts <= First::kExperts && topk <= First::kTopK) {
    launch<T, BiasT, IdxT, SF, First::kExperts, First::kTopK>(
        scores, topk_values, topk_indices, bias, is_padding, num_tokens,
        num_experts, topk, renormalize, routed_scaling_factor, enable_pdl,
        config);
    return true;
  }
  return dispatch<T, BiasT, IdxT, SF>(
      static_cast<TierList<Rest...>*>(nullptr), scores, topk_values,
      topk_indices, bias, is_padding, num_tokens, num_experts, topk,
      renormalize, routed_scaling_factor, enable_pdl, config);
}

}  // namespace detail

template <typename T, typename BiasT, typename IdxT, ScoringFunc SF>
bool invoke(T* scores, float* topk_values, IdxT* topk_indices,
            BiasT const* bias, bool const* is_padding, int64_t num_tokens,
            int64_t num_experts, int64_t topk, bool renormalize,
            double routed_scaling_factor, bool enable_pdl,
            cudaLaunchConfig_t& config) {
  static_assert(SF == SCORING_NONE || SF == SCORING_SIGMOID);
  if constexpr (SF == SCORING_SIGMOID) {
    return detail::dispatch<T, BiasT, IdxT, SF>(
        static_cast<detail::SigmoidBiasTiers*>(nullptr), scores, topk_values,
        topk_indices, bias, is_padding, num_tokens, num_experts, topk,
        renormalize, routed_scaling_factor, enable_pdl, config);
  } else {
    return detail::dispatch<T, BiasT, IdxT, SF>(
        static_cast<detail::PrecomputedSoftmaxBiasTiers*>(nullptr), scores,
        topk_values, topk_indices, bias, is_padding, num_tokens, num_experts,
        topk, renormalize, routed_scaling_factor, enable_pdl, config);
  }
}

}  // namespace single_group_topk

namespace multi_group_topk {
namespace detail {

static constexpr int BlockDim = 256;
static constexpr uint32_t FullWarpMask = 0xffffffffU;
static constexpr float InvalidScore = -INFINITY;
static constexpr uint32_t kExcludedKey = 0u;

__device__ __forceinline__ uint32_t float_to_ordered_u32(float val) {
  uint32_t const bits = __float_as_uint(val);
  uint32_t const mask = (bits & 0x80000000u) ? 0xffffffffu : 0x80000000u;
  return bits ^ mask;
}

__device__ __forceinline__ float ordered_u32_to_float(uint32_t key) {
  uint32_t const mask = (key & 0x80000000u) ? 0x80000000u : 0xffffffffu;
  return __uint_as_float(key ^ mask);
}

__device__ __forceinline__ uint32_t warp_reduce_max_u32(
    cg::thread_block_tile<WARP_SIZE> const& warp, uint32_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  return __reduce_max_sync(FullWarpMask, val);
#else
  return cg::reduce(warp, val, cg::greater<uint32_t>{});
#endif
}

__device__ __forceinline__ uint32_t warp_reduce_min_u32(
    cg::thread_block_tile<WARP_SIZE> const& warp, uint32_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  return __reduce_min_sync(FullWarpMask, val);
#else
  return cg::reduce(warp, val, cg::less<uint32_t>{});
#endif
}

template <typename ElemT, int EPT>
__device__ __forceinline__ void load_vec128(ElemT const* ptr,
                                            ElemT (&out)[EPT]) {
  static_assert(EPT == 8 || EPT == 16);
  static_assert(sizeof(ElemT) == 2 || sizeof(ElemT) == 4);
  static constexpr int kElemsPerVec =
      static_cast<int>(sizeof(uint4) / sizeof(ElemT));
  static constexpr int kNumVec = EPT / kElemsPerVec;
  uint4 const* vec_ptr = reinterpret_cast<uint4 const*>(ptr);
#pragma unroll
  for (int v = 0; v < kNumVec; ++v) {
    uint4 const raw = vec_ptr[v];
    __builtin_memcpy(&out[v * kElemsPerVec], &raw, sizeof(uint4));
  }
}

template <typename T, typename BiasT, typename IdxT, ScoringFunc SF,
          int NumGroups, int EPT>
__global__ void __launch_bounds__(BlockDim)
    multi_group_topk_warp_kernel(T const* scores, float* topk_values,
                                 IdxT* topk_indices, BiasT const* bias,
                                 bool const* is_padding, int64_t num_tokens,
                                 int64_t num_experts, int64_t topk_group,
                                 int64_t topk, bool renormalize,
                                 float routed_scaling_factor, bool enable_pdl) {
  static_assert(NumGroups > 1 && NumGroups <= WARP_SIZE &&
                (WARP_SIZE % NumGroups) == 0);
  static_assert(EPT == 8 || EPT == 16);
  static constexpr int LanesPerGroup = WARP_SIZE / NumGroups;
  static constexpr int MaxExpertsPerGroup = LanesPerGroup * EPT;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  if (enable_pdl) {
    cudaGridDependencySynchronize();
  }
#endif

  auto warp = cg::tiled_partition<WARP_SIZE>(cg::this_thread_block());
  int32_t const lane = static_cast<int32_t>(threadIdx.x) % WARP_SIZE;
  int32_t const warp_in_block = static_cast<int32_t>(threadIdx.x) / WARP_SIZE;
  int32_t const warps_per_block = static_cast<int32_t>(blockDim.x) / WARP_SIZE;
  int32_t const global_warp =
      static_cast<int32_t>(blockIdx.x) * warps_per_block + warp_in_block;
  int32_t const global_warp_stride =
      static_cast<int32_t>(gridDim.x) * warps_per_block;

  int32_t const group_id = lane / LanesPerGroup;
  int32_t const sub_lane = lane % LanesPerGroup;
  int32_t const num_tokens_i32 = static_cast<int32_t>(num_tokens);
  int32_t const experts_per_group =
      static_cast<int32_t>(num_experts / NumGroups);
  int32_t const topk_group_i32 = static_cast<int32_t>(topk_group);
  int32_t const topk_i32 = static_cast<int32_t>(topk);

  bool const full_group_tile = (experts_per_group == MaxExpertsPerGroup);
  bool const scores_aligned = (reinterpret_cast<uintptr_t>(scores) & 15u) == 0u;
  bool const bias_aligned = (reinterpret_cast<uintptr_t>(bias) & 15u) == 0u;

  int32_t const base_expert = full_group_tile
                                  ? (lane * EPT)
                                  : (group_id * experts_per_group + sub_lane);
  int32_t const expert_stride = full_group_tile ? 1 : LanesPerGroup;

  // Hoist bias load & FP32 cast once per warp across grid-stride token loop.
  float local_bias[EPT];
  if (full_group_tile) {
    if (bias_aligned) {
      BiasT raw_bias[EPT];
      load_vec128<BiasT, EPT>(bias + base_expert, raw_bias);
#pragma unroll
      for (int slot = 0; slot < EPT; ++slot) {
        local_bias[slot] = cuda_cast<float, BiasT>(raw_bias[slot]);
      }
    } else {
#pragma unroll
      for (int slot = 0; slot < EPT; ++slot) {
        local_bias[slot] = cuda_cast<float, BiasT>(bias[base_expert + slot]);
      }
    }
  } else {
#pragma unroll
    for (int slot = 0; slot < EPT; ++slot) {
      int32_t const e_in_group = sub_lane + slot * LanesPerGroup;
      local_bias[slot] = e_in_group < experts_per_group
                             ? cuda_cast<float, BiasT>(
                                   bias[base_expert + slot * LanesPerGroup])
                             : 0.0F;
    }
  }

  for (int32_t token = global_warp; token < num_tokens_i32;
       token += global_warp_stride) {
    T const* token_scores = scores + int64_t{token} * num_experts;

    uint32_t keys[EPT];
    float m1 = InvalidScore;
    float m2 = InvalidScore;

    if (full_group_tile) {
      T raw_scores[EPT];
      if (scores_aligned) {
        load_vec128<T, EPT>(token_scores + base_expert, raw_scores);
      } else {
#pragma unroll
        for (int slot = 0; slot < EPT; ++slot) {
          raw_scores[slot] = token_scores[base_expert + slot];
        }
      }
#pragma unroll
      for (int slot = 0; slot < EPT; ++slot) {
        float unbiased = 0.0F;
        float sel = InvalidScore;
        single_group_topk::detail::preprocess_score<T, float, SF>(
            raw_scores[slot], local_bias[slot], unbiased, sel);
        keys[slot] = float_to_ordered_u32(sel);
        if (sel > m1) {
          m2 = m1;
          m1 = sel;
        } else if (sel > m2) {
          m2 = sel;
        }
      }
    } else {
#pragma unroll
      for (int slot = 0; slot < EPT; ++slot) {
        int32_t const e_in_group = sub_lane + slot * LanesPerGroup;
        if (e_in_group < experts_per_group) {
          float unbiased = 0.0F;
          float sel = InvalidScore;
          single_group_topk::detail::preprocess_score<T, float, SF>(
              token_scores[base_expert + slot * LanesPerGroup],
              local_bias[slot], unbiased, sel);
          keys[slot] = float_to_ordered_u32(sel);
          if (sel > m1) {
            m2 = m1;
            m1 = sel;
          } else if (sel > m2) {
            m2 = sel;
          }
        } else {
          keys[slot] = kExcludedKey;
        }
      }
    }

    // Disjoint top-2 merge across LanesPerGroup lanes of each group.
#pragma unroll
    for (int offset = LanesPerGroup / 2; offset > 0; offset >>= 1) {
      float const om1 = __shfl_xor_sync(FullWarpMask, m1, offset);
      float const om2 = __shfl_xor_sync(FullWarpMask, m2, offset);
      float const next_m1 = fmaxf(m1, om1);
      float const next_m2 = fmaxf(fminf(m1, om1), fmaxf(m2, om2));
      m1 = next_m1;
      m2 = next_m2;
    }
    float const my_group_score = m1 + m2;

    // Total-order group selection across all NumGroups groups.
    int32_t better_groups = 0;
#pragma unroll
    for (int j = 0; j < NumGroups; ++j) {
      float const other =
          __shfl_sync(FullWarpMask, my_group_score, j * LanesPerGroup);
      if (other > my_group_score || (other == my_group_score && j < group_id)) {
        ++better_groups;
      }
    }
    if (better_groups >= topk_group_i32) {
#pragma unroll
      for (int slot = 0; slot < EPT; ++slot) {
        keys[slot] = kExcludedKey;
      }
    }

    // Initial intra-lane max scan (ascending expert order breaks ties cleanly).
    uint32_t best_key = kExcludedKey;
    int32_t best_slot = 0;
#pragma unroll
    for (int slot = 0; slot < EPT; ++slot) {
      if (keys[slot] > best_key) {
        best_key = keys[slot];
        best_slot = slot;
      }
    }
    int32_t best_expert = base_expert + best_slot * expert_stride;

    float lane_score = InvalidScore;
    int32_t lane_expert = 0;
    for (int32_t k_idx = 0; k_idx < topk_i32; ++k_idx) {
      uint32_t const max_key = warp_reduce_max_u32(warp, best_key);
      uint32_t const win_expert = warp_reduce_min_u32(
          warp, best_key == max_key ? static_cast<uint32_t>(best_expert)
                                    : 0xffffffffu);
      if (lane == k_idx) {
        lane_score = ordered_u32_to_float(max_key);
        lane_expert = static_cast<int32_t>(win_expert);
      }
      if (best_key > kExcludedKey &&
          static_cast<uint32_t>(best_expert) == win_expert) {
        int32_t const clear_slot = best_slot;
        best_key = kExcludedKey;
        best_slot = 0;
#pragma unroll
        for (int slot = 0; slot < EPT; ++slot) {
          if (slot == clear_slot) {
            keys[slot] = kExcludedKey;
          }
          if (keys[slot] > best_key) {
            best_key = keys[slot];
            best_slot = slot;
          }
        }
        best_expert = base_expert + best_slot * expert_stride;
      }
    }

    float lane_unbiased = 0.0F;
    if (lane < topk_i32 && lane_score != InvalidScore) {
      lane_unbiased =
          apply_scoring<SF>(cuda_cast<float, T>(token_scores[lane_expert]));
    }
    single_group_topk::detail::write_outputs<IdxT>(
        warp, lane_score, lane_unbiased, lane_expert, lane, token, topk_i32,
        topk_values, topk_indices, renormalize, routed_scaling_factor,
        is_padding);
  }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  if (enable_pdl) {
    cudaTriggerProgrammaticLaunchCompletion();
  }
#endif
}

template <typename T, typename BiasT, typename IdxT, ScoringFunc SF,
          int NumGroups, int EPT>
bool launch(T const* scores, float* topk_values, IdxT* topk_indices,
            BiasT const* bias, bool const* is_padding, int64_t num_tokens,
            int64_t num_experts, int64_t topk_group, int64_t topk,
            bool renormalize, double routed_scaling_factor, bool enable_pdl,
            cudaLaunchConfig_t& config) {
  if (num_tokens <= 128) {
    config.blockDim = WARP_SIZE;
    config.gridDim = static_cast<uint32_t>(num_tokens);
  } else {
    config.blockDim = BlockDim;
    int64_t const warps_per_block = BlockDim / WARP_SIZE;
    int64_t const blocks = (num_tokens + warps_per_block - 1) / warps_per_block;
    config.gridDim = static_cast<uint32_t>(blocks < 2048 ? blocks : 2048);
  }
  config.dynamicSmemBytes = 0;
  cudaLaunchKernelEx(
      &config,
      &multi_group_topk_warp_kernel<T, BiasT, IdxT, SF, NumGroups, EPT>, scores,
      topk_values, topk_indices, bias, is_padding, num_tokens, num_experts,
      topk_group, topk, renormalize, static_cast<float>(routed_scaling_factor),
      enable_pdl);
  return true;
}

}  // namespace detail

template <typename T, typename BiasT, typename IdxT, ScoringFunc SF>
bool invoke(T const* scores, float* topk_values, IdxT* topk_indices,
            BiasT const* bias, bool const* is_padding, int64_t num_tokens,
            int64_t num_experts, int64_t n_group, int64_t topk_group,
            int64_t topk, bool renormalize, double routed_scaling_factor,
            bool enable_pdl, cudaLaunchConfig_t& config) {
  static_assert(SF == SCORING_NONE || SF == SCORING_SIGMOID);
  if (num_tokens == 0) {
    return true;
  }
  int64_t const experts_per_group = num_experts / n_group;
  if (experts_per_group < 2 || topk > WARP_SIZE) {
    return false;
  }
  if (n_group == 8) {
    if (experts_per_group <= 32) {
      return detail::launch<T, BiasT, IdxT, SF, 8, 8>(
          scores, topk_values, topk_indices, bias, is_padding, num_tokens,
          num_experts, topk_group, topk, renormalize, routed_scaling_factor,
          enable_pdl, config);
    }
    if (experts_per_group <= 64) {
      return detail::launch<T, BiasT, IdxT, SF, 8, 16>(
          scores, topk_values, topk_indices, bias, is_padding, num_tokens,
          num_experts, topk_group, topk, renormalize, routed_scaling_factor,
          enable_pdl, config);
    }
  } else if (n_group == 4) {
    if (experts_per_group <= 64) {
      return detail::launch<T, BiasT, IdxT, SF, 4, 8>(
          scores, topk_values, topk_indices, bias, is_padding, num_tokens,
          num_experts, topk_group, topk, renormalize, routed_scaling_factor,
          enable_pdl, config);
    }
  } else if (n_group == 16) {
    if (experts_per_group <= 16) {
      return detail::launch<T, BiasT, IdxT, SF, 16, 8>(
          scores, topk_values, topk_indices, bias, is_padding, num_tokens,
          num_experts, topk_group, topk, renormalize, routed_scaling_factor,
          enable_pdl, config);
    }
    if (experts_per_group <= 32) {
      return detail::launch<T, BiasT, IdxT, SF, 16, 16>(
          scores, topk_values, topk_indices, bias, is_padding, num_tokens,
          num_experts, topk_group, topk, renormalize, routed_scaling_factor,
          enable_pdl, config);
    }
  }
  return false;
}

}  // namespace multi_group_topk

template <typename T, typename BiasT, typename IdxT, ScoringFunc SF>
void invokeNoAuxTc(T* scores, float* topk_values, IdxT* topk_indices,
                   BiasT const* bias, bool const* is_padding,
                   int64_t const num_tokens, int64_t const num_experts,
                   int64_t const n_group, int64_t const topk_group,
                   int64_t const topk, bool const renormalize,
                   double const routed_scaling_factor,
                   const bool enable_pdl = false,
                   cudaStream_t const stream = 0) {
  cudaLaunchConfig_t config;
  config.stream = stream;
  cudaLaunchAttribute attrs[1];
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = enable_pdl;
  config.numAttrs = 1;
  config.attrs = attrs;
  if (n_group == 1 && topk_group == 1 &&
      single_group_topk::invoke<T, BiasT, IdxT, SF>(
          scores, topk_values, topk_indices, bias, is_padding, num_tokens,
          num_experts, topk, renormalize, routed_scaling_factor, enable_pdl,
          config)) {
    return;
  }
  if (n_group > 1 &&
      multi_group_topk::invoke<T, BiasT, IdxT, SF>(
          scores, topk_values, topk_indices, bias, is_padding, num_tokens,
          num_experts, n_group, topk_group, topk, renormalize,
          routed_scaling_factor, enable_pdl, config)) {
    return;
  }

  // Check if we can use the optimized
  // grouped_topk_fused_small_expert_count_kernel
  bool const is_single_group =
      (n_group == 1) && (topk_group == 1) &&
      (num_experts <= MaxSupportedExpertCount) &&
      (topk <= DefaultMaxNumTopExperts || topk == MaxSupportedTopExperts);

  int64_t const experts_per_group = num_experts / n_group;
  bool const is_multi_group =
      (n_group > 1) && (num_experts <= NumDeepseekExperts) &&
      (experts_per_group <= WARP_SIZE) &&
      (experts_per_group * topk_group <= MaxNumExpertsUnit) &&
      (topk <= DefaultMaxNumTopExperts) && (topk_group <= MaxNumTopGroups);

  if (is_single_group || is_multi_group) {
    auto* kernel_instance =
        &grouped_topk_fused_small_expert_count_kernel<T, BiasT, IdxT, SF,
                                                      NumDeepseekExperts, true>;
    int num_threads = NumDeepseekExperts;
    if (is_single_group) {
      // Special case for Nemotron, which selects top 22 from 512 experts, and 1
      // group only.
      if (num_experts == NumNemotronExperts && n_group == 1 &&
          topk == MaxSupportedTopExperts) {
        kernel_instance = &grouped_topk_fused_small_expert_count_kernel<
            T, BiasT, IdxT, SF, NumNemotronExperts, false,
            MaxSupportedTopExperts>;
        num_threads = NumNemotronExperts;
      } else if (num_experts > NumKimiK2Experts &&
                 num_experts <= MaxSupportedExpertCount) {
        kernel_instance = &grouped_topk_fused_small_expert_count_kernel<
            T, BiasT, IdxT, SF, MaxSupportedExpertCount, false>;
        num_threads = MaxSupportedExpertCount;
      } else if (num_experts > MaxNumExpertsUnit &&
                 num_experts <= NumKimiK2Experts) {
        kernel_instance = &grouped_topk_fused_small_expert_count_kernel<
            T, BiasT, IdxT, SF, NumKimiK2Experts, false>;
        num_threads = NumKimiK2Experts;
      } else {
        kernel_instance = &grouped_topk_fused_small_expert_count_kernel<
            T, BiasT, IdxT, SF, MaxNumExpertsUnit, false>;
        num_threads = MaxNumExpertsUnit;
      }
    }
    config.gridDim = num_tokens;
    config.blockDim = num_threads;
    config.dynamicSmemBytes = 0;
    cudaLaunchKernelEx(&config, kernel_instance, scores, topk_values,
                       topk_indices, bias, is_padding, num_tokens, n_group,
                       topk_group, topk, num_experts, num_experts / n_group,
                       renormalize, routed_scaling_factor);
  } else {
    auto* kernel_instance = &grouped_topk_fused_kernel<T, BiasT, IdxT, SF>;
    // One block per token; one warp per group.
    config.gridDim = static_cast<uint32_t>(num_tokens);
    config.blockDim = static_cast<uint32_t>(n_group) * WARP_SIZE;
    // Dynamic shared memory: WarpSelect staging + per-group topk buffers.
    int32_t const num_warps = static_cast<int32_t>(n_group);
    size_t const val_bytes =
        static_cast<size_t>(num_warps) * WARP_SIZE * sizeof(T);
    size_t const val_bytes_aligned =
        warp_topk::round_up_to_multiple_of<256>(val_bytes);
    size_t const idx_bytes =
        static_cast<size_t>(num_warps) * WARP_SIZE * sizeof(int32_t);
    size_t const internal_bytes = val_bytes_aligned + idx_bytes;
    size_t const extra_bytes = 16 + static_cast<size_t>(n_group) * sizeof(T);
    config.dynamicSmemBytes = internal_bytes + extra_bytes;
    cudaLaunchKernelEx(&config, kernel_instance, scores, topk_values,
                       topk_indices, bias, is_padding, num_tokens, num_experts,
                       n_group, topk_group, topk, renormalize,
                       routed_scaling_factor);
  }
}

#define INSTANTIATE_NOAUX_TC(T, BiasT, IdxT, SF)                             \
  template void invokeNoAuxTc<T, BiasT, IdxT, SF>(                           \
      T * scores, float* topk_values, IdxT* topk_indices, BiasT const* bias, \
      bool const* is_padding, int64_t const num_tokens,                      \
      int64_t const num_experts, int64_t const n_group,                      \
      int64_t const topk_group, int64_t const topk, bool const renormalize,  \
      double const routed_scaling_factor, const bool enable_pdl,             \
      cudaStream_t const stream);

INSTANTIATE_NOAUX_TC(float, float, int32_t, SCORING_SIGMOID);
INSTANTIATE_NOAUX_TC(float, half, int32_t, SCORING_SIGMOID);
INSTANTIATE_NOAUX_TC(float, __nv_bfloat16, int32_t, SCORING_SIGMOID);
INSTANTIATE_NOAUX_TC(half, float, int32_t, SCORING_SIGMOID);
INSTANTIATE_NOAUX_TC(half, half, int32_t, SCORING_SIGMOID);
INSTANTIATE_NOAUX_TC(half, __nv_bfloat16, int32_t, SCORING_SIGMOID);
INSTANTIATE_NOAUX_TC(__nv_bfloat16, float, int32_t, SCORING_SIGMOID);
INSTANTIATE_NOAUX_TC(__nv_bfloat16, half, int32_t, SCORING_SIGMOID);
INSTANTIATE_NOAUX_TC(__nv_bfloat16, __nv_bfloat16, int32_t, SCORING_SIGMOID);
INSTANTIATE_NOAUX_TC(float, float, int32_t, SCORING_NONE);
INSTANTIATE_NOAUX_TC(float, half, int32_t, SCORING_NONE);
INSTANTIATE_NOAUX_TC(float, __nv_bfloat16, int32_t, SCORING_NONE);
INSTANTIATE_NOAUX_TC(half, float, int32_t, SCORING_NONE);
INSTANTIATE_NOAUX_TC(half, half, int32_t, SCORING_NONE);
INSTANTIATE_NOAUX_TC(half, __nv_bfloat16, int32_t, SCORING_NONE);
INSTANTIATE_NOAUX_TC(__nv_bfloat16, float, int32_t, SCORING_NONE);
INSTANTIATE_NOAUX_TC(__nv_bfloat16, half, int32_t, SCORING_NONE);
INSTANTIATE_NOAUX_TC(__nv_bfloat16, __nv_bfloat16, int32_t, SCORING_NONE);
}  // end namespace moe
}  // namespace vllm

std::tuple<torch::stable::Tensor, torch::stable::Tensor> grouped_topk(
    torch::stable::Tensor const& scores, int64_t n_group, int64_t topk_group,
    int64_t topk, bool renormalize, double routed_scaling_factor,
    torch::stable::Tensor const& bias, int64_t scoring_func,
    const std::optional<torch::stable::Tensor>& is_padding) {
  const auto data_type = scores.scalar_type();
  const auto bias_type = bias.scalar_type();
  STD_TORCH_CHECK(scores.dim() == 2, "scores must be a 2D Tensor");
  const int64_t num_tokens = scores.size(0);
  const int64_t num_experts = scores.size(1);
  STD_TORCH_CHECK(n_group > 0, "n_group must be positive");
  STD_TORCH_CHECK(topk > 0, "topk must be positive");
  STD_TORCH_CHECK(topk_group > 0, "topk_group must be positive");
  STD_TORCH_CHECK(topk_group <= n_group, "topk_group must be <= n_group");
  STD_TORCH_CHECK(num_experts % n_group == 0,
                  "num_experts should be divisible by n_group");
  STD_TORCH_CHECK(n_group <= 32,
                  "n_group should be smaller than or equal to 32 for now");
  STD_TORCH_CHECK(topk <= 32,
                  "topk should be smaller than or equal to 32 for now");
  STD_TORCH_CHECK(topk <= topk_group * (num_experts / n_group),
                  "topk must be <= topk_group * (num_experts / n_group)");
  STD_TORCH_CHECK(
      scoring_func == vllm::moe::SCORING_NONE ||
          scoring_func == vllm::moe::SCORING_SIGMOID,
      "scoring_func must be SCORING_NONE (0) or SCORING_SIGMOID (1)");

  const bool* is_padding_ptr = nullptr;
  if (is_padding.has_value()) {
    STD_TORCH_CHECK(
        is_padding->scalar_type() == torch::headeronly::ScalarType::Bool,
        "is_padding must be bool");
    STD_TORCH_CHECK(is_padding->dim() == 1 && is_padding->size(0) == num_tokens,
                    "is_padding must have one entry per token");
    STD_TORCH_CHECK(is_padding->is_contiguous(),
                    "is_padding must be contiguous");
    STD_TORCH_CHECK(is_padding->device() == scores.device(),
                    "is_padding must be on the scores device");
    is_padding_ptr = is_padding->const_data_ptr<bool>();
  }

  // Always output float32 for topk_values (eliminates Python-side conversion)
  auto topk_values = torch::stable::new_empty(
      scores, {num_tokens, topk}, torch::headeronly::ScalarType::Float);
  auto topk_indices = torch::stable::new_empty(
      scores, {num_tokens, topk}, torch::headeronly::ScalarType::Int);
  const bool pdl_flag = num_tokens <= vllm::moe::PDLEnableTokens;

  const torch::stable::accelerator::DeviceGuard device_guard(
      scores.get_device_index());
  const cudaStream_t stream =
      get_current_cuda_stream(scores.get_device_index());
  auto const sf = static_cast<vllm::moe::ScoringFunc>(scoring_func);

#define LAUNCH_KERNEL_SF(T, BiasT, IdxT)                                      \
  do {                                                                        \
    switch (sf) {                                                             \
      case vllm::moe::SCORING_NONE:                                           \
        vllm::moe::invokeNoAuxTc<T, BiasT, IdxT, vllm::moe::SCORING_NONE>(    \
            reinterpret_cast<T*>(scores.mutable_data_ptr()),                  \
            reinterpret_cast<float*>(topk_values.mutable_data_ptr()),         \
            reinterpret_cast<IdxT*>(topk_indices.mutable_data_ptr()),         \
            reinterpret_cast<BiasT const*>(bias.data_ptr()), is_padding_ptr,  \
            num_tokens, num_experts, n_group, topk_group, topk, renormalize,  \
            routed_scaling_factor, pdl_flag, stream);                         \
        break;                                                                \
      case vllm::moe::SCORING_SIGMOID:                                        \
        vllm::moe::invokeNoAuxTc<T, BiasT, IdxT, vllm::moe::SCORING_SIGMOID>( \
            reinterpret_cast<T*>(scores.mutable_data_ptr()),                  \
            reinterpret_cast<float*>(topk_values.mutable_data_ptr()),         \
            reinterpret_cast<IdxT*>(topk_indices.mutable_data_ptr()),         \
            reinterpret_cast<BiasT const*>(bias.data_ptr()), is_padding_ptr,  \
            num_tokens, num_experts, n_group, topk_group, topk, renormalize,  \
            routed_scaling_factor, pdl_flag, stream);                         \
        break;                                                                \
      default:                                                                \
        STD_TORCH_CHECK(false, "Unsupported scoring_func");                   \
        break;                                                                \
    }                                                                         \
  } while (0)

#define LAUNCH_KERNEL(T, IdxT)                                         \
  do {                                                                 \
    switch (bias_type) {                                               \
      case torch::headeronly::ScalarType::Half:                        \
        LAUNCH_KERNEL_SF(T, half, IdxT);                               \
        break;                                                         \
      case torch::headeronly::ScalarType::Float:                       \
        LAUNCH_KERNEL_SF(T, float, IdxT);                              \
        break;                                                         \
      case torch::headeronly::ScalarType::BFloat16:                    \
        LAUNCH_KERNEL_SF(T, __nv_bfloat16, IdxT);                      \
        break;                                                         \
      default:                                                         \
        STD_TORCH_CHECK(                                               \
            false,                                                     \
            "Invalid bias dtype, only supports float16, float32, and " \
            "bfloat16");                                               \
        break;                                                         \
    }                                                                  \
  } while (0)

  switch (data_type) {
    case torch::headeronly::ScalarType::Half:
      // Handle Float16
      LAUNCH_KERNEL(half, int32_t);
      break;
    case torch::headeronly::ScalarType::Float:
      // Handle Float32
      LAUNCH_KERNEL(float, int32_t);
      break;
    case torch::headeronly::ScalarType::BFloat16:
      // Handle BFloat16
      LAUNCH_KERNEL(__nv_bfloat16, int32_t);
      break;
    default:
      // Handle other data types
      STD_TORCH_CHECK(
          false, "Invalid dtype, only supports float16, float32, and bfloat16");
      break;
  }
#undef LAUNCH_KERNEL
#undef LAUNCH_KERNEL_SF
  return {topk_values, topk_indices};
}
