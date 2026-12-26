/*
 * Modified by Neural Magic
 * Copyright (C) Marlin.2024 Elias Frantar
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *         http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*
 * Adapted from https://github.com/IST-DASLab/marlin
 */

#ifndef MARLIN_NAMESPACE_NAME
  #define MARLIN_NAMESPACE_NAME marlin
#endif

#include "core/utils.hpp"
#include "kernel.h"

#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>
#include <torch/headeronly/util/Exception.h>

#include "torch_utils.h"

#define STATIC_ASSERT_SCALAR_TYPE_VALID(scalar_t)               \
  static_assert(std::is_same<scalar_t, half>::value ||          \
                    std::is_same<scalar_t, nv_bfloat16>::value, \
                "only float16 and bfloat16 is supported");

namespace marlin {

__global__ void MarlinDefault(MARLIN_KERNEL_PARAMS){};

using MarlinFuncPtr = void (*)(MARLIN_KERNEL_PARAMS);

#ifdef VLLM_MARLIN_GROUPED_NVFP4
MarlinFuncPtr get_grouped_nvfp4_marlin_kernel(GroupedNvfp4Kernel kernel);
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750

}  // namespace marlin

torch::stable::Tensor marlin_gemm(
    torch::stable::Tensor& a, std::optional<torch::stable::Tensor> c_or_none,
    torch::stable::Tensor& b_q_weight,
    std::optional<torch::stable::Tensor> const& b_bias_or_none,
    torch::stable::Tensor& b_scales,
    std::optional<torch::stable::Tensor> const& global_scale_or_none,
    std::optional<torch::stable::Tensor> const& b_zeros_or_none,
    torch::stable::Tensor& workspace, vllm::ScalarTypeId const& b_type_id,
    int64_t size_m, int64_t size_n, int64_t size_k, bool use_atomic_add,
    bool use_fp32_reduce, bool is_zp_float) {
  STD_TORCH_CHECK_NOT_IMPLEMENTED(false,
                                  "marlin_gemm(..) requires CUDA_ARCH >= 7.5");
  return torch::stable::empty({1, 1});
}

#else

typedef struct {
  int thread_k;
  int thread_n;
  int num_threads;
} thread_config_t;

thread_config_t small_batch_thread_configs[] = {
    // Ordered by priority

    // thread_k, thread_n, num_threads
    {128, 128, 256},
    {64, 128, 128},
    {128, 64, 128}};

thread_config_t large_batch_thread_configs[] = {
    // Ordered by priority

    // thread_k, thread_n, num_threads
    {64, 256, 256},
    {64, 128, 128},
    {128, 64, 128}};

typedef struct {
  int blocks_per_sm;
  thread_config_t tb_cfg;
} exec_config_t;

int get_scales_cache_size(thread_config_t const& th_config, int prob_m,
                          int prob_n, int prob_k, int num_bits, int group_size,
                          int stages) {
  int tb_n = th_config.thread_n;
  int tb_k = th_config.thread_k;

  // Get max scale groups per thread-block
  int tb_groups;
  if (group_size == -1) {
    tb_groups = 1;
  } else {
    tb_groups = div_ceil(tb_k, group_size);
  }

  int tb_scales = tb_groups * tb_n * 2;
  return tb_scales * stages;
}

int get_kernel_cache_size(thread_config_t const& th_config, int thread_m_blocks,
                          int prob_m, int prob_n, int prob_k, int num_bits,
                          int group_size, int has_zp, bool is_zp_float,
                          int stages) {
  int pack_factor = 32 / num_bits;

  // Get B size
  int tb_k = th_config.thread_k;
  int tb_n = th_config.thread_n;
  int tb_m = thread_m_blocks * 16;
  int sh_a_size = stages * (tb_m * tb_k) * 2;
  int sh_b_size = stages * (tb_k * tb_n / pack_factor) * 4;
  int sh_red_size = tb_m * (tb_n + 8) * 2;
  int sh_bias_size = tb_n * 2;
  int tmp_size =
      (sh_b_size > sh_red_size ? sh_red_size : sh_b_size) + sh_bias_size;
  tmp_size = max(max(sh_b_size, sh_red_size), tmp_size);

  int sh_s_size = get_scales_cache_size(th_config, prob_m, prob_n, prob_k,
                                        num_bits, group_size, stages);
  int sh_zp_size = 0;
  if (has_zp) {
    if (is_zp_float)
      sh_zp_size = sh_s_size;
    else if (num_bits == 4)
      sh_zp_size = sh_s_size / 4;
    else if (num_bits == 8)
      sh_zp_size = sh_s_size / 2;
  }

  int total_size = tmp_size + sh_a_size + sh_s_size + sh_zp_size;

  return total_size;
}

bool is_valid_config(thread_config_t const& th_config, int thread_m_blocks,
                     int prob_m, int prob_n, int prob_k, int num_bits,
                     int group_size, int has_zp, bool is_zp_float, int stages,
                     int max_shared_mem) {
  // Sanity
  if (th_config.thread_k == -1 || th_config.thread_n == -1 ||
      th_config.num_threads == -1) {
    return false;
  }

  // Verify K/N are divisible by thread K/N
  if (prob_k % th_config.thread_k != 0 || prob_n % th_config.thread_n != 0) {
    return false;
  }

  // Verify min for thread K/N
  if (th_config.thread_n < min_thread_n || th_config.thread_k < min_thread_k) {
    return false;
  }

  // num_threads must be at least 128 (= 4 warps)
  if (th_config.num_threads < 128) {
    return false;
  }

  // Check that pipeline fits into cache
  int cache_size =
      get_kernel_cache_size(th_config, thread_m_blocks, prob_m, prob_n, prob_k,
                            num_bits, group_size, has_zp, is_zp_float, stages);
  return cache_size <= max_shared_mem;
}

MarlinFuncPtr get_marlin_kernel(const vllm::ScalarType a_type,
                                const vllm::ScalarType b_type,
                                const vllm::ScalarType c_type,
                                const vllm::ScalarType s_type,
                                int thread_m_blocks, int thread_n_blocks,
                                int thread_k_blocks, bool m_block_size_8,
                                bool has_zp, int group_blocks, int threads,
                                bool is_zp_float, int stages) {
  int num_bits = b_type.size_bits();
  auto kernel = MarlinDefault;

  #include "kernel_selector.h"

  return kernel;
}

exec_config_t determine_exec_config(
    const vllm::ScalarType& a_type, const vllm::ScalarType& b_type,
    const vllm::ScalarType& c_type, const vllm::ScalarType& s_type, int prob_m,
    int prob_n, int prob_k, int thread_m_blocks, bool m_block_size_8,
    int num_bits, int group_size, bool has_zp, bool is_zp_float, int stages,
    int max_shared_mem, int sms) {
  exec_config_t exec_cfg = exec_config_t{1, thread_config_t{-1, -1, -1}};
  thread_config_t* thread_configs = thread_m_blocks > 1
                                        ? large_batch_thread_configs
                                        : small_batch_thread_configs;
  int thread_configs_size =
      thread_m_blocks > 1
          ? sizeof(large_batch_thread_configs) / sizeof(thread_config_t)
          : sizeof(small_batch_thread_configs) / sizeof(thread_config_t);

  for (int i = 0; i < thread_configs_size; i++) {
    thread_config_t th_config = thread_configs[i];

    if (!is_valid_config(th_config, thread_m_blocks, prob_m, prob_n, prob_k,
                         num_bits, group_size, has_zp, is_zp_float, stages,
                         max_shared_mem - 512)) {
      continue;
    }

    int cache_size = get_kernel_cache_size(th_config, thread_m_blocks, prob_m,
                                           prob_n, prob_k, num_bits, group_size,
                                           has_zp, is_zp_float, stages);

    int group_blocks = group_size == -1 ? -1 : group_size / 16;

    auto kernel = get_marlin_kernel(
        a_type, b_type, c_type, s_type, thread_m_blocks,
        th_config.thread_n / 16, th_config.thread_k / 16, m_block_size_8,
        has_zp, group_blocks, th_config.num_threads, is_zp_float, stages);

    if (kernel == MarlinDefault) continue;

    return {1, th_config};
  }

  return exec_cfg;
}

void marlin_mm(const void* A, const void* B, void* C, void* C_tmp, void* b_bias,
               void* b_s, void* g_s, void* zp, int prob_m, int prob_n,
               int prob_k, int lda, void* workspace, int64_t workspace_size,
               vllm::ScalarType const& a_type, vllm::ScalarType const& b_type,
               vllm::ScalarType const& c_type, vllm::ScalarType const& s_type,
               bool has_bias, bool has_zp, int num_groups, int group_size,
               int dev, cudaStream_t stream, int thread_k_init,
               int thread_n_init, int sms, bool use_atomic_add,
               bool use_fp32_reduce, bool is_zp_float) {
  STD_TORCH_CHECK(prob_m > 0 && prob_n > 0 && prob_k > 0, "Invalid MNK = [",
                  prob_m, ", ", prob_n, ", ", prob_k, "]");

  int group_blocks;
  if (group_size == -1) {
    group_blocks = -1;
  } else {
    group_blocks = group_size / 16;
    STD_TORCH_CHECK(prob_k % group_blocks == 0, "prob_k = ", prob_k,
                    " is not divisible by group_blocks = ", group_blocks);
  }

  int num_bits = b_type.size_bits();
  const int4* A_ptr = (const int4*)A;
  const int4* B_ptr = (const int4*)B;
  int4* C_ptr = (int4*)C;
  int4* C_tmp_ptr = (int4*)C_tmp;

  const int4* bias_ptr = (const int4*)b_bias;
  const int4* b_s_ptr = (const int4*)b_s;
  const float* g_s_ptr = (const float*)g_s;

  const int4* zp_ptr = (const int4*)zp;
  int* locks = (int*)workspace;

  int max_shared_mem = 0;
  cudaDeviceGetAttribute(&max_shared_mem,
                         cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  STD_TORCH_CHECK(max_shared_mem > 0);

  int major_capability, minor_capability;
  cudaDeviceGetAttribute(&major_capability, cudaDevAttrComputeCapabilityMajor,
                         dev);
  cudaDeviceGetAttribute(&minor_capability, cudaDevAttrComputeCapabilityMinor,
                         dev);
  STD_TORCH_CHECK(major_capability * 10 + minor_capability >= 75,
                  "marlin kernel only support Turing or newer GPUs.");
  int stages = 4;
  if (major_capability == 7 && minor_capability == 5) {
    stages = 2;
    STD_TORCH_CHECK(a_type == vllm::kFloat16,
                    "Turing only support FP16 activation.");
  }

  // Shape-based profiles apply to any matching Marlin call, independently
  // of Mamba's backend selection.
  const bool use_sm12x_nvfp4_profile =
      major_capability == 12 &&
      (minor_capability == 0 || minor_capability == 1) &&
      !vllm::vllm_is_batch_invariant() && a_type == vllm::kBFloat16 &&
      b_type == vllm::kFE2M1f && c_type == vllm::kBFloat16 &&
      s_type == vllm::kFE4M3fn && lda == prob_k && group_blocks == 1 &&
      !has_zp && !has_bias && !is_zp_float && !use_atomic_add &&
      use_fp32_reduce;

  const bool bolt_input = prob_n == 18560 && prob_k == 4096;
  const bool bolt_output = prob_n == 4096 && prob_k == 8192;
  // Input projection with a separately projected gate.
  const bool remaining_input = major_capability == 12 &&
                               minor_capability == 1 && prob_n == 10368 &&
                               prob_k == 4096;
  #ifdef VLLM_MARLIN_GROUPED_NVFP4
  const int remaining_n_tiles = prob_n / 128;
  // Require 80% row fill when N tiles exceed a two-CTA-per-SM wave.
  if (use_sm12x_nvfp4_profile && remaining_input && prob_m > 0 &&
      prob_m <= 64 && workspace_size >= 2 * sms &&
      max_shared_mem >= nvfp4_shared_mem_size(4, 8, 4, false, 3) &&
      (prob_m <= 32 || remaining_n_tiles <= 2 * sms || 5 * prob_m >= 4 * 64)) {
    MarlinFuncPtr kernel = nullptr;
    int tile_m;
    int shared_mem;
    if (prob_m <= 16 || (prob_m > 32 && prob_m <= 48)) {
      int m_blocks = prob_m <= 16 ? 1 : 3;
      bool small = prob_m <= 8;
      tile_m = small ? 8 : 16 * m_blocks;
      shared_mem = nvfp4_shared_mem_size(m_blocks, 8, 4, small, stages);
      kernel = get_marlin_kernel(a_type, b_type, c_type, s_type, m_blocks, 8, 4,
                                 small, has_zp, group_blocks, 128, is_zp_float,
                                 stages);
    } else if (prob_m <= 32 || remaining_n_tiles > 2 * sms) {
      tile_m = 32;
      shared_mem = nvfp4_shared_mem_size(2, 8, 4, false, 4);
      kernel = get_grouped_nvfp4_marlin_kernel(GroupedNvfp4Kernel::M32Partial);
    } else {
      tile_m = 64;
      shared_mem = nvfp4_shared_mem_size(4, 8, 4, false, 3);
      kernel = get_grouped_nvfp4_marlin_kernel(GroupedNvfp4Kernel::M64WholeG16);
    }
    if (kernel != nullptr && kernel != MarlinDefault) {
      int blocks =
          prob_m <= 16
              ? remaining_n_tiles
              : min(2 * sms, div_ceil(prob_m, tile_m) * remaining_n_tiles);
      cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                           max_shared_mem);
      // clang-format off
      kernel<<<blocks, 128, shared_mem, stream>>>(
          A_ptr, B_ptr, C_ptr, C_tmp_ptr, bias_ptr, b_s_ptr, g_s_ptr, zp_ptr,
          prob_m, prob_n, prob_k, lda, locks, has_bias, use_atomic_add,
          use_fp32_reduce, shared_mem);
      // clang-format on
      return;
    }
  }
  if (use_sm12x_nvfp4_profile && bolt_output &&
      prob_m >= (minor_capability == 1 ? 97 : 113) && prob_m <= 127 &&
      workspace_size >= sms &&
      max_shared_mem >= nvfp4_output_partial_shared_mem) {
    auto kernel =
        get_grouped_nvfp4_marlin_kernel(GroupedNvfp4Kernel::M64N256Partial);
    // Keep two 64-row tiles while masking the final tile to its live rows.
    constexpr int shared_mem = nvfp4_output_partial_shared_mem;
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         shared_mem);
    // clang-format off
    kernel<<<sms, 256, shared_mem, stream>>>(
        A_ptr, B_ptr, C_ptr, C_tmp_ptr, bias_ptr, b_s_ptr, g_s_ptr, zp_ptr,
        prob_m, prob_n, prob_k, lda, locks, has_bias, use_atomic_add,
        use_fp32_reduce, shared_mem);
    // clang-format on
    return;
  }
  #endif
  const bool small_input_profile =
      use_sm12x_nvfp4_profile && (bolt_input || remaining_input) &&
      prob_m <= 8192 &&
      max_shared_mem >= nvfp4_shared_mem_size(1, 8, 4, true, 4);
  bool use_input_profile = false;
  bool use_output_profile = false;
  bool use_grouped_output = false;
  #ifdef VLLM_MARLIN_GROUPED_NVFP4
  const bool grouped_capacity =
      use_sm12x_nvfp4_profile && workspace_size >= 2 * sms && prob_m <= 8192;
  use_input_profile =
      grouped_capacity && (bolt_input || (remaining_input && prob_m > 64));
  use_output_profile =
      grouped_capacity && bolt_output &&
      (minor_capability == 1 || (prob_m >= 81 && prob_m <= 96));
  use_grouped_output =
      use_output_profile && max_shared_mem >= 92160 && prob_m >= 256;
  #endif
  const bool use_output_tail = use_sm12x_nvfp4_profile &&
                               minor_capability == 1 && bolt_output &&
                               (prob_m == 96 || prob_m == 160);
  int max_par = prob_n <= 4096 ? 16 * 8 : 16;
  int rest_m = prob_m;
  int max_thread_m_blocks = use_output_tail ? 2 : 4;
  while (rest_m) {
    int max_shared_mem_new = max_shared_mem;
    int profile_rows = 0;
    int profile_m_blocks = 4;
  #ifdef VLLM_MARLIN_GROUPED_NVFP4
    GroupedNvfp4Kernel profile_kernel = GroupedNvfp4Kernel::M64Whole;
    constexpr int m_tile_group = 8;
    // Split a short input tile without adding padded rows.
    const bool split_single_input_tile =
        div_ceil(prob_m, 16) == 4 &&
        div_ceil(2 * (prob_n / 128), 2 * sms) <= m_tile_group;
    if (use_input_profile && (minor_capability == 1 || rest_m >= 256) &&
        (rest_m > 64 || split_single_input_tile)) {
      if (!remaining_input && rest_m >= m_tile_group * 64) {
        profile_rows = rest_m / (m_tile_group * 64) * (m_tile_group * 64);
      } else {
        profile_rows = remaining_input && rest_m > 1024
                           ? min(rest_m / 64 * 64, 4096)
                           : rest_m;
        int tiles32 = div_ceil(profile_rows, 32);
        int tiles64 = div_ceil(profile_rows, 64);
        int waves32 = div_ceil(tiles32 * (prob_n / 128), 2 * sms);
        int waves64 = div_ceil(tiles64 * (prob_n / 128), 2 * sms);
        int tail64 = (tiles64 * (prob_n / 128)) % (2 * sms);
        // Limit extra waves unless the wide-tile tail is mostly idle.
        bool narrow_tile =
            split_single_input_tile ||
            (tiles32 * 32 < tiles64 * 64 && waves32 <= m_tile_group &&
             (!remaining_input || rest_m != prob_m || waves32 <= waves64 + 1 ||
              (waves32 == waves64 + 2 && tail64 > 0 && 4 * tail64 < 2 * sms)));
        if (narrow_tile) profile_m_blocks = 2;
      }
      // SM120 measurements favor stock dispatch for narrower input tiles.
      if (minor_capability == 0 && profile_m_blocks == 2) profile_rows = 0;
    } else if (use_output_profile) {
      if (div_ceil(prob_m, 32) == 3) {
        profile_rows = rest_m;
        profile_m_blocks = 2;
      } else if (div_ceil(prob_m, 64) == 3) {
        profile_rows = rest_m;
      } else if ((prob_m >= 512 && prob_m % 64 == 0) || prob_m >= 2048) {
        profile_rows = rest_m / 64 * 64;
      }
    }
    if (profile_rows) {
      // Narrower tiles can avoid padded rows and cross-CTA K reductions.
      if (bolt_output && profile_m_blocks == 4) {
        int tiles32 = div_ceil(profile_rows, 32);
        int tiles64 = div_ceil(profile_rows, 64);
        int n_tiles = prob_n / 128;
        if (tiles32 * 32 < tiles64 * 64 &&
            (tiles32 * n_tiles) % (2 * sms) == 0 &&
            (tiles64 * n_tiles) % (2 * sms) != 0) {
          profile_m_blocks = 2;
        }
      }
      int tile_m = profile_m_blocks * 16;
      int profile_stages = profile_m_blocks == 2 ? 4 : 3;
      if (is_valid_config({64, 128, 128}, profile_m_blocks, profile_rows,
                          prob_n, prob_k, num_bits, group_size, has_zp,
                          is_zp_float, profile_stages,
                          max_shared_mem / 2 - 1024)) {
        bool partial = profile_rows > tile_m && profile_rows % tile_m != 0;
        if (profile_m_blocks == 2) {
          profile_kernel = partial ? GroupedNvfp4Kernel::M32Partial
                                   : GroupedNvfp4Kernel::M32Whole;
        } else if (partial) {
          profile_kernel = GroupedNvfp4Kernel::M64Partial;
        } else if ((bolt_input || remaining_input) && profile_rows >= 4096) {
          profile_kernel = GroupedNvfp4Kernel::M64WholeG16;
        }
      } else {
        profile_rows = 0;
      }
    }
  #endif
    int prob_m_split = profile_rows;
    if (prob_m_split == 0) {
      int par_count = min(rest_m / (max_thread_m_blocks * 16), max_par);
      prob_m_split =
          par_count > 0 ? par_count * (max_thread_m_blocks * 16) : rest_m;
    }

    int thread_k = thread_k_init;
    int thread_n = thread_n_init;

    int thread_m_blocks =
        profile_rows ? profile_m_blocks
                     : min(div_ceil(prob_m_split, 16), max_thread_m_blocks);
    int m_block_size_8 = prob_m_split <= 8;
    const bool small_input_part = small_input_profile && prob_m_split <= 8;
    const bool grouped_m32_part = profile_rows && profile_m_blocks == 2;
    const bool grouped_m64_part =
        (profile_rows && profile_m_blocks == 4) ||
        (use_grouped_output && prob_m_split >= 64 && prob_m_split % 64 == 0);
    const bool grouped_part = grouped_m32_part || grouped_m64_part;
    const int part_stages = grouped_m64_part ? 3 : stages;

    // Set thread config
    exec_config_t exec_cfg;
    thread_config_t thread_tfg;
    if (grouped_part || small_input_part) {
      thread_tfg = {64, 128, 128};
      exec_cfg = {grouped_part ? 2 : 1, thread_tfg};
    } else if (thread_k != -1 && thread_n != -1) {
      thread_tfg = thread_config_t{thread_k, thread_n, default_threads};
      exec_cfg = exec_config_t{1, thread_tfg};
      STD_TORCH_CHECK(prob_n % thread_n == 0, "prob_n = ", prob_n,
                      " is not divisible by thread_n = ", thread_n);
      STD_TORCH_CHECK(prob_k % thread_k == 0, "prob_k = ", prob_k,
                      " is not divisible by thread_k = ", thread_k);
    } else {
      // Auto config
      exec_cfg = determine_exec_config(
          a_type, b_type, c_type, s_type, prob_m_split, prob_n, prob_k,
          thread_m_blocks, m_block_size_8, num_bits, group_size, has_zp,
          is_zp_float, stages, max_shared_mem, sms);
      thread_tfg = exec_cfg.tb_cfg;
      if (thread_tfg.thread_n != -1) {
        if (prob_n / thread_tfg.thread_n *
                div_ceil(prob_m_split, thread_m_blocks * 16) * 4 <=
            sms) {
          if (is_valid_config({128, 64, 128}, thread_m_blocks, prob_m_split,
                              prob_n, prob_k, num_bits, group_size, has_zp,
                              is_zp_float, stages, max_shared_mem_new)) {
            thread_tfg = {128, 64, 128};
            exec_cfg = {1, thread_tfg};
          }
        }
      }

      if (thread_tfg.thread_k == -1 && max_thread_m_blocks > 1) {
        max_thread_m_blocks--;
        continue;
      }
    }

    int num_threads = thread_tfg.num_threads;
    thread_k = thread_tfg.thread_k;
    thread_n = thread_tfg.thread_n;
    int blocks = sms * exec_cfg.blocks_per_sm;
    if (exec_cfg.blocks_per_sm > 1)
      max_shared_mem_new = max_shared_mem / exec_cfg.blocks_per_sm - 1024;

    int thread_k_blocks = thread_k / 16;
    int thread_n_blocks = thread_n / 16;

    STD_TORCH_CHECK(
        is_valid_config(thread_tfg, thread_m_blocks, prob_m_split, prob_n,
                        prob_k, num_bits, group_size, has_zp, is_zp_float,
                        part_stages, max_shared_mem_new),
        "Invalid thread config: thread_m_blocks = ", thread_m_blocks,
        ", thread_k = ", thread_tfg.thread_k,
        ", thread_n = ", thread_tfg.thread_n,
        ", num_threads = ", thread_tfg.num_threads, " for MKN = [", prob_m,
        ", ", prob_k, ", ", prob_n, "] and num_bits = ", num_bits,
        ", prob_m_split = ", prob_m_split, ", group_size = ", group_size,
        ", has_zp = ", has_zp, ", is_zp_float = ", is_zp_float,
        ", stages = ", part_stages,
        ", max_shared_mem_new = ", max_shared_mem_new);

    auto kernel = MarlinDefault;
  #ifdef VLLM_MARLIN_GROUPED_NVFP4
    if (grouped_part) {
      kernel = get_grouped_nvfp4_marlin_kernel(
          profile_rows ? profile_kernel : GroupedNvfp4Kernel::M64Prefix);
      // The generic validator pads M and scale bytes beyond these NVFP4
      // kernels' actual launch allocations.
      max_shared_mem_new =
          nvfp4_shared_mem_size(thread_m_blocks, thread_n_blocks,
                                thread_k_blocks, false, part_stages);
      if ((grouped_m32_part && bolt_input) || remaining_input) {
        // Whole-K tiles per CTA avoid cross-CTA reductions at this shape.
        int mn_tiles =
            div_ceil(prob_m_split, 16 * thread_m_blocks) * (prob_n / thread_n);
        int tiles_per_cta = div_ceil(mn_tiles, blocks);
        if (mn_tiles % tiles_per_cta == 0 &&
            (grouped_m32_part || tiles_per_cta <= 2)) {
          blocks = mn_tiles / tiles_per_cta;
        }
      }
    } else
  #endif
    {
      kernel = get_marlin_kernel(
          a_type, b_type, c_type, s_type, thread_m_blocks, thread_n_blocks,
          thread_k_blocks, m_block_size_8, has_zp, group_blocks, num_threads,
          is_zp_float, stages);
    }

    const bool tuned_output =
        use_sm12x_nvfp4_profile && prob_m <= 8 && prob_m_split == prob_m &&
        prob_n == 4096 && prob_k == 8192 && thread_m_blocks == 1 &&
        thread_n_blocks == 8 && thread_k_blocks == 8 && num_threads == 256 &&
        stages == 4 && m_block_size_8 &&
        max_shared_mem >= nvfp4_shared_mem_size(1, 8, 8, true, 4);
    if (small_input_part) {
      // Each CTA owns a complete K reduction, so locks and temporary storage
      // are unused even though this grid is larger than the SM count.
      blocks = prob_n / thread_n;
      max_shared_mem_new = nvfp4_shared_mem_size(1, 8, 4, true, 4);
    } else if (tuned_output) {
      blocks = prob_n / thread_n;
      max_shared_mem_new = nvfp4_shared_mem_size(1, 8, 8, true, 4);
    }

    if (kernel == nullptr || kernel == MarlinDefault) {
      STD_TORCH_CHECK(
          false, "Unsupported shapes: MNK = [", prob_m, ", ", prob_n, ", ",
          prob_k, "]", ", num_groups = ", num_groups,
          ", group_size = ", group_size, ", prob_m_split = ", prob_m_split,
          ", thread_m_blocks = ", thread_m_blocks,
          ", thread_n_blocks = ", thread_n_blocks,
          ", thread_k_blocks = ", thread_k_blocks,
          ", num_threads = ", num_threads, ", num_bits = ", num_bits);
    }

    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         (small_input_part || tuned_output)
                             ? max_shared_mem
                             : max_shared_mem_new);

    bool part_use_atomic_add =
        use_atomic_add && div_ceil(prob_m_split, 64) * prob_n <= 2048;

    // avoid ">>>" being formatted to "> > >"
    // clang-format off
    kernel<<<blocks, num_threads, max_shared_mem_new, stream>>>(
        A_ptr, B_ptr, C_ptr, C_tmp_ptr, bias_ptr, b_s_ptr, g_s_ptr, zp_ptr,
        prob_m_split, prob_n, prob_k, lda, locks, has_bias, part_use_atomic_add,
        use_fp32_reduce, max_shared_mem_new);
    // clang-format on

    A_ptr += prob_m_split * (lda / 8);
    C_ptr += prob_m_split * (prob_n / 8);
    rest_m -= prob_m_split;
  }
}

}  // namespace marlin

torch::stable::Tensor marlin_gemm(
    torch::stable::Tensor& a, std::optional<torch::stable::Tensor> c_or_none,
    torch::stable::Tensor& b_q_weight,
    std::optional<torch::stable::Tensor> const& b_bias_or_none,
    torch::stable::Tensor& b_scales,
    std::optional<torch::stable::Tensor> const& global_scale_or_none,
    std::optional<torch::stable::Tensor> const& b_zeros_or_none,
    torch::stable::Tensor& workspace, vllm::ScalarTypeId const& b_type_id,
    int64_t size_m, int64_t size_n, int64_t size_k, bool use_atomic_add,
    bool use_fp32_reduce, bool is_zp_float) {
  vllm::ScalarTypeId a_type_id, c_type_id, s_type_id;

  auto c_scalar_type = a.scalar_type();
  if (a.scalar_type() == torch::headeronly::ScalarType::Half) {
    a_type_id = vllm::kFloat16.id();
    c_type_id = vllm::kFloat16.id();
  } else if (a.scalar_type() == torch::headeronly::ScalarType::BFloat16) {
    a_type_id = vllm::kBFloat16.id();
    c_type_id = vllm::kBFloat16.id();
  } else {
    STD_TORCH_CHECK(false, "`a` must be float16 or bfloat16");
  }

  s_type_id = c_type_id;
  if (b_type_id == vllm::kFE2M1f.id()) {
    if (b_scales.scalar_type() ==
        torch::headeronly::ScalarType::Float8_e4m3fn) {
      s_type_id = vllm::kFE4M3fn.id();
    } else if (b_scales.scalar_type() ==
               torch::headeronly::ScalarType::Float8_e8m0fnu) {
      s_type_id = vllm::kFE8M0fnu.id();
    } else {
      STD_TORCH_CHECK(
          false, "When b_type = float4_e2m1f, b_scale scalar type must be",
          "float8_e4m3fn (for NVFP4) or float8_e8m0fnu (for MXFP4).");
    }
  } else if (b_type_id == vllm::kFE4M3fn.id() &&
             b_scales.scalar_type() ==
                 torch::headeronly::ScalarType::Float8_e8m0fnu) {
    s_type_id = vllm::kFE8M0fnu.id();
  }

  vllm::ScalarType a_type = vllm::ScalarType::from_id(a_type_id);
  vllm::ScalarType b_type = vllm::ScalarType::from_id(b_type_id);
  vllm::ScalarType c_type = vllm::ScalarType::from_id(c_type_id);
  vllm::ScalarType s_type = vllm::ScalarType::from_id(s_type_id);

  int pack_factor = 32 / b_type.size_bits();

  // Verify A
  STD_TORCH_CHECK(a.size(0) == size_m,
                  "Shape mismatch: a.size(0) = ", a.size(0),
                  ", size_m = ", size_m);
  STD_TORCH_CHECK(a.size(1) == size_k,
                  "Shape mismatch: a.size(1) = ", a.size(1),
                  ", size_k = ", size_k);

  // Verify B
  STD_TORCH_CHECK(
      size_k % MARLIN_NAMESPACE_NAME::tile_size == 0, "size_k = ", size_k,
      " is not divisible by tile_size = ", MARLIN_NAMESPACE_NAME::tile_size);
  STD_TORCH_CHECK(
      (size_k / MARLIN_NAMESPACE_NAME::tile_size) == b_q_weight.size(0),
      "Shape mismatch: b_q_weight.size(0) = ", b_q_weight.size(0),
      ", size_k = ", size_k,
      ", tile_size = ", MARLIN_NAMESPACE_NAME::tile_size);
  STD_TORCH_CHECK(
      b_q_weight.size(1) % MARLIN_NAMESPACE_NAME::tile_size == 0,
      "b_q_weight.size(1) = ", b_q_weight.size(1),
      " is not divisible by tile_size = ", MARLIN_NAMESPACE_NAME::tile_size);
  int actual_size_n =
      (b_q_weight.size(1) / MARLIN_NAMESPACE_NAME::tile_size) * pack_factor;
  STD_TORCH_CHECK(size_n == actual_size_n, "size_n = ", size_n,
                  ", actual_size_n = ", actual_size_n);

  // Verify device and strides
  STD_TORCH_CHECK(a.device().is_cuda(), "A is not on GPU");
  STD_TORCH_CHECK(a.stride(1) == 1, "A.stride(1) is not 1");
  // We use int4 (16 bytes) to load A, so A must aligned to 16 bytes
  STD_TORCH_CHECK(a.stride(0) % 8 == 0, "A.stride(0) must divisible by 8");
  STD_TORCH_CHECK(((uint64_t)a.const_data_ptr()) % 16 == 0,
                  "A must aligned to 16 bytes");

  STD_TORCH_CHECK(b_q_weight.device().is_cuda(), "b_q_weight is not on GPU");
  STD_TORCH_CHECK(b_q_weight.is_contiguous(), "b_q_weight is not contiguous");

  STD_TORCH_CHECK(b_scales.device().is_cuda(), "b_scales is not on GPU");
  STD_TORCH_CHECK(b_scales.is_contiguous(), "b_scales is not contiguous");

  const auto device = a.device();

  // thread_k: `k` size of a thread_tile in `weights` (can usually be left as
  // auto -1)
  int thread_k = -1;
  // thread_n: `n` size of a thread_tile in `weights` (can usually be left as
  // auto -1)
  int thread_n = -1;
  // sms: number of SMs to use for the kernel
  int sms = -1;
  const int32_t device_index = a.get_device_index();
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device_index);

  // Alloc buffers
  torch::stable::accelerator::DeviceGuard device_guard(device_index);
  torch::stable::Tensor c;
  if (c_or_none.has_value()) {
    c = c_or_none.value();
    STD_TORCH_CHECK(c.device().is_cuda(), "c is not on GPU");
    STD_TORCH_CHECK(c.is_contiguous(), "c is not contiguous");
    STD_TORCH_CHECK(c.size(0) == size_m,
                    "Shape mismatch: c.size(0) = ", c.size(0),
                    ", size_m = ", size_m);
    STD_TORCH_CHECK(c.size(1) == size_n,
                    "Shape mismatch: c.size(1) = ", c.size(1),
                    ", size_n = ", size_n);
  } else {
    c = torch::stable::empty({size_m, size_n}, c_scalar_type, std::nullopt,
                             device);
  }
  if (size_m == 0) return c;

  // Alloc C tmp buffer that is going to be used for the global reduce
  torch::stable::Tensor c_tmp;
  if (use_fp32_reduce) {
    int max_m_block_size = (size_m + 16 - 1) / 16 * 16;
    max_m_block_size = min(max_m_block_size, 64);
    int max_c_tmp_size =
        sms * max_m_block_size * MARLIN_NAMESPACE_NAME::max_thread_n;
    c_tmp = torch::stable::empty({max_c_tmp_size},
                                 torch::headeronly::ScalarType::Float,
                                 std::nullopt, device);
  } else {
    c_tmp = torch::stable::empty({0}, torch::headeronly::ScalarType::Float,
                                 std::nullopt, device);
  }

  // Detect group size.
  int num_groups = -1;
  int group_size = -1;

  int rank = b_scales.dim();
  STD_TORCH_CHECK(rank == 2, "b_scales rank = ", rank, " is not 2");
  STD_TORCH_CHECK(b_scales.size(1) == size_n,
                  "b_scales dim 1 = ", b_scales.size(1),
                  " is not size_n = ", size_n);
  num_groups = b_scales.size(0);

  if (num_groups > 1) {
    STD_TORCH_CHECK(
        size_k % num_groups == 0, "size_k = ", size_k,
        ", is not divisible by b_scales.size(0) = ", b_scales.size(0));
    group_size = size_k / num_groups;
  } else {
    group_size = -1;
  }

  torch::stable::Tensor global_scale;
  if (global_scale_or_none.has_value()) {
    global_scale = global_scale_or_none.value();
    STD_TORCH_CHECK(b_type == vllm::kFE2M1f && s_type == vllm::kFE4M3fn,
                    "global_scale can only be used for nvfp4 format.");
  } else {
    global_scale = torch::stable::empty(
        {0}, torch::headeronly::ScalarType::Float, std::nullopt, device);
    STD_TORCH_CHECK(
        !(b_type == vllm::kFE2M1f && s_type == vllm::kFE4M3fn),
        "the global_scale parameter must be passed for nvfp4 format.");
  }

  bool has_bias = b_bias_or_none.has_value();
  torch::stable::Tensor b_bias;
  if (has_bias) {
    b_bias = b_bias_or_none.value();
    STD_TORCH_CHECK(b_bias.device().is_cuda(), "b_bias is not on GPU");
    STD_TORCH_CHECK(b_bias.is_contiguous(), "b_bias is not contiguous");
    STD_TORCH_CHECK(b_bias.size(0) == size_n, "b_bias.size(0) != size_n");
    STD_TORCH_CHECK(b_bias.stride(0) == 1, "b_bias.stride(0) != 1");
  } else {
    b_bias = torch::stable::empty({0}, c_scalar_type, std::nullopt, device);
  }

  torch::stable::Tensor b_zeros;
  if (b_zeros_or_none.has_value()) {
    b_zeros = b_zeros_or_none.value();
    STD_TORCH_CHECK(b_zeros.device().is_cuda(), "b_zeros is not on GPU");
    STD_TORCH_CHECK(b_zeros.is_contiguous(), "b_zeros is not contiguous");
  } else {
    b_zeros = torch::stable::empty({0}, c_scalar_type, std::nullopt, device);
  }
  bool has_zp = b_zeros.size(-1) > 0;
  if (has_zp) {
    STD_TORCH_CHECK(
        b_type == vllm::kU4 || b_type == vllm::kU8,
        "b_type must be u4 or u8 when has_zp = True. Got = ", b_type.str());
  } else {
    STD_TORCH_CHECK(b_type == vllm::kU4B8 || b_type == vllm::kU8B128 ||
                        b_type == vllm::kS4 || b_type == vllm::kS8 ||
                        b_type == vllm::kFE4M3fn || b_type == vllm::kFE2M1f,
                    "b_type must be uint4b8, uint8b128, int4, int8, "
                    "float8_e4m3fn or float4_e2m1f when has_zp = False. Got = ",
                    b_type.str());
  }

  if (has_zp && is_zp_float) {
    STD_TORCH_CHECK(
        a.scalar_type() == torch::headeronly::ScalarType::Half,
        "Computation type must be float16 (half) when using float zero "
        "points.");
  }

  // Verify b_zeros
  if (has_zp) {
    int rank = b_zeros.dim();
    STD_TORCH_CHECK(rank == 2, "b_zeros rank = ", rank, " is not 2");
    if (is_zp_float) {
      STD_TORCH_CHECK(b_zeros.size(1) == size_n,
                      "b_zeros dim 1 = ", b_zeros.size(1),
                      " is not size_n = ", size_n);
      STD_TORCH_CHECK(num_groups == b_zeros.size(0),
                      "b_zeros dim 0 = ", b_zeros.size(0),
                      " is not num_groups = ", num_groups);
      STD_TORCH_CHECK(num_groups != -1, "num_groups must be != -1");
    } else {
      STD_TORCH_CHECK(b_zeros.size(0) == num_groups,
                      "b_zeros dim 0 = ", b_zeros.size(0),
                      " is not num_groups = ", num_groups);
      STD_TORCH_CHECK(b_zeros.size(1) == size_n / pack_factor,
                      "b_zeros dim 1 = ", b_zeros.size(1),
                      " is not size_n / pack_factor = ", size_n / pack_factor);
    }
  }

  // Verify workspace size
  STD_TORCH_CHECK(size_n % MARLIN_NAMESPACE_NAME::min_thread_n == 0,
                  "size_n = ", size_n, ", is not divisible by min_thread_n = ",
                  MARLIN_NAMESPACE_NAME::min_thread_n);

  int min_workspace_size = sms;
  STD_TORCH_CHECK(workspace.numel() >= min_workspace_size,
                  "workspace.numel = ", workspace.numel(),
                  " is below min_workspace_size = ", min_workspace_size);

  STD_TORCH_CHECK(
      global_scale.scalar_type() == torch::headeronly::ScalarType::Float,
      "scalar type of global_scale must be float");
  STD_TORCH_CHECK(a.scalar_type() == c.scalar_type(),
                  "scalar type of a must be the same with c");

  marlin::marlin_mm(
      a.const_data_ptr(), b_q_weight.const_data_ptr(), c.mutable_data_ptr(),
      c_tmp.mutable_data_ptr(), b_bias.mutable_data_ptr(),
      b_scales.mutable_data_ptr(), global_scale.mutable_data_ptr(),
      b_zeros.mutable_data_ptr(), size_m, size_n, size_k, a.stride(0),
      workspace.mutable_data_ptr(), workspace.numel(), a_type, b_type, c_type,
      s_type, has_bias, has_zp, num_groups, group_size, device_index,
      get_current_cuda_stream(device_index), thread_k, thread_n, sms,
      use_atomic_add, use_fp32_reduce, is_zp_float);

  return c;
}

#endif

STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, m) {
  m.impl("marlin_gemm", TORCH_BOX(&marlin_gemm));
}
