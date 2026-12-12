// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#pragma once

#include <cstdint>

namespace vllm::hisparse {

// Non-negative x only. Block sizes are powers of two in practice, and integer
// division would otherwise dominate the resolver's per-position instructions.
__device__ __forceinline__ int32_t block_div(int32_t x, int32_t block_size) {
  return (block_size & (block_size - 1)) == 0 ? x >> (__ffs(block_size) - 1)
                                              : x / block_size;
}

__device__ __forceinline__ int32_t block_mod(int32_t x, int32_t block_size) {
  return (block_size & (block_size - 1)) == 0 ? x & (block_size - 1)
                                              : x % block_size;
}

__device__ __forceinline__ int64_t
get_physical_hot_row(const int32_t* hot_block_table, int32_t row,
                     int64_t table_stride, int32_t block_size, int32_t slot) {
  const int32_t block =
      hot_block_table[static_cast<int64_t>(row) * table_stride +
                      block_div(slot, block_size)];
  return static_cast<int64_t>(block) * block_size + block_mod(slot, block_size);
}

__device__ __forceinline__ void store_hot_index(
    int32_t* hot_indices, int32_t* attention_indices, int32_t index,
    int32_t physical_row, int32_t hot_block_size,
    int64_t attention_block_stride) {
  hot_indices[index] = physical_row;
  if (attention_indices != nullptr) {
    attention_indices[index] =
        physical_row < 0
            ? -1
            : block_div(physical_row, hot_block_size) * attention_block_stride +
                  block_mod(physical_row, hot_block_size);
  }
}

// Translate a request-relative top-k position to its device GPU row (-1 when
// the page is not on device) and returns its host row (-1 when not
// host-backed).
__device__ __forceinline__ int32_t translate_topk_entry(
    const int32_t token_index, const int32_t request_row,
    const int32_t state_row, const int32_t* __restrict__ host_block_table,
    const int32_t* __restrict__ device_block_table, const int64_t host_rows,
    const int64_t host_bt_stride, const int32_t host_num_reqs,
    const int32_t host_num_blocks, const int32_t host_block_size,
    const int64_t device_bt_stride, const int32_t device_num_reqs,
    const int32_t device_num_blocks, const int32_t device_block_size,
    int32_t& device_row) {
  int32_t g = token_index;
  device_row = -1;
  if (host_block_table != nullptr) {
    const int32_t host_block =
        token_index >= 0 ? block_div(token_index, host_block_size) : -1;
    if (request_row >= 0 && request_row < host_num_reqs && host_block >= 0 &&
        host_block < host_num_blocks) {
      const int32_t physical_block =
          host_block_table[static_cast<int64_t>(request_row) * host_bt_stride +
                           host_block];
      g = physical_block > 0 ? physical_block * host_block_size +
                                   block_mod(token_index, host_block_size)
                             : -1;
    } else {
      g = -1;
    }
    if (device_block_table != nullptr) {
      const int32_t device_block =
          token_index >= 0 ? block_div(token_index, device_block_size) : -1;
      if (state_row >= 0 && state_row < device_num_reqs && device_block >= 0 &&
          device_block < device_num_blocks) {
        const int32_t physical_block =
            device_block_table[static_cast<int64_t>(state_row) *
                                   device_bt_stride +
                               device_block];
        // Block 0 marks a page read from the host.
        if (physical_block > 0) {
          device_row = physical_block * device_block_size +
                       block_mod(token_index, device_block_size);
        }
      }
    }
  }
  return g >= host_rows ? -1 : g;
}

}  // namespace vllm::hisparse
