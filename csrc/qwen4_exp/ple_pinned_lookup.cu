// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Persistent 128-bit vectorized CUDA pinned-host (UVA) PLE lookup kernel.

#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>

#include "../torch_utils.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <limits>

namespace {

inline void check_cuda_err(cudaError_t err, const char* msg) {
  STD_TORCH_CHECK(err == cudaSuccess, msg, ": ", cudaGetErrorString(err));
}

template <bool kStreaming>
__device__ __forceinline__ uint4 load_vec16(const uint4* __restrict__ ptr) {
  if constexpr (kStreaming) {
    return __ldcs(ptr);
  } else {
    return *ptr;
  }
}

template <bool kStreaming>
__global__ void __launch_bounds__(256)
    ple_pinned_lookup_128b_kernel(const uint4* __restrict__ weight_u4,
                                  const int64_t* __restrict__ ids,
                                  uint4* __restrict__ output_u4,
                                  int64_t num_rows, int64_t shard_start,
                                  int64_t shard_end) {
  // 32 quarter-warps (8 threads/row) copy one 128B row (8 x uint4) each.
  const int grp_local = threadIdx.x >> 3;
  const int lane8 = threadIdx.x & 7;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 32;

  for (int64_t row = static_cast<int64_t>(blockIdx.x) * 32 + grp_local;
       row < num_rows; row += stride) {
    const int64_t gid = ids[row];
    uint4 val = make_uint4(0u, 0u, 0u, 0u);
    if (gid >= shard_start && gid < shard_end) {
      const int64_t lid = gid - shard_start;
      val = load_vec16<kStreaming>(weight_u4 + lid * 8 + lane8);
    }
    output_u4[row * 8 + lane8] = val;
  }
}

template <bool kStreaming>
__global__ void __launch_bounds__(256) ple_pinned_lookup_vec16_generic_kernel(
    const uint4* __restrict__ weight_u4, const int64_t* __restrict__ ids,
    uint4* __restrict__ output_u4, int64_t num_rows, int64_t vecs_per_row,
    int64_t shard_start, int64_t shard_end) {
  // One warp (32 threads) per row for any 16B-aligned row_bytes != 128.
  const int warp_local = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 8;

  for (int64_t row = static_cast<int64_t>(blockIdx.x) * 8 + warp_local;
       row < num_rows; row += stride) {
    const int64_t gid = ids[row];
    const bool in_range = (gid >= shard_start && gid < shard_end);
    const int64_t lid = in_range ? (gid - shard_start) : 0;
    const uint4* src_row = weight_u4 + lid * vecs_per_row;
    uint4* dst_row = output_u4 + row * vecs_per_row;

    for (int64_t c = lane; c < vecs_per_row; c += 32) {
      uint4 val = make_uint4(0u, 0u, 0u, 0u);
      if (in_range) {
        val = load_vec16<kStreaming>(src_row + c);
      }
      dst_row[c] = val;
    }
  }
}

template <bool kStreaming>
void launch_ple_pinned_lookup(const uint4* weight_u4, const int64_t* ids_ptr,
                              uint4* output_u4, int64_t num_rows,
                              int64_t row_bytes, int64_t shard_start,
                              int64_t shard_end, int64_t cap,
                              cudaStream_t stream) {
  const int64_t rows_per_cta = (row_bytes == 128) ? 32 : 8;
  const int64_t needed_ctas = (num_rows - 1) / rows_per_cta + 1;
  const int64_t max_int_grid =
      static_cast<int64_t>(std::numeric_limits<int>::max());
  const int grid =
      static_cast<int>(std::min(needed_ctas, std::min(cap, max_int_grid)));

  if (row_bytes == 128) {
    ple_pinned_lookup_128b_kernel<kStreaming><<<grid, 256, 0, stream>>>(
        weight_u4, ids_ptr, output_u4, num_rows, shard_start, shard_end);
  } else {
    const int64_t vecs_per_row = row_bytes >> 4;
    ple_pinned_lookup_vec16_generic_kernel<kStreaming>
        <<<grid, 256, 0, stream>>>(weight_u4, ids_ptr, output_u4, num_rows,
                                   vecs_per_row, shard_start, shard_end);
  }
  check_cuda_err(cudaGetLastError(),
                 "qwen4_exp_ple_pinned_lookup launch failed");
}

void qwen4_exp_ple_pinned_lookup(const torch::stable::Tensor& uva_weight,
                                 const torch::stable::Tensor& ids,
                                 torch::stable::Tensor& output,
                                 int64_t row_bytes, int64_t shard_start,
                                 int64_t shard_end, int64_t max_ctas,
                                 bool streaming) {
  STD_TORCH_CHECK(uva_weight.is_cuda(), "uva_weight must be a CUDA/UVA tensor");
  STD_TORCH_CHECK(ids.is_cuda(), "ids must be a CUDA tensor");
  STD_TORCH_CHECK(output.is_cuda(), "output must be a CUDA tensor");

  const int32_t dev = output.get_device_index();
  STD_TORCH_CHECK(
      uva_weight.get_device_index() == dev && ids.get_device_index() == dev,
      "uva_weight, ids, and output must be on the same CUDA device");

  STD_TORCH_CHECK(uva_weight.is_contiguous(), "uva_weight must be contiguous");
  STD_TORCH_CHECK(ids.is_contiguous(), "ids must be contiguous");
  STD_TORCH_CHECK(output.is_contiguous(), "output must be contiguous");

  STD_TORCH_CHECK(ids.scalar_type() == torch::headeronly::ScalarType::Long,
                  "ids must be int64");
  STD_TORCH_CHECK(row_bytes > 0 && (row_bytes % 16 == 0),
                  "row_bytes must be positive and a multiple of 16");
  STD_TORCH_CHECK(shard_end >= shard_start, "shard_end must be >= shard_start");

  STD_TORCH_CHECK(
      reinterpret_cast<std::uintptr_t>(uva_weight.data_ptr()) % 16 == 0,
      "uva_weight must be 16-byte aligned");
  STD_TORCH_CHECK(reinterpret_cast<std::uintptr_t>(output.data_ptr()) % 16 == 0,
                  "output must be 16-byte aligned");

  const int64_t num_rows = ids.numel();
  const int64_t shard_rows = shard_end - shard_start;
  const size_t row_bytes_sz = static_cast<size_t>(row_bytes);
  const size_t out_bytes =
      static_cast<size_t>(output.numel()) * output.element_size();
  const size_t w_bytes =
      static_cast<size_t>(uva_weight.numel()) * uva_weight.element_size();

  STD_TORCH_CHECK(out_bytes / row_bytes_sz >= static_cast<size_t>(num_rows),
                  "output buffer is too small for num_rows * row_bytes");
  STD_TORCH_CHECK(w_bytes / row_bytes_sz >= static_cast<size_t>(shard_rows),
                  "uva_weight buffer is too small for (shard_end - "
                  "shard_start) * row_bytes");

  if (num_rows <= 0) {
    return;
  }

  const torch::stable::accelerator::DeviceGuard device_guard(dev);
  const cudaStream_t stream = get_current_cuda_stream(dev);

  const uint4* weight_u4 =
      reinterpret_cast<const uint4*>(uva_weight.data_ptr());
  uint4* output_u4 = reinterpret_cast<uint4*>(output.data_ptr());
  const int64_t* ids_ptr = static_cast<const int64_t*>(ids.data_ptr());

  int64_t cap = max_ctas;
  if (cap <= 0) {
    // Cap default persistent footprint (~10% of SMs, clamped to [8, 32]).
    const cudaDeviceProp* prop = get_device_prop();
    cap = std::clamp<int64_t>(prop->multiProcessorCount / 10, 8, 32);
  }

  if (streaming) {
    launch_ple_pinned_lookup<true>(weight_u4, ids_ptr, output_u4, num_rows,
                                   row_bytes, shard_start, shard_end, cap,
                                   stream);
  } else {
    launch_ple_pinned_lookup<false>(weight_u4, ids_ptr, output_u4, num_rows,
                                    row_bytes, shard_start, shard_end, cap,
                                    stream);
  }
}

STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, m) {
  m.impl("qwen4_exp_ple_pinned_lookup",
         TORCH_BOX(&qwen4_exp_ple_pinned_lookup));
}

}  // namespace
