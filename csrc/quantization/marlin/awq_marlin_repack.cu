#include "marlin.cuh"

#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>
#include <torch/headeronly/util/Exception.h>

#include <algorithm>
#include <cstdint>

#include "torch_utils.h"

namespace marlin {

template <int const num_threads, int const num_bits>
__global__ void awq_marlin_repack_kernel(
    uint32_t const* __restrict__ b_q_weight_ptr, uint32_t* __restrict__ out_ptr,
    int size_k, int size_n, int64_t num_experts) {
  constexpr int pack_factor = 32 / num_bits;

  constexpr int target_tile_n_size = tile_n_size;
  constexpr int target_tile_k_size = tile_k_size;
  int k_tiles = size_k / target_tile_k_size;
  int n_tiles = size_n / target_tile_n_size;
  int block_k_tiles = div_ceil(k_tiles, gridDim.x);

  auto start_k_tile = blockIdx.x * block_k_tiles;
  if (start_k_tile >= k_tiles) {
    return;
  }

  int finish_k_tile = min(start_k_tile + block_k_tiles, k_tiles);

  size_t const in_expert_stride =
      static_cast<size_t>(size_k) * static_cast<size_t>(size_n / pack_factor);
  size_t const out_expert_stride =
      static_cast<size_t>(size_k / target_tile_k_size) *
      static_cast<size_t>(size_n * target_tile_k_size / pack_factor);

  auto wait_for_stage = [&]() {
    cp_async_wait<repack_stages - 2>();
    __syncthreads();
  };

  extern __shared__ int4 sh[];

  constexpr int tile_n_ints = target_tile_n_size / pack_factor;

  constexpr int stage_n_threads = tile_n_ints / 4;
  constexpr int stage_k_threads = target_tile_k_size;
  constexpr int stage_size = stage_k_threads * stage_n_threads;

  for (int64_t expert_id = blockIdx.y; expert_id < num_experts;
       expert_id += gridDim.y) {
    uint32_t const* cur_in_ptr =
        b_q_weight_ptr + static_cast<size_t>(expert_id) * in_expert_stride;
    uint32_t* cur_out_ptr =
        out_ptr + static_cast<size_t>(expert_id) * out_expert_stride;

    auto fetch_to_shared = [&](int pipe, int k_tile_id, int n_tile_id) {
      if (n_tile_id >= n_tiles) {
        cp_async_fence();
        return;
      }

      int first_n = n_tile_id * target_tile_n_size;
      int first_n_packed = first_n / pack_factor;

      int4* sh_ptr = sh + stage_size * pipe;

      if (threadIdx.x < stage_size) {
        auto k_id = threadIdx.x / stage_n_threads;
        auto n_id = threadIdx.x % stage_n_threads;

        int first_k = k_tile_id * target_tile_k_size;

        size_t in_idx =
            static_cast<size_t>(first_k + k_id) *
                static_cast<size_t>(size_n / pack_factor) +
            static_cast<size_t>(first_n_packed + (n_id * 4));
        cp_async4(&sh_ptr[k_id * stage_n_threads + n_id],
                  reinterpret_cast<int4 const*>(&cur_in_ptr[in_idx]));
      }

      cp_async_fence();
    };

    auto repack_tile = [&](int pipe, int k_tile_id, int n_tile_id) {
      if (n_tile_id >= n_tiles) {
        return;
      }

      auto warp_id = threadIdx.x / 32;
      auto th_id = threadIdx.x % 32;

      if (warp_id >= 4) {
        return;
      }

      int tc_col = th_id / 4;
      int tc_row = (th_id % 4) * 2;

      constexpr int tc_offsets[4] = {0, 1, 8, 9};

      int cur_n = warp_id * 16 + tc_col;
      int cur_n_packed = cur_n / pack_factor;
      int cur_n_pos = cur_n % pack_factor;

      constexpr int sh_stride = tile_n_ints;
      constexpr uint32_t mask = (1 << num_bits) - 1;

      int4* sh_stage_ptr = sh + stage_size * pipe;
      uint32_t* sh_stage_int_ptr = reinterpret_cast<uint32_t*>(sh_stage_ptr);

      int cur_n_pos_unpacked;
      if constexpr (num_bits == 4) {
        constexpr int undo_pack[8] = {0, 4, 1, 5, 2, 6, 3, 7};
        cur_n_pos_unpacked = undo_pack[cur_n_pos];
      } else {
        constexpr int undo_pack[4] = {0, 2, 1, 3};
        cur_n_pos_unpacked = undo_pack[cur_n_pos];
      }

      uint32_t vals[8];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        int cur_elem = tc_row + tc_offsets[i];

        int packed_src_0 =
            sh_stage_int_ptr[cur_n_packed + sh_stride * cur_elem];
        int packed_src_1 = sh_stage_int_ptr[cur_n_packed + (8 / pack_factor) +
                                            sh_stride * cur_elem];

        vals[i] = (packed_src_0 >> (cur_n_pos_unpacked * num_bits)) & mask;
        vals[4 + i] = (packed_src_1 >> (cur_n_pos_unpacked * num_bits)) & mask;
      }

      constexpr size_t tile_elems =
          target_tile_k_size * target_tile_n_size / pack_factor;
      size_t out_offset =
          (static_cast<size_t>(k_tile_id) * static_cast<size_t>(n_tiles) +
           static_cast<size_t>(n_tile_id)) *
          tile_elems;

      if constexpr (num_bits == 4) {
        int pack_idx[8] = {0, 2, 4, 6, 1, 3, 5, 7};

        uint32_t res = 0;
#pragma unroll
        for (int i = 0; i < 8; i++) {
          res |= vals[pack_idx[i]] << (i * 4);
        }

        cur_out_ptr[out_offset + th_id * 4 + warp_id] = res;
      } else {
        constexpr int pack_idx[4] = {0, 2, 1, 3};

        uint32_t res1 = 0;
        uint32_t res2 = 0;
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const int ii = pack_idx[i];
          res1 |= vals[ii] << (i * 8);
          res2 |= vals[4 + ii] << (i * 8);
        }

        cur_out_ptr[out_offset + th_id * 8 + (warp_id * 2) + 0] = res1;
        cur_out_ptr[out_offset + th_id * 8 + (warp_id * 2) + 1] = res2;
      }
    };

    auto start_pipes = [&](int k_tile_id, int n_tile_id) {
#pragma unroll
      for (int pipe = 0; pipe < repack_stages - 1; pipe++) {
        fetch_to_shared(pipe, k_tile_id, n_tile_id + pipe);
      }

      wait_for_stage();
    };
#pragma unroll
    for (int k_tile_id = start_k_tile; k_tile_id < finish_k_tile; k_tile_id++) {
      int n_tile_id = 0;

      start_pipes(k_tile_id, n_tile_id);

      while (n_tile_id < n_tiles) {
#pragma unroll
        for (int pipe = 0; pipe < repack_stages; pipe++) {
          fetch_to_shared((pipe + repack_stages - 1) % repack_stages, k_tile_id,
                          n_tile_id + pipe + repack_stages - 1);
          repack_tile(pipe, k_tile_id, n_tile_id + pipe);
          wait_for_stage();
        }
        n_tile_id += repack_stages;
      }
    }
    if (expert_id + gridDim.y < num_experts) {
      __syncthreads();
    }
  }
}

template <int num_bits>
void launch_awq_marlin_repack(uint32_t const* b_q_weight_ptr, uint32_t* out_ptr,
                              int size_k, int size_n, int64_t num_experts,
                              int sms, cudaStream_t stream) {
  constexpr int pack_factor = 32 / num_bits;
  constexpr int tile_n_ints = tile_n_size / pack_factor;
  constexpr int stage_size = tile_k_size * (tile_n_ints / 4);
  constexpr int smem_bytes =
      stage_size * repack_stages * static_cast<int>(sizeof(int4));

  int const k_tiles = size_k / tile_k_size;
  int const blocks_y = static_cast<int>(std::min<int64_t>(num_experts, 65535));
  int const target_blocks_x =
      (num_experts == 1) ? sms : div_ceil(sms * 4, blocks_y);
  int const blocks_x = std::min(k_tiles, std::max(1, target_blocks_x));

  dim3 grid(blocks_x, blocks_y);
  awq_marlin_repack_kernel<repack_threads, num_bits>
      <<<grid, repack_threads, smem_bytes, stream>>>(
          b_q_weight_ptr, out_ptr, size_k, size_n, num_experts);
}

}  // namespace marlin

torch::stable::Tensor awq_marlin_repack(torch::stable::Tensor& b_q_weight,
                                        int64_t size_k, int64_t size_n,
                                        int64_t num_bits) {
  STD_TORCH_CHECK(size_k >= 0 && size_n >= 0, "size_k and size_n must be "
                  "non-negative. Got size_k = ", size_k, ", size_n = ", size_n);
  STD_TORCH_CHECK(size_k % marlin::tile_k_size == 0, "size_k = ", size_k,
                  " is not divisible by tile_k_size = ", marlin::tile_k_size);
  STD_TORCH_CHECK(size_n % marlin::tile_n_size == 0, "size_n = ", size_n,
                  " is not divisible by tile_n_size = ", marlin::tile_n_size);

  STD_TORCH_CHECK(num_bits == 4 || num_bits == 8,
                  "num_bits must be 4 or 8. Got = ", num_bits);
  int const pack_factor = 32 / num_bits;

  int64_t const ndim = b_q_weight.dim();
  STD_TORCH_CHECK(ndim == 2 || ndim == 3,
                  "b_q_weight must be 2D or 3D. Got ndim = ", ndim);
  bool const is_3d = (ndim == 3);
  int64_t const num_experts = is_3d ? b_q_weight.size(0) : 1;
  int64_t const k_dim = is_3d ? 1 : 0;
  int64_t const n_dim = is_3d ? 2 : 1;

  STD_TORCH_CHECK(b_q_weight.size(k_dim) == size_k, "b_q_weight.size(", k_dim,
                  ") = ", b_q_weight.size(k_dim), " is not size_k = ", size_k);
  STD_TORCH_CHECK((size_n / pack_factor) == b_q_weight.size(n_dim),
                  "Shape mismatch: b_q_weight.size(", n_dim,
                  ") = ", b_q_weight.size(n_dim), ", size_n = ", size_n,
                  ", pack_factor = ", pack_factor);

  STD_TORCH_CHECK(b_q_weight.is_cuda(), "b_q_weight is not on GPU");
  STD_TORCH_CHECK(b_q_weight.is_contiguous(), "b_q_weight is not contiguous");
  STD_TORCH_CHECK(
      b_q_weight.scalar_type() == torch::headeronly::ScalarType::Int,
      "b_q_weight type is not kInt");

  const int32_t device_index = b_q_weight.get_device_index();
  torch::stable::accelerator::DeviceGuard device_guard(device_index);
  const cudaStream_t stream = get_current_cuda_stream(device_index);

  int64_t const out_rows = size_k / marlin::tile_size;
  int64_t const out_cols = size_n * marlin::tile_size / pack_factor;
  torch::stable::Tensor out =
      is_3d
          ? torch::stable::empty({num_experts, out_rows, out_cols},
                                 b_q_weight.scalar_type(), std::nullopt,
                                 b_q_weight.device())
          : torch::stable::empty({out_rows, out_cols}, b_q_weight.scalar_type(),
                                 std::nullopt, b_q_weight.device());

  if (num_experts == 0 || size_k == 0 || size_n == 0) {
    return out;
  }

  uint32_t const* b_q_weight_ptr =
      reinterpret_cast<uint32_t const*>(b_q_weight.const_data_ptr());
  uint32_t* out_ptr = reinterpret_cast<uint32_t*>(out.mutable_data_ptr());

  int sms = 0;
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device_index);

  if (num_bits == 4) {
    marlin::launch_awq_marlin_repack<4>(b_q_weight_ptr, out_ptr, size_k, size_n,
                                        num_experts, sms, stream);
  } else {
    marlin::launch_awq_marlin_repack<8>(b_q_weight_ptr, out_ptr, size_k, size_n,
                                        num_experts, sms, stream);
  }

  return out;
}

STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, m) {
  m.impl("awq_marlin_repack", TORCH_BOX(&awq_marlin_repack));
}
