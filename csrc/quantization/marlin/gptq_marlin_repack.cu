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
__global__ void gptq_marlin_repack_kernel(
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
      static_cast<size_t>(size_k / pack_factor) * static_cast<size_t>(size_n);
  size_t const out_expert_stride =
      static_cast<size_t>(size_k / target_tile_k_size) *
      static_cast<size_t>(size_n * target_tile_k_size / pack_factor);

  // Wait until the next thread tile has been loaded to shared memory.
  auto wait_for_stage = [&]() {
    cp_async_wait<repack_stages - 2>();
    __syncthreads();
  };

  extern __shared__ int4 sh[];

  int4* sh_pipe_ptr = sh;

  constexpr int tile_ints = target_tile_k_size / pack_factor;

  constexpr int stage_n_threads = target_tile_n_size / 4;
  constexpr int stage_k_threads = tile_ints;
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

      int4* sh_ptr = sh_pipe_ptr + stage_size * pipe;

      if (threadIdx.x < stage_size) {
        auto k_id = threadIdx.x / stage_n_threads;
        auto n_id = threadIdx.x % stage_n_threads;

        int first_k = k_tile_id * target_tile_k_size;
        int first_k_packed = first_k / pack_factor;

        size_t in_idx =
            static_cast<size_t>(first_k_packed + k_id) *
                static_cast<size_t>(size_n) +
            static_cast<size_t>(first_n + (n_id * 4));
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

      constexpr int sh_stride = target_tile_n_size;
      constexpr uint32_t mask = (1 << num_bits) - 1;

      int4* sh_stage_ptr = sh_pipe_ptr + stage_size * pipe;
      uint32_t* sh_stage_int_ptr = reinterpret_cast<uint32_t*>(sh_stage_ptr);

      uint32_t vals[8];

      uint32_t b1_vals[tile_ints];
      uint32_t b2_vals[tile_ints];

#pragma unroll
      for (int i = 0; i < tile_ints; i++) {
        b1_vals[i] = sh_stage_int_ptr[cur_n + sh_stride * i];
        b2_vals[i] = sh_stage_int_ptr[cur_n + 8 + sh_stride * i];
      }

#pragma unroll
      for (int i = 0; i < 4; i++) {
        int cur_elem = tc_row + tc_offsets[i];
        int cur_int = cur_elem / pack_factor;
        int cur_pos = cur_elem % pack_factor;

        vals[i] = (b1_vals[cur_int] >> (cur_pos * num_bits)) & mask;
        vals[4 + i] = (b2_vals[cur_int] >> (cur_pos * num_bits)) & mask;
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

// Direct row-major ([E, N, K / pack_factor]) -> Marlin repack kernels.
// Avoids materializing a transposed intermediate copy when weights are stored
// row-major along N (FP4, MXFP4, FP8, MXFP8).
template <int num_bits, int k_tiles_per_block, int smem_cols>
__device__ __forceinline__ void pack_row_major_smem_to_marlin(
    uint32_t const (&smem_w)[64][smem_cols], uint32_t* __restrict__ out_ptr,
    size_t n_tiles, size_t n_tile, size_t k_tile_base) {
  constexpr int pack_factor = 32 / num_bits;
  constexpr int tile_ints = tile_k_size / pack_factor;
  constexpr size_t tile_elems = tile_k_size * tile_n_size / pack_factor;

  const int tid = threadIdx.x;  // 0..127
  const int th_id = tid >> 2;          // 0..31
  const int warp_id = tid & 3;         // 0..3
  const int tc_col = th_id >> 2;       // 0..7
  const int tc_row = (th_id & 3) * 2;  // 0, 2, 4, 6
  const int cur_n = warp_id * 16 + tc_col;

#pragma unroll
  for (int kt = 0; kt < k_tiles_per_block; ++kt) {
    const size_t k_tile_id = k_tile_base + static_cast<size_t>(kt);
    const size_t out_off = (k_tile_id * n_tiles + n_tile) * tile_elems;
    const int col_base = kt * tile_ints;

    if constexpr (num_bits == 4) {
      const int sh = tc_row * 4;
      const uint32_t b1_0 = smem_w[cur_n][col_base + 0];
      const uint32_t b1_1 = smem_w[cur_n][col_base + 1];
      const uint32_t b2_0 = smem_w[cur_n + 8][col_base + 0];
      const uint32_t b2_1 = smem_w[cur_n + 8][col_base + 1];

      const uint32_t v0 = (b1_0 >> sh) & 0xFu;
      const uint32_t v1 = (b1_0 >> (sh + 4)) & 0xFu;
      const uint32_t v2 = (b1_1 >> sh) & 0xFu;
      const uint32_t v3 = (b1_1 >> (sh + 4)) & 0xFu;
      const uint32_t v4 = (b2_0 >> sh) & 0xFu;
      const uint32_t v5 = (b2_0 >> (sh + 4)) & 0xFu;
      const uint32_t v6 = (b2_1 >> sh) & 0xFu;
      const uint32_t v7 = (b2_1 >> (sh + 4)) & 0xFu;

      const uint32_t res = v0 | (v2 << 4) | (v4 << 8) | (v6 << 12) |
                           (v1 << 16) | (v3 << 20) | (v5 << 24) | (v7 << 28);
      out_ptr[out_off + tid] = res;
    } else {
      const int half_k = tc_row >> 2;   // 0 or 1
      const int sh = (tc_row & 2) * 8;  // 0 or 16
      const uint32_t b1_0 = smem_w[cur_n][col_base + half_k];
      const uint32_t b1_2 = smem_w[cur_n][col_base + half_k + 2];
      const uint32_t b2_0 = smem_w[cur_n + 8][col_base + half_k];
      const uint32_t b2_2 = smem_w[cur_n + 8][col_base + half_k + 2];

      const uint32_t v0 = (b1_0 >> sh) & 0xFFu;
      const uint32_t v1 = (b1_0 >> (sh + 8)) & 0xFFu;
      const uint32_t v2 = (b1_2 >> sh) & 0xFFu;
      const uint32_t v3 = (b1_2 >> (sh + 8)) & 0xFFu;
      const uint32_t v4 = (b2_0 >> sh) & 0xFFu;
      const uint32_t v5 = (b2_0 >> (sh + 8)) & 0xFFu;
      const uint32_t v6 = (b2_2 >> sh) & 0xFFu;
      const uint32_t v7 = (b2_2 >> (sh + 8)) & 0xFFu;

      const uint32_t res1 = v0 | (v2 << 8) | (v1 << 16) | (v3 << 24);
      const uint32_t res2 = v4 | (v6 << 8) | (v5 << 16) | (v7 << 24);
      reinterpret_cast<uint2*>(out_ptr + out_off)[tid] =
          make_uint2(res1, res2);
    }
  }
}

template <int num_bits>
__global__ void __launch_bounds__(128, 8)
gptq_marlin_repack_row_major_vec4_kernel(
    uint4 const* __restrict__ raw_u4, uint32_t* __restrict__ out_ptr,
    int size_k, int size_n, int64_t num_experts) {
  constexpr int pack_factor = 32 / num_bits;
  constexpr int k_tiles_per_block = (num_bits == 4) ? 4 : 2;

  __shared__ uint32_t smem_w[64][9];

  const int tid = threadIdx.x;
  const int row = tid >> 1;
  const int c4 = tid & 1;

  const size_t n_tiles = static_cast<size_t>(size_n / tile_n_size);
  const size_t k_chunks =
      static_cast<size_t>(size_k / (tile_k_size * k_tiles_per_block));
  const size_t blocks_per_expert = n_tiles * k_chunks;
  const int64_t total_work =
      num_experts * static_cast<int64_t>(blocks_per_expert);

  const size_t row_u4_stride = static_cast<size_t>(size_k / (pack_factor * 4));
  const size_t in_expert_u4_stride =
      static_cast<size_t>(size_n) * row_u4_stride;
  const size_t out_expert_stride =
      static_cast<size_t>(size_k / tile_k_size) *
      static_cast<size_t>(size_n * tile_k_size / pack_factor);

  for (int64_t work = blockIdx.x; work < total_work; work += gridDim.x) {
    const size_t expert_id =
        static_cast<size_t>(work / static_cast<int64_t>(blocks_per_expert));
    const size_t local_bid =
        static_cast<size_t>(work % static_cast<int64_t>(blocks_per_expert));
    const size_t k_chunk = local_bid % k_chunks;
    const size_t n_tile = local_bid / k_chunks;

    const size_t src_row = n_tile * 64 + static_cast<size_t>(row);
    const uint4 v = raw_u4[expert_id * in_expert_u4_stride +
                           src_row * row_u4_stride + k_chunk * 2 + c4];

    const int base_c = c4 * 4;
    smem_w[row][base_c + 0] = v.x;
    smem_w[row][base_c + 1] = v.y;
    smem_w[row][base_c + 2] = v.z;
    smem_w[row][base_c + 3] = v.w;

    __syncthreads();

    pack_row_major_smem_to_marlin<num_bits, k_tiles_per_block, 9>(
        smem_w, out_ptr + expert_id * out_expert_stride, n_tiles, n_tile,
        k_chunk * k_tiles_per_block);

    if (work + gridDim.x < total_work) {
      __syncthreads();
    }
  }
}

template <int num_bits>
__global__ void __launch_bounds__(128, 8)
gptq_marlin_repack_row_major_generic_kernel(
    uint32_t const* __restrict__ raw_u32, uint32_t* __restrict__ out_ptr,
    int size_k, int size_n, int64_t num_experts) {
  constexpr int pack_factor = 32 / num_bits;
  constexpr int tile_ints = tile_k_size / pack_factor;
  constexpr int smem_cols = tile_ints + 1;

  __shared__ uint32_t smem_w[64][smem_cols];

  const int tid = threadIdx.x;
  const size_t n_tiles = static_cast<size_t>(size_n / tile_n_size);
  const size_t k_tiles = static_cast<size_t>(size_k / tile_k_size);
  const size_t blocks_per_expert = n_tiles * k_tiles;
  const int64_t total_work =
      num_experts * static_cast<int64_t>(blocks_per_expert);

  const size_t row_u32_stride = static_cast<size_t>(size_k / pack_factor);
  const size_t in_expert_stride = static_cast<size_t>(size_n) * row_u32_stride;
  const size_t out_expert_stride =
      k_tiles * static_cast<size_t>(size_n * tile_k_size / pack_factor);

  for (int64_t work = blockIdx.x; work < total_work; work += gridDim.x) {
    const size_t expert_id =
        static_cast<size_t>(work / static_cast<int64_t>(blocks_per_expert));
    const size_t local_bid =
        static_cast<size_t>(work % static_cast<int64_t>(blocks_per_expert));
    const size_t k_tile = local_bid % k_tiles;
    const size_t n_tile = local_bid / k_tiles;

    uint32_t const* cur_in = raw_u32 + expert_id * in_expert_stride;
    if constexpr (num_bits == 4) {
      const int row = tid >> 1;
      const int col = tid & 1;
      const size_t src_row = n_tile * 64 + static_cast<size_t>(row);
      smem_w[row][col] =
          cur_in[src_row * row_u32_stride + k_tile * tile_ints + col];
    } else {
      const int row_off = tid >> 2;
      const int col = tid & 3;
#pragma unroll
      for (int r = 0; r < 64; r += 32) {
        const int row = r + row_off;
        const size_t src_row = n_tile * 64 + static_cast<size_t>(row);
        smem_w[row][col] =
            cur_in[src_row * row_u32_stride + k_tile * tile_ints + col];
      }
    }

    __syncthreads();

    pack_row_major_smem_to_marlin<num_bits, 1, smem_cols>(
        smem_w, out_ptr + expert_id * out_expert_stride, n_tiles, n_tile,
        k_tile);

    if (work + gridDim.x < total_work) {
      __syncthreads();
    }
  }
}

template <int num_bits>
void launch_gptq_marlin_repack_kmajor(uint32_t const* b_q_weight_ptr,
                                      uint32_t* out_ptr, int size_k, int size_n,
                                      int64_t num_experts, int sms,
                                      cudaStream_t stream) {
  constexpr int pack_factor = 32 / num_bits;
  constexpr int tile_ints = tile_k_size / pack_factor;
  constexpr int stage_size = tile_ints * (tile_n_size / 4);
  constexpr int smem_bytes =
      stage_size * repack_stages * static_cast<int>(sizeof(int4));

  int const k_tiles = size_k / tile_k_size;
  int const blocks_y = static_cast<int>(std::min<int64_t>(num_experts, 65535));
  int const target_blocks_x =
      (num_experts == 1) ? sms : div_ceil(sms * 4, blocks_y);
  int const blocks_x = std::min(k_tiles, std::max(1, target_blocks_x));

  dim3 grid(blocks_x, blocks_y);
  gptq_marlin_repack_kernel<repack_threads, num_bits>
      <<<grid, repack_threads, smem_bytes, stream>>>(
          b_q_weight_ptr, out_ptr, size_k, size_n, num_experts);
}

template <int num_bits>
void launch_gptq_marlin_repack_row_major(uint32_t const* b_q_weight_ptr,
                                         uint32_t* out_ptr, int size_k,
                                         int size_n, int64_t num_experts,
                                         int sms, cudaStream_t stream) {
  constexpr int k_tiles_vec4 = (num_bits == 4) ? 4 : 2;
  constexpr int k_chunk_elems = tile_k_size * k_tiles_vec4;
  bool const aligned_16 =
      (reinterpret_cast<uintptr_t>(b_q_weight_ptr) & 15u) == 0;
  int64_t const n_tiles = size_n / tile_n_size;
  int64_t const max_blocks = static_cast<int64_t>(sms) * 16;

  if (aligned_16 && (size_k % k_chunk_elems == 0)) {
    int64_t const total_work =
        num_experts * n_tiles * static_cast<int64_t>(size_k / k_chunk_elems);
    int const blocks =
        static_cast<int>(std::min<int64_t>(total_work, max_blocks));
    gptq_marlin_repack_row_major_vec4_kernel<num_bits>
        <<<blocks, 128, 0, stream>>>(
            reinterpret_cast<uint4 const*>(b_q_weight_ptr), out_ptr, size_k,
            size_n, num_experts);
  } else {
    int64_t const total_work =
        num_experts * n_tiles * static_cast<int64_t>(size_k / tile_k_size);
    int const blocks =
        static_cast<int>(std::min<int64_t>(total_work, max_blocks));
    gptq_marlin_repack_row_major_generic_kernel<num_bits>
        <<<blocks, 128, 0, stream>>>(b_q_weight_ptr, out_ptr, size_k, size_n,
                                     num_experts);
  }
}

}  // namespace marlin

torch::stable::Tensor gptq_marlin_repack(torch::stable::Tensor& b_q_weight,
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
  int64_t const k_packed = size_k / pack_factor;

  int64_t const ndim = b_q_weight.dim();
  STD_TORCH_CHECK(ndim == 2 || ndim == 3,
                  "b_q_weight must be 2D or 3D. Got ndim = ", ndim);
  bool const is_3d = (ndim == 3);
  int64_t const num_experts = is_3d ? b_q_weight.size(0) : 1;
  int64_t const k_dim = is_3d ? 1 : 0;
  int64_t const n_dim = is_3d ? 2 : 1;

  STD_TORCH_CHECK(k_packed == b_q_weight.size(k_dim),
                  "Shape mismatch: b_q_weight.size(", k_dim,
                  ") = ", b_q_weight.size(k_dim), ", size_k = ", size_k,
                  ", pack_factor = ", pack_factor);
  STD_TORCH_CHECK(b_q_weight.size(n_dim) == size_n, "b_q_weight.size(", n_dim,
                  ") = ", b_q_weight.size(n_dim), " is not size_n = ", size_n);

  STD_TORCH_CHECK(b_q_weight.is_cuda(), "b_q_weight is not on GPU");
  STD_TORCH_CHECK(
      b_q_weight.scalar_type() == torch::headeronly::ScalarType::Int,
      "b_q_weight type is not kInt");

  bool const is_kmajor = b_q_weight.is_contiguous();
  bool const is_row_major =
      !is_kmajor && (b_q_weight.stride(k_dim) == 1) &&
      (b_q_weight.stride(n_dim) == k_packed) &&
      (!is_3d || num_experts <= 1 ||
       b_q_weight.stride(0) == size_n * k_packed);
  STD_TORCH_CHECK(
      is_kmajor || is_row_major,
      "b_q_weight must be contiguous or transposed-contiguous "
      "(row-major [..., size_n, size_k / pack_factor])");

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

  if (is_row_major) {
    if (num_bits == 4) {
      marlin::launch_gptq_marlin_repack_row_major<4>(
          b_q_weight_ptr, out_ptr, size_k, size_n, num_experts, sms, stream);
    } else {
      marlin::launch_gptq_marlin_repack_row_major<8>(
          b_q_weight_ptr, out_ptr, size_k, size_n, num_experts, sms, stream);
    }
  } else {
    if (num_bits == 4) {
      marlin::launch_gptq_marlin_repack_kmajor<4>(
          b_q_weight_ptr, out_ptr, size_k, size_n, num_experts, sms, stream);
    } else {
      marlin::launch_gptq_marlin_repack_kmajor<8>(
          b_q_weight_ptr, out_ptr, size_k, size_n, num_experts, sms, stream);
    }
  }

  return out;
}

STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, m) {
  m.impl("gptq_marlin_repack", TORCH_BOX(&gptq_marlin_repack));
}
