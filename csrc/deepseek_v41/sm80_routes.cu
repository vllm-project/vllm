// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Split DeepSeek-V4.1's MXFP4 Marlin routes into 64-row and 16-row tiles.
#include <cub/block/block_scan.cuh>
#include <torch/csrc/stable/library.h>

#include <tuple>

#include "torch_utils.h"

namespace {
using torch::headeronly::ScalarType;
using torch::stable::Tensor;

constexpr int kExperts = 384, kTopK = 6, kMaxTokens = 4096;
constexpr int kChunk = 256, kLarge = 64, kSmall = 16;
constexpr int kPrefixThreads = 128;
static_assert(kMaxTokens * kTopK <= kPrefixThreads * kChunk);

struct Routes {
  const void* ids;
  bool wide;
  __device__ int expert(int i) const {
    const int64_t id = wide ? static_cast<const int64_t*>(ids)[i]
                            : static_cast<const int32_t*>(ids)[i];
    return id >= 0 && id < kExperts ? static_cast<int>(id) : -1;
  }
};

struct Place {
  int base, large_rows, tail, count;
};

// Rank each route within its chunk. Each warp contributes one bit per
// lane to the expert's mask, including when all routes hit one expert.
__global__ void route_hist(Routes ids, int n, int* hist, int* local) {
  constexpr int kWarps = kChunk / 32;
  __shared__ unsigned bits[kWarps][kExperts];
  const int t = threadIdx.x, i = blockIdx.x * kChunk + t;
  const int lane = t % 32, warp = t / 32;
  for (int j = t; j < kWarps * kExperts; j += kChunk) {
    bits[j / kExperts][j % kExperts] = 0u;
  }
  __syncthreads();
  const int id = i < n ? ids.expert(i) : -1;
  if (id >= 0) {
    atomicOr(&bits[warp][id], 1u << lane);
  }
  __syncthreads();
  if (id >= 0) {
    int rank = __popc(bits[warp][id] & ((1u << lane) - 1));
#pragma unroll
    for (int w = 0; w < kWarps - 1; ++w) {
      if (w < warp) {
        rank += __popc(bits[w][id]);
      }
    }
    local[i] = rank;
  }
  for (int e = t; e < kExperts; e += kChunk) {
    int count = 0;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      count += __popc(bits[w][e]);
    }
    hist[blockIdx.x * kExperts + e] = count;
  }
}

// Prefix each expert's ranks over chunks in input order.
__global__ void route_prefix(int* hist, int chunks, Place* meta) {
  using Scan = cub::BlockScan<int, kPrefixThreads>;
  __shared__ Scan::TempStorage scratch;
  const int i = threadIdx.x, e = blockIdx.x;
  const int val = i < chunks ? hist[i * kExperts + e] : 0;
  int rank, total;
  Scan(scratch).ExclusiveSum(val, rank, total);
  if (i < chunks) {
    hist[i * kExperts + e] = rank;
  }
  if (i == 0) {
    meta[e].count = total;
  }
}

// A remainder of 1..16 moves to one small tile. Pack the two independent
// scans into one int: at most 768 large tiles and 384 small tiles.
__global__ void route_place(Place* meta, int* padded, int cap) {
  using Scan = cub::BlockScan<int, kExperts>;
  __shared__ Scan::TempStorage scratch;
  const int e = threadIdx.x, n = meta[e].count;
  const int rem = n % kLarge;
  const int large = n / kLarge + (rem > kSmall);
  const int small = rem > 0 && rem <= kSmall;
  int prefix, total;
  Scan(scratch).ExclusiveSum(large + (small << 16), prefix, total);
  meta[e] = {kLarge * (prefix & 65535), kLarge * large,
             cap + kSmall * (prefix >> 16), n};
  if (e == 0) {
    padded[0] = kLarge * (total & 65535);
    padded[1] = kSmall * (total >> 16);
  }
}

__global__ void route_scatter(Routes ids, int n, const int* hist,
                              const int* local, const Place* meta, int* sorted,
                              int* labels, int cap, int chunks) {
  const int t = threadIdx.x;
  if (blockIdx.x < chunks) {
    const int i = blockIdx.x * kChunk + t;
    const int e = i < n ? ids.expert(i) : -1;
    if (e < 0) {
      return;
    }
    const Place p = meta[e];
    const int rank = hist[blockIdx.x * kExperts + e] + local[i];
    sorted[rank < p.large_rows ? p.base + rank : p.tail + rank - p.large_rows] =
        i;
    return;
  }
  // Four experts per block. Write labels and pad only the last tile.
  const int e = (blockIdx.x - chunks) * 4 + t / 64, j = t % 64;
  const Place p = meta[e];
  for (int k = j; k < p.large_rows / kLarge; k += 64) {
    labels[p.base / kLarge + k] = e;
  }
  if (p.count > p.large_rows) {
    if (j == 0) {
      labels[cap / kLarge + (p.tail - cap) / kSmall] = e;
    }
    if (j >= p.count - p.large_rows && j < kSmall) {
      sorted[p.tail + j] = n;
    }
  } else if (j < p.large_rows - p.count) {
    sorted[p.base + p.count + j] = n;
  }
}

std::tuple<Tensor, Tensor, Tensor> split_routes(const Tensor& ids) {
  STD_TORCH_CHECK(ids.is_cuda() && ids.is_contiguous() && ids.dim() == 2 &&
                      ids.size(1) == kTopK && ids.size(0) > 0 &&
                      ids.size(0) <= kMaxTokens,
                  "expected contiguous CUDA topk_ids [1..4096, 6]");
  STD_TORCH_CHECK(ids.scalar_type() == ScalarType::Int ||
                      ids.scalar_type() == ScalarType::Long,
                  "expected int32 or int64 topk_ids");

  const torch::stable::accelerator::DeviceGuard guard(ids.get_device_index());
  const auto stream = get_current_cuda_stream();
  const Routes routes{ids.const_data_ptr(),
                      ids.scalar_type() == ScalarType::Long};
  const int n = ids.numel(), chunks = (n + kChunk - 1) / kChunk;
  // Fixed split points keep both tile counts on the GPU. Marlin reads
  // only the schedule prefixes specified by padded[0] and padded[1].
  const int cap = (n + (kExperts + 1) * (kLarge - 1)) / kLarge * kLarge;
  auto allocate = [&](int size) {
    return torch::stable::new_empty(ids, {size}, ScalarType::Int);
  };
  auto sorted = allocate(cap + kExperts * kSmall);
  auto labels = allocate(cap / kLarge + kExperts);
  auto padded = allocate(2);
  static_assert(sizeof(Place) == 4 * sizeof(int));
  auto scratch = allocate(chunks * kExperts + n + 4 * kExperts);
  int* hist = scratch.mutable_data_ptr<int>();
  int* local = hist + chunks * kExperts;
  auto* meta = reinterpret_cast<Place*>(local + n);

  route_hist<<<chunks, kChunk, 0, stream>>>(routes, n, hist, local);
  route_prefix<<<kExperts, kPrefixThreads, 0, stream>>>(hist, chunks, meta);
  route_place<<<1, kExperts, 0, stream>>>(meta, padded.mutable_data_ptr<int>(),
                                          cap);
  route_scatter<<<chunks + kExperts / 4, kChunk, 0, stream>>>(
      routes, n, hist, local, meta, sorted.mutable_data_ptr<int>(),
      labels.mutable_data_ptr<int>(), cap, chunks);
  const auto error = cudaGetLastError();
  STD_TORCH_CHECK(error == cudaSuccess,
                  "SM80 route launch failed: ", cudaGetErrorString(error));
  return {sorted, labels, padded};
}
}  // namespace

STABLE_TORCH_LIBRARY_FRAGMENT(_C, ops) {
  ops.def("dsv41_sm80_routes(Tensor topk_ids) -> (Tensor, Tensor, Tensor)");
}
STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, ops) {
  ops.impl("dsv41_sm80_routes", TORCH_BOX(&split_routes));
}
