// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include "hisparse_index.cuh"
#include "torch_utils.h"

#include <torch/csrc/stable/library.h>

#include <cuda_runtime.h>
#include <cub/block/block_scan.cuh>
#include <cub/device/device_radix_sort.cuh>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <optional>
#include <tuple>

namespace {

using vllm::hisparse::get_physical_hot_row;
using vllm::hisparse::store_hot_index;
using vllm::hisparse::translate_topk_entry;

constexpr int kMaxBatchSize = 256;
constexpr int kTopK = 2051;
constexpr int kWidth = 513;
constexpr int kBlock = 2112;
constexpr int kSlots = 4102;
constexpr int kPacked = 2048;
constexpr int kShards = 64;
constexpr int kThreads = 128;
constexpr int kGroupsPerBank = kSlots / 4;
constexpr int kKeyShift = 26;
constexpr uint32_t kHostKeyMask = (1u << kKeyShift) - 1;
constexpr int kUnmapped = 0x7f7f7f7f;
constexpr int kCapacity = 1;
constexpr int kUnsupported = 2;

struct Args {
  const int* logical;
  const int* requests;
  const int* states;
  const int* source;
  const int* resident;
  const int* hot;
  int* slot_hosts;
  uint32_t* slot_age;
  int* raw;
  int* output;
  int* valid_counts;
  const int* valid_queries;
  const int* host_epoch;
  const int* leased;
  int* owners;
  int* bank;
  uint32_t* input_keys;
  uint32_t* sorted_keys;
  void* sort_temp;
  int* swap_src;
  int* swap_dst;
  int* swap_counts;
  int* miss_total;
  int* planned_rows;
  int* planned_counts;
  int* status;
  int* step_error;
  unsigned long long* swap_stats;
  int* bank_seen;
  int* shard_bounds;
  int* locations;
  int* miss_ranks;
  int* miss_offsets;
  int* available;
  int* evict_order;
  const int* lru_queue;
  int* next_lru_queue;
  int* queue_ranks;
  uint64_t* queue_tile_counts;
  int rows;
  int batch_capacity;
  int queue_size;
  int queue_blocks;
  int requests_size;
  int frame;
  int logical_stride;
  int output_stride;
  int valid_stride;
  int source_stride;
  int source_width;
  int source_rows;
  int resident_stride;
  int resident_width;
  int resident_rows;
  int hot_stride;
  int attention_block_stride;
  int host_rows;
  int slots_per_bank;
};

__device__ __forceinline__ int lower_bound(const uint32_t* keys, int n,
                                           uint32_t target) {
  int a = 0;
  int b = n;
  while (a < b) {
    int m = (a + b) / 2;
    if (keys[m] < target)
      a = m + 1;
    else
      b = m;
  }
  return a;
}

__global__ void route(Args p) {
  const int q = blockIdx.x;
  const int lane = threadIdx.x;
  const int req = p.requests[q];
  int state = -1;
  int hot0 = -1;
  int hot1 = -1;
  if (q < *p.valid_queries && req >= 0 && req < p.requests_size) {
    state = p.states[req];
    hot0 = p.hot[req * p.hot_stride];
    hot1 = p.hot[req * p.hot_stride + 1];
  }

  if (lane == 0) {
    const bool active = state >= 0 && state < p.batch_capacity && hot0 > 0 &&
                        hot1 > 0 && p.leased[req] != 0;
    p.bank[q] = active ? state : -1;
    if (active && atomicCAS(p.bank_seen + state, -1, q) != -1)
      atomicOr(p.status, kUnsupported);
  }
  __syncthreads();
  int valid = 0;
  const int* positions = p.logical + q * p.logical_stride;
  for (int group = lane; group < kWidth; group += blockDim.x) {
    const int entry = q * kWidth + group;
    const int first = group * 4;
    const int token = state >= 0 ? positions[first] : -1;
    int32_t resident_row;
    const int32_t host = translate_topk_entry(
        token, req, state, p.source, p.resident, p.host_rows, p.source_stride,
        p.source_rows, p.source_width, kBlock, p.resident_stride,
        p.resident_rows, p.resident_width, kBlock, resident_row);
    const bool host_backed =
        resident_row < 0 && host >= 0 && host + 3 < p.host_rows;
    uint32_t key = UINT_MAX;
    if (token >= 0 && token % 4 != 0) atomicOr(p.status, kUnsupported);
    if (host_backed) {
      // The causal tail can be partial only on a resident page.
      const uint32_t host_group = host / 4;
      if (p.bank[q] < 0 || first + 3 >= kTopK || host_group >= kHostKeyMask) {
        atomicOr(p.status, kUnsupported);
      } else {
        key = ((host_group % kShards) << kKeyShift) | host_group;
      }
    }
    for (int j = 0; j < 4 && first + j < kTopK; ++j) {
      const int col = first + j;
      const int item = state >= 0 ? positions[col] : -1;
      if ((host_backed && item < 0) ||
          (item >= 0 && (token < 0 || ((host_backed || resident_row >= 0) &&
                                       item != token + j)))) {
        atomicOr(p.status, kUnsupported);
      }
      valid += item >= 0 && (resident_row >= 0 || host_backed);
      p.planned_rows[q * kTopK + col] =
          item >= 0 && resident_row >= 0 ? resident_row + j : -1;
    }
    p.input_keys[entry] = key;
    p.locations[entry] = kUnmapped;
  }

  using Reduce = cub::BlockScan<int, kThreads>;
  __shared__ typename Reduce::TempStorage temp;
  int unused, count;
  Reduce(temp).ExclusiveSum(valid, unused, count);
  if (lane == 0) p.planned_counts[q] = count;
}

__device__ __forceinline__ bool previous_owner(const Args& p, int q,
                                               int state) {
  const int* owner = p.owners + state * 3;
  const int* hot_blocks = p.hot + p.requests[q] * p.hot_stride;
  return owner[0] != 0 && owner[0] == p.frame - 1 &&
         owner[1] == hot_blocks[0] && owner[2] == hot_blocks[1];
}

__device__ __forceinline__ int physical_slot(const Args& p, int slot) {
  const int q = slot / p.slots_per_bank;
  const int row = (slot % p.slots_per_bank) * 4;
  return get_physical_hot_row(p.hot, p.requests[q], p.hot_stride, kBlock, row);
}

__device__ __forceinline__ int slot_tag(const Args& p, int slot) {
  return p.bank[slot / p.slots_per_bank] * kGroupsPerBank +
         slot % p.slots_per_bank;
}

__global__ void find_shard_bounds(Args p) {
  const int shard = threadIdx.x;
  if (shard <= kShards) {
    const uint32_t key =
        shard == kShards ? UINT_MAX : uint32_t(shard) << kKeyShift;
    p.shard_bounds[shard] = lower_bound(p.sorted_keys, p.rows * kWidth, key);
  }
}

__device__ __forceinline__ int find_group(const Args& p, uint32_t key) {
  const int shard = key >> kKeyShift;
  const int begin = p.shard_bounds[shard];
  const int end = p.shard_bounds[shard + 1];
  return begin + lower_bound(p.sorted_keys + begin, end - begin, key);
}

__global__ void plan_misses(Args p) {
  const int shard = blockIdx.x;
  const int begin = p.shard_bounds[shard];
  const int end = p.shard_bounds[shard + 1];
  using Scan = cub::BlockScan<int, kThreads>;
  __shared__ typename Scan::TempStorage temp;
  int misses = 0;
  for (int tile = begin; tile < end; tile += kThreads) {
    const int i = tile + threadIdx.x;
    const bool miss =
        i < end && (i == begin || p.sorted_keys[i - 1] != p.sorted_keys[i]) &&
        p.locations[i] == kUnmapped;
    int rank, total;
    Scan(temp).ExclusiveSum(int(miss), rank, total);
    if (i < end) p.miss_ranks[i] = miss ? misses + rank : -1;
    misses += total;
    __syncthreads();
  }
  if (threadIdx.x == 0) p.miss_offsets[shard] = misses;
}

// Queue entries are stable request-state slot IDs. A step can reorder the
// query rows or transfer ownership of the backing hot pages.
constexpr int kQueueThreads = 256;
constexpr int kPrefixThreads = 512;
constexpr int kPrefixItems = 3;
constexpr int kCountBits = 19;
constexpr uint64_t kCountMask = (1ull << kCountBits) - 1;
static_assert(kMaxBatchSize * kGroupsPerBank <= kCountMask);
static_assert(kMaxBatchSize * kGroupsPerBank <=
              kQueueThreads * kPrefixThreads * kPrefixItems);
static_assert(3 * kCountBits <= 64);

enum SlotClass { kEmpty, kCold, kHit, kInactive };

__device__ __forceinline__ int queue_live_slot(const Args& p, int tag) {
  const int q = p.bank_seen[tag / kGroupsPerBank];
  const int group = tag % kGroupsPerBank;
  return q >= 0 && group < p.slots_per_bank ? q * p.slots_per_bank + group : -1;
}

__device__ __forceinline__ int class_count(uint64_t counts, int kind) {
  return (counts >> (kind * kCountBits)) & kCountMask;
}

__global__ void probe_queue_tiles(Args p) {
  const int i = blockIdx.x * kQueueThreads + threadIdx.x;
  const int slot = i < p.queue_size ? queue_live_slot(p, p.lru_queue[i]) : -1;
  int kind = kInactive;
  if (slot >= 0) {
    kind = kEmpty;
    const int q = slot / p.slots_per_bank;
    if (previous_owner(p, q, p.bank[q])) {
      const int tag = p.lru_queue[i];
      const int host = p.slot_hosts[tag];
      if (host >= 0 &&
          p.slot_age[tag] >= uint32_t(p.host_epoch[(host * 4) / kBlock])) {
        kind = kCold;
        const uint32_t key = (uint32_t(host % kShards) << kKeyShift) | host;
        const int first = find_group(p, key);
        if (first < p.shard_bounds[(key >> kKeyShift) + 1] &&
            p.sorted_keys[first] == key) {
          atomicMin(p.locations + first, slot);
          kind = kHit;
        }
      }
    }
  }

  using Scan = cub::BlockScan<uint64_t, kQueueThreads>;
  __shared__ typename Scan::TempStorage scratch;
  uint64_t prefix, total;
  const uint64_t increment =
      kind == kInactive ? 0 : 1ull << (kind * kCountBits);
  Scan(scratch).ExclusiveSum(increment, prefix, total);
  if (threadIdx.x == 0) p.queue_tile_counts[blockIdx.x] = total;
  if (i < p.queue_size) {
    const int rank = kind == kInactive
                         ? threadIdx.x - class_count(prefix, kEmpty) -
                               class_count(prefix, kCold) -
                               class_count(prefix, kHit)
                         : class_count(prefix, kind);
    p.queue_ranks[i] = (kind << kCountBits) | rank;
  }
}

template <int ItemsPerThread>
__global__ void prefix_queue_tiles(Args p) {
  using Scan = cub::BlockScan<uint64_t, kPrefixThreads>;
  __shared__ typename Scan::TempStorage scratch;
  const int first_tile = threadIdx.x * ItemsPerThread;
  uint64_t count[ItemsPerThread], prefix[ItemsPerThread], total;
#pragma unroll
  for (int i = 0; i < ItemsPerThread; ++i) {
    const int tile = first_tile + i;
    count[i] = tile < p.queue_blocks ? p.queue_tile_counts[tile] : 0;
  }
  Scan(scratch).ExclusiveSum(count, prefix, total);
#pragma unroll
  for (int i = 0; i < ItemsPerThread; ++i) {
    const int tile = first_tile + i;
    if (tile < p.queue_blocks) p.queue_tile_counts[tile] = prefix[i];
  }
  if (threadIdx.x == 0) p.queue_tile_counts[p.queue_blocks] = total;
}

__global__ void admit(Args p) {
  const int shard = threadIdx.x;
  using Scan = cub::BlockScan<int, kShards>;
  __shared__ typename Scan::TempStorage temp;
  int prefix, total;
  Scan(temp).ExclusiveSum(p.miss_offsets[shard], prefix, total);
  p.miss_offsets[shard] = prefix;
  if (shard == 0) {
    *p.miss_total = total;
    const uint64_t counts = p.queue_tile_counts[p.queue_blocks];
    *p.available = class_count(counts, kEmpty) + class_count(counts, kCold);
    if (total > *p.available || total > p.rows * kPacked / 4)
      atomicOr(p.status, kCapacity);
  }
}

__global__ void rebuild_queue(Args p) {
  const int i = blockIdx.x * kQueueThreads + threadIdx.x;
  if (i >= p.queue_size) return;
  const int tag = p.lru_queue[i];
  if (*p.status != 0) {
    // The caller always swaps the queue buffers after submitting the op.
    p.next_lru_queue[i] = tag;
    return;
  }
  const int info = p.queue_ranks[i];
  const int kind = info >> kCountBits;
  const int local = info & kCountMask;
  const uint64_t preceding = p.queue_tile_counts[blockIdx.x];
  const uint64_t totals = p.queue_tile_counts[p.queue_blocks];
  const int empty = class_count(totals, kEmpty);
  const int candidates = empty + class_count(totals, kCold);
  const int hits = class_count(totals, kHit);
  const int misses = *p.miss_total;
  int dst;
  if (kind == kInactive) {
    const int active_before = class_count(preceding, kEmpty) +
                              class_count(preceding, kCold) +
                              class_count(preceding, kHit);
    dst =
        candidates + hits + blockIdx.x * kQueueThreads - active_before + local;
  } else {
    const int rank = class_count(preceding, kind) + local;
    if (kind == kHit) {
      p.slot_age[tag] = p.frame;
      dst = candidates + rank;
    } else {
      const int candidate = (kind == kEmpty ? 0 : empty) + rank;
      if (candidate < misses) {
        p.evict_order[candidate] = queue_live_slot(p, tag);
        dst = candidates - misses + candidate;
      } else {
        if (kind == kEmpty) {
          p.slot_hosts[tag] = -1;
          p.slot_age[tag] = 0;
        }
        dst = candidate - misses;
      }
    }
  }
  p.next_lru_queue[dst] = tag;
}

__global__ void commit_misses(Args p) {
  if (*p.status != 0) return;
  const int shard = blockIdx.x;
  const int begin = p.shard_bounds[shard];
  const int end = p.shard_bounds[shard + 1];
  for (int i = begin + threadIdx.x; i < end; i += blockDim.x) {
    const int rank = p.miss_ranks[i];
    if (rank < 0) continue;
    const int entry = p.miss_offsets[shard] + rank;
    const int slot = p.evict_order[entry];
    const int host = p.sorted_keys[i] & kHostKeyMask;
    const int tag = slot_tag(p, slot);
    const int physical = physical_slot(p, slot);
    p.locations[i] = slot;
    p.slot_hosts[tag] = host;
    p.slot_age[tag] = p.frame;
    for (int j = 0; j < 4; ++j) {
      p.swap_src[entry * 4 + j] = host * 4 + j;
      p.swap_dst[entry * 4 + j] = physical + j;
    }
  }
}

__global__ void publish_plan(Args p) {
  const int q = blockIdx.x;
  const int status = *p.status;
  if (status != 0) {
    if (threadIdx.x == 0) {
      p.swap_counts[q] = 0;
      if (q == 0) atomicOr(p.step_error, status);
      p.valid_counts[q * p.valid_stride] = 0;
    }
    for (int col = threadIdx.x; col < kTopK; col += blockDim.x) {
      p.raw[q * kTopK + col] = -1;
      p.output[q * p.output_stride + col] = -1;
    }
    return;
  }
  if (threadIdx.x == 0) {
    p.swap_counts[q] = max(0, min(kPacked, *p.miss_total * 4 - q * kPacked));
    if (q == 0 && p.swap_stats != nullptr) {
      // Count each transferred row once; duplicate references are hits.
      const int host_rows = p.shard_bounds[kShards] * 4;
      const int misses = *p.miss_total * 4;
      const int hits = host_rows - misses;

      atomicAdd(&p.swap_stats[0], static_cast<unsigned long long>(hits));
      atomicAdd(&p.swap_stats[1], static_cast<unsigned long long>(misses));
    }
  }
  const int base = q * kTopK;
  int32_t* raw = p.raw + base;
  int32_t* output = p.output + q * p.output_stride;
  for (int group = threadIdx.x; group < kWidth; group += blockDim.x) {
    const uint32_t key = p.input_keys[q * kWidth + group];
    const int host_row =
        key == UINT_MAX ? -1
                        : physical_slot(p, p.locations[find_group(p, key)]);
    const int first = group * 4;
    for (int j = 0; j < 4 && first + j < kTopK; ++j) {
      const int col = first + j;
      const int row = host_row < 0 ? p.planned_rows[base + col] : host_row + j;
      store_hot_index(raw, output, col, row, kBlock, p.attention_block_stride);
    }
  }
  if (threadIdx.x == 0) {
    p.valid_counts[q * p.valid_stride] = p.planned_counts[q];
    if (p.bank[q] >= 0) {
      int* owner = p.owners + p.bank[q] * 3;
      const int* blocks = p.hot + p.requests[q] * p.hot_stride;
      owner[0] = p.frame;
      owner[1] = blocks[0];
      owner[2] = blocks[1];
    }
  }
}

cudaError_t layer_sort_bytes(size_t* size, int batch_capacity,
                             cudaStream_t stream) {
  return cub::DeviceRadixSort::SortKeys(
      nullptr, *size, static_cast<const uint32_t*>(nullptr),
      static_cast<uint32_t*>(nullptr), batch_capacity * kWidth, 0, 32, stream);
}

cudaError_t layer_plan(const Args& p, size_t size, cudaStream_t stream) {
  if (auto err = cudaMemsetAsync(p.status, 0, sizeof(int), stream);
      err != cudaSuccess)
    return err;
  if (auto err = cudaMemsetAsync(p.bank_seen, -1,
                                 p.batch_capacity * sizeof(int), stream);
      err != cudaSuccess)
    return err;

  route<<<p.rows, kThreads, 0, stream>>>(p);
  size_t sort_bytes = size;
  auto result = cub::DeviceRadixSort::SortKeys(p.sort_temp, sort_bytes,
                                               p.input_keys, p.sorted_keys,
                                               p.rows * kWidth, 0, 32, stream);
  if (result != cudaSuccess) return result;
  find_shard_bounds<<<1, kThreads, 0, stream>>>(p);

  probe_queue_tiles<<<p.queue_blocks, kQueueThreads, 0, stream>>>(p);
  if (p.queue_blocks <= kPrefixThreads) {
    prefix_queue_tiles<1><<<1, kPrefixThreads, 0, stream>>>(p);
  } else {
    prefix_queue_tiles<kPrefixItems><<<1, kPrefixThreads, 0, stream>>>(p);
  }
  plan_misses<<<kShards, kThreads, 0, stream>>>(p);
  admit<<<1, kShards, 0, stream>>>(p);
  return cudaPeekAtLastError();
}

cudaError_t layer_commit(const Args& p, cudaStream_t stream) {
  rebuild_queue<<<p.queue_blocks, kQueueThreads, 0, stream>>>(p);
  commit_misses<<<kShards, kThreads, 0, stream>>>(p);
  publish_plan<<<p.rows, kThreads, 0, stream>>>(p);
  return cudaPeekAtLastError();
}

using Tensor = torch::stable::Tensor;
using TensorList = std::vector<Tensor>;

struct WorkspaceLayout {
  explicit WorkspaceLayout(int capacity)
      : batch_capacity(capacity),
        queue_size(capacity * kGroupsPerBank),
        queue_blocks((queue_size + kQueueThreads - 1) / kQueueThreads) {}

  const int batch_capacity;
  const int queue_size;
  const int queue_blocks;
  int size = 0;
  int reserve(int words) {
    const int offset = size;
    size += words;
    return offset;
  }

  // Status, miss count, and capacity are visible to the Python resolver.
  const int diagnostics = reserve(4);
  const int tile_counts = reserve(2 * (queue_blocks + 1));
  const int bank = reserve(batch_capacity);
  const int bank_seen = reserve(batch_capacity);
  const int input_keys = reserve(batch_capacity * kWidth);
  const int sorted_keys = reserve(batch_capacity * kWidth);
  const int planned_rows = reserve(batch_capacity * kTopK);
  const int planned_counts = reserve(batch_capacity);
  const int shard_bounds = reserve(kShards + 1);
  const int locations = reserve(batch_capacity * kWidth);
  const int miss_ranks = reserve(batch_capacity * kWidth);
  const int miss_offsets = reserve(kShards);
  const int evict_order = reserve(queue_size);
  const int queue_ranks = reserve(queue_size);
};

std::tuple<int64_t, int64_t> layer_lru_workspace(const Tensor& anchor,
                                                 int64_t batch_capacity) {
  STD_TORCH_CHECK(batch_capacity > 0 && batch_capacity <= kMaxBatchSize,
                  "Invalid HiSparse layer LRU batch capacity");
  const WorkspaceLayout layout(static_cast<int>(batch_capacity));
  const torch::stable::accelerator::DeviceGuard guard(
      anchor.get_device_index());
  size_t bytes = 0;
  const auto error = layer_sort_bytes(&bytes, layout.batch_capacity,
                                      get_current_cuda_stream());
  STD_TORCH_CHECK(error == cudaSuccess, cudaGetErrorString(error));
  return {layout.size, bytes};
}

void hisparse_layer_lru(const Tensor& logical, const Tensor& requests,
                        const Tensor& request_states, const Tensor& source,
                        const Tensor& resident, const Tensor& hot,
                        const Tensor& valid_queries, const Tensor& host_epoch,
                        const Tensor& leased, const TensorList& cache,
                        const TensorList& output, const Tensor& scratch,
                        const Tensor& sort_temp, int64_t frame,
                        int64_t attention_stride, int64_t host_rows,
                        int64_t slots_per_bank, const Tensor& step_error,
                        std::optional<Tensor> const& swap_stats) {
  using Scalar = torch::headeronly::ScalarType;
  const auto device = logical.get_device_index();
  const auto check = [device](const Tensor& t, Scalar dtype, int64_t minimum) {
    STD_TORCH_CHECK(t.is_cuda() && t.get_device_index() == device &&
                        t.scalar_type() == dtype && t.numel() >= minimum &&
                        t.dim() > 0 && (t.dim() == 1 || t.stride(-1) == 1),
                    "Invalid HiSparse layer LRU tensor");
  };
  STD_TORCH_CHECK(
      logical.dim() == 2 && logical.size(1) == kTopK && logical.size(0) > 0 &&
          frame > 0 && frame <= INT_MAX && attention_stride > 0 &&
          attention_stride <= INT_MAX && host_rows > 0 &&
          host_rows <= INT_MAX && slots_per_bank > 0 &&
          slots_per_bank <= kGroupsPerBank && requests.is_contiguous() &&
          request_states.is_contiguous() && host_epoch.is_contiguous() &&
          leased.is_contiguous() && source.dim() == 2 && resident.dim() == 2 &&
          hot.dim() == 2 && hot.size(1) >= 2 && cache.size() == 5 &&
          output.size() == 6,
      "Invalid HiSparse layer LRU arguments");
  const Tensor& owners = cache[4];
  STD_TORCH_CHECK(owners.dim() == 2 && owners.size(1) == 3 &&
                      owners.size(0) >= logical.size(0) &&
                      owners.size(0) <= kMaxBatchSize,
                  "Invalid HiSparse layer LRU batch capacity");
  const WorkspaceLayout layout(static_cast<int>(owners.size(0)));
  const int rows = logical.size(0);
  const int request_count = request_states.numel();
  check(logical, Scalar::Int, rows * kTopK);
  check(requests, Scalar::Int, rows);
  check(request_states, Scalar::Int, 1);
  check(source, Scalar::Int, 1);
  check(resident, Scalar::Int, 1);
  check(hot, Scalar::Int, 2);
  check(valid_queries, Scalar::Int, 1);
  check(host_epoch, Scalar::Int, (host_rows + kBlock - 1) / kBlock);
  check(leased, Scalar::Int, request_count);
  for (size_t i = 0; i < cache.size(); ++i) {
    check(cache[i], i == 1 ? Scalar::UInt32 : Scalar::Int,
          i == 4 ? layout.batch_capacity * 3 : layout.queue_size);
    STD_TORCH_CHECK(cache[i].is_contiguous(),
                    "LRU cache buffers must be contiguous");
  }
  constexpr int kOutputWidths[] = {kTopK, kTopK, 1, kPacked, kPacked, 1};
  for (size_t i = 0; i < output.size(); ++i) {
    check(output[i], Scalar::Int, rows * kOutputWidths[i]);
    STD_TORCH_CHECK(i == 1 || i == 2 || output[i].is_contiguous(),
                    "LRU output buffers must be contiguous");
  }
  STD_TORCH_CHECK(output[1].dim() == 2 && output[1].size(0) >= rows &&
                      output[1].size(1) == kTopK && output[2].dim() == 1 &&
                      output[2].size(0) >= rows,
                  "Invalid HiSparse layer LRU output shape");
  check(scratch, Scalar::Int, layout.size);
  check(sort_temp, Scalar::Byte, 1);
  check(step_error, Scalar::Int, 1);
  unsigned long long* stats_ptr = nullptr;
  if (swap_stats.has_value()) {
    auto const& st = swap_stats.value();
    check(st, Scalar::UInt64, 2);
    STD_TORCH_CHECK(
        st.is_contiguous() && st.dim() == 1 && st.numel() == 2,
        "swap_stats must be a contiguous two-element uint64 CUDA tensor");
    stats_ptr = static_cast<unsigned long long*>(st.mutable_data_ptr());
  }

  int32_t* work = scratch.mutable_data_ptr<int32_t>();
  const auto input = [](const Tensor& t) {
    return t.const_data_ptr<int32_t>();
  };
  const auto buffer = [](const Tensor& t) {
    return t.mutable_data_ptr<int32_t>();
  };
  const Args p{
      input(logical),
      input(requests),
      input(request_states),
      input(source),
      input(resident),
      input(hot),
      buffer(cache[0]),
      cache[1].mutable_data_ptr<uint32_t>(),
      buffer(output[0]),
      buffer(output[1]),
      buffer(output[2]),
      input(valid_queries),
      input(host_epoch),
      input(leased),
      buffer(cache[4]),
      work + layout.bank,
      reinterpret_cast<uint32_t*>(work + layout.input_keys),
      reinterpret_cast<uint32_t*>(work + layout.sorted_keys),
      sort_temp.mutable_data_ptr(),
      buffer(output[3]),
      buffer(output[4]),
      buffer(output[5]),
      work + 1,
      work + layout.planned_rows,
      work + layout.planned_counts,
      work,
      buffer(step_error),
      stats_ptr,
      work + layout.bank_seen,
      work + layout.shard_bounds,
      work + layout.locations,
      work + layout.miss_ranks,
      work + layout.miss_offsets,
      work + 2,
      work + layout.evict_order,
      input(cache[2]),
      buffer(cache[3]),
      work + layout.queue_ranks,
      reinterpret_cast<uint64_t*>(work + layout.tile_counts),
      rows,
      layout.batch_capacity,
      layout.queue_size,
      layout.queue_blocks,
      static_cast<int>(std::min(
          {static_cast<int64_t>(request_count), hot.size(0), source.size(0)})),
      static_cast<int>(frame),
      static_cast<int>(logical.stride(0)),
      static_cast<int>(output[1].stride(0)),
      static_cast<int>(output[2].stride(0)),
      static_cast<int>(source.stride(0)),
      static_cast<int>(source.size(1)),
      static_cast<int>(source.size(0)),
      static_cast<int>(resident.stride(0)),
      static_cast<int>(resident.size(1)),
      static_cast<int>(resident.size(0)),
      static_cast<int>(hot.stride(0)),
      static_cast<int>(attention_stride),
      static_cast<int>(host_rows),
      static_cast<int>(slots_per_bank),
  };
  const torch::stable::accelerator::DeviceGuard guard(device);
  const auto stream = get_current_cuda_stream();
  auto error = layer_plan(p, sort_temp.numel(), stream);
  STD_TORCH_CHECK(error == cudaSuccess, cudaGetErrorString(error));
  error = layer_commit(p, stream);
  STD_TORCH_CHECK(error == cudaSuccess, cudaGetErrorString(error));
}

}  // namespace

STABLE_TORCH_LIBRARY_FRAGMENT(_C_cache_ops, layer_lru) {
  layer_lru.def(
      "hisparse_layer_lru_workspace(Tensor anchor, int batch_capacity) -> "
      "(int, int)");
  layer_lru.def(
      "hisparse_layer_lru(Tensor logical, Tensor requests, Tensor states, "
      "Tensor source, Tensor resident, Tensor hot, Tensor valid_queries, "
      "Tensor host_epoch, Tensor leased, Tensor(a!)[] cache, Tensor(b!)[] "
      "output, "
      "Tensor(c!) scratch, Tensor(d!) sort_temp, int frame, int "
      "attention_stride, "
      "int host_rows, int slots_per_bank, Tensor(e!) step_error, "
      "Tensor(f!)? swap_stats=None) -> ()");
}

STABLE_TORCH_LIBRARY_IMPL(_C_cache_ops, CUDA, layer_lru) {
  layer_lru.impl("hisparse_layer_lru_workspace",
                 TORCH_BOX(&layer_lru_workspace));
  layer_lru.impl("hisparse_layer_lru", TORCH_BOX(&hisparse_layer_lru));
}
