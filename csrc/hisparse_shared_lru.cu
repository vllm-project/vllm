// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// HiSparse Shared GPU Exact-LRU Hot Pool (backed by MIT-licensed MFlashKV PureLRU).
// Replaces static per-request, per-layer hot-buffer partitions with a single
// GPU-wide shared exact-LRU pool across all active requests and sparse layers.
// Supports unit-level residency (e.g., 4-token / 4 KiB Qwen4 QSA FP8 blocks),
// zero CPU sync on the hot path, and full CUDA Graph capture/replay.

#include "hisparse_purelru.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <memory>
#include <new>
#include <stdexcept>

namespace vllm::hisparse_shared_lru {

using namespace mflashkv::cuda::lru_detail;

struct PureLRU {
    Pool pool{};
    int num_keys;
    int num_slots;
    int max_ctas;
};

namespace {

constexpr int kWarpSize = 32;

__global__ void seed_pool_kernel(Pool p, int slots, int count, bool ordered) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int active = (slots + kBlockSize - 1) / kBlockSize;
    if (i < slots) {
        int slot = ordered ? p.block_slots[i] : i + count;
        if (slot >= slots) slot -= slots;
        p.block_slots[i] = slot;
        if (slot < count && p.slot_key[slot] >= 0) {
            p.directory[p.slot_key[slot]] = make_int2(i, slot);
        } else {
            p.slot_key[slot] = -1;
        }
    } else {
        p.block_slots[i] = -1;
    }
    if (i < p.num_descriptors) {
        p.block_counts[i] = min(kBlockSize, max(0, slots - i * kBlockSize));
        p.order[i] = i;
        p.free_blocks[i] = active + i;
    }
    if (i < kHeaderSize) p.scratch[i] = 0;
    if (i < kCountBuckets) p.scratch[kHeaderSize + p.num_descriptors + i] = -1;
    if (!i) {
        p.control[0] = active;
        p.control[1] = p.num_descriptors - active;
        p.control[2] = p.control[3] = 0;
    }
}

cudaError_t seed_lru_empty(PureLRU* lru, cudaStream_t stream) {
    const Pool& p = lru->pool;
    auto rc = cudaMemsetAsync(p.directory, 0xff, size_t(lru->num_keys) * sizeof(int2), stream);
    if (rc != cudaSuccess) return rc;
    seed_pool_kernel<<<p.num_descriptors, kBlockSize, 0, stream>>>(p, lru->num_slots, 0, false);
    return cudaGetLastError();
}

cudaError_t create_pure_lru(PureLRU** out, int num_keys, int num_slots) {
    const int64_t blocks = (int64_t(num_slots) + kBlockSize - 1) / kBlockSize;
    if (num_keys <= 0 || num_slots <= 0 || (4 * blocks + 8) * kBlockSize > INT_MAX) {
        return cudaErrorInvalidValue;
    }
    int dev = 0, sms = 0, occupancy = 0;
    auto rc = cudaGetDevice(&dev);
    if (rc != cudaSuccess) return rc;
    rc = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    if (rc != cudaSuccess) return rc;
    rc = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occupancy, counted_access_kernel, kThreads, 0);
    if (rc != cudaSuccess) return rc;

    std::unique_ptr<PureLRU> lru(new (std::nothrow) PureLRU);
    if (!lru) return cudaErrorMemoryAllocation;
    lru->num_keys = num_keys;
    lru->num_slots = num_slots;
    lru->max_ctas = std::min(kMaxCtas, sms * occupancy);

    auto& p = lru->pool;
    const int d = static_cast<int>(4 * blocks + 8);
    const size_t scratch = kHeaderSize + d + kCountBuckets + size_t(num_slots);
    const size_t words = 2 * size_t(num_keys) + size_t(d) * kBlockSize + 4 * size_t(d) + 4 +
                         scratch + size_t(num_slots);
    rc = cudaMalloc(&p.directory, words * sizeof(int));
    if (rc != cudaSuccess) return rc;

    p.block_slots = reinterpret_cast<int*>(p.directory + num_keys);
    p.block_counts = p.block_slots + size_t(d) * kBlockSize;
    p.order = p.block_counts + d;
    p.free_blocks = p.order + 2 * size_t(d);
    p.control = p.free_blocks + d;
    p.scratch = p.control + 4;
    p.slot_key = p.scratch + scratch;
    p.num_descriptors = d;

    rc = seed_lru_empty(lru.get(), nullptr);
    if (rc != cudaSuccess) {
        cudaFree(p.directory);
        return rc;
    }
    rc = cudaStreamSynchronize(nullptr);
    if (rc != cudaSuccess) {
        cudaFree(p.directory);
        return rc;
    }
    *out = lru.release();
    return cudaSuccess;
}

void destroy_pure_lru(PureLRU* lru) {
    if (!lru) return;
    cudaFree(lru->pool.directory);
    delete lru;
}

cudaError_t launch_pure_lru_access(PureLRU* lru, const int* keys, const int* count,
                                   int capacity, int* slots, bool* misses,
                                   cudaStream_t stream) {
    Pool p = lru->pool;
    p.evicted_keys = nullptr;
    int limit = std::min(lru->num_slots, capacity);
    const int ctas = std::min(
        lru->max_ctas,
        std::max((limit + kThreads - 1) / kThreads, (p.num_descriptors + 4095) / 4096));
    void* args[] = {&p, &keys, &slots, &misses, &limit, &count};
    return cudaLaunchCooperativeKernel(counted_access_kernel, ctas, kThreads, args, 0, stream);
}

__device__ __forceinline__ int32_t block_div(int32_t x, int32_t block_size) {
    return (block_size & (block_size - 1)) == 0 ? x >> (__ffs(block_size) - 1) : x / block_size;
}

__device__ __forceinline__ int32_t block_mod(int32_t x, int32_t block_size) {
    return (block_size & (block_size - 1)) == 0 ? x & (block_size - 1) : x % block_size;
}

__device__ __forceinline__ void copy_unit_warp(int lane_id, const char* src, char* dst,
                                               int64_t unit_bytes) {
    const auto alignment =
        reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst) |
        static_cast<uintptr_t>(unit_bytes);
    if ((alignment & 15) == 0) {
        const int64_t num_vec = unit_bytes / 16;
        const uint4* src4 = reinterpret_cast<const uint4*>(src);
        uint4* dst4 = reinterpret_cast<uint4*>(dst);
        for (int64_t j = lane_id; j < num_vec; j += kWarpSize) {
            __stcg(dst4 + j, __ldcg(src4 + j));
        }
        return;
    }
    if ((alignment & 3) == 0) {
        const int64_t num_words = unit_bytes / 4;
        const uint32_t* srcw = reinterpret_cast<const uint32_t*>(src);
        uint32_t* dstw = reinterpret_cast<uint32_t*>(dst);
        for (int64_t j = lane_id; j < num_words; j += kWarpSize) {
            __stcg(dstw + j, __ldcg(srcw + j));
        }
        return;
    }
    for (int64_t j = lane_id; j < unit_bytes; j += kWarpSize) {
        __stcg(dst + j, __ldcg(src + j));
    }
}

__global__ void init_step_counters_kernel(uint32_t* d_epoch, int32_t* d_num_unique,
                                          int32_t* d_num_to_copy) {
    uint32_t e = *d_epoch + 1u;
    if (e == 0u) e = 1u;
    *d_epoch = e;
    *d_num_unique = 0;
    *d_num_to_copy = 0;
}

// Stage 1: Translate request-relative logical units -> on-device flat unit or
// stashed host unit (-2 - host_unit), and deduplicate host keys in O(1) via seen_epoch.
__global__ void prepare_keys_kernel(
    const int32_t* __restrict__ logical_units,       // [num_tokens, top_k]
    const int32_t* __restrict__ req_id_per_token,    // [num_tokens] or nullptr
    const int32_t* __restrict__ req_state_indices,   // [req_state_count] or nullptr
    const int32_t* __restrict__ host_block_table,    // [host_num_reqs, host_bt_stride]
    const int32_t* __restrict__ device_block_table,  // [dev_num_reqs, dev_bt_stride] or nullptr
    const int32_t* __restrict__ num_valid_rows_ptr,  // [1] or nullptr
    int32_t* __restrict__ out_physical_units,        // [num_tokens, top_k]
    int32_t* __restrict__ valid_counts,              // [num_tokens] or nullptr
    uint32_t* __restrict__ seen_epoch,               // [num_keys]
    const uint32_t* __restrict__ cur_epoch_ptr,      // [1]
    int32_t* __restrict__ unique_keys,               // [max_batch_keys]
    int32_t* __restrict__ num_unique_ptr,            // [1]
    const int32_t num_tokens,
    const int32_t top_k,
    const int64_t input_row_stride,
    const int64_t out_row_stride,
    const int32_t req_state_count,
    const int32_t host_num_reqs,
    const int32_t host_num_blocks,
    const int64_t host_bt_stride,
    const int32_t host_block_units,
    const int32_t dev_num_reqs,
    const int32_t dev_num_blocks,
    const int64_t dev_bt_stride,
    const int32_t dev_block_units,
    const int64_t dev_attn_block_stride,
    const int32_t layer_id,
    const int32_t num_host_units,
    const int32_t max_batch_keys) {
    const int row = blockIdx.x;
    if (row >= num_tokens) return;
    const int tid = threadIdx.x;

    const int valid_rows =
        num_valid_rows_ptr != nullptr ? min(*num_valid_rows_ptr, num_tokens) : num_tokens;
    const int32_t req_row =
        row < valid_rows ? (req_id_per_token != nullptr ? req_id_per_token[row] : row) : -1;
    const int32_t state_row =
        (req_state_indices != nullptr && req_row >= 0 && req_row < req_state_count)
            ? req_state_indices[req_row]
            : (req_state_indices == nullptr ? req_row : -1);

    const uint32_t cur_epoch = *cur_epoch_ptr;
    const int32_t* row_in = logical_units + int64_t(row) * input_row_stride;
    int32_t* row_out = out_physical_units + int64_t(row) * out_row_stride;

    int local_valid = 0;
    if (state_row < 0) {
        for (int c = tid; c < top_k; c += blockDim.x) {
            row_out[c] = -1;
        }
        if (valid_counts != nullptr && tid == 0) valid_counts[row] = 0;
        return;
    }

    const int32_t layer_key_base = layer_id * num_host_units;
    const int lane = tid & 31;
    const unsigned int lanes_before = (1u << lane) - 1u;
    const int top_k_aligned = ((top_k + blockDim.x - 1) / blockDim.x) * blockDim.x;
    for (int c = tid; c < top_k_aligned; c += blockDim.x) {
        int32_t key = -1;
        bool is_new = false;
        if (c < top_k) {
            const int32_t u = row_in[c];
            if (u < 0) {
                row_out[c] = -1;
            } else {
                // Check on-device page first.
                int32_t dev_phys = -1;
                if (device_block_table != nullptr && dev_block_units > 0 &&
                    state_row < dev_num_reqs) {
                    const int32_t db = block_div(u, dev_block_units);
                    if (db >= 0 && db < dev_num_blocks) {
                        const int32_t pb =
                            device_block_table[int64_t(state_row) * dev_bt_stride + db];
                        if (pb > 0) {
                            dev_phys = static_cast<int32_t>(
                                int64_t(pb) * dev_attn_block_stride +
                                block_mod(u, dev_block_units));
                        }
                    }
                }
                if (dev_phys >= 0) {
                    row_out[c] = dev_phys;
                    ++local_valid;
                } else {
                    // Translate host unit.
                    int32_t host_u = -1;
                    if (host_block_table != nullptr && req_row >= 0 &&
                        req_row < host_num_reqs) {
                        const int32_t hb = block_div(u, host_block_units);
                        if (hb >= 0 && hb < host_num_blocks) {
                            const int32_t pb =
                                host_block_table[int64_t(req_row) * host_bt_stride + hb];
                            if (pb > 0) {
                                const int32_t candidate =
                                    pb * host_block_units + block_mod(u, host_block_units);
                                if (candidate < num_host_units) host_u = candidate;
                            }
                        }
                    }
                    if (host_u < 0) {
                        row_out[c] = -1;
                    } else {
                        ++local_valid;
                        row_out[c] = -2 - host_u;
                        key = layer_key_base + host_u;
                        is_new = (atomicExch(&seen_epoch[key], cur_epoch) != cur_epoch);
                    }
                }
            }
        }
        // Warp-aggregated append to unique_keys: 1 global atomic per warp instead of 32.
        const unsigned int new_mask = __ballot_sync(kWarpMask, is_new);
        if (new_mask) {
            int warp_base = 0;
            if (lane == 0) {
                warp_base = atomicAdd(num_unique_ptr, __popc(new_mask));
            }
            warp_base = __shfl_sync(kWarpMask, warp_base, 0);
            if (is_new) {
                const int pos = warp_base + __popc(new_mask & lanes_before);
                if (pos < max_batch_keys) {
                    unique_keys[pos] = key;
                }
            }
        }
    }

    if (valid_counts != nullptr) {
        // Warp + block reduction for per-row valid count.
        const int lane = tid & 31;
        const int warp = tid >> 5;
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            local_valid += __shfl_down_sync(kWarpMask, local_valid, d);
        }
        __shared__ int s_warp[32];
        if (lane == 0) s_warp[warp] = local_valid;
        __syncthreads();
        if (warp == 0) {
            int v = lane < (blockDim.x >> 5) ? s_warp[lane] : 0;
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                v += __shfl_down_sync(kWarpMask, v, d);
            }
            if (lane == 0) valid_counts[row] = v;
        }
    }
}

// Fused Stage 3a+4: Warp-ballot compaction of missed/dirty keys into
// (miss_host_units, miss_dst_slots) + O(1) output index mapping.
// Uses clean-read guard on dirty_flags (zero global atomics on clean keys)
// and warp-aggregated atomicAdd (32x fewer atomics on num_to_copy_ptr).
__global__ void compact_and_map_kernel(
    const int32_t* __restrict__ unique_keys,
    const int32_t* __restrict__ num_unique_ptr,
    const int32_t* __restrict__ unique_slots,
    const bool* __restrict__ unique_misses,
    int32_t* __restrict__ dirty_flags,
    int32_t* __restrict__ miss_host_units,
    int32_t* __restrict__ miss_dst_slots,
    int32_t* __restrict__ num_to_copy_ptr,
    int32_t* __restrict__ out_physical_units,
    const int2* __restrict__ directory,
    unsigned long long* __restrict__ swap_stats,
    const int32_t num_tokens,
    const int32_t top_k,
    const int64_t out_row_stride,
    const int32_t layer_id,
    const int32_t num_host_units,
    const int32_t layer_shared_base_unit,
    const int32_t max_batch_keys) {
    const int n_unique = min(*num_unique_ptr, max_batch_keys);
    const int32_t layer_key_base = layer_id * num_host_units;
    const int lane = threadIdx.x & 31;
    const unsigned int lanes_before = (1u << lane) - 1u;
    const int total_threads = gridDim.x * blockDim.x;
    const int n_aligned = ((n_unique + total_threads - 1) / total_threads) * total_threads;

    int local_hits = 0;
    int local_misses = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_aligned; i += total_threads) {
        const bool in_range = i < n_unique;
        int32_t key = -1;
        int32_t slot = -1;
        bool need_copy = false;
        if (in_range) {
            key = unique_keys[i];
            slot = unique_slots[i];
            bool was_dirty = false;
            if (dirty_flags[key] != 0) {
                was_dirty = (atomicExch(&dirty_flags[key], 0) != 0);
            }
            need_copy = unique_misses[i] || was_dirty;
        }
        const unsigned int valid_mask = __ballot_sync(kWarpMask, in_range);
        const unsigned int miss_mask = __ballot_sync(kWarpMask, need_copy);
        if (lane == 0) {
            const int mc = __popc(miss_mask);
            local_misses += mc;
            local_hits += __popc(valid_mask) - mc;
        }
        if (miss_mask) {
            int warp_base = 0;
            if (lane == 0) {
                warp_base = atomicAdd(num_to_copy_ptr, __popc(miss_mask));
            }
            warp_base = __shfl_sync(kWarpMask, warp_base, 0);
            if (need_copy) {
                const int dst_idx = warp_base + __popc(miss_mask & lanes_before);
                miss_host_units[dst_idx] = key - layer_key_base;
                miss_dst_slots[dst_idx] = slot;
            }
        }
    }
    if (swap_stats != nullptr && lane == 0 && (local_hits || local_misses)) {
        if (local_hits) atomicAdd(&swap_stats[0], static_cast<unsigned long long>(local_hits));
        if (local_misses) atomicAdd(&swap_stats[1], static_cast<unsigned long long>(local_misses));
    }

    // Part B: Resolve all stashed host entries (-2 - host_u) -> layer-relative shared hot unit.
    for (int row = blockIdx.x; row < num_tokens; row += gridDim.x) {
        int32_t* row_out = out_physical_units + int64_t(row) * out_row_stride;
        for (int c = threadIdx.x; c < top_k; c += blockDim.x) {
            const int32_t stashed = row_out[c];
            if (stashed < -1) {
                const int32_t host_u = -2 - stashed;
                const int32_t key = layer_key_base + host_u;
                const int32_t slot = directory[key].y;
                row_out[c] = slot >= 0 ? (layer_shared_base_unit + slot) : -1;
            }
        }
    }
}

// Stage 3b: Load-balanced gather of missed/dirty units from pinned host pool into shared HBM slab.
// Fixed grid-stride launch: 100% CUDA Graph capturable with dynamic *num_to_copy_ptr.
__global__ void gather_units_kernel(
    const char* __restrict__ host_cache,
    char* __restrict__ shared_hot_slab,
    const int32_t* __restrict__ miss_host_units,
    const int32_t* __restrict__ miss_dst_slots,
    const int32_t* __restrict__ num_to_copy_ptr,
    const int64_t unit_bytes,
    const int64_t host_num_units,
    const int64_t hot_num_slots) {
    const int n = *num_to_copy_ptr;
    if (n <= 0) return;
    const int warps_per_block = blockDim.x / kWarpSize;
    const int warp_global = blockIdx.x * warps_per_block + (threadIdx.x / kWarpSize);
    const int total_warps = gridDim.x * warps_per_block;
    const int lane = threadIdx.x & 31;

    for (int idx = warp_global; idx < n; idx += total_warps) {
        const int32_t hu = miss_host_units[idx];
        const int32_t slot = miss_dst_slots[idx];
        if (hu >= 0 && hu < host_num_units && slot >= 0 && slot < hot_num_slots) {
            copy_unit_warp(lane, host_cache + int64_t(hu) * unit_bytes,
                           shared_hot_slab + int64_t(slot) * unit_bytes, unit_bytes);
        }
    }
}

// Stage 5 (Invalidation): Mark newly written / overwritten host units dirty across all layers.
__global__ void mark_dirty_kernel(
    int32_t* __restrict__ dirty_flags,
    const int32_t* __restrict__ written_units,
    const int32_t num_written,
    const int32_t num_layers,
    const int32_t num_host_units) {
    const int total = num_written * num_layers;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += gridDim.x * blockDim.x) {
        const int i = idx / num_layers;
        const int l = idx % num_layers;
        const int32_t u = written_units[i];
        if (u >= 0 && u < num_host_units) {
            dirty_flags[l * num_host_units + u] = 1;
        }
    }
}

struct SharedHotPoolHandle {
    PureLRU* lru = nullptr;
    int num_keys = 0;
    int num_slots = 0;
    int max_batch_keys = 0;

    uint32_t* d_seen_epoch = nullptr;
    int32_t* d_dirty = nullptr;
    uint32_t* d_epoch = nullptr;
    int32_t* d_unique_keys = nullptr;
    int32_t* d_num_unique = nullptr;
    int32_t* d_unique_slots = nullptr;
    bool* d_unique_misses = nullptr;
    int32_t* d_miss_host_units = nullptr;
    int32_t* d_miss_dst_slots = nullptr;
    int32_t* d_num_to_copy = nullptr;

    ~SharedHotPoolHandle() {
        if (lru) destroy_pure_lru(lru);
        cudaFree(d_seen_epoch);
        cudaFree(d_dirty);
        cudaFree(d_epoch);
        cudaFree(d_unique_keys);
        cudaFree(d_num_unique);
        cudaFree(d_unique_slots);
        cudaFree(d_unique_misses);
        cudaFree(d_miss_host_units);
        cudaFree(d_miss_dst_slots);
        cudaFree(d_num_to_copy);
    }
};

#define CHECK_CUDA_THROW(expr)                                                   \
    do {                                                                         \
        cudaError_t _err = (expr);                                               \
        if (_err != cudaSuccess) {                                               \
            throw std::runtime_error(std::string("HiSparse SharedLRU CUDA error: ") + \
                                     cudaGetErrorString(_err));                  \
        }                                                                        \
    } while (0)

} // namespace

int64_t create_pool(int64_t num_keys, int64_t num_slots, int64_t max_batch_keys) {
    if (num_keys <= 0 || num_slots <= 0 || max_batch_keys <= 0) {
        throw std::invalid_argument("create_pool requires positive num_keys, num_slots, max_batch_keys");
    }
    if (max_batch_keys > num_slots) {
        throw std::invalid_argument("SharedHotPool num_slots must be >= max_batch_keys");
    }
    auto handle = std::make_unique<SharedHotPoolHandle>();
    handle->num_keys = static_cast<int>(num_keys);
    handle->num_slots = static_cast<int>(num_slots);
    handle->max_batch_keys = static_cast<int>(max_batch_keys);

    CHECK_CUDA_THROW(create_pure_lru(&handle->lru, handle->num_keys, handle->num_slots));
    CHECK_CUDA_THROW(cudaMalloc(&handle->d_seen_epoch, size_t(num_keys) * sizeof(uint32_t)));
    CHECK_CUDA_THROW(cudaMemset(handle->d_seen_epoch, 0, size_t(num_keys) * sizeof(uint32_t)));
    CHECK_CUDA_THROW(cudaMalloc(&handle->d_dirty, size_t(num_keys) * sizeof(int32_t)));
    CHECK_CUDA_THROW(cudaMemset(handle->d_dirty, 0, size_t(num_keys) * sizeof(int32_t)));
    CHECK_CUDA_THROW(cudaMalloc(&handle->d_epoch, sizeof(uint32_t)));
    CHECK_CUDA_THROW(cudaMemset(handle->d_epoch, 0, sizeof(uint32_t)));
    CHECK_CUDA_THROW(cudaMalloc(&handle->d_unique_keys, size_t(max_batch_keys) * sizeof(int32_t)));
    CHECK_CUDA_THROW(cudaMalloc(&handle->d_num_unique, sizeof(int32_t)));
    CHECK_CUDA_THROW(cudaMalloc(&handle->d_unique_slots, size_t(max_batch_keys) * sizeof(int32_t)));
    CHECK_CUDA_THROW(cudaMalloc(&handle->d_unique_misses, size_t(max_batch_keys) * sizeof(bool)));
    CHECK_CUDA_THROW(cudaMalloc(&handle->d_miss_host_units, size_t(max_batch_keys) * sizeof(int32_t)));
    CHECK_CUDA_THROW(cudaMalloc(&handle->d_miss_dst_slots, size_t(max_batch_keys) * sizeof(int32_t)));
    CHECK_CUDA_THROW(cudaMalloc(&handle->d_num_to_copy, sizeof(int32_t)));
    return reinterpret_cast<int64_t>(handle.release());
}

void destroy_pool(int64_t handle_ptr) {
    auto* handle = reinterpret_cast<SharedHotPoolHandle*>(handle_ptr);
    delete handle;
}

void reset_pool(int64_t handle_ptr) {
    auto* h = reinterpret_cast<SharedHotPoolHandle*>(handle_ptr);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    CHECK_CUDA_THROW(seed_lru_empty(h->lru, stream));
    CHECK_CUDA_THROW(cudaMemsetAsync(h->d_dirty, 0, size_t(h->num_keys) * sizeof(int32_t), stream));
    CHECK_CUDA_THROW(cudaMemsetAsync(h->d_seen_epoch, 0, size_t(h->num_keys) * sizeof(uint32_t), stream));
    CHECK_CUDA_THROW(cudaMemsetAsync(h->d_epoch, 0, sizeof(uint32_t), stream));
}

void mark_dirty(int64_t handle_ptr, const torch::Tensor& written_units,
                int64_t num_layers, int64_t num_host_units) {
    auto* h = reinterpret_cast<SharedHotPoolHandle*>(handle_ptr);
    const int n = static_cast<int>(written_units.numel());
    if (n == 0 || num_layers <= 0) return;
    TORCH_CHECK(written_units.is_cuda() && written_units.dtype() == torch::kInt32);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int total = n * static_cast<int>(num_layers);
    const int threads = 256;
    const int blocks = std::min(128, (total + threads - 1) / threads);
    mark_dirty_kernel<<<blocks, threads, 0, stream>>>(
        h->d_dirty, written_units.data_ptr<int32_t>(), n, static_cast<int>(num_layers),
        static_cast<int>(num_host_units));
    CHECK_CUDA_THROW(cudaGetLastError());
}

void resolve_and_gather(
    int64_t handle_ptr,
    const torch::Tensor& host_cache,          // [num_host_units, unit_width] pinned CPU
    torch::Tensor& shared_hot_slab,           // [num_slots, unit_width] CUDA
    const torch::Tensor& logical_units,       // [num_tokens, top_k] int32 CUDA
    const torch::Tensor& req_id_per_token,    // [num_tokens] int32 CUDA
    const torch::Tensor& req_state_indices,   // [num_reqs] int32 CUDA
    const torch::Tensor& host_block_table,    // [host_num_reqs, host_bt_stride] int32 CUDA
    const std::optional<torch::Tensor>& device_block_table,
    const std::optional<torch::Tensor>& num_valid_rows,
    torch::Tensor& out_physical_units,        // [num_tokens, top_k] int32 CUDA
    const std::optional<torch::Tensor>& valid_counts,
    const std::optional<torch::Tensor>& swap_stats,
    int64_t layer_id,
    int64_t num_host_units,
    int64_t host_block_units,
    int64_t dev_block_units,
    int64_t dev_attn_block_stride,
    int64_t layer_shared_base_unit,
    bool skip_gather) {
    auto* h = reinterpret_cast<SharedHotPoolHandle*>(handle_ptr);
    const int num_tokens = static_cast<int>(logical_units.size(0));
    const int top_k = static_cast<int>(logical_units.size(1));
    if (num_tokens == 0 || top_k == 0) return;

    TORCH_CHECK(logical_units.is_cuda() && logical_units.dtype() == torch::kInt32);
    TORCH_CHECK(out_physical_units.is_cuda() && out_physical_units.dtype() == torch::kInt32);
    TORCH_CHECK(shared_hot_slab.is_cuda());
    const int64_t unit_bytes = shared_hot_slab.size(1) * shared_hot_slab.element_size();
    TORCH_CHECK(host_cache.size(1) * host_cache.element_size() == unit_bytes,
                "Host and shared hot slab unit_bytes mismatch");

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    // 0. Increment epoch & reset per-step device counters.
    init_step_counters_kernel<<<1, 1, 0, stream>>>(h->d_epoch, h->d_num_unique, h->d_num_to_copy);

    // 1. Translate + O(1) dedup host keys.
    const int prep_threads = 256;
    prepare_keys_kernel<<<num_tokens, prep_threads, 0, stream>>>(
        logical_units.data_ptr<int32_t>(),
        req_id_per_token.data_ptr<int32_t>(),
        req_state_indices.data_ptr<int32_t>(),
        host_block_table.data_ptr<int32_t>(),
        device_block_table.has_value() ? device_block_table->data_ptr<int32_t>() : nullptr,
        num_valid_rows.has_value() ? num_valid_rows->data_ptr<int32_t>() : nullptr,
        out_physical_units.data_ptr<int32_t>(),
        valid_counts.has_value() ? valid_counts->data_ptr<int32_t>() : nullptr,
        h->d_seen_epoch,
        h->d_epoch,
        h->d_unique_keys,
        h->d_num_unique,
        num_tokens,
        top_k,
        logical_units.stride(0),
        out_physical_units.stride(0),
        static_cast<int32_t>(req_state_indices.numel()),
        static_cast<int32_t>(host_block_table.size(0)),
        static_cast<int32_t>(host_block_table.size(1)),
        host_block_table.stride(0),
        static_cast<int32_t>(host_block_units),
        device_block_table.has_value() ? static_cast<int32_t>(device_block_table->size(0)) : 0,
        device_block_table.has_value() ? static_cast<int32_t>(device_block_table->size(1)) : 0,
        device_block_table.has_value() ? device_block_table->stride(0) : 0,
        static_cast<int32_t>(dev_block_units),
        dev_attn_block_stride,
        static_cast<int32_t>(layer_id),
        static_cast<int32_t>(num_host_units),
        h->max_batch_keys);

    // 2. Exact GPU LRU lookup/eviction via PureLRU cooperative kernel.
    CHECK_CUDA_THROW(launch_pure_lru_access(
        h->lru, h->d_unique_keys, h->d_num_unique, h->max_batch_keys,
        h->d_unique_slots, h->d_unique_misses, stream));

    // 3a+4. Fused warp-aggregated miss compaction + output index mapping.
    const int cm_blocks = std::max(num_tokens, std::min(64, (h->max_batch_keys + 255) / 256));
    compact_and_map_kernel<<<cm_blocks, 256, 0, stream>>>(
        h->d_unique_keys,
        h->d_num_unique,
        h->d_unique_slots,
        h->d_unique_misses,
        h->d_dirty,
        h->d_miss_host_units,
        h->d_miss_dst_slots,
        h->d_num_to_copy,
        out_physical_units.data_ptr<int32_t>(),
        h->lru->pool.directory,
        swap_stats.has_value()
            ? reinterpret_cast<unsigned long long*>(swap_stats->data_ptr())
            : nullptr,
        num_tokens,
        top_k,
        out_physical_units.stride(0),
        static_cast<int32_t>(layer_id),
        static_cast<int32_t>(num_host_units),
        static_cast<int32_t>(layer_shared_base_unit),
        h->max_batch_keys);

    // 3b. Load-balanced gather of missed/dirty units (skipped when external MissFiller is used).
    if (!skip_gather) {
        const char* host_ptr = reinterpret_cast<const char*>(host_cache.data_ptr());
        char* hot_ptr = reinterpret_cast<char*>(shared_hot_slab.data_ptr());
        gather_units_kernel<<<128, 256, 0, stream>>>(
            host_ptr, hot_ptr, h->d_miss_host_units, h->d_miss_dst_slots, h->d_num_to_copy,
            unit_bytes, host_cache.size(0), shared_hot_slab.size(0));
    }

    CHECK_CUDA_THROW(cudaGetLastError());
}

// Expose device pointers for pluggable external miss fillers (e.g. MFlashKV IoLink NVMe).
std::tuple<int64_t, int64_t, int64_t> get_miss_buffers(int64_t handle_ptr) {
    auto* h = reinterpret_cast<SharedHotPoolHandle*>(handle_ptr);
    return {
        reinterpret_cast<int64_t>(h->d_miss_host_units),
        reinterpret_cast<int64_t>(h->d_miss_dst_slots),
        reinterpret_cast<int64_t>(h->d_num_to_copy),
    };
}

} // namespace vllm::hisparse_shared_lru

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("create_pool", &vllm::hisparse_shared_lru::create_pool,
          "Create a GPU-wide HiSparse PureLRU shared hot pool");
    m.def("destroy_pool", &vllm::hisparse_shared_lru::destroy_pool,
          "Destroy a HiSparse PureLRU shared hot pool");
    m.def("reset_pool", &vllm::hisparse_shared_lru::reset_pool,
          "Reset all entries in a HiSparse PureLRU shared hot pool");
    m.def("mark_dirty", &vllm::hisparse_shared_lru::mark_dirty,
          "Mark newly written host units dirty across layers");
    m.def("resolve_and_gather", &vllm::hisparse_shared_lru::resolve_and_gather,
          "Resolve residency via shared PureLRU and gather misses into shared HBM slab");
    m.def("get_miss_buffers", &vllm::hisparse_shared_lru::get_miss_buffers,
          "Return device pointers (miss_host_units, miss_dst_slots, num_to_copy) for custom fillers");
}
