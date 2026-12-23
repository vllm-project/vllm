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
#include <atomic>
#include <climits>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <errno.h>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <thread>
#include <unistd.h>
#include <vector>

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
    int32_t* row_out = out_physical_units != nullptr
                           ? (out_physical_units + int64_t(row) * out_row_stride)
                           : nullptr;

    int local_valid = 0;
    if (state_row < 0) {
        if (row_out != nullptr) {
            for (int c = tid; c < top_k; c += blockDim.x) {
                row_out[c] = -1;
            }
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
                if (row_out != nullptr) row_out[c] = -1;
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
                    if (row_out != nullptr) row_out[c] = dev_phys;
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
                        if (row_out != nullptr) row_out[c] = -1;
                    } else {
                        ++local_valid;
                        if (row_out != nullptr) row_out[c] = -2 - host_u;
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
    // Skipped in prefetch-only mode (out_physical_units == nullptr).
    if (out_physical_units != nullptr) {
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
}

// Stage 3c (External L3 MissFiller): Scatter contiguous staged units (e.g., 4 KiB
// O_DIRECT NVMe reads landed in pinned host memory) into their assigned PureLRU HBM slots.
__global__ void scatter_staged_units_kernel(
    const char* __restrict__ staging_units,
    char* __restrict__ shared_hot_slab,
    const int32_t* __restrict__ miss_dst_slots,
    const int32_t* __restrict__ num_to_copy_ptr,
    const int64_t unit_bytes,
    const int64_t staging_capacity,
    const int64_t hot_num_slots) {
    const int n = min(*num_to_copy_ptr, static_cast<int>(staging_capacity));
    if (n <= 0) return;
    const int warps_per_block = blockDim.x / kWarpSize;
    const int warp_global = blockIdx.x * warps_per_block + (threadIdx.x / kWarpSize);
    const int total_warps = gridDim.x * warps_per_block;
    const int lane = threadIdx.x & 31;

    for (int idx = warp_global; idx < n; idx += total_warps) {
        const int32_t slot = miss_dst_slots[idx];
        if (slot >= 0 && slot < hot_num_slots) {
            copy_unit_warp(lane, staging_units + int64_t(idx) * unit_bytes,
                           shared_hot_slab + int64_t(slot) * unit_bytes, unit_bytes);
        }
    }
}

// Fast HBM-to-HBM scatter after Hardware Copy Engine H2D DMA lands a contiguous
// staging chunk in GPU memory (runs at ~4 TB/s HBM bandwidth, ~3 us for 8 MiB).
__global__ void d2d_scatter_chunk_kernel(
    const char* __restrict__ d_stage,
    char* __restrict__ shared_hot_slab,
    const int32_t* __restrict__ miss_dst_slots,
    const int32_t count,
    const int64_t unit_bytes,
    const int64_t hot_num_slots) {
    const int warps_per_block = blockDim.x / kWarpSize;
    const int warp_global = blockIdx.x * warps_per_block + (threadIdx.x / kWarpSize);
    const int total_warps = gridDim.x * warps_per_block;
    const int lane = threadIdx.x & 31;

    for (int idx = warp_global; idx < count; idx += total_warps) {
        const int32_t slot = miss_dst_slots[idx];
        if (slot >= 0 && slot < hot_num_slots) {
            copy_unit_warp(lane, d_stage + int64_t(idx) * unit_bytes,
                           shared_hot_slab + int64_t(slot) * unit_bytes, unit_bytes);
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

// Persistent CPU worker pool for GIL-free parallel O_DIRECT pread batches and
// parallel DDR5 staging packs for Hardware Copy Engine H2D DMA.
// Eliminates per-step Linux thread clone/join overhead (~1.5-2 ms).
class PersistentCpuPool {
public:
    static PersistentCpuPool& instance() {
        static PersistentCpuPool pool;
        return pool;
    }

    void ensure_workers(int desired) {
        std::lock_guard<std::mutex> lk(mu_);
        const int target = std::min(std::max(1, desired), 64);
        while (static_cast<int>(workers_.size()) < target) {
            int wid = static_cast<int>(workers_.size());
            workers_.emplace_back([this, wid]() { worker_loop(wid); });
        }
    }

    int run_pread_batch(int fd, char* base, const int64_t* offsets, int64_t n,
                        int64_t aligned_unit_bytes, int num_threads) {
        ensure_workers(num_threads);
        std::unique_lock<std::mutex> lk(mu_);
        job_kind_ = JobKind::kPread;
        job_fd_ = fd;
        job_dst_base_ = base;
        job_offsets_ = offsets;
        job_n_ = n;
        job_unit_bytes_ = aligned_unit_bytes;
        job_active_workers_ = std::min<int>(
            std::min<int>(std::max(1, num_threads), static_cast<int>(workers_.size())),
            static_cast<int>(n));
        next_idx_.store(0, std::memory_order_relaxed);
        first_err_.store(0, std::memory_order_relaxed);
        remaining_workers_.store(job_active_workers_, std::memory_order_release);
        ++epoch_;
        lk.unlock();
        cv_start_.notify_all();

        std::unique_lock<std::mutex> done_lk(done_mu_);
        cv_done_.wait(done_lk, [this]() {
            return remaining_workers_.load(std::memory_order_acquire) == 0;
        });
        return first_err_.load(std::memory_order_relaxed);
    }

    void run_pack_batch(const char* src_base, char* dst_base, const int32_t* src_ids,
                        int64_t n, int64_t unit_bytes, int64_t src_num_units,
                        int num_threads) {
        if (n <= 0) return;
        if (n <= 16 || num_threads <= 1) {
            for (int64_t i = 0; i < n; ++i) {
                const int32_t hu = src_ids[i];
                if (hu >= 0 && hu < src_num_units) {
                    std::memcpy(dst_base + i * unit_bytes,
                                src_base + int64_t(hu) * unit_bytes,
                                static_cast<size_t>(unit_bytes));
                }
            }
            return;
        }
        ensure_workers(num_threads);
        std::unique_lock<std::mutex> lk(mu_);
        job_kind_ = JobKind::kPack;
        job_src_base_ = src_base;
        job_dst_base_ = dst_base;
        job_src_ids_ = src_ids;
        job_n_ = n;
        job_unit_bytes_ = unit_bytes;
        job_src_num_units_ = src_num_units;
        job_active_workers_ = std::min<int>(
            std::min<int>(std::max(1, num_threads), static_cast<int>(workers_.size())),
            static_cast<int>((n + 7) / 8));
        next_idx_.store(0, std::memory_order_relaxed);
        first_err_.store(0, std::memory_order_relaxed);
        remaining_workers_.store(job_active_workers_, std::memory_order_release);
        ++epoch_;
        lk.unlock();
        cv_start_.notify_all();

        std::unique_lock<std::mutex> done_lk(done_mu_);
        cv_done_.wait(done_lk, [this]() {
            return remaining_workers_.load(std::memory_order_acquire) == 0;
        });
    }

    ~PersistentCpuPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++epoch_;
        }
        cv_start_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
    }

private:
    enum class JobKind { kPread, kPack };

    void worker_loop(int wid) {
        uint64_t seen_epoch = 0;
        while (true) {
            JobKind kind = JobKind::kPread;
            int fd = -1;
            const char* src_base = nullptr;
            char* dst_base = nullptr;
            const int64_t* offsets = nullptr;
            const int32_t* src_ids = nullptr;
            int64_t n = 0;
            int64_t unit_bytes = 0;
            int64_t src_num_units = 0;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_start_.wait(lk, [&]() { return stop_ || epoch_ != seen_epoch; });
                if (stop_) return;
                seen_epoch = epoch_;
                if (wid >= job_active_workers_) continue;
                kind = job_kind_;
                fd = job_fd_;
                src_base = job_src_base_;
                dst_base = job_dst_base_;
                offsets = job_offsets_;
                src_ids = job_src_ids_;
                n = job_n_;
                unit_bytes = job_unit_bytes_;
                src_num_units = job_src_num_units_;
            }
            if (kind == JobKind::kPread) {
                while (true) {
                    int64_t i = next_idx_.fetch_add(1, std::memory_order_relaxed);
                    if (i >= n || first_err_.load(std::memory_order_relaxed) != 0) break;
                    char* dst = dst_base + i * unit_bytes;
                    int64_t off = offsets[i];
                    int64_t done = 0;
                    while (done < unit_bytes) {
                        ssize_t r = ::pread(fd, dst + done,
                                            static_cast<size_t>(unit_bytes - done),
                                            static_cast<off_t>(off + done));
                        if (r <= 0) {
                            if (r < 0 && errno == EINTR) continue;
                            first_err_.store(r < 0 ? errno : EIO, std::memory_order_relaxed);
                            break;
                        }
                        done += r;
                    }
                }
            } else {
                constexpr int64_t kPackChunk = 8;
                while (true) {
                    int64_t start = next_idx_.fetch_add(kPackChunk, std::memory_order_relaxed);
                    if (start >= n) break;
                    int64_t end = std::min(start + kPackChunk, n);
                    for (int64_t i = start; i < end; ++i) {
                        const int32_t hu = src_ids[i];
                        if (hu >= 0 && hu < src_num_units) {
                            std::memcpy(dst_base + i * unit_bytes,
                                        src_base + int64_t(hu) * unit_bytes,
                                        static_cast<size_t>(unit_bytes));
                        }
                    }
                }
            }
            if (remaining_workers_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> dlk(done_mu_);
                cv_done_.notify_one();
            }
        }
    }

    std::mutex mu_;
    std::condition_variable cv_start_;
    std::mutex done_mu_;
    std::condition_variable cv_done_;
    std::vector<std::thread> workers_;
    bool stop_ = false;
    uint64_t epoch_ = 0;

    JobKind job_kind_ = JobKind::kPread;
    int job_fd_ = -1;
    const char* job_src_base_ = nullptr;
    char* job_dst_base_ = nullptr;
    const int64_t* job_offsets_ = nullptr;
    const int32_t* job_src_ids_ = nullptr;
    int64_t job_n_ = 0;
    int64_t job_unit_bytes_ = 0;
    int64_t job_src_num_units_ = 0;
    int job_active_workers_ = 0;
    std::atomic<int64_t> next_idx_{0};
    std::atomic<int> first_err_{0};
    std::atomic<int> remaining_workers_{0};
};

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

    // Hardware Copy-Engine zero-SM async prefetch state (lazily initialized).
    bool ce_initialized = false;
    int ce_device = 0;
    int64_t ce_unit_bytes = 0;
    int ce_stage_cap = 0;
    char* h_ce_stage = nullptr;
    char* d_ce_stage = nullptr;
    int32_t* h_ce_num_copy = nullptr;
    int32_t* h_ce_miss_host = nullptr;
    cudaStream_t ce_dma_stream = nullptr;
    cudaEvent_t ce_compact_event = nullptr;
    cudaEvent_t ce_dma_done_event = nullptr;

    // Persistent background coordinator thread for zero-SM Copy Engine prefetch.
    std::mutex ce_mu;
    std::condition_variable ce_cv_job;
    std::condition_variable ce_cv_done;
    std::thread ce_thread;
    bool ce_stop = false;
    bool ce_has_job = false;
    bool ce_has_event = false;
    cudaError_t ce_last_err = cudaSuccess;
    const char* ce_job_host_ptr = nullptr;
    char* ce_job_slab_ptr = nullptr;
    int64_t ce_job_host_units = 0;
    int64_t ce_job_hot_slots = 0;
    int64_t ce_job_unit_bytes = 0;
    int ce_pack_threads = 16;

    void ce_worker_loop() {
        while (true) {
            const char* host_ptr = nullptr;
            char* slab_ptr = nullptr;
            int64_t host_units = 0;
            int64_t hot_slots = 0;
            int64_t unit_bytes = 0;
            int pack_threads = 16;
            {
                std::unique_lock<std::mutex> lk(ce_mu);
                ce_cv_job.wait(lk, [&]() { return ce_stop || ce_has_job; });
                if (ce_stop) return;
                host_ptr = ce_job_host_ptr;
                slab_ptr = ce_job_slab_ptr;
                host_units = ce_job_host_units;
                hot_slots = ce_job_hot_slots;
                unit_bytes = ce_job_unit_bytes;
                pack_threads = ce_pack_threads;
            }
            cudaError_t err = cudaSetDevice(ce_device);
            if (err == cudaSuccess) {
                err = cudaEventSynchronize(ce_compact_event);
            }
            if (err == cudaSuccess) {
                const int n = std::min(*h_ce_num_copy, max_batch_keys);
                if (n > 0) {
                    if (n < 512) {
                        // Small miss count (<2 MiB): avoid host pack overhead and use
                        // a 12-CTA gather on ce_dma_stream (leaves >80% SMs free).
                        gather_units_kernel<<<12, 256, 0, ce_dma_stream>>>(
                            host_ptr, slab_ptr, d_miss_host_units, d_miss_dst_slots,
                            d_num_to_copy, unit_bytes, host_units, hot_slots);
                        err = cudaGetLastError();
                    } else {
                        err = cudaMemcpyAsync(h_ce_miss_host, d_miss_host_units,
                                              size_t(n) * sizeof(int32_t),
                                              cudaMemcpyDeviceToHost, ce_dma_stream);
                        if (err == cudaSuccess) {
                            err = cudaStreamSynchronize(ce_dma_stream);
                        }
                        for (int start = 0; start < n && err == cudaSuccess; start += ce_stage_cap) {
                            const int chunk = std::min(ce_stage_cap, n - start);
                            PersistentCpuPool::instance().run_pack_batch(
                                host_ptr, h_ce_stage, h_ce_miss_host + start,
                                chunk, unit_bytes, host_units, pack_threads);
                            err = cudaMemcpyAsync(d_ce_stage, h_ce_stage,
                                                  size_t(chunk) * size_t(unit_bytes),
                                                  cudaMemcpyHostToDevice, ce_dma_stream);
                            if (err != cudaSuccess) break;
                            const int blocks = std::min(32, std::max(1, (chunk + 7) / 8));
                            d2d_scatter_chunk_kernel<<<blocks, 256, 0, ce_dma_stream>>>(
                                d_ce_stage, slab_ptr, d_miss_dst_slots + start,
                                chunk, unit_bytes, hot_slots);
                            err = cudaGetLastError();
                            if (start + chunk < n && err == cudaSuccess) {
                                err = cudaStreamSynchronize(ce_dma_stream);
                            }
                        }
                    }
                }
                if (err == cudaSuccess) {
                    err = cudaEventRecord(ce_dma_done_event, ce_dma_stream);
                }
            }
            {
                std::lock_guard<std::mutex> lk(ce_mu);
                ce_last_err = err;
                ce_has_job = false;
                ce_has_event = (err == cudaSuccess);
            }
            ce_cv_done.notify_all();
        }
    }

    ~SharedHotPoolHandle() {
        if (ce_initialized) {
            {
                std::lock_guard<std::mutex> lk(ce_mu);
                ce_stop = true;
            }
            ce_cv_job.notify_all();
            if (ce_thread.joinable()) ce_thread.join();
            if (ce_dma_stream) cudaStreamSynchronize(ce_dma_stream);
            if (ce_compact_event) cudaEventDestroy(ce_compact_event);
            if (ce_dma_done_event) cudaEventDestroy(ce_dma_done_event);
            if (ce_dma_stream) cudaStreamDestroy(ce_dma_stream);
            if (h_ce_stage) cudaFreeHost(h_ce_stage);
            if (d_ce_stage) cudaFree(d_ce_stage);
            if (h_ce_num_copy) cudaFreeHost(h_ce_num_copy);
            if (h_ce_miss_host) cudaFreeHost(h_ce_miss_host);
        }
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

void ensure_ce_initialized(SharedHotPoolHandle* h, int64_t unit_bytes) {
    if (h->ce_initialized) {
        if (h->ce_unit_bytes != unit_bytes) {
            throw std::invalid_argument("CopyEngine prefetch unit_bytes changed across calls");
        }
        return;
    }
    CHECK_CUDA_THROW(cudaGetDevice(&h->ce_device));
    h->ce_unit_bytes = unit_bytes;
    h->ce_stage_cap = std::min(h->max_batch_keys, 4096);
    const size_t stage_bytes = size_t(h->ce_stage_cap) * size_t(unit_bytes);
    CHECK_CUDA_THROW(cudaHostAlloc(&h->h_ce_stage, stage_bytes, cudaHostAllocDefault));
    CHECK_CUDA_THROW(cudaMalloc(&h->d_ce_stage, stage_bytes));
    CHECK_CUDA_THROW(cudaHostAlloc(&h->h_ce_num_copy, sizeof(int32_t), cudaHostAllocDefault));
    CHECK_CUDA_THROW(cudaHostAlloc(&h->h_ce_miss_host, size_t(h->max_batch_keys) * sizeof(int32_t),
                                   cudaHostAllocDefault));
    CHECK_CUDA_THROW(cudaStreamCreateWithFlags(&h->ce_dma_stream, cudaStreamNonBlocking));
    CHECK_CUDA_THROW(cudaEventCreateWithFlags(&h->ce_compact_event, cudaEventDisableTiming));
    CHECK_CUDA_THROW(cudaEventCreateWithFlags(&h->ce_dma_done_event, cudaEventDisableTiming));
    h->ce_thread = std::thread([h]() { h->ce_worker_loop(); });
    h->ce_initialized = true;
}

void wait_ce_on_stream(SharedHotPoolHandle* h, cudaStream_t stream) {
    if (!h->ce_initialized) return;
    bool need_event_wait = false;
    cudaError_t err = cudaSuccess;
    {
        std::unique_lock<std::mutex> lk(h->ce_mu);
        h->ce_cv_done.wait(lk, [h]() { return !h->ce_has_job; });
        err = h->ce_last_err;
        h->ce_last_err = cudaSuccess;
        need_event_wait = h->ce_has_event;
        h->ce_has_event = false;
    }
    CHECK_CUDA_THROW(err);
    if (need_event_wait) {
        CHECK_CUDA_THROW(cudaStreamWaitEvent(stream, h->ce_dma_done_event, 0));
    }
}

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
    wait_ce_on_stream(h, stream);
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
    wait_ce_on_stream(h, stream);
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
    const std::optional<torch::Tensor>& out_physical_units,  // [num_tokens, top_k] or nullopt (prefetch)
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
    if (out_physical_units.has_value()) {
        TORCH_CHECK(out_physical_units->is_cuda() &&
                    out_physical_units->dtype() == torch::kInt32);
    }
    TORCH_CHECK(shared_hot_slab.is_cuda());
    const int64_t unit_bytes = shared_hot_slab.size(1) * shared_hot_slab.element_size();
    TORCH_CHECK(host_cache.size(1) * host_cache.element_size() == unit_bytes,
                "Host and shared hot slab unit_bytes mismatch");

    int32_t* out_ptr = out_physical_units.has_value()
                           ? out_physical_units->data_ptr<int32_t>()
                           : nullptr;
    const int64_t out_stride =
        out_physical_units.has_value() ? out_physical_units->stride(0) : 0;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    wait_ce_on_stream(h, stream);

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
        out_ptr,
        valid_counts.has_value() ? valid_counts->data_ptr<int32_t>() : nullptr,
        h->d_seen_epoch,
        h->d_epoch,
        h->d_unique_keys,
        h->d_num_unique,
        num_tokens,
        top_k,
        logical_units.stride(0),
        out_stride,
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

    // 3a+4. Fused warp-aggregated miss compaction + optional output index mapping.
    const int min_cm_blocks = std::max(1, std::min(64, (h->max_batch_keys + 255) / 256));
    const int cm_blocks = out_ptr != nullptr ? std::max(num_tokens, min_cm_blocks) : min_cm_blocks;
    compact_and_map_kernel<<<cm_blocks, 256, 0, stream>>>(
        h->d_unique_keys,
        h->d_num_unique,
        h->d_unique_slots,
        h->d_unique_misses,
        h->d_dirty,
        h->d_miss_host_units,
        h->d_miss_dst_slots,
        h->d_num_to_copy,
        out_ptr,
        h->lru->pool.directory,
        swap_stats.has_value()
            ? reinterpret_cast<unsigned long long*>(swap_stats->data_ptr())
            : nullptr,
        num_tokens,
        top_k,
        out_stride,
        static_cast<int32_t>(layer_id),
        static_cast<int32_t>(num_host_units),
        static_cast<int32_t>(layer_shared_base_unit),
        h->max_batch_keys);

    // 3b. Load-balanced gather of missed/dirty units (skipped when external MissFiller is used).
    // During async prefetch (out_ptr == nullptr), cap the grid to 8 CTAs (64 warps)
    // so PCIe gathers leave ~90% of GPU SMs free for concurrent GDN+MoE GEMMs on
    // the compute stream while still saturating PCIe Gen5 bandwidth.
    if (!skip_gather) {
        const char* host_ptr = reinterpret_cast<const char*>(host_cache.data_ptr());
        char* hot_ptr = reinterpret_cast<char*>(shared_hot_slab.data_ptr());
        const int gather_blocks = out_ptr == nullptr ? 12 : 64;
        gather_units_kernel<<<gather_blocks, 256, 0, stream>>>(
            host_ptr, hot_ptr, h->d_miss_host_units, h->d_miss_dst_slots, h->d_num_to_copy,
            unit_bytes, host_cache.size(0), shared_hot_slab.size(0));
    }

    CHECK_CUDA_THROW(cudaGetLastError());
}

// Zero-SM Hardware Copy-Engine async prefetch:
// Runs prepare -> PureLRU -> compact on the caller stream (~12 us), then hands
// off parallel DDR5 staging pack + contiguous cudaMemcpyAsync H2D DMA (Copy
// Engine, 0% SM occupancy, ~47 GB/s on H20) + 4 TB/s HBM D2D scatter (~3 us)
// to a persistent C++ coordinator thread on a dedicated DMA stream.
void prefetch_copy_engine(
    int64_t handle_ptr,
    const torch::Tensor& host_cache,
    torch::Tensor& shared_hot_slab,
    const torch::Tensor& logical_units,
    const torch::Tensor& req_id_per_token,
    const torch::Tensor& req_state_indices,
    const torch::Tensor& host_block_table,
    const std::optional<torch::Tensor>& device_block_table,
    const std::optional<torch::Tensor>& num_valid_rows,
    const std::optional<torch::Tensor>& swap_stats,
    int64_t layer_id,
    int64_t num_host_units,
    int64_t host_block_units,
    int64_t dev_block_units,
    int64_t dev_attn_block_stride,
    int64_t layer_shared_base_unit) {
    auto* h = reinterpret_cast<SharedHotPoolHandle*>(handle_ptr);
    const int num_tokens = static_cast<int>(logical_units.size(0));
    const int top_k = static_cast<int>(logical_units.size(1));
    if (num_tokens == 0 || top_k == 0) return;

    const int64_t unit_bytes = shared_hot_slab.size(1) * shared_hot_slab.element_size();
    ensure_ce_initialized(h, unit_bytes);

    // 1. Run prepare -> PureLRU -> compact (skip_gather=true) on caller stream.
    resolve_and_gather(
        handle_ptr,
        host_cache,
        shared_hot_slab,
        logical_units,
        req_id_per_token,
        req_state_indices,
        host_block_table,
        device_block_table,
        num_valid_rows,
        std::nullopt,
        std::nullopt,
        swap_stats,
        layer_id,
        num_host_units,
        host_block_units,
        dev_block_units,
        dev_attn_block_stride,
        layer_shared_base_unit,
        true);

    // 2. Async D2H miss count and signal persistent Copy-Engine coordinator.
    //    Keep compute_stream free of extra D2H transfers so cuBLASLt GEMMs start immediately.
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    CHECK_CUDA_THROW(cudaMemcpyAsync(h->h_ce_num_copy, h->d_num_to_copy, sizeof(int32_t),
                                     cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA_THROW(cudaEventRecord(h->ce_compact_event, stream));
    {
        std::lock_guard<std::mutex> lk(h->ce_mu);
        h->ce_job_host_ptr = reinterpret_cast<const char*>(host_cache.data_ptr());
        h->ce_job_slab_ptr = reinterpret_cast<char*>(shared_hot_slab.data_ptr());
        h->ce_job_host_units = host_cache.size(0);
        h->ce_job_hot_slots = shared_hot_slab.size(0);
        h->ce_job_unit_bytes = unit_bytes;
        h->ce_has_job = true;
    }
    h->ce_cv_job.notify_one();
}

void wait_copy_engine(int64_t handle_ptr) {
    auto* h = reinterpret_cast<SharedHotPoolHandle*>(handle_ptr);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    wait_ce_on_stream(h, stream);
}

void scatter_staged_units(
    int64_t handle_ptr,
    const torch::Tensor& staging_units,  // [cap, unit_bytes] pinned CPU (or CUDA) uint8
    torch::Tensor& shared_hot_slab,      // [num_slots, unit_width] CUDA
    bool async_prefetch,
    int64_t num_units) {
    auto* h = reinterpret_cast<SharedHotPoolHandle*>(handle_ptr);
    TORCH_CHECK(shared_hot_slab.is_cuda());
    const int64_t unit_bytes = shared_hot_slab.size(1) * shared_hot_slab.element_size();
    TORCH_CHECK(staging_units.dim() == 2 &&
                staging_units.size(1) * staging_units.element_size() == unit_bytes,
                "staging_units must be [cap, unit_bytes] matching shared_hot_slab unit_bytes");
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    wait_ce_on_stream(h, stream);

    // Fast path: when caller knows exact num_units on host (e.g. DirectNVMeMissFiller),
    // transfer contiguous pinned staging via Hardware Copy Engine H2D DMA (0% SM)
    // followed by 4 TB/s HBM D2D scatter (~3 us).
    if (num_units > 0 && !staging_units.is_cuda()) {
        ensure_ce_initialized(h, unit_bytes);
        const int n = static_cast<int>(std::min<int64_t>(num_units, staging_units.size(0)));
        const char* h_src = reinterpret_cast<const char*>(staging_units.data_ptr());
        char* d_slab = reinterpret_cast<char*>(shared_hot_slab.data_ptr());
        for (int start = 0; start < n; start += h->ce_stage_cap) {
            const int chunk = std::min(h->ce_stage_cap, n - start);
            CHECK_CUDA_THROW(cudaMemcpyAsync(
                h->d_ce_stage, h_src + int64_t(start) * unit_bytes,
                size_t(chunk) * size_t(unit_bytes), cudaMemcpyHostToDevice, stream));
            const int blocks = std::min(32, std::max(1, (chunk + 7) / 8));
            d2d_scatter_chunk_kernel<<<blocks, 256, 0, stream>>>(
                h->d_ce_stage, d_slab, h->d_miss_dst_slots + start,
                chunk, unit_bytes, shared_hot_slab.size(0));
            CHECK_CUDA_THROW(cudaGetLastError());
        }
        return;
    }

    const int scatter_blocks = async_prefetch ? 12 : 64;
    scatter_staged_units_kernel<<<scatter_blocks, 256, 0, stream>>>(
        reinterpret_cast<const char*>(staging_units.data_ptr()),
        reinterpret_cast<char*>(shared_hot_slab.data_ptr()),
        h->d_miss_dst_slots,
        h->d_num_to_copy,
        unit_bytes,
        staging_units.size(0),
        shared_hot_slab.size(0));
    CHECK_CUDA_THROW(cudaGetLastError());
}

// High-IOPS GIL-free parallel O_DIRECT pread batch helper for L3 NVMe tier.
void nvme_pread_batch(
    int64_t fd,
    int64_t dst_base_ptr,
    const torch::Tensor& file_offsets,
    int64_t aligned_unit_bytes,
    int64_t num_threads) {
    const int64_t n = file_offsets.numel();
    if (n <= 0) return;
    TORCH_CHECK(file_offsets.device().is_cpu() && file_offsets.dtype() == torch::kInt64);
    const int64_t* offsets = file_offsets.data_ptr<int64_t>();
    char* base = reinterpret_cast<char*>(dst_base_ptr);
    int err = PersistentCpuPool::instance().run_pread_batch(
        static_cast<int>(fd), base, offsets, n, aligned_unit_bytes,
        static_cast<int>(num_threads));
    if (err != 0) {
        throw std::runtime_error("HiSparse NVMe pread_batch failed, errno=" + std::to_string(err));
    }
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

// Expose zero-copy CUDA tensor views over the compacted miss buffers for Python fillers.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> get_miss_tensors(int64_t handle_ptr) {
    auto* h = reinterpret_cast<SharedHotPoolHandle*>(handle_ptr);
    int dev = 0;
    CHECK_CUDA_THROW(cudaGetDevice(&dev));
    auto opts = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA, dev);
    auto miss_host = torch::from_blob(h->d_miss_host_units, {h->max_batch_keys}, opts);
    auto miss_dst = torch::from_blob(h->d_miss_dst_slots, {h->max_batch_keys}, opts);
    auto num_copy = torch::from_blob(h->d_num_to_copy, {1}, opts);
    return {miss_host, miss_dst, num_copy};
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
          "Resolve residency (or prefetch when out_physical_units is None) via shared PureLRU");
    m.def("prefetch_copy_engine", &vllm::hisparse_shared_lru::prefetch_copy_engine,
          "Zero-SM Hardware Copy-Engine async prefetch overlapping with compute GEMMs");
    m.def("wait_copy_engine", &vllm::hisparse_shared_lru::wait_copy_engine,
          "Synchronize pending Hardware Copy-Engine prefetch onto the current CUDA stream");
    m.def("scatter_staged_units", &vllm::hisparse_shared_lru::scatter_staged_units,
          py::arg("handle_ptr"), py::arg("staging_units"), py::arg("shared_hot_slab"),
          py::arg("async_prefetch") = false, py::arg("num_units") = -1,
          "Scatter externally staged miss units into shared HBM slab (Copy Engine H2D + HBM D2D)");
    m.def("nvme_pread_batch", &vllm::hisparse_shared_lru::nvme_pread_batch,
          py::call_guard<py::gil_scoped_release>(),
          "GIL-free parallel O_DIRECT pread batch directly into pinned staging memory");
    m.def("get_miss_buffers", &vllm::hisparse_shared_lru::get_miss_buffers,
          "Return device pointers (miss_host_units, miss_dst_slots, num_to_copy) for custom fillers");
    m.def("get_miss_tensors", &vllm::hisparse_shared_lru::get_miss_tensors,
          "Return zero-copy CUDA tensor views (miss_host_units, miss_dst_slots, num_to_copy)");
}
