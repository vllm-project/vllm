// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) 2026 MiniMax-AI (MFlashKV PureLRU)
// Vendored from https://github.com/MiniMax-AI/MFlashKV/blob/main/lru/cuda/lru.cuh

#pragma once

#include <cooperative_groups.h>
#include <cstdint>
#include <cuda_runtime.h>

namespace mflashkv::cuda::lru_detail {
namespace cg = cooperative_groups;
constexpr int kBlockSize = 256;
constexpr int kThreads = 512;
constexpr int kMaxCtas = 48;
constexpr unsigned kWarpMask = 0xffffffffu;
constexpr int kHeaderSize = 64;
constexpr int kShortPrefix = 4;
// Per-access workspace header, followed by the merge queue and fallback miss indices.
enum ScratchIndex {
    kMissCount = 0,
    kMergeCount = 1,
    kRetiredByCta = 2,
    kLastVictimBlock = kRetiredByCta + kMaxCtas,
    kLastVictimRemaining,
    kLastVictimInner,
    kBoundaryMerge
};

struct Pool {
    int2* directory; // {linear position, physical slot} for each key
    int *block_slots, *slot_key, *block_counts, *order, *free_blocks, *control, *scratch;
    int num_descriptors;
    int* evicted_keys = nullptr;
};

// Accumulate hits for recently appended descriptors in shared memory. Hash
// collisions only affect the hit rate of this optional count cache.
constexpr int kCountBuckets = 512;
__device__ __forceinline__ int count_bucket(int desc) {
    return (desc ^ (desc >> 9) ^ (desc >> 18)) & (kCountBuckets - 1);
}
struct Shared {
    int recent[kCountBuckets], hits[kCountBuckets];
    int partial[kThreads / 32], base;
    unsigned masks[8];
    int word_ends[8];
};

// Exclusive scan in thread order, also broadcasting the CTA sum.
__device__ __forceinline__ int scan(int x, Shared& s, int& total) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int v = x;
#pragma unroll
    for (int delta = 1; delta < 32; delta *= 2) {
        int prev = __shfl_up_sync(kWarpMask, v, delta);
        if (lane >= delta)
            v += prev;
    }
    if (lane == 31)
        s.partial[warp] = v;
    __syncthreads();
    if (!warp) {
        int q = lane < kThreads / 32 ? s.partial[lane] : 0;
#pragma unroll
        for (int delta = 1; delta < kThreads / 32; delta *= 2) {
            int prev = __shfl_up_sync(kWarpMask, q, delta);
            if (lane >= delta)
                q += prev;
        }
        if (lane < kThreads / 32)
            s.partial[lane] = q;
    }
    __syncthreads();
    const int before = warp ? s.partial[warp - 1] : 0;
    total = s.partial[kThreads / 32 - 1];
    // Callers may immediately start another scan on the same scratch.
    __syncthreads();
    return before + v - x;
}

// Each warp reads the active warp counts in parallel and computes its own prefix.
// The counted CTA barrier also publishes the accumulated hit buckets. All reads
// of the scan scratch finish before the ensuing grid barrier and its reuse.
__device__ __forceinline__ int reserve_single_key_misses(bool miss, Shared& s, int* global_misses,
                                                         int& total) {
    static_assert(kThreads % 32 == 0 && kThreads / 32 <= 32);
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    const unsigned mask = __ballot_sync(kWarpMask, miss);
    if (lane == 0)
        s.partial[warp] = __popc(mask);
    total = __syncthreads_count(miss);
    if (threadIdx.x == 0)
        s.base = total ? atomicAdd(global_misses, total) : 0;
    const int before_warp = __reduce_add_sync(kWarpMask, lane < warp ? s.partial[lane] : 0);
    return before_warp + __popc(mask & ((1u << lane) - 1u));
}

template <bool kCacheCounts> __device__ __forceinline__ void detach(Pool p, Shared& s, int pos) {
    p.block_slots[pos] = -1;
    const int desc = pos / kBlockSize;
    const unsigned peers = __match_any_sync(__activemask(), desc);
    if (int(threadIdx.x & 31) == __ffs(peers) - 1) {
        const int hits = __popc(peers);
        if constexpr (kCacheCounts) {
            const int bucket = count_bucket(desc);
            if (s.recent[bucket] == desc) {
                atomicAdd(s.hits + bucket, hits);
                return;
            }
        }
        atomicSub(p.block_counts + desc, hits);
    }
}

// Inclusive prefix of 8 warp population counts. A zero word repeats an
// endpoint; upper_bound (strict > rank) skips every such empty word.
__device__ __forceinline__ void index_live(Pool p, int desc, Shared& s) {
    const int t = threadIdx.x, w = t >> 5, lane = t & 31;
    const unsigned mask =
        __ballot_sync(kWarpMask, t < kBlockSize && p.block_slots[desc * kBlockSize + t] >= 0);
    if (t < kBlockSize && !lane)
        s.masks[w] = mask;
    __syncthreads();
    if (w == 0) {
        int sum = lane < 8 ? __popc(s.masks[lane]) : 0;
#pragma unroll
        for (int d = 1; d < 8; d *= 2) {
            int prev = __shfl_up_sync(kWarpMask, sum, d);
            if (lane >= d)
                sum += prev;
        }
        if (lane < 8)
            s.word_ends[lane] = sum;
    }
    __syncthreads();
}

__device__ __forceinline__ int position_for_rank(const Shared& s, int rank) {
    int low = 0, high = 8;
    while (low < high) {
        int mid = (low + high) / 2;
        if (s.word_ends[mid] <= rank)
            low = mid + 1;
        else
            high = mid;
    }
    unsigned mask = s.masks[low];
    int within = rank - (low ? s.word_ends[low - 1] : 0);
    int lane = 0;
#pragma unroll
    for (int stride = 16; stride; stride /= 2) {
        int num = __popc(mask & ((1u << stride) - 1u));
        if (within >= num) {
            within -= num;
            lane += stride;
            mask >>= stride;
        }
    }
    return low * 32 + lane;
}

__device__ __forceinline__ void set_location(Pool p, int slot, int pos) {
    const int old_key = p.slot_key[slot];
    if (old_key >= 0)
        p.directory[old_key] = make_int2(pos, pos < 0 ? -1 : slot);
}

// Stable pair merge. Preserve positions in the larger block except where a
// survivor has to move to leave space on the donor's side.
// Groups use separate named barriers so that unrelated pairs can move concurrently.
__device__ __forceinline__ void sync_merge_group() {
    asm volatile("bar.sync %0, 256;" ::"r"(1 + int(threadIdx.x) / kBlockSize) : "memory");
}
struct MergeScratch {
    unsigned masks[8];
    int word_ends[8];
};
__device__ void merge_pair(Pool p, int keep, int donor, bool prepend, MergeScratch& s) {
    const int t = threadIdx.x % kBlockSize, lane = t & 31, warp = t >> 5;
    const int ks = p.block_slots[keep * kBlockSize + t], ds = p.block_slots[donor * kBlockSize + t];
    const unsigned km = __ballot_sync(kWarpMask, ks >= 0), dm = __ballot_sync(kWarpMask, ds >= 0);
    if (!lane) {
        s.masks[warp] = km;
        s.word_ends[warp] = __popc(dm);
    }
    sync_merge_group();
    int kr = __popc(km & ((1u << lane) - 1)), dr = __popc(dm & ((1u << lane) - 1)), last = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        const unsigned mask = s.masks[w];
        if (w < warp) {
            kr += __popc(mask);
            dr += s.word_ends[w];
        }
        if (mask)
            last = w * 32 + 32 - __clz(mask);
    }
    const int kn = p.block_counts[keep], dn = p.block_counts[donor];
    const int kd = prepend ? max(t, dn + kr) : min(t, kBlockSize - dn - kn + kr);
    const int dd = (prepend ? 0 : min(last, kBlockSize - dn)) + dr;
    const bool move = ks >= 0 && t != kd;
    if (move)
        p.block_slots[keep * kBlockSize + t] = -1;
    if (ds >= 0)
        p.block_slots[donor * kBlockSize + t] = -1;
    sync_merge_group();
    if (move) {
        const int pos = keep * kBlockSize + kd;
        p.block_slots[pos] = ks;
        set_location(p, ks, pos);
    }
    if (ds >= 0) {
        const int pos = keep * kBlockSize + dd;
        p.block_slots[pos] = ds;
        set_location(p, ds, pos);
    }
    if (!t) {
        p.block_counts[keep] = kn + dn;
        p.block_counts[donor] = 0;
    }
    sync_merge_group();
}

__device__ __forceinline__ int partition_start(int total, int worker, int workers) {
    return (total / workers) * worker + min(worker, total % workers);
}

// Lanes 0..3 hold the current counts of the four oldest descriptors.
__device__ __forceinline__ int2 short_cutoff(int count, int active, int misses) {
    const int lane = threadIdx.x & 31;
    int sum = count;
#pragma unroll
    for (int stride = 1; stride < kShortPrefix; stride *= 2) {
        const int prev = __shfl_up_sync(kWarpMask, sum, stride);
        if (lane >= stride)
            sum += prev;
    }
    const unsigned reached = __ballot_sync(kWarpMask, lane < kShortPrefix && lane < active && sum >= misses);
    const int page = __ffs(reached) - 1;
    const int end = __shfl_sync(kWarpMask, sum, max(page, 0));
    return make_int2(page, end - misses);
}

// Detach all hits before selecting any victims, then append the entire batch
// in input order. Cache one or four lookups per thread for common batch sizes.
// Larger batches use the output slots and the pool scratch space for staging.
template <int kItemsPerThread>
__device__ __forceinline__ void access_batch(Pool p, const int* keys, int* out, bool* miss_mask, int n,
                                             Shared& s, MergeScratch* merge_scratch) {
    const int t = threadIdx.x, w = blockIdx.x, nw = gridDim.x;
    const auto grid = cg::this_grid();
    const int active = p.control[0], free_count = p.control[1], bank = p.control[2], parity = p.control[3];
    int* order = p.order + int64_t(bank) * p.num_descriptors;
    int* next_order = p.order + int64_t(1 - bank) * p.num_descriptors;
    int* pairs = p.scratch + kHeaderSize;
    int* recent = pairs + p.num_descriptors;
    int* miss_inputs = recent + kCountBuckets;
    if (!t && !w) {
        p.scratch[kMergeCount] = 0;
        p.scratch[kLastVictimBlock] = -1;
        p.scratch[kLastVictimRemaining] = 0;
        p.scratch[kBoundaryMerge] = -1;
    } // Published to all CTAs at the first grid barrier.
    // Split contiguous whole warps evenly, including when n is less than one CTA tile per worker.
    const int input_warps = (n + 31) / 32;
    const int beg = partition_start(input_warps, w, nw) * 32,
              end = min(n, partition_start(input_warps, w + 1, nw) * 32);

    constexpr int kItems = kItemsPerThread ? kItemsPerThread : 1;
    int ids[kItems], positions[kItems], slots[kItems];
    int mine = 0;
    if constexpr (kItemsPerThread) {
        if (t < kCountBuckets) {
            s.recent[t] = recent[t];
            s.hits[t] = 0;
        }
#pragma unroll
        for (int i = 0; i < kItemsPerThread; ++i) {
            const int c = beg + t + i * kThreads;
            ids[i] = c < end ? keys[c] : -1;
        }
#pragma unroll
        for (int i = 0; i < kItemsPerThread; ++i) {
            const int2 resident = ids[i] >= 0 ? p.directory[ids[i]] : make_int2(-1, -1);
            positions[i] = resident.x;
            slots[i] = resident.y;
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < kItemsPerThread; ++i) {
            if (positions[i] >= 0)
                detach<true>(p, s, positions[i]);
            else if (ids[i] >= 0)
                ++mine;
        }
    } else {
        for (int c = beg + t; c < end; c += kThreads) {
            const int2 resident = p.directory[keys[c]];
            if (resident.x >= 0)
                detach<false>(p, s, resident.x);
            else
                ++mine;
            out[c] = resident.y;
        }
    }
    // Cache descriptor IDs before the grid barrier: retirement may subsequently
    // mark old order entries while other CTAs are still selecting from them.
    const int lane = t & 31;
    int cold_id = -1;
    if constexpr (kItemsPerThread) {
        if (lane < kShortPrefix && lane < active)
            cold_id = order[lane];
    }

    int local_total, local_prefix;
    if constexpr (kItemsPerThread == 1)
        local_prefix = reserve_single_key_misses(mine != 0, s, p.scratch + kMissCount, local_total);
    else
        local_prefix = scan(mine, s, local_total);
    if constexpr (kItemsPerThread) {
        if (t < kCountBuckets && s.hits[t])
            atomicSub(p.block_counts + s.recent[t], s.hits[t]);
    }
    if constexpr (kItemsPerThread != 1) {
        if (!t)
            s.base = local_total ? atomicAdd(p.scratch + kMissCount, local_total) : 0;
        __syncthreads();
    }
    if constexpr (!kItemsPerThread) {
        int rank = s.base + local_prefix;
        for (int c = beg + t; c < end; c += kThreads)
            if (out[c] < 0)
                miss_inputs[rank++] = c;
    }
    grid.sync(); // hit removals and their descriptor counts are now visible
    const int start_rank = s.base, stop_rank = start_rank + local_total;
    const int all_misses = p.scratch[kMissCount];
    int2 cutoff = make_int2(-1, 0);
    int cold_count = 0;
    if constexpr (kItemsPerThread) {
        if (all_misses && all_misses <= kShortPrefix * kBlockSize) {
            if (cold_id >= 0)
                cold_count = p.block_counts[cold_id];
            cutoff = short_cutoff(cold_count, active, all_misses);
        }
    }
    const bool short_path = cutoff.x >= 0;

    // Each CTA traverses the same cold prefix independently. All it consumes
    // here is the post-detach snapshot. It keeps victims private until every
    // other CTA has also selected its slots.
    int seen = 0;
    for (int j = 0; local_total && seen < stop_rank; ++j) {
        const int desc = short_path ? __shfl_sync(kWarpMask, cold_id, j) : order[j];
        const int count = short_path ? __shfl_sync(kWarpMask, cold_count, j) : p.block_counts[desc];
        const int limit = seen + count;
        if (start_rank < limit && seen < stop_rank && count) {
            const bool dense = count == kBlockSize;
            if (!dense)
                index_live(p, desc, s);
            if constexpr (kItemsPerThread) {
                int rank = start_rank + local_prefix;
#pragma unroll
                for (int i = 0; i < kItemsPerThread; ++i) {
                    if (ids[i] >= 0 && slots[i] < 0) {
                        if (rank >= seen && rank < limit) {
                            positions[i] =
                                desc * kBlockSize + (dense ? rank - seen : position_for_rank(s, rank - seen));
                            if (short_path && rank == all_misses - 1)
                                p.scratch[kLastVictimInner] = positions[i] % kBlockSize;
                        }
                        ++rank;
                    }
                }
            } else {
                const int lo = max(seen, start_rank), hi = min(limit, stop_rank);
                for (int rank = lo + t; rank < hi; rank += kThreads) {
                    const int pos =
                        desc * kBlockSize + (dense ? rank - seen : position_for_rank(s, rank - seen));
                    out[miss_inputs[rank]] = ~pos;
                }
            }
            __syncthreads();
        }
        if (!t && stop_rank == all_misses && limit >= all_misses) {
            p.scratch[kLastVictimBlock] = j;
            p.scratch[kLastVictimRemaining] = limit - all_misses;
        }
        seen = limit;
    }
    if (all_misses && !short_path)
        grid.sync(); // protect each other's immutable cold-prefix ranks

    const int blocks = (n + kBlockSize - 1) / kBlockSize, total = active + blocks,
              free_base = free_count - blocks;
    // Hot descriptors are unlinked, so payload initialization needs no join.
    if (w == 0 && n % kBlockSize && t < kBlockSize && t >= n % kBlockSize)
        p.block_slots[p.free_blocks[free_base] * kBlockSize + t] = -1;

    auto install = [&](int c, int key, int slot, int from) {
        const bool miss = slot < 0;
        int old_key = -1;
        if (miss) {
            slot = p.block_slots[from];
            // Short-path CTAs defer clearing the cold prefix until after the grid barrier.
            if (!short_path)
                p.block_slots[from] = -1;
            old_key = p.slot_key[slot];
            if (old_key >= 0)
                p.directory[old_key] = make_int2(-1, -1);
            p.slot_key[slot] = key;
        }
        if (p.evicted_keys)
            p.evicted_keys[c] = old_key;
        const int pos = p.free_blocks[free_count - 1 - c / kBlockSize] * kBlockSize + c % kBlockSize;
        p.block_slots[pos] = slot;
        p.directory[key] = make_int2(pos, slot);
        out[c] = slot;
        miss_mask[c] = miss;
    };
    if constexpr (kItemsPerThread) {
#pragma unroll
        for (int i = 0; i < kItemsPerThread; ++i) {
            const int c = beg + t + i * kThreads;
            if (c < end)
                install(c, ids[i], slots[i], positions[i]);
        }
    } else {
        for (int c = beg + t; c < end; c += kThreads) {
            const int slot = out[c];
            install(c, keys[c], slot, ~slot);
        }
    }
    // All CTAs selected from the same ordered cold-prefix snapshot. Exactly
    // the positions before stop_page become empty. At stop_page the final
    // count is known without waiting for each CTA's payload writes.
    const int stop_page = short_path ? cutoff.x : p.scratch[kLastVictimBlock];
    const int tail_count = short_path ? cutoff.y : p.scratch[kLastVictimRemaining];
    auto descriptor = [&](int i) {
        if (i < 0 || i >= total)
            return make_int2(-1, 0);
        if (i >= active) {
            const int j = i - active, id = p.free_blocks[free_count - 1 - j],
                      live = min(kBlockSize, n - j * kBlockSize);
            order[i] = id;
            atomicExch(recent + count_bucket(id), id);
            p.block_counts[id] = live;
            return make_int2(id, live);
        }
        const int id = order[i];
        if (i <= stop_page) {
            const int live = i == stop_page ? tail_count : 0;
            if (!short_path)
                p.block_counts[id] = live;
            return make_int2(id, live);
        }
        return make_int2(id, p.block_counts[id]);
    };

    // Tag disappearing descriptors in the old order. Each pair has exactly
    // one owner even when today's alternating parity leaves an edge unpaired.
    const int num_pairs = (total + parity + 1) / 2;
    const int first = partition_start(num_pairs, w, nw), last = partition_start(num_pairs, w + 1, nw);
    int removed = 0;
    for (int j = first + t; j < last; j += kThreads) {
        const int l = 2 * j - parity, r = l + 1;
        const int2 left = descriptor(l), right = descriptor(r);
        const int a = left.x, b = right.x, ca = left.y, cb = right.y;
        bool da = a >= 0 && !ca, db = b >= 0 && !cb;
        const unsigned live = __activemask();
        const bool fits = ca && cb && ca + cb <= kBlockSize;
        const unsigned todo = __ballot_sync(live, fits);
        if (fits) {
            const bool prepend = ca < cb;
            da = prepend;
            db = !prepend;
            const int lane = t & 31, leader = __ffs(todo) - 1;
            int pos = lane == leader ? atomicAdd(p.scratch + kMergeCount, __popc(todo)) : 0;
            pos = __shfl_sync(todo, pos, leader) + __popc(todo & ((1u << lane) - 1u));
            // A negative donor encodes a prepend. At most half the descriptors can form pairs.
            reinterpret_cast<int2*>(pairs)[pos] = make_int2(prepend ? b : a, prepend ? ~a : b);
            if (short_path && tail_count && (l == stop_page || r == stop_page))
                p.scratch[kBoundaryMerge] = pos;
        }
        if (da)
            order[l] = ~a;
        if (db)
            order[r] = ~b;
        removed += da + db;
    }
    int cta_removed;
    const int retired_before_thread = scan(removed, s, cta_removed);
    if (!t)
        p.scratch[kRetiredByCta + w] = cta_removed;
    grid.sync();
    if (!t && !w)
        p.scratch[kMissCount] = 0;
    const int empty_prefix = stop_page < 0 ? 0 : stop_page + (tail_count == 0);
    const int boundary_task = short_path ? p.scratch[kBoundaryMerge] : -1;
    auto trim_boundary = [&](int inner) {
        const int tag = order[stop_page];
        const int id = tag < 0 ? ~tag : tag;
        if (inner <= p.scratch[kLastVictimInner])
            p.block_slots[id * kBlockSize + inner] = -1;
        if (!inner)
            p.block_counts[id] = tail_count;
    };
    // Fully consumed descriptors leave the active order. Reuse overwrites their
    // entire payload. Only the last, partially consumed descriptor needs erasing.
    if (short_path && !w) {
        if (t < empty_prefix)
            p.block_counts[~order[t]] = 0;
        if (tail_count && boundary_task < 0 && t < kBlockSize)
            trim_boundary(t);
    }
    const int merges = p.scratch[kMergeCount];
    constexpr int merge_groups = kThreads / kBlockSize;
    int group = t / kBlockSize;
    for (int j = w + nw * group; j < merges; j += nw * merge_groups) {
        const int2 pair = reinterpret_cast<int2*>(pairs)[j];
        if (j == boundary_task) {
            trim_boundary(t % kBlockSize);
            sync_merge_group();
        }
        merge_pair(p, pair.x, pair.y < 0 ? ~pair.y : pair.y, pair.y < 0, merge_scratch[group]);
    }

    // Prefix over the CTA retirement totals. Each CTA compacts a disjoint
    // contiguous old-order interval while returning retired IDs to the pool.
    const int lower = lane < nw ? p.scratch[kRetiredByCta + lane] : 0;
    const int upper = lane + 32 < nw ? p.scratch[kRetiredByCta + lane + 32] : 0;
    const int total_removed = __reduce_add_sync(kWarpMask, lower + upper);
    int prefix = __reduce_add_sync(kWarpMask, (lane < w ? lower : 0) + (lane + 32 < w ? upper : 0));
    if (total_removed && total_removed == empty_prefix) {
        for (int i = w * kThreads + t; i < total; i += nw * kThreads) {
            int id = order[i];
            if (i < empty_prefix)
                p.free_blocks[free_base + i] = ~id;
            else
                next_order[i - empty_prefix] = id;
        }
    } else if (total_removed) {
        for (int base = first; base < last; base += kThreads) {
            const int j = base + t, l = 2 * j - parity, r = l + 1;
            const bool have_a = j < last && l >= 0 && l < total, have_b = j < last && r < total;
            int a = have_a ? order[l] : 0, b = have_b ? order[r] : 0;
            // With one pair per thread its retirement rank was already computed
            // when the merge queue was formed. Larger partitions scan one tile at a time.
            int part = 0;
            const int off = prefix + (last - first <= kThreads ? retired_before_thread
                                                               : scan((a < 0) + (b < 0), s, part));
            if (have_a) {
                if (a < 0)
                    p.free_blocks[free_base + off] = ~a;
                else
                    next_order[l - off] = a;
            }
            if (have_b) {
                int nrm_before = off + (a < 0);
                if (b < 0)
                    p.free_blocks[free_base + nrm_before] = ~b;
                else
                    next_order[r - nrm_before] = b;
            }
            prefix += part;
        }
    }
    if (!t && !w) {
        p.control[0] = total - total_removed;
        p.control[1] = free_base + total_removed;
        p.control[2] = total_removed ? 1 - bank : bank;
        p.control[3] = 1 - parity;
    }
}

// The graph binds an upper bound and a device count. Every CTA reads the
// same stream-ordered count before writing any LRU state or entering a barrier.
__global__ __launch_bounds__(kThreads) void counted_access_kernel(Pool p, const int* keys, int* out,
                                                                  bool* miss_mask, int limit,
                                                                  const int* valid_count) {
    const int n = *valid_count;
    if (n < 0 || n > limit) {
        __trap();
        return;
    }
    if (n == 0)
        return;
    __shared__ Shared s;
    __shared__ MergeScratch merges[kThreads / kBlockSize];
    const int threads = gridDim.x * kThreads;
    if (n <= threads)
        access_batch<1>(p, keys, out, miss_mask, n, s, merges);
    else if (n <= threads * 4)
        access_batch<4>(p, keys, out, miss_mask, n, s, merges);
    else
        access_batch<0>(p, keys, out, miss_mask, n, s, merges);
}

} // namespace mflashkv::cuda::lru_detail
