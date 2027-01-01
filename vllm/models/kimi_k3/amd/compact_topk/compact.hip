// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

// build.py extracts the exact final selection from the installed AITER
// sources at build time. See AITER-LICENSE for their MIT license and notices.
#include "exact.hpp"

namespace {
constexpr int kWidth = 1 << 20;
constexpr int kTop = 2048;
constexpr int kSample = 8192;
constexpr unsigned kCapacity = 12288;

constexpr unsigned kPilotSlots = 8;
struct alignas(256) Workspace {
  uint32_t threshold;
  float cutoff;
  unsigned count;
  unsigned overflow;
  // Pair4 uses the existing header padding. Keep records at byte 256.
  unsigned upper;
  unsigned progress[2];
  alignas(128) uint64_t ready[2 * kPilotSlots];
  alignas(256) uint64_t records[kCapacity];
};
static_assert(sizeof(Workspace) == 98560);

// Fused producers only write the active inbox. The original records
// remain private scratch for the final CTA's exact fallback.
struct FusedWorkspace {
  Workspace core;
  uint64_t inbox[2][kCapacity];
};
static_assert(sizeof(FusedWorkspace) == 295168);

// Fold the sampled scores into descending bins. Saturate extreme
// exponents while preserving a conservative lower bound for every bin.
constexpr unsigned kBins = 8192;
__device__ __forceinline__ unsigned bin_for(float x) {
  constexpr int half = kBins / 2;
  constexpr int bias = 112 * 128;
  const unsigned bits = __float_as_uint(x);
  const int slot = min(half - 1, max(0, int((bits & 0x7fffffffu) >> 16) - bias));
  return (bits >> 31) ? half + slot : half - 1 - slot;
}
__device__ __forceinline__ unsigned bound(unsigned bin) {
  constexpr unsigned half = kBins / 2;
  constexpr unsigned bias = 112 * 128;
  if (bin == kBins - 1) return 0x007fffffu;  // -inf
  if (bin == half - 1) return 0x7fffffffu;  // -0
  if (bin < half) return 0x80000000u + ((bias + half - 1u - bin) << 16);
  return 0x80000000u - ((bias + bin - half + 1u) << 16);
}

#ifdef K31_INLINE_PAIR4
}  // namespace
#include "inline.hip.hpp"
#else
// Map two aligned float4 reads per lane to the same 512 stratified runs as
// the staged 6.5-margin pilot. One histogram covers both admission bytes.
// Scores outside the represented exponent range saturate the edge bins.
__global__ __launch_bounds__(1024, 1)
void pilot(const float* logits, const int* ends, Workspace* ws) {
  constexpr int per = kBins / 1024;
  const int n = min(kWidth, max(0, *ends));
  const int tid = threadIdx.x;
  if (tid == 0) {
    ws->count = 0;
    ws->overflow = 0;
    if (n < kSample) {
      ws->threshold = 0;
      ws->cutoff = __builtin_inff();
    }
  }
  if (n < kSample) return;
  const float expected = float(kTop * kSample) / n;
  const unsigned rank = min(unsigned(kSample), unsigned(expected + 6.5f * sqrtf(expected) + 2.f));
  const unsigned n4 = unsigned(n) / 4;
  const unsigned run = unsigned(tid) / 4;
  auto sample = [&](unsigned r) {
    const unsigned start = (r * n4) / 512u;
    const unsigned end = ((r + 1) * n4) / 512u;
    const unsigned col = start + (end - start - 3u) / 2 + unsigned(tid % 4);
    return reinterpret_cast<const vfloat4*>(logits)[col];
  };
  const auto x = sample(run);
  const auto y = sample(run + 256);
  __shared__ __align__(16) unsigned counts[kBins];
  __shared__ unsigned totals[16];
#pragma unroll
  for (int i = 0; i < per; ++i) counts[i * 1024 + tid] = 0;
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    atomicAdd(&counts[bin_for(x[i])], 1u);
    atomicAdd(&counts[bin_for(y[i])], 1u);
  }
  __syncthreads();
  unsigned local[per] = {};
  unsigned group = 0;
#pragma unroll
  for (int i = 0; i < per; ++i) {
    local[i] = counts[tid * per + i];
    group += local[i];
  }
  const int lane = tid & 63;
  const int wave = tid >> 6;
  const unsigned sum = aiter::wave_inclusive_sum_dpp(group);
  if (lane == 63) totals[wave] = sum;
  __syncthreads();
  const unsigned subtotal = lane < wave ? totals[lane] : 0u;
  const unsigned carry = aiter::wave_inclusive_sum_dpp(subtotal);
  const unsigned before = sum - group + __shfl(carry, 15);
  if (before < rank && before + group >= rank) {
    unsigned offset = 0;
    unsigned prefix = before;
#pragma unroll
    for (int i = 0; i < per - 1; ++i) {
      prefix += local[i];
      offset += prefix < rank;
    }
    const unsigned threshold = bound(tid * per + offset);
    ws->threshold = threshold;
    ws->cutoff = key_to_fp32<false>(threshold);
  }
}
// Scan a 4096-element tile with four float4 loads per thread. Store the
// admitted records in LDS and make one global reservation per nonempty
// workgroup. The final selector sees an overflow flag if any reservation
// failed. In that case it ignores the candidate buffer and rescans the row.
__global__ __launch_bounds__(256) void compact4(const float* __restrict__ in,
                                               const int* ends, Workspace* ws) {
  constexpr int stride = 256 * 4;
  constexpr int tile = 4 * stride;
  const int n = min(kWidth, *ends);
  const int start = int(blockIdx.x) * tile;
  if (start >= n || n <= kTop) return;

  __shared__ uint64_t records[tile];
  __shared__ unsigned used;
  __shared__ unsigned base;
  if (threadIdx.x == 0) used = 0;
  const float cutoff = ws->cutoff;
  const int first = start + int(threadIdx.x) * 4;
  // kWidth is a whole number of tiles. Ignore invalid suffixes even if
  // previous launches left high logits there.
  vfloat4 data[4];
#pragma unroll
  for (int v = 0; v < 4; ++v) {
    data[v] = *reinterpret_cast<const vfloat4*>(in + first + v * stride);
  }
  __syncthreads();
#pragma unroll
  for (int v = 0; v < 4; ++v) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int pos = first + stride * v + j;
      const float x = data[v][j];
      if (!(x < cutoff) && pos < n) {
        const unsigned slot = atomicAdd(&used, 1u);
        records[slot] = (uint64_t(__float_as_uint(x)) << 32) | uint32_t(pos);
      }
    }
  }
  __syncthreads();
  const unsigned total = used;
  if (total == 0) return;
  if (threadIdx.x == 0) {
    const unsigned off = atomicAdd(&ws->count, total);
    base = off;
    if (off + total > kCapacity) atomicExch(&ws->overflow, 1u);
  }
  __syncthreads();
  if (base + total <= kCapacity) {
    for (unsigned i = threadIdx.x; i < total; i += 256) {
      ws->records[base + i] = records[i];
    }
  }
}
}  // namespace

extern "C" size_t k31_mid16h8_workspace_size() { return sizeof(Workspace); }

extern "C" int k31_mid16h8(const float* in, const int* ends, int* out,
                            Workspace* ws, hipStream_t stream) {
  // build.py specializes RowExtents to start at zero on every invocation.
  const RowExtents<true> ext{nullptr, ends};
  pilot<<<1, 1024, 0, stream>>>(in, ends, ws);
  compact4<<<kWidth / 4096, 256, 0, stream>>>(in, ends, ws);
  constexpr size_t dyn = kCapacity * 8 + 2 * WIDE_WORDS * 4;
  phase_c_select_contig<true, false, false, false><<<1, 1024, dyn, stream>>>(
      in, kWidth, ext, ws->records, &ws->count, &ws->overflow, kCapacity, kTop,
      TopkOut<false>{out}, RADIX_PASSES, false, 2, &ws->threshold);
  return static_cast<int>(hipPeekAtLastError());
}

// In the TP8 K2 variant each rank publishes just its selected row. The
// simultaneous tag and payload use one relaxed atomic per aligned word.
// Signed 21-bit payloads encode -1 and every index up to 1,048,575.
namespace {
constexpr unsigned kLastTag = 2046;
static_assert(kWidth <= 1 << 20);

__global__ __launch_bounds__(1024, 1)
void publish_indices(const float* in, const int* ends, Workspace* ws,
                     unsigned* rows, unsigned* seq) {
  const int tid = threadIdx.x;
  __shared__ __align__(16) int indices[kTop];
  __shared__ unsigned current;
  if (tid == 0) {
    const unsigned old = *seq;
    const unsigned next = old == kLastTag ? 1u : old + 1u;
    current = next;
    *seq = next;
  }
  const RowExtents<true> ext{nullptr, ends};
  k31_select_lds<true, false, false, false>(
      in, kWidth, ext, ws->records, &ws->count, &ws->overflow, kCapacity, kTop,
      TopkOut<false>{indices}, RADIX_PASSES, false, 2, &ws->threshold);
  __syncthreads();
  const unsigned tag = current;
  unsigned* dst = rows + (tag & 1u) * kTop;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int col = tid + 1024 * i;
    const unsigned word = (tag << 21) | (unsigned(indices[col]) & 0x1fffffu);
    __scoped_atomic_store_n(dst + col, word, __ATOMIC_RELAXED,
                            __MEMORY_SCOPE_SYSTEM);
  }
}
}  // namespace

extern "C" int k31_mid16h8_publish(const float* in, const int* ends,
                                    unsigned* rows, unsigned* seq,
                                    Workspace* ws, hipStream_t stream) {
  pilot<<<1, 1024, 0, stream>>>(in, ends, ws);
  compact4<<<kWidth / 4096, 256, 0, stream>>>(in, ends, ws);
  constexpr size_t dyn = kCapacity * 8 + 2 * WIDE_WORDS * 4;
  publish_indices<<<1, 1024, dyn, stream>>>(in, ends, ws, rows, seq);
  return static_cast<int>(hipPeekAtLastError());
}

// Pair4 combines H8 sampling and compaction. Only the K2 pull producer
// uses this path. Its private workspace is zero on entry to the first call.
namespace {
constexpr unsigned kTile = 4096;
constexpr unsigned kBoundary = 128;
constexpr unsigned kFineBins = 4096;
static_assert(__builtin_offsetof(Workspace, ready) == 128);
static_assert(__builtin_offsetof(Workspace, records) == 256);
static_assert(kTile * sizeof(uint64_t) == kBins * sizeof(unsigned));

struct Bounds {
  unsigned lo, hi;
};

// The low rank controls admission. The high rank only sets the scale of
// the second histogram. Both pilot widths use the same exact publisher.
template <bool Half>
__device__ __forceinline__ void pair_bounds(const float* x, unsigned n,
                                            unsigned* hist, Bounds* bounds) {
  const unsigned t = threadIdx.x, lane = t & 63, wave = t >> 6;
  constexpr unsigned samples = Half ? kSample / 2 : kSample;
  constexpr unsigned vectors = Half ? 2 : 4;
  constexpr float margin = Half ? 4.75f : 6.5f;
  const float expected = float(kTop * samples) / n;
  const unsigned rlo = min(samples, unsigned(expected + margin * sqrtf(expected) + 2.f));
  const unsigned rhi = max(1u, unsigned(expected * 0.5f));
  const unsigned n4 = n / 4;
  auto sample = [&](unsigned run) {
    const unsigned start = run * n4 / 512;
    const unsigned end = (run + 1) * n4 / 512;
    const unsigned col = start + (end - start - vectors + 1) / 2 + t % vectors;
    return reinterpret_cast<const vfloat4*>(x)[col];
  };
  const auto a = sample(t / vectors);
  vfloat4 b;
  if constexpr (!Half) b = sample(256 + t / vectors);
  __shared__ unsigned sums[16];
#pragma unroll
  for (int i = 0; i < 8; ++i) hist[t + i * 1024] = 0;
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    atomicAdd(hist + bin_for(a[i]), 1u);
    if constexpr (!Half) atomicAdd(hist + bin_for(b[i]), 1u);
  }
  __syncthreads();
  unsigned local[8], total = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    local[i] = hist[t * 8 + i];
    total += local[i];
  }
  const unsigned sum = aiter::wave_inclusive_sum_dpp(total);
  if (lane == 63) sums[wave] = sum;
  __syncthreads();
  const unsigned carry = aiter::wave_inclusive_sum_dpp(lane < wave ? sums[lane] : 0u);
  const unsigned prior = sum - total + __shfl(carry, 15);
  const bool low = prior < rlo && rlo <= prior + total;
  const bool high = prior < rhi && rhi <= prior + total;
  if (low || high) {
    unsigned prefix = prior, lo = 0, hi = 0;
#pragma unroll
    for (int i = 0; i < 7; ++i) {
      prefix += local[i];
      lo += prefix < rlo;
      hi += prefix < rhi;
    }
    if (low) bounds->lo = bound(t * 8 + lo);
    if (high) bounds->hi = bound(t * 8 + hi);
  }
}

template <bool Half>
__device__ __forceinline__ unsigned compact_tile(const float* x, unsigned n,
                                                 uint64_t* pilot,
                                                 uint64_t* records,
                                                 Bounds& bounds) {
  const unsigned t = threadIdx.x, block = blockIdx.x;
  __shared__ unsigned used;
  const auto data = reinterpret_cast<const vfloat4*>(x)[block * 1024 + t];
  if (t == 0) {
    used = 0;
    uint64_t pair = 0;
    if (block >= kPilotSlots) {
      // A relaxed atomic is enough because it carries both bounds. A CTA
      // that times out can compute the same pair without waiting on peers.
      for (int i = 0; i < 128 && !pair; ++i) {
        pair = __scoped_atomic_load_n(pilot + block % kPilotSlots,
                                      __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
        if (!pair) __builtin_amdgcn_s_sleep(1);
      }
    }
    bounds.lo = unsigned(pair);
    bounds.hi = unsigned(pair >> 32);
  }
  __syncthreads();
  if (!bounds.lo) {
    // All lanes take this branch together. The first barrier in pair_bounds
    // precedes any update of bounds, the last one here releases the histogram.
    pair_bounds<Half>(x, n, reinterpret_cast<unsigned*>(records), &bounds);
    __syncthreads();
    if (!t && block < kPilotSlots) {
      const uint64_t pair = uint64_t(bounds.lo) | (uint64_t(bounds.hi) << 32);
      __scoped_atomic_store_n(pilot + block, pair, __ATOMIC_RELAXED,
                              __MEMORY_SCOPE_DEVICE);
    }
  }
  const float cutoff = key_to_fp32<false>(bounds.lo);
#pragma unroll
  for (unsigned i = 0; i < 4; ++i) {
    const unsigned pos = block * kTile + t * 4 + i;
    const float v = data[i];
    if (pos < n && !(v < cutoff)) {
      const unsigned slot = atomicAdd(&used, 1u);
      records[slot] = (uint64_t(__float_as_uint(v)) << 32) | pos;
    }
  }
  __syncthreads();
  return used;
}

__global__ __launch_bounds__(1024, 1)
void pair4_compact(const float* x, const int* ends, Workspace* ws) {
  const unsigned n = min(kWidth, max(0, *ends));
  const unsigned t = threadIdx.x, block = blockIdx.x;
  if (n < kSample) {
    if (block == 0 && t == 0) {
      ws->threshold = 0;
      ws->upper = 0;
    }
    return;
  }
  if (block * kTile >= n) return;
  __shared__ __align__(16) uint64_t records[kTile];
  __shared__ Bounds bounds;
  __shared__ unsigned base;
  const unsigned count = compact_tile<false>(x, n, ws->ready, records, bounds);
  if (!block && !t) {
    ws->threshold = bounds.lo;
    ws->upper = bounds.hi;
  }
  if (!count) return;
  if (!t) {
    base = atomicAdd(&ws->count, count);
    if (base + count > kCapacity) atomicExch(&ws->overflow, 1u);
  }
  __syncthreads();
  if (base + count <= kCapacity) {
    for (unsigned i = t; i < count; i += 1024) ws->records[base + i] = records[i];
  }
}

constexpr uint64_t kReady = 0x80000000ull;

__device__ __forceinline__ uint64_t read_candidate(const uint64_t* ptr) {
  return __scoped_atomic_load_n(ptr, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
}

// Count coarse bins, rank only the bin containing the last winner with
// full 32-bit keys. False always means every lane will run AITER's selector.
template <bool Fused>
__device__ __forceinline__ bool refine_pair(unsigned* hist, const uint64_t* records,
                                            int* out, unsigned n, unsigned lo,
                                            unsigned hi) {
  constexpr unsigned iters = 8;
  const unsigned t = threadIdx.x, lane = t & 63, wave = t >> 6;
  // Only a short row has upper == 0. The lowest valid bound is 0x007fffff.
  if (n < kTop || n > iters * 1024 || hi < lo || !hi) return false;
  const int shift = max(0, 32 - __clz(max(1u, hi - lo)) - 12);
  __shared__ unsigned sums[16], pivot, pop, base, bad;
  uint64_t rec[iters];
  unsigned place[iters];
  auto ties = reinterpret_cast<uint64_t*>(hist + kFineBins);
#pragma unroll
  for (unsigned i = 0; i < iters; ++i) {
    const unsigned idx = t + 1024 * i;
    if constexpr (Fused) {
      rec[i] = idx < n ? read_candidate(records + idx) : 0;
    } else {
      rec[i] = idx < n ? records[idx] : 0;
    }
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) hist[t + i * 1024] = 0;
  if (!t) bad = 0;
  __syncthreads();
#pragma unroll
  for (unsigned i = 0; i < iters; ++i) {
    if (t + 1024 * i < n) {
      if constexpr (Fused) {
        // Reservation does not imply that all stores have finished. A
        // missing word can only divert the whole CTA to exact selection.
        uint64_t packed = rec[i];
        if (!packed) {
          for (int q = 0; q < 64 && !packed; ++q)
            packed = read_candidate(records + t + 1024 * i);
          if (!packed) atomicOr(&bad, 2u);
        }
        rec[i] = packed & ~kReady;
      }
      const unsigned key = sortable_key_bits<false>(unsigned(rec[i] >> 32));
      // Negative NaNs can pad an undersampled row. Let AITER check it.
      if (key < 0x01000000u) atomicOr(&bad, 1u);
      const unsigned bucket = (key > lo ? key - lo : 0u) >> shift;
      // Stripe the highest keys across 64 counters. Accept this entire
      // group together or defer to AITER when the pivot lands there.
      const unsigned bin = bucket >= kFineBins - 64 ? lane : kFineBins - 1 - bucket;
      const unsigned offset = atomicAdd(hist + bin, 1u);
      place[i] = (bin << 16) | offset;
    }
  }
  __syncthreads();
  unsigned v[4], total = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[i] = hist[t * 4 + i];
    total += v[i];
  }
  const unsigned sum = aiter::wave_inclusive_sum_dpp(total);
  if (lane == 63) sums[wave] = sum;
  __syncthreads();
  const unsigned carry = aiter::wave_inclusive_sum_dpp(lane < wave ? sums[lane] : 0u);
  unsigned prior = sum - total + __shfl(carry, 15);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    hist[t * 4 + i] = prior;
    if (prior < kTop && prior + v[i] >= kTop) {
      pivot = t * 4 + i;
      pop = v[i];
      base = prior;
    }
    prior += v[i];
  }
  __syncthreads();
  if (pivot < 64 || pop > kBoundary || bad) return false;
  const unsigned cut = pivot, start = base, count = pop;
#pragma unroll
  for (unsigned i = 0; i < iters; ++i) {
    if (t + 1024 * i < n) {
      const unsigned bin = place[i] >> 16, offset = place[i] & 65535u;
      if (bin < cut) out[hist[bin] + offset] = int(rec[i]);
      if (bin == cut) ties[offset] = rec[i];
    }
  }
  __syncthreads();
  // The index is unique and breaks equal-key ties within the boundary.
  for (unsigned i = wave; i < count; i += 16) {
    const auto center = ties[i];
    const unsigned key = sortable_key_bits<false>(unsigned(center >> 32));
    unsigned higher = 0;
#pragma unroll
    for (unsigned j = 0; j < kBoundary; j += 64) {
      if (j < count) {
        const bool live = lane + j < count;
        const auto other = ties[live ? lane + j : 0];
        const unsigned k = sortable_key_bits<false>(unsigned(other >> 32));
        const bool above =
            live && (k > key || (k == key && unsigned(other) < unsigned(center)));
        higher += __popcll(__ballot(above));
      }
    }
    if (!lane && start + higher < kTop) out[start + higher] = int(center);
  }
  return true;
}

__device__ __forceinline__ void publish_pair(unsigned* rows, unsigned tag,
                                             const int* indices) {
  const unsigned t = threadIdx.x;
  unsigned* dst = rows + (tag & 1u) * kTop;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int col = t + 1024 * i;
    const unsigned word = (tag << 21) | (unsigned(indices[col]) & 0x1fffffu);
    __scoped_atomic_store_n(dst + col, word, __ATOMIC_RELAXED,
                            __MEMORY_SCOPE_SYSTEM);
  }
}

__global__ __launch_bounds__(1024, 1)
void pair4_publish(const float* x, const int* ends, Workspace* ws,
                   unsigned* rows, unsigned* seq) {
  const unsigned t = threadIdx.x;
  __shared__ __align__(16) int indices[kTop];
  extern __shared__ __align__(16) uint32_t s_dyn[];
  const unsigned previous = *seq;
  if (ws->overflow || !refine_pair<false>(s_dyn, ws->records, indices, ws->count,
                                          ws->threshold, ws->upper)) {
    __syncthreads();
    const RowExtents<true> ext{nullptr, ends};
    k31_select_lds<true, false, false, false>(
        x, kWidth, ext, ws->records, &ws->count, &ws->overflow, kCapacity, kTop,
        TopkOut<false>{indices}, RADIX_PASSES, false, 2, &ws->threshold);
  }
  // Every lane has read the prior tag and consumed the workspace. Reset
  // even on fallback so the next serialized graph starts with clean slots.
  __syncthreads();
  const unsigned tag = previous == kLastTag ? 1u : previous + 1;
  if (!t) {
    ws->count = 0;
    ws->overflow = 0;
    *seq = tag;
  }
  if (t < kPilotSlots) ws->ready[t] = 0;
  publish_pair(rows, tag, indices);
}

// A tie or a saturated pivot may still leave a complete compacted list.
// Restore it for AITER. Missing candidates or counts outside the supported
// range leave count zero and force a full, independent scan of x.
__device__ __forceinline__ void restore_candidates(const uint64_t* inbox,
                                                    unsigned n, Workspace* ws) {
  if (n < kTop || n > kCapacity) return;
  __shared__ unsigned missing;
  if (!threadIdx.x) missing = 0;
  __syncthreads();
  for (unsigned i = threadIdx.x; i < n; i += 1024) {
    const uint64_t word = read_candidate(inbox + i);
    if (!word) atomicOr(&missing, 1u);
    ws->records[i] = word & ~kReady;
  }
  __syncthreads();
  if (!threadIdx.x && !missing) ws->count = n;
}

__global__ __launch_bounds__(1024, 1)
void pair4_fused(const float* x, const int* ends, FusedWorkspace* scratch,
                 unsigned* rows, unsigned* seq) {
  const unsigned n = min(kWidth, max(0, *ends));
  const unsigned t = threadIdx.x, block = blockIdx.x;
  const unsigned active = n < kSample ? 1u : (n + kTile - 1) / kTile;
  if (block >= active) return;
  extern __shared__ __align__(16) uint32_t s_dyn[];
  __shared__ unsigned epoch, base, arrival;
  __shared__ Bounds bounds;
  __shared__ __align__(16) int indices[kTop];
  if (!t)
    epoch = __scoped_atomic_load_n(seq, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
  __syncthreads();

  Workspace* ws = &scratch->core;
  const unsigned bank = epoch & 1u;
  uint64_t* inbox = scratch->inbox[bank];
  unsigned* progress = ws->progress + bank;
  // Even the tag wrap switches banks. Clear the opposite one during this
  // call. The stream boundary orders this clear before its next use.
  if (!block && t < kPilotSlots) ws->ready[(1u - bank) * kPilotSlots + t] = 0;
  const unsigned stripe = active >= 20 ? block - kPilotSlots : block;
  if (stripe < kCapacity / 1024) {
    for (unsigned i = stripe * 1024 + t; i < kCapacity; i += active * 1024)
      scratch->inbox[1u - bank][i] = 0;
  }

  unsigned total = 0;
  if (n >= kSample) {
    auto* records = reinterpret_cast<uint64_t*>(s_dyn);
    const unsigned count =
        compact_tile<true>(x, n, ws->ready + bank * kPilotSlots, records, bounds);
    // All active CTAs reserve once, including empty tiles. The low nine
    // bits hold up to 256 arrivals. The upper bits count up to 2^20 scores.
    // This counter elects the final CTA. Each candidate has its own atomic
    // readiness bit and needs no cross-CTA release or cache flush here.
    if (!t) {
      const unsigned prior = __scoped_atomic_fetch_add(
          progress, (count << 9) | 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
      base = prior >> 9;
      arrival = (prior & 511u) + 1;
    }
    __syncthreads();
    total = base + count;
    if (total <= kCapacity) {
      for (unsigned i = t; i < count; i += 1024)
        __scoped_atomic_store_n(inbox + base + i, records[i] | kReady,
                                __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    if (arrival != active) return;
    __syncthreads();
  }

  if (n < kSample || !refine_pair<true>(s_dyn, inbox, indices, total,
                                        bounds.lo, bounds.hi)) {
    __syncthreads();
    restore_candidates(inbox, total, ws);
    __syncthreads();
    const RowExtents<true> ext{nullptr, ends};
    k31_select_lds<true, false, false, false>(
        x, kWidth, ext, ws->records, &ws->count, &ws->overflow, kCapacity, kTop,
        TopkOut<false>{indices}, RADIX_PASSES, false, 2, &ws->threshold);
  }
  __syncthreads();
  const unsigned tag = epoch == kLastTag ? 1u : epoch + 1;
  if (!t) {
    ws->count = 0;
    __scoped_atomic_store_n(progress, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    __scoped_atomic_store_n(seq, tag, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
  }
  publish_pair(rows, tag, indices);
}

}  // namespace

extern "C" int k31_pair4_publish(const float* in, const int* ends,
                                  unsigned* rows, unsigned* seq,
                                  Workspace* ws, hipStream_t stream) {
  pair4_compact<<<kWidth / kTile, 1024, 0, stream>>>(in, ends, ws);
  const auto status = hipPeekAtLastError();
  if (status != hipSuccess) return static_cast<int>(status);
  constexpr size_t dyn = kCapacity * 8 + 2 * WIDE_WORDS * 4;
  pair4_publish<<<1, 1024, dyn, stream>>>(in, ends, ws, rows, seq);
  return static_cast<int>(hipPeekAtLastError());
}

extern "C" size_t k31_pair4_fused_workspace_size() {
  return sizeof(FusedWorkspace);
}

extern "C" int k31_pair4_fused_publish(const float* in, const int* ends,
                                        unsigned* rows, unsigned* seq,
                                        FusedWorkspace* ws, hipStream_t stream) {
  constexpr size_t dyn = kCapacity * 8 + 2 * WIDE_WORDS * 4;
  pair4_fused<<<kWidth / kTile, 1024, dyn, stream>>>(in, ends, ws, rows, seq);
  return static_cast<int>(hipPeekAtLastError());
}
#endif  // K31_INLINE_PAIR4
