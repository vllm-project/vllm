// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

// Device entry point for a 256 x 512 joined K2. Shared constants, layout
// and the exact AITER implementation come from compact.hip.
namespace {
constexpr unsigned kLastTag = 2046;
static_assert((kLastTag % 2) == 0 && kLastTag < (1u << 11));
constexpr unsigned kTile = 4096;
constexpr unsigned kBoundary = 128;
constexpr unsigned kFineBins = 4096;
static_assert(__builtin_offsetof(Workspace, ready) == 128);
static_assert(__builtin_offsetof(Workspace, records) == 256);
static_assert(kTile * sizeof(uint64_t) == kBins * sizeof(unsigned));

struct Bounds {
  unsigned lo, hi;
};

// 4096 samples. Every pair of adjacent counts fits in a dword with
// no carry, including when all keys saturate the same endpoint.
__device__ __forceinline__ void pair_bounds(const float* x, unsigned n,
                                            unsigned* hist, Bounds* bounds,
                                            unsigned* seq, unsigned& epoch,
                                            unsigned& used) {
  const unsigned t = threadIdx.x, lane = t & 63, wave = t >> 6;
  const float expected = float(kTop * 4096) / n;
  const unsigned rlo =
      min(4096u, unsigned(expected + 4.75f * sqrtf(expected) + 2.f));
  const unsigned rhi = max(1u, unsigned(expected * 0.5f));
  const unsigned n4 = n / 4;
  auto sample = [&](unsigned run) {
    const unsigned start = run * n4 / 512;
    const unsigned end = (run + 1) * n4 / 512;
    const unsigned col = start + (end - start - 1) / 2 + t % 2;
    return reinterpret_cast<const vfloat4*>(x)[col];
  };
  const auto a = sample(t >> 1);
  const auto b = sample(256 + (t >> 1));
  if (!t) {
    epoch =
        __scoped_atomic_load_n(seq, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    used = 0;
  }
  __shared__ unsigned sums[8];
#pragma unroll
  for (unsigned i = 0; i < 8; ++i) hist[t + i * 512] = 0;
  __syncthreads();
#pragma unroll
  for (unsigned i = 0; i < 4; ++i) {
    const unsigned ai = bin_for(a[i]), bi = bin_for(b[i]);
    atomicAdd(hist + (ai >> 1), 1u << (16 * (ai & 1u)));
    atomicAdd(hist + (bi >> 1), 1u << (16 * (bi & 1u)));
  }
  __syncthreads();
  unsigned v[8], total4 = 0;
#pragma unroll
  for (unsigned i = 0; i < 8; ++i) {
    v[i] = hist[t * 8 + i];
    total4 += v[i];
  }
  const unsigned total = (total4 & 65535u) + (total4 >> 16);
  const unsigned sum = aiter::wave_inclusive_sum_dpp(total);
  if (lane == 63) sums[wave] = sum;
  __syncthreads();
  const unsigned carry =
      aiter::wave_inclusive_sum_dpp(lane < wave ? sums[lane] : 0u);
  const unsigned prior = sum - total + __shfl(carry, 7);
  const bool low = prior < rlo && rlo <= prior + total;
  const bool high = prior < rhi && rhi <= prior + total;
  if (low || high) {
    unsigned prefix = prior, lo = 0, hi = 0;
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
      const unsigned first = prefix + (v[i] & 65535u);
      prefix = first + (v[i] >> 16);
      lo += (first < rlo) + (prefix < rlo);
      hi += (first < rhi) + (prefix < rhi);
    }
    if (low) bounds->lo = bound(t * 16 + lo);
    if (high) bounds->hi = bound(t * 16 + hi);
  }
}

constexpr uint64_t kKeep = 0xffffffff000fffffull;

__device__ __forceinline__ uint64_t classify(uint64_t rec, unsigned i,
                                             unsigned lo, unsigned shift,
                                             unsigned hi) {
  const unsigned key = sortable_key_bits<false>(unsigned(rec >> 32));
  unsigned bucket = (key > lo ? key - lo : 0u) >> shift;
  if (shift >= 17) {
    // A sortable-bit interval spanning zero puts nearly all useful
    // candidates in its end bins. Scale the numeric interval instead.
    // The affine map is nondecreasing. Full FP32 keys still decide ties.
    const unsigned span = max(0x80000000u - min(lo, 0x80000000u),
                              max(hi, 0x80000000u) - 0x80000000u);
    // With biased exponent e, multiply by 2^(9 - (e - 127)).
    // Clamp e so the scale is always a positive normal float.
    const unsigned e = max(9u, min(254u, span >> 23));
    const float scale = __uint_as_float((2u * 127u + 9u - e) << 23);
    const float f = __uint_as_float(unsigned(rec >> 32));
    bucket = unsigned(fminf(4032.f, fmaxf(0.f, fmaf(f, scale, 2048.f))));
  }
  // Bin 0 is reserved. One nonzero word now carries readiness, all
  // 32 score bits, 20 index bits and the 12-bit histogram index.
  const unsigned b = bucket >= 4096 - 64 ? max(1u, i & 63) : 4095 - bucket;
  const unsigned bin = key < 0x01000000u ? 0 : b;
  return rec | (uint64_t(bin) << 20);
}

__device__ __forceinline__ uint64_t read_candidate(const uint64_t* ptr) {
  return __scoped_atomic_load_n(ptr, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
}

__device__ __forceinline__ void publish_one(unsigned* dst, unsigned tag,
                                            unsigned col, unsigned index) {
  const unsigned word = (tag << 21) | (index & 0x1fffffu);
  __scoped_atomic_store_n(dst + col, word, __ATOMIC_RELAXED,
                          __MEMORY_SCOPE_SYSTEM);
}

// Count coarse bins, rank only the bin containing the last winner with
// full 32-bit keys. False always means every lane will run AITER's selector.
__device__ __forceinline__ bool refine_pair(unsigned* hist,
                                            const uint64_t* records,
                                            unsigned* dst, unsigned tag,
                                            unsigned n) {
  constexpr unsigned width = 512;
  constexpr unsigned per = kFineBins / width;
  constexpr unsigned iters = 8192 / width;
  const unsigned t = threadIdx.x, lane = t & 63, wave = t >> 6;
  if (n < kTop || n > 8192) return false;
  __shared__ unsigned sums[16], pivot, pop, base, bad;
  uint64_t rec[iters];
  unsigned place[iters];
  // Reserve one scratch counter per lane after the real histogram. Missing
  // live words enter bin 0 and force exact fallback just like the stock path.
  constexpr unsigned bins = kFineBins + width;
  static_assert((bins + 2 * 8192) * sizeof(unsigned) <=
                2 * (8192 + WIDE_WORDS) * sizeof(unsigned));
  auto sorted = reinterpret_cast<uint64_t*>(hist + bins);
#pragma unroll
  for (unsigned i = 0; i < iters; ++i) {
    const unsigned idx = t + width * i;
    rec[i] = idx < n ? read_candidate(records + idx) : 0;
  }
#pragma unroll
  for (unsigned i = 0; i <= per; ++i) hist[t + i * width] = 0;
  __syncthreads();
#pragma unroll
  for (unsigned i = 0; i < iters; ++i) {
    const unsigned idx = t + width * i;
    if (idx < n && !rec[i]) {
      for (int q = 0; q < 64 && !rec[i]; ++q)
        rec[i] = read_candidate(records + idx);
    }
  }
  // All lanes contribute a slot in all rounds. Padding goes to private
  // counters and cannot affect the histogram or the eventual boundary.
#pragma unroll
  for (unsigned i = 0; i < iters; ++i) {
    const unsigned bin =
        t + width * i < n ? unsigned(rec[i]) >> 20 : kFineBins + t;
    place[i] = (bin << 16) | atomicAdd(hist + bin, 1u);
  }
  __syncthreads();
  unsigned v[per], total = 0;
#pragma unroll
  for (int i = 0; i < per; ++i) {
    v[i] = hist[t * per + i];
    total += v[i];
  }
  // An unready word after bounded polling, or a reserved bin,
  // must force exact fallback even if the rest of the list suffices.
  if (!t) bad = v[0];
  const unsigned sum = aiter::wave_inclusive_sum_dpp(total);
  if (lane == 63) sums[wave] = sum;
  __syncthreads();
  const unsigned carry =
      aiter::wave_inclusive_sum_dpp(lane < wave ? sums[lane] : 0u);
  unsigned prior = sum - total + __shfl(carry, 7);
#pragma unroll
  for (int i = 0; i < per; ++i) {
    hist[t * per + i] = prior;
    if (prior < kTop && prior + v[i] >= kTop) {
      pivot = t * per + i;
      pop = v[i];
      base = prior;
    }
    prior += v[i];
  }
  __syncthreads();
  if (pivot < 64 || pop > kBoundary || bad) return false;
  const unsigned start = base, count = pop;
  // Prefix[bin] + the unique atomic offset permutes [0,n). All unused
  // lanes write to distinct slots beyond n, with no aliasing below n.
#pragma unroll
  for (unsigned i = 0; i < iters; ++i) {
    const unsigned index = t + width * i;
    const unsigned bin = place[i] >> 16;
    const unsigned dest = hist[bin] + (place[i] & 65535u);
    sorted[index < n ? dest : index] = rec[i] & kKeep;
  }
  __syncthreads();
  // The pivot and the fallback decision are now final. Every winner before
  // the pivot bin is independent of tie resolution. Publish them immediately
  // in 512-column stripes. The remaining words have exactly one tie owner.
#pragma unroll
  for (unsigned i = 0; i < 4; ++i) {
    const unsigned col = t + width * i;
    if (col < start) publish_one(dst, tag, col, unsigned(sorted[col]));
  }
  const uint64_t* ties = sorted + start;
  // The index is unique and breaks equal-key ties within the boundary.
  for (unsigned i = wave; i < count; i += width / 64) {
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
            live &&
            (k > key || (k == key && unsigned(other) < unsigned(center)));
        higher += __popcll(__ballot(above));
      }
    }
    if (!lane && start + higher < kTop)
      publish_one(dst, tag, start + higher, unsigned(center));
  }
  return true;
}

__device__ __forceinline__ void publish_pair(unsigned* rows, unsigned tag,
                                             const int* indices) {
  const unsigned t = threadIdx.x;
  unsigned* dst = rows + (tag & 1u) * kTop;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int col = t + 512 * i;
    const unsigned word = (tag << 21) | (unsigned(indices[col]) & 0x1fffffu);
    __scoped_atomic_store_n(dst + col, word, __ATOMIC_RELAXED,
                            __MEMORY_SCOPE_SYSTEM);
  }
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
  for (unsigned i = threadIdx.x; i < n; i += 512) {
    const uint64_t word = read_candidate(inbox + i);
    if (!word) atomicOr(&missing, 1u);
    ws->records[i] = word & kKeep;
  }
  __syncthreads();
  if (!threadIdx.x && !missing) ws->count = n;
}

}  // namespace

extern "C" __device__ __attribute__((always_inline)) unsigned k31_inline_pair4(
    uint64_t px, uint64_t pe, uint64_t aux, uint64_t local, uint64_t metadata,
    unsigned lds) {
  using g_i32 = int __attribute__((address_space(1)));
  using g_u32 = unsigned __attribute__((address_space(1)));
  using g_fp32 = float __attribute__((address_space(1)));
  using g_scratch = FusedWorkspace __attribute__((address_space(1)));
  const auto* x = (const float*)(const g_fp32*)(uintptr_t)px;
  const auto* ends = (const int*)(const g_i32*)(uintptr_t)pe;
  auto* scratch = (FusedWorkspace*)(g_scratch*)(uintptr_t)aux;
  auto* seq = (unsigned*)(g_u32*)(uintptr_t)(metadata + 64);
  auto* rows = (unsigned*)(g_u32*)(uintptr_t)local;
  using local_u32 = uint32_t __attribute__((address_space(3)));
  uint32_t* s_dyn = (uint32_t*)(local_u32*)(uintptr_t)lds;
  const unsigned n = __builtin_amdgcn_readfirstlane(min(kWidth, max(0, *ends)));
  const unsigned t = threadIdx.x, block = blockIdx.x ^ 128u;
  const unsigned tiles = n < kSample ? 0u : (n + kTile - 1) / kTile;
  // Logical CTAs 0..127 are precisely the 128 DSA consumers. Each
  // snapshots seq before voting, even for the shortest rows. The last
  // vote may advance seq as every consumer then owns its next tag.
  const unsigned active = max(128u, tiles);
  if (block >= active) return 0;
  const bool has_tile = block < tiles;
  __shared__ unsigned epoch, base, arrival, used;
  __shared__ Bounds bounds;
  // All workgroups can borrow this DSA arena until the caller's barrier.
  // The quick selector retains its original 8192-candidate layout.
  // AITER's keys-only mode reads each winning index back from its
  // complete record in global scratch. Its two wide histograms follow
  // the keys in LDS. The original output region stays disjoint.
  constexpr unsigned pos = 2 * 8192 + 2 * WIDE_WORDS;
  static_assert(kCapacity + 2 * WIDE_WORDS <= pos);
  static_assert(4 * (pos + kTop) <= 108544);
  int* indices = reinterpret_cast<int*>(s_dyn + pos);
  auto* records = reinterpret_cast<uint64_t*>(s_dyn);
  Workspace* ws = &scratch->core;
  unsigned count = 0;
  if (has_tile) {
    // Every nonempty producer gets exactly the same inclusive bounds.
    const auto data = reinterpret_cast<const vfloat4*>(x)[block * 1024 + t];
    const auto second =
        reinterpret_cast<const vfloat4*>(x)[block * 1024 + t + 512];
    pair_bounds(x, n, s_dyn, &bounds, seq, epoch, used);
    __syncthreads();
    const float cutoff = key_to_fp32<false>(bounds.lo);
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
      const unsigned loc = block * kTile + t * 4 + i;
      const float v = data[i], y = second[i];
      if (loc < n && !(v < cutoff)) {
        const unsigned slot = atomicAdd(&used, 1u);
        records[slot] = (uint64_t(__float_as_uint(v)) << 32) | loc;
      }
      if (loc + 2048 < n && !(y < cutoff)) {
        const unsigned slot = atomicAdd(&used, 1u);
        records[slot] = (uint64_t(__float_as_uint(y)) << 32) | (loc + 2048);
      }
    }
    __syncthreads();
    count = used;
  } else {
    // Padding CTAs snapshot the current state and vote before starting K2.
    // They do not touch any scores, wait for any pilot or build a histogram.
    if (!t)
      epoch =
          __scoped_atomic_load_n(seq, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    __syncthreads();
  }
  const unsigned tag = epoch == kLastTag ? 1u : epoch + 1;
  const unsigned bank = epoch & 1u;
  uint64_t* inbox = scratch->inbox[bank];
  unsigned* progress = ws->progress + bank;
  // At most 256 one-vote producers and 2^20 total candidates.
  // One fetch-add elects a single publisher without waiting for a CTA.
  static_assert(kWidth / kTile <= 256 && kWidth < (1u << 23));
  if (!t) {
    const unsigned prior = __scoped_atomic_fetch_add(
        progress, (count << 9) | 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    base = prior >> 9;
    arrival = (prior & 511u) + 1;
  }
  // Bank parity flips even across 2046->1. Clear the opposite inbox
  // before this launch ends, overlapping the reservation by wave zero.
  if (!block && t >= 128 && t < 128 + kPilotSlots)
    ws->ready[(1u - bank) * kPilotSlots + t - 128] = 0;
  if (block < 96 && t >= 256 && t < 384)
    scratch->inbox[1u - bank][block * 128 + (t - 256)] = 0;
  // Most tiles have <64 candidates. Wave one classifies the common case
  // in parallel with the reservation. Larger loads use all eight waves.
  const unsigned i0 = (t + 448u) & 511u;
  unsigned lo = 0, shift = 0;
  uint64_t first = 0;
  if (i0 < count) {
    lo = bounds.lo;
    shift = max(0, 32 - __clz(max(1u, bounds.hi - lo)) - 12);
    first = classify(records[i0], i0, lo, shift, bounds.hi);
  }
  __syncthreads();
  const unsigned total = base + count;
  if (total <= kCapacity && i0 < count) {
    __scoped_atomic_store_n(inbox + base + i0, first, __ATOMIC_RELAXED,
                            __MEMORY_SCOPE_DEVICE);
    for (unsigned i = i0 + 512; i < count; i += 512) {
      const uint64_t packed = classify(records[i], i, lo, shift, bounds.hi);
      __scoped_atomic_store_n(inbox + base + i, packed, __ATOMIC_RELAXED,
                              __MEMORY_SCOPE_DEVICE);
    }
  }
  if (arrival != active) return tag;
  // A delayed empty participant can win the final reservation. All
  // classification is in the ready words, so it needs no pilot or bounds.
  __syncthreads();

  unsigned* dst = rows + (tag & 1u) * kTop;
  const bool quick = n >= kSample && refine_pair(s_dyn, inbox, dst, tag, total);
  if (!quick) {
    __syncthreads();
    restore_candidates(inbox, total, ws);
    __syncthreads();
    const RowExtents<true> ext{nullptr, ends};
    k31_select_lds<true, false, false, false>(
        x, kWidth, ext, ws->records, &ws->count, &ws->overflow, kCapacity, kTop,
        TopkOut<false>{indices}, RADIX_PASSES, true, 2, &ws->threshold, s_dyn);
  }
  __syncthreads();

  if (!t) {
    ws->count = 0;
    __scoped_atomic_store_n(progress, 0u, __ATOMIC_RELAXED,
                            __MEMORY_SCOPE_DEVICE);
    __scoped_atomic_store_n(seq, tag, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
  }
  if (!quick) publish_pair(rows, tag, indices);
  return tag;
}
