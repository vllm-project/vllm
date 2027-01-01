// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <cub/block/block_scan.cuh>

namespace vllm::prefill512 {

constexpr int K = 512;
using Scan = cub::BlockScan<int, K>;

struct Scratch {
  typename Scan::TempStorage scan;
  union {
    int hist[2048];
    struct {
      int cols[K];
      unsigned keys[K];
    } bucket;
  };
  int output[K];
  int id[2048], count, low;
  float val[2048];
  int cut, before, size, pos, next;
};

// Larger unsigned keys win. Normalize zero and all NaNs before comparing.
__device__ __forceinline__ unsigned key(float x) {
  unsigned b = __float_as_uint(x);
  if ((b << 1) == 0) b = 0;
  return isnan(x) ? 0xffffffffu : (b & 0x80000000u ? ~b : b ^ 0x80000000u);
}

__device__ __forceinline__ int bin(float x) {
  unsigned h = __half_as_ushort(__float2half_rn(x));
  if (__float_as_uint(x) == 0x80000000u) h = 0;
  return isnan(x) ? 0 : (h & 0x8000 ? h : h ^ 0x7fff) >> 5;
}

template <typename F>
__device__ __forceinline__ void visit(const float* ptr, int n, F apply) {
  int offset = ((16 - (reinterpret_cast<uintptr_t>(ptr) & 15)) & 15) >> 2;
  const float4* x = reinterpret_cast<const float4*>(ptr + offset);
  const int n4 = (n - offset) / 4;
  for (int i = threadIdx.x; i < n4; i += K) {
    float4 v = x[i];
    int j = offset + 4 * i;
    apply(v.x, j);
    apply(v.y, j + 1);
    apply(v.z, j + 2);
    apply(v.w, j + 3);
  }
  int t = threadIdx.x;
  if (t < offset) apply(ptr[t], t);
  int j = offset + n4 * 4 + t;
  if (j < n) apply(ptr[j], j);
}

// Slow path for a very populous boundary bucket. The most frequent case
// here is a masked row with fewer than 512 finite entries.
__device__ __noinline__ void overflow(Scratch& b, const float* x, int n) {
  int t = threadIdx.x;
  unsigned prefix = 0, mask = 0;
  int need = K;
  for (int shift = 24; shift >= 0; shift -= 8) {
    b.hist[t] = 0;
    __syncthreads();
    for (int j = t; j < n; j += K) {
      unsigned v = key(x[j]);
      if ((v & mask) == prefix) {
        unsigned slot = 255 - ((v >> shift) & 255);
        unsigned equal = __match_any_sync(__activemask(), slot);
        if ((t & 31) == __ffs(equal) - 1) {
          atomicAdd(b.hist + slot, __popc(equal));
        }
      }
    }
    __syncthreads();
    int count = b.hist[t], start;
    Scan(b.scan).ExclusiveSum(count, start);
    if (start < need && need <= start + count) {
      b.cut = t;
      b.before = start;
    }
    __syncthreads();
    prefix |= unsigned(255 - b.cut) << shift;
    mask |= 255u << shift;
    need -= b.before;
    __syncthreads();
  }
  int tie = 0;
  for (int offset = 0; offset < n; offset += K) {
    int j = offset + t;
    unsigned v = j < n ? key(x[j]) : 0u;
    if (tie >= need) {
      if (j < n && v > prefix) b.output[atomicAdd(&b.pos, 1)] = j;
      continue;
    }
    int count = j < n && v == prefix;
    int prev, total;
    Scan(b.scan).ExclusiveSum(count, prev, total);
    if (j < n && (v > prefix || (count && tie + prev < need))) {
      b.output[atomicAdd(&b.pos, 1)] = j;
    }
    tie += total;
    __syncthreads();
  }
}

// Partition the k selected columns by position. One scan locates each
// group. Rank only against columns in the same small group.
__device__ __forceinline__ void ordered(Scratch& b, int n, int* dst) {
  int t = threadIdx.x;
  int col = b.output[t];
  // Use the high nine bits of the row-relative column.
  int group = col >> (32 - __clz(unsigned(n - 1)) - 9);
  b.hist[t] = 0;
  __syncthreads();
  int lane = atomicAdd(&b.hist[group], 1);
  __syncthreads();
  int count = b.hist[t], base;
  Scan(b.scan).ExclusiveSum(count, base);
  b.hist[t] = base;
  b.hist[K + t] = count;
  __syncthreads();
  int start = b.hist[group], len = b.hist[K + group];
  b.output[start + lane] = col;
  __syncthreads();
  int rank = 0;
  for (int j = 0; j < len; ++j) rank += b.output[start + j] < col;
  dst[start + rank] = col;
}

// For a concentrated distribution, try the middle element as pivot. Verify
// the exact global counts before using it. Only scan ties up to the last
// required one, even on a fully masked row.
__device__ __noinline__ bool plateau(Scratch& b, const float* x, int n,
                                     int* dst) {
  int t = threadIdx.x;
  unsigned pivot = key(x[n / 2]);
  int equal = 0;
  int greater = 0;
  visit(x, n, [&](float v, int j) {
    unsigned h = key(v);
    equal += h == pivot;
    greater += h > pivot;
  });
  int base, total;
  Scan(b.scan).ExclusiveSum(greater, base, total);
  __syncthreads();
  int prev, tied;
  Scan(b.scan).ExclusiveSum(equal, prev, tied);
  __syncthreads();
  if (total >= K || total + tied < K) return false;
  if (tied == n) {
    dst[t] = t;
    return true;
  }
  if (greater) {
    visit(x, n, [&](float v, int j) {
      if (key(v) > pivot) b.output[base++] = j;
    });
  }
  int offset = total;
  for (int j = t; offset < K; j += K) {
    int match = j < n && key(x[j]) == pivot;
    Scan(b.scan).ExclusiveSum(match, prev, tied);
    if (match && offset + prev < K) b.output[offset + prev] = j;
    offset += tied;
    __syncthreads();
  }
  ordered(b, n, dst);
  return true;
}

constexpr int Capacity = 2048;
constexpr int Step = 16;
// Like sampled_topk.cuh for decode, use a sample for buffer sizing only.
// Sample separated 32-element sectors. The estimate only controls buffering.
// Underflow and overflow retry the full row with the same ranking contract.
__device__ __forceinline__ bool filter(Scratch& b, const float* x, int n) {
  int t = threadIdx.x;
  for (int i = t; i < 2048; i += K) b.hist[i] = 0;
  __syncthreads();
  // Rotate the sampled sector so a recurrent layout is not always hit.
  for (int j = t; j < n / Step; j += K) {
    int group = j >> 5;
    int lane = j & 31;
    int c = group * (32 * Step) + ((group * 5 + 3) & (Step - 1)) * 32 + lane;
    if (c < n) atomicAdd(&b.hist[bin(x[c])], 1);
  }
  __syncthreads();
  int bins[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) bins[i] = b.hist[t * 4 + i];
  int base;
  Scan(b.scan).ExclusiveSum(bins[0] + bins[1] + bins[2] + bins[3], base);
  // Aim near half the 2048 slots, leaving room for estimation error.
  constexpr int goal = 1056 / Step;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    if (base < goal && goal <= base + bins[i]) {
      b.low = bins[i] > Capacity / Step ? -1 : t * 4 + i;
    }
    base += bins[i];
  }
  __syncthreads();
  if (b.low < 0) return false;
  int h = (b.low << 5) | 31;
  float lower = __half2float(__ushort_as_half(h & 0x8000 ? h : h ^ 0x7fff));
  visit(x, n, [&](float v, int col) {
    if (!(v < lower)) {
      int offset = atomicAdd(&b.count, 1);
      if (offset < Capacity) {
        b.val[offset] = v;
        b.id[offset] = col;
      }
    }
  });
  __syncthreads();
  return b.count >= K && b.count <= Capacity;
}

static __global__ __launch_bounds__(K) void prefill(const float* logits,
                                                    const int* starts,
                                                    const int* ends,
                                                    int* output, int64_t stride,
                                                    int64_t out_stride) {
  __shared__ Scratch b;
  int t = threadIdx.x;
  int start = starts[blockIdx.x];
  int n = ends[blockIdx.x] - start;
  int* dst = output + int64_t(blockIdx.x) * out_stride;
  if (n <= K) {
    dst[t] = t < n ? t : -1;
    return;
  }
  const float* x = logits + int64_t(blockIdx.x) * stride + start;
  if (!t) {
    b.count = 0;
    b.low = 2047;
  }
  __syncthreads();
  bool compact = n >= 32768 && filter(b, x, n);
  if (b.low < 0 && plateau(b, x, n, dst)) return;
#pragma unroll
  for (int i = 0; i < 4; ++i) b.hist[i * K + t] = 0;
  if (!t) {
    b.pos = b.next = b.size = b.cut = 0;
  }
  __syncthreads();
  auto add_hist = [&](float v, int) {
    if (v != -CUDART_INF_F) atomicAdd(&b.hist[bin(v)], 1);
  };
  if (compact) {
    for (int i = t; i < b.count; i += K) add_hist(b.val[i], i);
  } else {
    visit(x, n, add_hist);
  }
  __syncthreads();
  int bins[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) bins[i] = b.hist[4 * t + i];
  int base;
  Scan(b.scan).ExclusiveSum(bins[0] + bins[1] + bins[2] + bins[3], base);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    if (base < K && K <= base + bins[i]) {
      b.cut = t * 4 + i;
      b.before = base;
      b.size = bins[i];
    }
    base += bins[i];
  }
  __syncthreads();
  // Retry the original row if the boundary bucket does not fit.
  int size = b.size;
  int cut = b.cut;
  if (size == 0 || size > K || cut >= 2016) {
    overflow(b, x, n);
  } else {
    auto add_selected = [&](float v, int j) {
      int bucket = bin(v);
      if (bucket < cut) b.output[atomicAdd(&b.pos, 1)] = j;
      if (bucket == cut) {
        int i = atomicAdd(&b.next, 1);
        b.bucket.cols[i] = j;
        b.bucket.keys[i] = key(v);
      }
    };
    if (compact) {
      for (int i = t; i < b.count; i += K) add_selected(b.val[i], b.id[i]);
    } else {
      visit(x, n, add_selected);
    }
    __syncthreads();
    // Atomic reservations choose staging slots only. Rank the boundary
    // by full score and then by row-relative column.
    if (t < size) {
      unsigned a = b.bucket.keys[t];
      int c = b.bucket.cols[t], rank = b.before;
      for (int j = 0; j < size; ++j) {
        unsigned o = b.bucket.keys[j];
        rank += (o > a) || (o == a && b.bucket.cols[j] < c);
      }
      if (rank < K) b.output[rank] = c;
    }
  }
  __syncthreads();
  ordered(b, n, dst);
}
}  // namespace vllm::prefill512
