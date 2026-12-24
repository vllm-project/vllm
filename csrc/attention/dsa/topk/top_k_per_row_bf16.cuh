// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// BF16-native top_k_per_row_prefill (DeepSeek-V4.1 / GLM / DSA dense
// indexer). Matches the FP32 kernel contract in top_k_per_row.cu:
//   logits: [numRows, stride0] of BF16
//   rowStarts/rowEnds: [numRows] int32; select from
//       logits[row, rowStarts[row] : rowEnds[row]] (column step stride1)
//   outIndices: [numRows, topK] int32, indices relative to rowStarts[row],
//       short rows return 0..len-1 followed by -1 padding; order unspecified.
//
// 16-bit order-preserving BF16 key, 14-bit shared histogram, then a 2-bit
// threshold pass. The threshold bin is staged in shared memory when it fits
// (<= 6144 entries); otherwise a second row read emits its above-cut and tie
// entries in two phases so ties cannot consume slots needed by higher values.

#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace vllm {
namespace bf16_topk {

constexpr int kThreads = 1024;
constexpr int kBins = 1 << 14;
constexpr int kWarps = kThreads / 32;
constexpr int kStageCap = 6144;

__device__ __forceinline__ uint16_t order_key(uint16_t raw) {
  return (raw & 0x8000u) ? static_cast<uint16_t>(~raw)
                         : static_cast<uint16_t>(raw ^ 0x8000u);
}

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ uint32_t atom_add_shared(uint32_t* addr,
                                                    uint32_t value) {
  uint32_t old;
  uint32_t smem_addr = smem_u32(addr);
  asm volatile("atom.shared.add.u32 %0, [%1], %2;"
               : "=r"(old)
               : "r"(smem_addr), "r"(value)
               : "memory");
  return old;
}

__device__ __forceinline__ int shfl_down_i32(int value, int offset) {
  int out;
  asm volatile("shfl.sync.down.b32 %0, %1, %2, 0x1f, 0xffffffff;"
               : "=r"(out)
               : "r"(value), "r"(offset));
  return out;
}

__device__ __forceinline__ uint4 ld_global_v4(const uint4* ptr) {
  uint4 out;
  asm("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
      : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
      : "l"(ptr));
  return out;
}

__device__ __forceinline__ int warp_suffix_sum(int value) {
  int lane = static_cast<int>(threadIdx.x) & 31;
  int suffix = value;
#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    int other = shfl_down_i32(suffix, offset);
    if (lane + offset < 32) {
      suffix += other;
    }
  }
  return suffix;
}

template <class Func>
__device__ __forceinline__ void for_each_bf16(const uint16_t* row_ptr,
                                              int row_start, int row_len,
                                              int stride1, Func& func) {
  int tid = static_cast<int>(threadIdx.x);
  if (stride1 == 1) {
    const uint16_t* p = row_ptr + row_start;
    int n = row_len;
    uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    int head = static_cast<int>(((16u - (addr & 15u)) & 15u) >> 1);
    if (head > n) {
      head = n;
    }
    if (tid < head) {
      func(p[tid], tid);
    }
    const uint4* q = reinterpret_cast<const uint4*>(p + head);
    int nvec = (n - head) >> 3;
    for (int v = tid; v < nvec; v += kThreads) {
      uint4 w = ld_global_v4(q + v);
      int base = head + (v << 3);
      uint32_t words[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        uint32_t ww = words[j];
        func(static_cast<uint16_t>(ww & 0xFFFFu), base + 2 * j);
        func(static_cast<uint16_t>(ww >> 16), base + 2 * j + 1);
      }
    }
    int tail = head + (nvec << 3);
    for (int i = tail + tid; i < n; i += kThreads) {
      func(p[i], i);
    }
  } else {
    for (int i = tid; i < row_len; i += kThreads) {
      uint16_t raw = row_ptr[static_cast<int64_t>(row_start + i) * stride1];
      func(raw, i);
    }
  }
}

struct Hist14 {
  uint32_t* hist;
  __device__ __forceinline__ void operator()(uint16_t raw, int) const {
    uint32_t bin = static_cast<uint32_t>(order_key(raw)) >> 2;
    atom_add_shared(&hist[bin], 1u);
  }
};

struct ProcessPass {
  int* stage_idx;
  uint8_t* stage_low;
  int* out;
  int top_k;
  int threshold;
  bool stage;
  uint32_t* low_hist;
  uint32_t* out_count;
  uint32_t* stage_count;

  __device__ __forceinline__ void operator()(uint16_t raw, int idx) const {
    uint32_t key = order_key(raw);
    uint32_t high = key >> 2;
    if (high > static_cast<uint32_t>(threshold)) {
      uint32_t slot = atom_add_shared(out_count, 1u);
      if (slot < static_cast<uint32_t>(top_k)) {
        out[slot] = idx;
      }
    } else if (high == static_cast<uint32_t>(threshold)) {
      uint32_t low = key & 3u;
      atom_add_shared(&low_hist[low], 1u);
      if (stage) {
        uint32_t s = atom_add_shared(stage_count, 1u);
        if (s < static_cast<uint32_t>(kStageCap)) {
          stage_idx[s] = idx;
          stage_low[s] = static_cast<uint8_t>(low);
        }
      }
    }
  }
};

struct LowAbovePass {
  int* out;
  int threshold;
  int threshold_low;
  uint32_t* out_count;

  __device__ __forceinline__ void operator()(uint16_t raw, int idx) const {
    uint32_t key = order_key(raw);
    if ((key >> 2) == static_cast<uint32_t>(threshold) &&
        (key & 3u) > static_cast<uint32_t>(threshold_low)) {
      uint32_t slot = atom_add_shared(out_count, 1u);
      out[slot] = idx;
    }
  }
};

struct TiePass {
  int* out;
  int top_k;
  int threshold;
  int threshold_low;
  uint32_t* out_count;

  __device__ __forceinline__ void operator()(uint16_t raw, int idx) const {
    uint32_t key = order_key(raw);
    if ((key >> 2) != static_cast<uint32_t>(threshold) ||
        (key & 3u) != static_cast<uint32_t>(threshold_low)) {
      return;
    }
    uint32_t slot = atom_add_shared(out_count, 1u);
    if (slot < static_cast<uint32_t>(top_k)) {
      out[slot] = idx;
    }
  }
};

__global__ __launch_bounds__(kThreads) void bf16_topk_prefill_kernel(
    const uint16_t* __restrict__ logits, const int* __restrict__ row_starts,
    const int* __restrict__ row_ends, int* __restrict__ out_indices,
    int stride0, int stride1, int top_k) {
  extern __shared__ uint32_t smem[];
  uint32_t* hist = smem;

  __shared__ int s_threshold;
  __shared__ int s_threshold_count;
  __shared__ int s_count_above;
  __shared__ int s_threshold_low;
  __shared__ int s_warp_sums[kWarps];
  __shared__ uint32_t s_low_hist[4];
  __shared__ uint32_t s_out_count;
  __shared__ uint32_t s_stage_count;

  int row = static_cast<int>(blockIdx.x);
  int row_start = row_starts[row];
  int row_end = row_ends[row];
  int row_len = row_end - row_start;
  int* row_out = out_indices + static_cast<int64_t>(row) * top_k;
  const uint16_t* row_ptr = logits + static_cast<int64_t>(row) * stride0;
  int tid = static_cast<int>(threadIdx.x);

  if (row_len <= top_k) {
    for (int i = tid; i < top_k; i += kThreads) {
      row_out[i] = (i < row_len) ? i : -1;
    }
    return;
  }

  for (int i = tid; i < kBins; i += kThreads) {
    hist[i] = 0u;
  }
  __syncthreads();

  Hist14 hist14{hist};
  for_each_bf16(row_ptr, row_start, row_len, stride1, hist14);
  __syncthreads();

  int lane = tid & 31;
  int warp = tid >> 5;
  constexpr int kSeg = kBins / kThreads;  // 16
  int seg_base = tid * kSeg;
  int seg_sum = 0;
#pragma unroll
  for (int j = 0; j < kSeg; ++j) {
    seg_sum += static_cast<int>(hist[seg_base + j]);
  }
  int suffix = warp_suffix_sum(seg_sum);
  int warp_excl = suffix - seg_sum;
  if (lane == 0) {
    s_warp_sums[warp] = suffix;
  }
  __syncthreads();
  int warp_above = 0;
  for (int w = warp + 1; w < kWarps; ++w) {
    warp_above += s_warp_sums[w];
  }
  int base_above = warp_above + warp_excl;
  if (base_above < top_k && base_above + seg_sum >= top_k) {
    int acc = base_above;
#pragma unroll
    for (int j = kSeg - 1; j >= 0; --j) {
      int c = static_cast<int>(hist[seg_base + j]);
      if (acc + c >= top_k) {
        s_threshold = seg_base + j;
        s_threshold_count = c;
        s_count_above = acc;
        break;
      }
      acc += c;
    }
  }
  __syncthreads();

  int threshold = s_threshold;
  bool stage = s_threshold_count <= kStageCap;

  int* out = reinterpret_cast<int*>(smem);
  int* stage_idx = out + top_k;
  uint8_t* stage_low = reinterpret_cast<uint8_t*>(stage_idx + kStageCap);

  if (tid < 4) {
    s_low_hist[tid] = 0u;
  }
  if (tid == 0) {
    s_out_count = 0u;
    s_stage_count = 0u;
  }
  __syncthreads();

  ProcessPass pass2{stage_idx,  stage_low,    out,
                    top_k,      threshold,    stage,
                    s_low_hist, &s_out_count, &s_stage_count};
  for_each_bf16(row_ptr, row_start, row_len, stride1, pass2);
  __syncthreads();

  if (tid == 0) {
    int need = top_k - s_count_above;
    int acc = 0;
    for (int l = 3; l >= 0; --l) {
      int c = static_cast<int>(s_low_hist[l]);
      if (acc + c >= need) {
        s_threshold_low = l;
        break;
      }
      acc += c;
    }
  }
  __syncthreads();
  int threshold_low = s_threshold_low;

  if (stage) {
    uint32_t count = s_stage_count;
    for (uint32_t s = static_cast<uint32_t>(tid); s < count;
         s += static_cast<uint32_t>(kThreads)) {
      int low = static_cast<int>(stage_low[s]);
      if (low > threshold_low) {
        uint32_t slot = atom_add_shared(&s_out_count, 1u);
        out[slot] = stage_idx[s];
      }
    }
    __syncthreads();
    for (uint32_t s = static_cast<uint32_t>(tid); s < count;
         s += static_cast<uint32_t>(kThreads)) {
      int low = static_cast<int>(stage_low[s]);
      if (low == threshold_low) {
        uint32_t slot = atom_add_shared(&s_out_count, 1u);
        if (slot < static_cast<uint32_t>(top_k)) {
          out[slot] = stage_idx[s];
        }
      }
    }
  } else {
    LowAbovePass pass3a{out, threshold, threshold_low, &s_out_count};
    for_each_bf16(row_ptr, row_start, row_len, stride1, pass3a);
    __syncthreads();
    TiePass pass3b{out, top_k, threshold, threshold_low, &s_out_count};
    for_each_bf16(row_ptr, row_start, row_len, stride1, pass3b);
  }
  __syncthreads();

  for (int i = tid; i < top_k; i += kThreads) {
    row_out[i] = out[i];
  }
}

inline size_t shared_bytes(int top_k) {
  size_t hist_bytes = static_cast<size_t>(kBins) * sizeof(uint32_t);
  size_t out_bytes = static_cast<size_t>(top_k) * sizeof(int) +
                     static_cast<size_t>(kStageCap) * (sizeof(int) + 1) + 16;
  return out_bytes > hist_bytes ? out_bytes : hist_bytes;
}

inline cudaError_t launch(const uint16_t* logits, const int* row_starts,
                          const int* row_ends, int* out_indices, int num_rows,
                          int stride0, int stride1, int top_k,
                          cudaStream_t stream) {
  if (num_rows <= 0) {
    return cudaSuccess;
  }
  if (top_k <= 0 || top_k > 8192) {
    return cudaErrorInvalidValue;
  }
  size_t smem = shared_bytes(top_k);
  cudaError_t err = cudaFuncSetAttribute(
      bf16_topk_prefill_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
      static_cast<int>(smem));
  if (err != cudaSuccess) {
    return err;
  }
  bf16_topk_prefill_kernel<<<num_rows, kThreads, smem, stream>>>(
      logits, row_starts, row_ends, out_indices, stride0, stride1, top_k);
  return cudaGetLastError();
}

}  // namespace bf16_topk
}  // namespace vllm
