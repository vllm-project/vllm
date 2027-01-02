// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

// Inkling TP8. Only integer sums use shared atomics, never occurrence order.
#include <cuda_runtime.h>
#include <climits>
#include <cstdint>

#include "moe_ops.h"
#include "torch_utils.h"

namespace vllm::moe::eplb {
constexpr int E = 256, H = 512, N = 32;
constexpr unsigned FULL = 0xffffffff;

struct Descriptor {
  int slot0[E], slot1[E], split_idx[E], split_experts[N], num_splits;
};
static_assert(sizeof(Descriptor) == 801 * sizeof(int));

__device__ inline bool valid(int e) { return unsigned(e) < E; }
__device__ inline int tiles(int c) { return (c + 127) >> 7; }

// With no spare slots, apply the live permutation during the histogram pass.
template <bool Single>
__global__ void histogram(const int* ids, int n, int k, int tokens,
                          const int* cutoff, unsigned* chunks,
                          const int64_t* inverse, int* out) {
  __shared__ unsigned bins[E];
  int t = threadIdx.x, i = blockIdx.x * H + t;
  if (t < E) bins[t] = 0;
  int e = i < n ? ids[i] : -1;
  unsigned peers = __match_any_sync(FULL, e);
  unsigned record = __ballot_sync(FULL, i < min(max(*cutoff, 0), tokens) * k);
  __syncthreads();
  // Each 512-entry chunk fits both total and unpadded counts in one word.
  if (valid(e) && (t & 31) == __ffs(peers) - 1)
    atomicAdd(&bins[e],
              __popc(peers) | (unsigned(__popc(peers & record)) << 16));
  if (Single && i < n) out[i] = valid(e) ? int(inverse[e]) : -1;
  __syncthreads();
  if (t < E) chunks[blockIdx.x * E + t] = bins[t];
}

// The host publishes unique active slots. Only the owner updates statistics.
template <int S>
__device__ inline void emit(int slot, int base, int count, int record,
                            bool enabled, int* pass, int* local) {
  if (unsigned(slot - base) < S) {
    local[slot - base] = count;
    if (enabled) pass[slot] += record;
  }
}

template <int S, bool RecordAll = false>
__global__ void plan(unsigned* chunks, int rows, const Descriptor* desc,
                     const int64_t* inverse, const bool* enabled, int base,
                     int* pass, int* local, int* q0) {
  __shared__ int loads[8], first[E], second[E];
  __shared__ int hosts[N], work[N];
  int e = threadIdx.x;
  int p = S == 32 ? int(inverse[e]) : desc->slot0[e];
  int count = 0, record = 0;
#pragma unroll 8
  for (int h = 0; h < rows; ++h) {
    int idx = h * E + e;
    unsigned bin = chunks[idx];
    if (S != 32) chunks[idx] = count;
    count += bin & 0xffff;
    record += bin >> 16;
  }
  int q = count, r = -1;
  if (S != 32) {
    r = desc->slot1[e];
    int j = desc->split_idx[e];
    int splits = desc->num_splits;
    if (e < S) local[e] = 0;  // include dormant slots
    if (e < 8) loads[e] = 0;
    __syncthreads();
    if (splits) {
      int a = tiles(count);
      if (j >= 0) {
        hosts[j] = (p / S) | ((r / S) << 3);
        work[j] = a;
        a = tiles((count + 1) >> 1);
        int b = tiles(count >> 1);
        first[e] = a;
        second[e] = b;
        atomicAdd(&loads[r / S], b);
      }
      atomicAdd(&loads[p / S], a);
      __syncthreads();
      // One lane per rank rebalances 128-token tiles in split-expert order.
      if (e < 8) {
        int load = loads[e];
#pragma unroll
        for (int sweep = 0; sweep < 2; ++sweep) {
#pragma unroll 1
          for (int s = 0; s < splits; ++s) {
            int id = desc->split_experts[s];
            int x = hosts[s] & 7, y = hosts[s] >> 3, u = work[s];
            if (e == x) load -= first[id];
            if (e == y) load -= second[id];
            int lx = __shfl_sync(0xff, load, x);
            int ly = __shfl_sync(0xff, load, y);
            int a = min(u, max(0, u + ly - lx + 1) >> 1);
            if (e == x) {
              first[id] = a;
              load += a;
            }
            if (e == y) {
              second[id] = u - a;
              load += u - a;
            }
          }
        }
      }
      // Each allocation was updated only by its one host lane.
      __syncthreads();
      if (j >= 0) q = min(count, first[e] << 7);
    }
  }
  q0[e] = q;
  if constexpr (S == 32 && RecordAll) {
    // Ordinary EPLB records the whole permutation on each TP rank.
    if (unsigned(p - base) < S) local[p - base] = count;
    if (*enabled && unsigned(p) < E) pass[p] += record;
    return;
  }
  int rec0 = min(q, record);
  emit<S>(p, base, q, rec0, *enabled, pass, local);
  if (r >= 0) emit<S>(r, base, count - q, record - rec0, *enabled, pass, local);
}

// Chunk, warp and lane prefixes give a deterministic global occurrence index.
__global__ void remap(const int* ids, int n, const Descriptor* desc,
                      const unsigned* chunks, const int* q0, int* out) {
  __shared__ int before[16][N + 1];
  int t = threadIdx.x, i = blockIdx.x * H + t;
  int warp = t >> 5, lane = t & 31;
  int e = i < n ? ids[i] : -1;
  int p = valid(e) ? desc->slot0[e] : -1;
  if (desc->num_splits) {
    int j = valid(e) ? desc->split_idx[e] : -1;
    unsigned peers = __match_any_sync(FULL, e);
    before[warp][lane] = 0;
    __syncwarp();
    if (j >= 0 && lane == __ffs(peers) - 1) before[warp][j] = __popc(peers);
    __syncthreads();
    if (warp == 0 && lane < desc->num_splits) {
      int prefix = 0;
#pragma unroll
      for (int w = 0; w < 16; ++w) {
        int c = before[w][lane];
        before[w][lane] = prefix;
        prefix += c;
      }
    }
    __syncthreads();
    if (j >= 0) {
      int ordinal = chunks[blockIdx.x * E + e] + before[warp][j] +
                    __popc(peers & ((1u << lane) - 1));
      if (ordinal >= q0[e]) p = desc->slot1[e];
    }
  }
  if (i < n) out[i] = p;
}

static void launch(const int* ids, int tokens, int k, const void* map,
                   const bool* enabled, const int* cutoff, int rank, int s,
                   int* pass, int* local, unsigned* chunks, int* q0, int* out,
                   bool record_all, cudaStream_t stream) {
  int n = tokens * k;
  int rows = (n + H - 1) / H;
  if (s == 32) {
    auto inverse = static_cast<const int64_t*>(map);
    if (rows)
      histogram<true><<<rows, H, 0, stream>>>(ids, n, k, tokens, cutoff, chunks,
                                              inverse, out);
    if (record_all)
      plan<32, true><<<1, E, 0, stream>>>(chunks, rows, nullptr, inverse,
                                          enabled, rank * s, pass, local, q0);
    else
      plan<32><<<1, E, 0, stream>>>(chunks, rows, nullptr, inverse, enabled,
                                    rank * s, pass, local, q0);
    return;
  }
  auto desc = static_cast<const Descriptor*>(map);
  if (rows)
    histogram<false><<<rows, H, 0, stream>>>(ids, n, k, tokens, cutoff, chunks,
                                             nullptr, out);
  if (s == 33)
    plan<33><<<1, E, 0, stream>>>(chunks, rows, desc, nullptr, enabled,
                                  rank * s, pass, local, q0);
  else
    plan<34><<<1, E, 0, stream>>>(chunks, rows, desc, nullptr, enabled,
                                  rank * s, pass, local, q0);
  if (rows) remap<<<rows, H, 0, stream>>>(ids, n, desc, chunks, q0, out);
}
}  // namespace vllm::moe::eplb

void eplb_local_split_dispatch(
    torch::stable::Tensor ids, torch::stable::Tensor map,
    torch::stable::Tensor should_record,
    torch::stable::Tensor num_unpadded_tokens, int64_t ep_rank,
    torch::stable::Tensor expert_load_pass, torch::stable::Tensor local_counts,
    torch::stable::Tensor chunks, torch::stable::Tensor q0,
    torch::stable::Tensor out_ids) {
  using torch::headeronly::ScalarType;
  using namespace vllm::moe::eplb;
  const auto n = ids.numel(), width = local_counts.numel();
  const bool record_all = width == 32 && expert_load_pass.dim() == 2 &&
                          expert_load_pass.size(0) == 8 &&
                          expert_load_pass.size(1) == 32;
  const auto device = ids.device();
  STD_TORCH_CHECK(device.is_cuda() && ids.dim() == 2 && ids.size(1) > 0 &&
                      ids.size(1) <= INT_MAX && n <= INT_MAX - (H - 1) &&
                      ids.sizes() == out_ids.sizes() &&
                      (!n || ids.data_ptr() != out_ids.data_ptr()),
                  "Expected distinct [tokens, topk] CUDA input and output IDs");
  STD_TORCH_CHECK(
      ep_rank >= 0 && ep_rank < 8 && width >= 32 && width <= 34 &&
          (expert_load_pass.dim() == 1 || record_all) &&
          expert_load_pass.numel() == 8 * width && q0.numel() == E &&
          chunks.numel() >= (n + H - 1) / H * E && should_record.numel() == 1 &&
          num_unpadded_tokens.numel() == 1,
      "Invalid TP8 rank, counters or dispatch workspace");
  STD_TORCH_CHECK(
      width == 32 ? map.numel() == E && map.scalar_type() == ScalarType::Long
                  : map.numel() == 801 && map.scalar_type() == ScalarType::Int,
      "Expected an int64 inverse map or packed int32 split descriptor");
  for (const auto* tensor :
       {&ids, &map, &should_record, &num_unpadded_tokens, &expert_load_pass,
        &local_counts, &chunks, &q0, &out_ids}) {
    STD_TORCH_CHECK(
        tensor->device() == device && tensor->is_contiguous(),
        "Dispatch tensors must be contiguous and on the same CUDA device");
  }

  const torch::stable::accelerator::DeviceGuard guard(ids.get_device_index());
  launch(ids.const_data_ptr<int>(), ids.size(0), ids.size(1),
         map.const_data_ptr(), should_record.const_data_ptr<bool>(),
         num_unpadded_tokens.const_data_ptr<int>(), ep_rank, width,
         expert_load_pass.mutable_data_ptr<int>(),
         local_counts.mutable_data_ptr<int>(),
         reinterpret_cast<unsigned*>(chunks.mutable_data_ptr<int>()),
         q0.mutable_data_ptr<int>(), out_ids.mutable_data_ptr<int>(),
         record_all, get_current_cuda_stream(ids.get_device_index()));
  STD_CUDA_CHECK(cudaGetLastError());
}
