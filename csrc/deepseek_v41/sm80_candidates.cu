// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

// Score reused V4.1 MXFP4 candidate blocks directly from the paged indexer
// cache. Keep the score matrix narrow even for a million-token context.
#include <algorithm>
#include <climits>
#include <tuple>

#include <cuda_runtime.h>
#include <math_constants.h>
#include <cub/block/block_radix_sort.cuh>
#include <torch/csrc/stable/library.h>

#include "sm80_mxfp4.cuh"
#include "torch_utils.h"

namespace {
using torch::headeronly::ScalarType;
using torch::stable::Tensor;
using vllm::dsv41::Pair;
using vllm::dsv41::unpack;
using u32 = uint32_t;
using i64 = int64_t;
using u8 = uint8_t;
constexpr int kHeads = 32;
constexpr int kDim = 128;
constexpr int kBlock = 8;
constexpr int kCount = 2048;
constexpr int kWidth = kCount * kBlock;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kQWords = kHeads * kDim / 2;

struct alignas(16) Page {
  i64 values, scales;
};
struct Words {
  u32 v0, v1, v2, v3;
};

__device__ __forceinline__ int q_index(int k, int h8, int lane) {
  return (k * 4 + h8) * 32 + lane;
}
__device__ __forceinline__ int q_byte(int k, int h8, int lane) {
  return (h8 * 8 + lane / 4) * 64 + 8 * k + (lane & 3);
}
__device__ __forceinline__ int q_scale(int k, int h8, int lane) {
  return (h8 * 8 + lane / 4) * 4 + k / 2;
}

// A page stores B x 64 value bytes followed by B x 4 scale bytes. Its
// physical stride may include padding. Every group of 8 keys fits one page.
__device__ __forceinline__ Page address(int page, int block, int page_size,
                                        i64 stride) {
  const int local = (block * kBlock) % page_size;
  const i64 base = i64(page) * stride;
  return {base + local * 64, base + page_size * 64 + local * 4};
}

// A lane loads 16 bytes for a 32-dim scale group. Transpose its 4x4
// bytes, then exchange one word with each other lane in this quad.
__device__ __forceinline__ Words byte_transpose(Words x) {
  u32 a = __byte_perm(x.v0, x.v1, 0x5140);
  u32 b = __byte_perm(x.v2, x.v3, 0x5140);
  u32 c = __byte_perm(x.v0, x.v1, 0x7362);
  u32 d = __byte_perm(x.v2, x.v3, 0x7362);
  return {__byte_perm(a, b, 0x5410), __byte_perm(a, b, 0x7632),
          __byte_perm(c, d, 0x5410), __byte_perm(c, d, 0x7632)};
}

struct Args {
  const u8 *q, *qscale, *cache;
  const float* weight;
  const int *starts, *ends, *requests, *table, *candidates;
  Page* pages;
  Pair* query;
  int *ordered, *packed_len, *key_len;
  float* scores;
  i64 table_stride, cand_stride, page_stride;
  int requests_size, table_rows, table_cols, page_count, page_size;
  int max_keys;
};

__global__ void plan(Args a) {
  constexpr int per = kCount / kThreads;
  using Sort = cub::BlockRadixSort<u32, kThreads, per>;
  __shared__ typename Sort::TempStorage scratch;
  const int r = blockIdx.x;
  const int t = threadIdx.x;
  const int start = a.starts[r];
  const int end = a.ends[r];
  const int n = (start >= 0 && end >= start && end <= a.requests_size)
                    ? min(end - start, a.max_keys)
                    : 0;
  // token_to_seq is indexed by a gathered *key*, not a query index.
  const int req = n ? a.requests[start] : -1;
  const int count = min(kCount, (n + kBlock - 1) / kBlock);
  if (t == 0) {
    a.key_len[r] = n;
    a.packed_len[r] = count * kBlock;
  }
  // Initialize only the tail beyond the active groups of shorter rows.
  for (int col = count * kBlock + t; col < kWidth; col += kThreads)
    a.scores[i64(r) * kWidth + col] = -CUDART_INF_F;
  // Consume the unchanged source list in any order, including -1 padding.
  // Sort logical IDs before remapping to physical pages. This preserves
  // ascending key order for the compact selector, including threshold ties.
  u32 keys[per];
#pragma unroll
  for (int j = 0; j < per; ++j) {
    int b = a.candidates[r * a.cand_stride + j * kThreads + t];
    keys[j] = (b >= 0 && b <= (n - 1) / kBlock && n > 0) ? u32(b) : ~0u;
  }
  // At most 1,048,576 keys. The all-ones sentinel needs one extra bit.
  Sort(scratch).SortBlockedToStriped(keys, 0, 18);
  bool missing = false;
#pragma unroll
  for (int j = 0; j < per; ++j) {
    const int c = t + j * kThreads;
    const int b = int(keys[j]);
    int page = -1;
    if (c < count && b >= 0 && u32(req) < u32(a.table_rows)) {
      int col = (b * kBlock) / a.page_size;
      if (col < a.table_cols) page = a.table[req * a.table_stride + col];
    }
    const bool valid = u32(page) < u32(a.page_count);
    missing |= c < count && (!valid || b != c);
    const i64 index = i64(r) * kCount + c;
    a.pages[index] =
        valid ? address(page, b, a.page_size, a.page_stride) : Page{-1, -1};
    a.ordered[index] = valid ? b : -1;
  }
  // decode_topk takes every key of a short row without reading the scores.
  // Only allow that shortcut when all of the row's pages are present.
  if (n <= 512 && __syncthreads_or(missing) && t == 0) {
    a.key_len[r] = 0;
  }
  // Decode the 32 query heads once per row directly into m16n8k16
  // fragments. Every scoring warp reuses these, independent of the split.
  const int lane = t % 32;
  const int k = t / 32;
#pragma unroll
  for (int h = 0; h < 4; ++h) {
    const u8* v = a.q + i64(r) * kHeads * 64 + q_byte(k, h, lane);
    u32 s = a.qscale[i64(r) * kHeads * 4 + q_scale(k, h, lane)] * 0x00800080u;
    a.query[i64(r) * (kQWords / 2) + q_index(k, h, lane)] = {unpack(v[0], s),
                                                             unpack(v[4], s)};
  }
}

template <int Bit>
__device__ __forceinline__ void exchange(u32& a, u32& b, int lane) {
  bool high = (lane & Bit) != 0;
  u32 x = __shfl_xor_sync(0xffffffffu, high ? a : b, Bit);
  if (high)
    a = x;
  else
    b = x;
}

__device__ __forceinline__ Words transpose(uint4 raw, int lane) {
  Words x = byte_transpose({raw.x, raw.y, raw.z, raw.w});
  exchange<1>(x.v0, x.v1, lane);
  exchange<1>(x.v2, x.v3, lane);
  exchange<2>(x.v0, x.v2, lane);
  exchange<2>(x.v1, x.v3, lane);
  return x;
}

__device__ __forceinline__ void mma(float* d, Pair a, Pair b, u32 k0, u32 k1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a.lo), "r"(b.lo), "r"(a.hi), "r"(b.hi), "r"(k0), "r"(k1));
}

__device__ __forceinline__ float finish(float* d, int j, const float* weights) {
  float s = 0.0f;
#pragma unroll
  for (int h = 0; h < 4; ++h)
    s = __fmaf_rn(fmaxf(d[2 * h + j], 0.0f), weights[h], s);
#pragma unroll
  for (int offset = 4; offset <= 16; offset *= 2)
    s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, offset));
  return s;
}

// One warp scores a complete 8-key block against all 32 query heads. The
// head reduction follows the SM80 CuTe scorer's four FMAs and XOR 4/8/16.
__global__ void score(Args a) {
  const int r = blockIdx.y;
  const int lane = threadIdx.x % 32;
  const int g = lane / 4;
  const int t = lane % 4;
  const int n = a.key_len[r];
  const int count = a.packed_len[r] / kBlock;
  const int first = blockIdx.x * kWarps + threadIdx.x / 32;
  if (first >= count) return;  // warp-uniform
  Pair q[8][4];
  float weights[4];
#pragma unroll
  for (int h = 0; h < 4; ++h) {
    weights[h] = a.weight[i64(r) * kHeads + 8 * h + g];
#pragma unroll
    for (int k = 0; k < 8; ++k)
      q[k][h] = a.query[i64(r) * (kQWords / 2) + q_index(k, h, lane)];
  }
  for (int slot = first; slot < count; slot += gridDim.x * kWarps) {
    const i64 index = i64(r) * kCount + slot;
    const Page page = a.pages[index];
    const int logical = a.ordered[index];
    const int pos = logical * kBlock;
    // A partial final group can contain future keys in the same cache page.
    uint4 raw = make_uint4(0, 0, 0, 0);
    u32 scales = 0;
    if (page.values >= 0 && pos + g < n) {
      raw = *reinterpret_cast<const uint4*>(a.cache + page.values + g * 64 +
                                            t * 16);
      scales = *reinterpret_cast<const u32*>(a.cache + page.scales + g * 4);
    }
    const Words v = transpose(raw, lane);
    const u32 bytes[] = {v.v0, v.v1, v.v2, v.v3};
    float d[8] = {};
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const u32 s = ((scales >> (8 * (k / 2))) & 255u) * 0x00800080u;
      const u32 word = bytes[k / 2] >> ((k % 2) * 16);
      const u32 k0 = unpack(word, s), k1 = unpack(word >> 8, s);
      mma(d, q[k][0], q[k][1], k0, k1);
      mma(d + 4, q[k][2], q[k][3], k0, k1);
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const float x = finish(d, j, weights);
      const int within = t * 2 + j;
      const bool valid = logical >= 0 && pos + within < n;
      if (lane < 4) {
        const int col = slot * kBlock + within;
        a.scores[i64(r) * kWidth + col] = valid ? x : -CUDART_INF_F;
      }
    }
  }
}

void check_launch() {
  const auto err = cudaGetLastError();
  STD_TORCH_CHECK(err == cudaSuccess,
                  "SM80 paged candidate logits: ", cudaGetErrorString(err));
}

std::tuple<Tensor, Tensor, Tensor, Tensor> candidate_logits(
    const Tensor& q, const Tensor& qscale, const Tensor& cache,
    const Tensor& weights, const Tensor& starts, const Tensor& ends,
    const Tensor& requests, const Tensor& table, const Tensor& candidates,
    int64_t max_keys) {
  STD_TORCH_CHECK(q.is_cuda() && q.scalar_type() == ScalarType::Byte &&
                      q.dim() == 3 && q.size(0) > 0 && q.size(0) <= 512 &&
                      q.size(1) == kHeads && q.size(2) == 64 &&
                      q.is_contiguous(),
                  "q must be CUDA contiguous uint8 [1..512, 32, 64]");
  const int rows = q.size(0);
  for (auto* x : {&qscale, &cache, &weights, &starts, &ends, &requests, &table,
                  &candidates}) {
    STD_TORCH_CHECK(
        x->is_cuda() && x->get_device_index() == q.get_device_index(),
        "candidate logits inputs must share a CUDA device");
  }
  STD_TORCH_CHECK(qscale.scalar_type() == ScalarType::Byte &&
                      qscale.dim() == 3 && qscale.size(0) == rows &&
                      qscale.size(1) == kHeads && qscale.size(2) == 4 &&
                      qscale.is_contiguous(),
                  "qscale must be contiguous uint8 [rows, 32, 4]");
  STD_TORCH_CHECK(weights.scalar_type() == ScalarType::Float &&
                      weights.dim() == 2 && weights.size(0) == rows &&
                      weights.size(1) == kHeads && weights.is_contiguous(),
                  "weights must be contiguous float32 [rows, 32]");
  for (auto* x : {&starts, &ends}) {
    STD_TORCH_CHECK(x->scalar_type() == ScalarType::Int && x->dim() == 1 &&
                        x->size(0) == rows && x->is_contiguous(),
                    "starts and ends must be contiguous int32 [rows]");
  }
  STD_TORCH_CHECK(requests.scalar_type() == ScalarType::Int &&
                      requests.dim() == 1 && requests.size(0) > 0 &&
                      requests.size(0) <= INT_MAX && requests.is_contiguous(),
                  "requests must be a contiguous int32 key-to-request map");
  STD_TORCH_CHECK(table.scalar_type() == ScalarType::Int && table.dim() == 2 &&
                      table.size(0) > 0 && table.size(0) <= INT_MAX &&
                      table.size(1) > 0 && table.size(1) <= INT_MAX &&
                      table.stride(1) == 1,
                  "table must have int32 contiguous rows of page indices");
  STD_TORCH_CHECK(candidates.scalar_type() == ScalarType::Int &&
                      candidates.dim() == 2 && candidates.size(0) == rows &&
                      candidates.size(1) == kCount && candidates.stride(1) == 1,
                  "candidates must be int32 [rows, 2048] with contiguous rows");
  STD_TORCH_CHECK(
      cache.scalar_type() == ScalarType::Byte && cache.dim() == 3 &&
          cache.size(0) > 0 && cache.size(0) <= INT_MAX &&
          cache.size(1) >= kBlock && cache.size(1) <= 65536 &&
          cache.size(1) % kBlock == 0 && cache.size(2) >= 68 &&
          cache.stride(2) == 1 && cache.stride(1) >= 68 &&
          cache.stride(0) >= 68 * cache.size(1) && cache.stride(0) % 16 == 0 &&
          reinterpret_cast<uintptr_t>(cache.const_data_ptr<u8>()) % 16 == 0,
      "cache must contain 16-byte aligned MXFP4 pages with a multiple of 8 "
      "keys");
  STD_TORCH_CHECK(max_keys > 0 && max_keys <= (1 << 20),
                  "max_keys must be in [1, 1048576]");

  const torch::stable::accelerator::DeviceGuard guard(q.get_device_index());
  const auto stream = get_current_cuda_stream(q.get_device_index());
  using torch::stable::empty;
  auto pages =
      empty({rows, kCount, 2}, ScalarType::Long, std::nullopt, q.device());
  auto query =
      empty({rows, kQWords}, ScalarType::Int, std::nullopt, q.device());
  auto ordered =
      empty({rows, kCount}, ScalarType::Int, std::nullopt, q.device());
  auto packed_len = empty({rows}, ScalarType::Int, std::nullopt, q.device());
  auto key_len = empty({rows}, ScalarType::Int, std::nullopt, q.device());
  auto scores =
      empty({rows, kWidth}, ScalarType::Float, std::nullopt, q.device());

  const Args args{q.const_data_ptr<u8>(),
                  qscale.const_data_ptr<u8>(),
                  cache.const_data_ptr<u8>(),
                  weights.const_data_ptr<float>(),
                  starts.const_data_ptr<int>(),
                  ends.const_data_ptr<int>(),
                  requests.const_data_ptr<int>(),
                  table.const_data_ptr<int>(),
                  candidates.const_data_ptr<int>(),
                  reinterpret_cast<Page*>(pages.mutable_data_ptr<i64>()),
                  reinterpret_cast<Pair*>(query.mutable_data_ptr<int>()),
                  ordered.mutable_data_ptr<int>(),
                  packed_len.mutable_data_ptr<int>(),
                  key_len.mutable_data_ptr<int>(),
                  scores.mutable_data_ptr<float>(),
                  table.stride(0),
                  candidates.stride(0),
                  cache.stride(0),
                  int(requests.size(0)),
                  int(table.size(0)),
                  int(table.size(1)),
                  int(cache.size(0)),
                  int(cache.size(1)),
                  int(max_keys)};
  plan<<<rows, kThreads, 0, stream>>>(args);
  check_launch();
  // Target four CTAs per SM on A100. Retain some query reuse for large batches.
  const int splits = std::clamp((432 + rows - 1) / rows, 16, kCount / kWarps);
  const dim3 grid(splits, rows);
  score<<<grid, kThreads, 0, stream>>>(args);
  check_launch();
  return {scores, packed_len, ordered, key_len};
}
}  // namespace

STABLE_TORCH_LIBRARY_FRAGMENT(_C, dsv41_candidate_ops) {
  dsv41_candidate_ops.def(
      "dsv41_sm80_candidate_logits(Tensor q, Tensor qscale, Tensor cache, "
      "Tensor weights, Tensor starts, Tensor ends, Tensor requests, "
      "Tensor table, Tensor candidates, int max_keys) -> "
      "(Tensor, Tensor, Tensor, Tensor)");
}
STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, dsv41_candidate_ops) {
  dsv41_candidate_ops.impl("dsv41_sm80_candidate_logits",
                           TORCH_BOX(&candidate_logits));
}
