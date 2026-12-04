// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Qwen4Exp QSA indexer scores on CDNA3 (gfx942) MFMA:
//
//   logits[r, c] = sum_h relu(q[r, h] . k[c]) / divisor   for c < visible[r]
//
// Same contract as qsa_index_rdna3.cu and _qsa_mqa_paged_kernel: visible[r]
// is written for every row; columns visible[r] <= c are -inf in the tiles
// that are written; tiles past every row's visible range of a block are left
// untouched.
//
// A block takes 64 query rows: each of its 16 waves holds 4 rows x 4 heads
// as one 16-row MFMA M tile (m = 4 * row + head), its Q fragments kept in
// registers. The 16x16x16 accumulator then gives lane l the four heads of
// row l / 16 at column l % 16, so the head sum needs no shuffles. The block
// walks 64-column K tiles through double-buffered LDS, one 16-byte chunk per
// thread per tile. The blocks of a row block split its visible tiles evenly:
// the grid cannot know how far the rows see, and blocks that exit at once
// still cost their prologue.

#include <algorithm>
#include <cstdint>

#include <torch/all.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#if defined(__HIPCC__) && defined(__gfx942__)
  #define __HIP__CDNA3__
#endif

namespace vllm {
namespace qsa_index_cdna {

constexpr int kHeads = 4;
constexpr int kHeadDim = 128;
constexpr int kWaves = 16;
constexpr int kThreads = kWaves * 64;
constexpr int kRows = 4 * kWaves;  // query rows per block
constexpr int kTileN = 64;         // columns per K tile
static_assert(kTileN * kHeadDim / 8 == kThreads);

#if defined(__HIP__CDNA3__) || !defined(__HIP_DEVICE_COMPILE__)

using v4f16 = _Float16 __attribute__((ext_vector_type(4)));
using v4f32 = float __attribute__((ext_vector_type(4)));

__global__ void __launch_bounds__(kThreads)
    scores_kernel(const half* __restrict__ q, const half* __restrict__ k_cache,
                  const int32_t* __restrict__ page_table,
                  const int32_t* __restrict__ token_to_req,
                  const int64_t* __restrict__ query_positions,
                  const int32_t* __restrict__ sequence_lengths,
                  int32_t* __restrict__ visible_out, float* __restrict__ logits,
                  int64_t stride_q_row, int64_t stride_cache_block,
                  int64_t stride_cache_token, int64_t stride_table_req,
                  int64_t stride_logits_row, int num_rows, int num_columns,
                  int num_pages, int num_requests, int page_size,
                  int table_width, int compress_ratio, float inv_divisor) {
  constexpr int KP = kHeadDim + 4;  // padded LDS row
  const int t = threadIdx.x;
  const int wave = t >> 6;
  const int lane = t & 63;
  const int lane_lo = lane & 15;
  const int lane_hi = lane >> 4;
  const int row0 = blockIdx.x * kRows;

  __shared__ int s_req[kRows];
  __shared__ int s_vis[kRows];
  __shared__ int s_reqs[kRows];  // distinct valid requests of the block
  __shared__ int s_nreq, s_max_vis;
  __shared__ __attribute__((aligned(16))) half sk[2][kTileN * KP];

  if (t < kRows) {
    const int r = row0 + t;
    int req = -1, vis = 0;
    if (r < num_rows) {
      req = token_to_req[r];
      if (req >= 0 && req < num_requests) {
        const int64_t pos = query_positions[r];
        vis = (int)min((pos + 1) / compress_ratio,
                       (int64_t)(sequence_lengths[req] / compress_ratio));
      } else {
        req = -1;
      }
      if (blockIdx.y == 0) visible_out[r] = vis;
    }
    s_req[t] = req;
    s_vis[t] = vis;
  }
  __syncthreads();
  if (t == 0) {
    int n = 0, max_vis = 0;
    for (int i = 0; i < kRows; ++i) {
      max_vis = max(max_vis, s_vis[i]);
      const int r = s_req[i];
      if (r < 0) continue;
      bool seen = false;
      for (int j = 0; j < n; ++j) seen |= s_reqs[j] == r;
      if (!seen) s_reqs[n++] = r;
    }
    s_nreq = n;
    s_max_vis = max_vis;
  }
  __syncthreads();
  const int nreq = s_nreq;
  const int num_tiles =
      (min(s_max_vis, num_columns) + kTileN - 1) / kTileN;
  const int tiles_per_block = (num_tiles + gridDim.y - 1) / gridDim.y;
  const int col_begin = blockIdx.y * tiles_per_block * kTileN;
  const int col_end =
      min(col_begin + tiles_per_block * kTileN, num_tiles * kTileN);
  if (col_begin >= col_end) return;

  // A fragment lane: m = lane_lo = 4 * row + head, k = 4 * lane_hi + i.
  v4f16 af[kHeadDim / 16];
  {
    const int r = row0 + wave * 4 + (lane_lo >> 2);
    const bool ok = r < num_rows;
    const half* qp = q + (int64_t)(ok ? r : 0) * stride_q_row +
                     (lane_lo & 3) * kHeadDim + 4 * lane_hi;
  #pragma unroll
    for (int ks = 0; ks < kHeadDim / 16; ++ks) {
      af[ks] = *reinterpret_cast<const v4f16*>(qp + ks * 16);
      if (!ok) af[ks] = v4f16{0, 0, 0, 0};
    }
  }

  // Accumulator lane: m = 4 * lane_hi + i, i.e. row lane_hi, head i.
  const int out_rl = wave * 4 + lane_hi;
  const int out_row = row0 + out_rl;
  const int out_req = s_req[out_rl];
  const int out_vis = s_vis[out_rl];

  const int k_row = t >> 4;
  const int k_ch = (t & 15) * 8;
  for (int pass = 0; pass < nreq; ++pass) {
    const int req = s_reqs[pass];
    const int32_t* table = page_table + (int64_t)req * stride_table_req;
    auto load_k = [&](int c0) {
      const int col = c0 + k_row;
      const int lp = col / page_size;
      const int pp = lp < table_width ? table[lp] : -1;
      uint4 v = make_uint4(0, 0, 0, 0);
      if (col < num_columns && pp >= 0 && pp < num_pages)
        v = *reinterpret_cast<const uint4*>(
            k_cache + (int64_t)pp * stride_cache_block +
            (int64_t)(col - lp * page_size) * stride_cache_token + k_ch);
      return v;
    };
    auto store_k = [&](int b, uint4 v) {
      // KP rows are only 8-byte aligned.
      uint2* p = reinterpret_cast<uint2*>(&sk[b][k_row * KP + k_ch]);
      p[0] = make_uint2(v.x, v.y);
      p[1] = make_uint2(v.z, v.w);
    };

    uint4 rk = load_k(col_begin);
    __syncthreads();  // the previous pass may still read sk
    store_k(0, rk);
    __syncthreads();
    int buf = 0;
    for (int c0 = col_begin; c0 < col_end; c0 += kTileN) {
      const bool more = c0 + kTileN < col_end;
      if (more) rk = load_k(c0 + kTileN);

      v4f32 acc[kTileN / 16];
  #pragma unroll
      for (int j = 0; j < kTileN / 16; ++j) acc[j] = v4f32{0, 0, 0, 0};
  #pragma unroll
      for (int ks = 0; ks < kHeadDim / 16; ++ks)
  #pragma unroll
        for (int j = 0; j < kTileN / 16; ++j) {
          const v4f16 bf = *reinterpret_cast<const v4f16*>(
              &sk[buf][(j * 16 + lane_lo) * KP + ks * 16 + 4 * lane_hi]);
          acc[j] = __builtin_amdgcn_mfma_f32_16x16x16f16(af[ks], bf, acc[j],
                                                          0, 0, 0);
        }

      if (out_row < num_rows && out_req == req) {
  #pragma unroll
        for (int j = 0; j < kTileN / 16; ++j) {
          const int col = c0 + j * 16 + lane_lo;
          if (col >= num_columns) continue;
          const float v = (fmaxf(acc[j][0], 0.0f) + fmaxf(acc[j][1], 0.0f) +
                           fmaxf(acc[j][2], 0.0f) + fmaxf(acc[j][3], 0.0f)) *
                          inv_divisor;
          logits[(int64_t)out_row * stride_logits_row + col] =
              col < out_vis ? v : -INFINITY;
        }
      }

      if (more) {
        store_k(buf ^ 1, rk);
        __syncthreads();
        buf ^= 1;
      }
    }
  }
}

#else  // non-CDNA3: empty stub for symbol parity

__global__ void scores_kernel(const half*, const half*, const int32_t*,
                              const int32_t*, const int64_t*, const int32_t*,
                              int32_t*, float*, int64_t, int64_t, int64_t,
                              int64_t, int64_t, int, int, int, int, int, int,
                              int, float) {}

#endif  // __HIP__CDNA3__ || !__HIP_DEVICE_COMPILE__

}  // namespace qsa_index_cdna
}  // namespace vllm

// Same arguments as qsa_index_scores_rdna3.
void qsa_index_scores_cdna(torch::Tensor q, torch::Tensor k_cache,
                           torch::Tensor page_table, torch::Tensor token_to_req,
                           torch::Tensor query_positions,
                           torch::Tensor sequence_lengths,
                           torch::Tensor visible, torch::Tensor logits,
                           int64_t compress_ratio, double divisor) {
  using namespace vllm::qsa_index_cdna;
  TORCH_CHECK(
      q.scalar_type() == torch::kHalf && k_cache.scalar_type() == torch::kHalf,
      "QSA index scores run in float16");
  TORCH_CHECK(q.dim() == 3 && q.size(1) == kHeads && q.size(2) == kHeadDim &&
                  q.stride(2) == 1 && q.stride(1) == kHeadDim,
              "q must be [rows, 4, 128] with contiguous heads");
  TORCH_CHECK(k_cache.dim() == 4 && k_cache.size(2) == 1 &&
                  k_cache.size(3) == kHeadDim && k_cache.stride(3) == 1,
              "k_cache must be [pages, page_size, 1, 128]");
  TORCH_CHECK(page_table.scalar_type() == torch::kInt32 &&
                  token_to_req.scalar_type() == torch::kInt32 &&
                  query_positions.scalar_type() == torch::kInt64 &&
                  sequence_lengths.scalar_type() == torch::kInt32 &&
                  visible.scalar_type() == torch::kInt32 &&
                  logits.scalar_type() == torch::kFloat32,
              "unexpected index dtypes");
  TORCH_CHECK(page_table.stride(1) == 1 && logits.stride(1) == 1 &&
                  token_to_req.is_contiguous() &&
                  query_positions.is_contiguous() &&
                  sequence_lengths.is_contiguous() && visible.is_contiguous(),
              "unexpected index strides");
  const int rows = q.size(0);
  const int columns = logits.size(1);
  if (rows == 0 || columns == 0) return;

  const at::cuda::OptionalCUDAGuard device_guard(device_of(q));
  auto stream = at::cuda::getCurrentCUDAStream();
  // About four blocks per CU.
  const int row_blocks = (rows + kRows - 1) / kRows;
  const int col_splits =
      std::min((columns + kTileN - 1) / kTileN,
               std::max(1, (4 * 304 + row_blocks - 1) / row_blocks));
  scores_kernel<<<dim3(row_blocks, col_splits), kThreads, 0, stream>>>(
      (const half*)q.data_ptr(), (const half*)k_cache.data_ptr(),
      page_table.data_ptr<int32_t>(), token_to_req.data_ptr<int32_t>(),
      query_positions.data_ptr<int64_t>(), sequence_lengths.data_ptr<int32_t>(),
      visible.data_ptr<int32_t>(), logits.data_ptr<float>(), q.stride(0),
      k_cache.stride(0), k_cache.stride(1), page_table.stride(0),
      logits.stride(0), rows, columns, (int)k_cache.size(0),
      (int)page_table.size(0), (int)k_cache.size(1), (int)page_table.size(1),
      (int)compress_ratio, (float)(1.0 / divisor));
}
