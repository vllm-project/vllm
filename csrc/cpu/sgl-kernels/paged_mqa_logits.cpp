// Adapted from
// https://github.com/sgl-project/sglang/tree/main/sgl-kernel/csrc/cpu:
// `fp8_paged_mqa_logits_cpu`/`fp8_paged_mqa_logits_cpu_impl` (generalized to
// `paged_mqa_logits_cpu` to support both FP8 and BF16).
//
// Reads the paged indexer K-cache directly via `page_table` -- no separate
// eager gather step -- across both decode and prefill batches. Supports:
//  - DeepSeek-V4 scaled FP8 K-cache (`[num_pages, block_size * 132]` uint8
//    with trailing FP32 per-token scales) + per-head FP32 `weight`.
//  - Qwen4Exp scale-free / weight-free FP8 or BF16 K-cache
//  (`has_k_scale=false`,
//    `weight=None`, uniform `score_scale = 1 / sqrt(128)`, optional
//    `token_to_req` request indirection).
//
// Differences from upstream:
//  - `block_size` is a runtime argument instead of hardcoded `kBlockSize = 64`.
//  - `q_fp8`/`weight` drop the redundant `S_q=1` dimension (`[batch, heads,
//    128]`/`[batch, heads]`); `weight` is fp32-only and optional.
//  - Tiles columns by 32 so each K token is loaded/dequantized once across all
//    heads and 4-head queries stay register-resident across the tile.

#include <algorithm>
#include <limits>
#include <optional>
#include <type_traits>
#include <vector>

#include "common.h"
#include "vec.h"

#if !defined(CPU_CAPABILITY_AVX512)
static_assert(false,
              "paged_mqa_logits.cpp is only ever compiled into the "
              "AVX512+AMX-flagged _C target (see cmake/cpu_extension.cmake's "
              "VLLM_EXT_SRC_SGL) and relies on that unconditionally -- "
              "CPU_CAPABILITY_AVX512 must be defined here.");
#endif

namespace {

constexpr int64_t kIndexHeadDim = 128;
constexpr int64_t kIndexHeadDimWithScaleBytes = 132;

template <typename scalar_t>
inline void load_128_as_bf16(const scalar_t* ptr, __m512bh out[4]) {
  if constexpr (std::is_same_v<scalar_t, at::BFloat16>) {
    for (int i = 0; i < 4; ++i) {
      out[i] = (__m512bh)_mm512_loadu_si512(ptr + i * 32);
    }
  } else {
    for (int i = 0; i < 4; ++i) {
      out[i] = CVT_FP8_TO_BF16(
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + i * 32)));
    }
  }
}

inline float dot_bf16_128(const __m512bh k[4], const __m512bh q[4]) {
  __m512 acc0 = _mm512_dpbf16_ps(_mm512_setzero_ps(), k[0], q[0]);
  __m512 acc1 = _mm512_dpbf16_ps(_mm512_setzero_ps(), k[1], q[1]);
  acc0 = _mm512_dpbf16_ps(acc0, k[2], q[2]);
  acc1 = _mm512_dpbf16_ps(acc1, k[3], q[3]);
  return _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
}

template <typename scalar_t, typename page_t, bool HasWeight, bool HasScale>
inline void score_col_tile(const scalar_t* __restrict__ q_row,
                           int64_t q_head_stride,
                           const scalar_t* __restrict__ cache_ptr,
                           int64_t page_stride, const float* __restrict__ w_row,
                           const page_t* __restrict__ pt_row,
                           float* __restrict__ out_row, int64_t num_heads,
                           int64_t num_pages, int64_t pages_per_req,
                           int64_t block_size, int64_t col_start,
                           int64_t active_end, float score_scale) {
  const int64_t scale_offset_bytes = block_size * kIndexHeadDim;
  const float neg_inf = -std::numeric_limits<float>::infinity();

  __m512bh q_regs[4][4];
  float w_regs[4];
  const bool hoist_q = (num_heads == 4);
  if (hoist_q) {
    for (int h = 0; h < 4; ++h) {
      load_128_as_bf16(q_row + h * q_head_stride, q_regs[h]);
      w_regs[h] = HasWeight ? w_row[h] : 1.0f;
    }
  }

  int64_t logical_page = col_start / block_size;
  int64_t page_offset = col_start % block_size;
  int64_t phys_page = logical_page < pages_per_req
                          ? static_cast<int64_t>(pt_row[logical_page])
                          : -1;

  for (int64_t col = col_start; col < active_end; ++col) {
    if (phys_page >= 0 && phys_page < num_pages) {
      const scalar_t* block = cache_ptr + phys_page * page_stride;
      __m512bh k[4];
      load_128_as_bf16(block + page_offset * kIndexHeadDim, k);

      float s = 0.0f;
      if (hoist_q) {
        for (int h = 0; h < 4; ++h) {
          const float dot = std::max(dot_bf16_128(k, q_regs[h]), 0.0f);
          s += HasWeight ? dot * w_regs[h] : dot;
        }
      } else {
        for (int64_t h = 0; h < num_heads; ++h) {
          __m512bh q[4];
          load_128_as_bf16(q_row + h * q_head_stride, q);
          const float dot = std::max(dot_bf16_128(k, q), 0.0f);
          s += HasWeight ? dot * w_row[h] : dot;
        }
      }

      if constexpr (HasScale) {
        const float* scale_ptr = reinterpret_cast<const float*>(
            reinterpret_cast<const uint8_t*>(block) + scale_offset_bytes);
        out_row[col] = s * scale_ptr[page_offset] * score_scale;
      } else {
        out_row[col] = s * score_scale;
      }
    } else {
      out_row[col] = neg_inf;
    }

    if (++page_offset == block_size) {
      page_offset = 0;
      ++logical_page;
      phys_page = logical_page < pages_per_req
                      ? static_cast<int64_t>(pt_row[logical_page])
                      : -1;
    }
  }
}

template <typename scalar_t, typename seq_t, typename page_t, bool HasWeight,
          bool HasScale>
void paged_mqa_logits_cpu_impl(
    const scalar_t* __restrict__ q_ptr, int64_t q_row_stride,
    int64_t q_head_stride, const scalar_t* __restrict__ cache_ptr,
    int64_t page_stride, const float* __restrict__ weight_ptr,
    const seq_t* __restrict__ seq_ptr, const page_t* __restrict__ page_ptr,
    int64_t pt_req_stride, const int32_t* __restrict__ row_req_ptr,
    float* __restrict__ out_ptr, int64_t batch_size, int64_t num_heads,
    int64_t num_pages, int64_t num_reqs, int64_t pages_per_req,
    int64_t block_size, int64_t max_seq_len, float score_scale) {
  constexpr int64_t kColTile = 32;
  const int64_t num_col_tiles = (max_seq_len + kColTile - 1) / kColTile;
  const float neg_inf = -std::numeric_limits<float>::infinity();

  at::parallel_for(
      0, batch_size * num_col_tiles, 1, [&](int64_t begin, int64_t end) {
        int64_t b{0}, tile{0};
        data_index_init(begin, b, batch_size, tile, num_col_tiles);
        for (int64_t idx = begin; idx < end; ++idx) {
          const int64_t col_start = tile * kColTile;
          const int64_t col_end = std::min(col_start + kColTile, max_seq_len);
          const int64_t seq_len = std::max<int64_t>(
              0,
              std::min<int64_t>(static_cast<int64_t>(seq_ptr[b]), max_seq_len));
          const int64_t req =
              row_req_ptr != nullptr ? static_cast<int64_t>(row_req_ptr[b]) : b;
          float* out_row = out_ptr + b * max_seq_len;

          if (col_start >= seq_len || req < 0 || req >= num_reqs) {
            if constexpr (!HasScale) {
              std::fill(out_row + col_start, out_row + col_end, neg_inf);
            }
          } else {
            const int64_t active_end = std::min(col_end, seq_len);
            score_col_tile<scalar_t, page_t, HasWeight, HasScale>(
                q_ptr + b * q_row_stride, q_head_stride, cache_ptr, page_stride,
                HasWeight ? (weight_ptr + b * num_heads) : nullptr,
                page_ptr + req * pt_req_stride, out_row, num_heads, num_pages,
                pages_per_req, block_size, col_start, active_end, score_scale);
            if constexpr (!HasScale) {
              if (active_end < col_end) {
                std::fill(out_row + active_end, out_row + col_end, neg_inf);
              }
            }
          }
          data_index_step(b, batch_size, tile, num_col_tiles);
        }
      });
}

template <typename scalar_t, typename seq_t, typename page_t>
void dispatch_weight_scale(const at::Tensor& q, const at::Tensor& kvcache,
                           const float* weight_ptr, bool has_k_scale,
                           const at::Tensor& seq_lens,
                           const at::Tensor& page_table,
                           const int32_t* row_req_ptr, at::Tensor& logits,
                           int64_t block_size, int64_t max_seq_len,
                           float score_scale) {
  const auto* q_ptr = reinterpret_cast<const scalar_t*>(q.const_data_ptr());
  const auto* cache_ptr =
      reinterpret_cast<const scalar_t*>(kvcache.const_data_ptr());
  const auto* seq_ptr = seq_lens.const_data_ptr<seq_t>();
  const auto* page_ptr = page_table.const_data_ptr<page_t>();
  auto* out_ptr = logits.data_ptr<float>();
  const bool has_weight = (weight_ptr != nullptr);
  AT_DISPATCH_BOOL2(has_weight, kHasWeight, has_k_scale, kHasScale, [&] {
    paged_mqa_logits_cpu_impl<scalar_t, seq_t, page_t, kHasWeight, kHasScale>(
        q_ptr, q.stride(0), q.stride(1), cache_ptr, kvcache.stride(0),
        weight_ptr, seq_ptr, page_ptr, page_table.stride(0), row_req_ptr,
        out_ptr, q.size(0), q.size(1), kvcache.size(0), page_table.size(0),
        page_table.size(1), block_size, max_seq_len, score_scale);
  });
}

template <typename scalar_t, typename seq_t>
void dispatch_page_type(const at::Tensor& q, const at::Tensor& kvcache,
                        const float* weight_ptr, bool has_k_scale,
                        const at::Tensor& seq_lens,
                        const at::Tensor& page_table,
                        const int32_t* row_req_ptr, at::Tensor& logits,
                        int64_t block_size, int64_t max_seq_len,
                        float score_scale) {
  if (page_table.scalar_type() == at::kInt) {
    dispatch_weight_scale<scalar_t, seq_t, int32_t>(
        q, kvcache, weight_ptr, has_k_scale, seq_lens, page_table, row_req_ptr,
        logits, block_size, max_seq_len, score_scale);
  } else if (page_table.scalar_type() == at::kLong) {
    dispatch_weight_scale<scalar_t, seq_t, int64_t>(
        q, kvcache, weight_ptr, has_k_scale, seq_lens, page_table, row_req_ptr,
        logits, block_size, max_seq_len, score_scale);
  } else {
    TORCH_CHECK(false, "page_table must be int32 or int64");
  }
}

template <typename scalar_t>
void dispatch_seq_type(const at::Tensor& q, const at::Tensor& kvcache,
                       const float* weight_ptr, bool has_k_scale,
                       const at::Tensor& seq_lens, const at::Tensor& page_table,
                       const int32_t* row_req_ptr, at::Tensor& logits,
                       int64_t block_size, int64_t max_seq_len,
                       float score_scale) {
  if (seq_lens.scalar_type() == at::kInt) {
    dispatch_page_type<scalar_t, int32_t>(
        q, kvcache, weight_ptr, has_k_scale, seq_lens, page_table, row_req_ptr,
        logits, block_size, max_seq_len, score_scale);
  } else if (seq_lens.scalar_type() == at::kLong) {
    dispatch_page_type<scalar_t, int64_t>(
        q, kvcache, weight_ptr, has_k_scale, seq_lens, page_table, row_req_ptr,
        logits, block_size, max_seq_len, score_scale);
  } else {
    TORCH_CHECK(false, "seq_lens must be int32 or int64");
  }
}

}  // namespace

at::Tensor paged_mqa_logits_cpu(at::Tensor& q, at::Tensor& kvcache,
                                const std::optional<at::Tensor>& weight,
                                at::Tensor& seq_lens, at::Tensor& page_table,
                                int64_t block_size, int64_t max_seq_len,
                                bool has_k_scale, double score_scale,
                                const std::optional<at::Tensor>& token_to_req) {
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(q);
  CHECK_CPU(kvcache);
  CHECK_INPUT(seq_lens);
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(page_table);

  const auto st = q.scalar_type();
  TORCH_CHECK(q.dim() == 3 && (st == at::kFloat8_e4m3fn || st == at::kBFloat16),
              "paged_mqa_logits_cpu: q must be a 3D float8_e4m3fn or bfloat16 "
              "tensor [batch, heads, 128]");
  TORCH_CHECK(q.size(2) == kIndexHeadDim,
              "paged_mqa_logits_cpu: q head_dim must be 128");
  TORCH_CHECK(kvcache.dim() == 2,
              "paged_mqa_logits_cpu: kvcache must be a 2D tensor "
              "[num_pages, buf_numel_per_page]");
  if (st == at::kBFloat16) {
    TORCH_CHECK(kvcache.scalar_type() == at::kBFloat16 && !has_k_scale,
                "paged_mqa_logits_cpu: bfloat16 q requires bfloat16 "
                "kvcache with has_k_scale=false");
  } else {
    TORCH_CHECK(kvcache.scalar_type() == at::kByte ||
                    kvcache.scalar_type() == at::kFloat8_e4m3fn,
                "paged_mqa_logits_cpu: float8 q requires uint8 or "
                "float8_e4m3fn kvcache");
  }
  TORCH_CHECK(kvcache.stride(1) == 1 && kvcache.stride(0) >= kvcache.size(1),
              "paged_mqa_logits_cpu: kvcache must be contiguous within a page");
  TORCH_CHECK(block_size > 0,
              "paged_mqa_logits_cpu: block_size must be positive");
  const int64_t min_width = has_k_scale
                                ? block_size * kIndexHeadDimWithScaleBytes
                                : block_size * kIndexHeadDim;
  TORCH_CHECK(kvcache.size(1) >= min_width,
              "paged_mqa_logits_cpu: kvcache page width too small for "
              "block_size");

  const int64_t batch_size = q.size(0);
  const int64_t num_heads = q.size(1);
  const float* weight_ptr = nullptr;
  if (weight.has_value()) {
    const at::Tensor& w = weight.value();
    CHECK_INPUT(w);
    TORCH_CHECK(w.dim() == 2 && w.scalar_type() == at::kFloat &&
                    w.size(0) == batch_size && w.size(1) == num_heads,
                "paged_mqa_logits_cpu: weight must be a 2D fp32 tensor "
                "[batch, heads]");
    weight_ptr = w.const_data_ptr<float>();
  }
  TORCH_CHECK(seq_lens.dim() == 1 && seq_lens.size(0) == batch_size,
              "paged_mqa_logits_cpu: seq_lens must be a 1D tensor [batch]");
  TORCH_CHECK(page_table.dim() == 2,
              "paged_mqa_logits_cpu: page_table must be a 2D tensor "
              "[reqs, pages]");

  std::vector<int32_t> row_req_buf;
  const int32_t* row_req_ptr = nullptr;
  if (token_to_req.has_value()) {
    const at::Tensor& t2r = token_to_req.value();
    CHECK_INPUT(t2r);
    TORCH_CHECK(t2r.dim() == 1 && t2r.size(0) == batch_size,
                "paged_mqa_logits_cpu: token_to_req must match batch size");
    if (t2r.scalar_type() == at::kInt) {
      row_req_ptr = t2r.const_data_ptr<int32_t>();
    } else if (t2r.scalar_type() == at::kLong) {
      row_req_buf.resize(static_cast<size_t>(batch_size));
      const auto* p = t2r.const_data_ptr<int64_t>();
      for (int64_t i = 0; i < batch_size; ++i) {
        row_req_buf[i] = static_cast<int32_t>(p[i]);
      }
      row_req_ptr = row_req_buf.data();
    } else {
      TORCH_CHECK(false, "token_to_req must be int32 or int64");
    }
  } else {
    TORCH_CHECK(page_table.size(0) == batch_size,
                "paged_mqa_logits_cpu: page_table rows must match batch "
                "when token_to_req is not provided");
  }

  TORCH_CHECK(max_seq_len >= 0,
              "paged_mqa_logits_cpu: max_seq_len must be non-negative");

  auto logits =
      at::empty({batch_size, max_seq_len}, q.options().dtype(at::kFloat));
  if (batch_size == 0 || max_seq_len == 0) {
    return logits;
  }

  const float score_scale_f = static_cast<float>(score_scale);
  if (st == at::kBFloat16) {
    dispatch_seq_type<at::BFloat16>(q, kvcache, weight_ptr, has_k_scale,
                                    seq_lens, page_table, row_req_ptr, logits,
                                    block_size, max_seq_len, score_scale_f);
  } else {
    dispatch_seq_type<uint8_t>(q, kvcache, weight_ptr, has_k_scale, seq_lens,
                               page_table, row_req_ptr, logits, block_size,
                               max_seq_len, score_scale_f);
  }

  return logits;
}
