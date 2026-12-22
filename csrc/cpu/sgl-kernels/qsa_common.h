// Pieces shared by the two QSA sparse GQA kernels: qsa.cpp (AMX) and
// qsa_vec.cpp (AVX-512). Input checks, per-row metadata, the split plan and
// the merge of split results do not depend on the cache layout. They use
// AVX-512 and AVX512-BF16, so only BF16-enabled targets may include this.

#pragma once

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include <ATen/Parallel.h>
#include <ATen/core/Tensor.h>
#include <ATen/ops/empty.h>

namespace qsa {

constexpr int64_t kMaxSplits = 16;

inline int64_t read_idx(const void* ptr, bool is_int64, int64_t i) {
  return is_int64
             ? reinterpret_cast<const int64_t*>(ptr)[i]
             : static_cast<int64_t>(reinterpret_cast<const int32_t*>(ptr)[i]);
}

inline bool check_idx_tensor(const at::Tensor& t, const char* op,
                             const char* name) {
  TORCH_CHECK(t.scalar_type() == at::kInt || t.scalar_type() == at::kLong, op,
              ": ", name, " must be int32 or int64");
  return t.scalar_type() == at::kLong;
}

inline void check_sparse_attention_inputs(
    const char* op, const at::Tensor& query, const at::Tensor& key_cache,
    const at::Tensor& value_cache, const at::Tensor& block_indices,
    const at::Tensor& block_table, const at::Tensor& token_to_req,
    const at::Tensor& query_positions, const at::Tensor& seq_lens,
    int64_t compress_ratio, const at::Tensor& output) {
  TORCH_CHECK(query.dim() == 3 && key_cache.dim() == 4 &&
                  value_cache.sizes() == key_cache.sizes() &&
                  output.sizes() == query.sizes() &&
                  query.scalar_type() == at::kBFloat16 &&
                  key_cache.scalar_type() == at::kBFloat16 &&
                  value_cache.scalar_type() == at::kBFloat16 &&
                  output.scalar_type() == at::kBFloat16 &&
                  block_indices.dim() == 2 &&
                  block_indices.scalar_type() == at::kInt &&
                  block_table.dim() == 2 && token_to_req.dim() == 1 &&
                  query_positions.dim() == 1 && seq_lens.dim() == 1,
              op, ": invalid tensor ranks or dtypes");
  const int64_t num_tokens = query.size(0);
  const int64_t head_dim = query.size(2);
  const int64_t block_size = key_cache.size(2);
  const int64_t num_kv_heads = key_cache.size(1);
  TORCH_CHECK(key_cache.size(3) == head_dim && head_dim > 0 &&
                  head_dim % 32 == 0 && block_size > 0 &&
                  block_size % 32 == 0 && num_kv_heads > 0 &&
                  query.size(1) % num_kv_heads == 0 &&
                  block_indices.size(0) == num_tokens &&
                  token_to_req.size(0) == num_tokens &&
                  query_positions.size(0) == num_tokens &&
                  seq_lens.size(0) == block_table.size(0) &&
                  compress_ratio > 0 && compress_ratio <= 32,
              op, ": invalid shapes or alignment");
  TORCH_CHECK(query.stride(2) == 1 && output.stride(2) == 1 &&
                  block_indices.stride(1) == 1 && block_table.stride(1) == 1 &&
                  key_cache.stride(3) == 1 && value_cache.stride(3) == 1 &&
                  key_cache.stride(2) == head_dim &&
                  value_cache.stride(2) == head_dim &&
                  token_to_req.is_contiguous() &&
                  query_positions.is_contiguous() && seq_lens.is_contiguous(),
              op, ": inputs must be contiguous");
}

// Per query row: its request (-1 for rows outside every request), its
// position and its request's length.
struct RowInfo {
  std::vector<int32_t> req;
  std::vector<int64_t> qpos;
  std::vector<int64_t> seq_len;
};

inline RowInfo read_row_info(const char* op, const at::Tensor& token_to_req,
                             const at::Tensor& query_positions,
                             const at::Tensor& seq_lens, int64_t num_reqs) {
  const bool req_i64 = check_idx_tensor(token_to_req, op, "token_to_req");
  const bool pos_i64 = check_idx_tensor(query_positions, op, "query_positions");
  const bool seq_i64 = check_idx_tensor(seq_lens, op, "seq_lens");

  const int64_t num_tokens = token_to_req.size(0);
  RowInfo rows{std::vector<int32_t>(num_tokens),
               std::vector<int64_t>(num_tokens),
               std::vector<int64_t>(num_tokens)};
  const void* req_void = token_to_req.const_data_ptr();
  const void* pos_void = query_positions.const_data_ptr();
  const void* seq_void = seq_lens.const_data_ptr();
  for (int64_t t = 0; t < num_tokens; ++t) {
    const int64_t r = read_idx(req_void, req_i64, t);
    if (r < 0 || r >= num_reqs) {
      rows.req[t] = -1;
      rows.qpos[t] = -1;
      rows.seq_len[t] = 0;
    } else {
      rows.req[t] = static_cast<int32_t>(r);
      rows.qpos[t] = read_idx(pos_void, pos_i64, t);
      rows.seq_len[t] = read_idx(seq_void, seq_i64, r);
    }
  }
  return rows;
}

inline void store_bf16_row_normalized(at::BFloat16* __restrict__ dst,
                                      const float* __restrict__ src,
                                      int64_t head_dim, float inv_sum) {
  const __m512 v_inv = _mm512_set1_ps(inv_sum);
  for (int64_t d = 0; d < head_dim; d += 32) {
    const __m512 f0 = _mm512_mul_ps(_mm512_loadu_ps(src + d), v_inv);
    const __m512 f1 = _mm512_mul_ps(_mm512_loadu_ps(src + d + 16), v_inv);
    _mm512_storeu_si512(dst + d, (__m512i)_mm512_cvtne2ps_pbh(f1, f0));
  }
}

inline void store_fp32_row_normalized(float* __restrict__ dst,
                                      const float* __restrict__ src,
                                      int64_t head_dim, float inv_sum) {
  const __m512 v_inv = _mm512_set1_ps(inv_sum);
  for (int64_t d = 0; d < head_dim; d += 16) {
    _mm512_storeu_ps(dst + d, _mm512_mul_ps(_mm512_loadu_ps(src + d), v_inv));
  }
}

// The complete selected blocks one split reads, [begin, end). Only the last
// split reads the open tail block.
struct BlockSpan {
  int64_t begin;
  int64_t end;
  bool tail;
};

// Splits each (row, kv head) task across threads when there are fewer tasks
// than threads, and merges the split results by their log-sum-exp.
class SplitPlan {
 public:
  SplitPlan(int64_t num_tokens, int64_t num_kv_heads, int64_t group_size,
            int64_t head_dim, int64_t block_topk)
      : num_tokens_(num_tokens),
        num_kv_heads_(num_kv_heads),
        group_size_(group_size),
        head_dim_(head_dim),
        block_topk_(block_topk) {
    const int64_t base_work = num_tokens * num_kv_heads;
    const int64_t num_threads = std::max<int64_t>(1, at::get_num_threads());
    if (base_work < num_threads && block_topk >= 16) {
      const int64_t desired = (num_threads + base_work - 1) / base_work;
      const int64_t max_useful = std::max<int64_t>(1, block_topk / 8);
      num_splits_ = std::min<int64_t>({kMaxSplits, max_useful, desired});
    }
    if (num_splits_ > 1) {
      partial_out_ = at::empty(
          {num_tokens, num_kv_heads, num_splits_, group_size, head_dim},
          at::TensorOptions().dtype(at::kFloat).device(at::kCPU));
      partial_lse_ =
          at::empty({num_tokens, num_kv_heads, num_splits_, group_size},
                    at::TensorOptions().dtype(at::kFloat).device(at::kCPU));
      partial_out_ptr_ = partial_out_.data_ptr<float>();
      partial_lse_ptr_ = partial_lse_.data_ptr<float>();
    }
  }

  int64_t num_splits() const { return num_splits_; }
  int64_t num_tasks() const {
    return num_tokens_ * num_kv_heads_ * num_splits_;
  }

  BlockSpan block_span(int32_t req, int64_t q_pos, int64_t seq_len,
                       int64_t compress_ratio, int64_t split_id) const {
    const int64_t complete_blocks =
        (req >= 0 && q_pos >= 0 && seq_len > 0)
            ? std::min<int64_t>({(q_pos + 1) / compress_ratio,
                                 seq_len / compress_ratio, block_topk_})
            : 0;
    return {(split_id * complete_blocks) / num_splits_,
            ((split_id + 1) * complete_blocks) / num_splits_,
            split_id == num_splits_ - 1};
  }

  // Stores m finished query heads of one pass, starting at head qh_start of
  // the kv head's group: to the output when unsplit, else as a partial result.
  void finish_rows(int64_t token, int64_t kv_head, int64_t split_id,
                   int64_t qh_start, int32_t m, const float* acc,
                   const float* running_max, const float* running_sum,
                   at::BFloat16* out_ptr, int64_t out_row_stride,
                   int64_t out_head_stride) const {
    if (num_splits_ == 1) {
      const int64_t first_q_head = kv_head * group_size_ + qh_start;
      for (int32_t r = 0; r < m; ++r) {
        at::BFloat16* out_r = out_ptr + token * out_row_stride +
                              (first_q_head + r) * out_head_stride;
        if (running_sum[r] > 0.0f) {
          store_bf16_row_normalized(out_r, acc + r * head_dim_, head_dim_,
                                    1.0f / running_sum[r]);
        } else {
          std::memset(out_r, 0,
                      static_cast<size_t>(head_dim_ * sizeof(at::BFloat16)));
        }
      }
      return;
    }
    const int64_t split_base =
        ((token * num_kv_heads_ + kv_head) * num_splits_ + split_id) *
            group_size_ +
        qh_start;
    for (int32_t r = 0; r < m; ++r) {
      float* p_out_r = partial_out_ptr_ + (split_base + r) * head_dim_;
      if (running_sum[r] > 0.0f) {
        partial_lse_ptr_[split_base + r] =
            running_max[r] + std::log(running_sum[r]);
        store_fp32_row_normalized(p_out_r, acc + r * head_dim_, head_dim_,
                                  1.0f / running_sum[r]);
      } else {
        partial_lse_ptr_[split_base + r] =
            -std::numeric_limits<float>::infinity();
      }
    }
  }

  // Combines the split results into the output. A split with no tokens has
  // log-sum-exp -inf and its partial row is never read.
  void merge(at::BFloat16* out_ptr, int64_t out_row_stride,
             int64_t out_head_stride) const {
    if (num_splits_ == 1) {
      return;
    }
    at::parallel_for(
        0, num_tokens_ * num_kv_heads_, 1, [&](int64_t begin, int64_t end) {
          std::vector<float> merged_vec(static_cast<size_t>(head_dim_));
          float* merged = merged_vec.data();
          for (int64_t idx = begin; idx < end; ++idx) {
            const int64_t token = idx / num_kv_heads_;
            const int64_t kv_head = idx % num_kv_heads_;
            const int64_t kv_base = idx * num_splits_ * group_size_;
            for (int64_t r = 0; r < group_size_; ++r) {
              float max_lse = -std::numeric_limits<float>::infinity();
              for (int64_t s = 0; s < num_splits_; ++s) {
                max_lse = std::max(
                    max_lse, partial_lse_ptr_[kv_base + s * group_size_ + r]);
              }
              at::BFloat16* out_r =
                  out_ptr + token * out_row_stride +
                  (kv_head * group_size_ + r) * out_head_stride;
              if (!std::isfinite(max_lse)) {
                std::memset(
                    out_r, 0,
                    static_cast<size_t>(head_dim_ * sizeof(at::BFloat16)));
                continue;
              }
              std::memset(merged, 0,
                          static_cast<size_t>(head_dim_ * sizeof(float)));
              float weight_sum = 0.0f;
              for (int64_t s = 0; s < num_splits_; ++s) {
                const float lse =
                    partial_lse_ptr_[kv_base + s * group_size_ + r];
                if (!std::isfinite(lse)) {
                  continue;
                }
                const float w = std::exp(lse - max_lse);
                weight_sum += w;
                const __m512 vw = _mm512_set1_ps(w);
                const float* src = partial_out_ptr_ +
                                   (kv_base + s * group_size_ + r) * head_dim_;
                for (int64_t d = 0; d < head_dim_; d += 16) {
                  _mm512_storeu_ps(
                      merged + d, _mm512_fmadd_ps(_mm512_loadu_ps(src + d), vw,
                                                  _mm512_loadu_ps(merged + d)));
                }
              }
              if (weight_sum > 0.0f) {
                store_bf16_row_normalized(out_r, merged, head_dim_,
                                          1.0f / weight_sum);
              } else {
                std::memset(
                    out_r, 0,
                    static_cast<size_t>(head_dim_ * sizeof(at::BFloat16)));
              }
            }
          }
        });
  }

 private:
  int64_t num_tokens_;
  int64_t num_kv_heads_;
  int64_t group_size_;
  int64_t head_dim_;
  int64_t block_topk_;
  int64_t num_splits_ = 1;
  at::Tensor partial_out_;
  at::Tensor partial_lse_;
  float* partial_out_ptr_ = nullptr;
  float* partial_lse_ptr_ = nullptr;
};

}  // namespace qsa
