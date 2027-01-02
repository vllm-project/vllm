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
//  - Tiles columns by 64 on AMX-FP8 (grouping nearby tokens for tile reuse) or
//    32 on AVX-512 so each K token is loaded/dequantized once across all heads.

#include <algorithm>
#include <cstring>
#include <limits>
#include <optional>
#include <type_traits>

#include <c10/util/SmallVector.h>

#include "common.h"
#include "cpu/micro_gemm/cpu_micro_gemm_amx.hpp"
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

  auto page_block = [&](int64_t lp) -> const scalar_t* {
    if (lp >= pages_per_req) {
      return nullptr;
    }
    const int64_t phys_page = static_cast<int64_t>(pt_row[lp]);
    return (phys_page >= 0 && phys_page < num_pages)
               ? (cache_ptr + phys_page * page_stride)
               : nullptr;
  };
  int64_t logical_page = col_start / block_size;
  int64_t page_offset = col_start % block_size;
  const scalar_t* block = page_block(logical_page);

  for (int64_t col = col_start; col < active_end; ++col) {
    if (block != nullptr) {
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
      block = page_block(++logical_page);
    }
  }
}

#ifdef CPU_CAPABILITY_AMXFP8

template <typename page_t, bool HasScale>
inline __mmask16 pack_k_tile_vnni4_16x128(
    const uint8_t* __restrict__ cache_ptr, int64_t page_stride,
    const page_t* __restrict__ pt_row, int64_t num_pages, int64_t pages_per_req,
    int64_t block_size, int64_t col_base, int64_t n_cols,
    uint8_t* __restrict__ dst_k_tile, float* __restrict__ dst_scales) {
  auto page_block = [&](int64_t lp) -> const uint8_t* {
    if (lp >= pages_per_req) {
      return nullptr;
    }
    const int64_t phys_page = static_cast<int64_t>(pt_row[lp]);
    return (phys_page >= 0 && phys_page < num_pages)
               ? (cache_ptr + phys_page * page_stride)
               : nullptr;
  };

  const int64_t scale_offset_bytes = block_size * kIndexHeadDim;
  int64_t logical_page = col_base / block_size;
  int64_t page_offset = col_base % block_size;
  const uint8_t* block = page_block(logical_page);
  const __m512i zero = _mm512_setzero_si512();
  __m512i v0[16];
  __m512i v1[16];
  uint32_t valid_bits = 0;

  if (page_offset + n_cols <= block_size) {
    if (block == nullptr) {
      std::memset(dst_k_tile, 0, 2048);
      if constexpr (HasScale) {
        std::memset(dst_scales, 0, 16 * sizeof(float));
      }
      return 0;
    }
    const uint8_t* src = block + page_offset * kIndexHeadDim;
    for (int64_t t = 0; t < n_cols; ++t) {
      v0[t] = _mm512_loadu_si512(src + t * kIndexHeadDim);
      v1[t] = _mm512_loadu_si512(src + t * kIndexHeadDim + 64);
    }
    for (int64_t t = n_cols; t < 16; ++t) {
      v0[t] = zero;
      v1[t] = zero;
    }
    if constexpr (HasScale) {
      const float* sp =
          reinterpret_cast<const float*>(block + scale_offset_bytes) +
          page_offset;
      std::memcpy(dst_scales, sp, static_cast<size_t>(n_cols) * sizeof(float));
      if (n_cols < 16) {
        std::memset(dst_scales + n_cols, 0,
                    static_cast<size_t>(16 - n_cols) * sizeof(float));
      }
    }
    valid_bits = (n_cols == 16) ? 0xFFFFu : ((1u << n_cols) - 1u);
  } else {
    for (int64_t t = 0; t < n_cols; ++t) {
      if (block != nullptr) {
        const uint8_t* src = block + page_offset * kIndexHeadDim;
        v0[t] = _mm512_loadu_si512(src);
        v1[t] = _mm512_loadu_si512(src + 64);
        if constexpr (HasScale) {
          const float* sp =
              reinterpret_cast<const float*>(block + scale_offset_bytes);
          dst_scales[t] = sp[page_offset];
        }
        valid_bits |= (1u << t);
      } else {
        v0[t] = zero;
        v1[t] = zero;
        if constexpr (HasScale) {
          dst_scales[t] = 0.0f;
        }
      }
      if (++page_offset == block_size) {
        page_offset = 0;
        block = page_block(++logical_page);
      }
    }
    for (int64_t t = n_cols; t < 16; ++t) {
      v0[t] = zero;
      v1[t] = zero;
      if constexpr (HasScale) {
        dst_scales[t] = 0.0f;
      }
    }
  }

  transpose_16x16_32bit(v0);
  transpose_16x16_32bit(v1);
  for (int r = 0; r < 16; ++r) {
    _mm512_store_si512(dst_k_tile + r * 64, v0[r]);
    _mm512_store_si512(dst_k_tile + 1024 + r * 64, v1[r]);
  }
  return static_cast<__mmask16>(valid_bits);
}

template <bool HasWeight>
inline void accumulate_relu_logits(__m512 acc[4], const float* logits_rows,
                                   const float* w_ptr, int64_t num_rows,
                                   int32_t n_ktiles, __m512 v_zero) {
  for (int64_t r = 0; r < num_rows; ++r) {
    const float* row = logits_rows + r * 64;
    if constexpr (HasWeight) {
      const __m512 vw = _mm512_set1_ps(w_ptr[r]);
      for (int32_t ti = 0; ti < n_ktiles; ++ti) {
        acc[ti] = _mm512_fmadd_ps(
            _mm512_max_ps(_mm512_load_ps(row + ti * 16), v_zero), vw, acc[ti]);
      }
    } else {
      for (int32_t ti = 0; ti < n_ktiles; ++ti) {
        acc[ti] = _mm512_add_ps(
            acc[ti], _mm512_max_ps(_mm512_load_ps(row + ti * 16), v_zero));
      }
    }
  }
}

inline void store_scaled_logits(float* out_row, int64_t col_start,
                                int64_t col_end, int32_t n_ktiles,
                                const __m512 acc[4], const __m512 scale_vecs[4],
                                const __mmask16 valid_masks[4],
                                __m512 v_neg_inf) {
  for (int32_t ti = 0; ti < n_ktiles; ++ti) {
    const int64_t ti_col = col_start + ti * 16;
    const int32_t valid_n =
        static_cast<int32_t>(std::min<int64_t>(16, col_end - ti_col));
    const __mmask16 store_mask =
        (valid_n == 16) ? 0xFFFFu
                        : static_cast<__mmask16>((1u << valid_n) - 1u);
    __m512 res = _mm512_mul_ps(acc[ti], scale_vecs[ti]);
    res = _mm512_mask_mov_ps(v_neg_inf, valid_masks[ti], res);
    _mm512_mask_storeu_ps(out_row + ti_col, store_mask, res);
  }
}

template <typename seq_t, typename page_t, bool HasWeight, bool HasScale>
void paged_mqa_logits_cpu_amx_fp8_impl(
    const uint8_t* __restrict__ q_ptr, int64_t q_row_stride,
    int64_t q_head_stride, const uint8_t* __restrict__ cache_ptr,
    int64_t page_stride, const float* __restrict__ weight_ptr,
    const seq_t* __restrict__ seq_ptr, const page_t* __restrict__ page_ptr,
    int64_t pt_req_stride, const int32_t* __restrict__ row_req_ptr,
    float* __restrict__ out_ptr, int64_t batch_size, int64_t num_heads,
    int64_t num_pages, int64_t num_reqs, int64_t pages_per_req,
    int64_t block_size, int64_t max_seq_len, float score_scale) {
  constexpr int64_t kColTile = 64;
  const int64_t num_col_tiles = (max_seq_len + kColTile - 1) / kColTile;
  const float neg_inf = -std::numeric_limits<float>::infinity();

  struct RowGroup {
    int64_t tok_start;
    int32_t num_tokens;
    int64_t req;
    int64_t max_seq;
  };

  int64_t max_toks_per_group = 1;
  if (row_req_ptr != nullptr && num_heads < 32) {
    const int64_t num_threads = std::max<int64_t>(1, at::get_num_threads());
    max_toks_per_group = std::min<int64_t>(
        32 / num_heads,
        std::max<int64_t>(1, (batch_size * num_col_tiles) / num_threads));
  }

  c10::SmallVector<RowGroup, 64> groups;
  groups.reserve(static_cast<size_t>(batch_size));
  for (int64_t b = 0; b < batch_size;) {
    const int64_t req =
        row_req_ptr != nullptr ? static_cast<int64_t>(row_req_ptr[b]) : b;
    const int64_t first_seq = static_cast<int64_t>(seq_ptr[b]);
    int64_t max_seq = first_seq;
    int32_t cnt = 1;
    if (max_toks_per_group > 1 && req >= 0 && req < num_reqs && first_seq > 0) {
      while (cnt < max_toks_per_group && b + cnt < batch_size) {
        const int64_t next_req = static_cast<int64_t>(row_req_ptr[b + cnt]);
        const int64_t next_seq = static_cast<int64_t>(seq_ptr[b + cnt]);
        if (next_req != req || next_seq <= 0 ||
            next_seq - first_seq > kColTile ||
            first_seq - next_seq > kColTile) {
          break;
        }
        max_seq = std::max(max_seq, next_seq);
        ++cnt;
      }
    }
    groups.push_back({b, cnt, req, std::min(max_seq, max_seq_len)});
    b += cnt;
  }

  const int64_t num_groups = static_cast<int64_t>(groups.size());
  const bool q_head_contiguous = (q_head_stride == kIndexHeadDim);
  const bool q_group_contiguous =
      q_head_contiguous && (q_row_stride == num_heads * kIndexHeadDim);

  at::parallel_for(
      0, num_groups * num_col_tiles, 1, [&](int64_t begin, int64_t end) {
        cpu_micro_gemm::MicroGemm<cpu_utils::ISA::AMX, c10::Float8_e4m3fn>
            micro_gemm;

        alignas(64) uint8_t k_tiles[4][2048] = {};
        alignas(64) float logits_buf[32 * 64];
        alignas(64) uint8_t q_scratch[32 * kIndexHeadDim];
        alignas(64) float k_scales[64];

        const __m512 v_zero = _mm512_setzero_ps();
        const __m512 v_neg_inf = _mm512_set1_ps(neg_inf);
        const __m512 v_score_scale = _mm512_set1_ps(score_scale);

        int64_t g{0}, tile{0};
        data_index_init(begin, g, num_groups, tile, num_col_tiles);
        for (int64_t idx = begin; idx < end;
             ++idx, data_index_step(g, num_groups, tile, num_col_tiles)) {
          const RowGroup& group = groups[g];
          const int64_t col_start = tile * kColTile;
          if (col_start >= group.max_seq) {
            continue;
          }
          const int64_t active_end =
              std::min(col_start + kColTile, group.max_seq);

          if (group.req < 0 || group.req >= num_reqs) {
            const int64_t tok = group.tok_start;
            std::fill(out_ptr + tok * max_seq_len + col_start,
                      out_ptr + tok * max_seq_len + active_end, neg_inf);
            continue;
          }

          const int32_t n_ktiles =
              static_cast<int32_t>((active_end - col_start + 15) / 16);
          const page_t* pt_row = page_ptr + group.req * pt_req_stride;
          __mmask16 valid_masks[4] = {0, 0, 0, 0};
          for (int32_t ti = 0; ti < n_ktiles; ++ti) {
            const int64_t ti_col = col_start + ti * 16;
            const int64_t n_cols = std::min<int64_t>(16, active_end - ti_col);
            valid_masks[ti] = pack_k_tile_vnni4_16x128<page_t, HasScale>(
                cache_ptr, page_stride, pt_row, num_pages, pages_per_req,
                block_size, ti_col, n_cols, k_tiles[ti], k_scales + ti * 16);
          }

          __m512 scale_vecs[4];
          for (int32_t ti = 0; ti < n_ktiles; ++ti) {
            if constexpr (HasScale) {
              scale_vecs[ti] = _mm512_mul_ps(_mm512_load_ps(k_scales + ti * 16),
                                             v_score_scale);
            } else {
              scale_vecs[ti] = v_score_scale;
            }
          }

          if (group.num_tokens == 1) {
            const int64_t tok = group.tok_start;
            const uint8_t* q_tok = q_ptr + tok * q_row_stride;
            const float* w_tok =
                HasWeight ? (weight_ptr + tok * num_heads) : nullptr;
            __m512 acc[4] = {v_zero, v_zero, v_zero, v_zero};

            for (int64_t h_start = 0; h_start < num_heads; h_start += 32) {
              const int32_t m = static_cast<int32_t>(
                  std::min<int64_t>(32, num_heads - h_start));
              const uint8_t* a_ptr;
              if (q_head_contiguous) {
                a_ptr = q_tok + h_start * kIndexHeadDim;
              } else {
                for (int32_t r = 0; r < m; ++r) {
                  std::memcpy(q_scratch + r * kIndexHeadDim,
                              q_tok + (h_start + r) * q_head_stride,
                              kIndexHeadDim);
                }
                a_ptr = q_scratch;
              }

              micro_gemm.gemm_tiled(m, (n_ktiles + 1) / 2, kIndexHeadDim / 64,
                                    a_ptr, 64, kIndexHeadDim, k_tiles[0],
                                    sizeof(k_tiles[0]), logits_buf, 64);

              accumulate_relu_logits<HasWeight>(
                  acc, logits_buf, HasWeight ? (w_tok + h_start) : nullptr, m,
                  n_ktiles, v_zero);
            }

            store_scaled_logits(out_ptr + tok * max_seq_len, col_start,
                                active_end, n_ktiles, acc, scale_vecs,
                                valid_masks, v_neg_inf);
          } else {
            const int32_t m =
                static_cast<int32_t>(group.num_tokens * num_heads);
            const uint8_t* a_ptr;
            if (q_group_contiguous) {
              a_ptr = q_ptr + group.tok_start * q_row_stride;
            } else {
              int32_t dst_r = 0;
              for (int32_t gt = 0; gt < group.num_tokens; ++gt) {
                const uint8_t* q_tok =
                    q_ptr + (group.tok_start + gt) * q_row_stride;
                for (int64_t h = 0; h < num_heads; ++h, ++dst_r) {
                  std::memcpy(q_scratch + dst_r * kIndexHeadDim,
                              q_tok + h * q_head_stride, kIndexHeadDim);
                }
              }
              a_ptr = q_scratch;
            }

            micro_gemm.gemm_tiled(m, (n_ktiles + 1) / 2, kIndexHeadDim / 64,
                                  a_ptr, 64, kIndexHeadDim, k_tiles[0],
                                  sizeof(k_tiles[0]), logits_buf, 64);

            for (int32_t gt = 0; gt < group.num_tokens; ++gt) {
              const int64_t tok = group.tok_start + gt;
              const int64_t tok_seq = static_cast<int64_t>(seq_ptr[tok]);
              if (col_start >= tok_seq) {
                continue;
              }
              const int64_t tok_end = std::min(active_end, tok_seq);
              const int32_t tok_ktiles =
                  static_cast<int32_t>((tok_end - col_start + 15) / 16);
              const float* w_tok =
                  HasWeight ? (weight_ptr + tok * num_heads) : nullptr;
              __m512 acc[4] = {v_zero, v_zero, v_zero, v_zero};

              accumulate_relu_logits<HasWeight>(
                  acc, logits_buf + gt * num_heads * 64, w_tok, num_heads,
                  tok_ktiles, v_zero);
              store_scaled_logits(out_ptr + tok * max_seq_len, col_start,
                                  tok_end, tok_ktiles, acc, scale_vecs,
                                  valid_masks, v_neg_inf);
            }
          }
        }
      });
}

#endif  // CPU_CAPABILITY_AMXFP8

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
#ifdef CPU_CAPABILITY_AMXFP8
  if constexpr (std::is_same_v<scalar_t, uint8_t>) {
    if (num_heads > 0 && cpu_micro_gemm::amx::amx_fp8_ready()) {
      paged_mqa_logits_cpu_amx_fp8_impl<seq_t, page_t, HasWeight, HasScale>(
          q_ptr, q_row_stride, q_head_stride, cache_ptr, page_stride,
          weight_ptr, seq_ptr, page_ptr, pt_req_stride, row_req_ptr, out_ptr,
          batch_size, num_heads, num_pages, num_reqs, pages_per_req, block_size,
          max_seq_len, score_scale);
      return;
    }
  }
#endif
  constexpr int64_t kColTile = 32;
  const int64_t num_col_tiles = (max_seq_len + kColTile - 1) / kColTile;
  const float neg_inf = -std::numeric_limits<float>::infinity();

  at::parallel_for(
      0, batch_size * num_col_tiles, 1, [&](int64_t begin, int64_t end) {
        int64_t b{0}, tile{0};
        data_index_init(begin, b, batch_size, tile, num_col_tiles);
        for (int64_t idx = begin; idx < end; ++idx) {
          const int64_t col_start = tile * kColTile;
          const int64_t seq_len = static_cast<int64_t>(seq_ptr[b]);
          if (col_start < seq_len) {
            const int64_t active_end =
                std::min(std::min(col_start + kColTile, max_seq_len), seq_len);
            const int64_t req = row_req_ptr != nullptr
                                    ? static_cast<int64_t>(row_req_ptr[b])
                                    : b;
            float* out_row = out_ptr + b * max_seq_len;
            if (req < 0 || req >= num_reqs) {
              std::fill(out_row + col_start, out_row + active_end, neg_inf);
            } else {
              score_col_tile<scalar_t, page_t, HasWeight, HasScale>(
                  q_ptr + b * q_row_stride, q_head_stride, cache_ptr,
                  page_stride,
                  HasWeight ? (weight_ptr + b * num_heads) : nullptr,
                  page_ptr + req * pt_req_stride, out_row, num_heads, num_pages,
                  pages_per_req, block_size, col_start, active_end,
                  score_scale);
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
  const auto st = q.scalar_type();
  const bool is_bf16 = (st == at::kBFloat16);
  TORCH_CHECK(q.dim() == 3 && q.size(2) == kIndexHeadDim &&
                  (st == at::kFloat8_e4m3fn || is_bf16) && q.stride(2) == 1,
              "paged_mqa_logits_cpu: q must be a 3D float8_e4m3fn or bfloat16 "
              "tensor [batch, heads, 128] contiguous in head_dim");
  const bool valid_kv_dtype =
      is_bf16 ? (kvcache.scalar_type() == at::kBFloat16 && !has_k_scale)
              : (kvcache.scalar_type() == at::kByte ||
                 kvcache.scalar_type() == at::kFloat8_e4m3fn);
  const int64_t min_width = has_k_scale
                                ? block_size * kIndexHeadDimWithScaleBytes
                                : block_size * kIndexHeadDim;
  TORCH_CHECK(kvcache.dim() == 2 && valid_kv_dtype && kvcache.stride(1) == 1 &&
                  kvcache.stride(0) >= kvcache.size(1) && block_size > 0 &&
                  kvcache.size(1) >= min_width,
              "paged_mqa_logits_cpu: invalid kvcache layout, dtype, or "
              "block_size");

  const int64_t batch_size = q.size(0);
  const int64_t num_heads = q.size(1);
  const float* weight_ptr = nullptr;
  if (weight.has_value()) {
    const at::Tensor& w = weight.value();
    TORCH_CHECK(w.is_contiguous() && w.dim() == 2 &&
                    w.scalar_type() == at::kFloat && w.size(0) == batch_size &&
                    w.size(1) == num_heads,
                "paged_mqa_logits_cpu: weight must be a contiguous 2D fp32 "
                "tensor [batch, heads]");
    weight_ptr = w.const_data_ptr<float>();
  }
  TORCH_CHECK(seq_lens.is_contiguous() && seq_lens.dim() == 1 &&
                  seq_lens.size(0) == batch_size && max_seq_len >= 0,
              "paged_mqa_logits_cpu: seq_lens must be a contiguous 1D tensor "
              "[batch] and max_seq_len must be non-negative");
  TORCH_CHECK(page_table.dim() == 2 && page_table.stride(1) == 1,
              "paged_mqa_logits_cpu: page_table must be a 2D tensor [reqs, "
              "pages] contiguous in pages");

  const int32_t* row_req_ptr = nullptr;
  if (token_to_req.has_value()) {
    const at::Tensor& t2r = token_to_req.value();
    TORCH_CHECK(t2r.is_contiguous() && t2r.dim() == 1 &&
                    t2r.size(0) == batch_size && t2r.scalar_type() == at::kInt,
                "paged_mqa_logits_cpu: token_to_req must be a contiguous 1D "
                "int32 tensor [batch]");
    row_req_ptr = t2r.const_data_ptr<int32_t>();
  } else {
    TORCH_CHECK(page_table.size(0) == batch_size,
                "paged_mqa_logits_cpu: page_table rows must match batch "
                "when token_to_req is not provided");
  }

  // Positions with token >= seq_len are never written by the kernel and
  // topk_transform_512_cpu never reads them.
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
