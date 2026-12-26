// AVX-512 (no AMX) sparse GQA attention for Qwen4Exp QSA. Reads the
// vec paged cache layout written by cpu_attn_vec.hpp reshape_and_cache: per
// (block, kv head), K is [head_dim][block_size] and V is
// [block_size][head_dim]. Selection, tail and split semantics follow
// qsa_sparse_attention_cpu in qsa.cpp.

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include <ATen/Parallel.h>
#include <torch/all.h>

#include "cpu/cpu_arch_macros.h"
#include "cpu/cpu_types.hpp"
#include "qsa_common.h"

namespace {

constexpr int32_t kTile = 32;
constexpr int32_t kMaxHeadsPerPass = 16;
constexpr int32_t kRowBlock = 8;

struct TokLoc {
  int32_t page;
  int32_t off;
};

inline __m512 load_bf16x16(const at::BFloat16* p) {
  const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
  return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(raw), 16));
}

// K tile is [head_dim][32] BF16: column c holds token c of the tile.
inline void gather_k_block4(const at::BFloat16* const* k_srcs, int32_t n_blk,
                            int64_t head_dim, int64_t block_size,
                            at::BFloat16* __restrict__ k_tile) {
  for (int64_t d = 0; d < head_dim; ++d) {
    at::BFloat16* dst = k_tile + d * kTile;
    const int64_t src_off = d * block_size;
    for (int32_t bi = 0; bi < n_blk; ++bi) {
      std::memcpy(dst + bi * 4, k_srcs[bi] + src_off, 4 * sizeof(at::BFloat16));
    }
    if (n_blk < kTile / 4) {
      std::memset(dst + n_blk * 4, 0,
                  (kTile - n_blk * 4) * sizeof(at::BFloat16));
    }
  }
}

inline void gather_k_tokens(const at::BFloat16* const* k_srcs, int32_t n_tok,
                            int64_t head_dim, int64_t block_size,
                            at::BFloat16* __restrict__ k_tile) {
  if (n_tok < kTile) {
    std::memset(k_tile, 0, head_dim * kTile * sizeof(at::BFloat16));
  }
  for (int32_t t = 0; t < n_tok; ++t) {
    const at::BFloat16* src = k_srcs[t];
    for (int64_t d = 0; d < head_dim; ++d) {
      k_tile[d * kTile + t] = src[d * block_size];
    }
  }
}

// logits[M][32] = q[M][head_dim] . k_tile[head_dim][32]
template <int M>
inline void qk_rows(const float* __restrict__ q, int64_t head_dim,
                    const at::BFloat16* __restrict__ k_tile,
                    float* __restrict__ logits) {
  __m512 a0[M];
  __m512 a1[M];
#pragma GCC unroll 8
  for (int r = 0; r < M; ++r) {
    a0[r] = _mm512_setzero_ps();
    a1[r] = _mm512_setzero_ps();
  }
  for (int64_t d = 0; d < head_dim; ++d) {
    const __m512 k0 = load_bf16x16(k_tile + d * kTile);
    const __m512 k1 = load_bf16x16(k_tile + d * kTile + 16);
#pragma GCC unroll 8
    for (int r = 0; r < M; ++r) {
      const __m512 qb = _mm512_set1_ps(q[r * head_dim + d]);
      a0[r] = _mm512_fmadd_ps(qb, k0, a0[r]);
      a1[r] = _mm512_fmadd_ps(qb, k1, a1[r]);
    }
  }
#pragma GCC unroll 8
  for (int r = 0; r < M; ++r) {
    _mm512_storeu_ps(logits + r * kTile, a0[r]);
    _mm512_storeu_ps(logits + r * kTile + 16, a1[r]);
  }
}

// acc[M][head_dim] += p[M][n] . V[n][head_dim]
template <int M>
inline void pv_rows(const float* __restrict__ p, int32_t n,
                    const at::BFloat16* const* v_srcs, int64_t head_dim,
                    float* __restrict__ acc) {
  for (int64_t dc = 0; dc < head_dim; dc += 32) {
    __m512 a0[M];
    __m512 a1[M];
#pragma GCC unroll 8
    for (int r = 0; r < M; ++r) {
      a0[r] = _mm512_loadu_ps(acc + r * head_dim + dc);
      a1[r] = _mm512_loadu_ps(acc + r * head_dim + dc + 16);
    }
    for (int32_t t = 0; t < n; ++t) {
      const __m512 v0 = load_bf16x16(v_srcs[t] + dc);
      const __m512 v1 = load_bf16x16(v_srcs[t] + dc + 16);
#pragma GCC unroll 8
      for (int r = 0; r < M; ++r) {
        const __m512 pb = _mm512_set1_ps(p[r * kTile + t]);
        a0[r] = _mm512_fmadd_ps(pb, v0, a0[r]);
        a1[r] = _mm512_fmadd_ps(pb, v1, a1[r]);
      }
    }
#pragma GCC unroll 8
    for (int r = 0; r < M; ++r) {
      _mm512_storeu_ps(acc + r * head_dim + dc, a0[r]);
      _mm512_storeu_ps(acc + r * head_dim + dc + 16, a1[r]);
    }
  }
}

template <template <int> class Fn, typename... Args>
inline void dispatch_rows(int32_t rows, Args&&... args) {
  switch (rows) {
    case 1:
      Fn<1>::run(args...);
      break;
    case 2:
      Fn<2>::run(args...);
      break;
    case 3:
      Fn<3>::run(args...);
      break;
    case 4:
      Fn<4>::run(args...);
      break;
    case 5:
      Fn<5>::run(args...);
      break;
    case 6:
      Fn<6>::run(args...);
      break;
    case 7:
      Fn<7>::run(args...);
      break;
    case 8:
      Fn<8>::run(args...);
      break;
    default:
      TORCH_CHECK(false, "qsa_sparse_attention_vec_cpu: bad row block");
  }
}

template <int M>
struct QkFn {
  static void run(const float* q, int64_t head_dim, const at::BFloat16* k_tile,
                  float* logits) {
    qk_rows<M>(q, head_dim, k_tile, logits);
  }
};

template <int M>
struct PvFn {
  static void run(const float* p, int32_t n, const at::BFloat16* const* v_srcs,
                  int64_t head_dim, float* acc) {
    pv_rows<M>(p, n, v_srcs, head_dim, acc);
  }
};

// Online softmax over logits[m][32] (first n columns valid): rescales acc on a
// new running max and writes FP32 probabilities to p[m][32].
inline void online_softmax(int32_t m, int32_t n, int64_t head_dim, float scale,
                           const float* __restrict__ logits,
                           float* __restrict__ running_max,
                           float* __restrict__ running_sum,
                           float* __restrict__ acc, float* __restrict__ p) {
  DEFINE_FAST_EXP
  const __m512 v_scale = _mm512_set1_ps(scale);
  const __m512 v_neg_inf =
      _mm512_set1_ps(-std::numeric_limits<float>::infinity());
  const __m512 v_clamp_low = _mm512_set1_ps(-88.0f);
  const uint32_t mask_all = n >= 32 ? 0xFFFFFFFFu : ((1u << n) - 1u);
  const __mmask16 mask0 = static_cast<__mmask16>(mask_all & 0xFFFFu);
  const __mmask16 mask1 = static_cast<__mmask16>((mask_all >> 16) & 0xFFFFu);

  for (int32_t r = 0; r < m; ++r) {
    const float* row = logits + r * kTile;
    const __m512 l0 =
        _mm512_mask_mul_ps(v_neg_inf, mask0, _mm512_loadu_ps(row), v_scale);
    const __m512 l1 =
        mask1 ? _mm512_mask_mul_ps(v_neg_inf, mask1, _mm512_loadu_ps(row + 16),
                                   v_scale)
              : v_neg_inf;
    const float tile_max = _mm512_reduce_max_ps(_mm512_max_ps(l0, l1));
    const float prev_max = running_max[r];
    const float prev_sum = running_sum[r];
    const float new_max =
        prev_sum > 0.0f ? std::max(prev_max, tile_max) : tile_max;

    if (prev_sum > 0.0f && new_max != prev_max) {
      const float alpha = std::exp(prev_max - new_max);
      running_sum[r] = prev_sum * alpha;
      const __m512 v_alpha = _mm512_set1_ps(alpha);
      float* acc_r = acc + r * head_dim;
      for (int64_t d = 0; d < head_dim; d += 16) {
        _mm512_storeu_ps(acc_r + d,
                         _mm512_mul_ps(_mm512_loadu_ps(acc_r + d), v_alpha));
      }
    }

    const __m512 v_new_max = _mm512_set1_ps(new_max);
    const __m512 s0 = _mm512_mask_sub_ps(v_clamp_low, mask0, l0, v_new_max);
    const __m512 p0 =
        _mm512_maskz_mov_ps(mask0, fast_exp(vec_op::FP32Vec16(s0)).reg);
    __m512 p1 = _mm512_setzero_ps();
    if (mask1) {
      const __m512 s1 = _mm512_mask_sub_ps(v_clamp_low, mask1, l1, v_new_max);
      p1 = _mm512_maskz_mov_ps(mask1, fast_exp(vec_op::FP32Vec16(s1)).reg);
    }
    running_max[r] = new_max;
    running_sum[r] += _mm512_reduce_add_ps(_mm512_add_ps(p0, p1));
    _mm512_storeu_ps(p + r * kTile, p0);
    _mm512_storeu_ps(p + r * kTile + 16, p1);
  }
}

struct Scratch {
  const float* q;  // [m][head_dim], FP32
  at::BFloat16* k_tile;
  float* logits;
  float* p;
  float* running_max;
  float* running_sum;
  float* acc;  // [m][head_dim]
};

// One tile of n (1..32) tokens whose K tile is already gathered.
inline void run_tile(int32_t m, int32_t n, int64_t head_dim, float scale,
                     const at::BFloat16* const* v_srcs, const Scratch& s) {
  for (int32_t r0 = 0; r0 < m; r0 += kRowBlock) {
    const int32_t rows = std::min(kRowBlock, m - r0);
    dispatch_rows<QkFn>(rows, s.q + r0 * head_dim, head_dim,
                        static_cast<const at::BFloat16*>(s.k_tile),
                        s.logits + r0 * kTile);
  }
  online_softmax(m, n, head_dim, scale, s.logits, s.running_max, s.running_sum,
                 s.acc, s.p);
  for (int32_t r0 = 0; r0 < m; r0 += kRowBlock) {
    const int32_t rows = std::min(kRowBlock, m - r0);
    dispatch_rows<PvFn>(rows, static_cast<const float*>(s.p + r0 * kTile), n,
                        v_srcs, head_dim, s.acc + r0 * head_dim);
  }
}

template <typename page_t>
void qsa_sparse_attention_vec_impl(
    const at::BFloat16* __restrict__ q_ptr, int64_t q_row_stride,
    int64_t q_head_stride, const at::BFloat16* __restrict__ kc_ptr,
    int64_t kc_block_stride, int64_t kc_head_stride,
    const at::BFloat16* __restrict__ vc_ptr, int64_t vc_block_stride,
    int64_t vc_head_stride, const int32_t* __restrict__ block_indices_ptr,
    int64_t bi_row_stride, const page_t* __restrict__ bt_ptr,
    int64_t bt_req_stride, const int32_t* __restrict__ row_req_ptr,
    const int64_t* __restrict__ row_qpos_ptr,
    const int64_t* __restrict__ row_seqlen_ptr,
    at::BFloat16* __restrict__ out_ptr, int64_t out_row_stride,
    int64_t out_head_stride, int64_t num_tokens, int64_t num_heads,
    int64_t num_kv_heads, int64_t head_dim, int64_t num_cache_blocks,
    int64_t block_size, int64_t max_pages, int64_t block_topk,
    int64_t compress_ratio, float scale) {
  const int64_t group_size = num_heads / num_kv_heads;
  const qsa::SplitPlan plan(num_tokens, num_kv_heads, group_size, head_dim,
                            block_topk);
  const int64_t num_splits = plan.num_splits();
  const bool fast_block4 = (compress_ratio == 4);

  at::parallel_for(0, plan.num_tasks(), 1, [&](int64_t begin, int64_t end) {
    auto align64 = [](auto* ptr) {
      const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
      return reinterpret_cast<decltype(ptr)>((addr + 63u) &
                                             ~static_cast<uintptr_t>(63u));
    };
    const size_t head_elems = static_cast<size_t>(kMaxHeadsPerPass * head_dim);
    std::vector<float> q_vec(head_elems + 16);
    std::vector<float> acc_vec(head_elems + 16);
    std::vector<at::BFloat16> k_tile_vec(static_cast<size_t>(head_dim * kTile) +
                                         32);
    float* q_f = align64(q_vec.data());
    float* acc = align64(acc_vec.data());
    at::BFloat16* k_tile = align64(k_tile_vec.data());
    alignas(64) float logits[kMaxHeadsPerPass * kTile];
    alignas(64) float p[kMaxHeadsPerPass * kTile];
    alignas(64) float running_max[kMaxHeadsPerPass];
    alignas(64) float running_sum[kMaxHeadsPerPass];
    const Scratch s{q_f, k_tile, logits, p, running_max, running_sum, acc};

    const at::BFloat16* k_srcs[kTile];
    const at::BFloat16* v_srcs[kTile];

    for (int64_t task = begin; task < end; ++task) {
      const int64_t split_id = task % num_splits;
      const int64_t tmp = task / num_splits;
      const int64_t kv_head = tmp % num_kv_heads;
      const int64_t token = tmp / num_kv_heads;

      const int32_t req = row_req_ptr[token];
      const int64_t q_pos = row_qpos_ptr[token];
      const int64_t seq_len = row_seqlen_ptr[token];
      const qsa::BlockSpan span =
          plan.block_span(req, q_pos, seq_len, compress_ratio, split_id);
      const int64_t blk_start = span.begin;
      const int64_t blk_end = span.end;
      const bool handle_tail = span.tail;

      const int32_t* bi_row = block_indices_ptr + token * bi_row_stride;
      const page_t* bt_row =
          req >= 0 ? (bt_ptr + static_cast<int64_t>(req) * bt_req_stride)
                   : nullptr;
      const int64_t k_head_base = kv_head * kc_head_stride;
      const int64_t v_head_base = kv_head * vc_head_stride;

      // Physical location of logical token lt, or false when unmapped.
      auto locate = [&](int64_t lt, TokLoc& loc) {
        const int64_t lpage = lt / block_size;
        if (lpage >= max_pages) {
          return false;
        }
        const int64_t ppage = static_cast<int64_t>(bt_row[lpage]);
        if (ppage < 0 || ppage >= num_cache_blocks) {
          return false;
        }
        loc = {static_cast<int32_t>(ppage),
               static_cast<int32_t>(lt % block_size)};
        return true;
      };
      auto k_src = [&](const TokLoc& loc) {
        return kc_ptr + loc.page * kc_block_stride + k_head_base + loc.off;
      };
      auto v_src = [&](const TokLoc& loc) {
        return vc_ptr + loc.page * vc_block_stride + v_head_base +
               static_cast<int64_t>(loc.off) * head_dim;
      };

      for (int64_t qh_start = 0; qh_start < group_size;
           qh_start += kMaxHeadsPerPass) {
        const int32_t m = static_cast<int32_t>(
            std::min<int64_t>(kMaxHeadsPerPass, group_size - qh_start));
        const int64_t first_q_head = kv_head * group_size + qh_start;
        for (int32_t r = 0; r < m; ++r) {
          const at::BFloat16* q_src =
              q_ptr + token * q_row_stride + (first_q_head + r) * q_head_stride;
          for (int64_t d = 0; d < head_dim; d += 16) {
            _mm512_storeu_ps(q_f + r * head_dim + d, load_bf16x16(q_src + d));
          }
          running_max[r] = -std::numeric_limits<float>::infinity();
          running_sum[r] = 0.0f;
        }
        std::memset(acc, 0, static_cast<size_t>(m * head_dim * sizeof(float)));

        if (req >= 0 && seq_len > 0) {
          int32_t n_tok = 0;
          auto flush_tokens = [&]() {
            if (n_tok > 0) {
              gather_k_tokens(k_srcs, n_tok, head_dim, block_size, k_tile);
              run_tile(m, n_tok, head_dim, scale, v_srcs, s);
              n_tok = 0;
            }
          };

          if (fast_block4) {
            int32_t n_blk = 0;
            auto flush_blocks = [&]() {
              if (n_blk > 0) {
                gather_k_block4(k_srcs, n_blk, head_dim, block_size, k_tile);
                run_tile(m, n_blk * 4, head_dim, scale, v_srcs, s);
                n_blk = 0;
              }
            };
            for (int64_t j = blk_start; j < blk_end; ++j) {
              const int32_t blk = bi_row[j];
              if (blk < 0) {
                continue;
              }
              const int64_t logical_tok0 = static_cast<int64_t>(blk) * 4;
              if (logical_tok0 + 3 >= seq_len) {
                continue;
              }
              TokLoc loc;
              if (!locate(logical_tok0, loc)) {
                continue;
              }
              k_srcs[n_blk] = k_src(loc);
              const at::BFloat16* v0 = v_src(loc);
              for (int32_t o = 0; o < 4; ++o) {
                v_srcs[n_blk * 4 + o] = v0 + o * head_dim;
              }
              if (++n_blk == kTile / 4) {
                flush_blocks();
              }
            }
            flush_blocks();
          } else {
            for (int64_t j = blk_start; j < blk_end; ++j) {
              const int32_t blk = bi_row[j];
              if (blk < 0) {
                continue;
              }
              for (int64_t o = 0; o < compress_ratio; ++o) {
                const int64_t lt =
                    static_cast<int64_t>(blk) * compress_ratio + o;
                TokLoc loc;
                if (lt < 0 || lt >= seq_len || !locate(lt, loc)) {
                  continue;
                }
                k_srcs[n_tok] = k_src(loc);
                v_srcs[n_tok] = v_src(loc);
                if (++n_tok == kTile) {
                  flush_tokens();
                }
              }
            }
            flush_tokens();
          }

          if (handle_tail && q_pos >= 0) {
            const int64_t tail_start =
                ((q_pos + 1) / compress_ratio) * compress_ratio;
            const int64_t tail_count =
                std::min<int64_t>((q_pos + 1) - tail_start, compress_ratio - 1);
            for (int64_t t = 0; t < tail_count; ++t) {
              const int64_t lt = tail_start + t;
              TokLoc loc;
              if (lt < 0 || lt >= seq_len || !locate(lt, loc)) {
                continue;
              }
              k_srcs[n_tok] = k_src(loc);
              v_srcs[n_tok] = v_src(loc);
              ++n_tok;
            }
            flush_tokens();
          }
        }

        plan.finish_rows(token, kv_head, split_id, qh_start, m, acc,
                         running_max, running_sum, out_ptr, out_row_stride,
                         out_head_stride);
      }
    }
  });

  plan.merge(out_ptr, out_row_stride, out_head_stride);
}

}  // namespace

void qsa_sparse_attention_vec_cpu(
    const at::Tensor& query, const at::Tensor& key_cache,
    const at::Tensor& value_cache, const at::Tensor& block_indices,
    const at::Tensor& block_table, const at::Tensor& token_to_req,
    const at::Tensor& query_positions, const at::Tensor& seq_lens,
    int64_t compress_ratio, double scale, at::Tensor& output) {
  qsa::check_sparse_attention_inputs("qsa_sparse_attention_vec_cpu", query,
                                     key_cache, value_cache, block_indices,
                                     block_table, token_to_req, query_positions,
                                     seq_lens, compress_ratio, output);

  const int64_t num_tokens = query.size(0);
  const int64_t num_heads = query.size(1);
  const int64_t head_dim = query.size(2);
  const int64_t num_cache_blocks = key_cache.size(0);
  const int64_t num_kv_heads = key_cache.size(1);
  const int64_t block_size = key_cache.size(2);
  const int64_t num_reqs = block_table.size(0);
  const int64_t max_pages = block_table.size(1);

  if (num_tokens == 0) {
    return;
  }

  const qsa::RowInfo row_info =
      qsa::read_row_info("qsa_sparse_attention_vec_cpu", token_to_req,
                         query_positions, seq_lens, num_reqs);

  const auto* q_ptr = query.const_data_ptr<at::BFloat16>();
  const auto* kc_ptr = key_cache.const_data_ptr<at::BFloat16>();
  const auto* vc_ptr = value_cache.const_data_ptr<at::BFloat16>();
  const auto* bi_ptr = block_indices.const_data_ptr<int32_t>();
  auto* out_ptr = output.data_ptr<at::BFloat16>();
  const float scale_f = static_cast<float>(scale);

  auto run = [&](const auto* bt) {
    qsa_sparse_attention_vec_impl(
        q_ptr, query.stride(0), query.stride(1), kc_ptr, key_cache.stride(0),
        key_cache.stride(1), vc_ptr, value_cache.stride(0),
        value_cache.stride(1), bi_ptr, block_indices.stride(0), bt,
        block_table.stride(0), row_info.req.data(), row_info.qpos.data(),
        row_info.seq_len.data(), out_ptr, output.stride(0), output.stride(1),
        num_tokens, num_heads, num_kv_heads, head_dim, num_cache_blocks,
        block_size, max_pages, block_indices.size(1), compress_ratio, scale_f);
  };
  if (block_table.scalar_type() == at::kInt) {
    run(block_table.const_data_ptr<int32_t>());
  } else if (block_table.scalar_type() == at::kLong) {
    run(block_table.const_data_ptr<int64_t>());
  } else {
    TORCH_CHECK(
        false,
        "qsa_sparse_attention_vec_cpu: block_table must be int32 or int64");
  }
}
