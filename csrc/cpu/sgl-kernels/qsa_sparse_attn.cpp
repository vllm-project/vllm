// vLLM-native AVX-512 + AMX-BF16 sparse GQA kernel for Qwen4Exp QSA.
// Reads CPU_ATTN's AMX VNNI key/value cache layout (cpu_attn_amx.hpp) directly
// so dense (<= token_topk) and sparse (> token_topk) attention share one cache.

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#include "common.h"
#include "vec.h"

#if !defined(CPU_CAPABILITY_AVX512)
static_assert(false,
              "qsa_sparse_attn.cpp is only ever compiled into the "
              "AVX512+AMX-flagged _C target (see cmake/cpu_extension.cmake's "
              "VLLM_EXT_SRC_SGL) and relies on that unconditionally -- "
              "CPU_CAPABILITY_AVX512 must be defined here.");
#endif

namespace {

struct QsaTileCfg {
  uint8_t palette_id = 1;
  uint8_t start_row = 0;
  uint8_t reserved_0[14] = {0};
  uint16_t colsb[16] = {0};
  uint8_t rows[16] = {0};
};

struct AmxTileGuard {
  ~AmxTileGuard() { _tile_release(); }
};

inline void configure_amx_tiles(int32_t m_rows) {
  alignas(64) QsaTileCfg cfg;
  for (int i = 0; i < 5; ++i) {
    cfg.colsb[i] = 64;
  }
  cfg.rows[0] = static_cast<uint8_t>(m_rows);
  cfg.rows[1] = 16;
  cfg.rows[2] = 16;
  cfg.rows[3] = static_cast<uint8_t>(m_rows);
  cfg.rows[4] = static_cast<uint8_t>(m_rows);
  _tile_loadconfig(&cfg);
}

inline int64_t read_idx(const void* ptr, bool is_int64, int64_t i) {
  return is_int64
             ? reinterpret_cast<const int64_t*>(ptr)[i]
             : static_cast<int64_t>(reinterpret_cast<const int32_t*>(ptr)[i]);
}

struct BlockLoc {
  int32_t phys_page;
  int32_t block_offset;
};

inline __m512 exp_ps_avx512(__m512 x) {
  at::vec::Vectorized<float> vx(x);
  return __m512(vx.exp_u20());
}

// Compute online softmax on logits_buf[m, 32] (only first `n_tokens` columns
// valid), rescale acc_out[m, head_dim], and pack BF16 probs into p_bf16[m, 32].
inline void online_softmax_and_pack_p(int32_t m, int32_t n_tokens,
                                      int64_t head_dim, float scale,
                                      const float* __restrict__ logits_buf,
                                      float* __restrict__ running_max,
                                      float* __restrict__ running_sum,
                                      float* __restrict__ acc_out,
                                      at::BFloat16* __restrict__ p_bf16) {
  const __m512 v_scale = _mm512_set1_ps(scale);
  const __m512 v_neg_inf =
      _mm512_set1_ps(-std::numeric_limits<float>::infinity());
  const __m512 v_clamp_low = _mm512_set1_ps(-88.0f);

  const uint32_t mask_all =
      n_tokens >= 32 ? 0xFFFFFFFFu : ((1u << n_tokens) - 1u);
  const __mmask16 mask0 = static_cast<__mmask16>(mask_all & 0xFFFFu);
  const __mmask16 mask1 = static_cast<__mmask16>((mask_all >> 16) & 0xFFFFu);

  for (int32_t r = 0; r < m; ++r) {
    const float* row_logits = logits_buf + r * 32;
    __m512 l0 = _mm512_mask_mul_ps(v_neg_inf, mask0,
                                   _mm512_loadu_ps(row_logits), v_scale);
    __m512 l1 =
        mask1 ? _mm512_mask_mul_ps(v_neg_inf, mask1,
                                   _mm512_loadu_ps(row_logits + 16), v_scale)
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
      float* out_r = acc_out + r * head_dim;
      for (int64_t d = 0; d < head_dim; d += 16) {
        _mm512_storeu_ps(out_r + d,
                         _mm512_mul_ps(_mm512_loadu_ps(out_r + d), v_alpha));
      }
    }

    const __m512 v_new_max = _mm512_set1_ps(new_max);
    __m512 s0 = _mm512_mask_sub_ps(v_clamp_low, mask0, l0, v_new_max);
    __m512 p0 = _mm512_maskz_mov_ps(mask0, exp_ps_avx512(s0));
    __m512 p1 = _mm512_setzero_ps();
    if (mask1) {
      __m512 s1 = _mm512_mask_sub_ps(v_clamp_low, mask1, l1, v_new_max);
      p1 = _mm512_maskz_mov_ps(mask1, exp_ps_avx512(s1));
    }

    running_max[r] = new_max;
    running_sum[r] += _mm512_reduce_add_ps(_mm512_add_ps(p0, p1));

    const __m512bh p_packed = _mm512_cvtne2ps_pbh(p1, p0);
    _mm512_storeu_si512(p_bf16 + r * 32, (__m512i)p_packed);
  }
}

// Run one tile of `n_blocks` (1..8) 4-token aligned compressed blocks.
inline void run_block4_tile(
    int32_t m, int32_t n_blocks, int64_t head_dim, int64_t block_size,
    int64_t kc_block_stride, int64_t kc_head_stride, int64_t vc_block_stride,
    int64_t vc_head_stride, int64_t kv_head, float scale,
    const at::BFloat16* __restrict__ q_buf, const at::BFloat16* __restrict__ kc,
    const at::BFloat16* __restrict__ vc, const BlockLoc* __restrict__ locs,
    int32_t* __restrict__ k_tile_0, int32_t* __restrict__ k_tile_1,
    float* __restrict__ logits_buf, at::BFloat16* __restrict__ p_bf16,
    at::BFloat16* __restrict__ v_tile_0, at::BFloat16* __restrict__ v_tile_1,
    float* __restrict__ running_max, float* __restrict__ running_sum,
    float* __restrict__ acc_out) {
  const int64_t hd_pairs = head_dim / 2;
  const int64_t hd_tiles32 = head_dim / 32;
  const int64_t k_group_i32_stride = 16 * hd_pairs;

  const int32_t* k_ptrs[8];
  const at::BFloat16* v_ptrs[8];
  for (int32_t bi = 0; bi < n_blocks; ++bi) {
    const int64_t page = locs[bi].phys_page;
    const int64_t off = locs[bi].block_offset;
    const int64_t k_group = off >> 4;
    const int64_t k_goff = off & 15;
    k_ptrs[bi] = reinterpret_cast<const int32_t*>(kc + page * kc_block_stride +
                                                  kv_head * kc_head_stride) +
                 k_group * k_group_i32_stride + k_goff;
    v_ptrs[bi] = vc + page * vc_block_stride + kv_head * vc_head_stride +
                 (off >> 1) * 32;
  }

  // Gather K into AMX B-tile format: 4 consecutive int32s per 4-token block.
  const int32_t n0 = std::min<int32_t>(n_blocks, 4);
  const __m128i zero128 = _mm_setzero_si128();
  if (n0 == 4) {
    const int32_t* p0 = k_ptrs[0];
    const int32_t* p1 = k_ptrs[1];
    const int32_t* p2 = k_ptrs[2];
    const int32_t* p3 = k_ptrs[3];
    for (int64_t j = 0; j < hd_pairs; ++j) {
      int32_t* dst = k_tile_0 + j * 16;
      const int64_t j16 = j * 16;
      _mm_storeu_si128(
          reinterpret_cast<__m128i*>(dst),
          _mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + j16)));
      _mm_storeu_si128(
          reinterpret_cast<__m128i*>(dst + 4),
          _mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + j16)));
      _mm_storeu_si128(
          reinterpret_cast<__m128i*>(dst + 8),
          _mm_loadu_si128(reinterpret_cast<const __m128i*>(p2 + j16)));
      _mm_storeu_si128(
          reinterpret_cast<__m128i*>(dst + 12),
          _mm_loadu_si128(reinterpret_cast<const __m128i*>(p3 + j16)));
    }
  } else {
    for (int64_t j = 0; j < hd_pairs; ++j) {
      int32_t* dst = k_tile_0 + j * 16;
      const int64_t j16 = j * 16;
      for (int32_t bi = 0; bi < n0; ++bi) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + bi * 4),
                         _mm_loadu_si128(reinterpret_cast<const __m128i*>(
                             k_ptrs[bi] + j16)));
      }
      for (int32_t bi = n0; bi < 4; ++bi) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + bi * 4), zero128);
      }
    }
  }

  const bool has_right = n_blocks > 4;
  if (has_right) {
    const int32_t n1 = n_blocks - 4;
    if (n1 == 4) {
      const int32_t* p4 = k_ptrs[4];
      const int32_t* p5 = k_ptrs[5];
      const int32_t* p6 = k_ptrs[6];
      const int32_t* p7 = k_ptrs[7];
      for (int64_t j = 0; j < hd_pairs; ++j) {
        int32_t* dst = k_tile_1 + j * 16;
        const int64_t j16 = j * 16;
        _mm_storeu_si128(
            reinterpret_cast<__m128i*>(dst),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(p4 + j16)));
        _mm_storeu_si128(
            reinterpret_cast<__m128i*>(dst + 4),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(p5 + j16)));
        _mm_storeu_si128(
            reinterpret_cast<__m128i*>(dst + 8),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(p6 + j16)));
        _mm_storeu_si128(
            reinterpret_cast<__m128i*>(dst + 12),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(p7 + j16)));
      }
    } else {
      for (int64_t j = 0; j < hd_pairs; ++j) {
        int32_t* dst = k_tile_1 + j * 16;
        const int64_t j16 = j * 16;
        for (int32_t bi = 0; bi < n1; ++bi) {
          _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + bi * 4),
                           _mm_loadu_si128(reinterpret_cast<const __m128i*>(
                               k_ptrs[4 + bi] + j16)));
        }
        for (int32_t bi = n1; bi < 4; ++bi) {
          _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + bi * 4), zero128);
        }
      }
    }
  }

  // AMX QK^T: [m, head_dim] x [head_dim, 32] -> logits_buf[m, 32]
  _tile_zero(3);
  if (has_right) {
    _tile_zero(4);
    for (int64_t kd = 0; kd < hd_tiles32; ++kd) {
      _tile_loadd(0, const_cast<at::BFloat16*>(q_buf + kd * m * 32), 64);
      _tile_loadd(1, k_tile_0 + kd * 256, 64);
      _tile_dpbf16ps(3, 0, 1);
      _tile_loadd(2, k_tile_1 + kd * 256, 64);
      _tile_dpbf16ps(4, 0, 2);
    }
    _tile_stored(3, logits_buf, 32 * sizeof(float));
    _tile_stored(4, logits_buf + 16, 32 * sizeof(float));
  } else {
    for (int64_t kd = 0; kd < hd_tiles32; ++kd) {
      _tile_loadd(0, const_cast<at::BFloat16*>(q_buf + kd * m * 32), 64);
      _tile_loadd(1, k_tile_0 + kd * 256, 64);
      _tile_dpbf16ps(3, 0, 1);
    }
    _tile_stored(3, logits_buf, 32 * sizeof(float));
  }

  online_softmax_and_pack_p(m, n_blocks * 4, head_dim, scale, logits_buf,
                            running_max, running_sum, acc_out, p_bf16);

  // AMX PV: p_bf16[m, 32] x V[32, head_dim] -> acc_out[m, head_dim]
  _tile_loadd(0, p_bf16, 64);
  const int64_t v_strip_stride = block_size * 16;
  const int64_t num_strips = head_dim / 16;
  const __m512i zero512 = _mm512_setzero_si512();
  const int64_t acc_stride_bytes = head_dim * sizeof(float);

  for (int64_t strip = 0; strip < num_strips; strip += 2) {
    const int64_t off0 = strip * v_strip_stride;
    const int64_t off1 = (strip + 1) * v_strip_stride;
    for (int32_t bi = 0; bi < n_blocks; ++bi) {
      const at::BFloat16* src0 = v_ptrs[bi] + off0;
      const at::BFloat16* src1 = v_ptrs[bi] + off1;
      _mm512_storeu_si512(v_tile_0 + (2 * bi) * 32, _mm512_loadu_si512(src0));
      _mm512_storeu_si512(v_tile_0 + (2 * bi + 1) * 32,
                          _mm512_loadu_si512(src0 + 32));
      _mm512_storeu_si512(v_tile_1 + (2 * bi) * 32, _mm512_loadu_si512(src1));
      _mm512_storeu_si512(v_tile_1 + (2 * bi + 1) * 32,
                          _mm512_loadu_si512(src1 + 32));
    }
    for (int32_t row = 2 * n_blocks; row < 16; ++row) {
      _mm512_storeu_si512(v_tile_0 + row * 32, zero512);
      _mm512_storeu_si512(v_tile_1 + row * 32, zero512);
    }

    _tile_loadd(3, acc_out + strip * 16, acc_stride_bytes);
    _tile_loadd(1, v_tile_0, 64);
    _tile_dpbf16ps(3, 0, 1);
    _tile_stored(3, acc_out + strip * 16, acc_stride_bytes);

    _tile_loadd(4, acc_out + (strip + 1) * 16, acc_stride_bytes);
    _tile_loadd(2, v_tile_1, 64);
    _tile_dpbf16ps(4, 0, 2);
    _tile_stored(4, acc_out + (strip + 1) * 16, acc_stride_bytes);
  }
}

// Run one tile of `n_tokens` (1..32) individual tokens (for causal open-group
// tail or non-4 compress_ratio).
inline void run_token_tile(
    int32_t m, int32_t n_tokens, int64_t head_dim, int64_t block_size,
    int64_t kc_block_stride, int64_t kc_head_stride, int64_t vc_block_stride,
    int64_t vc_head_stride, int64_t kv_head, float scale,
    const at::BFloat16* __restrict__ q_buf, const at::BFloat16* __restrict__ kc,
    const at::BFloat16* __restrict__ vc, const BlockLoc* __restrict__ tok_locs,
    int32_t* __restrict__ k_tile_0, int32_t* __restrict__ k_tile_1,
    float* __restrict__ logits_buf, at::BFloat16* __restrict__ p_bf16,
    at::BFloat16* __restrict__ v_tile_0, at::BFloat16* __restrict__ v_tile_1,
    float* __restrict__ running_max, float* __restrict__ running_sum,
    float* __restrict__ acc_out) {
  const int64_t hd_pairs = head_dim / 2;
  const int64_t hd_tiles32 = head_dim / 32;
  const int64_t k_group_i32_stride = 16 * hd_pairs;

  std::memset(k_tile_0, 0,
              static_cast<size_t>(hd_pairs * 16 * sizeof(int32_t)));
  const bool has_right = n_tokens > 16;
  if (has_right) {
    std::memset(k_tile_1, 0,
                static_cast<size_t>(hd_pairs * 16 * sizeof(int32_t)));
  }

  for (int32_t t = 0; t < n_tokens; ++t) {
    const int64_t page = tok_locs[t].phys_page;
    const int64_t off = tok_locs[t].block_offset;
    const int32_t* k_src =
        reinterpret_cast<const int32_t*>(kc + page * kc_block_stride +
                                         kv_head * kc_head_stride) +
        (off >> 4) * k_group_i32_stride + (off & 15);
    int32_t* dst = (t < 16 ? k_tile_0 : k_tile_1) + (t & 15);
    for (int64_t j = 0; j < hd_pairs; ++j) {
      dst[j * 16] = k_src[j * 16];
    }
  }

  _tile_zero(3);
  if (has_right) {
    _tile_zero(4);
    for (int64_t kd = 0; kd < hd_tiles32; ++kd) {
      _tile_loadd(0, const_cast<at::BFloat16*>(q_buf + kd * m * 32), 64);
      _tile_loadd(1, k_tile_0 + kd * 256, 64);
      _tile_dpbf16ps(3, 0, 1);
      _tile_loadd(2, k_tile_1 + kd * 256, 64);
      _tile_dpbf16ps(4, 0, 2);
    }
    _tile_stored(3, logits_buf, 32 * sizeof(float));
    _tile_stored(4, logits_buf + 16, 32 * sizeof(float));
  } else {
    for (int64_t kd = 0; kd < hd_tiles32; ++kd) {
      _tile_loadd(0, const_cast<at::BFloat16*>(q_buf + kd * m * 32), 64);
      _tile_loadd(1, k_tile_0 + kd * 256, 64);
      _tile_dpbf16ps(3, 0, 1);
    }
    _tile_stored(3, logits_buf, 32 * sizeof(float));
  }

  online_softmax_and_pack_p(m, n_tokens, head_dim, scale, logits_buf,
                            running_max, running_sum, acc_out, p_bf16);

  _tile_loadd(0, p_bf16, 64);
  const int64_t v_strip_stride = block_size * 16;
  const int64_t num_strips = head_dim / 16;
  const int64_t acc_stride_bytes = head_dim * sizeof(float);

  for (int64_t strip = 0; strip < num_strips; strip += 2) {
    std::memset(v_tile_0, 0, 16 * 32 * sizeof(at::BFloat16));
    std::memset(v_tile_1, 0, 16 * 32 * sizeof(at::BFloat16));
    const int64_t off0 = strip * v_strip_stride;
    const int64_t off1 = (strip + 1) * v_strip_stride;

    for (int32_t t = 0; t < n_tokens; ++t) {
      const int64_t page = tok_locs[t].phys_page;
      const int64_t off = tok_locs[t].block_offset;
      const at::BFloat16* v_base = vc + page * vc_block_stride +
                                   kv_head * vc_head_stride + (off >> 1) * 32 +
                                   (off & 1);
      const at::BFloat16* src0 = v_base + off0;
      const at::BFloat16* src1 = v_base + off1;
      at::BFloat16* dst0 = v_tile_0 + (t >> 1) * 32 + (t & 1);
      at::BFloat16* dst1 = v_tile_1 + (t >> 1) * 32 + (t & 1);
      for (int32_t c = 0; c < 16; ++c) {
        dst0[c * 2] = src0[c * 2];
        dst1[c * 2] = src1[c * 2];
      }
    }

    _tile_loadd(3, acc_out + strip * 16, acc_stride_bytes);
    _tile_loadd(1, v_tile_0, 64);
    _tile_dpbf16ps(3, 0, 1);
    _tile_stored(3, acc_out + strip * 16, acc_stride_bytes);

    _tile_loadd(4, acc_out + (strip + 1) * 16, acc_stride_bytes);
    _tile_loadd(2, v_tile_1, 64);
    _tile_dpbf16ps(4, 0, 2);
    _tile_stored(4, acc_out + (strip + 1) * 16, acc_stride_bytes);
  }
}

inline void store_bf16_row_normalized(at::BFloat16* __restrict__ dst,
                                      const float* __restrict__ src,
                                      int64_t head_dim, float inv_sum) {
  const __m512 v_inv = _mm512_set1_ps(inv_sum);
  for (int64_t d = 0; d < head_dim; d += 32) {
    __m512 f0 = _mm512_mul_ps(_mm512_loadu_ps(src + d), v_inv);
    __m512 f1 = _mm512_mul_ps(_mm512_loadu_ps(src + d + 16), v_inv);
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

template <typename page_t>
void qsa_sparse_attention_cpu_impl(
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
  const int64_t base_work = num_tokens * num_kv_heads;
  const int64_t num_threads = std::max<int64_t>(1, at::get_num_threads());

  int64_t num_splits = 1;
  if (base_work < num_threads && block_topk >= 16) {
    const int64_t desired = (num_threads + base_work - 1) / base_work;
    const int64_t max_useful = std::max<int64_t>(1, block_topk / 8);
    num_splits = std::min<int64_t>({16, max_useful, desired});
  }

  at::Tensor partial_out_tensor;
  at::Tensor partial_lse_tensor;
  float* partial_out_ptr = nullptr;
  float* partial_lse_ptr = nullptr;
  if (num_splits > 1) {
    partial_out_tensor =
        at::empty({num_tokens, num_kv_heads, num_splits, group_size, head_dim},
                  at::TensorOptions().dtype(at::kFloat).device(at::kCPU));
    partial_lse_tensor =
        at::empty({num_tokens, num_kv_heads, num_splits, group_size},
                  at::TensorOptions().dtype(at::kFloat).device(at::kCPU));
    partial_out_ptr = partial_out_tensor.data_ptr<float>();
    partial_lse_ptr = partial_lse_tensor.data_ptr<float>();
  }

  const int64_t total_tasks = num_tokens * num_kv_heads * num_splits;
  const int64_t hd_tiles32 = head_dim / 32;
  const bool fast_block4 = (compress_ratio == 4);

  at::parallel_for(0, total_tasks, 1, [&](int64_t begin, int64_t end) {
    AmxTileGuard tile_guard;
    int32_t configured_m = -1;

    // Thread-local 64-byte aligned scratch buffers.
    const size_t q_buf_elems = static_cast<size_t>(hd_tiles32 * 16 * 32);
    const size_t k_tile_elems = static_cast<size_t>(head_dim / 2 * 16);
    const size_t acc_elems = static_cast<size_t>(16 * head_dim);
    std::vector<at::BFloat16> q_buf_vec(q_buf_elems + 32);
    std::vector<int32_t> k_tile_0_vec(k_tile_elems + 16);
    std::vector<int32_t> k_tile_1_vec(k_tile_elems + 16);
    std::vector<float> acc_out_vec(acc_elems + 16);

    auto align64 = [](auto* p) {
      uintptr_t addr = reinterpret_cast<uintptr_t>(p);
      uintptr_t aligned = (addr + 63u) & ~static_cast<uintptr_t>(63u);
      return reinterpret_cast<decltype(p)>(aligned);
    };
    at::BFloat16* q_buf = align64(q_buf_vec.data());
    int32_t* k_tile_0 = align64(k_tile_0_vec.data());
    int32_t* k_tile_1 = align64(k_tile_1_vec.data());
    float* acc_out = align64(acc_out_vec.data());

    alignas(64) float logits_buf[16 * 32];
    alignas(64) at::BFloat16 p_bf16[16 * 32];
    alignas(64) at::BFloat16 v_tile_0[16 * 32];
    alignas(64) at::BFloat16 v_tile_1[16 * 32];
    alignas(64) float running_max[16];
    alignas(64) float running_sum[16];

    BlockLoc block_batch[8];
    BlockLoc tok_batch[32];

    for (int64_t task = begin; task < end; ++task) {
      const int64_t split_id = task % num_splits;
      const int64_t tmp = task / num_splits;
      const int64_t kv_head = tmp % num_kv_heads;
      const int64_t token = tmp / num_kv_heads;

      const int32_t req = row_req_ptr[token];
      const int64_t q_pos = row_qpos_ptr[token];
      const int64_t seq_len = row_seqlen_ptr[token];
      const int64_t complete_blocks =
          (req >= 0 && q_pos >= 0 && seq_len > 0)
              ? std::min<int64_t>({(q_pos + 1) / compress_ratio,
                                   seq_len / compress_ratio, block_topk})
              : 0;
      const int64_t blk_start = (split_id * complete_blocks) / num_splits;
      const int64_t blk_end = ((split_id + 1) * complete_blocks) / num_splits;
      const bool handle_tail = (split_id == num_splits - 1);

      const int32_t* bi_row = block_indices_ptr + token * bi_row_stride;
      const page_t* bt_row =
          req >= 0 ? (bt_ptr + static_cast<int64_t>(req) * bt_req_stride)
                   : nullptr;

      for (int64_t qh_start = 0; qh_start < group_size; qh_start += 16) {
        const int32_t m =
            static_cast<int32_t>(std::min<int64_t>(16, group_size - qh_start));
        if (m != configured_m) {
          configure_amx_tiles(m);
          configured_m = m;
        }

        // Pack Q chunk [m, head_dim] into hd_tiles32 tiles of [m, 32] BF16.
        const int64_t first_q_head = kv_head * group_size + qh_start;
        for (int32_t r = 0; r < m; ++r) {
          const at::BFloat16* q_src =
              q_ptr + token * q_row_stride + (first_q_head + r) * q_head_stride;
          for (int64_t kd = 0; kd < hd_tiles32; ++kd) {
            _mm512_storeu_si512(q_buf + kd * m * 32 + r * 32,
                                _mm512_loadu_si512(q_src + kd * 32));
          }
          running_max[r] = -std::numeric_limits<float>::infinity();
          running_sum[r] = 0.0f;
        }
        std::memset(acc_out, 0,
                    static_cast<size_t>(m * head_dim * sizeof(float)));

        if (req >= 0 && seq_len > 0) {
          if (fast_block4) {
            int32_t n_blk = 0;
            for (int64_t j = blk_start; j < blk_end; ++j) {
              const int32_t blk = bi_row[j];
              if (blk < 0) {
                continue;
              }
              const int64_t logical_tok0 = static_cast<int64_t>(blk) * 4;
              if (logical_tok0 + 3 >= seq_len) {
                continue;
              }
              const int64_t lpage = logical_tok0 / block_size;
              if (lpage >= max_pages) {
                continue;
              }
              const int64_t ppage = static_cast<int64_t>(bt_row[lpage]);
              if (ppage < 0 || ppage >= num_cache_blocks) {
                continue;
              }
              block_batch[n_blk++] = {
                  static_cast<int32_t>(ppage),
                  static_cast<int32_t>(logical_tok0 % block_size)};
              if (n_blk == 8) {
                run_block4_tile(m, 8, head_dim, block_size, kc_block_stride,
                                kc_head_stride, vc_block_stride, vc_head_stride,
                                kv_head, scale, q_buf, kc_ptr, vc_ptr,
                                block_batch, k_tile_0, k_tile_1, logits_buf,
                                p_bf16, v_tile_0, v_tile_1, running_max,
                                running_sum, acc_out);
                n_blk = 0;
              }
            }
            if (n_blk > 0) {
              run_block4_tile(m, n_blk, head_dim, block_size, kc_block_stride,
                              kc_head_stride, vc_block_stride, vc_head_stride,
                              kv_head, scale, q_buf, kc_ptr, vc_ptr,
                              block_batch, k_tile_0, k_tile_1, logits_buf,
                              p_bf16, v_tile_0, v_tile_1, running_max,
                              running_sum, acc_out);
            }
          } else {
            int32_t n_tok = 0;
            for (int64_t j = blk_start; j < blk_end; ++j) {
              const int32_t blk = bi_row[j];
              if (blk < 0) {
                continue;
              }
              for (int64_t o = 0; o < compress_ratio; ++o) {
                const int64_t lt =
                    static_cast<int64_t>(blk) * compress_ratio + o;
                if (lt < 0 || lt >= seq_len) {
                  continue;
                }
                const int64_t lpage = lt / block_size;
                if (lpage >= max_pages) {
                  continue;
                }
                const int64_t ppage = static_cast<int64_t>(bt_row[lpage]);
                if (ppage < 0 || ppage >= num_cache_blocks) {
                  continue;
                }
                tok_batch[n_tok++] = {static_cast<int32_t>(ppage),
                                      static_cast<int32_t>(lt % block_size)};
                if (n_tok == 32) {
                  run_token_tile(m, 32, head_dim, block_size, kc_block_stride,
                                 kc_head_stride, vc_block_stride,
                                 vc_head_stride, kv_head, scale, q_buf, kc_ptr,
                                 vc_ptr, tok_batch, k_tile_0, k_tile_1,
                                 logits_buf, p_bf16, v_tile_0, v_tile_1,
                                 running_max, running_sum, acc_out);
                  n_tok = 0;
                }
              }
            }
            if (n_tok > 0) {
              run_token_tile(m, n_tok, head_dim, block_size, kc_block_stride,
                             kc_head_stride, vc_block_stride, vc_head_stride,
                             kv_head, scale, q_buf, kc_ptr, vc_ptr, tok_batch,
                             k_tile_0, k_tile_1, logits_buf, p_bf16, v_tile_0,
                             v_tile_1, running_max, running_sum, acc_out);
            }
          }

          if (handle_tail && q_pos >= 0) {
            const int64_t tail_start =
                ((q_pos + 1) / compress_ratio) * compress_ratio;
            const int64_t tail_count =
                std::min<int64_t>((q_pos + 1) - tail_start, compress_ratio - 1);
            int32_t n_tail = 0;
            for (int64_t t = 0; t < tail_count; ++t) {
              const int64_t lt = tail_start + t;
              if (lt < 0 || lt >= seq_len) {
                continue;
              }
              const int64_t lpage = lt / block_size;
              if (lpage >= max_pages) {
                continue;
              }
              const int64_t ppage = static_cast<int64_t>(bt_row[lpage]);
              if (ppage < 0 || ppage >= num_cache_blocks) {
                continue;
              }
              tok_batch[n_tail++] = {static_cast<int32_t>(ppage),
                                     static_cast<int32_t>(lt % block_size)};
            }
            if (n_tail > 0) {
              run_token_tile(m, n_tail, head_dim, block_size, kc_block_stride,
                             kc_head_stride, vc_block_stride, vc_head_stride,
                             kv_head, scale, q_buf, kc_ptr, vc_ptr, tok_batch,
                             k_tile_0, k_tile_1, logits_buf, p_bf16, v_tile_0,
                             v_tile_1, running_max, running_sum, acc_out);
            }
          }
        }

        if (num_splits == 1) {
          for (int32_t r = 0; r < m; ++r) {
            at::BFloat16* out_r = out_ptr + token * out_row_stride +
                                  (first_q_head + r) * out_head_stride;
            if (running_sum[r] > 0.0f) {
              store_bf16_row_normalized(out_r, acc_out + r * head_dim, head_dim,
                                        1.0f / running_sum[r]);
            } else {
              std::memset(out_r, 0,
                          static_cast<size_t>(head_dim * sizeof(at::BFloat16)));
            }
          }
        } else {
          const int64_t split_base =
              ((token * num_kv_heads + kv_head) * num_splits + split_id) *
                  group_size +
              qh_start;
          for (int32_t r = 0; r < m; ++r) {
            float* p_out_r = partial_out_ptr + (split_base + r) * head_dim;
            if (running_sum[r] > 0.0f) {
              partial_lse_ptr[split_base + r] =
                  running_max[r] + std::log(running_sum[r]);
              store_fp32_row_normalized(p_out_r, acc_out + r * head_dim,
                                        head_dim, 1.0f / running_sum[r]);
            } else {
              partial_lse_ptr[split_base + r] =
                  -std::numeric_limits<float>::infinity();
            }
          }
        }
      }
    }
  });

  if (num_splits > 1) {
    at::parallel_for(
        0, num_tokens * num_kv_heads, 1, [&](int64_t begin, int64_t end) {
          std::vector<float> merged_vec(static_cast<size_t>(head_dim));
          float* merged = merged_vec.data();
          for (int64_t idx = begin; idx < end; ++idx) {
            const int64_t token = idx / num_kv_heads;
            const int64_t kv_head = idx % num_kv_heads;
            const int64_t kv_base = idx * num_splits * group_size;

            for (int64_t r = 0; r < group_size; ++r) {
              float max_lse = -std::numeric_limits<float>::infinity();
              for (int64_t s = 0; s < num_splits; ++s) {
                max_lse = std::max(
                    max_lse, partial_lse_ptr[kv_base + s * group_size + r]);
              }
              at::BFloat16* out_r =
                  out_ptr + token * out_row_stride +
                  (kv_head * group_size + r) * out_head_stride;
              if (!std::isfinite(max_lse)) {
                std::memset(
                    out_r, 0,
                    static_cast<size_t>(head_dim * sizeof(at::BFloat16)));
                continue;
              }
              std::memset(merged, 0,
                          static_cast<size_t>(head_dim * sizeof(float)));
              float weight_sum = 0.0f;
              for (int64_t s = 0; s < num_splits; ++s) {
                const float lse = partial_lse_ptr[kv_base + s * group_size + r];
                if (!std::isfinite(lse)) {
                  continue;
                }
                const float w = std::exp(lse - max_lse);
                weight_sum += w;
                const __m512 vw = _mm512_set1_ps(w);
                const float* src =
                    partial_out_ptr + (kv_base + s * group_size + r) * head_dim;
                for (int64_t d = 0; d < head_dim; d += 16) {
                  __m512 acc = _mm512_fmadd_ps(_mm512_loadu_ps(src + d), vw,
                                               _mm512_loadu_ps(merged + d));
                  _mm512_storeu_ps(merged + d, acc);
                }
              }
              if (weight_sum > 0.0f) {
                store_bf16_row_normalized(out_r, merged, head_dim,
                                          1.0f / weight_sum);
              } else {
                std::memset(
                    out_r, 0,
                    static_cast<size_t>(head_dim * sizeof(at::BFloat16)));
              }
            }
          }
        });
  }
}

}  // namespace

void qsa_sparse_attention_cpu(
    const at::Tensor& query, const at::Tensor& key_cache,
    const at::Tensor& value_cache, const at::Tensor& block_indices,
    const at::Tensor& block_table, const at::Tensor& token_to_req,
    const at::Tensor& query_positions, const at::Tensor& seq_lens,
    int64_t compress_ratio, double scale, at::Tensor& output) {
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(query);
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(key_cache);
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(value_cache);
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(block_indices);
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(block_table);
  CHECK_INPUT(token_to_req);
  CHECK_INPUT(query_positions);
  CHECK_INPUT(seq_lens);
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(output);

  TORCH_CHECK(query.dim() == 3 && query.scalar_type() == at::kBFloat16,
              "qsa_sparse_attention_cpu: query must be 3D bfloat16");
  TORCH_CHECK(key_cache.dim() == 4 && key_cache.scalar_type() == at::kBFloat16,
              "qsa_sparse_attention_cpu: key_cache must be 4D bfloat16");
  TORCH_CHECK(value_cache.sizes() == key_cache.sizes() &&
                  value_cache.scalar_type() == at::kBFloat16,
              "qsa_sparse_attention_cpu: value_cache must match key_cache");
  TORCH_CHECK(
      output.sizes() == query.sizes() && output.scalar_type() == at::kBFloat16,
      "qsa_sparse_attention_cpu: output must match query");

  const int64_t num_tokens = query.size(0);
  const int64_t num_heads = query.size(1);
  const int64_t head_dim = query.size(2);
  const int64_t num_cache_blocks = key_cache.size(0);
  const int64_t num_kv_heads = key_cache.size(1);
  const int64_t block_size = key_cache.size(2);
  const int64_t num_reqs = block_table.size(0);
  const int64_t max_pages = block_table.size(1);

  TORCH_CHECK(key_cache.size(3) == head_dim,
              "qsa_sparse_attention_cpu: head_dim mismatch");
  TORCH_CHECK(
      key_cache.stride(2) == head_dim && value_cache.stride(2) == head_dim,
      "qsa_sparse_attention_cpu: cache blocks must be contiguous along "
      "block_size x head_dim");
  TORCH_CHECK(head_dim > 0 && head_dim % 32 == 0,
              "qsa_sparse_attention_cpu: head_dim must be a positive multiple "
              "of 32");
  TORCH_CHECK(block_size > 0 && block_size % 32 == 0,
              "qsa_sparse_attention_cpu: block_size must be a positive "
              "multiple of 32");
  TORCH_CHECK(num_kv_heads > 0 && num_heads % num_kv_heads == 0,
              "qsa_sparse_attention_cpu: num_heads must be divisible by "
              "num_kv_heads");
  TORCH_CHECK(block_indices.dim() == 2 &&
                  block_indices.scalar_type() == at::kInt &&
                  block_indices.size(0) == num_tokens,
              "qsa_sparse_attention_cpu: block_indices must be 2D int32 "
              "[num_tokens, block_topk]");
  TORCH_CHECK(block_table.dim() == 2,
              "qsa_sparse_attention_cpu: block_table must be 2D");
  TORCH_CHECK(token_to_req.dim() == 1 && token_to_req.size(0) == num_tokens,
              "qsa_sparse_attention_cpu: token_to_req must match num_tokens");
  TORCH_CHECK(
      query_positions.dim() == 1 && query_positions.size(0) == num_tokens,
      "qsa_sparse_attention_cpu: query_positions must match num_tokens");
  TORCH_CHECK(seq_lens.dim() == 1 && seq_lens.size(0) == num_reqs,
              "qsa_sparse_attention_cpu: seq_lens must match block_table rows");
  TORCH_CHECK(compress_ratio > 0,
              "qsa_sparse_attention_cpu: compress_ratio must be positive");

  if (num_tokens == 0) {
    return;
  }

  auto check_idx = [](const at::Tensor& t, const char* name) {
    TORCH_CHECK(t.scalar_type() == at::kInt || t.scalar_type() == at::kLong,
                "qsa_sparse_attention_cpu: ", name, " must be int32 or int64");
    return t.scalar_type() == at::kLong;
  };
  const bool req_i64 = check_idx(token_to_req, "token_to_req");
  const bool pos_i64 = check_idx(query_positions, "query_positions");
  const bool seq_i64 = check_idx(seq_lens, "seq_lens");

  std::vector<int32_t> row_req(num_tokens);
  std::vector<int64_t> row_qpos(num_tokens);
  std::vector<int64_t> row_seqlen(num_tokens);
  const void* req_void = token_to_req.const_data_ptr();
  const void* pos_void = query_positions.const_data_ptr();
  const void* seq_void = seq_lens.const_data_ptr();

  for (int64_t t = 0; t < num_tokens; ++t) {
    const int64_t r = read_idx(req_void, req_i64, t);
    if (r < 0 || r >= num_reqs) {
      row_req[t] = -1;
      row_qpos[t] = -1;
      row_seqlen[t] = 0;
    } else {
      row_req[t] = static_cast<int32_t>(r);
      row_qpos[t] = read_idx(pos_void, pos_i64, t);
      row_seqlen[t] = read_idx(seq_void, seq_i64, r);
    }
  }

  const auto* q_ptr = query.const_data_ptr<at::BFloat16>();
  const auto* kc_ptr = key_cache.const_data_ptr<at::BFloat16>();
  const auto* vc_ptr = value_cache.const_data_ptr<at::BFloat16>();
  const auto* bi_ptr = block_indices.const_data_ptr<int32_t>();
  auto* out_ptr = output.data_ptr<at::BFloat16>();
  const float scale_f = static_cast<float>(scale);

  if (block_table.scalar_type() == at::kInt) {
    qsa_sparse_attention_cpu_impl<int32_t>(
        q_ptr, query.stride(0), query.stride(1), kc_ptr, key_cache.stride(0),
        key_cache.stride(1), vc_ptr, value_cache.stride(0),
        value_cache.stride(1), bi_ptr, block_indices.stride(0),
        block_table.const_data_ptr<int32_t>(), block_table.stride(0),
        row_req.data(), row_qpos.data(), row_seqlen.data(), out_ptr,
        output.stride(0), output.stride(1), num_tokens, num_heads, num_kv_heads,
        head_dim, num_cache_blocks, block_size, max_pages,
        block_indices.size(1), compress_ratio, scale_f);
  } else if (block_table.scalar_type() == at::kLong) {
    qsa_sparse_attention_cpu_impl<int64_t>(
        q_ptr, query.stride(0), query.stride(1), kc_ptr, key_cache.stride(0),
        key_cache.stride(1), vc_ptr, value_cache.stride(0),
        value_cache.stride(1), bi_ptr, block_indices.stride(0),
        block_table.const_data_ptr<int64_t>(), block_table.stride(0),
        row_req.data(), row_qpos.data(), row_seqlen.data(), out_ptr,
        output.stride(0), output.stride(1), num_tokens, num_heads, num_kv_heads,
        head_dim, num_cache_blocks, block_size, max_pages,
        block_indices.size(1), compress_ratio, scale_f);
  } else {
    TORCH_CHECK(false,
                "qsa_sparse_attention_cpu: block_table must be int32 or int64");
  }
}
