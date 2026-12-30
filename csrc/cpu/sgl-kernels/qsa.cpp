// vLLM-native AVX-512 + AMX-BF16 / AMX-FP8 QSA kernels for Qwen4Exp:
// sparse GQA (reads CPU_ATTN's AMX VNNI2 / AMX_FP8 VNNI4 cache layout),
// cache row store, and streaming group compression.

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

#include <ATen/cpu/Utils.h>

#include "common.h"
#include "cpu/cpu_attn_fp8.hpp"
#include "cpu/micro_gemm/cpu_micro_gemm_amx.hpp"
#include "vec.h"

#if !defined(CPU_CAPABILITY_AVX512)
static_assert(false,
              "qsa.cpp is only ever compiled into the "
              "AVX512+AMX-flagged _C target (see cmake/cpu_extension.cmake's "
              "VLLM_EXT_SRC_SGL) and relies on that unconditionally -- "
              "CPU_CAPABILITY_AVX512 must be defined here.");
#endif

namespace {

using cpu_micro_gemm::amx::__tilecfg;
using cpu_micro_gemm::amx::amx_fp8_ready;

struct AmxTileGuard {
  ~AmxTileGuard() { _tile_release(); }
};

inline void configure_amx_tiles(int32_t m_rows) {
  alignas(64) __tilecfg cfg;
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

inline bool check_idx_tensor(const at::Tensor& t, const char* op,
                             const char* name) {
  TORCH_CHECK(t.scalar_type() == at::kInt || t.scalar_type() == at::kLong, op,
              ": ", name, " must be int32 or int64");
  return t.scalar_type() == at::kLong;
}

struct BlockLoc {
  int32_t phys_page;
  int32_t block_offset;
};

enum class QsaKvDtype { kBf16 = 0, kFp8E4M3 = 1, kFp8E5M2 = 2 };

enum class QsaIsa { kAmx = 0, kAmxFp8 = 1 };

inline QsaKvDtype parse_qsa_kv_dtype(const std::string& kv_cache_dtype) {
  if (kv_cache_dtype == "auto" || kv_cache_dtype == "bfloat16") {
    return QsaKvDtype::kBf16;
  }
  if (kv_cache_dtype == "fp8" || kv_cache_dtype == "fp8_e4m3") {
    return QsaKvDtype::kFp8E4M3;
  }
  if (kv_cache_dtype == "fp8_e5m2") {
    return QsaKvDtype::kFp8E5M2;
  }
  TORCH_CHECK(false, "qsa_sparse_attention_cpu: unsupported kv_cache_dtype '",
              kv_cache_dtype, "'");
}

inline QsaIsa parse_qsa_isa(const std::string& isa) {
  if (isa == "amx") {
    return QsaIsa::kAmx;
  }
  if (isa == "amx_fp8") {
    return QsaIsa::kAmxFp8;
  }
  TORCH_CHECK(false, "qsa_sparse_attention_cpu: unsupported isa '", isa, "'");
}

template <QsaKvDtype kv_dtype>
using QsaFp8T = std::conditional_t<kv_dtype == QsaKvDtype::kFp8E4M3,
                                   c10::Float8_e4m3fn, c10::Float8_e5m2>;

template <QsaKvDtype kv_dtype>
constexpr float kv_dequant_scale() {
  if constexpr (kv_dtype == QsaKvDtype::kFp8E4M3) {
    return 0x1.0p-8f;
  } else if constexpr (kv_dtype == QsaKvDtype::kFp8E5M2) {
    return 0x1.0p-16f;
  } else {
    return 1.0f;
  }
}

template <QsaKvDtype kv_dtype>
constexpr float fp8_max_value() {
  static_assert(kv_dtype != QsaKvDtype::kBf16);
  return kv_dtype == QsaKvDtype::kFp8E4M3 ? 448.0f : 57344.0f;
}

template <QsaKvDtype kv_dtype>
constexpr int fp8_mantissa_bits() {
  static_assert(kv_dtype != QsaKvDtype::kBf16);
  return kv_dtype == QsaKvDtype::kFp8E4M3 ? 3 : 2;
}

struct QsaSparseParams {
  const at::BFloat16* q_ptr;
  int64_t q_row_stride;
  int64_t q_head_stride;
  const void* kc_ptr;
  int64_t kc_block_stride;
  int64_t kc_head_stride;
  const void* vc_ptr;
  int64_t vc_block_stride;
  int64_t vc_head_stride;
  const int32_t* block_indices_ptr;
  int64_t bi_row_stride;
  const void* bt_ptr;
  int64_t bt_req_stride;
  const int32_t* row_req_ptr;
  const int64_t* row_qpos_ptr;
  const int64_t* row_seqlen_ptr;
  at::BFloat16* out_ptr;
  int64_t out_row_stride;
  int64_t out_head_stride;
  int64_t num_tokens;
  int64_t num_heads;
  int64_t num_kv_heads;
  int64_t head_dim;
  int64_t num_cache_blocks;
  int64_t block_size;
  int64_t max_pages;
  int64_t block_topk;
  int64_t compress_ratio;
  float scale;
  float k_scale;
  float v_scale;
};

template <QsaKvDtype kv_dtype>
using KvStorageT =
    std::conditional_t<kv_dtype == QsaKvDtype::kBf16, at::BFloat16, uint8_t>;

// Matches BF16Vec32 FP8->BF16 bit-unpacking in cpu_types_x86.hpp (flushes
// subnormals to zero; output is scaled by 2^8 for E4M3 or 2^16 for E5M2).
template <QsaKvDtype kv_dtype>
inline __m512i decode_fp8_to_bf16_32(__m256i b8) {
  __m512i b16 = _mm512_cvtepi8_epi16(b8);
  if constexpr (kv_dtype == QsaKvDtype::kFp8E4M3) {
    const __mmask32 normal =
        _mm512_test_epi16_mask(b16, _mm512_set1_epi16(0x78));
    b16 = _mm512_ternarylogic_epi32(b16, _mm512_set1_epi16(0x087f),
                                    _mm512_set1_epi16(0x0400), 0xea);
    return _mm512_maskz_slli_epi16(normal, b16, 4);
  } else {
    const __mmask32 normal =
        _mm512_test_epi16_mask(b16, _mm512_set1_epi16(0x7c));
    b16 = _mm512_ternarylogic_epi32(b16, _mm512_set1_epi16(0x047f),
                                    _mm512_set1_epi16(0x0200), 0xea);
    return _mm512_maskz_slli_epi16(normal, b16, 5);
  }
}

template <QsaKvDtype kv_dtype>
inline void decode_fp8_to_bf16_row(at::BFloat16* __restrict__ dst,
                                   const uint8_t* __restrict__ src) {
  _mm512_storeu_si512(dst, decode_fp8_to_bf16_32<kv_dtype>(_mm256_loadu_si256(
                               reinterpret_cast<const __m256i*>(src))));
}

inline int64_t load_i64_unaligned(const uint8_t* ptr) {
  int64_t v;
  std::memcpy(&v, ptr, sizeof(v));
  return v;
}

constexpr float kLog2E = 1.4426950408889634f;

// Minimax degree-5 approximation of 2^y on [-125, 127.99], masking y < -125 to
// exact 0.0f to avoid subnormal FP assists while propagating NaN.
inline __m512 fast_exp2_deg5_avx512(__m512 y_in) {
  const __m512 c5 = _mm512_set1_ps(1.3264656087e-03f);
  const __m512 c4 = _mm512_set1_ps(9.6714951362e-03f);
  const __m512 c3 = _mm512_set1_ps(5.5507337567e-02f);
  const __m512 c2 = _mm512_set1_ps(2.4022242361e-01f);
  const __m512 c1 = _mm512_set1_ps(6.9314697771e-01f);
  const __m512 one = _mm512_set1_ps(1.0f);
  const __m512 y_min = _mm512_set1_ps(-125.0f);
  const __m512 y_max = _mm512_set1_ps(127.99f);
  const __mmask16 not_lt_min = _mm512_cmp_ps_mask(y_in, y_min, _CMP_NLT_UQ);
  const __m512 y = _mm512_max_ps(y_min, _mm512_min_ps(y_max, y_in));
  const __m512 n =
      _mm512_roundscale_ps(y, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const __m512 f = _mm512_sub_ps(y, n);
  __m512 p = _mm512_fmadd_ps(f, c5, c4);
  p = _mm512_fmadd_ps(f, p, c3);
  p = _mm512_fmadd_ps(f, p, c2);
  p = _mm512_fmadd_ps(f, p, c1);
  p = _mm512_fmadd_ps(f, p, one);
  return _mm512_maskz_scalef_ps(not_lt_min, p, n);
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
  const __m512 v_neg_inf =
      _mm512_set1_ps(-std::numeric_limits<float>::infinity());
  const __m512 v_zero = _mm512_setzero_ps();
  const __m512 v_scale = _mm512_set1_ps(scale);
  const __m512 v_scale_log2e = _mm512_set1_ps(scale * kLog2E);
  const bool deferred_scale = scale > 0.0f;

  const uint32_t mask_all =
      n_tokens >= 32 ? 0xFFFFFFFFu : ((1u << n_tokens) - 1u);
  const __mmask16 mask0 = static_cast<__mmask16>(mask_all & 0xFFFFu);
  const __mmask16 mask1 = static_cast<__mmask16>((mask_all >> 16) & 0xFFFFu);

  for (int32_t r = 0; r < m; ++r) {
    const float* row_logits = logits_buf + r * 32;
    const __m512 raw0 = _mm512_load_ps(row_logits);
    const __m512 raw1 = mask1 ? _mm512_load_ps(row_logits + 16) : v_neg_inf;

    float tile_max;
    if (deferred_scale) {
      const __m512 m0 =
          mask0 == 0xFFFFu ? raw0 : _mm512_mask_mov_ps(v_neg_inf, mask0, raw0);
      const __m512 m1 = !mask1 ? v_neg_inf
                        : mask1 == 0xFFFFu
                            ? raw1
                            : _mm512_mask_mov_ps(v_neg_inf, mask1, raw1);
      tile_max = _mm512_reduce_max_ps(_mm512_max_ps(m0, m1)) * scale;
    } else {
      const __m512 l0 = _mm512_mask_mul_ps(v_neg_inf, mask0, raw0, v_scale);
      const __m512 l1 =
          mask1 ? _mm512_mask_mul_ps(v_neg_inf, mask1, raw1, v_scale)
                : v_neg_inf;
      tile_max = _mm512_reduce_max_ps(_mm512_max_ps(l0, l1));
    }

    const float prev_max = running_max[r];
    const float prev_sum = running_sum[r];
    float new_max = prev_sum > 0.0f ? std::max(prev_max, tile_max) : tile_max;
    if (prev_sum > 0.0f) {
      const float rescale_diff = prev_max - new_max;
      if (rescale_diff < -8.0f) {
        const float alpha = std::exp(rescale_diff);
        running_sum[r] = prev_sum * alpha;
        const __m512 v_alpha = _mm512_set1_ps(alpha);
        float* out_r = acc_out + r * head_dim;
        for (int64_t d = 0; d < head_dim; d += 16) {
          _mm512_storeu_ps(out_r + d,
                           _mm512_mul_ps(_mm512_loadu_ps(out_r + d), v_alpha));
        }
      } else {
        new_max = prev_max;
      }
    }

    const __m512 v_neg_max_log2e = _mm512_set1_ps(-new_max * kLog2E);
    const __m512 p0 =
        _mm512_maskz_mov_ps(mask0, fast_exp2_deg5_avx512(_mm512_fmadd_ps(
                                       raw0, v_scale_log2e, v_neg_max_log2e)));
    const __m512 p1 =
        mask1 ? _mm512_maskz_mov_ps(mask1,
                                    fast_exp2_deg5_avx512(_mm512_fmadd_ps(
                                        raw1, v_scale_log2e, v_neg_max_log2e)))
              : v_zero;

    running_max[r] = new_max;
    running_sum[r] += _mm512_reduce_add_ps(_mm512_add_ps(p0, p1));

    const __m512bh p_packed = _mm512_cvtne2ps_pbh(p1, p0);
    _mm512_store_si512(p_bf16 + r * 32, (__m512i)p_packed);
  }
}

inline void gather_k_half_tile(const int32_t* const* k_ptrs, int32_t n_blk,
                               int64_t hd_pairs, int32_t* __restrict__ k_tile) {
  if (n_blk == 4) {
    const int32_t* p0 = k_ptrs[0];
    const int32_t* p1 = k_ptrs[1];
    const int32_t* p2 = k_ptrs[2];
    const int32_t* p3 = k_ptrs[3];
    for (int64_t j = 0; j < hd_pairs; ++j) {
      int32_t* dst = k_tile + j * 16;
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
    const __m128i zero128 = _mm_setzero_si128();
    for (int64_t j = 0; j < hd_pairs; ++j) {
      int32_t* dst = k_tile + j * 16;
      const int64_t j16 = j * 16;
      for (int32_t bi = 0; bi < n_blk; ++bi) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + bi * 4),
                         _mm_loadu_si128(reinterpret_cast<const __m128i*>(
                             k_ptrs[bi] + j16)));
      }
      for (int32_t bi = n_blk; bi < 4; ++bi) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + bi * 4), zero128);
      }
    }
  }
}

template <QsaKvDtype kv_dtype>
inline void gather_k_half_tile_fp8(const uint8_t* const* k_ptrs, int32_t n_blk,
                                   int64_t hd_pairs,
                                   int32_t* __restrict__ k_tile) {
  if (n_blk == 4) {
    const uint8_t* p0 = k_ptrs[0];
    const uint8_t* p1 = k_ptrs[1];
    const uint8_t* p2 = k_ptrs[2];
    const uint8_t* p3 = k_ptrs[3];
    for (int64_t j = 0; j < hd_pairs; ++j) {
      const int64_t j32 = j * 32;
      __m256i packed = _mm256_set_epi64x(
          load_i64_unaligned(p3 + j32), load_i64_unaligned(p2 + j32),
          load_i64_unaligned(p1 + j32), load_i64_unaligned(p0 + j32));
      _mm512_storeu_si512(k_tile + j * 16,
                          decode_fp8_to_bf16_32<kv_dtype>(packed));
    }
  } else {
    for (int64_t j = 0; j < hd_pairs; ++j) {
      const int64_t j32 = j * 32;
      int64_t v0 = load_i64_unaligned(k_ptrs[0] + j32);
      int64_t v1 = n_blk > 1 ? load_i64_unaligned(k_ptrs[1] + j32) : 0;
      int64_t v2 = n_blk > 2 ? load_i64_unaligned(k_ptrs[2] + j32) : 0;
      __m256i packed = _mm256_set_epi64x(0, v2, v1, v0);
      _mm512_storeu_si512(k_tile + j * 16,
                          decode_fp8_to_bf16_32<kv_dtype>(packed));
    }
  }
}

inline void amx_qk_and_softmax(
    int32_t m, int32_t n_valid, int64_t head_dim, bool has_right, float scale,
    const at::BFloat16* __restrict__ q_buf,
    const int32_t* __restrict__ k_tile_0, const int32_t* __restrict__ k_tile_1,
    float* __restrict__ logits_buf, float* __restrict__ running_max,
    float* __restrict__ running_sum, float* __restrict__ acc_out,
    at::BFloat16* __restrict__ p_bf16) {
  const int64_t hd_tiles32 = head_dim / 32;
  _tile_zero(3);
  if (has_right) {
    _tile_zero(4);
    for (int64_t kd = 0; kd < hd_tiles32; ++kd) {
      _tile_loadd(0, const_cast<at::BFloat16*>(q_buf + kd * m * 32), 64);
      _tile_loadd(1, const_cast<int32_t*>(k_tile_0 + kd * 256), 64);
      _tile_dpbf16ps(3, 0, 1);
      _tile_loadd(2, const_cast<int32_t*>(k_tile_1 + kd * 256), 64);
      _tile_dpbf16ps(4, 0, 2);
    }
    _tile_stored(3, logits_buf, 32 * sizeof(float));
    _tile_stored(4, logits_buf + 16, 32 * sizeof(float));
  } else {
    for (int64_t kd = 0; kd < hd_tiles32; ++kd) {
      _tile_loadd(0, const_cast<at::BFloat16*>(q_buf + kd * m * 32), 64);
      _tile_loadd(1, const_cast<int32_t*>(k_tile_0 + kd * 256), 64);
      _tile_dpbf16ps(3, 0, 1);
    }
    _tile_stored(3, logits_buf, 32 * sizeof(float));
  }
  online_softmax_and_pack_p(m, n_valid, head_dim, scale, logits_buf,
                            running_max, running_sum, acc_out, p_bf16);
}

inline void amx_pv_pair_accum(float* __restrict__ acc_out, int64_t strip,
                              int64_t acc_stride_bytes,
                              const at::BFloat16* __restrict__ v_tile_0,
                              const at::BFloat16* __restrict__ v_tile_1) {
  _tile_loadd(3, acc_out + strip * 16, acc_stride_bytes);
  _tile_loadd(1, const_cast<at::BFloat16*>(v_tile_0), 64);
  _tile_dpbf16ps(3, 0, 1);
  _tile_stored(3, acc_out + strip * 16, acc_stride_bytes);

  _tile_loadd(4, acc_out + (strip + 1) * 16, acc_stride_bytes);
  _tile_loadd(2, const_cast<at::BFloat16*>(v_tile_1), 64);
  _tile_dpbf16ps(4, 0, 2);
  _tile_stored(4, acc_out + (strip + 1) * 16, acc_stride_bytes);
}

// Run one tile of `n_blocks` (1..8) 4-token aligned compressed blocks.
template <QsaKvDtype kv_dtype>
inline void run_block4_tile(
    int32_t m, int32_t n_blocks, int64_t head_dim, int64_t block_size,
    int64_t kc_block_stride, int64_t kc_head_stride, int64_t vc_block_stride,
    int64_t vc_head_stride, int64_t kv_head, float scale,
    const at::BFloat16* __restrict__ q_buf,
    const KvStorageT<kv_dtype>* __restrict__ kc,
    const KvStorageT<kv_dtype>* __restrict__ vc,
    const BlockLoc* __restrict__ locs, int32_t* __restrict__ k_tile_0,
    int32_t* __restrict__ k_tile_1, float* __restrict__ logits_buf,
    at::BFloat16* __restrict__ p_bf16, at::BFloat16* __restrict__ v_tile_0,
    at::BFloat16* __restrict__ v_tile_1, float* __restrict__ running_max,
    float* __restrict__ running_sum, float* __restrict__ acc_out) {
  const int64_t hd_pairs = head_dim / 2;
  const bool has_right = n_blocks > 4;
  const KvStorageT<kv_dtype>* v_ptrs[8];
  for (int32_t bi = 0; bi < n_blocks; ++bi) {
    const int64_t page = locs[bi].phys_page;
    const int64_t off = locs[bi].block_offset;
    v_ptrs[bi] = vc + page * vc_block_stride + kv_head * vc_head_stride +
                 (off >> 1) * 32;
  }

  if constexpr (kv_dtype == QsaKvDtype::kBf16) {
    const int64_t k_group_i32_stride = 16 * hd_pairs;
    const int32_t* k_ptrs[8];
    for (int32_t bi = 0; bi < n_blocks; ++bi) {
      const int64_t page = locs[bi].phys_page;
      const int64_t off = locs[bi].block_offset;
      k_ptrs[bi] = reinterpret_cast<const int32_t*>(
                       kc + page * kc_block_stride + kv_head * kc_head_stride) +
                   (off >> 4) * k_group_i32_stride + (off & 15);
    }
    gather_k_half_tile(k_ptrs, std::min<int32_t>(n_blocks, 4), hd_pairs,
                       k_tile_0);
    if (has_right) {
      gather_k_half_tile(k_ptrs + 4, n_blocks - 4, hd_pairs, k_tile_1);
    }
  } else {
    const int64_t k_group_byte_stride = 16 * head_dim;
    const uint8_t* k_ptrs[8];
    for (int32_t bi = 0; bi < n_blocks; ++bi) {
      const int64_t page = locs[bi].phys_page;
      const int64_t off = locs[bi].block_offset;
      k_ptrs[bi] = kc + page * kc_block_stride + kv_head * kc_head_stride +
                   (off >> 4) * k_group_byte_stride + (off & 15) * 2;
    }
    gather_k_half_tile_fp8<kv_dtype>(k_ptrs, std::min<int32_t>(n_blocks, 4),
                                     hd_pairs, k_tile_0);
    if (has_right) {
      gather_k_half_tile_fp8<kv_dtype>(k_ptrs + 4, n_blocks - 4, hd_pairs,
                                       k_tile_1);
    }
  }

  amx_qk_and_softmax(m, n_blocks * 4, head_dim, has_right, scale, q_buf,
                     k_tile_0, k_tile_1, logits_buf, running_max, running_sum,
                     acc_out, p_bf16);

  _tile_loadd(0, p_bf16, 64);
  const int64_t v_strip_stride = block_size * 16;
  const int64_t num_strips = head_dim / 16;
  const __m512i zero512 = _mm512_setzero_si512();
  const int64_t acc_stride_bytes = head_dim * sizeof(float);

  for (int64_t strip = 0; strip < num_strips; strip += 2) {
    const int64_t off0 = strip * v_strip_stride;
    const int64_t off1 = (strip + 1) * v_strip_stride;
    for (int32_t bi = 0; bi < n_blocks; ++bi) {
      const auto* src0 = v_ptrs[bi] + off0;
      const auto* src1 = v_ptrs[bi] + off1;
      if constexpr (kv_dtype == QsaKvDtype::kBf16) {
        _mm512_storeu_si512(v_tile_0 + (2 * bi) * 32, _mm512_loadu_si512(src0));
        _mm512_storeu_si512(v_tile_0 + (2 * bi + 1) * 32,
                            _mm512_loadu_si512(src0 + 32));
        _mm512_storeu_si512(v_tile_1 + (2 * bi) * 32, _mm512_loadu_si512(src1));
        _mm512_storeu_si512(v_tile_1 + (2 * bi + 1) * 32,
                            _mm512_loadu_si512(src1 + 32));
      } else {
        decode_fp8_to_bf16_row<kv_dtype>(v_tile_0 + (2 * bi) * 32, src0);
        decode_fp8_to_bf16_row<kv_dtype>(v_tile_0 + (2 * bi + 1) * 32,
                                         src0 + 32);
        decode_fp8_to_bf16_row<kv_dtype>(v_tile_1 + (2 * bi) * 32, src1);
        decode_fp8_to_bf16_row<kv_dtype>(v_tile_1 + (2 * bi + 1) * 32,
                                         src1 + 32);
      }
    }
    for (int32_t row = 2 * n_blocks; row < 16; ++row) {
      _mm512_storeu_si512(v_tile_0 + row * 32, zero512);
      _mm512_storeu_si512(v_tile_1 + row * 32, zero512);
    }
    amx_pv_pair_accum(acc_out, strip, acc_stride_bytes, v_tile_0, v_tile_1);
  }
}

// Run one tile of `n_tokens` (1..32) individual tokens (for causal open-group
// tail or non-4 compress_ratio).
template <QsaKvDtype kv_dtype>
inline void run_token_tile(
    int32_t m, int32_t n_tokens, int64_t head_dim, int64_t block_size,
    int64_t kc_block_stride, int64_t kc_head_stride, int64_t vc_block_stride,
    int64_t vc_head_stride, int64_t kv_head, float scale,
    const at::BFloat16* __restrict__ q_buf,
    const KvStorageT<kv_dtype>* __restrict__ kc,
    const KvStorageT<kv_dtype>* __restrict__ vc,
    const BlockLoc* __restrict__ tok_locs, int32_t* __restrict__ k_tile_0,
    int32_t* __restrict__ k_tile_1, float* __restrict__ logits_buf,
    at::BFloat16* __restrict__ p_bf16, at::BFloat16* __restrict__ v_tile_0,
    at::BFloat16* __restrict__ v_tile_1, float* __restrict__ running_max,
    float* __restrict__ running_sum, float* __restrict__ acc_out) {
  const int64_t hd_pairs = head_dim / 2;
  const bool has_right = n_tokens > 16;

  if constexpr (kv_dtype == QsaKvDtype::kBf16) {
    const int64_t k_group_i32_stride = 16 * hd_pairs;
    std::memset(k_tile_0, 0,
                static_cast<size_t>(hd_pairs * 16 * sizeof(int32_t)));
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
  } else {
    const int64_t k_group_byte_stride = 16 * head_dim;
    const uint8_t* k_srcs[32];
    for (int32_t t = 0; t < n_tokens; ++t) {
      const int64_t page = tok_locs[t].phys_page;
      const int64_t off = tok_locs[t].block_offset;
      k_srcs[t] = kc + page * kc_block_stride + kv_head * kc_head_stride +
                  (off >> 4) * k_group_byte_stride + (off & 15) * 2;
    }
    const int32_t n0 = std::min<int32_t>(n_tokens, 16);
    for (int64_t j = 0; j < hd_pairs; ++j) {
      const int64_t j32 = j * 32;
      alignas(32) uint16_t row0[16] = {};
      for (int32_t t = 0; t < n0; ++t) {
        std::memcpy(&row0[t], k_srcs[t] + j32, sizeof(uint16_t));
      }
      _mm512_storeu_si512(k_tile_0 + j * 16,
                          decode_fp8_to_bf16_32<kv_dtype>(_mm256_load_si256(
                              reinterpret_cast<const __m256i*>(row0))));
      if (has_right) {
        alignas(32) uint16_t row1[16] = {};
        for (int32_t t = 16; t < n_tokens; ++t) {
          std::memcpy(&row1[t - 16], k_srcs[t] + j32, sizeof(uint16_t));
        }
        _mm512_storeu_si512(k_tile_1 + j * 16,
                            decode_fp8_to_bf16_32<kv_dtype>(_mm256_load_si256(
                                reinterpret_cast<const __m256i*>(row1))));
      }
    }
  }

  amx_qk_and_softmax(m, n_tokens, head_dim, has_right, scale, q_buf, k_tile_0,
                     k_tile_1, logits_buf, running_max, running_sum, acc_out,
                     p_bf16);

  _tile_loadd(0, p_bf16, 64);
  const int64_t v_strip_stride = block_size * 16;
  const int64_t num_strips = head_dim / 16;
  const int64_t acc_stride_bytes = head_dim * sizeof(float);

  for (int64_t strip = 0; strip < num_strips; strip += 2) {
    const int64_t off0 = strip * v_strip_stride;
    const int64_t off1 = (strip + 1) * v_strip_stride;
    if constexpr (kv_dtype == QsaKvDtype::kBf16) {
      std::memset(v_tile_0, 0, 16 * 32 * sizeof(at::BFloat16));
      std::memset(v_tile_1, 0, 16 * 32 * sizeof(at::BFloat16));
      for (int32_t t = 0; t < n_tokens; ++t) {
        const int64_t page = tok_locs[t].phys_page;
        const int64_t off = tok_locs[t].block_offset;
        const at::BFloat16* v_base = vc + page * vc_block_stride +
                                     kv_head * vc_head_stride +
                                     (off >> 1) * 32 + (off & 1);
        const at::BFloat16* src0 = v_base + off0;
        const at::BFloat16* src1 = v_base + off1;
        at::BFloat16* dst0 = v_tile_0 + (t >> 1) * 32 + (t & 1);
        at::BFloat16* dst1 = v_tile_1 + (t >> 1) * 32 + (t & 1);
        for (int32_t c = 0; c < 16; ++c) {
          dst0[c * 2] = src0[c * 2];
          dst1[c * 2] = src1[c * 2];
        }
      }
    } else {
      alignas(32) uint8_t v_fp8_0[16 * 32];
      alignas(32) uint8_t v_fp8_1[16 * 32];
      const int32_t active_rows = (n_tokens + 1) / 2;
      std::memset(v_fp8_0, 0, static_cast<size_t>(active_rows * 32));
      std::memset(v_fp8_1, 0, static_cast<size_t>(active_rows * 32));
      for (int32_t t = 0; t < n_tokens; ++t) {
        const int64_t page = tok_locs[t].phys_page;
        const int64_t off = tok_locs[t].block_offset;
        const uint8_t* v_base = vc + page * vc_block_stride +
                                kv_head * vc_head_stride + (off >> 1) * 32 +
                                (off & 1);
        const uint8_t* src0 = v_base + off0;
        const uint8_t* src1 = v_base + off1;
        uint8_t* dst0 = v_fp8_0 + (t >> 1) * 32 + (t & 1);
        uint8_t* dst1 = v_fp8_1 + (t >> 1) * 32 + (t & 1);
        for (int32_t c = 0; c < 16; ++c) {
          dst0[c * 2] = src0[c * 2];
          dst1[c * 2] = src1[c * 2];
        }
      }
      for (int32_t row = 0; row < active_rows; ++row) {
        decode_fp8_to_bf16_row<kv_dtype>(v_tile_0 + row * 32,
                                         v_fp8_0 + row * 32);
        decode_fp8_to_bf16_row<kv_dtype>(v_tile_1 + row * 32,
                                         v_fp8_1 + row * 32);
      }
      const __m512i zero512 = _mm512_setzero_si512();
      for (int32_t row = active_rows; row < 16; ++row) {
        _mm512_storeu_si512(v_tile_0 + row * 32, zero512);
        _mm512_storeu_si512(v_tile_1 + row * 32, zero512);
      }
    }
    amx_pv_pair_accum(acc_out, strip, acc_stride_bytes, v_tile_0, v_tile_1);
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

inline int64_t compute_qsa_num_splits(int64_t num_tokens, int64_t num_kv_heads,
                                      int64_t block_topk,
                                      int64_t blocks_per_tile) {
  const int64_t base_work = num_tokens * num_kv_heads;
  const int64_t num_threads = std::max<int64_t>(1, at::get_num_threads());
  if (base_work < num_threads && block_topk >= 2 * blocks_per_tile) {
    const int64_t desired = (num_threads + base_work - 1) / base_work;
    const int64_t max_useful =
        std::max<int64_t>(1, block_topk / blocks_per_tile);
    return std::min<int64_t>({16, max_useful, desired});
  }
  return 1;
}

inline void merge_split_k_outputs(const QsaSparseParams& p, int64_t num_splits,
                                  int64_t group_size,
                                  const float* __restrict__ partial_out_ptr,
                                  const float* __restrict__ partial_lse_ptr,
                                  float v_out_scale) {
  at::parallel_for(
      0, p.num_tokens * p.num_kv_heads, 1, [&](int64_t begin, int64_t end) {
        std::vector<float> merged_vec(static_cast<size_t>(p.head_dim));
        float* merged = merged_vec.data();
        for (int64_t idx = begin; idx < end; ++idx) {
          const int64_t token = idx / p.num_kv_heads;
          const int64_t kv_head = idx % p.num_kv_heads;
          const int64_t kv_base = idx * num_splits * group_size;

          for (int64_t r = 0; r < group_size; ++r) {
            float max_lse = -std::numeric_limits<float>::infinity();
            for (int64_t s = 0; s < num_splits; ++s) {
              max_lse = std::max(max_lse,
                                 partial_lse_ptr[kv_base + s * group_size + r]);
            }
            at::BFloat16* out_r =
                p.out_ptr + token * p.out_row_stride +
                (kv_head * group_size + r) * p.out_head_stride;
            if (!std::isfinite(max_lse)) {
              std::memset(
                  out_r, 0,
                  static_cast<size_t>(p.head_dim * sizeof(at::BFloat16)));
              continue;
            }
            std::memset(merged, 0,
                        static_cast<size_t>(p.head_dim * sizeof(float)));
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
                  partial_out_ptr + (kv_base + s * group_size + r) * p.head_dim;
              for (int64_t d = 0; d < p.head_dim; d += 16) {
                __m512 acc = _mm512_fmadd_ps(_mm512_loadu_ps(src + d), vw,
                                             _mm512_loadu_ps(merged + d));
                _mm512_storeu_ps(merged + d, acc);
              }
            }
            if (weight_sum > 0.0f) {
              store_bf16_row_normalized(out_r, merged, p.head_dim,
                                        v_out_scale / weight_sum);
            } else {
              std::memset(
                  out_r, 0,
                  static_cast<size_t>(p.head_dim * sizeof(at::BFloat16)));
            }
          }
        }
      });
}

template <typename T>
inline T* align_ptr_64(T* ptr) {
  uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
  uintptr_t aligned = (addr + 63u) & ~static_cast<uintptr_t>(63u);
  return reinterpret_cast<T*>(aligned);
}

template <int32_t kBlocksPerTile, typename page_t, typename RunBlock4Fn,
          typename RunTokenFn>
inline void run_qsa_sparse_blocks_and_tail(
    const QsaSparseParams& p, const int32_t* __restrict__ bi_row,
    const page_t* __restrict__ bt_row, int64_t q_pos, int64_t seq_len,
    int64_t blk_start, int64_t blk_end, bool handle_tail,
    BlockLoc* __restrict__ block_batch, BlockLoc* __restrict__ tok_batch,
    RunBlock4Fn&& run_block4, RunTokenFn&& run_tokens) {
  constexpr int32_t kTokensPerTile = kBlocksPerTile * 4;
  if (p.compress_ratio == 4) {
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
      const int64_t lpage = logical_tok0 / p.block_size;
      if (lpage >= p.max_pages) {
        continue;
      }
      const int64_t ppage = static_cast<int64_t>(bt_row[lpage]);
      if (ppage < 0 || ppage >= p.num_cache_blocks) {
        continue;
      }
      block_batch[n_blk++] = {
          static_cast<int32_t>(ppage),
          static_cast<int32_t>(logical_tok0 % p.block_size)};
      if (n_blk == kBlocksPerTile) {
        run_block4(kBlocksPerTile);
        n_blk = 0;
      }
    }
    if (n_blk > 0) {
      run_block4(n_blk);
    }
  } else {
    int32_t n_tok = 0;
    for (int64_t j = blk_start; j < blk_end; ++j) {
      const int32_t blk = bi_row[j];
      if (blk < 0) {
        continue;
      }
      for (int64_t o = 0; o < p.compress_ratio; ++o) {
        const int64_t lt = static_cast<int64_t>(blk) * p.compress_ratio + o;
        if (lt < 0 || lt >= seq_len) {
          continue;
        }
        const int64_t lpage = lt / p.block_size;
        if (lpage >= p.max_pages) {
          continue;
        }
        const int64_t ppage = static_cast<int64_t>(bt_row[lpage]);
        if (ppage < 0 || ppage >= p.num_cache_blocks) {
          continue;
        }
        tok_batch[n_tok++] = {static_cast<int32_t>(ppage),
                              static_cast<int32_t>(lt % p.block_size)};
        if (n_tok == kTokensPerTile) {
          run_tokens(kTokensPerTile);
          n_tok = 0;
        }
      }
    }
    if (n_tok > 0) {
      run_tokens(n_tok);
    }
  }

  if (handle_tail && q_pos >= 0) {
    const int64_t tail_start =
        ((q_pos + 1) / p.compress_ratio) * p.compress_ratio;
    const int64_t tail_count =
        std::min<int64_t>((q_pos + 1) - tail_start, p.compress_ratio - 1);
    int32_t n_tail = 0;
    for (int64_t t = 0; t < tail_count; ++t) {
      const int64_t lt = tail_start + t;
      if (lt < 0 || lt >= seq_len) {
        continue;
      }
      const int64_t lpage = lt / p.block_size;
      if (lpage >= p.max_pages) {
        continue;
      }
      const int64_t ppage = static_cast<int64_t>(bt_row[lpage]);
      if (ppage < 0 || ppage >= p.num_cache_blocks) {
        continue;
      }
      tok_batch[n_tail++] = {static_cast<int32_t>(ppage),
                             static_cast<int32_t>(lt % p.block_size)};
    }
    if (n_tail > 0) {
      run_tokens(n_tail);
    }
  }
}

inline void finalize_qsa_chunk_output(
    const QsaSparseParams& p, int64_t num_splits, int64_t group_size,
    int64_t token, int64_t kv_head, int64_t split_id, int64_t qh_start,
    int64_t first_q_head, int32_t m, float v_out_scale,
    const float* __restrict__ running_max,
    const float* __restrict__ running_sum, const float* __restrict__ acc_out,
    float* __restrict__ partial_out_ptr, float* __restrict__ partial_lse_ptr) {
  if (num_splits == 1) {
    for (int32_t r = 0; r < m; ++r) {
      at::BFloat16* out_r = p.out_ptr + token * p.out_row_stride +
                            (first_q_head + r) * p.out_head_stride;
      if (running_sum[r] > 0.0f) {
        store_bf16_row_normalized(out_r, acc_out + r * p.head_dim, p.head_dim,
                                  v_out_scale / running_sum[r]);
      } else {
        std::memset(out_r, 0,
                    static_cast<size_t>(p.head_dim * sizeof(at::BFloat16)));
      }
    }
  } else {
    const int64_t split_base =
        ((token * p.num_kv_heads + kv_head) * num_splits + split_id) *
            group_size +
        qh_start;
    for (int32_t r = 0; r < m; ++r) {
      float* p_out_r = partial_out_ptr + (split_base + r) * p.head_dim;
      if (running_sum[r] > 0.0f) {
        partial_lse_ptr[split_base + r] =
            running_max[r] + std::log(running_sum[r]);
        store_fp32_row_normalized(p_out_r, acc_out + r * p.head_dim, p.head_dim,
                                  1.0f / running_sum[r]);
      } else {
        partial_lse_ptr[split_base + r] =
            -std::numeric_limits<float>::infinity();
      }
    }
  }
}

template <int32_t kBlocksPerTile, typename page_t, typename MakeWorkerFn>
void run_qsa_sparse_split_k(const QsaSparseParams& p, float v_out_scale,
                            MakeWorkerFn&& make_worker) {
  const auto* bt_ptr = static_cast<const page_t*>(p.bt_ptr);
  const int64_t group_size = p.num_heads / p.num_kv_heads;
  const int64_t num_splits = compute_qsa_num_splits(
      p.num_tokens, p.num_kv_heads, p.block_topk, kBlocksPerTile);

  at::Tensor partial_out_tensor;
  at::Tensor partial_lse_tensor;
  float* partial_out_ptr = nullptr;
  float* partial_lse_ptr = nullptr;
  if (num_splits > 1) {
    partial_out_tensor = at::empty(
        {p.num_tokens, p.num_kv_heads, num_splits, group_size, p.head_dim},
        at::TensorOptions().dtype(at::kFloat).device(at::kCPU));
    partial_lse_tensor =
        at::empty({p.num_tokens, p.num_kv_heads, num_splits, group_size},
                  at::TensorOptions().dtype(at::kFloat).device(at::kCPU));
    partial_out_ptr = partial_out_tensor.data_ptr<float>();
    partial_lse_ptr = partial_lse_tensor.data_ptr<float>();
  }

  const int64_t total_tasks = p.num_tokens * p.num_kv_heads * num_splits;

  at::parallel_for(0, total_tasks, 1, [&](int64_t begin, int64_t end) {
    auto worker = make_worker();

    const size_t acc_elems = static_cast<size_t>(16 * p.head_dim);
    std::vector<float> acc_out_vec(acc_elems + 16);
    float* acc_out = align_ptr_64(acc_out_vec.data());

    alignas(64) float running_max[16];
    alignas(64) float running_sum[16];
    BlockLoc block_batch[kBlocksPerTile];
    BlockLoc tok_batch[kBlocksPerTile * 4];

    for (int64_t task = begin; task < end; ++task) {
      const int64_t split_id = task % num_splits;
      const int64_t tmp = task / num_splits;
      const int64_t kv_head = tmp % p.num_kv_heads;
      const int64_t token = tmp / p.num_kv_heads;

      const int32_t req = p.row_req_ptr[token];
      const int64_t q_pos = p.row_qpos_ptr[token];
      const int64_t seq_len = p.row_seqlen_ptr[token];
      const int64_t complete_blocks =
          (req >= 0 && q_pos >= 0 && seq_len > 0)
              ? std::min<int64_t>({(q_pos + 1) / p.compress_ratio,
                                   seq_len / p.compress_ratio, p.block_topk})
              : 0;
      const int64_t blk_start = (split_id * complete_blocks) / num_splits;
      const int64_t blk_end = ((split_id + 1) * complete_blocks) / num_splits;
      const bool handle_tail = (split_id == num_splits - 1);

      const int32_t* bi_row = p.block_indices_ptr + token * p.bi_row_stride;
      const page_t* bt_row =
          req >= 0 ? (bt_ptr + static_cast<int64_t>(req) * p.bt_req_stride)
                   : nullptr;

      for (int64_t qh_start = 0; qh_start < group_size; qh_start += 16) {
        const int32_t m =
            static_cast<int32_t>(std::min<int64_t>(16, group_size - qh_start));
        const int64_t first_q_head = kv_head * group_size + qh_start;

        worker.prepare_q(token, first_q_head, m);
        for (int32_t r = 0; r < m; ++r) {
          running_max[r] = -std::numeric_limits<float>::infinity();
          running_sum[r] = 0.0f;
        }
        std::memset(acc_out, 0,
                    static_cast<size_t>(m * p.head_dim * sizeof(float)));

        if (req >= 0 && seq_len > 0) {
          run_qsa_sparse_blocks_and_tail<kBlocksPerTile>(
              p, bi_row, bt_row, q_pos, seq_len, blk_start, blk_end,
              handle_tail, block_batch, tok_batch,
              [&](int32_t n_blk) {
                worker.run_block4(kv_head, m, n_blk, block_batch, running_max,
                                  running_sum, acc_out);
              },
              [&](int32_t n_tok) {
                worker.run_tokens(kv_head, m, n_tok, tok_batch, running_max,
                                  running_sum, acc_out);
              });
        }

        finalize_qsa_chunk_output(p, num_splits, group_size, token, kv_head,
                                  split_id, qh_start, first_q_head, m,
                                  v_out_scale, running_max, running_sum,
                                  acc_out, partial_out_ptr, partial_lse_ptr);
      }
    }
  });

  if (num_splits > 1) {
    merge_split_k_outputs(p, num_splits, group_size, partial_out_ptr,
                          partial_lse_ptr, v_out_scale);
  }
}

template <QsaKvDtype kv_dtype, typename page_t>
void qsa_sparse_attention_cpu_impl(const QsaSparseParams& p) {
  constexpr float deq = kv_dequant_scale<kv_dtype>();
  const float qk_scale =
      kv_dtype == QsaKvDtype::kBf16 ? p.scale : p.scale * p.k_scale * deq;
  const float v_out_scale =
      kv_dtype == QsaKvDtype::kBf16 ? 1.0f : p.v_scale * deq;
  const auto* kc_ptr = static_cast<const KvStorageT<kv_dtype>*>(p.kc_ptr);
  const auto* vc_ptr = static_cast<const KvStorageT<kv_dtype>*>(p.vc_ptr);
  const int64_t hd_tiles32 = p.head_dim / 32;

  struct Worker {
    AmxTileGuard tile_guard;
    const QsaSparseParams& p;
    const KvStorageT<kv_dtype>* kc_ptr;
    const KvStorageT<kv_dtype>* vc_ptr;
    float qk_scale;
    int64_t hd_tiles32;
    int32_t configured_m = -1;

    std::vector<at::BFloat16> q_buf_vec;
    std::vector<int32_t> k_tile_0_vec;
    std::vector<int32_t> k_tile_1_vec;
    at::BFloat16* q_buf;
    int32_t* k_tile_0;
    int32_t* k_tile_1;

    alignas(64) float logits_buf[16 * 32];
    alignas(64) at::BFloat16 p_bf16[16 * 32];
    alignas(64) at::BFloat16 v_tile_0[16 * 32];
    alignas(64) at::BFloat16 v_tile_1[16 * 32];

    Worker(const QsaSparseParams& p_, const KvStorageT<kv_dtype>* kc_,
           const KvStorageT<kv_dtype>* vc_, float qk_s, int64_t hd_t32)
        : p(p_),
          kc_ptr(kc_),
          vc_ptr(vc_),
          qk_scale(qk_s),
          hd_tiles32(hd_t32),
          q_buf_vec(static_cast<size_t>(hd_t32 * 16 * 32) + 32),
          k_tile_0_vec(static_cast<size_t>(p_.head_dim / 2 * 16) + 16),
          k_tile_1_vec(static_cast<size_t>(p_.head_dim / 2 * 16) + 16),
          q_buf(align_ptr_64(q_buf_vec.data())),
          k_tile_0(align_ptr_64(k_tile_0_vec.data())),
          k_tile_1(align_ptr_64(k_tile_1_vec.data())) {}

    void prepare_q(int64_t token, int64_t first_q_head, int32_t m) {
      if (m != configured_m) {
        configure_amx_tiles(m);
        configured_m = m;
      }
      for (int32_t r = 0; r < m; ++r) {
        const at::BFloat16* q_src = p.q_ptr + token * p.q_row_stride +
                                    (first_q_head + r) * p.q_head_stride;
        for (int64_t kd = 0; kd < hd_tiles32; ++kd) {
          _mm512_storeu_si512(q_buf + kd * m * 32 + r * 32,
                              _mm512_loadu_si512(q_src + kd * 32));
        }
      }
    }

    void run_block4(int64_t kv_head, int32_t m, int32_t n_blk,
                    const BlockLoc* block_batch, float* running_max,
                    float* running_sum, float* acc_out) {
      run_block4_tile<kv_dtype>(
          m, n_blk, p.head_dim, p.block_size, p.kc_block_stride,
          p.kc_head_stride, p.vc_block_stride, p.vc_head_stride, kv_head,
          qk_scale, q_buf, kc_ptr, vc_ptr, block_batch, k_tile_0, k_tile_1,
          logits_buf, p_bf16, v_tile_0, v_tile_1, running_max, running_sum,
          acc_out);
    }

    void run_tokens(int64_t kv_head, int32_t m, int32_t n_tok,
                    const BlockLoc* tok_batch, float* running_max,
                    float* running_sum, float* acc_out) {
      run_token_tile<kv_dtype>(m, n_tok, p.head_dim, p.block_size,
                               p.kc_block_stride, p.kc_head_stride,
                               p.vc_block_stride, p.vc_head_stride, kv_head,
                               qk_scale, q_buf, kc_ptr, vc_ptr, tok_batch,
                               k_tile_0, k_tile_1, logits_buf, p_bf16, v_tile_0,
                               v_tile_1, running_max, running_sum, acc_out);
    }
  };

  run_qsa_sparse_split_k<8, page_t>(p, v_out_scale, [&]() {
    return Worker(p, kc_ptr, vc_ptr, qk_scale, hd_tiles32);
  });
}

#ifdef CPU_CAPABILITY_AMXFP8

inline float reduce_tile_max_64(__m512 raw0, __m512 raw1, __m512 raw2,
                                __m512 raw3, __mmask16 mask0, __mmask16 mask1,
                                __mmask16 mask2, __mmask16 mask3,
                                bool full_tile, float qk_scale,
                                __m512 v_neg_inf) {
  if (qk_scale > 0.0f) {
    if (full_tile) {
      return _mm512_reduce_max_ps(_mm512_max_ps(_mm512_max_ps(raw0, raw1),
                                                _mm512_max_ps(raw2, raw3))) *
             qk_scale;
    }
    const __m512 m0 =
        mask0 == 0xFFFFu ? raw0 : _mm512_mask_mov_ps(v_neg_inf, mask0, raw0);
    const __m512 m1 = !mask1 ? v_neg_inf
                      : mask1 == 0xFFFFu
                          ? raw1
                          : _mm512_mask_mov_ps(v_neg_inf, mask1, raw1);
    const __m512 m2 = !mask2 ? v_neg_inf
                      : mask2 == 0xFFFFu
                          ? raw2
                          : _mm512_mask_mov_ps(v_neg_inf, mask2, raw2);
    const __m512 m3 = !mask3 ? v_neg_inf
                      : mask3 == 0xFFFFu
                          ? raw3
                          : _mm512_mask_mov_ps(v_neg_inf, mask3, raw3);
    return _mm512_reduce_max_ps(
               _mm512_max_ps(_mm512_max_ps(m0, m1), _mm512_max_ps(m2, m3))) *
           qk_scale;
  }
  const __m512 v_s = _mm512_set1_ps(qk_scale);
  const __m512 l0 = _mm512_mask_mul_ps(v_neg_inf, mask0, raw0, v_s);
  const __m512 l1 =
      mask1 ? _mm512_mask_mul_ps(v_neg_inf, mask1, raw1, v_s) : v_neg_inf;
  const __m512 l2 =
      mask2 ? _mm512_mask_mul_ps(v_neg_inf, mask2, raw2, v_s) : v_neg_inf;
  const __m512 l3 =
      mask3 ? _mm512_mask_mul_ps(v_neg_inf, mask3, raw3, v_s) : v_neg_inf;
  return _mm512_reduce_max_ps(
      _mm512_max_ps(_mm512_max_ps(l0, l1), _mm512_max_ps(l2, l3)));
}

inline float update_online_softmax_max_and_rescale(
    int32_t r, float tile_max, int64_t head_dim,
    float* __restrict__ running_max, float* __restrict__ running_sum,
    float* __restrict__ acc_out) {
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
  return new_max;
}

  #ifdef CPU_CAPABILITY_AVX10_2
template <QsaKvDtype kv_dtype>
__attribute__((target("avx10.2"), noinline)) void
quantize_q_chunk_amx_fp8_avx10_2(const at::BFloat16* __restrict__ q_base,
                                 int64_t q_head_stride, int32_t m,
                                 int64_t head_dim,
                                 const float* __restrict__ inv_scales,
                                 uint8_t* __restrict__ q_buf) {
  const int64_t hd_tiles64 = head_dim / 64;

  for (int32_t r = 0; r < m; ++r) {
    const at::BFloat16* q_src = q_base + r * q_head_stride;
    const __m512 v_inv = _mm512_set1_ps(inv_scales[r]);
    for (int64_t kd = 0; kd < hd_tiles64; ++kd) {
      uint8_t* dst = q_buf + kd * m * 64 + r * 64;
      const at::BFloat16* src = q_src + kd * 64;
      for (int64_t off = 0; off < 64; off += 32) {
        const __m256i bf16_0 =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off));
        const __m256i bf16_1 = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(src + off + 16));
        const __m512 vals0 =
            _mm512_mul_ps(_mm512_castsi512_ps(_mm512_slli_epi32(
                              _mm512_cvtepu16_epi32(bf16_0), 16)),
                          v_inv);
        const __m512 vals1 =
            _mm512_mul_ps(_mm512_castsi512_ps(_mm512_slli_epi32(
                              _mm512_cvtepu16_epi32(bf16_1), 16)),
                          v_inv);
        const __m256h h0 = (__m256h)_mm512_cvtps_ph(
            vals0, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m256h h1 = (__m256h)_mm512_cvtps_ph(
            vals1, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m256i fp8;
        if constexpr (kv_dtype == QsaKvDtype::kFp8E4M3) {
          fp8 = _mm256_cvts_2ph_hf8(h1, h0);
        } else {
          fp8 = _mm256_cvts_2ph_bf8(h1, h0);
        }
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + off), fp8);
      }
    }
  }
}

template <QsaKvDtype kv_dtype>
__attribute__((target("avx10.2"), noinline)) void
online_softmax_and_pack_p_fp8_avx10_2(int32_t m, int32_t n_tokens,
                                      int64_t head_dim,
                                      const float* __restrict__ row_qk_scale,
                                      const float* __restrict__ logits_buf,
                                      float* __restrict__ running_max,
                                      float* __restrict__ running_sum,
                                      float* __restrict__ acc_out,
                                      uint8_t* __restrict__ p_fp8) {
  constexpr float fp8_max = fp8_max_value<kv_dtype>();
  constexpr float log2_fp8_max =
      kv_dtype == QsaKvDtype::kFp8E4M3 ? 8.807354922f : 15.807354922f;
  constexpr float inv_fp8_max = 1.0f / fp8_max;

  const __m512 v_neg_inf =
      _mm512_set1_ps(-std::numeric_limits<float>::infinity());
  const __m512 v_zero = _mm512_setzero_ps();
  const __m512 y_min = _mm512_set1_ps(-120.0f);
  const __m512 y_max = _mm512_set1_ps(log2_fp8_max);
  const __m512 c3 = _mm512_set1_ps(5.5008091582e-02f);
  const __m512 c2 = _mm512_set1_ps(2.4220916826e-01f);
  const __m512 c1 = _mm512_set1_ps(6.9328282089e-01f);
  const __m512 one = _mm512_set1_ps(1.0f);

  // Degree-3 minimax 2^y on [-120, log2(fp8_max)] (max rel err ~1.0e-4;
  // 2^-120 underflows to 0.0 in FP16/FP8).
  auto fast_exp2_deg3 = [&](const __m512 y_in)
                            __attribute__((always_inline)) -> __m512 {
    const __m512 y = _mm512_max_ps(y_min, _mm512_min_ps(y_max, y_in));
    const __m512 n =
        _mm512_roundscale_ps(y, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512 f = _mm512_sub_ps(y, n);
    __m512 p = _mm512_fmadd_ps(f, c3, c2);
    p = _mm512_fmadd_ps(f, p, c1);
    p = _mm512_fmadd_ps(f, p, one);
    return _mm512_scalef_ps(p, n);
  };

  const bool full_tile = n_tokens >= 64;
  const uint64_t mask_all =
      full_tile ? ~uint64_t{0} : ((uint64_t{1} << n_tokens) - 1u);
  const __mmask16 mask0 = static_cast<__mmask16>(mask_all & 0xFFFFu);
  const __mmask16 mask1 = static_cast<__mmask16>((mask_all >> 16) & 0xFFFFu);
  const __mmask16 mask2 = static_cast<__mmask16>((mask_all >> 32) & 0xFFFFu);
  const __mmask16 mask3 = static_cast<__mmask16>((mask_all >> 48) & 0xFFFFu);

  for (int32_t r = 0; r < m; ++r) {
    const float* row_logits = logits_buf + r * 64;
    const float qk_scale = row_qk_scale[r];

    const __m512 raw0 = _mm512_load_ps(row_logits);
    const __m512 raw1 = mask1 ? _mm512_load_ps(row_logits + 16) : v_neg_inf;
    const __m512 raw2 = mask2 ? _mm512_load_ps(row_logits + 32) : v_neg_inf;
    const __m512 raw3 = mask3 ? _mm512_load_ps(row_logits + 48) : v_neg_inf;

    const float tile_max =
        reduce_tile_max_64(raw0, raw1, raw2, raw3, mask0, mask1, mask2, mask3,
                           full_tile, qk_scale, v_neg_inf);
    const float new_max = update_online_softmax_max_and_rescale(
        r, tile_max, head_dim, running_max, running_sum, acc_out);

    const __m512 v_scale = _mm512_set1_ps(qk_scale * kLog2E);
    const __m512 v_bias = _mm512_set1_ps(-new_max * kLog2E + log2_fp8_max);

    __m512 e0, e1, e2, e3;
    if (full_tile) {
      e0 = fast_exp2_deg3(_mm512_fmadd_ps(raw0, v_scale, v_bias));
      e1 = fast_exp2_deg3(_mm512_fmadd_ps(raw1, v_scale, v_bias));
      e2 = fast_exp2_deg3(_mm512_fmadd_ps(raw2, v_scale, v_bias));
      e3 = fast_exp2_deg3(_mm512_fmadd_ps(raw3, v_scale, v_bias));
    } else {
      e0 = _mm512_maskz_mov_ps(
          mask0, fast_exp2_deg3(_mm512_fmadd_ps(raw0, v_scale, v_bias)));
      e1 = mask1 ? _mm512_maskz_mov_ps(mask1, fast_exp2_deg3(_mm512_fmadd_ps(
                                                  raw1, v_scale, v_bias)))
                 : v_zero;
      e2 = mask2 ? _mm512_maskz_mov_ps(mask2, fast_exp2_deg3(_mm512_fmadd_ps(
                                                  raw2, v_scale, v_bias)))
                 : v_zero;
      e3 = mask3 ? _mm512_maskz_mov_ps(mask3, fast_exp2_deg3(_mm512_fmadd_ps(
                                                  raw3, v_scale, v_bias)))
                 : v_zero;
    }

    running_max[r] = new_max;
    running_sum[r] += _mm512_reduce_add_ps(_mm512_add_ps(
                          _mm512_add_ps(e0, e1), _mm512_add_ps(e2, e3))) *
                      inv_fp8_max;

    const __m256h h0 = (__m256h)_mm512_cvtps_ph(
        e0, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256h h1 = (__m256h)_mm512_cvtps_ph(
        e1, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256h h2 = (__m256h)_mm512_cvtps_ph(
        e2, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256h h3 = (__m256h)_mm512_cvtps_ph(
        e3, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    uint8_t* dst = p_fp8 + r * 64;
    if constexpr (kv_dtype == QsaKvDtype::kFp8E4M3) {
      _mm256_store_si256(reinterpret_cast<__m256i*>(dst),
                         _mm256_cvts_2ph_hf8(h1, h0));
      _mm256_store_si256(reinterpret_cast<__m256i*>(dst + 32),
                         _mm256_cvts_2ph_hf8(h3, h2));
    } else {
      _mm256_store_si256(reinterpret_cast<__m256i*>(dst),
                         _mm256_cvts_2ph_bf8(h1, h0));
      _mm256_store_si256(reinterpret_cast<__m256i*>(dst + 32),
                         _mm256_cvts_2ph_bf8(h3, h2));
    }
  }
}
  #endif  // CPU_CAPABILITY_AVX10_2

template <QsaKvDtype kv_dtype>
inline void pack_and_quantize_q_amx_fp8(const at::BFloat16* __restrict__ q_base,
                                        int64_t q_head_stride, int32_t m,
                                        int64_t head_dim, float qk_base_scale,
                                        bool use_avx10_2,
                                        uint8_t* __restrict__ q_buf,
                                        float* __restrict__ row_qk_scale) {
  constexpr float fp8_max = fp8_max_value<kv_dtype>();
  const __m512i abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
  alignas(64) float inv_scales[16];

  for (int32_t r = 0; r < m; ++r) {
    const at::BFloat16* q_src = q_base + r * q_head_stride;
    __m512 v_max_abs = _mm512_setzero_ps();
    for (int64_t d = 0; d < head_dim; d += 16) {
      const __m256i bf16 =
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q_src + d));
      const __m512i f32_bits =
          _mm512_slli_epi32(_mm512_cvtepu16_epi32(bf16), 16);
      v_max_abs = _mm512_max_ps(
          v_max_abs, _mm512_castsi512_ps(_mm512_and_si512(f32_bits, abs_mask)));
    }
    const float max_abs = _mm512_reduce_max_ps(v_max_abs);
    if (max_abs > 0.0f) {
      const float safe_max = std::max(max_abs, 1e-30f);
      inv_scales[r] = fp8_max / safe_max;
      row_qk_scale[r] = qk_base_scale * (safe_max / fp8_max);
    } else {
      inv_scales[r] = 0.0f;
      row_qk_scale[r] = qk_base_scale;
    }
  }

  #ifdef CPU_CAPABILITY_AVX10_2
  if (use_avx10_2) {
    quantize_q_chunk_amx_fp8_avx10_2<kv_dtype>(q_base, q_head_stride, m,
                                               head_dim, inv_scales, q_buf);
    return;
  }
  #else
  (void)use_avx10_2;
  #endif

  constexpr int mbits = fp8_mantissa_bits<kv_dtype>();
  const int64_t hd_tiles64 = head_dim / 64;
  for (int32_t r = 0; r < m; ++r) {
    const at::BFloat16* q_src = q_base + r * q_head_stride;
    const float inv = inv_scales[r];
    for (int64_t kd = 0; kd < hd_tiles64; ++kd) {
      uint8_t* dst = q_buf + kd * m * 64 + r * 64;
      const at::BFloat16* src = q_src + kd * 64;
      for (int64_t off = 0; off < 64; ++off) {
        dst[off] =
            float_to_fp8_scalar<mbits>(static_cast<float>(src[off]), inv);
      }
    }
  }
}

template <QsaKvDtype kv_dtype>
inline void online_softmax_and_pack_p_fp8(
    int32_t m, int32_t n_tokens, int64_t head_dim,
    const float* __restrict__ row_qk_scale, bool use_avx10_2,
    const float* __restrict__ logits_buf, float* __restrict__ running_max,
    float* __restrict__ running_sum, float* __restrict__ acc_out,
    uint8_t* __restrict__ p_fp8) {
  #ifdef CPU_CAPABILITY_AVX10_2
  if (use_avx10_2) {
    online_softmax_and_pack_p_fp8_avx10_2<kv_dtype>(
        m, n_tokens, head_dim, row_qk_scale, logits_buf, running_max,
        running_sum, acc_out, p_fp8);
    return;
  }
  #else
  (void)use_avx10_2;
  #endif

  const __m512 v_neg_inf =
      _mm512_set1_ps(-std::numeric_limits<float>::infinity());
  const __m512 v_zero = _mm512_setzero_ps();
  constexpr int mbits = fp8_mantissa_bits<kv_dtype>();
  constexpr float fp8_max = fp8_max_value<kv_dtype>();

  const bool full_tile = n_tokens >= 64;
  const uint64_t mask_all =
      full_tile ? ~uint64_t{0} : ((uint64_t{1} << n_tokens) - 1u);
  const __mmask16 mask0 = static_cast<__mmask16>(mask_all & 0xFFFFu);
  const __mmask16 mask1 = static_cast<__mmask16>((mask_all >> 16) & 0xFFFFu);
  const __mmask16 mask2 = static_cast<__mmask16>((mask_all >> 32) & 0xFFFFu);
  const __mmask16 mask3 = static_cast<__mmask16>((mask_all >> 48) & 0xFFFFu);
  alignas(64) float probs[64];

  for (int32_t r = 0; r < m; ++r) {
    const float* row_logits = logits_buf + r * 64;
    const float qk_scale = row_qk_scale[r];

    const __m512 raw0 = _mm512_load_ps(row_logits);
    const __m512 raw1 = mask1 ? _mm512_load_ps(row_logits + 16) : v_neg_inf;
    const __m512 raw2 = mask2 ? _mm512_load_ps(row_logits + 32) : v_neg_inf;
    const __m512 raw3 = mask3 ? _mm512_load_ps(row_logits + 48) : v_neg_inf;

    const float tile_max =
        reduce_tile_max_64(raw0, raw1, raw2, raw3, mask0, mask1, mask2, mask3,
                           full_tile, qk_scale, v_neg_inf);
    const float new_max = update_online_softmax_max_and_rescale(
        r, tile_max, head_dim, running_max, running_sum, acc_out);

    const __m512 v_scale_log2e = _mm512_set1_ps(qk_scale * kLog2E);
    const __m512 v_neg_max_log2e = _mm512_set1_ps(-new_max * kLog2E);
    const __m512 p0 =
        _mm512_maskz_mov_ps(mask0, fast_exp2_deg5_avx512(_mm512_fmadd_ps(
                                       raw0, v_scale_log2e, v_neg_max_log2e)));
    const __m512 p1 =
        mask1 ? _mm512_maskz_mov_ps(mask1,
                                    fast_exp2_deg5_avx512(_mm512_fmadd_ps(
                                        raw1, v_scale_log2e, v_neg_max_log2e)))
              : v_zero;
    const __m512 p2 =
        mask2 ? _mm512_maskz_mov_ps(mask2,
                                    fast_exp2_deg5_avx512(_mm512_fmadd_ps(
                                        raw2, v_scale_log2e, v_neg_max_log2e)))
              : v_zero;
    const __m512 p3 =
        mask3 ? _mm512_maskz_mov_ps(mask3,
                                    fast_exp2_deg5_avx512(_mm512_fmadd_ps(
                                        raw3, v_scale_log2e, v_neg_max_log2e)))
              : v_zero;

    running_max[r] = new_max;
    running_sum[r] += _mm512_reduce_add_ps(
        _mm512_add_ps(_mm512_add_ps(p0, p1), _mm512_add_ps(p2, p3)));

    _mm512_store_ps(probs, p0);
    _mm512_store_ps(probs + 16, p1);
    _mm512_store_ps(probs + 32, p2);
    _mm512_store_ps(probs + 48, p3);
    uint8_t* dst = p_fp8 + r * 64;
    for (int32_t col = 0; col < 64; ++col) {
      dst[col] = float_to_fp8_scalar<mbits>(probs[col], fp8_max);
    }
  }
}

inline void gather_k_tile_amx_fp8(const uint8_t* const* k_ptrs, int32_t n_blk,
                                  int64_t hd_quads,
                                  uint8_t* __restrict__ k_tile) {
  if (n_blk == 4) {
    const uint8_t* p0 = k_ptrs[0];
    const uint8_t* p1 = k_ptrs[1];
    const uint8_t* p2 = k_ptrs[2];
    const uint8_t* p3 = k_ptrs[3];
    for (int64_t j = 0; j < hd_quads; ++j) {
      uint8_t* dst = k_tile + j * 64;
      const int64_t j64 = j * 64;
      _mm_store_si128(
          reinterpret_cast<__m128i*>(dst),
          _mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + j64)));
      _mm_store_si128(
          reinterpret_cast<__m128i*>(dst + 16),
          _mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + j64)));
      _mm_store_si128(
          reinterpret_cast<__m128i*>(dst + 32),
          _mm_loadu_si128(reinterpret_cast<const __m128i*>(p2 + j64)));
      _mm_store_si128(
          reinterpret_cast<__m128i*>(dst + 48),
          _mm_loadu_si128(reinterpret_cast<const __m128i*>(p3 + j64)));
    }
  } else {
    const __m128i zero128 = _mm_setzero_si128();
    for (int64_t j = 0; j < hd_quads; ++j) {
      uint8_t* dst = k_tile + j * 64;
      const int64_t j64 = j * 64;
      for (int32_t bi = 0; bi < n_blk; ++bi) {
        _mm_store_si128(reinterpret_cast<__m128i*>(dst + bi * 16),
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(
                            k_ptrs[bi] + j64)));
      }
      for (int32_t bi = n_blk; bi < 4; ++bi) {
        _mm_store_si128(reinterpret_cast<__m128i*>(dst + bi * 16), zero128);
      }
    }
  }
}

template <QsaKvDtype kv_dtype>
inline void amx_fp8_qk_and_softmax(
    cpu_micro_gemm::MicroGemm<cpu_utils::ISA::AMX, QsaFp8T<kv_dtype>>&
        micro_gemm,
    int32_t m, int32_t n_valid, int64_t head_dim, int32_t n_ktiles,
    const float* __restrict__ row_qk_scale, bool use_avx10_2,
    const uint8_t* __restrict__ q_buf, uint8_t* const k_tiles[4],
    float* __restrict__ logits_buf, float* __restrict__ running_max,
    float* __restrict__ running_sum, float* __restrict__ acc_out,
    uint8_t* __restrict__ p_fp8) {
  micro_gemm.gemm_tiled(m, (n_ktiles + 1) / 2, head_dim / 64, q_buf, m * 64, 64,
                        k_tiles[0], 16 * head_dim, logits_buf, 64);

  online_softmax_and_pack_p_fp8<kv_dtype>(m, n_valid, head_dim, row_qk_scale,
                                          use_avx10_2, logits_buf, running_max,
                                          running_sum, acc_out, p_fp8);
}

// Run one native AMX-FP8 tile of `n_blocks` (1..16) 4-token aligned blocks.
template <QsaKvDtype kv_dtype>
inline void run_block4_tile_amx_fp8(
    cpu_micro_gemm::MicroGemm<cpu_utils::ISA::AMX, QsaFp8T<kv_dtype>>&
        micro_gemm,
    int32_t m, int32_t n_blocks, int64_t head_dim, int64_t block_size,
    int64_t kc_block_stride, int64_t kc_head_stride, int64_t vc_block_stride,
    int64_t vc_head_stride, int64_t kv_head,
    const float* __restrict__ row_qk_scale, bool use_avx10_2,
    const uint8_t* __restrict__ q_buf, const uint8_t* __restrict__ kc,
    const uint8_t* __restrict__ vc, const BlockLoc* __restrict__ locs,
    uint8_t* const k_tiles[4], float* __restrict__ logits_buf,
    uint8_t* __restrict__ p_fp8, uint8_t* __restrict__ v_tile_0,
    uint8_t* __restrict__ v_tile_1, float* __restrict__ running_max,
    float* __restrict__ running_sum, float* __restrict__ acc_out) {
  const int64_t hd_quads = head_dim / 4;
  const int64_t k_group_byte_stride = 16 * head_dim;
  const int32_t n_ktiles = (n_blocks + 3) / 4;
  const uint8_t* k_ptrs[16];
  const uint8_t* v_ptrs[16];

  for (int32_t bi = 0; bi < n_blocks; ++bi) {
    const int64_t page = locs[bi].phys_page;
    const int64_t off = locs[bi].block_offset;
    k_ptrs[bi] = kc + page * kc_block_stride + kv_head * kc_head_stride +
                 (off >> 4) * k_group_byte_stride + (off & 15) * 4;
    v_ptrs[bi] = vc + page * vc_block_stride + kv_head * vc_head_stride +
                 (off >> 2) * 64;
  }
  for (int32_t ti = 0; ti < n_ktiles; ++ti) {
    const int32_t chunk = std::min<int32_t>(4, n_blocks - ti * 4);
    gather_k_tile_amx_fp8(k_ptrs + ti * 4, chunk, hd_quads, k_tiles[ti]);
  }

  amx_fp8_qk_and_softmax<kv_dtype>(micro_gemm, m, n_blocks * 4, head_dim,
                                   n_ktiles, row_qk_scale, use_avx10_2, q_buf,
                                   k_tiles, logits_buf, running_max,
                                   running_sum, acc_out, p_fp8);

  micro_gemm.load_a_tile(p_fp8, 64);
  const int64_t v_strip_stride = block_size * 16;
  const int64_t num_strips = head_dim / 16;
  const __m512i zero512 = _mm512_setzero_si512();

  for (int64_t strip = 0; strip < num_strips; strip += 2) {
    const int64_t off0 = strip * v_strip_stride;
    const int64_t off1 = (strip + 1) * v_strip_stride;
    for (int32_t bi = 0; bi < n_blocks; ++bi) {
      _mm512_store_si512(v_tile_0 + bi * 64,
                         _mm512_loadu_si512(v_ptrs[bi] + off0));
      _mm512_store_si512(v_tile_1 + bi * 64,
                         _mm512_loadu_si512(v_ptrs[bi] + off1));
    }
    for (int32_t row = n_blocks; row < 16; ++row) {
      _mm512_store_si512(v_tile_0 + row * 64, zero512);
      _mm512_store_si512(v_tile_1 + row * 64, zero512);
    }
    micro_gemm.accum_b_pair(v_tile_0, v_tile_1, acc_out + strip * 16,
                            acc_out + (strip + 1) * 16, head_dim);
  }
}

// Run one native AMX-FP8 tile of `n_tokens` (1..64) individual tokens.
template <QsaKvDtype kv_dtype>
inline void run_token_tile_amx_fp8(
    cpu_micro_gemm::MicroGemm<cpu_utils::ISA::AMX, QsaFp8T<kv_dtype>>&
        micro_gemm,
    int32_t m, int32_t n_tokens, int64_t head_dim, int64_t block_size,
    int64_t kc_block_stride, int64_t kc_head_stride, int64_t vc_block_stride,
    int64_t vc_head_stride, int64_t kv_head,
    const float* __restrict__ row_qk_scale, bool use_avx10_2,
    const uint8_t* __restrict__ q_buf, const uint8_t* __restrict__ kc,
    const uint8_t* __restrict__ vc, const BlockLoc* __restrict__ tok_locs,
    uint8_t* const k_tiles[4], float* __restrict__ logits_buf,
    uint8_t* __restrict__ p_fp8, uint8_t* __restrict__ v_tile_0,
    uint8_t* __restrict__ v_tile_1, float* __restrict__ running_max,
    float* __restrict__ running_sum, float* __restrict__ acc_out) {
  const int64_t hd_quads = head_dim / 4;
  const int64_t k_group_byte_stride = 16 * head_dim;
  const int32_t n_ktiles = (n_tokens + 15) / 16;

  for (int32_t ti = 0; ti < n_ktiles; ++ti) {
    std::memset(k_tiles[ti], 0, static_cast<size_t>(k_group_byte_stride));
  }
  for (int32_t t = 0; t < n_tokens; ++t) {
    const int64_t page = tok_locs[t].phys_page;
    const int64_t off = tok_locs[t].block_offset;
    const uint8_t* k_src = kc + page * kc_block_stride +
                           kv_head * kc_head_stride +
                           (off >> 4) * k_group_byte_stride + (off & 15) * 4;
    uint8_t* dst = k_tiles[t >> 4] + (t & 15) * 4;
    for (int64_t j = 0; j < hd_quads; ++j) {
      std::memcpy(dst + j * 64, k_src + j * 64, 4);
    }
  }

  amx_fp8_qk_and_softmax<kv_dtype>(
      micro_gemm, m, n_tokens, head_dim, n_ktiles, row_qk_scale, use_avx10_2,
      q_buf, k_tiles, logits_buf, running_max, running_sum, acc_out, p_fp8);

  micro_gemm.load_a_tile(p_fp8, 64);
  const int64_t v_strip_stride = block_size * 16;
  const int64_t num_strips = head_dim / 16;

  for (int64_t strip = 0; strip < num_strips; strip += 2) {
    const int64_t off0 = strip * v_strip_stride;
    const int64_t off1 = (strip + 1) * v_strip_stride;
    std::memset(v_tile_0, 0, 16 * 64);
    std::memset(v_tile_1, 0, 16 * 64);
    for (int32_t t = 0; t < n_tokens; ++t) {
      const int64_t page = tok_locs[t].phys_page;
      const int64_t off = tok_locs[t].block_offset;
      const uint8_t* v_base = vc + page * vc_block_stride +
                              kv_head * vc_head_stride + (off >> 2) * 64 +
                              (off & 3);
      const uint8_t* src0 = v_base + off0;
      const uint8_t* src1 = v_base + off1;
      uint8_t* dst0 = v_tile_0 + (t >> 2) * 64 + (t & 3);
      uint8_t* dst1 = v_tile_1 + (t >> 2) * 64 + (t & 3);
      for (int32_t c = 0; c < 16; ++c) {
        dst0[c * 4] = src0[c * 4];
        dst1[c * 4] = src1[c * 4];
      }
    }
    micro_gemm.accum_b_pair(v_tile_0, v_tile_1, acc_out + strip * 16,
                            acc_out + (strip + 1) * 16, head_dim);
  }
}

template <QsaKvDtype kv_dtype, typename page_t>
void qsa_sparse_attention_cpu_amx_fp8_impl(const QsaSparseParams& p) {
  static_assert(kv_dtype != QsaKvDtype::kBf16);
  const float qk_base_scale = p.scale * p.k_scale;
  const float v_out_scale = p.v_scale / fp8_max_value<kv_dtype>();
  const auto* kc_ptr = static_cast<const uint8_t*>(p.kc_ptr);
  const auto* vc_ptr = static_cast<const uint8_t*>(p.vc_ptr);
  const bool use_avx10_2 = avx10_2_available();

  struct Worker {
    cpu_micro_gemm::MicroGemm<cpu_utils::ISA::AMX, QsaFp8T<kv_dtype>>
        micro_gemm;
    const QsaSparseParams& p;
    const uint8_t* kc_ptr;
    const uint8_t* vc_ptr;
    float qk_base_scale;
    bool use_avx10_2;

    std::vector<uint8_t> q_buf_vec;
    std::vector<uint8_t> k_tiles_vec;
    uint8_t* q_buf;
    uint8_t* k_tiles[4];

    alignas(64) float logits_buf[16 * 64];
    alignas(64) uint8_t p_fp8[16 * 64];
    alignas(64) uint8_t v_tile_0[16 * 64];
    alignas(64) uint8_t v_tile_1[16 * 64];
    alignas(64) float row_qk_scale[16];

    Worker(const QsaSparseParams& p_, const uint8_t* kc_, const uint8_t* vc_,
           float qk_base, bool avx10_2)
        : p(p_),
          kc_ptr(kc_),
          vc_ptr(vc_),
          qk_base_scale(qk_base),
          use_avx10_2(avx10_2),
          q_buf_vec(static_cast<size_t>(16 * p_.head_dim) + 64),
          k_tiles_vec(4 * static_cast<size_t>(16 * p_.head_dim) + 64),
          q_buf(align_ptr_64(q_buf_vec.data())) {
      const size_t k_tile_bytes = static_cast<size_t>(16 * p_.head_dim);
      uint8_t* k_tiles_base = align_ptr_64(k_tiles_vec.data());
      for (int i = 0; i < 4; ++i) {
        k_tiles[i] = k_tiles_base + i * k_tile_bytes;
      }
    }

    void prepare_q(int64_t token, int64_t first_q_head, int32_t m) {
      pack_and_quantize_q_amx_fp8<kv_dtype>(
          p.q_ptr + token * p.q_row_stride + first_q_head * p.q_head_stride,
          p.q_head_stride, m, p.head_dim, qk_base_scale, use_avx10_2, q_buf,
          row_qk_scale);
    }

    void run_block4(int64_t kv_head, int32_t m, int32_t n_blk,
                    const BlockLoc* block_batch, float* running_max,
                    float* running_sum, float* acc_out) {
      run_block4_tile_amx_fp8<kv_dtype>(
          micro_gemm, m, n_blk, p.head_dim, p.block_size, p.kc_block_stride,
          p.kc_head_stride, p.vc_block_stride, p.vc_head_stride, kv_head,
          row_qk_scale, use_avx10_2, q_buf, kc_ptr, vc_ptr, block_batch,
          k_tiles, logits_buf, p_fp8, v_tile_0, v_tile_1, running_max,
          running_sum, acc_out);
    }

    void run_tokens(int64_t kv_head, int32_t m, int32_t n_tok,
                    const BlockLoc* tok_batch, float* running_max,
                    float* running_sum, float* acc_out) {
      run_token_tile_amx_fp8<kv_dtype>(
          micro_gemm, m, n_tok, p.head_dim, p.block_size, p.kc_block_stride,
          p.kc_head_stride, p.vc_block_stride, p.vc_head_stride, kv_head,
          row_qk_scale, use_avx10_2, q_buf, kc_ptr, vc_ptr, tok_batch, k_tiles,
          logits_buf, p_fp8, v_tile_0, v_tile_1, running_max, running_sum,
          acc_out);
    }
  };

  run_qsa_sparse_split_k<16, page_t>(p, v_out_scale, [&]() {
    return Worker(p, kc_ptr, vc_ptr, qk_base_scale, use_avx10_2);
  });
}

#endif  // CPU_CAPABILITY_AMXFP8

template <QsaKvDtype kv_dtype>
void dispatch_qsa_sparse_attention_cpu(const QsaSparseParams& p, QsaIsa qsa_isa,
                                       bool bt_is_i64) {
#ifdef CPU_CAPABILITY_AMXFP8
  if constexpr (kv_dtype != QsaKvDtype::kBf16) {
    if (qsa_isa == QsaIsa::kAmxFp8) {
      if (bt_is_i64) {
        qsa_sparse_attention_cpu_amx_fp8_impl<kv_dtype, int64_t>(p);
      } else {
        qsa_sparse_attention_cpu_amx_fp8_impl<kv_dtype, int32_t>(p);
      }
      return;
    }
  }
#else
  (void)qsa_isa;
#endif
  if (bt_is_i64) {
    qsa_sparse_attention_cpu_impl<kv_dtype, int64_t>(p);
  } else {
    qsa_sparse_attention_cpu_impl<kv_dtype, int32_t>(p);
  }
}

}  // namespace

void qsa_sparse_attention_cpu(
    const at::Tensor& query, const at::Tensor& key_cache,
    const at::Tensor& value_cache, const at::Tensor& block_indices,
    const at::Tensor& block_table, const at::Tensor& token_to_req,
    const at::Tensor& query_positions, const at::Tensor& seq_lens,
    int64_t compress_ratio, double scale, at::Tensor& output,
    double k_scale = 1.0, double v_scale = 1.0,
    const std::string& kv_cache_dtype = "auto",
    const std::string& isa = "amx") {
  const QsaIsa qsa_isa = parse_qsa_isa(isa);
  const QsaKvDtype kv_dtype = parse_qsa_kv_dtype(kv_cache_dtype);

  if (qsa_isa == QsaIsa::kAmxFp8) {
    TORCH_CHECK(amx_fp8_ready(),
                "qsa_sparse_attention_cpu: isa='amx_fp8' requires Intel "
                "AMX-FP8 support");
    TORCH_CHECK(kv_dtype != QsaKvDtype::kBf16,
                "qsa_sparse_attention_cpu: isa='amx_fp8' requires an FP8 "
                "kv_cache_dtype");
  } else {
    static const bool amx_ready = __builtin_cpu_supports("amx-tile") &&
                                  __builtin_cpu_supports("amx-bf16") &&
                                  at::cpu::init_amx();
    TORCH_CHECK(amx_ready,
                "qsa_sparse_attention_cpu requires Intel AMX-BF16 support");
  }

  const float scale_f = static_cast<float>(scale);
  const float k_scale_f = static_cast<float>(k_scale);
  const float v_scale_f = static_cast<float>(v_scale);
  TORCH_CHECK(std::isfinite(scale_f),
              "qsa_sparse_attention_cpu: scale must be finite");
  if (kv_dtype != QsaKvDtype::kBf16) {
    const float eff_factor =
        qsa_isa == QsaIsa::kAmxFp8
            ? (kv_dtype == QsaKvDtype::kFp8E4M3 ? (1.0f / 448.0f)
                                                : (1.0f / 57344.0f))
            : (kv_dtype == QsaKvDtype::kFp8E4M3 ? (1.0f / 256.0f)
                                                : (1.0f / 65536.0f));
    const float eff_k = k_scale_f * eff_factor;
    const float eff_v = v_scale_f * eff_factor;
    TORCH_CHECK(
        std::isfinite(k_scale_f) && eff_k > 0.0f && std::isfinite(v_scale_f) &&
            eff_v > 0.0f && std::isfinite(scale_f * k_scale_f),
        "qsa_sparse_attention_cpu: FP8 k_scale and v_scale must be finite and "
        "positive");
  }

  const auto expected_kv_scalar_type =
      kv_dtype == QsaKvDtype::kBf16 ? at::kBFloat16 : at::kByte;
  TORCH_CHECK(query.dim() == 3 && key_cache.dim() == 4 &&
                  value_cache.sizes() == key_cache.sizes() &&
                  output.sizes() == query.sizes() &&
                  query.scalar_type() == at::kBFloat16 &&
                  key_cache.scalar_type() == expected_kv_scalar_type &&
                  value_cache.scalar_type() == expected_kv_scalar_type &&
                  output.scalar_type() == at::kBFloat16 &&
                  block_indices.dim() == 2 &&
                  block_indices.scalar_type() == at::kInt &&
                  block_table.dim() == 2 && token_to_req.dim() == 1 &&
                  query_positions.dim() == 1 && seq_lens.dim() == 1,
              "qsa_sparse_attention_cpu: invalid tensor ranks or dtypes");

  const int64_t num_tokens = query.size(0);
  const int64_t num_heads = query.size(1);
  const int64_t head_dim = query.size(2);
  const int64_t num_cache_blocks = key_cache.size(0);
  const int64_t num_kv_heads = key_cache.size(1);
  const int64_t block_size = key_cache.size(2);
  const int64_t num_reqs = block_table.size(0);
  const int64_t max_pages = block_table.size(1);
  const int64_t align = qsa_isa == QsaIsa::kAmxFp8 ? 64 : 32;

  TORCH_CHECK(key_cache.size(3) == head_dim && head_dim > 0 &&
                  head_dim % align == 0 && block_size > 0 &&
                  block_size % align == 0 && num_heads > 0 &&
                  num_kv_heads > 0 && num_heads % num_kv_heads == 0 &&
                  block_indices.size(0) == num_tokens &&
                  token_to_req.size(0) == num_tokens &&
                  query_positions.size(0) == num_tokens &&
                  seq_lens.size(0) == num_reqs && compress_ratio > 0 &&
                  compress_ratio <= 32,
              "qsa_sparse_attention_cpu: invalid shapes or alignment");
  TORCH_CHECK(query.stride(2) == 1 && output.stride(2) == 1 &&
                  block_indices.stride(1) == 1 && block_table.stride(1) == 1 &&
                  key_cache.stride(3) == 1 && value_cache.stride(3) == 1 &&
                  key_cache.stride(2) == head_dim &&
                  value_cache.stride(2) == head_dim &&
                  token_to_req.is_contiguous() &&
                  query_positions.is_contiguous() && seq_lens.is_contiguous(),
              "qsa_sparse_attention_cpu: inputs must be contiguous");

  const bool bt_is_i64 =
      check_idx_tensor(block_table, "qsa_sparse_attention_cpu", "block_table");
  const bool req_i64 = check_idx_tensor(
      token_to_req, "qsa_sparse_attention_cpu", "token_to_req");
  const bool pos_i64 = check_idx_tensor(
      query_positions, "qsa_sparse_attention_cpu", "query_positions");
  const bool seq_i64 =
      check_idx_tensor(seq_lens, "qsa_sparse_attention_cpu", "seq_lens");

  if (num_tokens == 0) {
    return;
  }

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

  const QsaSparseParams params{
      query.const_data_ptr<at::BFloat16>(),
      query.stride(0),
      query.stride(1),
      key_cache.const_data_ptr(),
      key_cache.stride(0),
      key_cache.stride(1),
      value_cache.const_data_ptr(),
      value_cache.stride(0),
      value_cache.stride(1),
      block_indices.const_data_ptr<int32_t>(),
      block_indices.stride(0),
      block_table.const_data_ptr(),
      block_table.stride(0),
      row_req.data(),
      row_qpos.data(),
      row_seqlen.data(),
      output.data_ptr<at::BFloat16>(),
      output.stride(0),
      output.stride(1),
      num_tokens,
      num_heads,
      num_kv_heads,
      head_dim,
      num_cache_blocks,
      block_size,
      max_pages,
      block_indices.size(1),
      compress_ratio,
      scale_f,
      k_scale_f,
      v_scale_f,
  };

  switch (kv_dtype) {
    case QsaKvDtype::kBf16:
      dispatch_qsa_sparse_attention_cpu<QsaKvDtype::kBf16>(params, qsa_isa,
                                                           bt_is_i64);
      break;
    case QsaKvDtype::kFp8E4M3:
      dispatch_qsa_sparse_attention_cpu<QsaKvDtype::kFp8E4M3>(params, qsa_isa,
                                                              bt_is_i64);
      break;
    case QsaKvDtype::kFp8E5M2:
      dispatch_qsa_sparse_attention_cpu<QsaKvDtype::kFp8E5M2>(params, qsa_isa,
                                                              bt_is_i64);
      break;
  }
}

void qsa_store_cache_rows_cpu(at::Tensor& cache, const at::Tensor& slot_mapping,
                              const at::Tensor& rows) {
  TORCH_CHECK(cache.dim() == 4 && cache.size(2) == 1 && cache.size(1) > 0 &&
                  slot_mapping.dim() == 1 &&
                  (rows.dim() == 2 || (rows.dim() == 3 && rows.size(1) == 1)) &&
                  rows.scalar_type() == cache.scalar_type() &&
                  rows.size(0) == slot_mapping.size(0) &&
                  rows.size(rows.dim() - 1) == cache.size(3),
              "qsa_store_cache_rows_cpu: invalid tensor shape or dtype");
  TORCH_CHECK(cache.stride(3) == 1 && rows.stride(rows.dim() - 1) == 1 &&
                  slot_mapping.is_contiguous(),
              "qsa_store_cache_rows_cpu: non-contiguous last dim or slots");
  const bool slot_i64 = check_idx_tensor(
      slot_mapping, "qsa_store_cache_rows_cpu", "slot_mapping");
  const int64_t num_rows = slot_mapping.size(0);
  if (num_rows == 0) {
    return;
  }

  const int64_t num_blocks = cache.size(0);
  const int64_t page_size = cache.size(1);
  const int64_t width = cache.size(3);

  const int64_t elem_size = cache.element_size();
  const size_t row_bytes = static_cast<size_t>(width * elem_size);
  const int64_t cache_block_bytes = cache.stride(0) * elem_size;
  const int64_t cache_tok_bytes = cache.stride(1) * elem_size;
  const int64_t rows_stride_bytes = rows.stride(0) * elem_size;
  auto* cache_ptr = reinterpret_cast<uint8_t*>(cache.data_ptr());
  const auto* rows_ptr =
      reinterpret_cast<const uint8_t*>(rows.const_data_ptr());
  const void* slots_ptr = slot_mapping.const_data_ptr();

  auto copy_range = [&](int64_t begin, int64_t end) {
    for (int64_t r = begin; r < end; ++r) {
      const int64_t slot = read_idx(slots_ptr, slot_i64, r);
      if (slot < 0) {
        continue;
      }
      const int64_t blk = slot / page_size;
      if (blk >= num_blocks) {
        continue;
      }
      std::memcpy(cache_ptr + blk * cache_block_bytes +
                      (slot % page_size) * cache_tok_bytes,
                  rows_ptr + r * rows_stride_bytes, row_bytes);
    }
  };
  if (num_rows <= 256) {
    copy_range(0, num_rows);
  } else {
    at::parallel_for(0, num_rows, 64, copy_range);
  }
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> qsa_compress_groups_cpu(
    const at::Tensor& raw_keys, const std::optional<at::Tensor>& raw_positions,
    const at::Tensor& compressor_state_cache,
    const at::Tensor& compressor_state_block_table,
    const at::Tensor& token_to_req, const at::Tensor& query_start_loc,
    const at::Tensor& logical_positions, const at::Tensor& compressed_slots,
    int64_t compress_ratio, const std::optional<at::Tensor>& rope_cache) {
  TORCH_CHECK(compress_ratio > 0 && token_to_req.dim() == 1 &&
                  logical_positions.dim() == 1 && compressed_slots.dim() == 1 &&
                  query_start_loc.dim() == 1 && query_start_loc.size(0) >= 2 &&
                  raw_keys.dim() == 3 && compressor_state_cache.dim() == 4 &&
                  compressor_state_block_table.dim() == 2,
              "qsa_compress_groups_cpu: invalid tensor ranks or ratio");

  const int64_t num_rows = token_to_req.size(0);
  const int64_t num_reqs = query_start_loc.size(0) - 1;
  const int64_t head_dim = raw_keys.size(2);
  const int64_t num_state_blocks = compressor_state_cache.size(0);
  const int64_t ring_capacity = compressor_state_cache.size(1);

  TORCH_CHECK(logical_positions.size(0) == num_rows &&
                  compressed_slots.size(0) == num_rows &&
                  raw_keys.size(0) == num_rows && raw_keys.size(1) == 1 &&
                  raw_keys.scalar_type() == at::kBFloat16 &&
                  ring_capacity >= compress_ratio &&
                  compressor_state_cache.size(2) == 1 &&
                  compressor_state_cache.size(3) == head_dim &&
                  compressor_state_cache.scalar_type() == at::kBFloat16 &&
                  compressor_state_block_table.size(0) >= num_reqs &&
                  compressor_state_block_table.size(1) >= 1,
              "qsa_compress_groups_cpu: tensor shape or dtype mismatch");
  TORCH_CHECK(
      raw_keys.stride(2) == 1 && compressor_state_cache.stride(3) == 1 &&
          token_to_req.is_contiguous() && query_start_loc.is_contiguous() &&
          logical_positions.is_contiguous() && compressed_slots.is_contiguous(),
      "qsa_compress_groups_cpu: inputs must be contiguous");

  const bool req_i64 =
      check_idx_tensor(token_to_req, "qsa_compress_groups_cpu", "token_to_req");
  const bool qsl_i64 = check_idx_tensor(
      query_start_loc, "qsa_compress_groups_cpu", "query_start_loc");
  const bool pos_i64 = check_idx_tensor(
      logical_positions, "qsa_compress_groups_cpu", "logical_positions");
  const bool slot_i64 = check_idx_tensor(
      compressed_slots, "qsa_compress_groups_cpu", "compressed_slots");
  const bool bt_i64 =
      check_idx_tensor(compressor_state_block_table, "qsa_compress_groups_cpu",
                       "compressor_state_block_table");

  const bool use_rope_cache = rope_cache.has_value();
  const int64_t* rp_ptr = nullptr;
  int64_t rp_s0 = 0;
  const int64_t* rc_ptr = nullptr;
  int64_t rc_s0 = 0;
  int64_t rc_s1 = 0;
  if (use_rope_cache) {
    TORCH_CHECK(raw_positions.has_value(),
                "qsa_compress_groups_cpu: raw_positions required with "
                "rope_cache");
    const auto& rp = *raw_positions;
    const auto& rc = *rope_cache;
    TORCH_CHECK(rp.dim() == 3 && rp.size(0) == num_rows && rp.size(2) == 3 &&
                    rp.scalar_type() == at::kLong && rp.stride(2) == 1 &&
                    rc.dim() == 4 && rc.size(0) == num_state_blocks &&
                    rc.size(1) == ring_capacity && rc.size(3) == 3 &&
                    rc.scalar_type() == at::kLong && rc.stride(3) == 1,
                "qsa_compress_groups_cpu: rope_cache/raw_positions mismatch");
    rp_ptr = rp.const_data_ptr<int64_t>();
    rp_s0 = rp.stride(0);
    rc_ptr = rc.const_data_ptr<int64_t>();
    rc_s0 = rc.stride(0);
    rc_s1 = rc.stride(1);
  }

  struct ValidRow {
    int64_t row;
    int64_t req;
    int64_t q_start;
    int64_t q_end;
    int64_t end_pos;
    int64_t slot;
  };
  std::vector<ValidRow> valid;
  valid.reserve(static_cast<size_t>(num_rows / compress_ratio + 1));

  const void* req_ptr = token_to_req.const_data_ptr();
  const void* qsl_ptr = query_start_loc.const_data_ptr();
  const void* pos_ptr = logical_positions.const_data_ptr();
  const void* slot_ptr = compressed_slots.const_data_ptr();
  for (int64_t r = 0; r < num_rows; ++r) {
    const int64_t slot = read_idx(slot_ptr, slot_i64, r);
    if (slot < 0) {
      continue;
    }
    const int64_t req = read_idx(req_ptr, req_i64, r);
    if (req < 0 || req >= num_reqs) {
      continue;
    }
    const int64_t q_start = read_idx(qsl_ptr, qsl_i64, req);
    const int64_t q_end = read_idx(qsl_ptr, qsl_i64, req + 1);
    if (r < q_start || r >= q_end) {
      continue;
    }
    const int64_t end_pos = read_idx(pos_ptr, pos_i64, r);
    if (end_pos < compress_ratio - 1) {
      continue;
    }
    valid.push_back({r, req, q_start, q_end, end_pos, slot});
  }

  const int64_t num_valid = static_cast<int64_t>(valid.size());
  const auto i64_opts = raw_keys.options().dtype(at::kLong);
  at::Tensor pooled = at::empty({num_valid, 1, head_dim}, raw_keys.options());
  at::Tensor first_positions = at::empty({num_valid, 3}, i64_opts);
  at::Tensor out_slots = at::empty({num_valid}, i64_opts);
  if (num_valid == 0) {
    return {pooled, first_positions, out_slots};
  }

  const auto* rk_ptr = raw_keys.const_data_ptr<at::BFloat16>();
  const int64_t rk_s0 = raw_keys.stride(0);
  const auto* sc_ptr = compressor_state_cache.const_data_ptr<at::BFloat16>();
  const int64_t sc_s0 = compressor_state_cache.stride(0);
  const int64_t sc_s1 = compressor_state_cache.stride(1);
  const void* bt_ptr = compressor_state_block_table.const_data_ptr();
  const int64_t bt_s0 = compressor_state_block_table.stride(0);

  auto* pooled_ptr = pooled.data_ptr<at::BFloat16>();
  auto* fp_ptr = first_positions.data_ptr<int64_t>();
  auto* out_slots_ptr = out_slots.data_ptr<int64_t>();
  const float inv_ratio = 1.0f / static_cast<float>(compress_ratio);
  const __m512 v_inv = _mm512_set1_ps(inv_ratio);

  auto compress_range = [&](int64_t begin, int64_t end) {
    c10::SmallVector<const at::BFloat16*, 8> src_ptrs;
    for (int64_t idx = begin; idx < end; ++idx) {
      const ValidRow& v = valid[idx];
      out_slots_ptr[idx] = v.slot;
      const int64_t chunk_start_pos = v.end_pos - (v.row - v.q_start);
      const int64_t state_blk = read_idx(bt_ptr, bt_i64, v.req * bt_s0);
      const bool valid_state = state_blk >= 0 && state_blk < num_state_blocks;

      src_ptrs.clear();
      for (int64_t g = 0; g < compress_ratio; ++g) {
        const int64_t pos = v.end_pos - (compress_ratio - 1 - g);
        if (pos >= chunk_start_pos) {
          const int64_t raw_row = v.q_start + (pos - chunk_start_pos);
          if (raw_row >= v.q_start && raw_row < v.q_end && raw_row < num_rows) {
            src_ptrs.push_back(rk_ptr + raw_row * rk_s0);
          }
        } else if (valid_state) {
          src_ptrs.push_back(sc_ptr + state_blk * sc_s0 +
                             (pos % ring_capacity) * sc_s1);
        }
      }

      auto* dst = pooled_ptr + idx * head_dim;
      int64_t d = 0;
      for (; d + 16 <= head_dim; d += 16) {
        __m512 acc = _mm512_setzero_ps();
        for (const at::BFloat16* src : src_ptrs) {
          acc = _mm512_add_ps(acc,
                              CVT_BF16_TO_FP32(_mm256_loadu_si256(
                                  reinterpret_cast<const __m256i*>(src + d))));
        }
        _mm256_storeu_si256(
            reinterpret_cast<__m256i*>(dst + d),
            (__m256i)(_mm512_cvtneps_pbh(_mm512_mul_ps(acc, v_inv))));
      }
      for (; d < head_dim; ++d) {
        float acc = 0.0f;
        for (const at::BFloat16* src : src_ptrs) {
          acc += static_cast<float>(src[d]);
        }
        dst[d] = static_cast<at::BFloat16>(acc * inv_ratio);
      }

      int64_t* pos_dst = fp_ptr + idx * 3;
      const int64_t first_pos = v.end_pos - compress_ratio + 1;
      if (!use_rope_cache) {
        pos_dst[0] = first_pos;
        pos_dst[1] = first_pos;
        pos_dst[2] = first_pos;
      } else if (first_pos >= chunk_start_pos) {
        const int64_t raw_first_row = v.q_start + (first_pos - chunk_start_pos);
        if (raw_first_row >= v.q_start && raw_first_row < v.q_end &&
            raw_first_row < num_rows) {
          const int64_t* rp_src = rp_ptr + raw_first_row * rp_s0;
          pos_dst[0] = rp_src[0];
          pos_dst[1] = rp_src[1];
          pos_dst[2] = rp_src[2];
        } else {
          pos_dst[0] = 0;
          pos_dst[1] = 0;
          pos_dst[2] = 0;
        }
      } else if (valid_state) {
        const int64_t* rc_src =
            rc_ptr + state_blk * rc_s0 + (first_pos % ring_capacity) * rc_s1;
        pos_dst[0] = rc_src[0];
        pos_dst[1] = rc_src[1];
        pos_dst[2] = rc_src[2];
      } else {
        pos_dst[0] = 0;
        pos_dst[1] = 0;
        pos_dst[2] = 0;
      }
    }
  };
  if (num_valid <= 64) {
    compress_range(0, num_valid);
  } else {
    at::parallel_for(0, num_valid, 16, compress_range);
  }

  return {pooled, first_positions, out_slots};
}
