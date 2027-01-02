// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#ifndef CPU_ATTN_SVE_BFMMLA_HPP
#define CPU_ATTN_SVE_BFMMLA_HPP

#include "../neon/cpu_attn_neon_bfmmla.hpp"

#if defined(CPU_CAPABILITY_SVE256)
  #include <arm_sve.h>
#endif

namespace cpu_attention {

#if defined(CPU_CAPABILITY_SVE256)
// SVE256 counterpart of BfmmlaGemm with the same A, B and C layouts. A 256-bit
// svbfmmla holds two 128-bit segments, so it produces a 2x4 tile of C.
class BfmmlaGemmSVE {
 public:
  static constexpr int32_t KTile = 4;
  static constexpr int32_t NTile = 8;
  static constexpr int32_t MaxRows = 8;
  static constexpr int32_t NPanel = 32;

  FORCE_INLINE static void gemm(const c10::BFloat16* __restrict__ a,
                                const c10::BFloat16* __restrict__ b,
                                float* __restrict__ c, const int32_t m,
                                const int32_t n, const int32_t k,
                                const int64_t a_pair_stride,
                                const int64_t b_n_group_stride,
                                const int64_t b_k_group_stride,
                                const int64_t ldc, const bool accumulate) {
    const auto* a_ptr = reinterpret_cast<const bfloat16_t*>(a);
    const auto* b_ptr = reinterpret_cast<const bfloat16_t*>(b);

    for (int32_t n_idx = 0; n_idx < n; n_idx += NPanel) {
      const auto* b_panel = b_ptr + (n_idx / NTile) * b_n_group_stride;
      float* c_panel = c + n_idx;

      // Preserve these ranges so inactive row pairs are optimized away.
      if (m <= 2) {
        gemm_4x32(a_ptr, b_panel, c_panel, m, k, a_pair_stride,
                  b_n_group_stride, b_k_group_stride, ldc, accumulate);
      } else if (m <= 4) {
        gemm_4x32(a_ptr, b_panel, c_panel, m, k, a_pair_stride,
                  b_n_group_stride, b_k_group_stride, ldc, accumulate);
      } else if (m <= 6) {
        gemm_8x32(a_ptr, b_panel, c_panel, m, k, a_pair_stride,
                  b_n_group_stride, b_k_group_stride, ldc, accumulate);
      } else {
        gemm_8x32(a_ptr, b_panel, c_panel, m, k, a_pair_stride,
                  b_n_group_stride, b_k_group_stride, ldc, accumulate);
      }
    }
  }

 private:
  // Rows r and r + 1 of 8 columns of C, in svbfmmla tile order:
  // cols0_3 = [r0c0 r0c1 r1c0 r1c1 | r0c2 r0c3 r1c2 r1c3], likewise cols4_7.
  FORCE_INLINE static void init_accumulators(
      svfloat32_t& cols0_3, svfloat32_t& cols4_7, const float* __restrict__ c,
      const int64_t ldc, const int32_t rows, const bool accumulate) {
    if (!accumulate || rows == 0) {
      cols0_3 = svdup_n_f32(0.0f);
      cols4_7 = svdup_n_f32(0.0f);
      return;
    }

    const svbool_t all = svptrue_b32();
    const svfloat64_t row0 = svreinterpret_f64_f32(svld1_f32(all, c));
    const svfloat64_t row1 =
        (rows == 2) ? svreinterpret_f64_f32(svld1_f32(all, c + ldc))
                    : svdup_n_f64(0.0);
    cols0_3 = svreinterpret_f32_f64(svzip1_f64(row0, row1));
    cols4_7 = svreinterpret_f32_f64(svzip2_f64(row0, row1));
  }

  FORCE_INLINE static void store_accumulators(const svfloat32_t cols0_3,
                                              const svfloat32_t cols4_7,
                                              float* __restrict__ c,
                                              const int64_t ldc,
                                              const int32_t rows) {
    if (rows == 0) {
      return;
    }

    const svbool_t all = svptrue_b32();
    const svfloat64_t lo = svreinterpret_f64_f32(cols0_3);
    const svfloat64_t hi = svreinterpret_f64_f32(cols4_7);
    svst1_f32(all, c, svreinterpret_f32_f64(svuzp1_f64(lo, hi)));
    if (rows == 2) {
      svst1_f32(all, c + ldc, svreinterpret_f32_f64(svuzp2_f64(lo, hi)));
    }
  }

  // Replicates the 2x4 A tile to both segments.
  FORCE_INLINE static svbfloat16_t load_a_pair(const bfloat16_t* __restrict__ a,
                                               const int32_t rows) {
    if (rows == 0) {
      return svreinterpret_bf16_u16(svdup_n_u16(0));
    }
    // Packed A reserves both rows for an M tail.
    return svld1rq_bf16(svptrue_b16(), a);
  }

  FORCE_INLINE static void gemm_4x32(const bfloat16_t* __restrict__ a,
                                     const bfloat16_t* __restrict__ b,
                                     float* __restrict__ c, const int32_t m,
                                     const int32_t k,
                                     const int64_t a_pair_stride,
                                     const int64_t b_n_group_stride,
                                     const int64_t b_k_group_stride,
                                     const int64_t ldc, const bool accumulate) {
    const int32_t rows01 = std::min(2, std::max(0, m));
    const int32_t rows23 = std::min(2, std::max(0, m - 2));
    svfloat32_t acc01_0, acc01_4, acc01_8, acc01_12;
    svfloat32_t acc01_16, acc01_20, acc01_24, acc01_28;
    svfloat32_t acc23_0, acc23_4, acc23_8, acc23_12;
    svfloat32_t acc23_16, acc23_20, acc23_24, acc23_28;
    init_accumulators(acc01_0, acc01_4, c, ldc, rows01, accumulate);
    init_accumulators(acc01_8, acc01_12, c + 8, ldc, rows01, accumulate);
    init_accumulators(acc01_16, acc01_20, c + 16, ldc, rows01, accumulate);
    init_accumulators(acc01_24, acc01_28, c + 24, ldc, rows01, accumulate);
    init_accumulators(acc23_0, acc23_4, c + 2 * ldc, ldc, rows23, accumulate);
    init_accumulators(acc23_8, acc23_12, c + 2 * ldc + 8, ldc, rows23,
                      accumulate);
    init_accumulators(acc23_16, acc23_20, c + 2 * ldc + 16, ldc, rows23,
                      accumulate);
    init_accumulators(acc23_24, acc23_28, c + 2 * ldc + 24, ldc, rows23,
                      accumulate);

    const svbool_t all = svptrue_b16();
    const bfloat16_t* a01 = a;
    const bfloat16_t* a23 = a + a_pair_stride;
    const bfloat16_t* b0 = b;
    const bfloat16_t* b1 = b + b_n_group_stride;
    const bfloat16_t* b2 = b + 2 * b_n_group_stride;
    const bfloat16_t* b3 = b + 3 * b_n_group_stride;

  #pragma GCC unroll 4
    for (int32_t k_idx = 0; k_idx < k; k_idx += KTile) {
      const svbfloat16_t av01 = load_a_pair(a01, rows01);
      const svbfloat16_t av23 = load_a_pair(a23, rows23);
      const svbfloat16_t b0_3 = svld1_bf16(all, b0);
      const svbfloat16_t b4_7 = svld1_bf16(all, b0 + 2 * NTile);
      const svbfloat16_t b8_11 = svld1_bf16(all, b1);
      const svbfloat16_t b12_15 = svld1_bf16(all, b1 + 2 * NTile);
      const svbfloat16_t b16_19 = svld1_bf16(all, b2);
      const svbfloat16_t b20_23 = svld1_bf16(all, b2 + 2 * NTile);
      const svbfloat16_t b24_27 = svld1_bf16(all, b3);
      const svbfloat16_t b28_31 = svld1_bf16(all, b3 + 2 * NTile);

      acc01_0 = svbfmmla_f32(acc01_0, av01, b0_3);
      acc23_0 = svbfmmla_f32(acc23_0, av23, b0_3);
      acc01_4 = svbfmmla_f32(acc01_4, av01, b4_7);
      acc23_4 = svbfmmla_f32(acc23_4, av23, b4_7);
      acc01_8 = svbfmmla_f32(acc01_8, av01, b8_11);
      acc23_8 = svbfmmla_f32(acc23_8, av23, b8_11);
      acc01_12 = svbfmmla_f32(acc01_12, av01, b12_15);
      acc23_12 = svbfmmla_f32(acc23_12, av23, b12_15);
      acc01_16 = svbfmmla_f32(acc01_16, av01, b16_19);
      acc23_16 = svbfmmla_f32(acc23_16, av23, b16_19);
      acc01_20 = svbfmmla_f32(acc01_20, av01, b20_23);
      acc23_20 = svbfmmla_f32(acc23_20, av23, b20_23);
      acc01_24 = svbfmmla_f32(acc01_24, av01, b24_27);
      acc23_24 = svbfmmla_f32(acc23_24, av23, b24_27);
      acc01_28 = svbfmmla_f32(acc01_28, av01, b28_31);
      acc23_28 = svbfmmla_f32(acc23_28, av23, b28_31);

      a01 += 2 * KTile;
      a23 += 2 * KTile;
      b0 += b_k_group_stride;
      b1 += b_k_group_stride;
      b2 += b_k_group_stride;
      b3 += b_k_group_stride;
    }

    store_accumulators(acc01_0, acc01_4, c, ldc, rows01);
    store_accumulators(acc01_8, acc01_12, c + 8, ldc, rows01);
    store_accumulators(acc01_16, acc01_20, c + 16, ldc, rows01);
    store_accumulators(acc01_24, acc01_28, c + 24, ldc, rows01);
    store_accumulators(acc23_0, acc23_4, c + 2 * ldc, ldc, rows23);
    store_accumulators(acc23_8, acc23_12, c + 2 * ldc + 8, ldc, rows23);
    store_accumulators(acc23_16, acc23_20, c + 2 * ldc + 16, ldc, rows23);
    store_accumulators(acc23_24, acc23_28, c + 2 * ldc + 24, ldc, rows23);
  }

  // Two 8x16 halves: 16 accumulators each keep the tile within the 32 Z
  // registers.
  FORCE_INLINE static void gemm_8x32(const bfloat16_t* __restrict__ a,
                                     const bfloat16_t* __restrict__ b,
                                     float* __restrict__ c, const int32_t m,
                                     const int32_t k,
                                     const int64_t a_pair_stride,
                                     const int64_t b_n_group_stride,
                                     const int64_t b_k_group_stride,
                                     const int64_t ldc, const bool accumulate) {
    gemm_8x16(a, b, c, m, k, a_pair_stride, b_n_group_stride, b_k_group_stride,
              ldc, accumulate);
    gemm_8x16(a, b + 2 * b_n_group_stride, c + 2 * NTile, m, k, a_pair_stride,
              b_n_group_stride, b_k_group_stride, ldc, accumulate);
  }

  FORCE_INLINE static void gemm_8x16(const bfloat16_t* __restrict__ a,
                                     const bfloat16_t* __restrict__ b,
                                     float* __restrict__ c, const int32_t m,
                                     const int32_t k,
                                     const int64_t a_pair_stride,
                                     const int64_t b_n_group_stride,
                                     const int64_t b_k_group_stride,
                                     const int64_t ldc, const bool accumulate) {
    const int32_t rows01 = std::min(2, std::max(0, m));
    const int32_t rows23 = std::min(2, std::max(0, m - 2));
    const int32_t rows45 = std::min(2, std::max(0, m - 4));
    const int32_t rows67 = std::min(2, std::max(0, m - 6));
    svfloat32_t acc01_0, acc01_4, acc01_8, acc01_12;
    svfloat32_t acc23_0, acc23_4, acc23_8, acc23_12;
    svfloat32_t acc45_0, acc45_4, acc45_8, acc45_12;
    svfloat32_t acc67_0, acc67_4, acc67_8, acc67_12;
    init_accumulators(acc01_0, acc01_4, c, ldc, rows01, accumulate);
    init_accumulators(acc01_8, acc01_12, c + 8, ldc, rows01, accumulate);
    init_accumulators(acc23_0, acc23_4, c + 2 * ldc, ldc, rows23, accumulate);
    init_accumulators(acc23_8, acc23_12, c + 2 * ldc + 8, ldc, rows23,
                      accumulate);
    init_accumulators(acc45_0, acc45_4, c + 4 * ldc, ldc, rows45, accumulate);
    init_accumulators(acc45_8, acc45_12, c + 4 * ldc + 8, ldc, rows45,
                      accumulate);
    init_accumulators(acc67_0, acc67_4, c + 6 * ldc, ldc, rows67, accumulate);
    init_accumulators(acc67_8, acc67_12, c + 6 * ldc + 8, ldc, rows67,
                      accumulate);

    const svbool_t all = svptrue_b16();
    const bfloat16_t* a01 = a;
    const bfloat16_t* a23 = a + a_pair_stride;
    const bfloat16_t* a45 = a + 2 * a_pair_stride;
    const bfloat16_t* a67 = a + 3 * a_pair_stride;
    const bfloat16_t* b0 = b;
    const bfloat16_t* b1 = b + b_n_group_stride;

  #pragma GCC unroll 4
    for (int32_t k_idx = 0; k_idx < k; k_idx += KTile) {
      const svbfloat16_t av01 = load_a_pair(a01, rows01);
      const svbfloat16_t av23 = load_a_pair(a23, rows23);
      const svbfloat16_t av45 = load_a_pair(a45, rows45);
      const svbfloat16_t av67 = load_a_pair(a67, rows67);
      const svbfloat16_t b0_3 = svld1_bf16(all, b0);
      const svbfloat16_t b4_7 = svld1_bf16(all, b0 + 2 * NTile);
      const svbfloat16_t b8_11 = svld1_bf16(all, b1);
      const svbfloat16_t b12_15 = svld1_bf16(all, b1 + 2 * NTile);

      acc01_0 = svbfmmla_f32(acc01_0, av01, b0_3);
      acc23_0 = svbfmmla_f32(acc23_0, av23, b0_3);
      acc45_0 = svbfmmla_f32(acc45_0, av45, b0_3);
      acc67_0 = svbfmmla_f32(acc67_0, av67, b0_3);
      acc01_4 = svbfmmla_f32(acc01_4, av01, b4_7);
      acc23_4 = svbfmmla_f32(acc23_4, av23, b4_7);
      acc45_4 = svbfmmla_f32(acc45_4, av45, b4_7);
      acc67_4 = svbfmmla_f32(acc67_4, av67, b4_7);
      acc01_8 = svbfmmla_f32(acc01_8, av01, b8_11);
      acc23_8 = svbfmmla_f32(acc23_8, av23, b8_11);
      acc45_8 = svbfmmla_f32(acc45_8, av45, b8_11);
      acc67_8 = svbfmmla_f32(acc67_8, av67, b8_11);
      acc01_12 = svbfmmla_f32(acc01_12, av01, b12_15);
      acc23_12 = svbfmmla_f32(acc23_12, av23, b12_15);
      acc45_12 = svbfmmla_f32(acc45_12, av45, b12_15);
      acc67_12 = svbfmmla_f32(acc67_12, av67, b12_15);

      a01 += 2 * KTile;
      a23 += 2 * KTile;
      a45 += 2 * KTile;
      a67 += 2 * KTile;
      b0 += b_k_group_stride;
      b1 += b_k_group_stride;
    }

    store_accumulators(acc01_0, acc01_4, c, ldc, rows01);
    store_accumulators(acc01_8, acc01_12, c + 8, ldc, rows01);
    store_accumulators(acc23_0, acc23_4, c + 2 * ldc, ldc, rows23);
    store_accumulators(acc23_8, acc23_12, c + 2 * ldc + 8, ldc, rows23);
    store_accumulators(acc45_0, acc45_4, c + 4 * ldc, ldc, rows45);
    store_accumulators(acc45_8, acc45_12, c + 4 * ldc + 8, ldc, rows45);
    store_accumulators(acc67_0, acc67_4, c + 6 * ldc, ldc, rows67);
    store_accumulators(acc67_8, acc67_12, c + 6 * ldc + 8, ldc, rows67);
  }
};

template <typename kv_cache_t, int32_t BlockTokens, int32_t HeadDim>
class TileGemmSVEBFMMLA {
 public:
  template <AttentionGemmPhase phase, int32_t head_dim_ct>
  FORCE_INLINE static void gemm(const int32_t m_size, void* __restrict__ a_tile,
                                kv_cache_t* __restrict__ b_tile,
                                float* __restrict__ c_tile, const int64_t lda,
                                [[maybe_unused]] const int64_t ldb,
                                const int64_t ldc, const int32_t block_size,
                                const int32_t dynamic_k_size,
                                const bool accum_c) {
    using Gemm = BfmmlaGemmSVE;
    static_assert(BlockTokens % Gemm::NPanel == 0);
    static_assert(HeadDim % Gemm::NPanel == 0);
    if constexpr (head_dim_ct >= 0) {
      static_assert(head_dim_ct == HeadDim);
    }
    // Both caches store B as [n group][k group][KTile x NTile].
    constexpr int64_t b_k_group_stride = Gemm::KTile * Gemm::NTile;

    const auto* a = reinterpret_cast<const c10::BFloat16*>(a_tile);
    if constexpr (phase == AttentionGemmPhase::QK) {
      constexpr int64_t b_n_group_stride =
          (HeadDim / Gemm::KTile) * b_k_group_stride;

      for (int32_t row = 0; row < m_size; row += Gemm::MaxRows) {
        const int32_t panel_m = std::min(Gemm::MaxRows, m_size - row);
        Gemm::gemm(a + row * HeadDim, b_tile, c_tile + row * ldc, panel_m,
                   BlockTokens, HeadDim, 2 * HeadDim, b_n_group_stride,
                   b_k_group_stride, ldc, accum_c);
      }
    } else {
      const int64_t b_n_group_stride =
          (block_size / Gemm::KTile) * b_k_group_stride;

      for (int32_t row = 0; row < m_size; row += Gemm::MaxRows) {
        const int32_t panel_m = std::min(Gemm::MaxRows, m_size - row);
        Gemm::gemm(a + row * lda, b_tile, c_tile + row * ldc, panel_m, HeadDim,
                   dynamic_k_size, 2 * lda, b_n_group_stride, b_k_group_stride,
                   ldc, accum_c);
      }
    }
  }
};
#endif  // CPU_CAPABILITY_SVE256

// Reuses the NEON BFMMLA backend (cache layouts, Q packing, probability
// store); SVE256 builds only replace its GEMM.
template <int64_t block_size_alignment, ISA isa_type, int64_t head_dim>
class AttentionImplSVEBFMMLA
    : public AttentionImplNEONBFMMLA<block_size_alignment, isa_type, head_dim> {
#if defined(CPU_CAPABILITY_SVE256)
  using base_t =
      AttentionImplNEONBFMMLA<block_size_alignment, isa_type, head_dim>;

 public:
  // Named by DEFINE_CPU_ATTENTION_PARAMS, which cannot see dependent bases.
  using q_buffer_t = typename base_t::q_buffer_t;
  using kv_cache_t = typename base_t::kv_cache_t;
  using logits_buffer_t = typename base_t::logits_buffer_t;

  template <template <typename tile_gemm_t> typename attention>
  FORCE_INLINE void execute_attention(DEFINE_CPU_ATTENTION_PARAMS) {
    attention<TileGemmSVEBFMMLA<kv_cache_t,
                                static_cast<int32_t>(block_size_alignment),
                                static_cast<int32_t>(head_dim)>>
        attention_iteration;
    attention_iteration(CPU_ATTENTION_PARAMS);
  }
#endif
};

}  // namespace cpu_attention

#endif  // CPU_ATTN_SVE_BFMMLA_HPP
