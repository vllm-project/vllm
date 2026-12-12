// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#ifndef CPU_ATTN_SVE_HPP
#define CPU_ATTN_SVE_HPP

#include <arm_sve.h>

#include <type_traits>

#include "../neon/cpu_attn_neon.hpp"
#ifdef ARM_BF16_SUPPORT
  #include "cpu_attn_sve_bfmmla.hpp"
#endif

namespace cpu_attention {

namespace {

FORCE_INLINE svfloat32_t sve_load_as_f32(const float* p, svbool_t pg) {
  return svld1_f32(pg, p);
}

FORCE_INLINE svfloat32_t sve_load_as_f32(const c10::Half* p, svbool_t pg) {
  // ld1h into 32-bit lanes puts each fp16 in bits [15:0], where fcvt reads it.
  const svuint32_t u = svld1uh_u32(pg, reinterpret_cast<const uint16_t*>(p));
  return svcvt_f32_f16_x(pg, svreinterpret_f16_u32(u));
}

FORCE_INLINE svfloat32_t sve_load_as_f32(const c10::BFloat16* p, svbool_t pg) {
  const svuint32_t u = svld1uh_u32(pg, reinterpret_cast<const uint16_t*>(p));
  return svreinterpret_f32_u32(svlsl_n_u32_x(pg, u, 16));
}

#if defined(CPU_CAPABILITY_SVE256)

  // clang-format off
  #define SVE_FOR_EACH_ROW(X)                                   \
    X(0, c0l, c0h) X(1, c1l, c1h) X(2, c2l, c2h) X(3, c3l, c3h) \
    X(4, c4l, c4h) X(5, c5l, c5h) X(6, c6l, c6h) X(7, c7l, c7h)
// clang-format on

// C[M, 8 * NV] (+)= A[M, K] * B[K, 8 * NV]
template <int32_t M, int32_t NV, typename kv_cache_t>
FORCE_INLINE void gemm_micro_sve256(const float* __restrict__ A,
                                    const kv_cache_t* __restrict__ B,
                                    float* __restrict__ C, const int64_t lda,
                                    const int64_t ldb, const int64_t ldc,
                                    const int32_t K, const bool accumulate) {
  static_assert(1 <= M && M <= 8 && (NV == 1 || NV == 2));
  constexpr bool kIsFloat = std::is_same_v<kv_cache_t, float>;
  const svbool_t pg = svptrue_b32();

  svfloat32_t c0l, c0h, c1l, c1h, c2l, c2h, c3l, c3h;
  svfloat32_t c4l, c4h, c5l, c5h, c6l, c6h, c7l, c7h;
  #define SVE_INIT(I, CL, CH)                                       \
    if constexpr (M > (I)) {                                        \
      const float* c = C + (int64_t)(I) * ldc;                      \
      CL = accumulate ? svld1_f32(pg, c) : svdup_n_f32(0.0f);       \
      if constexpr (NV == 2)                                        \
        CH = accumulate ? svld1_f32(pg, c + 8) : svdup_n_f32(0.0f); \
    }
  SVE_FOR_EACH_ROW(SVE_INIT)
  #undef SVE_INIT

  int32_t k = 0;
  for (; k + 3 < K; k += 4) {
    const kv_cache_t* b = B + (int64_t)k * ldb;
    const svfloat32_t b0l = sve_load_as_f32(b, pg);
    const svfloat32_t b1l = sve_load_as_f32(b + ldb, pg);
    const svfloat32_t b2l = sve_load_as_f32(b + 2 * ldb, pg);
    const svfloat32_t b3l = sve_load_as_f32(b + 3 * ldb, pg);
    svfloat32_t b0h, b1h, b2h, b3h;
    if constexpr (NV == 2) {
      b0h = sve_load_as_f32(b + 8, pg);
      b1h = sve_load_as_f32(b + ldb + 8, pg);
      b2h = sve_load_as_f32(b + 2 * ldb + 8, pg);
      b3h = sve_load_as_f32(b + 3 * ldb + 8, pg);
    }
  #define SVE_FMLA4(CC, B0, B1, B2, B3)     \
    if constexpr (kIsFloat) {               \
      CC = svmla_lane_f32(CC, B0, aq, 0);   \
      CC = svmla_lane_f32(CC, B1, aq, 1);   \
      CC = svmla_lane_f32(CC, B2, aq, 2);   \
      CC = svmla_lane_f32(CC, B3, aq, 3);   \
    } else {                                \
      CC = svmla_n_f32_x(pg, CC, B0, a[0]); \
      CC = svmla_n_f32_x(pg, CC, B1, a[1]); \
      CC = svmla_n_f32_x(pg, CC, B2, a[2]); \
      CC = svmla_n_f32_x(pg, CC, B3, a[3]); \
    }
  #define SVE_FMA4(I, CL, CH)                          \
    if constexpr (M > (I)) {                           \
      const float* a = A + (int64_t)(I) * lda + k;     \
      [[maybe_unused]] svfloat32_t aq;                 \
      if constexpr (kIsFloat) aq = svld1rq_f32(pg, a); \
      SVE_FMLA4(CL, b0l, b1l, b2l, b3l)                \
      if constexpr (NV == 2) {                         \
        SVE_FMLA4(CH, b0h, b1h, b2h, b3h)              \
      }                                                \
    }
    SVE_FOR_EACH_ROW(SVE_FMA4)
  #undef SVE_FMA4
  #undef SVE_FMLA4
  }

  for (; k < K; ++k) {
    const kv_cache_t* b = B + (int64_t)k * ldb;
    const svfloat32_t bl = sve_load_as_f32(b, pg);
    svfloat32_t bh;
    if constexpr (NV == 2) bh = sve_load_as_f32(b + 8, pg);
  #define SVE_FMA1(I, CL, CH)                                   \
    if constexpr (M > (I)) {                                    \
      const float a = A[(int64_t)(I) * lda + k];                \
      CL = svmla_n_f32_x(pg, CL, bl, a);                        \
      if constexpr (NV == 2) CH = svmla_n_f32_x(pg, CH, bh, a); \
    }
    SVE_FOR_EACH_ROW(SVE_FMA1)
  #undef SVE_FMA1
  }

  #define SVE_STORE(I, CL, CH)                         \
    if constexpr (M > (I)) {                           \
      float* c = C + (int64_t)(I) * ldc;               \
      svst1_f32(pg, c, CL);                            \
      if constexpr (NV == 2) svst1_f32(pg, c + 8, CH); \
    }
  SVE_FOR_EACH_ROW(SVE_STORE)
  #undef SVE_STORE
}

  #undef SVE_FOR_EACH_ROW

template <int32_t N, typename kv_cache_t>
FORCE_INLINE void gemm_macro_sve(const float* __restrict__ A,
                                 const kv_cache_t* __restrict__ B,
                                 float* __restrict__ C, const int32_t M,
                                 const int32_t K, const int64_t lda,
                                 const int64_t ldb, const int64_t ldc,
                                 const bool accumulate) {
  // fp16/bf16 are bound by widening B; only fp32 gains from wider tiles.
  constexpr int32_t NV = std::is_same_v<kv_cache_t, float> ? 2 : 1;
  static_assert(N % (8 * NV) == 0);
  for (int32_t m = 0; m < M;) {
    const int32_t rows = M - m >= 8 ? 8 : M - m >= 4 ? 4 : M - m >= 2 ? 2 : 1;
    const float* Ab = A + (int64_t)m * lda;
    float* Cb = C + (int64_t)m * ldc;
    for (int32_t n = 0; n < N; n += 8 * NV) {
      switch (rows) {
        case 8:
          gemm_micro_sve256<8, NV>(Ab, B + n, Cb + n, lda, ldb, ldc, K,
                                   accumulate);
          break;
        case 4:
          gemm_micro_sve256<4, NV>(Ab, B + n, Cb + n, lda, ldb, ldc, K,
                                   accumulate);
          break;
        case 2:
          gemm_micro_sve256<2, NV>(Ab, B + n, Cb + n, lda, ldb, ldc, K,
                                   accumulate);
          break;
        default:
          gemm_micro_sve256<1, NV>(Ab, B + n, Cb + n, lda, ldb, ldc, K,
                                   accumulate);
          break;
      }
    }
    m += rows;
  }
}

#else

template <int32_t N, typename kv_cache_t>
FORCE_INLINE void gemm_macro_sve(const float* __restrict__ A,
                                 const kv_cache_t* __restrict__ B,
                                 float* __restrict__ C, const int32_t M,
                                 const int32_t K, const int64_t lda,
                                 const int64_t ldb, const int64_t ldc,
                                 const bool accumulate) {
  const int32_t vl = static_cast<int32_t>(svcntw());
  for (int32_t m = 0; m < M; ++m) {
    const float* Ar = A + (int64_t)m * lda;
    float* Cr = C + (int64_t)m * ldc;
    for (int32_t n = 0; n < N; n += vl) {
      const svbool_t pg = svwhilelt_b32(n, N);
      svfloat32_t acc = accumulate ? svld1_f32(pg, Cr + n) : svdup_n_f32(0.0f);
      for (int32_t k = 0; k < K; ++k) {
        const svfloat32_t b = sve_load_as_f32(B + (int64_t)k * ldb + n, pg);
        acc = svmla_n_f32_x(pg, acc, b, Ar[k]);
      }
      svst1_f32(pg, Cr + n, acc);
    }
  }
}

#endif  // CPU_CAPABILITY_SVE256

template <typename kv_cache_t, int32_t kBlockCols, int32_t kHeadCols>
class TileGemmSVE {
 public:
  template <AttentionGemmPhase phase, int32_t k_size>
  FORCE_INLINE static void gemm(const int32_t m_size,
                                float* __restrict__ a_tile,
                                kv_cache_t* __restrict__ b_tile,
                                float* __restrict__ c_tile, const int64_t lda,
                                const int64_t ldb, const int64_t ldc,
                                [[maybe_unused]] const int32_t block_size,
                                const int32_t dynamic_k_size,
                                const bool accum_c) {
    if constexpr (phase == AttentionGemmPhase::QK) {
      gemm_macro_sve<kBlockCols>(a_tile, b_tile, c_tile, m_size, k_size, lda,
                                 ldb, ldc, accum_c);
    } else {
      gemm_macro_sve<kHeadCols>(a_tile, b_tile, c_tile, m_size, dynamic_k_size,
                                lda, ldb, ldc, accum_c);
    }
  }
};

}  // namespace

template <typename scalar_t, int64_t head_dim, typename kv_cache_scalar_t>
class AttentionImpl<ISA::SVE, scalar_t, head_dim, kv_cache_scalar_t>
    : public AttentionImpl<ISA::NEON, scalar_t, head_dim, kv_cache_scalar_t> {
  using base_t =
      AttentionImpl<ISA::NEON, scalar_t, head_dim, kv_cache_scalar_t>;

 public:
  // Named by DEFINE_CPU_ATTENTION_PARAMS, which cannot see dependent bases.
  using q_buffer_t = typename base_t::q_buffer_t;
  using kv_cache_t = typename base_t::kv_cache_t;
  using logits_buffer_t = typename base_t::logits_buffer_t;

  constexpr static ISA ISAType = ISA::SVE;

  template <template <typename tile_gemm_t> typename attention>
  FORCE_INLINE void execute_attention(DEFINE_CPU_ATTENTION_PARAMS) {
    attention<TileGemmSVE<kv_cache_t, base_t::BlockSizeAlignment,
                          base_t::HeadDimAlignment>>
        attention_iteration;
    attention_iteration(CPU_ATTENTION_PARAMS);
  }
};

#ifdef ARM_BF16_SUPPORT
template <int64_t head_dim>
class AttentionImpl<ISA::SVE, c10::BFloat16, head_dim, c10::BFloat16>
    : public AttentionImplSVEBFMMLA<32, ISA::SVE, head_dim> {};
#endif

}  // namespace cpu_attention

#endif  // CPU_ATTN_SVE_HPP
