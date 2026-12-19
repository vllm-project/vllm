// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// UltraQuant KV cache kernels for CPU, byte-compatible with the GPU backend's
// slot layout in vllm/v1/attention/ops/ultraquant/format.py.

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#include <c10/util/Float8_e4m3fn.h>

#include "cpu_arch_macros.h"
#include "cpu_types.hpp"

// AVX-512-BF16 only; a lesser build gets the throwing stubs at the bottom,
// which the platform's host check keeps unreachable.
#if !(defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512BF16__))
  #define VLLM_ULTRAQUANT_NO_KERNEL 1
#endif

#ifndef VLLM_ULTRAQUANT_NO_KERNEL

namespace {

constexpr int kGroupSize = 32;
constexpr int kUE8M0Bias = 127;
// Below this many tokens per chunk, the merge costs more than the split saves.
constexpr int64_t kMinSplitTokens = 512;

// Midpoints between consecutive sorted FP4 levels, ascending. A value's sorted
// index is the count of midpoints below it; index 7 is zero, and the offset
// from 7 is already the E2M1 sign-magnitude code.
constexpr float kMidpoints[14] = {-5.0f,  -3.5f,  -2.5f, -1.75f, -1.25f,
                                  -0.75f, -0.25f, 0.25f, 0.75f,  1.25f,
                                  1.75f,  2.5f,   3.5f,  5.0f};

// Byte offsets inside one slot; format.py's k_scales_offset, v_codes_offset
// and v_scales_offset, so every op here reads the layout from one place.
struct SlotLayout {
  int64_t codes_bytes;
  int64_t num_groups;
  explicit SlotLayout(int64_t head_dim)
      : codes_bytes(head_dim / 2), num_groups(head_dim / kGroupSize) {}
  int64_t k_scales() const { return codes_bytes; }
  int64_t v_codes() const { return codes_bytes + num_groups; }
  int64_t v_scales() const { return 2 * codes_bytes + num_groups; }
  int64_t size() const { return 2 * (codes_bytes + num_groups); }
};

// Element that decoded lane `i` of a group carries. See nibble_indices.
inline int64_t perm_elem(int64_t i) {
  return i < kGroupSize / 2 ? 2 * i : 2 * (i - kGroupSize / 2) + 1;
}

// The 16 FP4 levels as bf16 bit patterns, padded to a 32-entry VPERMW table.
alignas(64) constexpr uint16_t kFp4Bf16[32] = {
    0x0000, 0x3F00, 0x3F80, 0x3FC0, 0x4000, 0x4040, 0x4080, 0x40C0,
    0x8000, 0xBF00, 0xBF80, 0xBFC0, 0xC000, 0xC040, 0xC080, 0xC0C0,
    0,      0,      0,      0,      0,      0,      0,      0,
    0,      0,      0,      0,      0,      0,      0,      0};

// 16 packed bytes -> 32 nibble indices, low then high. That yields the group
// in the order 0,2,..,30,1,3,..,31, four instructions cheaper than 0..31; Q
// and the accumulator are held the same way so nothing has to be put back.
inline __m512i nibble_indices(const uint8_t* __restrict__ codes) {
  const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(codes));
  const __m128i m = _mm_set1_epi8(0x0F);
  const __m128i lo = _mm_and_si128(b, m);
  const __m128i hi = _mm_and_si128(_mm_srli_epi16(b, 4), m);
  return _mm512_cvtepu8_epi16(_mm256_set_m128i(hi, lo));
}

// A UE8M0 scale is a power of two, so applying it is an add on the bf16
// exponent field rather than a multiply. Zero codes are masked out so their
// exponent stays zero.
inline void decode_group(const uint8_t* __restrict__ codes, uint8_t byte,
                         __m512& lo, __m512& hi) {
  if (byte == 0) {
    lo = _mm512_setzero_ps();
    hi = _mm512_setzero_ps();
    return;
  }
  __m512i v = _mm512_permutexvar_epi16(
      nibble_indices(codes),
      _mm512_load_si512(reinterpret_cast<const void*>(kFp4Bf16)));
  const auto bump =
      static_cast<int16_t>((static_cast<int>(byte) - kUE8M0Bias) << 7);
  const __mmask32 nz = _mm512_test_epi16_mask(v, _mm512_set1_epi16(0x7FFF));
  v = _mm512_mask_add_epi16(v, nz, v, _mm512_set1_epi16(bump));

  // bf16 -> fp32 is a 16-bit left shift into the high half of each lane.
  lo = _mm512_castsi512_ps(
      _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_castsi512_si256(v)), 16));
  hi = _mm512_castsi512_ps(_mm512_slli_epi32(
      _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(v, 1)), 16));
}

// Lane order back to element order: element e is in lane e/2 when even and in
// lane 16 + e/2 when odd. See nibble_indices.
alignas(64) constexpr uint16_t kLaneToElem[32] = {
    0, 16, 1, 17, 2,  18, 3,  19, 4,  20, 5,  21, 6,  22, 7,  23,
    8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31};

// Codes come out of the permute already in bf16, and every FP4 level times a
// power-of-two scale is exact there, so the QK dot uses them directly.
inline __m512i decode_group_bf16(const uint8_t* __restrict__ codes,
                                 uint8_t byte) {
  if (byte == 0) return _mm512_setzero_si512();
  const __m512i v = _mm512_permutexvar_epi16(
      nibble_indices(codes),
      _mm512_load_si512(reinterpret_cast<const void*>(kFp4Bf16)));
  const auto bump =
      static_cast<int16_t>((static_cast<int>(byte) - kUE8M0Bias) << 7);
  const __mmask32 nz = _mm512_test_epi16_mask(v, _mm512_set1_epi16(0x7FFF));
  return _mm512_mask_add_epi16(v, nz, v, _mm512_set1_epi16(bump));
}

// In-place Walsh-Hadamard transform in Sylvester order, normalised so it
// equals `x @ hadamard_matrix(n)`, the rotation the store applied to K.
inline void fwht(float* __restrict__ x, int64_t n) {
  for (int64_t h = 1; h < n; h *= 2) {
    for (int64_t i = 0; i < n; i += 2 * h) {
      for (int64_t j = i; j < i + h; ++j) {
        const float a = x[j];
        const float b = x[j + h];
        x[j] = a + b;
        x[j + h] = a - b;
      }
    }
  }
  const float norm = 1.0f / std::sqrt(static_cast<float>(n));
  for (int64_t j = 0; j < n; ++j) x[j] *= norm;
}

// Rounds through FP8 E4M3 with torch's own conversion. The result has 3
// mantissa bits, so truncating it to bf16 is exact.
inline uint16_t e4m3_as_bf16(float x) {
  const float r = static_cast<float>(c10::Float8_e4m3fn(x));
  uint32_t bits;
  std::memcpy(&bits, &r, sizeof(bits));
  return static_cast<uint16_t>(bits >> 16);
}

// The lane count is a template parameter throughout: a runtime trip count
// spills the accumulator arrays to the stack.
constexpr int kMaxLanes = 8;

// HD is the head dim when known at compile time, else 0. A runtime group count
// costs over twice the loops below, so common head dims are specialized.
constexpr int kSpecializedHeadDim = 128;

// Dequantized values are consumed straight out of registers; staging them in a
// buffer that the dot then reloads costs more than the dequant itself.
template <int NJ, int HD>
inline void qk_dots_lanes(const uint8_t* __restrict__ blk, int64_t bsz_stride,
                          int64_t codes_bytes,
                          const uint16_t* __restrict__ qbase, int64_t ntok,
                          int64_t head_dim_rt, float scale,
                          float* __restrict__ out_logits, int64_t out_stride) {
  const int64_t head_dim = HD ? HD : head_dim_rt;
  const int64_t ngroup = head_dim / kGroupSize;
  for (int64_t n = 0; n < ntok; ++n) {
    const uint8_t* __restrict__ codes = blk + n * bsz_stride;
    const uint8_t* __restrict__ scales = codes + codes_bytes;
    // A horizontal reduction costs more than the FMAs feeding it, so the dot
    // stays in a vector accumulator and is reduced once per query head.
    __m512 dacc[NJ];
  #pragma GCC unroll 8
    for (int j = 0; j < NJ; ++j) dacc[j] = _mm512_setzero_ps();
    for (int64_t g = 0; g < ngroup; ++g) {
      const __m512i k =
          decode_group_bf16(codes + g * (kGroupSize / 2), scales[g]);
      const uint16_t* qg = qbase + g * kGroupSize;
  #pragma GCC unroll 8
      for (int j = 0; j < NJ; ++j) {
        const __m512i q = _mm512_loadu_si512(
            reinterpret_cast<const void*>(qg + j * head_dim));
        dacc[j] = _mm512_dpbf16_ps(dacc[j], reinterpret_cast<__m512bh>(k),
                                   reinterpret_cast<__m512bh>(q));
      }
    }
  #pragma GCC unroll 8
    for (int j = 0; j < NJ; ++j)
      out_logits[j * out_stride + n] = _mm512_reduce_add_ps(dacc[j]) * scale;
  }
}

// The lane dispatch runs once per block, not once per token: a jump table and
// a call in the token loop cost more than the dot they guard.
template <int HD>
inline void qk_dots_block_hd(const uint8_t* __restrict__ blk,
                             int64_t bsz_stride, int64_t codes_bytes,
                             const uint16_t* __restrict__ qbase, int64_t ntok,
                             int64_t q_per_kv, int64_t head_dim, float scale,
                             float* __restrict__ out_logits,
                             int64_t out_stride) {
  int64_t j0 = 0;
  for (; j0 + kMaxLanes <= q_per_kv; j0 += kMaxLanes)
    qk_dots_lanes<kMaxLanes, HD>(blk, bsz_stride, codes_bytes,
                                 qbase + j0 * head_dim, ntok, head_dim, scale,
                                 out_logits + j0 * out_stride, out_stride);
  #define UQ_QK_CASE(n)                                                  \
    case n:                                                              \
      qk_dots_lanes<n, HD>(blk, bsz_stride, codes_bytes,                 \
                           qbase + j0 * head_dim, ntok, head_dim, scale, \
                           out_logits + j0 * out_stride, out_stride);    \
      break;
  switch (q_per_kv - j0) {
    case 0:
      break;
      UQ_QK_CASE(1)
      UQ_QK_CASE(2)
      UQ_QK_CASE(3)
      UQ_QK_CASE(4)
      UQ_QK_CASE(5)
      UQ_QK_CASE(6)
      UQ_QK_CASE(7)
  }
  #undef UQ_QK_CASE
}

inline void qk_dots_block(const uint8_t* __restrict__ blk, int64_t bsz_stride,
                          int64_t codes_bytes,
                          const uint16_t* __restrict__ qbase, int64_t ntok,
                          int64_t q_per_kv, int64_t head_dim, float scale,
                          float* __restrict__ out_logits, int64_t out_stride) {
  if (head_dim == kSpecializedHeadDim)
    qk_dots_block_hd<kSpecializedHeadDim>(blk, bsz_stride, codes_bytes, qbase,
                                          ntok, q_per_kv, head_dim, scale,
                                          out_logits, out_stride);
  else
    qk_dots_block_hd<0>(blk, bsz_stride, codes_bytes, qbase, ntok, q_per_kv,
                        head_dim, scale, out_logits, out_stride);
}

// Group outermost so the accumulator stays in registers for the whole block
// and the output is touched once per block, not once per token. The block is
// already resident from the QK pass, so walking it once per group is cheap.
template <int NJ, int HD>
inline void pv_accum_lanes(const uint8_t* __restrict__ blk, int64_t bsz_stride,
                           int64_t v_codes_off, int64_t v_scales_off,
                           const float* __restrict__ probs, int64_t prob_stride,
                           int64_t ntok, int64_t head_dim_rt,
                           float* __restrict__ acc) {
  const int64_t head_dim = HD ? HD : head_dim_rt;
  const int64_t ngroup = head_dim / kGroupSize;
  for (int64_t g = 0; g < ngroup; ++g) {
    __m512 acc_lo[NJ], acc_hi[NJ];
  #pragma GCC unroll 8
    for (int j = 0; j < NJ; ++j) {
      const float* a = acc + j * head_dim + g * kGroupSize;
      acc_lo[j] = _mm512_loadu_ps(a);
      acc_hi[j] = _mm512_loadu_ps(a + 16);
    }
    for (int64_t n = 0; n < ntok; ++n) {
      const uint8_t* slot = blk + n * bsz_stride;
      __m512 vlo, vhi;
      decode_group(slot + v_codes_off + g * (kGroupSize / 2),
                   slot[v_scales_off + g], vlo, vhi);
  #pragma GCC unroll 8
      for (int j = 0; j < NJ; ++j) {
        const __m512 p = _mm512_set1_ps(probs[j * prob_stride + n]);
        acc_lo[j] = _mm512_fmadd_ps(p, vlo, acc_lo[j]);
        acc_hi[j] = _mm512_fmadd_ps(p, vhi, acc_hi[j]);
      }
    }
  #pragma GCC unroll 8
    for (int j = 0; j < NJ; ++j) {
      float* a = acc + j * head_dim + g * kGroupSize;
      _mm512_storeu_ps(a, acc_lo[j]);
      _mm512_storeu_ps(a + 16, acc_hi[j]);
    }
  }
}

template <int HD>
inline void pv_accum_block_hd(
    const uint8_t* __restrict__ blk, int64_t bsz_stride, int64_t v_codes_off,
    int64_t v_scales_off, const float* __restrict__ probs, int64_t prob_stride,
    int64_t ntok, int64_t q_per_kv, int64_t head_dim, float* __restrict__ acc) {
  int64_t j0 = 0;
  for (; j0 + kMaxLanes <= q_per_kv; j0 += kMaxLanes)
    pv_accum_lanes<kMaxLanes, HD>(blk, bsz_stride, v_codes_off, v_scales_off,
                                  probs + j0 * prob_stride, prob_stride, ntok,
                                  head_dim, acc + j0 * head_dim);
  #define UQ_PV_CASE(n)                                                  \
    case n:                                                              \
      pv_accum_lanes<n, HD>(blk, bsz_stride, v_codes_off, v_scales_off,  \
                            probs + j0 * prob_stride, prob_stride, ntok, \
                            head_dim, acc + j0 * head_dim);              \
      break;
  switch (q_per_kv - j0) {
    case 0:
      break;
      UQ_PV_CASE(1)
      UQ_PV_CASE(2)
      UQ_PV_CASE(3)
      UQ_PV_CASE(4)
      UQ_PV_CASE(5)
      UQ_PV_CASE(6)
      UQ_PV_CASE(7)
  }
  #undef UQ_PV_CASE
}

inline void pv_accum_block(const uint8_t* __restrict__ blk, int64_t bsz_stride,
                           int64_t v_codes_off, int64_t v_scales_off,
                           const float* __restrict__ probs, int64_t prob_stride,
                           int64_t ntok, int64_t q_per_kv, int64_t head_dim,
                           float* __restrict__ acc) {
  if (head_dim == kSpecializedHeadDim)
    pv_accum_block_hd<kSpecializedHeadDim>(blk, bsz_stride, v_codes_off,
                                           v_scales_off, probs, prob_stride,
                                           ntok, q_per_kv, head_dim, acc);
  else
    pv_accum_block_hd<0>(blk, bsz_stride, v_codes_off, v_scales_off, probs,
                         prob_stride, ntok, q_per_kv, head_dim, acc);
}

// Round-half-up on the log, matching reference.py's floor(log2(s) + 0.5). A
// zero or non-finite group encodes as byte 0, which dequantizes to zero.
inline uint8_t ue8m0_byte(float s_raw, float& s_recip) {
  if (!(s_raw > 0.0f) || !std::isfinite(s_raw)) {
    s_recip = 0.0f;
    return 0;
  }
  int exp = static_cast<int>(std::floor(std::log2(s_raw) + 0.5f));
  exp = std::max(-126, std::min(127, exp));
  s_recip = std::exp2(static_cast<float>(-exp));
  return static_cast<uint8_t>(exp + kUE8M0Bias);
}

// The kMidpoints rule, applied to 16 lanes per compare.
inline __m512i snap_fp4(__m512 xn) {
  const __m512i one = _mm512_set1_epi32(1);
  __m512i idx = _mm512_setzero_si512();
  #pragma GCC unroll 14
  for (int i = 0; i < 14; ++i) {
    const __mmask16 gt =
        _mm512_cmp_ps_mask(xn, _mm512_set1_ps(kMidpoints[i]), _CMP_GT_OQ);
    idx = _mm512_mask_add_epi32(idx, gt, idx, one);
  }
  const __m512i zero = _mm512_setzero_si512();
  const __m512i d = _mm512_sub_epi32(idx, _mm512_set1_epi32(7));
  const __mmask16 neg = _mm512_cmplt_epi32_mask(d, zero);
  const __m512i mag = _mm512_mask_sub_epi32(d, neg, zero, d);
  return _mm512_and_si512(
      _mm512_mask_or_epi32(mag, neg, mag, _mm512_set1_epi32(8)),
      _mm512_set1_epi32(0x0F));
}

// A group of 32 as two fp32 vectors. Widening bf16 in register is exact, so
// the caller can hand over the model's own tensor instead of an fp32 copy.
inline void load_group(const float* __restrict__ x, __m512& a, __m512& b) {
  a = _mm512_loadu_ps(x);
  b = _mm512_loadu_ps(x + 16);
}

inline void load_group(const c10::BFloat16* __restrict__ x, __m512& a,
                       __m512& b) {
  const __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(x));
  a = _mm512_castsi512_ps(
      _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_castsi512_si256(v)), 16));
  b = _mm512_castsi512_ps(_mm512_slli_epi32(
      _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(v, 1)), 16));
}

// Encodes one group of 32 values into 16 packed bytes plus one scale byte.
// Even elements land in the low nibble, odd in the high nibble.
template <typename T>
inline uint8_t encode_group(const T* __restrict__ x,
                            uint8_t* __restrict__ codes, float constant_c) {
  alignas(64) static constexpr int32_t kEven[16] = {
      0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30};
  alignas(64) static constexpr int32_t kOdd[16] = {
      1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31};
  __m512 a, b;
  load_group(x, a, b);
  const __m512 absmask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
  const float amax = _mm512_reduce_max_ps(
      _mm512_max_ps(_mm512_and_ps(a, absmask), _mm512_and_ps(b, absmask)));

  float s_recip;
  const uint8_t byte = ue8m0_byte(constant_c * amax, s_recip);

  // No early-out on a zero scale: the scalar path still runs the compares, and
  // a non-finite group has to reach the same 0xF codes it produces there.
  const __m512 r = _mm512_set1_ps(s_recip);
  const __m512i lo = snap_fp4(
      _mm512_mul_ps(_mm512_permutex2var_ps(a, _mm512_load_si512(kEven), b), r));
  const __m512i hi = snap_fp4(
      _mm512_mul_ps(_mm512_permutex2var_ps(a, _mm512_load_si512(kOdd), b), r));
  _mm_storeu_si128(
      reinterpret_cast<__m128i*>(codes),
      _mm512_cvtepi32_epi8(_mm512_or_si512(lo, _mm512_slli_epi32(hi, 4))));
  return byte;
}

// Online softmax over one block, rescaling the running accumulator whenever
// the max moves. DEFINE_FAST_EXP lives here rather than around the caller:
// its constants would otherwise stay live across the dots and spill them.
inline void apply_block_softmax(const float* __restrict__ logits,
                                float* __restrict__ prob,
                                float* __restrict__ acc, float* __restrict__ m,
                                float* __restrict__ l, int64_t q_per_kv,
                                int64_t ntok, int64_t block_size,
                                int64_t head_dim) {
  #if defined(DEFINE_FAST_EXP)
  DEFINE_FAST_EXP
  #endif
  for (int64_t j = 0; j < q_per_kv; ++j) {
    const float* lg = logits + j * block_size;
    float bmax = -std::numeric_limits<float>::infinity();
    for (int64_t n = 0; n < ntok; ++n) bmax = std::max(bmax, lg[n]);

    const float m_new = std::max(m[j], bmax);
    const float corr = std::exp(m[j] - m_new);
    if (corr != 1.0f) {
      float* a = acc + j * head_dim;
  #pragma omp simd
      for (int64_t d = 0; d < head_dim; ++d) a[d] *= corr;
      l[j] *= corr;
    }
    float* pr = prob + j * block_size;
    float sum = 0.0f;
    int64_t n = 0;
  #if defined(DEFINE_FAST_EXP)
    const vec_op::FP32Vec16 mv(m_new);
    vec_op::FP32Vec16 sum_v(0.0f);
    for (; n + 16 <= ntok; n += 16) {
      const vec_op::FP32Vec16 e = fast_exp(vec_op::FP32Vec16(lg + n) - mv);
      e.save(pr + n);
      sum_v = sum_v + e;
    }
    sum = sum_v.reduce_sum();
  #endif
    for (; n < ntok; ++n) {
      pr[n] = std::exp(lg[n] - m_new);
      sum += pr[n];
    }
    l[j] += sum;
    m[j] = m_new;
  }
}

template <typename T>
void store_slots(const T* __restrict__ kp, const T* __restrict__ vp,
                 uint8_t* __restrict__ cache, const int64_t* __restrict__ slots,
                 int64_t num_tokens, int64_t num_kv_heads, int64_t head_dim,
                 const SlotLayout& lay, int64_t block_size,
                 int64_t block_stride, int64_t head_stride, int64_t bsz_stride,
                 float c) {
  #pragma omp parallel for collapse(2) schedule(static)
  for (int64_t t = 0; t < num_tokens; ++t) {
    for (int64_t h = 0; h < num_kv_heads; ++h) {
      const int64_t slot = slots[t];
      if (slot < 0) continue;

      uint8_t* dst = cache + (slot / block_size) * block_stride +
                     (slot % block_size) * bsz_stride + h * head_stride;
      uint8_t* k_scales = dst + lay.k_scales();
      uint8_t* v_codes = dst + lay.v_codes();
      uint8_t* v_scales = dst + lay.v_scales();

      const T* krow = kp + (t * num_kv_heads + h) * head_dim;
      const T* vrow = vp + (t * num_kv_heads + h) * head_dim;
      for (int64_t g = 0; g < lay.num_groups; ++g) {
        const int64_t off = g * kGroupSize;
        k_scales[g] = encode_group(krow + off, dst + off / 2, c);
        v_scales[g] = encode_group(vrow + off, v_codes + off / 2, c);
      }
    }
  }
}

}  // namespace

#endif  // !VLLM_ULTRAQUANT_NO_KERNEL

#ifdef VLLM_ULTRAQUANT_NO_KERNEL

// Registered on every CPU build so the failure is this message rather than a
// missing-attribute error, but unreachable: cpu.py refuses the dtype first.
namespace {
constexpr char kNoKernel[] =
    "CPU UltraQuant KV cache requires an x86 host with AVX-512-BF16; this "
    "build has no UltraQuant kernel.";
}  // namespace

void ultraquant_store(const torch::Tensor&, const torch::Tensor&,
                      torch::Tensor&, const torch::Tensor&,
                      const torch::Tensor&, const double) {
  TORCH_CHECK(false, kNoKernel);
}

void ultraquant_dequant(const torch::Tensor&, const torch::Tensor&,
                        torch::Tensor&, torch::Tensor&) {
  TORCH_CHECK(false, kNoKernel);
}

void ultraquant_decode_attention(const torch::Tensor&, const torch::Tensor&,
                                 const torch::Tensor&, const torch::Tensor&,
                                 torch::Tensor&, const double,
                                 const std::optional<torch::Tensor>&,
                                 const bool) {
  TORCH_CHECK(false, kNoKernel);
}

#else

void ultraquant_store(const torch::Tensor& key,    // [num_tokens, Hk, D]
                      const torch::Tensor& value,  // [num_tokens, Hk, D]
                      torch::Tensor& kv_cache,  // [blocks, Hk, bsz, slot_size]
                      const torch::Tensor& slot_mapping,
                      const torch::Tensor& rotation,  // [D, D], applied to K
                      const double constant_c) {
  TORCH_CHECK_EQ(key.dim(), 3);
  TORCH_CHECK_EQ(value.dim(), 3);
  TORCH_CHECK_EQ(kv_cache.dim(), 4);
  TORCH_CHECK(kv_cache.scalar_type() == at::ScalarType::Byte,
              "kv_cache must be uint8 for the UltraQuant path");

  TORCH_CHECK_EQ(slot_mapping.numel(), key.size(0));
  TORCH_CHECK(key.sizes() == value.sizes(),
              "key and value must agree in shape");
  TORCH_CHECK(slot_mapping.scalar_type() == at::ScalarType::Long,
              "slot_mapping must be int64");

  const int64_t num_tokens = key.size(0);
  const int64_t num_kv_heads = key.size(1);
  const int64_t head_dim = key.size(2);
  TORCH_CHECK(head_dim % kGroupSize == 0, "head_dim must be a multiple of ",
              kGroupSize, ", got ", head_dim);

  const SlotLayout lay(head_dim);
  TORCH_CHECK_EQ(kv_cache.size(3), lay.size());
  TORCH_CHECK_EQ(kv_cache.size(1), num_kv_heads);

  // A caller slicing one request's slots out of a batch hands us a strided
  // view, and the loop below indexes raw.
  const torch::Tensor slot_map = slot_mapping.contiguous();

  uint8_t* __restrict__ cache = kv_cache.data_ptr<uint8_t>();
  const int64_t* __restrict__ slots = slot_map.data_ptr<int64_t>();

  const int64_t block_size = kv_cache.size(2);
  const int64_t block_stride = kv_cache.stride(0);
  const int64_t head_stride = kv_cache.stride(1);
  const int64_t bsz_stride = kv_cache.stride(2);
  const float c = static_cast<float>(constant_c);

  // Staying in bf16 keeps the GEMM on the bf16 units and spares two full-size
  // fp32 buffers. Rounding the rotation to bf16 costs 1.7e-3, which moves the
  // format's own 0.336 reconstruction error to 0.337.
  const bool bf16_path = key.scalar_type() == at::ScalarType::BFloat16 &&
                         value.scalar_type() == at::ScalarType::BFloat16;
  if (bf16_path) {
    const torch::Tensor k_rot =
        at::matmul(key, rotation.to(at::kBFloat16)).contiguous();
    const torch::Tensor v_src = value.contiguous();
    store_slots(k_rot.data_ptr<c10::BFloat16>(),
                v_src.data_ptr<c10::BFloat16>(), cache, slots, num_tokens,
                num_kv_heads, head_dim, lay, block_size, block_stride,
                head_stride, bsz_stride, c);
  } else {
    const torch::Tensor k_rot =
        at::matmul(key.to(at::kFloat), rotation.to(at::kFloat)).contiguous();
    const torch::Tensor v_src = value.to(at::kFloat).contiguous();
    store_slots(k_rot.data_ptr<float>(), v_src.data_ptr<float>(), cache, slots,
                num_tokens, num_kv_heads, head_dim, lay, block_size,
                block_stride, head_stride, bsz_stride, c);
  }
}

void ultraquant_dequant(
    // Logical [blocks, Hk, block_size, slot_size] u8, as in decode.
    const torch::Tensor& kv_cache,
    const torch::Tensor& block_ids,  // one request's blocks, in order
    torch::Tensor& key_out,          // [len, Hk, D] bf16, rotated basis
    torch::Tensor& value_out) {      // [len, Hk, D] bf16
  TORCH_CHECK_EQ(kv_cache.dim(), 4);
  TORCH_CHECK(kv_cache.scalar_type() == at::ScalarType::Byte,
              "kv_cache must be uint8 for the UltraQuant path");
  TORCH_CHECK(key_out.scalar_type() == at::ScalarType::BFloat16 &&
                  value_out.scalar_type() == at::ScalarType::BFloat16,
              "key_out and value_out must be bf16");
  TORCH_CHECK(key_out.is_contiguous() && value_out.is_contiguous());
  TORCH_CHECK(key_out.sizes() == value_out.sizes());
  TORCH_CHECK_EQ(key_out.dim(), 3);

  const int64_t len = key_out.size(0);
  const int64_t num_kv_heads = key_out.size(1);
  const int64_t head_dim = key_out.size(2);
  TORCH_CHECK_EQ(kv_cache.size(1), num_kv_heads);
  TORCH_CHECK(head_dim % kGroupSize == 0);
  const SlotLayout lay(head_dim);
  TORCH_CHECK_EQ(kv_cache.size(3), lay.size());

  const int64_t block_size = kv_cache.size(2);
  const torch::Tensor ids = block_ids.to(at::kLong).contiguous();
  TORCH_CHECK_GE(ids.numel() * block_size, len);

  const int64_t block_stride = kv_cache.stride(0);
  const int64_t head_stride = kv_cache.stride(1);
  const int64_t bsz_stride = kv_cache.stride(2);
  const uint8_t* __restrict__ cache = kv_cache.data_ptr<uint8_t>();
  const int64_t* __restrict__ idp = ids.data_ptr<int64_t>();
  auto* __restrict__ kp = reinterpret_cast<uint16_t*>(key_out.data_ptr());
  auto* __restrict__ vp = reinterpret_cast<uint16_t*>(value_out.data_ptr());
  const __m512i to_elem = _mm512_load_si512(kLaneToElem);

  #pragma omp parallel for collapse(2) schedule(static)
  for (int64_t t = 0; t < len; ++t) {
    for (int64_t h = 0; h < num_kv_heads; ++h) {
      const uint8_t* slot = cache + idp[t / block_size] * block_stride +
                            h * head_stride + (t % block_size) * bsz_stride;
      const int64_t dst = (t * num_kv_heads + h) * head_dim;
      for (int64_t g = 0; g < lay.num_groups; ++g) {
        const int64_t gb = g * kGroupSize;
        const __m512i k = decode_group_bf16(slot + g * (kGroupSize / 2),
                                            slot[lay.k_scales() + g]);
        const __m512i v =
            decode_group_bf16(slot + lay.v_codes() + g * (kGroupSize / 2),
                              slot[lay.v_scales() + g]);
        _mm512_storeu_si512(kp + dst + gb,
                            _mm512_permutexvar_epi16(to_elem, k));
        _mm512_storeu_si512(vp + dst + gb,
                            _mm512_permutexvar_epi16(to_elem, v));
      }
    }
  }
}

void ultraquant_decode_attention(
    const torch::Tensor& query,  // [num_seqs, Hq, D] fp32/bf16, unrotated
    // Logical [blocks, Hk, block_size, slot_size] u8, as the KV cache views
    // are shaped; the physical order is carried by the strides.
    const torch::Tensor& kv_cache,
    const torch::Tensor& block_table,  // [num_seqs, max_blocks] int32
    const torch::Tensor& seq_lens,     // [num_seqs] int32
    torch::Tensor& out,                // [num_seqs, Hq, D] fp32/bf16
    const double scale, const std::optional<torch::Tensor>& sinks,
    const bool enable_kv_split) {
  TORCH_CHECK_EQ(query.dim(), 3);
  TORCH_CHECK_EQ(kv_cache.dim(), 4);
  TORCH_CHECK(kv_cache.scalar_type() == at::ScalarType::Byte,
              "kv_cache must be uint8 for the UltraQuant path");
  const bool q_is_bf16 = query.scalar_type() == at::ScalarType::BFloat16;
  TORCH_CHECK(q_is_bf16 || query.scalar_type() == at::ScalarType::Float,
              "query must be fp32 or bf16");
  TORCH_CHECK_EQ(query.stride(2), 1);
  const bool out_is_bf16 = out.scalar_type() == at::ScalarType::BFloat16;
  TORCH_CHECK(out_is_bf16 || out.scalar_type() == at::ScalarType::Float,
              "out must be fp32 or bf16");
  TORCH_CHECK(out.is_contiguous(), "out must be contiguous");
  TORCH_CHECK(out.sizes() == query.sizes(), "out must match query's shape");

  const int64_t num_seqs = query.size(0);
  const int64_t num_q_heads = query.size(1);
  const int64_t head_dim = query.size(2);
  const int64_t num_kv_heads = kv_cache.size(1);
  TORCH_CHECK(num_q_heads % num_kv_heads == 0,
              "num_q_heads must be a multiple of num_kv_heads");
  TORCH_CHECK(head_dim % kGroupSize == 0);

  const int64_t q_per_kv = num_q_heads / num_kv_heads;
  const SlotLayout lay(head_dim);
  TORCH_CHECK_EQ(kv_cache.size(3), lay.size());

  const int64_t block_size = kv_cache.size(2);
  const int64_t block_stride = kv_cache.stride(0);
  const int64_t head_stride = kv_cache.stride(1);
  const int64_t bsz_stride = kv_cache.stride(2);

  const torch::Tensor bt = block_table.to(at::kInt).contiguous();
  const torch::Tensor sl = seq_lens.to(at::kInt).contiguous();
  const int64_t bt_stride = bt.stride(0);

  // Read through the strides: the query is usually a view into the fused QKV
  // projection, and a copy would cost more than the rotation.
  const int64_t q_seq_stride = query.stride(0);
  const int64_t q_head_stride = query.stride(1);
  const float* __restrict__ qp = q_is_bf16 ? nullptr : query.data_ptr<float>();
  const uint16_t* __restrict__ qbf =
      q_is_bf16
          ? reinterpret_cast<const uint16_t*>(query.data_ptr<c10::BFloat16>())
          : nullptr;
  const uint8_t* __restrict__ cache = kv_cache.data_ptr<uint8_t>();
  const int32_t* __restrict__ btp = bt.data_ptr<int32_t>();
  const int32_t* __restrict__ slp = sl.data_ptr<int32_t>();
  float* __restrict__ outp = out_is_bf16 ? nullptr : out.data_ptr<float>();
  c10::BFloat16* __restrict__ outb =
      out_is_bf16 ? out.data_ptr<c10::BFloat16>() : nullptr;
  // Named, because to()/contiguous() may allocate and the pointer has to
  // outlive the statement.
  const torch::Tensor sinks_f =
      sinks.has_value() ? sinks->to(at::kFloat).contiguous() : torch::Tensor();
  const float* __restrict__ sinkp =
      sinks.has_value() ? sinks_f.data_ptr<float>() : nullptr;
  const float sc = static_cast<float>(scale);
  const float neg_inf = -std::numeric_limits<float>::infinity();

  // Too few (seq, KV head) items to occupy every thread: split each context
  // into whole-block chunks and merge their partial softmax states after.
  const int64_t items = num_seqs * num_kv_heads;
  const int64_t nthreads = omp_get_max_threads();
  int64_t max_ctx = 0;
  for (int64_t s = 0; s < num_seqs; ++s)
    max_ctx = std::max<int64_t>(max_ctx, slp[s]);
  int64_t nsplit = 1;
  if (enable_kv_split && items > 0 && items < nthreads) {
    const int64_t by_threads = (nthreads + items - 1) / items;
    const int64_t by_ctx = (max_ctx + kMinSplitTokens - 1) / kMinSplitTokens;
    nsplit = std::max<int64_t>(1, std::min(by_threads, by_ctx));
  }
  // Per row of each partial: acc[head_dim], then m, then l.
  const int64_t part_row = head_dim + 2;
  const torch::Tensor part =
      nsplit > 1 ? torch::empty({items * nsplit * q_per_kv * part_row},
                                torch::TensorOptions().dtype(at::kFloat))
                 : torch::Tensor();
  float* __restrict__ partp = nsplit > 1 ? part.data_ptr<float>() : nullptr;

  auto write_zeros = [&](int64_t out_off) {
    for (int64_t d = 0; d < q_per_kv * head_dim; ++d) {
      if (out_is_bf16)
        outb[out_off + d] = c10::BFloat16(0.0f);
      else
        outp[out_off + d] = 0.0f;
    }
  };

  auto finalize = [&](float* acc, const float* m, float* l, int64_t h0,
                      int64_t out_off) {
    for (int64_t j = 0; j < q_per_kv; ++j) {
      float* a = acc + j * head_dim;
      // A sink joins the denominator and the max but contributes no value.
      if (sinkp != nullptr) {
        const float m_new = std::max(m[j], sinkp[h0 + j]);
        const float corr = std::exp(m[j] - m_new);
        for (int64_t d = 0; d < head_dim; ++d) a[d] *= corr;
        l[j] = l[j] * corr + std::exp(sinkp[h0 + j] - m_new);
      }
      const float inv = l[j] > 0.0f ? 1.0f / l[j] : 0.0f;
      const int64_t o = out_off + j * head_dim;
      for (int64_t g = 0; g < lay.num_groups; ++g) {
        const int64_t gb = g * kGroupSize;
        for (int64_t i = 0; i < kGroupSize; ++i) {
          const float v = a[gb + i] * inv;
          if (out_is_bf16)
            outb[o + gb + perm_elem(i)] = c10::BFloat16(v);
          else
            outp[o + gb + perm_elem(i)] = v;
        }
      }
    }
  };

  #pragma omp parallel
  {
    std::vector<float> acc(q_per_kv * head_dim);
    std::vector<float> qrow(head_dim);
    std::vector<uint16_t> qbf16(q_per_kv * head_dim);
    std::vector<float> logits(q_per_kv * block_size);
    std::vector<float> prob(q_per_kv * block_size);
    std::vector<float> m(q_per_kv), l(q_per_kv);

    // Keyed on KV head, not query head: the GQA group shares one slot, so
    // dequantizing per query head would repeat the work q_per_kv times.
  #pragma omp for collapse(3) schedule(static)
    for (int64_t s = 0; s < num_seqs; ++s) {
      for (int64_t kvh = 0; kvh < num_kv_heads; ++kvh) {
        for (int64_t p = 0; p < nsplit; ++p) {
          const int64_t ctx = slp[s];
          const int64_t h0 = kvh * q_per_kv;
          const int64_t out_off = (s * num_q_heads + h0) * head_dim;
          float* prow = nsplit > 1
                            ? partp + ((s * num_kv_heads + kvh) * nsplit + p) *
                                          q_per_kv * part_row
                            : nullptr;
          const int64_t nblk =
              (std::max<int64_t>(ctx, 0) + block_size - 1) / block_size;
          const int64_t per = (nblk + nsplit - 1) / nsplit;
          const int64_t tok0 = std::min(p * per, nblk) * block_size;
          const int64_t tok1 = std::min((p + 1) * per * block_size, ctx);
          if (tok0 >= tok1) {
            if (nsplit == 1)
              write_zeros(out_off);
            else
              for (int64_t j = 0; j < q_per_kv; ++j)
                prow[j * part_row + head_dim] = neg_inf;
            continue;
          }

          // The format's query treatment, once per KV head: the K rotation,
          // then FP8 E4M3, laid out in the order the dequant emits.
          for (int64_t j = 0; j < q_per_kv; ++j) {
            const int64_t src = s * q_seq_stride + (h0 + j) * q_head_stride;
            for (int64_t d = 0; d < head_dim; ++d) {
              if (q_is_bf16) {
                const uint32_t bits = static_cast<uint32_t>(qbf[src + d]) << 16;
                std::memcpy(&qrow[d], &bits, sizeof(bits));
              } else {
                qrow[d] = qp[src + d];
              }
            }
            fwht(qrow.data(), head_dim);
            for (int64_t gb = 0; gb < head_dim; gb += kGroupSize) {
              for (int64_t i = 0; i < kGroupSize; ++i)
                qbf16[j * head_dim + gb + i] =
                    e4m3_as_bf16(qrow[gb + perm_elem(i)]);
            }
          }
          const uint16_t* qbase = qbf16.data();
          std::fill(acc.begin(), acc.end(), 0.0f);
          std::fill(m.begin(), m.end(), neg_inf);
          std::fill(l.begin(), l.end(), 0.0f);

          // Block at a time: one block for one KV head is block_size * slot
          // bytes, so the K pass leaves V in L1 for the second pass.
          for (int64_t base = tok0; base < tok1; base += block_size) {
            const int64_t ntok = std::min(block_size, tok1 - base);
            const uint8_t* blk =
                cache + btp[s * bt_stride + base / block_size] * block_stride +
                kvh * head_stride;

            qk_dots_block(blk, bsz_stride, lay.k_scales(), qbase, ntok,
                          q_per_kv, head_dim, sc, logits.data(), block_size);

            apply_block_softmax(logits.data(), prob.data(), acc.data(),
                                m.data(), l.data(), q_per_kv, ntok, block_size,
                                head_dim);

            pv_accum_block(blk, bsz_stride, lay.v_codes(), lay.v_scales(),
                           prob.data(), block_size, ntok, q_per_kv, head_dim,
                           acc.data());
          }

          if (nsplit == 1) {
            finalize(acc.data(), m.data(), l.data(), h0, out_off);
            continue;
          }
          for (int64_t j = 0; j < q_per_kv; ++j) {
            float* r = prow + j * part_row;
            std::memcpy(r, acc.data() + j * head_dim, head_dim * sizeof(float));
            r[head_dim] = m[j];
            r[head_dim + 1] = l[j];
          }
        }
      }
    }

    if (nsplit > 1) {
  #pragma omp for collapse(2) schedule(static)
      for (int64_t s = 0; s < num_seqs; ++s) {
        for (int64_t kvh = 0; kvh < num_kv_heads; ++kvh) {
          const int64_t h0 = kvh * q_per_kv;
          const int64_t out_off = (s * num_q_heads + h0) * head_dim;
          if (slp[s] <= 0) {
            write_zeros(out_off);
            continue;
          }
          const float* base =
              partp + (s * num_kv_heads + kvh) * nsplit * q_per_kv * part_row;
          std::fill(acc.begin(), acc.end(), 0.0f);
          for (int64_t j = 0; j < q_per_kv; ++j) {
            float mx = neg_inf;
            for (int64_t p = 0; p < nsplit; ++p)
              mx = std::max(mx, base[(p * q_per_kv + j) * part_row + head_dim]);
            float* a = acc.data() + j * head_dim;
            float sum = 0.0f;
            for (int64_t p = 0; p < nsplit; ++p) {
              const float* r = base + (p * q_per_kv + j) * part_row;
              // An empty chunk leaves acc and l unwritten, so skip it.
              if (r[head_dim] == neg_inf) continue;
              const float w = std::exp(r[head_dim] - mx);
              sum += r[head_dim + 1] * w;
              for (int64_t d = 0; d < head_dim; ++d) a[d] += r[d] * w;
            }
            m[j] = mx;
            l[j] = sum;
          }
          finalize(acc.data(), m.data(), l.data(), h0, out_off);
        }
      }
    }
  }
}

#endif  // VLLM_ULTRAQUANT_NO_KERNEL
