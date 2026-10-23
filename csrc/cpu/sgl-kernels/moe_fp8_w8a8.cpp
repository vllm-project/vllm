// Adapted from
// https://github.com/sgl-project/sglang/tree/main/sgl-kernel/csrc/cpu

// clang-format off

#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>

#include "common.h"
#include "gemm.h"
#include "moe.h"
#include <ATen/cpu/vec/vec_convert.h>

namespace {

constexpr int64_t FP8_WEIGHT_BLOCK = 128;
constexpr int64_t MXFP4_PANEL_META_BYTES = block_size_n() * (sizeof(float) + sizeof(uint8_t));

inline bool has_invalid_mxfp4_scale(const uint8_t* scales, int64_t count) {
#if defined(CPU_CAPABILITY_AVX512)
  __m256i hi = _mm256_setzero_si256();
  for (int64_t k = 0; k < count; k += 32) {
    hi = _mm256_max_epu8(hi, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(scales + k)));
  }
  return _mm256_cmpeq_epi8_mask(hi, _mm256_set1_epi8(-1)) != 0;
#else
  for (int64_t k = 0; k < count; ++k) {
    if (scales[k] == 255) return true;
  }
  return false;
#endif
}

inline bool compute_mxfp4_panel_metadata(
    const uint8_t* __restrict__ panel_scales,
    int64_t groups,
    float* __restrict__ out_scales,
    uint8_t* __restrict__ out_hi) {
  constexpr int64_t BN = block_size_n();
#if defined(CPU_CAPABILITY_AVX512)
  __m256i hi = _mm256_setzero_si256();
  for (int64_t g = 0; g < groups; ++g) {
    hi = _mm256_max_epu8(
        hi, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(panel_scales + g * BN)));
  }
  if (_mm256_cmpeq_epi8_mask(hi, _mm256_set1_epi8(-1)) != 0) {
    return false;
  }
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_hi), hi);
  // 2^(hi - 133) has IEEE-754 biased exponent (hi - 6); normal when hi >= 7.
  const __m512i hi32_lo = _mm512_cvtepu8_epi32(_mm256_castsi256_si128(hi));
  const __m512i hi32_hi = _mm512_cvtepu8_epi32(_mm256_extracti128_si256(hi, 1));
  const __m512i seven = _mm512_set1_epi32(7);
  if (__builtin_expect(
          (_mm512_cmplt_epi32_mask(hi32_lo, seven) |
           _mm512_cmplt_epi32_mask(hi32_hi, seven)) == 0, 1)) {
    const __m512i six = _mm512_set1_epi32(6);
    _mm512_storeu_ps(out_scales,
        _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_sub_epi32(hi32_lo, six), 23)));
    _mm512_storeu_ps(out_scales + 16,
        _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_sub_epi32(hi32_hi, six), 23)));
  } else {
    for (int64_t n = 0; n < BN; ++n) {
      out_scales[n] = std::ldexp(1.0f, int(out_hi[n]) - 133);
    }
  }
  return true;
#else
  bool valid = true;
  for (int64_t n = 0; n < BN; ++n) {
    uint8_t hi = 0;
    for (int64_t g = 0; g < groups; ++g) {
      hi = std::max(hi, panel_scales[g * BN + n]);
    }
    if (hi == 255) valid = false;
    out_hi[n] = hi;
    out_scales[n] = std::ldexp(1.0f, int(hi) - 133);
  }
  return valid;
#endif
}

template <typename fp8_t, typename weight_t, typename scale_t, bool down, typename output_t = at::BFloat16>
void fp8_moe_project(
    output_t* __restrict__ output,
    const fp8_t* __restrict__ input, const float* __restrict__ activation_scales,
    const float* __restrict__ fp32_tiny_input,
    const weight_t* __restrict__ weights, const scale_t* __restrict__ scales, const float* __restrict__ bias,
    const uint8_t* __restrict__ channel_metadata,
    fp8_t* __restrict__ A_tmp, fp8_t* __restrict__ B_tmp, float* __restrict__ C_tmp,
    const float* __restrict__ topk_weights, const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ expert_ids, const int32_t* __restrict__ offsets,
    int64_t OC, int64_t IC, int64_t topk,
    int64_t MB, int64_t cache_width) {
  constexpr bool compressed = std::is_same_v<weight_t, uint8_t>;
  constexpr int64_t BM = block_size_m();
  constexpr int64_t BN = block_size_n();
  const int64_t NB = OC / BN;
  const int64_t groups = div_up(IC, FP8_WEIGHT_BLOCK);
  const int64_t cache_stride = MAX_CACHE_BLOCK_SIZE * BN * cache_width;
  std::atomic<bool> invalid_scale{false};

  parallel_2d(MB, NB, [&](int64_t mb0, int64_t mb1, int64_t nb0, int64_t nb1) {
    const int tid = get_thread_num();
    fp8_t* __restrict__ gathered_input = A_tmp + tid * BM * cache_width;
    float* __restrict__ total = C_tmp + tid * (compressed ? 1 : 2) * BM * BN;
    float* __restrict__ partial = compressed ? nullptr : total + BM * BN;
    alignas(64) float row_scales[BM];
    alignas(64) at::BFloat16 tile[BM * BN];
    alignas(64) float local_scales[MAX_CACHE_BLOCK_SIZE][BN];
    bool used_brgemm = false;

    loop_2d<weight_t>(mb0, mb1, nb0, nb1, BN * IC,
        [&](int64_t mb, int64_t nb, int64_t nb_offset) {
      if constexpr (compressed) {
        if (!channel_metadata && invalid_scale.load(std::memory_order_relaxed)) return;
      }
      const int64_t rows = offsets[mb + 1] - offsets[mb];
      if (rows == 0) return;
      const int32_t expert = expert_ids[mb];
      const int32_t* ids = sorted_ids + mb * BM;

      if constexpr (compressed) {
        // Keep tails of larger experts on FP8 to reuse decoded panels.
        if (rows <= 4 && (mb == 0 || expert != expert_ids[mb - 1])) {
          const auto* panel_scales = scales + expert * OC * (IC / 32) + nb * IC;
          if (!channel_metadata && has_invalid_mxfp4_scale(panel_scales, IC)) {
            invalid_scale.store(true, std::memory_order_relaxed);
            return;
          }
          // The 32-row FP8 workspace also fits four BF16 rows.
          auto* tiny_input = reinterpret_cast<at::BFloat16*>(gathered_input);
          if (nb_offset == 0) {
            for (int64_t m = 0; m < rows; ++m) {
              const int64_t index = down ? offsets[mb] + m : ids[m] / topk;
              if (fp32_tiny_input) {
                copy_stub(tiny_input + m * IC, fp32_tiny_input + index * IC, IC);
              } else {
                using Vec = at::vec::Vectorized<float>;
                using QVec = at::vec::Vectorized<fp8_t>;
                const Vec scale(activation_scales[index]);
                for (int64_t k = 0; k < IC; k += Vec::size()) {
                  const Vec q = at::vec::convert<float>(QVec::loadu(input + index * IC + k, Vec::size()));
                  store_from_float_ext(tiny_input + m * IC + k, q * scale);
                }
              }
            }
          }
          const auto* packed = weights + expert * OC * (IC / 2) + nb * BN * (IC / 2);
          const float* b = bias ? bias + expert * OC + nb * BN : nullptr;
          using tiny_output_t = std::conditional_t<down, at::BFloat16, output_t>;
          tiny_output_t* C;
          if constexpr (down) {
            C = tile;
          } else {
            C = output + offsets[mb] * OC + nb * BN;
          }
          tinygemm_kernel<at::BFloat16>(
              tiny_input, packed, C, nullptr, nullptr, b, panel_scales,
              rows, BN, IC, IC, BN, down ? BN : OC, false, 32);
          if constexpr (down) {
            for (int64_t m = 0; m < rows; ++m) {
              copy_mul_stub(output + ids[m] * OC + nb * BN,
                  tile + m * BN, topk_weights[ids[m]], BN);
            }
          }
          return;
        }
      }

      const fp8_t* __restrict__ A = down ? input + offsets[mb] * IC
                                         : (rows == 1 ? input + (ids[0] / topk) * IC : gathered_input);
      if (nb_offset == 0) {
        for (int64_t m = 0; m < rows; ++m) {
          const int64_t index = down ? offsets[mb] + m : ids[m] / topk;
          if constexpr (!down) {
            if (rows > 1) std::memcpy(gathered_input + m * IC, input + index * IC, IC);
          }
          row_scales[m] = activation_scales[index];
        }
      }

      const float* channel_scales = nullptr;
      float final_scale = 1.0f;
      if constexpr (compressed) {
        fp8_t* cached = B_tmp + tid * cache_stride + nb_offset * BN * IC;
        const bool unpack = mb == mb0 || expert != expert_ids[mb - 1];
        const auto* panel_scales = scales + expert * OC * (IC / 32) + nb * IC;
        const auto* packed = weights + expert * OC * (IC / 2) + nb * BN * (IC / 2);
        if (channel_metadata) {
          const uint8_t* meta = channel_metadata + (expert * NB + nb) * MXFP4_PANEL_META_BYTES;
          channel_scales = reinterpret_cast<const float*>(meta);
          if (unpack) {
            unpack_mxfp4_e4m3(cached, packed, panel_scales, IC, meta + BN * sizeof(float));
          }
        } else {
          channel_scales = local_scales[nb_offset];
          if (unpack) {
            alignas(32) uint8_t local_hi[BN];
            if (!compute_mxfp4_panel_metadata(
                    panel_scales, IC / 32, local_scales[nb_offset], local_hi)) {
              invalid_scale.store(true, std::memory_order_relaxed);
              return;
            }
            unpack_mxfp4_e4m3(cached, packed, panel_scales, IC, local_hi);
          }
        }
#ifdef CPUBLAS_BRGEMM_F8F8F32
        at::native::cpublas::brgemm(rows, BN, IC, IC, BN, BN, false, A, cached, total, true);
        used_brgemm = true;
#endif
      } else {
        const fp8_t* panel = weights + expert * OC * IC + nb * BN * IC;
        const scale_t* panel_scales = scales + (expert * NB + nb) * groups * BN;
        for (int64_t g = 0; g < groups;) {
          const float weight_scale = panel_scales[g * BN];
          int64_t next = g + 1;
          while (next < groups && panel_scales[next * BN] == weight_scale) ++next;
          const int64_t start = g * FP8_WEIGHT_BLOCK;
          const int64_t count = std::min(IC, next * FP8_WEIGHT_BLOCK) - start;
          const bool full_k = g == 0 && next == groups;
          if (!full_k && g == 0) zero_buffer(total, rows * BN);
#ifdef CPUBLAS_BRGEMM_F8F8F32
          at::native::cpublas::brgemm(rows, BN, count, IC, BN, BN,
              false, A + start, panel + start * BN, full_k ? total : partial, true);
          used_brgemm = true;
#endif
          if (full_k) {
            final_scale = weight_scale;
          } else {
            using Vec = at::vec::Vectorized<float>;
            const Vec scale(weight_scale);
            for (int64_t j = 0; j < rows * BN; j += Vec::size()) {
              (Vec::loadu(total + j) + Vec::loadu(partial + j) * scale).store(total + j);
            }
          }
          g = next;
        }
      }

      using Vec = at::vec::Vectorized<float>;
      constexpr int64_t VEC_SIZE = Vec::size();
      constexpr int64_t N_VECS = BN / VEC_SIZE;
      const float* b = bias ? bias + expert * OC + nb * BN : nullptr;
      const Vec weight_scale(final_scale);
      Vec cs[N_VECS], bv[N_VECS];
      for (int64_t v = 0; v < N_VECS; ++v) {
        if constexpr (compressed) cs[v] = Vec::loadu(channel_scales + v * VEC_SIZE);
        if (b) bv[v] = Vec::loadu(b + v * VEC_SIZE);
      }
      for (int64_t m = 0; m < rows; ++m) {
        const Vec activation_scale(row_scales[m]);
        for (int64_t v = 0; v < N_VECS; ++v) {
          const int64_t n = v * VEC_SIZE;
          Vec y = Vec::loadu(total + m * BN + n);
          if constexpr (compressed) {
            y = y * cs[v];
            y = b ? at::vec::fmadd(y, activation_scale, bv[v]) : y * activation_scale;
          } else {
            if (final_scale != 1.0f) y = y * weight_scale;
            // Preserve fused bias rounding for already-scaled accumulations.
            if (b && final_scale == 1.0f) {
              y = at::vec::fmadd(y, activation_scale, bv[v]);
            } else {
              y = y * activation_scale;
              if (b) y = y + bv[v];
            }
          }
          if constexpr (!down && std::is_same_v<output_t, float>) {
            y.store(output + (offsets[mb] + m) * OC + nb * BN + n);
          } else {
            y.store(total + m * BN + n);
          }
        }
        if constexpr (down) {
          copy_stub(tile + m * BN, total + m * BN, BN);
          copy_mul_stub(output + ids[m] * OC + nb * BN,
              tile + m * BN, topk_weights[ids[m]], BN);
        } else if constexpr (!std::is_same_v<output_t, float>) {
          copy_stub(output + (offsets[mb] + m) * OC + nb * BN, total + m * BN, BN);
        }
      }
    });
    if (used_brgemm) at::native::cpublas::brgemm_release();
  });
  TORCH_CHECK(!invalid_scale.load(std::memory_order_relaxed),
      "MXFP4 weight scales contain reserved E8M0 NaN encoding");
}

template <typename fp8_t, typename weight_t, typename scale_t>
void fused_experts_fp8_a8_kernel_impl(
    at::Tensor& output, const at::Tensor& input,
    const at::Tensor& packed_w1, const at::Tensor& packed_w2,
    const at::Tensor& As,
    const at::Tensor& w1s, const at::Tensor& w2s,
    const std::optional<at::Tensor>& w1_bias,
    const std::optional<at::Tensor>& w2_bias,
    const float* topk_weights, const int32_t* sorted_ids,
    const int32_t* expert_ids, const int32_t* offsets,
    int64_t N, int64_t topk, int64_t num_tokens_post_pad,
    float alpha, float limit, CPUActMethod act_func,
    const std::optional<at::Tensor>& w1_channel_metadata,
    const std::optional<at::Tensor>& w2_channel_metadata) {
  constexpr int64_t BLOCK_M = block_size_m();
  constexpr int64_t BLOCK_N_VAL = block_size_n();
  constexpr bool compressed = std::is_same_v<weight_t, uint8_t>;
  const int64_t M = input.size(0), K = input.size(1);
  const int64_t num_thread = at::get_num_threads();
  const int64_t cache_width = std::max(K, N);
  const int64_t MB = div_up(num_tokens_post_pad, BLOCK_M);
  bool has_brgemm = !compressed;
  if constexpr (compressed) {
    for (int64_t mb = 0; mb < MB; ++mb) {
      if (offsets[mb + 1] - offsets[mb] > 4) {
        has_brgemm = true;
        break;
      }
    }
  }
  const auto* fp8_input = input.data_ptr<fp8_t>();
  const auto* activation_scales = As.data_ptr<float>();
  const int64_t routed_rows = M * topk;
  const int64_t intermediate_bytes = compressed
      ? routed_rows * (3 * N * sizeof(float) + K * sizeof(at::BFloat16))
      : routed_rows * (3 * N + K) * sizeof(at::BFloat16);
  const int64_t a_bytes = num_thread * BLOCK_M * cache_width;
  const int64_t b_bytes = num_thread * (compressed && has_brgemm ? MAX_CACHE_BLOCK_SIZE : 0) * BLOCK_N_VAL * cache_width;
  const int64_t c_bytes = num_thread * (compressed ? 1 : 2) * BLOCK_M * BLOCK_N_VAL * sizeof(float);
  auto arena = at::empty({intermediate_bytes + a_bytes + b_bytes + c_bytes}, input.options().dtype(at::kByte));
  auto* arena_data = arena.data_ptr<uint8_t>();
  at::BFloat16* ic0_bf16 = nullptr;
  at::BFloat16* ic1_bf16 = nullptr;
  at::BFloat16* ic2 = nullptr;
  float* ic0_fp32 = nullptr;
  float* ic1_fp32 = nullptr;
  if constexpr (compressed) {
    ic0_fp32 = reinterpret_cast<float*>(arena_data);
    ic1_fp32 = ic0_fp32 + routed_rows * 2 * N;
    ic2 = reinterpret_cast<at::BFloat16*>(ic1_fp32 + routed_rows * N);
  } else {
    ic0_bf16 = reinterpret_cast<at::BFloat16*>(arena_data);
    ic1_bf16 = ic0_bf16 + routed_rows * 2 * N;
    ic2 = ic1_bf16 + routed_rows * N;
  }
  auto* A_tmp = reinterpret_cast<fp8_t*>(arena_data + intermediate_bytes);
  auto* B_tmp = A_tmp + a_bytes;
  auto* C_tmp = reinterpret_cast<float*>(B_tmp + b_bytes);
  // stage 1: intermediate_cache0 = hidden_states @ w1
  if constexpr (compressed) {
    fp8_moe_project<fp8_t, weight_t, scale_t, false, float>(
        ic0_fp32, fp8_input, activation_scales,
        nullptr,
        packed_w1.data_ptr<weight_t>(), w1s.data_ptr<scale_t>(), w1_bias ? w1_bias->data_ptr<float>() : nullptr,
        w1_channel_metadata ? w1_channel_metadata->data_ptr<uint8_t>() : nullptr,
        A_tmp, B_tmp, C_tmp,
        topk_weights, sorted_ids, expert_ids, offsets, 2 * N, K, topk, MB, cache_width);
  } else {
    fp8_moe_project<fp8_t, weight_t, scale_t, false>(
        ic0_bf16, fp8_input, activation_scales,
        nullptr,
        packed_w1.data_ptr<weight_t>(), w1s.data_ptr<scale_t>(), w1_bias ? w1_bias->data_ptr<float>() : nullptr,
        nullptr,
        A_tmp, B_tmp, C_tmp,
        topk_weights, sorted_ids, expert_ids, offsets, 2 * N, K, topk, MB, cache_width);
  }
  // stage 1.5: activation and gate/up multiplication
  at::parallel_for(0, routed_rows, 0, [&](int64_t begin, int64_t end) {
    for (int64_t m = begin; m < end; ++m) {
      if constexpr (compressed) {
        activation_stub<float, float>(
            ic1_fp32 + m * N, ic0_fp32 + m * 2 * N, N,
            act_func, alpha, limit);
      } else {
        activation_stub<at::BFloat16, at::BFloat16>(
            ic1_bf16 + m * N, ic0_bf16 + m * 2 * N, N,
            act_func, alpha, limit);
      }
    }
  });
  at::Tensor quantized, scales;
  if (has_brgemm) {
    at::Tensor activated;
    if constexpr (compressed) {
      activated = at::from_blob(ic1_fp32, {routed_rows, N}, input.options().dtype(at::kFloat));
    } else {
      activated = at::from_blob(ic1_bf16, {routed_rows, N}, input.options().dtype(at::kBFloat16));
    }
    std::tie(quantized, scales) = quantize_fp8e4m3_rows(activated);
  }
  // stage 2: intermediate_cache2 = intermediate_cache1 @ w2
  if constexpr (compressed) {
    fp8_moe_project<fp8_t, weight_t, scale_t, true>(
        ic2, quantized.defined() ? quantized.data_ptr<fp8_t>() : nullptr,
        scales.defined() ? scales.data_ptr<float>() : nullptr,
        ic1_fp32,
        packed_w2.data_ptr<weight_t>(), w2s.data_ptr<scale_t>(), w2_bias ? w2_bias->data_ptr<float>() : nullptr,
        w2_channel_metadata ? w2_channel_metadata->data_ptr<uint8_t>() : nullptr,
        A_tmp, B_tmp, C_tmp,
        topk_weights, sorted_ids, expert_ids, offsets, K, N, topk, MB, cache_width);
  } else {
    fp8_moe_project<fp8_t, weight_t, scale_t, true>(
        ic2, quantized.defined() ? quantized.data_ptr<fp8_t>() : nullptr,
        scales.defined() ? scales.data_ptr<float>() : nullptr, nullptr,
        packed_w2.data_ptr<weight_t>(), w2s.data_ptr<scale_t>(), w2_bias ? w2_bias->data_ptr<float>() : nullptr,
        nullptr,
        A_tmp, B_tmp, C_tmp,
        topk_weights, sorted_ids, expert_ids, offsets, K, N, topk, MB, cache_width);
  }
  // stage 3: output = sum(ic2, dim=topk)  [M, K]
  auto* output_data = output.data_ptr<at::BFloat16>();
  at::parallel_for(0, M, 0, [&](int64_t begin, int64_t end) {
    for (int64_t m = begin; m < end; ++m) {
      sum_stub(output_data + m * K, ic2 + m * topk * K, topk, K);
    }
  });
}

}  // namespace

at::Tensor mxfp4_moe_channel_metadata(const at::Tensor& scales) {
  TORCH_CHECK(scales.device().is_cpu() && scales.is_contiguous(), "MXFP4 scales must be contiguous CPU tensors");
  TORCH_CHECK(scales.scalar_type() == at::kByte && scales.dim() == 3, "MXFP4 scales must have uint8 shape [E, OC, IC/32]");
  constexpr int64_t BN = block_size_n();
  const int64_t E = scales.size(0), OC = scales.size(1), groups = scales.size(2);
  TORCH_CHECK(OC % BN == 0 && groups > 0, "MXFP4 scales require aligned outputs and nonempty input");
  auto metadata = at::empty({E, OC / BN, MXFP4_PANEL_META_BYTES}, scales.options().dtype(at::kByte));
  const auto* source = scales.data_ptr<uint8_t>();
  auto* out = metadata.data_ptr<uint8_t>();
  std::atomic<bool> invalid_scale{false};
  at::parallel_for(0, E * OC / BN, 1, [&](int64_t begin, int64_t end) {
    for (int64_t p = begin; p < end; ++p) {
      uint8_t* panel = out + p * MXFP4_PANEL_META_BYTES;
      if (!compute_mxfp4_panel_metadata(
              source + p * groups * BN,
              groups,
              reinterpret_cast<float*>(panel),
              panel + BN * sizeof(float))) {
        invalid_scale.store(true, std::memory_order_relaxed);
      }
    }
  });
  TORCH_CHECK(!invalid_scale.load(std::memory_order_relaxed), "MXFP4 weight scales contain reserved E8M0 NaN encoding");
  return metadata;
}

void fused_experts_fp8_a8(
    at::Tensor& output, const at::Tensor& input,
    const at::Tensor& w1, const at::Tensor& w2,
    const at::Tensor& activation_scales,
    const at::Tensor& w1s, const at::Tensor& w2s,
    const std::optional<at::Tensor>& w1_bias,
    const std::optional<at::Tensor>& w2_bias,
    const float* topk_weights, const int32_t* sorted_ids,
    const int32_t* expert_ids, const int32_t* offsets,
    int64_t N, int64_t topk, int64_t num_tokens_post_pad,
    float alpha, float limit, CPUActMethod act_func,
    const std::optional<at::Tensor>& w1_channel_metadata,
    const std::optional<at::Tensor>& w2_channel_metadata) {
  if (w1.scalar_type() == at::kByte) {
    fused_experts_fp8_a8_kernel_impl<at::Float8_e4m3fn, uint8_t, uint8_t>(
        output, input, w1, w2, activation_scales, w1s, w2s, w1_bias, w2_bias,
        topk_weights, sorted_ids, expert_ids, offsets, N, topk, num_tokens_post_pad,
        alpha, limit, act_func, w1_channel_metadata, w2_channel_metadata);
  } else {
    fused_experts_fp8_a8_kernel_impl<at::Float8_e4m3fn, at::Float8_e4m3fn, float>(
        output, input, w1, w2, activation_scales, w1s, w2s, w1_bias, w2_bias,
        topk_weights, sorted_ids, expert_ids, offsets, N, topk, num_tokens_post_pad,
        alpha, limit, act_func, w1_channel_metadata, w2_channel_metadata);
  }
}
