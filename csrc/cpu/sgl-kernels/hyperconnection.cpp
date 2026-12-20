// Fused Qwen4Exp HyperConnection (gated residual) combine + mix for CPU.
//
// One call replaces the HC glue around a decoder block: combine the pending
// block output into the multi-stream state, grouped GemmaRMSNorm, the merged
// low-rank down (+ injection) projection, SiLU, the up projection and the
// sigmoid-gated mean over the streams. Both projections read weights packed
// once by convert_weight_packed: single-row (decode) calls run VNNI BF16 GEMVs,
// larger batches AMX brgemm tiles. Narrow projections split K across threads.
// Intermediate roundings to BF16 match the PyTorch reference in
// vllm/models/qwen4_exp/cpu/hyperconnection.py.

#include <algorithm>
#include <cmath>
#include <cstring>
#include <tuple>

#include "common.h"
#include "packed_linear.h"
#include "vec.h"

namespace {

using packed_linear::load_bf16x16;
using packed_linear::project;
using packed_linear::store_bf16x16;

inline float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }

using fVec = at::vec::Vectorized<float>;

inline fVec sigmoid(const fVec& x) {
  const fVec one(1.f);
  return one / (one + x.neg().exp());
}

inline fVec load_fvec(const at::BFloat16* p) { return fVec(load_bf16x16(p)); }

inline void store_fvec(at::BFloat16* p, const fVec& v) {
  store_bf16x16(p, __m512(v));
}

// Combine (optional) and grouped GemmaRMSNorm, one (row, stream) per task. The
// norm weight is either per stream ([streams * hidden_size]) or shared.
void combine_and_norm(const at::BFloat16* hidden,
                      const at::BFloat16* block_output,
                      const at::BFloat16* injection,
                      const at::BFloat16* norm_weight, bool per_stream_weight,
                      at::BFloat16* combined, at::BFloat16* normed,
                      int64_t rows, int64_t streams, int64_t hidden_size,
                      float eps) {
  const int64_t width = streams * hidden_size;
  at::parallel_for(0, rows * streams, 1, [&](int64_t begin, int64_t end) {
    for (int64_t task = begin; task < end; ++task) {
      const int64_t m = task / streams;
      const int64_t s = task % streams;
      const int64_t offset = m * width + s * hidden_size;
      const at::BFloat16* src = hidden + offset;
      if (block_output != nullptr) {
        const float scale =
            injection == nullptr
                ? 1.f
                : 2.f * sigmoid(static_cast<float>(injection[m * streams + s]) /
                                streams);
        const __m512 vscale = _mm512_set1_ps(scale);
        const at::BFloat16* block_row = block_output + m * hidden_size;
        for (int64_t c = 0; c < hidden_size; c += 16) {
          store_bf16x16(combined + offset + c,
                        _mm512_fmadd_ps(load_bf16x16(block_row + c), vscale,
                                        load_bf16x16(src + c)));
        }
        src = combined + offset;
      }
      __m512 sum_sq = _mm512_setzero_ps();
      for (int64_t c = 0; c < hidden_size; c += 16) {
        const __m512 v = load_bf16x16(src + c);
        sum_sq = _mm512_fmadd_ps(v, v, sum_sq);
      }
      const __m512 rrms = _mm512_set1_ps(
          1.f / std::sqrt(_mm512_reduce_add_ps(sum_sq) / hidden_size + eps));
      const at::BFloat16* weight =
          norm_weight + (per_stream_weight ? s * hidden_size : 0);
      for (int64_t c = 0; c < hidden_size; c += 16) {
        const __m512 y = _mm512_mul_ps(load_bf16x16(src + c), rrms);
        store_bf16x16(normed + offset + c,
                      _mm512_fmadd_ps(y, load_bf16x16(weight + c), y));
      }
    }
  });
}

}  // namespace

std::tuple<at::Tensor, at::Tensor, at::Tensor> hc_gated_residual_mix_cpu(
    const at::Tensor& hidden, const std::optional<at::Tensor>& block_output,
    const std::optional<at::Tensor>& injection, const at::Tensor& norm_weight,
    const at::Tensor& packed_down_weight, const at::Tensor& packed_up_weight,
    int64_t hc_count, int64_t lowrank, double eps, int64_t num_injection) {
  CHECK_INPUT(hidden);
  CHECK_INPUT(norm_weight);
  CHECK_INPUT(packed_down_weight);
  CHECK_INPUT(packed_up_weight);
  CHECK_DIM(2, hidden);
  CHECK_DIM(2, packed_down_weight);
  CHECK_DIM(2, packed_up_weight);
  TORCH_CHECK(hidden.scalar_type() == at::kBFloat16, "hidden must be bfloat16");
  const int64_t rows = hidden.size(0);
  const int64_t width = hidden.size(1);
  TORCH_CHECK(hc_count > 0 && width % hc_count == 0, "invalid hc_count");
  const int64_t hidden_size = width / hc_count;
  TORCH_CHECK(hidden_size % 16 == 0, "hidden size must be a multiple of 16");
  TORCH_CHECK(
      norm_weight.numel() == width || norm_weight.numel() == hidden_size,
      "norm_weight must cover one stream or all streams");
  TORCH_CHECK(lowrank % 16 == 0, "lowrank must be a multiple of 16");
  const int64_t down_size = packed_down_weight.size(0);
  CHECK_EQ(packed_down_weight.size(1), width);
  CHECK_EQ(packed_up_weight.size(0), width);
  CHECK_EQ(packed_up_weight.size(1), lowrank);
  TORCH_CHECK(down_size % 16 == 0 && down_size >= lowrank + num_injection,
              "down projection must be 16-aligned and cover its outputs");

  const at::BFloat16* block_ptr = nullptr;
  if (block_output.has_value()) {
    const at::Tensor& block = block_output.value();
    CHECK_INPUT(block);
    CHECK_EQ(block.size(0), rows);
    CHECK_EQ(block.size(1), hidden_size);
    block_ptr = block.data_ptr<at::BFloat16>();
  }
  const at::BFloat16* injection_ptr = nullptr;
  if (injection.has_value()) {
    TORCH_CHECK(block_output.has_value(), "injection requires block_output");
    const at::Tensor& inj = injection.value();
    CHECK_INPUT(inj);
    CHECK_EQ(inj.size(0), rows);
    CHECK_EQ(inj.size(1), hc_count);
    injection_ptr = inj.data_ptr<at::BFloat16>();
  }

  const auto options = hidden.options();
  at::Tensor combined = block_output.has_value()
                            ? at::empty({rows, width}, options)
                            : at::empty({0}, options);
  at::Tensor normed = at::empty({rows, width}, options);
  combine_and_norm(
      hidden.data_ptr<at::BFloat16>(), block_ptr, injection_ptr,
      norm_weight.data_ptr<at::BFloat16>(), norm_weight.numel() == width,
      block_output.has_value() ? combined.data_ptr<at::BFloat16>() : nullptr,
      normed.data_ptr<at::BFloat16>(), rows, hc_count, hidden_size,
      static_cast<float>(eps));

  const at::Tensor down = project(normed, packed_down_weight);
  at::Tensor activated = at::empty({rows, lowrank}, options);
  {
    const at::BFloat16* down_ptr = down.data_ptr<at::BFloat16>();
    at::BFloat16* act_ptr = activated.data_ptr<at::BFloat16>();
    const fVec inv_count(1.f / hc_count);
    const int64_t chunks = lowrank / 16;
    at::parallel_for(0, rows * chunks, 16, [&](int64_t begin, int64_t end) {
      for (int64_t task = begin; task < end; ++task) {
        const int64_t m = task / chunks;
        const int64_t r = (task % chunks) * 16;
        const fVec x = load_fvec(down_ptr + m * down_size + r) * inv_count;
        store_fvec(act_ptr + m * lowrank + r, x * sigmoid(x));
      }
    });
  }
  const at::Tensor gate = project(activated, packed_up_weight);

  at::Tensor block_input = at::empty({rows, hidden_size}, options);
  {
    const at::BFloat16* normed_ptr = normed.data_ptr<at::BFloat16>();
    const at::BFloat16* gate_ptr = gate.data_ptr<at::BFloat16>();
    at::BFloat16* out_ptr = block_input.data_ptr<at::BFloat16>();
    const int64_t chunks = hidden_size / 16;
    at::parallel_for(0, rows * chunks, 1, [&](int64_t begin, int64_t end) {
      for (int64_t task = begin; task < end; ++task) {
        const int64_t m = task / chunks;
        const int64_t c = (task % chunks) * 16;
        fVec acc(0.f);
        for (int64_t s = 0; s < hc_count; ++s) {
          const int64_t offset = m * width + s * hidden_size + c;
          acc = at::vec::fmadd(load_fvec(normed_ptr + offset),
                               sigmoid(load_fvec(gate_ptr + offset)), acc);
        }
        store_fvec(out_ptr + m * hidden_size + c, acc * fVec(1.f / hc_count));
      }
    });
  }
  at::Tensor new_injection =
      down.narrow(1, lowrank, num_injection).contiguous();
  return {combined, block_input, new_injection};
}
