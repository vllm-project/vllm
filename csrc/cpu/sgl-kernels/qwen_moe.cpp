// Qwen-style sparse MoE block for CPU, as one op: router, softmax top-k,
// block-FP8 or MXFP4 routed experts, and the sigmoid-gated shared expert added
// on top.
//
// Replaces the per-layer graph glue around fused_experts_cpu (router top-k
// softmax, the shared expert's SiLU-and-mul, gate and add) and runs the
// router and shared-expert projections as packed GEMVs. BF16 rounding follows
// the PyTorch path: the router weights and every intermediate output are
// rounded to BF16.

#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

#include "common.h"
#include "gemm.h"
#include "packed_linear.h"
#include "vec.h"

// Defined in csrc/cpu/sgl-kernels/gemm_fp8.cpp (declared in gemm.h) and
// csrc/cpu/sgl-kernels/moe.cpp.
void fused_experts_cpu(at::Tensor& out, at::Tensor& hidden_states,
                       at::Tensor& w1, at::Tensor& w2, at::Tensor& topk_weights,
                       at::Tensor& topk_ids, int64_t moe_comp_method,
                       const std::optional<at::Tensor>& w1_scale,
                       const std::optional<at::Tensor>& w2_scale,
                       const std::optional<at::Tensor>& w1_zero,
                       const std::optional<at::Tensor>& w2_zero,
                       const std::optional<at::Tensor>& a1_scale,
                       const std::optional<std::vector<int64_t>> block_size,
                       const std::optional<at::Tensor>& w1_bias,
                       const std::optional<at::Tensor>& w2_bias,
                       const std::optional<double>& alpha,
                       const std::optional<double>& limit, bool is_vnni,
                       int64_t act_method);

namespace {

using packed_linear::load_bf16x16;
using packed_linear::project;
using packed_linear::store_bf16x16;
using fVec = at::vec::Vectorized<float>;

constexpr int64_t kFp8W8A16 = 2;
constexpr int64_t kMxfp4 = 4;
constexpr int64_t kSiluAndMul = 0;
// Up to this many tokens the routed experts skip fused_experts_cpu's token
// sorting and padding and run as two passes of GEMVs.
constexpr int64_t kMaxSmallBatchTokens = 4;

inline float round_bf16(float v) {
  return static_cast<float>(static_cast<at::BFloat16>(v));
}

inline __m512 round_bf16(__m512 v) {
  return CVT_BF16_TO_FP32((__m256i)_mm512_cvtneps_pbh(v));
}

inline fVec sigmoid(const fVec& x) {
  return fVec(1.f) / (fVec(1.f) + x.neg().exp());
}

// Top-k of each logits row, weighted by a softmax over the selected logits.
void softmax_topk(const at::BFloat16* logits, int64_t tokens,
                  int64_t num_experts, int64_t top_k, float* topk_weights,
                  int32_t* topk_ids) {
  at::parallel_for(0, tokens, 1, [&](int64_t begin, int64_t end) {
    std::vector<int32_t> order(num_experts);
    for (int64_t t = begin; t < end; ++t) {
      const at::BFloat16* row = logits + t * num_experts;
      std::iota(order.begin(), order.end(), 0);
      std::partial_sort(order.begin(), order.begin() + top_k, order.end(),
                        [&](int32_t a, int32_t b) {
                          const float va = static_cast<float>(row[a]);
                          const float vb = static_cast<float>(row[b]);
                          return va > vb || (va == vb && a < b);
                        });
      float* weights = topk_weights + t * top_k;
      const float max_logit = static_cast<float>(row[order[0]]);
      float sum = 0.f;
      for (int64_t i = 0; i < top_k; ++i) {
        weights[i] = std::exp(static_cast<float>(row[order[i]]) - max_logit);
        sum += weights[i];
      }
      for (int64_t i = 0; i < top_k; ++i) {
        weights[i] = round_bf16(weights[i] / sum);
        topk_ids[t * top_k + i] = order[i];
      }
    }
  });
}

// act[t, :] = silu(gate_up[t, :I]) * gate_up[t, I:].
void silu_and_mul(const at::BFloat16* gate_up, at::BFloat16* act,
                  int64_t tokens, int64_t inter) {
  const int64_t chunks = inter / 16;
  at::parallel_for(0, tokens * chunks, 64, [&](int64_t begin, int64_t end) {
    for (int64_t task = begin; task < end; ++task) {
      const int64_t t = task / chunks;
      const int64_t c = task % chunks * 16;
      const fVec g(load_bf16x16(gate_up + t * 2 * inter + c));
      const fVec u(load_bf16x16(gate_up + t * 2 * inter + inter + c));
      store_bf16x16(act + t * inter + c, __m512(g * sigmoid(g) * u));
    }
  });
}

// out[t, :] += sigmoid(x[t, :] . gate_weight) * shared[t, :].
void add_gated(const at::BFloat16* x, const at::BFloat16* gate_weight,
               const at::BFloat16* shared, at::BFloat16* out, int64_t tokens,
               int64_t hidden) {
  at::parallel_for(0, tokens, 1, [&](int64_t begin, int64_t end) {
    for (int64_t t = begin; t < end; ++t) {
      __m512 dot = _mm512_setzero_ps();
      for (int64_t c = 0; c < hidden; c += 16) {
        dot = _mm512_fmadd_ps(load_bf16x16(x + t * hidden + c),
                              load_bf16x16(gate_weight + c), dot);
      }
      const float logit = round_bf16(_mm512_reduce_add_ps(dot));
      const __m512 gate =
          _mm512_set1_ps(round_bf16(1.f / (1.f + std::exp(-logit))));
      for (int64_t c = 0; c < hidden; c += 16) {
        const int64_t offset = t * hidden + c;
        const __m512 gated =
            round_bf16(_mm512_mul_ps(load_bf16x16(shared + offset), gate));
        store_bf16x16(out + offset,
                      _mm512_add_ps(load_bf16x16(out + offset), gated));
      }
    }
  });
}

// Routed experts for a few tokens, with the same micro-kernels, activation
// and BF16 rounding as fused_experts_cpu. Pass 1 computes the gate and up
// blocks of every (token, expert) pair and applies SiLU-and-mul; pass 2
// computes each 32-column output block of a token over its experts and sums
// them with the routing weights. Each weight row has a scale per block_k
// inputs, shared by block_n rows (block-FP8) or per row (MXFP4, block_n = 1).
template <typename packed_t, typename scale_t>
void routed_experts_small(const at::BFloat16* x, const packed_t* w13,
                          const packed_t* w2, const scale_t* w13_scale,
                          const scale_t* w2_scale, const float* topk_weights,
                          const int32_t* topk_ids, at::BFloat16* out,
                          int64_t tokens, int64_t top_k, int64_t hidden,
                          int64_t inter, int64_t block_n, int64_t block_k) {
  constexpr int64_t BLOCK_N = block_size_n();
  const int64_t pairs = tokens * top_k;
  const int64_t inter_blocks = inter / BLOCK_N;
  const int64_t hidden_blocks = hidden / BLOCK_N;
  const int64_t w13_row = get_row_size<packed_t>(hidden);
  const int64_t w2_row = get_row_size<packed_t>(inter);
  const int64_t w13_scale_k = hidden / block_k;
  const int64_t w2_scale_k = inter / block_k;
  at::Tensor act_buffer = at::empty({pairs, inter}, at::kBFloat16);
  at::BFloat16* act = act_buffer.data_ptr<at::BFloat16>();

  at::parallel_for(0, pairs * inter_blocks, 0, [&](int64_t begin, int64_t end) {
    alignas(64) at::BFloat16 gate[BLOCK_N];
    alignas(64) at::BFloat16 up[BLOCK_N];
    for (int64_t task = begin; task < end; ++task) {
      const int64_t pair = task / inter_blocks;
      const int64_t nb = task % inter_blocks;
      const int64_t expert = topk_ids[pair];
      const at::BFloat16* a = x + pair / top_k * hidden;
      for (int64_t half = 0; half < 2; ++half) {
        const int64_t b = nb + half * inter_blocks;
        tinygemm_kernel<at::BFloat16>(
            a, w13 + (expert * 2 * inter + b * BLOCK_N) * w13_row,
            half == 0 ? gate : up, /*Btmp=*/nullptr, /*Ctmp=*/nullptr,
            /*Bbias=*/nullptr,
            w13_scale +
                (expert * (2 * inter / block_n) + b * BLOCK_N / block_n) *
                    w13_scale_k,
            /*M=*/1, BLOCK_N, hidden, hidden, BLOCK_N, BLOCK_N, /*brg=*/false,
            block_k);
      }
      for (int64_t c = 0; c < BLOCK_N; c += 16) {
        const fVec g(load_bf16x16(gate + c));
        const fVec u(load_bf16x16(up + c));
        store_bf16x16(act + pair * inter + nb * BLOCK_N + c,
                      __m512(fast_silu(g) * u));
      }
    }
  });

  at::parallel_for(
      0, tokens * hidden_blocks, 0, [&](int64_t begin, int64_t end) {
        alignas(64) at::BFloat16 expert_out[BLOCK_N];
        for (int64_t task = begin; task < end; ++task) {
          const int64_t t = task / hidden_blocks;
          const int64_t ob = task % hidden_blocks;
          __m512 acc0 = _mm512_setzero_ps();
          __m512 acc1 = _mm512_setzero_ps();
          for (int64_t i = 0; i < top_k; ++i) {
            const int64_t pair = t * top_k + i;
            const int64_t expert = topk_ids[pair];
            tinygemm_kernel<at::BFloat16>(
                act + pair * inter,
                w2 + (expert * hidden + ob * BLOCK_N) * w2_row, expert_out,
                /*Btmp=*/nullptr, /*Ctmp=*/nullptr, /*Bbias=*/nullptr,
                w2_scale +
                    (expert * (hidden / block_n) + ob * BLOCK_N / block_n) *
                        w2_scale_k,
                /*M=*/1, BLOCK_N, inter, inter, BLOCK_N, BLOCK_N, /*brg=*/false,
                block_k);
            const __m512 weight = _mm512_set1_ps(topk_weights[pair]);
            acc0 = _mm512_add_ps(acc0, round_bf16(_mm512_mul_ps(
                                           load_bf16x16(expert_out), weight)));
            acc1 = _mm512_add_ps(
                acc1, round_bf16(_mm512_mul_ps(load_bf16x16(expert_out + 16),
                                               weight)));
          }
          store_bf16x16(out + t * hidden + ob * BLOCK_N, acc0);
          store_bf16x16(out + t * hidden + ob * BLOCK_N + 16, acc1);
        }
      });
}

}  // namespace

// x: [T, H]. router_weight, shared_gate_up ([2I, H]) and shared_down ([H, I])
// are packed by convert_weight_packed; shared_gate is the plain [1, H] gate.
// w13, w2 and their scales are the block-FP8 or MXFP4 (uint8 w13, block_size
// [1, 32]) experts as prepared for fused_experts_cpu. Returns [T, H] (a
// partial sum under tensor parallelism).
at::Tensor qwen_moe_cpu(const at::Tensor& x, const at::Tensor& router_weight,
                        at::Tensor& w13, at::Tensor& w2,
                        const at::Tensor& w13_scale, const at::Tensor& w2_scale,
                        std::vector<int64_t> block_size, int64_t top_k,
                        const std::optional<at::Tensor>& shared_gate_up,
                        const std::optional<at::Tensor>& shared_down,
                        const std::optional<at::Tensor>& shared_gate) {
  CHECK_INPUT(x);
  CHECK_DIM(2, x);
  TORCH_CHECK(x.scalar_type() == at::kBFloat16, "qwen_moe_cpu: expects BF16");
  const int64_t tokens = x.size(0);
  const int64_t hidden = x.size(1);
  TORCH_CHECK(hidden % 16 == 0, "qwen_moe_cpu: hidden size must be 16-aligned");
  const bool has_shared = shared_gate_up.has_value();
  TORCH_CHECK(has_shared == shared_down.has_value() &&
                  has_shared == shared_gate.has_value(),
              "qwen_moe_cpu: pass all shared-expert weights or none");
  if (tokens == 0) {
    return at::empty_like(x);
  }

  const at::Tensor logits = project(x, router_weight);
  const int64_t num_experts = logits.size(1);
  at::Tensor topk_weights =
      at::empty({tokens, top_k}, x.options().dtype(at::kFloat));
  at::Tensor topk_ids = at::empty({tokens, top_k}, x.options().dtype(at::kInt));
  softmax_topk(logits.data_ptr<at::BFloat16>(), tokens, num_experts, top_k,
               topk_weights.data_ptr<float>(), topk_ids.data_ptr<int32_t>());

  TORCH_CHECK(block_size.size() == 2,
              "qwen_moe_cpu: expects [block_n, block_k]");
  const bool mxfp4 = w13.scalar_type() == at::kByte;
  TORCH_CHECK(!mxfp4 || (block_size[0] == 1 && block_size[1] == 32),
              "qwen_moe_cpu: MXFP4 experts expect block_size [1, 32]");
  at::Tensor out = at::empty_like(x);
  const int64_t expert_inter = w13.size(1) / 2;
  const auto run_small = [&](const auto* w13_ptr, const auto* w2_ptr,
                             const auto* w13_scale_ptr,
                             const auto* w2_scale_ptr) {
    routed_experts_small(
        x.data_ptr<at::BFloat16>(), w13_ptr, w2_ptr, w13_scale_ptr,
        w2_scale_ptr, topk_weights.data_ptr<float>(),
        topk_ids.data_ptr<int32_t>(), out.data_ptr<at::BFloat16>(), tokens,
        top_k, hidden, expert_inter, block_size[0], block_size[1]);
  };
  if (tokens <= kMaxSmallBatchTokens &&
      (mxfp4 || block_size[0] % block_size_n() == 0) &&
      expert_inter % block_size_n() == 0 && hidden % block_size_n() == 0) {
    if (mxfp4) {
      run_small(w13.data_ptr<uint8_t>(), w2.data_ptr<uint8_t>(),
                w13_scale.data_ptr<uint8_t>(), w2_scale.data_ptr<uint8_t>());
    } else {
      run_small(w13.data_ptr<at::Float8_e4m3fn>(),
                w2.data_ptr<at::Float8_e4m3fn>(), w13_scale.data_ptr<float>(),
                w2_scale.data_ptr<float>());
    }
  } else {
    at::Tensor hidden_states = x;
    fused_experts_cpu(out, hidden_states, w13, w2, topk_weights, topk_ids,
                      mxfp4 ? kMxfp4 : kFp8W8A16, w13_scale, w2_scale,
                      std::nullopt, std::nullopt, std::nullopt, block_size,
                      std::nullopt, std::nullopt, std::nullopt, std::nullopt,
                      /*is_vnni=*/true, kSiluAndMul);
  }
  if (!has_shared) {
    return out;
  }

  const at::Tensor gate_up = project(x, shared_gate_up.value());
  const int64_t inter = gate_up.size(1) / 2;
  TORCH_CHECK(inter % 16 == 0,
              "qwen_moe_cpu: shared expert size must be 16-aligned");
  at::Tensor act = at::empty({tokens, inter}, x.options());
  silu_and_mul(gate_up.data_ptr<at::BFloat16>(), act.data_ptr<at::BFloat16>(),
               tokens, inter);
  const at::Tensor shared = project(act, shared_down.value());
  CHECK_EQ(shared_gate.value().numel(), hidden);
  add_gated(x.data_ptr<at::BFloat16>(),
            shared_gate.value().data_ptr<at::BFloat16>(),
            shared.data_ptr<at::BFloat16>(), out.data_ptr<at::BFloat16>(),
            tokens, hidden);
  return out;
}
