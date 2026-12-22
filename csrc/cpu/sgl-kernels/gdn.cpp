// Qwen-style Gated DeltaNet layer core for CPU, as one op for every batch.
//
// Replaces the Python GDN path between the projections and out_proj: split
// the projection outputs, update the causal-conv state, run the gated delta
// rule and the gated RMSNorm with z. Tokens come in up to three groups:
//   - speculative-verify sequences (several tokens each, resuming from and
//     recording per-token states for draft rollback),
//   - decode requests (one token each, at the front of the batch),
//   - prefill chunks (varlen, with optional prefix-cache checkpoints).
// Each group mirrors the PyTorch path in
// vllm/model_executor/layers/mamba/ops/cpu/gdn_attention.py; RMSNormGated
// (norm before a SiLU or sigmoid gate, FP32 math) runs once over all tokens.

#include <cmath>
#include <vector>

#include "common.h"
#include "vec.h"

// Defined in csrc/cpu/sgl-kernels/conv.cpp and fla.cpp.
at::Tensor causal_conv1d_update_cpu(
    const at::Tensor& x, const at::Tensor& conv_states,
    const at::Tensor& weight, const std::optional<at::Tensor>& bias,
    bool silu_activation, const std::optional<at::Tensor>& num_accepted_tokens,
    const std::optional<at::Tensor>& conv_state_indices, int64_t pad_slot_id,
    bool is_weight_packed);
at::Tensor causal_conv1d_fwd_cpu(
    const at::Tensor& x, const at::Tensor& weight,
    const std::optional<at::Tensor>& bias,
    const std::optional<at::Tensor>& conv_states,
    const std::optional<at::Tensor>& query_start_loc,
    const std::optional<at::Tensor>& cache_indices,
    const std::optional<at::Tensor>& has_initial_state, bool silu_activation,
    int64_t pad_slot_id, bool is_weight_packed);
at::Tensor fused_sigmoid_gating_delta_rule_update_cpu(
    const at::Tensor& A_log, const at::Tensor& dt_bias, const at::Tensor& q,
    const at::Tensor& k, const at::Tensor& v, const at::Tensor& a,
    const at::Tensor& b, at::Tensor& initial_state_source,
    const at::Tensor& initial_state_indices, const at::Tensor& cu_seqlens,
    bool use_qk_l2norm_in_kernel, double softplus_beta,
    double softplus_threshold);
at::Tensor fused_sigmoid_gating_delta_rule_update_spec_cpu(
    const at::Tensor& A_log, const at::Tensor& dt_bias, const at::Tensor& q,
    const at::Tensor& k, const at::Tensor& v, const at::Tensor& a,
    const at::Tensor& b, at::Tensor& initial_state_source,
    const at::Tensor& spec_state_indices, const at::Tensor& num_accepted_tokens,
    const at::Tensor& cu_seqlens, bool use_qk_l2norm_in_kernel,
    double softplus_beta, double softplus_threshold);
std::tuple<at::Tensor, at::Tensor> fused_gdn_gating_cpu(
    const at::Tensor& A_log, const at::Tensor& a, const at::Tensor& b,
    const at::Tensor& dt_bias);
std::tuple<at::Tensor, at::Tensor> chunk_gated_delta_rule_cpu(
    const at::Tensor& query, const at::Tensor& key, const at::Tensor& value,
    const at::Tensor& g, const at::Tensor& beta,
    const at::Tensor& initial_state, bool output_final_state,
    const at::Tensor& cu_seqlens, bool head_first, bool use_qk_l2norm_in_kernel,
    const at::Tensor& initial_state_indices, double eps,
    const std::optional<at::Tensor>& checkpoint_offsets,
    const std::optional<at::Tensor>& checkpoint_slots);

namespace {

using fVec = at::vec::Vectorized<float>;

constexpr int64_t kPadSlotId = -1;
constexpr double kChunkEps = 1e-5;

inline __m512 load_bf16x16(const at::BFloat16* p) {
  return CVT_BF16_TO_FP32(
      _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)));
}

inline float round_bf16(float v) {
  return static_cast<float>(static_cast<at::BFloat16>(v));
}

// Shapes of one GDN layer (per tensor-parallel rank).
struct Dims {
  int64_t num_k_heads, head_k_dim, num_v_heads, head_v_dim;
  int64_t key_dim() const { return num_k_heads * head_k_dim; }
  int64_t value_dim() const { return num_v_heads * head_v_dim; }
  int64_t conv_dim() const { return 2 * key_dim() + value_dim(); }
};

// Rows `indices` of `t`, or rows [start, start + count) when no indices.
at::Tensor gather_rows(const at::Tensor& t,
                       const std::optional<at::Tensor>& indices, int64_t start,
                       int64_t count) {
  if (indices.has_value()) {
    return t.index_select(0, indices.value().to(at::kLong));
  }
  return t.narrow(0, start, count).contiguous();
}

void scatter_rows(at::Tensor& dst, const at::Tensor& src,
                  const std::optional<at::Tensor>& indices, int64_t start) {
  if (indices.has_value()) {
    dst.index_copy_(0, indices.value().to(at::kLong), src);
  } else {
    dst.narrow(0, start, src.size(0)).copy_(src);
  }
}

// Contiguous q, k ([n, Hk, Dk]) and v ([n, Hv, Dv]) of the conv output.
std::tuple<at::Tensor, at::Tensor, at::Tensor> split_qkv(
    const at::Tensor& conv_out, const Dims& d) {
  const int64_t n = conv_out.size(0);
  return {conv_out.narrow(1, 0, d.key_dim())
              .contiguous()
              .view({n, d.num_k_heads, d.head_k_dim}),
          conv_out.narrow(1, d.key_dim(), d.key_dim())
              .contiguous()
              .view({n, d.num_k_heads, d.head_k_dim}),
          conv_out.narrow(1, 2 * d.key_dim(), d.value_dim())
              .contiguous()
              .view({n, d.num_v_heads, d.head_v_dim})};
}

// Rolling-buffer conv for speculative sequences of any length: each sequence
// reads its history at column num_accepted - 1 of its (dim, state_len) buffer
// and leaves the inputs of the next step at the front, like the PyTorch path.
void spec_conv_ragged(const at::Tensor& x, at::Tensor& conv_buffers,
                      const at::Tensor& weight,
                      const std::optional<at::Tensor>& bias,
                      const at::Tensor& state_indices,
                      const at::Tensor& num_accepted,
                      const at::Tensor& cu_seqlens, at::Tensor& out) {
  const int64_t dim = x.size(1);
  const int64_t width = weight.size(-1);
  const int32_t* cu = cu_seqlens.data_ptr<int32_t>();
  const int32_t* accepted = num_accepted.data_ptr<int32_t>();
  const at::BFloat16* w = weight.data_ptr<at::BFloat16>();
  const at::BFloat16* bias_ptr =
      bias.has_value() ? bias.value().data_ptr<at::BFloat16>() : nullptr;
  const at::BFloat16* x_ptr = x.data_ptr<at::BFloat16>();
  at::BFloat16* out_ptr = out.data_ptr<at::BFloat16>();
  at::BFloat16* buf = conv_buffers.data_ptr<at::BFloat16>();
  const int64_t slot_stride = conv_buffers.stride(0);
  const int64_t dim_stride = conv_buffers.stride(1);
  const int64_t col_stride = conv_buffers.stride(2);
  for (int64_t i = 0; i + 1 < cu_seqlens.size(0); ++i) {
    const int64_t start = cu[i];
    const int64_t len = cu[i + 1] - start;
    if (len == 0) {
      continue;
    }
    const int64_t slot = state_indices[i][0].item<int64_t>();
    const int64_t offset = accepted[i] - 1;
    at::parallel_for(0, dim, 64, [&](int64_t begin, int64_t end) {
      std::vector<float> in(width - 1 + len);
      for (int64_t c = begin; c < end; ++c) {
        at::BFloat16* row = buf + slot * slot_stride + c * dim_stride;
        for (int64_t s = 0; s < width - 1; ++s) {
          in[s] = static_cast<float>(row[(offset + s) * col_stride]);
        }
        for (int64_t j = 0; j < len; ++j) {
          in[width - 1 + j] = static_cast<float>(x_ptr[(start + j) * dim + c]);
        }
        for (int64_t j = 0; j < len; ++j) {
          float acc = bias_ptr ? static_cast<float>(bias_ptr[c]) : 0.f;
          for (int64_t t = 0; t < width; ++t) {
            acc += static_cast<float>(w[c * width + t]) * in[j + t];
          }
          const float y = round_bf16(acc);
          out_ptr[(start + j) * dim + c] =
              static_cast<at::BFloat16>(y / (1.f + std::exp(-y)));
        }
        for (int64_t s = 0; s < width - 2 + len; ++s) {
          row[s * col_stride] = static_cast<at::BFloat16>(in[s + 1]);
        }
      }
    });
  }
}

// out[t, h, :] = rmsnorm(x[t, h, :]) * weight * gate(z[t, h, :]) in FP32,
// with gate = sigmoid or SiLU.
void gated_rms_norm(const at::BFloat16* x, const at::BFloat16* z,
                    int64_t z_stride, const at::BFloat16* weight,
                    at::BFloat16* out, int64_t tokens, int64_t heads,
                    int64_t head_dim, float eps, bool sigmoid_gate) {
  at::parallel_for(0, tokens * heads, 0, [&](int64_t begin, int64_t end) {
    for (int64_t task = begin; task < end; ++task) {
      const int64_t t = task / heads;
      const int64_t offset = task % heads * head_dim;
      const at::BFloat16* xr = x + task * head_dim;
      const at::BFloat16* zr = z + t * z_stride + offset;
      at::BFloat16* outr = out + task * head_dim;
      __m512 sum_sq = _mm512_setzero_ps();
      for (int64_t d = 0; d < head_dim; d += 16) {
        const __m512 v = load_bf16x16(xr + d);
        sum_sq = _mm512_fmadd_ps(v, v, sum_sq);
      }
      const __m512 rrms = _mm512_set1_ps(
          1.f / std::sqrt(_mm512_reduce_add_ps(sum_sq) / head_dim + eps));
      for (int64_t d = 0; d < head_dim; d += 16) {
        const fVec zv(load_bf16x16(zr + d));
        const fVec sigmoid = fVec(1.f) / (fVec(1.f) + zv.neg().exp());
        const __m512 gate = __m512(sigmoid_gate ? sigmoid : zv * sigmoid);
        const __m512 y =
            _mm512_mul_ps(_mm512_mul_ps(load_bf16x16(xr + d), rrms),
                          load_bf16x16(weight + d));
        _mm256_storeu_si256(
            reinterpret_cast<__m256i*>(outr + d),
            (__m256i)_mm512_cvtneps_pbh(_mm512_mul_ps(y, gate)));
      }
    }
  });
}

}  // namespace

// mixed_qkvz: [T, conv_dim + Hv * Dv] (q, k, v, z); ba: [T, 2 * Hv] (b, a).
// conv_cache: the (slots, state_len, dim) cache; conv_weight is packed by
// causal_conv1d_weight_pack and conv_weight_unpacked is the plain
// (dim, width) weight. ssm_cache: the (slots, Hv, Dv, Dk) cache, which the
// kernels read as (slots, Hv, Dk, Dv). out: [T, Hv * Dv].
//
// Speculative group: sequences of spec_query_start_loc ([R + 1]) with state
// slots spec_state_indices ([R, S]) and num_accepted_tokens ([R]); tokens are
// spec_token_indices or the first ones. Decode group: num_decodes tokens at the
// front with decode_state_indices and decode_query_start_loc. Prefill group:
// chunks of prefill_query_start_loc (relative to the group) with
// prefill_state_indices and has_initial_state; tokens are
// prefill_token_indices or start at prefill_token_start. Rows outside every
// group are zero.
void gdn_forward_cpu(
    const at::Tensor& mixed_qkvz, const at::Tensor& ba, at::Tensor& conv_cache,
    const at::Tensor& conv_weight, const at::Tensor& conv_weight_unpacked,
    const std::optional<at::Tensor>& conv_bias, const at::Tensor& A_log,
    const at::Tensor& dt_bias, at::Tensor& ssm_cache,
    const at::Tensor& norm_weight, double eps, bool sigmoid_gate,
    int64_t num_k_heads, int64_t head_k_dim,
    const std::optional<at::Tensor>& spec_token_indices,
    const std::optional<at::Tensor>& spec_state_indices,
    const std::optional<at::Tensor>& num_accepted_tokens,
    const std::optional<at::Tensor>& spec_query_start_loc, int64_t num_decodes,
    const std::optional<at::Tensor>& decode_state_indices,
    const std::optional<at::Tensor>& decode_query_start_loc,
    const std::optional<at::Tensor>& prefill_token_indices,
    int64_t prefill_token_start,
    const std::optional<at::Tensor>& prefill_state_indices,
    const std::optional<at::Tensor>& prefill_query_start_loc,
    const std::optional<at::Tensor>& has_initial_state,
    const std::optional<at::Tensor>& checkpoint_offsets,
    const std::optional<at::Tensor>& checkpoint_slots, at::Tensor& out) {
  CHECK_DIM(2, mixed_qkvz);
  CHECK_DIM(2, out);
  CHECK_CONTIGUOUS(out);
  TORCH_CHECK(mixed_qkvz.scalar_type() == at::kBFloat16 &&
                  norm_weight.scalar_type() == at::kBFloat16,
              "gdn_forward_cpu: expects BF16 activations and norm weight");
  const Dims d{num_k_heads, head_k_dim, A_log.size(0), norm_weight.size(0)};
  const int64_t tokens = mixed_qkvz.size(0);
  CHECK_EQ(mixed_qkvz.size(1), d.conv_dim() + d.value_dim());
  CHECK_EQ(ba.size(1), 2 * d.num_v_heads);
  CHECK_EQ(out.size(0), tokens);
  CHECK_EQ(out.size(1), d.value_dim());
  TORCH_CHECK(d.head_v_dim % 16 == 0,
              "gdn_forward_cpu: head_v_dim must be a multiple of 16");

  const at::Tensor x = mixed_qkvz.narrow(1, 0, d.conv_dim());
  const at::Tensor b = ba.narrow(1, 0, d.num_v_heads);
  const at::Tensor a = ba.narrow(1, d.num_v_heads, d.num_v_heads);
  at::Tensor conv_buffers = conv_cache.transpose(1, 2);
  at::Tensor state = ssm_cache.view(
      {ssm_cache.size(0), d.num_v_heads, d.head_k_dim, d.head_v_dim});
  const int64_t width = conv_weight_unpacked.size(-1);
  const int64_t state_len = conv_cache.size(1);
  at::Tensor core =
      at::zeros({tokens, d.num_v_heads, d.head_v_dim}, mixed_qkvz.options());

  if (spec_query_start_loc.has_value()) {
    const at::Tensor cu =
        spec_query_start_loc.value().to(at::kInt).contiguous();
    const int64_t rows = cu.size(0) - 1;
    const int32_t* cu_ptr = cu.data_ptr<int32_t>();
    const int64_t spec_tokens = cu_ptr[rows];
    const at::Tensor spec_indices = spec_state_indices.value().contiguous();
    const at::Tensor accepted = num_accepted_tokens.value().contiguous();
    const at::Tensor x_s = gather_rows(x, spec_token_indices, 0, spec_tokens);
    bool uniform = rows > 0;
    for (int64_t i = 0; i < rows && uniform; ++i) {
      uniform = cu_ptr[i + 1] - cu_ptr[i] == state_len - (width - 2);
    }
    at::Tensor conv_out;
    if (uniform) {
      conv_out = causal_conv1d_update_cpu(
                     x_s.view({rows, spec_tokens / rows, d.conv_dim()}),
                     conv_buffers, conv_weight, conv_bias, /*silu=*/true,
                     accepted, spec_indices.select(1, 0).contiguous(),
                     kPadSlotId, /*is_weight_packed=*/true)
                     .view({spec_tokens, d.conv_dim()});
    } else {
      conv_out = at::empty_like(x_s);
      spec_conv_ragged(x_s, conv_buffers, conv_weight_unpacked, conv_bias,
                       spec_indices, accepted, cu, conv_out);
    }
    auto [q, k, v] = split_qkv(conv_out, d);
    const at::Tensor out_s = fused_sigmoid_gating_delta_rule_update_spec_cpu(
        A_log, dt_bias, q, k, v,
        gather_rows(a, spec_token_indices, 0, spec_tokens),
        gather_rows(b, spec_token_indices, 0, spec_tokens), state, spec_indices,
        accepted, cu,
        /*use_qk_l2norm_in_kernel=*/true, 1.0, 20.0);
    scatter_rows(core,
                 out_s.reshape({spec_tokens, d.num_v_heads, d.head_v_dim}),
                 spec_token_indices, 0);
  }

  if (num_decodes > 0) {
    const at::Tensor indices = decode_state_indices.value().contiguous();
    const at::Tensor conv_out = causal_conv1d_update_cpu(
        x.narrow(0, 0, num_decodes).contiguous(), conv_buffers, conv_weight,
        conv_bias, /*silu=*/true, std::nullopt, indices, kPadSlotId,
        /*is_weight_packed=*/true);
    auto [q, k, v] = split_qkv(conv_out, d);
    const at::Tensor out_d = fused_sigmoid_gating_delta_rule_update_cpu(
        A_log, dt_bias, q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0),
        a.narrow(0, 0, num_decodes).contiguous(),
        b.narrow(0, 0, num_decodes).contiguous(), state, indices,
        decode_query_start_loc.value().contiguous(),
        /*use_qk_l2norm_in_kernel=*/true, 1.0, 20.0);
    core.narrow(0, 0, num_decodes)
        .copy_(out_d.reshape({num_decodes, d.num_v_heads, d.head_v_dim}));
  }

  if (prefill_query_start_loc.has_value()) {
    const at::Tensor cu =
        prefill_query_start_loc.value().to(at::kInt).contiguous();
    const at::Tensor indices = prefill_state_indices.value().contiguous();
    const at::Tensor has_init = has_initial_state.value().contiguous();
    const int64_t rows = cu.size(0) - 1;
    const int32_t* cu_ptr = cu.data_ptr<int32_t>();
    const int64_t prefill_tokens = cu_ptr[rows];
    const at::Tensor x_p = gather_rows(x, prefill_token_indices,
                                       prefill_token_start, prefill_tokens);
    if (checkpoint_offsets.has_value()) {
      // The inputs before each checkpoint become its conv state.
      const at::Tensor offsets = checkpoint_offsets.value().to(at::kLong);
      const at::Tensor slots = checkpoint_slots.value().to(at::kLong);
      for (int64_t r = 0; r < rows; ++r) {
        const int64_t offset = offsets[r].item<int64_t>();
        if (offset > 0) {
          const int64_t end = cu_ptr[r] + offset;
          conv_buffers[slots[r].item<int64_t>()].copy_(
              x_p.narrow(0, end - (width - 1), width - 1).t());
        }
      }
    }
    const at::Tensor conv_out =
        causal_conv1d_fwd_cpu(x_p.transpose(0, 1), conv_weight, conv_bias,
                              conv_buffers, cu, indices, has_init,
                              /*silu=*/true, kPadSlotId,
                              /*is_weight_packed=*/true)
            .transpose(0, 1);
    auto [q, k, v] = split_qkv(conv_out, d);
    auto [g, beta] =
        fused_gdn_gating_cpu(A_log,
                             gather_rows(a, prefill_token_indices,
                                         prefill_token_start, prefill_tokens),
                             gather_rows(b, prefill_token_indices,
                                         prefill_token_start, prefill_tokens),
                             dt_bias);
    const at::Tensor fresh = indices.index({has_init.logical_not()});
    if (fresh.numel() > 0) {
      ssm_cache.index_fill_(0, fresh.to(at::kLong), 0);
    }
    const at::Tensor out_p = std::get<0>(chunk_gated_delta_rule_cpu(
        q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), g, beta, state,
        /*output_final_state=*/true, cu, /*head_first=*/false,
        /*use_qk_l2norm_in_kernel=*/true, indices, kChunkEps,
        checkpoint_offsets.has_value()
            ? std::optional<at::Tensor>(checkpoint_offsets.value().contiguous())
            : std::nullopt,
        checkpoint_slots.has_value()
            ? std::optional<at::Tensor>(checkpoint_slots.value().contiguous())
            : std::nullopt));
    scatter_rows(core,
                 out_p.reshape({prefill_tokens, d.num_v_heads, d.head_v_dim}),
                 prefill_token_indices, prefill_token_start);
  }

  gated_rms_norm(core.data_ptr<at::BFloat16>(),
                 mixed_qkvz.data_ptr<at::BFloat16>() + d.conv_dim(),
                 mixed_qkvz.stride(0), norm_weight.data_ptr<at::BFloat16>(),
                 out.data_ptr<at::BFloat16>(), tokens, d.num_v_heads,
                 d.head_v_dim, static_cast<float>(eps), sigmoid_gate);
}
