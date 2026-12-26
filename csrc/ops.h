#pragma once

#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/util/Exception.h>

#include <optional>
#include <string>
#include <vector>

#include <torch/csrc/stable/ops.h>

inline torch::stable::Tensor weak_ref_tensor(torch::stable::Tensor& tensor) {
  // Ensure tensor is on CUDA
  STD_TORCH_CHECK(tensor.device().is_cuda(), "Tensor must be on CUDA device");

  // Get the raw data pointer
  void* data_ptr = tensor.mutable_data_ptr();

  /// Create a new tensor from the raw data pointer
  return torch::stable::from_blob(data_ptr, tensor.sizes(), tensor.strides(),
                                  tensor.device(), tensor.scalar_type());
}

void per_token_group_quant_fp8(const torch::stable::Tensor& input,
                               torch::stable::Tensor& output_q,
                               torch::stable::Tensor& output_s,
                               int64_t group_size, double eps, double fp8_min,
                               double fp8_max, bool scale_ue8m0,
                               bool dummy_is_scale_transposed,
                               bool dummy_is_tma_aligned);

// Fused activation quantisation + DeepGEMM-compatible UE8M0-packed scales.
void per_token_group_quant_8bit_packed(const torch::stable::Tensor& input,
                                       torch::stable::Tensor& output_q,
                                       torch::stable::Tensor& output_s_packed,
                                       int64_t group_size, double eps,
                                       double min_8bit, double max_8bit);

void per_token_group_quant_int8(const torch::stable::Tensor& input,
                                torch::stable::Tensor& output_q,
                                torch::stable::Tensor& output_s,
                                int64_t group_size, double eps, double int8_min,
                                double int8_max);

#ifndef USE_ROCM
bool cutlass_scaled_mm_supports_fp8(int64_t cuda_device_capability);
bool cutlass_scaled_mm_supports_block_fp8(int64_t cuda_device_capability);
bool cutlass_group_gemm_supported(int64_t cuda_device_capability);

void cutlass_scaled_mm(torch::stable::Tensor& out,
                       torch::stable::Tensor const& a,
                       torch::stable::Tensor const& b,
                       torch::stable::Tensor const& a_scales,
                       torch::stable::Tensor const& b_scales,
                       std::optional<torch::stable::Tensor> const& bias);

void cutlass_moe_mm(torch::stable::Tensor& out_tensors,
                    torch::stable::Tensor const& a_tensors,
                    torch::stable::Tensor const& b_tensors,
                    torch::stable::Tensor const& a_scales,
                    torch::stable::Tensor const& b_scales,
                    torch::stable::Tensor const& expert_offsets,
                    torch::stable::Tensor const& problem_sizes,
                    torch::stable::Tensor const& a_strides,
                    torch::stable::Tensor const& b_strides,
                    torch::stable::Tensor const& c_strides, bool per_act_token,
                    bool per_out_ch);

void cutlass_scaled_mm_azp(torch::stable::Tensor& out,
                           torch::stable::Tensor const& a,
                           torch::stable::Tensor const& b,
                           torch::stable::Tensor const& a_scales,
                           torch::stable::Tensor const& b_scales,
                           torch::stable::Tensor const& azp_adj,
                           std::optional<torch::stable::Tensor> const& azp,
                           std::optional<torch::stable::Tensor> const& bias);

void get_cutlass_moe_mm_data(
    const torch::stable::Tensor& topk_ids,
    torch::stable::Tensor& expert_offsets,
    torch::stable::Tensor& problem_sizes1,
    torch::stable::Tensor& problem_sizes2,
    torch::stable::Tensor& input_permutation,
    torch::stable::Tensor& output_permutation, const int64_t num_experts,
    const int64_t n, const int64_t k,
    const std::optional<torch::stable::Tensor>& blockscale_offsets,
    const bool is_gated,
    const std::optional<torch::stable::Tensor>& sorted_expert_ids);

void get_cutlass_moe_mm_problem_sizes_from_expert_offsets(
    const torch::stable::Tensor& expert_first_token_offset,
    torch::stable::Tensor& problem_sizes1,
    torch::stable::Tensor& problem_sizes2, const int64_t n, const int64_t k,
    const bool swap_ab);

void get_cutlass_batched_moe_mm_data(
    torch::stable::Tensor& expert_offsets,
    torch::stable::Tensor& problem_sizes1,
    torch::stable::Tensor& problem_sizes2,
    const torch::stable::Tensor& expert_num_tokens,
    const int64_t num_local_experts, const int64_t padded_m, const int64_t n,
    const int64_t k);

// FP4/NVFP4 ops
bool cutlass_scaled_mm_supports_fp4(int64_t cuda_device_capability);

void cutlass_scaled_fp4_mm(torch::stable::Tensor& D,
                           torch::stable::Tensor const& A,
                           torch::stable::Tensor const& B,
                           torch::stable::Tensor const& A_sf,
                           torch::stable::Tensor const& B_sf,
                           torch::stable::Tensor const& alpha,
                           std::optional<torch::stable::Tensor> const& bias);

void cutlass_fp4_group_mm(torch::stable::Tensor& output,
                          const torch::stable::Tensor& a,
                          const torch::stable::Tensor& b,
                          const torch::stable::Tensor& a_blockscale,
                          const torch::stable::Tensor& b_blockscales,
                          const torch::stable::Tensor& alphas,
                          const torch::stable::Tensor& problem_sizes,
                          const torch::stable::Tensor& expert_offsets,
                          const torch::stable::Tensor& sf_offsets);

std::tuple<torch::stable::Tensor, torch::stable::Tensor> scaled_fp4_quant_func(
    torch::stable::Tensor const& input,
    torch::stable::Tensor const& input_scale, bool is_sf_swizzled_layout);

void scaled_fp4_quant_out(torch::stable::Tensor const& input,
                          torch::stable::Tensor const& input_scale,
                          bool is_sf_swizzled_layout,
                          torch::stable::Tensor& output,
                          torch::stable::Tensor& output_scale);

void scaled_fp4_experts_quant(
    torch::stable::Tensor& output, torch::stable::Tensor& output_scale,
    torch::stable::Tensor const& input,
    torch::stable::Tensor const& input_global_scale,
    torch::stable::Tensor const& input_offset_by_experts,
    torch::stable::Tensor const& output_scale_offset_by_experts);

void silu_and_mul_scaled_fp4_experts_quant(
    torch::stable::Tensor& output, torch::stable::Tensor& output_scale,
    torch::stable::Tensor const& input,
    torch::stable::Tensor const& input_global_scale,
    torch::stable::Tensor const& input_offset_by_experts,
    torch::stable::Tensor const& output_scale_offset_by_experts);

void silu_and_mul_nvfp4_quant(torch::stable::Tensor& out,
                              torch::stable::Tensor& output_block_scale,
                              torch::stable::Tensor& input,
                              torch::stable::Tensor& input_global_scale);

void cutlass_mxfp4_group_mm(torch::stable::Tensor& output,
                            const torch::stable::Tensor& a,
                            const torch::stable::Tensor& b,
                            const torch::stable::Tensor& a_blockscale,
                            const torch::stable::Tensor& b_blockscales,
                            const torch::stable::Tensor& problem_sizes,
                            const torch::stable::Tensor& expert_offsets,
                            const torch::stable::Tensor& sf_offsets);

// AWQ ops
torch::stable::Tensor awq_gemm(torch::stable::Tensor _in_feats,
                               torch::stable::Tensor _kernel,
                               torch::stable::Tensor _scaling_factors,
                               torch::stable::Tensor _zeros,
                               int64_t split_k_iters);

torch::stable::Tensor awq_dequantize(torch::stable::Tensor _kernel,
                                     torch::stable::Tensor _scaling_factors,
                                     torch::stable::Tensor _zeros,
                                     int64_t split_k_iters, int64_t thx,
                                     int64_t thy);

// DSV3 fused A GEMM: conditionally compiled so declaration and impl
// registration are in the source file (dsv3_fused_a_gemm.cu)

#endif

// CPU tensor -> CUDA UVA view (shared CUDA/ROCm)
torch::stable::Tensor get_cuda_view_from_cpu_tensor(
    torch::stable::Tensor& cpu_tensor);

// Attention kernels (shared CUDA/ROCm)
void merge_attn_states(
    torch::stable::Tensor& output,
    std::optional<torch::stable::Tensor> output_lse,
    const torch::stable::Tensor& prefix_output,
    const torch::stable::Tensor& prefix_lse,
    const torch::stable::Tensor& suffix_output,
    const torch::stable::Tensor& suffix_lse,
    const std::optional<int64_t> prefill_tokens_with_context,
    const std::optional<torch::stable::Tensor>& output_scale = std::nullopt);

torch::stable::Tensor hadacore_transform(torch::stable::Tensor& x,
                                         bool inplace);

// Layernorm kernels (shared CUDA/ROCm)
void rms_norm(torch::stable::Tensor& out, torch::stable::Tensor& input,
              std::optional<torch::stable::Tensor> weight, double epsilon);

void fused_add_rms_norm(torch::stable::Tensor& input,
                        torch::stable::Tensor& residual,
                        std::optional<torch::stable::Tensor> weight,
                        double epsilon);

// Layernorm-quant kernels (shared CUDA/ROCm)
void rms_norm_static_fp8_quant(torch::stable::Tensor& out,
                               torch::stable::Tensor& input,
                               torch::stable::Tensor& weight,
                               torch::stable::Tensor& scale, double epsilon);

void fused_add_rms_norm_static_fp8_quant(torch::stable::Tensor& out,
                                         torch::stable::Tensor& input,
                                         torch::stable::Tensor& residual,
                                         torch::stable::Tensor& weight,
                                         torch::stable::Tensor& scale,
                                         double epsilon);

// Fused layernorm + dynamic per-token quant kernels (shared CUDA/ROCm)
void rms_norm_dynamic_per_token_quant(
    torch::stable::Tensor& out, torch::stable::Tensor const& input,
    torch::stable::Tensor const& weight, torch::stable::Tensor& scales,
    double const var_epsilon, std::optional<torch::stable::Tensor> scale_ub,
    std::optional<torch::stable::Tensor> residual);

void rms_norm_per_block_quant(torch::stable::Tensor& out,
                              torch::stable::Tensor const& input,
                              torch::stable::Tensor const& weight,
                              torch::stable::Tensor& scales,
                              double const var_epsilon,
                              std::optional<torch::stable::Tensor> scale_ub,
                              std::optional<torch::stable::Tensor> residual,
                              int64_t group_size, bool is_scale_transposed);

void silu_and_mul_per_block_quant(torch::stable::Tensor& out,
                                  torch::stable::Tensor const& input,
                                  torch::stable::Tensor& scales,
                                  int64_t group_size,
                                  std::optional<torch::stable::Tensor> scale_ub,
                                  bool is_scale_transposed);

// Positional encoding kernels (shared CUDA/ROCm)
void rotary_embedding(torch::stable::Tensor& positions,
                      torch::stable::Tensor& query,
                      std::optional<torch::stable::Tensor> key,
                      int64_t head_size, torch::stable::Tensor& cos_sin_cache,
                      bool is_neox, int64_t rope_dim_offset, bool inverse);

void rotary_embedding_out(torch::stable::Tensor& positions,
                          torch::stable::Tensor& query,
                          std::optional<torch::stable::Tensor> key,
                          torch::stable::Tensor& query_out,
                          std::optional<torch::stable::Tensor> key_out,
                          int64_t head_size,
                          torch::stable::Tensor& cos_sin_cache, bool is_neox);

void fused_qk_norm_rope(
    torch::stable::Tensor& qkv, int64_t num_heads_q, int64_t num_heads_k,
    int64_t num_heads_v, int64_t head_dim, double eps,
    torch::stable::Tensor& q_weight, torch::stable::Tensor& k_weight,
    std::optional<torch::stable::Tensor> const& cos_sin_cache, bool is_neox,
    std::optional<torch::stable::Tensor> const& position_ids,
    int64_t forced_token_heads_per_warp);

void fused_deepseek_v4_kv_rope_insert(
    torch::stable::Tensor const& kv, torch::stable::Tensor& k_cache,
    torch::stable::Tensor const& slot_mapping,
    torch::stable::Tensor const& position_ids,
    torch::stable::Tensor const& cos_sin_cache, int64_t cache_block_size,
    std::optional<torch::stable::Tensor> fp8_scale, bool kv_mxfp8);

torch::stable::Tensor fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(
    torch::stable::Tensor const& q_in, torch::stable::Tensor const& kv,
    torch::stable::Tensor& k_cache, torch::stable::Tensor const& slot_mapping,
    torch::stable::Tensor const& position_ids,
    torch::stable::Tensor const& cos_sin_cache, int64_t q_head_padded,
    double eps, int64_t cache_block_size, bool apply_q_norm, bool kv_mxfp8,
    bool apply_q_rope, bool is_q_interleaved);

void fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert(
    torch::stable::Tensor& q, torch::stable::Tensor const& kv,
    torch::stable::Tensor& k_cache, torch::stable::Tensor const& slot_mapping,
    torch::stable::Tensor const& position_ids,
    torch::stable::Tensor const& cos_sin_cache, double eps,
    int64_t cache_block_size, bool apply_q_norm);

void fused_kimi_k3_mla_key_concat_kv_cache_insert(
    torch::stable::Tensor& q, torch::stable::Tensor const& k_nope,
    torch::stable::Tensor const& k_pe, torch::stable::Tensor const& kv_c_normed,
    torch::stable::Tensor& k_out, torch::stable::Tensor& k_cache,
    torch::stable::Tensor const& slot_mapping, int64_t cache_block_size,
    std::optional<torch::stable::Tensor> position_ids,
    std::optional<torch::stable::Tensor> cos_sin_cache);

void fused_kimi_k3_mla_key_concat_ds_mla_insert(
    torch::stable::Tensor& q, torch::stable::Tensor const& k_nope,
    torch::stable::Tensor const& k_pe, torch::stable::Tensor const& kv_c_normed,
    torch::stable::Tensor& k_out, torch::stable::Tensor& k_cache,
    torch::stable::Tensor const& slot_mapping, int64_t cache_block_size,
    std::optional<torch::stable::Tensor> position_ids,
    std::optional<torch::stable::Tensor> cos_sin_cache);

void fused_kimi_k3_mla_kv_concat(torch::stable::Tensor const& k_nope,
                                 torch::stable::Tensor const& k_pe,
                                 torch::stable::Tensor& k_out);

void fused_kimi_k3_mla_kv_concat_quant_fp8(torch::stable::Tensor const& k_nope,
                                           torch::stable::Tensor const& k_pe,
                                           torch::stable::Tensor const& v,
                                           torch::stable::Tensor& k_fp8,
                                           torch::stable::Tensor& v_fp8);

void fused_kimi_k3_mla_qkv_quant_kv_cache_fp8_insert(
    torch::stable::Tensor const& q, torch::stable::Tensor const& k_nope,
    torch::stable::Tensor const& k_pe, torch::stable::Tensor const& kv_c_normed,
    torch::stable::Tensor const& v, torch::stable::Tensor& q_fp8,
    torch::stable::Tensor& k_fp8, torch::stable::Tensor& v_fp8,
    torch::stable::Tensor& k_cache, torch::stable::Tensor const& slot_mapping,
    torch::stable::Tensor const& q_scale_inv,
    torch::stable::Tensor const& k_scale_inv,
    torch::stable::Tensor const& v_scale_inv,
    torch::stable::Tensor const& cache_scale_inv, int64_t cache_block_size,
    std::optional<torch::stable::Tensor> position_ids,
    std::optional<torch::stable::Tensor> cos_sin_cache);

void fused_kimi_k3_mla_decode_q_concat_kv_cache_insert(
    torch::stable::Tensor const& ql_nope, torch::stable::Tensor const& q_pe,
    torch::stable::Tensor const& kv_c_normed, torch::stable::Tensor const& k_pe,
    torch::stable::Tensor& mqa_q, torch::stable::Tensor& k_cache,
    torch::stable::Tensor const& slot_mapping, int64_t cache_block_size,
    std::optional<torch::stable::Tensor> position_ids,
    std::optional<torch::stable::Tensor> cos_sin_cache);

void fused_kimi_k3_mla_decode_q_concat_kv_cache_fp8_insert(
    torch::stable::Tensor const& ql_nope, torch::stable::Tensor const& q_pe,
    torch::stable::Tensor const& kv_c_normed, torch::stable::Tensor const& k_pe,
    torch::stable::Tensor& mqa_q, torch::stable::Tensor& k_cache,
    torch::stable::Tensor const& slot_mapping,
    torch::stable::Tensor const& q_scale_inv,
    torch::stable::Tensor const& cache_scale_inv, int64_t cache_block_size,
    std::optional<torch::stable::Tensor> position_ids,
    std::optional<torch::stable::Tensor> cos_sin_cache);

void fused_kimi_k3_mla_decode_q_concat_ds_mla_insert(
    torch::stable::Tensor const& ql_nope, torch::stable::Tensor const& q_pe,
    torch::stable::Tensor const& kv_c_normed, torch::stable::Tensor const& k_pe,
    torch::stable::Tensor& mqa_q, torch::stable::Tensor& k_cache,
    torch::stable::Tensor const& slot_mapping, int64_t cache_block_size,
    std::optional<torch::stable::Tensor> position_ids,
    std::optional<torch::stable::Tensor> cos_sin_cache);

void fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert(
    torch::stable::Tensor const& q, torch::stable::Tensor const& kv,
    torch::stable::Tensor& q_fp8, torch::stable::Tensor& k_cache,
    torch::stable::Tensor const& slot_mapping,
    torch::stable::Tensor const& position_ids,
    torch::stable::Tensor const& cos_sin_cache,
    torch::stable::Tensor const& fp8_scale,
    torch::stable::Tensor const& q_fp8_scale_inv, double eps,
    int64_t cache_block_size, bool apply_q_norm);

#ifndef USE_ROCM
std::tuple<torch::stable::Tensor, torch::stable::Tensor>
minimax_allreduce_rms_qk(torch::stable::Tensor qkv,
                         torch::stable::Tensor const& norm_weight_q,
                         torch::stable::Tensor const& norm_weight_k,
                         torch::stable::Tensor workspace, int64_t const q_size,
                         int64_t const kv_size, int64_t const rank,
                         int64_t const nranks, double const eps);
#endif

#ifndef USE_ROCM
namespace vllm {
void fused_qknorm_rope_cache(
    torch::stable::Tensor& q_out, torch::stable::Tensor& k_out,
    torch::stable::Tensor& v_out, torch::stable::Tensor& qkv,
    torch::stable::Tensor& q_weight, torch::stable::Tensor& k_weight,
    torch::stable::Tensor& cos, torch::stable::Tensor& sin,
    torch::stable::Tensor& positions, torch::stable::Tensor& slot_mapping,
    torch::stable::Tensor& k_cache, torch::stable::Tensor& v_cache,
    int64_t head_dim, int64_t num_q_heads, int64_t num_kv_heads,
    int64_t rotary_pairs, double epsilon, double norm_weight_bias,
    const std::string& kv_cache_dtype, double q_scale,
    std::optional<torch::stable::Tensor> k_scale,
    std::optional<torch::stable::Tensor> v_scale);
}  // namespace vllm
#endif

void fused_muse_spark_qknorm_rope_kv_insert(
    torch::stable::Tensor& qkv, torch::stable::Tensor const& positions,
    int64_t num_heads, int64_t num_kv_heads, int64_t head_dim, double eps,
    std::optional<torch::stable::Tensor> cos_sin_cache, int64_t rotary_dim,
    std::optional<torch::stable::Tensor> slot_mapping,
    std::optional<torch::stable::Tensor> kv_cache, int64_t block_size,
    const std::string& kv_cache_dtype,
    std::optional<torch::stable::Tensor> k_scale,
    std::optional<torch::stable::Tensor> v_scale,
    std::optional<torch::stable::Tensor> q_fp8_out,
    std::optional<torch::stable::Tensor> q_scale,
    std::optional<torch::stable::Tensor> q_weight,
    std::optional<torch::stable::Tensor> k_weight);

// Horizontally-fused MiniMax-M3 QK-norm + partial NeoX RoPE (+ optional KV /
// index-cache insert). Dense layer: norm+RoPE only; sparse layer: also packs
// the index branch and scatters k/v/index_k into their paged caches.
void fused_minimax_m3_qknorm_rope_kv_insert(
    torch::stable::Tensor& qkv, torch::stable::Tensor const& q_norm_weight,
    torch::stable::Tensor const& k_norm_weight,
    torch::stable::Tensor const& cos_sin_cache,
    torch::stable::Tensor const& positions, int64_t num_heads,
    int64_t num_kv_heads, int64_t rotary_dim, double eps,
    std::optional<torch::stable::Tensor> index_q_norm_weight,
    std::optional<torch::stable::Tensor> index_k_norm_weight,
    int64_t num_index_heads, std::optional<torch::stable::Tensor> slot_mapping,
    std::optional<torch::stable::Tensor> index_slot_mapping,
    std::optional<torch::stable::Tensor> kv_cache,
    std::optional<torch::stable::Tensor> index_cache, int64_t block_size,
    std::optional<torch::stable::Tensor> q_out,
    std::optional<torch::stable::Tensor> index_q_out,
    const std::string& kv_cache_dtype, bool skip_index_branch,
    std::optional<torch::stable::Tensor> q_fp8_out, double q_fp8_scale,
    std::optional<torch::stable::Tensor> kv_k_scale,
    std::optional<torch::stable::Tensor> kv_v_scale, bool write_qkv);

void fused_minimax_m3_dspark_context_kv(
    torch::stable::Tensor const& all_kv,
    torch::stable::Tensor const& k_norm_weight,
    torch::stable::Tensor const& cos_sin_cache,
    torch::stable::Tensor const& positions,
    torch::stable::Tensor const& slot_mapping, torch::stable::Tensor& kv_cache,
    torch::stable::Tensor const& cache_offsets,
    torch::stable::Tensor const& k_scale,
    torch::stable::Tensor const& scale_offsets, int64_t rotary_dim, double eps,
    const std::string& kv_cache_dtype);

#ifdef VLLM_ENABLE_FUSED_KDA_DECODE
void fused_kda_decode(
    torch::stable::Tensor const& x, torch::stable::Tensor const& weight,
    std::optional<torch::stable::Tensor> bias,
    torch::stable::Tensor& conv_state, torch::stable::Tensor const& raw_g,
    torch::stable::Tensor const& raw_beta, torch::stable::Tensor const& a_log,
    torch::stable::Tensor const& dt_bias,
    torch::stable::Tensor const& state_indices, torch::stable::Tensor& state,
    torch::stable::Tensor& out, std::optional<double> lower_bound,
    std::optional<torch::stable::Tensor> output_gate,
    std::optional<torch::stable::Tensor> norm_weight, double norm_eps);

#endif

#ifdef VLLM_ENABLE_FUSED_GDN_DECODE
void fused_gdn_decode_post_conv_mtp(
    torch::stable::Tensor const& mixed_qkv, torch::stable::Tensor const& a,
    torch::stable::Tensor const& b, torch::stable::Tensor const& a_log,
    torch::stable::Tensor const& dt_bias,
    torch::stable::Tensor const& state_indices,
    torch::stable::Tensor const& cu_seqlens,
    torch::stable::Tensor const& num_accepted_tokens,
    torch::stable::Tensor& state, torch::stable::Tensor const& output_gate,
    torch::stable::Tensor const& norm_weight, torch::stable::Tensor& out,
    double scale, double norm_eps, const std::string& output_gate_activation,
    bool enable_pdl);

#endif

#ifdef VLLM_ENABLE_FUSED_KDA_CHUNK
void fused_kda_prologue(
    torch::stable::Tensor const& q, torch::stable::Tensor const& k,
    torch::stable::Tensor const& v, torch::stable::Tensor const& raw_g,
    torch::stable::Tensor const& raw_beta, torch::stable::Tensor const& a_log,
    torch::stable::Tensor const& dt_bias, torch::stable::Tensor& qg,
    torch::stable::Tensor& w, torch::stable::Tensor& u,
    torch::stable::Tensor& kg_t, torch::stable::Tensor& aqk,
    torch::stable::Tensor& decay, torch::stable::Tensor const& cu_seqlens,
    torch::stable::Tensor const& chunk_indices,
    std::optional<torch::stable::Tensor> conv_weight,
    std::optional<torch::stable::Tensor> conv_state,
    std::optional<torch::stable::Tensor> conv_state_indices,
    std::optional<torch::stable::Tensor> conv_has_initial_state, double scale,
    double lower_bound);

void fused_kda_chunk(
    torch::stable::Tensor const& qg, torch::stable::Tensor const& w,
    torch::stable::Tensor const& u, torch::stable::Tensor const& kg_t,
    torch::stable::Tensor const& aqk, torch::stable::Tensor const& decay,
    std::optional<torch::stable::Tensor> initial_state,
    std::optional<torch::stable::Tensor> final_state,
    torch::stable::Tensor& out, torch::stable::Tensor const& cu_seqlens,
    torch::stable::Tensor const& chunk_offsets, double scale,
    std::optional<torch::stable::Tensor> group_state, int64_t groups,
    std::optional<torch::stable::Tensor> checkpoint_state,
    std::optional<torch::stable::Tensor> checkpoint_offsets,
    std::optional<torch::stable::Tensor> checkpoint_state_indices,
    std::optional<torch::stable::Tensor> state_cache,
    std::optional<torch::stable::Tensor> state_indices,
    std::optional<torch::stable::Tensor> has_initial_state);
#endif

#ifdef VLLM_ENABLE_BEAM_KERNELS
void beam_allreduce_norm(
    torch::stable::Tensor const& input, torch::stable::Tensor const& residual,
    std::optional<torch::stable::Tensor> post_weight,
    std::optional<torch::stable::Tensor> next_weight,
    torch::stable::Tensor& hidden,
    std::optional<torch::stable::Tensor> normalized, int64_t buffer_ptrs,
    torch::stable::Tensor& flags, int64_t multicast_ptr, int64_t local_ptr,
    int64_t world, int64_t rank, double post_eps, double next_eps,
    double x_scale, double r_scale, bool post_norm, bool next_norm, bool scaled,
    bool one_shot, bool small_batch,
    std::optional<torch::stable::Tensor> experts,
    std::optional<torch::stable::Tensor> expert_weights,
    std::optional<torch::stable::Tensor> permutation, double routed_scale);
void beam_allreduce(torch::stable::Tensor const& input,
                    torch::stable::Tensor& output, int64_t buffer_ptrs,
                    torch::stable::Tensor& flags, int64_t multicast_ptr,
                    int64_t world, int64_t rank);
#endif

#ifdef VLLM_ENABLE_ERGO_KERNELS
void ergo_allreduce_norm(
    torch::stable::Tensor const& branch,
    std::optional<torch::stable::Tensor> shared,
    std::optional<torch::stable::Tensor> shared_scale,
    torch::stable::Tensor const& post_weight,
    torch::stable::Tensor const& branch_coef,
    torch::stable::Tensor const& residual_coef,
    torch::stable::Tensor const& residual,
    torch::stable::Tensor const& next_weight, double eps,
    torch::stable::Tensor& residual_out, torch::stable::Tensor& next_input,
    std::optional<torch::stable::Tensor> next_q,
    std::optional<torch::stable::Tensor> next_scale,
    std::optional<torch::stable::Tensor> next_scale_swizzled,
    int64_t buffer_ptrs, torch::stable::Tensor& flags, int64_t multicast_ptr,
    int64_t local_ptr, int64_t world, int64_t rank, bool one_shot);
#endif

#ifdef VLLM_ENABLE_INKLING2_KERNELS
void inkling2_allreduce_conv_mix(
    std::optional<torch::stable::Tensor> x,
    std::optional<torch::stable::Tensor> down,
    std::optional<torch::stable::Tensor> src2dst, bool two_shot,
    int64_t multicast_ptr, int64_t local_ptr, int64_t buffer_ptrs,
    torch::stable::Tensor& flags, int64_t rank, int64_t world,
    torch::stable::Tensor& cache, torch::stable::Tensor const& conv_weight,
    torch::stable::Tensor const& positions,
    torch::stable::Tensor const& seq_idx, torch::stable::Tensor const& slots,
    torch::stable::Tensor const& block_table,
    torch::stable::Tensor const& query_start, int64_t stream_offset,
    int64_t stream_width, double conv_scale,
    std::optional<torch::stable::Tensor> residual,
    std::optional<torch::stable::Tensor> addend,
    torch::stable::Tensor& conv_out, torch::stable::Tensor const& stack,
    std::optional<torch::stable::Tensor> last,
    torch::stable::Tensor const& queries,
    std::optional<torch::stable::Tensor> norm_weight, double eps,
    double norm_eps, torch::stable::Tensor& out);

void inkling2_conv_mix(
    torch::stable::Tensor const& x, torch::stable::Tensor& cache,
    torch::stable::Tensor const& conv_weight,
    torch::stable::Tensor const& positions,
    torch::stable::Tensor const& seq_idx, torch::stable::Tensor const& slots,
    torch::stable::Tensor const& block_table,
    torch::stable::Tensor const& query_start, int64_t stream_offset,
    int64_t stream_width, double conv_scale,
    std::optional<torch::stable::Tensor> residual,
    std::optional<torch::stable::Tensor> addend,
    torch::stable::Tensor& conv_out, torch::stable::Tensor const& stack,
    std::optional<torch::stable::Tensor> last,
    torch::stable::Tensor const& queries,
    std::optional<torch::stable::Tensor> norm_weight, double eps,
    double norm_eps, torch::stable::Tensor& out);

void inkling2_seq_parallel_conv_mix(
    torch::stable::Tensor const& x, torch::stable::Tensor& cache,
    torch::stable::Tensor const& conv_weight,
    torch::stable::Tensor const& positions,
    torch::stable::Tensor const& seq_idx, torch::stable::Tensor const& slots,
    torch::stable::Tensor const& block_table,
    torch::stable::Tensor const& query_start, int64_t stream_offset,
    int64_t stream_width, double conv_scale,
    std::optional<torch::stable::Tensor> residual,
    std::optional<torch::stable::Tensor> addend,
    torch::stable::Tensor& conv_out, torch::stable::Tensor const& stack,
    std::optional<torch::stable::Tensor> last,
    torch::stable::Tensor const& queries,
    torch::stable::Tensor const& norm_weight, double eps, double norm_eps,
    int64_t token_base, int64_t halo_rows, int64_t out_bases,
    int64_t out_offset, int64_t world, int64_t out_tokens, int64_t rank,
    int64_t gather_slot, torch::stable::Tensor& epochs, int64_t staging_offset,
    int64_t tail_rows, int64_t align);

void inkling2_reduce_scatter(int64_t bases, torch::stable::Tensor& epochs,
                             int64_t rank, int64_t world, int64_t src_offset,
                             int64_t first, torch::stable::Tensor& out);
#endif

#ifdef VLLM_ENABLE_KIMI_K3_ATTN_RES
void kimi_k3_attn_res(torch::stable::Tensor& prefix,
                      std::optional<torch::stable::Tensor> delta,
                      torch::stable::Tensor& blocks,
                      torch::stable::Tensor const& norm_weight,
                      torch::stable::Tensor const& qk_weight,
                      std::optional<torch::stable::Tensor> output_norm_weight,
                      torch::stable::Tensor& output, int64_t num_blocks,
                      int64_t block_write_idx, double eps,
                      double output_norm_eps);
// Save the updated prefix before the next residual operation.
void kimi_k3_attn_res_snapshot(
    torch::stable::Tensor& prefix, const torch::stable::Tensor& delta,
    const torch::stable::Tensor& blocks, const torch::stable::Tensor& rms,
    const torch::stable::Tensor& qk, const torch::stable::Tensor& norm,
    torch::stable::Tensor& output, torch::stable::Tensor& scales,
    torch::stable::Tensor& saved, int64_t site, int64_t count, bool mx,
    double eps, double out_eps);
// Narrowest and widest `prefix` the two TP8 post kernels below accept.
int64_t kimi_k3_tp8_min_rows();
int64_t kimi_k3_tp8_max_rows();
// TP8 post-attention residual for the dense 7168-wide hybrid layout.
// Workspace pointers are owned by the hybrid runtime, as in Beam.
void kimi_k3_tp8_post(
    torch::stable::Tensor& prefix, const torch::stable::Tensor& shard,
    const torch::stable::Tensor& blocks, const torch::stable::Tensor& rms,
    const torch::stable::Tensor& qk, const torch::stable::Tensor& norm,
    torch::stable::Tensor& output, torch::stable::Tensor& codes,
    torch::stable::Tensor& scales, torch::stable::Tensor& flags,
    int64_t peers, int64_t multicast, int64_t local, int64_t rank,
    int64_t num_blocks, double eps, double out_eps);
void kimi_k3_tp8_columns(
    torch::stable::Tensor& prefix, const torch::stable::Tensor& shard,
    const torch::stable::Tensor& blocks, const torch::stable::Tensor& rms,
    const torch::stable::Tensor& qk, const torch::stable::Tensor& norm,
    torch::stable::Tensor& output, torch::stable::Tensor& codes,
    torch::stable::Tensor& scales, torch::stable::Tensor& flags,
    int64_t peers, int64_t multicast, int64_t local, int64_t rank,
    int64_t num_blocks, double eps, double out_eps);

// [Kimi K3] K31_PF_ATTNRES: AttnRes + MXFP8 output epilogue.
void kimi_k3_attn_res_mxfp8(torch::stable::Tensor& prefix,
                            std::optional<torch::stable::Tensor> delta,
                            torch::stable::Tensor& blocks,
                            torch::stable::Tensor const& norm_weight,
                            torch::stable::Tensor const& qk_weight,
                            torch::stable::Tensor const& output_norm_weight,
                            std::optional<torch::stable::Tensor> output,
                            torch::stable::Tensor& q_out,
                            torch::stable::Tensor& q_sf, int64_t num_blocks,
                            int64_t block_write_idx, double eps,
                            double output_norm_eps);
#endif

// Sampler kernels (shared CUDA/ROCm)
void apply_repetition_penalties_(
    torch::stable::Tensor& logits, const torch::stable::Tensor& prompt_mask,
    const torch::stable::Tensor& output_mask,
    const torch::stable::Tensor& repetition_penalties);

void top_k_per_row_prefill(const torch::stable::Tensor& logits,
                           const torch::stable::Tensor& rowStarts,
                           const torch::stable::Tensor& rowEnds,
                           torch::stable::Tensor& indices, int64_t numRows,
                           int64_t stride0, int64_t stride1, int64_t topK);

void top_k_per_row_decode(const torch::stable::Tensor& logits, int64_t next_n,
                          const torch::stable::Tensor& seqLens,
                          torch::stable::Tensor& indices, int64_t numRows,
                          int64_t stride0, int64_t stride1, int64_t topK);

#ifdef USE_ROCM
void top_k_per_row_decode_remap(const torch::stable::Tensor& logits,
                                const torch::stable::Tensor& seqLens,
                                torch::stable::Tensor& indices,
                                const torch::stable::Tensor& positions,
                                int64_t block);
#endif

void persistent_topk(const torch::stable::Tensor& logits,
                     const torch::stable::Tensor& lengths,
                     torch::stable::Tensor& output,
                     torch::stable::Tensor& workspace, int64_t k,
                     int64_t max_seq_len);

#ifdef VLLM_ENABLE_COOPERATIVE_TOPK
void cooperative_topk(const torch::stable::Tensor& logits,
                      const torch::stable::Tensor& lengths,
                      torch::stable::Tensor& output,
                      torch::stable::Tensor& workspace, int64_t k,
                      int64_t max_seq_len);
#endif

void gdn_prefill_conv(
    const torch::stable::Tensor& x, const torch::stable::Tensor& weight,
    const torch::stable::Tensor& conv_states,
    const torch::stable::Tensor& query_start_loc,
    const torch::stable::Tensor& cache_indices,
    const torch::stable::Tensor& has_initial_state,
    const torch::stable::Tensor& a, const torch::stable::Tensor& b,
    const torch::stable::Tensor& A_log, const torch::stable::Tensor& dt_bias,
    const torch::stable::Tensor& q, const torch::stable::Tensor& k,
    const torch::stable::Tensor& v, const torch::stable::Tensor& g,
    const torch::stable::Tensor& beta, int64_t num_k_heads, int64_t head_dim,
    bool output_g_exp, double beta_scale, int64_t null_block_id);

using fptr_t = int64_t;
fptr_t init_custom_ar(const std::vector<int64_t>& fake_ipc_ptrs,
                      torch::stable::Tensor& rank_data, int64_t rank,
                      bool fully_connected);
void all_reduce(fptr_t _fa, torch::stable::Tensor& inp,
                torch::stable::Tensor& out, fptr_t reg_buffer,
                int64_t reg_buffer_sz_bytes);
void custom_all_gather(fptr_t _fa, torch::stable::Tensor& inp,
                       torch::stable::Tensor& out, fptr_t reg_buffer,
                       int64_t reg_buffer_sz_bytes);
void mnnvl_lamport_all_gather(fptr_t _fa, torch::stable::Tensor& inp,
                              torch::stable::Tensor& out, fptr_t local_buffer,
                              fptr_t multicast_buffer, fptr_t epoch_buffer,
                              int64_t stage_sz_bytes);
void custom_reduce_scatter(fptr_t _fa, torch::stable::Tensor& inp,
                           torch::stable::Tensor& out, fptr_t reg_buffer,
                           int64_t reg_buffer_sz_bytes);
void mnnvl_lamport_reduce_scatter(fptr_t _fa, torch::stable::Tensor& inp,
                                  torch::stable::Tensor& out,
                                  fptr_t local_buffer, fptr_t epoch_buffer,
                                  int64_t stage_sz_bytes);
void mnnvl_multimem_reduce_scatter(fptr_t _fa, torch::stable::Tensor& inp,
                                   torch::stable::Tensor& out,
                                   fptr_t local_buffer, fptr_t multicast_buffer,
                                   int64_t stage_sz_bytes, int64_t block_limit);
void dispose(fptr_t _fa);
int64_t meta_size();
void register_buffer(fptr_t _fa, const std::vector<int64_t>& fake_ipc_ptrs);
std::tuple<std::vector<int64_t>, std::vector<int64_t>>
get_graph_buffer_ipc_meta(fptr_t _fa);
void register_graph_buffers(fptr_t _fa,
                            const std::vector<std::vector<int64_t>>& handles,
                            const std::vector<std::vector<int64_t>>& offsets);
std::tuple<int64_t, torch::stable::Tensor> allocate_shared_buffer_and_handle(
    int64_t size);
int64_t open_mem_handle(torch::stable::Tensor& mem_handle);
void free_shared_buffer(int64_t buffer);

void muse_spark_mul_tanh_soft_cap(torch::stable::Tensor& out,
                                  torch::stable::Tensor& input,
                                  double multiplier, double soft_cap_temp);

// Activation kernels (shared CUDA/ROCm)
void silu_and_mul(torch::stable::Tensor& out, torch::stable::Tensor& input);
void silu_and_mul_clamp(torch::stable::Tensor& out,
                        torch::stable::Tensor& input, double limit,
                        double alpha = 1.0, double beta = 0.0);

void silu_and_mul_quant(torch::stable::Tensor& out,
                        torch::stable::Tensor& input,
                        torch::stable::Tensor& scale);

void persistent_masked_m_silu_mul_quant(
    const torch::stable::Tensor& input,              // (E, T, 2*H)
    const torch::stable::Tensor& tokens_per_expert,  // (E)
    torch::stable::Tensor& y_q,                      // (E, T, H) [OUT]
    torch::stable::Tensor& y_s,  // (E, T, H//group_size) [OUT]
    bool use_ue8m0, std::optional<double> clamp_limit);

void mul_and_silu(torch::stable::Tensor& out, torch::stable::Tensor& input);
void gelu_and_mul(torch::stable::Tensor& out, torch::stable::Tensor& input);
void gelu_tanh_and_mul(torch::stable::Tensor& out,
                       torch::stable::Tensor& input);
void fatrelu_and_mul(torch::stable::Tensor& out, torch::stable::Tensor& input,
                     double threshold);
void swigluoai_and_mul(torch::stable::Tensor& out, torch::stable::Tensor& input,
                       double alpha = 1.702, double limit = 7.0);
void situ_and_mul(torch::stable::Tensor& out, torch::stable::Tensor& input,
                  double beta = 1.0, double linear_beta = -1.0);
void situ_and_mul_quant(
    torch::stable::Tensor& out, torch::stable::Tensor& scale,
    torch::stable::Tensor& input, double beta = 1.0, double linear_beta = -1.0,
    int64_t group_size = 0,
    std::optional<torch::stable::Tensor> num_valid_tokens = std::nullopt,
    int64_t topk = 1);
void masked_moe_activation(torch::stable::Tensor& out,
                           torch::stable::Tensor& input,
                           const torch::stable::Tensor& valid_token_counts,
                           const std::string& activation,
                           double clamp_limit = 0.0, double alpha = 1.0,
                           double beta = 0.0, double situ_beta = 1.0,
                           double situ_linear_beta = -1.0);
void gelu_new(torch::stable::Tensor& out, torch::stable::Tensor& input);
void gelu_fast(torch::stable::Tensor& out, torch::stable::Tensor& input);
void gelu_quick(torch::stable::Tensor& out, torch::stable::Tensor& input);

void relu_squared(torch::stable::Tensor& out, torch::stable::Tensor& input);

// INT8 quantization kernels (shared CUDA/ROCm)
void static_scaled_int8_quant(torch::stable::Tensor& out,
                              torch::stable::Tensor const& input,
                              torch::stable::Tensor const& scale,
                              std::optional<torch::stable::Tensor> const& azp);

void dynamic_scaled_int8_quant(torch::stable::Tensor& out,
                               torch::stable::Tensor const& input,
                               torch::stable::Tensor& scales,
                               std::optional<torch::stable::Tensor> const& azp);

// FP8 quantization kernels (shared CUDA/ROCm)
void static_scaled_fp8_quant(
    torch::stable::Tensor& out, torch::stable::Tensor const& input,
    torch::stable::Tensor const& scale,
    std::optional<torch::headeronly::IntHeaderOnlyArrayRef> group_shape =
        std::nullopt);

void dynamic_scaled_fp8_quant(torch::stable::Tensor& out,
                              torch::stable::Tensor const& input,
                              torch::stable::Tensor& scale);

void dynamic_per_token_scaled_fp8_quant(
    torch::stable::Tensor& out, torch::stable::Tensor const& input,
    torch::stable::Tensor& scale,
    std::optional<torch::stable::Tensor> const& scale_ub);

// GPTQ kernels (shared CUDA/ROCm)
void gptq_shuffle(torch::stable::Tensor q_weight, int64_t bit);

// Cache ops (shared CUDA/ROCm)
void swap_blocks(torch::stable::Tensor& src, torch::stable::Tensor& dst,
                 int64_t block_size_in_bytes,
                 const torch::stable::Tensor& block_mapping);

// Batch swap: submit all block copies in a single driver call.
void swap_blocks_batch(const torch::stable::Tensor& src_ptrs,
                       const torch::stable::Tensor& dst_ptrs,
                       const torch::stable::Tensor& sizes,
                       bool is_src_access_order_any);

void reshape_and_cache(torch::stable::Tensor& key, torch::stable::Tensor& value,
                       torch::stable::Tensor& key_cache,
                       torch::stable::Tensor& value_cache,
                       torch::stable::Tensor& slot_mapping,
                       const std::string& kv_cache_dtype,
                       torch::stable::Tensor& k_scale,
                       torch::stable::Tensor& v_scale, bool interleaved_v);

void reshape_and_cache_flash(
    torch::stable::Tensor& key, torch::stable::Tensor& value,
    torch::stable::Tensor& key_cache, torch::stable::Tensor& value_cache,
    torch::stable::Tensor& slot_mapping, const std::string& kv_cache_dtype,
    torch::stable::Tensor& k_scale, torch::stable::Tensor& v_scale);

void concat_and_cache_mla(torch::stable::Tensor& kv_c,
                          torch::stable::Tensor& k_pe,
                          torch::stable::Tensor& kv_cache,
                          torch::stable::Tensor& slot_mapping,
                          const std::string& kv_cache_dtype,
                          torch::stable::Tensor& scale, bool skip_scale);

void concat_and_cache_mla_grouped(
    torch::stable::Tensor& kv_c, torch::stable::Tensor& k_pe,
    torch::stable::Tensor& kv_cache_ptrs, torch::stable::Tensor& slot_mapping,
    int64_t block_size, int64_t block_stride, int64_t entry_stride,
    std::optional<torch::stable::Tensor> kv_scales,
    const std::string& kv_cache_dtype);

void hisparse_resolve_residency(
    torch::stable::Tensor const& host_cache, torch::stable::Tensor& hot_cache,
    torch::stable::Tensor const& hot_block_table,
    torch::stable::Tensor const& global_indices,
    torch::stable::Tensor& hot_indices,
    torch::stable::Tensor& device_global_indices,
    torch::stable::Tensor& lru_slots,
    std::optional<torch::stable::Tensor> const& request_state_indices,
    int64_t hot_buffer_stride, int64_t max_union_rows,
    std::optional<torch::stable::Tensor> const& stats,
    std::optional<torch::stable::Tensor> const& attention_indices,
    int64_t attention_block_stride,
    std::optional<torch::stable::Tensor> const& request_ids,
    std::optional<torch::stable::Tensor> const& host_block_table,
    int64_t host_block_size,
    std::optional<torch::stable::Tensor> const& valid_counts,
    std::optional<torch::stable::Tensor> const& swap_host_physical_rows,
    std::optional<torch::stable::Tensor> const& swap_device_physical_rows,
    std::optional<torch::stable::Tensor> const& swap_counts,
    std::optional<torch::stable::Tensor> const& device_block_table,
    int64_t device_block_size,
    std::optional<torch::stable::Tensor> const& num_valid_rows);

void hisparse_invalidate_written_slots(
    torch::stable::Tensor const& device_global_indices_ptrs,
    torch::stable::Tensor const& request_state_indices,
    torch::stable::Tensor const& req_id_per_token,
    torch::stable::Tensor const& written_slots, int64_t num_state_rows,
    int64_t hot_buffer_stride);

void hisparse_gather_plan(torch::stable::Tensor const& host_cache,
                          torch::stable::Tensor& hot_cache,
                          torch::stable::Tensor const& global_indices,
                          torch::stable::Tensor const& hot_indices,
                          torch::stable::Tensor const& miss_mask);

void hisparse_gather_compact(torch::stable::Tensor const& host_cache,
                             torch::stable::Tensor& hot_cache,
                             torch::stable::Tensor const& miss_global_indices,
                             torch::stable::Tensor const& miss_hot_indices,
                             torch::stable::Tensor const& miss_counts);

// NOTE: k_pe and kv_c order is flipped compared to concat_and_cache_mla
void concat_and_cache_mla_rope_fused(
    torch::stable::Tensor& positions, torch::stable::Tensor& q_pe,
    torch::stable::Tensor& k_pe, torch::stable::Tensor& kv_c,
    torch::stable::Tensor& rope_cos_sin_cache, bool rope_is_neox,
    torch::stable::Tensor& slot_mapping, torch::stable::Tensor& kv_cache,
    const std::string& kv_cache_dtype,
    torch::stable::Tensor& kv_cache_quant_scale);

// Just for unittest
void convert_fp8(torch::stable::Tensor& dst_cache,
                 torch::stable::Tensor& src_cache, const double scale,
                 const std::string& kv_cache_dtype);

void gather_and_maybe_dequant_cache(
    torch::stable::Tensor const& src_cache,     // [NUM_BLOCKS, BLOCK_SIZE,
                                                // ENTRIES...]
    torch::stable::Tensor const& dst,           // [TOT_TOKENS, ENTRIES...]
    torch::stable::Tensor const& block_table,   // [BATCH, BLOCK_INDICES]
    torch::stable::Tensor const& cu_seq_lens,   // [BATCH+1]
    torch::stable::Tensor const& token_to_seq,  // [MAX_TOKEN_ACROSS_CHUNKS]
    int64_t num_tokens, const std::string& kv_cache_dtype,
    torch::stable::Tensor const& scale,
    std::optional<torch::stable::Tensor> seq_starts = std::nullopt);

// TODO(hc): cp_gather_cache need support scaled kvcahe in the future.
void cp_gather_cache(
    torch::stable::Tensor const& src_cache,    // [NUM_BLOCKS, BLOCK_SIZE,
                                               // ENTRIES...]
    torch::stable::Tensor const& dst,          // [TOT_TOKENS, ENTRIES...]
    torch::stable::Tensor const& block_table,  // [BATCH, BLOCK_INDICES]
    torch::stable::Tensor const& cu_seq_lens,  // [BATCH+1]
    int64_t batch_size,
    std::optional<torch::stable::Tensor> seq_starts = std::nullopt);

// Gather and upconvert FP8 KV cache to BF16 workspace
void cp_gather_and_upconvert_fp8_kv_cache(
    torch::stable::Tensor const& src_cache,         // [NUM_BLOCKS, BLOCK_SIZE,
                                                    // 656]
    torch::stable::Tensor const& dst,               // [TOT_TOKENS, 576]
    torch::stable::Tensor const& block_table,       // [BATCH, BLOCK_INDICES]
    torch::stable::Tensor const& workspace_starts,  // [BATCH]
    int64_t batch_size,
    std::optional<torch::stable::Tensor> seq_starts = std::nullopt,
    std::optional<torch::stable::Tensor> host_cache = std::nullopt,
    std::optional<torch::stable::Tensor> host_row_ids = std::nullopt,
    std::optional<torch::stable::Tensor> device_row_ids = std::nullopt);

// Gather and upconvert an nvfp4_ds_mla or dense-MLA nvfp4 KV cache to a BF16
// workspace
void cp_gather_and_upconvert_nvfp4_kv_cache(
    torch::stable::Tensor const& src_cache,         // [NUM_BLOCKS, BLOCK_SIZE,
                                                    // 352]
    torch::stable::Tensor const& dst,               // [TOT_TOKENS, 576]
    torch::stable::Tensor const& block_table,       // [BATCH, BLOCK_INDICES]
    torch::stable::Tensor const& workspace_starts,  // [BATCH]
    int64_t batch_size,
    std::optional<torch::stable::Tensor> seq_starts = std::nullopt,
    const std::string& kv_cache_dtype = "nvfp4_ds_mla",
    std::optional<torch::stable::Tensor> scale = std::nullopt);

// Indexer K quantization and cache function
void indexer_k_quant_and_cache(
    torch::stable::Tensor& k,             // [num_tokens, head_dim]
    torch::stable::Tensor& kv_cache,      // [num_blocks, block_size,
                                          // cache_stride]
    torch::stable::Tensor& slot_mapping,  // [num_tokens]
    int64_t quant_block_size,             // quantization block size
    const std::string& scale_fmt);

// Concatenate query nope and rope for MLA/DSA attention
void concat_mla_q(
    torch::stable::Tensor& ql_nope,  // [num_tokens, num_heads, nope_dim]
    torch::stable::Tensor& q_pe,     // [num_tokens, num_heads, rope_dim]
    torch::stable::Tensor& q_out);   // [num_tokens, num_heads, nope_dim +
                                     // rope_dim]

// Extract function to gather quantized K cache
void cp_gather_indexer_k_quant_cache(
    const torch::stable::Tensor& kv_cache,      // [num_blocks, block_size,
                                                // cache_stride]
    torch::stable::Tensor& dst_k,               // [num_tokens, head_dim]
    torch::stable::Tensor& dst_scale,           // [num_tokens, head_dim /
                                                // quant_block_size * 4]
    const torch::stable::Tensor& block_table,   // [batch_size, num_blocks]
    const torch::stable::Tensor& cu_seq_lens);  // [batch_size + 1]

// Fused vocab-parallel embedding lookup (see
// vocab_parallel_embedding_kernels.cu).
void vocab_parallel_embedding(
    torch::stable::Tensor& out, const torch::stable::Tensor& input_ids,
    const torch::stable::Tensor& weight, int64_t org_vocab_start_index,
    int64_t org_vocab_end_index, int64_t num_org_vocab_padding,
    int64_t added_vocab_start_index, int64_t added_vocab_end_index);

// LongCat n-gram embedding index kernel (see ngram_embedding_kernels.cu).
void ngram_compute_n_gram_ids(
    int64_t ne_n, int64_t ne_k, torch::stable::Tensor& ne_weights,
    torch::stable::Tensor& ne_mods,
    torch::stable::Tensor& exclusive_ne_embedder_size_sums,
    torch::stable::Tensor& exclusive_req_len_sums,
    torch::stable::Tensor& ne_token_table, torch::stable::Tensor& row_indices,
    torch::stable::Tensor& column_starts, torch::stable::Tensor& n_gram_ids);

void fused_mqa_topk_prefill(
    torch::stable::Tensor q, torch::stable::Tensor k,
    torch::stable::Tensor scales, torch::stable::Tensor weights,
    torch::stable::Tensor starts, torch::stable::Tensor ends,
    torch::stable::Tensor out, torch::stable::Tensor counter,
    torch::stable::Tensor values, torch::stable::Tensor indices,
    torch::stable::Tensor retained, torch::stable::Tensor retained_indices,
    torch::stable::Tensor counts, torch::stable::Tensor defer);
