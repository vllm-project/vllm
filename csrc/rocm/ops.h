#pragma once

#include <torch/all.h>

torch::Tensor LLMM1(at::Tensor& in_a, at::Tensor& in_b,
                    const int64_t rows_per_block);

torch::Tensor wvSplitK(const at::Tensor& in_a, const at::Tensor& in_b,
                       const std::optional<at::Tensor>& in_bias,
                       const int64_t CuCount);

torch::Tensor wvSplitK_int4_g(const at::Tensor& in_a, const at::Tensor& in_b,
                              const at::Tensor& in_scale,
                              const std::optional<at::Tensor>& in_zero_points,
                              const std::optional<at::Tensor>& in_bias,
                              const int64_t CuCount, const int64_t group_size);

torch::Tensor wvSplitKrc(const at::Tensor& in_a, const at::Tensor& in_b,
                         const std::optional<at::Tensor>& in_bias,
                         const int64_t CuCount);

void wvSplitKQ(const at::Tensor& in_a, const at::Tensor& in_b,
               const std::optional<at::Tensor>& in_bias, at::Tensor& out_c,
               const at::Tensor& scale_a, const at::Tensor& scale_b,
               const int64_t CuCount);

torch::Tensor mxfp4_w4a8_gemv_rdna3(const at::Tensor& a, const at::Tensor& b_q,
                                    const at::Tensor& b_scale);

torch::Tensor gptq_gemm_rdna3(torch::Tensor a, torch::Tensor b_q_weight,
                              torch::Tensor b_qzeros, torch::Tensor b_scales,
                              bool use_v2_format);

torch::Tensor gptq_gemm_rdna3_wmma(torch::Tensor a, torch::Tensor b_q_weight,
                                   torch::Tensor b_qzeros,
                                   torch::Tensor b_scales, bool use_v2_format);

void moe_gptq_gemm_rdna3(torch::Tensor a, torch::Tensor c,
                         torch::Tensor b_q_weight, torch::Tensor b_scales,
                         torch::Tensor b_qzeros, torch::Tensor topk_weights,
                         torch::Tensor sorted_token_ids,
                         torch::Tensor expert_ids,
                         torch::Tensor num_tokens_post_padded, int64_t top_k,
                         int64_t block_size_m, bool mul_topk_weight,
                         int64_t output_topk, bool use_v2_format);

void moe_octw3_gemm_rdna3(torch::Tensor a, torch::Tensor c, torch::Tensor w,
                          torch::Tensor scales, torch::Tensor topk_weights,
                          torch::Tensor sorted_token_ids,
                          torch::Tensor expert_ids,
                          torch::Tensor num_tokens_post_padded, int64_t top_k,
                          int64_t block_size_m, bool mul_topk_weight,
                          int64_t output_topk, int64_t had);

void octw3_rotate_rdna3(torch::Tensor x, torch::Tensor y, bool silu_mul,
                        int64_t had);

void moe_octw3_wmma_gemm_rdna3(
    torch::Tensor a, torch::Tensor c, torch::Tensor w, torch::Tensor scales,
    torch::Tensor topk_weights, torch::Tensor sorted_token_ids,
    torch::Tensor expert_ids, torch::Tensor num_tokens_post_padded,
    int64_t a_div, int64_t output_topk, int64_t block_size_m);

void moe_q4_wmma_gemm_rdna3(torch::Tensor a, torch::Tensor c, torch::Tensor w,
                            torch::Tensor scales, torch::Tensor qzeros,
                            torch::Tensor topk_weights,
                            torch::Tensor sorted_token_ids,
                            torch::Tensor expert_ids,
                            torch::Tensor num_tokens_post_padded, int64_t a_div,
                            int64_t output_topk, int64_t block_size_m,
                            bool use_v2_format);

void qsa_index_scores_rdna3(torch::Tensor q, torch::Tensor k_cache,
                            torch::Tensor page_table,
                            torch::Tensor token_to_req,
                            torch::Tensor query_positions,
                            torch::Tensor sequence_lengths,
                            torch::Tensor visible, torch::Tensor logits,
                            int64_t compress_ratio, double divisor);

void qsa_norm_rope_rdna3(torch::Tensor x, torch::Tensor out,
                         torch::Tensor weight, torch::Tensor positions,
                         torch::Tensor cos_sin_cache, double eps,
                         int64_t rotary_dim, int64_t section_t,
                         int64_t section_h, int64_t section_w,
                         bool interleaved);

void shared_expert_gate_rdna3(torch::Tensor out, torch::Tensor x,
                              torch::Tensor weight);

void moe_octw3_gemm_f32_rdna3(torch::Tensor a, torch::Tensor c,
                              torch::Tensor out16, torch::Tensor counters,
                              torch::Tensor w, torch::Tensor scales,
                              torch::Tensor topk_weights,
                              torch::Tensor sorted_token_ids,
                              torch::Tensor expert_ids,
                              torch::Tensor num_tokens_post_padded,
                              int64_t top_k, bool mul_topk_weight,
                              int64_t output_topk, int64_t had);

void moe_decode_tail_rdna3(torch::Tensor logits, torch::Tensor gate_up,
                           torch::Tensor x, torch::Tensor w_gate,
                           torch::Tensor w_down, torch::Tensor out,
                           torch::Tensor topk_w, torch::Tensor topk_ids,
                           torch::Tensor zero_buf, bool renormalize);

void topk_topp_candidates(torch::Tensor logits, torch::Tensor ids,
                          torch::Tensor top_k,
                          std::optional<torch::Tensor> top_p);
void topk_local_packed(torch::Tensor logits, int64_t k, int64_t id_offset,
                       torch::Tensor cand, torch::Tensor counters,
                       torch::Tensor out);
void topk_merge_packed(torch::Tensor gathered, int64_t ranks,
                       torch::Tensor ids, torch::Tensor values);

std::vector<torch::Tensor> qwen4_hc_combine_mix(
    const torch::Tensor& h, const torch::Tensor& block_out,
    const torch::Tensor& inj, const torch::Tensor& norm_w,
    const torch::Tensor& wd, const torch::Tensor& wu, double eps);

std::vector<torch::Tensor> qwen4_hc_mix_xn(const torch::Tensor& xn,
                                           const torch::Tensor& wd,
                                           const torch::Tensor& wu);

std::vector<torch::Tensor> qwen4_hc_up_mix(const torch::Tensor& dl,
                                           const torch::Tensor& xn,
                                           const torch::Tensor& wu);

torch::Tensor skinny_wmma_f16(const torch::Tensor& x, const torch::Tensor& w,
                              int64_t split);

void paged_attention(
    torch::Tensor& out, torch::Tensor& exp_sums, torch::Tensor& max_logits,
    torch::Tensor& tmp_out, torch::Tensor& query, torch::Tensor& key_cache,
    torch::Tensor& value_cache, int64_t num_kv_heads, double scale,
    torch::Tensor& block_tables, torch::Tensor& seq_lens,
    const std::optional<torch::Tensor>& query_start_loc, int64_t block_size,
    int64_t max_seq_len, const std::optional<torch::Tensor>& alibi_slopes,
    const std::string& kv_cache_dtype, torch::Tensor& k_scale,
    torch::Tensor& v_scale, const std::optional<torch::Tensor>& fp8_out_scale,
    const std::string& mfma_type, bool use_interleaved_v_cache);
