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

torch::Tensor wvSplitK_int8(const at::Tensor& in_a, const at::Tensor& in_b,
                            const at::Tensor& in_scale,
                            const std::optional<at::Tensor>& in_bias,
                            const int64_t CuCount);

torch::Tensor wvSplitKrc(const at::Tensor& in_a, const at::Tensor& in_b,
                         const std::optional<at::Tensor>& in_bias,
                         const int64_t CuCount);

torch::Tensor swmmacGEMM(const at::Tensor& in_a, const at::Tensor& in_b,
                         const std::optional<at::Tensor>& in_bias,
                         const int64_t logical_M, const int64_t CuCount);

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
                         int64_t output_topk);

void moe_q4_wmma_gemm_rdna3(torch::Tensor a, torch::Tensor c, torch::Tensor w,
                            torch::Tensor scales, torch::Tensor qzeros,
                            torch::Tensor topk_weights,
                            torch::Tensor sorted_token_ids,
                            torch::Tensor expert_ids,
                            torch::Tensor num_tokens_post_padded, int64_t a_div,
                            int64_t output_topk, int64_t block_size_m,
                            bool use_v2_format);

void moe_w4a8_decode_rdna3(
    at::Tensor& out, const at::Tensor& x, const at::Tensor& topk_ids,
    const at::Tensor& topk_weights, const std::optional<at::Tensor>& expert_map,
    at::Tensor& workspace, const at::Tensor& w13, const at::Tensor& w13_scale,
    const std::optional<at::Tensor>& w13_zp, const at::Tensor& w2,
    const at::Tensor& w2_scale, const std::optional<at::Tensor>& w2_zp);

// RDNA3.5 decode and prefill attention: the fields of every build (none off
// gfx1151), and a launch of one build by its index.
std::vector<int64_t> rdna_decode_configs();
std::vector<int64_t> rdna_decode_batch_configs();
void rdna_decode_attn(int64_t config, torch::Tensor& q, torch::Tensor& kv_cache,
                      torch::Tensor& block_table, torch::Tensor& out,
                      torch::Tensor& acc, torch::Tensor& m, torch::Tensor& l,
                      torch::Tensor& cnt, torch::Tensor& seq_lens, double scale,
                      const std::optional<torch::Tensor>& mm_ranges,
                      bool batched);

std::vector<int64_t> rdna_prefill_configs();
std::vector<int64_t> rdna_prefill_batch_configs();
void rdna_prefill_attn(int64_t config, torch::Tensor& q,
                       torch::Tensor& kv_cache, torch::Tensor& block_table,
                       torch::Tensor& out, torch::Tensor& partial_o,
                       torch::Tensor& partial_ml, torch::Tensor& counters,
                       torch::Tensor& seq_lens, int64_t max_seq_len,
                       double scale,
                       const std::optional<torch::Tensor>& mm_ranges,
                       const std::optional<torch::Tensor>& plan,
                       const std::optional<torch::Tensor>& query_start_loc,
                       int64_t head_group);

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

// RDNA3.5 only: Fused Gated Delta Net prefill kernel.
// Mutates `out` and `final_state` in place.
void rdna35_gdn_chunked(torch::Tensor& q, torch::Tensor& k, torch::Tensor& v,
                        torch::Tensor& g, torch::Tensor& beta,
                        std::optional<torch::Tensor> initial_state,
                        torch::Tensor& cu_seqlens, torch::Tensor& out,
                        torch::Tensor& final_state, double scale);

// Muse Spark fused all-reduces (csrc/muse_spark/fused_allreduce_rocm.cu).
// `inboxes` holds one peer-mapped device pointer per rank; every rank issues
// the same calls.
void muse_fused_allreduce_finalize(
    const torch::Tensor& routes, const torch::Tensor& weight,
    const torch::Tensor& topk_weights, const torch::Tensor& topk_ids,
    const torch::Tensor& expert_map, const std::optional<torch::Tensor>& out,
    const std::optional<torch::Tensor>& q,
    const std::optional<torch::Tensor>& q_scale, double eps, double gain,
    const std::vector<int64_t>& inboxes, torch::Tensor& state, int64_t rank,
    int64_t max_rows, int64_t mode, bool read_all,
    const std::optional<torch::Tensor>& prefetch_weight,
    const std::vector<int64_t>& prefetch);
void muse_fused_allreduce_boundary(
    const torch::Tensor& partial, const torch::Tensor& stream_in,
    const torch::Tensor& alpha, const torch::Tensor& beta,
    const torch::Tensor& post_weight, const torch::Tensor& pre_weight,
    torch::Tensor& new_stream, const std::optional<torch::Tensor>& out,
    torch::Tensor& q, torch::Tensor& q_scale, double post_eps, double pre_eps,
    double post_gain, double pre_gain, bool post_input_scale,
    bool pre_input_scale, const std::vector<int64_t>& inboxes,
    torch::Tensor& state, int64_t rank, int64_t max_rows, int64_t mode,
    const std::optional<torch::Tensor>& prefetch_weight,
    const std::vector<int64_t>& prefetch);
void muse_fused_allreduce_fill(int64_t ptr, int64_t nbytes, int64_t pattern,
                               int64_t device);

// The XCD id of each workgroup of an `out.numel()`-workgroup launch.
void muse_xcc_ids(torch::Tensor& out);

// Muse Spark FP8 qkv(+o-gate) GEMM with the QK-norm / RoPE / FP8 KV insert
// epilogue (csrc/muse_spark/qkvg_gemm_rocm.cu). `config` is (MB, SX, SW, WM,
// WN).
void muse_qkvg_gemm(torch::Tensor& out, const torch::Tensor& x,
                    const torch::Tensor& x_scale, const torch::Tensor& w,
                    const torch::Tensor& w_scale, torch::Tensor& workspace,
                    const torch::Tensor& positions,
                    const std::optional<torch::Tensor>& cos_sin_cache,
                    const torch::Tensor& slot_mapping, torch::Tensor& kv_cache,
                    const torch::Tensor& k_scale, const torch::Tensor& v_scale,
                    int64_t num_heads, int64_t num_kv_heads, double eps,
                    const std::vector<int64_t>& config);

// Muse Spark skinny FP8 GEMM (csrc/muse_spark/skinny_fp8_gemm_rocm.cu): out =
// (x * x_scale) @ (w * w_scale)^T for decode batches on gfx950. `config` is
// (NT, KT, MB, SX, SW, WM, WN); `workspace` holds the split-K tickets and
// partials.
void muse_skinny_gemm(torch::Tensor& out, const torch::Tensor& x,
                      const torch::Tensor& x_scale, const torch::Tensor& w,
                      const torch::Tensor& w_scale, torch::Tensor& workspace,
                      const std::vector<int64_t>& config);
