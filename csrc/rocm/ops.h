// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// ROCm ops built into _C with the LibTorch stable ABI.
#pragma once

#include <torch/csrc/stable/tensor.h>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

// Skinny GEMMs, registered by torch_bindings.cpp.

torch::stable::Tensor LLMM1(torch::stable::Tensor& in_a,
                            torch::stable::Tensor& in_b,
                            const int64_t rows_per_block);

torch::stable::Tensor wvSplitK(
    const torch::stable::Tensor& in_a, const torch::stable::Tensor& in_b,
    const std::optional<torch::stable::Tensor>& in_bias, const int64_t CuCount);

torch::stable::Tensor wvSplitK_int4_g(
    const torch::stable::Tensor& in_a, const torch::stable::Tensor& in_b,
    const torch::stable::Tensor& in_scale,
    const std::optional<torch::stable::Tensor>& in_zero_points,
    const std::optional<torch::stable::Tensor>& in_bias, const int64_t CuCount,
    const int64_t group_size);

torch::stable::Tensor wvSplitK_int8(
    const torch::stable::Tensor& in_a, const torch::stable::Tensor& in_b,
    const torch::stable::Tensor& in_scale,
    const std::optional<torch::stable::Tensor>& in_bias, const int64_t CuCount);

void fused_moe_wvSplitK_int4_gemm(
    const torch::stable::Tensor& a, const torch::stable::Tensor& w,
    const torch::stable::Tensor& scales, torch::stable::Tensor& c,
    const torch::stable::Tensor& expert_ids,
    const std::optional<torch::stable::Tensor>& sorted_token_ids,
    const int64_t block_size_m, const int64_t top_k, const int64_t CuCount,
    const int64_t group_size);

torch::stable::Tensor wvSplitKrc(
    const torch::stable::Tensor& in_a, const torch::stable::Tensor& in_b,
    const std::optional<torch::stable::Tensor>& in_bias, const int64_t CuCount);

torch::stable::Tensor swmmacGEMM(
    const torch::stable::Tensor& in_a, const torch::stable::Tensor& in_b,
    const std::optional<torch::stable::Tensor>& in_bias,
    const int64_t logical_M, const int64_t CuCount);

void wvSplitKQ(const torch::stable::Tensor& in_a,
               const torch::stable::Tensor& in_b,
               const std::optional<torch::stable::Tensor>& in_bias,
               torch::stable::Tensor& out_c,
               const torch::stable::Tensor& scale_a,
               const torch::stable::Tensor& scale_b, const int64_t CuCount);

// Paged attention, registered by torch_bindings.cpp.

void paged_attention(
    torch::stable::Tensor& out, torch::stable::Tensor& exp_sums,
    torch::stable::Tensor& max_logits, torch::stable::Tensor& tmp_out,
    torch::stable::Tensor& query, torch::stable::Tensor& key_cache,
    torch::stable::Tensor& value_cache, int64_t num_kv_heads, double scale,
    torch::stable::Tensor& block_tables, torch::stable::Tensor& seq_lens,
    const std::optional<torch::stable::Tensor>& query_start_loc,
    int64_t block_size, int64_t max_seq_len,
    const std::optional<torch::stable::Tensor>& alibi_slopes,
    const std::string& kv_cache_dtype, torch::stable::Tensor& k_scale,
    torch::stable::Tensor& v_scale,
    const std::optional<torch::stable::Tensor>& fp8_out_scale,
    const std::string& mfma_type, bool use_interleaved_v_cache);

// RDNA kernels, registered by torch_bindings.cpp.

torch::stable::Tensor mxfp4_w4a8_gemv_rdna3(
    const torch::stable::Tensor& a, const torch::stable::Tensor& b_q,
    const torch::stable::Tensor& b_scale);

torch::stable::Tensor gptq_gemm_rdna3(torch::stable::Tensor a,
                                      torch::stable::Tensor b_q_weight,
                                      torch::stable::Tensor b_qzeros,
                                      torch::stable::Tensor b_scales,
                                      bool use_v2_format);

torch::stable::Tensor gptq_gemm_rdna3_wmma(torch::stable::Tensor a,
                                           torch::stable::Tensor b_q_weight,
                                           torch::stable::Tensor b_qzeros,
                                           torch::stable::Tensor b_scales,
                                           bool use_v2_format);

void moe_gptq_gemm_rdna3(
    torch::stable::Tensor a, torch::stable::Tensor c,
    torch::stable::Tensor b_q_weight, torch::stable::Tensor b_scales,
    torch::stable::Tensor b_qzeros, torch::stable::Tensor topk_weights,
    torch::stable::Tensor sorted_token_ids, torch::stable::Tensor expert_ids,
    torch::stable::Tensor num_tokens_post_padded, int64_t top_k,
    int64_t block_size_m, bool mul_topk_weight, int64_t output_topk);

void moe_q4_wmma_gemm_rdna3(
    torch::stable::Tensor a, torch::stable::Tensor c, torch::stable::Tensor w,
    torch::stable::Tensor scales, torch::stable::Tensor qzeros,
    torch::stable::Tensor topk_weights, torch::stable::Tensor sorted_token_ids,
    torch::stable::Tensor expert_ids,
    torch::stable::Tensor num_tokens_post_padded, int64_t a_div,
    int64_t output_topk, int64_t block_size_m, bool use_v2_format);

void moe_w4a8_decode_rdna3(
    torch::stable::Tensor& out, const torch::stable::Tensor& x,
    const torch::stable::Tensor& topk_ids,
    const torch::stable::Tensor& topk_weights,
    const std::optional<torch::stable::Tensor>& expert_map,
    torch::stable::Tensor& workspace, const torch::stable::Tensor& w13,
    const torch::stable::Tensor& w13_scale,
    const std::optional<torch::stable::Tensor>& w13_zp,
    const torch::stable::Tensor& w2, const torch::stable::Tensor& w2_scale,
    const std::optional<torch::stable::Tensor>& w2_zp);

// RDNA decode and prefill attention: the fields of every build of the current
// GPU's family (none on other GPUs), and a launch of one build by its index.
std::vector<int64_t> rdna_decode_configs();
std::vector<int64_t> rdna_decode_batch_configs();
void rdna_decode_attn(int64_t config, torch::stable::Tensor& q,
                      torch::stable::Tensor& kv_cache,
                      torch::stable::Tensor& block_table,
                      torch::stable::Tensor& out, torch::stable::Tensor& acc,
                      torch::stable::Tensor& m, torch::stable::Tensor& l,
                      torch::stable::Tensor& cnt,
                      torch::stable::Tensor& seq_lens, double scale,
                      const std::optional<torch::stable::Tensor>& mm_ranges,
                      bool batched);

std::vector<int64_t> rdna_prefill_configs();
std::vector<int64_t> rdna_prefill_batch_configs();
void rdna_prefill_attn(
    int64_t config, torch::stable::Tensor& q, torch::stable::Tensor& kv_cache,
    torch::stable::Tensor& block_table, torch::stable::Tensor& out,
    torch::stable::Tensor& partial_o, torch::stable::Tensor& partial_ml,
    torch::stable::Tensor& counters, torch::stable::Tensor& seq_lens,
    int64_t max_seq_len, double scale,
    const std::optional<torch::stable::Tensor>& mm_ranges,
    const std::optional<torch::stable::Tensor>& plan,
    const std::optional<torch::stable::Tensor>& query_start_loc,
    int64_t head_group);

// RDNA3.5 only: Fused Gated Delta Net prefill kernel.
// Mutates `out` and `final_state` in place.
void rdna35_gdn_chunked(torch::stable::Tensor& q, torch::stable::Tensor& k,
                        torch::stable::Tensor& v, torch::stable::Tensor& g,
                        torch::stable::Tensor& beta,
                        std::optional<torch::stable::Tensor> initial_state,
                        torch::stable::Tensor& cu_seqlens,
                        torch::stable::Tensor& out,
                        torch::stable::Tensor& final_state, double scale);

// Muse Spark fused all-reduces (csrc/muse_spark/fused_allreduce_rocm.cu).
// `inboxes` holds one peer-mapped device pointer per rank; every rank issues
// the same calls.
void muse_fused_allreduce_finalize(
    const torch::stable::Tensor& routes, const torch::stable::Tensor& weight,
    const torch::stable::Tensor& topk_weights,
    const torch::stable::Tensor& topk_ids,
    const torch::stable::Tensor& expert_map,
    const std::optional<torch::stable::Tensor>& out,
    const std::optional<torch::stable::Tensor>& q,
    const std::optional<torch::stable::Tensor>& q_scale, double eps,
    double gain, const std::vector<int64_t>& inboxes,
    torch::stable::Tensor& state, int64_t rank, int64_t max_rows, int64_t mode,
    bool read_all, const std::optional<torch::stable::Tensor>& prefetch_weight,
    const std::vector<int64_t>& prefetch);
void muse_fused_allreduce_boundary(
    const torch::stable::Tensor& partial,
    const torch::stable::Tensor& stream_in, const torch::stable::Tensor& alpha,
    const torch::stable::Tensor& beta, const torch::stable::Tensor& post_weight,
    const torch::stable::Tensor& pre_weight, torch::stable::Tensor& new_stream,
    const std::optional<torch::stable::Tensor>& out, torch::stable::Tensor& q,
    torch::stable::Tensor& q_scale, double post_eps, double pre_eps,
    double post_gain, double pre_gain, bool post_input_scale,
    bool pre_input_scale, const std::vector<int64_t>& inboxes,
    torch::stable::Tensor& state, int64_t rank, int64_t max_rows, int64_t mode,
    const std::optional<torch::stable::Tensor>& prefetch_weight,
    const std::vector<int64_t>& prefetch);
void muse_fused_allreduce_fill(int64_t ptr, int64_t nbytes, int64_t pattern,
                               int64_t device);

// The XCD id of each workgroup of an `out.numel()`-workgroup launch.
void muse_xcc_ids(torch::stable::Tensor& out);

// Muse Spark FP8 qkv(+o-gate) GEMM with the QK-norm / RoPE / FP8 KV insert
// epilogue (csrc/muse_spark/qkvg_gemm_rocm.cu). `config` is (MB, SX, SW, WM,
// WN).
void muse_qkvg_gemm(
    torch::stable::Tensor& out, const torch::stable::Tensor& x,
    const torch::stable::Tensor& x_scale, const torch::stable::Tensor& w,
    const torch::stable::Tensor& w_scale, torch::stable::Tensor& workspace,
    const torch::stable::Tensor& positions,
    const std::optional<torch::stable::Tensor>& cos_sin_cache,
    const torch::stable::Tensor& slot_mapping, torch::stable::Tensor& kv_cache,
    const torch::stable::Tensor& k_scale, const torch::stable::Tensor& v_scale,
    int64_t num_heads, int64_t num_kv_heads, double eps,
    const std::vector<int64_t>& config);

// Muse Spark skinny FP8 GEMM (csrc/muse_spark/skinny_fp8_gemm_rocm.cu): out =
// (x * x_scale) @ (w * w_scale)^T for decode batches on gfx950. `config` is
// (NT, KT, MB, SX, SW, WM, WN); `workspace` holds the split-K tickets and
// partials.
void muse_skinny_gemm(torch::stable::Tensor& out,
                      const torch::stable::Tensor& x,
                      const torch::stable::Tensor& x_scale,
                      const torch::stable::Tensor& w,
                      const torch::stable::Tensor& w_scale,
                      torch::stable::Tensor& workspace,
                      const std::vector<int64_t>& config);
