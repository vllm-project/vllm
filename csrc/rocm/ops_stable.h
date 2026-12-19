// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Declarations of the ROCm ops, all built on the LibTorch stable ABI into
// _C_stable_libtorch.
#pragma once

#include <torch/csrc/stable/tensor.h>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

// Skinny GEMMs, registered by torch_bindings_stable.cpp.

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

// Paged attention, registered by torch_bindings_stable.cpp.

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

// RDNA kernels, registered by torch_bindings_stable.cpp.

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

// INT8/INT6 codec of the quantized RCCL all-reduce (rccl_quant_ar.cu).
int64_t rccl_qar_int8_chunk_bytes(int64_t S);
void rccl_qar_int8_quant(const torch::stable::Tensor& x,
                         torch::stable::Tensor& send, int64_t world_size);
void rccl_qar_int8_reduce(const torch::stable::Tensor& x,
                          const torch::stable::Tensor& recv,
                          torch::stable::Tensor& seg, int64_t rank,
                          int64_t world_size);
void rccl_qar_int8_dequant(const torch::stable::Tensor& gathered,
                           torch::stable::Tensor& out, int64_t world_size);
int64_t rccl_qar_int6_chunk_bytes(int64_t S);
void rccl_qar_int6_quant(const torch::stable::Tensor& x,
                         torch::stable::Tensor& send,
                         torch::stable::Tensor& carry, bool read_carry,
                         int64_t rank, int64_t world_size);
void rccl_qar_int6_reduce(const torch::stable::Tensor& x,
                          const torch::stable::Tensor& recv,
                          torch::stable::Tensor& seg,
                          torch::stable::Tensor& carry, bool read_carry,
                          int64_t rank, int64_t world_size);
void rccl_qar_int6_dequant(const torch::stable::Tensor& gathered,
                           torch::stable::Tensor& out, int64_t world_size);
