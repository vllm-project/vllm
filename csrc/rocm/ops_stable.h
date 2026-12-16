// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Declarations of the ROCm ops built on the LibTorch stable ABI (linked into
// _C_stable_libtorch). They cannot live in rocm/ops.h while it includes
// <torch/all.h>, which errors out when TORCH_TARGET_VERSION is defined.
#pragma once

#include <torch/csrc/stable/tensor.h>

#include <cstdint>
#include <optional>
#include <string>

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
