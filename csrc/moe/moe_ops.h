#pragma once

#include <torch/csrc/stable/tensor.h>

#include <optional>
#include <tuple>

void topk_softmax(torch::stable::Tensor& topk_weights,
                  torch::stable::Tensor& topk_indices,
                  torch::stable::Tensor& token_expert_indices,
                  torch::stable::Tensor& gating_output, bool renormalize,
                  std::optional<torch::stable::Tensor> bias,
                  std::optional<torch::stable::Tensor> is_padding);

void topk_sigmoid(torch::stable::Tensor& topk_weights,
                  torch::stable::Tensor& topk_indices,
                  torch::stable::Tensor& token_expert_indices,
                  torch::stable::Tensor& gating_output, bool renormalize,
                  std::optional<torch::stable::Tensor> bias,
                  double routed_scaling_factor,
                  std::optional<torch::stable::Tensor> is_padding);

#ifdef USE_CUDA
void muse_spark_routing(torch::stable::Tensor& topk_weights,
                        torch::stable::Tensor& topk_ids,
                        const torch::stable::Tensor& logits,
                        const torch::stable::Tensor& bias, double multiplier,
                        double route_scale, double division_eps,
                        const std::optional<torch::stable::Tensor>& is_padding);
#endif

void topk_softplus_sqrt(
    torch::stable::Tensor& topk_weights, torch::stable::Tensor& topk_indices,
    torch::stable::Tensor& token_expert_indices,
    torch::stable::Tensor& gating_output, bool renormalize,
    double routed_scaling_factor,
    const std::optional<torch::stable::Tensor>& correction_bias,
    const std::optional<torch::stable::Tensor>& input_ids,
    const std::optional<torch::stable::Tensor>& tid2eid,
    const std::optional<torch::stable::Tensor>& is_padding,
    const std::optional<torch::stable::Tensor>& bias_vl,
    int64_t image_sentinel_lo);

void moe_sum(torch::stable::Tensor& input, torch::stable::Tensor& output,
             std::optional<torch::stable::Tensor> topk_ids,
             std::optional<torch::stable::Tensor> expert_map);

void moe_align_block_size(torch::stable::Tensor topk_ids, int64_t num_experts,
                          int64_t block_size,
                          torch::stable::Tensor sorted_token_ids,
                          torch::stable::Tensor experts_ids,
                          torch::stable::Tensor num_tokens_post_pad,
                          std::optional<torch::stable::Tensor> maybe_expert_map,
                          std::optional<torch::stable::Tensor> scatter_idx);

#ifdef USE_CUDA
void fused_globalize_align_block_size(
    torch::stable::Tensor topk_idx, torch::stable::Tensor psum,
    int64_t rank_expert_offset, int64_t global_num_experts,
    int64_t local_num_experts, int64_t block_size,
    torch::stable::Tensor sorted_ids, torch::stable::Tensor expert_ids,
    torch::stable::Tensor num_tokens_post_pad,
    std::optional<torch::stable::Tensor> scatter_idx);
#endif
void moe_align_block_size_stable_small(
    torch::stable::Tensor topk_ids, int64_t num_experts, int64_t block_size,
    torch::stable::Tensor sorted_token_ids, torch::stable::Tensor experts_ids,
    torch::stable::Tensor num_tokens_post_pad,
    std::optional<torch::stable::Tensor> maybe_expert_map);

void moe_align_block_size_radix(
    torch::stable::Tensor topk_ids, int64_t num_experts, int64_t block_size,
    torch::stable::Tensor sorted_token_ids, torch::stable::Tensor experts_ids,
    torch::stable::Tensor num_tokens_post_pad,
    torch::stable::Tensor sort_workspace,
    torch::stable::Tensor sorted_expert_ids,
    torch::stable::Tensor compact_sorted_token_ids,
    torch::stable::Tensor token_indices,
    torch::stable::Tensor topk_ids_for_sort,
    torch::stable::Tensor padded_expert_offsets,
    torch::stable::Tensor unpadded_expert_offsets,
    std::optional<torch::stable::Tensor> maybe_expert_map);

void batched_moe_align_block_size(
    int64_t max_tokens_per_batch, int64_t block_size,
    const torch::stable::Tensor& expert_num_tokens,
    torch::stable::Tensor sorted_ids, torch::stable::Tensor expert_ids,
    torch::stable::Tensor num_tokens_post_pad);

void moe_lora_align_block_size(
    torch::stable::Tensor topk_ids, torch::stable::Tensor token_lora_mapping,
    int64_t num_experts, int64_t block_size, int64_t max_loras,
    int64_t max_num_tokens_padded, int64_t max_num_m_blocks,
    torch::stable::Tensor sorted_token_ids, torch::stable::Tensor expert_ids,
    torch::stable::Tensor num_tokens_post_pad,
    torch::stable::Tensor adapter_enabled, torch::stable::Tensor lora_ids,
    std::optional<torch::stable::Tensor> maybe_expert_map);
#ifndef USE_ROCM
torch::stable::Tensor moe_wna16_gemm(
    torch::stable::Tensor input, torch::stable::Tensor output,
    torch::stable::Tensor b_qweight, torch::stable::Tensor b_scales,
    std::optional<torch::stable::Tensor> b_qzeros,
    std::optional<torch::stable::Tensor> topk_weights,
    torch::stable::Tensor sorted_token_ids, torch::stable::Tensor expert_ids,
    torch::stable::Tensor num_tokens_post_pad, int64_t top_k,
    int64_t BLOCK_SIZE_M, int64_t BLOCK_SIZE_N, int64_t BLOCK_SIZE_K,
    int64_t bit);

std::tuple<torch::stable::Tensor, torch::stable::Tensor> grouped_topk(
    const torch::stable::Tensor& scores, int64_t n_group, int64_t topk_group,
    int64_t topk, bool renormalize, double routed_scaling_factor,
    const torch::stable::Tensor& bias, int64_t scoring_func,
    const std::optional<torch::stable::Tensor>& is_padding);
#endif

bool moe_permute_unpermute_supported();

int64_t moe_permute_sort_workspace_size(int64_t num_expanded_rows,
                                        int64_t num_expert);

void shuffle_rows(const torch::stable::Tensor& input_tensor,
                  const torch::stable::Tensor& dst2src_map,
                  torch::stable::Tensor& output_tensor);

#ifdef VLLM_ENABLE_LUT_B_MOE
void lut_b_moe_gemm(torch::stable::Tensor const& a,
                    torch::stable::Tensor const& a_scales,
                    torch::stable::Tensor const& b, torch::stable::Tensor& c,
                    std::optional<torch::stable::Tensor> topk_weights,
                    torch::stable::Tensor const& sorted_token_ids,
                    torch::stable::Tensor const& expert_ids,
                    torch::stable::Tensor const& num_tokens_post_padded,
                    int64_t top_k);
#endif
