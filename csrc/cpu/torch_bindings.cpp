#include <torch/all.h>
#include "ops.h"
#include "core/registration.h"

#include <torch/library.h>

// ISA-specific libs (_C_AVX512, _C_AVX2) must register under the same _C
// namespace so torch.ops._C.* dispatch works uniformly from Python.
#undef TORCH_EXTENSION_NAME
#define TORCH_EXTENSION_NAME _C

void release_dnnl_matmul_handler(int64_t handler);

int64_t create_onednn_scaled_mm_handler(const torch::Tensor& b,
                                        const torch::Tensor& b_scales,
                                        at::ScalarType output_type,
                                        bool dynamic_act_quant, bool use_azp,
                                        int64_t primitive_cache_size);

void onednn_scaled_mm(torch::Tensor& c, const torch::Tensor& a,
                      const torch::Tensor& a_scales,
                      const std::optional<torch::Tensor>& azp,
                      const std::optional<torch::Tensor>& azp_adj,
                      const std::optional<torch::Tensor>& bias,
                      const torch::Tensor& handler_tensor);

int64_t create_onednn_mm_handler(const torch::Tensor& b,
                                 int64_t primitive_cache_size);

void onednn_mm(torch::Tensor& c, const torch::Tensor& a,
               const std::optional<torch::Tensor>& bias,
               const torch::Tensor& handler_tensor);

bool is_onednn_acl_supported();

void mla_decode_kvcache(torch::Tensor& out, torch::Tensor& query,
                        torch::Tensor& kv_cache, double scale,
                        torch::Tensor& block_tables, torch::Tensor& seq_lens);

int64_t init_shm_manager(const std::string& name, const int64_t group_size,
                         const int64_t rank, const int64_t thread_num);

std::string join_shm_manager(int64_t handle, const std::string& name);

void shm_allreduce(int64_t handle, torch::Tensor& data);

void shm_gather(int64_t handle, torch::Tensor& data,
                const std::optional<std::vector<torch::Tensor>>& outputs,
                int64_t dst);

void shm_all_gather(int64_t handle, const torch::Tensor& data,
                    torch::Tensor& output);

void shm_send_tensor_list(int64_t handle,
                          const std::vector<torch::Tensor>& tensor_list,
                          int64_t dst);

std::vector<torch::Tensor> shm_recv_tensor_list(int64_t handle, int64_t src);

// SGL CPU kernels

void weight_packed_linear(at::Tensor& out, const at::Tensor& mat1,
                          const at::Tensor& mat2,
                          const std::optional<at::Tensor>& bias, bool is_vnni);

at::Tensor convert_weight_packed(at::Tensor& weight);

at::Tensor convert_scale_packed(at::Tensor& scale);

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

at::Tensor int8_scaled_mm_with_quant(at::Tensor& mat1, at::Tensor& mat2,
                                     at::Tensor& scales2,
                                     const std::optional<at::Tensor>& bias,
                                     at::ScalarType out_dtype, bool is_vnni);

// Adapted from sglang: FP8 W8A16 kernel
at::Tensor fp8_scaled_mm_cpu(at::Tensor& mat1, at::Tensor& mat2,
                             at::Tensor& scales2,
                             std::vector<int64_t> block_size,
                             const std::optional<at::Tensor>& bias,
                             at::ScalarType out_dtype, bool is_vnni);

// Adapted from sglang: MXFP4 W4A16 kernel
at::Tensor mxfp4_scaled_mm_cpu(at::Tensor& mat1, at::Tensor& mat2,
                               at::Tensor& scales2,
                               const std::optional<at::Tensor>& bias,
                               bool is_vnni);

// Adapted from sglang: FP8 W8A8 kernels
std::tuple<at::Tensor, at::Tensor> float8_linear_prepack_impl(
    const at::Tensor& weight, const at::Tensor& scales);
at::Tensor fp8_scaled_mm_with_quant(const at::Tensor& act,
                                    const std::optional<at::Tensor>& act_scales,
                                    bool channelwise, const at::Tensor& weight,
                                    const at::Tensor& weight_scales,
                                    const std::optional<at::Tensor>& bias,
                                    at::ScalarType output_dtype);
std::tuple<at::Tensor, at::Tensor> quantize_fp8e4m3_vec(
    const at::Tensor& t, bool channelwise, c10::optional<at::Tensor> scale_opt);

// Adapted from sglang: MLA CPU kernels (AMX-only)
void decode_attention_cpu(at::Tensor& query, at::Tensor& k_buffer,
                          at::Tensor& v_buffer, at::Tensor& output,
                          const std::optional<at::Tensor>& key,
                          const std::optional<at::Tensor>& value,
                          const std::optional<at::Tensor>& loc,
                          at::Tensor& attn_logits, at::Tensor& req_to_token,
                          at::Tensor& req_pool_indices, at::Tensor& seq_lens,
                          double sm_scale, double logit_cap, bool is_cross_attn,
                          int64_t sliding_window_size,
                          std::optional<at::Tensor> encoder_lens,
                          std::optional<at::Tensor> sinks);

void extend_attention_cpu(
    at::Tensor& q_extend, const std::optional<at::Tensor>& k_extend,
    const std::optional<at::Tensor>& v_extend, at::Tensor& o_extend,
    at::Tensor& k_buffer, at::Tensor& v_buffer, at::Tensor& req_to_token,
    at::Tensor& req_pool_indices, at::Tensor& seq_lens,
    at::Tensor& extend_seq_lens, at::Tensor& extend_start_loc,
    int64_t max_len_extend, double sm_scale, double logit_cap,
    bool is_cross_attn, int64_t sliding_window_size,
    std::optional<at::Tensor> encoder_lens, std::optional<at::Tensor> sinks,
    std::optional<at::Tensor> tree_mask);

void bmm_cpu(at::Tensor& out, at::Tensor& mat1, at::Tensor& mat2, bool is_vnni,
             const std::optional<at::Tensor>& scale);

// vLLM-native: CPU cache-write op for MLA's single-latent-buffer KV cache
// (the CUDA-only `concat_and_cache_mla` has no CPU dispatch).
void concat_and_cache_mla_cpu(const at::Tensor& kv_c_normed,
                              const at::Tensor& k_pe, at::Tensor& kv_cache,
                              const at::Tensor& slot_mapping);

// Adapted from sglang: DeepSeek-V4 mHC gating kernels
std::tuple<at::Tensor, at::Tensor, at::Tensor> hc_pre_fused_cpu(
    at::Tensor& x, at::Tensor& hc_fn, at::Tensor& hc_scale, at::Tensor& hc_base,
    int64_t hc_mult, int64_t sinkhorn_iters, double rms_eps, double hc_eps);

at::Tensor hc_post_fused_cpu(at::Tensor& x, at::Tensor& residual,
                             at::Tensor& post, at::Tensor& comb);

at::Tensor hc_head_fused_cpu(at::Tensor& x, at::Tensor& hc_fn,
                             at::Tensor& hc_scale, at::Tensor& hc_base,
                             double hc_eps, double norm_eps);

// Adapted from sglang: DeepSeek-V4 fp8_ds_mla cache-write kernel
at::Tensor fused_qnorm_rope_kv_insert_cpu(at::Tensor& q, at::Tensor& kv,
                                          at::Tensor& positions,
                                          at::Tensor& swa_kv_cache_2d,
                                          at::Tensor& slot_mapping,
                                          at::Tensor& cos_sin_cache,
                                          int64_t q_head_padded, double eps,
                                          int64_t cache_block_size);

// vLLM-native: DeepSeek-V4 sparse MQA attention kernel for the fp8_ds_mla
// cache layout (SWA window + optional compressed top-k index sets).
void flash_mla_with_kvcache_cpu(
    at::Tensor& out, at::Tensor& q, at::Tensor& window_cache_2d,
    at::Tensor& window_slots, int64_t window_block_size,
    at::Tensor& compressed_cache_2d, at::Tensor& compressed_slots,
    int64_t compressed_block_size, at::Tensor& attn_sink, double scale);

// Adapted from sglang: DeepSeek-V4 compressor state-cache write + fused
// compress+RMSNorm+quant+RoPE+store kernels.
void save_partial_states_cpu(at::Tensor& kv, at::Tensor& score, at::Tensor& ape,
                             at::Tensor& positions, at::Tensor& state_cache,
                             at::Tensor& slot_mapping);

void compress_norm_rope_store_cpu(
    at::Tensor& state_cache, at::Tensor& gather_slots, at::Tensor& positions,
    at::Tensor& kv_slot_mapping, at::Tensor& rms_norm_weight,
    double rms_norm_eps, at::Tensor& cos_sin_cache, at::Tensor& kv_cache_2d,
    int64_t kv_cache_block_size, int64_t compress_ratio);

// head_dim=128 indexer-compressor variant of the above (single fp8 quant
// block + raw fp32 scale -- matches the paged indexer K-cache layout
// paged_mqa_logits_cpu/topk_transform_512_cpu read).
void compress_norm_rope_store_indexer_cpu(
    at::Tensor& state_cache, at::Tensor& gather_slots, at::Tensor& positions,
    at::Tensor& kv_slot_mapping, at::Tensor& rms_norm_weight,
    double rms_norm_eps, at::Tensor& cos_sin_cache, at::Tensor& kv_cache_2d,
    int64_t kv_cache_block_size, int64_t compress_ratio);

// Adapted from sglang: sparse indexer paged MQA-logits + top-512 transform
// kernels (DeepSeek-V4 scaled FP8 with weights, and Qwen4Exp scale-free /
// weight-free FP8 or BF16).
at::Tensor paged_mqa_logits_cpu(
    at::Tensor& q, at::Tensor& kvcache, const std::optional<at::Tensor>& weight,
    at::Tensor& seq_lens, at::Tensor& page_table, int64_t block_size,
    int64_t max_seq_len, bool has_k_scale = true, double score_scale = 1.0,
    const std::optional<at::Tensor>& token_to_req = std::nullopt);

void topk_transform_512_cpu(at::Tensor& scores, at::Tensor& seq_lens,
                            const std::optional<at::Tensor>& page_tables,
                            const std::optional<at::Tensor>& out_page_indices,
                            int64_t page_size,
                            const std::optional<at::Tensor>& out_raw_indices);

void qsa_sparse_attention_cpu(
    const at::Tensor& query, const at::Tensor& key_cache,
    const at::Tensor& value_cache, const at::Tensor& block_indices,
    const at::Tensor& block_table, const at::Tensor& token_to_req,
    const at::Tensor& query_positions, const at::Tensor& seq_lens,
    int64_t compress_ratio, double scale, at::Tensor& output);

void qsa_store_cache_rows_cpu(at::Tensor& cache, const at::Tensor& slot_mapping,
                              const at::Tensor& rows);

std::tuple<at::Tensor, at::Tensor, at::Tensor> hc_gated_residual_mix_cpu(
    const at::Tensor& hidden, const std::optional<at::Tensor>& block_output,
    const std::optional<at::Tensor>& injection, const at::Tensor& norm_weight,
    const at::Tensor& packed_down_weight, const at::Tensor& packed_up_weight,
    int64_t hc_count, int64_t lowrank, double eps, int64_t num_injection);

at::Tensor qwen_moe_cpu(const at::Tensor& x, const at::Tensor& router_weight,
                        at::Tensor& w13, at::Tensor& w2,
                        const at::Tensor& w13_scale, const at::Tensor& w2_scale,
                        std::vector<int64_t> block_size, int64_t top_k,
                        const std::optional<at::Tensor>& shared_gate_up,
                        const std::optional<at::Tensor>& shared_down,
                        const std::optional<at::Tensor>& shared_gate);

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
    const std::optional<at::Tensor>& checkpoint_slots, at::Tensor& out);

std::tuple<at::Tensor, at::Tensor, at::Tensor> qsa_compress_groups_cpu(
    const at::Tensor& raw_keys, const std::optional<at::Tensor>& raw_positions,
    const at::Tensor& compressor_state_cache,
    const at::Tensor& compressor_state_block_table,
    const at::Tensor& token_to_req, const at::Tensor& query_start_loc,
    const at::Tensor& logical_positions, const at::Tensor& compressed_slots,
    int64_t compress_ratio, const std::optional<at::Tensor>& rope_cache);

// Adapted from sglang: DeepSeek-V4 MoE routing kernels (flat biased top-k and
// hash-routed-layer top-k).
std::tuple<at::Tensor, at::Tensor> biased_topk_cpu(
    at::Tensor& hidden_states, at::Tensor& gating_output,
    at::Tensor& correction_bias, int64_t topk, bool renormalize,
    std::string scoring_func, int64_t num_fused_shared_experts,
    std::optional<double> routed_scaling_factor,
    bool apply_routed_scaling_factor_on_output);

std::tuple<at::Tensor, at::Tensor> hash_topk_cpu(
    at::Tensor& gating_output, at::Tensor& tid2eid, int64_t topk,
    std::string scoring_func, int64_t num_fused_shared_experts,
    int64_t num_experts, double routed_scaling_factor);

// vLLM-native: DeepSeek-V4 sparse indexer Q-side RoPE + FP8 quant kernel
// (fp8 path only; MXFP4 stays on triton-cpu).
void fused_indexer_q_rope_quant_cpu(at::Tensor& positions, at::Tensor& index_q,
                                    at::Tensor& index_q_cos_sin_cache,
                                    at::Tensor& index_q_fp8,
                                    at::Tensor& index_weights,
                                    double index_weights_softmax_scale,
                                    double index_weights_head_scale,
                                    at::Tensor& index_weights_out);

// vLLM-native: inverse GPT-J RoPE for DeepSeek-V4 CPU attention's `_o_proj`
// output de-rotation.
at::Tensor inverse_gptj_rope_o_proj_cpu(at::Tensor& o, at::Tensor& positions,
                                        at::Tensor& cos_sin_cache,
                                        int64_t rope_dim);

// Adapted from sglang: INT4 W4A8 kernels
std::tuple<at::Tensor, at::Tensor, at::Tensor> convert_weight_packed_scale_zp(
    at::Tensor qweight,  // awq: (*, K, N / 8)  ||  gptq: (*, K / 8, N) , int32
    at::Tensor qzeros,   // awq: (*, K / group_size, N / 8) ||  gptq: (*, K /
                         // group_size, N / 8) , int32
    at::Tensor scales,   // awq: (*, K / group_size, N) ||  gptq: (*, K /
                         // group_size, N) , bfloat16
    int64_t quant_method_4bit);

at::Tensor int4_scaled_mm_cpu(at::Tensor& x, at::Tensor& w, at::Tensor& w_zeros,
                              at::Tensor& w_scales,
                              std::optional<at::Tensor> bias);

// Adapted from sglang: GDN
std::tuple<at::Tensor, at::Tensor> chunk_gated_delta_rule_cpu(
    const at::Tensor& query, const at::Tensor& key, const at::Tensor& value,
    const at::Tensor& g, const at::Tensor& beta,
    const at::Tensor& initial_state, bool output_final_state,
    const at::Tensor& cu_seqlens, bool head_first, bool use_qk_l2norm_in_kernel,
    const at::Tensor& initial_state_indices, double eps,
    const std::optional<at::Tensor>& checkpoint_offsets,
    const std::optional<at::Tensor>& checkpoint_slots);

at::Tensor fused_sigmoid_gating_delta_rule_update_cpu(
    const at::Tensor& A_log, const at::Tensor& dt_bias, const at::Tensor& q,
    const at::Tensor& k, const at::Tensor& v, const at::Tensor& a,
    const at::Tensor& b, at::Tensor& initial_state_source,
    const at::Tensor& initial_state_indices, const at::Tensor& cu_seqlens,
    bool use_qk_l2norm_in_kernel, double softplus_beta = 1.0,
    double softplus_threshold = 20.0);

at::Tensor fused_sigmoid_gating_delta_rule_update_spec_cpu(
    const at::Tensor& A_log, const at::Tensor& dt_bias, const at::Tensor& q,
    const at::Tensor& k, const at::Tensor& v, const at::Tensor& a,
    const at::Tensor& b, at::Tensor& initial_state_source,
    const at::Tensor& spec_state_indices, const at::Tensor& num_accepted_tokens,
    const at::Tensor& cu_seqlens, bool use_qk_l2norm_in_kernel,
    double softplus_beta = 1.0, double softplus_threshold = 20.0);

std::tuple<at::Tensor, at::Tensor> fused_gdn_gating_cpu(
    const at::Tensor& A_log, const at::Tensor& a, const at::Tensor& b,
    const at::Tensor& dt_bias);

void mamba_chunk_scan_fwd_ssd_cpu(
    at::Tensor& out, const at::Tensor& x, const at::Tensor& dt,
    const at::Tensor& A, const at::Tensor& B, const at::Tensor& C,
    const std::optional<at::Tensor>& D,
    const std::optional<at::Tensor>& dt_bias,
    const std::optional<at::Tensor>& initial_states,
    const at::Tensor& cu_seqlens, const at::Tensor& cu_chunk_seqlens,
    int64_t chunk_size, const std::optional<at::Tensor>& chunk_states,
    at::Tensor& final_states, const at::Tensor& final_state_indices,
    bool dt_softplus, double dt_min, double dt_max);

// Adapted from sglang: casual_conv1d kernels
at::Tensor causal_conv1d_weight_pack(const at::Tensor& weight);

at::Tensor causal_conv1d_fwd_cpu(
    const at::Tensor& x, const at::Tensor& weight,
    const std::optional<at::Tensor>& bias,
    const std::optional<at::Tensor>& conv_states,
    const std::optional<at::Tensor>& query_start_loc,
    const std::optional<at::Tensor>& cache_indices,
    const std::optional<at::Tensor>& has_initial_state, bool silu_activation,
    int64_t pad_slot_id, bool is_weight_packed);

at::Tensor causal_conv1d_update_cpu(
    const at::Tensor& x, const at::Tensor& conv_states,
    const at::Tensor& weight, const std::optional<at::Tensor>& bias,
    bool silu_activation, const std::optional<at::Tensor>& num_accepted_tokens,
    const std::optional<at::Tensor>& conv_state_indices, int64_t pad_slot_id,
    bool is_weight_packed);

void activation_lut_bf16(torch::Tensor& out, torch::Tensor& input,
                         const std::string& activation);

bool cpu_attn_has_isa(const std::string& isa);
bool cpu_has_amx_fp8();

torch::Tensor get_scheduler_metadata(
    const int64_t num_req, const int64_t num_heads_q,
    const int64_t num_heads_kv, const int64_t head_dim,
    const int64_t head_dim_v, const torch::Tensor& seq_lens,
    at::ScalarType dtype, const torch::Tensor& query_start_loc,
    const bool casual, const int64_t window_size, const std::string& isa_hint,
    const bool enable_kv_split,
    const std::optional<torch::Tensor>& dynamic_causal,
    const std::string& kv_cache_dtype);

void cpu_attn_reshape_and_cache(const torch::Tensor& key,
                                const torch::Tensor& value,
                                torch::Tensor& key_cache,
                                torch::Tensor& value_cache,
                                const torch::Tensor& slot_mapping,
                                const std::string& isa, const double k_scale,
                                const double v_scale,
                                const std::string& kv_cache_dtype);

void cpu_attention_with_kv_cache(
    const torch::Tensor& query, const torch::Tensor& key_cache,
    const torch::Tensor& value_cache, torch::Tensor& output,
    const torch::Tensor& query_start_loc, const torch::Tensor& seq_lens,
    const double scale, const bool causal,
    const std::optional<torch::Tensor>& alibi_slopes,
    const int64_t sliding_window_left, const torch::Tensor& block_table,
    const double softcap, const torch::Tensor& scheduler_metadata,
    const std::optional<torch::Tensor>& s_aux,
    const std::optional<torch::Tensor>& dynamic_causal, const double k_scale,
    const double v_scale, const std::string& kv_cache_dtype);

// Note: just for avoiding importing errors
void placeholder_op() { TORCH_CHECK(false, "Unimplemented"); }

void cpu_gemm_wna16(const torch::Tensor& input, const torch::Tensor& q_weight,
                    torch::Tensor& output, const torch::Tensor& scales,
                    const std::optional<torch::Tensor>& zeros,
                    const std::optional<torch::Tensor>& bias,
                    const int64_t pack_factor, const std::string& isa_hint);

void prepack_moe_weight(const torch::Tensor& weight,
                        torch::Tensor& packed_weight, const std::string& isa);

void cpu_fused_moe(torch::Tensor& output, const torch::Tensor& input,
                   const torch::Tensor& w13, const torch::Tensor& w2,
                   const std::optional<torch::Tensor>& w13_bias,
                   const std::optional<torch::Tensor>& w2_bias,
                   const torch::Tensor& topk_weights,
                   const torch::Tensor& topk_id, const bool skip_weighted,
                   const std::string& act, const std::string& isa);

void prepack_moe_weight_int8(const torch::Tensor& weight,
                             torch::Tensor& packed_weight,
                             const std::string& isa);

void cpu_fused_moe_int8(torch::Tensor& output, const torch::Tensor& input,
                        const torch::Tensor& w13, const torch::Tensor& w2,
                        const torch::Tensor& w13_scale,
                        const torch::Tensor& w2_scale,
                        const std::optional<torch::Tensor>& w13_bias,
                        const std::optional<torch::Tensor>& w2_bias,
                        const torch::Tensor& topk_weights,
                        const torch::Tensor& topk_id, const bool skip_weighted,
                        const std::string& act, const std::string& isa);

void compute_slot_mapping_kernel_impl(const torch::Tensor query_start_loc,
                                      const torch::Tensor positions,
                                      const torch::Tensor block_table,
                                      torch::Tensor slot_mapping,
                                      const int64_t block_size);

at::Tensor causal_conv1d_update_cpu_impl(
    at::Tensor& x, at::Tensor& conv_state, const at::Tensor& weight,
    const c10::optional<at::Tensor>& bias,
    const c10::optional<std::string>& activation,
    const c10::optional<at::Tensor>& conv_state_indices,
    const c10::optional<at::Tensor>& query_start_loc, int64_t pad_slot_id);

void selective_state_update_cpu_impl(
    at::Tensor& state, const at::Tensor& x, const at::Tensor& dt,
    const at::Tensor& A, const at::Tensor& B, const at::Tensor& C,
    const c10::optional<at::Tensor>& D, const c10::optional<at::Tensor>& z,
    const c10::optional<at::Tensor>& dt_bias, bool dt_softplus,
    const c10::optional<at::Tensor>& state_batch_indices,
    const c10::optional<at::Tensor>& dst_state_batch_indices,
    int64_t null_block_id, at::Tensor& out,
    const c10::optional<at::Tensor>& num_accepted_tokens,
    const c10::optional<at::Tensor>& cu_seqlens);

void mamba_chunk_scan_fwd_cpu_impl(
    at::Tensor& out, at::Tensor& final_states, const at::Tensor& x,
    const at::Tensor& dt, const at::Tensor& A, const at::Tensor& B,
    const at::Tensor& C, const c10::optional<at::Tensor>& D,
    const c10::optional<at::Tensor>& z, const at::Tensor& cu_seqlens,
    const c10::optional<at::Tensor>& chunk_states,
    const c10::optional<at::Tensor>& cu_chunk_seqlens);

torch::Tensor fused_gumbel_argmax(const torch::Tensor& logits,
                                  const torch::Tensor& seeds);

torch::Tensor greedy_argmax(const torch::Tensor& logits);

void static_scaled_fp8_quant(
    torch::Tensor& out, const torch::Tensor& input, const torch::Tensor& scale,
    const std::optional<std::vector<int64_t>>& group_shape);
void dynamic_per_token_scaled_fp8_quant(
    torch::Tensor& out, const torch::Tensor& input, torch::Tensor& scale,
    const std::optional<torch::Tensor>& scale_ub);

torch::Tensor gumbel_sample_cpu(const torch::Tensor& logits,
                                const torch::Tensor& expanded_idx_mapping,
                                const torch::Tensor& temperature,
                                const torch::Tensor& seeds,
                                const torch::Tensor& positions,
                                bool apply_temperature, bool is_drafting,
                                bool use_fp64);

void apply_logit_bias_cpu(
    torch::Tensor& logits, const torch::Tensor& expanded_idx_mapping,
    const torch::Tensor& positions, const torch::Tensor& num_allowed_token_ids,
    const torch::Tensor& allowed_token_ids, const torch::Tensor& num_logit_bias,
    const torch::Tensor& logit_bias_token_ids, const torch::Tensor& logit_bias,
    const torch::Tensor& min_lens, const torch::Tensor& num_stop_token_ids,
    const torch::Tensor& restore_when_all_masked,
    const torch::Tensor& stop_token_ids, bool check_all_masked_rows);

void ultraquant_store(const torch::Tensor& key, const torch::Tensor& value,
                      torch::Tensor& kv_cache,
                      const torch::Tensor& slot_mapping,
                      const torch::Tensor& rotation, const double constant_c);

void ultraquant_dequant(const torch::Tensor& kv_cache,
                        const torch::Tensor& block_ids, torch::Tensor& key_out,
                        torch::Tensor& value_out);

void ultraquant_decode_attention(const torch::Tensor& query,
                                 const torch::Tensor& kv_cache,
                                 const torch::Tensor& block_table,
                                 const torch::Tensor& seq_lens,
                                 torch::Tensor& out, const double scale,
                                 const std::optional<torch::Tensor>& sinks,
                                 const bool enable_kv_split);

void init_cpu_memory_env(std::vector<int64_t> node_ids);

#if !defined(__x86_64__) && !defined(_M_X64)
void cpu_topp_sampling(torch::Tensor& logits, const torch::Tensor& p);
void cpu_topk_sampling(torch::Tensor& logits, const torch::Tensor& k);
void cpu_topk_topp_sampling(torch::Tensor& logits, const torch::Tensor& k,
                            const torch::Tensor& p);
#endif

#if defined(__AVX512F__) || defined(__AVX2__)
void cpu_topk_topp_exact(torch::Tensor& logits,
                         const std::optional<torch::Tensor>& k,
                         const std::optional<torch::Tensor>& p);
#endif

namespace cpu_utils {
// Kernels used only by standalone CPU MRV2.
#ifdef VLLM_STANDALONE_CPU_MRV2
void gather_block_table_cpu(const torch::Tensor& block_table,
                            torch::Tensor& output,
                            const torch::Tensor& idx_mapping,
                            const torch::Tensor& num_blocks,
                            const int64_t num_reqs_padded);
void compute_slot_mapping_cpu(
    const torch::Tensor& block_table, torch::Tensor& slot_mapping,
    const torch::Tensor& idx_mapping, const torch::Tensor& query_start_loc,
    const torch::Tensor& positions, const int64_t block_size,
    const bool mapping_enabled, const int64_t pad_slot_id);
void prepare_prefill_inputs_cpu(torch::Tensor& input_ids,
                                torch::Tensor& next_prefill_tokens,
                                const torch::Tensor& idx_mapping,
                                const torch::Tensor& query_start_loc,
                                const torch::Tensor& all_token_ids,
                                const torch::Tensor& prefill_len,
                                const torch::Tensor& num_computed_tokens);
torch::Tensor get_prompt_logprobs_token_ids_cpu(
    int64_t num_tokens, const torch::Tensor& query_start_loc,
    const torch::Tensor& idx_mapping, const torch::Tensor& num_computed_tokens,
    const torch::Tensor& all_token_ids);
void prepare_pos_seq_lens_cpu(const torch::Tensor& idx_mapping,
                              const torch::Tensor& query_start_loc,
                              const torch::Tensor& num_computed_tokens,
                              torch::Tensor& pos, torch::Tensor& seq_lens);
void prepare_mrope_positions_cpu(torch::Tensor& positions,
                                 const torch::Tensor& prefill_positions,
                                 const torch::Tensor& prefill_delta,
                                 const torch::Tensor& idx_mapping,
                                 const torch::Tensor& query_start_loc,
                                 const torch::Tensor& prefill_lens,
                                 const torch::Tensor& num_computed_tokens);
torch::Tensor combine_sampled_and_draft_tokens_cpu(
    torch::Tensor& input_ids, const torch::Tensor& idx_mapping,
    const torch::Tensor& last_sampled_tokens,
    const torch::Tensor& query_start_loc, const torch::Tensor& seq_lens,
    const torch::Tensor& prefill_len, const torch::Tensor& draft_tokens,
    const torch::Tensor& cu_num_logits, const int64_t num_logits,
    const int64_t num_new_sampled_tokens);
void post_update_cpu(const torch::Tensor& idx_mapping,
                     torch::Tensor& num_computed_tokens,
                     torch::Tensor& last_sampled_tokens,
                     const c10::optional<torch::Tensor>& output_bin_counts,
                     const torch::Tensor& sampled_tokens,
                     const torch::Tensor& num_sampled,
                     const torch::Tensor& num_rejected,
                     const c10::optional<torch::Tensor>& query_start_loc,
                     torch::Tensor& all_token_ids, torch::Tensor& total_len);
#endif
void eagle_prepare_inputs_padded_kernel_impl(
    const torch::Tensor& cu_num_draft_tokens,
    const torch::Tensor& valid_sampled_tokens_count,
    const torch::Tensor& query_start_loc_gpu,
    torch::Tensor& token_indices_to_sample,
    torch::Tensor& num_rejected_tokens_gpu, const int64_t num_reqs);
void eagle_prepare_next_token_padded_kernel_impl(
    const torch::Tensor& sampled_token_ids,
    const torch::Tensor& discard_request_mask,
    const torch::Tensor& backup_next_token_ids, torch::Tensor& next_token_ids,
    torch::Tensor& valid_sampled_tokens_count, const int64_t vocab_size,
    const int64_t num_sampled_tokens_per_req, const int64_t num_reqs);
void eagle_step_slot_mapping_metadata_kernel_impl(
    const torch::Tensor& positions, const torch::Tensor& block_table,
    torch::Tensor& seq_lens, torch::Tensor& out_clamped_positions,
    torch::Tensor& out_slot_mapping, const int64_t block_size,
    const int64_t max_model_len, const int64_t PAD_ID);
void copy_and_expand_eagle_inputs_kernel_impl(
    const torch::Tensor& target_token_ids,
    const torch::Tensor& target_positions, const torch::Tensor& next_token_ids,
    torch::Tensor& out_input_ids, torch::Tensor& out_positions,
    torch::Tensor& out_is_rejected_token_mask,
    torch::Tensor& out_is_masked_token_mask,
    torch::Tensor& out_new_token_indices,
    torch::Tensor& out_hidden_state_mapping,
    const torch::Tensor& query_start_loc, const torch::Tensor& query_end_loc,
    const int64_t padding_token_id, const int64_t parallel_drafting_token_id,
    const int64_t total_input_tokens,
    const int64_t num_padding_slots_per_request, const bool shift_input_ids);
void copy_and_expand_dflash_inputs_kernel_impl(
    const torch::Tensor& next_token_ids, const torch::Tensor& target_positions,
    torch::Tensor& out_input_ids, torch::Tensor& out_context_positions,
    torch::Tensor& out_query_positions, torch::Tensor& out_context_slot_mapping,
    torch::Tensor& out_query_slot_mapping, torch::Tensor& out_token_indices,
    const torch::Tensor& block_table, const torch::Tensor& query_start_loc,
    const std::optional<torch::Tensor>& num_rejected_tokens,
    const int64_t parallel_drafting_token_id, const int64_t block_size,
    const int64_t num_query_per_req, const int64_t num_speculative_tokens,
    const int64_t total_input_tokens, const bool has_num_rejected);
void rejection_greedy_sample_kernel_impl(
    torch::Tensor& output_token_ids, const torch::Tensor& cu_num_draft_tokens,
    const torch::Tensor& draft_token_ids, const torch::Tensor& target_argmax,
    const torch::Tensor& bonus_token_ids,
    const std::optional<torch::Tensor>& is_greedy, const int64_t max_spec_len);
void rejection_random_sample_kernel_impl(
    torch::Tensor& output_token_ids, const torch::Tensor& cu_num_draft_tokens,
    const torch::Tensor& draft_token_ids,
    const std::optional<torch::Tensor>& draft_probs,
    const torch::Tensor& target_probs, const torch::Tensor& bonus_token_ids,
    const torch::Tensor& recovered_token_ids,
    const torch::Tensor& uniform_probs,
    const std::optional<torch::Tensor>& is_greedy, const int64_t max_spec_len,
    const int64_t vocab_size, const bool no_draft_probs);
void expand_kernel_impl(torch::Tensor& output, const torch::Tensor& input,
                        const torch::Tensor& cu_num_tokens,
                        const int64_t replace_from, const int64_t replace_to);
void sample_recovered_tokens_kernel_impl(
    torch::Tensor& output_token_ids, const torch::Tensor& cu_num_draft_tokens,
    const torch::Tensor& draft_token_ids,
    const std::optional<torch::Tensor>& draft_probs,
    const torch::Tensor& target_probs, const torch::Tensor& inv_q,
    const int64_t vocab_size, const bool no_draft_probs);
}  // namespace cpu_utils

TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, ops) {
  // vLLM custom ops

  ops.def(
      "dynamic_4bit_int_moe("
      "Tensor x, Tensor topk_ids, Tensor topk_weights,"
      "Tensor w13_packed, Tensor w2_packed,"
      "int hidden_size, int intermediate_size,"
      "int group_size, bool apply_router_weight_on_input, int activation_kind"
      ") -> Tensor");

  ops.impl("dynamic_4bit_int_moe", torch::kCPU, &dynamic_4bit_int_moe_cpu);

  // Activation ops

  // Activation function used in SwiGLU.
  ops.def("silu_and_mul(Tensor! out, Tensor input) -> ()");
  ops.impl("silu_and_mul", torch::kCPU, &silu_and_mul);

  // Activation function used in GeGLU with `none` approximation.
  ops.def("gelu_and_mul(Tensor! out, Tensor input) -> ()");
  ops.impl("gelu_and_mul", torch::kCPU, &gelu_and_mul);

  // Activation function used in GeGLU with `tanh` approximation.
  ops.def("gelu_tanh_and_mul(Tensor! out, Tensor input) -> ()");
  ops.impl("gelu_tanh_and_mul", torch::kCPU, &gelu_tanh_and_mul);

  // GELU tanh implementation.
  ops.def("gelu_tanh(Tensor! out, Tensor input) -> ()");
  ops.impl("gelu_tanh", torch::kCPU, &gelu_tanh);

  // GELU implementation used in GPT-2.
  ops.def("gelu_new(Tensor! out, Tensor input) -> ()");
  ops.impl("gelu_new", torch::kCPU, &gelu_new);

  // Approximate GELU implementation.
  ops.def("gelu_fast(Tensor! out, Tensor input) -> ()");
  ops.impl("gelu_fast", torch::kCPU, &gelu_fast);

  // Quick GELU implementation.
  ops.def("gelu_quick(Tensor! out, Tensor input) -> ()");
  ops.impl("gelu_quick", torch::kCPU, &gelu_quick);

#if (defined(__aarch64__) && !defined(__APPLE__))

  ops.def(
      "activation_lut_bf16(Tensor! out, Tensor input, str activation)"
      " -> ()");
  ops.impl("activation_lut_bf16", torch::kCPU, &activation_lut_bf16);

#endif  // (defined(__aarch64__) && !defined(__APPLE__))

#if (defined(__aarch64__) && defined(ARM_BF16_SUPPORT) && \
     !defined(__APPLE__)) ||                              \
    (defined(__AVX512BF16__) && defined(__AVX512F__) &&   \
     defined(__AVX512VNNI__))

  // Adapted from sglang: casual_conv1d kernels
  ops.def("causal_conv1d_weight_pack(Tensor weight) -> Tensor");
  ops.impl("causal_conv1d_weight_pack", torch::kCPU,
           &causal_conv1d_weight_pack);

  ops.def(
      "causal_conv1d_fwd_cpu(Tensor x, Tensor weight, Tensor? bias, Tensor? "
      "conv_states, Tensor? query_start_loc,"
      "Tensor? cache_indices, Tensor? has_initial_state, bool silu_activation, "
      "int pad_slot_id, bool is_weight_packed) -> "
      "Tensor");
  ops.impl("causal_conv1d_fwd_cpu", torch::kCPU, &causal_conv1d_fwd_cpu);

  ops.def(
      "causal_conv1d_update_cpu(Tensor x, Tensor(a!) conv_states, Tensor "
      "weight, Tensor? bias, bool silu_activation,"
      "Tensor? num_accepted_tokens, Tensor? conv_state_indices, int "
      "pad_slot_id, "
      "bool is_weight_packed) -> Tensor");
  ops.impl("causal_conv1d_update_cpu", torch::kCPU, &causal_conv1d_update_cpu);
#endif

#if defined(__AVX512BF16__) && defined(__AVX512F__) && defined(__AMX_BF16__)
  // Chunked Mamba2 SSD prefill on AMX
  ops.def(
      "mamba_chunk_scan_fwd_ssd_cpu(Tensor(a0!) out, Tensor x, Tensor dt, "
      "Tensor A, Tensor B, Tensor C, Tensor? D, Tensor? dt_bias, "
      "Tensor? initial_states, Tensor cu_seqlens, Tensor cu_chunk_seqlens, "
      "int chunk_size, Tensor(a1!)? chunk_states, Tensor(a2!) final_states, "
      "Tensor final_state_indices, bool dt_softplus, float dt_min, "
      "float dt_max) -> ()");
  ops.impl("mamba_chunk_scan_fwd_ssd_cpu", torch::kCPU,
           &mamba_chunk_scan_fwd_ssd_cpu);
#endif

  // Layernorm
  // Apply Root Mean Square (RMS) Normalization to the input tensor.
  ops.def(
      "rms_norm(Tensor! out, Tensor input, Tensor? weight, float epsilon) -> "
      "()");
  ops.impl("rms_norm", torch::kCPU, &rms_norm);

  // In-place fused Add and RMS Normalization.
  ops.def(
      "fused_add_rms_norm(Tensor! input, Tensor! residual, Tensor? weight, "
      "float epsilon) -> ()");
  ops.impl("fused_add_rms_norm", torch::kCPU, &fused_add_rms_norm);

  // UltraQuant 4-bit KV cache
  // Pack rotated K and raw V into FP4 E2M1 codes with UE8M0 group-of-32
  // scales, in the slot layout of v1/attention/ops/ultraquant/format.py.
  ops.def(
      "ultraquant_store(Tensor key, Tensor value, Tensor(a2!) kv_cache, "
      "Tensor slot_mapping, Tensor rotation, float constant_c) -> ()");
  ops.impl("ultraquant_store", torch::kCPU, &ultraquant_store);

  // One request's cached K/V back to bf16, K left in the rotated basis.
  ops.def(
      "ultraquant_dequant(Tensor kv_cache, Tensor block_ids, "
      "Tensor(a2!) key_out, Tensor(a3!) value_out) -> ()");
  ops.impl("ultraquant_dequant", torch::kCPU, &ultraquant_dequant);

  // Decode attention over the UltraQuant slots. The kernel gives the raw query
  // the K rotation and the FP8 E4M3 rounding, as the reference launcher does.
  ops.def(
      "ultraquant_decode_attention(Tensor query, Tensor kv_cache, "
      "Tensor block_table, Tensor seq_lens, Tensor(a4!) out, float scale, "
      "Tensor? sinks, bool enable_kv_split) -> ()");
  ops.impl("ultraquant_decode_attention", torch::kCPU,
           &ultraquant_decode_attention);

  // Rotary embedding
  // Apply GPT-NeoX or GPT-J style rotary embedding to query and key.
  ops.def(
      "rotary_embedding(Tensor positions, Tensor! query,"
      "                 Tensor!? key, int head_size,"
      "                 Tensor cos_sin_cache, bool is_neox, int "
      "rope_dim_offset=0, bool inverse=False) -> ()");
  ops.impl("rotary_embedding", torch::kCPU, &rotary_embedding);

  // Quantization
#if defined(__AVX512F__) || defined(__AVX2__) ||                               \
    (defined(__aarch64__) && !defined(__APPLE__)) || defined(__powerpc64__) || \
    defined(__riscv_v) || defined(__s390x__)
  // Helper function to release oneDNN handlers
  ops.def("release_dnnl_matmul_handler(int handler) -> ()",
          &release_dnnl_matmul_handler);

  // Create oneDNN GEMM handler
  ops.def(
      "create_onednn_mm_handler(Tensor b, int "
      "primitive_cache_size) -> int",
      &create_onednn_mm_handler);

  // oneDNN GEMM
  ops.def(
      "onednn_mm(Tensor! c, Tensor a, Tensor? bias, "
      "Tensor handler_tensor) -> ()");
  ops.impl("onednn_mm", torch::kCPU, &onednn_mm);

  // Check if oneDNN was built with ACL backend
  ops.def("is_onednn_acl_supported() -> bool", &is_onednn_acl_supported);

  // Create oneDNN W8A8 handler
  ops.def(
      "create_onednn_scaled_mm_handler(Tensor b, Tensor b_scales, ScalarType "
      "output_type, bool dynamic_act_quant, bool use_azp, int "
      "primitive_cache_size) -> int",
      &create_onednn_scaled_mm_handler);

  // oneDNN scaled_mm for W8A8 with static per-tensor activation quantization
  ops.def(
      "onednn_scaled_mm(Tensor! c, Tensor a, Tensor a_scales, Tensor? azp, "
      "Tensor? azp_adj, Tensor? bias, Tensor handler_tensor) -> ()");
  ops.impl("onednn_scaled_mm", torch::kCPU, &onednn_scaled_mm);

  // Compute int8 quantized tensor for given scaling factor.
  ops.def(
      "static_scaled_int8_quant(Tensor! out, Tensor input, Tensor scale,"
      "Tensor? azp) -> ()");
  ops.impl("static_scaled_int8_quant", torch::kCPU, &static_scaled_int8_quant);

  // Compute int8 quantized tensor and scaling factor
  ops.def(
      "dynamic_scaled_int8_quant(Tensor! out, Tensor input, Tensor! scale, "
      "Tensor!? azp) -> ()");
  ops.impl("dynamic_scaled_int8_quant", torch::kCPU,
           &dynamic_scaled_int8_quant);
#endif

// SHM CCL
#if defined(__AVX512F__) || (defined(__aarch64__) && !defined(__APPLE__)) || \
    defined(__powerpc64__)
  ops.def(
      "init_shm_manager(str name, int group_size, int rank, int thread_num) -> "
      "int",
      &init_shm_manager);
  ops.def("join_shm_manager(int handle, str name) -> str", &join_shm_manager);
  ops.def("shm_allreduce(int handle, Tensor! data) -> ()");
  ops.impl("shm_allreduce", torch::kCPU, &shm_allreduce);
  ops.def(
      "shm_gather(int handle, Tensor data, Tensor[](a!)? outputs, int dst) -> "
      "()");
  ops.impl("shm_gather", torch::kCPU, &shm_gather);
  ops.def(
      "shm_all_gather(int handle, Tensor data, Tensor! output) -> "
      "()");
  ops.impl("shm_all_gather", torch::kCPU, &shm_all_gather);
  ops.def(
      "shm_send_tensor_list(int handle, Tensor[](a) tensor_list, int dst) -> "
      "()");
  ops.impl("shm_send_tensor_list", torch::kCPU, &shm_send_tensor_list);
  ops.def("shm_recv_tensor_list(int handle, int src) -> Tensor[](a)",
          &shm_recv_tensor_list);
#endif  // #if defined(__AVX512F__) || defined(__aarch64__)

  // sgl-kernels
#if defined(__AVX512BF16__) && defined(__AVX512F__) && defined(__AVX512VNNI__)
  ops.def(
      "weight_packed_linear(Tensor(a0!) out, Tensor(a1) mat1, Tensor(a2) mat2, "
      "Tensor(a3)? "
      "bias, bool is_vnni) -> ()");
  ops.impl("weight_packed_linear", torch::kCPU, &weight_packed_linear);
  ops.def("convert_weight_packed(Tensor! weight) -> Tensor");
  ops.impl("convert_weight_packed", torch::kCPU, &convert_weight_packed);
  ops.def("convert_scale_packed(Tensor! scale) -> Tensor");
  ops.impl("convert_scale_packed", torch::kCPU, &convert_scale_packed);
  ops.def(
      "fused_experts_cpu(Tensor(a0!) out, Tensor hidden_states, Tensor w1, "
      "Tensor w2, Tensor topk_weights, Tensor topk_ids, "
      "int moe_comp_method, Tensor? w1_scale, Tensor? w2_scale, "
      "Tensor? w1_zero, Tensor? w2_zero, Tensor? a1_scale, int[]? block_size, "
      "Tensor? w1_bias, Tensor? w2_bias, float? alpha, float? limit, "
      "bool is_vnni, int act_method) -> "
      "()");
  ops.impl("fused_experts_cpu", torch::kCPU, &fused_experts_cpu);
  ops.def(
      "int8_scaled_mm_with_quant(Tensor mat1, Tensor mat2, Tensor scales2, "
      "Tensor? bias, ScalarType out_dtype, bool is_vnni) -> Tensor");
  ops.impl("int8_scaled_mm_with_quant", torch::kCPU,
           &int8_scaled_mm_with_quant);

  // Adapted from sglang: FP8 W8A16 kernel
  ops.def(
      "fp8_scaled_mm_cpu(Tensor(a0!) mat1, Tensor(a1!) mat2, Tensor(a2!) "
      "scales2, SymInt[] block_size, Tensor? bias, ScalarType out_dtype, "
      "bool is_vnni) -> Tensor");
  ops.impl("fp8_scaled_mm_cpu", torch::kCPU, &fp8_scaled_mm_cpu);

  // Adapted from sglang: MXFP4 W4A16 kernel
  ops.def(
      "mxfp4_scaled_mm_cpu(Tensor mat1, Tensor mat2, Tensor scales2, "
      "Tensor? bias, bool is_vnni) -> Tensor");
  ops.impl("mxfp4_scaled_mm_cpu", torch::kCPU, &mxfp4_scaled_mm_cpu);

  // Adapted from sglang: FP8 W8A8 kernels
  ops.def(
      "float8_linear_prepack_cpu(Tensor weight, Tensor scales) -> (Tensor, "
      "Tensor)");
  ops.impl("float8_linear_prepack_cpu", torch::kCPU,
           &float8_linear_prepack_impl);
  ops.def(
      "fp8_scaled_mm_with_quant(Tensor act, Tensor? act_scales, bool "
      "channelwise, "
      "Tensor weight, Tensor weight_scales, Tensor? bias, ScalarType "
      "output_dtype) -> Tensor");
  ops.impl("fp8_scaled_mm_with_quant", torch::kCPU, &fp8_scaled_mm_with_quant);
  ops.def(
      "quantize_fp8e4m3_vec(Tensor input, bool channelwise, Tensor? scale_opt) "
      "-> (Tensor, Tensor)");
  ops.impl("quantize_fp8e4m3_vec", torch::kCPU, &quantize_fp8e4m3_vec);

  // Adapted from sglang: MLA CPU kernels (AMX-only, DeepSeek V2/V3/R1)
  ops.def(
      "decode_attention_cpu(Tensor query, Tensor k_buffer, Tensor v_buffer, "
      "Tensor(a!) output, Tensor? key, Tensor? value, Tensor? loc, Tensor "
      "attn_logits, Tensor req_to_token, Tensor req_pool_indices, Tensor "
      "seq_lens, float sm_scale, float logit_cap, bool is_cross_attn, int "
      "sliding_window_size, Tensor? encoder_lens, Tensor? sinks) -> ()");
  ops.impl("decode_attention_cpu", torch::kCPU, &decode_attention_cpu);

  ops.def(
      "extend_attention_cpu(Tensor q_extend, Tensor? k_extend, Tensor? "
      "v_extend, Tensor(a!) o_extend, Tensor k_buffer, Tensor v_buffer, "
      "Tensor req_to_token, Tensor req_pool_indices, Tensor seq_lens, Tensor "
      "extend_seq_lens, Tensor extend_start_loc, int max_len_extend, float "
      "sm_scale, float logit_cap, bool is_cross_attn, int "
      "sliding_window_size, Tensor? encoder_lens, Tensor? sinks, Tensor? "
      "tree_mask=None) -> ()");
  ops.impl("extend_attention_cpu", torch::kCPU, &extend_attention_cpu);

  ops.def(
      "bmm_cpu(Tensor(a!) out, Tensor mat1, Tensor mat2, bool is_vnni, "
      "Tensor? scale) -> ()");
  ops.impl("bmm_cpu", torch::kCPU, &bmm_cpu);

  ops.def(
      "concat_and_cache_mla_cpu(Tensor kv_c_normed, Tensor k_pe, "
      "Tensor(a!) kv_cache, Tensor slot_mapping) -> ()");
  ops.impl("concat_and_cache_mla_cpu", torch::kCPU, &concat_and_cache_mla_cpu);

  // Adapted from sglang: DeepSeek-V4 mHC gating kernels
  ops.def(
      "hc_pre_fused_cpu(Tensor x, Tensor hc_fn, Tensor hc_scale, "
      "Tensor hc_base, int hc_mult, int sinkhorn_iters, float rms_eps, "
      "float hc_eps) -> (Tensor, Tensor, Tensor)");
  ops.impl("hc_pre_fused_cpu", torch::kCPU, &hc_pre_fused_cpu);

  ops.def(
      "hc_post_fused_cpu(Tensor x, Tensor residual, Tensor post, "
      "Tensor comb) -> Tensor");
  ops.impl("hc_post_fused_cpu", torch::kCPU, &hc_post_fused_cpu);

  ops.def(
      "hc_head_fused_cpu(Tensor x, Tensor hc_fn, Tensor "
      "hc_scale, Tensor hc_base, float hc_eps, float norm_eps) -> "
      "Tensor");
  ops.impl("hc_head_fused_cpu", torch::kCPU, &hc_head_fused_cpu);

  // Adapted from sglang: DeepSeek-V4 fp8_ds_mla cache-write kernel
  ops.def(
      "fused_qnorm_rope_kv_insert_cpu(Tensor q, Tensor kv, Tensor positions, "
      "Tensor(a!) swa_kv_cache_2d, Tensor slot_mapping, Tensor "
      "cos_sin_cache, int q_head_padded, float eps, int cache_block_size) "
      "-> Tensor");
  ops.impl("fused_qnorm_rope_kv_insert_cpu", torch::kCPU,
           &fused_qnorm_rope_kv_insert_cpu);

  // vLLM-native: DeepSeek-V4 sparse MQA attention kernel
  ops.def(
      "flash_mla_with_kvcache_cpu(Tensor(a!) out, Tensor q, Tensor "
      "window_cache_2d, Tensor window_slots, int window_block_size, Tensor "
      "compressed_cache_2d, Tensor compressed_slots, int "
      "compressed_block_size, Tensor attn_sink, float scale) -> ()");
  ops.impl("flash_mla_with_kvcache_cpu", torch::kCPU,
           &flash_mla_with_kvcache_cpu);

  // Adapted from sglang: DeepSeek-V4 compressor kernels
  ops.def(
      "save_partial_states_cpu(Tensor kv, Tensor score, Tensor ape, "
      "Tensor positions, Tensor(a!) state_cache, Tensor slot_mapping) "
      "-> ()");
  ops.impl("save_partial_states_cpu", torch::kCPU, &save_partial_states_cpu);

  ops.def(
      "compress_norm_rope_store_cpu(Tensor state_cache, Tensor "
      "gather_slots, Tensor positions, Tensor kv_slot_mapping, Tensor "
      "rms_norm_weight, float rms_norm_eps, Tensor cos_sin_cache, "
      "Tensor(a!) kv_cache_2d, int kv_cache_block_size, int compress_ratio) "
      "-> ()");
  ops.impl("compress_norm_rope_store_cpu", torch::kCPU,
           &compress_norm_rope_store_cpu);

  ops.def(
      "compress_norm_rope_store_indexer_cpu(Tensor state_cache, Tensor "
      "gather_slots, Tensor positions, Tensor kv_slot_mapping, Tensor "
      "rms_norm_weight, float rms_norm_eps, Tensor cos_sin_cache, "
      "Tensor(a!) kv_cache_2d, int kv_cache_block_size, int compress_ratio) "
      "-> ()");
  ops.impl("compress_norm_rope_store_indexer_cpu", torch::kCPU,
           &compress_norm_rope_store_indexer_cpu);

  // Adapted from sglang: sparse indexer paged MQA-logits + top-k kernels
  ops.def(
      "paged_mqa_logits_cpu(Tensor q, Tensor kvcache, Tensor? weight, "
      "Tensor seq_lens, Tensor page_table, int block_size, int max_seq_len, "
      "bool has_k_scale=True, float score_scale=1.0, Tensor? "
      "token_to_req=None) -> Tensor");
  ops.impl("paged_mqa_logits_cpu", torch::kCPU, &paged_mqa_logits_cpu);

  ops.def(
      "topk_transform_512_cpu(Tensor scores, Tensor seq_lens, Tensor? "
      "page_tables, Tensor(a!)? out_page_indices, int page_size, Tensor(b!)? "
      "out_raw_indices) -> ()");
  ops.impl("topk_transform_512_cpu", torch::kCPU, &topk_transform_512_cpu);

  ops.def(
      "qsa_sparse_attention_cpu(Tensor query, Tensor key_cache, Tensor "
      "value_cache, Tensor block_indices, Tensor block_table, Tensor "
      "token_to_req, Tensor query_positions, Tensor seq_lens, int "
      "compress_ratio, float scale, Tensor(a!) output) -> ()");
  ops.impl("qsa_sparse_attention_cpu", torch::kCPU, &qsa_sparse_attention_cpu);

  ops.def(
      "qsa_store_cache_rows_cpu(Tensor(a!) cache, Tensor slot_mapping, "
      "Tensor rows) -> ()");
  ops.impl("qsa_store_cache_rows_cpu", torch::kCPU, &qsa_store_cache_rows_cpu);

  ops.def(
      "hc_gated_residual_mix_cpu(Tensor hidden, Tensor? block_output, "
      "Tensor? injection, Tensor norm_weight, Tensor packed_down_weight, "
      "Tensor packed_up_weight, int hc_count, int lowrank, float eps, "
      "int num_injection) -> "
      "(Tensor, Tensor, Tensor)");
  ops.impl("hc_gated_residual_mix_cpu", torch::kCPU,
           &hc_gated_residual_mix_cpu);

  ops.def(
      "gdn_forward_cpu(Tensor mixed_qkvz, Tensor ba, Tensor(a!) conv_cache, "
      "Tensor conv_weight, Tensor conv_weight_unpacked, Tensor? conv_bias, "
      "Tensor A_log, Tensor dt_bias, Tensor(b!) ssm_cache, Tensor norm_weight, "
      "float eps, bool sigmoid_gate, int num_k_heads, int head_k_dim, "
      "Tensor? spec_token_indices, Tensor? spec_state_indices, "
      "Tensor? num_accepted_tokens, Tensor? spec_query_start_loc, "
      "int num_decodes, Tensor? decode_state_indices, "
      "Tensor? decode_query_start_loc, Tensor? prefill_token_indices, "
      "int prefill_token_start, Tensor? prefill_state_indices, "
      "Tensor? prefill_query_start_loc, Tensor? has_initial_state, "
      "Tensor? checkpoint_offsets, Tensor? checkpoint_slots, Tensor(c!) out) "
      "-> ()");
  ops.impl("gdn_forward_cpu", torch::kCPU, &gdn_forward_cpu);

  ops.def(
      "qwen_moe_cpu(Tensor x, Tensor router_weight, Tensor w13, Tensor w2, "
      "Tensor w13_scale, Tensor w2_scale, int[] block_size, int top_k, "
      "Tensor? shared_gate_up, Tensor? shared_down, Tensor? shared_gate) "
      "-> Tensor");
  ops.impl("qwen_moe_cpu", torch::kCPU, &qwen_moe_cpu);

  ops.def(
      "qsa_compress_groups_cpu(Tensor raw_keys, Tensor? raw_positions, "
      "Tensor compressor_state_cache, Tensor compressor_state_block_table, "
      "Tensor token_to_req, Tensor query_start_loc, Tensor logical_positions, "
      "Tensor compressed_slots, int compress_ratio, Tensor? rope_cache) -> "
      "(Tensor, Tensor, Tensor)");
  ops.impl("qsa_compress_groups_cpu", torch::kCPU, &qsa_compress_groups_cpu);

  ops.def(
      "fused_indexer_q_rope_quant_cpu(Tensor positions, Tensor index_q, "
      "Tensor index_q_cos_sin_cache, Tensor(a!) index_q_fp8, Tensor "
      "index_weights, float index_weights_softmax_scale, float "
      "index_weights_head_scale, Tensor(b!) index_weights_out) -> ()");
  ops.impl("fused_indexer_q_rope_quant_cpu", torch::kCPU,
           &fused_indexer_q_rope_quant_cpu);

  // Adapted from sglang: DeepSeek-V4 MoE routing kernels
  ops.def(
      "biased_topk_cpu(Tensor hidden_states, Tensor gating_output, Tensor "
      "correction_bias, int topk, bool renormalize, str scoring_func, int "
      "num_fused_shared_experts, float? routed_scaling_factor, bool "
      "apply_routed_scaling_factor_on_output) -> (Tensor, Tensor)");
  ops.impl("biased_topk_cpu", torch::kCPU, &biased_topk_cpu);

  ops.def(
      "hash_topk_cpu(Tensor gating_output, Tensor tid2eid, int topk, str "
      "scoring_func, int num_fused_shared_experts, int num_experts, float "
      "routed_scaling_factor) -> (Tensor, Tensor)");
  ops.impl("hash_topk_cpu", torch::kCPU, &hash_topk_cpu);

  // vLLM-native: inverse GPT-J RoPE for _o_proj's output de-rotation
  ops.def(
      "inverse_gptj_rope_o_proj_cpu(Tensor o, Tensor positions, Tensor "
      "cos_sin_cache, int rope_dim) -> Tensor");
  ops.impl("inverse_gptj_rope_o_proj_cpu", torch::kCPU,
           &inverse_gptj_rope_o_proj_cpu);
#endif

#if (defined(__AVX512BF16__) && defined(__AVX512F__) && \
     defined(__AVX512VNNI__)) ||                        \
    defined(__riscv)
  // Adapted from sglang: INT4 W4A8 kernels
  ops.def(
      "convert_weight_packed_scale_zp(Tensor weight, Tensor qzeros, Tensor "
      "scales, int quant_method_4bit) -> (Tensor, "
      "Tensor, Tensor)");
  ops.impl("convert_weight_packed_scale_zp", torch::kCPU,
           &convert_weight_packed_scale_zp);

  ops.def(
      "int4_scaled_mm_cpu(Tensor(a0!) x, Tensor(a1!) w, Tensor(a2!) w_zeros, "
      "Tensor(a3!) w_scales, Tensor? bias) -> Tensor");
  ops.impl("int4_scaled_mm_cpu", torch::kCPU, &int4_scaled_mm_cpu);
#endif

  // Adapted from sglang: GDN kernels
  ops.def(
      "chunk_gated_delta_rule_cpu(Tensor query, Tensor key, Tensor value, "
      "Tensor g, Tensor beta, "
      "Tensor initial_state, bool output_final_state, Tensor cu_seqlens, bool "
      "head_first, "
      "bool use_qk_l2norm_in_kernel, Tensor initial_state_indices, float "
      "eps=1e-5, Tensor? checkpoint_offsets=None, Tensor? "
      "checkpoint_slots=None) "
      "-> (Tensor, Tensor)");
  ops.impl("chunk_gated_delta_rule_cpu", torch::kCPU,
           &chunk_gated_delta_rule_cpu);
  ops.def(
      "fused_sigmoid_gating_delta_rule_update_cpu(Tensor A_log, Tensor "
      "dt_bias, Tensor q, Tensor k, Tensor v, Tensor "
      "a, Tensor b, Tensor(a!) initial_state_source, Tensor "
      "initial_state_indices, Tensor cu_seqlens, bool "
      "use_qk_l2norm_in_kernel, float softplus_beta=1.0, float "
      "softplus_threshold=20.0) -> Tensor");
  ops.impl("fused_sigmoid_gating_delta_rule_update_cpu", torch::kCPU,
           &fused_sigmoid_gating_delta_rule_update_cpu);
  ops.def(
      "fused_sigmoid_gating_delta_rule_update_spec_cpu(Tensor A_log, Tensor "
      "dt_bias, Tensor q, Tensor k, Tensor v, Tensor a, Tensor b, "
      "Tensor(a!) initial_state_source, Tensor spec_state_indices, "
      "Tensor num_accepted_tokens, Tensor cu_seqlens, bool "
      "use_qk_l2norm_in_kernel, float softplus_beta=1.0, float "
      "softplus_threshold=20.0) -> Tensor");
  ops.impl("fused_sigmoid_gating_delta_rule_update_spec_cpu", torch::kCPU,
           &fused_sigmoid_gating_delta_rule_update_spec_cpu);
  ops.def(
      "fused_gdn_gating_cpu(Tensor A_log, Tensor a, Tensor b, Tensor dt_bias) "
      "-> (Tensor, Tensor)");
  ops.impl("fused_gdn_gating_cpu", torch::kCPU, &fused_gdn_gating_cpu);

  // Pure runtime CPU ISA capability check.
  ops.def("cpu_has_amx_fp8() -> bool", &cpu_has_amx_fp8);

  // CPU attention kernels
  ops.def("cpu_attn_has_isa(str isa) -> bool", &cpu_attn_has_isa);
  ops.def(
      "get_scheduler_metadata(int num_req, int num_heads_q, int num_heads_kv, "
      "int head_dim, int head_dim_v, Tensor seq_lens, ScalarType dtype, "
      "Tensor query_start_loc, bool casual, int window_size, str isa_hint, "
      "bool enable_kv_split, Tensor? dynamic_causal, "
      "str kv_cache_dtype=\"auto\") -> Tensor",
      &get_scheduler_metadata);
  ops.def(
      "cpu_attn_reshape_and_cache(Tensor key, Tensor value, Tensor(a2!) "
      "key_cache, Tensor(a3!) value_cache, Tensor slot_mapping, str isa, "
      "float k_scale=1.0, float v_scale=1.0, str kv_cache_dtype=\"auto\") -> "
      "()",
      &cpu_attn_reshape_and_cache);
  ops.def(
      "cpu_attention_with_kv_cache(Tensor query, Tensor key_cache, Tensor "
      "value_cache, Tensor(a3!) output, Tensor query_start_loc, Tensor "
      "seq_lens, float scale, bool causal, Tensor? alibi_slopes, SymInt "
      "sliding_window_size, Tensor block_table, "
      "float softcap, Tensor scheduler_metadata, Tensor? s_aux, Tensor? "
      "dynamic_causal, "
      "float k_scale=1.0, float v_scale=1.0, str kv_cache_dtype=\"auto\") -> "
      "()",
      &cpu_attention_with_kv_cache);

  // placeholders
  ops.def(
      "static_scaled_fp8_quant(Tensor! result, Tensor input, Tensor scale, "
      "int[]? group_shape=None) -> ()");
  ops.impl("static_scaled_fp8_quant", torch::kCPU, &static_scaled_fp8_quant);
  ops.def("dynamic_scaled_fp8_quant() -> ()", placeholder_op);
  ops.def(
      "dynamic_per_token_scaled_fp8_quant(Tensor! result, Tensor input, "
      "Tensor! scale, Tensor? scale_ub) -> ()");
  ops.impl("dynamic_per_token_scaled_fp8_quant", torch::kCPU,
           &dynamic_per_token_scaled_fp8_quant);

  // WNA16
#if defined(__AVX512F__) || defined(__riscv_v) || defined(__s390x__) || \
    defined(__powerpc__)
  ops.def(
      "cpu_gemm_wna16(Tensor input, Tensor q_weight, Tensor(a2!) output, "
      "Tensor scales, Tensor? zeros, Tensor? bias, SymInt "
      "pack_factor, str isa_hint) -> ()");
  ops.impl("cpu_gemm_wna16", torch::kCPU, &cpu_gemm_wna16);
#endif

  // fused moe
  ops.def(
      "prepack_moe_weight(Tensor weight, Tensor(a1!) packed_weight, str isa) "
      "-> ()");
  ops.impl("prepack_moe_weight", torch::kCPU, &prepack_moe_weight);
  ops.def(
      "cpu_fused_moe(Tensor(a0!) output, Tensor input, Tensor w13, Tensor w2, "
      "Tensor? w13_bias, Tensor? w2_bias, Tensor topk_weights, Tensor topk_id, "
      "bool skip_weighted, "
      "str act, str isa) -> ()");
  ops.impl("cpu_fused_moe", torch::kCPU, &cpu_fused_moe);

#if (defined(ARM_I8MM_SUPPORT) && defined(ARM_BF16_SUPPORT) && \
     !defined(__APPLE__)) ||                                   \
    defined(__powerpc64__)
  ops.def(
      "prepack_moe_weight_int8(Tensor weight, Tensor(a1!) packed_weight, "
      "str isa) -> ()");
  ops.impl("prepack_moe_weight_int8", torch::kCPU, &prepack_moe_weight_int8);
  ops.def(
      "cpu_fused_moe_int8(Tensor(a0!) output, Tensor input, Tensor w13, "
      "Tensor w2, Tensor w13_scale, Tensor w2_scale, Tensor? w13_bias, "
      "Tensor? w2_bias, Tensor topk_weights, Tensor topk_id, bool "
      "skip_weighted, str act, str isa) -> ()");
  ops.impl("cpu_fused_moe_int8", torch::kCPU, &cpu_fused_moe_int8);
#endif  // ARM_I8MM+BF16 or __powerpc64__
  ops.def(
      "mla_decode_kvcache("
      "   Tensor! out, Tensor query, Tensor kv_cache,"
      "   float scale, Tensor block_tables, Tensor seq_lens) -> ()");
  ops.impl("mla_decode_kvcache", torch::kCPU, &mla_decode_kvcache);

  ops.def(
      "compute_slot_mapping_kernel_impl(Tensor query_start_loc, Tensor "
      "positions, Tensor block_table, Tensor(a3!) slot_mapping, SymInt "
      "block_size) -> ()",
      &compute_slot_mapping_kernel_impl);

  // Mamba CPU kernels
  ops.def(
      "causal_conv1d_update_cpu_vec("
      "Tensor(a0!) x, Tensor(a1!) conv_state, Tensor weight, "
      "Tensor? bias, str? activation, Tensor? conv_state_indices, "
      "Tensor? query_start_loc, SymInt pad_slot_id) -> Tensor",
      &causal_conv1d_update_cpu_impl);

  ops.def(
      "selective_state_update_cpu("
      "Tensor(a0!) state, Tensor x, Tensor dt, Tensor A, Tensor B, Tensor C, "
      "Tensor? D, Tensor? z, Tensor? dt_bias, bool dt_softplus, "
      "Tensor? state_batch_indices, Tensor? dst_state_batch_indices, "
      "SymInt null_block_id, Tensor(a13!) out, "
      "Tensor? num_accepted_tokens, Tensor? cu_seqlens) -> ()",
      &selective_state_update_cpu_impl);

  ops.def(
      "mamba_chunk_scan_fwd_cpu("
      "Tensor(a0!) out, Tensor(a1!) final_states, "
      "Tensor x, Tensor dt, Tensor A, Tensor B, Tensor C, "
      "Tensor? D, Tensor? z, Tensor cu_seqlens, "
      "Tensor(a2!)? chunk_states=None, Tensor? cu_chunk_seqlens=None) -> ()",
      &mamba_chunk_scan_fwd_cpu_impl);

  ops.def("init_cpu_memory_env(SymInt[] node_ids) -> ()", &init_cpu_memory_env);

#ifdef VLLM_STANDALONE_CPU_MRV2
  ops.def(
      "gather_block_table_cpu(Tensor block_table, Tensor(a1!) output, "
      "Tensor idx_mapping, Tensor num_blocks, SymInt num_reqs_padded) -> ()",
      &cpu_utils::gather_block_table_cpu);

  ops.def(
      "compute_slot_mapping_cpu("
      "Tensor block_table, Tensor(a1!) slot_mapping, Tensor idx_mapping, "
      "Tensor query_start_loc, Tensor positions, SymInt block_size, "
      "bool mapping_enabled, SymInt pad_slot_id) -> ()",
      &cpu_utils::compute_slot_mapping_cpu);

  ops.def(
      "prepare_prefill_inputs_cpu(Tensor(a0!) input_ids, "
      "Tensor(a1!) next_prefill_tokens, Tensor idx_mapping, "
      "Tensor query_start_loc, Tensor all_token_ids, Tensor prefill_len, "
      "Tensor num_computed_tokens) -> ()",
      &cpu_utils::prepare_prefill_inputs_cpu);

  ops.def(
      "get_prompt_logprobs_token_ids_cpu("
      "SymInt num_tokens, Tensor query_start_loc, Tensor idx_mapping, "
      "Tensor num_computed_tokens, Tensor all_token_ids) -> Tensor",
      &cpu_utils::get_prompt_logprobs_token_ids_cpu);

  ops.def(
      "prepare_pos_seq_lens_cpu(Tensor idx_mapping, Tensor query_start_loc, "
      "Tensor num_computed_tokens, Tensor(a3!) pos, "
      "Tensor(a4!) seq_lens) -> ()",
      &cpu_utils::prepare_pos_seq_lens_cpu);

  ops.def(
      "prepare_mrope_positions_cpu("
      "Tensor(a0!) positions, Tensor prefill_positions, Tensor prefill_delta, "
      "Tensor idx_mapping, Tensor query_start_loc, Tensor prefill_lens, "
      "Tensor num_computed_tokens) -> ()",
      &cpu_utils::prepare_mrope_positions_cpu);

  ops.def(
      "combine_sampled_and_draft_tokens_cpu("
      "Tensor(a0!) input_ids, Tensor idx_mapping, Tensor last_sampled_tokens, "
      "Tensor query_start_loc, Tensor seq_lens, Tensor prefill_len, "
      "Tensor draft_tokens, Tensor cu_num_logits, SymInt num_logits, "
      "SymInt num_new_sampled_tokens) -> Tensor",
      &cpu_utils::combine_sampled_and_draft_tokens_cpu);

  ops.def(
      "post_update_cpu(Tensor idx_mapping, "
      "Tensor(a1!) num_computed_tokens, Tensor(a2!) last_sampled_tokens, "
      "Tensor(a3!)? output_bin_counts, Tensor sampled_tokens, "
      "Tensor num_sampled, Tensor num_rejected, Tensor? query_start_loc, "
      "Tensor(a8!) all_token_ids, Tensor(a9!) total_len) -> ()",
      &cpu_utils::post_update_cpu);
#endif

  // Fused sampling kernels
  ops.def("fused_gumbel_argmax(Tensor logits, Tensor seeds) -> Tensor");
  ops.impl("fused_gumbel_argmax", torch::kCPU, &fused_gumbel_argmax);

  ops.def("greedy_argmax(Tensor logits) -> Tensor");
  ops.impl("greedy_argmax", torch::kCPU, &greedy_argmax);

  ops.def(
      "gumbel_sample_cpu(Tensor logits, Tensor expanded_idx_mapping, "
      "Tensor temperature, Tensor seeds, Tensor positions, "
      "bool apply_temperature, bool is_drafting, bool use_fp64) -> Tensor");
  ops.impl("gumbel_sample_cpu", torch::kCPU, &gumbel_sample_cpu);

  ops.def(
      "apply_logit_bias_cpu(Tensor(a0!) logits, "
      "Tensor expanded_idx_mapping, Tensor positions, "
      "Tensor num_allowed_token_ids, Tensor allowed_token_ids, "
      "Tensor num_logit_bias, Tensor logit_bias_token_ids, "
      "Tensor logit_bias, Tensor min_lens, Tensor num_stop_token_ids, "
      "Tensor restore_when_all_masked, Tensor stop_token_ids, "
      "bool check_all_masked_rows) -> ()",
      &apply_logit_bias_cpu);
// x86 uses cpu_topk_topp_exact below.
#if !defined(__x86_64__) && !defined(_M_X64)
  ops.def("cpu_topp_sampling(Tensor! logits, Tensor p) -> ()");
  ops.impl("cpu_topp_sampling", torch::kCPU, &cpu_topp_sampling);

  ops.def("cpu_topk_sampling(Tensor! logits, Tensor k) -> ()");
  ops.impl("cpu_topk_sampling", torch::kCPU, &cpu_topk_sampling);

  ops.def("cpu_topk_topp_sampling(Tensor! logits, Tensor k, Tensor p) -> ()");
  ops.impl("cpu_topk_topp_sampling", torch::kCPU, &cpu_topk_topp_sampling);
#endif

#if defined(__AVX512F__) || defined(__AVX2__)
  ops.def("cpu_topk_topp_exact(Tensor! logits, Tensor? k, Tensor? p) -> ()");
  ops.impl("cpu_topk_topp_exact", torch::kCPU, &cpu_topk_topp_exact);
#endif

  // Speculative decoding kernels
  ops.def(
      "eagle_prepare_inputs_padded_kernel_impl(Tensor cu_num_draft_tokens, "
      "Tensor valid_sampled_tokens_count, Tensor query_start_loc_gpu, "
      "Tensor(a3!) token_indices_to_sample, "
      "Tensor(a4!) num_rejected_tokens_gpu, "
      "SymInt num_reqs) -> ()",
      &cpu_utils::eagle_prepare_inputs_padded_kernel_impl);
  ops.def(
      "eagle_prepare_next_token_padded_kernel_impl("
      "Tensor sampled_token_ids, Tensor discard_request_mask, "
      "Tensor backup_next_token_ids, Tensor(a3!) next_token_ids, "
      "Tensor(a4!) valid_sampled_tokens_count, SymInt vocab_size, "
      "SymInt num_sampled_tokens_per_req, SymInt num_reqs) -> ()",
      &cpu_utils::eagle_prepare_next_token_padded_kernel_impl);
  ops.def(
      "eagle_step_slot_mapping_metadata_kernel_impl("
      "Tensor positions, Tensor block_table, Tensor(a2!) seq_lens, "
      "Tensor(a3!) out_clamped_positions, Tensor(a4!) out_slot_mapping, "
      "SymInt block_size, SymInt max_model_len, SymInt PAD_ID) -> ()",
      &cpu_utils::eagle_step_slot_mapping_metadata_kernel_impl);
  ops.def(
      "copy_and_expand_eagle_inputs_kernel_impl("
      "Tensor target_token_ids, Tensor target_positions, "
      "Tensor next_token_ids, Tensor(a3!) out_input_ids, "
      "Tensor(a4!) out_positions, "
      "Tensor(a5!) out_is_rejected_token_mask, "
      "Tensor(a6!) out_is_masked_token_mask, "
      "Tensor(a7!) out_new_token_indices, "
      "Tensor(a8!) out_hidden_state_mapping, "
      "Tensor query_start_loc, Tensor query_end_loc, "
      "SymInt padding_token_id, SymInt parallel_drafting_token_id, "
      "SymInt total_input_tokens, SymInt num_padding_slots_per_request, "
      "bool shift_input_ids) -> ()",
      &cpu_utils::copy_and_expand_eagle_inputs_kernel_impl);
  ops.def(
      "copy_and_expand_dflash_inputs_kernel_impl("
      "Tensor next_token_ids, Tensor target_positions, "
      "Tensor(a2!) out_input_ids, Tensor(a3!) out_context_positions, "
      "Tensor(a4!) out_query_positions, "
      "Tensor(a5!) out_context_slot_mapping, "
      "Tensor(a6!) out_query_slot_mapping, "
      "Tensor(a7!) out_token_indices, Tensor block_table, "
      "Tensor query_start_loc, Tensor? num_rejected_tokens, "
      "SymInt parallel_drafting_token_id, SymInt block_size, "
      "SymInt num_query_per_req, SymInt num_speculative_tokens, "
      "SymInt total_input_tokens, bool has_num_rejected) -> ()",
      &cpu_utils::copy_and_expand_dflash_inputs_kernel_impl);
  ops.def(
      "rejection_greedy_sample_kernel_impl("
      "Tensor(a0!) output_token_ids, Tensor cu_num_draft_tokens, "
      "Tensor draft_token_ids, Tensor target_argmax, "
      "Tensor bonus_token_ids, Tensor? is_greedy, "
      "SymInt max_spec_len) -> ()",
      &cpu_utils::rejection_greedy_sample_kernel_impl);
  ops.def(
      "rejection_random_sample_kernel_impl("
      "Tensor(a0!) output_token_ids, Tensor cu_num_draft_tokens, "
      "Tensor draft_token_ids, Tensor? draft_probs, "
      "Tensor target_probs, Tensor bonus_token_ids, "
      "Tensor recovered_token_ids, Tensor uniform_probs, "
      "Tensor? is_greedy, SymInt max_spec_len, SymInt vocab_size, "
      "bool no_draft_probs) -> ()",
      &cpu_utils::rejection_random_sample_kernel_impl);
  ops.def(
      "expand_kernel_impl(Tensor(a0!) output, Tensor input, "
      "Tensor cu_num_tokens, SymInt replace_from, "
      "SymInt replace_to) -> ()",
      &cpu_utils::expand_kernel_impl);
  ops.def(
      "sample_recovered_tokens_kernel_impl("
      "Tensor(a0!) output_token_ids, Tensor cu_num_draft_tokens, "
      "Tensor draft_token_ids, Tensor? draft_probs, "
      "Tensor target_probs, Tensor inv_q, SymInt vocab_size, "
      "bool no_draft_probs) -> ()",
      &cpu_utils::sample_recovered_tokens_kernel_impl);
}

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
