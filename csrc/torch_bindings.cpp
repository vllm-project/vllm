#include "ops.h"
#include "cuda_utils.h"
#include "core/registration.h"

#include <torch/csrc/stable/library.h>

// Register ops with STABLE_TORCH_LIBRARY for libtorch stable ABI compatibility.
// Note: We register under namespace "_C" so ops are accessible as
// torch.ops._C.<op_name> for compatibility with existing code.
STABLE_TORCH_LIBRARY_FRAGMENT(_C, ops) {
#ifdef VLLM_ENABLE_FUSED_MQA_TOPK
  // Single-launch fused FP8 MQA-logits + top-k (512/1024/2048) prefill
  // selection (SM100 family). Workspace tensors are caller-owned; counter must
  // be zero.
  ops.def(
      "fused_mqa_topk_prefill(Tensor q, Tensor k, Tensor scales, "
      "Tensor weights, Tensor starts, Tensor ends, Tensor! out, "
      "Tensor! counter, Tensor! values, Tensor! indices, Tensor! retained, "
      "Tensor! retained_indices, Tensor! counts, Tensor! defer) -> ()");
#endif

  // Compute per-token-group FP8 quantized tensor and scaling factor.
  // The dummy arguments are here so we can correctly fuse with RMSNorm.
  ops.def(
      "per_token_group_fp8_quant(Tensor input, Tensor! output_q, Tensor! "
      "output_s, "
      "int group_size, float eps, float fp8_min, float fp8_max, bool "
      "scale_ue8m0, bool dummy_is_scale_transposed, bool dummy_is_tma_aligned "
      ") -> ()");
  // Compute per-token-group 8-bit quantized tensor and UE8M0-packed,
  // TMA-aligned scales for DeepGEMM.
  ops.def(
      "per_token_group_fp8_quant_packed(Tensor input, Tensor! output_q, "
      "Tensor! output_s_packed, int group_size, float eps, float fp8_min, "
      "float fp8_max) -> ()");
  // Compute per-token-group INT8 quantized tensor and scaling factor.
  ops.def(
      "per_token_group_quant_int8(Tensor input, Tensor! output_q, Tensor! "
      "output_s, int group_size, float eps, float int8_min, float int8_max) -> "
      "()");
  ops.def("get_cuda_view_from_cpu_tensor(Tensor cpu_tensor) -> Tensor");

#ifndef USE_ROCM

  // Note about marlin kernel 'workspace' arguments:
  // Technically these should be mutable since they are modified by the kernel.
  // But since they are set back to zero once the kernel is finished we can
  // hand wave and say that they have no net effect.
  //
  // The reason to mark 'workspace' as immutable is so that they don't interfere
  // with using ScalarType arguments in the ops. If they are marked as mutable,
  // pytorch throws an assert in
  // 'torch._higher_order_ops._register_effectful_op' that prevents these
  // kernels from being torch.compile'd.
  // See the following document for more info on custom types and ops that use
  // custom types:
  // https://docs.google.com/document/d/18fBMPuOJ0fY5ZQ6YyrHUppw9FA332CpNtgB6SOIgyuA

  // Machete (Dense) Optimized Mixed Precision GEMM for Hopper.
  ops.def(
      "machete_supported_schedules("
      "   ScalarType a_type,"
      "   int b_type,"
      "   ScalarType? maybe_group_scales_type,"
      "   ScalarType? maybe_group_zeros_type,"
      "   ScalarType? maybe_channel_scales_type,"
      "   ScalarType? maybe_token_scales_type,"
      "   ScalarType? maybe_out_type"
      ") -> str[]");
  ops.def(
      "machete_mm("
      "   Tensor A,"
      "   Tensor B,"
      "   int b_type,"
      "   ScalarType? out_type,"
      "   Tensor? group_scales,"
      "   Tensor? group_zeros,"
      "   int?    group_size,"
      "   Tensor? channel_scales,"
      "   Tensor? token_scales,"
      "   str?    schedule"
      ") -> Tensor");
  ops.def(
      "machete_prepack_B("
      "   Tensor B,"
      "   ScalarType a_type,"
      "   int b_type,"
      "   ScalarType? group_scales_type"
      ") -> Tensor");
  // conditionally compiled so impl registration is in source file

  // Marlin GEMM
  ops.def(
      "marlin_gemm(Tensor a, Tensor? c_or_none, Tensor b_q_weight, "
      "Tensor? b_bias_or_none,Tensor b_scales, "
      "Tensor? global_scale, Tensor? b_zeros_or_none, "
      "Tensor workspace, int b_type_id, "
      "SymInt size_m, SymInt size_n, SymInt size_k, "
      "bool use_atomic_add, bool use_fp32_reduce, bool is_zp_float) -> Tensor");
  // conditionally compiled so impl registrations are in source file

  // gptq_marlin repack from GPTQ.
  ops.def(
      "gptq_marlin_repack(Tensor b_q_weight, "
      "SymInt size_k, SymInt size_n, int num_bits) -> Tensor");
  // conditionally compiled so impl registrations are in source file

  // awq_marlin repack from AWQ.
  ops.def(
      "awq_marlin_repack(Tensor b_q_weight, SymInt size_k, "
      "SymInt size_n, int num_bits) -> Tensor");
  // conditionally compiled so impl registrations are in source file
#endif

#ifndef USE_ROCM
  // CUTLASS w8a8 GEMM, supporting symmetric per-tensor or per-row/column
  // quantization, as well as bias
  ops.def(
      "cutlass_scaled_mm(Tensor! out, Tensor a,"
      "                  Tensor b, Tensor a_scales,"
      "                  Tensor b_scales, Tensor? bias) -> ()");

  // CUTLASS w8a8 GEMM, supporting asymmetric per-tensor or per-row/column
  // quantization.
  ops.def(
      "cutlass_scaled_mm_azp(Tensor! out, Tensor a,"
      "                  Tensor b, Tensor a_scales,"
      "                  Tensor b_scales, Tensor azp_adj,"
      "                  Tensor? azp, Tensor? bias) -> ()");

  // Check if cutlass scaled_mm is supported for CUDA devices of the given
  // capability
  ops.def("cutlass_scaled_mm_supports_fp8(int cuda_device_capability) -> bool");

  // Check if cutlass grouped gemm is supported for CUDA devices of the given
  // capability
  ops.def("cutlass_group_gemm_supported(int cuda_device_capability) -> bool");

  // CUTLASS w8a8 grouped GEMM
  ops.def(
      "cutlass_moe_mm(Tensor! out_tensors, Tensor a_tensors, Tensor b_tensors, "
      "               Tensor a_scales, Tensor b_scales, Tensor expert_offsets, "
      "               Tensor problem_sizes, Tensor a_strides, "
      "               Tensor b_strides, Tensor c_strides, bool per_act_token, "
      "               bool per_out_ch) -> ()");

  // A function that computes data required to run fused MoE with w8a8 grouped
  // GEMM. It takes topk_ids as an input, and computes expert_offsets
  // (token start indices of each expert). In addition to this, it computes
  // problem sizes for each expert's multiplication used by the two mms called
  // from fused MoE operation, and arrays with permutations required to shuffle
  // and de-shuffle the input/output of the fused operation.
  ops.def(
      "get_cutlass_moe_mm_data(Tensor topk_ids, Tensor! expert_offsets, "
      "                        Tensor! problem_sizes1, Tensor! problem_sizes2, "
      "                        Tensor! input_permutation, "
      "                        Tensor! output_permutation, int num_experts, "
      "                        int n, int k, Tensor? blockscale_offsets, "
      "                        bool is_gated, "
      "                        Tensor!? sorted_expert_ids=None) -> ()");

  // compute per-expert problem sizes from expert_first_token_offset
  // produced by vLLM's moe_permute kernel
  ops.def(
      "get_cutlass_moe_mm_problem_sizes_from_expert_offsets("
      "    Tensor expert_first_token_offset, "
      "    Tensor! problem_sizes1, "
      "    Tensor! problem_sizes2, "
      "    int n, int k, bool swap_ab) -> ()");

  // A function that computes data required to run fused MoE with w8a8 grouped
  // GEMM in batched expert format. It takes expert_num_tokens
  // as an input, and computes expert_offsets (token start indices of each
  // expert). In addition to this, it computes problem sizes for each expert's
  // multiplication used by the two mms called from fused MoE operation.
  ops.def(
      "get_cutlass_batched_moe_mm_data(Tensor! expert_offsets, "
      "                             Tensor! problem_sizes1, "
      "                             Tensor! problem_sizes2, "
      "                             Tensor expert_num_tokens, "
      "                             int num_local_experts, int padded_m, "
      "                             int n, int k) -> ()");

  // Check if cutlass scaled_mm supports block quantization (used by DeepSeekV3)
  ops.def(
      "cutlass_scaled_mm_supports_block_fp8(int cuda_device_capability) -> "
      "bool");

  // CUTLASS nvfp4 block scaled GEMM
  ops.def(
      "cutlass_scaled_fp4_mm(Tensor! out, Tensor a, Tensor b,"
      "                      Tensor block_scale_a, Tensor block_scale_b,"
      "                      Tensor alpha, Tensor? bias=None) -> ()");

  // cutlass nvfp4 block scaled group GEMM
  ops.def(
      "cutlass_fp4_group_mm(Tensor! out, Tensor a, Tensor b,"
      " Tensor a_blockscale, Tensor b_blockscales, Tensor alphas,"
      " Tensor problem_sizes, Tensor expert_offsets, Tensor sf_offsets) -> ()");

  // cutlass mxfp4 block scaled group GEMM (MXFP4 x MXFP4 MoE)
  ops.def(
      "cutlass_mxfp4_group_mm(Tensor! out, Tensor a, Tensor b,"
      " Tensor a_blockscale, Tensor b_blockscales,"
      " Tensor problem_sizes, Tensor expert_offsets, Tensor sf_offsets) -> ()");

  // Compute NVFP4 block quantized tensor.
  ops.def(
      "scaled_fp4_quant(Tensor input,"
      "                 Tensor input_scale, bool "
      "is_sf_swizzled_layout) -> (Tensor, Tensor)");

  // Out variant
  // TODO: Add out_variant tag once PyTorch supports it (added in 2.11)
  // This registration is now migrated to stable ABI
  // at::Tag::out_variant is not available in the stable ABI (enum_tag.h is not
  // yet in torch/headeronly), the tag should be applied from Python
  // via torch.library.Library.define(..., tags=(torch.Tag.out_variant,))
  // with the .impl remaining in C++.
  // See pytorch/pytorch#176117.
  ops.def(
      "scaled_fp4_quant.out(Tensor input,"
      "                     Tensor input_scale, bool "
      "is_sf_swizzled_layout, *, Tensor(a!) output, Tensor(b!) output_scale) "
      "-> ()");

  // Compute NVFP4 experts quantization.
  ops.def(
      "scaled_fp4_experts_quant(Tensor! output, Tensor! output_scale,"
      "Tensor input, Tensor input_global_scale, Tensor input_offset_by_experts,"
      "Tensor output_scale_offset_by_experts) -> ()");

  // Fused SiLU+Mul+NVFP4 experts quantization.
  ops.def(
      "silu_and_mul_scaled_fp4_experts_quant(Tensor! output, Tensor! "
      "output_scale,"
      "Tensor input, Tensor input_global_scale, Tensor input_offset_by_experts,"
      "Tensor output_scale_offset_by_experts) -> ()");

  // Compute MXFP4 experts quantization (32-element blocks, E8M0 SFs).
  ops.def(
      "mxfp4_experts_quant(Tensor! output, Tensor! output_scale,"
      "Tensor input, Tensor input_offset_by_experts,"
      "Tensor output_scale_offset_by_experts, int n_experts, "
      "Tensor? sorted_expert_ids=None) -> ()");

  // Fused SiLU+Mul+MXFP4 experts quantization.
  ops.def(
      "silu_and_mul_mxfp4_experts_quant(Tensor! output, Tensor! "
      "output_scale,"
      "Tensor input, Tensor input_offset_by_experts,"
      "Tensor output_scale_offset_by_experts, int n_experts, "
      "Tensor? sorted_expert_ids=None) -> ()");

  // Fused SiLU+Mul+NVFP4 quantization.
  ops.def(
      "silu_and_mul_nvfp4_quant(Tensor! result, Tensor! result_block_scale, "
      "Tensor input, Tensor input_global_scale) -> ()");

  // Check if cutlass_scaled_mm_fp4 is supported for CUDA devices
  // of the given capability
  ops.def("cutlass_scaled_mm_supports_fp4(int cuda_device_capability) -> bool");

  // CUTLASS w4a8 GEMM
  ops.def(
      "cutlass_w4a8_mm("
      "   Tensor A,"
      "   Tensor B,"
      "   Tensor group_scales,"
      "   int    group_size,"
      "   Tensor channel_scales,"
      "   Tensor token_scales,"
      "   ScalarType? out_type,"
      "   str?   maybe_schedule"
      ") -> Tensor");

  // pack scales
  ops.def("cutlass_pack_scale_fp8(Tensor scales) -> Tensor");

  // encode and reorder weight matrix
  ops.def("cutlass_encode_and_reorder_int4b(Tensor B) -> Tensor");

  // CUTLASS w4a8 grouped GEMM
  ops.def(
      "cutlass_w4a8_moe_mm("
      "   Tensor! out_tensors,"
      "   Tensor a_tensors,"
      "   Tensor b_tensors,"
      "   Tensor a_scales,"
      "   Tensor b_scales,"
      "   Tensor b_group_scales,"
      "   int b_group_size,"
      "   Tensor expert_offsets,"
      "   Tensor problem_sizes,"
      "   Tensor a_strides,"
      "   Tensor b_strides,"
      "   Tensor c_strides,"
      "   Tensor group_scale_strides,"
      "   str? maybe_schedule"
      ") -> ()");

  ops.def(
      "cutlass_encode_and_reorder_int4b_grouped(Tensor b_tensors) -> (Tensor, "
      "Tensor)");

  // SM100 CUTLASS MLA decode
  // conditionally compiled so impl registrations are in source file
  ops.def(
      "sm100_cutlass_mla_decode(Tensor! out, Tensor! lse, Tensor q_nope,"
      "                         Tensor q_pe, Tensor kv_c_and_k_pe_cache,"
      "                         Tensor seq_lens, Tensor page_table,"
      "                         Tensor workspace, float scale,"
      "                         int num_kv_splits) -> ()");

  ops.def(
      "sm100_cutlass_mla_get_workspace_size(int max_seq_len, int num_batches,"
      "                                     int sm_count, int num_kv_splits) "
      "-> int");
  // Quantized GEMM for AWQ.
  ops.def(
      "awq_gemm(Tensor _in_feats, Tensor _kernel, Tensor _scaling_factors, "
      "Tensor _zeros, SymInt split_k_iters) -> Tensor");

  // Dequantization for AWQ.
  ops.def(
      "awq_dequantize(Tensor _kernel, Tensor _scaling_factors, "
      "Tensor _zeros, SymInt split_k_iters, int thx, int thy) -> Tensor");

  // DeepSeek V3 fused A GEMM (SM 9.0+, bf16 only, 1-16 tokens).
  // conditionally compiled so impl registration is in source file
  ops.def(
      "dsv3_fused_a_gemm(Tensor! output, Tensor mat_a, Tensor mat_b, "
      "bool enable_pdl=False) -> ()");

  // BF16/FP32 x FP32 -> FP32 router GEMM for H=3072, E=256, M<=32 (SM90+).
  // conditionally compiled so impl registration is in source file
  ops.def("fp32_router_gemm(Tensor! output, Tensor mat_a, Tensor mat_b) -> ()");

  // iHC boundary: optional post step, pre and RMSNorm (SM90+).
  // conditionally compiled so impl registration is in source file
  ops.def(
      "ihc_boundary(Tensor residual, Tensor? x, Tensor? post, "
      "Tensor weight, Tensor hc_scale, Tensor hc_base, Tensor? norm_weight, "
      "float magnitude, float hc_eps, float post_eps, float rms_eps, "
      "float variance_eps, "
      "bool round_before_norm, bool fp8_out=False) -> "
      "(Tensor, Tensor, Tensor, Tensor, Tensor)");
#endif

  // Merge attn states
  // Implements section 2.2 of https://www.arxiv.org/pdf/2501.01005
  // can be used to combine partial attention results (in the split-KV case)
  ops.def(
      "merge_attn_states("
      "    Tensor! output,"
      "    Tensor!? output_lse,"
      "    Tensor prefix_output,"
      "    Tensor prefix_lse,"
      "    Tensor suffix_output,"
      "    Tensor suffix_lse,"
      "    int!? prefill_tokens_with_context,"
      "    Tensor? output_scale=None) -> ()");

  // Hadamard transforms
  // conditionally compiled so impl registration is in source file
  ops.def("hadacore_transform(Tensor! x, bool inplace) -> Tensor");

  // Apply Root Mean Square (RMS) Normalization to the input tensor.
  ops.def(
      "rms_norm(Tensor! result, Tensor input, Tensor? weight, float epsilon) "
      "-> "
      "()");

  // In-place fused Add and RMS Normalization.
  ops.def(
      "fused_add_rms_norm(Tensor! input, Tensor! residual, Tensor? weight, "
      "float epsilon) -> ()");

  // Layernorm-quant
  // Apply Root Mean Square (RMS) Normalization to the input tensor.
  ops.def(
      "rms_norm_static_fp8_quant(Tensor! result, Tensor input, Tensor weight, "
      "Tensor scale, float epsilon) -> "
      "()");

  // In-place fused Add and RMS Normalization.
  ops.def(
      "fused_add_rms_norm_static_fp8_quant(Tensor! result, Tensor input, "
      "Tensor! residual, Tensor weight, "
      "Tensor scale, float epsilon) -> ()");

  // Fused Layernorm + Quant kernels
  ops.def(
      "rms_norm_dynamic_per_token_quant(Tensor! result, Tensor input, "
      "Tensor weight, Tensor! scale, float epsilon, "
      "Tensor? scale_ub, Tensor!? residual) -> ()");

  // Fused Layernorm + Block quant kernels
  ops.def(
      "rms_norm_per_block_quant(Tensor! result, Tensor input, "
      "Tensor weight, Tensor! scale, float epsilon, "
      "Tensor? scale_ub, Tensor!? residual, int group_size, "
      "bool is_scale_transposed) -> ()");

  // Fused SiLU+Mul + per-block quantization
  ops.def(
      "silu_and_mul_per_block_quant("
      "Tensor! out, "
      "Tensor input, "
      "Tensor! scales, "
      "int group_size, "
      "Tensor? scale_ub=None, "
      "bool is_scale_transposed=False) -> ()");

  // Rotary embedding
  // Apply GPT-NeoX or GPT-J style rotary embedding to query and key.
  ops.def(
      "rotary_embedding(Tensor positions, Tensor! query,"
      "                 Tensor!? key, int head_size,"
      "                 Tensor cos_sin_cache, bool is_neox, int "
      "rope_dim_offset=0, bool inverse=False) -> ()");

  // Out-of-place rotary embedding; also copies the non-rotated tail.
  ops.def(
      "rotary_embedding_out(Tensor positions, Tensor query, Tensor? key,"
      "                     Tensor! query_out, Tensor!? key_out, int head_size,"
      "                     Tensor cos_sin_cache, bool is_neox) -> ()");

  // Function for fused QK Norm and RoPE
  ops.def(
      "fused_qk_norm_rope(Tensor! qkv, int num_heads_q, "
      "int num_heads_k, int num_heads_v, int head_dim, float eps, "
      "Tensor q_weight, Tensor k_weight, Tensor? cos_sin_cache, "
      "bool is_neox, Tensor? position_ids, "
      "int forced_token_heads_per_warp=-1) -> ()");

  // q_head_padded is the padded Q head count of the returned tensor, or 0 to
  // do the KV insert alone and return an empty tensor.  The Q knobs are
  // independent: apply_q_norm and apply_q_rope each drop that step for Q
  // alone (KV is always rotated), and is_q_interleaved reads and writes Q in
  // FlashMLA's mega-attention chunk-interleaved layout, which moves the
  // padding heads to the tail of every head-dim chunk.
  ops.def(
      "fused_deepseek_v4_kv_rope_insert("
      "Tensor kv, Tensor! k_cache, Tensor slot_mapping, Tensor position_ids, "
      "Tensor cos_sin_cache, int cache_block_size, Tensor? fp8_scale=None, "
      "bool kv_mxfp8=False) -> "
      "()");
  ops.def(
      "fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert("
      "Tensor q_in, Tensor kv, Tensor! k_cache, "
      "Tensor slot_mapping, Tensor position_ids, Tensor cos_sin_cache, "
      "int q_head_padded, float eps, int cache_block_size, "
      "bool apply_q_norm=True, bool kv_mxfp8=False, bool apply_q_rope=True, "
      "bool is_q_interleaved=False) -> Tensor");

  // FlashInfer V4 full-cache variants: write Q in place (bf16) or to a separate
  // FP8 tensor, and KV into a contiguous 512-wide token-strided cache.
  ops.def(
      "fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert("
      "Tensor! q, Tensor kv, Tensor! k_cache, Tensor slot_mapping, "
      "Tensor position_ids, Tensor cos_sin_cache, float eps, "
      "int cache_block_size, bool apply_q_norm=True) -> ()");
  ops.def(
      "fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert("
      "Tensor q, Tensor kv, Tensor! q_fp8, Tensor! k_cache, "
      "Tensor slot_mapping, Tensor position_ids, Tensor cos_sin_cache, "
      "Tensor fp8_scale, Tensor q_fp8_scale_inv, float eps, "
      "int cache_block_size, bool apply_q_norm=True) -> ()");

  // Kimi-K3 MLA epilogues: optional RoPE followed by concat/cache insertion.
  ops.def(
      "fused_kimi_k3_mla_key_concat_kv_cache_insert("
      "Tensor! q, Tensor k_nope, Tensor k_pe, Tensor kv_c_normed, "
      "Tensor! k_out, Tensor! k_cache, Tensor slot_mapping, "
      "int cache_block_size, Tensor? position_ids=None, "
      "Tensor? cos_sin_cache=None) -> ()");
  ops.def(
      "fused_kimi_k3_mla_key_concat_ds_mla_insert("
      "Tensor! q, Tensor k_nope, Tensor k_pe, Tensor kv_c_normed, "
      "Tensor! k_out, Tensor! k_cache, Tensor slot_mapping, "
      "int cache_block_size, Tensor? position_ids=None, "
      "Tensor? cos_sin_cache=None) -> ()");
  ops.def(
      "fused_kimi_k3_mla_kv_concat(Tensor k_nope, Tensor k_pe, Tensor! k_out) "
      "-> ()");
  ops.def(
      "fused_kimi_k3_mla_kv_concat_quant_fp8("
      "Tensor k_nope, Tensor k_pe, Tensor v, Tensor! k_fp8, Tensor! v_fp8) "
      "-> ()");
  ops.def(
      "fused_kimi_k3_mla_qkv_quant_kv_cache_fp8_insert("
      "Tensor q, Tensor k_nope, Tensor k_pe, Tensor kv_c_normed, Tensor v, "
      "Tensor! q_fp8, Tensor! k_fp8, Tensor! v_fp8, Tensor! k_cache, "
      "Tensor slot_mapping, Tensor q_scale_inv, Tensor k_scale_inv, "
      "Tensor v_scale_inv, Tensor cache_scale_inv, int cache_block_size, "
      "Tensor? position_ids=None, Tensor? cos_sin_cache=None) -> ()");

  // Kimi-K3 MLA decode epilogue: concat mqa_q = [ql_nope | q_pe] and insert the
  // latent [kv_c_normed | k_pe] into the paged cache (bf16 / fp8 / fp8_ds_mla).
  ops.def(
      "fused_kimi_k3_mla_decode_q_concat_kv_cache_insert("
      "Tensor ql_nope, Tensor q_pe, Tensor kv_c_normed, Tensor k_pe, "
      "Tensor! mqa_q, Tensor! k_cache, Tensor slot_mapping, "
      "int cache_block_size, Tensor? position_ids=None, "
      "Tensor? cos_sin_cache=None) -> ()");
  ops.def(
      "fused_kimi_k3_mla_decode_q_concat_kv_cache_fp8_insert("
      "Tensor ql_nope, Tensor q_pe, Tensor kv_c_normed, Tensor k_pe, "
      "Tensor! mqa_q, Tensor! k_cache, Tensor slot_mapping, "
      "Tensor q_scale_inv, Tensor cache_scale_inv, int cache_block_size, "
      "Tensor? position_ids=None, Tensor? cos_sin_cache=None) -> ()");
  ops.def(
      "fused_kimi_k3_mla_decode_q_concat_ds_mla_insert("
      "Tensor ql_nope, Tensor q_pe, Tensor kv_c_normed, Tensor k_pe, "
      "Tensor! mqa_q, Tensor! k_cache, Tensor slot_mapping, "
      "int cache_block_size, Tensor? position_ids=None, "
      "Tensor? cos_sin_cache=None) -> ()");

#ifndef USE_ROCM
  ops.def(
      "minimax_allreduce_rms_qk("
      "Tensor qkv, Tensor norm_weight_q, Tensor norm_weight_k, "
      "Tensor workspace, int q_size, int kv_size, int rank, int nranks, "
      "float eps) -> (Tensor, Tensor)");
#endif

#ifndef USE_ROCM
  ops.def(
      "fused_qknorm_rope_cache("
      "Tensor! q_out, Tensor! k_out, Tensor! v_out, Tensor qkv, "
      "Tensor q_weight, Tensor k_weight, Tensor cos, Tensor sin, "
      "Tensor positions, Tensor slot_mapping, Tensor! k_cache, "
      "Tensor! v_cache, int head_dim, int num_q_heads, int num_kv_heads, "
      "int rotary_pairs, float epsilon, float norm_weight_bias, "
      "str kv_cache_dtype=\"auto\", float q_scale=1.0, "
      "Tensor? k_scale=None, Tensor? v_scale=None) -> ()");
#endif

  ops.def(
      "fused_muse_spark_qknorm_rope_kv_insert("
      "Tensor! qkv, Tensor positions, int num_heads, int num_kv_heads, "
      "int head_dim, float eps, Tensor? cos_sin_cache, int rotary_dim, "
      "Tensor? slot_mapping, Tensor!? kv_cache, int block_size, "
      "str kv_cache_dtype, Tensor? k_scale=None, Tensor? v_scale=None, "
      "Tensor!? q_fp8_out=None, Tensor? q_scale=None, "
      "Tensor? q_weight=None, Tensor? k_weight=None) -> ()");

  // Horizontally-fused MiniMax-M3 QK-norm + partial NeoX RoPE + KV-insert.
  ops.def(
      "fused_minimax_m3_qknorm_rope_kv_insert("
      "Tensor! qkv, Tensor q_norm_weight, Tensor k_norm_weight, "
      "Tensor cos_sin_cache, Tensor positions, int num_heads, "
      "int num_kv_heads, int rotary_dim, float eps, "
      "Tensor? index_q_norm_weight, Tensor? index_k_norm_weight, "
      "int num_index_heads, "
      "Tensor? slot_mapping, Tensor? index_slot_mapping, "
      "Tensor!? kv_cache, Tensor!? index_cache, "
      "int block_size, Tensor!? q_out, Tensor!? index_q_out, "
      "str kv_cache_dtype, bool skip_index_branch=False, "
      "Tensor!? q_fp8_out=None, float q_fp8_scale=1.0, "
      "Tensor? kv_k_scale=None, Tensor? kv_v_scale=None, "
      "bool write_qkv=True) -> ()");

  // MiniMax-M3 DSpark draft: Gemma k-norm + partial NeoX RoPE + K/V cache
  // insert for every draft layer's context K/V in one launch.
  ops.def(
      "fused_minimax_m3_dspark_context_kv("
      "Tensor all_kv, Tensor k_norm_weight, Tensor cos_sin_cache, "
      "Tensor positions, Tensor slot_mapping, Tensor! kv_cache, "
      "Tensor cache_offsets, Tensor k_scale, Tensor scale_offsets, "
      "int rotary_dim, float eps, str kv_cache_dtype) -> ()");

#ifdef VLLM_ENABLE_FUSED_KDA_DECODE
  ops.def(
      "fused_kda_decode("
      "Tensor x, Tensor weight, Tensor? bias, Tensor! conv_state, "
      "Tensor raw_g, Tensor raw_beta, Tensor A_log, Tensor dt_bias, "
      "Tensor state_indices, Tensor! state, Tensor! out, "
      "float? lower_bound=None, Tensor? output_gate=None, "
      "Tensor? norm_weight=None, float norm_eps=1e-5) -> ()");
#endif

#ifdef VLLM_ENABLE_FUSED_GDN_DECODE
  ops.def(
      "fused_gdn_decode_post_conv_mtp("
      "Tensor mixed_qkv, Tensor a, Tensor b, Tensor A_log, Tensor dt_bias, "
      "Tensor state_indices, Tensor cu_seqlens, Tensor num_accepted_tokens, "
      "Tensor! state, Tensor output_gate, Tensor norm_weight, Tensor! out, "
      "float scale, float norm_eps=1e-5, "
      "str output_gate_activation='silu', bool enable_pdl=False) -> ()");
#endif

#ifdef VLLM_ENABLE_FUSED_KDA_CHUNK
  ops.def(
      "fused_kda_prologue("
      "Tensor q, Tensor k, Tensor v, Tensor raw_g, Tensor raw_beta, "
      "Tensor A_log, Tensor dt_bias, Tensor! qg, Tensor! w, Tensor! u, "
      "Tensor! kg_t, Tensor! aqk, Tensor! decay, Tensor cu_seqlens, "
      "Tensor chunk_indices, Tensor? conv_weight, Tensor(e!)? conv_state, "
      "Tensor? conv_state_indices, Tensor? conv_has_initial_state, "
      "float scale, float lower_bound) -> ()");
  ops.def(
      "fused_kda_chunk("
      "Tensor qg, Tensor w, Tensor u, Tensor kg_t, Tensor aqk, Tensor decay, "
      "Tensor? initial_state, Tensor(a!)? final_state, Tensor! out, "
      "Tensor cu_seqlens, Tensor chunk_offsets, float scale, "
      "Tensor(b!)? group_state, int groups, "
      "Tensor(c!)? checkpoint_state=None, Tensor? checkpoint_offsets=None, "
      "Tensor? checkpoint_state_indices=None, Tensor(d!)? state_cache=None, "
      "Tensor? state_indices=None, Tensor? has_initial_state=None) -> ()");
#endif

#ifdef VLLM_ENABLE_BEAM_KERNELS
  // Beam's MNNVL all-reduce fused with its norm-residual-norm boundary.
  ops.def(
      "beam_allreduce_norm(Tensor input, Tensor residual, "
      "Tensor? post_weight, Tensor? next_weight, Tensor! hidden, "
      "Tensor!? normalized, int buffer_ptrs, Tensor! flags, "
      "int multicast_ptr, int local_ptr, int world, int rank, "
      "float post_eps, float next_eps, float x_scale, float r_scale, "
      "bool post_norm, bool next_norm, bool scaled, bool one_shot, "
      "bool small_batch, Tensor? experts, Tensor? expert_weights, "
      "Tensor? permutation, float routed_scale) -> ()");
  ops.def(
      "beam_allreduce(Tensor input, Tensor! output, int buffer_ptrs, "
      "Tensor! flags, int multicast_ptr, int world, int rank) -> ()");
#endif

#ifdef VLLM_ENABLE_ERGO_KERNELS
  // Ergo's MNNVL all-reduce fused with its sublayer boundary.
  ops.def(
      "ergo_allreduce_norm(Tensor branch, Tensor? shared, "
      "Tensor? shared_scale, Tensor post_weight, Tensor branch_coef, "
      "Tensor residual_coef, Tensor residual, Tensor next_weight, float eps, "
      "Tensor! residual_out, Tensor! next_input, Tensor!? next_q, "
      "Tensor!? next_scale, Tensor!? next_scale_swizzled, int buffer_ptrs, "
      "Tensor! flags, int multicast_ptr, int local_ptr, int world, int rank, "
      "bool one_shot) -> ()");
#endif

#ifdef VLLM_ENABLE_INKLING2_KERNELS
  // Inkling2's MNNVL all-reduce fused with its short conv and AttnRes mix.
  ops.def(
      "inkling2_allreduce_conv_mix(Tensor? x, Tensor? down, Tensor? src2dst, "
      "bool two_shot, int multicast_ptr, int local_ptr, int buffer_ptrs, "
      "Tensor! flags, int rank, int world, Tensor! cache, Tensor conv_weight, "
      "Tensor positions, Tensor seq_idx, Tensor slots, Tensor block_table, "
      "Tensor query_start, int stream_offset, int stream_width, "
      "float conv_scale, Tensor? residual, Tensor? addend, Tensor! conv_out, "
      "Tensor stack, Tensor? last, Tensor queries, Tensor? norm_weight, "
      "float eps, float norm_eps, Tensor! out) -> ()");
  // Its short conv and AttnRes mix on an already reduced input.
  ops.def(
      "inkling2_conv_mix(Tensor x, Tensor! cache, Tensor conv_weight, "
      "Tensor positions, Tensor seq_idx, Tensor slots, Tensor block_table, "
      "Tensor query_start, int stream_offset, int stream_width, "
      "float conv_scale, Tensor? residual, Tensor? addend, Tensor! conv_out, "
      "Tensor stack, Tensor? last, Tensor queries, Tensor? norm_weight, "
      "float eps, float norm_eps, Tensor! out) -> ()");
  // Its sequence-parallel collectives: the reduce-scatter of the partial
  // sums, and the conv + mix of a token shard that all-gathers the mixes.
  ops.def(
      "inkling2_seq_parallel_conv_mix(Tensor x, Tensor! cache, "
      "Tensor conv_weight, Tensor positions, Tensor seq_idx, Tensor slots, "
      "Tensor block_table, Tensor query_start, int stream_offset, "
      "int stream_width, float conv_scale, Tensor? residual, Tensor? addend, "
      "Tensor! conv_out, Tensor stack, Tensor? last, Tensor queries, "
      "Tensor norm_weight, float eps, float norm_eps, int token_base, "
      "int halo_rows, int out_bases, int out_offset, int world, "
      "int out_tokens, int rank, int gather_slot, Tensor! epochs, "
      "int staging_offset, int tail_rows, int align) -> ()");
  ops.def(
      "inkling2_reduce_scatter(int bases, Tensor! epochs, int rank, "
      "int world, int src_offset, int first, Tensor! out) -> ()");
#endif

#ifdef VLLM_ENABLE_QWEN4_EXP_HC_UP_GATE_MIX
  // SM100 only; impl registrations are in
  // csrc/qwen4_exp/hc_{up_gate_mix,down_silu}.cu.
  ops.def(
      "qwen4_exp_hc_up_gate_mix(Tensor! out, Tensor lowrank, Tensor xn, "
      "Tensor w_up) -> ()");
  ops.def(
      "qwen4_exp_hc_down_silu(Tensor! lowrank, Tensor! inj_out, Tensor xn, "
      "Tensor w_down) -> ()");
#endif

#ifdef VLLM_ENABLE_KIMI_K3_ATTN_RES
  ops.def(
      "kimi_k3_attn_res("
      "Tensor! prefix, Tensor? delta, Tensor! blocks, Tensor norm_weight, "
      "Tensor qk_weight, Tensor? output_norm_weight, Tensor! output, "
      "int num_blocks, "
      "int block_write_idx, float eps, "
      "float output_norm_eps) -> ()");
  ops.def(
      "kimi_k3_attn_res_snapshot("
      "Tensor! prefix, Tensor delta, Tensor blocks, Tensor rms, Tensor qk, "
      "Tensor norm, Tensor! output, Tensor! scales, Tensor! saved, "
      "int site, int count, bool mx, float eps, float out_eps) -> ()");
  ops.def("kimi_k3_tp8_min_rows() -> int");
  ops.def("kimi_k3_tp8_max_rows() -> int");
  ops.def(
      "kimi_k3_tp8_post("
      "Tensor! prefix, Tensor shard, Tensor blocks, Tensor rms, Tensor qk, "
      "Tensor norm, Tensor! output, Tensor! codes, Tensor! scales, Tensor! flags, "
      "int peers, int multicast, int local, int rank, int num_blocks, "
      "float eps, float out_eps) -> ()");
  ops.def(
      "kimi_k3_tp8_columns("
      "Tensor! prefix, Tensor shard, Tensor blocks, Tensor rms, Tensor qk, "
      "Tensor norm, Tensor! output, Tensor! codes, Tensor! scales, Tensor! flags, "
      "int peers, int multicast, int local, int rank, int num_blocks, "
      "float eps, float out_eps) -> ()");
  // [Kimi K3] K31_PF_ATTNRES: AttnRes + MXFP8 output epilogue.
  ops.def(
      "kimi_k3_attn_res_mxfp8("
      "Tensor! prefix, Tensor? delta, Tensor! blocks, Tensor norm_weight, "
      "Tensor qk_weight, Tensor output_norm_weight, Tensor!? output, "
      "Tensor! q_out, Tensor! q_sf, int num_blocks, int block_write_idx, "
      "float eps, float output_norm_eps) -> ()");
#endif

  // Apply repetition penalties to logits in-place.
  ops.def(
      "apply_repetition_penalties_(Tensor! logits, Tensor prompt_mask, "
      "Tensor output_mask, Tensor repetition_penalties) -> ()");

  // Optimized top-k per row operations.
  ops.def(
      "top_k_per_row_prefill(Tensor logits, Tensor rowStarts, Tensor rowEnds, "
      "Tensor! indices, int numRows, int stride0, "
      "int stride1, int topK) -> ()");

  ops.def(
      "top_k_per_row_decode(Tensor logits, int next_n, "
      "Tensor seq_lens, Tensor! indices, "
      "int numRows, int stride0, int stride1, int topK) -> ()");

#ifdef USE_ROCM
  ops.def(
      "top_k_per_row_decode_remap(Tensor logits, Tensor seq_lens, "
      "Tensor! indices, Tensor positions, int block) -> ()");
#endif

  ops.def(
      "persistent_topk(Tensor logits, Tensor lengths, Tensor! output, "
      "Tensor workspace, int k, int max_seq_len) -> ()");

#ifdef VLLM_ENABLE_COOPERATIVE_TOPK
  ops.def(
      "cooperative_topk(Tensor logits, Tensor lengths, Tensor! output, "
      "Tensor workspace, int k, int max_seq_len) -> ()");
#endif

  // Activation ops
  ops.def(
      "persistent_masked_m_silu_mul_quant(Tensor input, Tensor counts, Tensor! "
      "y_q, Tensor! y_s, bool use_ue8m0, float? clamp_limit=None) -> ()");
  ops.def("weak_ref_tensor(Tensor input) -> Tensor");

  ops.def(
      "muse_spark_mul_tanh_soft_cap(Tensor! out, Tensor input, "
      "float multiplier, float soft_cap_temp) -> ()");

  // Activation function used in SwiGLU.
  ops.def("silu_and_mul(Tensor! result, Tensor input) -> ()");

  ops.def("mul_and_silu(Tensor! out, Tensor input) -> ()");

  // SwiGLU activation with input clamping.
  // alpha scales the sigmoid (gate * sigmoid(alpha * gate)); beta is added to
  // the up half (up + beta). Defaults alpha=1.0, beta=0.0 give silu(gate)*up.
  ops.def(
      "silu_and_mul_with_clamp(Tensor! result, Tensor input, float limit, "
      "float alpha=1.0, float beta=0.0) -> ()");

  // SwiGLU activation with FP8 quantization.
  ops.def(
      "silu_and_mul_quant(Tensor! result, Tensor input, Tensor scale) -> ()");

  // Activation function used in GeGLU with `none` approximation.
  ops.def("gelu_and_mul(Tensor! out, Tensor input) -> ()");

  // Activation function used in GeGLU with `tanh` approximation.
  ops.def("gelu_tanh_and_mul(Tensor! out, Tensor input) -> ()");

  // FATReLU implementation.
  ops.def("fatrelu_and_mul(Tensor! out, Tensor input, float threshold) -> ()");

  ops.def(
      "swigluoai_and_mul(Tensor! out, Tensor input, float alpha=1.702, float "
      "limit=7.0) "
      "-> ()");

  // SituGLU implementation used in Kimi models.
  ops.def(
      "situ_and_mul(Tensor! out, Tensor input, float beta=1.0, float "
      "linear_beta=-1.0) -> ()");
  // Fused SituGLU activation + dynamic FP8 quantization for the Humming w2 path
  // (writes the fp8 down input and its float32 scale). group_size=0 ->
  // per-token scale [.., 1]; group_size=128 -> k-major block-FP8 scale [..,
  // d/128].
  ops.def(
      "situ_and_mul_quant(Tensor! out, Tensor! scale, Tensor input, "
      "float beta=1.0, float linear_beta=-1.0, int group_size=0, "
      "Tensor? num_valid_tokens=None, int topk=1) -> ()");
  ops.def(
      "masked_moe_activation(Tensor! out, Tensor input, Tensor "
      "valid_token_counts, str activation, float clamp_limit=0.0, float "
      "alpha=1.0, float beta=0.0, float situ_beta=1.0, float "
      "situ_linear_beta=-1.0) -> ()");

  // GELU implementation used in GPT-2.
  ops.def("gelu_new(Tensor! out, Tensor input) -> ()");

  // Approximate GELU implementation.
  ops.def("gelu_fast(Tensor! out, Tensor input) -> ()");

  // Quick GELU implementation.
  ops.def("gelu_quick(Tensor! out, Tensor input) -> ()");

  // relu(x)^2 activation from https://arxiv.org/abs/2109.08668v2
  ops.def("relu_squared(Tensor! out, Tensor input) -> ()");

  // Compute int8 quantized tensor for given scaling factor.
  ops.def(
      "static_scaled_int8_quant(Tensor! result, Tensor input, Tensor scale,"
      "Tensor? azp) -> ()");

  // Compute int8 quantized tensor and scaling factor
  ops.def(
      "dynamic_scaled_int8_quant(Tensor! result, Tensor input, Tensor! scale, "
      "Tensor!? azp) -> ()");

  // Compute FP8 quantized tensor for given scaling factor.
  // Supports per-tensor, per-channel, per-token, and arbitrary 2D group
  // scaling. Optional group_m/group_n specify the group shape explicitly;
  // required for 1D scales to disambiguate per-channel vs per-token.
  ops.def(
      "static_scaled_fp8_quant(Tensor! result, Tensor input, Tensor scale, "
      "int[]? group_shape=None) -> ()");

  // Compute dynamic-per-tensor FP8 quantized tensor and scaling factor.
  ops.def(
      "dynamic_scaled_fp8_quant(Tensor! result, Tensor input, Tensor! scale) "
      "-> "
      "()");

  // Compute dynamic-per-token FP8 quantized tensor and scaling factor.
  ops.def(
      "dynamic_per_token_scaled_fp8_quant(Tensor! result, Tensor input, "
      "Tensor! scale, Tensor? scale_ub) -> "
      "()");

  // Post processing for GPTQ.
  ops.def("gptq_shuffle(Tensor! q_weight, int bit) -> ()");

#ifndef USE_ROCM
  // GDN prefill: fused causal conv1d + post-conv prep
  ops.def(
      "gdn_prefill_conv(Tensor x, Tensor weight,"
      "Tensor! conv_states, Tensor query_start_loc,"
      "Tensor cache_indices, Tensor has_initial_state,"
      "Tensor a, Tensor b, Tensor A_log, Tensor dt_bias,"
      "Tensor! q, Tensor! k, Tensor! v, Tensor! g, Tensor! beta,"
      "int num_k_heads, int head_dim, bool output_g_exp,"
      "float beta_scale, int null_block_id) -> ()");
#endif  // USE_ROCM

  // LongCat n-gram embedding index kernel. All tensor args are marked mutable
  // to match the (non-const) stable-Tensor& C++ signature; only ne_token_table
  // and n_gram_ids are actually written in place.
  // Fused vocab-parallel embedding: gather the rows this rank owns and write
  // zeros for the rest, so the following all-reduce reconstructs the full
  // embedding.
  ops.def(
      "vocab_parallel_embedding(Tensor! out, Tensor input_ids, Tensor weight, "
      "int org_vocab_start_index, int org_vocab_end_index, "
      "int num_org_vocab_padding, int added_vocab_start_index, "
      "int added_vocab_end_index) -> ()");
  ops.def(
      "ngram_compute_n_gram_ids(int ne_n, int ne_k, Tensor(a!) ne_weights, "
      "Tensor(b!) ne_mods, Tensor(c!) exclusive_ne_embedder_size_sums, "
      "Tensor(d!) exclusive_req_len_sums, Tensor(e!) ne_token_table, "
      "Tensor(f!) row_indices, Tensor(g!) column_starts, "
      "Tensor(h!) n_gram_ids) -> ()");
}

STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, ops) {
#ifdef VLLM_ENABLE_FUSED_MQA_TOPK
  ops.impl("fused_mqa_topk_prefill", TORCH_BOX(&fused_mqa_topk_prefill));
#endif

  // LongCat n-gram embedding index kernel.
  ops.impl("ngram_compute_n_gram_ids", TORCH_BOX(&ngram_compute_n_gram_ids));
  ops.impl("vocab_parallel_embedding", TORCH_BOX(&vocab_parallel_embedding));

  // Per-token group quantization
  ops.impl("per_token_group_fp8_quant", TORCH_BOX(&per_token_group_quant_fp8));
  ops.impl("per_token_group_fp8_quant_packed",
           TORCH_BOX(&per_token_group_quant_8bit_packed));
  ops.impl("per_token_group_quant_int8",
           TORCH_BOX(&per_token_group_quant_int8));

#ifndef USE_ROCM
  // CUTLASS scaled_mm ops
  ops.impl("cutlass_scaled_mm", TORCH_BOX(&cutlass_scaled_mm));
  ops.impl("cutlass_scaled_mm_azp", TORCH_BOX(&cutlass_scaled_mm_azp));
  ops.impl("cutlass_moe_mm", TORCH_BOX(&cutlass_moe_mm));
  ops.impl("get_cutlass_moe_mm_data", TORCH_BOX(&get_cutlass_moe_mm_data));
  ops.impl("get_cutlass_moe_mm_problem_sizes_from_expert_offsets",
           TORCH_BOX(&get_cutlass_moe_mm_problem_sizes_from_expert_offsets));
  ops.impl("get_cutlass_batched_moe_mm_data",
           TORCH_BOX(&get_cutlass_batched_moe_mm_data));

  // FP4/NVFP4 ops
  ops.impl("cutlass_scaled_fp4_mm", TORCH_BOX(&cutlass_scaled_fp4_mm));
  ops.impl("scaled_fp4_quant", TORCH_BOX(&scaled_fp4_quant_func));
  ops.impl("scaled_fp4_quant.out", TORCH_BOX(&scaled_fp4_quant_out));
  ops.impl("scaled_fp4_experts_quant", TORCH_BOX(&scaled_fp4_experts_quant));
  ops.impl("silu_and_mul_scaled_fp4_experts_quant",
           TORCH_BOX(&silu_and_mul_scaled_fp4_experts_quant));
  ops.impl("silu_and_mul_nvfp4_quant", TORCH_BOX(&silu_and_mul_nvfp4_quant));
  // mxfp4_experts_quant: registered in mxfp4_experts_quant.cu (SM100 only).
  // W4A8 ops: registered in w4a8_mm_entry.cu / w4a8_grouped_mm_entry.cu.

  // AWQ ops
  ops.impl("awq_gemm", TORCH_BOX(&awq_gemm));
  ops.impl("awq_dequantize", TORCH_BOX(&awq_dequantize));

  // DSV3 fused A GEMM: conditionally compiled so impl registration is in
  // source file (dsv3_fused_a_gemm.cu)
#endif

  ops.impl("merge_attn_states", TORCH_BOX(&merge_attn_states));

  // Layernorm kernels (shared CUDA/ROCm)
  ops.impl("rms_norm", TORCH_BOX(&rms_norm));
  ops.impl("fused_add_rms_norm", TORCH_BOX(&fused_add_rms_norm));

  // Layernorm-quant kernels (shared CUDA/ROCm)
  ops.impl("rms_norm_static_fp8_quant", TORCH_BOX(&rms_norm_static_fp8_quant));
  ops.impl("fused_add_rms_norm_static_fp8_quant",
           TORCH_BOX(&fused_add_rms_norm_static_fp8_quant));

  // Fused layernorm + dynamic per-token quant kernels (shared CUDA/ROCm)
  ops.impl("rms_norm_dynamic_per_token_quant",
           TORCH_BOX(&rms_norm_dynamic_per_token_quant));
  ops.impl("rms_norm_per_block_quant", TORCH_BOX(&rms_norm_per_block_quant));
  ops.impl("silu_and_mul_per_block_quant",
           TORCH_BOX(&silu_and_mul_per_block_quant));

  // Positional encoding kernels (shared CUDA/ROCm)
  ops.impl("rotary_embedding", TORCH_BOX(&rotary_embedding));
  ops.impl("rotary_embedding_out", TORCH_BOX(&rotary_embedding_out));
  ops.impl("fused_qk_norm_rope", TORCH_BOX(&fused_qk_norm_rope));
  ops.impl("fused_deepseek_v4_kv_rope_insert",
           TORCH_BOX(&fused_deepseek_v4_kv_rope_insert));
  ops.impl("fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert",
           TORCH_BOX(&fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert));
  ops.impl(
      "fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert",
      TORCH_BOX(&fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert));
  ops.impl(
      "fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert",
      TORCH_BOX(&fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert));
  ops.impl("fused_kimi_k3_mla_key_concat_kv_cache_insert",
           TORCH_BOX(&fused_kimi_k3_mla_key_concat_kv_cache_insert));
  ops.impl("fused_kimi_k3_mla_key_concat_ds_mla_insert",
           TORCH_BOX(&fused_kimi_k3_mla_key_concat_ds_mla_insert));
  ops.impl("fused_kimi_k3_mla_kv_concat",
           TORCH_BOX(&fused_kimi_k3_mla_kv_concat));
  ops.impl("fused_kimi_k3_mla_kv_concat_quant_fp8",
           TORCH_BOX(&fused_kimi_k3_mla_kv_concat_quant_fp8));
  ops.impl("fused_kimi_k3_mla_qkv_quant_kv_cache_fp8_insert",
           TORCH_BOX(&fused_kimi_k3_mla_qkv_quant_kv_cache_fp8_insert));
  ops.impl("fused_kimi_k3_mla_decode_q_concat_kv_cache_insert",
           TORCH_BOX(&fused_kimi_k3_mla_decode_q_concat_kv_cache_insert));
  ops.impl("fused_kimi_k3_mla_decode_q_concat_kv_cache_fp8_insert",
           TORCH_BOX(&fused_kimi_k3_mla_decode_q_concat_kv_cache_fp8_insert));
  ops.impl("fused_kimi_k3_mla_decode_q_concat_ds_mla_insert",
           TORCH_BOX(&fused_kimi_k3_mla_decode_q_concat_ds_mla_insert));
#ifndef USE_ROCM
  ops.impl("minimax_allreduce_rms_qk", TORCH_BOX(&minimax_allreduce_rms_qk));
  ops.impl("fused_qknorm_rope_cache",
           TORCH_BOX(&vllm::fused_qknorm_rope_cache));
#endif
  ops.impl("fused_muse_spark_qknorm_rope_kv_insert",
           TORCH_BOX(&fused_muse_spark_qknorm_rope_kv_insert));
  ops.impl("fused_minimax_m3_qknorm_rope_kv_insert",
           TORCH_BOX(&fused_minimax_m3_qknorm_rope_kv_insert));
  ops.impl("fused_minimax_m3_dspark_context_kv",
           TORCH_BOX(&fused_minimax_m3_dspark_context_kv));
#ifdef VLLM_ENABLE_FUSED_KDA_DECODE
  ops.impl("fused_kda_decode", TORCH_BOX(&fused_kda_decode));
#endif

#ifdef VLLM_ENABLE_FUSED_GDN_DECODE
  ops.impl("fused_gdn_decode_post_conv_mtp",
           TORCH_BOX(&fused_gdn_decode_post_conv_mtp));
#endif

#ifdef VLLM_ENABLE_FUSED_KDA_CHUNK
  ops.impl("fused_kda_prologue", TORCH_BOX(&fused_kda_prologue));
  ops.impl("fused_kda_chunk", TORCH_BOX(&fused_kda_chunk));
#endif

#ifdef VLLM_ENABLE_BEAM_KERNELS
  ops.impl("beam_allreduce_norm", TORCH_BOX(&beam_allreduce_norm));
  ops.impl("beam_allreduce", TORCH_BOX(&beam_allreduce));
#endif
#ifdef VLLM_ENABLE_ERGO_KERNELS
  ops.impl("ergo_allreduce_norm", TORCH_BOX(&ergo_allreduce_norm));
#endif
#ifdef VLLM_ENABLE_INKLING2_KERNELS
  ops.impl("inkling2_allreduce_conv_mix",
           TORCH_BOX(&inkling2_allreduce_conv_mix));
  ops.impl("inkling2_conv_mix", TORCH_BOX(&inkling2_conv_mix));
  ops.impl("inkling2_seq_parallel_conv_mix",
           TORCH_BOX(&inkling2_seq_parallel_conv_mix));
  ops.impl("inkling2_reduce_scatter", TORCH_BOX(&inkling2_reduce_scatter));
#endif

#ifdef VLLM_ENABLE_KIMI_K3_ATTN_RES
  ops.impl("kimi_k3_attn_res", TORCH_BOX(&kimi_k3_attn_res));
  ops.impl("kimi_k3_attn_res_mxfp8", TORCH_BOX(&kimi_k3_attn_res_mxfp8));
  ops.impl("kimi_k3_attn_res_snapshot",
           TORCH_BOX(&kimi_k3_attn_res_snapshot));
  ops.impl("kimi_k3_tp8_post", TORCH_BOX(&kimi_k3_tp8_post));
  ops.impl("kimi_k3_tp8_columns", TORCH_BOX(&kimi_k3_tp8_columns));
#endif

  // Sampler kernels (shared CUDA/ROCm)
  ops.impl("apply_repetition_penalties_",
           TORCH_BOX(&apply_repetition_penalties_));
  ops.impl("top_k_per_row_prefill", TORCH_BOX(&top_k_per_row_prefill));
  ops.impl("top_k_per_row_decode", TORCH_BOX(&top_k_per_row_decode));
#ifdef USE_ROCM
  ops.impl("top_k_per_row_decode_remap",
           TORCH_BOX(&top_k_per_row_decode_remap));
#endif
  ops.impl("persistent_topk", TORCH_BOX(&persistent_topk));
#ifdef VLLM_ENABLE_COOPERATIVE_TOPK
  ops.impl("cooperative_topk", TORCH_BOX(&cooperative_topk));
#endif

  // Activation kernels (shared CUDA/ROCm)
  ops.impl("persistent_masked_m_silu_mul_quant",
           TORCH_BOX(&persistent_masked_m_silu_mul_quant));
  ops.impl("weak_ref_tensor", TORCH_BOX(&weak_ref_tensor));
  ops.impl("silu_and_mul_quant", TORCH_BOX(&silu_and_mul_quant));
  ops.impl("muse_spark_mul_tanh_soft_cap",
           TORCH_BOX(&muse_spark_mul_tanh_soft_cap));
  ops.impl("silu_and_mul", TORCH_BOX(&silu_and_mul));
  ops.impl("mul_and_silu", TORCH_BOX(&mul_and_silu));
  ops.impl("gelu_and_mul", TORCH_BOX(&gelu_and_mul));
  ops.impl("gelu_tanh_and_mul", TORCH_BOX(&gelu_tanh_and_mul));
  ops.impl("fatrelu_and_mul", TORCH_BOX(&fatrelu_and_mul));
  ops.impl("swigluoai_and_mul", TORCH_BOX(&swigluoai_and_mul));
  ops.impl("situ_and_mul", TORCH_BOX(&situ_and_mul));
  ops.impl("situ_and_mul_quant", TORCH_BOX(&situ_and_mul_quant));
  ops.impl("masked_moe_activation", TORCH_BOX(&masked_moe_activation));
  ops.impl("gelu_new", TORCH_BOX(&gelu_new));
  ops.impl("gelu_fast", TORCH_BOX(&gelu_fast));
  ops.impl("gelu_quick", TORCH_BOX(&gelu_quick));
  ops.impl("relu_squared", TORCH_BOX(&relu_squared));
  ops.impl("silu_and_mul_with_clamp", TORCH_BOX(&silu_and_mul_clamp));

  // INT8 quantization kernels
  ops.impl("static_scaled_int8_quant", TORCH_BOX(&static_scaled_int8_quant));
  ops.impl("dynamic_scaled_int8_quant", TORCH_BOX(&dynamic_scaled_int8_quant));

  // FP8 quantization kernels
  ops.impl("static_scaled_fp8_quant", TORCH_BOX(&static_scaled_fp8_quant));
  ops.impl("dynamic_scaled_fp8_quant", TORCH_BOX(&dynamic_scaled_fp8_quant));
  ops.impl("dynamic_per_token_scaled_fp8_quant",
           TORCH_BOX(&dynamic_per_token_scaled_fp8_quant));

  // GPTQ kernels
  ops.impl("gptq_shuffle", TORCH_BOX(&gptq_shuffle));
#ifndef USE_ROCM
  ops.impl("gdn_prefill_conv", TORCH_BOX(&gdn_prefill_conv));
#endif  // USE_ROCM
}

STABLE_TORCH_LIBRARY_IMPL(_C, CPU, ops) {
  ops.impl("get_cuda_view_from_cpu_tensor",
           TORCH_BOX(&get_cuda_view_from_cpu_tensor));
}

STABLE_TORCH_LIBRARY_FRAGMENT(_C_cuda_utils, cuda_utils) {
  cuda_utils.def("get_device_attribute(int attribute, int device_id) -> int");
  cuda_utils.def(
      "get_max_shared_memory_per_block_device_attribute(int device_id) -> int");
}

STABLE_TORCH_LIBRARY_IMPL(_C_cuda_utils, CompositeExplicitAutograd,
                          cuda_utils) {
  cuda_utils.impl("get_device_attribute", TORCH_BOX(&get_device_attribute));
  cuda_utils.impl("get_max_shared_memory_per_block_device_attribute",
                  TORCH_BOX(&get_max_shared_memory_per_block_device_attribute));
}

// These capability-check functions take only primitive args (no tensors), so
// there is no device to dispatch on. CompositeExplicitAutograd makes them
// available for all backends. This is the stable ABI equivalent of calling
// ops.impl("op_name", &func) without a dispatch key in the non-stable API.
STABLE_TORCH_LIBRARY_IMPL(_C, CompositeExplicitAutograd, ops) {
#ifndef USE_ROCM
  ops.impl("cutlass_scaled_mm_supports_fp8",
           TORCH_BOX(&cutlass_scaled_mm_supports_fp8));
  ops.impl("cutlass_group_gemm_supported",
           TORCH_BOX(&cutlass_group_gemm_supported));
  ops.impl("cutlass_scaled_mm_supports_block_fp8",
           TORCH_BOX(&cutlass_scaled_mm_supports_block_fp8));
  ops.impl("cutlass_scaled_mm_supports_fp4",
           TORCH_BOX(&cutlass_scaled_mm_supports_fp4));
#endif
#ifdef VLLM_ENABLE_KIMI_K3_ATTN_RES
  ops.impl("kimi_k3_tp8_min_rows", TORCH_BOX(&kimi_k3_tp8_min_rows));
  ops.impl("kimi_k3_tp8_max_rows", TORCH_BOX(&kimi_k3_tp8_max_rows));
#endif
}

// Cache ops
STABLE_TORCH_LIBRARY_FRAGMENT(_C_cache_ops, ops) {
  // Swap in (out) the cache blocks from src to dst.
  ops.def(
      "swap_blocks(Tensor src, Tensor! dst,"
      "            int block_size_in_bytes, Tensor block_mapping) -> ()");

  // Batch swap: submit all block copies in a single driver call.
  ops.def(
      "swap_blocks_batch(Tensor src_ptrs, Tensor dst_ptrs,"
      "                  Tensor sizes,"
      "                  bool is_src_access_order_any=False) -> ()");

  // Reshape the key and value tensors and cache them.
  ops.def(
      "reshape_and_cache(Tensor key, Tensor value,"
      "                  Tensor! key_cache, Tensor! value_cache,"
      "                  Tensor slot_mapping,"
      "                  str kv_cache_dtype,"
      "                  Tensor k_scale, Tensor v_scale,"
      "                  bool interleaved_v=False) -> ()");

  // Reshape the key and value tensors and cache them.
  ops.def(
      "reshape_and_cache_flash(Tensor key, Tensor value,"
      "                        Tensor! key_cache,"
      "                        Tensor! value_cache,"
      "                        Tensor slot_mapping,"
      "                        str kv_cache_dtype,"
      "                        Tensor k_scale, Tensor v_scale) -> ()");

  // Concat kv_c and k_pe and cache them.
  ops.def(
      "concat_and_cache_mla(Tensor kv_c, Tensor k_pe,"
      "                     Tensor! kv_cache,"
      "                     Tensor slot_mapping,"
      "                     str kv_cache_dtype,"
      "                     Tensor scale,"
      "                     bool skip_scale=False) -> ()");

  // Grouped concat_and_cache_mla across all layers. Each layer's cache base
  // pointer and optional plain-FP8 scale are read from device tensors.
  ops.def(
      "concat_and_cache_mla_grouped(Tensor kv_c, Tensor k_pe,"
      "                             Tensor kv_cache_ptrs,"
      "                             Tensor slot_mapping,"
      "                             int block_size, int block_stride,"
      "                             int entry_stride,"
      "                             Tensor? kv_scales=None,"
      "                             str kv_cache_dtype='auto') -> ()");

  ops.def(
      "hisparse_resolve_residency(Tensor host_cache,"
      "                 Tensor! hot_cache,"
      "                 Tensor hot_block_table,"
      "                 Tensor global_indices,"
      "                 Tensor! hot_indices,"
      "                 Tensor! device_global_indices,"
      "                 Tensor! lru_slots,"
      "                 Tensor? request_state_indices,"
      "                 int hot_buffer_stride,"
      "                 int max_union_rows,"
      "                 Tensor(a!)? stats=None,"
      "                 Tensor(b!)? attention_indices=None,"
      "                 int attention_block_stride=0,"
      "                 Tensor? request_ids=None,"
      "                 Tensor? host_block_table=None,"
      "                 int host_block_size=0,"
      "                 Tensor(c!)? valid_counts=None,"
      "                 Tensor(d!)? swap_host_physical_rows=None,"
      "                 Tensor(e!)? swap_device_physical_rows=None,"
      "                 Tensor(f!)? swap_counts=None,"
      "                 Tensor? device_block_table=None,"
      "                 int device_block_size=0,"
      "                 Tensor? num_valid_rows=None) -> ()");

  ops.def(
      "hisparse_invalidate_written_slots(Tensor device_global_indices_ptrs,"
      "                                   Tensor request_state_indices,"
      "                                   Tensor req_id_per_token,"
      "                                   Tensor written_slots,"
      "                                   int num_state_rows,"
      "                                   int hot_buffer_stride) -> ()");

  ops.def(
      "hisparse_gather_plan(Tensor host_cache,"
      "                     Tensor! hot_cache,"
      "                     Tensor global_indices,"
      "                     Tensor hot_indices,"
      "                     Tensor miss_mask) -> ()");

  ops.def(
      "hisparse_gather_compact(Tensor host_cache,"
      "                        Tensor! hot_cache,"
      "                        Tensor miss_global_indices,"
      "                        Tensor miss_hot_indices,"
      "                        Tensor miss_counts) -> ()");

  // Rotate Q and K, then write to kv cache for MLA
  ops.def(
      "concat_and_cache_mla_rope_fused("
      "                     Tensor positions,"
      "                     Tensor! q_pe,"
      "                     Tensor! k_pe,"
      "                     Tensor kv_c,"
      "                     Tensor cos_sin_cache,"
      "                     bool is_neox,"
      "                     Tensor slot_mapping,"
      "                     Tensor! kv_cache,"
      "                     str kv_cache_dtype,"
      "                     Tensor kv_cache_scale) -> ()");

  // Convert the key and value cache to fp8 data type.
  ops.def(
      "convert_fp8(Tensor! dst_cache, Tensor src_cache, float scale, "
      "str kv_cache_dtype) -> ()");

  // Gather cache blocks from src_cache to dst, dequantizing from
  // src_cache's dtype to dst's dtype if necessary.
  ops.def(
      "gather_and_maybe_dequant_cache(Tensor src_cache, Tensor! dst, "
      "                               Tensor block_table, Tensor cu_seq_lens, "
      "                               Tensor token_to_seq, "
      "                               int num_tokens, "
      "                               str kv_cache_dtype, "
      "                               Tensor scale, Tensor? seq_starts) -> ()");

  ops.def(
      "cp_gather_cache(Tensor src_cache, Tensor! dst, Tensor block_table, "
      "Tensor cu_seq_lens, int batch_size, Tensor? seq_starts) -> ()");

  ops.def(
      "cp_gather_and_upconvert_fp8_kv_cache(Tensor src_cache, Tensor! dst, "
      "Tensor block_table, Tensor workspace_starts, int batch_size, Tensor? "
      "seq_starts, Tensor? host_cache=None, Tensor? host_row_ids=None, Tensor? "
      "device_row_ids=None) -> ()");

  ops.def(
      "cp_gather_and_upconvert_nvfp4_kv_cache(Tensor src_cache, Tensor! dst, "
      "Tensor block_table, Tensor workspace_starts, int batch_size, Tensor? "
      "seq_starts=None, str kv_cache_dtype=\"nvfp4_ds_mla\", Tensor? "
      "scale=None) -> ()");

  ops.def(
      "indexer_k_quant_and_cache(Tensor k, Tensor! kv_cache, Tensor "
      "slot_mapping, "
      "int quant_block_size, str kv_cache_dtype) -> ()");

  ops.def("concat_mla_q(Tensor ql_nope, Tensor q_pe, Tensor! q_out) -> ()");

  ops.def(
      "cp_gather_indexer_k_quant_cache(Tensor kv_cache, Tensor! dst_k, Tensor! "
      "dst_scale, Tensor block_table, Tensor cu_seq_lens) -> ()");
}

STABLE_TORCH_LIBRARY_FRAGMENT(_C_custom_ar, custom_ar) {
  custom_ar.def(
      "init_custom_ar(int[] ipc_tensors, Tensor rank_data, "
      "int rank, bool fully_connected) -> int");
  custom_ar.def(
      "all_reduce(int fa, Tensor inp, Tensor! out, int reg_buffer, "
      "int reg_buffer_sz_bytes) -> ()");
  custom_ar.def("dispose(int fa) -> ()");
  custom_ar.def("meta_size() -> int");
  custom_ar.def("register_buffer(int fa, int[] ipc_tensors) -> ()");
  custom_ar.def("get_graph_buffer_ipc_meta(int fa) -> (int[], int[])");
  custom_ar.def(
      "register_graph_buffers(int fa, int[][] handles, int[][] offsets) -> ()");
  custom_ar.def("allocate_shared_buffer_and_handle(int size) -> (int, Tensor)");
  custom_ar.def("open_mem_handle(Tensor mem_handle) -> int");
  custom_ar.def("free_shared_buffer(int ptr) -> ()");
}

STABLE_TORCH_LIBRARY_IMPL(_C_custom_ar, CUDA, custom_ar) {
  custom_ar.impl("init_custom_ar", TORCH_BOX(&init_custom_ar));
  custom_ar.impl("all_reduce", TORCH_BOX(&all_reduce));
}

STABLE_TORCH_LIBRARY_IMPL(_C_custom_ar, CPU, custom_ar) {
  custom_ar.impl("open_mem_handle", TORCH_BOX(&open_mem_handle));
}

STABLE_TORCH_LIBRARY_IMPL(_C_custom_ar, CompositeExplicitAutograd, custom_ar) {
  custom_ar.impl("dispose", TORCH_BOX(&dispose));
  custom_ar.impl("meta_size", TORCH_BOX(&meta_size));
  custom_ar.impl("register_buffer", TORCH_BOX(&register_buffer));
  custom_ar.impl("get_graph_buffer_ipc_meta",
                 TORCH_BOX(&get_graph_buffer_ipc_meta));
  custom_ar.impl("register_graph_buffers", TORCH_BOX(&register_graph_buffers));
  custom_ar.impl("allocate_shared_buffer_and_handle",
                 TORCH_BOX(&allocate_shared_buffer_and_handle));
  custom_ar.impl("free_shared_buffer", TORCH_BOX(&free_shared_buffer));
}

STABLE_TORCH_LIBRARY_IMPL(_C_cache_ops, CPU, ops) {
  ops.impl("swap_blocks_batch", TORCH_BOX(&swap_blocks_batch));
}

STABLE_TORCH_LIBRARY_IMPL(_C_cache_ops, CUDA, ops) {
  ops.impl("swap_blocks", TORCH_BOX(&swap_blocks));
  ops.impl("reshape_and_cache", TORCH_BOX(&reshape_and_cache));
  ops.impl("reshape_and_cache_flash", TORCH_BOX(&reshape_and_cache_flash));
  ops.impl("concat_and_cache_mla", TORCH_BOX(&concat_and_cache_mla));
  ops.impl("concat_and_cache_mla_grouped",
           TORCH_BOX(&concat_and_cache_mla_grouped));

  ops.impl("hisparse_resolve_residency",
           TORCH_BOX(&hisparse_resolve_residency));
  ops.impl("hisparse_invalidate_written_slots",
           TORCH_BOX(&hisparse_invalidate_written_slots));
  ops.impl("hisparse_gather_plan", TORCH_BOX(&hisparse_gather_plan));
  ops.impl("hisparse_gather_compact", TORCH_BOX(&hisparse_gather_compact));
  ops.impl("concat_and_cache_mla_rope_fused",
           TORCH_BOX(&concat_and_cache_mla_rope_fused));
  ops.impl("convert_fp8", TORCH_BOX(&convert_fp8));
  ops.impl("gather_and_maybe_dequant_cache",
           TORCH_BOX(&gather_and_maybe_dequant_cache));
  ops.impl("cp_gather_cache", TORCH_BOX(&cp_gather_cache));
  ops.impl("cp_gather_and_upconvert_fp8_kv_cache",
           TORCH_BOX(&cp_gather_and_upconvert_fp8_kv_cache));
  ops.impl("cp_gather_and_upconvert_nvfp4_kv_cache",
           TORCH_BOX(&cp_gather_and_upconvert_nvfp4_kv_cache));
  ops.impl("indexer_k_quant_and_cache", TORCH_BOX(&indexer_k_quant_and_cache));
  ops.impl("concat_mla_q", TORCH_BOX(&concat_mla_q));
  ops.impl("cp_gather_indexer_k_quant_cache",
           TORCH_BOX(&cp_gather_indexer_k_quant_cache));
}

REGISTER_EXTENSION(_C_stable_libtorch)
