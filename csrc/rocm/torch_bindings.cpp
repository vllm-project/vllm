#include "core/registration.h"
#include "rocm/ops.h"

// Note on op signatures:
// The X_meta signatures are for the meta functions corresponding to op X.
// They must be kept in sync with the signature for X. Generally, only
// functions that return Tensors require a meta function.
//
// See the following links for detailed docs on op registration and function
// schemas.
// https://docs.google.com/document/d/1_W62p8WJOQQUzPsJYa7s701JXt0qf2OfLub2sbkHOaU/edit#heading=h.ptttacy8y1u9
// https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/README.md#annotations

TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, rocm_ops) {
  // vLLM custom ops for rocm

// skinny_gemms.cu (LLMM1/wvSplitK/wvSplitKrc/wvSplitKQ) is excluded on gfx1250
// (gfx9/gfx11 ISA, unsupported there); skip these registrations to avoid
// undefined symbols. vLLM uses default/Triton GEMM for these ops on gfx1250.
#ifndef VLLM_SKIP_SKINNY_GEMMS
  // Custom gemm op for matrix-vector multiplication
  rocm_ops.def(
      "LLMM1(Tensor in_a, Tensor in_b, int rows_per_block) -> "
      "Tensor");
  rocm_ops.impl("LLMM1", torch::kCUDA, &LLMM1);

  // Custom gemm op for skinny matrix-matrix multiplication
  rocm_ops.def(
      "wvSplitK(Tensor in_a, Tensor in_b, Tensor? in_bias, int CuCount) -> "
      "Tensor");
  rocm_ops.impl("wvSplitK", torch::kCUDA, &wvSplitK);

  // W4A16 grouped skinny GEMM: packed int4 weights, per-group scales,
  // optional zero points [M/8, K/group_size] int32 for asymmetric
  // quantization
  rocm_ops.def(
      "wvSplitK_int4_g(Tensor in_a, Tensor in_b, Tensor in_scale, "
      "Tensor? in_zero_points, Tensor? in_bias, int CuCount, "
      "int group_size) -> Tensor");
  rocm_ops.impl("wvSplitK_int4_g", torch::kCUDA, &wvSplitK_int4_g);

  // Custom gemm op for skinny matrix-matrix multiplication
  rocm_ops.def(
      "wvSplitKrc(Tensor in_a, Tensor in_b, Tensor? in_bias, int CuCount) -> "
      "Tensor");
  rocm_ops.impl("wvSplitKrc", torch::kCUDA, &wvSplitKrc);

  // wvSplitK for fp8
  rocm_ops.def(
      "wvSplitKQ(Tensor in_a, Tensor in_b, Tensor? in_bias, Tensor! out_c, "
      "Tensor scale_a, "
      "          Tensor scale_b, int CuCount) -> ()");
  rocm_ops.impl("wvSplitKQ", torch::kCUDA, &wvSplitKQ);
#endif  // VLLM_SKIP_SKINNY_GEMMS

#ifdef VLLM_ROCM_GFX1100
  // MXFP4 weights x int8 activations GEMV for RDNA3/RDNA3.5 (gfx11) decode,
  // 1 <= M <= 8. Weights [N, K/2] uint8 E2M1, scales [N, K/32] uint8 E8M0.
  rocm_ops.def(
      "mxfp4_w4a8_gemv_rdna3(Tensor a, Tensor b_q, Tensor b_scale) -> Tensor");
  rocm_ops.impl("mxfp4_w4a8_gemv_rdna3", torch::kCUDA, &mxfp4_w4a8_gemv_rdna3);

  // W4A16 GPTQ kernels for AMD RDNA3 (gfx1100).
  rocm_ops.def(
      "gptq_gemm_rdna3(Tensor a, Tensor b_q_weight, Tensor b_qzeros, "
      "Tensor b_scales, bool use_v2_format) -> Tensor");
  rocm_ops.impl("gptq_gemm_rdna3", torch::kCUDA, &gptq_gemm_rdna3);

  rocm_ops.def(
      "gptq_gemm_rdna3_wmma(Tensor a, Tensor b_q_weight, Tensor b_qzeros, "
      "Tensor b_scales, bool use_v2_format) -> Tensor");
  rocm_ops.impl("gptq_gemm_rdna3_wmma", torch::kCUDA, &gptq_gemm_rdna3_wmma);

  rocm_ops.def(
      "moe_gptq_gemm_rdna3(Tensor a, Tensor! c, Tensor b_q_weight, "
      "Tensor b_scales, Tensor b_qzeros, Tensor topk_weights, "
      "Tensor sorted_token_ids, Tensor expert_ids, "
      "Tensor num_tokens_post_padded, "
      "int top_k, int block_size_m, bool mul_topk_weight, "
      "int output_topk, bool use_v2_format) -> ()");
  rocm_ops.impl("moe_gptq_gemm_rdna3", torch::kCUDA, &moe_gptq_gemm_rdna3);

  // Octave-W3 experts: 3-bit Lloyd-Max codes, fp16 group scales, input
  // rotated by a block Hadamard of size `had` inside the kernel.
  rocm_ops.def(
      "moe_octw3_gemm_rdna3(Tensor a, Tensor! c, Tensor w, Tensor scales, "
      "Tensor topk_weights, Tensor sorted_token_ids, Tensor expert_ids, "
      "Tensor num_tokens_post_padded, int top_k, int block_size_m, "
      "bool mul_topk_weight, int output_topk, int had) -> ()");
  rocm_ops.impl("moe_octw3_gemm_rdna3", torch::kCUDA, &moe_octw3_gemm_rdna3);

  // Octave-W3 prefill path: rotate the input once, then a WMMA GEMM per
  // expert token block.
  rocm_ops.def(
      "octw3_rotate_rdna3(Tensor x, Tensor! y, bool silu_mul, int had) -> ()");
  rocm_ops.impl("octw3_rotate_rdna3", torch::kCUDA, &octw3_rotate_rdna3);
  rocm_ops.def(
      "moe_octw3_wmma_gemm_rdna3(Tensor a, Tensor! c, Tensor w, "
      "Tensor scales, Tensor topk_weights, Tensor sorted_token_ids, "
      "Tensor expert_ids, Tensor num_tokens_post_padded, int a_div, "
      "int output_topk, int block_size_m) -> ()");
  rocm_ops.impl("moe_octw3_wmma_gemm_rdna3", torch::kCUDA,
                &moe_octw3_wmma_gemm_rdna3);
  rocm_ops.def(
      "moe_q4_wmma_gemm_rdna3(Tensor a, Tensor! c, Tensor w, Tensor scales, "
      "Tensor qzeros, Tensor topk_weights, Tensor sorted_token_ids, "
      "Tensor expert_ids, Tensor num_tokens_post_padded, int a_div, "
      "int output_topk, int block_size_m, bool use_v2_format) -> ()");
  rocm_ops.impl("moe_q4_wmma_gemm_rdna3", torch::kCUDA,
                &moe_q4_wmma_gemm_rdna3);

  // qwen4_exp QSA indexer scores (prefill-sized row counts).
  rocm_ops.def(
      "qsa_index_scores_rdna3(Tensor q, Tensor k_cache, Tensor page_table, "
      "Tensor token_to_req, Tensor query_positions, Tensor sequence_lengths, "
      "Tensor! visible, Tensor! logits, int compress_ratio, float divisor) "
      "-> ()");
  rocm_ops.impl("qsa_index_scores_rdna3", torch::kCUDA,
                &qsa_index_scores_rdna3);

  // qwen4_exp QSA indexer Gemma RMSNorm + (M)RoPE of the index heads.
  rocm_ops.def(
      "qsa_norm_rope_rdna3(Tensor x, Tensor! out, Tensor weight, "
      "Tensor positions, Tensor cos_sin_cache, float eps, int rotary_dim, "
      "int section_t, int section_h, int section_w, bool interleaved) -> ()");
  rocm_ops.impl("qsa_norm_rope_rdna3", torch::kCUDA, &qsa_norm_rope_rdna3);

  // Gated shared expert: out *= sigmoid(x . w), one launch.
  rocm_ops.def(
      "shared_expert_gate_rdna3(Tensor! out, Tensor x, Tensor weight) -> ()");
  rocm_ops.impl("shared_expert_gate_rdna3", torch::kCUDA,
                &shared_expert_gate_rdna3);

  // Top-k / top-p masking of rows sampled from gathered top-k logits.
  rocm_ops.def(
      "topk_topp_candidates(Tensor! logits, Tensor ids, Tensor top_k, "
      "Tensor? top_p) -> ()");
  rocm_ops.impl("topk_topp_candidates", torch::kCUDA, &topk_topp_candidates);
  // Vocab-parallel top-k of fp16 logits as packed (value, id) entries.
  rocm_ops.def(
      "topk_local_packed(Tensor logits, int k, int id_offset, Tensor! cand, "
      "Tensor! counters, Tensor! out) -> ()");
  rocm_ops.impl("topk_local_packed", torch::kCUDA, &topk_local_packed);
  rocm_ops.def(
      "topk_merge_packed(Tensor gathered, int ranks, Tensor! ids, "
      "Tensor! values) -> ()");
  rocm_ops.impl("topk_merge_packed", torch::kCUDA, &topk_merge_packed);
  // MoE decode tail: top-k routing, gated shared expert, workspace zeroing.
  rocm_ops.def(
      "moe_decode_tail_rdna3(Tensor logits, Tensor gate_up, Tensor x, "
      "Tensor w_gate, Tensor w_down, Tensor! out, Tensor! topk_w, "
      "Tensor! topk_ids, Tensor! zero_buf, bool renormalize) -> ()");
  rocm_ops.impl("moe_decode_tail_rdna3", torch::kCUDA, &moe_decode_tail_rdna3);
  rocm_ops.def(
      "moe_octw3_gemm_f32_rdna3(Tensor a, Tensor! c, Tensor! out16, "
      "Tensor! counters, Tensor w, Tensor scales, Tensor topk_weights, "
      "Tensor sorted_token_ids, Tensor expert_ids, "
      "Tensor num_tokens_post_padded, int top_k, bool mul_topk_weight, "
      "int output_topk, int had) -> ()");
  rocm_ops.impl("moe_octw3_gemm_f32_rdna3", torch::kCUDA,
                &moe_octw3_gemm_f32_rdna3);

  // qwen4_exp HyperConnection combine_and_mix for decode (1 <= M <= 8).
  rocm_ops.def(
      "qwen4_hc_combine_mix(Tensor h, Tensor block_out, Tensor inj, "
      "Tensor norm_w, Tensor wd, Tensor wu, float eps) -> Tensor[]");
  rocm_ops.impl("qwen4_hc_combine_mix", torch::kCUDA, &qwen4_hc_combine_mix);
  rocm_ops.def("qwen4_hc_mix_xn(Tensor xn, Tensor wd, Tensor wu) -> Tensor[]");
  rocm_ops.impl("qwen4_hc_mix_xn", torch::kCUDA, &qwen4_hc_mix_xn);
  rocm_ops.def("qwen4_hc_up_mix(Tensor dl, Tensor xn, Tensor wu) -> Tensor[]");
  rocm_ops.impl("qwen4_hc_up_mix", torch::kCUDA, &qwen4_hc_up_mix);

  // fp16 GEMM for 1..32 tokens, every weight byte read once (WMMA).
  rocm_ops.def("skinny_wmma_f16(Tensor x, Tensor w, int split) -> Tensor");
  rocm_ops.impl("skinny_wmma_f16", torch::kCUDA, &skinny_wmma_f16);
#endif

  // Custom attention op
  // Compute the attention between an input query and the cached
  // keys/values using PagedAttention.
  rocm_ops.def(
      "paged_attention(Tensor! out, Tensor exp_sums,"
      "                Tensor max_logits, Tensor tmp_out,"
      "                Tensor query, Tensor key_cache,"
      "                Tensor value_cache, int num_kv_heads,"
      "                float scale, Tensor block_tables,"
      "                Tensor seq_lens,"
      "                Tensor? query_start_loc,"
      "                int block_size,"
      "                int max_seq_len,"
      "                Tensor? alibi_slopes,"
      "                str kv_cache_dtype,"
      "                Tensor k_scale, Tensor v_scale,"
      "                Tensor? fp8_out_scale,"
      "                str mfma_type,"
      "                bool use_interleaved_v_cache=False) -> ()");
  rocm_ops.impl("paged_attention", torch::kCUDA, &paged_attention);
}

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
