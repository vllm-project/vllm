// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Register ROCm ops under torch.ops._rocm_C in the shared GPU extension.
#include <torch/csrc/stable/library.h>

#include "ops.h"

STABLE_TORCH_LIBRARY_FRAGMENT(_rocm_C, rocm_ops) {
// The skinny GEMM sources (csrc/rocm/skinny_gemms*.cu) are excluded on gfx1250
// (gfx9/gfx11 ISA, unsupported there); skip these registrations to avoid
// undefined symbols. vLLM uses default/Triton GEMM for these ops on gfx1250.
#ifndef VLLM_SKIP_SKINNY_GEMMS
  // Custom gemm op for matrix-vector multiplication
  rocm_ops.def(
      "LLMM1(Tensor in_a, Tensor in_b, int rows_per_block) -> "
      "Tensor");

  // Custom gemm op for skinny matrix-matrix multiplication
  rocm_ops.def(
      "wvSplitK(Tensor in_a, Tensor in_b, Tensor? in_bias, int CuCount) -> "
      "Tensor");

  // W4A16 grouped skinny GEMM: packed int4 weights, per-group scales,
  // optional zero points [M/8, K/group_size] int32 for asymmetric
  // quantization
  rocm_ops.def(
      "wvSplitK_int4_g(Tensor in_a, Tensor in_b, Tensor in_scale, "
      "Tensor? in_zero_points, Tensor? in_bias, int CuCount, "
      "int group_size) -> Tensor");

  // W8A16 skinny GEMM: int8 weights [M, K], scale [M] or [M, K/group_size]
  rocm_ops.def(
      "wvSplitK_int8(Tensor in_a, Tensor in_b, Tensor in_scale, "
      "Tensor? in_bias, int CuCount) -> Tensor");

  // Fused MoE variant of wvSplitK_int4_g for decode: one launch over all
  // expert blocks, symmetric weights only
  rocm_ops.def(
      "fused_moe_wvSplitK_int4_gemm(Tensor a, Tensor w, Tensor scales, "
      "Tensor! c, Tensor expert_ids, Tensor? sorted_token_ids, "
      "int block_size_m, int top_k, int CuCount, int group_size) -> ()");

  // Custom gemm op for skinny matrix-matrix multiplication
  rocm_ops.def(
      "wvSplitKrc(Tensor in_a, Tensor in_b, Tensor? in_bias, int CuCount) -> "
      "Tensor");

  // wvSplitK for fp8
  rocm_ops.def(
      "wvSplitKQ(Tensor in_a, Tensor in_b, Tensor? in_bias, Tensor! out_c, "
      "Tensor scale_a, "
      "          Tensor scale_b, int CuCount) -> ()");

  rocm_ops.def(
      "swmmacGEMM(Tensor in_a, Tensor in_b, "
      "Tensor? in_bias, int logical_M, int CuCount) -> Tensor");
#endif  // VLLM_SKIP_SKINNY_GEMMS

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

#ifdef VLLM_ROCM_GFX1100
  // MXFP4 weights x int8 activations GEMV for RDNA3/RDNA3.5 (gfx11) decode,
  // 1 <= M <= 8. Weights [N, K/2] uint8 E2M1, scales [N, K/32] uint8 E8M0.
  rocm_ops.def(
      "mxfp4_w4a8_gemv_rdna3(Tensor a, Tensor b_q, Tensor b_scale) -> Tensor");

  // W4A16 GPTQ kernels for AMD RDNA3 (gfx1100).
  rocm_ops.def(
      "gptq_gemm_rdna3(Tensor a, Tensor b_q_weight, Tensor b_qzeros, "
      "Tensor b_scales, bool use_v2_format) -> Tensor");

  rocm_ops.def(
      "gptq_gemm_rdna3_wmma(Tensor a, Tensor b_q_weight, Tensor b_qzeros, "
      "Tensor b_scales, bool use_v2_format) -> Tensor");

  rocm_ops.def(
      "moe_gptq_gemm_rdna3(Tensor a, Tensor! c, Tensor b_q_weight, "
      "Tensor b_scales, Tensor b_qzeros, Tensor topk_weights, "
      "Tensor sorted_token_ids, Tensor expert_ids, "
      "Tensor num_tokens_post_padded, "
      "int top_k, int block_size_m, bool mul_topk_weight, "
      "int output_topk) -> ()");

  // W4A16 MoE GEMM with WMMA for prefill-sized row counts (gfx1100).
  rocm_ops.def(
      "moe_q4_wmma_gemm_rdna3(Tensor a, Tensor! c, Tensor w, Tensor scales, "
      "Tensor qzeros, Tensor topk_weights, Tensor sorted_token_ids, "
      "Tensor expert_ids, Tensor num_tokens_post_padded, int a_div, "
      "int output_topk, int block_size_m, bool use_v2_format) -> ()");
#endif

#ifdef VLLM_ROCM_GFX11
  // Fused int4 x int8 (W4A8) MoE decode for RDNA3/RDNA3.5 (gfx11).
  rocm_ops.def(
      "moe_w4a8_decode_rdna3(Tensor! out, Tensor x, Tensor topk_ids, "
      "Tensor topk_weights, Tensor? expert_map, Tensor! workspace, "
      "Tensor w13, Tensor w13_scale, Tensor? w13_zp, Tensor w2, "
      "Tensor w2_scale, Tensor? w2_zp) -> ()");
#endif

#ifdef VLLM_ROCM_RDNA_ATTN
  // RDNA decode attention (gfx1150..gfx1153, RDNA4).
  rocm_ops.def("rdna_decode_configs() -> int[]");
  rocm_ops.def("rdna_decode_batch_configs() -> int[]");
  rocm_ops.def(
      "rdna_decode_attn(int config, Tensor q, Tensor kv_cache, "
      "Tensor block_table, Tensor! out, Tensor! acc, Tensor! m, Tensor! l, "
      "Tensor! cnt, Tensor seq_lens, float scale, Tensor? mm_ranges=None, "
      "bool batched=False) -> ()");
  // RDNA prefill attention (gfx1150..gfx1153, RDNA4).
  rocm_ops.def("rdna_prefill_configs() -> int[]");
  rocm_ops.def("rdna_prefill_batch_configs() -> int[]");
  rocm_ops.def(
      "rdna_prefill_attn(int config, Tensor q, Tensor kv_cache, "
      "Tensor block_table, Tensor! out, Tensor! partial_o, "
      "Tensor! partial_ml, Tensor! counters, Tensor seq_lens, "
      "int max_seq_len, float scale, Tensor? mm_ranges=None, "
      "Tensor? plan=None, Tensor? query_start_loc=None, int head_group=0) -> "
      "()");
#endif

#ifdef VLLM_ROCM_MUSE_SPARK
  // Muse Spark TP all-reduces fused with the MoE finalize and the attention
  // boundary (gfx950); see csrc/muse_spark/fused_allreduce_rocm.cuh.
  rocm_ops.def(
      "muse_fused_allreduce_finalize(Tensor routes, Tensor weight, "
      "Tensor topk_weights, Tensor topk_ids, Tensor expert_map, "
      "Tensor!? out, Tensor!? q, Tensor!? q_scale, float eps, float gain, "
      "int[] inboxes, Tensor! state, int rank, int max_rows, int mode, "
      "bool read_all, Tensor? prefetch_weight, int[] prefetch) -> ()");
  rocm_ops.def(
      "muse_fused_allreduce_boundary(Tensor partial, Tensor stream, "
      "Tensor alpha, Tensor beta, Tensor post_weight, Tensor pre_weight, "
      "Tensor! new_stream, Tensor!? out, Tensor! q, Tensor! q_scale, "
      "float post_eps, float pre_eps, float post_gain, float pre_gain, "
      "bool post_input_scale, bool pre_input_scale, int[] inboxes, "
      "Tensor! state, int rank, int max_rows, int mode, "
      "Tensor? prefetch_weight, int[] prefetch) -> ()");
  rocm_ops.def(
      "muse_fused_allreduce_fill(int ptr, int nbytes, int pattern, int device) "
      "-> ()");

  // Muse Spark qkv GEMM with the QK-norm / RoPE / KV insert epilogue (gfx950);
  // see csrc/muse_spark/qkvg_gemm_rocm.cuh.
  rocm_ops.def("muse_xcc_ids(Tensor! out) -> ()");
  rocm_ops.def(
      "muse_qkvg_gemm(Tensor! out, Tensor x, Tensor x_scale, Tensor w, "
      "Tensor w_scale, Tensor! workspace, Tensor positions, "
      "Tensor? cos_sin_cache, Tensor slot_mapping, Tensor! kv_cache, "
      "Tensor k_scale, Tensor v_scale, int num_heads, int num_kv_heads, "
      "float eps, int[] config) -> ()");

  // Muse Spark skinny FP8 GEMM (gfx950); see
  // csrc/muse_spark/skinny_fp8_gemm_rocm.cuh.
  rocm_ops.def(
      "muse_skinny_gemm(Tensor! out, Tensor x, Tensor x_scale, Tensor w, "
      "Tensor w_scale, Tensor! workspace, int[] config) -> ()");
#endif  // VLLM_ROCM_MUSE_SPARK

#ifdef VLLM_ROCM_GFX115X
  rocm_ops.def(
      "rdna35_gdn_chunked(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, "
      "Tensor? initial_state, Tensor cu_seqlens, Tensor! out, "
      "Tensor! final_state, float scale) -> ()");
#endif
}

STABLE_TORCH_LIBRARY_IMPL(_rocm_C, CUDA, rocm_ops) {
#ifndef VLLM_SKIP_SKINNY_GEMMS
  rocm_ops.impl("LLMM1", TORCH_BOX(&LLMM1));
  rocm_ops.impl("wvSplitK", TORCH_BOX(&wvSplitK));
  rocm_ops.impl("wvSplitK_int4_g", TORCH_BOX(&wvSplitK_int4_g));
  rocm_ops.impl("wvSplitK_int8", TORCH_BOX(&wvSplitK_int8));
  rocm_ops.impl("fused_moe_wvSplitK_int4_gemm",
                TORCH_BOX(&fused_moe_wvSplitK_int4_gemm));
  rocm_ops.impl("wvSplitKrc", TORCH_BOX(&wvSplitKrc));
  rocm_ops.impl("wvSplitKQ", TORCH_BOX(&wvSplitKQ));
  rocm_ops.impl("swmmacGEMM", TORCH_BOX(&swmmacGEMM));
#endif  // VLLM_SKIP_SKINNY_GEMMS
  rocm_ops.impl("paged_attention", TORCH_BOX(&paged_attention));
#ifdef VLLM_ROCM_GFX1100
  rocm_ops.impl("mxfp4_w4a8_gemv_rdna3", TORCH_BOX(&mxfp4_w4a8_gemv_rdna3));
  rocm_ops.impl("gptq_gemm_rdna3", TORCH_BOX(&gptq_gemm_rdna3));
  rocm_ops.impl("gptq_gemm_rdna3_wmma", TORCH_BOX(&gptq_gemm_rdna3_wmma));
  rocm_ops.impl("moe_gptq_gemm_rdna3", TORCH_BOX(&moe_gptq_gemm_rdna3));
  rocm_ops.impl("moe_q4_wmma_gemm_rdna3", TORCH_BOX(&moe_q4_wmma_gemm_rdna3));
#endif
#ifdef VLLM_ROCM_GFX11
  rocm_ops.impl("moe_w4a8_decode_rdna3", TORCH_BOX(&moe_w4a8_decode_rdna3));
#endif
#ifdef VLLM_ROCM_RDNA_ATTN
  rocm_ops.impl("rdna_decode_attn", TORCH_BOX(&rdna_decode_attn));
  rocm_ops.impl("rdna_prefill_attn", TORCH_BOX(&rdna_prefill_attn));
#endif
#ifdef VLLM_ROCM_MUSE_SPARK
  rocm_ops.impl("muse_fused_allreduce_finalize",
                TORCH_BOX(&muse_fused_allreduce_finalize));
  rocm_ops.impl("muse_fused_allreduce_boundary",
                TORCH_BOX(&muse_fused_allreduce_boundary));
  rocm_ops.impl("muse_xcc_ids", TORCH_BOX(&muse_xcc_ids));
  rocm_ops.impl("muse_qkvg_gemm", TORCH_BOX(&muse_qkvg_gemm));
  rocm_ops.impl("muse_skinny_gemm", TORCH_BOX(&muse_skinny_gemm));
#endif
#ifdef VLLM_ROCM_GFX115X
  rocm_ops.impl("rdna35_gdn_chunked", TORCH_BOX(&rdna35_gdn_chunked));
#endif
}

#ifdef VLLM_ROCM_RDNA_ATTN
// The config tables take no tensors, so there is no device to dispatch on.
STABLE_TORCH_LIBRARY_IMPL(_rocm_C, CompositeExplicitAutograd, rocm_ops) {
  rocm_ops.impl("rdna_decode_configs", TORCH_BOX(&rdna_decode_configs));
  rocm_ops.impl("rdna_decode_batch_configs",
                TORCH_BOX(&rdna_decode_batch_configs));
  rocm_ops.impl("rdna_prefill_configs", TORCH_BOX(&rdna_prefill_configs));
  rocm_ops.impl("rdna_prefill_batch_configs",
                TORCH_BOX(&rdna_prefill_batch_configs));
}
#endif

#ifdef VLLM_ROCM_MUSE_SPARK
// Takes a pointer and no tensors, so there is no device to dispatch on.
STABLE_TORCH_LIBRARY_IMPL(_rocm_C, CompositeExplicitAutograd, rocm_ops) {
  rocm_ops.impl("muse_fused_allreduce_fill",
                TORCH_BOX(&muse_fused_allreduce_fill));
}
#endif
