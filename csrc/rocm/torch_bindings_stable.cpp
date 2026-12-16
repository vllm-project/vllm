// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Registers the ROCm ops built into _C_stable_libtorch (declared in
// ops_stable.h) into the _rocm_C namespace; the rest of _rocm_C is registered
// in rocm/torch_bindings.cpp.
#include <torch/csrc/stable/library.h>

#include "ops_stable.h"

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
}
