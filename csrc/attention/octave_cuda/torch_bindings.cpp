// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Op registration of the CUDA Octave KV cache kernels (extension _octave_C,
// libtorch stable ABI). Built only for the archs in cmake/octave_cuda.cmake.
// The packed slot format and octave_cache_store's schema are the ones of the
// ROCm ops (_C::octave_cache_store, csrc/attention/octave_torch_bindings.cpp).
#include <optional>

#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/tensor.h>

#include "core/registration.h"

int64_t octave_slot_bytes(int64_t fmt);
void octave_cache_store(torch::stable::Tensor key, torch::stable::Tensor value,
                        torch::stable::Tensor cache,
                        torch::stable::Tensor slot_mapping,
                        torch::stable::Tensor k_signs,
                        torch::stable::Tensor v_signs, int64_t fmt);
void octave_decode(torch::stable::Tensor out, torch::stable::Tensor query,
                   torch::stable::Tensor cache,
                   torch::stable::Tensor block_table,
                   torch::stable::Tensor q_to_req,
                   torch::stable::Tensor q_to_klen, torch::stable::Tensor mid_o,
                   torch::stable::Tensor k_signs, torch::stable::Tensor v_signs,
                   double sm_scale, int64_t num_kv_splits, int64_t fmt,
                   int64_t query_group);
void octave_decode_sparse(
    torch::stable::Tensor out, torch::stable::Tensor query,
    torch::stable::Tensor cache, torch::stable::Tensor block_ids,
    torch::stable::Tensor positions, torch::stable::Tensor token_to_req,
    torch::stable::Tensor block_table, torch::stable::Tensor mid_o,
    torch::stable::Tensor k_signs, torch::stable::Tensor v_signs,
    double sm_scale, int64_t num_kv_splits, int64_t fmt, int64_t compress_ratio,
    int64_t query_group,
    const std::optional<torch::stable::Tensor>& output_gate);

STABLE_TORCH_LIBRARY(_octave_C, ops) {
  // fmt: V bits (3 or 4), plus 16 for compact K.
  ops.def("octave_slot_bytes(int fmt) -> int");
  ops.def(
      "octave_cache_store(Tensor key, Tensor value, Tensor! cache, "
      "Tensor slot_mapping, Tensor k_signs, Tensor v_signs, int fmt) -> ()");
  // Decode / multi-token verify on the tensor cores (decode_mma.cu). mid_o is
  // the split workspace [num_q, q_heads, splits, head_size + 2] (fp32); up to
  // query_group (>= 1) consecutive query tokens of a request share each K/V
  // load.
  ops.def(
      "octave_decode(Tensor! out, Tensor query, Tensor cache, "
      "Tensor block_table, Tensor q_to_req, Tensor q_to_klen, Tensor! mid_o, "
      "Tensor k_signs, Tensor v_signs, float sm_scale, int num_kv_splits, "
      "int fmt, int query_group=8) -> ()");
  // Sparse QSA decode/verify/prefill: per query token the selection of
  // qsa_selected_tokens (block_ids [num_q, topk] int32, -1 padded; positions
  // [num_q]; token_to_req [num_q] -> block_table row), gathered in the
  // kernel. output_gate (optional, like out): out *= sigmoid(gate) in the
  // split merge (Qwen4Exp QSA output gate).
  ops.def(
      "octave_decode_sparse(Tensor! out, Tensor query, Tensor cache, "
      "Tensor block_ids, Tensor positions, Tensor token_to_req, "
      "Tensor block_table, Tensor! mid_o, Tensor k_signs, Tensor v_signs, "
      "float sm_scale, int num_kv_splits, int fmt, int compress_ratio, "
      "int query_group=8, Tensor? output_gate=None) -> ()");
}

STABLE_TORCH_LIBRARY_IMPL(_octave_C, CompositeExplicitAutograd, ops) {
  ops.impl("octave_slot_bytes", TORCH_BOX(&octave_slot_bytes));
}

STABLE_TORCH_LIBRARY_IMPL(_octave_C, CUDA, ops) {
  ops.impl("octave_cache_store", TORCH_BOX(&octave_cache_store));
  ops.impl("octave_decode", TORCH_BOX(&octave_decode));
  ops.impl("octave_decode_sparse", TORCH_BOX(&octave_decode_sparse));
}

REGISTER_EXTENSION(_octave_C)
