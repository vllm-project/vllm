// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <torch/csrc/stable/library.h>

#include "ops.h"

namespace octave_rdna4 {

STABLE_TORCH_LIBRARY_FRAGMENT(_C, ops) {
  ops.def(
      "octave_rdna4_cache_store(Tensor key, Tensor value, Tensor(a!) cache, "
      "Tensor slot_mapping, Tensor signs, int fmt, bool use_geometry) -> ()");
  ops.def(
      "octave_rdna4_decode(Tensor(a!) out, Tensor query, Tensor cache, "
      "Tensor block_table, Tensor q_to_req, Tensor q_to_klen, "
      "Tensor(b!)? scratch, Tensor signs, float scale, int splits, int fmt, "
      "bool use_geometry, int window=0, Tensor? non_causal_lens=None) -> ()");
  ops.def(
      "octave_rdna4_prefill(Tensor(a!) out, Tensor query, Tensor key, "
      "Tensor value, Tensor cache, Tensor block_table, Tensor starts, "
      "Tensor lengths, Tensor(b!)? scratch, Tensor signs, float scale, "
      "int splits, int fmt, bool use_geometry, int window=0, bool causal=True, "
      "Tensor(c!)? tiles=None) "
      "-> ()");
  ops.def(
      "octave_rdna4_prefill_expanded(Tensor(a!) out, Tensor query, Tensor key, "
      "Tensor value, Tensor cache, Tensor block_table, Tensor starts, "
      "Tensor lengths, Tensor(b!) key_tmp, Tensor(c!) value_tmp, "
      "Tensor(d!) query_tmp, Tensor signs, float scale, int fmt, Tensor(e!)? "
      "repair=None, Tensor(f!)? correction=None) -> ()");
  ops.def(
      "octave_rdna4_prefill_streamed(Tensor(a!) out, Tensor query, Tensor key, "
      "Tensor value, Tensor cache, Tensor table, Tensor starts, Tensor "
      "lengths, "
      "Tensor(b!) partials, Tensor(c!) q8, Tensor(d!) stats, Tensor(e!) "
      "repair, "
      "Tensor signs, float scale, int fmt) -> ()");
  ops.def(
      "octave_rdna4_window_store(Tensor key, Tensor value, Tensor "
      "slot_mapping, "
      "Tensor positions, Tensor(a!) wtab, Tensor(b!) wtags, Tensor(c!) wlocks, "
      "Tensor(d!) stab, Tensor(e!) stags, Tensor(f!) slocks) -> ()");
  ops.def(
      "octave_rdna4_decode_sparse(Tensor(a!) out, Tensor query, Tensor cache, "
      "Tensor block_table, Tensor q_to_req, Tensor indices, Tensor(b!)? "
      "scratch, "
      "Tensor signs, float scale, int splits, int fmt, Tensor? positions=None, "
      "Tensor? wtab=None, Tensor? wtags=None, Tensor? stab=None, "
      "Tensor? stags=None) -> ()");
}

STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, ops) {
  ops.impl("octave_rdna4_cache_store", TORCH_BOX(&cache_store));
  ops.impl("octave_rdna4_decode", TORCH_BOX(&decode));
  ops.impl("octave_rdna4_prefill", TORCH_BOX(&prefill));
  ops.impl("octave_rdna4_prefill_expanded", TORCH_BOX(&prefill_expanded));
  ops.impl("octave_rdna4_prefill_streamed", TORCH_BOX(&prefill_streamed));
  ops.impl("octave_rdna4_window_store", TORCH_BOX(&window_store));
  ops.impl("octave_rdna4_decode_sparse", TORCH_BOX(&decode_sparse));
}
}  // namespace octave_rdna4
