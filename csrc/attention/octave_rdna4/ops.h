// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include <cstdint>
#include <optional>

#include <torch/csrc/stable/tensor.h>

namespace octave_rdna4 {

using torch::stable::Tensor;

void cache_store(const Tensor& key, const Tensor& value, const Tensor& cache,
                 const Tensor& slot_mapping, const Tensor& signs, int64_t fmt,
                 bool use_geometry);

void decode(const Tensor& out, const Tensor& query, const Tensor& cache,
            const Tensor& block_table, const Tensor& q_to_req,
            const Tensor& q_to_klen, const std::optional<Tensor>& scratch,
            const Tensor& signs, double scale, int64_t splits, int64_t fmt,
            bool use_geometry, int64_t window,
            const std::optional<Tensor>& non_causal_lens);

void prefill(const Tensor& out, const Tensor& query, const Tensor& key,
             const Tensor& value, const Tensor& cache,
             const Tensor& block_table, const Tensor& starts,
             const Tensor& lengths, const std::optional<Tensor>& scratch,
             const Tensor& signs, double scale, int64_t splits, int64_t fmt,
             bool use_geometry, int64_t window, bool causal,
             const std::optional<Tensor>& tiles);

void prefill_expanded(const Tensor& out, const Tensor& query, const Tensor& key,
                      const Tensor& value, const Tensor& cache,
                      const Tensor& block_table, const Tensor& starts,
                      const Tensor& lengths, const Tensor& key_tmp,
                      const Tensor& value_tmp, const Tensor& query_tmp,
                      const Tensor& signs, double scale, int64_t fmt,
                      const std::optional<Tensor>& repair_buffer,
                      const std::optional<Tensor>& correction_buffer);

void prefill_streamed(const Tensor& out, const Tensor& query, const Tensor& key,
                      const Tensor& value, const Tensor& cache,
                      const Tensor& table, const Tensor& starts,
                      const Tensor& lengths, const Tensor& partials,
                      const Tensor& staging, const Tensor& chunk_lse,
                      const Tensor& repair, const Tensor& signs, double scale,
                      int64_t fmt);

void window_store(const Tensor& key, const Tensor& value,
                  const Tensor& slot_mapping, const Tensor& positions,
                  const Tensor& wtab, const Tensor& wtags, const Tensor& wlocks,
                  const Tensor& stab, const Tensor& stags,
                  const Tensor& slocks);

void decode_sparse(const Tensor& out, const Tensor& query, const Tensor& cache,
                   const Tensor& block_table, const Tensor& q_to_req,
                   const Tensor& indices, const std::optional<Tensor>& scratch,
                   const Tensor& signs, double scale, int64_t splits,
                   int64_t fmt, const std::optional<Tensor>& positions,
                   const std::optional<Tensor>& wtab,
                   const std::optional<Tensor>& wtags,
                   const std::optional<Tensor>& stab,
                   const std::optional<Tensor>& stags);

}  // namespace octave_rdna4
