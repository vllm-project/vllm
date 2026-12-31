// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <torch/headeronly/core/ScalarType.h>
#include <torch/headeronly/util/Exception.h>

#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <vector>

#include "rocm/ops.h"
#include "torch_utils.h"

#include "qwen3_dense/dense_vllm.hip"

using torch::headeronly::ScalarType;

namespace {

using DenseState = std::shared_ptr<mk_vllm_dense>;

std::mutex& qwen3_dense_mutex() {
  static std::mutex mutex;
  return mutex;
}

std::unordered_map<int64_t, DenseState>& qwen3_dense_states() {
  static std::unordered_map<int64_t, DenseState> states;
  return states;
}

int64_t& qwen3_dense_next_handle() {
  static int64_t next_handle = 1;
  return next_handle;
}

DenseState lookup_qwen3_dense(int64_t handle) {
  std::lock_guard<std::mutex> lock(qwen3_dense_mutex());
  auto& states = qwen3_dense_states();
  auto it = states.find(handle);
  STD_TORCH_CHECK(it != states.end(),
                  "Qwen3 RDNA dense specialized decode handle ", handle,
                  " is not valid");
  return it->second;
}

void check_same_device(const torch::stable::Tensor& tensor,
                       const torch::stable::Device& device, const char* name) {
  STD_TORCH_CHECK(tensor.device() == device, name, " must be on device ",
                  device_str(device), ", got ", device_str(tensor.device()));
}

void check_bf16_row_major_matrix(const torch::stable::Tensor& tensor,
                                 const char* name) {
  STD_TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA/ROCm tensor");
  STD_TORCH_CHECK(tensor.scalar_type() == ScalarType::BFloat16, name,
                  " must use BF16");
  STD_TORCH_CHECK(tensor.dim() == 2, name, " must be rank-2");
  STD_TORCH_CHECK(tensor.stride(1) == 1, name, " must have contiguous columns");
  STD_TORCH_CHECK(tensor.stride(0) >= tensor.size(1), name,
                  " has an invalid row stride");
  STD_TORCH_CHECK(tensor.const_data_ptr() != nullptr, name, " has no data");
  STD_TORCH_CHECK(
      reinterpret_cast<uintptr_t>(tensor.const_data_ptr()) % 16 == 0, name,
      " is not 16-byte aligned");
  STD_TORCH_CHECK(tensor.stride(0) % 8 == 0, name,
                  " row stride must be 8-element aligned");
  STD_TORCH_CHECK(
      tensor.stride(0) <=
          static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) * 8,
      name, " row stride is too large");
}

void check_fp32_vector(const torch::stable::Tensor& tensor, const char* name) {
  STD_TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA/ROCm tensor");
  STD_TORCH_CHECK(tensor.scalar_type() == ScalarType::Float, name,
                  " must use FP32");
  STD_TORCH_CHECK(tensor.dim() == 1, name, " must be rank-1");
  STD_TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

void check_bf16_contiguous(const torch::stable::Tensor& tensor,
                           const char* name) {
  STD_TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA/ROCm tensor");
  STD_TORCH_CHECK(tensor.scalar_type() == ScalarType::BFloat16, name,
                  " must use BF16");
  STD_TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

void check_descriptor_tensor(const torch::stable::Tensor& tensor,
                             const char* name, int64_t rows, int64_t cols) {
  STD_TORCH_CHECK(tensor.device().is_cpu(), name, " must be a CPU tensor");
  STD_TORCH_CHECK(tensor.scalar_type() == ScalarType::Long, name,
                  " must use int64");
  STD_TORCH_CHECK(tensor.dim() == 2, name, " must be rank-2");
  STD_TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
  STD_TORCH_CHECK(tensor.size(0) == rows && tensor.size(1) == cols, name,
                  " has shape ", dims_str(tensor.sizes()), ", expected [", rows,
                  ", ", cols, "]");
}

void check_vector_descriptor(const torch::stable::Tensor& tensor,
                             const char* name, int64_t rows) {
  STD_TORCH_CHECK(tensor.device().is_cpu(), name, " must be a CPU tensor");
  STD_TORCH_CHECK(tensor.scalar_type() == ScalarType::Long, name,
                  " must use int64");
  STD_TORCH_CHECK(tensor.dim() == 1, name, " must be rank-1");
  STD_TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
  STD_TORCH_CHECK(tensor.size(0) == rows, name, " has length ", tensor.size(0),
                  ", expected ", rows);
}

}  // namespace

int64_t qwen3_dense_create_v2(const torch::stable::Tensor& matrix_ptrs,
                              const torch::stable::Tensor& row_stride_vecs,
                              const torch::stable::Tensor& norm_ptrs,
                              const torch::stable::Tensor& embed,
                              const torch::stable::Tensor& out_norm,
                              const torch::stable::Tensor& rope_cache,
                              int64_t max_pos, bool int8_weights) {
  const int64_t n_layers = matrix_ptrs.size(0);
  STD_TORCH_CHECK(n_layers > 0, "Qwen3 dense decode needs at least one layer");
  check_descriptor_tensor(matrix_ptrs, "matrix_ptrs", n_layers, 7);
  check_descriptor_tensor(row_stride_vecs, "row_stride_vecs", n_layers, 7);
  check_descriptor_tensor(norm_ptrs, "norm_ptrs", n_layers, 4);

  const torch::stable::Device device = embed.device();
  check_bf16_row_major_matrix(embed, "embed");
  const torch::stable::accelerator::DeviceGuard guard(embed.get_device_index());
  check_fp32_vector(out_norm, "out_norm");
  check_same_device(out_norm, device, "out_norm");
  check_bf16_contiguous(rope_cache, "rope_cache");
  check_same_device(rope_cache, device, "rope_cache");
  STD_TORCH_CHECK(rope_cache.dim() == 2, "rope_cache must be rank-2");
  STD_TORCH_CHECK(max_pos > 0 && max_pos <= rope_cache.size(0) &&
                      max_pos <= mk_vllm_dense_max_ctx() &&
                      rope_cache.size(1) == mk_dense_impl::kDim,
                  "invalid Qwen3 RoPE cache shape or context limit");

  const auto* matrix_ptrs_acc = matrix_ptrs.const_data_ptr<int64_t>();
  const auto* row_stride_acc = row_stride_vecs.const_data_ptr<int64_t>();
  const auto* norm_ptrs_acc = norm_ptrs.const_data_ptr<int64_t>();

  std::vector<mk_vllm_dense_layer> layers(n_layers);
  for (int64_t i = 0; i < n_layers; ++i) {
    layers[i] = {
        {reinterpret_cast<const void*>(matrix_ptrs_acc[i * 7 + 0]),
         static_cast<uint32_t>(row_stride_acc[i * 7 + 0])},
        {reinterpret_cast<const void*>(matrix_ptrs_acc[i * 7 + 1]),
         static_cast<uint32_t>(row_stride_acc[i * 7 + 1])},
        {reinterpret_cast<const void*>(matrix_ptrs_acc[i * 7 + 2]),
         static_cast<uint32_t>(row_stride_acc[i * 7 + 2])},
        {reinterpret_cast<const void*>(matrix_ptrs_acc[i * 7 + 3]),
         static_cast<uint32_t>(row_stride_acc[i * 7 + 3])},
        {reinterpret_cast<const void*>(matrix_ptrs_acc[i * 7 + 4]),
         static_cast<uint32_t>(row_stride_acc[i * 7 + 4])},
        {reinterpret_cast<const void*>(matrix_ptrs_acc[i * 7 + 5]),
         static_cast<uint32_t>(row_stride_acc[i * 7 + 5])},
        {reinterpret_cast<const void*>(matrix_ptrs_acc[i * 7 + 6]),
         static_cast<uint32_t>(row_stride_acc[i * 7 + 6])},
        reinterpret_cast<const float*>(norm_ptrs_acc[i * 4 + 0]),
        reinterpret_cast<const float*>(norm_ptrs_acc[i * 4 + 1]),
        reinterpret_cast<const float*>(norm_ptrs_acc[i * 4 + 2]),
        reinterpret_cast<const float*>(norm_ptrs_acc[i * 4 + 3]),
    };
  }

  char err[512] = {0};
  const cudaStream_t stream = get_current_cuda_stream(embed.get_device_index());
  mk_vllm_dense* raw = mk_vllm_dense_create(
      static_cast<int>(n_layers), layers.data(), embed.const_data_ptr(),
      out_norm.const_data_ptr<float>(), rope_cache.const_data_ptr(),
      static_cast<int>(max_pos), err, sizeof(err), stream, int8_weights);
  STD_TORCH_CHECK(raw != nullptr,
                  "Qwen3 RDNA dense specialized decode create failed: ", err);

  DenseState state(raw, [](mk_vllm_dense* ptr) { mk_vllm_dense_free(ptr); });
  std::lock_guard<std::mutex> lock(qwen3_dense_mutex());
  const int64_t handle = qwen3_dense_next_handle()++;
  qwen3_dense_states().emplace(handle, state);
  return handle;
}

int64_t qwen3_dense_bind_v2(int64_t handle,
                            const torch::stable::Tensor& key_ptrs,
                            const torch::stable::Tensor& value_ptrs,
                            int64_t block_size, int64_t num_blocks,
                            bool rdna_kv) {
  DenseState state = lookup_qwen3_dense(handle);
  check_vector_descriptor(key_ptrs, "key_ptrs", state->n_layers);
  check_vector_descriptor(value_ptrs, "value_ptrs", state->n_layers);
  STD_TORCH_CHECK(block_size > 0, "block_size must be positive");
  STD_TORCH_CHECK(
      num_blocks > 0 &&
          num_blocks <= std::numeric_limits<int>::max() / block_size,
      "KV slots exceed the supported index range");

  const auto* key_ptrs_acc = key_ptrs.const_data_ptr<int64_t>();
  const auto* value_ptrs_acc = value_ptrs.const_data_ptr<int64_t>();
  std::vector<void*> key_ptr_values(state->n_layers);
  std::vector<void*> value_ptr_values(state->n_layers);
  for (int i = 0; i < state->n_layers; ++i) {
    key_ptr_values[i] = reinterpret_cast<void*>(key_ptrs_acc[i]);
    value_ptr_values[i] = reinterpret_cast<void*>(value_ptrs_acc[i]);
  }
  return mk_vllm_dense_bind(
      state.get(), key_ptr_values.data(), value_ptr_values.data(),
      static_cast<int>(block_size), static_cast<int>(num_blocks), rdna_kv);
}

int64_t qwen3_dense_launch(
    int64_t handle, const torch::stable::Tensor& input_ids,
    const torch::stable::Tensor& positions,
    const torch::stable::Tensor& block_table,
    const torch::stable::Tensor& slot_mapping,
    const torch::stable::Tensor& seq_lens, torch::stable::Tensor& out_hidden,
    const std::optional<torch::stable::Tensor>& is_padding) {
  DenseState state = lookup_qwen3_dense(handle);
  STD_TORCH_CHECK(out_hidden.is_cuda(),
                  "out_hidden must be a CUDA/ROCm tensor");
  STD_TORCH_CHECK(out_hidden.get_device_index() == state->device,
                  "out_hidden must be on the bound device ", state->device);
  const torch::stable::accelerator::DeviceGuard guard(
      out_hidden.get_device_index());
  const torch::stable::Device device = out_hidden.device();

  STD_TORCH_CHECK(input_ids.scalar_type() == ScalarType::Int,
                  "input_ids must use int32");
  STD_TORCH_CHECK(positions.scalar_type() == ScalarType::Long,
                  "positions must use int64");
  STD_TORCH_CHECK(block_table.scalar_type() == ScalarType::Int,
                  "block_table must use int32");
  STD_TORCH_CHECK(slot_mapping.scalar_type() == ScalarType::Long,
                  "slot_mapping must use int64");
  STD_TORCH_CHECK(seq_lens.scalar_type() == ScalarType::Int,
                  "seq_lens must use int32");
  STD_TORCH_CHECK(out_hidden.scalar_type() == ScalarType::BFloat16,
                  "out_hidden must use BF16");
  STD_TORCH_CHECK(input_ids.numel() == 1, "input_ids must contain one token");
  STD_TORCH_CHECK(positions.numel() == 1, "positions must contain one entry");
  STD_TORCH_CHECK(block_table.dim() == 2 && block_table.size(0) == 1,
                  "block_table must have shape [1, num_blocks]");
  STD_TORCH_CHECK(slot_mapping.dim() == 1 && slot_mapping.numel() == 1,
                  "slot_mapping must have shape [1]");
  STD_TORCH_CHECK(seq_lens.dim() == 1 && seq_lens.numel() == 1,
                  "seq_lens must have shape [1]");
  STD_TORCH_CHECK(out_hidden.dim() == 2 && out_hidden.size(0) == 1 &&
                      out_hidden.size(1) == mk_dense_impl::kHidden,
                  "out_hidden must have shape [1, hidden_size]");
  check_same_device(input_ids, device, "input_ids");
  check_same_device(positions, device, "positions");
  check_same_device(block_table, device, "block_table");
  check_same_device(slot_mapping, device, "slot_mapping");
  check_same_device(seq_lens, device, "seq_lens");
  if (is_padding) {
    check_same_device(*is_padding, device, "is_padding");
    STD_TORCH_CHECK(is_padding->scalar_type() == ScalarType::Bool &&
                        is_padding->numel() == 1,
                    "is_padding must contain one bool");
  }

  const cudaStream_t stream =
      get_current_cuda_stream(out_hidden.get_device_index());
  return mk_vllm_dense_launch(
      state.get(), input_ids.const_data_ptr<int32_t>(),
      reinterpret_cast<const long long*>(positions.const_data_ptr<int64_t>()),
      block_table.const_data_ptr<int32_t>(),
      static_cast<int>(block_table.size(1)),
      reinterpret_cast<const long long*>(
          slot_mapping.const_data_ptr<int64_t>()),
      seq_lens.const_data_ptr<int32_t>(), out_hidden.mutable_data_ptr(), stream,
      is_padding ? is_padding->const_data_ptr<bool>() : nullptr);
}

int64_t qwen3_dense_status(int64_t handle) {
  DenseState state = lookup_qwen3_dense(handle);
  return mk_vllm_dense_status(state.get());
}

int64_t qwen3_dense_max_ctx() { return mk_vllm_dense_max_ctx(); }

std::vector<int64_t> qwen3_dense_shape() {
  int hidden = 0;
  int ffn = 0;
  int heads = 0;
  int kv_heads = 0;
  int head_dim = 0;
  int qk_norm = 0;
  mk_vllm_dense_shape(&hidden, &ffn, &heads, &kv_heads, &head_dim, &qk_norm);
  return {hidden, ffn, heads, kv_heads, head_dim, qk_norm};
}

namespace {

void check_vocab_storage(const torch::stable::Tensor& weights,
                         const torch::stable::Tensor& packed,
                         const torch::stable::Tensor& flags) {
  using namespace mk_dense_impl;
  constexpr int64_t tiles = kVocabularySize * kTilesPerHiddenRow;
  check_bf16_row_major_matrix(weights, "vocabulary weights");
  STD_TORCH_CHECK(weights.size(0) == kVocabularySize &&
                      weights.size(1) == kHidden && weights.is_contiguous(),
                  "unexpected Qwen3 vocabulary weight shape or stride");
  check_same_device(packed, weights.device(), "packed vocabulary");
  check_same_device(flags, weights.device(), "vocabulary flags");
  STD_TORCH_CHECK(
      packed.is_contiguous() && packed.scalar_type() == ScalarType::Byte &&
          packed.numel() == tiles * kPackedTileWords * sizeof(uint32_t) &&
          reinterpret_cast<uintptr_t>(packed.const_data_ptr()) % 16 == 0,
      "invalid packed Qwen3 vocabulary");
  STD_TORCH_CHECK(
      flags.is_contiguous() && flags.scalar_type() == ScalarType::Byte &&
          flags.numel() == tiles &&
          reinterpret_cast<uintptr_t>(flags.const_data_ptr()) % 4 == 0,
      "invalid Qwen3 vocabulary tile flags");
}

}  // namespace

void qwen3_dense_pack_vocab(const torch::stable::Tensor& weights,
                            torch::stable::Tensor& packed,
                            torch::stable::Tensor& flags,
                            torch::stable::Tensor& mismatch) {
  check_vocab_storage(weights, packed, flags);
  check_same_device(mismatch, weights.device(), "vocabulary verification flag");
  STD_TORCH_CHECK(mismatch.is_contiguous() &&
                      mismatch.scalar_type() == ScalarType::Int &&
                      mismatch.numel() == 1,
                  "invalid Qwen3 vocabulary verification flag");
  const torch::stable::accelerator::DeviceGuard guard(
      weights.get_device_index());
  const auto stream = get_current_cuda_stream(weights.get_device_index());
  const auto error = mk_dense_impl::pack_vocab(
      weights.const_data_ptr(), packed.mutable_data_ptr(),
      flags.mutable_data_ptr(), mismatch.mutable_data_ptr(), stream);
  STD_TORCH_CHECK(error == hipSuccess,
                  "Qwen3 vocabulary pack failed: ", hipGetErrorString(error));
}

void qwen3_dense_project_vocab(const torch::stable::Tensor& weights,
                               const torch::stable::Tensor& packed,
                               const torch::stable::Tensor& flags,
                               const torch::stable::Tensor& input,
                               torch::stable::Tensor& output) {
  check_vocab_storage(weights, packed, flags);
  check_bf16_row_major_matrix(input, "vocabulary activation");
  check_bf16_row_major_matrix(output, "vocabulary logits");
  check_same_device(input, weights.device(), "vocabulary activation");
  check_same_device(output, weights.device(), "vocabulary logits");
  STD_TORCH_CHECK(input.size(0) == 1 &&
                      input.size(1) == mk_dense_impl::kHidden &&
                      output.size(0) == 1 &&
                      output.size(1) == mk_dense_impl::kVocabularySize,
                  "Qwen3 vocabulary projection requires one sample row");
  const torch::stable::accelerator::DeviceGuard guard(
      weights.get_device_index());
  const auto stream = get_current_cuda_stream(weights.get_device_index());
  const auto error = mk_dense_impl::project_vocab(
      weights.const_data_ptr(), packed.const_data_ptr(), flags.const_data_ptr(),
      input.const_data_ptr(), output.mutable_data_ptr(), stream);
  STD_TORCH_CHECK(error == hipSuccess, "Qwen3 vocabulary projection failed: ",
                  hipGetErrorString(error));
}

void qwen3_dense_free(int64_t handle) {
  if (handle == 0) {
    return;
  }
  std::lock_guard<std::mutex> lock(qwen3_dense_mutex());
  qwen3_dense_states().erase(handle);
}
