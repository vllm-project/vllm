#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/all.h>

#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <vector>

#include "rocm/ops.h"

#define MK_MODEL_QWEN3_1_7B
#include "vllm/model_executor/models/qwen3_amd/specialized_decode/dense_vllm.hip"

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
  TORCH_CHECK(it != states.end(),
              "Qwen3 RDNA dense specialized decode handle ", handle,
              " is not valid");
  return it->second;
}

void check_same_device(const torch::Tensor& tensor, const torch::Device& device,
                       const char* name) {
  TORCH_CHECK(tensor.device() == device, name, " must be on device ", device,
              ", got ", tensor.device());
}

void check_bf16_row_major_matrix(const torch::Tensor& tensor, const char* name) {
  TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA/ROCm tensor");
  TORCH_CHECK(tensor.scalar_type() == torch::kBFloat16, name,
              " must use BF16");
  TORCH_CHECK(tensor.dim() == 2, name, " must be rank-2");
  TORCH_CHECK(tensor.stride(1) == 1, name, " must have contiguous columns");
  TORCH_CHECK(tensor.stride(0) >= tensor.size(1), name,
              " has an invalid row stride");
  TORCH_CHECK(tensor.data_ptr() != nullptr, name, " has no data");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(tensor.data_ptr()) % 16 == 0, name,
              " is not 16-byte aligned");
  TORCH_CHECK(tensor.stride(0) % 8 == 0, name,
              " row stride must be 8-element aligned");
  TORCH_CHECK(
      tensor.stride(0) <=
          static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) * 8,
      name, " row stride is too large");
}

void check_fp32_vector(const torch::Tensor& tensor, const char* name) {
  TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA/ROCm tensor");
  TORCH_CHECK(tensor.scalar_type() == torch::kFloat32, name,
              " must use FP32");
  TORCH_CHECK(tensor.dim() == 1, name, " must be rank-1");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

void check_bf16_contiguous(const torch::Tensor& tensor, const char* name) {
  TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA/ROCm tensor");
  TORCH_CHECK(tensor.scalar_type() == torch::kBFloat16, name,
              " must use BF16");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

void check_bf16_tensor(const torch::Tensor& tensor, const char* name) {
  TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA/ROCm tensor");
  TORCH_CHECK(tensor.scalar_type() == torch::kBFloat16, name,
              " must use BF16");
}

mk_vllm_dense_matrix_view matrix_view_from_tensor(const torch::Tensor& tensor) {
  return {
      tensor.data_ptr(),
      static_cast<uint32_t>(tensor.stride(0) / 8),
  };
}

void check_layer_list_sizes(
    const std::vector<torch::Tensor>& q_weights,
    const std::vector<torch::Tensor>& k_weights,
    const std::vector<torch::Tensor>& v_weights,
    const std::vector<torch::Tensor>& o_weights,
    const std::vector<torch::Tensor>& gate_weights,
    const std::vector<torch::Tensor>& up_weights,
    const std::vector<torch::Tensor>& down_weights,
    const std::vector<torch::Tensor>& attn_norms,
    const std::vector<torch::Tensor>& ffn_norms,
    const std::vector<torch::Tensor>& q_norms,
    const std::vector<torch::Tensor>& k_norms) {
  const size_t n_layers = q_weights.size();
  TORCH_CHECK(n_layers > 0, "Qwen3 dense decode needs at least one layer");
  auto check_size = [n_layers](const auto& tensors, const char* name) {
    TORCH_CHECK(tensors.size() == n_layers, name, " length mismatch: got ",
                tensors.size(), ", expected ", n_layers);
  };
  check_size(k_weights, "k_weights");
  check_size(v_weights, "v_weights");
  check_size(o_weights, "o_weights");
  check_size(gate_weights, "gate_weights");
  check_size(up_weights, "up_weights");
  check_size(down_weights, "down_weights");
  check_size(attn_norms, "attn_norms");
  check_size(ffn_norms, "ffn_norms");
  check_size(q_norms, "q_norms");
  check_size(k_norms, "k_norms");
}

}  // namespace

int64_t qwen3_dense_create(
    const std::vector<torch::Tensor>& q_weights,
    const std::vector<torch::Tensor>& k_weights,
    const std::vector<torch::Tensor>& v_weights,
    const std::vector<torch::Tensor>& o_weights,
    const std::vector<torch::Tensor>& gate_weights,
    const std::vector<torch::Tensor>& up_weights,
    const std::vector<torch::Tensor>& down_weights,
    const std::vector<torch::Tensor>& attn_norms,
    const std::vector<torch::Tensor>& ffn_norms,
    const std::vector<torch::Tensor>& q_norms,
    const std::vector<torch::Tensor>& k_norms, const torch::Tensor& embed,
    const torch::Tensor& out_norm, const torch::Tensor& rope_cache,
    int64_t max_pos) {
  check_layer_list_sizes(q_weights, k_weights, v_weights, o_weights,
                         gate_weights, up_weights, down_weights, attn_norms,
                         ffn_norms, q_norms, k_norms);

  const torch::Device device = q_weights.front().device();
  c10::cuda::OptionalCUDAGuard guard(device);

  check_bf16_row_major_matrix(embed, "embed");
  check_same_device(embed, device, "embed");
  check_fp32_vector(out_norm, "out_norm");
  check_same_device(out_norm, device, "out_norm");
  check_bf16_contiguous(rope_cache, "rope_cache");
  check_same_device(rope_cache, device, "rope_cache");
  TORCH_CHECK(rope_cache.dim() == 2, "rope_cache must be rank-2");
  TORCH_CHECK(max_pos > 0, "max_pos must be positive");

  std::vector<mk_vllm_dense_layer> layers(q_weights.size());
  for (size_t i = 0; i < q_weights.size(); ++i) {
    check_bf16_row_major_matrix(q_weights[i], "q_weights");
    check_bf16_row_major_matrix(k_weights[i], "k_weights");
    check_bf16_row_major_matrix(v_weights[i], "v_weights");
    check_bf16_row_major_matrix(o_weights[i], "o_weights");
    check_bf16_row_major_matrix(gate_weights[i], "gate_weights");
    check_bf16_row_major_matrix(up_weights[i], "up_weights");
    check_bf16_row_major_matrix(down_weights[i], "down_weights");
    check_fp32_vector(attn_norms[i], "attn_norms");
    check_fp32_vector(ffn_norms[i], "ffn_norms");
    check_fp32_vector(q_norms[i], "q_norms");
    check_fp32_vector(k_norms[i], "k_norms");

    check_same_device(q_weights[i], device, "q_weights");
    check_same_device(k_weights[i], device, "k_weights");
    check_same_device(v_weights[i], device, "v_weights");
    check_same_device(o_weights[i], device, "o_weights");
    check_same_device(gate_weights[i], device, "gate_weights");
    check_same_device(up_weights[i], device, "up_weights");
    check_same_device(down_weights[i], device, "down_weights");
    check_same_device(attn_norms[i], device, "attn_norms");
    check_same_device(ffn_norms[i], device, "ffn_norms");
    check_same_device(q_norms[i], device, "q_norms");
    check_same_device(k_norms[i], device, "k_norms");

    layers[i] = {
        matrix_view_from_tensor(q_weights[i]),
        matrix_view_from_tensor(k_weights[i]),
        matrix_view_from_tensor(v_weights[i]),
        matrix_view_from_tensor(o_weights[i]),
        matrix_view_from_tensor(gate_weights[i]),
        matrix_view_from_tensor(up_weights[i]),
        matrix_view_from_tensor(down_weights[i]),
        attn_norms[i].data_ptr<float>(),
        ffn_norms[i].data_ptr<float>(),
        q_norms[i].data_ptr<float>(),
        k_norms[i].data_ptr<float>(),
    };
  }

  char err[512] = {0};
  mk_vllm_dense* raw = mk_vllm_dense_create(
      static_cast<int>(layers.size()), layers.data(), embed.data_ptr(),
      out_norm.data_ptr<float>(), rope_cache.data_ptr(),
      static_cast<int>(max_pos), err, sizeof(err));
  TORCH_CHECK(raw != nullptr,
              "Qwen3 RDNA dense specialized decode create failed: ", err);

  DenseState state(raw, [](mk_vllm_dense* ptr) { mk_vllm_dense_free(ptr); });
  std::lock_guard<std::mutex> lock(qwen3_dense_mutex());
  const int64_t handle = qwen3_dense_next_handle()++;
  qwen3_dense_states().emplace(handle, state);
  return handle;
}

int64_t qwen3_dense_bind(int64_t handle,
                         const std::vector<torch::Tensor>& key_caches,
                         const std::vector<torch::Tensor>& value_caches,
                         int64_t block_size) {
  DenseState state = lookup_qwen3_dense(handle);
  TORCH_CHECK(key_caches.size() == value_caches.size(),
              "key/value cache length mismatch");
  TORCH_CHECK(static_cast<int64_t>(key_caches.size()) == state->n_layers,
              "cache binding layer count mismatch: got ", key_caches.size(),
              ", expected ", state->n_layers);
  TORCH_CHECK(block_size > 0, "block_size must be positive");

  const torch::Device device = key_caches.front().device();
  std::vector<void*> key_ptrs(key_caches.size());
  std::vector<void*> value_ptrs(value_caches.size());
  for (size_t i = 0; i < key_caches.size(); ++i) {
    check_bf16_tensor(key_caches[i], "key_caches");
    check_bf16_tensor(value_caches[i], "value_caches");
    check_same_device(key_caches[i], device, "key_caches");
    check_same_device(value_caches[i], device, "value_caches");
    key_ptrs[i] = key_caches[i].data_ptr();
    value_ptrs[i] = value_caches[i].data_ptr();
  }

  c10::cuda::OptionalCUDAGuard guard(device);
  return mk_vllm_dense_bind(state.get(), key_ptrs.data(), value_ptrs.data(),
                            static_cast<int>(block_size));
}

int64_t qwen3_dense_launch(int64_t handle, const torch::Tensor& input_ids,
                           const torch::Tensor& positions,
                           const torch::Tensor& block_table,
                           torch::Tensor& out_hidden) {
  DenseState state = lookup_qwen3_dense(handle);
  c10::cuda::OptionalCUDAGuard guard(out_hidden.device());

  TORCH_CHECK(input_ids.is_cuda(), "input_ids must be a CUDA/ROCm tensor");
  TORCH_CHECK(input_ids.scalar_type() == torch::kInt32,
              "input_ids must use int32");
  TORCH_CHECK(positions.is_cuda(), "positions must be a CUDA/ROCm tensor");
  TORCH_CHECK(positions.scalar_type() == torch::kInt64,
              "positions must use int64");
  TORCH_CHECK(block_table.is_cuda(), "block_table must be a CUDA/ROCm tensor");
  TORCH_CHECK(block_table.scalar_type() == torch::kInt32,
              "block_table must use int32");
  TORCH_CHECK(out_hidden.is_cuda(), "out_hidden must be a CUDA/ROCm tensor");
  TORCH_CHECK(out_hidden.scalar_type() == torch::kBFloat16,
              "out_hidden must use BF16");

  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  return mk_vllm_dense_launch(
      state.get(), input_ids.data_ptr<int32_t>(), positions.data_ptr<int64_t>(),
      block_table.data_ptr<int32_t>(), out_hidden.data_ptr(), stream);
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

void qwen3_dense_free(int64_t handle) {
  if (handle == 0) {
    return;
  }
  std::lock_guard<std::mutex> lock(qwen3_dense_mutex());
  qwen3_dense_states().erase(handle);
}
