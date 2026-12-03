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

#ifdef CHECK
#undef CHECK
#endif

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

void check_descriptor_tensor(const torch::Tensor& tensor, const char* name,
                             int64_t rows, int64_t cols) {
  TORCH_CHECK(!tensor.is_cuda(), name, " must be a CPU tensor");
  TORCH_CHECK(tensor.scalar_type() == torch::kInt64, name,
              " must use int64");
  TORCH_CHECK(tensor.dim() == 2, name, " must be rank-2");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(tensor.size(0) == rows && tensor.size(1) == cols, name,
              " has shape ", tensor.sizes(), ", expected [", rows, ", ", cols,
              "]");
}

void check_vector_descriptor(const torch::Tensor& tensor, const char* name,
                             int64_t rows) {
  TORCH_CHECK(!tensor.is_cuda(), name, " must be a CPU tensor");
  TORCH_CHECK(tensor.scalar_type() == torch::kInt64, name,
              " must use int64");
  TORCH_CHECK(tensor.dim() == 1, name, " must be rank-1");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(tensor.size(0) == rows, name, " has length ", tensor.size(0),
              ", expected ", rows);
}

}  // namespace

int64_t qwen3_dense_create(const torch::Tensor& matrix_ptrs,
                           const torch::Tensor& row_stride_vecs,
                           const torch::Tensor& norm_ptrs,
                           const torch::Tensor& embed,
                           const torch::Tensor& out_norm,
                           const torch::Tensor& rope_cache,
                           int64_t max_pos) {
  const int64_t n_layers = matrix_ptrs.size(0);
  TORCH_CHECK(n_layers > 0, "Qwen3 dense decode needs at least one layer");
  check_descriptor_tensor(matrix_ptrs, "matrix_ptrs", n_layers, 7);
  check_descriptor_tensor(row_stride_vecs, "row_stride_vecs", n_layers, 7);
  check_descriptor_tensor(norm_ptrs, "norm_ptrs", n_layers, 4);

  const torch::Device device = embed.device();
  c10::cuda::OptionalCUDAGuard guard(device);

  check_bf16_row_major_matrix(embed, "embed");
  check_same_device(embed, device, "embed");
  check_fp32_vector(out_norm, "out_norm");
  check_same_device(out_norm, device, "out_norm");
  check_bf16_contiguous(rope_cache, "rope_cache");
  check_same_device(rope_cache, device, "rope_cache");
  TORCH_CHECK(rope_cache.dim() == 2, "rope_cache must be rank-2");
  TORCH_CHECK(max_pos > 0, "max_pos must be positive");

  auto matrix_ptrs_acc = matrix_ptrs.accessor<int64_t, 2>();
  auto row_stride_acc = row_stride_vecs.accessor<int64_t, 2>();
  auto norm_ptrs_acc = norm_ptrs.accessor<int64_t, 2>();

  std::vector<mk_vllm_dense_layer> layers(n_layers);
  for (int64_t i = 0; i < n_layers; ++i) {
    layers[i] = {
        {reinterpret_cast<const void*>(matrix_ptrs_acc[i][0]),
         static_cast<uint32_t>(row_stride_acc[i][0])},
        {reinterpret_cast<const void*>(matrix_ptrs_acc[i][1]),
         static_cast<uint32_t>(row_stride_acc[i][1])},
        {reinterpret_cast<const void*>(matrix_ptrs_acc[i][2]),
         static_cast<uint32_t>(row_stride_acc[i][2])},
        {reinterpret_cast<const void*>(matrix_ptrs_acc[i][3]),
         static_cast<uint32_t>(row_stride_acc[i][3])},
        {reinterpret_cast<const void*>(matrix_ptrs_acc[i][4]),
         static_cast<uint32_t>(row_stride_acc[i][4])},
        {reinterpret_cast<const void*>(matrix_ptrs_acc[i][5]),
         static_cast<uint32_t>(row_stride_acc[i][5])},
        {reinterpret_cast<const void*>(matrix_ptrs_acc[i][6]),
         static_cast<uint32_t>(row_stride_acc[i][6])},
        reinterpret_cast<const float*>(norm_ptrs_acc[i][0]),
        reinterpret_cast<const float*>(norm_ptrs_acc[i][1]),
        reinterpret_cast<const float*>(norm_ptrs_acc[i][2]),
        reinterpret_cast<const float*>(norm_ptrs_acc[i][3]),
    };
  }

  char err[512] = {0};
  mk_vllm_dense* raw = mk_vllm_dense_create(
      static_cast<int>(n_layers), layers.data(), embed.data_ptr(),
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

int64_t qwen3_dense_bind(int64_t handle, const torch::Tensor& key_ptrs,
                         const torch::Tensor& value_ptrs, int64_t block_size) {
  DenseState state = lookup_qwen3_dense(handle);
  check_vector_descriptor(key_ptrs, "key_ptrs", state->n_layers);
  check_vector_descriptor(value_ptrs, "value_ptrs", state->n_layers);
  TORCH_CHECK(block_size > 0, "block_size must be positive");

  auto key_ptrs_acc = key_ptrs.accessor<int64_t, 1>();
  auto value_ptrs_acc = value_ptrs.accessor<int64_t, 1>();
  std::vector<void*> key_ptr_values(state->n_layers);
  std::vector<void*> value_ptr_values(state->n_layers);
  for (int i = 0; i < state->n_layers; ++i) {
    key_ptr_values[i] = reinterpret_cast<void*>(key_ptrs_acc[i]);
    value_ptr_values[i] = reinterpret_cast<void*>(value_ptrs_acc[i]);
  }
  return mk_vllm_dense_bind(state.get(), key_ptr_values.data(),
                            value_ptr_values.data(),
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
      state.get(), input_ids.data_ptr<int32_t>(),
      reinterpret_cast<const long long*>(positions.data_ptr<int64_t>()),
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
