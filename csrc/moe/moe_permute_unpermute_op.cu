#include <cuda.h>
#include <cuda_runtime.h>
#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>
#include <torch/headeronly/util/Exception.h>

#include "core/registration.h"
#include "moe/permute_unpermute_kernels/moe_permute_unpermute_kernel.h"
#include "torch_utils.h"

#include <torch/csrc/stable/library.h>

// moe_permute kernels require at least CUDA 12.0
#if defined(CUDA_VERSION) && (CUDA_VERSION >= 12000)

namespace {

int64_t product_integers(torch::headeronly::IntHeaderOnlyArrayRef sizes) {
  int64_t numel = 1;
  for (int64_t s : sizes) {
    numel *= s;
  }
  return numel;
}

torch::stable::Tensor maybe_allocate_tensor(
    const std::optional<torch::stable::Tensor>& maybe_tensor,
    torch::headeronly::IntHeaderOnlyArrayRef expected_sizes,
    torch::headeronly::ScalarType dtype, torch::stable::Device device,
    char const* name) {
  auto expected_numel = product_integers(expected_sizes);
  if (maybe_tensor.has_value()) {
    auto tensor = maybe_tensor.value();
    STD_TORCH_CHECK(tensor.device() == device, name,
                    " must be on the same device");
    STD_TORCH_CHECK(tensor.scalar_type() == dtype, name,
                    " has incorrect dtype");
    STD_TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
    STD_TORCH_CHECK(tensor.numel() >= expected_numel, name,
                    " is too small for the requested shape");
    auto flat_tensor = torch::stable::view(tensor, {tensor.numel()});
    return torch::stable::view(
        torch::stable::narrow(flat_tensor, 0, 0, expected_numel),
        expected_sizes);
  }
  return torch::stable::empty(expected_sizes, dtype, std::nullopt, device);
}

}  // namespace

int64_t moe_permute_sort_workspace_size(int64_t num_expanded_rows,
                                        int64_t n_expert) {
  return static_cast<int64_t>(
      CubKeyValueSorter::getWorkspaceSize(num_expanded_rows, n_expert));
}

torch::stable::Tensor moe_sort_routing(
    const torch::stable::Tensor& topk_ids,                   // [n_token, topk]
    const torch::stable::Tensor& token_expert_indices,       // [n_token, topk]
    const std::optional<torch::stable::Tensor>& expert_map,  // [n_expert]
    int64_t n_expert, int64_t n_local_expert, int64_t topk,
    torch::stable::Tensor& expert_first_token_offset,  // [n_local_expert + 1]
    torch::stable::Tensor& inv_permuted_idx,           // [n_token, topk]
    const std::optional<torch::stable::Tensor>& maybe_sort_workspace,
    const std::optional<torch::stable::Tensor>& maybe_permuted_experts_id,
    const std::optional<torch::stable::Tensor>& maybe_sorted_row_idx,
    const std::optional<torch::stable::Tensor>& maybe_topk_ids_for_sort,
    bool build_inverse) {
  STD_TORCH_CHECK(expert_first_token_offset.scalar_type() ==
                      torch::headeronly::ScalarType::Long,
                  "expert_first_token_offset must be int64");
  STD_TORCH_CHECK(topk_ids.scalar_type() == torch::headeronly::ScalarType::Int,
                  "topk_ids must be int32");
  STD_TORCH_CHECK(
      token_expert_indices.scalar_type() == torch::headeronly::ScalarType::Int,
      "token_expert_indices must be int32");
  STD_TORCH_CHECK(
      inv_permuted_idx.scalar_type() == torch::headeronly::ScalarType::Int,
      "inv_permuted_idx must be int32");
  STD_TORCH_CHECK(expert_first_token_offset.size(0) == n_local_expert + 1,
                  "expert_first_token_offset shape != n_local_expert+1");
  STD_TORCH_CHECK(
      inv_permuted_idx.sizes().equals(token_expert_indices.sizes()),
      "token_expert_indices shape must be same as inv_permuted_idx");

  const torch::stable::accelerator::DeviceGuard device_guard(
      topk_ids.get_device_index());
  auto device = topk_ids.device();
  auto n_token = topk_ids.sizes()[0];
  auto expanded_rows = n_token * topk;
  auto stream = get_current_cuda_stream(topk_ids.get_device_index());

  auto sorter_size = moe_permute_sort_workspace_size(expanded_rows, n_expert);
  auto sort_workspace = maybe_allocate_tensor(
      maybe_sort_workspace, {sorter_size}, torch::headeronly::ScalarType::Char,
      device, "sort_workspace");
  auto permuted_experts_id = maybe_allocate_tensor(
      maybe_permuted_experts_id, topk_ids.sizes(),
      torch::headeronly::ScalarType::Int, device, "permuted_experts_id");
  auto sorted_row_idx = maybe_allocate_tensor(
      maybe_sorted_row_idx, inv_permuted_idx.sizes(),
      torch::headeronly::ScalarType::Int, device, "sorted_row_idx");

  CubKeyValueSorter sorter{};

  // Map invalid routes (e.g. -1 for padding tokens) to the n_expert sentinel so
  // the offset scan sees keys in ascending order.
  const int* expert_map_ptr =
      expert_map.has_value() ? get_ptr<int>(expert_map.value()) : nullptr;
  auto topk_ids_for_sort = maybe_allocate_tensor(
      maybe_topk_ids_for_sort, topk_ids.sizes(),
      torch::headeronly::ScalarType::Int, device, "topk_ids_for_sort");
  torch::stable::copy_(topk_ids_for_sort, topk_ids);
  preprocessTopkIdLauncher(get_ptr<int>(topk_ids_for_sort), n_token * topk,
                           expert_map_ptr, n_expert, stream);

  sortAndScanExpert(
      get_ptr<const int>(topk_ids_for_sort), get_ptr<int>(token_expert_indices),
      get_ptr<int>(permuted_experts_id), get_ptr<int>(sorted_row_idx),
      get_ptr<int64_t>(expert_first_token_offset), n_token, n_expert,
      n_local_expert, topk, sorter, get_ptr<int>(sort_workspace), stream,
      build_inverse ? get_ptr<int>(inv_permuted_idx) : nullptr);
  return sorted_row_idx;
}

void moe_permute_impl(
    const torch::stable::Tensor& input,                 // [n_token, hidden]
    const torch::stable::Tensor& topk_ids,              // [n_token, topk]
    const torch::stable::Tensor& token_expert_indices,  // [n_token, topk]
    const std::optional<torch::stable::Tensor>& expert_map,  // [n_expert]
    int64_t n_expert, int64_t n_local_expert, int64_t topk,
    torch::stable::Tensor& permuted_input,  // [permuted_size, hidden]
    torch::stable::Tensor& expert_first_token_offset,  // [n_local_expert + 1]
    torch::stable::Tensor& inv_permuted_idx,           // [n_token, topk]
    torch::stable::Tensor& permuted_idx,               // [permute_size]
    const std::optional<torch::stable::Tensor>& maybe_sort_workspace,
    const std::optional<torch::stable::Tensor>& maybe_permuted_experts_id,
    const std::optional<torch::stable::Tensor>& maybe_sorted_row_idx,
    const std::optional<torch::stable::Tensor>& maybe_topk_ids_for_sort) {
  const torch::stable::accelerator::DeviceGuard device_guard(
      input.get_device_index());
  auto sorted_row_idx = moe_sort_routing(
      topk_ids, token_expert_indices, expert_map, n_expert, n_local_expert,
      topk, expert_first_token_offset, inv_permuted_idx, maybe_sort_workspace,
      maybe_permuted_experts_id, maybe_sorted_row_idx, maybe_topk_ids_for_sort,
      false);
  auto stream = get_current_cuda_stream(input.get_device_index());
  auto n_token = input.size(0);
  auto n_hidden = input.size(1);
  auto valid_num_ptr =
      expert_map.has_value()
          ? get_ptr<int64_t>(expert_first_token_offset) + n_local_expert
          : nullptr;

  MOE_DISPATCH(input.scalar_type(), [&] {
    expandInputRowsKernelLauncher<scalar_t>(
        get_ptr<scalar_t>(input), get_ptr<scalar_t>(permuted_input),
        get_ptr<int>(sorted_row_idx), get_ptr<int>(inv_permuted_idx),
        get_ptr<int>(permuted_idx), get_ptr<int64_t>(expert_first_token_offset),
        n_token, valid_num_ptr, n_hidden, topk, n_local_expert, stream);
  });
}

void moe_permute(
    const torch::stable::Tensor& input,                 // [n_token, hidden]
    const torch::stable::Tensor& topk_ids,              // [n_token, topk]
    const torch::stable::Tensor& token_expert_indices,  // [n_token, topk]
    const std::optional<torch::stable::Tensor>& expert_map,  // [n_expert]
    int64_t n_expert, int64_t n_local_expert, int64_t topk,
    torch::stable::Tensor& permuted_input,  // [permuted_size, hidden]
    torch::stable::Tensor& expert_first_token_offset,  // [n_local_expert + 1]
    torch::stable::Tensor& inv_permuted_idx,           // [n_token, topk]
    torch::stable::Tensor& permuted_idx) {             // [permute_size]
  moe_permute_impl(input, topk_ids, token_expert_indices, expert_map, n_expert,
                   n_local_expert, topk, permuted_input,
                   expert_first_token_offset, inv_permuted_idx, permuted_idx,
                   std::nullopt, std::nullopt, std::nullopt, std::nullopt);
}

void moe_permute_with_scratch(
    const torch::stable::Tensor& input, const torch::stable::Tensor& topk_ids,
    const torch::stable::Tensor& token_expert_indices,
    const std::optional<torch::stable::Tensor>& expert_map, int64_t n_expert,
    int64_t n_local_expert, int64_t topk, torch::stable::Tensor& permuted_input,
    torch::stable::Tensor& expert_first_token_offset,
    torch::stable::Tensor& inv_permuted_idx,
    torch::stable::Tensor& permuted_idx, torch::stable::Tensor& sort_workspace,
    torch::stable::Tensor& permuted_experts_id,
    torch::stable::Tensor& sorted_row_idx,
    torch::stable::Tensor& topk_ids_for_sort) {
  moe_permute_impl(input, topk_ids, token_expert_indices, expert_map, n_expert,
                   n_local_expert, topk, permuted_input,
                   expert_first_token_offset, inv_permuted_idx, permuted_idx,
                   sort_workspace, permuted_experts_id, sorted_row_idx,
                   topk_ids_for_sort);
}

void moe_prepare_scatter(const torch::stable::Tensor& topk_ids,
                         const torch::stable::Tensor& token_expert_indices,
                         const std::optional<torch::stable::Tensor>& expert_map,
                         int64_t n_expert, int64_t n_local_expert,
                         torch::stable::Tensor& expert_first_token_offset,
                         torch::stable::Tensor& scatter_idx,
                         torch::stable::Tensor& sort_workspace,
                         torch::stable::Tensor& sorted_experts,
                         torch::stable::Tensor& sorted_rows,
                         torch::stable::Tensor& topk_ids_for_sort) {
  moe_sort_routing(topk_ids, token_expert_indices, expert_map, n_expert,
                   n_local_expert, topk_ids.size(1), expert_first_token_offset,
                   scatter_idx, sort_workspace, sorted_experts, sorted_rows,
                   topk_ids_for_sort, true);
}

void moe_unpermute(
    const torch::stable::Tensor&
        permuted_hidden_states,                     // [n_token * topk, hidden]
    const torch::stable::Tensor& topk_weights,      // [n_token, topk]
    const torch::stable::Tensor& inv_permuted_idx,  // [n_token, topk]
    const std::optional<torch::stable::Tensor>&
        expert_first_token_offset,  // [n_local_expert+1]
    int64_t topk,
    torch::stable::Tensor& hidden_states) {  // [n_token, hidden]
  STD_TORCH_CHECK(
      permuted_hidden_states.scalar_type() == hidden_states.scalar_type(),
      "permuted_hidden_states dtype must be same as hidden_states");

  const torch::stable::accelerator::DeviceGuard device_guard(
      hidden_states.get_device_index());
  auto n_token = hidden_states.size(0);
  auto n_hidden = hidden_states.size(1);
  auto stream = get_current_cuda_stream(hidden_states.get_device_index());

  int64_t const* valid_ptr = nullptr;
  if (expert_first_token_offset.has_value()) {
    int n_local_expert = expert_first_token_offset.value().size(0) - 1;
    valid_ptr =
        get_ptr<int64_t>(expert_first_token_offset.value()) + n_local_expert;
  }

  MOE_DISPATCH(hidden_states.scalar_type(), [&] {
    finalizeMoeRoutingKernelLauncher<scalar_t, scalar_t>(
        get_ptr<scalar_t>(permuted_hidden_states),
        get_ptr<scalar_t>(hidden_states), get_ptr<float>(topk_weights),
        get_ptr<int>(inv_permuted_idx), n_token, n_hidden, topk, valid_ptr,
        stream);
  });
}

template <typename T, bool Vectorized>
__global__ void shuffleInputRowsKernel(
    const T* input, const int32_t* dst2src_map, T* output, int64_t num_src_rows,
    int64_t num_dst_rows, int64_t num_cols, int64_t input_row_stride,
    int64_t output_row_stride, int64_t map_stride) {
  for (int64_t dest_row_idx = blockIdx.x; dest_row_idx < num_dst_rows;
       dest_row_idx += gridDim.x) {
    int64_t const source_row_idx = dst2src_map[dest_row_idx * map_stride];
    int64_t const start_offset = threadIdx.x;
    int64_t const stride = blockDim.x;

    if constexpr (Vectorized) {
      // Load 128-bits per thread when pointers and row strides are 16B-aligned.
      constexpr int64_t ELEM_PER_THREAD = 128 / sizeof(T) / 8;
      using DataElem = cutlass::Array<T, ELEM_PER_THREAD>;

      auto* dest_row_ptr = reinterpret_cast<DataElem*>(
          output + dest_row_idx * output_row_stride);
      int64_t const num_elems_in_col = num_cols / ELEM_PER_THREAD;

      if (source_row_idx < 0 || source_row_idx >= num_src_rows) {
        DataElem const zero{};
        for (int64_t elem_index = start_offset; elem_index < num_elems_in_col;
             elem_index += stride) {
          dest_row_ptr[elem_index] = zero;
        }
        continue;
      }

      auto const* source_row_ptr = reinterpret_cast<DataElem const*>(
          input + source_row_idx * input_row_stride);
      for (int64_t elem_index = start_offset; elem_index < num_elems_in_col;
           elem_index += stride) {
        dest_row_ptr[elem_index] = source_row_ptr[elem_index];
      }
    } else {
      using RawT = std::conditional_t<
          sizeof(T) == 1, uint8_t,
          std::conditional_t<sizeof(T) == 2, uint16_t, uint32_t>>;
      static_assert(sizeof(RawT) == sizeof(T));

      auto* dest_row_ptr =
          reinterpret_cast<RawT*>(output) + dest_row_idx * output_row_stride;
      if (source_row_idx < 0 || source_row_idx >= num_src_rows) {
        for (int64_t col_idx = start_offset; col_idx < num_cols;
             col_idx += stride) {
          dest_row_ptr[col_idx] = 0;
        }
        continue;
      }

      auto const* source_row_ptr = reinterpret_cast<RawT const*>(input) +
                                   source_row_idx * input_row_stride;
      for (int64_t col_idx = start_offset; col_idx < num_cols;
           col_idx += stride) {
        dest_row_ptr[col_idx] = source_row_ptr[col_idx];
      }
    }
  }
}

void shuffle_rows(const torch::stable::Tensor& input_tensor,
                  const torch::stable::Tensor& dst2src_map,
                  torch::stable::Tensor& output_tensor) {
  STD_TORCH_CHECK(input_tensor.scalar_type() == output_tensor.scalar_type(),
                  "Input and output tensors must have the same data type");
  STD_TORCH_CHECK(input_tensor.dim() == 2 && output_tensor.dim() == 2,
                  "Input and output tensors must be 2D tensors");
  STD_TORCH_CHECK(dst2src_map.dim() == 1, "dst2src_map must be a 1D tensor");
  STD_TORCH_CHECK(
      dst2src_map.scalar_type() == torch::headeronly::ScalarType::Int,
      "dst2src_map must be int32");
  STD_TORCH_CHECK(input_tensor.device() == output_tensor.device() &&
                      dst2src_map.device() == output_tensor.device(),
                  "input_tensor, dst2src_map, and output_tensor must be on the "
                  "same device");

  const int64_t num_dest_rows = output_tensor.size(0);
  const int64_t num_src_rows = input_tensor.size(0);
  const int64_t num_cols = input_tensor.size(1);

  STD_TORCH_CHECK(output_tensor.size(1) == num_cols,
                  "Input and output tensors must have the same number of "
                  "columns");
  STD_TORCH_CHECK(dst2src_map.size(0) == num_dest_rows,
                  "dst2src_map length must match output_tensor rows");
  STD_TORCH_CHECK(
      num_cols <= 1 ||
          (input_tensor.stride(1) == 1 && output_tensor.stride(1) == 1),
      "Input and output tensors must be contiguous along columns (dim 1)");
  STD_TORCH_CHECK(num_dest_rows <= 1 || output_tensor.stride(0) >= num_cols,
                  "output_tensor must have non-overlapping row stride");
  STD_TORCH_CHECK(num_src_rows <= 1 || input_tensor.stride(0) >= 0,
                  "input_tensor must have non-negative row stride");

  const torch::stable::accelerator::DeviceGuard device_guard(
      output_tensor.get_device_index());
  auto stream = get_current_cuda_stream(output_tensor.get_device_index());

  const int64_t input_row_stride = input_tensor.stride(0);
  const int64_t output_row_stride = output_tensor.stride(0);
  const int64_t map_stride = dst2src_map.stride(0);
  constexpr int64_t kVecBytes = 16;
  const int64_t elem_bytes = input_tensor.element_size();
  const int64_t elem_per_thread = kVecBytes / elem_bytes;
  const bool can_vectorize =
      (num_cols % elem_per_thread == 0) &&
      (reinterpret_cast<uintptr_t>(input_tensor.const_data_ptr()) % kVecBytes ==
       0) &&
      (reinterpret_cast<uintptr_t>(output_tensor.const_data_ptr()) %
           kVecBytes ==
       0) &&
      (num_src_rows <= 1 || (input_row_stride * elem_bytes) % kVecBytes == 0) &&
      (num_dest_rows <= 1 || (output_row_stride * elem_bytes) % kVecBytes == 0);

  const uint32_t blocks =
      static_cast<uint32_t>(std::min<int64_t>(num_dest_rows, int64_t(65535)));
  const uint32_t threads = 256;

  MOE_DISPATCH(input_tensor.scalar_type(), [&] {
    if (num_dest_rows == 0 || num_cols == 0) {
      return;
    }
    if (can_vectorize) {
      shuffleInputRowsKernel<scalar_t, true><<<blocks, threads, 0, stream>>>(
          reinterpret_cast<const scalar_t*>(input_tensor.const_data_ptr()),
          dst2src_map.const_data_ptr<int32_t>(),
          reinterpret_cast<scalar_t*>(output_tensor.mutable_data_ptr()),
          num_src_rows, num_dest_rows, num_cols, input_row_stride,
          output_row_stride, map_stride);
    } else {
      shuffleInputRowsKernel<scalar_t, false><<<blocks, threads, 0, stream>>>(
          reinterpret_cast<const scalar_t*>(input_tensor.const_data_ptr()),
          dst2src_map.const_data_ptr<int32_t>(),
          reinterpret_cast<scalar_t*>(output_tensor.mutable_data_ptr()),
          num_src_rows, num_dest_rows, num_cols, input_row_stride,
          output_row_stride, map_stride);
    }
  });
}

#else

int64_t moe_permute_sort_workspace_size(int64_t num_expanded_rows,
                                        int64_t n_expert) {
  STD_TORCH_CHECK(
      false, "moe_permute_sort_workspace_size is not supported on CUDA < 12.0");
}

void moe_permute(const torch::stable::Tensor& input,
                 const torch::stable::Tensor& topk_ids,
                 const torch::stable::Tensor& token_expert_indices,
                 const std::optional<torch::stable::Tensor>& expert_map,
                 int64_t n_expert, int64_t n_local_expert, int64_t topk,
                 torch::stable::Tensor& permuted_input,
                 torch::stable::Tensor& expert_first_token_offset,
                 torch::stable::Tensor& inv_permuted_idx,
                 torch::stable::Tensor& permuted_idx) {
  STD_TORCH_CHECK(false, "moe_permute is not supported on CUDA < 12.0");
}

void moe_permute_with_scratch(
    const torch::stable::Tensor& input, const torch::stable::Tensor& topk_ids,
    const torch::stable::Tensor& token_expert_indices,
    const std::optional<torch::stable::Tensor>& expert_map, int64_t n_expert,
    int64_t n_local_expert, int64_t topk, torch::stable::Tensor& permuted_input,
    torch::stable::Tensor& expert_first_token_offset,
    torch::stable::Tensor& inv_permuted_idx,
    torch::stable::Tensor& permuted_idx, torch::stable::Tensor& sort_workspace,
    torch::stable::Tensor& permuted_experts_id,
    torch::stable::Tensor& sorted_row_idx,
    torch::stable::Tensor& topk_ids_for_sort) {
  STD_TORCH_CHECK(false,
                  "moe_permute_with_scratch is not supported on CUDA < 12.0");
}

void moe_unpermute(
    const torch::stable::Tensor& permuted_hidden_states,
    const torch::stable::Tensor& topk_weights,
    const torch::stable::Tensor& inv_permuted_idx,
    const std::optional<torch::stable::Tensor>& expert_first_token_offset,
    int64_t topk, torch::stable::Tensor& hidden_states) {
  STD_TORCH_CHECK(false, "moe_unpermute is not supported on CUDA < 12.0");
}

void moe_prepare_scatter(const torch::stable::Tensor& topk_ids,
                         const torch::stable::Tensor& token_expert_indices,
                         const std::optional<torch::stable::Tensor>& expert_map,
                         int64_t n_expert, int64_t n_local_expert,
                         torch::stable::Tensor& expert_first_token_offset,
                         torch::stable::Tensor& scatter_idx,
                         torch::stable::Tensor& sort_workspace,
                         torch::stable::Tensor& sorted_experts,
                         torch::stable::Tensor& sorted_rows,
                         torch::stable::Tensor& topk_ids_for_sort) {
  STD_TORCH_CHECK(false, "moe_prepare_scatter is not supported on CUDA < 12.0");
}

#endif

bool moe_permute_unpermute_supported() {
#if defined(CUDA_VERSION) && (CUDA_VERSION >= 12000)
  return true;
#else
  return false;
#endif
}

STABLE_TORCH_LIBRARY_IMPL(_moe_C, CUDA, m) {
  m.impl("moe_permute", TORCH_BOX(&moe_permute));
  m.impl("moe_permute_with_scratch", TORCH_BOX(&moe_permute_with_scratch));
  m.impl("moe_prepare_scatter", TORCH_BOX(&moe_prepare_scatter));
  m.impl("moe_unpermute", TORCH_BOX(&moe_unpermute));
}
