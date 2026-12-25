
#include "../../torch_utils.h"

#include "../../dispatch_utils.h"
#include "core/utils.hpp"
#include "layernorm_utils.cuh"
#include "quant_conversions.cuh"

#include <cstdint>

namespace vllm {

__device__ __forceinline__ bool is_ptr_aligned(void const* ptr,
                                               size_t alignment) {
  return reinterpret_cast<uintptr_t>(ptr) % alignment == 0;
}

// Vectorized kernels load/store vec4_t<scalar_t> and q8x4_t<scalar_out_t>.
// hidden_size and input_stride multiples of 4 keep later tokens aligned only
// when the base pointers themselves satisfy those vector alignments.
template <typename scalar_t, typename scalar_out_t>
__device__ __forceinline__ bool rms_norm_quant_can_vectorize(
    scalar_out_t const* out, scalar_t const* input, scalar_t const* weight,
    int32_t const hidden_size, int32_t const input_stride,
    scalar_t const* residual) {
  bool const dims_ok = hidden_size % 4 == 0 and input_stride % 4 == 0;
  bool const ptrs_ok = is_ptr_aligned(input, alignof(vec4_t<scalar_t>)) and
                       is_ptr_aligned(weight, alignof(vec4_t<scalar_t>)) and
                       is_ptr_aligned(out, alignof(q8x4_t<scalar_out_t>)) and
                       (residual == nullptr or
                        is_ptr_aligned(residual, alignof(vec4_t<scalar_t>)));
  return dims_ok and ptrs_ok;
}

template <typename scalar_t, typename scalar_out_t, bool has_residual = false>
__device__ void rms_norm_dynamic_per_token_quant_vec(
    scalar_out_t* __restrict__ out,       // [..., hidden_size]
    float* __restrict__ scales,           // [num_tokens]
    scalar_t const* __restrict__ input,   // [..., hidden_size]
    scalar_t const* __restrict__ weight,  // [hidden_size]
    float const* scale_ub, float const var_epsilon, int32_t const hidden_size,
    int32_t const input_stride, scalar_t* __restrict__ residual = nullptr) {
  float rms = 0.0f;
  float token_scale = 0.0f;

  // Compute rms
  vllm::vectorized::compute_rms<scalar_t, has_residual>(
      &rms, input, hidden_size, input_stride, var_epsilon, residual);

  // Compute scale
  vllm::vectorized::compute_dynamic_per_token_scales<scalar_t, scalar_out_t,
                                                     has_residual>(
      &token_scale, scales, input, weight, rms, scale_ub, hidden_size,
      input_stride, residual);

  // RMS Norm + Quant
  if constexpr (std::is_same_v<scalar_out_t, int8_t>) {
    token_scale = 1.0f / token_scale;
    vllm::vectorized::norm_and_quant<scalar_t, scalar_out_t, true,
                                     has_residual>(out, input, weight, rms,
                                                   &token_scale, hidden_size,
                                                   input_stride, residual);
  } else {
    // FP8 - Do not invert token_scale for exact match with FBGemm
    vllm::vectorized::norm_and_quant<scalar_t, scalar_out_t, false,
                                     has_residual>(out, input, weight, rms,
                                                   &token_scale, hidden_size,
                                                   input_stride, residual);
  }
}

// RMS norm + quant kernel
template <typename scalar_t, typename scalar_out_t, bool has_residual = false>
__global__ void rms_norm_dynamic_per_token_quant_kernel(
    scalar_out_t* __restrict__ out,       // [..., hidden_size]
    float* __restrict__ scales,           // [num_tokens]
    scalar_t const* __restrict__ input,   // [..., hidden_size]
    scalar_t const* __restrict__ weight,  // [hidden_size]
    float const* scale_ub, float const var_epsilon, int32_t const hidden_size,
    int32_t const input_stride, scalar_t* __restrict__ residual = nullptr) {
  // Vectorization requires hidden_size/input_stride multiples of 4 and
  // vec4/q8x4 alignment of input, weight, residual, and out. Contiguous
  // views with a non-zero storage offset can still be misaligned.
  bool const can_vectorize =
      rms_norm_quant_can_vectorize<scalar_t, scalar_out_t>(
          out, input, weight, hidden_size, input_stride, residual);

  if (can_vectorize) {
    return rms_norm_dynamic_per_token_quant_vec<scalar_t, scalar_out_t,
                                                has_residual>(
        out, scales, input, weight, scale_ub, var_epsilon, hidden_size,
        input_stride, residual);
  }

  float rms = 0.0f;
  float token_scale = 0.0f;

  // Compute RMS
  vllm::compute_rms<scalar_t, has_residual>(
      &rms, input, hidden_size, input_stride, var_epsilon, residual);
  // Compute Scale
  vllm::compute_dynamic_per_token_scales<scalar_t, scalar_out_t, has_residual>(
      &token_scale, scales, input, weight, rms, scale_ub, hidden_size,
      input_stride, residual);

  // RMS Norm + Quant
  if constexpr (std::is_same_v<scalar_out_t, int8_t>) {
    token_scale = 1.0f / token_scale;
    vllm::norm_and_quant<scalar_t, scalar_out_t, true, has_residual>(
        out, input, weight, rms, &token_scale, hidden_size, input_stride,
        residual);
  } else {
    // FP8 - Do not invert s_token_scale for exact match with FBGemm
    vllm::norm_and_quant<scalar_t, scalar_out_t, false, has_residual>(
        out, input, weight, rms, &token_scale, hidden_size, input_stride,
        residual);
  }
}

// RMS norm + quant kernel
template <typename scalar_t, typename scalar_out_t, bool has_residual = false,
          bool is_scale_transposed = false, int32_t group_size = 0>
__global__ void rms_norm_per_block_quant_kernel(
    scalar_out_t* __restrict__ out,  // [..., hidden_size]
    float* __restrict__ scales,      // [num_tokens, hidden_size / group_size]
                                     // or
                                     // [hidden_size / group_size, num_tokens]
    scalar_t const* __restrict__ input,   // [..., hidden_size]
    scalar_t const* __restrict__ weight,  // [hidden_size]
    float const* scale_ub, float const var_epsilon, int32_t const hidden_size,
    int32_t const input_stride, scalar_t* __restrict__ residual = nullptr,
    int64_t outer_scale_stride = 1) {
  // Host dispatch already requires hidden_size, input_stride, and group_size
  // to be multiples of 4. Fall back to the scalar kernels when any vectorized
  // pointer is misaligned.
  bool const can_vectorize =
      rms_norm_quant_can_vectorize<scalar_t, scalar_out_t>(
          out, input, weight, hidden_size, input_stride, residual);

  float rms;
  if (can_vectorize) {
    // Compute RMS
    vllm::vectorized::compute_rms<scalar_t, has_residual>(
        &rms, input, hidden_size, input_stride, var_epsilon, residual);

    // Compute Scale
    vllm::vectorized::compute_dynamic_per_token_scales<
        scalar_t, scalar_out_t, has_residual, is_scale_transposed, group_size>(
        nullptr, scales, input, weight, rms, scale_ub, hidden_size,
        input_stride, residual, outer_scale_stride);

    // RMS Norm + Quant
    // For int8, don't invert token_scale here: do it inside the
    // norm_and_quant kernel. We do it because particular elements of
    // token_scale can be shared between multiple threads, so this way, we
    // avoid extra synchronization overhead.
    vllm::vectorized::norm_and_quant<
        scalar_t, scalar_out_t, std::is_same_v<scalar_out_t, int8_t>,
        has_residual, is_scale_transposed, group_size>(
        out, input, weight, rms, scales, hidden_size, input_stride, residual,
        outer_scale_stride);
    return;
  }

  vllm::compute_rms<scalar_t, has_residual>(
      &rms, input, hidden_size, input_stride, var_epsilon, residual);
  vllm::compute_dynamic_per_token_scales<scalar_t, scalar_out_t, has_residual,
                                         is_scale_transposed>(
      nullptr, scales, input, weight, rms, scale_ub, hidden_size, input_stride,
      residual, group_size, outer_scale_stride);
  vllm::norm_and_quant<scalar_t, scalar_out_t,
                       std::is_same_v<scalar_out_t, int8_t>, has_residual,
                       is_scale_transposed>(out, input, weight, rms, scales,
                                            hidden_size, input_stride, residual,
                                            group_size, outer_scale_stride);
}

}  // namespace vllm

// Residual add + RMS norm + dynamic per token
template <typename scalar_in_t>
void rms_norm_dynamic_per_token_quant_dispatch(
    torch::stable::Tensor& out,           // [..., hidden_size]
    torch::stable::Tensor const& input,   // [..., hidden_size]
    torch::stable::Tensor const& weight,  // [hidden_size]
    torch::stable::Tensor& scales,        // [num_tokens]
    double const var_epsilon,  // Variance epsilon used in norm calculation
    std::optional<torch::stable::Tensor> const& scale_ub,
    std::optional<torch::stable::Tensor>& residual) {
  int32_t hidden_size = input.size(-1);
  int32_t input_stride =
      torch::stable::view(input, {-1, hidden_size}).stride(0);
  auto num_tokens = input.numel() / hidden_size;

  dim3 grid(num_tokens);
  dim3 block(std::min(hidden_size, 1024));
  const torch::stable::accelerator::DeviceGuard device_guard(
      input.get_device_index());
  const cudaStream_t stream = get_current_cuda_stream();

  VLLM_STABLE_DISPATCH_BOOL(residual.has_value(), has_residual, [&] {
    VLLM_STABLE_DISPATCH_QUANT_TYPES(
        out.scalar_type(), "rms_norm_dynamic_per_token_quant_kernel", [&] {
          vllm::rms_norm_dynamic_per_token_quant_kernel<scalar_in_t, scalar_t,
                                                        has_residual>
              <<<grid, block, 0, stream>>>(
                  out.mutable_data_ptr<scalar_t>(),
                  scales.mutable_data_ptr<float>(),
                  input.const_data_ptr<scalar_in_t>(),
                  weight.const_data_ptr<scalar_in_t>(),
                  scale_ub.has_value() ? scale_ub->const_data_ptr<float>()
                                       : nullptr,
                  var_epsilon, hidden_size, input_stride,
                  has_residual ? residual->mutable_data_ptr<scalar_in_t>()
                               : nullptr);
        });
  });
}

void rms_norm_dynamic_per_token_quant(
    torch::stable::Tensor& out,           // [..., hidden_size]
    torch::stable::Tensor const& input,   // [..., hidden_size]
    torch::stable::Tensor const& weight,  // [hidden_size]
    torch::stable::Tensor& scales,        // [num_tokens]
    double const var_epsilon,  // Variance epsilon used in norm calculation
    std::optional<torch::stable::Tensor> scale_ub,
    std::optional<torch::stable::Tensor> residual) {
  static torch::headeronly::ScalarType kFp8Type =
      is_fp8_ocp() ? torch::headeronly::ScalarType::Float8_e4m3fn
                   : torch::headeronly::ScalarType::Float8_e4m3fnuz;
  STD_TORCH_CHECK(out.scalar_type() == kFp8Type ||
                  out.scalar_type() == torch::headeronly::ScalarType::Char);
  STD_TORCH_CHECK(out.is_contiguous());
  STD_TORCH_CHECK(input.stride(-1) == 1,
                  "Input must be contiguous in the last dimension");

  if (scale_ub.has_value()) {
    STD_TORCH_CHECK(out.scalar_type() == kFp8Type);
  }
  STD_TORCH_CHECK(weight.scalar_type() == input.scalar_type());
  STD_TORCH_CHECK(scales.scalar_type() == torch::headeronly::ScalarType::Float);
  if (residual) {
    STD_TORCH_CHECK(residual->scalar_type() == input.scalar_type());
    STD_TORCH_CHECK(residual->is_contiguous());
  }

  VLLM_STABLE_DISPATCH_FLOATING_TYPES(
      input.scalar_type(), "rms_norm_dynamic_per_token_quant_dispatch", [&] {
        rms_norm_dynamic_per_token_quant_dispatch<scalar_t>(
            out, input, weight, scales, var_epsilon, scale_ub, residual);
      });
}

// Residual add + RMS norm + dynamic per token
void rms_norm_per_block_quant_dispatch(
    torch::stable::Tensor& out,           // [..., hidden_size]
    torch::stable::Tensor const& input,   // [..., hidden_size]
    torch::stable::Tensor const& weight,  // [hidden_size]
    torch::stable::Tensor& scales,        // [num_tokens, hidden_size /
                                          // group_size] or
                                          // [hidden_size / group_size,
                                          // num_tokens]
    int32_t group_size,
    double const var_epsilon,  // Variance epsilon used in norm calculation
    std::optional<torch::stable::Tensor> const& scale_ub,
    std::optional<torch::stable::Tensor>& residual, bool is_scale_transposed) {
  int32_t hidden_size = input.size(-1);
  int32_t input_stride =
      torch::stable::view(input, {-1, hidden_size}).stride(0);

  STD_TORCH_CHECK(hidden_size % 4 == 0,
                  "Hidden size must be divisible by 4 for vectorized access");
  STD_TORCH_CHECK(input_stride % 4 == 0,
                  "Input stride must be divisible by 4 for vectorized access");
  STD_TORCH_CHECK(group_size % 4 == 0,
                  "Group size must be divisible by 4 for vectorized access");

  auto num_tokens = input.numel() / hidden_size;

  dim3 grid(num_tokens);
  const bool batch_invariant_launch = vllm::vllm_is_batch_invariant();
  const int max_block_size =
      batch_invariant_launch ? 512 : ((num_tokens <= 256) ? 512 : 256);
  dim3 block(std::min(hidden_size, max_block_size));
  const torch::stable::accelerator::DeviceGuard device_guard(
      input.get_device_index());
  const cudaStream_t stream = get_current_cuda_stream();

  VLLM_STABLE_DISPATCH_FLOATING_TYPES(
      input.scalar_type(), "rms_norm_per_block_quant_fp_dispatch", [&] {
        using scalar_in_t = scalar_t;
        VLLM_STABLE_DISPATCH_GROUP_SIZE(group_size, gs, [&] {
          VLLM_STABLE_DISPATCH_BOOL(residual.has_value(), has_residual, [&] {
            VLLM_STABLE_DISPATCH_BOOL(
                is_scale_transposed, transpose_scale, [&] {
                  VLLM_STABLE_DISPATCH_QUANT_TYPES(
                      out.scalar_type(), "rms_norm_per_block_quant_kernel",
                      [&] {
                        vllm::rms_norm_per_block_quant_kernel<
                            scalar_in_t, scalar_t, has_residual,
                            transpose_scale, gs><<<grid, block, 0, stream>>>(
                            out.mutable_data_ptr<scalar_t>(),
                            scales.mutable_data_ptr<float>(),
                            input.const_data_ptr<scalar_in_t>(),
                            weight.const_data_ptr<scalar_in_t>(),
                            scale_ub.has_value()
                                ? scale_ub->const_data_ptr<float>()
                                : nullptr,
                            var_epsilon, hidden_size, input_stride,
                            has_residual
                                ? residual->mutable_data_ptr<scalar_in_t>()
                                : nullptr,
                            scales.stride(1));
                      });
                });
          });
        });
      });
}

void rms_norm_per_block_quant(torch::stable::Tensor& out,
                              torch::stable::Tensor const& input,
                              torch::stable::Tensor const& weight,
                              torch::stable::Tensor& scales,
                              double const var_epsilon,
                              std::optional<torch::stable::Tensor> scale_ub,
                              std::optional<torch::stable::Tensor> residual,
                              int64_t group_size, bool is_scale_transposed) {
  static torch::headeronly::ScalarType kFp8Type =
      is_fp8_ocp() ? torch::headeronly::ScalarType::Float8_e4m3fn
                   : torch::headeronly::ScalarType::Float8_e4m3fnuz;
  STD_TORCH_CHECK(out.scalar_type() == kFp8Type ||
                  out.scalar_type() == torch::headeronly::ScalarType::Char);
  STD_TORCH_CHECK(out.is_contiguous());
  STD_TORCH_CHECK(input.stride(-1) == 1,
                  "Input must be contiguous in the last dimension");

  if (scale_ub.has_value()) {
    STD_TORCH_CHECK(out.scalar_type() == kFp8Type);
  }
  STD_TORCH_CHECK(weight.scalar_type() == input.scalar_type());
  STD_TORCH_CHECK(scales.scalar_type() == torch::headeronly::ScalarType::Float);
  if (residual) {
    STD_TORCH_CHECK(residual->scalar_type() == input.scalar_type());
    STD_TORCH_CHECK(residual->is_contiguous());
  }

  STD_TORCH_CHECK(group_size == 128 || group_size == 64,
                  "Unsupported group size: ", group_size);

  if (scales.stride(1) > 1) {
    STD_TORCH_CHECK(
        is_scale_transposed,
        "Outer scale stride must be 1 when scales are not transposed");
  }

  int64_t hidden_size = input.size(-1);
  STD_TORCH_CHECK(hidden_size > 0 && hidden_size % group_size == 0,
                  "hidden_size must be a positive multiple of group_size");
  int64_t num_tokens = input.numel() / hidden_size;
  int64_t num_groups = hidden_size / group_size;
  STD_TORCH_CHECK(scales.numel() >= num_tokens * num_groups,
                  "scales buffer too small: need ", num_tokens * num_groups,
                  " elements, got ", scales.numel());

  rms_norm_per_block_quant_dispatch(out, input, weight, scales, group_size,
                                    var_epsilon, scale_ub, residual,
                                    is_scale_transposed);
}
