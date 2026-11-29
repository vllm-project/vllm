#include <algorithm>
#include <cstdint>
#include <numeric>
#include <utility>
#include <vector>

#include "torch_utils.h"

#include "cub_helpers.h"
#include "core/utils.hpp"
#include "type_convert.cuh"
#include "dispatch_utils.h"
#include "quantization/vectorization_utils.cuh"

namespace vllm {

template <int NUM_DIMS>
__device__ __forceinline__ int64_t
compute_row_offset(int64_t token_idx, int64_t stride_d2, int64_t stride_d3,
                   int64_t stride_d4, int64_t shape_d2, int64_t shape_d3) {
  if constexpr (NUM_DIMS == 2) {
    return token_idx * stride_d2;
  } else if constexpr (NUM_DIMS == 3) {
    const int64_t batch_idx = token_idx / shape_d2;
    const int64_t head_idx = token_idx % shape_d2;
    return batch_idx * stride_d3 + head_idx * stride_d2;
  } else if constexpr (NUM_DIMS == 4) {
    const int64_t inner = shape_d3 * shape_d2;
    const int64_t batch_idx = token_idx / inner;
    const int64_t remaining = token_idx % inner;
    const int64_t seq_idx = remaining / shape_d2;
    const int64_t head_idx = remaining % shape_d2;
    return batch_idx * stride_d4 + seq_idx * stride_d3 + head_idx * stride_d2;
  }
  return 0;
}

// TODO(woosuk): Further optimize this kernel.
template <typename scalar_t, int VEC_SIZE, int NUM_DIMS, bool HasWeight>
__global__ void rms_norm_kernel(
    scalar_t* __restrict__ out,           // [..., hidden_size]
    const int64_t out_stride_d2,          // out.stride(-2)
    const int64_t out_stride_d3,          // out.stride(-3)
    const int64_t out_stride_d4,          // out.stride(-4)
    const scalar_t* __restrict__ input,   // [..., hidden_size]
    const int64_t input_stride_d2,        // input.stride(-2)
    const int64_t input_stride_d3,        // input.stride(-3)
    const int64_t input_stride_d4,        // input.stride(-4)
    const int64_t input_shape_d2,         // input.size(-2)
    const int64_t input_shape_d3,         // input.size(-3)
    const scalar_t* __restrict__ weight,  // [hidden_size] or
                                          // [num_groups, hidden_size];
                                          // null if !HasWeight
    const int64_t weight_stride,          // 0 or weight.stride(0)
    const float epsilon, const int num_tokens, const int hidden_size) {
  __shared__ float s_variance;
  float variance = 0.0f;
  const int64_t token_idx = blockIdx.x;
  const scalar_t* input_row =
      input + compute_row_offset<NUM_DIMS>(token_idx, input_stride_d2,
                                           input_stride_d3, input_stride_d4,
                                           input_shape_d2, input_shape_d3);
  scalar_t* out_row = out + compute_row_offset<NUM_DIMS>(
                                token_idx, out_stride_d2, out_stride_d3,
                                out_stride_d4, input_shape_d2, input_shape_d3);
  const scalar_t* weight_row = nullptr;
  if constexpr (HasWeight) {
    if constexpr (NUM_DIMS == 2) {
      weight_row = weight + token_idx * weight_stride;
    } else if constexpr (NUM_DIMS == 3) {
      weight_row = weight + (token_idx / input_shape_d2) * weight_stride;
    } else if constexpr (NUM_DIMS == 4) {
      weight_row = weight + (token_idx / (input_shape_d3 * input_shape_d2)) *
                                weight_stride;
    }
  }

  auto vec_op = [&variance](const vec_n_t<scalar_t, VEC_SIZE>& vec) {
#pragma unroll
    for (int i = 0; i < VEC_SIZE; ++i) {
      float x = static_cast<float>(vec.val[i]);
      variance += x * x;
    }
  };
  auto scalar_op = [&variance](const scalar_t& val) {
    float x = static_cast<float>(val);
    variance += x * x;
  };
  vllm::vectorize_read_with_alignment<VEC_SIZE>(
      input_row, hidden_size, threadIdx.x, blockDim.x, vec_op, scalar_op);

  using BlockReduce = cub::BlockReduce<float, 1024>;
  __shared__ typename BlockReduce::TempStorage reduceStore;
  variance = BlockReduce(reduceStore).Reduce(variance, CubAddOp{}, blockDim.x);

  if (threadIdx.x == 0) {
    s_variance = rsqrtf(variance / hidden_size + epsilon);
  }
  __syncthreads();

  auto* v_in = reinterpret_cast<const vec_n_t<scalar_t, VEC_SIZE>*>(input_row);
  auto* v_w = reinterpret_cast<const vec_n_t<scalar_t, VEC_SIZE>*>(weight_row);
  auto* v_out = reinterpret_cast<vec_n_t<scalar_t, VEC_SIZE>*>(out_row);
  for (int i = threadIdx.x; i < hidden_size / VEC_SIZE; i += blockDim.x) {
    vec_n_t<scalar_t, VEC_SIZE> dst;
    vec_n_t<scalar_t, VEC_SIZE> src1 = v_in[i];
    vec_n_t<scalar_t, VEC_SIZE> src2;
    if constexpr (HasWeight) {
      src2 = v_w[i];
    }
#pragma unroll
    for (int j = 0; j < VEC_SIZE; j++) {
      float x = static_cast<float>(src1.val[j]);
      if constexpr (HasWeight) {
        float w = static_cast<float>(src2.val[j]);
        dst.val[j] = static_cast<scalar_t>(x * s_variance * w);
      } else {
        dst.val[j] = static_cast<scalar_t>(x * s_variance);
      }
    }
    v_out[i] = dst;
  }
}

/* Function specialization in the case of FP16/BF16 tensors.
   Additional optimizations we can make in this case are
   packed and vectorized operations, which help with the
   memory latency bottleneck. */
template <typename scalar_t, int width, int NUM_DIMS, bool HasWeight>
__global__ std::enable_if_t<(width > 0) && _typeConvert<scalar_t>::exists>
fused_add_rms_norm_kernel(
    scalar_t* __restrict__ input,  // [..., hidden_size]
    const int64_t input_stride_d2, const int64_t input_stride_d3,
    const int64_t input_stride_d4,
    scalar_t* __restrict__ residual,  // [..., hidden_size]
    const int64_t residual_stride_d2, const int64_t residual_stride_d3,
    const int64_t residual_stride_d4, const int64_t shape_d2,
    const int64_t shape_d3,
    const scalar_t* __restrict__ weight,  // [hidden_size], null if !HasWeight
    const float epsilon, const int num_tokens, const int hidden_size) {
  // Sanity checks on our vector struct and type-punned pointer arithmetic
  static_assert(std::is_pod_v<_f16Vec<scalar_t, width>>);
  static_assert(sizeof(_f16Vec<scalar_t, width>) == sizeof(scalar_t) * width);

  const int vec_hidden_size = hidden_size / width;
  const int64_t token_idx = blockIdx.x;
  const int64_t input_offset =
      compute_row_offset<NUM_DIMS>(token_idx, input_stride_d2, input_stride_d3,
                                   input_stride_d4, shape_d2, shape_d3);
  const int64_t residual_offset = compute_row_offset<NUM_DIMS>(
      token_idx, residual_stride_d2, residual_stride_d3, residual_stride_d4,
      shape_d2, shape_d3);
  __shared__ float s_variance;
  float variance = 0.0f;
  /* These and the argument pointers are all declared `restrict` as they are
     not aliased in practice. Argument pointers should not be dereferenced
     in this kernel as that would be undefined behavior */
  auto* __restrict__ input_v =
      reinterpret_cast<_f16Vec<scalar_t, width>*>(input + input_offset);
  auto* __restrict__ residual_v =
      reinterpret_cast<_f16Vec<scalar_t, width>*>(residual + residual_offset);
  auto* __restrict__ weight_v =
      reinterpret_cast<const _f16Vec<scalar_t, width>*>(weight);

  for (int idx = threadIdx.x; idx < vec_hidden_size; idx += blockDim.x) {
    _f16Vec<scalar_t, width> temp = input_v[idx];
    temp += residual_v[idx];
    variance += temp.sum_squares();
    residual_v[idx] = temp;
  }

  using BlockReduce = cub::BlockReduce<float, 1024>;
  __shared__ typename BlockReduce::TempStorage reduceStore;
  variance = BlockReduce(reduceStore).Reduce(variance, CubAddOp{}, blockDim.x);

  if (threadIdx.x == 0) {
    s_variance = rsqrtf(variance / hidden_size + epsilon);
  }
  __syncthreads();

  for (int idx = threadIdx.x; idx < vec_hidden_size; idx += blockDim.x) {
    _f16Vec<scalar_t, width> res = residual_v[idx];
    _f16Vec<scalar_t, width> out;
    using Converter = _typeConvert<scalar_t>;
    if constexpr (HasWeight) {
      _f16Vec<scalar_t, width> w = weight_v[idx];
#pragma unroll
      for (int j = 0; j < width; ++j) {
        float x = Converter::convert(res.data[j]);
        float wf = Converter::convert(w.data[j]);
        out.data[j] = Converter::convert(x * s_variance * wf);
      }
    } else {
#pragma unroll
      for (int j = 0; j < width; ++j) {
        float x = Converter::convert(res.data[j]);
        out.data[j] = Converter::convert(x * s_variance);
      }
    }
    input_v[idx] = out;
  }
}

/* Generic fused_add_rms_norm_kernel
   The width field is not used here but necessary for other specializations.
 */
template <typename scalar_t, int width, int NUM_DIMS, bool HasWeight>
__global__ std::enable_if_t<(width == 0) || !_typeConvert<scalar_t>::exists>
fused_add_rms_norm_kernel(
    scalar_t* __restrict__ input,  // [..., hidden_size]
    const int64_t input_stride_d2, const int64_t input_stride_d3,
    const int64_t input_stride_d4,
    scalar_t* __restrict__ residual,  // [..., hidden_size]
    const int64_t residual_stride_d2, const int64_t residual_stride_d3,
    const int64_t residual_stride_d4, const int64_t shape_d2,
    const int64_t shape_d3,
    const scalar_t* __restrict__ weight,  // [hidden_size], null if !HasWeight
    const float epsilon, const int num_tokens, const int hidden_size) {
  __shared__ float s_variance;
  float variance = 0.0f;
  const int64_t token_idx = blockIdx.x;
  scalar_t* __restrict__ input_row =
      input + compute_row_offset<NUM_DIMS>(token_idx, input_stride_d2,
                                           input_stride_d3, input_stride_d4,
                                           shape_d2, shape_d3);
  scalar_t* __restrict__ residual_row =
      residual + compute_row_offset<NUM_DIMS>(
                     token_idx, residual_stride_d2, residual_stride_d3,
                     residual_stride_d4, shape_d2, shape_d3);

  for (int idx = threadIdx.x; idx < hidden_size; idx += blockDim.x) {
    scalar_t z = input_row[idx];
    z += residual_row[idx];
    float x = (float)z;
    variance += x * x;
    residual_row[idx] = z;
  }

  using BlockReduce = cub::BlockReduce<float, 1024>;
  __shared__ typename BlockReduce::TempStorage reduceStore;
  variance = BlockReduce(reduceStore).Reduce(variance, CubAddOp{}, blockDim.x);

  if (threadIdx.x == 0) {
    s_variance = rsqrtf(variance / hidden_size + epsilon);
  }
  __syncthreads();

  for (int idx = threadIdx.x; idx < hidden_size; idx += blockDim.x) {
    float x = (float)residual_row[idx];
    if constexpr (HasWeight) {
      float w = (float)weight[idx];
      input_row[idx] = (scalar_t)(x * s_variance * w);
    } else {
      input_row[idx] = (scalar_t)(x * s_variance);
    }
  }
}

}  // namespace vllm

namespace {

void check_non_overlapping_output(const torch::stable::Tensor& t,
                                  const char* name) {
  if (t.numel() <= 1 || t.is_contiguous()) {
    return;
  }
  const int ndim = t.dim();
  std::vector<std::pair<int64_t, int64_t>> stride_sizes;
  stride_sizes.reserve(ndim);
  for (int d = 0; d < ndim; ++d) {
    const int64_t sz = t.size(d);
    if (sz > 1) {
      STD_TORCH_CHECK(t.stride(d) > 0, name,
                      " must have positive strides for non-singleton "
                      "dimensions");
      stride_sizes.emplace_back(t.stride(d), sz);
    }
  }
  std::sort(stride_sizes.begin(), stride_sizes.end());
  for (size_t i = 0; i + 1 < stride_sizes.size(); ++i) {
    STD_TORCH_CHECK(stride_sizes[i + 1].first >=
                        stride_sizes[i].first * stride_sizes[i].second,
                    name, " must not have overlapping strides");
  }
}

uintptr_t fold_stride_byte_gcd(uintptr_t current_gcd, int64_t dim_size,
                               int64_t stride, size_t elem_bytes) {
  if (dim_size <= 1) {
    return current_gcd;
  }
  const uint64_t abs_stride = stride >= 0
                                  ? static_cast<uint64_t>(stride)
                                  : static_cast<uint64_t>(-(stride + 1)) + 1ULL;
  return std::gcd(current_gcd, static_cast<uintptr_t>(abs_stride * elem_bytes));
}

}  // namespace

void rms_norm(torch::stable::Tensor& out,    // [..., hidden_size]
              torch::stable::Tensor& input,  // [..., hidden_size]
              std::optional<torch::stable::Tensor> weight, double epsilon) {
  STD_TORCH_CHECK(input.dim() >= 2 && input.dim() <= 4,
                  "rms_norm expects a 2D, 3D, or 4D input tensor");
  STD_TORCH_CHECK(out.scalar_type() == input.scalar_type(),
                  "out and input must have the same dtype");
  STD_TORCH_CHECK(out.device() == input.device(),
                  "out and input must be on the same device");
  int hidden_size = input.size(-1);
  STD_TORCH_CHECK(out.dim() >= 1 && out.size(-1) == hidden_size,
                  "out and input must have the same hidden_size");
  STD_TORCH_CHECK(hidden_size <= 1 || out.stride(-1) == 1,
                  "out must be contiguous in the last dimension");
  STD_TORCH_CHECK(out.numel() == input.numel(),
                  "out and input must have the same numel");
  if (!out.is_contiguous()) {
    STD_TORCH_CHECK(out.sizes().equals(input.sizes()),
                    "non-contiguous out must have the same shape as input");
    check_non_overlapping_output(out, "out");
  }

  if (hidden_size > 1 && input.stride(-1) != 1) {
    input = torch::stable::contiguous(input);
  }
  STD_TORCH_CHECK(hidden_size <= 1 || input.stride(-1) == 1);

  int64_t weight_stride = 0;
  if (weight.has_value()) {
    STD_TORCH_CHECK(weight->scalar_type() == input.scalar_type(),
                    "weight and input must have the same dtype");
    STD_TORCH_CHECK(weight->device() == input.device(),
                    "weight and input must be on the same device");
    if (weight->dim() == 1) {
      STD_TORCH_CHECK(weight->size(0) == hidden_size);
      STD_TORCH_CHECK(hidden_size <= 1 || weight->stride(0) == 1,
                      "1D rms_norm weight must be contiguous");
    } else if (weight->dim() == 2) {
      STD_TORCH_CHECK(weight->size(0) == input.size(0));
      STD_TORCH_CHECK(weight->size(-1) == hidden_size);
      STD_TORCH_CHECK(hidden_size <= 1 || weight->stride(1) == 1,
                      "2D rms_norm weight must have stride(1) == 1");
      weight_stride = weight->stride(0);
    } else {
      STD_TORCH_CHECK(false, "rms_norm weight must be 1D or 2D");
    }
  }

  if (hidden_size == 0) {
    STD_TORCH_CHECK(input.numel() == 0,
                    "hidden_size must be positive when input is non-empty");
    return;
  }
  int num_tokens = input.numel() / hidden_size;
  int num_dims = input.dim();
  int64_t input_stride_d2 = input.stride(-2);
  int64_t input_stride_d3 = (num_dims >= 3) ? input.stride(-3) : 0;
  int64_t input_stride_d4 = (num_dims >= 4) ? input.stride(-4) : 0;
  int64_t input_shape_d2 = (num_dims >= 3) ? input.size(-2) : 0;
  int64_t input_shape_d3 = (num_dims >= 4) ? input.size(-3) : 0;

  int64_t out_stride_d2 = hidden_size;
  int64_t out_stride_d3 =
      (num_dims >= 3) ? input_shape_d2 * static_cast<int64_t>(hidden_size) : 0;
  int64_t out_stride_d4 = (num_dims >= 4) ? input_shape_d3 * out_stride_d3 : 0;
  if (!out.is_contiguous()) {
    out_stride_d2 = out.stride(-2);
    out_stride_d3 = (num_dims >= 3) ? out.stride(-3) : 0;
    out_stride_d4 = (num_dims >= 4) ? out.stride(-4) : 0;
  }

  // For large num_tokens, use smaller blocks to increase SM concurrency.
  const bool batch_invariant_launch = vllm::vllm_is_batch_invariant();
  const int max_block_size =
      batch_invariant_launch ? 1024 : ((num_tokens < 256) ? 1024 : 256);
  const torch::stable::accelerator::DeviceGuard device_guard(
      input.get_device_index());
  const cudaStream_t stream = get_current_cuda_stream();
  const bool has_weight = weight.has_value();
  VLLM_STABLE_DISPATCH_RANK234(num_dims, [&] {
    VLLM_STABLE_DISPATCH_FLOATING_TYPES(
        input.scalar_type(), "rms_norm_kernel", [&] {
          if (num_tokens == 0) {
            return;
          }
          scalar_t* out_ptr = out.mutable_data_ptr<scalar_t>();
          const scalar_t* input_ptr = input.const_data_ptr<scalar_t>();
          const scalar_t* weight_ptr =
              has_weight ? weight->const_data_ptr<scalar_t>() : nullptr;

          constexpr size_t elem_bytes = sizeof(scalar_t);
          uintptr_t byte_gcd = 16;
          byte_gcd = std::gcd(byte_gcd,
                              static_cast<uintptr_t>(hidden_size) * elem_bytes);
          byte_gcd = std::gcd(byte_gcd, reinterpret_cast<uintptr_t>(input_ptr));
          byte_gcd = std::gcd(byte_gcd, reinterpret_cast<uintptr_t>(out_ptr));
          if (has_weight) {
            byte_gcd =
                std::gcd(byte_gcd, reinterpret_cast<uintptr_t>(weight_ptr));
          }
          byte_gcd = fold_stride_byte_gcd(byte_gcd, input.size(-2),
                                          input_stride_d2, elem_bytes);
          byte_gcd = fold_stride_byte_gcd(byte_gcd, input.size(-2),
                                          out_stride_d2, elem_bytes);
          if (num_dims >= 3) {
            byte_gcd = fold_stride_byte_gcd(byte_gcd, input.size(-3),
                                            input_stride_d3, elem_bytes);
            byte_gcd = fold_stride_byte_gcd(byte_gcd, input.size(-3),
                                            out_stride_d3, elem_bytes);
          }
          if (num_dims >= 4) {
            byte_gcd = fold_stride_byte_gcd(byte_gcd, input.size(-4),
                                            input_stride_d4, elem_bytes);
            byte_gcd = fold_stride_byte_gcd(byte_gcd, input.size(-4),
                                            out_stride_d4, elem_bytes);
          }
          if (has_weight && weight->dim() == 2) {
            byte_gcd = fold_stride_byte_gcd(byte_gcd, weight->size(0),
                                            weight_stride, elem_bytes);
          }

          const int calculated_vec_size =
              (byte_gcd % elem_bytes == 0)
                  ? std::max<int>(1, static_cast<int>(byte_gcd / elem_bytes))
                  : 1;
          const int block_size =
              std::min(hidden_size / calculated_vec_size, max_block_size);
          dim3 grid(num_tokens);
          dim3 block(block_size);
          VLLM_STABLE_DISPATCH_VEC_SIZE(calculated_vec_size, [&] {
            if (has_weight) {
              vllm::rms_norm_kernel<scalar_t, vec_size, tensor_rank, true>
                  <<<grid, block, 0, stream>>>(
                      out_ptr, out_stride_d2, out_stride_d3, out_stride_d4,
                      input_ptr, input_stride_d2, input_stride_d3,
                      input_stride_d4, input_shape_d2, input_shape_d3,
                      weight_ptr, weight_stride, epsilon, num_tokens,
                      hidden_size);
            } else {
              vllm::rms_norm_kernel<scalar_t, vec_size, tensor_rank, false>
                  <<<grid, block, 0, stream>>>(
                      out_ptr, out_stride_d2, out_stride_d3, out_stride_d4,
                      input_ptr, input_stride_d2, input_stride_d3,
                      input_stride_d4, input_shape_d2, input_shape_d3,
                      weight_ptr, /*weight_stride=*/0, epsilon, num_tokens,
                      hidden_size);
            }
          });
        });
  });
}

#define LAUNCH_FUSED_ADD_RMS_NORM(width, has_weight)                           \
  VLLM_STABLE_DISPATCH_RANK234(effective_num_dims, [&] {                       \
    VLLM_STABLE_DISPATCH_FLOATING_TYPES(                                       \
        input.scalar_type(), "fused_add_rms_norm_kernel", [&] {                \
          if (num_tokens == 0) {                                               \
            return;                                                            \
          }                                                                    \
          if (has_weight) {                                                    \
            vllm::fused_add_rms_norm_kernel<scalar_t, width, tensor_rank,      \
                                            true><<<grid, block, 0, stream>>>( \
                input.mutable_data_ptr<scalar_t>(), input_stride_d2,           \
                input_stride_d3, input_stride_d4,                              \
                residual.mutable_data_ptr<scalar_t>(), residual_stride_d2,     \
                residual_stride_d3, residual_stride_d4, shape_d2, shape_d3,    \
                weight->const_data_ptr<scalar_t>(), epsilon, num_tokens,       \
                hidden_size);                                                  \
          } else {                                                             \
            vllm::fused_add_rms_norm_kernel<scalar_t, width, tensor_rank,      \
                                            false>                             \
                <<<grid, block, 0, stream>>>(                                  \
                    input.mutable_data_ptr<scalar_t>(), input_stride_d2,       \
                    input_stride_d3, input_stride_d4,                          \
                    residual.mutable_data_ptr<scalar_t>(), residual_stride_d2, \
                    residual_stride_d3, residual_stride_d4, shape_d2,          \
                    shape_d3, nullptr, epsilon, num_tokens, hidden_size);      \
          }                                                                    \
        });                                                                    \
  });

void fused_add_rms_norm(torch::stable::Tensor& input,     // [..., hidden_size]
                        torch::stable::Tensor& residual,  // [..., hidden_size]
                        std::optional<torch::stable::Tensor> weight,
                        double epsilon) {
  STD_TORCH_CHECK(input.scalar_type() == residual.scalar_type());
  STD_TORCH_CHECK(input.device() == residual.device(),
                  "input and residual must be on the same device");
  STD_TORCH_CHECK(input.dim() >= 2 && residual.dim() >= 2,
                  "input and residual must be at least 2D");
  int hidden_size = input.size(-1);
  STD_TORCH_CHECK(residual.size(-1) == hidden_size,
                  "input and residual must have matching hidden_size");
  STD_TORCH_CHECK(hidden_size <= 1 || input.stride(-1) == 1,
                  "input must be contiguous in the last dimension");
  STD_TORCH_CHECK(hidden_size <= 1 || residual.stride(-1) == 1,
                  "residual must be contiguous in the last dimension");
  STD_TORCH_CHECK(input.numel() == residual.numel(),
                  "input and residual must have the same numel");

  const bool both_contiguous =
      input.is_contiguous() && residual.is_contiguous();
  if (!both_contiguous) {
    STD_TORCH_CHECK(input.dim() <= 4,
                    "non-contiguous fused_add_rms_norm supports 2D, 3D, or 4D "
                    "tensors");
    STD_TORCH_CHECK(input.sizes().equals(residual.sizes()),
                    "non-contiguous input and residual must have the same "
                    "shape");
    check_non_overlapping_output(input, "input");
    check_non_overlapping_output(residual, "residual");
  }

  if (weight.has_value()) {
    STD_TORCH_CHECK(weight->scalar_type() == input.scalar_type());
    STD_TORCH_CHECK(weight->device() == input.device());
    STD_TORCH_CHECK(weight->dim() == 1 && weight->size(0) == hidden_size);
    STD_TORCH_CHECK(hidden_size <= 1 || weight->stride(0) == 1);
  }

  if (hidden_size == 0) {
    STD_TORCH_CHECK(input.numel() == 0,
                    "hidden_size must be positive when input is non-empty");
    return;
  }
  int num_tokens = input.numel() / hidden_size;

  int effective_num_dims = 2;
  int64_t input_stride_d2 = hidden_size;
  int64_t input_stride_d3 = 0;
  int64_t input_stride_d4 = 0;
  int64_t residual_stride_d2 = hidden_size;
  int64_t residual_stride_d3 = 0;
  int64_t residual_stride_d4 = 0;
  int64_t shape_d2 = 0;
  int64_t shape_d3 = 0;
  int64_t size_d2 = num_tokens;
  int64_t size_d3 = 1;
  int64_t size_d4 = 1;

  if (!both_contiguous) {
    effective_num_dims = input.dim();
    size_d2 = input.size(-2);
    input_stride_d2 = input.stride(-2);
    residual_stride_d2 = residual.stride(-2);
    if (effective_num_dims >= 3) {
      shape_d2 = input.size(-2);
      size_d3 = input.size(-3);
      input_stride_d3 = input.stride(-3);
      residual_stride_d3 = residual.stride(-3);
    }
    if (effective_num_dims >= 4) {
      shape_d3 = input.size(-3);
      size_d4 = input.size(-4);
      input_stride_d4 = input.stride(-4);
      residual_stride_d4 = residual.stride(-4);
    }
  }

  dim3 grid(std::max(1, num_tokens));
  /* This kernel is memory-latency bound in many scenarios.
     When num_tokens is large, a smaller block size allows
     for increased block occupancy on CUs and better latency
     hiding on global mem ops. In batch-invariant mode the block size must
     not depend on num_tokens, otherwise the same token would use a different
     reduction width (and thus a different floating-point summation order)
     across batches; lock it to 1024 to keep results bit-exact. */
  const bool batch_invariant_launch = vllm::vllm_is_batch_invariant();
  const int max_block_size =
      batch_invariant_launch ? 1024 : ((num_tokens < 256) ? 1024 : 256);
  dim3 block(std::min(hidden_size, max_block_size));
  const torch::stable::accelerator::DeviceGuard device_guard(
      input.get_device_index());
  const cudaStream_t stream = get_current_cuda_stream();

  constexpr int vector_width = 8;
  constexpr uintptr_t req_alignment_bytes = vector_width * 2;
  const size_t elem_bytes = input.element_size();
  uintptr_t byte_gcd = req_alignment_bytes;
  byte_gcd =
      std::gcd(byte_gcd, static_cast<uintptr_t>(hidden_size) * elem_bytes);
  byte_gcd = std::gcd(byte_gcd, reinterpret_cast<uintptr_t>(input.data_ptr()));
  byte_gcd =
      std::gcd(byte_gcd, reinterpret_cast<uintptr_t>(residual.data_ptr()));
  byte_gcd =
      fold_stride_byte_gcd(byte_gcd, size_d2, input_stride_d2, elem_bytes);
  byte_gcd =
      fold_stride_byte_gcd(byte_gcd, size_d2, residual_stride_d2, elem_bytes);
  if (effective_num_dims >= 3) {
    byte_gcd =
        fold_stride_byte_gcd(byte_gcd, size_d3, input_stride_d3, elem_bytes);
    byte_gcd =
        fold_stride_byte_gcd(byte_gcd, size_d3, residual_stride_d3, elem_bytes);
  }
  if (effective_num_dims >= 4) {
    byte_gcd =
        fold_stride_byte_gcd(byte_gcd, size_d4, input_stride_d4, elem_bytes);
    byte_gcd =
        fold_stride_byte_gcd(byte_gcd, size_d4, residual_stride_d4, elem_bytes);
  }

  const bool has_weight = weight.has_value();
  if (has_weight) {
    byte_gcd =
        std::gcd(byte_gcd, reinterpret_cast<uintptr_t>(weight->data_ptr()));
  }
  const bool can_vectorize = (elem_bytes == 2) &&
                             (byte_gcd == req_alignment_bytes) &&
                             !batch_invariant_launch;
  if (has_weight) {
    if (can_vectorize) {
      LAUNCH_FUSED_ADD_RMS_NORM(8, true);
    } else {
      LAUNCH_FUSED_ADD_RMS_NORM(0, true);
    }
  } else {
    if (can_vectorize) {
      LAUNCH_FUSED_ADD_RMS_NORM(8, false);
    } else {
      LAUNCH_FUSED_ADD_RMS_NORM(0, false);
    }
  }
}
