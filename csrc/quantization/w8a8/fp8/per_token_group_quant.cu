#include <torch/csrc/stable/tensor.h>
#include <torch/csrc/stable/ops.h>
#include <torch/headeronly/util/Exception.h>
#include <torch/headeronly/core/ScalarType.h>

#include <cmath>
#include <type_traits>

#ifdef USE_ROCM
  #include <hip/hip_fp8.h>
#else
  #include <cuda_bf16.h>
  #include <cuda_fp8.h>
#endif

#include "core/cuda_compat.h"
#include "quantization/vectorization.cuh"
#include "quantization/vectorization_utils.cuh"
#include "dispatch_utils.h"
#include "torch_utils.h"

__device__ __forceinline__ float GroupReduceMax(float val) {
#ifdef USE_ROCM
  // 16-thread logical groups may pack up to four per 64-lane wavefront; use a
  // 64-bit mask and explicit width so shuffles stay within each group.
  const int lane_in_wave = threadIdx.x % warpSize;
  const unsigned long long mask = 0xFFFFull << ((lane_in_wave / 16) * 16);
  val = fmaxf(val, __shfl_xor_sync(mask, val, 8, 16));
  val = fmaxf(val, __shfl_xor_sync(mask, val, 4, 16));
  val = fmaxf(val, __shfl_xor_sync(mask, val, 2, 16));
  val = fmaxf(val, __shfl_xor_sync(mask, val, 1, 16));
#else
  unsigned mask = threadIdx.x % 32 >= 16 ? 0xffff0000 : 0x0000ffff;

  val = fmaxf(val, __shfl_xor_sync(mask, val, 8));
  val = fmaxf(val, __shfl_xor_sync(mask, val, 4));
  val = fmaxf(val, __shfl_xor_sync(mask, val, 2));
  val = fmaxf(val, __shfl_xor_sync(mask, val, 1));
#endif
  return val;
}

template <typename T, bool SCALE_UE8M0>
__device__ __forceinline__ float ComputeGroupScale(
    const T* __restrict__ group_input, T* __restrict__ smem_group,
    const int group_size, const int lane_id, const int threads_per_group,
    const float eps, const float max_8bit) {
  float local_absmax = eps;

  constexpr int vec_size = 16 / sizeof(T);

  // copy global -> shared & compute absmax
  auto scalar_op_cache = [&] __device__(T& dst, const T& src) {
    float abs_v = fabsf(static_cast<float>(src));
    local_absmax = fmaxf(local_absmax, abs_v);
    dst = src;
  };

  vllm::vectorize_with_alignment<vec_size>(
      group_input,        // in
      smem_group,         // out (shared)
      group_size,         // elements per group
      lane_id,            // thread id
      threads_per_group,  // stride in group
      scalar_op_cache);   // scalar handler

  local_absmax = GroupReduceMax(local_absmax);

  float y_s = local_absmax / max_8bit;
  if constexpr (SCALE_UE8M0) {
    y_s = exp2f(ceilf(log2f(fmaxf(fabsf(y_s), 1e-10f))));
  }

  return y_s;
}

template <typename T, typename DST_DTYPE, bool USE_RECIP = false>
__device__ __forceinline__ void QuantizeGroup(
    const T* __restrict__ smem_group, DST_DTYPE* __restrict__ group_output,
    const int group_size, const int lane_id, const int threads_per_group,
    const float y_s, const float min_8bit, const float max_8bit) {
  constexpr int vec_size = 16 / sizeof(T);

  // Multiplying by the reciprocal is only exact for power-of-two (UE8M0)
  // scales; otherwise the extra rounding can move values that land exactly
  // on an 8-bit boundary, so divide per element instead. The
  // register-resident kernel does the same, keeping both schedules
  // bit-identical.
  float inv_y = 0.0f;
  if constexpr (USE_RECIP) {
    inv_y = 1.0f / y_s;
  }

  // quantize shared -> global 8-bit
  auto scalar_op_quant = [&] __device__(DST_DTYPE& dst, const T& src) {
    const float scaled = USE_RECIP ? static_cast<float>(src) * inv_y
                                   : static_cast<float>(src) / y_s;
    float q = fminf(fmaxf(scaled, min_8bit), max_8bit);
    dst = DST_DTYPE(q);
  };

  vllm::vectorize_with_alignment<vec_size>(
      smem_group,         // in (shared)
      group_output,       // out (global quant tensor)
      group_size,         // elements
      lane_id,            // tid
      threads_per_group,  // stride
      scalar_op_quant);   // scalar handler
}

template <typename T, typename DST_DTYPE, bool IS_COLUMN_MAJOR = false,
          bool SCALE_UE8M0 = false, typename scale_packed_t = float,
          bool CHECK_BOUNDS = false>
__global__ void per_token_group_quant_8bit_kernel(
    const T* __restrict__ input, void* __restrict__ output_q,
    scale_packed_t* __restrict__ output_s, const int group_size,
    const int num_groups, const int groups_per_block, const float eps,
    const float min_8bit, const float max_8bit, const int scale_num_rows = 0,
    const int scale_stride = 0) {
  const int threads_per_group = 16;
  const int64_t local_group_id = threadIdx.x / threads_per_group;
  const int lane_id = threadIdx.x % threads_per_group;

  const int64_t block_group_id = blockIdx.x * groups_per_block;
  const int64_t global_group_id = block_group_id + local_group_id;
  const int64_t block_group_offset = global_group_id * group_size;

  using scale_element_t = float;
  static_assert(sizeof(scale_packed_t) % sizeof(scale_element_t) == 0);

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaGridDependencySynchronize();
#endif

  // shared memory to cache each group's data to avoid double DRAM reads.
  extern __shared__ __align__(16) char smem_raw[];
  T* smem = reinterpret_cast<T*>(smem_raw);
  T* smem_group = smem + local_group_id * group_size;
  const bool valid_group = !CHECK_BOUNDS || global_group_id < num_groups;
  float y_s = 1.0f;
  if (valid_group) {
    const T* group_input = input + block_group_offset;
    scale_element_t* scale_output;

    if constexpr (IS_COLUMN_MAJOR) {
      const int num_elems_per_pack =
          static_cast<int>(sizeof(scale_packed_t) / sizeof(scale_element_t));
      const int scale_num_rows_element = scale_num_rows * num_elems_per_pack;
      const int row_idx = global_group_id / scale_num_rows_element;
      const int col_idx_raw = global_group_id % scale_num_rows_element;
      const int col_idx = col_idx_raw / num_elems_per_pack;
      const int pack_idx = col_idx_raw % num_elems_per_pack;
      scale_output = reinterpret_cast<scale_element_t*>(output_s) +
                     (col_idx * scale_stride * num_elems_per_pack +
                      row_idx * num_elems_per_pack + pack_idx);
    } else {
      scale_output = output_s + global_group_id;
    }

    y_s = ComputeGroupScale<T, SCALE_UE8M0>(group_input, smem_group, group_size,
                                            lane_id, threads_per_group, eps,
                                            max_8bit);

    scale_element_t y_s_quant = y_s;

    if (lane_id == 0) {
      *scale_output = y_s_quant;
    }
  }

  __syncthreads();

  if (valid_group) {
    DST_DTYPE* group_output =
        static_cast<DST_DTYPE*>(output_q) + block_group_offset;
    QuantizeGroup<T, DST_DTYPE, SCALE_UE8M0>(
        smem_group, group_output, group_size, lane_id, threads_per_group, y_s,
        min_8bit, max_8bit);
  }

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// Register-resident variant for the unpacked float32 scale layout, mirroring
// per_token_group_quant_8bit_packed_register_kernel below, which float32-scale
// callers cannot reach because it is hardwired to UE8M0 exponents packed
// 4-per-int32 with TMA-aligned strides.
//
// A group_size-128 group of 16-bit input is 256 B, so it fits in registers and
// the smem staging plus the __syncthreads() that the kernel above needs between
// its absmax and quantize passes are both avoidable.
//
// Requires GROUP_SIZE == THREADS_PER_GROUP * VEC_SIZE, i.e. group_size 128 with
// 16-bit input; CanUseRegisterPath enforces that.
template <typename T, typename DST_DTYPE, bool IS_COLUMN_MAJOR = false,
          bool SCALE_UE8M0 = false, int GROUP_SIZE = 128>
__global__ void per_token_group_quant_8bit_register_kernel(
    const T* __restrict__ input, void* __restrict__ output_q,
    float* __restrict__ output_s, const int64_t num_groups, const float eps,
    const float min_8bit, const float max_8bit, const int scale_num_rows,
    const int scale_stride) {
  constexpr int THREADS_PER_GROUP = 8;
  constexpr int VEC_SIZE = 32 / sizeof(T);
  static_assert(32 % THREADS_PER_GROUP == 0,
                "THREADS_PER_GROUP must divide the warp size so the shuffle "
                "mask stays inside one group");
  static_assert(sizeof(DST_DTYPE) == 1,
                "the uint4 store packs one byte per element");

  // CanUseRegisterPath only routes 16-bit inputs here, but
  // VLLM_STABLE_DISPATCH_FLOATING_TYPES instantiates every floating type, so
  // gate the body on the shape this schedule can actually serve instead of a
  // static_assert.
  if constexpr (GROUP_SIZE != THREADS_PER_GROUP * VEC_SIZE) {
    return;
  } else {
    const int64_t group_id =
        (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) /
        THREADS_PER_GROUP;

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    cudaGridDependencySynchronize();
#endif

    if (group_id >= num_groups) {
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
      cudaTriggerProgrammaticLaunchCompletion();
#endif
      return;
    }

    const int lane_id = threadIdx.x % THREADS_PER_GROUP;

    // alignas(16) is required for the uint4 reinterpret_cast: the default
    // alignof for 16-bit T is 2.
    alignas(16) T regs[VEC_SIZE];
    {
      const T* group_input = input + group_id * GROUP_SIZE + lane_id * VEC_SIZE;
      uint4* dst = reinterpret_cast<uint4*>(&regs[0]);
      const uint4* src = reinterpret_cast<const uint4*>(group_input);
      dst[0] = src[0];
      dst[1] = src[1];
    }

    float local_absmax = eps;
#pragma unroll
    for (int i = 0; i < VEC_SIZE; ++i) {
      local_absmax = fmaxf(local_absmax, fabsf(static_cast<float>(regs[i])));
    }

    // Reduce within the 8-lane subgroup that shares this group.
#ifdef USE_ROCM
    const int lane_in_wave = threadIdx.x % warpSize;
    const unsigned long long mask = 0xFFull << (lane_in_wave & ~7);
    local_absmax =
        fmaxf(local_absmax, __shfl_xor_sync(mask, local_absmax, 4, 8));
    local_absmax =
        fmaxf(local_absmax, __shfl_xor_sync(mask, local_absmax, 2, 8));
    local_absmax =
        fmaxf(local_absmax, __shfl_xor_sync(mask, local_absmax, 1, 8));
#else
    const unsigned mask = 0xffu << (threadIdx.x & 24u);
    local_absmax = fmaxf(local_absmax, __shfl_xor_sync(mask, local_absmax, 4));
    local_absmax = fmaxf(local_absmax, __shfl_xor_sync(mask, local_absmax, 2));
    local_absmax = fmaxf(local_absmax, __shfl_xor_sync(mask, local_absmax, 1));
#endif

    float y_s = local_absmax / max_8bit;
    if constexpr (SCALE_UE8M0) {
      // Bit-exact with exp2f(ceilf(log2f(fmaxf(fabsf(y_s), 1e-10f)))): bump the
      // exponent whenever the mantissa is non-zero, then clear the mantissa.
      y_s = fmaxf(fabsf(y_s), 1e-10f);
      const uint32_t bits = __float_as_uint(y_s);
      const uint32_t exp_bits = (bits >> 23) & 0xffu;
      const uint32_t mant_bits = bits & 0x7fffffu;
      y_s = __uint_as_float((exp_bits + (mant_bits != 0u ? 1u : 0u)) << 23);
    }

    if (lane_id == 0) {
      if constexpr (IS_COLUMN_MAJOR) {
        const int64_t row_idx = group_id / scale_num_rows;
        const int64_t col_idx = group_id % scale_num_rows;
        output_s[col_idx * scale_stride + row_idx] = y_s;
      } else {
        output_s[group_id] = y_s;
      }
    }

    // Multiplying by the reciprocal is only exact for power-of-two (UE8M0)
    // scales; otherwise the extra rounding can move values that land exactly
    // on an 8-bit boundary, so divide per element instead. The smem path
    // (QuantizeGroup) does the same, keeping both schedules bit-identical.
    float inv_y = 0.0f;
    if constexpr (SCALE_UE8M0) {
      inv_y = 1.0f / y_s;
    }
    uint32_t packed[VEC_SIZE / 4] = {};
#pragma unroll
    for (int i = 0; i < VEC_SIZE; ++i) {
      const float v = static_cast<float>(regs[i]);
      const float scaled = SCALE_UE8M0 ? v * inv_y : v / y_s;
      const float q = fminf(fmaxf(scaled, min_8bit), max_8bit);
      DST_DTYPE qb = DST_DTYPE(q);
      const uint8_t byte = *reinterpret_cast<uint8_t*>(&qb);
      packed[i >> 2] |= static_cast<uint32_t>(byte) << ((i & 3) * 8);
    }

    DST_DTYPE* group_output = static_cast<DST_DTYPE*>(output_q) +
                              group_id * GROUP_SIZE + lane_id * VEC_SIZE;
    *reinterpret_cast<uint4*>(group_output) =
        make_uint4(packed[0], packed[1], packed[2], packed[3]);

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    cudaTriggerProgrammaticLaunchCompletion();
#endif
  }
}

// The register path needs group_size 128 with 16-bit input so that one group is
// exactly THREADS_PER_GROUP(8) x VEC_SIZE(16) elements, and it loads/stores
// through uint4, so both buffers must be 16 B aligned.
inline bool CanUseRegisterPath(const torch::stable::Tensor& input,
                               const torch::stable::Tensor& output_q,
                               int64_t group_size) {
  const auto dtype = input.scalar_type();
  if (group_size != 128) return false;
  if (dtype != torch::headeronly::ScalarType::Half &&
      dtype != torch::headeronly::ScalarType::BFloat16) {
    return false;
  }
  if (!input.is_contiguous() || !output_q.is_contiguous()) return false;
  const auto in_addr = reinterpret_cast<uintptr_t>(input.data_ptr());
  const auto out_addr = reinterpret_cast<uintptr_t>(output_q.data_ptr());
  return (in_addr % 16 == 0) && (out_addr % 16 == 0);
}

inline int GetGroupsPerBlock(int64_t num_groups) {
  if (num_groups % 16 == 0) {
    return 16;
  }
  if (num_groups % 8 == 0) {
    return 8;
  }
  if (num_groups % 4 == 0) {
    return 4;
  }
  if (num_groups % 2 == 0) {
    return 2;
  }
  return 1;
}

// Largest divisor of padded_groups_per_row that is <= 16. ry = 16 / kx.
inline int GetGroupsPerBlockX(int64_t padded_groups_per_row) {
  if (padded_groups_per_row % 16 == 0) {
    return 16;
  }
  if (padded_groups_per_row % 8 == 0) {
    return 8;
  }
  return 4;
}

// 8-bit per-token-group quantization helper used by both FP8 and INT8
static void per_token_group_quant_8bit(const torch::stable::Tensor& input,
                                       torch::stable::Tensor& output_q,
                                       torch::stable::Tensor& output_s,
                                       int64_t group_size, double eps,
                                       double min_8bit, double max_8bit,
                                       bool scale_ue8m0 = false) {
  STD_TORCH_CHECK(input.is_contiguous());
  STD_TORCH_CHECK(output_q.is_contiguous());

  const int num_groups = input.numel() / group_size;

  STD_TORCH_CHECK(input.numel() % group_size == 0);
  STD_TORCH_CHECK(output_s.dim() == 2);

  const torch::stable::accelerator::DeviceGuard device_guard(
      input.get_device_index());
  cudaStream_t stream = get_current_cuda_stream();

  constexpr int THREADS_PER_GROUP = 16;

  if (num_groups == 0) {
    return;
  }
  STD_TORCH_CHECK(input.size(-1) % group_size == 0);
  const int64_t groups_per_row = input.size(-1) / group_size;
  const int64_t num_rows = num_groups / groups_per_row;
  // Odd row counts inherit the next even row count's launch geometry.
  const int64_t policy_num_groups =
      (num_rows + (num_rows & 1)) * groups_per_row;
  const int groups_per_block = GetGroupsPerBlock(policy_num_groups);
  const bool needs_bounds_check = num_groups % groups_per_block != 0;

  auto dst_type = output_q.scalar_type();
  const int num_blocks = (num_groups + groups_per_block - 1) / groups_per_block;
  const int num_threads = groups_per_block * THREADS_PER_GROUP;

  const bool is_column_major = output_s.stride(0) < output_s.stride(1);
  const int scale_num_rows = output_s.size(1);
  const int scale_stride = output_s.stride(1);

  const bool use_register_path =
      CanUseRegisterPath(input, output_q, group_size);
  constexpr int REG_THREADS_PER_GROUP = 8;
  constexpr int REG_BLOCK_THREADS = 256;
  const int64_t reg_groups_per_block =
      REG_BLOCK_THREADS / REG_THREADS_PER_GROUP;
  const int reg_num_blocks = static_cast<int>(
      (num_groups + reg_groups_per_block - 1) / reg_groups_per_block);

#ifndef USE_ROCM
  #define LAUNCH_KERNEL_IMPL(T, DST_DTYPE, COL_MAJOR, UE8M0, CHECK_BOUNDS,  \
                             SMEM_BYTES)                                    \
    do {                                                                    \
      cudaLaunchConfig_t config = {};                                       \
      config.gridDim = dim3(num_blocks);                                    \
      config.blockDim = dim3(num_threads);                                  \
      config.dynamicSmemBytes = (SMEM_BYTES);                               \
      config.stream = stream;                                               \
      cudaLaunchAttribute attrs[1];                                         \
      attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;     \
      attrs[0].val.programmaticStreamSerializationAllowed = 1;              \
      config.numAttrs = 1;                                                  \
      config.attrs = attrs;                                                 \
      cudaLaunchKernelEx(                                                   \
          &config,                                                          \
          per_token_group_quant_8bit_kernel<T, DST_DTYPE, COL_MAJOR, UE8M0, \
                                            float, CHECK_BOUNDS>,           \
          static_cast<T*>(input.data_ptr()), output_q.data_ptr(),           \
          static_cast<float*>(output_s.data_ptr()), group_size, num_groups, \
          groups_per_block, (float)eps, (float)min_8bit, (float)max_8bit,   \
          scale_num_rows, scale_stride);                                    \
    } while (0)
#else
  #define LAUNCH_KERNEL_IMPL(T, DST_DTYPE, COL_MAJOR, UE8M0, CHECK_BOUNDS,     \
                             SMEM_BYTES)                                       \
    do {                                                                       \
      per_token_group_quant_8bit_kernel<T, DST_DTYPE, COL_MAJOR, UE8M0, float, \
                                        CHECK_BOUNDS>                          \
          <<<dim3(num_blocks), dim3(num_threads), (SMEM_BYTES), stream>>>(     \
              static_cast<T*>(input.data_ptr()), output_q.data_ptr(),          \
              static_cast<float*>(output_s.data_ptr()), group_size,            \
              num_groups, groups_per_block, (float)eps, (float)min_8bit,       \
              (float)max_8bit, scale_num_rows, scale_stride);                  \
    } while (0)
#endif

#define LAUNCH_KERNEL_INST(T, DST_DTYPE, COL_MAJOR, UE8M0, SMEM_BYTES)       \
  do {                                                                       \
    if (needs_bounds_check) {                                                \
      LAUNCH_KERNEL_IMPL(T, DST_DTYPE, COL_MAJOR, UE8M0, true, SMEM_BYTES);  \
    } else {                                                                 \
      LAUNCH_KERNEL_IMPL(T, DST_DTYPE, COL_MAJOR, UE8M0, false, SMEM_BYTES); \
    }                                                                        \
  } while (0)

#ifndef USE_ROCM
  #define LAUNCH_REGISTER_INST(T, DST_DTYPE, COL_MAJOR, UE8M0)                \
    do {                                                                      \
      cudaLaunchConfig_t config = {};                                         \
      config.gridDim = dim3(reg_num_blocks);                                  \
      config.blockDim = dim3(REG_BLOCK_THREADS);                              \
      config.dynamicSmemBytes = 0;                                            \
      config.stream = stream;                                                 \
      cudaLaunchAttribute attrs[1];                                           \
      attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;       \
      attrs[0].val.programmaticStreamSerializationAllowed = 1;                \
      config.numAttrs = 1;                                                    \
      config.attrs = attrs;                                                   \
      cudaLaunchKernelEx(                                                     \
          &config,                                                            \
          per_token_group_quant_8bit_register_kernel<T, DST_DTYPE, COL_MAJOR, \
                                                     UE8M0>,                  \
          static_cast<T*>(input.data_ptr()), output_q.data_ptr(),             \
          static_cast<float*>(output_s.data_ptr()),                           \
          static_cast<int64_t>(num_groups), (float)eps, (float)min_8bit,      \
          (float)max_8bit, scale_num_rows, scale_stride);                     \
    } while (0)
#else
  #define LAUNCH_REGISTER_INST(T, DST_DTYPE, COL_MAJOR, UE8M0)               \
    do {                                                                     \
      per_token_group_quant_8bit_register_kernel<T, DST_DTYPE, COL_MAJOR,    \
                                                 UE8M0>                      \
          <<<dim3(reg_num_blocks), dim3(REG_BLOCK_THREADS), 0, stream>>>(    \
              static_cast<T*>(input.data_ptr()), output_q.data_ptr(),        \
              static_cast<float*>(output_s.data_ptr()),                      \
              static_cast<int64_t>(num_groups), (float)eps, (float)min_8bit, \
              (float)max_8bit, scale_num_rows, scale_stride);                \
    } while (0)
#endif

#define LAUNCH_KERNEL(T, DST_DTYPE)                                     \
  do {                                                                  \
    size_t smem_bytes =                                                 \
        static_cast<size_t>(groups_per_block) * group_size * sizeof(T); \
    if (is_column_major) {                                              \
      if (scale_ue8m0) {                                                \
        if (use_register_path) {                                        \
          LAUNCH_REGISTER_INST(T, DST_DTYPE, true, true);               \
        } else {                                                        \
          LAUNCH_KERNEL_INST(T, DST_DTYPE, true, true, smem_bytes);     \
        }                                                               \
      } else {                                                          \
        if (use_register_path) {                                        \
          LAUNCH_REGISTER_INST(T, DST_DTYPE, true, false);              \
        } else {                                                        \
          LAUNCH_KERNEL_INST(T, DST_DTYPE, true, false, smem_bytes);    \
        }                                                               \
      }                                                                 \
    } else {                                                            \
      if (scale_ue8m0) {                                                \
        if (use_register_path) {                                        \
          LAUNCH_REGISTER_INST(T, DST_DTYPE, false, true);              \
        } else {                                                        \
          LAUNCH_KERNEL_INST(T, DST_DTYPE, false, true, smem_bytes);    \
        }                                                               \
      } else {                                                          \
        if (use_register_path) {                                        \
          LAUNCH_REGISTER_INST(T, DST_DTYPE, false, false);             \
        } else {                                                        \
          LAUNCH_KERNEL_INST(T, DST_DTYPE, false, false, smem_bytes);   \
        }                                                               \
      }                                                                 \
    }                                                                   \
  } while (0)

  VLLM_STABLE_DISPATCH_FLOATING_TYPES(
      input.scalar_type(), "per_token_group_quant_8bit", ([&] {
        if (dst_type == torch::headeronly::ScalarType::Char) {
          LAUNCH_KERNEL(scalar_t, int8_t);
        } else {
          VLLM_STABLE_DISPATCH_FP8_TYPES(
              dst_type, "per_token_group_quant_8bit_fp8",
              ([&] { LAUNCH_KERNEL(scalar_t, fp8_t); }));
        }
      }));

#undef LAUNCH_KERNEL
#undef LAUNCH_KERNEL_INST
#undef LAUNCH_KERNEL_IMPL
#undef LAUNCH_REGISTER_INST
}

// Register-resident fast path for group_size==128.
//
// Each thread holds 16 source elements (32 B = uint4 x 2) in registers across
// the absmax reduce -> scale compute -> quantize pipeline. No shared memory.
// UE8M0 scale extracted via bit math (bit-exact with exp2f(ceilf(log2f))).
//
// Loads two contiguous uint4s (16 B + 16 B = 32 B) per thread; on Blackwell
// nvcc fuses these into a single 256-bit LDG.E.256.
//
// Each thread quantizes 16 bf16/fp16 values, using 2 or 8 threads per group.
template <typename T, typename DST_DTYPE, int GROUP_SIZE, int kGroupsPerBlockX,
          int kRowsPerBlock>
__global__ void per_token_group_quant_8bit_packed_register_kernel(
    const T* __restrict__ input, void* __restrict__ output_q,
    unsigned int* __restrict__ output_s_packed, const int padded_groups_per_row,
    const int groups_per_row, const int mn, const int output_q_mn_extent,
    const int tma_aligned_mn, const int64_t num_scale_elems, const float eps,
    const float min_8bit, const float max_8bit) {
  static_assert(GROUP_SIZE == 32 || GROUP_SIZE == 128);
  constexpr int VEC_SIZE = 32 / sizeof(T);  // 16 for bf16/fp16
  constexpr int THREADS_PER_GROUP = GROUP_SIZE / VEC_SIZE;
  static_assert(GROUP_SIZE == THREADS_PER_GROUP * VEC_SIZE,
                "GROUP_SIZE must equal THREADS_PER_GROUP * VEC_SIZE");
  static_assert(32 % THREADS_PER_GROUP == 0,
                "THREADS_PER_GROUP must divide warp size for the shuffle "
                "mask to be valid");
  static_assert(
      kGroupsPerBlockX > 0 && (kGroupsPerBlockX & (kGroupsPerBlockX - 1)) == 0,
      "kGroupsPerBlockX must be a positive power of 2");
  static_assert(kRowsPerBlock > 0, "kRowsPerBlock must be positive");

  const int local_group_id = threadIdx.x / THREADS_PER_GROUP;
  const int lane_id = threadIdx.x % THREADS_PER_GROUP;

  const int sf_k_local = local_group_id % kGroupsPerBlockX;
  const int row_local = local_group_id / kGroupsPerBlockX;
  // Rows on grid.x: mn scales with tokens and can exceed the 65535 grid.y cap.
  const int sf_k_idx = blockIdx.y * kGroupsPerBlockX + sf_k_local;
  const int mn_idx = blockIdx.x * kRowsPerBlock + row_local;

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaGridDependencySynchronize();
#endif

  if (mn_idx >= tma_aligned_mn) {
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    cudaTriggerProgrammaticLaunchCompletion();
#endif
    return;
  }

  const bool is_valid_group = (mn_idx < mn) && (sf_k_idx < groups_per_row);

  // Load 16 input elements (32 B) into registers as two adjacent uint4
  // loads. nvcc keeps these as 2x LDG.E.128 on sm_100; the per-thread cost
  // is dominated by HBM bandwidth at large MN, so a fused 256-bit load via
  // inline PTX gave no measurable speedup.
  // alignas(16) is required so the uint4* reinterpret_cast below is
  // well-defined for T == bf16/fp16 (default alignof is 2).
  alignas(16) T regs[VEC_SIZE];
  float local_absmax = eps;
  if (is_valid_group) {
    const T* group_input =
        input + static_cast<int64_t>(mn_idx) * groups_per_row * GROUP_SIZE +
        sf_k_idx * GROUP_SIZE + lane_id * VEC_SIZE;
    uint4* dst = reinterpret_cast<uint4*>(&regs[0]);
    const uint4* src = reinterpret_cast<const uint4*>(group_input);
    dst[0] = src[0];
    dst[1] = src[1];
#pragma unroll
    for (int i = 0; i < VEC_SIZE; ++i) {
      float v = fabsf(static_cast<float>(regs[i]));
      local_absmax = fmaxf(local_absmax, v);
    }
  }

#ifdef USE_ROCM
  const int lane_in_wave = threadIdx.x % warpSize;
  const unsigned long long mask = ((1ull << THREADS_PER_GROUP) - 1)
                                  << (lane_in_wave & ~(THREADS_PER_GROUP - 1));
#else
  const unsigned mask = ((1u << THREADS_PER_GROUP) - 1)
                        << ((threadIdx.x % 32) & ~(THREADS_PER_GROUP - 1));
#endif
#pragma unroll
  for (int offset = THREADS_PER_GROUP / 2; offset > 0; offset /= 2) {
    local_absmax =
        fmaxf(local_absmax,
              __shfl_xor_sync(mask, local_absmax, offset, THREADS_PER_GROUP));
  }

  float y_s = local_absmax / max_8bit;
  y_s = fmaxf(y_s, 1e-10f);
  uint32_t bits = __float_as_uint(y_s);
  uint32_t exp_bits = (bits >> 23) & 0xffu;
  uint32_t mant_bits = bits & 0x7fffffu;
  uint8_t exp_byte =
      static_cast<uint8_t>(exp_bits + (mant_bits != 0u ? 1u : 0u));

  // Lane 0 writes the packed scale byte.
  if (lane_id == 0) {
    const int sf_k_pack_idx = sf_k_idx / 4;
    const int pos = sf_k_idx % 4;
    const int out_idx = sf_k_pack_idx * tma_aligned_mn + mn_idx;
    if (is_valid_group) {
      reinterpret_cast<uint8_t*>(output_s_packed)[out_idx * 4 + pos] = exp_byte;
    } else if (out_idx < num_scale_elems) {
      reinterpret_cast<uint8_t*>(output_s_packed)[out_idx * 4 + pos] = 0;
    }
  }

  // For padded mn rows that fall within output_q's allocated extent, write
  // a uint4 of zeros to keep the buffer clean for downstream TMA loads.
  // Skip writes for sf_k padding (those positions don't exist in output_q).
  if (!is_valid_group) {
    if (sf_k_idx < groups_per_row && mn_idx >= mn &&
        mn_idx < output_q_mn_extent) {
      DST_DTYPE* group_output =
          static_cast<DST_DTYPE*>(output_q) +
          static_cast<int64_t>(mn_idx) * groups_per_row * GROUP_SIZE +
          sf_k_idx * GROUP_SIZE + lane_id * VEC_SIZE;
      *reinterpret_cast<uint4*>(group_output) = make_uint4(0, 0, 0, 0);
    }
    return;
  }

  // Reconstruct y_s as a power-of-2 float and use its reciprocal.
  float y_s_q = __uint_as_float(static_cast<uint32_t>(exp_byte) << 23);
  float inv_y = 1.0f / y_s_q;

  DST_DTYPE* group_output =
      static_cast<DST_DTYPE*>(output_q) +
      static_cast<int64_t>(mn_idx) * groups_per_row * GROUP_SIZE +
      sf_k_idx * GROUP_SIZE + lane_id * VEC_SIZE;

  uint4 packed_out;
#if VLLM_FP8_CVT_X2
  if constexpr (std::is_same_v<T, c10::BFloat16> &&
                std::is_same_v<DST_DTYPE, c10::Float8_e4m3fn> &&
                GROUP_SIZE == 128) {
    const auto* in2 = reinterpret_cast<const __nv_bfloat162*>(regs);
    const auto scale2 = __float2bfloat162_rn(inv_y);
    const auto min2 = __float2bfloat162_rn(min_8bit);
    const auto max2 = __float2bfloat162_rn(max_8bit);
    uint32_t words[4];
  #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const auto q0 = __nv_cvt_bfloat16raw2_to_fp8x2(
          static_cast<__nv_bfloat162_raw>(
              __hmin2(__hmax2(__hmul2(in2[2 * i], scale2), min2), max2)),
          __NV_SATFINITE, __NV_E4M3);
      const auto q1 = __nv_cvt_bfloat16raw2_to_fp8x2(
          static_cast<__nv_bfloat162_raw>(
              __hmin2(__hmax2(__hmul2(in2[2 * i + 1], scale2), min2), max2)),
          __NV_SATFINITE, __NV_E4M3);
      words[i] = static_cast<uint32_t>(q0) | (static_cast<uint32_t>(q1) << 16);
    }
    packed_out = make_uint4(words[0], words[1], words[2], words[3]);
  } else
#endif
  {
    // Quantize and pack into 16 fp8/int8 bytes (= uint4). VEC_SIZE==16 so we
    // fill four 32-bit words, four bytes each.
    uint32_t packed_lo = 0;
    uint32_t packed_lo_hi = 0;
    uint32_t packed_hi_lo = 0;
    uint32_t packed_hi = 0;
#pragma unroll
    for (int i = 0; i < VEC_SIZE; ++i) {
      float q =
          fminf(fmaxf(static_cast<float>(regs[i]) * inv_y, min_8bit), max_8bit);
      DST_DTYPE qb = DST_DTYPE(q);
      uint8_t byte = *reinterpret_cast<uint8_t*>(&qb);
      const int shift = (i & 3) * 8;
      if (i < 4) {
        packed_lo |= static_cast<uint32_t>(byte) << shift;
      } else if (i < 8) {
        packed_lo_hi |= static_cast<uint32_t>(byte) << shift;
      } else if (i < 12) {
        packed_hi_lo |= static_cast<uint32_t>(byte) << shift;
      } else {
        packed_hi |= static_cast<uint32_t>(byte) << shift;
      }
    }

    packed_out = make_uint4(packed_lo, packed_lo_hi, packed_hi_lo, packed_hi);
  }
  *reinterpret_cast<uint4*>(group_output) = packed_out;

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// Public entry point: register-resident packed quant kernel.
// Constraints: group_size in {32, 128} and bf16/fp16 input.
void per_token_group_quant_8bit_packed(const torch::stable::Tensor& input,
                                       torch::stable::Tensor& output_q,
                                       torch::stable::Tensor& output_s_packed,
                                       int64_t group_size, double eps,
                                       double min_8bit, double max_8bit) {
  STD_TORCH_CHECK(group_size == 32 || group_size == 128,
                  "per_token_group_quant_8bit_packed only supports "
                  "group_size in {32, 128}, got ",
                  group_size, ".");
  const auto in_dtype = input.scalar_type();
  STD_TORCH_CHECK(
      in_dtype == torch::headeronly::ScalarType::Half ||
          in_dtype == torch::headeronly::ScalarType::BFloat16,
      "per_token_group_quant_8bit_packed only supports bf16/fp16 input.");

  STD_TORCH_CHECK(input.is_contiguous());
  STD_TORCH_CHECK(output_q.is_contiguous());

  const int64_t k = input.size(-1);
  STD_TORCH_CHECK(k % group_size == 0, "input last dim k=", k,
                  " is not divisible by group_size=", group_size, ".");

  const int64_t mn = input.numel() / k;
  const int64_t groups_per_row = k / group_size;
  const int64_t k_num_packed_sfk = (groups_per_row + 3) / 4;
  const int64_t tma_aligned_mn = ((mn + 3) / 4) * 4;

  // output_q may be allocated with extra padded mn rows (e.g.,
  // (tma_aligned_mn, k)) so the kernel can zero-fill them in-line and the
  // caller can use torch.empty instead of torch.zeros. The grid only covers
  // up to tma_aligned_mn, so we cap the extent there.
  const int64_t output_q_mn_actual = output_q.numel() / k;
  STD_TORCH_CHECK(output_q_mn_actual >= mn,
                  "output_q must have at least mn rows; got ",
                  output_q_mn_actual, " rows for mn=", mn, ".");
  const int64_t output_q_mn_extent =
      output_q_mn_actual < tma_aligned_mn ? output_q_mn_actual : tma_aligned_mn;

  STD_TORCH_CHECK(
      output_s_packed.scalar_type() == torch::headeronly::ScalarType::Int,
      "output_s_packed must be int32 for UE8M0-packed scales.");
  STD_TORCH_CHECK(output_s_packed.size(0) == mn &&
                      output_s_packed.size(1) == k_num_packed_sfk,
                  "output_s_packed shape must be [", mn, ", ", k_num_packed_sfk,
                  "]; got [", output_s_packed.size(0), ", ",
                  output_s_packed.size(1), "].");
  STD_TORCH_CHECK(output_s_packed.stride(0) == 1 &&
                      output_s_packed.stride(1) == tma_aligned_mn,
                  "output_s_packed strides must be [1, ", tma_aligned_mn,
                  "]; got [", output_s_packed.stride(0), ", ",
                  output_s_packed.stride(1), "].");

  const torch::stable::accelerator::DeviceGuard device_guard(
      input.get_device_index());
  cudaStream_t stream = get_current_cuda_stream();

  const int threads_per_group = group_size / 16;
  const int64_t padded_groups_per_row = k_num_packed_sfk * 4;
  const int64_t num_scale_elems = mn + (k_num_packed_sfk - 1) * tma_aligned_mn;

  STD_TORCH_CHECK(padded_groups_per_row % 4 == 0,
                  "padded_groups_per_row=", padded_groups_per_row,
                  " is not a multiple of 4.");
  const int kx = GetGroupsPerBlockX(padded_groups_per_row);
  const int ry = 16 / kx;
  const int64_t row_blocks = (tma_aligned_mn + ry - 1) / ry;
  const int64_t sf_k_blocks = padded_groups_per_row / kx;
  const int num_threads = (kx * ry) * threads_per_group;
  // CUDA caps grid.x at 2^31 - 1 and grid.y at 2^16 - 1 (65535).
  constexpr int64_t kMaxGridDimYZ = 65535;
  STD_TORCH_CHECK(row_blocks <= static_cast<int64_t>(INT32_MAX) &&
                      sf_k_blocks <= kMaxGridDimYZ,
                  "per_token_group_quant_8bit_packed grid too large: (",
                  row_blocks, ", ", sf_k_blocks, ").");

  auto dst_type = output_q.scalar_type();

// PDL (Programmatic Dependent Launch) is NVIDIA-only; ROCm/HIP has no
// equivalent launch attribute, so fall back to a classic launch there.
#ifndef USE_ROCM
  #define LAUNCH_REG_KERNEL_INST(T, DST_DTYPE, GROUP_SIZE, KX, RY)      \
    do {                                                                \
      cudaLaunchConfig_t config = {};                                   \
      config.gridDim = dim3(static_cast<unsigned int>(row_blocks),      \
                            static_cast<unsigned int>(sf_k_blocks));    \
      config.blockDim = dim3(num_threads);                              \
      config.dynamicSmemBytes = 0;                                      \
      config.stream = stream;                                           \
      cudaLaunchAttribute attrs[1];                                     \
      attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; \
      attrs[0].val.programmaticStreamSerializationAllowed = 1;          \
      config.numAttrs = 1;                                              \
      config.attrs = attrs;                                             \
      cudaLaunchKernelEx(                                               \
          &config,                                                      \
          per_token_group_quant_8bit_packed_register_kernel<            \
              T, DST_DTYPE, GROUP_SIZE, KX, RY>,                        \
          static_cast<const T*>(input.data_ptr()), output_q.data_ptr(), \
          reinterpret_cast<unsigned int*>(output_s_packed.data_ptr()),  \
          static_cast<int>(padded_groups_per_row),                      \
          static_cast<int>(groups_per_row), static_cast<int>(mn),       \
          static_cast<int>(output_q_mn_extent),                         \
          static_cast<int>(tma_aligned_mn), num_scale_elems,            \
          static_cast<float>(eps), static_cast<float>(min_8bit),        \
          static_cast<float>(max_8bit));                                \
    } while (0)
#else
  #define LAUNCH_REG_KERNEL_INST(T, DST_DTYPE, GROUP_SIZE, KX, RY)          \
    do {                                                                    \
      dim3 grid(static_cast<unsigned int>(row_blocks),                      \
                static_cast<unsigned int>(sf_k_blocks));                    \
      dim3 block(num_threads);                                              \
      per_token_group_quant_8bit_packed_register_kernel<T, DST_DTYPE,       \
                                                        GROUP_SIZE, KX, RY> \
          <<<grid, block, 0, stream>>>(                                     \
              static_cast<const T*>(input.data_ptr()), output_q.data_ptr(), \
              reinterpret_cast<unsigned int*>(output_s_packed.data_ptr()),  \
              static_cast<int>(padded_groups_per_row),                      \
              static_cast<int>(groups_per_row), static_cast<int>(mn),       \
              static_cast<int>(output_q_mn_extent),                         \
              static_cast<int>(tma_aligned_mn), num_scale_elems,            \
              static_cast<float>(eps), static_cast<float>(min_8bit),        \
              static_cast<float>(max_8bit));                                \
    } while (0)
#endif

#define LAUNCH_REG_KERNEL_GROUP_SIZE(T, DST_DTYPE, GROUP_SIZE) \
  do {                                                         \
    if (kx == 16) {                                            \
      LAUNCH_REG_KERNEL_INST(T, DST_DTYPE, GROUP_SIZE, 16, 1); \
    } else if (kx == 8) {                                      \
      LAUNCH_REG_KERNEL_INST(T, DST_DTYPE, GROUP_SIZE, 8, 2);  \
    } else if (kx == 4) {                                      \
      LAUNCH_REG_KERNEL_INST(T, DST_DTYPE, GROUP_SIZE, 4, 4);  \
    } else {                                                   \
      STD_TORCH_CHECK(false, "Unsupported kx value ", kx);     \
    }                                                          \
  } while (0)

#define LAUNCH_REG_KERNEL(T, DST_DTYPE)                \
  do {                                                 \
    if (group_size == 32) {                            \
      LAUNCH_REG_KERNEL_GROUP_SIZE(T, DST_DTYPE, 32);  \
    } else {                                           \
      LAUNCH_REG_KERNEL_GROUP_SIZE(T, DST_DTYPE, 128); \
    }                                                  \
  } while (0)

  VLLM_STABLE_DISPATCH_HALF_TYPES(
      input.scalar_type(), "per_token_group_quant_8bit_packed_register", ([&] {
        if (dst_type == torch::headeronly::ScalarType::Char) {
          LAUNCH_REG_KERNEL(scalar_t, int8_t);
        } else {
          VLLM_STABLE_DISPATCH_FP8_TYPES(
              dst_type, "per_token_group_quant_8bit_packed_fp8",
              ([&] { LAUNCH_REG_KERNEL(scalar_t, fp8_t); }));
        }
      }));

#undef LAUNCH_REG_KERNEL
#undef LAUNCH_REG_KERNEL_GROUP_SIZE
#undef LAUNCH_REG_KERNEL_INST
}

void per_token_group_quant_fp8(const torch::stable::Tensor& input,
                               torch::stable::Tensor& output_q,
                               torch::stable::Tensor& output_s,
                               int64_t group_size, double eps, double fp8_min,
                               double fp8_max, bool scale_ue8m0,
                               bool dummy_is_scale_transposed = false,
                               bool dummy_is_tma_aligned = false) {
  per_token_group_quant_8bit(input, output_q, output_s, group_size, eps,
                             fp8_min, fp8_max, scale_ue8m0);
}

void per_token_group_quant_int8(const torch::stable::Tensor& input,
                                torch::stable::Tensor& output_q,
                                torch::stable::Tensor& output_s,
                                int64_t group_size, double eps, double int8_min,
                                double int8_max) {
  per_token_group_quant_8bit(input, output_q, output_s, group_size, eps,
                             int8_min, int8_max);
}
