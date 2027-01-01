/*
 * Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <torch/csrc/stable/tensor.h>

#include <cuda_runtime_api.h>
#include <cuda_runtime.h>

#include <cuda_fp8.h>
#include <limits>

#include "torch_utils.h"
#include "dispatch_utils.h"
#include "../../cuda_vec_utils.cuh"

#include "cuda_utils.h"
#include "launch_bounds_utils.h"

// Define before including nvfp4_utils.cuh so the header
// can use this macro during compilation.
#define NVFP4_ENABLE_ELTS16 1
#include "nvfp4_utils.cuh"

namespace vllm {

// Use UE4M3 by default.
template <class Type, bool UE8M0_SF = false, bool PADDED_OUTPUT = false>
__global__ void __launch_bounds__(512, VLLM_BLOCKS_PER_SM(512))
    cvt_fp16_to_fp4(int32_t numRows, int32_t numCols, int32_t outputCols,
                    int32_t num_padded_cols, Type const* __restrict__ in,
                    float const* __restrict__ SFScale,
                    uint32_t* __restrict__ out, uint32_t* __restrict__ SFout) {
  using PackedVec = vllm::PackedVec<Type, CVT_FP4_PACK16>;

  static constexpr int CVT_FP4_NUM_THREADS_PER_SF =
      (CVT_FP4_SF_VEC_SIZE / CVT_FP4_ELTS_PER_THREAD);
  static_assert(sizeof(PackedVec) == sizeof(Type) * CVT_FP4_ELTS_PER_THREAD,
                "Vec size is not matched.");

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaGridDependencySynchronize();
  cudaTriggerProgrammaticLaunchCompletion();
#endif

  // Precompute SF layout parameter (constant for entire kernel).
  int32_t const numKTiles = static_cast<int32_t>(
      (static_cast<int64_t>(PADDED_OUTPUT ? outputCols : numCols) + 63) / 64);

  uint32_t const sf_m = static_cast<uint32_t>(round_up<int>(numRows, 128));
  int32_t const colIdx = blockDim.x * blockIdx.y + threadIdx.x;
  int elem_idx = colIdx * CVT_FP4_ELTS_PER_THREAD;

  // Get the global scaling factor, which will be applied to the SF.
  // Note SFScale is the same as next GEMM's alpha, which is
  // (448.f / (Alpha_A / 6.f)).
  float const global_scale = (SFScale == nullptr) ? 1.0f : SFScale[0];

  // Iterate over all rows and cols including padded ones -
  //  ensures we visit every single scale factor address to initialize it.
  for (uint32_t rowIdxU = blockIdx.x; rowIdxU < sf_m; rowIdxU += gridDim.x) {
    if (colIdx < num_padded_cols) {
      int32_t const rowIdx = static_cast<int32_t>(rowIdxU);
      int64_t const row64 = static_cast<int64_t>(rowIdxU);
      PackedVec in_vec;
      int64_t inOffset = row64 * (numCols / CVT_FP4_ELTS_PER_THREAD) + colIdx;

      // If we are outside valid columns, feed zeros
      bool valid = (rowIdx < numRows) && (elem_idx < numCols);
      if constexpr (CVT_FP4_PACK16) {
        ld256_cg_or_zero(reinterpret_cast<u32x8_t&>(in_vec),
                         &reinterpret_cast<const uint32_t*>(in)[inOffset * 8],
                         valid);
      } else {
        ld128_cg_or_zero(reinterpret_cast<uint4&>(in_vec),
                         &reinterpret_cast<const uint32_t*>(in)[inOffset * 4],
                         valid);
      }

      auto sf_out =
          cvt_quant_to_fp4_get_sf_out_offset<uint32_t,
                                             CVT_FP4_NUM_THREADS_PER_SF>(
              rowIdx, colIdx, numKTiles, SFout);

      fp4_packed_t out_val{};
      if (valid) {
        out_val =
            cvt_warp_fp16_to_fp4<Type, CVT_FP4_NUM_THREADS_PER_SF, UE8M0_SF>(
                in_vec, global_scale, sf_out);
      } else if (sf_out != nullptr) {
        // The swizzled scale tensor is allocated with torch.empty. Explicitly
        // initialize padded rows and columns in this kernel so downstream
        // NVFP4 GEMMs never observe stale scale factors.
        *sf_out = 0;
      }

      if constexpr (PADDED_OUTPUT) {
        bool valid_output = (rowIdx < numRows) && (elem_idx < outputCols);
        if (valid_output) {
          if constexpr (CVT_FP4_PACK16) {
            int64_t outOffset = row64 * (outputCols / 8) + colIdx * 2;
            uint64_t packed64 =
                (uint64_t(out_val.hi) << 32) | uint64_t(out_val.lo);
            reinterpret_cast<uint64_t*>(out)[outOffset >> 1] = packed64;
          } else {
            int64_t outOffset =
                row64 * (outputCols / CVT_FP4_ELTS_PER_THREAD) + colIdx;
            reinterpret_cast<fp4_packed_t*>(out)[outOffset] = out_val;
          }
        }
      } else if (valid) {
        // #32520 fast path: input and output widths are identical, so avoid
        // the padded-output predicate and use the original address arithmetic.
        if constexpr (CVT_FP4_PACK16) {
          int64_t outOffset = row64 * (numCols / 8) + colIdx * 2;
          uint64_t packed64 =
              (uint64_t(out_val.hi) << 32) | uint64_t(out_val.lo);
          reinterpret_cast<uint64_t*>(out)[outOffset >> 1] = packed64;
        } else {
          reinterpret_cast<fp4_packed_t*>(out)[inOffset] = out_val;
        }
      }
    }
  }
}

// Use UE4M3 by default.
template <class Type, bool UE8M0_SF = false>
__global__ void __launch_bounds__(512, VLLM_BLOCKS_PER_SM(512))
    cvt_fp16_to_fp4_sf_major(int32_t numRows, int32_t numCols,
                             int32_t outputCols, int32_t sf_n_unpadded,
                             int32_t num_packed_cols,
                             Type const* __restrict__ in,
                             float const* __restrict__ SFScale,
                             uint32_t* __restrict__ out,
                             uint32_t* __restrict__ SFout) {
  using PackedVec = PackedVec<Type, CVT_FP4_PACK16>;

  static constexpr int CVT_FP4_NUM_THREADS_PER_SF =
      (CVT_FP4_SF_VEC_SIZE / CVT_FP4_ELTS_PER_THREAD);
  static_assert(sizeof(PackedVec) == sizeof(Type) * CVT_FP4_ELTS_PER_THREAD,
                "Vec size is not matched.");

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaGridDependencySynchronize();
  cudaTriggerProgrammaticLaunchCompletion();
#endif

  int32_t const colIdx = blockDim.x * blockIdx.y + threadIdx.x;
  int elem_idx = colIdx * CVT_FP4_ELTS_PER_THREAD;

  // Get the global scaling factor, which will be applied to the SF.
  // Note SFScale is the same as next GEMM's alpha, which is
  // (448.f / (Alpha_A / 6.f)).
  float const global_scale = (SFScale == nullptr) ? 1.0f : SFScale[0];

  // Iterate over all rows and cols including padded ones -
  //  ensures we visit every single scale factor address to initialize it.
  uint32_t const numRowsU = static_cast<uint32_t>(numRows);
  for (uint32_t rowIdxU = blockIdx.x; rowIdxU < numRowsU;
       rowIdxU += gridDim.x) {
    if (colIdx < num_packed_cols) {
      int32_t const rowIdx = static_cast<int32_t>(rowIdxU);
      int64_t const row64 = static_cast<int64_t>(rowIdxU);
      PackedVec in_vec;
      int64_t inOffset = row64 * (numCols / CVT_FP4_ELTS_PER_THREAD) + colIdx;

      // If we are outside valid columns, feed zeros
      bool valid = (rowIdx < numRows) && (elem_idx < numCols);
      if constexpr (CVT_FP4_PACK16) {
        ld256_cg_or_zero(reinterpret_cast<u32x8_t&>(in_vec),
                         &reinterpret_cast<const uint32_t*>(in)[inOffset * 8],
                         valid);
      } else {
        ld128_cg_or_zero(reinterpret_cast<uint4&>(in_vec),
                         &reinterpret_cast<const uint32_t*>(in)[inOffset * 4],
                         valid);
      }

      auto sf_out =
          sf_out_rowmajor_u8<uint32_t>(rowIdx, colIdx, sf_n_unpadded, SFout);

      auto out_val =
          cvt_warp_fp16_to_fp4<Type, CVT_FP4_NUM_THREADS_PER_SF, UE8M0_SF>(
              in_vec, global_scale, sf_out);

      if (rowIdx < numRows) {
        if constexpr (CVT_FP4_PACK16) {
          int64_t outOffset = row64 * (outputCols / 8) + colIdx * 2;
          uint64_t packed64 =
              (uint64_t(out_val.hi) << 32) | uint64_t(out_val.lo);
          reinterpret_cast<uint64_t*>(out)[outOffset >> 1] = packed64;
        } else {
          int64_t outOffset =
              row64 * (outputCols / CVT_FP4_ELTS_PER_THREAD) + colIdx;
          out[outOffset] = out_val;
        }
      }
    }
  }
}

}  // namespace vllm

void scaled_fp4_quant_sm1xxa(torch::stable::Tensor const& output,
                             torch::stable::Tensor const& input,
                             torch::stable::Tensor const& output_sf,
                             torch::stable::Tensor const& input_sf,
                             bool is_sf_swizzled_layout) {
  int64_t const m64 = input.size(0);
  int64_t const n64 = input.size(1);
  int64_t const output_n64 = output.size(1) * 2;
  constexpr int64_t kMaxRows = std::numeric_limits<int32_t>::max() - 128;
  constexpr int64_t kMaxCols = std::numeric_limits<int32_t>::max() - 128;
  constexpr int64_t kMaxGridDimY = 65535;
  STD_TORCH_CHECK(m64 >= 0 && m64 <= kMaxRows,
                  "The M dimension exceeds the supported int32 row limit.");
  STD_TORCH_CHECK(n64 > 0 && n64 <= kMaxCols && output_n64 <= kMaxCols,
                  "The N dimension exceeds the supported int32 column limit.");
  int32_t m = static_cast<int32_t>(m64);
  int32_t n = static_cast<int32_t>(n64);
  int32_t output_n = static_cast<int32_t>(output_n64);
  if (m == 0) {
    return;
  }

  STD_TORCH_CHECK(n % 16 == 0, "The N dimension must be multiple of 16.");
  STD_TORCH_CHECK(output_n % 16 == 0,
                  "The output tensor width must be a multiple of 16.");
  STD_TORCH_CHECK(
      input.scalar_type() == torch::headeronly::ScalarType::Half ||
          input.scalar_type() == torch::headeronly::ScalarType::BFloat16,
      "Unsupported input data type for quantize_to_fp4.");

  int multiProcessorCount = get_device_attribute(cudaDevAttrMultiProcessorCount,
                                                 input.get_device_index());

  auto input_sf_ptr = static_cast<float const*>(input_sf.data_ptr());
  auto sf_out = static_cast<int32_t*>(output_sf.data_ptr());
  auto output_ptr = static_cast<int64_t*>(output.data_ptr());
  const torch::stable::accelerator::DeviceGuard device_guard(
      input.get_device_index());
  auto stream = get_current_cuda_stream(input.get_device_index());

  int64_t const output_sf_n_unpadded64 = output_n64 / CVT_FP4_SF_VEC_SIZE;
  int output_sf_n_unpadded = static_cast<int>(output_sf_n_unpadded64);

  // Grid, Block size. Each thread converts 8 values.
  dim3 block(std::min(int(n / ELTS_PER_THREAD), 512));
  int const numBlocksPerSM =
      vllm_runtime_blocks_per_sm(static_cast<int>(block.x));

  if (is_sf_swizzled_layout) {
    int64_t const sf_n_int64 = (output_sf_n_unpadded64 + 3) / 4;
    int64_t const num_padded_cols64 =
        sf_n_int64 * 4 * CVT_FP4_SF_VEC_SIZE / CVT_FP4_ELTS_PER_THREAD;
    int64_t const grid_y64 = (num_padded_cols64 + block.x - 1) / block.x;
    STD_TORCH_CHECK(
        num_padded_cols64 <= kMaxCols && grid_y64 <= kMaxGridDimY,
        "The N dimension exceeds the supported CUDA grid.y launch limit.");
    int32_t num_padded_cols = static_cast<int32_t>(num_padded_cols64);
    int grid_y = static_cast<int>(grid_y64);
    int grid_x =
        std::min(vllm::computeEffectiveRows(m),
                 std::max(1, (multiProcessorCount * numBlocksPerSM) / grid_y));
    dim3 grid(grid_x, grid_y);

    VLLM_STABLE_DISPATCH_HALF_TYPES(
        input.scalar_type(), "nvfp4_quant_kernel", [&] {
          using cuda_type = vllm::CUDATypeConverter<scalar_t>::Type;
          auto input_ptr = static_cast<cuda_type const*>(input.data_ptr());
          cudaLaunchConfig_t config = {};
          config.gridDim = grid;
          config.blockDim = block;
          config.dynamicSmemBytes = 0;
          config.stream = stream;
          cudaLaunchAttribute attrs[1];
          attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
          attrs[0].val.programmaticStreamSerializationAllowed = 1;
          config.numAttrs = 1;
          config.attrs = attrs;
          if (output_n == n) {
            cudaLaunchKernelEx(
                &config, vllm::cvt_fp16_to_fp4<cuda_type, false, false>, m, n,
                output_n, num_padded_cols, input_ptr, input_sf_ptr,
                reinterpret_cast<uint32_t*>(output_ptr),
                reinterpret_cast<uint32_t*>(sf_out));
          } else {
            cudaLaunchKernelEx(
                &config, vllm::cvt_fp16_to_fp4<cuda_type, false, true>, m, n,
                output_n, num_padded_cols, input_ptr, input_sf_ptr,
                reinterpret_cast<uint32_t*>(output_ptr),
                reinterpret_cast<uint32_t*>(sf_out));
          }
        });
  } else {
    int64_t const num_packed_cols64 = output_n64 / CVT_FP4_ELTS_PER_THREAD;
    int64_t const grid_y64 = (num_packed_cols64 + block.x - 1) / block.x;
    STD_TORCH_CHECK(
        num_packed_cols64 <= kMaxCols && grid_y64 <= kMaxGridDimY,
        "The N dimension exceeds the supported CUDA grid.y launch limit.");
    int num_packed_cols = static_cast<int>(num_packed_cols64);
    int grid_y = static_cast<int>(grid_y64);
    int grid_x = std::min(
        m, std::max(1, (multiProcessorCount * numBlocksPerSM) / grid_y));
    dim3 grid(grid_x, grid_y);

    VLLM_STABLE_DISPATCH_HALF_TYPES(
        input.scalar_type(), "nvfp4_quant_kernel", [&] {
          using cuda_type = vllm::CUDATypeConverter<scalar_t>::Type;
          auto input_ptr = static_cast<cuda_type const*>(input.data_ptr());
          cudaLaunchConfig_t config = {};
          config.gridDim = grid;
          config.blockDim = block;
          config.dynamicSmemBytes = 0;
          config.stream = stream;
          cudaLaunchAttribute attrs[1];
          attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
          attrs[0].val.programmaticStreamSerializationAllowed = 1;
          config.numAttrs = 1;
          config.attrs = attrs;
          cudaLaunchKernelEx(
              &config, vllm::cvt_fp16_to_fp4_sf_major<cuda_type, false>, m, n,
              output_n, output_sf_n_unpadded, num_packed_cols, input_ptr,
              input_sf_ptr, reinterpret_cast<uint32_t*>(output_ptr),
              reinterpret_cast<uint32_t*>(sf_out));
        });
  }
}
