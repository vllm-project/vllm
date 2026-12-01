#pragma once

#include "scaled_mm_blockwise_sm100_fp8_dispatch.cuh"

namespace vllm {

// clang-format off
template <typename OutType>
void cutlass_gemm_blockwise_sm110_fp8_dispatch(torch::stable::Tensor& out,
                                               torch::stable::Tensor const& a,
                                               torch::stable::Tensor const& b,
                                               torch::stable::Tensor const& a_scales,
                                               torch::stable::Tensor const& b_scales) {
  int32_t m = a.size(0), n = b.size(1), k = a.size(1);

  constexpr int TILE_K = 128;
  bool swap_ab = (m <= 64);
  bool use_tma_epilogue = (m * n) % 4 == 0;
  if (!swap_ab) {
    if (k < 16384) {
      constexpr int TILE_N = 128;
      if (m <= 128) {
        constexpr int TILE_M = 64;
        if (use_tma_epilogue) {
          cutlass_gemm_caller_blockwise<cutlass_3x_gemm_fp8_blockwise<
              OutType, 1, TILE_N, TILE_K, Shape<Int<TILE_M>, Int<TILE_N>, Int<TILE_K>>,
              Shape<_1, _4, _1>, cutlass::epilogue::TmaWarpSpecialized1Sm,
              cutlass::gemm::KernelTmaWarpSpecializedBlockwise1SmSm100, false, 1>>(
              out, a, b, a_scales, b_scales);
        } else {
          cutlass_gemm_caller_blockwise<cutlass_3x_gemm_fp8_blockwise<
              OutType, 1, TILE_N, TILE_K, Shape<Int<TILE_M>, Int<TILE_N>, Int<TILE_K>>,
              Shape<_1, _4, _1>, cutlass::epilogue::BlockwiseNoSmemWarpSpecialized1Sm,
              cutlass::gemm::KernelTmaWarpSpecializedBlockwise1SmSm100, false, 1>>(
              out, a, b, a_scales, b_scales);
        }
      } else if (m <= 4096) {
        constexpr int TILE_M = 256;
        if (use_tma_epilogue) {
          cutlass_gemm_caller_blockwise<cutlass_3x_gemm_fp8_blockwise<
              OutType, 1, TILE_N, TILE_K, Shape<Int<TILE_M>, Int<TILE_N>, Int<TILE_K>>,
              Shape<_2, _1, _1>, cutlass::epilogue::TmaWarpSpecialized2Sm,
              cutlass::gemm::KernelTmaWarpSpecializedBlockwise2SmSm100, false, 1>>(
              out, a, b, a_scales, b_scales);
        } else {
          cutlass_gemm_caller_blockwise<cutlass_3x_gemm_fp8_blockwise<
              OutType, 1, TILE_N, TILE_K, Shape<Int<TILE_M>, Int<TILE_N>, Int<TILE_K>>,
              Shape<_2, _1, _1>, cutlass::epilogue::BlockwiseNoSmemWarpSpecialized2Sm,
              cutlass::gemm::KernelTmaWarpSpecializedBlockwise2SmSm100, false, 1>>(
              out, a, b, a_scales, b_scales);
        }
      } else {
        constexpr int TILE_M = 256;
        if (use_tma_epilogue) {
          cutlass_gemm_caller_blockwise<cutlass_3x_gemm_fp8_blockwise<
              OutType, 1, TILE_N, TILE_K, Shape<Int<TILE_M>, Int<TILE_N>, Int<TILE_K>>,
              Shape<_2, _1, _1>, cutlass::epilogue::TmaWarpSpecialized2Sm,
              cutlass::gemm::KernelTmaWarpSpecializedBlockwise2SmSm100, false, 8>>(
              out, a, b, a_scales, b_scales);
        } else {
          cutlass_gemm_caller_blockwise<cutlass_3x_gemm_fp8_blockwise<
              OutType, 1, TILE_N, TILE_K, Shape<Int<TILE_M>, Int<TILE_N>, Int<TILE_K>>,
              Shape<_2, _1, _1>, cutlass::epilogue::BlockwiseNoSmemWarpSpecialized2Sm,
              cutlass::gemm::KernelTmaWarpSpecializedBlockwise2SmSm100, false, 8>>(
              out, a, b, a_scales, b_scales);
        }
      }
    } else {
      if (m <= 1024) {
        constexpr int TILE_M = 256;
        constexpr int TILE_N = 128;
        if (use_tma_epilogue) {
          cutlass_gemm_caller_blockwise<cutlass_3x_gemm_fp8_blockwise<
              OutType, 1, TILE_N, TILE_K, Shape<Int<TILE_M>, Int<TILE_N>, Int<TILE_K>>,
              Shape<_2, _1, _1>, cutlass::epilogue::TmaWarpSpecialized2Sm,
              cutlass::gemm::KernelTmaWarpSpecializedBlockwise2SmSm100, false, 1>>(
              out, a, b, a_scales, b_scales);
        } else {
          cutlass_gemm_caller_blockwise<cutlass_3x_gemm_fp8_blockwise<
              OutType, 1, TILE_N, TILE_K, Shape<Int<TILE_M>, Int<TILE_N>, Int<TILE_K>>,
              Shape<_2, _1, _1>, cutlass::epilogue::BlockwiseNoSmemWarpSpecialized2Sm,
              cutlass::gemm::KernelTmaWarpSpecializedBlockwise2SmSm100, false, 1>>(
              out, a, b, a_scales, b_scales);
        }
      } else {
        constexpr int TILE_M = 256;
        constexpr int TILE_N = 128;
        if (use_tma_epilogue) {
          cutlass_gemm_caller_blockwise<cutlass_3x_gemm_fp8_blockwise<
              OutType, 1, TILE_N, TILE_K, Shape<Int<TILE_M>, Int<TILE_N>, Int<TILE_K>>,
              Shape<_2, _2, _1>, cutlass::epilogue::TmaWarpSpecialized2Sm,
              cutlass::gemm::KernelTmaWarpSpecializedBlockwise2SmSm100, false, 2>>(
              out, a, b, a_scales, b_scales);
        } else {
          cutlass_gemm_caller_blockwise<cutlass_3x_gemm_fp8_blockwise<
              OutType, 1, TILE_N, TILE_K, Shape<Int<TILE_M>, Int<TILE_N>, Int<TILE_K>>,
              Shape<_2, _2, _1>, cutlass::epilogue::BlockwiseNoSmemWarpSpecialized2Sm,
              cutlass::gemm::KernelTmaWarpSpecializedBlockwise2SmSm100, false, 2>>(
              out, a, b, a_scales, b_scales);
        }
      }
    }
  } else {
    constexpr int TILE_M = 128;
    if (m <= 16) {
      constexpr int TILE_N = 16;
      cutlass_gemm_caller_blockwise<cutlass_3x_gemm_fp8_blockwise<
        OutType, TILE_M, 1, TILE_K, Shape<Int<TILE_M>, Int<TILE_N>, Int<TILE_K>>,
        Shape<_1, _2, _1>, cutlass::epilogue::TmaWarpSpecialized1Sm,
        cutlass::gemm::KernelTmaWarpSpecializedBlockwise1SmSm100, true, 1>>(
        out, a, b, a_scales, b_scales);
    } else {
      constexpr int TILE_N = 32;
      cutlass_gemm_caller_blockwise<cutlass_3x_gemm_fp8_blockwise<
        OutType, TILE_M, 1, TILE_K, Shape<Int<TILE_M>, Int<TILE_N>, Int<TILE_K>>,
        Shape<_2, _2, _1>, cutlass::epilogue::TmaWarpSpecialized1Sm,
        cutlass::gemm::KernelTmaWarpSpecializedBlockwise1SmSm100, true, 1>>(
        out, a, b, a_scales, b_scales);
    }
  }
}

}  // namespace vllm