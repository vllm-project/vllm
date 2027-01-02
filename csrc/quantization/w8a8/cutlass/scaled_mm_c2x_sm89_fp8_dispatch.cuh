#pragma once

#include <atomic>
#include <cstdint>

#include <torch/headeronly/util/shim_utils.h>

#include "scaled_mm_c2x.cuh"
#include "cutlass/float8.h"

/**
 * This file defines Gemm kernel configurations for SM89 (FP8) based on the Gemm
 * shape.
 */

namespace vllm {

template <typename InType, typename OutType,
          template <typename, typename> typename Epilogue>
struct sm89_fp8_fallback_gemm {
  // Shared Memory required by this Gemm - 61440 bytes
  static_assert(std::is_same<InType, cutlass::float_e4m3_t>());
  using TileShape = typename cutlass::gemm::GemmShape<64, 128, 64>;
  using WarpShape = typename cutlass::gemm::GemmShape<32, 64, 64>;
  using InstructionShape = typename cutlass::gemm::GemmShape<16, 8, 32>;
  using FP8MathOperator = typename cutlass::arch::OpMultiplyAddFastAccum;
  using Cutlass2xGemm =
      cutlass_2x_gemm<cutlass::arch::Sm89, enable_sm89_to_sm90, InType, OutType,
                      Epilogue, TileShape, WarpShape, InstructionShape, 5,
                      FP8MathOperator>;
};

inline uint32_t get_sm89_sm_count(int device) {
  static constexpr int kMaxCachedDevices = 32;
  static std::atomic<uint32_t> cached[kMaxCachedDevices]{};
  if (device >= 0 && device < kMaxCachedDevices) {
    uint32_t count = cached[device].load(std::memory_order_relaxed);
    if (count > 0) {
      return count;
    }
  }
  int sm_count = 0;
  cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device);
  uint32_t count = sm_count > 0 ? static_cast<uint32_t>(sm_count) : 1u;
  if (device >= 0 && device < kMaxCachedDevices) {
    cached[device].store(count, std::memory_order_relaxed);
  }
  return count;
}

struct sm89_fp8_config_wave {
  // M in (32, inf): select the tile minimizing estimated wave execution time
  // ceil(ceil(M / tM) * ceil(N / tN) / sm_count) * per_wave_cost.
  // Relative per-wave costs reflect measured full-wave latencies on SM89; ties
  // prefer the larger tile for better operand reuse.
  using InstructionShape = typename cutlass::gemm::GemmShape<16, 8, 32>;
  using FP8MathOperator = typename cutlass::arch::OpMultiplyAddFastAccum;

  template <typename InType, typename OutType,
            template <typename, typename> typename Epilogue,
            typename... EpilogueArgs>
  static void dispatch(torch::stable::Tensor& out,
                       torch::stable::Tensor const& a,
                       torch::stable::Tensor const& b, EpilogueArgs&&... args) {
    static_assert(std::is_same<InType, cutlass::float_e4m3_t>());
    STD_TORCH_CHECK(a.scalar_type() ==
                    torch::headeronly::ScalarType::Float8_e4m3fn);

    using FallbackGemm =
        typename sm89_fp8_fallback_gemm<InType, OutType,
                                        Epilogue>::Cutlass2xGemm;

    uint64_t const m = a.size(0);
    uint64_t const n = out.size(1);
    uint64_t const sm_count = get_sm89_sm_count(a.get_device_index());

    struct TileCost {
      uint64_t tm;
      uint64_t tn;
      uint64_t weight;
    };
    static constexpr TileCost kTiles[5] = {
        {256, 128, 113}, {128, 128, 58}, {64, 128, 31},
        {64, 64, 20},    {32, 64, 16},
    };

    int best_idx = 0;
    uint64_t best_score = UINT64_MAX;
    for (int i = 0; i < 5; ++i) {
      uint64_t const ctas = ((m + kTiles[i].tm - 1) / kTiles[i].tm) *
                            ((n + kTiles[i].tn - 1) / kTiles[i].tn);
      uint64_t const waves = (ctas + sm_count - 1) / sm_count;
      uint64_t const score = waves * kTiles[i].weight;
      if (score < best_score) {
        best_score = score;
        best_idx = i;
      }
    }

    switch (best_idx) {
      case 0: {
        using TileShape = typename cutlass::gemm::GemmShape<256, 128, 64>;
        using WarpShape = typename cutlass::gemm::GemmShape<64, 64, 64>;
        return vllm::fallback_cutlass_gemm_caller<
            vllm::cutlass_2x_gemm<cutlass::arch::Sm89, enable_sm89_to_sm90,
                                  InType, OutType, Epilogue, TileShape,
                                  WarpShape, InstructionShape, 3,
                                  FP8MathOperator>,
            FallbackGemm>(out, a, b, std::forward<EpilogueArgs>(args)...);
      }
      case 1: {
        using TileShape = typename cutlass::gemm::GemmShape<128, 128, 64>;
        using WarpShape = typename cutlass::gemm::GemmShape<64, 64, 64>;
        return vllm::fallback_cutlass_gemm_caller<
            vllm::cutlass_2x_gemm<cutlass::arch::Sm89, enable_sm89_to_sm90,
                                  InType, OutType, Epilogue, TileShape,
                                  WarpShape, InstructionShape, 5,
                                  FP8MathOperator>,
            FallbackGemm>(out, a, b, std::forward<EpilogueArgs>(args)...);
      }
      case 2: {
        return vllm::cutlass_gemm_caller<FallbackGemm>(
            out, a, b, std::forward<EpilogueArgs>(args)...);
      }
      case 3: {
        using TileShape = typename cutlass::gemm::GemmShape<64, 64, 128>;
        using WarpShape = typename cutlass::gemm::GemmShape<32, 64, 64>;
        return vllm::fallback_cutlass_gemm_caller<
            vllm::cutlass_2x_gemm<cutlass::arch::Sm89, enable_sm89_to_sm90,
                                  InType, OutType, Epilogue, TileShape,
                                  WarpShape, InstructionShape, 5,
                                  FP8MathOperator>,
            FallbackGemm>(out, a, b, std::forward<EpilogueArgs>(args)...);
      }
      default: {
        using TileShape = typename cutlass::gemm::GemmShape<32, 64, 128>;
        using WarpShape = typename cutlass::gemm::GemmShape<16, 64, 64>;
        return vllm::fallback_cutlass_gemm_caller<
            vllm::cutlass_2x_gemm<cutlass::arch::Sm89, enable_sm89_to_sm90,
                                  InType, OutType, Epilogue, TileShape,
                                  WarpShape, InstructionShape, 5,
                                  FP8MathOperator>,
            FallbackGemm>(out, a, b, std::forward<EpilogueArgs>(args)...);
      }
    }
  }
};

struct sm89_fp8_config_M32 {
  // M in (16, 32]
  using InstructionShape = typename cutlass::gemm::GemmShape<16, 8, 32>;
  using FP8MathOperator = typename cutlass::arch::OpMultiplyAddFastAccum;

  template <typename InType, typename OutType,
            template <typename, typename> typename Epilogue,
            typename... EpilogueArgs>
  static void dispatch(torch::stable::Tensor& out,
                       torch::stable::Tensor const& a,
                       torch::stable::Tensor const& b, EpilogueArgs&&... args) {
    static_assert(std::is_same<InType, cutlass::float_e4m3_t>());
    STD_TORCH_CHECK(a.scalar_type() ==
                    torch::headeronly::ScalarType::Float8_e4m3fn);

    using FallbackGemm =
        typename sm89_fp8_fallback_gemm<InType, OutType,
                                        Epilogue>::Cutlass2xGemm;

    uint32_t const n = out.size(1);
    uint32_t const np2 = next_pow_2(n);

    if (np2 <= 8192) {
      using TileShape = typename cutlass::gemm::GemmShape<32, 64, 128>;
      using WarpShape = typename cutlass::gemm::GemmShape<16, 64, 64>;

      return vllm::fallback_cutlass_gemm_caller<
          vllm::cutlass_2x_gemm<cutlass::arch::Sm89, enable_sm89_to_sm90,
                                InType, OutType, Epilogue, TileShape, WarpShape,
                                InstructionShape, 5, FP8MathOperator>,
          FallbackGemm>(out, a, b, std::forward<EpilogueArgs>(args)...);
    } else if (np2 <= 16384) {
      using TileShape = typename cutlass::gemm::GemmShape<32, 128, 128>;
      using WarpShape = typename cutlass::gemm::GemmShape<32, 64, 64>;

      return vllm::fallback_cutlass_gemm_caller<
          vllm::cutlass_2x_gemm<cutlass::arch::Sm89, enable_sm89_to_sm90,
                                InType, OutType, Epilogue, TileShape, WarpShape,
                                InstructionShape, 4, FP8MathOperator>,
          FallbackGemm>(out, a, b, std::forward<EpilogueArgs>(args)...);
    } else {
      using TileShape = typename cutlass::gemm::GemmShape<32, 64, 128>;
      using WarpShape = typename cutlass::gemm::GemmShape<16, 64, 64>;

      return vllm::fallback_cutlass_gemm_caller<
          vllm::cutlass_2x_gemm<cutlass::arch::Sm89, enable_sm89_to_sm90,
                                InType, OutType, Epilogue, TileShape, WarpShape,
                                InstructionShape, 5, FP8MathOperator>,
          FallbackGemm>(out, a, b, std::forward<EpilogueArgs>(args)...);
    }
  }
};

struct sm89_fp8_config_M16 {
  // M in [1, 16]
  using WarpShape = typename cutlass::gemm::GemmShape<16, 64, 64>;
  using InstructionShape = typename cutlass::gemm::GemmShape<16, 8, 32>;
  using FP8MathOperator = typename cutlass::arch::OpMultiplyAddFastAccum;
  static const int32_t MainLoopStages = 5;

  template <typename InType, typename OutType,
            template <typename, typename> typename Epilogue,
            typename... EpilogueArgs>
  static void dispatch(torch::stable::Tensor& out,
                       torch::stable::Tensor const& a,
                       torch::stable::Tensor const& b, EpilogueArgs&&... args) {
    static_assert(std::is_same<InType, cutlass::float_e4m3_t>());
    STD_TORCH_CHECK(a.scalar_type() ==
                    torch::headeronly::ScalarType::Float8_e4m3fn);

    using FallbackGemm =
        typename sm89_fp8_fallback_gemm<InType, OutType,
                                        Epilogue>::Cutlass2xGemm;

    uint32_t const n = out.size(1);
    uint32_t const np2 = next_pow_2(n);

    if (np2 <= 8192) {
      using TileShape = typename cutlass::gemm::GemmShape<16, 64, 128>;

      return vllm::fallback_cutlass_gemm_caller<
          vllm::cutlass_2x_gemm<cutlass::arch::Sm89, enable_sm89_to_sm90,
                                InType, OutType, Epilogue, TileShape, WarpShape,
                                InstructionShape, MainLoopStages,
                                FP8MathOperator>,
          FallbackGemm>(out, a, b, std::forward<EpilogueArgs>(args)...);
    } else if (np2 <= 24576) {
      using TileShape = typename cutlass::gemm::GemmShape<16, 128, 64>;

      return vllm::fallback_cutlass_gemm_caller<
          vllm::cutlass_2x_gemm<cutlass::arch::Sm89, enable_sm89_to_sm90,
                                InType, OutType, Epilogue, TileShape, WarpShape,
                                InstructionShape, MainLoopStages,
                                FP8MathOperator>,
          FallbackGemm>(out, a, b, std::forward<EpilogueArgs>(args)...);
    } else {
      using TileShape = typename cutlass::gemm::GemmShape<32, 64, 128>;

      return vllm::fallback_cutlass_gemm_caller<
          vllm::cutlass_2x_gemm<cutlass::arch::Sm89, enable_sm89_to_sm90,
                                InType, OutType, Epilogue, TileShape, WarpShape,
                                InstructionShape, MainLoopStages,
                                FP8MathOperator>,
          FallbackGemm>(out, a, b, std::forward<EpilogueArgs>(args)...);
    }
  }
};

template <typename InType, typename OutType,
          template <typename, typename> typename Epilogue,
          typename... EpilogueArgs>
inline void cutlass_gemm_sm89_fp8_dispatch(torch::stable::Tensor& out,
                                           torch::stable::Tensor const& a,
                                           torch::stable::Tensor const& b,
                                           EpilogueArgs&&... args) {
  static_assert(std::is_same<InType, cutlass::float_e4m3_t>());
  STD_TORCH_CHECK(a.scalar_type() ==
                  torch::headeronly::ScalarType::Float8_e4m3fn);
  STD_TORCH_CHECK(b.scalar_type() ==
                  torch::headeronly::ScalarType::Float8_e4m3fn);

  uint32_t const m = a.size(0);
  if (m <= 16) {
    // M in [1, 16]
    return sm89_fp8_config_M16::dispatch<InType, OutType, Epilogue>(
        out, a, b, std::forward<EpilogueArgs>(args)...);
  } else if (m <= 32) {
    // M in (16, 32]
    return sm89_fp8_config_M32::dispatch<InType, OutType, Epilogue>(
        out, a, b, std::forward<EpilogueArgs>(args)...);
  } else {
    // M in (32, inf)
    return sm89_fp8_config_wave::dispatch<InType, OutType, Epilogue>(
        out, a, b, std::forward<EpilogueArgs>(args)...);
  }
}

template <typename InType, typename OutType,
          template <typename, typename> typename Epilogue,
          typename... EpilogueArgs>
inline void cutlass_gemm_sm89_fp8_batch_invariant_dispatch(
    torch::stable::Tensor& out, torch::stable::Tensor const& a,
    torch::stable::Tensor const& b, EpilogueArgs&&... args) {
  static_assert(std::is_same<InType, cutlass::float_e4m3_t>());
  STD_TORCH_CHECK(a.scalar_type() ==
                  torch::headeronly::ScalarType::Float8_e4m3fn);
  STD_TORCH_CHECK(b.scalar_type() ==
                  torch::headeronly::ScalarType::Float8_e4m3fn);

  using FallbackGemm =
      typename sm89_fp8_fallback_gemm<InType, OutType, Epilogue>::Cutlass2xGemm;
  using InstructionShape = typename cutlass::gemm::GemmShape<16, 8, 32>;
  using FP8MathOperator = typename cutlass::arch::OpMultiplyAddFastAccum;

  // Keep the CUTLASS config independent of M for batch invariance.
  uint32_t const n = out.size(1);
  uint32_t const np2 = next_pow_2(n);

  if (np2 <= 8192 || np2 > 16384) {
    using TileShape = typename cutlass::gemm::GemmShape<64, 64, 128>;
    using WarpShape = typename cutlass::gemm::GemmShape<32, 64, 64>;
    return vllm::fallback_cutlass_gemm_caller<
        vllm::cutlass_2x_gemm<cutlass::arch::Sm89, enable_sm89_to_sm90, InType,
                              OutType, Epilogue, TileShape, WarpShape,
                              InstructionShape, 5, FP8MathOperator>,
        FallbackGemm>(out, a, b, std::forward<EpilogueArgs>(args)...);
  } else {
    return vllm::cutlass_gemm_caller<FallbackGemm>(
        out, a, b, std::forward<EpilogueArgs>(args)...);
  }
}

template <template <typename, typename> typename Epilogue,
          typename... EpilogueArgs>
void cutlass_scaled_mm_sm89_fp8_batch_invariant_epilogue(
    torch::stable::Tensor& out, torch::stable::Tensor const& a,
    torch::stable::Tensor const& b, EpilogueArgs&&... epilogue_args) {
  STD_TORCH_CHECK(a.scalar_type() ==
                  torch::headeronly::ScalarType::Float8_e4m3fn);
  STD_TORCH_CHECK(b.scalar_type() ==
                  torch::headeronly::ScalarType::Float8_e4m3fn);

  if (out.scalar_type() == torch::headeronly::ScalarType::BFloat16) {
    return cutlass_gemm_sm89_fp8_batch_invariant_dispatch<
        cutlass::float_e4m3_t, cutlass::bfloat16_t, Epilogue>(
        out, a, b, std::forward<EpilogueArgs>(epilogue_args)...);
  } else {
    STD_TORCH_CHECK(out.scalar_type() == torch::headeronly::ScalarType::Half);
    return cutlass_gemm_sm89_fp8_batch_invariant_dispatch<
        cutlass::float_e4m3_t, cutlass::half_t, Epilogue>(
        out, a, b, std::forward<EpilogueArgs>(epilogue_args)...);
  }
}

}  // namespace vllm
