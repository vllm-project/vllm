#pragma once

#include <atomic>

#include <cuda_runtime_api.h>
#include <torch/headeronly/util/shim_utils.h>

#include "scaled_mm.cuh"
#include "cutlass_gemm_caller.cuh"

/**
 * This file defines Gemm kernel configurations for SM120 (fp8) based on the
 * Gemm shape.
 */

namespace vllm {

using c3x::cutlass_gemm_caller;

// Custom wrapper to allow specifying EpilogueTile for small M
template <typename ElementAB_, typename ElementD_,
          template <typename, typename, typename> typename Epilogue_,
          typename TileShape, typename ClusterShape, typename KernelSchedule,
          typename EpilogueSchedule, typename EpilogueTile>
struct cutlass_3x_gemm_sm120_custom {
  using ElementAB = ElementAB_;
  using LayoutA = cutlass::layout::RowMajor;
  static constexpr int AlignmentA =
      128 / cutlass::sizeof_bits<ElementAB>::value;

  using LayoutB = cutlass::layout::ColumnMajor;
  static constexpr int AlignmentB =
      128 / cutlass::sizeof_bits<ElementAB>::value;

  using ElementC = void;
  using LayoutC = cutlass::layout::RowMajor;
  static constexpr int AlignmentC =
      128 / cutlass::sizeof_bits<ElementD_>::value;

  using ElementD = ElementD_;
  using LayoutD = cutlass::layout::RowMajor;
  static constexpr int AlignmentD = AlignmentC;

  using ElementAcc =
      typename std::conditional<std::is_same_v<ElementAB, int8_t>, int32_t,
                                float>::type;
  using Epilogue = Epilogue_<ElementAcc, ElementD, TileShape>;

  // MMA type
  using ElementAccumulator = float;

  // Epilogue types
  using ElementBias = cutlass::half_t;
  using ElementCompute = float;
  using ElementAux = ElementD;
  using LayoutAux = LayoutD;
  using ElementAmax = float;

  using EVTCompute = typename Epilogue::EVTCompute;

  using CollectiveEpilogue =
      typename cutlass::epilogue::collective::CollectiveBuilder<
          cutlass::arch::Sm120, cutlass::arch::OpClassTensorOp, TileShape,
          ClusterShape, EpilogueTile,  // Use custom EpilogueTile
          ElementAccumulator, ElementCompute, ElementC, LayoutC, AlignmentC,
          ElementD, LayoutD, AlignmentD, EpilogueSchedule,
          EVTCompute>::CollectiveOp;

  using CollectiveMainloop =
      typename cutlass::gemm::collective::CollectiveBuilder<
          cutlass::arch::Sm120, cutlass::arch::OpClassTensorOp, ElementAB,
          LayoutA, AlignmentA, ElementAB, LayoutB, AlignmentB,
          ElementAccumulator, TileShape, ClusterShape,
          cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
              sizeof(typename CollectiveEpilogue::SharedStorage))>,
          KernelSchedule, void>::CollectiveOp;

  using GemmKernel = enable_sm120_family<cutlass::gemm::kernel::GemmUniversal<
      Shape<int, int, int, int>, CollectiveMainloop, CollectiveEpilogue, void>>;
};

template <typename InType, typename OutType,
          template <typename, typename, typename> typename Epilogue>
struct sm120_fp8_config_default {
  static_assert(std::is_same<InType, cutlass::float_e4m3_t>());
  using KernelSchedule = cutlass::gemm::collective::KernelScheduleAuto;
  using EpilogueSchedule = cutlass::epilogue::collective::EpilogueScheduleAuto;
  using TileShape = Shape<_128, _128, _128>;
  using ClusterShape = Shape<_1, _1, _1>;  // Only work with Shape<_1, _1, _1>
  using Cutlass3xGemm =
      cutlass_3x_gemm_sm120<InType, OutType, Epilogue, TileShape, ClusterShape,
                            KernelSchedule, EpilogueSchedule>;
};

template <typename InType, typename OutType,
          template <typename, typename, typename> typename Epilogue>
struct sm120_fp8_config_M64 {
  static_assert(std::is_same<InType, cutlass::float_e4m3_t>());
  // SM120 Cooperative kernel requires Tile M >= 128.
  // For M=64 tile, we use Pingpong schedule which is more flexible with small
  // tiles.
  using KernelSchedule = cutlass::gemm::KernelTmaWarpSpecializedPingpong;
  using EpilogueSchedule = cutlass::epilogue::collective::EpilogueScheduleAuto;
  using TileShape = Shape<_64, _64, _128>;
  // CUTLASS 3.x on SM120 currently restricts programmatic multicast (Cluster >
  // 1) for certain schedules/types. Reverting to 1x1x1 to ensure compilation.
  using ClusterShape = Shape<_1, _1, _1>;
  using Cutlass3xGemm =
      cutlass_3x_gemm_sm120<InType, OutType, Epilogue, TileShape, ClusterShape,
                            KernelSchedule, EpilogueSchedule>;
};

template <typename InType, typename OutType,
          template <typename, typename, typename> typename Epilogue>
struct sm120_fp8_config_M32 {
  static_assert(std::is_same<InType, cutlass::float_e4m3_t>());
  using KernelSchedule = cutlass::gemm::KernelTmaWarpSpecializedPingpong;
  using EpilogueSchedule = cutlass::epilogue::collective::EpilogueScheduleAuto;
  using TileShape = Shape<_32, _64, _128>;
  using ClusterShape = Shape<_1, _1, _1>;
  // Use custom gemm to specify EpilogueTile M=32
  using Cutlass3xGemm =
      cutlass_3x_gemm_sm120_custom<InType, OutType, Epilogue, TileShape,
                                   ClusterShape, KernelSchedule,
                                   EpilogueSchedule, Shape<_32, _32>>;
};

template <typename InType, typename OutType,
          template <typename, typename, typename> typename Epilogue>
struct sm120_fp8_config_M16 {
  static_assert(std::is_same<InType, cutlass::float_e4m3_t>());
  using KernelSchedule = cutlass::gemm::KernelTmaWarpSpecializedPingpong;
  using EpilogueSchedule = cutlass::epilogue::collective::EpilogueScheduleAuto;
  using TileShape = Shape<_16, _64, _128>;
  using ClusterShape = Shape<_1, _1, _1>;
  // Use custom gemm to specify EpilogueTile M=16
  using Cutlass3xGemm =
      cutlass_3x_gemm_sm120_custom<InType, OutType, Epilogue, TileShape,
                                   ClusterShape, KernelSchedule,
                                   EpilogueSchedule, Shape<_16, _32>>;
};

template <typename InType, typename OutType,
          template <typename, typename, typename> typename Epilogue,
          typename... EpilogueArgs>
inline void cutlass_gemm_sm120_fp8_dispatch(torch::stable::Tensor& out,
                                            torch::stable::Tensor const& a,
                                            torch::stable::Tensor const& b,
                                            EpilogueArgs&&... args) {
  static_assert(std::is_same<InType, cutlass::float_e4m3_t>());
  STD_TORCH_CHECK(a.scalar_type() ==
                  torch::headeronly::ScalarType::Float8_e4m3fn);
  STD_TORCH_CHECK(b.scalar_type() ==
                  torch::headeronly::ScalarType::Float8_e4m3fn);

  int M = a.size(0);

  if (M <= 16) {
    using Cutlass3xGemmM16 =
        typename sm120_fp8_config_M16<InType, OutType, Epilogue>::Cutlass3xGemm;
    return cutlass_gemm_caller<Cutlass3xGemmM16>(
        out, a, b, std::forward<EpilogueArgs>(args)...);
  }
  if (M <= 32) {
    using Cutlass3xGemmM32 =
        typename sm120_fp8_config_M32<InType, OutType, Epilogue>::Cutlass3xGemm;
    return cutlass_gemm_caller<Cutlass3xGemmM32>(
        out, a, b, std::forward<EpilogueArgs>(args)...);
  }

  if (M <= 256) {
    using Cutlass3xGemmM64 =
        typename sm120_fp8_config_M64<InType, OutType, Epilogue>::Cutlass3xGemm;
    return cutlass_gemm_caller<Cutlass3xGemmM64>(
        out, a, b, std::forward<EpilogueArgs>(args)...);
  }

  using Cutlass3xGemmDefault =
      typename sm120_fp8_config_default<InType, OutType,
                                        Epilogue>::Cutlass3xGemm;
  return cutlass_gemm_caller<Cutlass3xGemmDefault>(
      out, a, b, std::forward<EpilogueArgs>(args)...);
}

inline int sm120_fp8_get_sm_count(int device) {
  constexpr int kMaxDevices = 64;
  static std::atomic<int> cache[kMaxDevices] = {};
  if (device >= 0 && device < kMaxDevices) {
    int sms = cache[device].load(std::memory_order_relaxed);
    if (sms > 0) {
      return sms;
    }
  }
  int sms = 0;
  cudaError_t const err =
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
  STD_TORCH_CHECK(err == cudaSuccess && sms > 0,
                  "Failed to query cudaDevAttrMultiProcessorCount: ",
                  cudaGetErrorString(err));
  if (device >= 0 && device < kMaxDevices) {
    cache[device].store(sms, std::memory_order_relaxed);
  }
  return sms;
}

template <typename Config, typename RefConfig>
consteval void assert_sm120_fp8_batch_invariant_config() {
  using GemmKernel = typename Config::Cutlass3xGemm::GemmKernel;
  using RefGemmKernel = typename RefConfig::Cutlass3xGemm::GemmKernel;
  using ExpectedPersistentScheduler =
      typename cutlass::gemm::kernel::detail::TileSchedulerSelector<
          cutlass::gemm::PersistentScheduler, typename GemmKernel::ArchTag,
          typename GemmKernel::TileShape, typename GemmKernel::ClusterShape,
          GemmKernel::TileSchedulerPipelineStageCount>::Scheduler;
  static_assert(cute::size<2>(typename Config::TileShape{}) ==
                    cute::size<2>(typename RefConfig::TileShape{}),
                "SM120 batch-invariant FP8 configs must share TileShape_K");
  static_assert(
      cute::is_same_v<typename Config::ClusterShape, Shape<_1, _1, _1>>,
      "SM120 batch-invariant FP8 configs require a 1x1x1 cluster shape");
  static_assert(
      cute::is_same_v<typename GemmKernel::TileScheduler,
                      ExpectedPersistentScheduler> &&
          cute::is_same_v<typename GemmKernel::TileScheduler,
                          typename RefGemmKernel::TileScheduler>,
      "SM120 batch-invariant FP8 configs require a persistent tile scheduler");
  static_assert(
      cute::is_same_v<
          typename Config::Cutlass3xGemm::CollectiveMainloop::TiledMma::Atom,
          typename RefConfig::Cutlass3xGemm::CollectiveMainloop::TiledMma::
              Atom>,
      "SM120 batch-invariant FP8 configs must share the same MMA atom");
}

template <typename InType, typename OutType,
          template <typename, typename, typename> typename Epilogue,
          typename... EpilogueArgs>
inline void cutlass_gemm_sm120_fp8_batch_invariant_dispatch(
    torch::stable::Tensor& out, torch::stable::Tensor const& a,
    torch::stable::Tensor const& b, EpilogueArgs&&... args) {
  static_assert(std::is_same<InType, cutlass::float_e4m3_t>());
  STD_TORCH_CHECK(a.scalar_type() ==
                  torch::headeronly::ScalarType::Float8_e4m3fn);
  STD_TORCH_CHECK(b.scalar_type() ==
                  torch::headeronly::ScalarType::Float8_e4m3fn);

  // All four SM120 FP8 M-buckets share TileShape_K=128, a 1x1x1 cluster, and a
  // persistent (non-Stream-K) scheduler, so each row accumulates along K in an
  // identical order regardless of M. Keep this dispatch distinct from
  // cutlass_gemm_sm120_fp8_dispatch so non-invariant tiles added there cannot
  // silently enter batch-invariant mode.
  using ConfigM16 = sm120_fp8_config_M16<InType, OutType, Epilogue>;
  using ConfigM32 = sm120_fp8_config_M32<InType, OutType, Epilogue>;
  using ConfigM64 = sm120_fp8_config_M64<InType, OutType, Epilogue>;
  using ConfigDefault = sm120_fp8_config_default<InType, OutType, Epilogue>;

  assert_sm120_fp8_batch_invariant_config<ConfigDefault, ConfigDefault>();
  assert_sm120_fp8_batch_invariant_config<ConfigM64, ConfigDefault>();
  assert_sm120_fp8_batch_invariant_config<ConfigM32, ConfigDefault>();
  assert_sm120_fp8_batch_invariant_config<ConfigM16, ConfigDefault>();

  int const M = a.size(0);
  if (M <= 16) {
    return cutlass_gemm_caller<typename ConfigM16::Cutlass3xGemm>(
        out, a, b, std::forward<EpilogueArgs>(args)...);
  }
  if (M <= 32) {
    return cutlass_gemm_caller<typename ConfigM32::Cutlass3xGemm>(
        out, a, b, std::forward<EpilogueArgs>(args)...);
  }
  if (M <= 256) {
    return cutlass_gemm_caller<typename ConfigM64::Cutlass3xGemm>(
        out, a, b, std::forward<EpilogueArgs>(args)...);
  }
  int const sms = sm120_fp8_get_sm_count(a.get_device());
  int64_t const N = b.size(1);
  int64_t const tiles_64 =
      div_ceil(int64_t{M}, int64_t{64}) * div_ceil(N, int64_t{64});
  int64_t const tiles_128 =
      div_ceil(int64_t{M}, int64_t{128}) * div_ceil(N, int64_t{128});
  int64_t const waves_64 = div_ceil(tiles_64, int64_t{sms});
  int64_t const waves_128 = div_ceil(tiles_128, int64_t{sms});
  // 128x128 Cooperative (2 stages) does 4x the tile work of 64x64 Pingpong
  // (5 stages) and costs ~3.3x per effective 64x64 wave on >=64-SM GDDR7 GPUs
  // (~2.8x on 48-SM GB10), weighting fractional SM load (tiles_64 / sms) and
  // wave count equally so sparse 64x64 tails do not prematurely flip to
  // 128x128. Keep M64 when 128x128 saves too few waves or on <=40-SM GPUs.
  int64_t const eff_tiles_64_x2 = tiles_64 + waves_64 * int64_t{sms};
  bool const keep_m64 =
      sms >= 64 ? 3 * eff_tiles_64_x2 <= 20 * waves_128 * int64_t{sms}
                : waves_64 < 3 * waves_128;
  if (keep_m64 || (sms <= 40 && int64_t{M} * N <= int64_t{1024} * 6144)) {
    return cutlass_gemm_caller<typename ConfigM64::Cutlass3xGemm>(
        out, a, b, std::forward<EpilogueArgs>(args)...);
  }
  return cutlass_gemm_caller<typename ConfigDefault::Cutlass3xGemm>(
      out, a, b, std::forward<EpilogueArgs>(args)...);
}

template <template <typename, typename, typename> typename Epilogue,
          typename... EpilogueArgs>
void cutlass_scaled_mm_sm120_fp8_epilogue(torch::stable::Tensor& out,
                                          torch::stable::Tensor const& a,
                                          torch::stable::Tensor const& b,
                                          EpilogueArgs&&... epilogue_args) {
  STD_TORCH_CHECK(a.scalar_type() ==
                  torch::headeronly::ScalarType::Float8_e4m3fn);
  STD_TORCH_CHECK(b.scalar_type() ==
                  torch::headeronly::ScalarType::Float8_e4m3fn);

  if (out.scalar_type() == torch::headeronly::ScalarType::BFloat16) {
    return cutlass_gemm_sm120_fp8_dispatch<cutlass::float_e4m3_t,
                                           cutlass::bfloat16_t, Epilogue>(
        out, a, b, std::forward<EpilogueArgs>(epilogue_args)...);
  } else {
    STD_TORCH_CHECK(out.scalar_type() == torch::headeronly::ScalarType::Half);
    return cutlass_gemm_sm120_fp8_dispatch<cutlass::float_e4m3_t,
                                           cutlass::half_t, Epilogue>(
        out, a, b, std::forward<EpilogueArgs>(epilogue_args)...);
  }
}

template <template <typename, typename, typename> typename Epilogue,
          typename... EpilogueArgs>
void cutlass_scaled_mm_sm120_fp8_batch_invariant_epilogue(
    torch::stable::Tensor& out, torch::stable::Tensor const& a,
    torch::stable::Tensor const& b, EpilogueArgs&&... epilogue_args) {
  STD_TORCH_CHECK(a.scalar_type() ==
                  torch::headeronly::ScalarType::Float8_e4m3fn);
  STD_TORCH_CHECK(b.scalar_type() ==
                  torch::headeronly::ScalarType::Float8_e4m3fn);

  if (out.scalar_type() == torch::headeronly::ScalarType::BFloat16) {
    return cutlass_gemm_sm120_fp8_batch_invariant_dispatch<
        cutlass::float_e4m3_t, cutlass::bfloat16_t, Epilogue>(
        out, a, b, std::forward<EpilogueArgs>(epilogue_args)...);
  } else {
    STD_TORCH_CHECK(out.scalar_type() == torch::headeronly::ScalarType::Half);
    return cutlass_gemm_sm120_fp8_batch_invariant_dispatch<
        cutlass::float_e4m3_t, cutlass::half_t, Epilogue>(
        out, a, b, std::forward<EpilogueArgs>(epilogue_args)...);
  }
}

}  // namespace vllm
