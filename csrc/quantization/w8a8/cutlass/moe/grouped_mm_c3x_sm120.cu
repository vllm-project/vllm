#include <cudaTypedefs.h>

#include "torch_utils.h"
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>

#include "cutlass/cutlass.h"
#include "cutlass_extensions/common.hpp"
#include "grouped_mm_c3x.cuh"
#include "grouped_mm_swap_ab.hpp"

using namespace cute;

namespace {

// SM120 / SM121 (consumer Blackwell / DGX Spark) FP8 grouped GEMM with
// tensor/token-level FP8 scaling (scaling done in epilogue, not mainloop).
// Uses the SM120 dense ptr-array schedules (NOT the Blockwise variants, which
// expect per-block scale factors in the mainloop layout).
template <typename InType, typename OutType,
          template <typename, typename, typename> typename Epilogue,
          typename TileShape, typename KernelSchedule, bool SwapAB = false>
struct sm120_fp8_config {
  static_assert(std::is_same<InType, cutlass::float_e4m3_t>());
  using EpilogueSchedule = cutlass::epilogue::collective::EpilogueScheduleAuto;
  using ClusterShape = cute::Shape<cute::_1, cute::_1, cute::_1>;
  using ArchTag = cutlass::arch::Sm120;

  using Cutlass3xGemm =
      cutlass_3x_group_gemm<InType, OutType, ArchTag, Epilogue, TileShape,
                            ClusterShape, KernelSchedule, EpilogueSchedule,
                            SwapAB>;
};

using Sm120Pingpong =
    cutlass::gemm::KernelPtrArrayTmaWarpSpecializedPingpongSm120<2>;
using Sm120Cooperative =
    cutlass::gemm::KernelPtrArrayTmaWarpSpecializedCooperativeSm120<2>;

template <typename InType, typename OutType>
void run_cutlass_moe_mm_sm120(torch::stable::Tensor& out_tensors,
                              torch::stable::Tensor const& a_tensors,
                              torch::stable::Tensor const& b_tensors,
                              torch::stable::Tensor const& a_scales,
                              torch::stable::Tensor const& b_scales,
                              torch::stable::Tensor const& expert_offsets,
                              torch::stable::Tensor const& problem_sizes,
                              torch::stable::Tensor const& a_strides,
                              torch::stable::Tensor const& b_strides,
                              torch::stable::Tensor const& c_strides,
                              bool per_act_token, bool per_out_ch) {
  STD_TORCH_CHECK(a_tensors.size(0) > 0, "No input A tensors provided.");
  STD_TORCH_CHECK(b_tensors.size(0) > 0, "No input B tensors provided.");
  STD_TORCH_CHECK(out_tensors.size(0) > 0, "No output tensors provided.");

  STD_TORCH_CHECK(
      a_tensors.scalar_type() == torch::headeronly::ScalarType::Float8_e4m3fn,
      "A tensors must be of type float8_e4m3fn.");
  STD_TORCH_CHECK(
      b_tensors.scalar_type() == torch::headeronly::ScalarType::Float8_e4m3fn,
      "B tensors must be of type float8_e4m3fn.");

  // N = 32 is the minimum swapped tile: the SM120 ptr-array builder always
  // selects the x4 LDSM copy atom for B, which needs a 32-wide N tile.
  using Cutlass3xGemmM128 =
      typename sm120_fp8_config<InType, OutType, vllm::c3x::ScaledEpilogueArray,
                                cute::Shape<cute::_128, cute::_32, cute::_128>,
                                Sm120Pingpong, true>::Cutlass3xGemm;
  using Cutlass3xGemm64x256 =
      typename sm120_fp8_config<InType, OutType, vllm::c3x::ScaledEpilogueArray,
                                cute::Shape<cute::_64, cute::_256, cute::_128>,
                                Sm120Pingpong>::Cutlass3xGemm;
  using Cutlass3xGemm128x128 =
      typename sm120_fp8_config<InType, OutType, vllm::c3x::ScaledEpilogueArray,
                                cute::Shape<cute::_128, cute::_128, cute::_128>,
                                Sm120Pingpong>::Cutlass3xGemm;
  using Cutlass3xGemm128x256 =
      typename sm120_fp8_config<InType, OutType, vllm::c3x::ScaledEpilogueArray,
                                cute::Shape<cute::_128, cute::_256, cute::_64>,
                                Sm120Cooperative>::Cutlass3xGemm;

  uint32_t const m = a_tensors.size(0);
  uint32_t const n = out_tensors.size(1);
  uint32_t const k = a_tensors.size(1);
  // DGX Spark (SM121) is limited by memory bandwidth, so it keeps 128-row
  // tiles, which load less data per output than 64-row tiles.
  static bool const is_sm121 = get_sm_version_num() == 121;

  // Swap-AB for small M (see grouped_mm_swap_ab.hpp) to reduce padding
  if (m <= SWAP_AB_THRESHOLD_SM120) {
    cutlass_group_gemm_caller<Cutlass3xGemmM128>(
        out_tensors, a_tensors, b_tensors, a_scales, b_scales, expert_offsets,
        problem_sizes, a_strides, b_strides, c_strides, per_act_token,
        per_out_ch);
  } else if ((n >= 8192 || k >= 8192) && is_sm121 && m >= 8192) {
    cutlass_group_gemm_caller<Cutlass3xGemm128x256>(
        out_tensors, a_tensors, b_tensors, a_scales, b_scales, expert_offsets,
        problem_sizes, a_strides, b_strides, c_strides, per_act_token,
        per_out_ch);
  } else if (n >= 8192 || k >= 8192 || is_sm121) {
    cutlass_group_gemm_caller<Cutlass3xGemm128x128>(
        out_tensors, a_tensors, b_tensors, a_scales, b_scales, expert_offsets,
        problem_sizes, a_strides, b_strides, c_strides, per_act_token,
        per_out_ch);
  } else {
    cutlass_group_gemm_caller<Cutlass3xGemm64x256>(
        out_tensors, a_tensors, b_tensors, a_scales, b_scales, expert_offsets,
        problem_sizes, a_strides, b_strides, c_strides, per_act_token,
        per_out_ch);
  }
}
}  // namespace

void dispatch_moe_mm_sm120(torch::stable::Tensor& out_tensors,
                           torch::stable::Tensor const& a_tensors,
                           torch::stable::Tensor const& b_tensors,
                           torch::stable::Tensor const& a_scales,
                           torch::stable::Tensor const& b_scales,
                           torch::stable::Tensor const& expert_offsets,
                           torch::stable::Tensor const& problem_sizes,
                           torch::stable::Tensor const& a_strides,
                           torch::stable::Tensor const& b_strides,
                           torch::stable::Tensor const& c_strides,
                           bool per_act_token, bool per_out_ch) {
  if (out_tensors.scalar_type() == torch::headeronly::ScalarType::BFloat16) {
    run_cutlass_moe_mm_sm120<cutlass::float_e4m3_t, cutlass::bfloat16_t>(
        out_tensors, a_tensors, b_tensors, a_scales, b_scales, expert_offsets,
        problem_sizes, a_strides, b_strides, c_strides, per_act_token,
        per_out_ch);
  } else {
    run_cutlass_moe_mm_sm120<cutlass::float_e4m3_t, cutlass::half_t>(
        out_tensors, a_tensors, b_tensors, a_scales, b_scales, expert_offsets,
        problem_sizes, a_strides, b_strides, c_strides, per_act_token,
        per_out_ch);
  }
}

void cutlass_moe_mm_sm120(torch::stable::Tensor& out_tensors,
                          torch::stable::Tensor const& a_tensors,
                          torch::stable::Tensor const& b_tensors,
                          torch::stable::Tensor const& a_scales,
                          torch::stable::Tensor const& b_scales,
                          torch::stable::Tensor const& expert_offsets,
                          torch::stable::Tensor const& problem_sizes,
                          torch::stable::Tensor const& a_strides,
                          torch::stable::Tensor const& b_strides,
                          torch::stable::Tensor const& c_strides,
                          bool per_act_token, bool per_out_ch) {
  dispatch_moe_mm_sm120(out_tensors, a_tensors, b_tensors, a_scales, b_scales,
                        expert_offsets, problem_sizes, a_strides, b_strides,
                        c_strides, per_act_token, per_out_ch);
}
