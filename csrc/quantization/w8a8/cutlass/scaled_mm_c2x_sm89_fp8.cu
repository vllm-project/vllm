#include <stddef.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>
#include "cutlass/cutlass.h"

#include "scaled_mm_c2x.cuh"
#include "scaled_mm_c2x_sm89_fp8_dispatch.cuh"

#include "cutlass_extensions/epilogue/scaled_mm_epilogues_c2x.hpp"

using namespace vllm;

template <template <typename, typename> typename Epilogue,
          typename... EpilogueArgs>
static void cutlass_scaled_mm_sm89_fp8_epilogue(
    torch::stable::Tensor& out, torch::stable::Tensor const& a,
    torch::stable::Tensor const& b, EpilogueArgs&&... epilogue_args) {
  STD_TORCH_CHECK(a.scalar_type() ==
                  torch::headeronly::ScalarType::Float8_e4m3fn);
  STD_TORCH_CHECK(b.scalar_type() ==
                  torch::headeronly::ScalarType::Float8_e4m3fn);

  if (out.scalar_type() == torch::headeronly::ScalarType::BFloat16) {
    return cutlass_gemm_sm89_fp8_dispatch<cutlass::float_e4m3_t,
                                          cutlass::bfloat16_t, Epilogue>(
        out, a, b, std::forward<EpilogueArgs>(epilogue_args)...);
  } else {
    STD_TORCH_CHECK(out.scalar_type() == torch::headeronly::ScalarType::Half);
    return cutlass_gemm_sm89_fp8_dispatch<cutlass::float_e4m3_t,
                                          cutlass::half_t, Epilogue>(
        out, a, b, std::forward<EpilogueArgs>(epilogue_args)...);
  }
}

void cutlass_scaled_mm_sm89_fp8(
    torch::stable::Tensor& out, torch::stable::Tensor const& a,
    torch::stable::Tensor const& b, torch::stable::Tensor const& a_scales,
    torch::stable::Tensor const& b_scales,
    std::optional<torch::stable::Tensor> const& bias, bool batch_invariant) {
  if (bias) {
    if (batch_invariant) {
      return cutlass_scaled_mm_sm89_fp8_batch_invariant_epilogue<
          c2x::ScaledEpilogueBias>(out, a, b, a_scales, b_scales, *bias);
    }
    return cutlass_scaled_mm_sm89_fp8_epilogue<c2x::ScaledEpilogueBias>(
        out, a, b, a_scales, b_scales, *bias);
  } else {
    if (batch_invariant) {
      return cutlass_scaled_mm_sm89_fp8_batch_invariant_epilogue<
          c2x::ScaledEpilogue>(out, a, b, a_scales, b_scales);
    }
    return cutlass_scaled_mm_sm89_fp8_epilogue<c2x::ScaledEpilogue>(
        out, a, b, a_scales, b_scales);
  }
}
