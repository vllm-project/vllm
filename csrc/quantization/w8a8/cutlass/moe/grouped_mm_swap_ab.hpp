#pragma once

#include <cstdint>

// The FP8 grouped GEMM swaps A and B when the total number of routed rows is
// at most this threshold. get_cutlass_moe_mm_data() writes transposed problem
// sizes and run_cutlass_moe_mm_sm*() picks a swapped kernel from the same
// constant; run_cutlass_moe_fp8() mirrors it in _swap_ab_threshold(), which
// test_cutlass_moe_swap_ab_threshold_matches_kernel checks.
constexpr int SWAP_AB_THRESHOLD = 64;
constexpr int SWAP_AB_THRESHOLD_SM120 = 128;

inline int cutlass_moe_swap_ab_threshold(int32_t sm) {
  return sm >= 120 && sm < 130 ? SWAP_AB_THRESHOLD_SM120 : SWAP_AB_THRESHOLD;
}
