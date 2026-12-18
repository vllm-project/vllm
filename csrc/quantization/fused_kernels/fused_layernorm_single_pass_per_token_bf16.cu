// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Instantiates single-pass per-token RMSNorm + quant for BF16 inputs.

#include "fused_layernorm_single_pass_kernel.cuh"

#ifndef USE_ROCM
namespace vllm {
VLLM_RMS_NORM_SP_PER_TOKEN_INSTANTIATE(, c10::BFloat16);
}  // namespace vllm
#endif
