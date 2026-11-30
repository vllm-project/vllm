// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Instantiates the SoloSpec fused MoE kernels for draft blocks of at most 8
// rows; see fused_moe_nvfp4_entry.h.
#include "fused_moe_nvfp4_kernel.cuh"
VLLM_SOLOSPEC_FUSED_MOE_INSTANTIATE(2688, 6, 1856, 1)
