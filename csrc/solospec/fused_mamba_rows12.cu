// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Instantiates the SoloSpec fused Mamba-2 mixer kernel for draft blocks of
// 12 rows, for 64 and for 128 heads; see fused_mamba_entry.h.
#include "fused_mamba_kernel.cuh"
VLLM_SOLOSPEC_FUSED_MAMBA_INSTANTIATE(64, 64, 128, 8, 4, 12)
VLLM_SOLOSPEC_FUSED_MAMBA_INSTANTIATE(128, 64, 128, 8, 4, 12)
