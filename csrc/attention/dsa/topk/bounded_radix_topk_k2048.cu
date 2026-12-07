// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Instantiates bounded_radix_topk for TopK == 2048 (float & bfloat16,
// VecSize 1/2/4). See bounded_radix_topk.h.
#include "bounded_radix_topk.cuh"

VLLM_DEFINE_BOUNDED_RADIX_TOPK(2048);
