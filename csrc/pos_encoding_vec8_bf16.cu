// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Instantiates the 128-bit vectorized RoPE fast path for BF16 queries;
// see pos_encoding_vec8_entry.h.

#include "pos_encoding_vec8_kernel.cuh"

namespace vllm {
VLLM_ROPE_VEC8_INSTANTIATE(, c10::BFloat16);
}  // namespace vllm
