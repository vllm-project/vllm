// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Instantiates the Muse Spark fused all-reduce kernels for 4 ranks only; see
// fused_allreduce_rocm.h.
#include "fused_allreduce_rocm.cuh"

namespace vllm::muse_far {
VLLM_MUSE_FAR_DECLARE(, 4);
}  // namespace vllm::muse_far
