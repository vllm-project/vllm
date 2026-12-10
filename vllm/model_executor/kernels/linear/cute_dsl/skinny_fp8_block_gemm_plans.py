# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Measured skinny block-FP8 GEMM plans by capability, local `(N, K)` and M."""

import functools

import vllm.envs as envs
from vllm.model_executor.kernels.linear.cute_dsl.skinny_fp8_block_gemm import (
    SkinnyFp8BlockGemmConfig as C,
)
from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm import (
    shape_dynamic_skinny_gemm,
)
from vllm.platforms import current_platform

SkinnyFp8BlockGemmPlan = dict[int, C]

# B300, Qwen3.6-35B-A3B-FP8 local shapes at TP=1/2. C(num_rows, block_size,
# outputs_per_block, static_k).
SM103_SKINNY_FP8_BLOCK_GEMM_PLANS: dict[tuple[int, int], SkinnyFp8BlockGemmPlan] = {
    # Qwen3.6-35B-A3B TP1 GDN out_proj / attention o_proj.
    (2048, 4096): {
        1: C(1, 64, 1, 4096),
        2: C(2, 128, 2, 4096),
        4: C(4, 64, 2, 4096),
    },
    # Qwen3.6-35B-A3B shared-expert gate_up_proj (TP1).
    (1024, 2048): {
        1: C(1, 128, 2, 2048),
        2: C(2, 128, 2, 2048),
        4: C(4, 128, 1, 2048),
    },
    # Qwen3.6-35B-A3B shared-expert down_proj (TP1).
    (2048, 512): {
        1: C(1, 32, 2, 512),
        2: C(2, 32, 2, 512),
        4: C(4, 32, 2, 512),
    },
    # Qwen3.6-35B-A3B TP2 GDN in_proj_qkvz.
    (6144, 2048): {
        2: C(2, 128, 2, 2048),
    },
    # Qwen3.6-35B-A3B TP2 attention qkv_proj.
    (4608, 2048): {
        2: C(2, 128, 2, 2048),
    },
    # Qwen3.6-35B-A3B TP2 GDN out_proj / attention o_proj.
    (2048, 2048): {
        2: C(2, 128, 2, 2048),
        4: C(4, 128, 2, 2048),
    },
    # Qwen3.6-35B-A3B TP2 shared-expert gate_up_proj.
    (512, 2048): {
        2: C(2, 128, 1, 2048),
        4: C(4, 128, 1, 2048),
        16: C(16, 128, 2, 2048),
    },
}

SKINNY_FP8_BLOCK_GEMM_PLANS_BY_CAPABILITY: dict[
    tuple[int, int] | None, dict[tuple[int, int], SkinnyFp8BlockGemmPlan]
] = {
    (10, 3): SM103_SKINNY_FP8_BLOCK_GEMM_PLANS,
}


@functools.cache
def get_skinny_fp8_block_gemm_plan(n: int, k: int) -> SkinnyFp8BlockGemmPlan | None:
    """Return the token-count plan for an `(N, K)` block-FP8 weight on this device."""
    plans = SKINNY_FP8_BLOCK_GEMM_PLANS_BY_CAPABILITY.get(
        current_platform.get_device_capability()
    )
    # The skinny GEMM sums in a different order than the TRT-LLM / CUTLASS GEMM.
    if (
        plans is None
        or envs.VLLM_BATCH_INVARIANT
        or not shape_dynamic_skinny_gemm.is_available()
    ):
        return None
    return plans.get((n, k))
