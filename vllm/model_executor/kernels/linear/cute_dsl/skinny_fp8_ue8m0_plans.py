# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Measured Blackwell small-M DeepGEMM UE8M0 skinny block-FP8 GEMM plans.

Plans are keyed by device capability, local ``(N, K)`` weight shape, and token
count ``M``. Entries are strictly restricted to ``(shape, M)`` pairs measured
>= 1.10x faster than DeepGEMM (cold-L2 CUDA graph replay on B300 SXM6).
"""

import functools

from vllm.model_executor.kernels.linear.cute_dsl.skinny_fp8_ue8m0_gemm import (
    SkinnyFp8Ue8m0GemmConfig as C,
)
from vllm.platforms import current_platform

SkinnyFp8Ue8m0GemmPlan = dict[int, C]

# Blackwell (SM100/SM103) DeepGEMM UE8M0 skinny block-FP8 plans for
# DeepSeek-V3.2 / GLM-5 FP8 linears. Strictly pruned to (shape, M) entries
# measured >= 1.10x faster than DeepGEMM (cold-L2 CUDA graph replay on B300
# SXM6). Shapes/token counts where DeepGEMM wins (q_b_proj, merged [q_b; wq_b],
# M >= 8, and M=4 on o_proj / shared_gate_up) intentionally omit entries so
# they stay on DeepGEMM with zero regressions.
SM103_DEEPGEMM_SKINNY_FP8_PLANS: dict[tuple[int, int], SkinnyFp8Ue8m0GemmPlan] = {
    # Attention o_proj: (N=6144, K=16384) W8A8 UE8M0.
    # B300 cold-L2 vs DeepGEMM: 27.74 vs 36.3 us (1.31x @ M=1),
    # 31.58 vs 36.3 us (1.15x @ M=2). M >= 4 stays on DeepGEMM.
    (6144, 16384): {
        1: C(1, 128, 2, 16384),
        2: C(2, 128, 2, 16384),
    },
    # Attention fused_qkv_a_proj (128-padded): (N=2688, K=6144) W8A16 UE8M0.
    # B300 cold-L2 vs QuantFP8+DeepGEMM: 1.63-1.73x @ M=1, 1.32-1.46x @ M=2,
    # 1.14-1.16x @ M=4.
    (2688, 6144): {
        1: C(1, 128, 2, 6144),
        2: C(2, 128, 2, 6144),
        4: C(4, 128, 2, 6144),
    },
    # Attention fused_qkv_a_proj (unpadded 2048+512+64): (N=2624, K=6144) W8A16.
    (2624, 6144): {
        1: C(1, 128, 2, 6144),
        2: C(2, 128, 2, 6144),
        4: C(4, 128, 2, 6144),
    },
    # Indexer wq_b standalone: (N=4096, K=2048) (merged [q_b; wq_b] uses DeepGEMM).
    (4096, 2048): {
        1: C(1, 64, 2, 2048),
        2: C(2, 128, 2, 2048),
    },
    # Shared-expert gate_up_proj: (N=4096, K=6144) W8A16 UE8M0.
    # B300 cold-L2 vs QuantFP8+DeepGEMM: 14.18 vs 21.7 us (1.53x @ M=1),
    # 17.54 vs 21.7 us (1.23x @ M=2). M >= 4 stays on DeepGEMM.
    (4096, 6144): {
        1: C(1, 128, 2, 6144),
        2: C(2, 128, 2, 6144),
    },
    # Shared-expert down_proj: (N=6144, K=2048) W8A16 UE8M0.
    # B300 cold-L2 vs QuantFP8+DeepGEMM: 12.42 vs 16.3-17.6 us (1.34x @ M=1),
    # 13.60 us (1.20x @ M=2), 16.10 us (1.10x @ M=4).
    (6144, 2048): {
        1: C(1, 64, 2, 2048),
        2: C(2, 128, 2, 2048),
        4: C(4, 128, 2, 2048),
    },
}

DEEPGEMM_SKINNY_FP8_PLANS_BY_CAPABILITY: dict[
    tuple[int, int] | None, dict[tuple[int, int], SkinnyFp8Ue8m0GemmPlan]
] = {
    (10, 0): SM103_DEEPGEMM_SKINNY_FP8_PLANS,
    (10, 3): SM103_DEEPGEMM_SKINNY_FP8_PLANS,
}


@functools.cache
def get_deepgemm_skinny_fp8_plan(n: int, k: int) -> SkinnyFp8Ue8m0GemmPlan | None:
    """Return the small-M DeepGEMM UE8M0 skinny plan for an ``(N, K)`` weight."""
    from vllm.model_executor.kernels.linear.cute_dsl.skinny_fp8_ue8m0_gemm import (
        shape_dynamic_skinny_fp8_ue8m0_gemm,
    )

    plans = DEEPGEMM_SKINNY_FP8_PLANS_BY_CAPABILITY.get(
        current_platform.get_device_capability()
    )
    if plans is None or not shape_dynamic_skinny_fp8_ue8m0_gemm.is_available():
        return None
    return plans.get((n, k))
