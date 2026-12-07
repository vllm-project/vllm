# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""MiniMax-M3's fused GEMM + reduce-scatter kernel.

Registers the GemmRsAr backend with the model's measured dispatch
threshold; importing this module installs the kernel on `MMRSFactory`.
"""

from vllm.config import VllmConfig
from vllm.model_executor.kernels.linear.mmrs import (
    GemmRsArMMRSKernel,
    MMRSFactory,
)
from vllm.model_executor.layers.linear import RowParallelLinear

# Smallest batch whose o_proj/down_proj runs the fused GEMM-RS kernel. Below
# it, the GEMM followed by sp_reduce_scatter is as fast (TP4 GB300, see
# benchmarks/kernels/benchmark_gemm_rs_ar.py --model minimax_m3).
_GEMM_RS_MIN_TOKENS = 1024


class MiniMaxM3GemmRsArMMRSKernel(GemmRsArMMRSKernel):
    """GEMM-RS with MiniMax-M3's measured dispatch threshold.

    When the scheduler can never batch `_GEMM_RS_MIN_TOKENS` tokens, the
    kernel is unavailable and no collective workspace is initialized.
    """

    def __init__(self) -> None:
        super().__init__(min_tokens=_GEMM_RS_MIN_TOKENS)

    @classmethod
    def can_implement(
        cls, layer: RowParallelLinear, vllm_config: VllmConfig
    ) -> bool:
        return super().can_implement(layer, vllm_config) and (
            vllm_config.scheduler_config.max_num_batched_tokens
            >= _GEMM_RS_MIN_TOKENS
        )


MMRSFactory.register(
    MiniMaxM3GemmRsArMMRSKernel, model_types={"minimax_m3_text"}
)
