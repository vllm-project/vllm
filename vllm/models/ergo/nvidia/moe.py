# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.model_executor.layers.fused_moe.experts.deep_gemm_moe import (
    DeepGemmExperts,
)
from vllm.model_executor.layers.fused_moe.experts.marlin_moe import MarlinExperts
from vllm.model_executor.layers.fused_moe.experts.trtllm_mxfp4_moe import (
    TrtLlmMxfp4ExpertsModularBase,
)
from vllm.model_executor.layers.fused_moe.modular_kernel import FusedMoEExperts

from ..common.moe import ErgoMoE as _ErgoMoE


class ErgoMoE(_ErgoMoE):
    def _supports_experts(self, experts: FusedMoEExperts) -> bool:
        return isinstance(
            experts,
            (DeepGemmExperts, MarlinExperts, TrtLlmMxfp4ExpertsModularBase),
        ) or super()._supports_experts(experts)
