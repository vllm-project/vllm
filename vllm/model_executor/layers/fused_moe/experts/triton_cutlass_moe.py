# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


import torch

import vllm.envs as envs
import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.experts.cutlass_moe import CutlassExpertsFp8
from vllm.model_executor.layers.fused_moe.experts.fallback import FallbackExperts
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
from vllm.platforms import current_platform

# On SM100, batches of at most this many tokens use the Triton experts.
_SM100_TRITON_MAX_M = 32


def _triton_max_tokens(capability: int) -> int:
    """Largest batch, in tokens, that runs on Triton rather than CUTLASS."""
    if envs.VLLM_TRITON_OR_CUTLASS_MOE_MAX_TRITON_TOKENS is not None:
        return envs.VLLM_TRITON_OR_CUTLASS_MOE_MAX_TRITON_TOKENS
    # The SM12x MoE GEMMs stay bandwidth-bound past decode sizes, where Triton
    # is faster. On RTX 5090 the crossover is 384-1024 tokens depending on the
    # shape and on whether Triton has a tuned config; DGX Spark (SM121) has
    # much less memory bandwidth and crosses over later.
    if capability == 121:
        return 8192
    if capability // 10 == 12:
        return 512
    if capability >= 100:
        return _SM100_TRITON_MAX_M
    return 0


class TritonOrCutlassExperts(FallbackExperts):
    """Cutlass with fallback to Triton for low latency shapes on SM100/SM120."""

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
    ):
        capability = current_platform.get_device_capability()
        self.triton_max_tokens = _triton_max_tokens(
            capability.to_int() if capability is not None else 0
        )
        super().__init__(
            experts=CutlassExpertsFp8(moe_config, quant_config),
            fallback_experts=TritonExperts(moe_config, quant_config),
        )

    def _use_triton(self, num_tokens: int) -> bool:
        return self.triton_max_tokens > 0 and num_tokens <= self.triton_max_tokens

    @staticmethod
    def get_clses() -> tuple[
        type[mk.FusedMoEExpertsModular],
        type[mk.FusedMoEExpertsModular],
    ]:
        return (CutlassExpertsFp8, TritonExperts)

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        if self._use_triton(M):
            return self.fallback_experts.workspace_shapes(
                M,
                N,
                K,
                topk,
                global_num_experts,
                local_num_experts,
                expert_tokens_meta,
                activation,
            )
        else:
            return self.experts.workspace_shapes(
                M,
                N,
                K,
                topk,
                global_num_experts,
                local_num_experts,
                expert_tokens_meta,
                activation,
            )

    def _select_experts_impl(
        self,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
    ) -> mk.FusedMoEExpertsModular:
        if self._use_triton(hidden_states.shape[0]):
            return self.fallback_experts
        else:
            return self.experts
