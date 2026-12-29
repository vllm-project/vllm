# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import TYPE_CHECKING

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.experts.deep_gemm_moe import (
    DeepGemmExperts,
    _use_deep_gemm_for_shape,
    _valid_deep_gemm,
)
from vllm.model_executor.layers.fused_moe.experts.fallback import FallbackExperts
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
from vllm.utils.deep_gemm import (
    is_deep_gemm_e8m0_used,
)
from vllm.utils.import_utils import has_deep_gemm

if TYPE_CHECKING:
    pass


class TritonOrDeepGemmExperts(FallbackExperts):
    """DeepGemm with fallback to Triton for low latency shapes."""

    prepare_fp8_weights = staticmethod(DeepGemmExperts.prepare_fp8_weights)

    def __init__(self, moe_config: FusedMoEConfig, quant_config: FusedMoEQuantConfig):
        super().__init__(
            experts=DeepGemmExperts(moe_config, quant_config),
            fallback_experts=TritonExperts(moe_config, quant_config),
        )

    @property
    def eplb_tile_m_hint(self) -> int | None:
        if is_deep_gemm_e8m0_used():
            return self.experts.eplb_tile_m_hint
        if has_deep_gemm():
            cfg = self.moe_config
            align = self.experts.eplb_tile_m_hint
            # Only local dispatch bounds M by the scheduler budget. For mixed
            # workloads approximate with DeepGEMM's tile whenever it can run.
            local = (
                cfg.dp_size == cfg.pcp_size == cfg.sp_size == 1
                and cfg.elastic_ep_max_dp_size in (None, 1)
            )
            if align is not None and _use_deep_gemm_for_shape(
                cfg.max_num_tokens if local else align,
                cfg.intermediate_size_per_partition,
                cfg.hidden_dim,
            ):
                return align
        return self.fallback_experts.eplb_tile_m_hint

    @staticmethod
    def get_clses() -> tuple[
        type[mk.FusedMoEExpertsModular],
        type[mk.FusedMoEExpertsModular],
    ]:
        return (DeepGemmExperts, TritonExperts)

    @property
    def expects_unquantized_inputs(self) -> bool:
        # Only E8M0 guarantees that no shape falls back to Triton.
        return is_deep_gemm_e8m0_used() and self.experts.expects_unquantized_inputs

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
        # Match the w2 width used for dispatch. DeepGEMM sizes workspace13
        # in FP8 bytes, while the Triton fallback needs activation-dtype rows.
        if is_deep_gemm_e8m0_used() or _use_deep_gemm_for_shape(
            M, self.adjust_N_for_activation(N, activation), K
        ):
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
        else:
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

    def _select_experts_impl(
        self,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
    ) -> mk.FusedMoEExpertsModular:
        if is_deep_gemm_e8m0_used() or _valid_deep_gemm(hidden_states, w1, w2):
            return self.experts
        else:
            return self.fallback_experts
