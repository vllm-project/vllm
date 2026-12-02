# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sequence-parallel hooks at MoE dispatch and combine boundaries."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from vllm.model_executor.layers.comm_hook import SPExecutionContext
from vllm.model_executor.layers.fused_moe.moe_output import UnfinalizedMoEOutput

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner


MoEDispatchResult = tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]
MoEExpertOutput = torch.Tensor | UnfinalizedMoEOutput
MoECombineResult = (
    torch.Tensor
    | UnfinalizedMoEOutput
    | tuple[torch.Tensor | None, MoEExpertOutput]
)


class MoESPHook:
    """Model-defined extensions around the existing MoE execution stages."""

    def pre_dispatch(
        self,
        runner: MoERunner,
        context: SPExecutionContext,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return hidden_states, router_logits

    def post_dispatch(
        self,
        runner: MoERunner,
        context: SPExecutionContext,
        dispatch_result: MoEDispatchResult,
    ) -> MoEDispatchResult:
        return dispatch_result

    def pre_combine(
        self,
        runner: MoERunner,
        context: SPExecutionContext,
        expert_output: MoEExpertOutput,
        shared_output: torch.Tensor | None,
    ) -> tuple[MoEExpertOutput, torch.Tensor | None]:
        return expert_output, shared_output

    def post_combine(
        self,
        runner: MoERunner,
        context: SPExecutionContext,
        output: MoECombineResult,
    ) -> MoECombineResult:
        return output
