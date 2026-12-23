# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM's generic experts with Nemotron Shortcut's clamped ReLU²."""

import torch

from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
from vllm.models.nemotron_shortcut.nvidia.mlp import soft_clamp
from vllm.models.nemotron_shortcut.nvidia.moe.config import activation_clamp


class ClampedRelu2Mixin:
    """`relu2(c * tanh(x / c))`, rounded like the reference experts kernel."""

    moe_config: FusedMoEConfig

    def activation(
        self,
        activation: MoEActivation,
        output: torch.Tensor,
        input: torch.Tensor,
        **kwargs,
    ) -> None:
        assert activation == MoEActivation.RELU2_NO_MUL
        clamp = activation_clamp(self.moe_config)
        output.copy_(torch.relu(soft_clamp(input, clamp).float()).square())


class NemotronShortcutFusedTritonExperts(ClampedRelu2Mixin, TritonExperts):
    pass
