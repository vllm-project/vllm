# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Building blocks shared by River-1's sublayers."""

import torch
import torch.nn.functional as F
from torch import nn

from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.models.inkling.nvidia.sconv_swa_attn import InklingConvState
from vllm.models.inkling.nvidia.short_conv import InklingShortConv
from vllm.transformers_utils.configs.river1 import River1Config


class River1GatedNorm(nn.Module):
    """RMSNorm scaled by a low-rank sigmoid gate of its own output."""

    def __init__(
        self,
        config: River1Config,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> None:
        super().__init__()
        self.norm = RMSNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.w_down = ReplicatedLinear(
            config.hidden_size,
            config.gated_norm_rank,
            bias=False,
            quant_config=quant_config,
            return_bias=False,
            prefix=f"{prefix}.w_down",
        )
        self.w_up = ReplicatedLinear(
            config.gated_norm_rank,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            return_bias=False,
            prefix=f"{prefix}.w_up",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x)
        return x * torch.sigmoid(self.w_up(F.silu(self.w_down(x))))


class River1ShortConv(InklingShortConv):
    """Causal depthwise conv without a residual; one checkpoint tensor per lag."""

    def __init__(
        self, dim: int, kernel_size: int, owner: InklingConvState, stream_idx: int
    ) -> None:
        super().__init__(dim, kernel_size, owner, stream_idx, use_residual=False)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor) -> None:
        # The kernel reads taps oldest first, so lag 0 is the last one.
        lag = loaded_weight.shard_id
        super().weight_loader(param[:, 0, self.kernel_size - 1 - lag], loaded_weight)
