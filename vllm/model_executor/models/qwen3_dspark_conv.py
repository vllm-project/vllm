# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSpec drafter with DFlash2 convolutions and DSpark prediction heads."""

from collections.abc import Iterable

import torch
import torch.nn.functional as F
from torch import nn

from vllm.config import VllmConfig
from vllm.model_executor.layers.linear import StackedColumnParallelLinear
from vllm.model_executor.models.qwen3_dflash2 import DFlash2Qwen3DecoderLayer
from vllm.model_executor.models.qwen3_dspark import (
    Qwen3DSparkForCausalLM,
    Qwen3DSparkModel,
)
from vllm.v1.worker.gpu.spec_decode.dspark.conv_config import DSparkConvSpeculatorConfig


class MarkovHiddenMLP(nn.Module):
    """Residual added to the previous token's embedding for the Markov bias."""

    def __init__(self, hidden_size: int, rank: int, width: int) -> None:
        super().__init__()
        self.state: nn.Linear = nn.Linear(hidden_size, width, bias=False)
        self.token: nn.Linear = nn.Linear(rank, width, bias=False)
        self.out: nn.Linear = nn.Linear(width, rank, bias=False)

    def forward(self, hidden: torch.Tensor, embed: torch.Tensor) -> torch.Tensor:
        return self.out(F.silu(self.state(hidden) + self.token(embed)))


class Qwen3DSparkConvModel(Qwen3DSparkModel):
    decoder_layer_cls: type[DFlash2Qwen3DecoderLayer] = DFlash2Qwen3DecoderLayer

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        start_layer_id: int = 0,
        prefix: str = "",
    ) -> None:
        super().__init__(
            vllm_config=vllm_config, start_layer_id=start_layer_id, prefix=prefix
        )
        # DFlash2 includes a bonus query. With anchor sampling DSpark predicts
        # from the anchor itself, so the next request begins one row earlier.
        block_size = vllm_config.num_lookahead_tokens
        for layer in self.layers:
            assert isinstance(layer, DFlash2Qwen3DecoderLayer)
            layer.attention_conv.block_size = block_size
            layer.mlp_conv.block_size = block_size

        width = self.config.dflash_config.get("markov_hidden_mlp")
        self.markov_hidden_mlp: MarkovHiddenMLP | None = None
        if width:
            self.markov_hidden_mlp = MarkovHiddenMLP(
                self.config.hidden_size, self.config.markov_rank, width
            )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded = super().load_weights(weights)
        # DSpark shares the target embedding and uses its mask token row.
        # Its outer loader discards the parameter names, so check the
        # export here while the per-shard records are still available.
        missing = dict(self.named_parameters()).keys() - loaded
        missing -= {"embed_tokens.weight", "mask_embedding"}
        for name, module in self.named_modules():
            if isinstance(module, StackedColumnParallelLinear):
                missing.update(f"{name}.{part}" for part in module.pop_missing_shards())
        if missing:
            raise ValueError(f"Missing DSpec weights: {sorted(missing)}")
        return loaded


class Qwen3DSparkConvForCausalLM(Qwen3DSparkForCausalLM):
    speculator_config_class: type[DSparkConvSpeculatorConfig] = (
        DSparkConvSpeculatorConfig
    )
    model_cls: type[Qwen3DSparkConvModel] = Qwen3DSparkConvModel
