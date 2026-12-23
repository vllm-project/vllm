# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The MTP draft's executor: `Mistral5MTPModel.forward` of a draft step."""

from typing import TYPE_CHECKING

import torch
from torch import nn

from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.logger import init_logger

from ..policy import Stages
from ..stages import Read, Step
from .decode import captured_step

if TYPE_CHECKING:
    from ...mtp import Mistral5MTP
    from .. import DecodeConfig

logger = init_logger(__name__)


def draft_modules(draft: "Mistral5MTP") -> dict[str, list[nn.Module]]:
    (layer,) = draft.model.layers.values()
    return {"attention": [layer.self_attn], "moe": [layer.mlp]}


class SpecializedDraft:
    stage_names = ("attention", "moe")

    def __init__(
        self, draft: "Mistral5MTP", config: "DecodeConfig", stages: Stages
    ) -> None:
        self.model = draft.model
        (self.layer,) = draft.model.layers.values()
        self.query_lens = (config.q, 1)  # the prefill's, then the later steps'
        self.stages = stages
        self.rows = {n * q for n in config.requests for q in self.query_lens}

    def plan(self, positions: torch.Tensor) -> Step | None:
        """The step to `run`, or None for the stock forward."""
        rows = positions.shape[-1]
        if rows not in self.rows:
            return None
        step = captured_step(rows, self.query_lens)
        if step is not None:
            logger.debug_once("Specialized decode captures %d draft rows.", rows)
        return step

    def run(
        self,
        step: Step,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None,
    ) -> torch.Tensor:
        attention, moe = (
            self.stages.select(name, step.rows) for name in self.stage_names
        )
        model, layer, mlp = self.model, self.layer, self.layer.mlp

        def read(normed: torch.Tensor) -> Read:
            return Read(normed, normed)

        residual = model.project_inputs(input_ids, hidden_states, inputs_embeds)
        mixer = read(layer.input_layernorm(residual))
        # The shortcut reads the block input, as the target's blocks do.
        if layer.has_shortcut:
            started = moe.start(mlp, read(mlp.shortcut_norm(residual)))
        x = tensor_model_parallel_all_reduce(attention(step, layer.self_attn, mixer))
        x, residual = layer.post_attention_layernorm(x, residual)
        ffn = read(x)
        if not layer.has_shortcut:
            started = moe.start(mlp, ffn)
        shared, routed = moe(mlp, ffn, started)
        x = routed + tensor_model_parallel_all_reduce(shared)
        return model.norm(x, residual)[0]
