# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The MTP draft's executor: `Mistral5MTPModel.forward` of a draft step."""

from typing import TYPE_CHECKING

import torch
from torch import nn

from vllm.logger import init_logger

from ..policy import Stages
from ..stages import DraftRead, Step, SublayerOutput
from .decode import captured_step

if TYPE_CHECKING:
    from ...mtp import Mistral5MTP
    from .. import DecodeConfig

logger = init_logger(__name__)


def draft_modules(draft: "Mistral5MTP") -> dict[str, list[nn.Module]]:
    (layer,) = draft.model.layers.values()
    return {
        "draft_input": [draft.model],
        "draft_boundary": [draft.model],
        "attention": [layer.self_attn],
        "moe": [layer.mlp],
    }


class SpecializedDraft:
    stage_names = ("draft_input", "draft_boundary", "attention", "moe")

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
            logger.info_once("Specialized decode captures %d draft rows.", rows)
        return step

    def run(
        self,
        step: Step,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None,
    ) -> torch.Tensor:
        draft_input, boundary, attention, moe = (
            self.stages.select(name, step.rows) for name in self.stage_names
        )
        model, layer = self.model, self.layer
        attn, mlp = layer.self_attn, layer.mlp
        input_reads = (DraftRead(layer.input_layernorm, attn.qkv_proj),)
        if layer.has_shortcut:
            input_reads += (DraftRead(mlp.shortcut_norm, mlp.routed_expert_down_proj),)
        ffn_read = DraftRead(
            layer.post_attention_layernorm,
            mlp.shared_experts.w1,
            store_normed=not layer.has_shortcut,
        )

        # The shortcut reads the block input, as the target's blocks do.
        partial = draft_input(model, input_ids, inputs_embeds, hidden_states)
        residual, (mixer, *shortcut) = boundary(
            model, SublayerOutput(partial), None, input_reads
        )
        if layer.has_shortcut:
            started = moe.start(mlp, shortcut[0])
        partial = attention(step, attn, mixer)
        residual, (ffn,) = boundary(
            model, SublayerOutput(partial), residual, (ffn_read,)
        )
        if not layer.has_shortcut:
            started = moe.start(mlp, ffn)
        output = moe(mlp, ffn, started)
        _, (read,) = boundary(model, output, residual, (DraftRead(model.norm),))
        return read.normed
