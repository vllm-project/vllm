# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The SoloSpec draft pass of a Nemotron-H target.

The generic speculator (`vllm.v1.worker.gpu.spec_decode.solospec`) drafts with
the target's own forward. A Nemotron-H adapter can be trained without some
decoder blocks (`skip_layers`), so the draft forward here runs the target's
decoder blocks in order and leaves those out.
"""

import torch
import torch.nn as nn

from vllm.v1.worker.gpu.spec_decode.solospec.speculator import SoloSpecSpeculator


class NemotronHDraftModel(nn.Module):
    """The target's decoder over a draft block, without the skipped blocks.
    Called like the target: `input_ids` (None), `positions`, `inputs_embeds`."""

    def __init__(self, language_model: nn.Module, kept_layers: list[int]) -> None:
        super().__init__()
        self.model = language_model.model
        self.kept_layers = kept_layers

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor,
    ) -> torch.Tensor:
        layers = self.model.layers
        hidden_states = inputs_embeds
        residual = None
        for i in self.kept_layers:
            hidden_states, residual = layers[i](
                positions=positions, hidden_states=hidden_states, residual=residual
            )
        hidden_states, _ = self.model.norm_f(hidden_states, residual)
        return hidden_states


def kept_layers(num_layers: int, skip_layers: list[str]) -> list[int]:
    """The indices of the decoder blocks that the draft pass runs. A skipped
    block is named by its module name in the language model,
    `model.layers.<index>`."""
    names = {f"model.layers.{i}": i for i in range(num_layers)}
    unknown = [name for name in skip_layers if name not in names]
    if unknown:
        raise ValueError(
            f"SoloSpec skip_layers: {unknown} are not decoder blocks of the "
            f"target (model.layers.0 to model.layers.{num_layers - 1})."
        )
    skipped = {names[name] for name in skip_layers}
    return [i for i in range(num_layers) if i not in skipped]


class NemotronHSoloSpecSpeculator(SoloSpecSpeculator):
    """SoloSpec with the draft forward of a Nemotron-H target."""

    def build_draft_model(
        self, target_model: nn.Module, language_model: nn.Module
    ) -> nn.Module:
        layers = kept_layers(len(language_model.model.layers), self.options.skip_layers)
        return NemotronHDraftModel(language_model, layers)
