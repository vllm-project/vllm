# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The SoloSpec draft pass of a Nemotron-H target.

The generic speculator (`vllm.v1.worker.gpu.spec_decode.solospec`) drafts with
the target's own forward. A Nemotron-H adapter can be trained without some
decoder blocks (`skip_layers`), so the draft forward here runs the target's
decoder blocks in order and leaves those out. A speculator subclass can run
some blocks with fused draft kernels (`nvidia/solospec.py`).
"""

from collections.abc import Mapping

import torch
import torch.nn as nn

from vllm.v1.worker.gpu.spec_decode.solospec.speculator import SoloSpecSpeculator


class NemotronHDraftModel(nn.Module):
    """The target's decoder over a draft block, without the skipped blocks.
    Called like the target: `input_ids` (None), `positions`, `inputs_embeds`.
    `blocks` gives a draft block for some decoder layers, by index; the other
    kept layers run themselves."""

    def __init__(
        self,
        language_model: nn.Module,
        kept_layers: list[int],
        blocks: Mapping[int, nn.Module] | None = None,
    ) -> None:
        super().__init__()
        self.model = language_model.model
        blocks = blocks or {}
        self.blocks = nn.ModuleList(
            [blocks.get(i, self.model.layers[i]) for i in kept_layers]
        )

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = inputs_embeds
        residual = None
        for block in self.blocks:
            hidden_states, residual = block(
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
        layers = language_model.model.layers
        kept = kept_layers(len(layers), self.options.skip_layers)
        blocks = self.draft_blocks({i: layers[i] for i in kept})
        return NemotronHDraftModel(language_model, kept, blocks)

    def draft_blocks(self, layers: dict[int, nn.Module]) -> dict[int, nn.Module]:
        """Draft blocks that replace some of these decoder layers (by index) in
        the draft forward. None here: every layer runs itself."""
        return {}
