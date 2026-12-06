# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""What a target model provides for the SoloSpec draft pass."""

from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import torch.nn as nn

if TYPE_CHECKING:
    from .config import SoloSpecSettings


@runtime_checkable
class SoloSpecDraft(Protocol):
    """The draft pass of a target model, built once after its weights load."""

    model: nn.Module
    """Runs a draft block: `forward(input_ids=None, positions, inputs_embeds)`
    returns the final-norm hidden states of its rows. It runs the target's own
    layers with the adapter applied, without the skipped blocks."""

    def read_only_metadata(self, attn_metadata: dict[str, Any]) -> dict[str, Any]:
        """The draft block's attention metadata, by layer name, with each
        recurrent layer's metadata replaced by one for a *read-only pass*: the
        layer starts each request from its committed state and stores none.
        Returns tensors at fixed addresses, so that a CUDA graph can replay
        it."""
        ...


@runtime_checkable
class SupportsSoloSpec(Protocol):
    """A target model that can run the SoloSpec draft pass. It builds its
    layers for the draft pass when the speculative method is SoloSpec."""

    def build_solospec_draft(
        self, adapter_dir: str, settings: "SoloSpecSettings"
    ) -> SoloSpecDraft:
        """The draft pass with the PEFT adapter in `adapter_dir` and the
        settings of its folder."""
        ...
