# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The SoloSpec draft model of a Nemotron-H target.

The draft pass runs the target's own decoder layers over the draft block,
with a trained LoRA adapter added to some of their linear layers
(`vllm/v1/worker/gpu/spec_decode/solospec/lora.py`).
"""

import torch
import torch.nn as nn

from vllm.v1.worker.gpu.spec_decode.solospec.lora import SoloSpecLoRA, with_lora

# The linear layers that an adapter can update, by decoder layer type
# (the letters of `hybrid_override_pattern`): Mamba and attention.
_TARGETS = {"M": ("in_proj", "out_proj"), "*": ("q_proj", "k_proj", "v_proj", "o_proj")}


def adapter_targets(pattern: str) -> set[str]:
    """The modules of a target with this `hybrid_override_pattern` that the
    draft model can adapt."""
    return {
        f"model.layers.{i}.mixer.{name}"
        for i, layer_type in enumerate(pattern)
        for name in _TARGETS.get(layer_type, ())
    }


class NemotronHDraftModel(nn.Module):
    """The target's decoder over a draft block, without the skipped layers,
    with the adapter's update on the linear layers that it targets. Each layer
    runs the target layer's own forward; a layer with adapted linear layers is
    a copy of it (`with_lora`). The adapter's factors are non-persistent
    buffers of this module; the target's modules stay unchanged."""

    def __init__(
        self, language_model: nn.Module, lora: SoloSpecLoRA, kept_layers: list[int]
    ) -> None:
        super().__init__()
        model = language_model.model
        self.layers = nn.ModuleList(
            with_lora(model.layers[i], f"model.layers.{i}", lora.factors)
            for i in kept_layers
        )
        self.norm_f = model.norm_f

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor,
    ) -> torch.Tensor:
        """The final-norm hidden states of the block rows. The rows come as
        `inputs_embeds`; `input_ids` is unused."""
        hidden_states, residual = inputs_embeds, None
        for layer in self.layers:
            hidden_states, residual = layer(
                positions=positions, hidden_states=hidden_states, residual=residual
            )
        hidden_states, _ = self.norm_f(hidden_states, residual)
        return hidden_states


def kept_layers(num_layers: int, skip_layers: list[str]) -> list[int]:
    """The indices of the decoder layers that the draft pass runs, at least
    one. A skipped layer is named by its module name in the language model,
    `model.layers.<index>`."""
    names = {f"model.layers.{i}": i for i in range(num_layers)}
    unknown = [name for name in skip_layers if name not in names]
    if unknown:
        raise ValueError(
            f"SoloSpec skip_layers: {unknown} are not decoder layers of the "
            f"target (model.layers.0 to model.layers.{num_layers - 1})."
        )
    skipped = {names[name] for name in skip_layers}
    kept = [i for i in range(num_layers) if i not in skipped]
    if not kept:
        raise ValueError("SoloSpec skip_layers leaves out every decoder layer.")
    return kept
