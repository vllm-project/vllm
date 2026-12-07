# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The SoloSpec draft model of a Nemotron-H target.

The draft pass runs the target's own decoder layers over the draft block,
with a trained LoRA adapter added to some of their linear layers
(`vllm/v1/worker/gpu/spec_decode/solospec/lora.py`).
"""

import torch
import torch.nn as nn

from vllm.utils.torch_utils import _encode_layer_name
from vllm.v1.worker.gpu.spec_decode.solospec.lora import (
    LoRAFactors,
    LoRALinear,
    SoloSpecLoRA,
)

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


def _pre_norm(
    norm: nn.Module, hidden_states: torch.Tensor, residual: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """The input norm of a decoder layer and the new residual, as the target's
    decoder layers compute them."""
    if residual is None:
        return norm(hidden_states), hidden_states
    return norm(hidden_states, residual)


class _MambaDraftLayer(nn.Module):
    """The draft forward of a Mamba decoder layer: `MambaMixer2.forward` with
    the adapter's update on `in_proj` and `out_proj`."""

    def __init__(
        self, layer: nn.Module, factors: dict[str, list[LoRAFactors]], prefix: str
    ) -> None:
        super().__init__()
        mixer = layer.mixer
        self.norm = layer.norm
        self.in_proj = LoRALinear(mixer.in_proj, factors.get(f"{prefix}.in_proj", []))
        self.gated_norm = mixer.norm
        self.out_proj = LoRALinear(
            mixer.out_proj, factors.get(f"{prefix}.out_proj", [])
        )
        self.layer_name = mixer.prefix
        self.gate_size = mixer.tped_intermediate_size
        self.ssm_size = mixer.num_heads // mixer.tp_size * mixer.head_dim

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The layer's output and residual over the draft block. The conv and
        SSM step is the mixer's own `conv_ssm_forward`."""
        hidden_states, residual = _pre_norm(self.norm, hidden_states, residual)
        projected_states = self.in_proj(hidden_states)
        output = torch.empty(
            hidden_states.shape[0],
            self.ssm_size,
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        torch.ops.vllm.mamba_mixer2(
            projected_states, output, _encode_layer_name(self.layer_name)
        )
        hidden_states = self.gated_norm(output, projected_states[:, : self.gate_size])
        return self.out_proj(hidden_states), residual


class _AttentionDraftLayer(nn.Module):
    """The draft forward of an attention decoder layer:
    `NemotronHAttention.forward` with the adapter's update on `qkv_proj` and
    `o_proj`."""

    def __init__(
        self, layer: nn.Module, factors: dict[str, list[LoRAFactors]], prefix: str
    ) -> None:
        super().__init__()
        mixer = layer.mixer
        self.norm = layer.norm
        self.qkv_proj = LoRALinear(
            mixer.qkv_proj, factors.get(f"{prefix}.qkv_proj", [])
        )
        self.attn = mixer.attn
        self.o_proj = LoRALinear(mixer.o_proj, factors.get(f"{prefix}.o_proj", []))
        self.qkv_sizes = [mixer.q_size, mixer.kv_size, mixer.kv_size]

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The layer's output and residual over the draft block."""
        hidden_states, residual = _pre_norm(self.norm, hidden_states, residual)
        q, k, v = self.qkv_proj(hidden_states).split(self.qkv_sizes, dim=-1)
        return self.o_proj(self.attn(q, k, v)), residual


_DRAFT_LAYERS = {"M": _MambaDraftLayer, "*": _AttentionDraftLayer}


class NemotronHDraftModel(nn.Module):
    """The target's decoder over a draft block, without the skipped layers,
    with the adapter's update on the linear layers that it targets. Mamba and
    attention layers run their draft forward; MoE and MLP layers run as they
    are. The adapter's factors are non-persistent buffers of this module; the
    target's modules are submodules of it, unchanged."""

    def __init__(
        self, language_model: nn.Module, lora: SoloSpecLoRA, kept_layers: list[int]
    ) -> None:
        super().__init__()
        model = language_model.model
        pattern = language_model.config.hybrid_override_pattern
        layers = []
        for i in kept_layers:
            draft_layer = _DRAFT_LAYERS.get(pattern[i])
            layer = model.layers[i]
            if draft_layer is not None:
                layer = draft_layer(layer, lora.factors, f"model.layers.{i}.mixer")
            layers.append(layer)
        self.layers = nn.ModuleList(layers)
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
