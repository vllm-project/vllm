# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The SoloSpec draft model of a Nemotron-H target.

The draft pass runs the target's own decoder layers over the draft block,
with a trained LoRA adapter added to some of their linear layers
(`vllm/v1/worker/gpu/spec_decode/solospec/lora.py`). Where the GPU and the
layer allow, a Mamba layer runs its conv, SSM and gated norm in one fused
kernel, and with shared routing a MoE layer runs its draft experts
(`solospec_moe.py`).
"""

import copy
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from vllm.config import VllmConfig
from vllm.model_executor.layers.mamba.mamba_mixer2 import MambaMixer2
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.spec_decode.solospec.lora import SoloSpecLoRA, with_lora

from .solospec_moe import SharedRoutingMoE, shared_routing_moe

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.spec_decode.solospec.routing import SharedRouting

    from ..nvidia.solospec_fused_moe import FusedMoEDraft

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


class _FusedMambaMixer(nn.Module):
    """`MambaMixer2.forward` of a draft layer whose conv, SSM and gated norm
    run in one kernel (`fused_core`, the name of a `FusedMambaCore`)."""

    def __init__(self, mixer: nn.Module, fused_core: str) -> None:
        super().__init__()
        self.in_proj = mixer.in_proj
        self.out_proj = mixer.out_proj
        self.fused_core = fused_core
        self.ssm_size = mixer.num_heads // mixer.tp_size * mixer.head_dim

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        projected_states, _ = self.in_proj(hidden_states)
        output = torch.empty(
            hidden_states.shape[0],
            self.ssm_size,
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        torch.ops.vllm.solospec_nemotron_h_fused_mamba(
            projected_states, output, self.fused_core
        )
        output, _ = self.out_proj(output)
        return output


class _MoEDraftMixer(nn.Module):
    """`NemotronHMoE.forward` of a draft layer with shared routing: the
    experts of each draft block come from `SharedRoutingMoE`."""

    def __init__(self, mixer: nn.Module, moe: SharedRoutingMoE) -> None:
        super().__init__()
        self.gate = mixer.gate
        self.fc1_latent_proj = mixer.fc1_latent_proj
        self.fc2_latent_proj = mixer.fc2_latent_proj
        self.routed_scaling_factor = mixer.experts.routed_scaling_factor
        self.moe_name = moe.name
        self.top_k = moe.top_k
        self.fused = moe.fused is not None

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """The routed scale, the latent projections and the sum are those of
        `MoERunner.forward`, outside the custom op."""
        router_logits, _ = self.gate(hidden_states)
        routed_input = hidden_states
        if self.fc1_latent_proj is not None:
            routed_input, _ = self.fc1_latent_proj(hidden_states)
        shared, routed = torch.ops.vllm.solospec_nemotron_h_draft_moe(
            hidden_states, routed_input, router_logits, self.moe_name
        )
        routed = routed * self.routed_scaling_factor
        if self.fc2_latent_proj is not None:
            routed, _ = self.fc2_latent_proj(routed)
        return shared + routed


def _with_mixer(layer: nn.Module, mixer: nn.Module) -> nn.Module:
    """A shallow copy of a decoder layer that runs `mixer`, as `with_lora`
    makes them; the layer stays unchanged."""
    draft_layer = copy.copy(layer)
    draft_layer._modules = {**layer._modules, "mixer": mixer}
    return draft_layer


def _fused_mamba_core(mixer: MambaMixer2, vllm_config: VllmConfig) -> str | None:
    """The name of the fused draft kernel of this mixer on an NVIDIA GPU, or
    None if it has none (`nvidia/solospec_fused_mamba.py`)."""
    if not current_platform.is_cuda():
        return None
    from ..nvidia.solospec_fused_mamba import fused_mamba_core

    return fused_mamba_core(mixer, vllm_config)


def _fused_moe_draft(vllm_config: VllmConfig) -> "FusedMoEDraft | None":
    """The fused draft kernels of MoE layers with shared routing on an NVIDIA
    GPU (`nvidia/solospec_fused_moe.py`)."""
    if not current_platform.is_cuda():
        return None
    from ..nvidia.solospec_fused_moe import FusedMoEDraft

    return FusedMoEDraft(
        1 + vllm_config.num_speculative_tokens,
        vllm_config.scheduler_config.max_num_seqs,
    )


class NemotronHDraftModel(nn.Module):
    """The target's decoder over a draft block, without the skipped layers,
    with the adapter's update on the linear layers that it targets. Each layer
    runs the target layer's own forward; a layer with adapted linear layers is
    a copy of it (`with_lora`). A Mamba layer with a fused kernel and, with
    shared routing (`routing`), a MoE layer run a draft mixer in a copy of the
    layer. The adapter's factors are non-persistent buffers of this module, or
    with `nvfp4` NVFP4 parameters; the target's modules stay unchanged."""

    def __init__(
        self,
        language_model: nn.Module,
        lora: SoloSpecLoRA,
        kept_layers: list[int],
        routing: "SharedRouting | None" = None,
        nvfp4: bool = False,
    ) -> None:
        super().__init__()
        model = language_model.model
        pattern = language_model.config.hybrid_override_pattern
        vllm_config = language_model.vllm_config
        fused_moe = None if routing is None else _fused_moe_draft(vllm_config)
        layers = []
        for i in kept_layers:
            target_mixer = model.layers[i].mixer
            layer = with_lora(model.layers[i], f"model.layers.{i}", lora.factors, nvfp4)
            if pattern[i] == "M":
                fused_core = _fused_mamba_core(target_mixer, vllm_config)
                if fused_core is not None:
                    mixer = _FusedMambaMixer(layer.mixer, fused_core)
                    layer = _with_mixer(layer, mixer)
            elif pattern[i] == "E" and routing is not None:
                moe = shared_routing_moe(target_mixer, routing, vllm_config, fused_moe)
                if moe is not None:
                    layer = _with_mixer(layer, _MoEDraftMixer(target_mixer, moe))
            layers.append(layer)
        self.layers = nn.ModuleList(layers)
        self.norm_f = model.norm_f
        self.nvfp4 = nvfp4

    def describe(self) -> str:
        """What the draft pass runs, for the log."""
        mixers = [layer.mixer for layer in self.layers]
        moe = [mixer for mixer in mixers if isinstance(mixer, _MoEDraftMixer)]
        routing = "per-token MoE routing"
        if moe:
            top_k = ", ".join(str(k) for k in sorted({mixer.top_k for mixer in moe}))
            routing = f"shared MoE routing (top-k {top_k}) in {len(moe)} MoE layers"
        fused_mamba = sum(isinstance(mixer, _FusedMambaMixer) for mixer in mixers)
        fused_moe = sum(mixer.fused for mixer in moe)
        return (
            f"{len(self.layers)} decoder layers; {routing}; fused Mamba kernel "
            f"in {fused_mamba} layers, fused MoE kernel in {fused_moe} layers; "
            f"adapter factors in {'NVFP4' if self.nvfp4 else 'the model dtype'}"
        )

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
