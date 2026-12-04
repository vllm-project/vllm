# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The SoloSpec draft model of a Nemotron-H target.

The draft pass runs the target's own decoder layers over the draft block,
with a trained LoRA adapter added to some of their linear layers. The draft
model calls the target's submodules and adds the adapter's low-rank product
itself, so the target's modules, forward and graphs stay unchanged.
"""

import os
from itertools import accumulate
from typing import TYPE_CHECKING, NamedTuple

import regex as re
import safetensors
import torch
import torch.nn as nn
import torch.nn.functional as F

from vllm.config import VllmConfig
from vllm.lora.peft_helper import PEFTHelper
from vllm.lora.utils import parse_fine_tuned_lora_name
from vllm.model_executor.layers.mamba.mamba_mixer2 import MambaMixer2
from vllm.platforms import current_platform
from vllm.utils.torch_utils import _encode_layer_name

from .solospec_moe import SharedRoutingMoE, shared_routing_moe

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.spec_decode.solospec.routing import SharedRouting

    from ..nvidia.solospec_fused_moe import FusedMoEDraft

# The linear layers that an adapter can update, by decoder layer type
# (the letters of `hybrid_override_pattern`): Mamba and attention.
_TARGETS = {"M": ("in_proj", "out_proj"), "*": ("q_proj", "k_proj", "v_proj", "o_proj")}
# The output slices of the target's `qkv_proj`, in order.
_QKV = ("q_proj", "k_proj", "v_proj")
_MODULE_NAME = re.compile(r"model\.layers\.(\d+)\.mixer\.(\w+)")


class LoRAFactors(NamedTuple):
    """The factors of one adapter module, and where its product goes."""

    lora_a: torch.Tensor
    """A, [rank, input size]."""
    lora_b: torch.Tensor
    """B with the adapter's scale, [output rows, rank]."""
    offset: int
    """The first output column of the target layer that B's rows update."""


class SoloSpecLoRA:
    """The SoloSpec adapter: a PEFT LoRA adapter for the Mamba `in_proj` and
    `out_proj` and the attention `q_proj`, `k_proj`, `v_proj` and `o_proj` of a
    Nemotron-H target. Each module maps onto a linear layer of the language
    model; q, k and v map onto slices of `qkv_proj`. The factors stay on the
    CPU in `dtype`, with the adapter's scale in B."""

    def __init__(
        self, adapter_path: str, language_model: nn.Module, dtype: torch.dtype
    ) -> None:
        peft = PEFTHelper.from_local_dir(adapter_path, max_position_embeddings=None)
        errors = peft._validate_features()
        if peft.bias != "none":
            errors.append("SoloSpec does not support an adapter bias.")
        if errors:
            raise ValueError(" ".join(errors))

        mapper = language_model.hf_to_vllm_mapper.get_rename_mapper()
        modules: dict[str, dict[bool, torch.Tensor]] = {}
        ranks_and_scales: dict[str, tuple[int, float]] = {}
        path = os.path.join(adapter_path, "adapter_model.safetensors")
        if not os.path.isfile(path):
            raise ValueError(
                f"SoloSpec reads the adapter's LoRA factors from {path}, which does "
                "not exist."
            )
        with safetensors.safe_open(path, framework="pt") as f:
            keys = list(f.keys())
            if other := sorted(
                key
                for key in keys
                if not key.endswith((".lora_A.weight", ".lora_B.weight"))
            ):
                raise ValueError(
                    "SoloSpec takes LoRA factors (lora_A and lora_B weights) only. "
                    f"The adapter in {adapter_path} also holds {len(other)} other "
                    f"tensors, for example {other[:3]}."
                )
            for key in keys:
                name, is_a = parse_fine_tuned_lora_name(key, mapper)
                modules.setdefault(name, {})[is_a] = f.get_tensor(key)
                # Rank and alpha patterns match the names before the mapping.
                peft_name, _ = parse_fine_tuned_lora_name(key)
                ranks_and_scales[name] = peft.get_rank_and_scaling(peft_name)

        pattern = language_model.config.hybrid_override_pattern
        unsupported = sorted(name for name in modules if not _is_target(name, pattern))
        if unsupported:
            raise ValueError(
                "SoloSpec applies an adapter to the in_proj and out_proj of Mamba "
                "layers and the q_proj, k_proj, v_proj and o_proj of attention "
                f"layers only. The adapter in {adapter_path} also targets "
                f"{unsupported}."
            )

        self.factors: dict[str, list[LoRAFactors]] = {}
        """The factors of each adapted linear layer, by its name in the
        language model, in the order of their output columns."""
        for name, tensors in sorted(modules.items()):
            if tensors.keys() != {True, False}:
                raise ValueError(f"The SoloSpec adapter's {name} lacks A or B.")
            lora_a, lora_b = tensors[True], tensors[False]
            rank, scale = ranks_and_scales[name]
            parent, leaf = name.rsplit(".", 1)
            layer_name = f"{parent}.qkv_proj" if leaf in _QKV else name
            layer = language_model.get_submodule(layer_name)
            if leaf in _QKV:
                index = _QKV.index(leaf)
                sizes = layer.output_partition_sizes
                offset, rows = sum(sizes[:index]), sizes[index]
            else:
                offset, rows = 0, layer.output_size_per_partition
            inputs = layer.input_size_per_partition
            if lora_a.shape != (rank, inputs) or lora_b.shape != (rows, rank):
                raise ValueError(
                    f"The SoloSpec adapter's {name} has A {tuple(lora_a.shape)} "
                    f"and B {tuple(lora_b.shape)}, but its rank is {rank} and the "
                    f"target's {name} maps {inputs} to {rows} features."
                )
            self.factors.setdefault(layer_name, []).append(
                LoRAFactors(
                    lora_a.to(dtype), (scale * lora_b.float()).to(dtype), offset
                )
            )
        for factors in self.factors.values():
            factors.sort(key=lambda factor: factor.offset)


def _is_target(name: str, pattern: str) -> bool:
    """Whether SoloSpec can apply an adapter module with this name: a linear
    layer in `_TARGETS` of a decoder layer of its type."""
    match = _MODULE_NAME.fullmatch(name)
    if match is None or int(match[1]) >= len(pattern):
        return False
    return match[2] in _TARGETS.get(pattern[int(match[1])], ())


class LoRALinear(nn.Module):
    """A linear layer of the target with the adapter's update: the layer's own
    product, plus (x Aᵀ) Bᵀ of each adapter module in the output columns that
    the module updates. The layer computes its product with its own weight and
    kernel, in its own format; the update reads the same plain input. The A of
    all modules are stacked, so x Aᵀ is one product."""

    def __init__(self, linear: nn.Module, factors: list[LoRAFactors]) -> None:
        super().__init__()
        self.linear = linear
        device = next(linear.parameters()).device
        lora_a = torch.cat([f.lora_a for f in factors]) if factors else None
        self.register_buffer(
            "lora_a", None if lora_a is None else lora_a.to(device), persistent=False
        )
        for i, factor in enumerate(factors):
            self.register_buffer(
                f"lora_b_{i}", factor.lora_b.to(device), persistent=False
            )
        ranks = [0, *accumulate(f.lora_a.shape[0] for f in factors)]
        # (first and last column of x Aᵀ, first output column) of each module.
        self.parts = tuple(
            (ranks[i], ranks[i + 1], f.offset) for i, f in enumerate(factors)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """The layer's output with the adapter's update added in place."""
        output, _ = self.linear(x)
        if self.lora_a is None:
            return output
        projected = F.linear(x, self.lora_a)
        for i, (start, end, offset) in enumerate(self.parts):
            lora_b = getattr(self, f"lora_b_{i}")
            output[:, offset : offset + lora_b.shape[0]].addmm_(
                projected[:, start:end], lora_b.t()
            )
        return output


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
    the adapter's update on `in_proj` and `out_proj`. With `fused_core` (the
    name of a `FusedMambaCore`), one kernel runs the conv, the SSM and the
    gated norm."""

    def __init__(
        self,
        layer: nn.Module,
        factors: dict[str, list[LoRAFactors]],
        prefix: str,
        fused_core: str | None = None,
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
        self.fused_core = fused_core
        self.gate_size = mixer.tped_intermediate_size
        self.ssm_size = mixer.num_heads // mixer.tp_size * mixer.head_dim

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The layer's output and residual over the draft block. The conv and
        SSM step is the mixer's own `conv_ssm_forward`, or the fused core."""
        hidden_states, residual = _pre_norm(self.norm, hidden_states, residual)
        projected_states = self.in_proj(hidden_states)
        output = torch.empty(
            hidden_states.shape[0],
            self.ssm_size,
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        if self.fused_core is not None:
            torch.ops.vllm.solospec_nemotron_h_fused_mamba(
                projected_states, output, self.fused_core
            )
            return self.out_proj(output), residual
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


class _MoEDraftLayer(nn.Module):
    """The draft forward of a MoE decoder layer with shared routing:
    `NemotronHMoE.forward` with the experts of each draft block from
    `SharedRoutingMoE`."""

    def __init__(self, layer: nn.Module, moe: SharedRoutingMoE) -> None:
        super().__init__()
        mixer = layer.mixer
        self.norm = layer.norm
        self.gate = mixer.gate
        self.fc1_latent_proj = mixer.fc1_latent_proj
        self.fc2_latent_proj = mixer.fc2_latent_proj
        self.routed_scaling_factor = mixer.experts.routed_scaling_factor
        self.moe_name = moe.name
        self.top_k = moe.top_k
        self.fused = moe.fused is not None

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The layer's output and residual over the draft blocks. The routed
        scale, the latent projections and the sum are those of
        `MoERunner.forward`, outside the custom op."""
        hidden_states, residual = _pre_norm(self.norm, hidden_states, residual)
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
        return shared + routed, residual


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
    with the adapter's update on the linear layers that it targets. Mamba and
    attention layers run their draft forward. With shared routing (`routing`),
    MoE layers run theirs; otherwise MoE and MLP layers run as they are. Where
    the GPU and the layer allow, Mamba and MoE layers run fused draft kernels.
    The adapter's factors are non-persistent buffers of this module; the
    target's modules are submodules of it, unchanged."""

    def __init__(
        self,
        language_model: nn.Module,
        lora: SoloSpecLoRA,
        kept_layers: list[int],
        routing: "SharedRouting | None" = None,
    ) -> None:
        super().__init__()
        model = language_model.model
        pattern = language_model.config.hybrid_override_pattern
        vllm_config = language_model.vllm_config
        fused_moe = None if routing is None else _fused_moe_draft(vllm_config)
        layers = []
        for i in kept_layers:
            layer = model.layers[i]
            prefix = f"model.layers.{i}.mixer"
            if pattern[i] == "M":
                fused_core = _fused_mamba_core(layer.mixer, vllm_config)
                layer = _MambaDraftLayer(layer, lora.factors, prefix, fused_core)
            elif pattern[i] == "*":
                layer = _AttentionDraftLayer(layer, lora.factors, prefix)
            elif pattern[i] == "E" and routing is not None:
                moe = shared_routing_moe(layer.mixer, routing, vllm_config, fused_moe)
                if moe is not None:
                    layer = _MoEDraftLayer(layer, moe)
            layers.append(layer)
        self.layers = nn.ModuleList(layers)
        self.norm_f = model.norm_f

    def describe(self) -> str:
        """What the draft pass runs, for the log."""
        mamba = [layer for layer in self.layers if isinstance(layer, _MambaDraftLayer)]
        moe = [layer for layer in self.layers if isinstance(layer, _MoEDraftLayer)]
        routing = "per-token MoE routing"
        if moe:
            top_k = ", ".join(str(k) for k in sorted({layer.top_k for layer in moe}))
            routing = f"shared MoE routing (top-k {top_k}) in {len(moe)} MoE layers"
        fused_mamba = sum(layer.fused_core is not None for layer in mamba)
        fused_moe = sum(layer.fused for layer in moe)
        return (
            f"{len(self.layers)} decoder layers; {routing}; fused Mamba kernel "
            f"in {fused_mamba} layers, fused MoE kernel in {fused_moe} layers"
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
