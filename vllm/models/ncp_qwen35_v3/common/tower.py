# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compiled single-clock NCP tower (encoder, predictor, and decoder).

Purpose and Design
------------------
Each NCP tower is a stack of alternating GDN and MLA layers operating on one
clock, interleaved with per-layer Self-MUDD, optional Cross-MUDD over
predecessor banks, and optional per-layer concept injection, followed by a
final RMS norm on the residual stream. Only block-end layer outputs (every
``self_mudd_block_size``-th layer, plus any trailing final layer) are retained
for intra-tower Self-MUDD history and published to downstream towers.

Predecessor bank RMS scales are precomputed once per tower forward pass via
``ncp_source_scales`` and reused across all layers. ``ConceptInjection`` folds
its diagonal scale into its RMSNorm weight after loading. Three distinct
subclasses (``NCPEncoderTower``, ``NCPPredictorTower``, ``NCPDecoderTower``)
carry ``@support_torch_compile`` so vLLM compiles and caches separate graphs for
each tower's depth and cross-bank arity.

Public Classes
--------------
- ``ConceptInjection(config)``:
  - Interface: ``fold_absorbed() -> None`` folds ``final_diag`` into
    ``norm.weight``; ``forward(concept) -> torch.Tensor`` returns the per-layer
    ``[rows, hidden]`` concept delta.
- ``NCPLayer(config, vllm_config, index, tokens_per_state, prefix)``:
  - Interface: ``forward(streams, positions) -> torch.Tensor`` maps
    ``[4, rows, hidden]`` streams and ``[rows]`` positions to ``[rows, hidden]``.
- ``NCPTower(config, vllm_config, num_layers, tokens_per_state, num_cross_banks, injects_concept, self_routes, prefix)``:
  - Interface:
    - ``first_mla_layer_name() -> str``: Registered prefix of the tower's first
      MLA layer.
    - ``block_end_count(num_layers, block_size) -> int``: Number of block-end
      outputs published by a tower of ``num_layers``.
    - ``forward(hidden, positions, first_cross=None, second_cross=None, concept=None) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]``:
      Returns ``(final_hidden, block_end_outputs)``.
- ``NCPEncoderTower``, ``NCPPredictorTower``, ``NCPDecoderTower``:
  Compiled subclasses of ``NCPTower`` for the three model stages.

Usage
-----
::

    tower = NCPPredictorTower(
        config,
        vllm_config=vllm_config,
        num_layers=config.predictor_layers,
        tokens_per_state=config.concept_stride,
        num_cross_banks=1,
        injects_concept=False,
        self_routes=mudd.routes["predictor"],
        prefix="predictor",
    )
    hidden, ends = tower(pooled_input, concept_positions, encoder_bank)
"""

import torch
import torch.nn.functional as F
from torch import nn

from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    RowParallelLinear,
)

from ..nvidia.concept_mla import NCPConceptMLABackend
from ..nvidia.ops.route_kernels import norm_add_norm
from .attention import NCPMLAAttention
from .config import NCPQwen35V3Config
from .gdn import NCPGatedDeltaNet
from .mudd import CrossMuddRoute, ZeroCenteredNorm, bank_width, norm_and_add


class ConceptInjection(nn.Module):
    def __init__(self, config: NCPQwen35V3Config) -> None:
        super().__init__()
        self.norm = ZeroCenteredNorm(
            config.hidden_size, config.concept_route_epsilon
        )
        self.final_diag = nn.Parameter(torch.full((config.hidden_size,), 0.05))
        self._folded_weight: torch.Tensor | None = None

    def fold_absorbed(self) -> None:
        self._folded_weight = (
            self.norm.weight.data.float() * self.final_diag.data.float()
        ).to(self.norm.weight.dtype).contiguous()

    def scale_unit(self, unit_concept: torch.Tensor) -> torch.Tensor:
        if self._folded_weight is None:
            raise RuntimeError(
                "ConceptInjection weights have not been folded; "
                "call fold_absorbed() after loading weights"
            )
        return unit_concept * self._folded_weight

    def forward(self, concept: torch.Tensor) -> torch.Tensor:
        if self._folded_weight is None:
            raise RuntimeError(
                "ConceptInjection weights have not been folded; "
                "call fold_absorbed() after loading weights"
            )
        return F.rms_norm(
            concept,
            (self._folded_weight.numel(),),
            self._folded_weight,
            self.norm.eps,
        )


class NCPLayer(nn.Module):
    def __init__(
        self,
        config: NCPQwen35V3Config,
        vllm_config: VllmConfig,
        index: int,
        tokens_per_state: int,
        prefix: str,
    ) -> None:
        super().__init__()
        self.eps = config.layernorm_epsilon
        self.input_norm = ZeroCenteredNorm(config.hidden_size, self.eps)
        self.self_attn_output_norm = ZeroCenteredNorm(
            config.hidden_size, self.eps
        )
        self.post_norm = ZeroCenteredNorm(config.hidden_size, self.eps)
        self.mlp_output_norm = ZeroCenteredNorm(config.hidden_size, self.eps)

        self.is_mla = index % config.mla_period == config.mla_period - 1
        if self.is_mla:
            self.attention = NCPMLAAttention(
                config,
                prefix=f"{prefix}.attention",
                tokens_per_state=tokens_per_state,
                attn_backend=NCPConceptMLABackend,
            )
        else:
            self.attention = NCPGatedDeltaNet(
                config,
                vllm_config,
                prefix=f"{prefix}.attention",
                concept_clock=tokens_per_state > 1,
            )

        self.fc1 = MergedColumnParallelLinear(
            config.hidden_size,
            [config.intermediate_size] * 2,
            bias=False,
            return_bias=False,
            prefix=f"{prefix}.fc1",
        )
        self.activation = SiluAndMul()
        self.fc2 = RowParallelLinear(
            config.intermediate_size,
            config.hidden_size,
            bias=False,
            return_bias=False,
            prefix=f"{prefix}.fc2",
        )

    def forward(
        self,
        streams: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        normed = self.input_norm(streams[:3])
        if self.is_mla:
            attention = self.attention(normed, positions)
        else:
            attention = self.attention(normed)
        hidden, post_normed = norm_add_norm(
            attention,
            self.self_attn_output_norm.weight,
            streams[3],
            self.post_norm.weight,
            self.eps,
        )
        gate_up = self.fc1(post_normed)
        return norm_and_add(
            self.mlp_output_norm, self.fc2(self.activation(gate_up)), hidden
        )


class NCPTower(nn.Module):
    def __init__(
        self,
        config: NCPQwen35V3Config,
        vllm_config: VllmConfig,
        num_layers: int,
        tokens_per_state: int,
        num_cross_banks: int,
        injects_concept: bool,
        self_routes: nn.ModuleList,
        prefix: str,
    ) -> None:
        super().__init__()
        self.eps = config.layernorm_epsilon
        self.cross_eps = config.cross_mudd_epsilon
        self.block_size = config.self_mudd_block_size
        self.width = config.hidden_size
        self.prefix = prefix
        self.layers = nn.ModuleList(
            NCPLayer(
                config,
                vllm_config,
                index,
                tokens_per_state,
                prefix=f"{prefix}.layers.{index}",
            )
            for index in range(num_layers)
        )
        object.__setattr__(self, "self_routes", self_routes)
        self.cross_route_groups = nn.ModuleList(
            nn.ModuleList(
                CrossMuddRoute(config, width) for _ in range(num_layers)
            )
            for width in self._bank_widths(config, num_cross_banks)
        )
        self.concept_routes = (
            nn.ModuleList(ConceptInjection(config) for _ in range(num_layers))
            if injects_concept
            else None
        )
        self.final_norm = ZeroCenteredNorm(config.hidden_size, self.eps)

    @staticmethod
    def _bank_widths(
        config: NCPQwen35V3Config, num_cross_banks: int
    ) -> tuple[int, ...]:
        stated = (
            config.encoder_cross_num_sources,
            config.predictor_cross_num_sources,
        )
        depths = (config.encoder_layers, config.predictor_layers)
        widths = []
        for index in range(num_cross_banks):
            derived = bank_width(depths[index], config.cross_mudd_block_size)
            if stated[index] is not None and stated[index] != derived:
                raise ValueError(
                    f"bank {index} width is {derived} from depth "
                    f"{depths[index]}, but config states {stated[index]}"
                )
            widths.append(derived)
        return tuple(widths)

    @staticmethod
    def block_end_count(num_layers: int, block_size: int) -> int:
        ends = len(range(block_size - 1, num_layers, block_size))
        return ends + 1 if num_layers % block_size else ends

    def first_mla_layer_name(self) -> str:
        for layer in self.layers:
            if layer.is_mla:
                return layer.attention.prefix
        raise ValueError(f"{self.prefix} contains no MLA layer")

    def forward(
        self,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        first_cross: torch.Tensor | None = None,
        second_cross: torch.Tensor | None = None,
        concept: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        torch._check(hidden.shape[0] > 0)

        cross_banks = tuple(
            bank for bank in (first_cross, second_cross) if bank is not None
        )
        if len(cross_banks) != len(self.cross_route_groups):
            raise ValueError(
                f"{self.prefix} expects {len(self.cross_route_groups)} cross "
                f"banks, got {len(cross_banks)}"
            )
        cross_scales = tuple(
            torch.ops.vllm.ncp_source_scales(bank, self.cross_eps)
            for bank in cross_banks
        )
        unit_concept: torch.Tensor | None = None
        if self.concept_routes is not None:
            if concept is None:
                raise ValueError(
                    f"{self.prefix} injects a concept but received None"
                )
            unit_concept = F.rms_norm(
                concept,
                (self.width,),
                None,
                self.concept_routes[0].norm.eps,
            )
        last_cross = len(cross_banks) - 1
        streams = hidden.unsqueeze(0).expand(4, -1, -1)
        sources = [hidden]
        ends: list[torch.Tensor] = []
        for index, layer in enumerate(self.layers):
            raw = layer(streams, positions)
            streams = self.self_routes[index](
                torch.stack(sources + [raw], dim=0)
            )
            inject = (
                self.concept_routes[index].scale_unit(unit_concept)
                if unit_concept is not None
                else None
            )
            for bank_index, cross in enumerate(cross_banks):
                bias = inject if bank_index == last_cross else None
                streams = self.cross_route_groups[bank_index][index](
                    raw, cross, streams, cross_scales[bank_index], bias
                )
            if inject is not None and last_cross < 0:
                streams = streams + inject.unsqueeze(0)
            if index % self.block_size == self.block_size - 1:
                ends.append(raw)
                sources.append(raw)
        return self.final_norm(streams[3]), tuple(ends)


_COMPILED = support_torch_compile(
    dynamic_arg_dims={
        "hidden": 0,
        "positions": 0,
        "first_cross": 0,
        "second_cross": 0,
        "concept": 0,
    },
    use_aot_compile=False,
)


@_COMPILED
class NCPEncoderTower(NCPTower):
    """Text-clock encoder tower."""


@_COMPILED
class NCPPredictorTower(NCPTower):
    """Concept-clock predictor tower."""


@_COMPILED
class NCPDecoderTower(NCPTower):
    """Text-clock decoder tower with concept injection."""
