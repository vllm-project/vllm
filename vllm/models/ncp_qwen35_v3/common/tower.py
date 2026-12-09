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
``ncp_source_scales`` and reused across all layers, while intra-tower source
scales are emitted inline by ``norm_and_add_with_scale`` as each layer output is
written so ``SelfMuddRoute`` mixes retained source pointers directly with zero
``torch.stack`` copies. Per-layer MUDD routers pack their folded ``W1``, pruned
``W2``, and static logits across ``(self_route, *cross_routes)`` in
``fold_absorbed()`` so all routers of a layer execute together from a single
read of ``raw`` and omit dead output streams (stream 2 preceding MLA layers,
and streams 0..2 on the final tower layer).

Three distinct subclasses (``NCPEncoderTower``, ``NCPPredictorTower``,
``NCPDecoderTower``) carry ``@support_torch_compile`` so vLLM compiles and
caches separate graphs for each tower's depth and cross-bank arity.

Public Classes
--------------
- ``ConceptInjection(config)``:
  - Interface: ``fold_absorbed() -> None`` folds ``final_diag`` into
    ``norm.weight``; ``forward(concept) -> torch.Tensor`` returns the per-layer
    ``[rows, hidden]`` concept delta.
- ``NCPLayer(config, vllm_config, index, tokens_per_state, prefix)``:
  - Interface: ``forward(streams, positions) -> tuple[torch.Tensor, torch.Tensor]``
    maps active streams and ``[rows]`` positions to ``(raw, raw_scale)``.
- ``NCPTower(config, vllm_config, num_layers, tokens_per_state, num_cross_banks, injects_concept, self_routes, prefix)``:
  - Interface:
    - ``fold_absorbed() -> None``: Packs per-layer MUDD router tensors.
    - ``first_mla_layer_name() -> str``: Registered prefix of the tower's first
      MLA layer.
    - ``block_end_count(num_layers, block_size) -> int``: Number of block-end
      outputs published by a tower of ``num_layers``.
    - ``forward(hidden, positions, first_cross=None, second_cross=None, concept=None) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]``:
      Returns ``(final_hidden, block_end_outputs)``.
- ``NCPEncoderTower``, ``NCPPredictorTower``, ``NCPDecoderTower``:
  Compiled subclasses of ``NCPTower`` for the three model stages.
"""

from dataclasses import dataclass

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
from ..nvidia.ops import linear_kernels as _linear_kernels  # noqa: F401
from ..nvidia.ops.route_kernels import norm_add_norm
from .attention import NCPMLAAttention
from .config import NCPQwen35V3Config
from .gdn import NCPGatedDeltaNet
from .mudd import (
    CrossMuddRoute,
    ZeroCenteredNorm,
    bank_width,
    norm_and_add_with_scale,
)


@dataclass(frozen=True)
class _PackedLayerRoutes:
    w1: torch.Tensor
    w2: torch.Tensor
    static: torch.Tensor
    num_routes: int
    total_out: int
    spec: list[int]
    eps0: float
    eps1: float
    eps2: float
    shares_scale: bool
    slices: tuple[tuple[int, int, int, int], ...]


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
        self.mudd_eps = config.mudd_epsilon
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
        self._fast_fc1 = False
        self._fc2_bmm_t: torch.Tensor | None = None

    def fold_absorbed(self) -> None:
        if (
            getattr(self.fc1, "tp_size", 1) == 1
            and hasattr(self.fc1, "weight")
            and self.fc1.weight.shape == (24576, 4096)
            and self.fc1.weight.dtype == torch.bfloat16
            and getattr(self.fc1, "bias", None) is None
        ):
            self._fast_fc1 = True
        if (
            getattr(self.fc2, "tp_size", 1) == 1
            and hasattr(self.fc2, "weight")
            and self.fc2.weight.shape == (4096, 12288)
            and self.fc2.weight.dtype == torch.bfloat16
            and getattr(self.fc2, "bias", None) is None
        ):
            self._fc2_bmm_t = (
                self.fc2.weight.data.contiguous()
                .reshape(4, 1024, 12288)
                .transpose(1, 2)
            )

    def forward(
        self,
        streams: torch.Tensor,
        positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        normed = self.input_norm(streams[:2] if self.is_mla else streams[:3])
        if self.is_mla:
            attention = self.attention(normed, positions)
        else:
            attention = self.attention(normed)
        hidden, post_normed = norm_add_norm(
            attention,
            self.self_attn_output_norm.weight,
            streams[-1],
            self.post_norm.weight,
            self.eps,
        )
        if self._fast_fc1:
            activated = torch.ops.vllm.ncp_fc1_swiglu(
                post_normed, self.fc1.weight
            )
        else:
            activated = self.activation(self.fc1(post_normed))
        if self._fc2_bmm_t is not None:
            mlp_out = torch.ops.vllm.ncp_bmm_linear(
                activated, self.fc2.weight, self._fc2_bmm_t, 4, 256
            )
        else:
            mlp_out = self.fc2(activated)
        return norm_and_add_with_scale(
            self.mlp_output_norm,
            mlp_out,
            hidden,
            self.mudd_eps,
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
        self.mudd_eps = config.mudd_epsilon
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
        for index in range(num_layers):
            if index == num_layers - 1:
                for group in self.cross_route_groups:
                    group[index].keep_streams = (3,)
            elif self.layers[index + 1].is_mla:
                self.self_routes[index].keep_streams = (0, 1, 3)
                for group in self.cross_route_groups:
                    group[index].keep_streams = (0, 1, 3)
        self.concept_routes = (
            nn.ModuleList(ConceptInjection(config) for _ in range(num_layers))
            if injects_concept
            else None
        )
        self.final_norm = ZeroCenteredNorm(config.hidden_size, self.eps)
        self._packed_routers: list[_PackedLayerRoutes] = []

    def fold_absorbed(self) -> None:
        packed: list[_PackedLayerRoutes] = []
        for index in range(len(self.layers)):
            self.layers[index].fold_absorbed()
            routes = [self.self_routes[index]] + [
                group[index] for group in self.cross_route_groups
            ]
            for route in routes:
                route.fold_absorbed()
            w1_list = []
            w2_list = []
            st_list = []
            spec: list[int] = []
            slices: list[tuple[int, int, int, int]] = []
            eps_list: list[float] = []
            w_off = w2_off = st_off = out_off = 0
            for route in routes:
                assert route.folded_w1 is not None
                assert route.active_w2 is not None
                assert route.active_static is not None
                width = route.folded_w1.shape[0]
                streams = route.active_streams
                count = route.num_sources
                out_len = streams * count
                w2_flat = route.active_w2.reshape(-1)
                st_flat = route.active_static.reshape(-1)
                spec.extend(
                    (w_off, width, streams, count, w2_off, st_off, out_off)
                )
                slices.append((out_off, out_off + out_len, streams, count))
                eps_list.append(float(route.eps))
                w1_list.append(route.folded_w1)
                w2_list.append(w2_flat)
                st_list.append(st_flat)
                w_off += width
                w2_off += w2_flat.numel()
                st_off += st_flat.numel()
                out_off += out_len
            while len(spec) < 21:
                spec.extend((0, 0, 0, 0, 0, 0, 0))
            while len(eps_list) < 3:
                eps_list.append(eps_list[-1])
            packed.append(
                _PackedLayerRoutes(
                    w1=torch.cat(w1_list, dim=0).contiguous(),
                    w2=torch.cat(w2_list, dim=0).contiguous(),
                    static=torch.cat(st_list, dim=0).contiguous(),
                    num_routes=len(routes),
                    total_out=out_off,
                    spec=spec,
                    eps0=eps_list[0],
                    eps1=eps_list[1],
                    eps2=eps_list[2],
                    shares_scale=all(
                        route.eps == self.mudd_eps for route in routes
                    ),
                    slices=tuple(slices),
                )
            )
        self._packed_routers = packed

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
        if not self._packed_routers:
            raise RuntimeError(
                f"{self.prefix} weights have not been folded; "
                "call fold_absorbed() after loading weights"
            )

        rows = hidden.shape[0]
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
        first_streams = 3 if self.layers[0].is_mla else 4
        streams = hidden.unsqueeze(0).expand(first_streams, -1, -1)
        hidden_scale = torch.ops.vllm.ncp_source_scales(
            hidden.unsqueeze(1), self.mudd_eps
        ).squeeze(1)
        sources = [hidden]
        source_scales_list = [hidden_scale]
        ends: list[torch.Tensor] = []
        for index, layer in enumerate(self.layers):
            raw, raw_scale = layer(streams, positions)
            cur_sources = sources + [raw]
            cur_scales = source_scales_list + [raw_scale]
            packed = self._packed_routers[index]
            flat_w = torch.ops.vllm.ncp_packed_route_weights(
                raw,
                packed.w1,
                packed.w2,
                packed.static,
                raw_scale if packed.shares_scale else None,
                packed.num_routes,
                packed.total_out,
                packed.spec,
                packed.eps0,
                packed.eps1,
                packed.eps2,
            )
            s_off, s_end, s_streams, s_count = packed.slices[0]
            self_w = flat_w[:, s_off:s_end].view(rows, s_streams, s_count)
            streams = self.self_routes[index].mix_with_weights(
                cur_sources, cur_scales, self_w
            )
            inject = (
                self.concept_routes[index].scale_unit(unit_concept)
                if unit_concept is not None
                else None
            )
            for bank_index, cross in enumerate(cross_banks):
                c_off, c_end, c_streams, c_count = packed.slices[1 + bank_index]
                cross_w = flat_w[:, c_off:c_end].view(rows, c_streams, c_count)
                bias = inject if bank_index == last_cross else None
                streams = self.cross_route_groups[bank_index][
                    index
                ].mix_with_weights(
                    cross, streams, cross_w, cross_scales[bank_index], bias
                )
            if inject is not None and last_cross < 0:
                streams = streams + inject.unsqueeze(0)
            if index % self.block_size == self.block_size - 1:
                ends.append(raw)
                sources.append(raw)
                source_scales_list.append(raw_scale)
        return self.final_norm(streams[-1]), tuple(ends)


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
