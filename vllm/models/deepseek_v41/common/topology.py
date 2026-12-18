# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 sparse attention sharing and pipeline dependencies."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from transformers import PreTrainedConfig


@dataclass(frozen=True, slots=True)
class DeepseekV41LayerRole:
    layer_id: int
    compress_ratio: int = 0
    kv_source: int | None = None
    index_source: int | None = None
    is_kv_source: bool = False
    is_index_source: bool = False
    is_candidate_source: bool = False
    # Only indexers read candidates. Other layers reuse the resulting top-k.
    uses_candidates: bool = False


@dataclass(frozen=True, slots=True)
class PipelineBoundary:
    kv_source: int | None = None
    index_source: int | None = None
    candidate_source: int | None = None
    # The KV source whose indexer K cache a later indexer reads.
    indexer_k_source: int | None = None

    @property
    def needs_relay(self) -> bool:
        return any(
            source is not None
            for source in (self.kv_source, self.index_source, self.candidate_source)
        )


@dataclass(frozen=True, slots=True)
class DeepseekV41Topology:
    """A model-wide snapshot with per-layer and pipeline validation at use time."""

    num_hidden_layers: int
    compress_ratios: tuple[int, ...]
    kv_source_layer_ids: tuple[int, ...]
    index_source_layer_ids: tuple[int, ...]
    candidate_source_layer_id: int
    candidate_topk_blocks: int
    candidate_block_size: int
    _sources: tuple[tuple[int | None, int | None], ...]

    @classmethod
    def from_config(cls, config: PreTrainedConfig) -> DeepseekV41Topology:
        num_layers = config.num_hidden_layers
        ratios = tuple(getattr(config, "compress_ratios", None) or ())
        kv_ids = tuple(getattr(config, "kv_source_layer_ids", None) or ())
        index_ids = tuple(getattr(config, "index_source_layer_ids", None) or ())

        # A publisher consumes its own output. SWA layers do not end a group.
        kv_sources, index_sources = set(kv_ids), set(index_ids)
        kv_source = index_source = None
        sources = []
        for i in range(max(num_layers, len(ratios))):
            if i in kv_sources:
                kv_source = i
            if i in index_sources:
                index_source = i
            sources.append((kv_source, index_source))

        return cls(
            num_hidden_layers=num_layers,
            compress_ratios=ratios,
            kv_source_layer_ids=kv_ids,
            index_source_layer_ids=index_ids,
            candidate_source_layer_id=getattr(config, "candidate_source_layer_id", -1),
            candidate_topk_blocks=getattr(config, "candidate_topk_blocks", 0),
            candidate_block_size=getattr(config, "candidate_block_size", 0),
            _sources=tuple(sources),
        )

    @property
    def candidate_enabled(self) -> bool:
        return self.candidate_source_layer_id >= 0 and self.candidate_topk_blocks > 0

    @property
    def last_kv_source(self) -> int:
        return max(self.kv_source_layer_ids)

    def layer(self, layer_id: int) -> DeepseekV41LayerRole:
        """Resolve an attention layer, including draft layers past the backbone."""
        if layer_id >= len(self._sources):
            # MTP layers past the configured ratios are pure sliding-window.
            return DeepseekV41LayerRole(layer_id)
        # Attention converts only the requested ratio. PP validates the raw list.
        ratios = self.compress_ratios
        ratio = int(ratios[layer_id]) if layer_id < len(ratios) else 0
        if ratio not in (0, 1, 2):
            raise ValueError(
                f"DeepSeek V4.1 layer {layer_id} has compress_ratio="
                f"{ratio}; only 0 (sliding window), 1 and 2 are supported."
            )
        kv_source, index_source = self._sources[layer_id]
        if ratio and (kv_source is None or index_source is None):
            raise ValueError(
                "DeepSeek V4.1 requires kv_source_layer_ids / "
                "index_source_layer_ids in the config for compressed "
                f"layers (layer {layer_id} has compress_ratio={ratio})."
            )
        is_backbone = layer_id < self.num_hidden_layers
        is_index_source = is_backbone and index_source == layer_id
        candidate = self.candidate_source_layer_id
        return DeepseekV41LayerRole(
            layer_id=layer_id,
            compress_ratio=ratio,
            kv_source=kv_source if ratio else None,
            index_source=index_source if ratio else None,
            is_kv_source=is_backbone and kv_source == layer_id,
            is_index_source=is_index_source,
            is_candidate_source=is_index_source and layer_id == candidate,
            uses_candidates=(
                is_index_source and self.candidate_enabled and layer_id > candidate
            ),
        )

    def pipeline_boundaries(
        self, stage_ranges: Sequence[tuple[int, int]]
    ) -> tuple[PipelineBoundary, ...]:
        """Validate a backbone partition and plan the state crossing each cut."""
        if (
            not stage_ranges
            or stage_ranges[0][0] != 0
            or stage_ranges[-1][1] != self.num_hidden_layers
            or any(start >= end for start, end in stage_ranges)
            or any(a[1] != b[0] for a, b in zip(stage_ranges, stage_ranges[1:]))
        ):
            raise ValueError("DeepSeek-V4.1 pipeline stages must partition all layers")
        self._validate_pipeline_sources()
        layers = tuple(self.layer(i) for i in range(self.num_hidden_layers))
        return tuple(self._boundary(layers, cut) for _, cut in stage_ranges[:-1])

    def _validate_pipeline_sources(self) -> None:
        num_layers = self.num_hidden_layers
        ratios = self.compress_ratios
        if len(ratios) < num_layers or any(r not in (0, 1, 2) for r in ratios):
            raise ValueError("Invalid DeepSeek-V4.1 compress_ratios")
        for field, values in (
            ("kv_source_layer_ids", self.kv_source_layer_ids),
            ("index_source_layer_ids", self.index_source_layer_ids),
        ):
            if (
                any(type(s) is not int or not 0 <= s < num_layers for s in values)
                or values != tuple(sorted(set(values)))
                or any(ratios[s] == 0 for s in values)
            ):
                raise ValueError(f"Invalid DeepSeek-V4.1 {field}")
        if not set(self.kv_source_layer_ids).issubset(self.index_source_layer_ids):
            raise ValueError("KV sources must also publish index keys")
        for i in range(num_layers):
            if not ratios[i]:
                continue
            kv, index = self._sources[i]
            for kind, source in (("kv", kv), ("index", index)):
                if source is None:
                    raise ValueError(f"Layer {i} has no preceding {kind} source")
                if ratios[source] != ratios[i]:
                    raise ValueError(
                        f"Layer {i} and its {kind} source disagree on ratio"
                    )
        if (
            self.candidate_enabled
            and self.candidate_source_layer_id not in self.index_source_layer_ids
        ):
            raise ValueError("Candidate source must be an index source")

    def _boundary(
        self, layers: tuple[DeepseekV41LayerRole, ...], cut: int
    ) -> PipelineBoundary:
        # A stage may have to relay state even if it has no local reader.
        downstream = layers[cut:]

        def crossing(sources: Iterable[int | None]) -> int | None:
            live = {s for s in sources if s is not None and s < cut}
            assert len(live) <= 1
            return next(iter(live), None)

        return PipelineBoundary(
            kv_source=crossing(r.kv_source for r in downstream),
            index_source=crossing(r.index_source for r in downstream),
            candidate_source=(
                self.candidate_source_layer_id
                if self.candidate_source_layer_id < cut
                and any(r.uses_candidates for r in downstream)
                else None
            ),
            indexer_k_source=crossing(
                r.kv_source for r in downstream if r.is_index_source
            ),
        )
