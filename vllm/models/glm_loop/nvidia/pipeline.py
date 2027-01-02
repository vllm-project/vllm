# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pipeline parallelism for GLM-5.4: stage cuts, cycle-0 KV replicas and the
per-step relay of what a later stage reads from an earlier one.

A later-cycle slot attends its paired cycle-0 slot's KV at the cycle-0 Top-K.
When a cut separates the two cycles, the earlier stage sends the cycle-0 KV
rows it wrote this step and the cycle-0 Top-K with the stream; the later stage
keeps a replica of each cycle-0 cache under the source layer's name, so it
shares the source's cache group and block ids.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, cast

import regex as re
import torch
from torch import nn

from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.v1.attention.backends.mla.sparse_utils import flat_kv_row_view
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import MLAAttentionSpec, SparseCacheRole

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.models.glm_loop.common.layout import GlmLoopLayout
    from vllm.v1.attention.backend import AttentionBackend
    from vllm.v1.kv_cache_interface import KVCacheLayerConfig


@dataclass(frozen=True, slots=True)
class PipelineCut:
    """What crosses one stage cut besides the stream."""

    # cycle-0 slots whose KV rows the next stage replicates.
    kv_slots: tuple[int, ...] = ()
    # cycle-0 Top-K anchors whose logical indices the next stage reuses.
    topk_anchors: tuple[int, ...] = ()


def topk_anchor(layout: GlmLoopLayout, pattern: str, slot: int) -> int:
    """The cycle-0 slot whose indexer produces `slot`'s Top-K."""
    source = slot
    while pattern[source] != "F":
        source -= 1
    if not layout.is_cycle0_slot(source):
        raise ValueError(f"GLM LoopLM slot {slot} has no cycle-0 Top-K anchor")
    return source


def plan_pipeline_cuts(
    layout: GlmLoopLayout, pattern: str, stage_ranges: list[tuple[int, int]]
) -> tuple[PipelineCut, ...]:
    """Validate the stage ranges and resolve what crosses each cut.

    Cuts must lie on region boundaries, where the stream is materialized and
    the cycle blend is committed, so only the stream crosses them. A cut
    between cycle 0 and a later cycle also carries the cycle-0 KV and Top-K
    every later-cycle slot behind it reads.
    """
    if (
        not stage_ranges
        or stage_ranges[0][0] != 0
        or stage_ranges[-1][1] != layout.effective_layers
        or any(start >= end for start, end in stage_ranges)
        or any(a[1] != b[0] for a, b in zip(stage_ranges, stage_ranges[1:]))
    ):
        raise ValueError("GLM LoopLM pipeline stages must partition all slots")
    boundaries = set(layout.region_boundaries)
    for _, cut in stage_ranges[:-1]:
        if cut not in boundaries:
            raise ValueError(
                f"GLM LoopLM pipeline stages must start at a region boundary "
                f"{sorted(boundaries)}, got a cut at slot {cut}; set "
                f"VLLM_PP_LAYER_PARTITION accordingly"
            )
    sources = dict(layout.alias_pairs)
    cuts = []
    for cut, stage_end in stage_ranges[1:]:
        # Later-cycle slots behind this cut whose cycle-0 pair is before it.
        readers = [s for s, p in sources.items() if p < cut <= s]
        if any(s >= stage_end for s in readers):
            # Only the stage right after the cut replicates the cycle-0 KV.
            raise ValueError("GLM LoopLM later cycles must share one stage")
        if cut == layout.first_coda_slot and pattern[cut] != "F":
            raise ValueError("GLM LoopLM coda must start with its own Top-K anchor")
        kv_slots = tuple(sorted({sources[s] for s in readers}))
        anchors = tuple(sorted({topk_anchor(layout, pattern, p) for p in kv_slots}))
        cuts.append(PipelineCut(kv_slots, anchors))
    return tuple(cuts)


class PipelineCache(nn.Module, AttentionLayerBase):
    """A KV replica registered under its source layer's name.

    Sharing the name puts it in the source's cache group, so it uses the
    source's block ids and a row copied at the source's slot stays valid,
    prefix-cached blocks included. Its spec and backend are those of the
    source's later-cycle pair (`template`), as a full-attention cache; other
    attributes a metadata builder reads from its group's first layer resolve
    to the template too.
    """

    def __init__(self, vllm_config: VllmConfig, prefix: str):
        super().__init__()
        self.layer_name = prefix
        self.kv_cache = torch.tensor([])
        self.leader = False
        # Not a submodule: the template belongs to its own decoder layer.
        object.__setattr__(self, "template", None)
        context = vllm_config.compilation_config.static_forward_context
        assert prefix not in context
        context[prefix] = self

    def bind_template(self, template: AttentionLayerBase, *, leader: bool) -> None:
        object.__setattr__(self, "template", template)
        self.leader = leader

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            template = self.__dict__.get("template")
            if template is None:
                raise
            return getattr(template, name)

    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        # [B, H=1, N, C] -> [B, N, C], as MLAAttention binds it.
        self.kv_cache = kv_cache.squeeze(1)

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig:
        assert self.template is not None
        spec = self.template.get_kv_cache_config(vllm_config).spec
        assert isinstance(spec, MLAAttentionSpec)
        spec = replace(
            spec,
            cache_role=SparseCacheRole.SPARSE,
            topk_buffer_width=getattr(self.template, "topk_buffer_width", None),
            is_index_group_leader=self.leader,
        )
        return FullAttentionManager.layer_config(spec)

    def get_attn_backend(self) -> type[AttentionBackend]:
        assert self.template is not None
        return self.template.get_attn_backend()

    def forward(self):
        raise RuntimeError("Pipeline cache replicas do not execute attention")


def source_layer_name(layer_name: str, source: int) -> str:
    """`layer_name` with its slot index replaced by `source`."""
    name, count = re.subn(r"\.layers\.\d+\.", f".layers.{source}.", layer_name, count=1)
    assert count == 1, layer_name
    return name


def copy_cache_rows(
    kv_cache: torch.Tensor,
    rows: torch.Tensor,
    slot_mapping: torch.Tensor,
    *,
    scatter: bool,
) -> None:
    """Gather the cache rows at `slot_mapping` into `rows`, or scatter back.

    `kv_cache` is one layer's `[blocks, block_size, C]` cache; `rows` holds
    each token's row as bytes. Slots outside the cache (padding, or the
    unwritten slot mapping of a dummy or capture run) map to slot 0, which
    lies in the reserved null block.
    """
    block_size = kv_cache.shape[1]
    flat, block_stride_rows = flat_kv_row_view(kv_cache.view(torch.uint8), block_size)
    tokens = min(rows.shape[0], slot_mapping.shape[0])
    slots = slot_mapping[:tokens].long()
    valid = (slots >= 0) & (slots < kv_cache.shape[0] * block_size)
    slots = torch.where(valid, slots, 0)
    index = slots // block_size * block_stride_rows + slots % block_size
    if scatter:
        flat.index_copy_(0, index, rows[:tokens])
    else:
        torch.index_select(flat, 0, index, out=rows[:tokens])


def empty_topk(rows: int, width: int, device) -> torch.Tensor:
    """Top-K rows for dummy and capture steps: token 0 alone, as a one-token
    request would select. The packed union needs a valid index per row."""
    topk = torch.full((rows, width), -1, dtype=torch.int32, device=device)
    topk[:, 0] = 0
    return topk


def _within_requests(topk: torch.Tensor, metadata: Any) -> torch.Tensor:
    """`topk` with indices past their request's length dropped.

    Each stage builds its own dummy and capture batches, so a received Top-K
    may index past this stage's batch there (real steps agree); an emptied
    row keeps token 0, as a one-token request would select.
    """
    req_ids = metadata.req_id_per_token
    seq_lens = metadata.seq_lens
    if req_ids is None or seq_lens is None:
        return topk
    tokens = min(topk.shape[0], req_ids.shape[0])
    req = req_ids[:tokens].long().clamp(0, seq_lens.shape[0] - 1)
    rows = topk[:tokens]
    rows = torch.where(rows < seq_lens[req].unsqueeze(1), rows, -1)
    empty = (rows < 0).all(dim=1)
    rows[:, 0] = torch.where(empty, 0, rows[:, 0])
    if tokens == topk.shape[0]:
        return rows
    return torch.cat((rows, topk[tokens:]))


class PipelineRelay(nn.Module):
    """Sends a stage's cut state and fills the replicas from the one received."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        incoming: PipelineCut | None,
        outgoing: PipelineCut | None,
        layer_name: dict[int, str],
    ) -> None:
        super().__init__()
        self.incoming = incoming
        self.outgoing = outgoing
        self.layer_name = layer_name
        self.vllm_config = vllm_config
        self.context = vllm_config.compilation_config.static_forward_context
        self._row_bytes: int | None = None
        self.replicas: dict[int, PipelineCache] = {}
        if incoming is not None:
            for slot in incoming.kv_slots:
                self.replicas[slot] = PipelineCache(vllm_config, layer_name[slot])

    @staticmethod
    def _keys(cut: PipelineCut | None):
        if cut is None:
            return (), ()
        return (
            tuple((f"pp_kv_{slot}", slot) for slot in cut.kv_slots),
            tuple((f"pp_topk_{anchor}", anchor) for anchor in cut.topk_anchors),
        )

    def _row_width(self) -> int:
        """Bytes of one token's cache row (all cycle-0 slots share a layout)."""
        if self._row_bytes is None:
            layer = self.context[next(iter(self.layer_name.values()))]
            spec = layer.get_kv_cache_config(self.vllm_config).spec
            self._row_bytes = spec.state_content_size_bytes
        return self._row_bytes

    def empty_tensors(
        self, cut: PipelineCut | None, batch_size: int, topk: int, device
    ) -> dict[str, torch.Tensor]:
        kv_keys, topk_keys = self._keys(cut)
        tensors = {
            key: torch.zeros(
                (batch_size, self._row_width()), dtype=torch.uint8, device=device
            )
            for key, _ in kv_keys
        }
        for key, _ in topk_keys:
            tensors[key] = empty_topk(batch_size, topk, device)
        return tensors

    def send(
        self, tensors: dict[str, torch.Tensor], topk: dict[int, torch.Tensor]
    ) -> None:
        """Add the outgoing cycle-0 KV rows and Top-K to `tensors`."""
        hidden_states = tensors["hidden_states"]
        out = self.empty_tensors(
            self.outgoing,
            hidden_states.shape[0],
            self.vllm_config.model_config.hf_text_config.index_topk,
            hidden_states.device,
        )
        self._copy(self.outgoing, out, topk, scatter=False)
        tensors.update(out)

    def receive(
        self, tensors: dict[str, torch.Tensor], topk: dict[int, torch.Tensor]
    ) -> None:
        """Write the received cycle-0 KV rows and Top-K into the replicas."""
        self._copy(self.incoming, tensors, topk, scatter=True)

    def _copy(
        self,
        cut: PipelineCut | None,
        tensors: dict[str, torch.Tensor],
        topk: dict[int, torch.Tensor],
        *,
        scatter: bool,
    ) -> None:
        kv_keys, topk_keys = self._keys(cut)
        metadata = get_forward_context().attn_metadata
        if isinstance(metadata, list):
            metadata = metadata[0]
        if kv_keys and isinstance(metadata, dict) and metadata:
            for key, slot in kv_keys:
                name = self.layer_name[slot]
                copy_cache_rows(
                    self.context[name].kv_cache,
                    tensors[key],
                    cast(Any, metadata[name]).slot_mapping,
                    scatter=scatter,
                )
        for key, anchor in topk_keys:
            rows = tensors[key].shape[0]
            if not scatter:
                tensors[key].copy_(topk[anchor][:rows])
                continue
            received = tensors[key]
            if isinstance(metadata, dict) and self.layer_name[anchor] in metadata:
                received = _within_requests(
                    received, cast(Any, metadata[self.layer_name[anchor]])
                )
            topk[anchor][:rows].copy_(received)
