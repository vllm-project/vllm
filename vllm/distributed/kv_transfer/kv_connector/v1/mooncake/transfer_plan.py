# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Transfer planning helpers for Mooncake P2P KV connectors."""

from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from numpy.typing import NDArray

from vllm.distributed.kv_transfer.kv_connector.utils import (
    coalesce_byte_ranges,
    contiguous_byte_ranges,
    deserialize_layer_meta_tensors,
    expand_block_ids,
    pair_shards,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.metadata import ReqId
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.protocol import (
    KVCompatibility,
    MooncakeXferMetadata,
    TransferRegion,
)
from vllm.logger import init_logger
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.kv_cache_interface import KVCacheSpec, MLAAttentionSpec

if TYPE_CHECKING:
    import torch

logger = init_logger(__name__)


class BlockCopy(NamedTuple):
    """One contiguous copy repeated at the block strides of both endpoints."""

    src: int
    dst: int
    size: int
    src_stride: int
    dst_stride: int

    @classmethod
    def from_range(
        cls, src: TransferRegion, dst: TransferRegion, byte_range: tuple[int, int, int]
    ) -> "BlockCopy":
        src_offset, dst_offset, size = byte_range
        return cls(
            src.address(src_offset, size),
            dst.address(dst_offset, size),
            size,
            src.block_stride,
            dst.block_stride,
        )


_GroupPair = tuple[int, int]
_GroupCopies = dict[tuple[_GroupPair, ...], list[BlockCopy]]
_Descriptors = tuple[NDArray[np.uint64], NDArray[np.uint64], NDArray[np.uint64]]


@dataclass(frozen=True, slots=True)
class TransferPlan:
    # Groups can share a copy only if both physical ranges match.
    by_group: _GroupCopies
    splits: tuple[int, ...]
    mamba_groups: frozenset[int] = frozenset()
    remapped: bool = False


@dataclass(frozen=True, slots=True)
class TransferLayout:
    """One endpoint's registered layout, independent of request metadata."""

    tp: tuple[int, int]
    pp_size: int
    requires_draft_context_kv: bool
    kv_compat: KVCompatibility | None
    splits: list[int] = field(default_factory=list)
    layers: dict[str, TransferRegion] = field(default_factory=dict)
    layer_views: dict[str, dict[str, "torch.Tensor"]] = field(default_factory=dict)

    @classmethod
    def from_peer(cls, meta: MooncakeXferMetadata) -> "TransferLayout":
        layers = {}
        layer_views = {}
        for region in meta.regions:
            name = region.layer_name
            if name in layers:
                raise ValueError("Duplicate layer in Mooncake peer layout")
            region.validate_views()
            layers[name] = region
            layer_views[name] = deserialize_layer_meta_tensors(region.views)
        return cls(
            (meta.remote_tp_size, meta.remote_tp_rank),
            meta.remote_pp_size,
            meta.requires_draft_context_kv,
            meta.kv_compat,
            meta.physical_blocks_per_group,
            layers,
            layer_views,
        )

    def validate_for(self, consumer: "TransferLayout", *, layerwise: bool) -> None:
        """Check the KV properties that matching layer layouts cannot establish."""
        if consumer.requires_draft_context_kv and not self.requires_draft_context_kv:
            raise ValueError(
                "Missing draft context KV. Configure the same drafter on prefill."
            )
        offered, required = self.kv_compat, consumer.kv_compat
        if offered is None or required is None:
            # Older peers cannot confirm an active checkpoint interval.
            known = offered or required
            if known and known.get("mamba_checkpoint_alignment") is not None:
                raise ValueError(
                    "Mooncake peer does not report mamba_checkpoint_alignment"
                )
            return
        # Layerwise transfer can skip layers that only exist on prefill.
        if not layerwise and "draft_model" in offered and "draft_model" not in required:
            raise ValueError(
                "Request and pull transfers require the same drafter on decode"
            )
        for key, expected in required.items():
            actual = offered.get(key)
            if actual != expected:
                raise ValueError(
                    f"Mooncake {key} mismatch (prefill={actual}, decode={expected})"
                )


def _contiguous_runs(
    src_ids: np.ndarray, dst_ids: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Start index and length of each run that steps by +1 on both sides."""
    assert len(src_ids) == len(dst_ids), "Source and destination ids must pair up."
    if len(src_ids) == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty
    breaks = np.flatnonzero((np.diff(src_ids) != 1) | (np.diff(dst_ids) != 1)) + 1
    starts = np.concatenate(([0], breaks))
    return starts, np.diff(np.append(starts, len(src_ids)))


def _normalize_paired_block_order(
    src_ids: list[int], dst_ids: list[int]
) -> tuple[list[int], list[int]]:
    """Reverse jointly descending consecutive runs without changing block pairs."""
    if len(src_ids) < 2:
        return src_ids, dst_ids

    descending = (np.diff(np.asarray(src_ids, dtype=np.int64)) == -1) & (
        np.diff(np.asarray(dst_ids, dtype=np.int64)) == -1
    )
    if not descending.any():
        return src_ids, dst_ids
    if descending.all():
        return src_ids[::-1], dst_ids[::-1]

    boundaries = np.flatnonzero(np.diff(descending, prepend=False, append=False))
    src_ids, dst_ids = src_ids.copy(), dst_ids.copy()
    for start, stop in boundaries.reshape(-1, 2):
        # A run of descending edges covers one more block than edges.
        src_ids[start : stop + 1] = src_ids[start : stop + 1][::-1]
        dst_ids[start : stop + 1] = dst_ids[start : stop + 1][::-1]
    return src_ids, dst_ids


def slice_layer_copies(
    src: TransferRegion,
    dst: TransferRegion,
    producer: TransferLayout,
    consumer: TransferLayout,
) -> list[BlockCopy]:
    """Pair one layer in producer order for both writes and reads."""
    p_size, p_rank = producer.tp
    d_size, d_rank = consumer.tp
    if src.views.keys() != dst.views.keys():
        raise ValueError(f"Missing or incompatible TP views for {src.layer_name}")
    whole = src.contiguous and dst.contiguous and src.views == dst.views
    if (whole or p_size == d_size) and src.page_size != dst.page_size:
        raise ValueError(f"Page length mismatch for {src.layer_name}")

    pairs = pair_shards(
        producer.layer_views[src.layer_name],
        p_size,
        p_rank,
        consumer.layer_views[dst.layer_name],
        d_size,
        receiving=False,
    ).get(d_rank)
    if not pairs:
        return []
    # Identical contiguous pages include padding after replica selection.
    ranges = [(0, 0, src.page_size)] if whole else contiguous_byte_ranges(pairs)
    return [BlockCopy.from_range(src, dst, span) for span in ranges]


def _coalesce_copies(
    layers: Iterable[tuple[TransferRegion, TransferRegion, list[BlockCopy]]],
) -> _GroupCopies:
    """Merge adjacent bytes within each group pair, then identical copies."""
    rows: dict[tuple, list[BlockCopy]] = defaultdict(list)
    for src, dst, copies in layers:
        pair = (src.group_index, dst.group_index)
        rows[pair, src.row, dst.row].extend(copies)

    owners: dict[BlockCopy, list[_GroupPair]] = defaultdict(list)
    for (pair, _, _), row in rows.items():
        for merged in coalesce_byte_ranges(sorted(row)):
            copy = BlockCopy(*merged)
            if pair not in owners[copy]:
                owners[copy].append(pair)
    by_group: _GroupCopies = defaultdict(list)
    for copy, pairs in owners.items():
        by_group[tuple(pairs)].append(copy)
    return dict(by_group)


def pair_transfer_layers(
    producer: TransferLayout,
    consumer: TransferLayout,
    *,
    allow_partial: bool,
) -> list[tuple[TransferRegion, TransferRegion]]:
    """Pair the common PP layers in producer order."""
    producer.validate_for(consumer, layerwise=allow_partial)
    src_splits = producer.splits
    dst_splits = consumer.splits
    partial = allow_partial or producer.pp_size != consumer.pp_size
    pairs = []
    for name, src in producer.layers.items():
        dst = consumer.layers.get(name)
        if dst is None:
            if partial:
                continue
            raise ValueError(f"No matching consumer layer for {name}")
        i, j = src.group_index, dst.group_index
        if not (0 <= i < len(src_splits) and 0 <= j < len(dst_splits)):
            raise ValueError(f"Missing kernel block split for {name}")
        if src_splits[i] <= 0 or src_splits[i] != dst_splits[j]:
            raise ValueError(f"Expected matching kernel block splits for {name}")
        pairs.append((src, dst))
    return pairs


def _validate_region_mapped_layout(
    *,
    use_mla: bool,
    layer_specs: Mapping[str, KVCacheSpec],
    producer: TransferLayout,
    consumer: TransferLayout,
    pairs: Sequence[tuple[TransferRegion, TransferRegion]],
) -> None:
    if not use_mla or any(
        layout.pp_size != 1 or any(s != 1 for s in layout.splits)
        for layout in (producer, consumer)
    ):
        raise ValueError("Region-mapped imports require PP1 and unsplit MLA pages")
    if len(pairs) != len(consumer.layers):
        raise ValueError("Region-mapped imports require matching layer sets")
    for source, destination in pairs:
        if source.page_size != destination.page_size:
            raise ValueError(
                "Region-mapped source and destination payloads differ "
                f"for layer {destination.layer_name}: "
                f"source={source.page_size}, "
                f"destination={destination.page_size}"
            )
        if not isinstance(layer_specs[source.layer_name], MLAAttentionSpec):
            raise ValueError("Region-mapped imports require MLA layers")


def plan_layer_copies(
    producer: TransferLayout,
    consumer: TransferLayout,
    *,
    allow_partial: bool,
    use_mla: bool,
    layer_specs: Mapping[str, KVCacheSpec],
    mamba_groups: frozenset[int],
) -> TransferPlan:
    pairs = pair_transfer_layers(producer, consumer, allow_partial=allow_partial)
    remapped = any(src.group_index != dst.group_index for src, dst in pairs)
    if remapped:
        _validate_region_mapped_layout(
            use_mla=use_mla,
            layer_specs=layer_specs,
            producer=producer,
            consumer=consumer,
            pairs=pairs,
        )
    copies = _coalesce_copies(
        (src, dst, slice_layer_copies(src, dst, producer, consumer))
        for src, dst in pairs
    )
    return TransferPlan(copies, tuple(producer.splits), mamba_groups, remapped)


@dataclass(frozen=True)
class TransferRequest:
    """One request's blocks on the two sides of a transfer.

    Attributes:
        key: Request id that a failed transfer is reported with.
        src_block_ids: Per KV group, the blocks that hold the bytes.
        dst_block_ids: Per KV group, the blocks that receive them.

    """

    key: ReqId
    src_block_ids: list[list[int]]
    dst_block_ids: list[list[int]]


def _physical_block_pair(
    src_ids: list[int], dst_ids: list[int], split: int
) -> tuple[list[int], list[int]]:
    """Normalize logical pairs before expanding consecutive kernel blocks."""
    src, dst = _normalize_paired_block_order(src_ids, dst_ids)
    if split == 1 or not src:
        return src, dst
    return expand_block_ids(src, split).tolist(), expand_block_ids(dst, split).tolist()


def _group_blocks(
    request: TransferRequest,
    plan: TransferPlan,
) -> Iterator[tuple[list[BlockCopy], list[int], list[int]]]:
    """Pair each group's suffix before combining groups that share copies."""
    source, target = request.src_block_ids, request.dst_block_ids
    if not plan.remapped and not (len(source) == len(target) == len(plan.splits)):
        raise ValueError("KV group count mismatch")
    for pairs, copies in plan.by_group.items():
        src_ids: list[int] = []
        dst_ids: list[int] = []
        for i, j in pairs:
            if i >= len(source) or j >= len(target):
                raise ValueError("Region-mapped imports reference a missing KV group")
            src, dst = source[i], target[j]
            if plan.remapped:
                if any(block <= 0 for block in src + dst):
                    raise ValueError("Region-mapped imports cannot transfer null pages")
            elif i in plan.mamba_groups:
                src = [b for b in src if b != NULL_BLOCK_ID]
                dst = [b for b in dst if b != NULL_BLOCK_ID]
            if len(src) < len(dst):
                raise ValueError("P num blocks less than D")
            if dst:
                left, right = _physical_block_pair(
                    src[-len(dst) :], dst, plan.splits[i]
                )
                src_ids.extend(left)
                dst_ids.extend(right)
        if src_ids:
            yield copies, src_ids, dst_ids


def _descriptors(
    copies: list[BlockCopy], src_ids: Sequence[int], dst_ids: Sequence[int]
) -> Iterator[_Descriptors]:
    src = np.asarray(src_ids, dtype=np.uint64)
    dst = np.asarray(dst_ids, dtype=np.uint64)
    runs = None
    for copy in copies:
        if copy.size == copy.src_stride == copy.dst_stride:
            if runs is None:
                starts, lengths = _contiguous_runs(src, dst)
                runs = src[starts], dst[starts], lengths.astype(np.uint64)
            left, right, counts = runs
            sizes = counts * np.uint64(copy.size)
        else:
            left, right = src, dst
            sizes = np.full(len(src), copy.size, dtype=np.uint64)
        yield (
            left * np.uint64(copy.src_stride) + np.uint64(copy.src),
            right * np.uint64(copy.dst_stride) + np.uint64(copy.dst),
            sizes,
        )


def _concat_descriptors(chunks: list[_Descriptors]) -> _Descriptors:
    if not chunks:
        empty = np.empty(0, dtype=np.uint64)
        return empty, empty.copy(), empty.copy()
    if len(chunks) == 1:
        return chunks[0]
    src, dst, sizes = zip(*chunks)
    return np.concatenate(src), np.concatenate(dst), np.concatenate(sizes)


def plan_block_descriptors(
    batches: Iterable[tuple[int, Sequence[int], Sequence[int], list[BlockCopy]]],
) -> _Descriptors:
    """Build concatenated descriptors for pre-grouped (split, src, dst, copies)."""
    chunks: list[_Descriptors] = []
    for split, src_ids, dst_ids, copies in batches:
        left, right = _physical_block_pair(list(src_ids), list(dst_ids), split)
        chunks.extend(_descriptors(copies, left, right))
    return _concat_descriptors(chunks)


def plan_transfer_descriptors(
    requests: Sequence[TransferRequest], plan: TransferPlan
) -> tuple[
    NDArray[np.uint64],
    NDArray[np.uint64],
    NDArray[np.uint64],
    list[ReqId],
    str | None,
]:
    """Apply a producer-to-consumer plan to each request atomically."""
    chunks: list[_Descriptors] = []
    err_reqs: list[ReqId] = []
    err_msg: str | None = None
    for request in requests:
        if not plan.by_group or not any(request.dst_block_ids):
            continue
        try:
            groups = list(_group_blocks(request, plan))
        except ValueError as exc:
            logger.error("req %s: %s", request.key, exc)
            err_reqs.append(request.key)
            err_msg = err_msg or str(exc)
            continue
        for copies, src, dst in groups:
            chunks.extend(_descriptors(copies, src, dst))

    return (*_concat_descriptors(chunks), err_reqs, err_msg)
