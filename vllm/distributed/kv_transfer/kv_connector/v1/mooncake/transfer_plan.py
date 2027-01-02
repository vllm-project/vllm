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
_UINT64_MAX = (1 << 64) - 1


def _max_block_id(offset: int, stride: int, size: int) -> int:
    """Largest physical block ID whose [offset + id*stride, +size] fits in uint64."""
    if offset < 0 or stride < 0 or size < 0:
        return -1
    limit = _UINT64_MAX - offset - size
    if limit < 0:
        return -1
    if stride == 0:
        return _UINT64_MAX
    return limit // stride


@dataclass(frozen=True, slots=True)
class _CopyBatch:
    """Contiguous homogeneous BlockCopy segment preserving copy-major order."""

    contiguous: bool
    src_offsets: NDArray[np.uint64]
    dst_offsets: NDArray[np.uint64]
    src_strides: NDArray[np.uint64]
    dst_strides: NDArray[np.uint64]
    sizes: NDArray[np.uint64]
    max_src_block: int
    max_dst_block: int


def _compile_copy_batches(copies: Sequence[BlockCopy]) -> tuple[_CopyBatch, ...]:
    """Group adjacent contiguous vs strided copies for vectorized broadcasting."""
    if not copies:
        return ()
    batches: list[_CopyBatch] = []
    start = 0
    while start < len(copies):
        contig = (
            copies[start].size == copies[start].src_stride == copies[start].dst_stride
        )
        end = start + 1
        while (
            end < len(copies)
            and (copies[end].size == copies[end].src_stride == copies[end].dst_stride)
            == contig
        ):
            end += 1
        seg = copies[start:end]
        batches.append(
            _CopyBatch(
                contiguous=contig,
                src_offsets=np.array([c.src for c in seg], dtype=np.uint64),
                dst_offsets=np.array([c.dst for c in seg], dtype=np.uint64),
                src_strides=np.array([c.src_stride for c in seg], dtype=np.uint64),
                dst_strides=np.array([c.dst_stride for c in seg], dtype=np.uint64),
                sizes=np.array([c.size for c in seg], dtype=np.uint64),
                max_src_block=min(
                    _max_block_id(c.src, c.src_stride, c.size) for c in seg
                ),
                max_dst_block=min(
                    _max_block_id(c.dst, c.dst_stride, c.size) for c in seg
                ),
            )
        )
        start = end
    return tuple(batches)


@dataclass(frozen=True, slots=True)
class TransferPlan:
    # Groups can share a copy only if both physical ranges match.
    by_group: _GroupCopies
    splits: tuple[int, ...]
    mamba_groups: frozenset[int] = frozenset()
    remapped: bool = False
    compiled_by_group: tuple[
        tuple[tuple[_GroupPair, ...], tuple[_CopyBatch, ...]], ...
    ] = field(init=False, compare=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "compiled_by_group",
            tuple(
                (pairs, _compile_copy_batches(copies))
                for pairs, copies in self.by_group.items()
            ),
        )


@dataclass(slots=True)
class PreparedBlockPair:
    """Normalized physical block pair with lazily computed contiguous runs."""

    src: NDArray[np.uint64]
    dst: NDArray[np.uint64]
    max_src: int = field(init=False)
    max_dst: int = field(init=False)
    _runs: tuple[NDArray[np.uint64], NDArray[np.uint64], NDArray[np.uint64]] | None = (
        None
    )

    def __post_init__(self) -> None:
        if len(self.src):
            self.max_src = int(self.src.max())
            self.max_dst = int(self.dst.max())
        else:
            self.max_src = -1
            self.max_dst = -1

    def runs(
        self,
    ) -> tuple[NDArray[np.uint64], NDArray[np.uint64], NDArray[np.uint64]]:
        if self._runs is None:
            starts, lengths = _contiguous_runs(self.src, self.dst)
            self._runs = (
                self.src[starts],
                self.dst[starts],
                lengths.astype(np.uint64),
            )
        return self._runs


def validate_block_pair_bounds(
    pair: PreparedBlockPair, copies: Sequence[BlockCopy]
) -> None:
    """Ensure every copy's [base + block*stride, +size] fits in uint64."""
    if not len(pair.src):
        return
    for copy in copies:
        if pair.max_src > _max_block_id(
            copy.src, copy.src_stride, copy.size
        ) or pair.max_dst > _max_block_id(copy.dst, copy.dst_stride, copy.size):
            raise ValueError("Transfer address overflows uint64")


@dataclass(frozen=True, slots=True)
class TransferLayout:
    """One endpoint's registered layout, independent of request metadata."""

    tp: tuple[int, int]
    pp_size: int
    requires_draft_context_kv: bool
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
            meta.physical_blocks_per_group,
            layers,
            layer_views,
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


def _normalize_paired_block_arrays(
    src_ids: NDArray[np.int64], dst_ids: NDArray[np.int64]
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Reverse jointly descending consecutive runs without changing block pairs."""
    if len(src_ids) < 2:
        return src_ids, dst_ids
    descending = (np.diff(src_ids) == -1) & (np.diff(dst_ids) == -1)
    if not descending.any():
        return src_ids, dst_ids
    if descending.all():
        return src_ids[::-1], dst_ids[::-1]
    boundaries = np.flatnonzero(np.diff(descending, prepend=False, append=False))
    src_out, dst_out = src_ids.copy(), dst_ids.copy()
    for start, stop in boundaries.reshape(-1, 2):
        # A run of descending edges covers one more block than edges.
        src_out[start : stop + 1] = src_out[start : stop + 1][::-1]
        dst_out[start : stop + 1] = dst_out[start : stop + 1][::-1]
    return src_out, dst_out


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
    if consumer.requires_draft_context_kv and not producer.requires_draft_context_kv:
        raise ValueError(
            "Missing draft context KV. Configure the same drafter on prefill."
        )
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
    src_ids: Sequence[int] | NDArray[np.integer],
    dst_ids: Sequence[int] | NDArray[np.integer],
    split: int,
) -> tuple[NDArray[np.uint64], NDArray[np.uint64]]:
    """Normalize logical pairs before expanding consecutive kernel blocks."""
    if len(src_ids) == 0:
        empty = np.empty(0, dtype=np.uint64)
        return empty, empty
    try:
        src_raw = np.asarray(src_ids, dtype=np.int64)
        dst_raw = np.asarray(dst_ids, dtype=np.int64)
    except OverflowError as exc:
        raise ValueError("Block ID out of int64 range") from exc
    if (src_raw < 0).any() or (dst_raw < 0).any():
        raise ValueError("Block IDs must be non-negative")
    src_norm, dst_norm = _normalize_paired_block_arrays(src_raw, dst_raw)
    if split == 1:
        return (
            src_norm.astype(np.uint64, copy=False),
            dst_norm.astype(np.uint64, copy=False),
        )
    max_logical = (np.iinfo(np.int64).max - (split - 1)) // split
    if (src_norm > max_logical).any() or (dst_norm > max_logical).any():
        raise ValueError("Block ID overflows physical block expansion")
    return (
        expand_block_ids(src_norm, split).astype(np.uint64, copy=False),
        expand_block_ids(dst_norm, split).astype(np.uint64, copy=False),
    )


def prepare_block_pair(
    src_ids: Sequence[int] | NDArray[np.integer],
    dst_ids: Sequence[int] | NDArray[np.integer],
    split: int,
) -> PreparedBlockPair:
    """Normalize and expand a block pair once for reuse across layers."""
    src, dst = _physical_block_pair(src_ids, dst_ids, split)
    return PreparedBlockPair(src, dst)


def _group_blocks(
    request: TransferRequest,
    plan: TransferPlan,
) -> Iterator[tuple[tuple[_CopyBatch, ...], PreparedBlockPair]]:
    """Pair each group's suffix before combining groups that share copies."""
    source, target = request.src_block_ids, request.dst_block_ids
    if not plan.remapped and not (len(source) == len(target) == len(plan.splits)):
        raise ValueError("KV group count mismatch")
    for pairs, batches in plan.compiled_by_group:
        src_parts: list[NDArray[np.uint64]] = []
        dst_parts: list[NDArray[np.uint64]] = []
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
                src_parts.append(left)
                dst_parts.append(right)
        if src_parts:
            if len(src_parts) == 1:
                pair = PreparedBlockPair(src_parts[0], dst_parts[0])
            else:
                pair = PreparedBlockPair(
                    np.concatenate(src_parts), np.concatenate(dst_parts)
                )
            for batch in batches:
                if (
                    pair.max_src > batch.max_src_block
                    or pair.max_dst > batch.max_dst_block
                ):
                    raise ValueError("Transfer address overflows uint64")
            yield batches, pair


def _descriptors_from_batches(
    batches: Sequence[_CopyBatch], pair: PreparedBlockPair
) -> Iterator[_Descriptors]:
    src = pair.src
    dst = pair.dst
    num_blocks = len(src)
    for batch in batches:
        if pair.max_src > batch.max_src_block or pair.max_dst > batch.max_dst_block:
            raise ValueError("Transfer address overflows uint64")
        n_copies = len(batch.sizes)
        if batch.contiguous:
            left, right, counts = pair.runs()
            if n_copies == 1:
                yield (
                    left * batch.src_strides[0] + batch.src_offsets[0],
                    right * batch.dst_strides[0] + batch.dst_offsets[0],
                    counts * batch.sizes[0],
                )
            else:
                yield (
                    (
                        batch.src_strides[:, None] * left[None, :]
                        + batch.src_offsets[:, None]
                    ).ravel(),
                    (
                        batch.dst_strides[:, None] * right[None, :]
                        + batch.dst_offsets[:, None]
                    ).ravel(),
                    (batch.sizes[:, None] * counts[None, :]).ravel(),
                )
        elif n_copies == 1:
            yield (
                src * batch.src_strides[0] + batch.src_offsets[0],
                dst * batch.dst_strides[0] + batch.dst_offsets[0],
                np.full(num_blocks, batch.sizes[0], dtype=np.uint64),
            )
        else:
            yield (
                (
                    batch.src_strides[:, None] * src[None, :]
                    + batch.src_offsets[:, None]
                ).ravel(),
                (
                    batch.dst_strides[:, None] * dst[None, :]
                    + batch.dst_offsets[:, None]
                ).ravel(),
                np.repeat(batch.sizes, num_blocks),
            )


def _concat_descriptors(chunks: list[_Descriptors]) -> _Descriptors:
    if not chunks:
        empty = np.empty(0, dtype=np.uint64)
        return empty, empty.copy(), empty.copy()
    if len(chunks) == 1:
        return chunks[0]
    src, dst, sizes = zip(*chunks)
    return np.concatenate(src), np.concatenate(dst), np.concatenate(sizes)


def plan_prepared_block_descriptors(
    batches: Iterable[tuple[PreparedBlockPair, Sequence[BlockCopy]]],
) -> _Descriptors:
    """Build concatenated descriptors from pre-normalized block pairs."""
    chunks: list[_Descriptors] = []
    for pair, copies in batches:
        if not len(pair.src) or not copies:
            continue
        if len(copies) == 1:
            copy = copies[0]
            if pair.max_src > _max_block_id(
                copy.src, copy.src_stride, copy.size
            ) or pair.max_dst > _max_block_id(copy.dst, copy.dst_stride, copy.size):
                raise ValueError("Transfer address overflows uint64")
            if copy.size == copy.src_stride == copy.dst_stride:
                left, right, counts = pair.runs()
                chunks.append(
                    (
                        left * np.uint64(copy.src_stride) + np.uint64(copy.src),
                        right * np.uint64(copy.dst_stride) + np.uint64(copy.dst),
                        counts * np.uint64(copy.size),
                    )
                )
            else:
                chunks.append(
                    (
                        pair.src * np.uint64(copy.src_stride) + np.uint64(copy.src),
                        pair.dst * np.uint64(copy.dst_stride) + np.uint64(copy.dst),
                        np.full(len(pair.src), copy.size, dtype=np.uint64),
                    )
                )
        else:
            chunks.extend(
                _descriptors_from_batches(_compile_copy_batches(copies), pair)
            )
    return _concat_descriptors(chunks)


def plan_block_descriptors(
    batches: Iterable[tuple[int, Sequence[int], Sequence[int], list[BlockCopy]]],
) -> _Descriptors:
    """Build concatenated descriptors for pre-grouped (split, src, dst, copies)."""
    return plan_prepared_block_descriptors(
        (prepare_block_pair(src_ids, dst_ids, split), copies)
        for split, src_ids, dst_ids, copies in batches
    )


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
        for batches, pair in groups:
            chunks.extend(_descriptors_from_batches(batches, pair))

    return (*_concat_descriptors(chunks), err_reqs, err_msg)
