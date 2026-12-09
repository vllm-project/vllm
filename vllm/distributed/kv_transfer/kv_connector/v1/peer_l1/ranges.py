# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Map KV blocks to byte ranges in the source and destination allocations."""

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import NamedTuple

import numpy as np

from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheSpec,
    KVCacheTensor,
    compute_layer_kv_cache_shape_bytes,
    compute_layout_strides,
)
from vllm.v1.kv_cache_layout import KVCacheLayout

from .data import PeerMemory, TensorGeometry

GEOMETRY_VERSION = 2
_INVALID_ALLOCATION = (
    "Peer L1 requires a positive block count and a nonnegative int64 backing size."
)
_INVALID_GEOMETRY = (
    "Peer L1 layer geometry has an invalid shape, stride, offset, or page size."
)


class _Layer(NamedTuple):
    group: int
    ordinal: int
    spec: KVCacheSpec


def _page_segments(
    spec: KVCacheSpec, tensor: KVCacheTensor, num_blocks: int, layout: KVCacheLayout
) -> tuple[tuple[int, int], ...]:
    if num_blocks <= 0:
        raise ValueError(_INVALID_ALLOCATION)
    _, heads, states, run = compute_layer_kv_cache_shape_bytes(spec, num_blocks)
    if min(heads, states, run, tensor.layer_stride, tensor.block_stride) <= 0 or (
        heads * states * run > spec.page_size_bytes
    ):
        raise ValueError(_INVALID_GEOMETRY)
    fixed = (tensor.layer_stride, tensor.block_stride, None, None, None)
    _, _, head_stride, state_stride, _ = compute_layout_strides(
        spec, num_blocks, len(tensor.layers), layout, fixed_strides=fixed
    )
    offsets = [0]
    for stride, count in sorted(((head_stride, heads), (state_stride, states))):
        if len(offsets) == 1 and stride == run:
            run *= count
        elif count > 1:
            offsets = [base + i * stride for base in offsets for i in range(count)]
    size = spec.page_size_bytes if len(offsets) == 1 else run
    return tuple((offset, size) for offset in offsets)


def cache_geometry(
    cache: KVCacheConfig, layout: KVCacheLayout
) -> tuple[tuple[TensorGeometry, ...], ...]:
    """Describe each transferable tensor's page runs in its owner's allocation."""
    groups: list[list[TensorGeometry]] = [[] for _ in cache.kv_cache_groups]
    names = {
        name: _Layer(group_id, ordinal, spec)
        for group_id, group in enumerate(cache.kv_cache_groups)
        if group.enable_kv_transfer and group.prefix_cacheable
        for ordinal, (name, spec) in enumerate(group.kv_cache_specs.items())
    }
    for tensor in cache.kv_cache_tensors:
        layers = [names[name] for name in tensor.layers if name in names]
        if not layers:
            continue
        if len(layers) != len(tensor.layers):
            raise ValueError("Peer L1 KV tensor mixes transferable and private layers.")
        group, _, spec = layers[0]
        if (
            tensor.host_resident
            or not spec.has_layer_views
            or any(layer.group != group or layer.spec != spec for layer in layers)
        ):
            raise ValueError(
                "Peer L1 requires device layer views with a single cache group and "
                "spec per KV tensor."
            )
        groups[group].append(
            TensorGeometry(
                layers=tuple(layer.ordinal for layer in layers),
                offset=tensor.offset,
                layer_stride=tensor.layer_stride,
                block_stride=tensor.block_stride,
                runs=_page_segments(spec, tensor, cache.num_blocks, layout),
                page_bytes=spec.page_size_bytes,
            )
        )
    if sum(len(t.layers) for ts in groups for t in ts) != len(names):
        raise ValueError("Peer L1 KV geometry does not cover all transferable layers.")
    return tuple(tuple(tensors) for tensors in groups)


class Run(NamedTuple):
    layer: int
    run_index: int
    offset: int
    stride: int
    size: int


def expand_geometry(
    groups: tuple[tuple[TensorGeometry, ...], ...],
    layout: KVCacheLayout,
    num_blocks: int,
    backing_bytes: int,
) -> tuple[tuple[Run, ...], ...]:
    """Validate the advertised page runs and expand them for each layer."""
    if num_blocks <= 0 or not 0 <= backing_bytes <= np.iinfo(np.int64).max:
        raise ValueError(_INVALID_ALLOCATION)
    result = []
    for tensors in groups:
        runs: list[Run] = []
        ordinals: list[int] = []
        for tensor in tensors:
            segments = tensor.runs
            layer_stride, block_stride = tensor.layer_stride, tensor.block_stride
            if not segments or sum(size for _, size in segments) != tensor.page_bytes:
                raise ValueError("Peer L1 KV runs do not cover the page.")
            first = segments[0][0]
            last, last_size = segments[-1]
            contiguous = last + last_size - first == tensor.page_bytes
            if (
                min(len(tensor.layers), layer_stride, block_stride) <= 0
                or min(tensor.offset, first) < 0
                or any(size <= 0 for _, size in segments)
                or any(left > right for left, right in pairwise(segments))
                or (contiguous and segments != ((0, tensor.page_bytes),))
            ):
                raise ValueError(_INVALID_GEOMETRY)
            for i, layer in enumerate(tensor.layers):
                ordinals.append(layer)
                base = tensor.offset + i * layer_stride
                runs.extend(
                    Run(layer, run, base + offset, block_stride, size)
                    for run, (offset, size) in enumerate(segments)
                )
        # Block-outer runs share one stride and must fit in one block.
        # Layer-outer runs own their full extents across all blocks.
        block_outer = layout.is_block_outermost
        if block_outer and len({run.stride for run in runs}) > 1:
            raise ValueError("Peer L1 block-outer KV group mixes block strides.")
        intervals = []
        for run in runs:
            end = run.offset + run.size
            extent = end + (num_blocks - 1) * run.stride
            if extent > backing_bytes:
                raise ValueError("Peer L1 KV runs exceed the backing allocation.")
            if (end if block_outer else run.size) > run.stride:
                raise ValueError("Peer L1 KV run exceeds its block stride.")
            intervals.append((run.offset, end if block_outer else extent))
        intervals.sort()
        if sorted(ordinals) != list(range(len(ordinals))):
            raise ValueError("Peer L1 KV layer ordinals must be dense and unique.")
        if any(end > start for (_, end), (start, _) in zip(intervals, intervals[1:])):
            raise ValueError("Peer L1 KV byte ranges overlap.")
        result.append(tuple(sorted(runs)))
    return tuple(result)


class ByteRanges(NamedTuple):
    source: np.ndarray
    target: np.ndarray
    sizes: np.ndarray

    @classmethod
    def from_ranges(cls, ranges: Sequence[tuple[int, int, int]]) -> "ByteRanges":
        return cls(*np.asarray(ranges, dtype=np.int64).reshape(-1, 3).T.copy())

    @classmethod
    def join(cls, ranges: Sequence["ByteRanges"]) -> "ByteRanges":
        if not ranges:
            return cls.from_ranges(())
        if len(ranges) == 1:
            return ranges[0]
        return cls(*(np.concatenate(column) for column in zip(*ranges, strict=True)))

    def slice(self, start: int, end: int) -> "ByteRanges":
        return ByteRanges(
            self.source[start:end], self.target[start:end], self.sizes[start:end]
        )

    def coalesce(self, limit: int | None = None) -> "ByteRanges":
        """Merge ranges that are adjacent at both ends of the copy, then split them to
        fit the byte limit.
        """
        if not self.sizes.size:
            return self
        source, target, sizes = self
        ends = (
            np.flatnonzero(
                (source[:-1] + sizes[:-1] != source[1:])
                | (target[:-1] + sizes[:-1] != target[1:])
            )
            + 1
        )
        starts = np.r_[0, ends]
        sizes = np.add.reduceat(sizes, starts)
        source, target = source[starts], target[starts]
        if limit is not None and sizes.max() > limit:
            counts = (sizes - 1) // limit + 1
            starts = counts.cumsum() - counts
            # Offset each split from the start of its original range.
            delta = (np.arange(counts.sum()) - np.repeat(starts, counts)) * limit
            return ByteRanges(
                np.repeat(source, counts) + delta,
                np.repeat(target, counts) + delta,
                np.minimum(np.repeat(sizes, counts) - delta, limit),
            )
        return ByteRanges(source, target, sizes)


class _PairedRange(NamedTuple):
    source_offset: int
    target_offset: int
    source_stride: int
    target_stride: int
    size: int


class _RangeColumns(NamedTuple):
    source_offset: np.ndarray
    target_offset: np.ndarray
    source_stride: np.ndarray
    target_stride: np.ndarray
    size: np.ndarray


@dataclass(frozen=True)
class RangePlan:
    num_source_blocks: int
    num_target_blocks: int
    groups: tuple[_RangeColumns, ...]

    @classmethod
    def pair(cls, source: PeerMemory, target: PeerMemory) -> "RangePlan":
        def expand(member: PeerMemory):
            return expand_geometry(
                member.geometry,
                KVCacheLayout[member.layout],
                member.num_blocks,
                member.backing_bytes,
            )

        if (
            len(source.geometry) != len(target.geometry)
            or source.layout != target.layout
        ):
            raise ValueError("Peer L1 source and target KV geometries differ.")
        groups = []
        for sources, targets in zip(expand(source), expand(target), strict=True):
            if len(sources) != len(targets):
                raise ValueError(
                    "Peer L1 source and target have different numbers of KV runs."
                )
            pairs = []
            for src, dst in zip(sources, targets, strict=True):
                if (
                    src.layer != dst.layer
                    or src.run_index != dst.run_index
                    or src.size != dst.size
                ):
                    raise ValueError(
                        "Peer L1 source and target logical KV runs differ."
                    )
                pairs.append(
                    _PairedRange(
                        src.offset, dst.offset, src.stride, dst.stride, src.size
                    )
                )
            merged: list[_PairedRange] = []
            for pair in sorted(pairs):
                if merged:
                    previous = merged[-1]
                    if (
                        previous.source_offset + previous.size == pair.source_offset
                        and previous.target_offset + previous.size == pair.target_offset
                        and previous.source_stride == pair.source_stride
                        and previous.target_stride == pair.target_stride
                    ):
                        merged[-1] = previous._replace(size=previous.size + pair.size)
                        continue
                merged.append(pair)
            groups.append(
                _RangeColumns(*np.asarray(merged, dtype=np.int64).reshape(-1, 5).T)
            )
        return cls(source.num_blocks, target.num_blocks, tuple(groups))

    def ranges(
        self, blocks: Sequence[tuple[int, int, int]], limit: int | None = None
    ) -> ByteRanges:
        group_ids, source, target = np.asarray(blocks, dtype=np.int64).reshape(-1, 3).T
        if (
            np.any((source <= 0) | (source >= self.num_source_blocks))
            or np.any((target <= 0) | (target >= self.num_target_blocks))
            or np.any((group_ids < 0) | (group_ids >= len(self.groups)))
        ):
            raise ValueError("Peer L1 copy block ID is outside its memory session.")
        ranges = []
        for group in np.unique(group_ids):
            mask = group_ids == group
            columns = self.groups[group]
            if not columns.size.size:
                raise ValueError("Peer L1 copy group has no byte runs.")
            ranges.append(
                ByteRanges(
                    (
                        source[mask, None] * columns.source_stride
                        + columns.source_offset
                    ).ravel(),
                    (
                        target[mask, None] * columns.target_stride
                        + columns.target_offset
                    ).ravel(),
                    np.tile(columns.size, mask.sum()),
                )
            )
        return ByteRanges.join(ranges).coalesce(limit)
