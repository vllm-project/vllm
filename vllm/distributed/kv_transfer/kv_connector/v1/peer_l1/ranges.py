# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Map KV blocks to byte ranges in the source and destination allocations."""

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import NamedTuple

import numpy as np

from vllm.v1.kv_cache_layout import KVCacheLayout

from .data import Geometry, PeerMemory

GEOMETRY_VERSION = 3
_INVALID_ALLOCATION = (
    "Peer L1 requires a positive block count and a nonnegative int64 backing size."
)
_INVALID_GEOMETRY = (
    "Peer L1 layer geometry has an invalid shape, stride, offset, or page size."
)


class Run(NamedTuple):
    layer: int
    run_index: int
    offset: int
    stride: int
    size: int


def expand_geometry(
    groups: Geometry,
    layout: KVCacheLayout,
    num_blocks: int,
    backing_bytes: int,
) -> tuple[tuple[Run, ...], ...]:
    """Validate the advertised page runs and expand them for each layer."""
    if num_blocks <= 0 or not 0 <= backing_bytes <= np.iinfo(np.int64).max:
        raise ValueError(_INVALID_ALLOCATION)
    result = []
    for layers in groups:
        runs: list[Run] = []
        for layer, spans in enumerate(layers):
            if not spans or any(a[0] >= b[0] for a, b in pairwise(spans)):
                raise ValueError(_INVALID_GEOMETRY)
            runs.extend(Run(layer, i, *span) for i, span in enumerate(spans))
        # Block-outer runs share one stride and must fit in one block.
        # Layer-outer runs own their full extents across all blocks.
        block_outer = layout.is_block_outermost
        if block_outer and len({run.stride for run in runs}) > 1:
            raise ValueError("Peer L1 block-outer KV group mixes block strides.")
        intervals = []
        for run in runs:
            if run.offset < 0 or run.size <= 0 or run.stride <= 0:
                raise ValueError(_INVALID_GEOMETRY)
            end = run.offset + run.size
            extent = end + (num_blocks - 1) * run.stride
            if extent > backing_bytes:
                raise ValueError("Peer L1 KV runs exceed the backing allocation.")
            if (end if block_outer else run.size) > run.stride:
                raise ValueError("Peer L1 KV run exceeds its block stride.")
            intervals.append((run.offset, end if block_outer else extent))
        intervals.sort()
        if any(end > start for (_, end), (start, _) in zip(intervals, intervals[1:])):
            raise ValueError("Peer L1 KV byte ranges overlap.")
        result.append(tuple(runs))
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
