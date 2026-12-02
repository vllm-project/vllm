# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Describe rank-local KV placement and pair logical byte runs for both movers."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import prod
from typing import NamedTuple

import numpy as np

from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    compute_layer_kv_cache_shape_bytes,
    compute_layout_strides_from_shape,
    compute_page_runs,
)
from vllm.v1.kv_cache_layout import KVCacheLayout

from .data import PeerMemory, TensorGeometry

GEOMETRY_VERSION = 1


def cache_geometry(cache: KVCacheConfig) -> tuple[tuple[TensorGeometry, ...], ...]:
    groups: list[list[TensorGeometry]] = [[] for _ in cache.kv_cache_groups]
    names = {
        name: (group_id, ordinal, spec)
        for group_id, group in enumerate(cache.kv_cache_groups)
        if group.enable_kv_transfer and group.prefix_cacheable
        for ordinal, (name, spec) in enumerate(group.kv_cache_specs.items())
    }
    for tensor in cache.kv_cache_tensors:
        if not any(name in names for name in tensor.layers):
            continue
        if any(name not in names for name in tensor.layers):
            raise ValueError("Peer L1 KV tensor mixes transferable and private layers")
        group, _, spec = names[tensor.layers[0]]
        if (
            tensor.host_resident
            or not spec.has_layer_views
            or any(
                (other_group, other_spec) != (group, spec)
                for other_group, _, other_spec in (
                    names[name] for name in tensor.layers
                )
            )
        ):
            raise ValueError("Peer L1 KV tensor has ambiguous layer geometry")
        _, heads, states, content = compute_layer_kv_cache_shape_bytes(spec, 1)
        groups[group].append(
            TensorGeometry(
                tuple(names[name][1] for name in tensor.layers),
                tensor.offset,
                tensor.layer_stride,
                tensor.block_stride,
                (heads, states, content),
                spec.page_size_bytes,
            )
        )
    if sum(len(t.layers) for ts in groups for t in ts) != len(names):
        raise ValueError("Peer L1 KV geometry does not cover all transferable layers")
    return tuple(tuple(tensors) for tensors in groups)


class Run(NamedTuple):
    layer: int
    run: int
    offset: int
    stride: int
    size: int


def expand_geometry(
    groups: tuple[tuple[TensorGeometry, ...], ...],
    layout: KVCacheLayout,
    rows: int,
    backing_bytes: int,
) -> tuple[tuple[Run, ...], ...]:
    if rows <= 0 or not 0 <= backing_bytes <= np.iinfo(np.int64).max:
        raise ValueError("Peer L1 invalid KV backing size or block count")
    result = []
    for tensors in groups:
        runs: list[Run] = []
        ordinals: list[int] = []
        for tensor in tensors:
            layers = len(tensor.layers)
            heads, states, content = tensor.shape
            layer_stride, block_stride = tensor.layer_stride, tensor.block_stride
            if (
                min(layers, heads, states, content, layer_stride, block_stride) <= 0
                or tensor.offset < 0
                or tensor.page_bytes < prod(tensor.shape)
            ):
                raise ValueError("Peer L1 invalid KV tensor geometry")
            shape = (layers, rows, heads, states, content)
            strides = compute_layout_strides_from_shape(
                shape, layout, (layer_stride, block_stride, None, None, None)
            )
            segments = compute_page_runs(heads, states, content, strides[2], strides[3])
            if not segments:
                segments = ((0, tensor.page_bytes),)
            elif sum(size for _, size in segments) != tensor.page_bytes:
                raise ValueError("Peer L1 KV runs do not cover the page")

            ordinals.extend(tensor.layers)
            runs.extend(
                Run(
                    layer,
                    run,
                    tensor.offset + i * layer_stride + offset,
                    block_stride,
                    size,
                )
                for i, layer in enumerate(tensor.layers)
                for run, (offset, size) in enumerate(segments)
            )
        # Block-outer runs share one stride and must fit in one block.
        # Layer-outer runs own their full extents across all blocks.
        block_outer = layout.is_block_outermost
        if block_outer and len({run.stride for run in runs}) > 1:
            raise ValueError("Peer L1 KV group has ambiguous geometry")
        intervals = []
        for run in runs:
            end = run.offset + run.size
            extent = end + (rows - 1) * run.stride
            if extent > backing_bytes:
                raise ValueError("Peer L1 KV runs exceed the backing allocation")
            if (end if block_outer else run.size) > run.stride:
                raise ValueError("Peer L1 KV run exceeds its block stride")
            intervals.append((run.offset, end if block_outer else extent))
        intervals.sort()
        if sorted(ordinals) != list(range(len(ordinals))) or any(
            end > start for (_, end), (start, _) in zip(intervals, intervals[1:])
        ):
            raise ValueError("Peer L1 KV group has ambiguous geometry")
        result.append(tuple(sorted(runs)))
    return tuple(result)


class ByteRanges(NamedTuple):
    source: np.ndarray
    target: np.ndarray
    sizes: np.ndarray

    @classmethod
    def from_rows(cls, rows: Sequence[tuple[int, int, int]]) -> "ByteRanges":
        return cls(*np.asarray(rows, dtype=np.int64).reshape(-1, 3).T.copy())

    @classmethod
    def join(cls, ranges: Sequence["ByteRanges"]) -> "ByteRanges":
        if not ranges:
            return cls.from_rows(())
        if len(ranges) == 1:
            return ranges[0]
        return cls(*(np.concatenate(column) for column in zip(*ranges, strict=True)))

    def slice(self, start: int, end: int) -> "ByteRanges":
        return ByteRanges(
            self.source[start:end], self.target[start:end], self.sizes[start:end]
        )

    def coalesce(self, limit: int | None = None) -> "ByteRanges":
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
            delta = (np.arange(counts.sum()) - np.repeat(starts, counts)) * limit
            return ByteRanges(
                np.repeat(source, counts) + delta,
                np.repeat(target, counts) + delta,
                np.minimum(np.repeat(sizes, counts) - delta, limit),
            )
        return ByteRanges(source, target, sizes)


@dataclass(frozen=True)
class RangePlan:
    source_rows: int
    target_rows: int
    # Columns are source offset, target offset, source stride, target stride, size.
    groups: tuple[np.ndarray, ...]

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
            raise ValueError("Peer L1 source and target KV geometry differ")
        groups = []
        for sources, targets in zip(expand(source), expand(target), strict=True):
            if len(sources) != len(targets):
                raise ValueError("Peer L1 source and target KV runs differ")
            pairs = []
            for src, dst in zip(sources, targets, strict=True):
                if src[:2] != dst[:2] or src.size != dst.size:
                    raise ValueError("Peer L1 source and target logical KV runs differ")
                pairs.append((src.offset, dst.offset, src.stride, dst.stride, src.size))
            merged: list[tuple[int, int, int, int, int]] = []
            for s, d, ss, ds, size in sorted(pairs):
                if merged:
                    ps, pd, pss, pds, length = merged[-1]
                    if (ps + length, pd + length, pss, pds) == (s, d, ss, ds):
                        merged[-1] = (ps, pd, ss, ds, length + size)
                        continue
                merged.append((s, d, ss, ds, size))
            groups.append(np.asarray(merged, dtype=np.int64).reshape(-1, 5).T)
        return cls(source.num_blocks, target.num_blocks, tuple(groups))

    def ranges(
        self, blocks: Sequence[tuple[int, int, int]], limit: int | None = None
    ) -> ByteRanges:
        group_ids, source, target = np.asarray(blocks, dtype=np.int64).reshape(-1, 3).T
        if (
            np.any((source <= 0) | (source >= self.source_rows))
            or np.any((target <= 0) | (target >= self.target_rows))
            or np.any((group_ids < 0) | (group_ids >= len(self.groups)))
        ):
            raise ValueError("Peer L1 copy row is outside its memory session")
        ranges = []
        for group in np.unique(group_ids):
            mask = group_ids == group
            so, to, ss, ts, sizes = self.groups[group]
            if not sizes.size:
                raise ValueError("Peer L1 copy group has no byte runs")
            ranges.append(
                ByteRanges(
                    (source[mask, None] * ss + so).ravel(),
                    (target[mask, None] * ts + to).ravel(),
                    np.tile(sizes, mask.sum()),
                )
            )
        return ByteRanges.join(ranges).coalesce(limit)
