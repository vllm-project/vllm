# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Adapted from vllm-project/vllm-ascend
# (vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/).
"""Store keys and tensor layouts for MooncakeStoreConnector."""

import hashlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import NamedTuple

import numpy as np
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.ssm_conv_transfer_utils import (
    derive_mamba_conv_split,
)
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import is_non_overlapping_and_dense
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.kv_cache_interface import AttentionSpec, MambaSpec, group_kernel_blocks
from vllm.v1.kv_cache_layout import KVCacheLayout


def _token_unit_geometry(
    kernel_cache: torch.Tensor, num_blocks: int, block_size: int, row_unit: int
) -> tuple[int, int, int] | None:
    """(unit stride, unit bytes, tokens per unit) of the token runs of a layer
    view inside one manager block, else None (tails of it stay whole blocks).

    - Kernel-block view (`ratio` kernel blocks per manager block): a kernel
      block holds a fixed run of consecutive tokens, so the first rows of a
      block are its first kernel blocks whatever the layout inside one (e.g.
      MXFP4 indexer values and scales).
    - Manager-block view `[blocks, (1,) block_size, C]` with dense rows (a
      packed block row): `row_unit` consecutive rows are one unit. Rows are
      tokens in `row_unit`-token kernel pages, so the runs hold whole pages
      whatever their inner layout as long as a page is at most `row_unit`
      rows.
    """
    if kernel_cache.dim() < 2 or kernel_cache.shape[0] % num_blocks:
        return None
    ratio = kernel_cache.shape[0] // num_blocks
    elem = kernel_cache.element_size()
    if ratio > 1:
        if block_size % ratio:
            return None
        unit = kernel_cache[0]
        unit_stride = kernel_cache.stride(0) * elem
        tokens = block_size // ratio
    else:
        block = kernel_cache[0]
        dims = [d for d in range(block.dim()) if block.shape[d] != 1]
        if (
            row_unit <= 0
            or block_size % row_unit
            or not dims
            or block.shape[dims[0]] != block_size
        ):
            return None
        row = block.select(dims[0], 0)
        row_bytes = row.numel() * elem
        if not is_non_overlapping_and_dense(row) or (
            block.stride(dims[0]) * elem != row_bytes
        ):
            return None
        unit = block.narrow(dims[0], 0, row_unit)
        unit_stride = row_unit * row_bytes
        tokens = row_unit
    unit_len = (sum((n - 1) * s for n, s in zip(unit.shape, unit.stride())) + 1) * elem
    if not 0 < unit_len <= unit_stride:
        return None
    return unit_stride, unit_len, tokens


def _schema_fingerprint(parts: tuple[object, ...]) -> str:
    return hashlib.sha256(repr(parts).encode()).hexdigest()[:16]


@dataclass(slots=True)
class KeyMetadata:
    """Metadata for constructing pool keys."""

    model_name: str
    tp_rank: int
    pcp_rank: int
    dcp_rank: int
    # Global layer range [start, end) of the KV a key holds.
    layer_range: tuple[int, int]
    group_id: int = 0
    # Optional namespace prepended to every key. Lets separate deployments
    # share one Mooncake master without colliding on identical block hashes.
    # Empty (the default) keeps keys byte-identical to the unprefixed format.
    cache_prefix: str = ""
    # Complete namespace for an opt-in Store payload format; empty for the
    # rank-local format.
    store_namespace: str = ""


@dataclass(order=True, slots=True)
class PoolKey:
    """Key for addressing KV cache blocks in the distributed store."""

    key_metadata: KeyMetadata
    chunk_hash: str

    def __hash__(self):
        return hash(
            (
                self.key_metadata.cache_prefix,
                self.key_metadata.model_name,
                self.key_metadata.store_namespace,
                self.key_metadata.tp_rank,
                self.key_metadata.pcp_rank,
                self.key_metadata.dcp_rank,
                self.key_metadata.layer_range,
                self.key_metadata.group_id,
                self.chunk_hash,
            )
        )

    @staticmethod
    def build_prefix(
        key_metadata: KeyMetadata,
        *,
        tp_rank: int | None = None,
        pcp_rank: int | None = None,
        dcp_rank: int | None = None,
    ) -> str:
        """Return the stable prefix for a Mooncake pool key."""
        prefix = f"{key_metadata.cache_prefix}@" if key_metadata.cache_prefix else ""
        start, end = key_metadata.layer_range
        return (
            f"{prefix}"
            f"{key_metadata.model_name}"
            f"{key_metadata.store_namespace}"
            f"@tp_rank:{key_metadata.tp_rank if tp_rank is None else tp_rank}"
            f"@pcp{key_metadata.pcp_rank if pcp_rank is None else pcp_rank}"
            f"@dcp{key_metadata.dcp_rank if dcp_rank is None else dcp_rank}"
            f"@layers:{start}-{end}"
            f"@group:{key_metadata.group_id}"
        )

    @staticmethod
    def build_key_string(key_prefix: str, chunk_hash: str) -> str:
        return f"{key_prefix}@{chunk_hash}"

    @staticmethod
    def build_key_strings(
        key_prefixes: Sequence[str], chunk_hashes: Sequence[str]
    ) -> list[str]:
        """`build_key_string` for every hash, each across all prefixes
        (hash-major: the prefixes of one hash are adjacent)."""
        return [f"{p}@{h}" for h in chunk_hashes for p in key_prefixes]

    def to_string(self) -> str:
        return self.build_key_string(
            self.build_prefix(self.key_metadata), self.chunk_hash
        )


StoreShardId = int
# Physical ranks encoded in a rank-local key: (TP, PCP, DCP).
RankNamespace = tuple[int, int, int]


class StoreLayout:
    """Store payload layout for one KV-cache group on one local TP rank."""

    store_format = "rank_local"

    def __init__(self, block_size: int, hash_block_size: int) -> None:
        self.block_size = block_size
        self.hash_block_size = hash_block_size

    @property
    def local_shard_ids(self) -> tuple[StoreShardId, ...]:
        """Store objects contributed or consumed by this local rank."""
        raise NotImplementedError

    def key_for(self, shard_id: StoreShardId, chunk_hash: BlockHash) -> str:
        raise NotImplementedError

    def lookup_key_prefixes(
        self,
        rank_namespaces: Sequence[RankNamespace],
    ) -> tuple[str, ...]:
        """Prefixes that must exist for a logical block to be reusable."""
        raise NotImplementedError

    def register_kv_caches(
        self,
        kv_caches: Sequence[torch.Tensor],
        num_blocks: int,
        layer_names: Sequence[str] | None = None,
    ) -> None:
        """Build descriptors from the local KV cache tensors, which may hold
        several kernel blocks per manager block. `layer_names` names each
        tensor's layer; layouts with layer ranges need it."""
        raise NotImplementedError

    def prepare_values(
        self,
        chunks: Sequence[tuple[int, int]],
        block_ids: list[int],
        shard_ids: Sequence[StoreShardId],
    ) -> tuple[list[list[int]], list[list[int]], list[int]]:
        """Build Store multi-buffer descriptors for logical chunks."""
        raise NotImplementedError


@dataclass(frozen=True, slots=True)
class LayerRangeObjects:
    """A cache group's blocks stored as one object per layer range.

    `metadata[i]` keys the object of range `i`. `layers` maps each layer name
    to the index of the range whose object holds it and to its position in the
    Store object order, which is the same for every KV cache layout.
    """

    metadata: tuple[KeyMetadata, ...]
    layers: Mapping[str, tuple[int, int]]


def _object_order(
    range_objects: LayerRangeObjects,
    num_caches: int,
    layer_names: Sequence[str] | None,
) -> list[tuple[int, int]]:
    """(Cache index, range index) of each KV cache tensor in Store object
    order. The views of one layer keep their order."""
    if layer_names is None or len(layer_names) != num_caches:
        raise ValueError("Store layer ranges need the layer name of each KV cache")
    slots = [range_objects.layers[name] for name in layer_names]
    if len({range_index for range_index, _ in slots}) != len(range_objects.metadata):
        raise ValueError("No KV cache for some Store layer ranges")
    order = sorted(range(num_caches), key=lambda index: slots[index])
    return [(index, slots[index][0]) for index in order]


def _layer_block_segments(
    cache: torch.Tensor, num_blocks: int
) -> list[tuple[int, int, int]]:
    """Gapless byte runs of one layer's block, as (address in block 0, block
    stride, length).

    A manager block is a run of consecutive kernel blocks, so it is one run
    whenever each kernel block is. This is decided before grouping: tail
    padding in every kernel block makes the grouped block non-dense although
    no other block's data sits in the gaps.
    """
    block_compact = is_non_overlapping_and_dense(cache[0])
    cache = group_kernel_blocks(cache, num_blocks)
    element_size = cache.element_size()
    if not block_compact:
        # One run per head, copying only that head's block (in a
        # block-outermost buffer the block stride spans every head).
        segments = []
        for head_idx in range(cache.shape[1]):
            head_cache = cache[:, head_idx]
            assert is_non_overlapping_and_dense(head_cache[0])
            segments.append(
                (
                    head_cache.data_ptr(),
                    head_cache.stride(0) * element_size,
                    head_cache[0].numel() * element_size,
                )
            )
        return segments
    # Up to the last byte of this layer's block: a grouped manager block can
    # be compact yet gapped by kernel-block tail padding.
    block = cache[0]
    block_bytes = (
        sum((n - 1) * s for n, s in zip(block.shape, block.stride())) + 1
    ) * element_size
    return [(cache.data_ptr(), cache.stride(0) * element_size, block_bytes)]


class RankLocalStoreLayout(StoreLayout):
    """Rank-local Store payload stored as one object per layer range, holding
    its layers' blocks in Store object order without the padding between
    layers."""

    def __init__(
        self,
        block_size: int,
        hash_block_size: int,
        range_objects: LayerRangeObjects,
    ) -> None:
        super().__init__(block_size, hash_block_size)
        self.range_objects = range_objects
        self._key_prefixes = [PoolKey.build_prefix(m) for m in range_objects.metadata]
        self._shard_ids = tuple(range(len(self._key_prefixes)))
        # Per range: block-0 addresses and block strides of its segments as
        # arrays, and their lengths.
        self._range_segments: list[tuple[np.ndarray, np.ndarray, list[int]]] = []
        # Tail rows (`store_tail_rows`): per range, per segment, the token-unit
        # runs of each layer view inside one block, as (offset from the
        # segment's block start, unit stride, unit bytes, tokens per unit).
        # None when some view is not addressable by token units (then tails
        # stay whole blocks).
        self._tail_geom: list[list[list[tuple[int, int, int, int]]]] | None = None
        self._tail_slices: dict[int, list[list[list[tuple[int, int]]]]] = {}
        self.tail_rows_on = False

    @property
    def local_shard_ids(self) -> tuple[StoreShardId, ...]:
        return self._shard_ids

    def key_for(self, shard_id: StoreShardId, chunk_hash: BlockHash) -> str:
        return PoolKey.build_key_string(self._key_prefixes[shard_id], chunk_hash.hex())

    def lookup_key_prefixes(
        self,
        rank_namespaces: Sequence[RankNamespace],
    ) -> tuple[str, ...]:
        return tuple(
            PoolKey.build_prefix(
                metadata, tp_rank=tp_rank, pcp_rank=pcp_rank, dcp_rank=dcp_rank
            )
            for tp_rank, pcp_rank, dcp_rank in rank_namespaces
            for metadata in self.range_objects.metadata
        )

    def register_kv_caches(
        self,
        kv_caches: Sequence[torch.Tensor],
        num_blocks: int,
        layer_names: Sequence[str] | None = None,
    ) -> None:
        """Adjacent byte runs in one buffer, such as the layers of one KV cache
        spec in a block-outermost buffer, form one segment."""
        # Segments as [address, block stride, length, buffer address].
        ranges: list[list[list[int]]] = [[] for _ in self._key_prefixes]
        tail_geom: list[list[list[tuple[int, int, int, int]]]] | None = [
            [] for _ in self._key_prefixes
        ]
        for cache_index, range_index in _object_order(
            self.range_objects, len(kv_caches), layer_names
        ):
            cache = kv_caches[cache_index]
            buffer = cache.untyped_storage().data_ptr()
            segments = ranges[range_index]
            # `store_tail_rows` geometry, on the kernel-block view.
            unit = _token_unit_geometry(
                cache, num_blocks, self.block_size, self.hash_block_size
            )
            layer_segments = _layer_block_segments(cache, num_blocks)
            block_compact = is_non_overlapping_and_dense(cache[0])
            view_offset = 0
            for addr, block_stride, length in layer_segments:
                last = segments[-1] if segments else None
                if (
                    last is not None
                    and last[3] == buffer
                    and last[1] == block_stride
                    and last[0] + last[2] == addr
                ):
                    view_offset = addr - last[0]
                    last[2] += length
                else:
                    view_offset = 0
                    segments.append([addr, block_stride, length, buffer])
            if tail_geom is not None and block_compact and unit is not None:
                assert len(layer_segments) == 1
                range_geom = tail_geom[range_index]
                while len(range_geom) < len(segments):
                    range_geom.append([])
                range_geom[len(segments) - 1].append((view_offset, *unit))
            else:
                tail_geom = None
        self._tail_geom = tail_geom
        self._tail_slices = {}
        self.tail_rows_on = False
        self._range_segments = []
        for segments in ranges:
            addrs, strides, lengths, _ = zip(*segments, strict=True)
            assert all(0 < n <= s for n, s in zip(lengths, strides))
            self._range_segments.append(
                (
                    np.asarray(addrs, dtype=np.int64),
                    np.asarray(strides, dtype=np.int64),
                    list(lengths),
                )
            )

    def prepare_values(
        self,
        chunks: Sequence[tuple[int, int]],
        block_ids: list[int],
        shard_ids: Sequence[StoreShardId],
    ) -> tuple[list[list[int]], list[list[int]], list[int]]:
        if not chunks:
            return [], [], []
        if len(chunks) != len(shard_ids):
            raise ValueError("Each Store chunk must have one shard ID")
        n = len(chunks)
        starts = np.fromiter((c[0] for c in chunks), dtype=np.int64, count=n)
        spans = np.fromiter((c[1] for c in chunks), dtype=np.int64, count=n) - starts
        assert np.all(spans % self.hash_block_size == 0)
        assert np.all(spans <= self.block_size)
        bids = np.fromiter(
            (block_ids[i] for i in (starts // self.block_size).tolist()),
            dtype=np.int64,
            count=n,
        )
        shards = np.asarray(shard_ids, dtype=np.int64)
        addrs: list[list[int]] = [[] for _ in chunks]
        sizes: list[list[int]] = [[] for _ in chunks]
        for shard_id, (base, stride, lengths) in enumerate(self._range_segments):
            rows = np.flatnonzero(shards == shard_id)
            if rows.size == 0:
                continue
            shard_addrs = base[None, :] + bids[rows, None] * stride[None, :]
            for row, row_addrs in zip(rows.tolist(), shard_addrs.tolist()):
                addrs[row] = row_addrs
                sizes[row] = list(lengths)
        if not all(addrs):
            raise ValueError("Store shard is not a layer range of this layout")
        return addrs, sizes, bids.tolist()

    def enable_tail_rows(self) -> bool:
        """Store a partial tail block as the runs of its first rows only
        (`store_tail_rows`). Returns whether every view of the group is
        addressable by token units; if not, tails stay whole blocks."""
        geom = self._tail_geom
        self.tail_rows_on = bool(
            geom
            and len(geom) == len(self._range_segments)
            and all(
                len(range_geom) == len(lengths) and all(range_geom)
                for range_geom, (_, _, lengths) in zip(geom, self._range_segments)
            )
            and all(
                off >= 0
                and off + (self.block_size // tok - 1) * stride + length <= seg_len
                for range_geom, (_, _, lengths) in zip(geom, self._range_segments)
                for views, seg_len in zip(range_geom, lengths)
                for off, stride, length, tok in views
            )
        )
        return self.tail_rows_on

    def tail_unit_tokens(self) -> int:
        """Row granularity of a tail object (the largest token unit)."""
        assert self._tail_geom is not None
        return max(
            tok
            for range_geom in self._tail_geom
            for views in range_geom
            for _, _, _, tok in views
        )

    def whole_block_bytes(self) -> int:
        """Bytes of one whole block across every range's segments."""
        return sum(sum(lengths) for _, _, lengths in self._range_segments)

    def tail_slices(self, rows: int) -> list[list[list[tuple[int, int]]]]:
        """Per range, per segment, the merged (offset, length) runs from the
        segment's block start that hold the first `rows` tokens of every layer
        view."""
        cached = self._tail_slices.get(rows)
        if cached is not None:
            return cached
        assert self.tail_rows_on and 0 < rows < self.block_size
        out: list[list[list[tuple[int, int]]]] = []
        for range_geom in self._tail_geom or ():
            range_out: list[list[tuple[int, int]]] = []
            for views in range_geom:
                runs = sorted(
                    (off + j * stride, length)
                    for off, stride, length, tok in views
                    for j in range(cdiv(rows, tok))
                )
                merged: list[list[int]] = []
                for start, length in runs:
                    if merged and start <= merged[-1][0] + merged[-1][1]:
                        end = max(merged[-1][0] + merged[-1][1], start + length)
                        merged[-1][1] = end - merged[-1][0]
                    else:
                        merged.append([start, length])
                range_out.append([(start, length) for start, length in merged])
            out.append(range_out)
        self._tail_slices[rows] = out
        return out

    def prepare_value_for_block_rows(
        self, block_id: int, rows: int, shard_id: StoreShardId
    ) -> tuple[list[int], list[int]]:
        """Addresses and sizes of the first `rows` tokens of one block in the
        object of range `shard_id` (a tail object under `store_tail_rows`)."""
        assert self.tail_rows_on and 0 < rows < self.block_size
        base, stride, _ = self._range_segments[shard_id]
        addrs: list[int] = []
        sizes: list[int] = []
        for seg_addr, seg_stride, slices in zip(
            base.tolist(),
            stride.tolist(),
            self.tail_slices(rows)[shard_id],
            strict=True,
        ):
            block_addr = seg_addr + block_id * seg_stride
            for start, size in slices:
                addrs.append(block_addr + start)
                sizes.append(size)
        return addrs, sizes


class TPShardedStoreLayout(StoreLayout):
    """Store layout shared by divisible TP sizes."""

    def __init__(
        self,
        metadata: KeyMetadata,
        block_size: int,
        hash_block_size: int,
        local_tp_size: int,
        store_tp_size: int,
        tp_rank: int,
        store_chunk_size: int | None = None,
        range_objects: LayerRangeObjects | None = None,
    ) -> None:
        super().__init__(block_size, hash_block_size)
        self.store_chunk_size = store_chunk_size or block_size
        if block_size % self.store_chunk_size:
            raise ValueError("Store chunk size must divide the local block size")
        self.shards_per_rank = store_tp_size // local_tp_size
        self._first_shard = tp_rank * self.shards_per_rank
        self.store_tp_size = store_tp_size
        # With layer ranges, a Store shard is a (layer range, head shard) pair
        # numbered `range * store_tp_size + head shard`; a local slot numbers
        # the pairs this rank owns as `range * shards_per_rank + local shard`.
        self.range_objects = range_objects
        self._range_metadata = (
            list(range_objects.metadata) if range_objects is not None else [metadata]
        )
        self.store_shard_ids = tuple(
            range_index * store_tp_size + shard
            for range_index in range(len(self._range_metadata))
            for shard in range(
                self._first_shard, self._first_shard + self.shards_per_rank
            )
        )
        self._shard_key_prefixes = {
            shard_id: PoolKey.build_prefix(
                self._range_metadata[shard_id // store_tp_size],
                tp_rank=shard_id % store_tp_size,
            )
            for shard_id in self.store_shard_ids
        }
        self._shard_slots = {
            shard_id: slot for slot, shard_id in enumerate(self.store_shard_ids)
        }
        # Segments indexed `[chunk][slot][segment]`, zero-padded to the longest
        # slot when slots differ in segment count (`_segment_counts` is set).
        self._chunk_addr_bases = np.empty((0, 0, 0), dtype=np.uint64)
        self._chunk_block_strides = self._chunk_addr_bases
        self._chunk_sizes = self._chunk_addr_bases
        self._segment_counts: np.ndarray | None = None

    @property
    def local_shard_ids(self) -> tuple[StoreShardId, ...]:
        return self.store_shard_ids

    def key_for(self, shard_id: StoreShardId, chunk_hash: BlockHash) -> str:
        return PoolKey.build_key_string(
            self._shard_key_prefixes[shard_id], chunk_hash.hex()
        )

    def lookup_key_prefixes(
        self,
        rank_namespaces: Sequence[RankNamespace],
    ) -> tuple[str, ...]:
        return tuple(
            PoolKey.build_prefix(metadata, tp_rank=shard_id)
            for metadata in self._range_metadata
            for shard_id in range(self.store_tp_size)
        )

    def _slots(self, shard_ids: np.ndarray) -> np.ndarray:
        """Local slots of Store shards, rejecting shards of other ranks."""
        range_indices, shards = np.divmod(shard_ids, self.store_tp_size)
        local_shards = shards - self._first_shard
        if np.any(
            (local_shards < 0)
            | (local_shards >= self.shards_per_rank)
            | (range_indices < 0)
            | (range_indices >= len(self._range_metadata))
        ):
            raise ValueError("Store shard is not owned by this TP rank")
        return range_indices * self.shards_per_rank + local_shards

    def _set_segment_templates(
        self,
        templates: Sequence[Sequence[tuple[list[int], list[int], list[int]]]],
    ) -> None:
        counts = np.asarray(
            [[len(bases) for bases, _, _ in chunk] for chunk in templates],
            dtype=np.int64,
        )
        width = int(counts.max())
        segments = np.zeros((3, *counts.shape, width), dtype=np.uint64)
        for (chunk, slot), count in np.ndenumerate(counts):
            segments[:, chunk, slot, :count] = templates[chunk][slot]
        self._chunk_addr_bases, self._chunk_block_strides, self._chunk_sizes = segments
        self._segment_counts = None if np.all(counts == width) else counts

    def prepare_values(
        self,
        chunks: Sequence[tuple[int, int]],
        block_ids: list[int],
        shard_ids: Sequence[StoreShardId],
    ) -> tuple[list[list[int]], list[list[int]], list[int]]:
        if not chunks:
            return [], [], []
        if len(chunks) != len(shard_ids):
            raise ValueError("Each Store chunk must have one shard ID")

        # Small batches avoid NumPy indexing setup.
        if len(chunks) > 16:
            starts, ends = np.asarray(chunks, dtype=np.int64).T
            spans = ends - starts
            if np.any(starts % self.store_chunk_size) or np.any(
                (spans <= 0) | (spans > self.store_chunk_size)
            ):
                raise ValueError("Invalid Store chunk boundary")
            block_indices, offsets = np.divmod(starts, self.block_size)
            chunk_indices = offsets // self.store_chunk_size
            slots = self._slots(np.asarray(shard_ids, dtype=np.int64))
            if np.any(block_indices >= len(block_ids)):
                raise ValueError("Store chunk has no local cache block")
            selected_blocks = np.fromiter(
                (block_ids[index] for index in block_indices.tolist()),
                dtype=np.uint64,
                count=len(chunks),
            )
            bases = self._chunk_addr_bases[chunk_indices, slots]
            strides = self._chunk_block_strides[chunk_indices, slots]
            batch_addrs = (bases + selected_blocks[:, None] * strides).tolist()
            batch_sizes = self._chunk_sizes[chunk_indices, slots].tolist()
            if self._segment_counts is not None:
                counts = self._segment_counts[chunk_indices, slots].tolist()
                batch_addrs = [a[:n] for a, n in zip(batch_addrs, counts, strict=True)]
                batch_sizes = [s[:n] for s, n in zip(batch_sizes, counts, strict=True)]
            return batch_addrs, batch_sizes, selected_blocks.tolist()

        addrs: list[list[int]] = []
        sizes: list[list[int]] = []
        selected_block_ids: list[int] = []
        for (start, end), shard_id in zip(chunks, shard_ids, strict=True):
            if (
                start % self.store_chunk_size
                or not 0 < end - start <= self.store_chunk_size
            ):
                raise ValueError("Invalid Store chunk boundary")
            block_index, block_offset = divmod(start, self.block_size)
            chunk_index = block_offset // self.store_chunk_size
            slot = self._shard_slots.get(shard_id)
            if slot is None:
                raise ValueError("Store shard is not owned by this TP rank")
            if block_index >= len(block_ids):
                raise ValueError("Store chunk has no local cache block")
            block_id = block_ids[block_index]
            count = (
                None
                if self._segment_counts is None
                else self._segment_counts[chunk_index, slot]
            )
            bases = self._chunk_addr_bases[chunk_index, slot, :count]
            strides = self._chunk_block_strides[chunk_index, slot, :count]
            addrs.append((bases + block_id * strides).tolist())
            sizes.append(self._chunk_sizes[chunk_index, slot, :count].tolist())
            selected_block_ids.append(block_id)
        return addrs, sizes, selected_block_ids


class _AttentionCache(NamedTuple):
    block_stride: int
    kernel_stride: int
    head_stride: int
    state_stride: int
    kernel_blocks: int
    num_states: int
    content_bytes: int
    num_heads: int


class AttentionStoreLayout(TPShardedStoreLayout):
    store_format: str

    def __init__(
        self,
        metadata: KeyMetadata,
        block_size: int,
        hash_block_size: int,
        local_tp_size: int,
        store_tp_size: int,
        tp_rank: int,
        layer_specs: Sequence[AttentionSpec],
        store_chunk_size: int | None = None,
        range_objects: LayerRangeObjects | None = None,
    ) -> None:
        super().__init__(
            metadata,
            block_size,
            hash_block_size,
            local_tp_size,
            store_tp_size,
            tp_rank,
            store_chunk_size,
            range_objects,
        )
        self.layer_specs = tuple(layer_specs)
        self.chunks_per_block = block_size // self.store_chunk_size
        global_head_slots = {
            spec.num_heads * local_tp_size for spec in self.layer_specs
        }
        if len(global_head_slots) != 1:
            raise ValueError("Attention layers in a Store group need equal head slots")
        global_num_head_slots = global_head_slots.pop()
        if global_num_head_slots % store_tp_size:
            raise ValueError(
                "Attention head slots must be divisible by the Store shard count"
            )
        self.heads_per_store_shard = global_num_head_slots // store_tp_size

    @staticmethod
    def resolve_store_shard_count(
        layer_specs: Sequence[AttentionSpec],
        local_tp_size: int,
        requested_store_tp_size: int,
    ) -> int | None:
        global_head_slots = {spec.num_heads * local_tp_size for spec in layer_specs}
        if len(global_head_slots) != 1:
            return None
        global_num_head_slots = global_head_slots.pop()
        smaller = min(requested_store_tp_size, global_num_head_slots)
        larger = max(requested_store_tp_size, global_num_head_slots)
        if larger % smaller or smaller < local_tp_size or smaller % local_tp_size:
            return None
        return smaller

    @staticmethod
    def resolve_store_chunk_size(
        layer_specs: Sequence[AttentionSpec],
        requested_store_chunk_size: int | None = None,
    ) -> int | None:
        if requested_store_chunk_size is not None:
            for spec in layer_specs:
                states = Fraction(requested_store_chunk_size, 1) / spec.tokens_per_state
                if (
                    spec.block_size % requested_store_chunk_size
                    or states.denominator != 1
                ):
                    return None
            return requested_store_chunk_size

        block_sizes = {spec.block_size for spec in layer_specs}
        return block_sizes.pop() if len(block_sizes) == 1 else None

    @staticmethod
    def schema_fingerprint(
        layer_specs: Sequence[AttentionSpec],
        local_tp_size: int,
        store_shard_count: int,
        store_chunk_size: int,
    ) -> str:
        global_num_head_slots = layer_specs[0].num_heads * local_tp_size
        heads_per_store_shard = global_num_head_slots // store_shard_count
        layers = tuple(
            (
                type(spec).__name__,
                store_chunk_size,
                str(Fraction(store_chunk_size, 1) / spec.tokens_per_state),
                spec.state_content_size_bytes,
                heads_per_store_shard,
                str(spec.dtype),
                str(spec.kv_quant_mode),
                str(getattr(spec, "cache_dtype_str", None)),
                str(spec.tokens_per_state),
            )
            for spec in layer_specs
        )
        return _schema_fingerprint(layers)

    @staticmethod
    def _state_range(
        spec: AttentionSpec, store_chunk_size: int, chunk_index: int
    ) -> tuple[int, int]:
        num_states = Fraction(store_chunk_size, 1) / spec.tokens_per_state
        if num_states.denominator != 1:
            raise ValueError("Store chunk boundaries must align with attention states")
        start = chunk_index * num_states.numerator
        return start, start + num_states.numerator

    @staticmethod
    def _cache_strides(
        cache: torch.Tensor, spec: AttentionSpec, num_blocks: int
    ) -> _AttentionCache:
        cache = group_kernel_blocks(cache, num_blocks)
        if cache.ndim == 4:
            cache = cache.unsqueeze(1)
        if cache.ndim != 5:
            raise ValueError(
                "TP-shared attention cache needs logical shape "
                "(blocks, kernel_blocks, heads, states, content)"
            )
        _, kernel_blocks, num_heads, num_states, content = cache.shape
        if num_heads != spec.num_heads:
            raise ValueError("Attention cache head slots do not match its spec")
        expected_states = spec.get_num_kernel_states(spec.block_size)
        if kernel_blocks * num_states != expected_states:
            raise ValueError("Attention cache state count does not match its spec")
        element_size = cache.element_size()
        block_stride, kernel_stride, head_stride, state_stride, content_stride = (
            stride * element_size for stride in cache.stride()
        )
        content_bytes = content * element_size
        if (
            content_stride != element_size
            or content_bytes != spec.state_content_size_bytes
        ):
            raise ValueError("TP-shared Mooncake store requires packed KV content")
        return _AttentionCache(
            block_stride,
            kernel_stride,
            head_stride,
            state_stride,
            kernel_blocks,
            num_states,
            content_bytes,
            num_heads,
        )

    def register_kv_caches(
        self,
        kv_caches: Sequence[torch.Tensor],
        num_blocks: int,
        layer_names: Sequence[str] | None = None,
    ) -> None:
        """Build descriptors from the local KV cache tensors, one per layer.
        With layer ranges, a tensor's segments go to its range's slots in
        Store object order."""
        if len(kv_caches) != len(self.layer_specs):
            raise ValueError("Store layout needs one KV cache tensor per layer spec")
        order = (
            [(index, 0) for index in range(len(kv_caches))]
            if self.range_objects is None
            else _object_order(self.range_objects, len(kv_caches), layer_names)
        )
        templates: list[list[tuple[list[int], list[int], list[int]]]] = [
            [([], [], []) for _ in self.store_shard_ids]
            for _ in range(self.chunks_per_block)
        ]
        for cache_index, range_index in order:
            cache, spec = kv_caches[cache_index], self.layer_specs[cache_index]
            first_slot = range_index * self.shards_per_rank
            strides = self._cache_strides(cache, spec, num_blocks)
            for chunk_index, chunk_templates in enumerate(templates):
                state_start, state_end = self._state_range(
                    spec, self.store_chunk_size, chunk_index
                )
                if state_end > strides.kernel_blocks * strides.num_states:
                    raise ValueError("Store chunk exceeds the local attention block")
                for local_shard in range(self.shards_per_rank):
                    addr_bases, block_strides, sizes = chunk_templates[
                        first_slot + local_shard
                    ]
                    head_start = local_shard * self.heads_per_store_shard
                    for offset, size in self._shard_segments(
                        strides, head_start, state_start, state_end
                    ):
                        addr_bases.append(cache.data_ptr() + offset)
                        block_strides.append(strides.block_stride)
                        sizes.append(size)

        self._set_segment_templates(templates)

    def _shard_segments(
        self,
        cache: _AttentionCache,
        head_start: int,
        state_start: int,
        state_end: int,
    ) -> Iterable[tuple[int, int]]:
        raise NotImplementedError


class HeadMajorStoreLayout(AttentionStoreLayout):
    """Store descriptors with layer/head/state value ordering."""

    store_format = "attention_head_major"

    def _shard_segments(
        self,
        cache: _AttentionCache,
        head_start: int,
        state_start: int,
        state_end: int,
    ) -> Iterable[tuple[int, int]]:
        if cache.state_stride != cache.content_bytes:
            raise ValueError(
                "TP-shared Mooncake store requires a packed head-major layout"
            )
        for head_index in range(head_start, head_start + self.heads_per_store_shard):
            state_index = state_start
            while state_index < state_end:
                kernel_index, state_in_kernel = divmod(state_index, cache.num_states)
                count = min(state_end - state_index, cache.num_states - state_in_kernel)
                yield (
                    kernel_index * cache.kernel_stride
                    + head_index * cache.head_stride
                    + state_in_kernel * cache.state_stride,
                    count * cache.content_bytes,
                )
                state_index += count


class TokenMajorStoreLayout(AttentionStoreLayout):
    """Store descriptors with layer/state/head value ordering."""

    store_format = "attention_token_major"

    def _shard_segments(
        self,
        cache: _AttentionCache,
        head_start: int,
        state_start: int,
        state_end: int,
    ) -> Iterable[tuple[int, int]]:
        if not (
            cache.head_stride == cache.content_bytes
            and cache.state_stride == cache.num_heads * cache.content_bytes
        ):
            raise ValueError(
                "TP-shared Mooncake store requires a packed token-major layout"
            )
        for state_index in range(state_start, state_end):
            kernel_index, state_in_kernel = divmod(state_index, cache.num_states)
            yield (
                kernel_index * cache.kernel_stride
                + state_in_kernel * cache.state_stride
                + head_start * cache.head_stride,
                self.heads_per_store_shard * cache.content_bytes,
            )


ATTENTION_STORE_LAYOUTS: dict[KVCacheLayout, type[AttentionStoreLayout]] = {
    KVCacheLayout.LBHNC: HeadMajorStoreLayout,
    KVCacheLayout.LBNHC: TokenMajorStoreLayout,
    KVCacheLayout.BLHNC: HeadMajorStoreLayout,
    KVCacheLayout.BLNHC: TokenMajorStoreLayout,
    KVCacheLayout.LHBNC: HeadMajorStoreLayout,
    KVCacheLayout.BHLNC: HeadMajorStoreLayout,
}


class MambaStoreLayout(TPShardedStoreLayout):
    """Store descriptors for cache groups represented by `MambaSpec`.

    This includes Mamba and GDN convolution/recurrent state caches.
    """

    store_format = "mamba_state"

    def __init__(
        self,
        metadata: KeyMetadata,
        block_size: int,
        hash_block_size: int,
        local_tp_size: int,
        store_tp_size: int,
        tp_rank: int,
        layer_specs: Sequence[MambaSpec],
    ) -> None:
        super().__init__(
            metadata,
            block_size,
            hash_block_size,
            local_tp_size,
            store_tp_size,
            tp_rank,
        )
        self.layer_specs = tuple(layer_specs)
        self._segments = tuple(
            self._state_segments(spec, local_tp_size, self.shards_per_rank)
            for spec in self.layer_specs
        )

    @staticmethod
    def _state_segments(
        spec: MambaSpec, local_tp_size: int, shards_per_rank: int
    ) -> tuple[tuple[int, int, int], ...]:
        conv = derive_mamba_conv_split(spec, require_dim_first=False)
        segments = []
        dim_first = is_conv_state_dim_first()
        num_rows = 1 if dim_first else conv.conv_rows
        dim_bytes = conv.conv_dtype_size * (conv.conv_rows if dim_first else 1)
        for row_index in range(num_rows):
            offset = row_index * conv.local_conv_dim * conv.conv_dtype_size
            for proj_index, proj_dim in enumerate(conv.local_proj_dims):
                size = proj_dim * dim_bytes
                unit_size = dim_bytes
                if (
                    spec.mamba_type == MambaAttentionBackendEnum.MAMBA2
                    and proj_index > 0
                ):
                    unit_size *= spec.shapes[1][-1]
                segments.append((offset, size, unit_size))
                offset += size
        state_offset = conv.ssm_sizes[0]
        for state_index, shape in enumerate(spec.shapes[1:], start=1):
            state_dtype: torch.dtype = spec.dtypes[state_index]
            element_size = torch.empty((), dtype=state_dtype).element_size()
            state_bytes = torch.Size(shape).numel() * element_size
            unit_size = torch.Size(shape[1:]).numel() * element_size
            segments.append((state_offset, state_bytes, unit_size))
            state_offset += state_bytes
        for segment in segments:
            MambaStoreLayout._shard_slice(segment, 0, shards_per_rank)
        return tuple(segments)

    @staticmethod
    def _shard_slice(
        segment: tuple[int, int, int],
        shard_index: int,
        shards_per_rank: int,
    ) -> tuple[int, int]:
        offset, size, unit_size = segment
        if size % unit_size:
            raise ValueError("Mamba state segment contains a partial state unit")
        unit_count = size // unit_size
        if unit_count % shards_per_rank == 0:
            shard_size = size // shards_per_rank
            return offset + shard_index * shard_size, shard_size
        if shards_per_rank % unit_count == 0:
            # A local state unit can serve several finer Store shards.
            copies_per_unit = shards_per_rank // unit_count
            return offset + shard_index // copies_per_unit * unit_size, unit_size
        raise ValueError("Mamba state units cannot be mapped evenly to Store shards")

    @classmethod
    def schema_fingerprint(
        cls,
        layer_specs: Sequence[MambaSpec],
        local_tp_size: int,
        store_tp_size: int,
    ) -> str:
        shards_per_rank = store_tp_size // local_tp_size
        layers = tuple(
            (
                type(spec).__name__,
                tuple(
                    cls._shard_slice(segment, 0, shards_per_rank)[1]
                    for segment in cls._state_segments(
                        spec, local_tp_size, shards_per_rank
                    )
                ),
                tuple(str(dtype) for dtype in spec.dtypes),
                str(spec.mamba_type),
                "DS" if is_conv_state_dim_first() else "SD",
            )
            for spec in layer_specs
        )
        return _schema_fingerprint(layers)

    def register_kv_caches(
        self,
        kv_caches: Sequence[torch.Tensor],
        num_blocks: int,
        layer_names: Sequence[str] | None = None,
    ) -> None:
        templates: list[tuple[list[int], list[int], list[int]]] = [
            ([], [], []) for _ in range(self.shards_per_rank)
        ]
        for cache, spec, segments in zip(
            kv_caches, self.layer_specs, self._segments, strict=True
        ):
            if cache.ndim != 4 or tuple(cache.shape[:3]) != (num_blocks, 1, 1):
                raise ValueError(
                    "TP-shared MambaSpec store requires logical cache shape "
                    "(num_blocks, 1, 1, state_bytes)"
                )
            element_size = cache.element_size()
            if cache.stride(3) * element_size != 1:
                raise ValueError(
                    "TP-shared MambaSpec store requires packed state bytes"
                )
            block_stride = cache.stride(0) * element_size
            content_bytes = cache.shape[3] * element_size
            if content_bytes < spec.state_content_size_bytes:
                raise ValueError("MambaSpec cache does not contain the complete state")
            for shard_index, (addr_bases, block_strides, sizes) in enumerate(templates):
                for segment in segments:
                    offset, shard_size = self._shard_slice(
                        segment, shard_index, self.shards_per_rank
                    )
                    addr_bases.append(cache.data_ptr() + offset)
                    block_strides.append(block_stride)
                    sizes.append(shard_size)
        self._set_segment_templates([templates])
