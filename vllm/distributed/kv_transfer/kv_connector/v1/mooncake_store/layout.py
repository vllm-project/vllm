# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Adapted from vllm-project/vllm-ascend
# (vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/).
"""Store keys and tensor layouts for MooncakeStoreConnector."""

import hashlib
import os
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
from vllm.utils.torch_utils import is_non_overlapping_and_dense
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.kv_cache_interface import AttentionSpec, MambaSpec, group_kernel_blocks
from vllm.v1.kv_cache_layout import KVCacheLayout


# ---------------------------------------------------------------------------
# K31 (serving-engine v5) opt-in: bin-exact Store objects.
#
# Mooncake's master allocates every object as ONE region from an OffsetAllocator
# whose size classes are a 3-bit-mantissa float (8 bins per power of two), and its
# default build rounds each allocation UP to its bin (offset_allocator.cpp
# allocate(): roundupSize = floatToUint(minBinIndex)). The master's usage metric
# counts requested bytes, so this waste is invisible: a 1024-token attention chunk
# (15.09 MiB) occupies a 16 MiB region (-6.0 %), a KDA group state (163.9 MiB)
# a 176 MiB one (-7.4 %). VLLM_K31_STORE_BIN_SPLIT stores each such value as two
# keys: the largest exact bin size <= the value, plus the remainder (< 1/8 of the
# value, so its own rounding costs < 0.1 %). The parts share the chunk hash (the
# Mooncake group id = lifecycle unit), get a distinct namespace tag (an instance
# without the flag never shares keys with one that has it) and a "@part:<p>" key
# field; a chunk is present only when every part is. Bitwise: parts are byte
# ranges of the same scatter-gather value.
#   VLLM_K31_STORE_BIN_SPLIT = "" / "0" (off) | "1" / "all" | "attention" | "mamba"
_K31_BIN_SPLIT = os.environ.get("VLLM_K31_STORE_BIN_SPLIT", "").strip().lower()
# Bins are exact in units of 2**6 B, the multiplier of a <= 256 GiB segment (and
# of every smaller one).
_K31_BIN_QUANTUM = 64


def k31_bin_split_family_enabled(family: str) -> bool:
    if _K31_BIN_SPLIT in ("", "0", "off", "false"):
        return False
    if _K31_BIN_SPLIT in ("1", "all", "true", "on"):
        return True
    return family in {f.strip() for f in _K31_BIN_SPLIT.split(",")}


# VLLM_K31_STORE_KDA_SPLIT_LAYERS=<k> (opt-in, mamba family): store each KDA
# group state as one key per k layers (k=2: 2 x 7.47 MB, the size class of a
# 1024-token attention chunk), so no store object needs a large contiguous hole
# (a 23-layer group key needs a 176 MiB region; in-server HT2 evicted at 0.85
# usage). Composes with VLLM_K31_STORE_BIN_SPLIT (each layer part bin-split).
try:
    _K31_KDA_SPLIT_LAYERS = int(os.environ.get("VLLM_K31_STORE_KDA_SPLIT_LAYERS", "0") or 0)
except ValueError:
    _K31_KDA_SPLIT_LAYERS = 0


def k31_bin_split_tag(family: str) -> str:
    """Namespace suffix of a group whose values may be split (empty when off)."""
    tag = "@k31bin:2" if k31_bin_split_family_enabled(family) else ""
    if family == "mamba" and _K31_KDA_SPLIT_LAYERS > 0:
        tag += f"@k31kda:{_K31_KDA_SPLIT_LAYERS}"
    return tag


def k31_bin_floor(size: int) -> int:
    """Largest Mooncake OffsetAllocator bin size <= size (bytes, 64-B quantum)."""
    units = size // _K31_BIN_QUANTUM
    if units < 8:
        return units * _K31_BIN_QUANTUM
    step = 1 << (units.bit_length() - 1 - 3)
    return (units // step) * step * _K31_BIN_QUANTUM


def k31_bin_split_sizes(size: int) -> tuple[int, ...]:
    """(size,) when size is already a bin, else (largest bin <= size, rest)."""
    head = k31_bin_floor(size)
    if head <= 0 or head >= size:
        return (size,)
    return (head, size - head)


def k31_cut_regions(
    regions: Sequence[tuple[int, int, int]], part_sizes: Sequence[int]
) -> list[tuple[list[int], list[int], list[int]]]:
    """Cut an ordered (base, block_stride, size) region list into consecutive
    byte-range parts of `part_sizes` (a region crossing a cut is split)."""
    if sum(part_sizes) != sum(r[2] for r in regions):
        raise ValueError("Store value parts do not cover the value")
    parts: list[tuple[list[int], list[int], list[int]]] = []
    it = iter(regions)
    cur = None
    for want in part_sizes:
        bases: list[int] = []
        strides: list[int] = []
        sizes: list[int] = []
        while want > 0:
            if cur is None:
                cur = list(next(it))
            take = min(want, cur[2])
            bases.append(cur[0])
            strides.append(cur[1])
            sizes.append(take)
            want -= take
            if take == cur[2]:
                cur = None
            else:
                cur = [cur[0] + take, cur[1], cur[2] - take]
        parts.append((bases, strides, sizes))
    return parts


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
        for cache_index, range_index in _object_order(
            self.range_objects, len(kv_caches), layer_names
        ):
            cache = kv_caches[cache_index]
            buffer = cache.untyped_storage().data_ptr()
            segments = ranges[range_index]
            for addr, block_stride, length in _layer_block_segments(cache, num_blocks):
                last = segments[-1] if segments else None
                if (
                    last is not None
                    and last[3] == buffer
                    and last[1] == block_stride
                    and last[0] + last[2] == addr
                ):
                    last[2] += length
                else:
                    segments.append([addr, block_stride, length, buffer])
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
        # K31 bin split: each (chunk, shard) value is stored as `_k31_parts`
        # keys; virtual shard id = shard * parts + part, and virtual slot =
        # slot * parts + part. 1 = historical keys.
        self._k31_part_sizes: tuple[int, ...] | None = None
        self._k31_parts = 1
        # Segments indexed `[chunk][slot][segment]`, zero-padded to the longest
        # slot when slots differ in segment count (`_segment_counts` is set).
        self._chunk_addr_bases = np.empty((0, 0, 0), dtype=np.uint64)
        self._chunk_block_strides = self._chunk_addr_bases
        self._chunk_sizes = self._chunk_addr_bases
        self._segment_counts: np.ndarray | None = None

    def _k31_init_bin_split(
        self, family: str, value_bytes: int, layer_bytes: Sequence[int] | None = None
    ) -> None:
        """Decide the part sizes of every (chunk, shard) value (uniform within a
        layout) from the spec-derived value size, before any key is built.
        `layer_bytes` (value bytes per layer, in value order) enables the KDA
        per-k-layer split for the mamba family."""
        if value_bytes <= 0:
            return
        pieces: list[int] = [value_bytes]
        if family == "mamba" and _K31_KDA_SPLIT_LAYERS > 0 and layer_bytes:
            k = _K31_KDA_SPLIT_LAYERS
            pieces = [
                sum(layer_bytes[j : j + k]) for j in range(0, len(layer_bytes), k)
            ]
        if k31_bin_split_family_enabled(family):
            pieces = [p for piece in pieces for p in k31_bin_split_sizes(piece)]
        if len(pieces) > 1:
            assert sum(pieces) == value_bytes
            self._k31_part_sizes = tuple(pieces)
            self._k31_parts = len(pieces)

    @property
    def local_shard_ids(self) -> tuple[StoreShardId, ...]:
        if self._k31_parts == 1:
            return self.store_shard_ids
        return tuple(
            shard_id * self._k31_parts + part
            for shard_id in self.store_shard_ids
            for part in range(self._k31_parts)
        )

    def key_for(self, shard_id: StoreShardId, chunk_hash: BlockHash) -> str:
        if self._k31_parts == 1:
            return PoolKey.build_key_string(
                self._shard_key_prefixes[shard_id], chunk_hash.hex()
            )
        real, part = divmod(shard_id, self._k31_parts)
        return PoolKey.build_key_string(
            f"{self._shard_key_prefixes[real]}@part:{part}", chunk_hash.hex()
        )

    def lookup_key_prefixes(
        self,
        rank_namespaces: Sequence[RankNamespace],
    ) -> tuple[str, ...]:
        suffixes = (
            ("",)
            if self._k31_parts == 1
            else tuple(f"@part:{p}" for p in range(self._k31_parts))
        )
        return tuple(
            PoolKey.build_prefix(metadata, tp_rank=shard_id) + suffix
            for metadata in self._range_metadata
            for shard_id in range(self.store_tp_size)
            for suffix in suffixes
        )

    def _slots(self, shard_ids: np.ndarray) -> np.ndarray:
        """Local slots of Store shards, rejecting shards of other ranks. With
        the K31 bin split, shard ids and slots are virtual (one per part)."""
        shard_ids, parts = np.divmod(shard_ids, self._k31_parts)
        range_indices, shards = np.divmod(shard_ids, self.store_tp_size)
        local_shards = shards - self._first_shard
        if np.any(
            (local_shards < 0)
            | (local_shards >= self.shards_per_rank)
            | (range_indices < 0)
            | (range_indices >= len(self._range_metadata))
        ):
            raise ValueError("Store shard is not owned by this TP rank")
        return (
            range_indices * self.shards_per_rank + local_shards
        ) * self._k31_parts + parts

    def _set_segment_templates(
        self,
        templates: Sequence[Sequence[tuple[list[int], list[int], list[int]]]],
    ) -> None:
        if self._k31_part_sizes is not None:
            # K31 bin split: cut each (chunk, slot) value into its parts, slot
            # `slot * parts + part`. Parts hold different segment counts; the
            # zero padding below (`_segment_counts`) handles the ragged rows.
            split: list[list[tuple[list[int], list[int], list[int]]]] = []
            for chunk in templates:
                row: list[tuple[list[int], list[int], list[int]]] = []
                for bases, strides, sizes in chunk:
                    if sum(sizes) != sum(self._k31_part_sizes):
                        raise ValueError(
                            "K31 bin split: Store value size differs from its spec"
                        )
                    row.extend(
                        k31_cut_regions(
                            list(zip(bases, strides, sizes, strict=True)),
                            self._k31_part_sizes,
                        )
                    )
                split.append(row)
            templates = split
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
            real_shard, part = divmod(shard_id, self._k31_parts)
            slot = self._shard_slots.get(real_shard)
            if slot is None:
                raise ValueError("Store shard is not owned by this TP rank")
            slot = slot * self._k31_parts + part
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
        # K31 bin split: one Store value holds a range's layers (all layers
        # without layer ranges).
        layer_value_bytes = [
            int(Fraction(self.store_chunk_size, 1) / spec.tokens_per_state)
            * self.heads_per_store_shard
            * spec.state_content_size_bytes
            for spec in self.layer_specs
        ]
        value_bytes = sum(layer_value_bytes)
        if range_objects is not None and k31_bin_split_family_enabled("attention"):
            range_bytes: dict[int, int] = {}
            for (range_index, _), nbytes in zip(
                sorted(range_objects.layers.values(), key=lambda slot: slot[1]),
                layer_value_bytes,
            ):
                range_bytes[range_index] = range_bytes.get(range_index, 0) + nbytes
            if len(set(range_bytes.values())) > 1:
                raise ValueError(
                    "VLLM_K31_STORE_BIN_SPLIT needs Store layer ranges of equal "
                    f"size, got value bytes {range_bytes}"
                )
            value_bytes = next(iter(range_bytes.values()), 0)
        self._k31_init_bin_split("attention", value_bytes)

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
        per_layer = [
            sum(
                self._shard_slice(segment, 0, self.shards_per_rank)[1]
                for segment in segments
            )
            for segments in self._segments
        ]
        self._k31_init_bin_split("mamba", sum(per_layer), per_layer)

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
