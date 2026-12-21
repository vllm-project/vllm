# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Adapted from vllm-project/vllm-ascend
# (vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/).
"""Data classes for MooncakeStoreConnector."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import NamedTuple, cast

import numpy as np
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorMetadata,
    KVConnectorWorkerMetadata,
)
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import is_non_overlapping_and_dense
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashListWithBlockSize,
)
from vllm.v1.kv_cache_interface import group_kernel_blocks

logger = init_logger(__name__)


def group_compact_kernel_blocks(
    cache: torch.Tensor, num_blocks: int
) -> tuple[torch.Tensor, bool]:
    """Group a layer cache to ``num_blocks`` manager blocks and report whether
    each manager block is one gapless byte run (moves as one region).

    Decided on the kernel-block view, before grouping: a manager block is a run
    of consecutive kernel blocks, so it is compact whenever each kernel block
    is. The grouped ``cache[0]`` alone cannot tell: tail padding in every
    kernel block makes it non-dense although no other block's data sits in the
    gaps.
    """
    compact = is_non_overlapping_and_dense(cache[0])
    return group_kernel_blocks(cache, num_blocks), compact


def _token_unit_geometry(
    kernel_cache: torch.Tensor, num_blocks: int, block_size: int, row_unit: int
) -> tuple[int, int, int] | None:
    """(unit stride, unit bytes, tokens per unit) of the token runs of a layer
    view inside one manager block, else None (tails of it stay whole blocks).

    - Kernel-block view (``ratio`` kernel blocks per manager block): a kernel
      block holds a fixed run of consecutive tokens, so the first rows of a
      block are its first kernel blocks whatever the layout inside one (e.g.
      MXFP4 indexer values and scales).
    - Manager-block view ``[blocks, (1,) block_size, C]`` with dense rows (a
      packed block row): ``row_unit`` consecutive rows are one unit. Rows are
      tokens in ``row_unit``-token kernel pages, so the runs hold whole pages
      whatever their inner layout as long as a page is at most ``row_unit``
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


class BlobBlockHashes(Sequence[BlockHash]):
    """Lazy view over a flat buffer of fixed-size block hashes to avoid the overhead
    of materializing all hashes upfront.
    """

    def __init__(self, blob: memoryview, hash_len: int):
        self._blob = blob
        self._hash_len = hash_len
        self._n = len(blob) // hash_len if hash_len else 0

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            return [self[i] for i in range(*idx.indices(self._n))]
        if idx < 0:
            idx += self._n
        if not 0 <= idx < self._n:
            raise IndexError(idx)
        off = idx * self._hash_len
        return BlockHash(self._blob[off : off + self._hash_len])

    def hex_and_bytes(self, start: int, stop: int) -> tuple[list[str], list[bytes]]:
        """Hex strings and bytes of the hashes in ``[start, stop)``.

        Equal to ``[self[i].hex() ...]`` and ``[bytes(self[i]) ...]``, but
        converts the contiguous range with one ``hex()`` and one copy instead
        of one view and two conversions per hash (the lookup server probes
        ~3K hashes per request on the worker that also launches kernels).
        """
        start = max(0, start)
        stop = min(self._n, stop)
        if stop <= start:
            return [], []
        hl = self._hash_len
        raw = bytes(self._blob[start * hl : stop * hl])
        hx = raw.hex()
        n = len(raw)
        return (
            [hx[2 * i : 2 * i + 2 * hl] for i in range(0, n, hl)],
            [raw[i : i + hl] for i in range(0, n, hl)],
        )


class _CompactChunkHashList(BlockHashListWithBlockSize):
    """View that keys each ``block_size`` chunk by the last constituent
    ``hash_block_size`` hash instead of concatenating all of them.

    The engine chains block hashes (each hash folds in the previous one), so the
    final sub-block hash of a chunk already uniquely identifies the whole chunk
    and its prefix. Using it keeps a Mooncake key at a single hash digest
    regardless of the ``block_size`` / ``hash_block_size`` ratio, instead of
    growing the key linearly with it (e.g. 64x for ``block_size=256``,
    ``hash_block_size=4``).
    """

    def __init__(
        self,
        block_hashes: Sequence[BlockHash],
        hash_block_size: int,
        target_block_size: int,
    ):
        # Accept any indexable sequence (e.g. the lazy ``BlobBlockHashes``), not
        # just ``list``; the base only indexes/sizes it.
        assert target_block_size % hash_block_size == 0
        self.block_hashes = block_hashes  # type: ignore[assignment]
        self.scale_factor = target_block_size // hash_block_size

    def _get_value_at(self, idx: int) -> BlockHash:
        return self.block_hashes[idx * self.scale_factor + self.scale_factor - 1]


def chunk_hashes_for_block_size(
    block_hashes: Sequence[BlockHash],
    hash_block_size: int,
    block_size: int,
) -> Sequence[BlockHash]:
    """Map ``hash_block_size``-granular block hashes to one compact hash per
    ``block_size`` chunk (the chunk's last sub-hash). Returns ``block_hashes``
    unchanged when the two sizes are equal.
    """
    if block_size == hash_block_size:
        return block_hashes
    # Structurally a Sequence[BlockHash] (indexable + sized); the base class
    # just isn't declared as one.
    return cast(
        "Sequence[BlockHash]",
        _CompactChunkHashList(block_hashes, hash_block_size, block_size),
    )


@dataclass
class KeyMetadata:
    """Metadata for constructing pool keys."""

    model_name: str
    tp_rank: int
    pcp_rank: int
    dcp_rank: int
    pp_rank: int
    group_id: int = 0
    # Optional namespace prepended to every key. Lets separate deployments
    # share one Mooncake master without colliding on identical block hashes.
    # Empty (the default) keeps keys byte-identical to the unprefixed format.
    cache_prefix: str = ""
    # Complete namespace for an opt-in Store payload format. Empty keeps
    # historical keys byte-identical.
    store_namespace: str = ""


@dataclass(order=True)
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
                self.key_metadata.pp_rank,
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
        pp_rank: int | None = None,
    ) -> str:
        """Return the stable prefix for a Mooncake pool key."""
        prefix = f"{key_metadata.cache_prefix}@" if key_metadata.cache_prefix else ""
        return (
            f"{prefix}"
            f"{key_metadata.model_name}"
            f"{key_metadata.store_namespace}"
            f"@tp_rank:{key_metadata.tp_rank if tp_rank is None else tp_rank}"
            f"@pcp{key_metadata.pcp_rank if pcp_rank is None else pcp_rank}"
            f"@dcp{key_metadata.dcp_rank if dcp_rank is None else dcp_rank}"
            f"@pp_rank:{key_metadata.pp_rank if pp_rank is None else pp_rank}"
            f"@group:{key_metadata.group_id}"
        )

    @staticmethod
    def build_key_string(key_prefix: str, chunk_hash: str) -> str:
        return f"{key_prefix}@{chunk_hash}"

    @staticmethod
    def build_key_strings(
        key_prefixes: Sequence[str], chunk_hashes: Sequence[str]
    ) -> list[str]:
        """``build_key_string`` for every hash, each across all prefixes
        (hash-major: the prefixes of one hash are adjacent)."""
        return [f"{p}@{h}" for h in chunk_hashes for p in key_prefixes]

    def to_string(self) -> str:
        return self.build_key_string(
            self.build_prefix(self.key_metadata), self.chunk_hash
        )


StoreShardId = int
# Physical ranks encoded in a rank-local key: (TP, PCP, DCP, PP).
RankNamespace = tuple[int, int, int, int]


class StoreLayout:
    """Store payload layout for one KV-cache group on one local TP rank."""

    def __init__(
        self,
        metadata: KeyMetadata,
        block_size: int,
        hash_block_size: int,
    ) -> None:
        self.metadata = metadata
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
    ) -> None:
        """Build descriptors from the local KV cache tensors."""
        raise NotImplementedError

    def prepare_values(
        self,
        chunks: Sequence[tuple[int, int]],
        block_ids: list[int],
        shard_ids: Sequence[StoreShardId],
    ) -> tuple[list[list[int]], list[list[int]], list[int]]:
        """Build Store multi-buffer descriptors for logical chunks."""
        raise NotImplementedError


class RankLocalStoreLayout(StoreLayout):
    """Historical rank-local Store payload layout."""

    def __init__(
        self,
        metadata: KeyMetadata,
        block_size: int,
        hash_block_size: int,
    ) -> None:
        super().__init__(metadata, block_size, hash_block_size)
        self._key_prefix = PoolKey.build_prefix(metadata)
        self.kv_caches_base_addr: list[int] = []
        self.block_stride: list[int] = []
        # Bytes at the start of each block that are stored: up to the last
        # byte of the group's data, skipping e.g. the padding of a Mamba state
        # up to the attention page size.
        self.block_len: list[int] = []
        # Tail rows (``store_tail_rows``): per region, the token-unit runs of
        # each layer view inside one block, as (offset from the block start,
        # unit stride, unit bytes, tokens per unit). None when some view is
        # not addressable by token units (then tails stay whole blocks).
        self._tail_geom: list[list[tuple[int, int, int, int]]] | None = None
        self._tail_slices: dict[int, list[list[tuple[int, int]]]] = {}
        self.tail_rows_on = False

    @property
    def local_shard_ids(self) -> tuple[StoreShardId, ...]:
        return (0,)

    def key_for(self, shard_id: StoreShardId, chunk_hash: BlockHash) -> str:
        assert shard_id == 0
        return PoolKey.build_key_string(self._key_prefix, chunk_hash.hex())

    def lookup_key_prefixes(
        self,
        rank_namespaces: Sequence[RankNamespace],
    ) -> tuple[str, ...]:
        return tuple(
            PoolKey.build_prefix(
                self.metadata,
                tp_rank=tp_rank,
                pcp_rank=pcp_rank,
                dcp_rank=dcp_rank,
                pp_rank=pp_rank,
            )
            for tp_rank, pcp_rank, dcp_rank, pp_rank in rank_namespaces
        )

    def set_kv_caches_base_addr(self, base_addrs: list[int]) -> None:
        self.kv_caches_base_addr = base_addrs

    def set_block_len(self, block_lens: list[int]) -> None:
        self.block_stride = block_lens
        self.block_len = list(block_lens)

    def register_kv_caches(
        self,
        kv_caches: Sequence[torch.Tensor],
        num_blocks: int,
    ) -> None:
        # Map each region's base address to its entry in the parallel lists.
        region_index: dict[int, int] = {}
        base_addrs: list[int] = []
        block_strides: list[int] = []
        block_lens: list[int] = []

        tail_geom: list[list[tuple[int, int, int, int]]] | None = []

        def add_region(addr: int, block_stride: int, block_len: int) -> int:
            assert 0 < block_len <= block_stride
            index = region_index.get(addr)
            if index is None:
                region_index[addr] = len(base_addrs)
                base_addrs.append(addr)
                block_strides.append(block_stride)
                block_lens.append(block_len)
                if tail_geom is not None:
                    tail_geom.append([])
                return len(base_addrs) - 1
            # Several views can share a region (e.g. the layers of a
            # block-outermost buffer); keep the bytes up to the last one.
            block_lens[index] = max(block_lens[index], block_len)
            return index

        for kernel_cache in kv_caches:
            unit = _token_unit_geometry(
                kernel_cache, num_blocks, self.block_size, self.hash_block_size
            )
            cache, block_compact = group_compact_kernel_blocks(
                kernel_cache, num_blocks
            )
            storage = cache.untyped_storage()
            storage_addr = storage.data_ptr()
            storage_len = storage.nbytes()
            # Up to the last byte of this layer's block: a grouped manager
            # block can be compact yet gapped by kernel-block tail padding.
            block = cache[0]
            block_bytes = (
                sum((n - 1) * s for n, s in zip(block.shape, block.stride())) + 1
            ) * cache.element_size()
            if not block_compact:
                # One region per head, copying only that head's block (in a
                # block-outermost buffer the block stride spans every head).
                tail_geom = None
                for head_idx in range(cache.shape[1]):
                    head_cache = cache[:, head_idx]
                    assert is_non_overlapping_and_dense(head_cache[0])
                    add_region(
                        head_cache.data_ptr(),
                        head_cache.stride(0) * head_cache.element_size(),
                        head_cache[0].numel() * head_cache.element_size(),
                    )
            elif cache.stride(0) * cache.element_size() * num_blocks == storage_len:
                # Block-outermost buffer: each block holds every layer, so the
                # whole storage is one region. In block 0 this layer's data
                # starts at cache.data_ptr() - storage_addr and spans
                # block_bytes, so the block is used up to that end; the
                # region keeps the end of its last layer.
                index = add_region(
                    storage_addr,
                    storage_len // num_blocks,
                    cache.data_ptr() - storage_addr + block_bytes,
                )
                if tail_geom is not None and unit is not None:
                    tail_geom[index].append(
                        (cache.data_ptr() - storage_addr, *unit)
                    )
                else:
                    tail_geom = None
            else:
                index = add_region(
                    cache.data_ptr(),
                    cache.stride(0) * cache.element_size(),
                    block_bytes,
                )
                if tail_geom is not None and unit is not None:
                    tail_geom[index].append((0, *unit))
                else:
                    tail_geom = None
        self.kv_caches_base_addr = base_addrs
        self.block_stride = block_strides
        self.block_len = block_lens
        self._tail_geom = tail_geom
        self._tail_slices = {}
        self.tail_rows_on = False

    def enable_tail_rows(self) -> bool:
        """Store a partial tail block as the runs of its first rows only
        (``store_tail_rows``). Returns whether every view of the group is
        addressable by token units; if not, tails stay whole blocks."""
        geom = self._tail_geom
        self.tail_rows_on = bool(
            geom
            and all(geom)
            and all(
                off >= 0 and off + (self.block_size // tok - 1) * stride + length
                <= blen
                for views, blen in zip(geom, self.block_len)
                for off, stride, length, tok in views
            )
        )
        return self.tail_rows_on

    def tail_unit_tokens(self) -> int:
        """Row granularity of a tail object (the largest token unit)."""
        assert self._tail_geom is not None
        return max(tok for views in self._tail_geom for _, _, _, tok in views)

    def tail_slices(self, rows: int) -> list[list[tuple[int, int]]]:
        """Per region, the merged (offset, length) runs from the block start
        that hold the first ``rows`` tokens of every layer view."""
        cached = self._tail_slices.get(rows)
        if cached is not None:
            return cached
        assert self.tail_rows_on and 0 < rows < self.block_size
        out: list[list[tuple[int, int]]] = []
        for views in self._tail_geom or ():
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
            out.append([(start, length) for start, length in merged])
        self._tail_slices[rows] = out
        return out

    def prepare_value_for_block_rows(
        self, block_id: int, rows: int
    ) -> tuple[list[int], list[int]]:
        """Addresses and sizes of the first ``rows`` tokens of one block (a
        tail object under ``store_tail_rows``); the whole block when off or
        when ``rows`` reaches the block size."""
        if not self.tail_rows_on or rows >= self.block_size:
            return self.prepare_value_for_block(block_id)
        addrs: list[int] = []
        sizes: list[int] = []
        length = len(self.block_stride)
        for index, (base_addr, slices) in enumerate(
            zip(self.kv_caches_base_addr, self.tail_slices(rows), strict=True)
        ):
            block_addr = base_addr + block_id * self.block_stride[index % length]
            for start, size in slices:
                addrs.append(block_addr + start)
                sizes.append(size)
        return addrs, sizes

    def prepare_values(
        self,
        chunks: Sequence[tuple[int, int]],
        block_ids: list[int],
        shard_ids: Sequence[StoreShardId],
    ) -> tuple[list[list[int]], list[list[int]], list[int]]:
        if not chunks:
            return [], [], []
        assert len(chunks) == len(shard_ids) and all(
            shard_id == 0 for shard_id in shard_ids
        )
        base = np.asarray(self.kv_caches_base_addr, dtype=np.int64)
        length = len(self.block_stride)
        stride = np.asarray(
            [self.block_stride[i % length] for i in range(base.shape[0])],
            dtype=np.int64,
        )
        blen = np.asarray(
            [self.block_len[i % length] for i in range(base.shape[0])],
            dtype=np.int64,
        )
        n = len(chunks)
        starts = np.fromiter((c[0] for c in chunks), dtype=np.int64, count=n)
        spans = np.fromiter((c[1] for c in chunks), dtype=np.int64, count=n) - starts
        assert np.all(spans % self.hash_block_size == 0)
        bids = np.fromiter(
            (block_ids[i] for i in (starts // self.block_size).tolist()),
            dtype=np.int64,
            count=n,
        )
        addrs = base[None, :] + bids[:, None] * stride[None, :]
        block_counts = (spans + self.block_size - 1) // self.block_size
        # A chunk spanning several consecutive blocks also copies the
        # padding between them.
        sizes = stride[None, :] * (block_counts[:, None] - 1) + blen[None, :]
        return addrs.tolist(), sizes.tolist(), bids.tolist()

    def prepare_value_for_block(self, block_id: int) -> tuple[list[int], list[int]]:
        length = len(self.block_stride)
        return (
            [
                base_addr + block_id * self.block_stride[index % length]
                for index, base_addr in enumerate(self.kv_caches_base_addr)
            ],
            [
                self.block_len[index % length]
                for index in range(len(self.kv_caches_base_addr))
            ],
        )


class TPShardedStoreLayout(StoreLayout):
    """Store layout shared by divisible TP sizes."""

    store_format: str

    @classmethod
    def shared_namespace(cls, store_tp_size: int, pp_size: int) -> str:
        return (
            f"@store_tp:{store_tp_size}@store_pp:{pp_size}"
            f"@store_format:{cls.store_format}"
        )

    def __init__(
        self,
        metadata: KeyMetadata,
        block_size: int,
        hash_block_size: int,
        local_tp_size: int,
        store_tp_size: int,
        tp_rank: int,
        num_kv_heads: int,
    ) -> None:
        super().__init__(metadata, block_size, hash_block_size)
        self.shards_per_rank = store_tp_size // local_tp_size
        first_shard = tp_rank * self.shards_per_rank
        self.store_shard_ids = tuple(
            range(first_shard, first_shard + self.shards_per_rank)
        )
        self.store_tp_size = store_tp_size
        self.heads_per_store_shard = num_kv_heads // store_tp_size
        self.local_num_kv_heads = num_kv_heads // local_tp_size
        self._shard_key_prefixes = {
            shard_id: PoolKey.build_prefix(metadata, tp_rank=shard_id)
            for shard_id in self.store_shard_ids
        }
        self._shard_addr_bases = np.empty((self.shards_per_rank, 0), dtype=np.uint64)
        self._shard_block_strides = np.empty((self.shards_per_rank, 0), dtype=np.uint64)
        self._shard_sizes = np.empty((self.shards_per_rank, 0), dtype=np.uint64)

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
        pp_ranks = sorted({namespace[3] for namespace in rank_namespaces})
        return tuple(
            PoolKey.build_prefix(self.metadata, tp_rank=shard_id, pp_rank=pp_rank)
            for shard_id in range(self.store_tp_size)
            for pp_rank in pp_ranks
        )

    def _set_segment_templates(
        self, templates: Sequence[tuple[list[int], list[int], list[int]]]
    ) -> None:
        self._shard_addr_bases = np.asarray(
            [template[0] for template in templates], dtype=np.uint64
        )
        self._shard_block_strides = np.asarray(
            [template[1] for template in templates], dtype=np.uint64
        )
        self._shard_sizes = np.asarray(
            [template[2] for template in templates], dtype=np.uint64
        )

    def _has_packed_strides(
        self, head_stride: int, token_stride: int, content_bytes: int
    ) -> bool:
        raise NotImplementedError

    def _shard_segments(
        self, head_start: int, head_stride: int, token_stride: int, content_bytes: int
    ) -> Iterable[tuple[int, int]]:
        raise NotImplementedError

    def register_kv_caches(
        self,
        kv_caches: Sequence[torch.Tensor],
        num_blocks: int,
    ) -> None:
        templates: list[tuple[list[int], list[int], list[int]]] = [
            ([], [], []) for _ in range(self.shards_per_rank)
        ]
        for cache in kv_caches:
            if cache.ndim != 4 or tuple(cache.shape[:3]) != (
                num_blocks,
                self.local_num_kv_heads,
                self.block_size,
            ):
                raise ValueError(
                    "TP-shared Mooncake store requires packed KV caches with "
                    "logical shape (num_blocks, local_kv_heads, block_size, content)"
                )

            element_size = cache.element_size()
            block_stride, head_stride, token_stride, content_stride = (
                stride * element_size for stride in cache.stride()
            )
            content_bytes = cache.shape[3] * element_size
            if content_stride != element_size or not self._has_packed_strides(
                head_stride, token_stride, content_bytes
            ):
                raise ValueError(
                    "TP-shared Mooncake store requires packed "
                    f"{self.store_format} KV layout"
                )

            for local_shard, (addr_bases, block_strides, sizes) in enumerate(templates):
                head_start = local_shard * self.heads_per_store_shard
                for offset, size in self._shard_segments(
                    head_start, head_stride, token_stride, content_bytes
                ):
                    addr_bases.append(cache.data_ptr() + offset)
                    block_strides.append(block_stride)
                    sizes.append(size)

        self._set_segment_templates(templates)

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

        count = len(chunks)
        starts = np.fromiter(
            (chunk[0] for chunk in chunks), dtype=np.int64, count=count
        )
        ends = np.fromiter((chunk[1] for chunk in chunks), dtype=np.int64, count=count)
        if np.any(ends - starts != self.block_size):
            raise ValueError("TP-shared Mooncake store requires full KV blocks")

        first_shard = self.store_shard_ids[0]
        local_shards = np.fromiter(
            (shard_id - first_shard for shard_id in shard_ids),
            dtype=np.int64,
            count=count,
        )
        if np.any(local_shards < 0) or np.any(local_shards >= self.shards_per_rank):
            raise ValueError("Store shard is not owned by this TP rank")
        chunk_block_ids = np.fromiter(
            (block_ids[index] for index in (starts // self.block_size).tolist()),
            dtype=np.uint64,
            count=count,
        )
        addr_bases = self._shard_addr_bases[local_shards]
        block_strides = self._shard_block_strides[local_shards]
        addrs = addr_bases + chunk_block_ids[:, None] * block_strides
        sizes = self._shard_sizes[local_shards]
        return addrs.tolist(), sizes.tolist(), chunk_block_ids.tolist()


class LBHNCStoreLayout(TPShardedStoreLayout):
    """Native head-major layout shared by divisible TP sizes."""

    store_format = "tp_shared_lbhnc"

    def _has_packed_strides(
        self, head_stride: int, token_stride: int, content_bytes: int
    ) -> bool:
        return (
            token_stride == content_bytes
            and head_stride == self.block_size * content_bytes
        )

    def _shard_segments(
        self, head_start: int, head_stride: int, token_stride: int, content_bytes: int
    ) -> Iterable[tuple[int, int]]:
        yield head_start * head_stride, self.heads_per_store_shard * head_stride


class LBNHCStoreLayout(TPShardedStoreLayout):
    """Native token-major layout shared by divisible TP sizes."""

    store_format = "tp_shared_lbnhc"

    def _has_packed_strides(
        self, head_stride: int, token_stride: int, content_bytes: int
    ) -> bool:
        return (
            head_stride == content_bytes
            and token_stride == self.local_num_kv_heads * content_bytes
        )

    def _shard_segments(
        self, head_start: int, head_stride: int, token_stride: int, content_bytes: int
    ) -> Iterable[tuple[int, int]]:
        for token_idx in range(self.block_size):
            yield (
                token_idx * token_stride + head_start * head_stride,
                self.heads_per_store_shard * content_bytes,
            )


class ChunkedTokenDatabase:
    """Enumerates logical token chunks and their hashes."""

    def __init__(
        self,
        metadata: KeyMetadata,
        block_size: int,
        hash_block_size: int | None = None,
        store_layout: StoreLayout | None = None,
    ):
        self.metadata = metadata
        self.block_size = block_size
        self.hash_block_size = hash_block_size or block_size
        if self.block_size % self.hash_block_size != 0:
            raise ValueError(
                f"block_size ({self.block_size}) must be a multiple of "
                f"hash_block_size ({self.hash_block_size})"
            )
        self.store_layout = store_layout or RankLocalStoreLayout(
            metadata, block_size, self.hash_block_size
        )

    @property
    def kv_caches_base_addr(self) -> list[int]:
        return self._rank_local_layout().kv_caches_base_addr

    @property
    def block_stride(self) -> list[int]:
        return self._rank_local_layout().block_stride

    def _rank_local_layout(self) -> RankLocalStoreLayout:
        if not isinstance(self.store_layout, RankLocalStoreLayout):
            raise RuntimeError("This operation requires a rank-local Store layout")
        return self.store_layout

    def key_for(self, chunk_hash: BlockHash) -> str:
        return self._rank_local_layout().key_for(0, chunk_hash)

    def set_kv_caches_base_addr(self, kv_caches_base_addr: list[int]):
        self._rank_local_layout().set_kv_caches_base_addr(kv_caches_base_addr)

    def set_block_len(self, block_len: list[int]):
        self._rank_local_layout().set_block_len(block_len)

    def prepare_value_for_block(self, block_id: int) -> tuple[list[int], list[int]]:
        """Return addresses and sizes for one physical block slot."""
        return self._rank_local_layout().prepare_value_for_block(block_id)

    def process_tokens(
        self,
        token_len: int,
        block_hashes: Sequence[BlockHash],
        mask_num: int = 0,
        *,
        chunk_mask: list[bool] | None = None,
        put_step: int = 1,
        put_step_rank: int = 0,
    ) -> Iterable[tuple[int, int, BlockHash]]:
        """Process tokens and yield (start_idx, end_idx, block_hash) tuples.

        When there are fewer KV heads than TP ranks, chunks are distributed
        across TP ranks to avoid duplicate load/store. The assignment keys off
        the absolute ``chunk_id`` so a given chunk always lands on the same
        rank regardless of where the processed suffix begins.

        Args:
            token_len: Total number of tokens. Must be hash-block aligned and
                covered by ``block_hashes`` when hashes are present.
            block_hashes: Block hashes computed at ``hash_block_size`` granularity.
                When ``block_size > hash_block_size`` each group's ``block_size`` chunk
                is keyed by its last sub-hash via ``chunk_hashes_for_block_size``.
            mask_num: Number of tokens to skip from the beginning.
            chunk_mask: Optional mask relative to the first chunk after
                ``mask_num``. False entries are skipped before hash access.
            put_step: Stride for distributing chunks across ranks.
            put_step_rank: ``chunk_id % put_step`` value this rank stores.

        """
        assert put_step > 0
        if not block_hashes:
            return
        assert token_len % self.hash_block_size == 0
        assert token_len // self.hash_block_size <= len(block_hashes)
        start_chunk = max(0, cdiv(mask_num, self.block_size))
        max_chunks = cdiv(token_len, self.block_size)
        if chunk_mask is not None:
            max_chunks = min(max_chunks, start_chunk + len(chunk_mask))
        for chunk_id in range(start_chunk, max_chunks):
            if chunk_mask is not None and not chunk_mask[chunk_id - start_chunk]:
                continue
            if chunk_id % put_step != put_step_rank:
                continue
            start_idx = chunk_id * self.block_size
            end_idx = min(start_idx + self.block_size, token_len)
            h = block_hashes[end_idx // self.hash_block_size - 1]
            yield start_idx, end_idx, h


@dataclass(frozen=True)
class TailKeyBoundary:
    """Hash boundary used to key a group's tail block in the store.

    Attributes:
        group_id: KV-cache group containing the tail block.
        num_tokens: Token boundary whose prefix hash identifies the matched
            stored block. The loader uses
            ``block_hashes[num_tokens // hash_block_size - 1]`` instead of the
            hash implied by ``MooncakeLookupResult.hit_length``. This changes
            only the load key, not the reusable prefix.

    """

    group_id: int
    num_tokens: int


@dataclass
class MooncakeLookupResult:
    """Lookup result used to build the subsequent load request.

    Attributes:
        hit_length: Longest prefix that every KV-cache group can reuse after
            their individual cache hits converge.
        tail_key_boundaries: Hash boundary used to store each cache group's
            tail block when ``hit_length`` does not identify its store key.
            There is one entry per group for every nonzero hit.
        known_prefix_tokens: Local (GPU) hit the lookup trusted instead of
            probing the store (0 = the whole prefix was probed). Not on the
            wire; the client fills it in.

    """

    hit_length: int
    tail_key_boundaries: tuple[TailKeyBoundary, ...] = ()
    known_prefix_tokens: int = 0
    # Full-attention-only store hit when it runs deeper than ``hit_length``
    # (a shared prefix whose Mamba state is not stored): the shared-prefix
    # junction. 0 = none. Carried on the wire as a sentinel tail entry.
    attn_hit_length: int = 0


@dataclass
class LoadSpec:
    """Specification for loading KV cache from external store."""

    vllm_cached_tokens: int
    kvpool_cached_tokens: int
    can_load: bool
    token_len: int = 0
    tail_key_boundaries: tuple[TailKeyBoundary, ...] = ()
    # The request computes in its admission step: the worker waits for this
    # load before that step's forward instead of reporting it finished.
    same_step: bool = False


@dataclass
class RequestTracker:
    """Tracks per-request state across scheduler ticks."""

    req_id: str
    token_len: int
    allocated_block_ids: tuple[list[int], ...]
    num_saved_tokens: int = 0
    token_ids: list[int] | None = None
    has_pending_offload: bool = False
    # Snapshot of the prefill range length at tracker creation time.
    # For a fresh request this is len(prompt). For a resumed-from-preemption
    # request it includes previously-generated tokens, which are re-prefilled.
    prefill_end_tokens: int = 0
    partial_tail_sent: bool = False

    def reset(self) -> None:
        self.token_len = 0
        self.allocated_block_ids = ()
        self.num_saved_tokens = 0
        self.token_ids = None
        self.has_pending_offload = False
        self.prefill_end_tokens = 0
        self.partial_tail_sent = False

    def update(
        self,
        new_block_ids: tuple[list[int], ...] | list[int],
    ) -> None:
        # Backward-compat: accept a single list (broadcast to single group).
        if isinstance(new_block_ids, list):
            new_block_ids = (new_block_ids,)
        if len(new_block_ids) != len(self.allocated_block_ids):
            raise ValueError(
                f"Group count mismatch: tracker has "
                f"{len(self.allocated_block_ids)} groups, update has "
                f"{len(new_block_ids)}"
            )
        for existing, new in zip(self.allocated_block_ids, new_block_ids, strict=True):
            if new:
                existing.extend(new)


class BoundaryPut(NamedTuple):
    """A block stored under the hash of the prefix ending at ``num_tokens``."""

    group_id: int
    block_id: int
    num_tokens: int


@dataclass
class ReqMeta:
    """Per-request metadata for store put/get operations."""

    req_id: str
    token_len_chunk: int
    block_ids: tuple[list[int], ...]
    block_hashes: list[BlockHash]

    can_save: bool | None = None
    load_spec: LoadSpec | None = None
    current_event: torch.cuda.Event | None = None
    # Worker-side, set when the load is issued at bind (start_load_kv): the
    # load writes its blocks only after this event (recorded on the compute
    # stream at bind) completes, and load_issue_time is when it was issued.
    load_ready_event: torch.cuda.Event | None = None
    load_issue_time: float | None = None

    token_ids: list[int] | None = None
    # Absolute request offset represented by token_ids[0].
    token_ids_start: int = 0
    num_prompt_tokens: int | None = None
    # Total prefill tokens, including generated tokens replayed after preemption.
    prefill_end_tokens: int | None = None
    # Identifies this store job for the engine's lifetime. A request id cannot
    # serve that purpose: it is reused once a preempted request resumes, so it
    # would release the wrong job's blocks.
    store_job_id: int | None = None
    # Blocks stored under an explicit prefix hash rather than by position:
    # core-provided mamba "align" states (a block-aligned entry is a committed
    # snapshot, a non-aligned one the sub-block CoW prompt tail) and the
    # scheduler-resolved non-Mamba blocks of the prompt's partial tail. The
    # store-job reference keeps each block alive until every worker rank
    # finishes the job.
    boundary_puts: list[BoundaryPut] | None = None
    # Total computed prefix length at the end of this step.
    completed_token_len: int | None = None
    # Set on the save that first covers the whole prompt, so the scheduler
    # publishes the prompt's partial tail once rather than on every save.
    publish_partial_tail: bool = False
    # Prefix length this request resumed from (its first-step cache hit). Set,
    # with prune_superseded_checkpoints, on the job that stores the request's
    # first boundary state beyond it: once that put succeeds, the superseded
    # resume-point state and partial-tail keys are removed from the store.
    prune_resume_tokens: int = 0
    # Other resume states to remove, as (prefix length, delay in seconds), for
    # policies other than the default (``prune_policy``).
    prune_targets: tuple[tuple[int, float], ...] = ()
    # lag1: resume states whose producer ran on another rank, as (prefix length,
    # delay in seconds): the worker reads the producer's resume point from the
    # state's origin object and removes that state after the delay.
    prune_origin_lookups: tuple[tuple[int, float], ...] = ()
    # lag1: the prefix length this request resumed from, stored as the origin
    # object of every boundary state it stores (0 = none).
    state_origin_tokens: int = 0

    @staticmethod
    def from_request_tracker(
        tracker: RequestTracker,
        block_size: int,
        load_spec: LoadSpec | None = None,
        skip_save: bool | None = False,
        block_hashes: list[BlockHash] | None = None,
        save_partial_tail: bool = False,
        num_prompt_tokens: int | None = None,
    ) -> "ReqMeta | None":
        """Create ReqMeta from a RequestTracker."""
        if save_partial_tail:
            assert num_prompt_tokens is not None
        if block_hashes is None:
            block_hashes = []
        input_token_len = tracker.token_len

        token_ids_start = tracker.num_saved_tokens
        chunk_boundary = cdiv(token_ids_start + 1, block_size) * block_size
        num_tokens_to_save = input_token_len // block_size * block_size

        publish_tail = (
            save_partial_tail
            and not tracker.partial_tail_sent
            and num_prompt_tokens is not None
            and 0 < num_prompt_tokens <= input_token_len
        )
        skip_save = skip_save or (
            num_tokens_to_save < chunk_boundary and not publish_tail
        )
        # A ReqMeta must never carry both a save AND a load.
        # The save would also be wasted work — the bytes are being looked up
        # in the store right now. Later cached_reqs steps save new tokens
        # normally.
        if load_spec is not None and load_spec.can_load:
            skip_save = True
        if skip_save and load_spec is None:
            return None

        if not skip_save:
            tracker.num_saved_tokens = num_tokens_to_save
            tracker.partial_tail_sent |= publish_tail

        token_ids = None
        if tracker.token_ids and not skip_save:
            # Scheduler tracking continues while this job is handled by an
            # asynchronous worker, so metadata must own a stable snapshot.
            token_ids = tracker.token_ids[token_ids_start:num_tokens_to_save]

        if load_spec is not None and load_spec.can_load:
            logger.debug(
                "Scheduled to load %d tokens for request %s",
                load_spec.kvpool_cached_tokens,
                tracker.req_id,
            )
        else:
            load_spec = None

        logger.debug(
            "request:%s, meta save spec:%s, meta load spec:%s",
            tracker.req_id,
            not skip_save,
            load_spec,
        )
        return ReqMeta(
            req_id=tracker.req_id,
            token_len_chunk=num_tokens_to_save,
            block_ids=tracker.allocated_block_ids,
            can_save=not skip_save,
            load_spec=load_spec,
            block_hashes=block_hashes,
            token_ids=token_ids,
            token_ids_start=token_ids_start,
            num_prompt_tokens=num_prompt_tokens,
            prefill_end_tokens=tracker.prefill_end_tokens,
            completed_token_len=input_token_len,
            publish_partial_tail=publish_tail and not skip_save,
        )


@dataclass
class MooncakeStoreWorkerMetadata(KVConnectorWorkerMetadata):
    """Maps ``ReqMeta.store_job_id`` to the number of ranks done with that job."""

    completed_saves: dict[int, int] = field(default_factory=dict)

    def aggregate(
        self, other: "KVConnectorWorkerMetadata"
    ) -> "MooncakeStoreWorkerMetadata":
        assert isinstance(other, MooncakeStoreWorkerMetadata)
        for store_job_id, count in other.completed_saves.items():
            self.completed_saves[store_job_id] = (
                self.completed_saves.get(store_job_id, 0) + count
            )
        return self


class MooncakeStoreConnectorMetadata(KVConnectorMetadata):
    """Metadata passed from scheduler to worker."""

    def __init__(
        self,
        unfinished_request_ids: set[str],
        preempted_req_ids: set[str],
    ):
        self.requests: list[ReqMeta] = []
        self.unfinished_request_ids = unfinished_request_ids
        self.preempted_req_ids = preempted_req_ids
        # Loads this step's forward waits for (LoadSpec.same_step).
        self.same_step_load_ids: list[str] = []

    def add_request(self, req_meta: ReqMeta) -> None:
        self.requests.append(req_meta)
