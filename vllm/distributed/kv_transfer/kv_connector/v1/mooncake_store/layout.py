# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Adapted from vllm-project/vllm-ascend
# (vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/).
"""Store keys and tensor layouts for MooncakeStoreConnector."""

import hashlib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import NamedTuple, cast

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


def group_compact_kernel_blocks(
    cache: torch.Tensor, num_blocks: int
) -> tuple[torch.Tensor, bool]:
    """Group a layer cache to `num_blocks` manager blocks and report whether
    each manager block is one gapless byte run (moves as one region).

    Decided on the kernel-block view, before grouping: a manager block is a run
    of consecutive kernel blocks, so it is compact whenever each kernel block
    is. The grouped `cache[0]` alone cannot tell: tail padding in every
    kernel block makes it non-dense although no other block's data sits in the
    gaps.
    """
    compact = is_non_overlapping_and_dense(cache[0])
    return group_kernel_blocks(cache, num_blocks), compact


def _schema_fingerprint(parts: tuple[object, ...]) -> str:
    return hashlib.sha256(repr(parts).encode()).hexdigest()[:16]


@dataclass(slots=True)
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

    def to_string(self) -> str:
        return self.build_key_string(
            self.build_prefix(self.key_metadata), self.chunk_hash
        )


StoreShardId = int
# Physical ranks encoded in a rank-local key: (TP, PCP, DCP, PP).
RankNamespace = tuple[int, int, int, int]


class StoreLayout:
    """Store payload layout for one KV-cache group on one local TP rank."""

    store_format = "rank_local"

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

    def should_put_shard(
        self,
        shard_id: StoreShardId,
        chunk_id: int,
        tp_rank: int,
        group_id: int,
    ) -> bool:
        """Whether this TP rank writes `shard_id` for `chunk_id`."""
        return True

    def shard_replication_factor(self, shard_id: StoreShardId) -> int:
        """Number of TP ranks holding identical bytes for `shard_id`."""
        return 1

    def shard_replica_rank(self, shard_id: StoreShardId) -> int:
        """This rank's 0-based index within its replica group for `shard_id`."""
        return 0

    def shard_replica_tp_ranks(self, shard_id: StoreShardId) -> tuple[int, ...]:
        """Ordered TP ranks sharing identical KV bytes for `shard_id`."""
        return (self.metadata.tp_rank,)

    def region_byte_views(self, shard_id: StoreShardId) -> tuple[torch.Tensor, ...]:
        """2D uint8 views `(num_blocks, block_len)` covering registered regions."""
        return ()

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
        *,
        replication_factor: int = 1,
        raw_tp_rank: int | None = None,
    ) -> None:
        super().__init__(metadata, block_size, hash_block_size)
        if replication_factor <= 0:
            raise ValueError(
                f"replication_factor must be positive, got {replication_factor}"
            )
        self._key_prefix = PoolKey.build_prefix(metadata)
        self._replication_factor = replication_factor
        self._raw_tp_rank = raw_tp_rank if raw_tp_rank is not None else metadata.tp_rank
        self.kv_caches_base_addr: list[int] = []
        self.block_stride: list[int] = []
        # Bytes at the start of each block that are stored: up to the last
        # byte of the group's data, skipping e.g. the padding of a Mamba state
        # up to the attention page size.
        self.block_len: list[int] = []
        self._region_byte_views: tuple[torch.Tensor, ...] = ()

    @property
    def local_shard_ids(self) -> tuple[StoreShardId, ...]:
        return (0,)

    def shard_replication_factor(self, shard_id: StoreShardId) -> int:
        assert shard_id == 0
        return self._replication_factor

    def shard_replica_rank(self, shard_id: StoreShardId) -> int:
        assert shard_id == 0
        if self._replication_factor <= 1:
            return 0
        return self._raw_tp_rank % self._replication_factor

    def shard_replica_tp_ranks(self, shard_id: StoreShardId) -> tuple[int, ...]:
        assert shard_id == 0
        if self._replication_factor <= 1:
            return (self._raw_tp_rank,)
        start = (
            self._raw_tp_rank // self._replication_factor
        ) * self._replication_factor
        return tuple(range(start, start + self._replication_factor))

    def region_byte_views(self, shard_id: StoreShardId) -> tuple[torch.Tensor, ...]:
        assert shard_id == 0
        return self._region_byte_views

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
        *,
        shared_storage_addrs: set[int] | None = None,
    ) -> None:
        # Map each region's base address to its entry in the parallel lists.
        region_index: dict[int, int] = {}
        base_addrs: list[int] = []
        block_strides: list[int] = []
        block_lens: list[int] = []
        region_storages: list[tuple[torch.UntypedStorage, int, torch.device]] = []

        def add_region(
            addr: int,
            block_stride: int,
            block_len: int,
            storage: torch.UntypedStorage,
            device: torch.device,
        ) -> None:
            assert 0 < block_len <= block_stride
            index = region_index.get(addr)
            if index is None:
                region_index[addr] = len(base_addrs)
                base_addrs.append(addr)
                block_strides.append(block_stride)
                block_lens.append(block_len)
                region_storages.append((storage, addr - storage.data_ptr(), device))
            else:
                # Several views can share a region (e.g. the layers of a
                # block-outermost buffer); keep the bytes up to the last one.
                block_lens[index] = max(block_lens[index], block_len)

        for cache in kv_caches:
            cache, block_compact = group_compact_kernel_blocks(cache, num_blocks)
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
                for head_idx in range(cache.shape[1]):
                    head_cache = cache[:, head_idx]
                    assert is_non_overlapping_and_dense(head_cache[0])
                    add_region(
                        head_cache.data_ptr(),
                        head_cache.stride(0) * head_cache.element_size(),
                        head_cache[0].numel() * head_cache.element_size(),
                        storage,
                        cache.device,
                    )
            elif (
                shared_storage_addrs is None or storage_addr not in shared_storage_addrs
            ) and cache.stride(0) * cache.element_size() * num_blocks == storage_len:
                # Block-outermost buffer: each block holds every layer, so the
                # whole storage is one region. In block 0 this layer's data
                # starts at cache.data_ptr() - storage_addr and spans
                # block_bytes, so the block is used up to that end; the
                # region keeps the end of its last layer.
                add_region(
                    storage_addr,
                    storage_len // num_blocks,
                    cache.data_ptr() - storage_addr + block_bytes,
                    storage,
                    cache.device,
                )
            else:
                add_region(
                    cache.data_ptr(),
                    cache.stride(0) * cache.element_size(),
                    block_bytes,
                    storage,
                    cache.device,
                )
        self.kv_caches_base_addr = base_addrs
        self.block_stride = block_strides
        self.block_len = block_lens
        self._region_byte_views = tuple(
            torch.empty(0, dtype=torch.uint8, device=device).set_(
                storage,
                byte_offset,
                (num_blocks, blen),
                (bstride, 1),
            )
            for (storage, byte_offset, device), bstride, blen in zip(
                region_storages, block_strides, block_lens, strict=True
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


class MixedRankLocalStoreLayout(StoreLayout):
    """Rank-local Store layout split by per-layer TP replication factor.

    When one KV-cache group mixes TP-replicated layers (such as MLA and DSA
    indexer layers) with TP-sharded layers (such as TP-sharded MHA draft
    attention), storing the whole group under each TP rank duplicates the
    replicated layers `tp_size` times. Splitting the group into one sub-shard
    per distinct replication factor lets replicated layers share a rank-agnostic
    key (written once per block across the replica set) while sharded layers
    keep rank-local keys.
    """

    store_format = "mixed_rank_local"

    def __init__(
        self,
        metadata: KeyMetadata,
        block_size: int,
        hash_block_size: int,
        tp_rank: int,
        group_put_step: int,
        layer_replication_factors: dict[str, int],
        *,
        dcp_size: int = 1,
    ) -> None:
        super().__init__(metadata, block_size, hash_block_size)
        if dcp_size <= 0:
            raise ValueError(f"dcp_size must be positive, got {dcp_size}")
        distinct_factors = tuple(
            sorted(set(layer_replication_factors.values()), reverse=True)
        )
        if not distinct_factors or any(factor <= 0 for factor in distinct_factors):
            raise ValueError(
                "MixedRankLocalStoreLayout requires non-empty positive "
                f"replication factors, got {distinct_factors}"
            )
        if len(distinct_factors) == 1 and distinct_factors[0] <= group_put_step:
            raise ValueError(
                "MixedRankLocalStoreLayout requires multiple replication "
                "factors or a replication factor exceeding group_put_step"
            )
        if group_put_step <= 0 or any(
            factor % group_put_step != 0 for factor in distinct_factors
        ):
            raise ValueError(
                f"Replication factors {distinct_factors} must be multiples of "
                f"group_put_step={group_put_step}"
            )
        if dcp_size > 1 and group_put_step != 1:
            raise ValueError(
                f"dcp_size={dcp_size} requires group_put_step=1, got {group_put_step}"
            )
        replicated_factors = [f for f in distinct_factors if f > 1]
        if dcp_size > 1 and len(replicated_factors) > 1:
            raise ValueError(
                f"dcp_size={dcp_size} supports at most one replicated factor, "
                f"got {distinct_factors}"
            )
        self._shard_factors = distinct_factors
        self._shard_ids: tuple[StoreShardId, ...] = tuple(range(len(distinct_factors)))
        self._group_put_step = group_put_step
        self._dcp_size = dcp_size
        self._layer_to_shard: dict[str, StoreShardId] = {
            name: distinct_factors.index(factor)
            for name, factor in layer_replication_factors.items()
        }
        shard_metadatas: list[KeyMetadata] = []
        shard_replica_ranks: list[int] = []
        shard_replica_tp_ranks: list[tuple[int, ...]] = []
        for shard_id, factor in enumerate(distinct_factors):
            replica_tp_ranks: tuple[int, ...]
            if factor == 1:
                canonical_tp_rank = tp_rank
                replica_rank = 0
                replica_tp_ranks = (tp_rank,)
            elif dcp_size > 1:
                dcp_rank = tp_rank % dcp_size
                canonical_tp_rank = dcp_rank
                replica_rank = tp_rank // dcp_size
                replica_tp_ranks = tuple(dcp_rank + r * dcp_size for r in range(factor))
            else:
                canonical_tp_rank = tp_rank // factor
                replica_rank = tp_rank % factor
                group_start = canonical_tp_rank * factor
                replica_tp_ranks = tuple(range(group_start, group_start + factor))
            shard_metadatas.append(
                replace(
                    metadata,
                    tp_rank=canonical_tp_rank,
                    store_namespace=f"{metadata.store_namespace}@sub:{shard_id}",
                )
            )
            shard_replica_ranks.append(replica_rank)
            shard_replica_tp_ranks.append(replica_tp_ranks)
        self._shard_metadatas = tuple(shard_metadatas)
        self._shard_replica_ranks = tuple(shard_replica_ranks)
        self._shard_replica_tp_ranks = tuple(shard_replica_tp_ranks)
        self._shard_layouts: tuple[RankLocalStoreLayout, ...] = tuple(
            RankLocalStoreLayout(shard_meta, block_size, hash_block_size)
            for shard_meta in self._shard_metadatas
        )

    @property
    def local_shard_ids(self) -> tuple[StoreShardId, ...]:
        return self._shard_ids

    @property
    def shard_factors(self) -> tuple[int, ...]:
        return self._shard_factors

    def shard_replication_factor(self, shard_id: StoreShardId) -> int:
        return self._shard_factors[shard_id]

    def shard_replica_rank(self, shard_id: StoreShardId) -> int:
        return self._shard_replica_ranks[shard_id]

    def shard_replica_tp_ranks(self, shard_id: StoreShardId) -> tuple[int, ...]:
        return self._shard_replica_tp_ranks[shard_id]

    def region_byte_views(self, shard_id: StoreShardId) -> tuple[torch.Tensor, ...]:
        return self._shard_layouts[shard_id].region_byte_views(0)

    def key_for(self, shard_id: StoreShardId, chunk_hash: BlockHash) -> str:
        return self._shard_layouts[shard_id].key_for(0, chunk_hash)

    def should_put_shard(
        self,
        shard_id: StoreShardId,
        chunk_id: int,
        tp_rank: int,
        group_id: int,
    ) -> bool:
        factor = self._shard_factors[shard_id]
        if factor <= self._group_put_step:
            return True
        replica_rank = (
            tp_rank // self._dcp_size if self._dcp_size > 1 else tp_rank % factor
        )
        return (replica_rank + group_id) % factor == chunk_id % factor

    def lookup_key_prefixes(
        self,
        rank_namespaces: Sequence[RankNamespace],
    ) -> tuple[str, ...]:
        prefixes: list[str] = []
        for shard_id, factor in enumerate(self._shard_factors):
            if factor == 1:
                shard_namespaces = sorted(set(rank_namespaces))
            elif self._dcp_size > 1:
                shard_namespaces = sorted(
                    {
                        (ns_tp_rank % self._dcp_size, pcp_rank, dcp_rank, pp_rank)
                        for ns_tp_rank, pcp_rank, dcp_rank, pp_rank in rank_namespaces
                    }
                )
            else:
                rel_factor = factor // self._group_put_step
                shard_namespaces = sorted(
                    {
                        (ns_tp_rank // rel_factor, pcp_rank, dcp_rank, pp_rank)
                        for ns_tp_rank, pcp_rank, dcp_rank, pp_rank in rank_namespaces
                    }
                )
            prefixes.extend(
                self._shard_layouts[shard_id].lookup_key_prefixes(shard_namespaces)
            )
        return tuple(prefixes)

    def register_kv_caches(
        self,
        kv_caches: Sequence[torch.Tensor],
        num_blocks: int,
    ) -> None:
        raise NotImplementedError(
            "MixedRankLocalStoreLayout requires register_kv_caches_by_layer"
        )

    def register_kv_caches_by_layer(
        self,
        cache_by_layer: dict[str, Sequence[torch.Tensor]],
        num_blocks: int,
    ) -> None:
        shard_tensors: list[list[torch.Tensor]] = [[] for _ in self._shard_layouts]
        storage_owners: dict[int, set[StoreShardId]] = {}
        for layer_name, shard_id in self._layer_to_shard.items():
            views = cache_by_layer.get(layer_name)
            if not views:
                raise ValueError(f"Missing KV cache tensor for layer {layer_name!r}")
            for cache in views:
                shard_tensors[shard_id].append(cache)
                storage_owners.setdefault(
                    cache.untyped_storage().data_ptr(), set()
                ).add(shard_id)

        shared_storage_addrs = {
            addr for addr, owners in storage_owners.items() if len(owners) > 1
        }
        for shard_layout, tensors in zip(
            self._shard_layouts, shard_tensors, strict=True
        ):
            shard_layout.register_kv_caches(
                tensors,
                num_blocks,
                shared_storage_addrs=shared_storage_addrs or None,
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

        num_items = len(chunks)
        out_addrs: list[list[int]] = [[] for _ in range(num_items)]
        out_sizes: list[list[int]] = [[] for _ in range(num_items)]
        out_bids: list[int] = [0] * num_items

        indices_by_shard: list[list[int]] = [[] for _ in self._shard_layouts]
        chunks_by_shard: list[list[tuple[int, int]]] = [[] for _ in self._shard_layouts]
        for idx, (chunk, shard_id) in enumerate(zip(chunks, shard_ids, strict=True)):
            indices_by_shard[shard_id].append(idx)
            chunks_by_shard[shard_id].append(chunk)

        for shard_id, shard_layout in enumerate(self._shard_layouts):
            shard_indices = indices_by_shard[shard_id]
            if not shard_indices:
                continue
            s_addrs, s_sizes, s_bids = shard_layout.prepare_values(
                chunks_by_shard[shard_id],
                block_ids,
                [0] * len(shard_indices),
            )
            for idx, addr, size, bid in zip(
                shard_indices, s_addrs, s_sizes, s_bids, strict=True
            ):
                out_addrs[idx] = addr
                out_sizes[idx] = size
                out_bids[idx] = bid

        return out_addrs, out_sizes, out_bids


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
    ) -> None:
        super().__init__(metadata, block_size, hash_block_size)
        self.store_chunk_size = store_chunk_size or block_size
        if block_size % self.store_chunk_size:
            raise ValueError("Store chunk size must divide the local block size")
        self.shards_per_rank = store_tp_size // local_tp_size
        first_shard = tp_rank * self.shards_per_rank
        self.store_shard_ids = tuple(
            range(first_shard, first_shard + self.shards_per_rank)
        )
        self.store_tp_size = store_tp_size
        self._shard_key_prefixes = {
            shard_id: PoolKey.build_prefix(metadata, tp_rank=shard_id)
            for shard_id in self.store_shard_ids
        }
        self._chunk_addr_bases: np.ndarray | list[np.ndarray] = []
        self._chunk_block_strides: np.ndarray | list[np.ndarray] = []
        self._chunk_sizes: np.ndarray | list[np.ndarray] = []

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
        self,
        templates: Sequence[Sequence[tuple[list[int], list[int], list[int]]]],
    ) -> None:
        self._chunk_addr_bases = []
        self._chunk_block_strides = []
        self._chunk_sizes = []
        for chunk in templates:
            bases, strides, sizes = zip(*chunk, strict=True)
            self._chunk_addr_bases.append(np.asarray(bases, dtype=np.uint64))
            self._chunk_block_strides.append(np.asarray(strides, dtype=np.uint64))
            self._chunk_sizes.append(np.asarray(sizes, dtype=np.uint64))
        if len({chunk.shape for chunk in self._chunk_addr_bases}) == 1:
            self._chunk_addr_bases = np.stack(self._chunk_addr_bases)
            self._chunk_block_strides = np.stack(self._chunk_block_strides)
            self._chunk_sizes = np.stack(self._chunk_sizes)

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

        first_shard = self.store_shard_ids[0]
        # Small batches avoid NumPy indexing setup.
        if len(chunks) > 16 and isinstance(self._chunk_addr_bases, np.ndarray):
            starts, ends = np.asarray(chunks, dtype=np.int64).T
            spans = ends - starts
            if np.any(starts % self.store_chunk_size) or np.any(
                (spans <= 0) | (spans > self.store_chunk_size)
            ):
                raise ValueError("Invalid Store chunk boundary")
            block_indices, offsets = np.divmod(starts, self.block_size)
            chunk_indices = offsets // self.store_chunk_size
            local_shards = np.asarray(shard_ids, dtype=np.int64) - first_shard
            if np.any((local_shards < 0) | (local_shards >= self.shards_per_rank)):
                raise ValueError("Store shard is not owned by this TP rank")
            if np.any(block_indices >= len(block_ids)):
                raise ValueError("Store chunk has no local cache block")
            selected_blocks = np.fromiter(
                (block_ids[index] for index in block_indices.tolist()),
                dtype=np.uint64,
                count=len(chunks),
            )
            bases = self._chunk_addr_bases[chunk_indices, local_shards]
            strides = cast(np.ndarray, self._chunk_block_strides)[
                chunk_indices, local_shards
            ]
            batch_sizes = cast(np.ndarray, self._chunk_sizes)[
                chunk_indices, local_shards
            ]
            batch_addrs = bases + selected_blocks[:, None] * strides
            return batch_addrs.tolist(), batch_sizes.tolist(), selected_blocks.tolist()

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
            local_shard = shard_id - first_shard
            if not 0 <= local_shard < self.shards_per_rank:
                raise ValueError("Store shard is not owned by this TP rank")
            if block_index >= len(block_ids):
                raise ValueError("Store chunk has no local cache block")
            block_id = block_ids[block_index]
            bases = self._chunk_addr_bases[chunk_index][local_shard]
            strides = self._chunk_block_strides[chunk_index][local_shard]
            addrs.append((bases + block_id * strides).tolist())
            sizes.append(self._chunk_sizes[chunk_index][local_shard].tolist())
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
    ) -> None:
        super().__init__(
            metadata,
            block_size,
            hash_block_size,
            local_tp_size,
            store_tp_size,
            tp_rank,
            store_chunk_size,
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
        if cache.ndim == 4:
            cache = cache.unsqueeze(1)
        if cache.ndim != 5 or cache.shape[0] != num_blocks:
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
    ) -> None:
        templates: list[list[tuple[list[int], list[int], list[int]]]] = [
            [([], [], []) for _ in range(self.shards_per_rank)]
            for _ in range(self.chunks_per_block)
        ]
        for cache, spec in zip(kv_caches, self.layer_specs, strict=True):
            strides = self._cache_strides(cache, spec, num_blocks)
            for chunk_index, chunk_templates in enumerate(templates):
                state_start, state_end = self._state_range(
                    spec, self.store_chunk_size, chunk_index
                )
                if state_end > strides.kernel_blocks * strides.num_states:
                    raise ValueError("Store chunk exceeds the local attention block")
                for local_shard, (
                    addr_bases,
                    block_strides,
                    sizes,
                ) in enumerate(chunk_templates):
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
        conv = derive_mamba_conv_split(spec, local_tp_size, require_dim_first=False)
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
