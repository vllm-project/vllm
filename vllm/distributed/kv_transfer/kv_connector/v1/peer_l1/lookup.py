# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run core prefix matching over local and external block residency."""

from collections.abc import Callable
from copy import copy
from dataclasses import replace

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_coordinator import (
    HybridKVCacheCoordinator,
    get_kv_cache_coordinator,
)
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    KVCacheBlock,
    get_block_hash,
    make_block_hash_with_group_id,
)
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import KVCacheConfig

BlockPresence = Callable[[BlockHash, int], bool]


class _PresenceBlockPool(BlockPool):
    def __init__(self, hash_block_size: int, num_hash_lookahead_tokens: int):
        super().__init__(
            1,
            enable_caching=True,
            hash_block_size=hash_block_size,
            num_hash_lookahead_tokens=num_hash_lookahead_tokens,
        )
        self.presence: BlockPresence | None = None
        self.hit_blocks: dict[tuple[BlockHash, int], KVCacheBlock] = {}

    def get_cached_block(
        self, block_hash: BlockHash, kv_cache_group_ids: list[int]
    ) -> list[KVCacheBlock] | None:
        assert self.presence is not None
        if not all(self.presence(block_hash, group) for group in kv_cache_group_ids):
            return None
        result = []
        for group in kv_cache_group_ids:
            key = (block_hash, group)
            block = self.hit_blocks.get(key)
            if block is None:
                block = KVCacheBlock(
                    len(self.hit_blocks) + 1,
                    block_hash=make_block_hash_with_group_id(block_hash, group),
                )
                self.hit_blocks[key] = block
            result.append(block)
        return result


class ExternalKVCacheLookup:
    """Apply the core coordinator to a request-scoped residency provider.

    Group indices are the original configuration indices, including groups
    that opt out of prefix caching. Local presence must be checked block by
    block: sliding windows need not retain the entire local token prefix.
    """

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        *,
        max_model_len: int,
        max_in_flight_tokens: int,
        scheduler_block_size: int,
        hash_block_size: int,
        num_hash_lookahead_tokens: int = 0,
    ) -> None:
        self._pool = _PresenceBlockPool(hash_block_size, num_hash_lookahead_tokens)
        self._coordinator = get_kv_cache_coordinator(
            replace(kv_cache_config, num_blocks=1),
            max_model_len=max_model_len,
            max_in_flight_tokens=max_in_flight_tokens,
            enable_caching=True,
            enable_kv_cache_events=False,
            dcp_world_size=1,
            scheduler_block_size=scheduler_block_size,
            hash_block_size=hash_block_size,
            num_hash_lookahead_tokens=num_hash_lookahead_tokens,
            allow_partial_hash_hits=False,
        )
        self._hash_size = hash_block_size
        self._alignment = scheduler_block_size
        groups = kv_cache_config.kv_cache_groups
        full = tuple(
            i
            for i, g in enumerate(groups)
            if g.prefix_cacheable and issubclass(g.manager_cls, FullAttentionManager)
        )
        # Only ordinary whole-block lookups can be reconstructed by slicing.
        self._full_groups = (
            full
            if all(
                groups[i].manager_cls is FullAttentionManager
                and scheduler_block_size % groups[i].block_size == 0
                and groups[i].block_size % hash_block_size == 0
                for i in full
            )
            else ()
        )
        self._full_strides = tuple(
            g.block_size // hash_block_size if i in self._full_groups else 0
            for i, g in enumerate(groups)
        )
        self._coordinator.block_pool = self._pool
        for manager in self._coordinator.single_type_managers:
            manager.block_pool = self._pool
            manager._null_block = self._pool.null_block

        self._sparse_coordinator = None
        if self._full_groups and isinstance(
            self._coordinator, HybridKVCacheCoordinator
        ):
            self._sparse_coordinator = copy(self._coordinator)
            self._sparse_coordinator.attention_groups = [
                group
                for group in self._coordinator.attention_groups
                if not issubclass(group.manager_cls, FullAttentionManager)
            ]

    def find_longest_cache_hit(
        self,
        block_hashes: list[BlockHash],
        max_length: int,
        presence: BlockPresence,
        *,
        num_request_tokens: int | None = None,
        verified_full_groups: tuple[int, ...] = (),
    ) -> tuple[int, tuple[tuple[BlockHash | None, ...], ...]]:
        """Return the absolute hit length and required hashes in table order.

        `verified_full_groups` have every whole block through `max_length`.
        Other layouts still run the coordinator's normal presence checks.
        """
        full_prefix_verified = (
            bool(verified_full_groups)
            and verified_full_groups == self._full_groups
            and max_length % self._alignment == 0
            and max_length <= len(block_hashes) * self._hash_size
        )
        self._pool.presence = presence
        try:
            coordinator = (
                self._sparse_coordinator if full_prefix_verified else self._coordinator
            )
            if coordinator is not None:
                blocks, length, _ = coordinator.find_longest_cache_hit(
                    block_hashes, max_length, num_request_tokens
                )
            else:
                # The verified full group only needs a slot for its reconstructed table.
                blocks, length = ([],), max_length
            return length, tuple(
                tuple(block_hashes[stride - 1 : length // self._hash_size : stride])
                if full_prefix_verified and stride
                else tuple(
                    None
                    if b.is_null or b.block_hash is None
                    else get_block_hash(b.block_hash)
                    for b in group
                )
                for group, stride in zip(blocks, self._full_strides, strict=True)
            )
        finally:
            self._pool.presence = None
            self._pool.hit_blocks.clear()
