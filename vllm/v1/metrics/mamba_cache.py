# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from weakref import WeakKeyDictionary, proxy

from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashWithGroupId,
    get_block_hash,
    get_group_id,
    make_block_hash_with_group_id,
)
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
from vllm.v1.metrics.stats import MambaCheckpointStats
from vllm.v1.request import Request


class MambaCheckpointMetrics:
    """Track missing checkpoints only while their matching GPU KV is resident."""

    def __init__(self, coordinator: HybridKVCacheCoordinator):
        self._coordinator = proxy(coordinator)
        pool = coordinator.block_pool
        self._cache = pool.cached_block_hash_to_block
        self._hash_size = pool.hash_block_size
        self._full: set[int] = set()
        self._mamba: set[int] = set()
        for group_id, manager in enumerate(coordinator.single_type_managers):
            if manager.block_pool is not pool:
                continue
            if isinstance(manager, FullAttentionManager):
                self._full.add(group_id)
            elif isinstance(manager, MambaManager):
                self._mamba.add(group_id)
        self._groups = self._full | self._mamba
        self._other_groups = tuple(
            gid
            for group in coordinator.attention_groups
            for gid in group.group_ids
            if gid not in self._mamba
        )
        self._evicted: set[BlockHash] = set()
        # Aborted async loads need not reach on_load_finished.
        self._pending: WeakKeyDictionary[Request, int] = WeakKeyDictionary()
        self._stats = MambaCheckpointStats()

    def reset(self) -> None:
        self._evicted.clear()
        self._pending.clear()

    def drain(self) -> MambaCheckpointStats:
        stats, self._stats = self._stats, MambaCheckpointStats()
        return stats

    def _complete(self, prefix: BlockHash, except_group: int) -> bool:
        return all(
            self._cache.get_one_block(make_block_hash_with_group_id(prefix, group))
            is not None
            for group in self._groups
            if group != except_group
        )

    def on_removed(self, keys: list[BlockHashWithGroupId], *, evicted: bool) -> None:
        for key in keys:
            if self._cache.get_one_block(key) is not None:
                continue  # Another copy still serves the same prefix.
            group_id = get_group_id(key)
            block_hash = get_block_hash(key)
            if group_id in self._full:
                self._evicted.discard(block_hash)
            elif (
                evicted
                and self._full
                and group_id in self._mamba
                and self._complete(block_hash, group_id)
            ):
                # Only the first lost group breaks a complete checkpoint.
                self._evicted.add(block_hash)
                self._stats.early_evictions += 1

    def on_cached(self, key: BlockHashWithGroupId) -> None:
        if not self._evicted or (group_id := get_group_id(key)) not in self._mamba:
            return
        block_hash = get_block_hash(key)
        if block_hash in self._evicted and self._complete(block_hash, group_id):
            self._evicted.remove(block_hash)

    def on_load(
        self, request: Request, local: int, end: int, *, async_load: bool
    ) -> None:
        if not self._evicted:
            return
        # Capture the overlap before allocating destinations can evict the KV.
        # Nested checkpoints cover the same prefix, so only count the deepest.
        limit = min(
            len(request.block_hashes), request.shared_prefix_boundary // self._hash_size
        )
        while limit * self._hash_size > local:
            if request.block_hashes[limit - 1] not in self._evicted:
                limit -= 1
                continue
            boundary = limit * self._hash_size
            # With one full-attention group, the local junction already
            # proves coverage. Check other groups or a junction extended
            # by the connector past its load.
            if len(self._other_groups) > 1 or request.shared_prefix_boundary > end:
                _, hits = self._coordinator.find_longest_cache_hit_per_group(
                    request.block_hashes, boundary, request.num_tokens
                )
                other_hit = min(hits[gid] for gid in self._other_groups)
                if other_hit < boundary:
                    limit = other_hit // self._hash_size
                    continue
            tokens = min(end, boundary) - local
            if async_load:
                self._pending[request] = tokens
            else:
                self._record_reload(tokens)
            break

    def on_load_finished(self, request: Request) -> None:
        if (
            self._pending
            and (tokens := self._pending.pop(request, None))
            and not request.has_failed_kv_load
        ):
            self._record_reload(tokens)

    def _record_reload(self, tokens: int) -> None:
        self._stats.reloads += 1
        self._stats.reload_tokens += tokens
