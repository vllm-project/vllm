# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Snapshot prefix caching with HiSparse."""

from collections.abc import Sequence

from vllm.utils.math_utils import cdiv, round_down
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.snapshot_kv_cache_coordinator import SnapshotKVCacheCoordinator
from vllm.v1.request import Request


class HiSparseSnapshotCoordinator(SnapshotKVCacheCoordinator):
    """Attention KV gets its keys once it is on the host. Only then a snapshot is made,
    if its states are still cached: a running request keeps its own until it ends."""

    def _commit_snapshots(self, request: Request, start: int = 0) -> None:
        rid, cache = request.request_id, self.snapshot_cache
        for states in self._checkpoints.pop(rid, {}).values():
            for gid, state in states.items() if not request.resumable else ():
                # The KV is not written yet. A paused session would keep it too long.
                cache.pools[gid].touch([state])
                cache.held_states.setdefault(request, []).append(state)
        self._commit_cached(request, self.get_blocks(rid), start)

    def _commit_cached(
        self, request: Request, tables: Sequence[list[KVCacheBlock]], start: int = 0
    ) -> None:
        cache, layout, hashes = self.snapshot_cache, self.layout, request.block_hashes
        step = layout.alignment
        start = round_down(max(cache.committed_length(request), start), step)
        end = min(request.num_computed_tokens, len(hashes) * self.hash_block_size)
        for position in range(start + step, end + 1, step):
            key = layout.key(hashes, position)
            if not all(
                pool is self.block_pool or pool.get_cached_block(key, [gid])
                for gid, pool in enumerate(cache.pools)
            ):
                break  # Pages are written in order.
            if all(
                cache.pools[gid].get_cached_block(key, [gid])
                for gid in layout.state_groups
            ):
                cache.commit(request, position, tables, None)

    def finish_written(self, request: Request) -> None:
        """The last pages of a request that is gone have reached the host."""
        cache = self.snapshot_cache
        end = len(request.block_hashes) * self.hash_block_size
        cache._move_pin(request, cache._last_snapshot(request.block_hashes, end))
        null = cache.pools[0].null_block
        sizes = self.group_block_sizes
        self._commit_cached(request, [[null] * cdiv(end, size) for size in sizes])
        cache.finish_request(request)
