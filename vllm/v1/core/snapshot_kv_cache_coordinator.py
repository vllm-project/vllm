# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Commit snapshots as requests compute, load and release KV."""

from collections import defaultdict
from collections.abc import Sequence
from itertools import chain

from vllm.logger import init_logger
from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator
from vllm.v1.core.kv_cache_utils import BlockHash, KVCacheBlock, trim_null_head
from vllm.v1.core.single_type_kv_cache_manager import (
    SingleTypeKVCacheManager,
    SnapshotStorage,
)
from vllm.v1.core.snapshot import SnapshotLayout
from vllm.v1.core.snapshot_prefix_cache import SnapshotCache
from vllm.v1.kv_cache_interface import KVCacheGroup
from vllm.v1.request import Request, RequestStatus

logger = init_logger(__name__)


def snapshot_storage(group: KVCacheGroup) -> SnapshotStorage | None:
    """How the group's manager stores snapshots. None if a derived class does not
    say, as its retention or allocation can differ."""
    cls = group.manager_cls
    return cls.snapshot_storage if "snapshot_storage" in vars(cls) else None


def select_snapshot_coordinator(
    groups: Sequence[KVCacheGroup],
) -> "type[SnapshotKVCacheCoordinator] | None":
    """The coordinator for these groups, or None to use block mode."""
    groups = [group for group in groups if group.prefix_cacheable]
    kinds = {snapshot_storage(group) for group in groups}
    if kinds <= {"prefix", "tail"}:
        # A request can resume after any block, not only where a state was saved.
        return None
    # TODO: models without full attention.
    if None in kinds or "prefix" not in kinds:
        logger.warning_once(
            "Using block prefix caching: snapshots do not support this layout yet: %s.",
            ", ".join(sorted({group.manager_cls.__name__ for group in groups})),
        )
        return None
    logger.info_once("Using snapshot prefix caching.")
    if any(group.host_resident for group in groups):
        from vllm.v1.hisparse.snapshot import HiSparseSnapshotCoordinator

        return HiSparseSnapshotCoordinator
    return SnapshotKVCacheCoordinator


class SnapshotKVCacheCoordinator(HybridKVCacheCoordinator):
    """Prefix caching by snapshot: one cache over every prefix-cacheable
    group, classified by `snapshot_storage`."""

    def verify_and_split_kv_cache_groups(self) -> None:
        super().verify_and_split_kv_cache_groups()
        # Per request and position, the states that its managers published.
        self._checkpoints: dict[str, dict[int, dict[int, KVCacheBlock]]] = defaultdict(
            lambda: defaultdict(dict)
        )
        config = self.kv_cache_config
        groups: dict[SnapshotStorage | None, dict[int, SingleTypeKVCacheManager]]
        groups = defaultdict(dict)
        for gid, group in enumerate(config.kv_cache_groups):
            if group.prefix_cacheable:
                manager = self.single_type_managers[gid]
                manager.on_checkpoint = self._record_checkpoint
                groups[snapshot_storage(group)][gid] = manager
        alignment = self._cache_hit_alignment_tokens
        assert config.cache_hit_alignment_tokens in (None, alignment)
        self.layout = SnapshotLayout(
            self.hash_block_size, alignment, self.group_block_sizes, groups
        )
        self.snapshot_cache = SnapshotCache(self.layout)
        self.connect_pools()

    def connect_pools(self) -> None:
        """Cache the blocks of every group's pool. Call again if a group changes
        pools, before anything is cached."""
        assert not self.snapshot_cache.nodes
        pools = [manager.block_pool for manager in self.single_type_managers]
        cache = self.snapshot_cache
        cache.pools = pools
        cache.pool_gids.clear()
        for gid in self.layout.cacheable_group_ids:
            pool = pools[gid]
            pool.prefix_cache = cache
            cache.pool_gids.setdefault(pool, []).append(gid)

    def reset_prefix_cache(self) -> bool:
        """Snapshots span pools, so reset either all of them or none."""
        for pool in self.snapshot_cache.pools:
            if pool.get_num_free_blocks() != pool.num_gpu_blocks - 1:
                return pool.reset_prefix_cache()  # Fails and logs why.
        return super().reset_prefix_cache()

    def find_longest_cache_hit(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
        num_request_tokens: int | None = None,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int, int]:
        return self.snapshot_cache.match(
            block_hashes,
            max_cache_hit_length,
            num_request_tokens or max_cache_hit_length + 1,
        )

    def _record_checkpoint(
        self, request_id: str, gid: int, position: int, block: KVCacheBlock
    ) -> None:
        """Stage the manager's own state until all groups finish caching."""
        if position % self.layout.alignment == 0:
            self._checkpoints[request_id][position][gid] = block

    def _num_cached_tokens(self, request_id: str) -> int:
        """The prefix that the request has cached so far."""
        return min(
            self.single_type_managers[gid].num_cached_block.get(request_id, 0)
            * self.group_block_sizes[gid]
            for gid in self.layout.kv_group_ids
        )

    def _commit_snapshots(self, request: Request, start: int = 0) -> None:
        """Commit a snapshot at each position after `start` where a state was
        published or, in a model with only windows, where one can end. Windows up to
        `start` have been tried."""
        rid, layout, cache = request.request_id, self.layout, self.snapshot_cache
        start = 0 if layout.pending_group_ids else start
        start = max(cache.committed_length(request), start)
        tables = self.get_blocks(rid)
        checkpoints = self._checkpoints.pop(rid, {})
        if not layout.pending_group_ids:
            # With sparse retention, few of the blocks have a key.
            gid = next(iter(layout.state_groups))
            for block in tables[gid][start // self.group_block_sizes[gid] :]:
                end = block.block_hash_num_tokens
                if end is not None and end % layout.alignment == 0:
                    checkpoints[end] = {}
        for position in sorted(checkpoints):
            if position > start:
                cache.commit(request, position, tables, checkpoints[position])

    def cache_blocks(self, request: Request, num_computed_tokens: int) -> None:
        rid = request.request_id
        # In most decode steps, no block has filled. The end of the prompt can lie
        # inside a block: that was cached before the request ran on.
        if (
            request.status == RequestStatus.RUNNING
            and request.num_computed_tokens >= request.num_prompt_tokens
        ):
            num_tokens = self.get_num_cacheable_tokens(num_computed_tokens)
            managers = self.single_type_managers
            if all(
                managers[gid].num_cached_block.get(rid, 0)
                >= num_tokens // managers[gid].block_size
                for gid in self.layout.cacheable_group_ids
            ):
                return
        start = self._num_cached_tokens(rid)
        drafters = self.layout.tail_groups
        num_held = [m.num_cached_block.get(rid, 0) for m in drafters.values()]
        super().cache_blocks(request, num_computed_tokens)
        for (gid, manager), first in zip(drafters.items(), num_held):
            # What they need depends on the next request, so no snapshot holds it.
            stop = manager.num_cached_block.get(rid)
            self.snapshot_cache.keep(gid, manager.req_to_blocks[rid][first:stop])
        self._commit_snapshots(request, start)

    def _completed_turn(self, request: Request) -> bool:
        return bool(self.layout.pending_group_ids) and request.status in (
            RequestStatus.FINISHED_STOPPED,
            RequestStatus.FINISHED_LENGTH_CAPPED,
            RequestStatus.FINISHED_REPETITION,
        )

    def pop_blocks_for_free(self, request: Request) -> list[KVCacheBlock]:
        # Finish cache bookkeeping while the managers still hold the blocks.
        rid = request.request_id
        for manager in self.single_type_managers:
            manager.cache_blocks_on_free(request)
        self._commit_snapshots(request)
        completed_turn = self._completed_turn(request)
        # Set by the router. Connectors reset the values, but leave the keys in place.
        params = request.kv_transfer_params or {}
        is_remote = not params.get("do_remote_decode") and (
            "do_remote_prefill" in params or "remote_prefiller" in params
        )
        if completed_turn and is_remote and self.layout.saves_newer_states:
            # A prefill node supplies the state of the next turn, so attention KV past
            # the last one here saves a part of that transfer.
            start = self.snapshot_cache.committed_length(request)
            for gid in self.layout.kv_group_ids:
                table = self.single_type_managers[gid].req_to_blocks[rid]
                first = start // self.group_block_sizes[gid]
                self.snapshot_cache.keep(gid, table[first:])
        self.snapshot_cache.finish_request(request, completed_turn, is_remote)
        tables = [m.pop_blocks_for_free(rid) for m in self.single_type_managers]
        return list(chain.from_iterable(reversed(trim_null_head(t)) for t in tables))
