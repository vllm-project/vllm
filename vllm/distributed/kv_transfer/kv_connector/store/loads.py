# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Core-side planning of loads from a KV store.

Core decides what a request can load with its own prefix-cache rules, run over
the GPU prefix cache and the store together; the store only answers which keys
it holds (`KVStoreConnector`).
"""

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from vllm.distributed.kv_transfer.kv_connector.store.interface import (
    KVKey,
    KVStoreConnector,
    LookupResult,
)
from vllm.utils.math_utils import round_down
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.block_pool import CachedBlockLookup
from vllm.v1.core.kv_cache_coordinator import find_prefix_cache_hit
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    KVCacheBlock,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.kv_cache_interface import KVCacheConfig, prefix_lookup_groups

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.request import Request

# Reservations that may find planned keys gone before a request recomputes
# instead of loading.
_MAX_RESERVATIONS = 2


@dataclass
class StoreLoadJob:
    """KV to copy from a store into a request's GPU blocks.

    `block_ids[i]` is the GPU block of `keys[i]` in its group. `block_hashes`
    are the request's hashes for the loaded prefix, for stores that keep a
    key's KV in several objects.
    """

    request_id: str
    keys: list[KVKey]
    block_ids: list[int]
    block_hashes: list[BlockHash]


@dataclass
class _Lookup:
    """A waiting request's store lookup, kept until its blocks are allocated."""

    # Number of tokens and last block hash of the request it was built for.
    signature: tuple[int, BlockHash | None]
    keys: list[KVKey]
    max_end: int
    # Block hash -> the token its prefix ends at.
    ends: dict[BlockHash, int]
    # Keys a reservation found gone, missing from then on.
    gone: set[KVKey] = field(default_factory=set)
    failed_reservations: int = 0
    # The reserved load: (external tokens, keys).
    plan: tuple[int, list[KVKey]] | None = None


_NULL_BLOCK = KVCacheBlock(block_id=NULL_BLOCK_ID, is_null=True)
# The blocks that stand for the local hit and for store keys in hit searches
# over `_StoreView`; never GPU blocks.
_LOCAL_BLOCK = KVCacheBlock(block_id=-1)
_STORE_BLOCK_ID = -2


class _StoreView(CachedBlockLookup):
    """The blocks a hit past the scheduler's local hit can use: every block
    ending within the local hit, which the scheduler found cached, and the
    store's keys after it."""

    def __init__(
        self,
        hash_block_size: int,
        ends: dict[BlockHash, int],
        num_local_tokens: int,
        available: dict[tuple[int, BlockHash], KVKey],
    ):
        self.hash_block_size = hash_block_size
        self.null_block = _NULL_BLOCK
        self._ends = ends
        self._num_local_tokens = num_local_tokens
        self._available = available
        # Store key end -> the block standing for it. It carries the end so a
        # hit that another group cuts short inside the block still loads the
        # key.
        self._blocks: dict[int, KVCacheBlock] = {}

    def get_cached_block(
        self, block_hash: BlockHash, kv_cache_group_ids: list[int]
    ) -> list[KVCacheBlock] | None:
        end = self._ends.get(block_hash)
        if end is None:
            return None
        if end <= self._num_local_tokens:
            return [_LOCAL_BLOCK] * len(kv_cache_group_ids)
        if not all((g, block_hash) in self._available for g in kv_cache_group_ids):
            return None
        block = self._blocks.get(end)
        if block is None:
            block = KVCacheBlock(block_id=_STORE_BLOCK_ID, block_hash_num_tokens=end)
            self._blocks[end] = block
        return [block] * len(kv_cache_group_ids)

    def is_block_unmaterialized(self, block: KVCacheBlock) -> bool:
        return False


class StoreLoadPlanner:
    """Plans a request's loads from one store with core's prefix-cache rules.

    Runs in the scheduler role of the V1 connector that hosts the store.
    """

    def __init__(
        self,
        store: KVStoreConnector,
        kv_cache_config: KVCacheConfig,
        vllm_config: "VllmConfig",
    ):
        self.store = store
        groups = kv_cache_config.kv_cache_groups
        dcp_size = vllm_config.parallel_config.decode_context_parallel_size
        self._dcp_world_sizes = tuple(
            dcp_size if group.dcp_sharded else 1 for group in groups
        )
        self._block_sizes = tuple(
            group.block_size * dcp_world_size
            for group, dcp_world_size in zip(groups, self._dcp_world_sizes)
        )
        # Stores hold the transferable groups; the others are rebuilt from them
        # after a load. An external hit must cover every block its allocation
        # restores.
        store_group_ids = set(kv_cache_config.prefix_cacheable_group_ids)
        self._lookup_groups = [
            group._replace(
                manager_config=group.manager_cls.external_hit_config(
                    group.manager_config
                ),
                group_ids=[i for i in group.group_ids if i in store_group_ids],
            )
            for group in prefix_lookup_groups(groups)
            if not store_group_ids.isdisjoint(group.group_ids)
        ]
        self._scheduler_block_size, self._hash_block_size = (
            resolve_kv_cache_block_sizes(kv_cache_config, vllm_config)
        )
        self._alignment = (
            kv_cache_config.cache_hit_alignment_tokens or self._scheduler_block_size
        )
        self._lookups: dict[str, _Lookup] = {}
        self._jobs: list[StoreLoadJob] = []

    def on_new_request(self, request: "Request") -> None:
        lookup = self._lookup(request)
        if lookup.keys:
            self.store.prefetch(request.request_id, lookup.keys, request.block_hashes)

    def get_num_new_matched_tokens(
        self, request: "Request", num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        """Tokens past `num_computed_tokens` the store can load, or None while
        the store is still answering."""
        request_id = request.request_id
        lookup = self._lookup(request)
        lookup.plan = None
        if (
            lookup.max_end <= num_computed_tokens
            or lookup.failed_reservations >= _MAX_RESERVATIONS
        ):
            return 0, False
        results = self.store.lookup(request_id, lookup.keys, request.block_hashes)
        if all(result is LookupResult.PENDING for result in results):
            return None, False
        # The store is consulted only past the local prefix.
        available: dict[tuple[int, BlockHash], KVKey] = {}
        pending: set[KVKey] = set()
        for key, result in zip(lookup.keys, results, strict=True):
            if (
                result is LookupResult.MISS
                or key.end <= num_computed_tokens
                or key in lookup.gone
            ):
                continue
            available[key.group_id, key.block_hash] = key
            if result is LookupResult.PENDING:
                pending.add(key)
        if not available:
            return 0, False
        num_hit_tokens, keys = self._plan(
            request, lookup, num_computed_tokens, available
        )
        if not keys:
            return 0, False
        if not pending.isdisjoint(keys):
            return None, False
        kept = self.store.prepare_load(request_id, keys, request.block_hashes)
        if kept is None:
            return None, False
        if not all(kept):
            lookup.gone.update(
                key for key, ok in zip(keys, kept, strict=True) if not ok
            )
            lookup.failed_reservations += 1
            return None, False
        num_external_tokens = num_hit_tokens - num_computed_tokens
        lookup.plan = (num_external_tokens, keys)
        return num_external_tokens, True

    def update_state_after_alloc(
        self,
        request: "Request",
        blocks: "KVCacheBlocks",
        num_external_tokens: int,
    ) -> None:
        lookup = self._lookups.pop(request.request_id, None)
        if lookup is None:
            return
        # The lookup is consumed: a later attempt looks up again.
        self.store.release(request.request_id)
        if lookup.plan is None or num_external_tokens == 0:
            return
        num_planned_tokens, planned_keys = lookup.plan
        assert num_external_tokens == num_planned_tokens, (
            f"Request {request.request_id} allocated {num_external_tokens} "
            f"external tokens for a planned load of {num_planned_tokens}"
        )
        block_ids = blocks.get_block_ids()
        keys: list[KVKey] = []
        key_block_ids: list[int] = []
        for key in planned_keys:
            block_id = block_ids[key.group_id][
                key.start // self._block_sizes[key.group_id]
            ]
            # A group may not keep every block of the hit, e.g. a sliding
            # window's blocks that the allocation skipped.
            if block_id != NULL_BLOCK_ID:
                keys.append(key)
                key_block_ids.append(block_id)
        max_end = max((key.end for key in keys), default=0)
        self._jobs.append(
            StoreLoadJob(
                request.request_id,
                keys,
                key_block_ids,
                request.block_hashes[: max_end // self._hash_block_size],
            )
        )

    def take_load_jobs(self) -> list[StoreLoadJob]:
        """Loads to send to the workers with this step."""
        jobs, self._jobs = self._jobs, []
        return jobs

    def request_finished(self, request_id: str) -> None:
        """Forget a finished request; its queued lookups are cancelled."""
        self._forget(request_id)
        if self._jobs:
            self._jobs = [job for job in self._jobs if job.request_id != request_id]

    def requests_preempted(self, request_ids: Iterable[str]) -> None:
        """Forget preempted requests. One re-admitted in the step that reports
        its preemption keeps its new load, which is already queued."""
        queued = {job.request_id for job in self._jobs}
        for request_id in request_ids:
            if request_id not in queued:
                self._forget(request_id)

    def _forget(self, request_id: str) -> None:
        self._lookups.pop(request_id, None)
        self.store.release(request_id)

    def _lookup(self, request: "Request") -> _Lookup:
        """The request's lookup, built again if the request changed."""
        block_hashes = request.block_hashes
        signature = (request.num_tokens, block_hashes[-1] if block_hashes else None)
        lookup = self._lookups.get(request.request_id)
        if lookup is None or lookup.signature != signature:
            keys = self._lookup_keys(request)
            lookup = _Lookup(
                signature,
                keys,
                max((key.end for key in keys), default=0),
                {
                    block_hash: (i + 1) * self._hash_block_size
                    for i, block_hash in enumerate(block_hashes)
                },
            )
            self._lookups[request.request_id] = lookup
        return lookup

    def _lookup_keys(self, request: "Request") -> list[KVKey]:
        """Every key the hit rules may ask the store about, in order."""
        if request.skip_reading_external_kv:
            return []
        block_hashes = request.block_hashes
        hash_block_size = self._hash_block_size
        max_tokens = round_down(
            min(
                request.get_max_cache_hit_length(),
                len(block_hashes) * hash_block_size,
            ),
            self._alignment,
        )
        partial_hits = self._alignment < self._scheduler_block_size
        keys: list[KVKey] = []
        for group in self._lookup_groups:
            manager_cls = group.manager_cls
            block_size = self._block_sizes[group.group_ids[0]]
            unit = (
                hash_block_size
                if partial_hits and manager_cls.supports_fine_grained_hash_lookup
                else block_size
            )
            # Skip blocks the group's hits never end on (e.g. outside the
            # sliding window of any aligned prefix).
            mask = manager_cls.reachable_block_mask(
                start_block=0,
                end_block=max_tokens // block_size,
                alignment_tokens=self._scheduler_block_size,
                block_size=block_size,
                manager_config=group.manager_config,
            )
            spans: list[tuple[int, int, BlockHash]] = []
            for end in range(unit, max_tokens + 1, unit):
                block_idx = (end - 1) // block_size
                if mask is None or (block_idx < len(mask) and mask[block_idx]):
                    spans.append(
                        (
                            block_idx * block_size,
                            end,
                            block_hashes[end // hash_block_size - 1],
                        )
                    )
            for group_id in group.group_ids:
                keys.extend(
                    KVKey(group_id, start, end, block_hash)
                    for start, end, block_hash in spans
                )
        return keys

    def _plan(
        self,
        request: "Request",
        lookup: _Lookup,
        num_local_tokens: int,
        available: dict[tuple[int, BlockHash], KVKey],
    ) -> tuple[int, list[KVKey]]:
        """The longest hit over the local hit of `num_local_tokens` and the
        store after it, and the store keys it loads."""
        block_hashes = request.block_hashes
        view = _StoreView(
            self._hash_block_size, lookup.ends, num_local_tokens, available
        )
        hit_blocks, num_hit_tokens, _ = find_prefix_cache_hit(
            self._lookup_groups,
            [view] * len(self._dcp_world_sizes),
            block_hashes,
            request.get_max_cache_hit_length(),
            alignment_tokens=self._alignment,
            dcp_world_sizes=self._dcp_world_sizes,
            num_request_tokens=request.num_tokens,
        )
        if num_hit_tokens <= num_local_tokens:
            return num_local_tokens, []
        keys: list[KVKey] = []
        for group_id, blocks in enumerate(hit_blocks):
            for block in blocks:
                if block.block_id != _STORE_BLOCK_ID:
                    continue
                end = block.block_hash_num_tokens
                assert end is not None
                keys.append(
                    available[group_id, block_hashes[end // self._hash_block_size - 1]]
                )
        return num_hit_tokens, keys
