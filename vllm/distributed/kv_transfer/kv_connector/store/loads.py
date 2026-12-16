# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Core-side planning of loads from a KV store.

Core decides what a request can load with its own prefix-cache rules, run over
the scheduler's local hit and the store's keys after it; the store only answers
which keys it holds (`KVStoreConnector`).
"""

from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass, field
from operator import attrgetter
from typing import TYPE_CHECKING

from vllm.distributed.kv_transfer.kv_connector.store.interface import (
    KVKey,
    KVStoreConnector,
    LookupResult,
    StoreLoadJob,
)
from vllm.utils.math_utils import cdiv, round_down, round_up
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.block_pool import CachedBlockLookup
from vllm.v1.core.kv_cache_coordinator import find_prefix_cache_hit
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    KVCacheBlock,
    resolve_dcp_kv_block_size,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import KVCacheConfig, prefix_lookup_groups
from vllm.v1.metrics.cache_hit_source import CacheHitSource

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.request import Request

# Reservations that may find planned keys gone before a request recomputes
# instead of loading.
_MAX_RESERVATIONS = 2


@dataclass
class _Lookup:
    """A waiting request's store lookup, kept until its blocks are allocated."""

    # Number of tokens and last block hash of the request it was built for.
    signature: tuple[int, BlockHash | None]
    keys: list[KVKey]
    # The [start, stop) ranges of `keys` holding one group's keys, by end.
    group_ranges: list[tuple[int, int]]
    # The longest hit the keys can give.
    max_hit: int
    # Block hash -> the token its prefix ends at.
    ends: dict[BlockHash, int]
    # The keys asked and the local hit they end past: (local tokens, keys).
    asked: tuple[int, list[KVKey]] | None = None
    # Keys a reservation found gone, missing from then on.
    gone: set[KVKey] = field(default_factory=set)
    failed_reservations: int = 0
    # A load the store is still securing: (local tokens, hit tokens, keys).
    reserving: tuple[int, int, list[KVKey]] | None = None
    # The reserved load: (external tokens, keys).
    plan: tuple[int, list[KVKey]] | None = None
    # The last hit search (hit tokens, keys it loads, whether one of them is
    # pending) and its inputs (local tokens, number of gone keys, store
    # answers): a request may wait steps for its blocks with the same inputs.
    search: tuple[int, list[KVKey], bool] | None = None
    searched_from: tuple[int, int, Sequence[LookupResult]] | None = None


_NULL_BLOCK = KVCacheBlock(block_id=NULL_BLOCK_ID, is_null=True)
# The blocks that stand for the local hit and for store keys in hit searches
# over `_StoreView`; never GPU blocks.
_LOCAL_BLOCK = KVCacheBlock(block_id=-1)
_STORE_BLOCK = KVCacheBlock(block_id=-2)


class _StoreView(CachedBlockLookup):
    """The blocks a hit past the scheduler's local hit can use: every block
    ending within the local hit, which the scheduler found cached, and the
    store's keys after it."""

    def __init__(
        self,
        hash_block_size: int,
        ends: dict[BlockHash, int],
        num_local_tokens: int,
        available: dict[int, dict[BlockHash, KVKey]],
    ):
        self.hash_block_size = hash_block_size
        self.null_block = _NULL_BLOCK
        self._ends = ends
        self._num_local_tokens = num_local_tokens
        self._available = available

    def get_cached_block(
        self, block_hash: BlockHash, kv_cache_group_ids: list[int]
    ) -> list[KVCacheBlock] | None:
        end = self._ends.get(block_hash)
        if end is None:
            return None
        if end <= self._num_local_tokens:
            return [_LOCAL_BLOCK] * len(kv_cache_group_ids)
        for group_id in kv_cache_group_ids:
            if block_hash not in self._available[group_id]:
                return None
        return [_STORE_BLOCK] * len(kv_cache_group_ids)

    def is_block_unmaterialized(self, block: KVCacheBlock) -> bool:
        return False


class StoreLoadPlanner:
    """Plans a request's loads from one store with core's prefix-cache rules.

    Held by the scheduler for the connector's store side
    (`KVConnectorBase_V1.store_connector`).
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
            resolve_dcp_kv_block_size(group, dcp_size) for group in groups
        )
        # Stores hold the transferable groups; the others are rebuilt from them
        # after a load. An external hit must cover every block its allocation
        # restores.
        self._store_group_ids = kv_cache_config.prefix_cacheable_group_ids
        store_group_ids = set(self._store_group_ids)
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
        # Full attention is downward-closed: a key holds every shorter prefix
        # of its block.
        self._downward_closed_group_ids = frozenset(
            group_id
            for group in self._lookup_groups
            if issubclass(group.manager_cls, FullAttentionManager)
            for group_id in group.group_ids
        )
        self._scheduler_block_size, self._hash_block_size = (
            resolve_kv_cache_block_sizes(kv_cache_config, vllm_config)
        )
        self._alignment = (
            kv_cache_config.cache_hit_alignment_tokens or self._scheduler_block_size
        )
        self._lookups: dict[str, _Lookup] = {}
        # Requests whose last match loads from the store.
        self._loading: set[str] = set()
        # Requests whose prefetch asked the store about all their keys.
        self._prefetched: set[str] = set()

    def loads(self, request: "Request") -> bool:
        """Whether the request's external tokens, as last matched, come from
        the store."""
        return request.request_id in self._loading

    def on_new_request(self, request: "Request") -> None:
        # Keys are built only for a lookup the store starts and are not kept:
        # a request holds no lookup before it is first scheduled.
        if self.store.prefetch(
            request.request_id,
            lambda: self._lookup_keys(request)[0],
            request.block_hashes,
        ):
            self._prefetched.add(request.request_id)

    def get_num_new_matched_tokens(
        self, request: "Request", num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        """Tokens past `num_computed_tokens` the store can load, or None while
        the store is still answering."""
        request_id = request.request_id
        self._loading.discard(request_id)
        lookup = self._lookup(request)
        lookup.plan = None
        reserving, lookup.reserving = lookup.reserving, None
        if reserving is not None and reserving[0] == num_computed_tokens:
            # Wait for the reservation alone: a new lookup would also wait
            # for a fresh lookup answer.
            matched = self._reserve(request, lookup, *reserving)
            if matched is not None:
                return matched
        if (
            lookup.max_hit <= num_computed_tokens
            or lookup.failed_reservations >= _MAX_RESERVATIONS
        ):
            return 0, False
        asked = self._asked_keys(request_id, lookup, num_computed_tokens)
        if not asked:
            return 0, False
        results = self.store.lookup(request_id, asked, request.block_hashes)
        if results is None:
            return None, False
        # A reservation that finds keys gone plans again from the same answers.
        while lookup.failed_reservations < _MAX_RESERVATIONS:
            num_hit_tokens, keys, pending = self._plan(
                request, lookup, num_computed_tokens, asked, results
            )
            if not keys:
                return 0, False
            if pending:
                return None, False
            matched = self._reserve(
                request, lookup, num_computed_tokens, num_hit_tokens, keys
            )
            if matched is not None:
                return matched
        return 0, False

    def _asked_keys(
        self, request_id: str, lookup: _Lookup, num_local_tokens: int
    ) -> list[KVKey]:
        """The keys to ask the store about: those ending past the local hit,
        or all of them for a request whose prefetch asked about all."""
        if request_id in self._prefetched:
            return lookup.keys
        if lookup.asked is None or lookup.asked[0] != num_local_tokens:
            keys = lookup.keys
            end = attrgetter("end")
            asked: list[KVKey] = []
            for start, stop in lookup.group_ranges:
                asked += keys[
                    bisect_right(keys, num_local_tokens, start, stop, key=end) : stop
                ]
            lookup.asked = (num_local_tokens, asked)
        return lookup.asked[1]

    def _available(
        self,
        lookup: _Lookup,
        keys: Sequence[KVKey],
        results: Sequence[LookupResult],
        num_local_tokens: int,
    ) -> tuple[dict[int, dict[BlockHash, KVKey]], set[KVKey]]:
        """Which of `keys`, answered by `results`, a hit past the local hit of
        `num_local_tokens` can use, by group id and block hash, and those whose
        answer is pending."""
        available: dict[int, dict[BlockHash, KVKey]] = {
            group_id: {}
            for group in self._lookup_groups
            for group_id in group.group_ids
        }
        pending: set[KVKey] = set()
        # In a downward-closed group, the shortest held key past a key of its
        # block also serves that key. A block's keys are adjacent and ordered
        # by end, so walking backwards meets that held key first.
        longer: KVKey | None = None
        for key, result in zip(reversed(keys), reversed(results), strict=True):
            if longer is not None and (
                longer.group_id != key.group_id or longer.start != key.start
            ):
                longer = None
            if (
                result is LookupResult.MISS
                or key.end <= num_local_tokens
                or key in lookup.gone
            ):
                if longer is not None:
                    available[key.group_id][key.block_hash] = longer
                continue
            available[key.group_id][key.block_hash] = key
            if key.group_id in self._downward_closed_group_ids:
                longer = key
            if result is LookupResult.PENDING:
                pending.add(key)
        return available, pending

    def _reserve(
        self,
        request: "Request",
        lookup: _Lookup,
        num_computed_tokens: int,
        num_hit_tokens: int,
        keys: list[KVKey],
    ) -> tuple[int | None, bool] | None:
        """Have the store keep a planned load's keys: the load once it has,
        or None if some were gone (added to `lookup.gone`)."""
        kept = self.store.prepare_load(request.request_id, keys, request.block_hashes)
        if kept is None:
            lookup.reserving = (num_computed_tokens, num_hit_tokens, keys)
            return None, False
        if not all(kept):
            lookup.gone.update(
                key for key, ok in zip(keys, kept, strict=True) if not ok
            )
            lookup.failed_reservations += 1
            return None
        num_external_tokens = num_hit_tokens - num_computed_tokens
        lookup.plan = (num_external_tokens, keys)
        self._loading.add(request.request_id)
        return num_external_tokens, True

    def update_state_after_alloc(
        self,
        request: "Request",
        blocks: "KVCacheBlocks",
        num_external_tokens: int,
    ) -> bool:
        """Load the request's `num_external_tokens` as planned, if they come
        from the store. Returns whether they do."""
        self._prefetched.discard(request.request_id)
        lookup = self._lookups.pop(request.request_id, None)
        if lookup is None:
            return False
        # The lookup is consumed: a later attempt looks up again.
        self.store.discard_lookup(request.request_id)
        if lookup.plan is None or num_external_tokens == 0:
            return False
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
        self.store.load(
            StoreLoadJob(
                request.request_id,
                keys,
                key_block_ids,
                request.block_hashes[: max_end // self._hash_block_size],
            )
        )
        return True

    def discard(self, request_id: str) -> None:
        """Forget the request's lookup and plan: it finished, or another
        source loads its tokens. Its queued lookups are cancelled."""
        self._lookups.pop(request_id, None)
        self._loading.discard(request_id)
        self._prefetched.discard(request_id)
        self.store.discard_lookup(request_id)

    def get_loaded_kv_cache_group_ids_for_prefix(
        self, request: "Request", end_token: int
    ) -> tuple[int, ...]:
        """The groups a store load restores: those the store holds."""
        return self._store_group_ids

    def get_external_cache_hit_sources(
        self, request: "Request", num_external_tokens: int
    ) -> dict[CacheHitSource, int]:
        if num_external_tokens == 0:
            return {}
        return {CacheHitSource.EXTERNAL_UNSPECIFIED: num_external_tokens}

    def _lookup(self, request: "Request") -> _Lookup:
        """The request's lookup, built again if the request changed."""
        block_hashes = request.block_hashes
        signature = (request.num_tokens, block_hashes[-1] if block_hashes else None)
        lookup = self._lookups.get(request.request_id)
        if lookup is None or lookup.signature != signature:
            if lookup is not None:
                # A prefetch asked about the keys of the request as it was.
                self._prefetched.discard(request.request_id)
            keys, group_ranges, max_hit = self._lookup_keys(request)
            lookup = _Lookup(
                signature,
                keys,
                group_ranges,
                max_hit,
                {
                    block_hash: (i + 1) * self._hash_block_size
                    for i, block_hash in enumerate(block_hashes)
                },
            )
            self._lookups[request.request_id] = lookup
        return lookup

    def _lookup_keys(
        self, request: "Request"
    ) -> tuple[list[KVKey], list[tuple[int, int]], int]:
        """Every key the hit rules may ask the store about, in order, the
        ranges of them holding one group's keys, and the longest hit they can
        give."""
        if request.skip_reading_external_kv:
            return [], [], 0
        block_hashes = request.block_hashes
        hash_block_size = self._hash_block_size
        num_hashed_tokens = len(block_hashes) * hash_block_size
        max_tokens = round_down(
            request.get_max_cache_hit_length(num_hashed_tokens), self._alignment
        )
        partial_hits = self._alignment < self._scheduler_block_size
        keys: list[KVKey] = []
        group_ranges: list[tuple[int, int]] = []
        for group in self._lookup_groups:
            manager_cls = group.manager_cls
            block_size = self._block_sizes[group.group_ids[0]]
            unit = (
                hash_block_size
                if partial_hits and manager_cls.supports_fine_grained_hash_lookup
                else block_size
            )
            # Skip blocks no hit of the request reads (e.g. a drafter's blocks
            # before its window) or ends on (e.g. outside the sliding window
            # of any aligned prefix).
            first_block = manager_cls.num_null_hit_blocks(
                group.manager_config, block_size, request.num_tokens
            )
            mask = manager_cls.reachable_block_mask(
                start_block=0,
                end_block=max_tokens // block_size,
                alignment_tokens=self._alignment,
                block_size=block_size,
                manager_config=group.manager_config,
            )
            key_end = max_tokens
            if group.group_ids[0] in self._downward_closed_group_ids:
                # A longer key of the block the hit ends in holds the hit too.
                key_end = min(round_up(max_tokens, block_size), num_hashed_tokens)
            spans: list[tuple[int, int, BlockHash]] = []
            for end in range(first_block * block_size + unit, key_end + 1, unit):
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
                start_index = len(keys)
                keys.extend(
                    KVKey(group_id, start, end, block_hash)
                    for start, end, block_hash in spans
                )
                group_ranges.append((start_index, len(keys)))
        return keys, group_ranges, max_tokens if keys else 0

    def _plan(
        self,
        request: "Request",
        lookup: _Lookup,
        num_local_tokens: int,
        keys: Sequence[KVKey],
        results: Sequence[LookupResult],
    ) -> tuple[int, list[KVKey], bool]:
        """The longest hit over the local hit of `num_local_tokens` and the
        store's answers `results` for `keys` after it, the store keys it loads,
        and whether the answer for one of them is pending; searched again only
        when an input changed."""
        # An answer the store returns again compares equal without a per-key pass.
        inputs = (num_local_tokens, len(lookup.gone), results)
        if lookup.search is None or lookup.searched_from != inputs:
            available, pending = self._available(
                lookup, keys, results, num_local_tokens
            )
            num_hit_tokens, keys = self._find_hit(
                request, lookup, num_local_tokens, available
            )
            lookup.search = num_hit_tokens, keys, not pending.isdisjoint(keys)
            lookup.searched_from = inputs
        return lookup.search

    def _find_hit(
        self,
        request: "Request",
        lookup: _Lookup,
        num_local_tokens: int,
        available: dict[int, dict[BlockHash, KVKey]],
    ) -> tuple[int, list[KVKey]]:
        """`_plan`'s hit and keys from the store keys in `available`."""
        if not any(available.values()):
            return num_local_tokens, []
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
            # Each block loads its prefix within the shared hit: another group
            # may have cut the hit short of this group's blocks
            # (`retains_longer_hit`) or of the key its search found.
            block_size = self._block_sizes[group_id]
            for i, block in enumerate(blocks[: cdiv(num_hit_tokens, block_size)]):
                if block is _STORE_BLOCK:
                    end = min((i + 1) * block_size, num_hit_tokens)
                    block_hash = block_hashes[end // self._hash_block_size - 1]
                    keys.append(available[group_id][block_hash])
        return num_hit_tokens, keys
