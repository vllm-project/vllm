# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import math
from collections import OrderedDict
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from time import monotonic

from typing_extensions import override

from vllm.logger import init_logger
from vllm.v1.kv_offload.base import (
    CommittedHits,
    ConfigInfoMapping,
    LoadStoreSpec,
    LookupResult,
    Medium,
    OffloadingEvent,
    OffloadingManager,
    OffloadKey,
    PrepareStoreOutput,
    ReqContext,
    RequestOffloadingContext,
    ScheduleEndContext,
    StepEndContext,
    StepResult,
    StoreTrigger,
    get_offload_group_idx,
)
from vllm.v1.kv_offload.cpu.common import (
    CPULoadStoreSpec,
    CPUOffloadingInfo,
    CPUOffloadingMetrics,
    GroupSlotLayout,
)
from vllm.v1.kv_offload.cpu.hints import (
    DEFAULT_RETENTION_TTL_S,
    INVALIDATE_ACTION_TYPE,
    RETAIN_ACTION_TYPE,
)
from vllm.v1.kv_offload.cpu.policies.base import CachePolicy, ChunkStatus
from vllm.v1.kv_offload.cpu.policies.factory import CachePolicyFactory
from vllm.v1.kv_offload.cpu.retention import (
    _NO_HINT_KEY_OUTCOMES,
    HintKeyOutcomes,
    RetentionLeases,
)
from vllm.v1.kv_offload.stats import OffloadingStats
from vllm.v1.metrics.cache_hit_source import CacheHitSource

logger = init_logger(__name__)

# How many finished req_ids to remember for detecting late accesses.
_MAX_RECENTLY_FINISHED_REQ_IDS = 1024


def key_positions(
    keys: Sequence[OffloadKey], positions: Sequence[int]
) -> dict[OffloadKey, int]:
    """Map each key to its position, given positions parallel to `keys`."""
    return dict(zip(keys, positions, strict=True))


@dataclass(slots=True)
class _RequestCacheAccess:
    """Cache keys observed by one request, grouped in prefix order."""

    key_groups: dict[int, list[OffloadKey]] = field(default_factory=dict)
    seen_keys: set[OffloadKey] = field(default_factory=set)
    # End-token positions of the seen keys that came with one.
    positions: dict[OffloadKey, int] = field(default_factory=dict)
    inserted_keys: set[OffloadKey] = field(default_factory=set)
    # Chunks stored from the GPU by key, without tiering promotions. Recorded only
    # for a request-scoped cpu.invalidate, which drops them when the request finishes.
    stored_chunks: dict[OffloadKey, ChunkStatus] | None = None
    reused_keys: set[OffloadKey] = field(default_factory=set)
    # Keys this request has counted toward store_threshold. Each counts once
    # per request: a retry of a failed offer, or a re-offer after preemption,
    # is not another use of the content.
    counted_keys: set[OffloadKey] = field(default_factory=set)
    # Set when the next chunk to evict is one of the request's own prefix. What
    # it stored after that could not be hit, so it stores nothing until preempted.
    stores_ended: bool = False


class CPUOffloadingManager(OffloadingManager):
    """An OffloadingManager with a pluggable CachePolicy, resolved by name via
    CachePolicyFactory (built in: "lru", "arc"; external policies can either
    register their own or be loaded out-of-tree via cache_policy_module_path).

    The manager owns all shared logic: ref-counting, event emission,
    chunk pool management, and the prepare_store/complete_store skeletons.
    Policy-specific chunk organization and eviction decisions are delegated
    to the CachePolicy implementation.
    """

    def __init__(
        self,
        num_chunks: int,
        cache_policy: str = "lru",
        cache_policy_module_path: str | None = None,
        enable_events: bool = False,
        store_threshold: int = 1,
        max_tracker_size: int = 64_000,
        info: CPUOffloadingInfo | None = None,
        group_slot_layouts: Mapping[int, GroupSlotLayout] | None = None,
        default_retention_ttl_s: float = DEFAULT_RETENTION_TTL_S,
        keep_request_prefix: bool = False,
    ):
        self.medium: Medium = Medium.CPU
        self._num_chunks: int = num_chunks
        # Whether a store ends where it would evict its own request's prefix.
        # For a cache that is the last tier, where an evicted chunk is lost.
        self._keep_request_prefix = keep_request_prefix
        self._config_info: ConfigInfoMapping = (
            info.as_config_info() if info is not None else {}
        )
        self._num_allocated_chunks: int = 0
        self._free_list: list[int] = []
        self._group_slot_layouts = dict(group_slot_layouts or {})
        self._chunk_slots: dict[int, list[int]] = {}
        self.events: list[OffloadingEvent] | None = [] if enable_events else None
        policy_cls = CachePolicyFactory.get_cache_policy_cls(
            cache_policy, cache_policy_module_path
        )
        self._policy: CachePolicy = policy_cls(cache_capacity=num_chunks)
        # Track the number of chunks in the cache that are evictable. i.e. ref_cnt 0.
        self._num_evictable_cache_chunks: int = 0
        # Track chunks with an in-flight store (ref_cnt -1, not yet completed).
        self._num_write_pending_chunks: int = 0
        self._invalidation_epoch: int = 0
        # Chunks a fatal store may still write to. They are out of the pool and
        # never reused; a cache reset must not recycle their ids.
        self._quarantined_chunk_ids: set[int] = set()
        # Chunks of transfers still in flight at a cache reset, grouped by
        # reset_id and mapped from physical chunk_id to OffloadKey so
        # on_reset_flushed() quarantines only fatal keys from that reset.
        self._reset_held_chunks: dict[int, dict[int, OffloadKey]] = {}

        self.store_threshold: int = store_threshold
        self.max_tracker_size: int = max_tracker_size
        self.stores_skipped_in_current_batch: int = 0
        self.allocation_sizes_in_current_batch: list[int] = []
        # Unfinished requests' cache accesses, by req_id. Dropped when the
        # request finishes. A reset keeps only counted_keys and whether the
        # request has a request-scoped invalidate. A req_id is assumed unique
        # for the lifetime of its request.
        self._request_accesses: dict[str, _RequestCacheAccess] = {}
        # Recently finished req_ids, oldest first.
        self._finished_req_ids: OrderedDict[str, None] = OrderedDict()
        # Ready chunks each request's commit_hits holds until its load, by
        # req_id. Only a request that holds a pin has an entry.
        self._commit_pins: dict[str, set[OffloadKey]] = {}
        self._chunk_stats = OffloadingStats()

        self._retention = RetentionLeases(
            self._policy, num_chunks, default_retention_ttl_s
        )

        # Number of chunk references. It is ordered so can evict the LRU entry in O(1).
        self.counts: OrderedDict[OffloadKey, int] | None = (
            OrderedDict() if store_threshold >= 2 else None
        )

    @property
    def invalidation_epoch(self) -> int:
        """How many ready chunks were invalidated while in use. An idle chunk
        is removed at once and an invalidated pending write reads `MISS`, so
        neither counts."""
        return self._invalidation_epoch

    # --- chunk pool ---

    def _get_num_free_chunks(self) -> int:
        return len(self._free_list) + self._num_chunks - self._num_allocated_chunks

    def _allocate_chunks(self, keys: list[OffloadKey]) -> list[ChunkStatus]:
        if not self._group_slot_layouts:
            n = len(keys)
            num_fresh = min(n, self._num_chunks - self._num_allocated_chunks)
            num_reused = n - num_fresh
            free_list = self._free_list
            assert len(free_list) >= num_reused

            chunks: list[ChunkStatus] = []
            if num_fresh:
                start = self._num_allocated_chunks
                self._num_allocated_chunks = start + num_fresh
                chunks = [ChunkStatus(cid) for cid in range(start, start + num_fresh)]

            if num_reused:
                reused_ids = free_list[-num_reused:]
                del free_list[-num_reused:]
                reused_ids.reverse()
                if chunks:
                    chunks.extend(ChunkStatus(cid) for cid in reused_ids)
                else:
                    chunks = [ChunkStatus(cid) for cid in reused_ids]
            return chunks

        chunks = []
        for key in keys:
            num_slots = self._slots_per_key(key)
            slots = []
            for _ in range(num_slots):
                if self._num_allocated_chunks < self._num_chunks:
                    slots.append(self._num_allocated_chunks)
                    self._num_allocated_chunks += 1
                else:
                    slots.append(self._free_list.pop())
            chunk = ChunkStatus(slots[0], num_slots)
            if num_slots > 1:
                self._chunk_slots[chunk.chunk_id] = slots
            chunks.append(chunk)
        return chunks

    def _slots_per_key(self, key: OffloadKey) -> int:
        layout = self._group_slot_layouts.get(get_offload_group_idx(key))
        return layout.num_slots if layout else 1

    def _free_chunk(self, key: OffloadKey, chunk: ChunkStatus) -> None:
        if self._retention.has_retained:
            self._retention.on_chunk_evicted(key)
        if chunk.num_slots > 1:
            self._free_list.extend(
                self._chunk_slots.pop(chunk.chunk_id, (chunk.chunk_id,))
            )
        else:
            self._free_list.append(chunk.chunk_id)

    def _remove_chunk(self, key: OffloadKey, chunk: ChunkStatus) -> None:
        if chunk.is_ready:
            self._chunk_stats.observe_histogram(
                CPUOffloadingMetrics.CPU_CHUNK_LIFETIME,
                monotonic() - chunk.ready_time,
                labelvalues=("invalidation",),
            )
        self._policy.remove(key)
        self._free_chunk(key, chunk)

    def _add_removed_event(self, keys: list[OffloadKey]) -> None:
        if keys and self.events is not None:
            self.events.append(
                OffloadingEvent(keys=keys, medium=self.medium, removed=True)
            )

    def _count_hint_keys(self, action_type: str, outcomes: HintKeyOutcomes) -> None:
        if outcomes is _NO_HINT_KEY_OUTCOMES:
            return
        for outcome, count in zip(outcomes._fields, outcomes):
            if count:
                self._chunk_stats.increase_counter(
                    CPUOffloadingMetrics.HINT_KEYS,
                    count,
                    labelvalues=(action_type, outcome),
                )

    def _invalidate(
        self, targets: Iterable[tuple[OffloadKey, ChunkStatus | None]]
    ) -> None:
        """Drop keys no live lease retains; ones in use are dropped once released."""
        removed_keys: list[OffloadKey] = []
        applied = not_cached = retained = 0
        for key, expected in targets:
            chunk = self._policy.get(key)
            if chunk is None or chunk.invalidated or chunk is not expected:
                not_cached += 1
                continue
            if chunk.retained:
                retained += 1
                continue
            applied += 1
            if chunk.ref_cnt == 0:
                self._num_evictable_cache_chunks -= chunk.num_slots
                assert self._num_evictable_cache_chunks >= 0
                self._remove_chunk(key, chunk)
                removed_keys.append(key)
            else:
                chunk.invalidated = True
                if chunk.is_ready:
                    self._invalidation_epoch += 1
        self._add_removed_event(removed_keys)
        self._count_hint_keys(
            INVALIDATE_ACTION_TYPE,
            HintKeyOutcomes(applied=applied, not_cached=not_cached, retained=retained),
        )

    def _get_load_store_spec(
        self,
        keys: Iterable[OffloadKey],
        chunks: Iterable[ChunkStatus],
    ) -> CPULoadStoreSpec:
        keys, chunks = list(keys), list(chunks)
        assert len(keys) == len(chunks)
        rank_chunk_ids = None
        if any(chunk.num_slots > 1 for chunk in chunks):
            rank_slots = [
                self._group_slot_layouts[get_offload_group_idx(key)].rank_slot_ids
                if chunk.num_slots > 1
                else None
                for key, chunk in zip(keys, chunks)
            ]
            num_ranks = len(next(s for s in rank_slots if s is not None))
            rank_chunk_ids = [
                [
                    self._chunk_slots[chunk.chunk_id][slots[rank]]
                    if slots is not None
                    else chunk.chunk_id
                    for chunk, slots in zip(chunks, rank_slots)
                ]
                for rank in range(num_ranks)
            ]
        return CPULoadStoreSpec(
            [chunk.chunk_id for chunk in chunks], rank_chunk_ids=rank_chunk_ids
        )

    def _record_accesses(
        self, keys: Collection[OffloadKey], counted: Collection[OffloadKey]
    ) -> None:
        """Record an offer without evicting its tracked candidates.

        Keys in `counted` were counted by an earlier offer of the same request:
        they stay tracked but don't count again.
        """
        assert self.counts is not None
        protected: set[OffloadKey] = set()
        for key in keys:
            if key in self.counts:
                self.counts.move_to_end(key)
                if key not in counted:
                    self.counts[key] += 1
                protected.add(key)

        num_unprotected = len(self.counts) - len(protected)
        for key in keys:
            if key in self.counts:
                continue
            if len(self.counts) >= self.max_tracker_size:
                if num_unprotected == 0:
                    continue
                self.counts.popitem(last=False)
                num_unprotected -= 1
            self.counts[key] = 1

    def _get_request_cache_access(self, req_context: ReqContext) -> _RequestCacheAccess:
        state = self._request_accesses.get(req_context.req_id)
        if state is None:
            if req_context.req_id in self._finished_req_ids:
                del self._finished_req_ids[req_context.req_id]
                logger.warning(
                    "Request %s used the CPU offload cache after it finished; "
                    "tracking it as a new request.",
                    req_context.req_id,
                )
            state = _RequestCacheAccess()
            self._request_accesses[req_context.req_id] = state
        return state

    def _record_request_cache_access(
        self,
        keys: Iterable[OffloadKey],
        positions: Mapping[OffloadKey, int],
        req_context: ReqContext,
        inserted_keys: Collection[OffloadKey] = (),
        reused_keys: Collection[OffloadKey] = (),
        *,
        state: _RequestCacheAccess | None = None,
    ) -> None:
        if state is None:
            state = self._get_request_cache_access(req_context)
        seen_keys = state.seen_keys
        key_groups = state.key_groups
        state_positions = state.positions
        positions_get = positions.get
        new_keys: list[OffloadKey] = []
        last_suffix: bytes | None = None
        last_group: list[OffloadKey] | None = None
        for key in keys:
            if key in seen_keys:
                continue
            suffix = key[-4:]
            if suffix != last_suffix:
                last_suffix = suffix
                group_idx = int.from_bytes(suffix, "big", signed=False)
                last_group = key_groups.get(group_idx)
                if last_group is None:
                    last_group = []
                    key_groups[group_idx] = last_group
            assert last_group is not None
            last_group.append(key)
            seen_keys.add(key)
            if (position := positions_get(key)) is not None:
                state_positions[key] = position
            new_keys.append(key)
        if new_keys:
            self._policy.on_request_access(new_keys, positions, req_context)
        if inserted_keys:
            state.inserted_keys.update(inserted_keys)
        if reused_keys:
            # Re-reading a chunk inserted by this request is an internal transfer
            # (for example, a tiering cascade), not a second cache access.
            inserted = state.inserted_keys
            if inserted:
                state.reused_keys.update(
                    key for key in reused_keys if key not in inserted
                )
            else:
                state.reused_keys.update(reused_keys)

    def _mark_demand(self, chunk: ChunkStatus, at: float) -> None:
        if not chunk.ever_used:
            chunk.ever_used = True
            self._chunk_stats.observe_histogram(
                CPUOffloadingMetrics.CPU_CHUNK_TIME_TO_FIRST_DEMAND,
                at - chunk.ready_time,
            )
        chunk.last_demand_time = max(chunk.last_demand_time, at)

    def on_demand(self, keys: Iterable[OffloadKey], at: float) -> None:
        """Record that a consumer demanded these keys at monotonic time `at`.

        Keys that are no longer cached, or were stored again since, are skipped.
        """
        for key in keys:
            chunk = self._policy.get(key)
            if chunk is not None and chunk.is_ready and at >= chunk.ready_time:
                self._mark_demand(chunk, at)

    # --- CPUOffloadingManager interface ---

    def get_num_available_chunks(self) -> int:
        """Chunks allocatable now: free plus idle (evictable) cached chunks."""
        return self._get_num_free_chunks() + self._num_evictable_cache_chunks

    def is_evictable(self, key: OffloadKey) -> bool | None:
        chunk = self._policy.get(key)
        if chunk is None:
            return None
        return chunk.ref_cnt == 0

    def is_invalidated(self, key: OffloadKey) -> bool:
        """Whether an invalidated chunk of the key waits for its transfers."""
        chunk = self._policy.get(key)
        return chunk is not None and chunk.invalidated

    def _get_hit_chunk(self, key: OffloadKey) -> ChunkStatus | None:
        """The chunk a lookup of the key hits, ready or not."""
        chunk = self._policy.get(key)
        return None if chunk is None or chunk.invalidated else chunk

    # --- OffloadingManager interface ---

    @override
    def on_new_request(self, req_context: ReqContext) -> RequestOffloadingContext:
        self._finished_req_ids.pop(req_context.req_id, None)
        invalidations = self._retention.on_new_request(req_context)
        if invalidations.invalidate_request:
            state = self._get_request_cache_access(req_context)
            if state.stored_chunks is None:
                state.stored_chunks = {}
        if invalidations.lease_keys:
            self._invalidate(
                (key, self._policy.get(key)) for key in invalidations.lease_keys
            )
        return RequestOffloadingContext()

    @override
    def lookup(
        self,
        keys: Sequence[OffloadKey],
        req_context: ReqContext,
        *,
        record_sync: bool = True,
    ) -> Sequence[LookupResult]:
        results: list[LookupResult] = []
        for key in keys:
            chunk = self._get_hit_chunk(key)
            if chunk is None:
                results.append(LookupResult.MISS)
            elif chunk.is_ready:
                results.append(LookupResult.HIT)
            else:
                results.append(LookupResult.HIT_PENDING)
        return results

    @override
    def commit_hits(
        self,
        keys: Sequence[OffloadKey],
        positions: Sequence[int],
        req_context: ReqContext,
    ) -> CommittedHits | None:
        if not keys:
            self._release_commit_pins(req_context.req_id)
            return None

        sources = dict.fromkeys(keys, CacheHitSource.HOST)
        ready: dict[OffloadKey, ChunkStatus] = {}
        for key in sources:
            chunk = self._get_hit_chunk(key)
            if chunk is None:
                self._release_commit_pins(req_context.req_id)
                return None
            if chunk.is_ready:
                ready[key] = chunk

        pins = self._commit_pins.pop(req_context.req_id, set())
        self._drop_refs(pins.difference(ready))
        for key, chunk in ready.items():
            if key not in pins:
                self._pin(key, chunk)
        if ready:
            self._commit_pins[req_context.req_id] = set(ready)
        return CommittedHits(sources, readable=len(ready) == len(sources))

    def _pin(self, key: OffloadKey, chunk: ChunkStatus) -> None:
        if chunk.ref_cnt == 0:
            self._policy.mark_non_evictable(key)
            self._num_evictable_cache_chunks -= chunk.num_slots
            assert self._num_evictable_cache_chunks >= 0
        chunk.ref_cnt += 1

    def _release_commit_pins(self, req_id: str) -> None:
        """Release every chunk the request's commit holds."""
        pins = self._commit_pins.pop(req_id, None)
        if pins:
            self._drop_refs(pins)

    @override
    def prepare_load(
        self,
        keys: Sequence[OffloadKey],
        positions: Sequence[int],
        req_context: ReqContext,
    ) -> LoadStoreSpec:
        spec = self._prepare_load(
            keys, key_positions(keys, positions), req_context, record_access=True
        )
        # The load holds its own references now, so the commit's can go.
        self._release_commit_pins(req_context.req_id)
        return spec

    def _prepare_load(
        self,
        keys: Collection[OffloadKey],
        positions: Mapping[OffloadKey, int],
        req_context: ReqContext,
        *,
        record_access: bool,
    ) -> LoadStoreSpec:
        chunks = []
        for key in keys:
            chunk = self._policy.get(key)
            assert chunk is not None, f"Chunk {key!r} not found in cache"
            assert chunk.is_ready, f"Chunk {key!r} is not ready for reading"
            if record_access:
                self._mark_demand(chunk, monotonic())
            self._pin(key, chunk)
            chunks.append(chunk)
        if record_access:
            self._record_request_cache_access(
                keys, positions, req_context, reused_keys=keys
            )
        return self._get_load_store_spec(keys, chunks)

    def complete_load(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> None:
        self._drop_refs(keys)

    def _drop_refs(self, keys: Iterable[OffloadKey]) -> None:
        """Drop one reference per chunk; a chunk left with none is evictable,
        or removed if it was invalidated."""
        evictable: list[OffloadKey] = []
        evictable_slots = 0
        removed_keys: list[OffloadKey] = []
        for key in keys:
            chunk = self._policy.get(key)
            assert chunk is not None, f"Chunk {key!r} not found"
            assert chunk.ref_cnt > 0, f"Chunk {key!r} ref_cnt is already 0"
            chunk.ref_cnt -= 1
            if chunk.ref_cnt > 0:
                continue
            if chunk.invalidated:
                self._remove_chunk(key, chunk)
                removed_keys.append(key)
            else:
                evictable.append(key)
                evictable_slots += chunk.num_slots
        if evictable:
            self._num_evictable_cache_chunks += evictable_slots
            self._policy.mark_evictable(evictable)
        self._add_removed_event(removed_keys)

    @override
    def prepare_store(
        self,
        keys: Sequence[OffloadKey],
        positions: Sequence[int],
        req_context: ReqContext,
        *,
        trigger: StoreTrigger,
        drain: bool = False,
    ) -> PrepareStoreOutput | None:
        return self._prepare_store(
            keys,
            key_positions(keys, positions),
            req_context,
            allow_partial=True,
            record_stored=True,
            drain=drain,
        )

    def _cut_store(
        self,
        keys: Sequence[OffloadKey],
        positions: Mapping[OffloadKey, int],
        keys_to_store: Iterable[OffloadKey],
        num_slots: int,
    ) -> tuple[list[OffloadKey], list[OffloadKey]]:
        """Split an offer of keys into the keys_to_store that fit into num_slots,
        and the keys to offer again."""
        # Store the lowest positions, so that the groups stay aligned.
        order = {
            key: (
                math.inf if (position := positions.get(key)) is None else position,
                offer_idx,
            )
            for offer_idx, key in enumerate(keys)
        }
        keys_by_position = sorted(keys_to_store, key=order.__getitem__)
        # Retry each group from its first key that does not fit, resident
        # keys included, as the connector offers all of them again.
        group_cuts: dict[int, tuple[float, int]] = {}
        for key in keys_by_position:
            group_idx = get_offload_group_idx(key)
            cost = self._slots_per_key(key)
            if group_idx in group_cuts or cost > num_slots:
                group_cuts.setdefault(group_idx, order[key])
            else:
                num_slots -= cost
        keys_to_retry = [
            key
            for key in keys
            if (cut := group_cuts.get(get_offload_group_idx(key))) is not None
            and order[key] >= cut
        ]
        retried_keys = set(keys_to_retry)
        return [k for k in keys_to_store if k not in retried_keys], keys_to_retry

    def _prepare_store(
        self,
        keys: Collection[OffloadKey],
        positions: Mapping[OffloadKey, int],
        req_context: ReqContext,
        *,
        allow_partial: bool = False,
        drain: bool = False,
        record_stored: bool = False,
        extra_protected: Iterable[OffloadKey] = (),
    ) -> PrepareStoreOutput | None:
        if not isinstance(keys, list):
            keys = list(keys)
        # Expire elapsed leases before eviction and re-insert, even when an idle
        # engine has not run on_schedule_end.
        if self._retention.has_leases:
            self._retention.sweep_expired()
        state = self._get_request_cache_access(req_context)
        if self.counts is not None:
            self._record_accesses(keys, state.counted_keys)
        # Partition the original offer before admission filtering. Ready
        # resident chunks are request reuses even if their tracker entry was
        # aged out; the threshold applies only to new store candidates.
        policy_get = self._policy.get
        keys_to_store: list[OffloadKey] = []
        ready_existing_keys: list[OffloadKey] = []
        pending_existing_keys: list[OffloadKey] = []
        evictable_existing: set[OffloadKey] | None = None
        evictable_existing_slots = 0
        has_invalidated = False
        for key in keys:
            chunk = policy_get(key)
            if chunk is None:
                keys_to_store.append(key)
            elif chunk.invalidated:
                has_invalidated = True
                continue
            elif chunk.ref_cnt >= 0:
                ready_existing_keys.append(key)
                if chunk.ref_cnt == 0:
                    if evictable_existing is None:
                        evictable_existing = {key}
                        evictable_existing_slots = chunk.num_slots
                    elif key not in evictable_existing:
                        evictable_existing.add(key)
                        evictable_existing_slots += chunk.num_slots
            else:
                pending_existing_keys.append(key)

        if self.counts is not None:
            admitted_keys: list[OffloadKey] = []
            for key in keys_to_store:
                if self.counts.get(key, 0) >= self.store_threshold:
                    admitted_keys.append(key)
                elif key not in state.counted_keys:
                    self.stores_skipped_in_current_batch += 1
            keys_to_store = admitted_keys
            state.counted_keys.update(keys)

        policy = self._policy
        if keys_to_store:
            # ARC learns from B1/B2 before insert() removes the ghost entry.
            policy.on_store_miss(keys_to_store, req_context)

        # Record once before any allocation-related early return. Store
        # candidates are classified as insertions only after allocation succeeds.
        if not has_invalidated and self.counts is None:
            access_keys: Iterable[OffloadKey] = keys
        else:
            recorded_keys = set(keys_to_store)
            recorded_keys.update(ready_existing_keys, pending_existing_keys)
            access_keys = (key for key in keys if key in recorded_keys)
        self._record_request_cache_access(
            access_keys,
            positions,
            req_context,
            reused_keys=ready_existing_keys,
            state=state,
        )

        if not keys_to_store or state.stores_ended:
            return PrepareStoreOutput(
                keys_to_store=[],
                store_spec=self._get_load_store_spec([], []),
                evicted_keys=[],
            )

        # Chunks from the original input are excluded from eviction candidates:
        # a chunk that was already stored must remain in the cache after this call.
        if drain:
            # A drain extends the request's prefix: inserted, reused, or pending
            # when offered. Evicting that prefix would make the stored suffix
            # unreachable.
            if not has_invalidated and self.counts is None:
                protected = state.seen_keys.copy()
            else:
                protected = state.seen_keys | set(keys)
            num_evictable_protected_slots: int | None = None
        elif ready_existing_keys or pending_existing_keys:
            protected = set(keys)
            num_evictable_protected_slots = evictable_existing_slots
        else:
            # None of the offered keys are currently resident in the cache.
            protected = set()
            num_evictable_protected_slots = 0

        has_layouts = bool(self._group_slot_layouts)
        keys_to_retry: list[OffloadKey] = []
        if allow_partial:
            needed_slots = (
                sum(map(self._slots_per_key, keys_to_store))
                if has_layouts
                else len(keys_to_store)
            )
            num_available = (
                self._get_num_free_chunks() + self._num_evictable_cache_chunks
            )
            # Protected chunks are not evicted, so they are not room for the offer.
            if num_evictable_protected_slots is None and (
                has_layouts or needed_slots > num_available - len(protected)
            ):
                if has_layouts:
                    num_evictable_protected_slots = sum(
                        self._slots_per_key(key)
                        for key in protected
                        if self.is_evictable(key)
                    )
                else:
                    num_evictable_protected_slots = sum(
                        1 for key in protected if self.is_evictable(key)
                    )
            num_storable_slots = num_available - (num_evictable_protected_slots or 0)
            if needed_slots > num_storable_slots:
                keys_to_store, keys_to_retry = self._cut_store(
                    keys, positions, keys_to_store, num_storable_slots
                )
                if not keys_to_store:
                    return PrepareStoreOutput(
                        keys_to_store=[],
                        store_spec=self._get_load_store_spec([], []),
                        evicted_keys=[],
                        keys_to_retry=keys_to_retry,
                    )

        num_slots = (
            sum(map(self._slots_per_key, keys_to_store))
            if has_layouts
            else len(keys_to_store)
        )
        num_chunks_to_evict = num_slots - self._get_num_free_chunks()
        if self._keep_request_prefix and not drain and num_chunks_to_evict > 0:
            # Chunks of every group count. A request gives up its chunks from the
            # end, so its next window or Mamba chunk is the one that a hit needs.
            num_evictable = self._policy.num_evictable_before(
                state.seen_keys, num_chunks_to_evict, protected
            )
            if num_evictable < num_chunks_to_evict:
                state.stores_ended = True
                num_storable_slots = self._get_num_free_chunks() + num_evictable
                keys_to_store, _ = self._cut_store(
                    keys, positions, keys_to_store, num_storable_slots
                )
                if not keys_to_store:
                    return PrepareStoreOutput(
                        keys_to_store=[],
                        store_spec=self._get_load_store_spec([], []),
                        evicted_keys=[],
                    )
                keys_to_retry = []
                num_slots = sum(map(self._slots_per_key, keys_to_store))
                num_chunks_to_evict = num_slots - self._get_num_free_chunks()
        self.allocation_sizes_in_current_batch.append(num_slots)

        to_evict: list[OffloadKey] = []
        if num_chunks_to_evict > 0:
            if num_chunks_to_evict > self._num_evictable_cache_chunks:
                # Eviction will fail.
                return None
            # There is a still a chance for eviction failure as some of the
            # idle chunks might be in the protected list.
            extended = protected.union(extra_protected)
            evicted = self._policy.evict(num_chunks_to_evict, extended)
            if evicted is None and len(extended) > len(protected):
                # Evicting an extra protected chunk beats failing the write.
                evicted = self._policy.evict(num_chunks_to_evict, protected)
            if evicted is None:
                return None

            now = monotonic()
            lifetimes: list[float] = []
            idle_times: list[float] = []
            used_slots = unused_slots = 0
            for key, chunk in evicted:
                lifetimes.append(now - chunk.ready_time)
                if chunk.ever_used:
                    used_slots += chunk.num_slots
                    idle_times.append(now - chunk.last_demand_time)
                else:
                    unused_slots += chunk.num_slots
                self._free_chunk(key, chunk)
                to_evict.append(key)

            self._num_evictable_cache_chunks -= used_slots + unused_slots
            assert self._num_evictable_cache_chunks >= 0

            self._chunk_stats.observe_histogram_batch(
                CPUOffloadingMetrics.CPU_CHUNK_LIFETIME,
                lifetimes,
                labelvalues=("eviction",),
            )
            evictions = CPUOffloadingMetrics.CPU_CHUNK_EVICTIONS
            if used_slots:
                self._chunk_stats.observe_histogram_batch(
                    CPUOffloadingMetrics.CPU_CHUNK_IDLE_BEFORE_EVICT, idle_times
                )
                self._chunk_stats.increase_counter(evictions, used_slots, ("true",))
            if unused_slots:
                self._chunk_stats.increase_counter(evictions, unused_slots, ("false",))
        self._add_removed_event(to_evict)

        chunks = self._allocate_chunks(keys_to_store)
        assert len(chunks) == len(keys_to_store), (
            "Chunk pool did not allocate the expected number of chunks"
        )

        if self._retention.has_leases:
            on_key_inserted = self._retention.on_key_inserted
            for key, chunk in zip(keys_to_store, chunks):
                on_key_inserted(key, chunk)
        policy.insert(keys_to_store, chunks, positions, req_context)
        self._num_write_pending_chunks += num_slots
        state.inserted_keys.update(keys_to_store)
        # Promotions are not recorded, so a request-scoped invalidate keeps them.
        if record_stored and state.stored_chunks is not None:
            state.stored_chunks.update(zip(keys_to_store, chunks))

        # build store specs for allocated chunks
        store_spec = self._get_load_store_spec(keys_to_store, chunks)

        return PrepareStoreOutput(
            keys_to_store=keys_to_store,
            store_spec=store_spec,
            evicted_keys=to_evict,
            keys_to_retry=keys_to_retry,
        )

    def complete_store(
        self,
        keys: Sequence[OffloadKey],
        positions: Sequence[int],
        req_context: ReqContext,
        *,
        trigger: StoreTrigger,
        success: bool = True,
    ) -> list[OffloadKey]:
        """Complete a store from the GPU.

        Returns the keys removed instead of made loadable: every pending key of
        a failed store, and the invalidated keys of a successful one.
        """
        return self._complete_store(keys, positions, req_context, success)

    def _complete_store(
        self,
        keys: Collection[OffloadKey],
        positions: Sequence[int | None] | None,
        req_context: ReqContext,
        success: bool = True,
    ) -> list[OffloadKey]:
        policy_get = self._policy.get
        events = self.events
        now = monotonic()
        evictable: list[OffloadKey] = []
        evictable_slots = 0
        removed_keys: list[OffloadKey] = []
        pending_done = 0

        stored_keys: list[OffloadKey] = []
        stored_positions: list[int | None] = []
        for i, key in enumerate(keys):
            chunk = policy_get(key)
            if chunk is None or chunk.ref_cnt >= 0:
                continue
            pending_done += chunk.num_slots
            # An invalidated store is dropped like a failed one.
            if success and not chunk.invalidated:
                chunk.ref_cnt = 0
                chunk.ready_time = chunk.last_demand_time = now
                evictable.append(key)
                evictable_slots += chunk.num_slots
                if events is not None:
                    stored_keys.append(key)
                    stored_positions.append(
                        positions[i] if positions is not None else None
                    )
            else:
                self._remove_chunk(key, chunk)
                removed_keys.append(key)
        self._num_write_pending_chunks -= pending_done
        if evictable:
            self._num_evictable_cache_chunks += evictable_slots
            self._policy.mark_evictable(evictable)

        if removed_keys and events is not None:
            events.append(
                OffloadingEvent(
                    keys=removed_keys,
                    medium=self.medium,
                    removed=True,
                    metadata_only=True,
                )
            )

        if stored_keys and events is not None:
            events.append(
                OffloadingEvent.stored(
                    stored_keys,
                    stored_positions,
                    req_context,
                    self.medium,
                    removal_expected=True,
                )
            )
        return removed_keys

    @override
    def on_request_keys(
        self,
        keys: Sequence[OffloadKey],
        positions: Sequence[int],
        req_context: ReqContext,
    ) -> None:
        self._retention.on_request_keys(req_context, keys, positions)

    @override
    def on_request_finished(self, req_context: ReqContext) -> None:
        # A commit that never reached prepare_load (an abort, say) is released
        # here.
        self._release_commit_pins(req_context.req_id)
        state = self._finalize_request_access(req_context)
        if state is None:
            outcomes = self._retention.on_request_finished(req_context, frozenset())
            self._count_hint_keys(RETAIN_ACTION_TYPE, outcomes)
            return
        stored_chunks = state.stored_chunks
        # After policy finalization and all of the request's prepare_store calls.
        outcomes = self._retention.on_request_finished(
            req_context,
            state.seen_keys,
            dropped_keys=stored_chunks.keys() if stored_chunks else frozenset(),
        )
        self._count_hint_keys(RETAIN_ACTION_TYPE, outcomes)
        if stored_chunks:
            # An expired lease keeps no key, even before on_schedule_end sweeps it.
            self._retention.sweep_expired()
            self._invalidate(stored_chunks.items())

    def _finalize_request_access(
        self, req_context: ReqContext
    ) -> _RequestCacheAccess | None:
        """Report the request's accesses to the policy and return its state."""
        state = self._request_accesses.pop(req_context.req_id, None)
        self._finished_req_ids[req_context.req_id] = None
        self._finished_req_ids.move_to_end(req_context.req_id)
        if len(self._finished_req_ids) > _MAX_RECENTLY_FINISHED_REQ_IDS:
            self._finished_req_ids.popitem(last=False)
        if state is None:
            return None
        positions = state.positions
        key_groups = state.key_groups
        if len(key_groups) == 1:
            keys = next(iter(key_groups.values()))
            if len(positions) == len(keys):
                keys.sort(key=positions.__getitem__)
        else:
            keys = []
            for group_idx in sorted(key_groups):
                group = key_groups[group_idx]
                if all(key in positions for key in group):
                    group = sorted(group, key=positions.__getitem__)
                keys.extend(group)
            # One head-to-tail order across groups needs every position.
            if len(positions) == len(keys):
                keys.sort(key=positions.__getitem__)
        self._policy.on_request_finished(keys, state.reused_keys, req_context)
        return state

    @override
    def on_schedule_end(self, context: ScheduleEndContext) -> bool:
        # Only a live plan keeps its pins: a request waiting for device blocks
        # must not hold the cache, and its next commit re-pins what is left.
        if self._commit_pins:
            live = context.live_plan_req_ids
            for req_id in [
                req_id for req_id in self._commit_pins if req_id not in live
            ]:
                self._release_commit_pins(req_id)
        for req_id in context.preempted_req_ids:
            # Its next run offers the whole prefix again.
            if (state := self._request_accesses.get(req_id)) is not None:
                state.stores_ended = False
        self._retention.sweep_expired()
        return False

    @override
    def reset_cache(
        self, flushed_keys: Collection[OffloadKey] = (), *, reset_id: int = 0
    ) -> None:
        """Clear all cached chunks. Keep `counts`: it is admission history
        keyed by content, which a reset does not invalidate."""
        # Hold chunks of transfers still in flight at the reset off the free
        # list until on_reset_flushed(), so neither new stores nor promotions
        # reuse them while workers may still read or write them. Keep any
        # chunks already held from earlier unflushed resets.
        if flushed_keys:
            assert reset_id not in self._reset_held_chunks, (
                f"Overlapping reset reused active reset_id {reset_id}"
            )
            held_for_reset: dict[int, OffloadKey] = {}
            for key in flushed_keys:
                chunk = self._policy.get(key)
                assert chunk is not None, f"Flushed chunk {key!r} not found"
                for slot_id in self._chunk_slots.get(chunk.chunk_id, (chunk.chunk_id,)):
                    held_for_reset[slot_id] = key
            self._reset_held_chunks[reset_id] = held_for_reset

        # Clear ALL chunks unconditionally. The scheduler's _stale_job_threshold
        # guarantees that complete_load / complete_store are never called for
        # pre-reset jobs, so no lazy cleanup is needed.
        self._policy.clear()
        self._request_accesses = {
            req_id: _RequestCacheAccess(
                stored_chunks={} if state.stored_chunks is not None else None,
                counted_keys=state.counted_keys,
            )
            for req_id, state in self._request_accesses.items()
            if state.counted_keys or state.stored_chunks is not None
        }
        self._finished_req_ids.clear()
        self._commit_pins.clear()
        self._retention.reset_cache()
        self._num_evictable_cache_chunks = 0
        self._num_write_pending_chunks = 0

        # Quarantined and reset-held slots stay out of the pool until safe.
        self._chunk_slots.clear()
        held = set(self._quarantined_chunk_ids)
        for chunks in self._reset_held_chunks.values():
            held.update(chunks)
        self._free_list = [
            chunk_id
            for chunk_id in reversed(range(self._num_allocated_chunks))
            if chunk_id not in held
        ]

    @override
    def on_reset_flushed(
        self, fatal_keys: Collection[OffloadKey] = (), *, reset_id: int = 0
    ) -> None:
        reset_chunks = self._reset_held_chunks.pop(reset_id, None)
        if not reset_chunks:
            return
        fatal = set(fatal_keys)
        released: list[int] = []
        for chunk_id, key in reset_chunks.items():
            if key in fatal:
                self._quarantined_chunk_ids.add(chunk_id)
            else:
                released.append(chunk_id)
        if released:
            self._free_list.extend(sorted(released, reverse=True))

    def quarantine_store(self, keys: Collection[OffloadKey]) -> None:
        """Fail pending writes without returning their chunks to the pool.

        A fatal store may still land, so the keys leave the index (lookups miss)
        and the chunks stay allocated until the process exits.
        """
        held: list[OffloadKey] = []
        for key in keys:
            chunk = self._policy.get(key)
            if chunk is None or chunk.is_ready:
                continue
            self._policy.remove(key)
            self._retention.on_chunk_evicted(key)
            self._num_write_pending_chunks -= chunk.num_slots
            self._quarantined_chunk_ids.update(
                self._chunk_slots.pop(chunk.chunk_id, [chunk.chunk_id])
            )
            held.append(key)
        if held and self.events is not None:
            self.events.append(
                OffloadingEvent(
                    keys=held, medium=self.medium, removed=True, metadata_only=True
                )
            )

    @override
    def on_step_end(self, context: StepEndContext) -> StepResult:
        for transfer in context.transfers:
            if transfer.fatal:
                # A fatal load is terminal in the worker, so it never completes.
                assert transfer.trigger is not None
                self.quarantine_store(transfer.keys)
                continue
            if transfer.trigger is None:
                self.complete_load(transfer.keys, transfer.req_context)
            else:
                self.complete_store(
                    transfer.keys,
                    transfer.positions,
                    transfer.req_context,
                    trigger=transfer.trigger,
                    success=transfer.success,
                )
        return StepResult(events=list(self.take_events()), stats=self.get_stats())

    def take_events(self) -> Iterable[OffloadingEvent]:
        if self.events is None:
            return
        # Detach the batch up front so a partially consumed drain cannot
        # replay cleanup against a key a retry has since re-allocated.
        events, self.events = self.events, []
        for event in events:
            if event.metadata_only:
                # A retry may already own this key before cleanup is drained.
                keys = [key for key in event.keys if self._policy.get(key) is None]
                if not keys:
                    continue
                event = replace(event, keys=keys)
            yield event

    @override
    def config_info(self) -> Sequence[ConfigInfoMapping]:
        """Report the CPU cache facts of the one cache this manager holds."""
        return [self._config_info]

    def get_stats(self) -> OffloadingStats | None:
        stats, self._chunk_stats = self._chunk_stats, OffloadingStats()

        num_reset_held = sum(len(chunks) for chunks in self._reset_held_chunks.values())
        resident = (
            self._num_allocated_chunks
            - len(self._free_list)
            - len(self._quarantined_chunk_ids)
            - num_reset_held
        )
        # Compute cache usage.
        num_used = resident - self._num_evictable_cache_chunks
        usage = num_used / self._num_chunks if self._num_chunks > 0 else 0.0
        stats.set_gauge(CPUOffloadingMetrics.CPU_CACHE_USAGE_PERC, usage)

        for allocation_size in self.allocation_sizes_in_current_batch:
            stats.observe_histogram(
                CPUOffloadingMetrics.CPU_ALLOCATION_SIZE, allocation_size
            )
        self.allocation_sizes_in_current_batch.clear()

        write_usage = (
            self._num_write_pending_chunks / self._num_chunks
            if self._num_chunks > 0
            else 0.0
        )
        read_usage = max(usage - write_usage, 0.0)
        stats.set_gauge(CPUOffloadingMetrics.CPU_CACHE_WRITE_USAGE_PERC, write_usage)
        stats.set_gauge(CPUOffloadingMetrics.CPU_CACHE_READ_USAGE_PERC, read_usage)

        # `usage` counts chunks in flight, not chunks resident: a ready chunk
        # with no readers is evictable and is subtracted there. The share an
        # operator needs is how much of the pool holds KV at all, so this
        # reports the resident set and the part of it under a lease. The
        # resident set also covers write-pending chunks -- a lease outliving an
        # eviction can retain one before its write completes.
        retained = self._retention.resident_retained
        assert retained <= resident
        retained_perc = retained / self._num_chunks if self._num_chunks > 0 else 0.0
        resident_perc = resident / self._num_chunks if self._num_chunks > 0 else 0.0
        stats.set_gauge(CPUOffloadingMetrics.CPU_CACHE_RETAINED_PERC, retained_perc)
        stats.set_gauge(CPUOffloadingMetrics.CPU_CACHE_RESIDENT_PERC, resident_perc)

        if self.store_threshold >= 2:
            stats.increase_counter(
                CPUOffloadingMetrics.STORES_SKIPPED,
                self.stores_skipped_in_current_batch,
            )
            self.stores_skipped_in_current_batch = 0

        for labels, count in self._retention.take_action_outcomes().items():
            stats.increase_counter(
                CPUOffloadingMetrics.HINT_ACTIONS, count, labelvalues=labels
            )

        return stats
