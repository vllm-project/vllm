# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import heapq
import sys
import time
from collections import Counter, OrderedDict
from collections.abc import Collection, Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from typing import NamedTuple

from vllm.logger import init_logger
from vllm.v1.kv_offload.base import OffloadKey, ReqContext
from vllm.v1.kv_offload.cpu.hints import parse_cpu_actions
from vllm.v1.kv_offload.cpu.policies.base import CachePolicy, ChunkStatus

logger = init_logger(__name__)

MAX_LEASES = 64_000


class HintInvalidations(NamedTuple):
    """What the `cpu.invalidate` actions of a request drop."""

    # Keys of the leases the request invalidated, dropped now.
    lease_keys: Sequence[OffloadKey] = ()
    # Whether the keys the request stores are dropped when it finishes.
    invalidate_request: bool = False


_NO_INVALIDATIONS = HintInvalidations()


class HintKeyOutcomes(NamedTuple):
    """Key outcome counts for KV hint actions; field names are metric labels."""

    applied: int = 0
    not_cached: int = 0
    lease_limit: int = 0
    retained: int = 0


_NO_HINT_KEY_OUTCOMES = HintKeyOutcomes()


class LeaseStats(NamedTuple):
    """How the leases fit the requests that come back for them."""

    # Seconds from the last grant of a lease to the next request that retains it.
    times_to_next_request: Sequence[float]
    # Leases that expired before such a request.
    num_expired: int


@dataclass(slots=True)
class _Lease:
    # Keys granted to this lease; some may have no chunk now. New leases of one
    # request share the set, so a change replaces it.
    keys: frozenset[OffloadKey]
    expires_at: float


@dataclass(slots=True)
class _PendingRetains:
    """The retains of an active request, granted when it finishes."""

    # Envelope that carries them.
    message_id: str
    # lease_id -> ttl_s
    ttls: dict[str, float]
    # Whether the request also drops the chunks it stores.
    invalidate_request: bool
    # Reported keys of the request -> their end-token position.
    keys: dict[OffloadKey, int] = field(default_factory=dict)


class RetentionLeases:
    """Applies `cpu.*` KV hints: retains and releases as best-effort leases,
    invalidates as keys the manager drops from the cache.

    A lease raises `lease_cnt` on its resident chunks; the policy only learns
    about 0<->1 transitions. A lease also holds keys of its requests that have
    no chunk yet or lost it, so storing one while the lease is live retains it.
    A retain adds such missing keys, head first, only while all leases together
    hold fewer than `num_chunks` of them: the cache could not retain more anyway.
    """

    def __init__(
        self, policy: CachePolicy, num_chunks: int, default_ttl_s: float
    ) -> None:
        self._policy = policy
        self._num_chunks = num_chunks
        # TTL of a `cpu.retain` that sets no `ttl_s`.
        self._default_ttl_s = default_ttl_s
        self._leases: dict[str, _Lease] = {}
        # Leased key -> number of leases that hold it.
        self._num_leases: dict[OffloadKey, int] = {}
        # (expires_at, lease_id); entries older than the lease are skipped.
        self._expiry_heap: list[tuple[float, str]] = []
        # req_id -> retains of active requests.
        self._pending_retains: dict[str, _PendingRetains] = {}
        self._retained_resident: dict[OffloadKey, int] = {}
        self._num_retained_slots = 0
        # (action_type, outcome) -> count for vllm:kv_offload_hint_actions.
        self._action_outcomes: Counter[tuple[str, str]] = Counter()
        # lease_id -> its last grant, until a request retains or ends the lease.
        # An expired lease stays, or the stats would miss the requests that come
        # too late for it. Past MAX_LEASES the oldest entry goes.
        self._last_grants: OrderedDict[str, float] = OrderedDict()
        self._times_to_next_request: list[float] = []
        self._num_expired = 0

    @property
    def _num_missing(self) -> int:
        """Number of leased keys without a chunk."""
        return len(self._num_leases) - len(self._retained_resident)

    def _set_resident_slots(self, key: OffloadKey, num_slots: int = 0) -> None:
        previous = self._retained_resident.pop(key, 0)
        if num_slots:
            self._retained_resident[key] = num_slots
        self._num_retained_slots += num_slots - previous

    def _drop_leases(self, key: OffloadKey, num_leases: int) -> None:
        """Count `num_leases` fewer leases on a key."""
        if num_left := self._num_leases[key] - num_leases:
            self._num_leases[key] = num_left
        else:
            del self._num_leases[key]

    def _compact_expiry_heap(self) -> None:
        # Refreshes and releases leave stale entries behind until they expire.
        if len(self._expiry_heap) >= max(64, 2 * len(self._leases)):
            self._expiry_heap = [
                (lease.expires_at, lease_id) for lease_id, lease in self._leases.items()
            ]
            heapq.heapify(self._expiry_heap)

    def _remove_leases(self, lease_ids: Iterable[str]) -> AbstractSet[OffloadKey]:
        """Remove the leases in one pass over their keys and return the keys."""
        removed: Counter[OffloadKey] = Counter()
        for lease_id in lease_ids:
            removed.update(self._leases.pop(lease_id).keys)
        for key, num_removed in removed.items():
            self._drop_leases(key, num_removed)
            if (chunk := self._policy.get(key)) is not None:
                # Update lease_cnt first: policies read chunk.retained in the hook.
                chunk.lease_cnt -= num_removed
                assert chunk.lease_cnt >= 0
                if chunk.lease_cnt == 0:
                    self._set_resident_slots(key)
                    self._policy.on_retention_changed(key, False)
        return removed.keys()

    def _release(self, lease_id: str, message_id: str) -> AbstractSet[OffloadKey]:
        """Release a lease and return the keys it held."""
        self._last_grants.pop(lease_id, None)
        # A release also cancels retains pending on active requests, except
        # those from its own envelope: n>1 children share one and each applies it.
        for req_id, pending in list(self._pending_retains.items()):
            if pending.message_id == message_id:
                continue
            if pending.ttls.pop(lease_id, None) is not None and not pending.ttls:
                del self._pending_retains[req_id]
        if lease_id not in self._leases:
            return set()
        keys = self._remove_leases([lease_id])
        self._compact_expiry_heap()
        return keys

    def _grant(
        self,
        ttls: Mapping[str, float],
        resident: Sequence[tuple[OffloadKey, ChunkStatus]],
        missing: Sequence[OffloadKey],
        now: float,
    ) -> int:
        """Grant the leases in `ttls` over `resident`, in one pass over the chunks.

        Returns how many of them `MAX_LEASES` admits. The `missing` keys join the
        leases without a chunk to retain, up to the limit of `num_chunks`:
        `on_key_inserted` retains the ones that are stored while a lease is live.
        A refresh that prunes all evicted keys and leaves a lease with no keys
        drops it instead of keeping an empty entry.
        """
        if self._num_missing > self._num_chunks:
            # An evicted chunk leaves a missing key without passing the limit, so
            # a lease that is refreshed for long would collect them.
            kept = set(missing)
            for lease in [self._leases[id_] for id_ in ttls if id_ in self._leases]:
                evicted = {
                    key for key in lease.keys - kept if self._policy.get(key) is None
                }
                lease.keys -= evicted
                for key in evicted:
                    self._drop_leases(key, 1)
        room = self._num_chunks - self._num_missing
        admitted: list[OffloadKey] = []
        for key in missing:
            if key not in self._num_leases:
                if room <= 0:
                    continue
                room -= 1
            admitted.append(key)
        keys = frozenset(key for key, _ in resident).union(admitted)

        num_granted = num_new = 0
        added: Counter[OffloadKey] = Counter()
        for lease_id, ttl_s in ttls.items():
            lease = self._leases.get(lease_id)
            if lease is None and len(self._leases) >= MAX_LEASES:
                logger.debug("Rejecting cpu.retain: %d leases tracked", MAX_LEASES)
                continue
            num_granted += 1
            if lease is None:
                if not keys:
                    continue
                lease = self._leases[lease_id] = _Lease(keys, 0.0)
                num_new += 1
            elif not lease.keys and not keys:
                del self._leases[lease_id]
                continue
            else:
                # A refresh also covers keys this turn added to the session.
                added.update(keys - lease.keys)
                lease.keys |= keys
            if (expires_at := now + ttl_s) > lease.expires_at:
                # Refresh extends but never shortens the lease.
                lease.expires_at = expires_at
                heapq.heappush(self._expiry_heap, (expires_at, lease_id))
        self._compact_expiry_heap()

        num_leases = self._num_leases
        for key, chunk in resident:
            assert not chunk.invalidated
            if num_added := num_new + added.get(key, 0):
                num_leases[key] = num_leases.get(key, 0) + num_added
                chunk.lease_cnt += num_added
                if chunk.lease_cnt == num_added:
                    self._set_resident_slots(key, chunk.num_slots)
                    self._policy.on_retention_changed(key, True)
        for key in admitted:
            if num_added := num_new + added.get(key, 0):
                num_leases[key] = num_leases.get(key, 0) + num_added
        return num_granted

    def sweep_expired(self, now: float | None = None) -> None:
        if not self._expiry_heap:
            return
        if now is None:
            now = time.monotonic()
        expired: set[str] = set()
        while self._expiry_heap and self._expiry_heap[0][0] <= now:
            expires_at, lease_id = heapq.heappop(self._expiry_heap)
            lease = self._leases.get(lease_id)
            if lease is not None and lease.expires_at == expires_at:
                expired.add(lease_id)
        self._remove_leases(expired)
        self._num_expired += len(expired & self._last_grants.keys())

    def on_new_request(self, req_context: ReqContext) -> HintInvalidations:
        """Apply the request's releases and lease invalidates now, and defer
        its retains and request-scoped invalidate."""
        hints = req_context.kv_hints
        if hints is None:
            return _NO_INVALIDATIONS
        actions = parse_cpu_actions(hints, req_context.session_id, self._default_ttl_s)
        self._action_outcomes.update(actions.outcomes)
        # An expired lease holds no keys, even before on_schedule_end sweeps it.
        now = time.monotonic()
        self.sweep_expired(now)
        for lease_id in actions.retains:
            if (granted_at := self._last_grants.pop(lease_id, None)) is not None:
                self._times_to_next_request.append(now - granted_at)
        invalidated: list[OffloadKey] = []
        for lease_id in actions.invalidations:
            invalidated.extend(self._release(lease_id, hints.message_id))
        for lease_id in actions.releases:
            self._release(lease_id, hints.message_id)
        if actions.retains:
            self._pending_retains[req_context.req_id] = _PendingRetains(
                hints.message_id, actions.retains, actions.invalidate_request
            )
        return HintInvalidations(invalidated, actions.invalidate_request)

    def on_request_keys(
        self,
        req_context: ReqContext,
        keys: Collection[OffloadKey],
        positions: Collection[int],
    ) -> None:
        """Remember the keys of a request that has a pending retain."""
        pending = self._pending_retains.get(req_context.req_id)
        if pending is not None:
            pending.keys.update(zip(keys, positions, strict=True))

    def on_request_finished(
        self,
        req_context: ReqContext,
        keys: AbstractSet[OffloadKey],
        dropped_keys: AbstractSet[OffloadKey] = frozenset(),
    ) -> HintKeyOutcomes:
        """Grant the request's deferred retains over its reported keys and `keys`.

        A request-scoped invalidate passes the keys it drops as `dropped_keys`.
        The leases then cover neither those nor keys without a chunk. Each
        retain counts every other key once: applied if its lease retains the
        key's chunk, not_cached if the key is not resident or already
        invalidated, and lease_limit if a new lease hit `MAX_LEASES`.
        """
        pending = self._pending_retains.pop(req_context.req_id, None)
        if pending is None:
            return _NO_HINT_KEY_OUTCOMES
        now = time.monotonic()
        self.sweep_expired(now)
        num_keys = 0
        resident: list[tuple[OffloadKey, ChunkStatus]] = []
        missing: list[OffloadKey] = []
        for key in dict.fromkeys((*pending.keys, *keys)):
            if key in dropped_keys:
                continue
            num_keys += 1
            chunk = self._policy.get(key)
            if chunk is None:
                if not pending.invalidate_request:
                    missing.append(key)
            elif not chunk.invalidated:
                resident.append((key, chunk))
        # A hit needs its chunks in every group, so a limit that does not cover
        # the whole prompt goes to the head of each group.
        missing.sort(key=lambda key: pending.keys.get(key, sys.maxsize))
        num_granted = self._grant(pending.ttls, resident, missing, now)
        for lease_id in pending.ttls:
            if lease_id in self._leases:
                self._last_grants[lease_id] = now
                self._last_grants.move_to_end(lease_id)
        while len(self._last_grants) > MAX_LEASES:
            self._last_grants.popitem(last=False)
        return HintKeyOutcomes(
            applied=num_granted * len(resident),
            not_cached=num_granted * (num_keys - len(resident)),
            lease_limit=(len(pending.ttls) - num_granted) * num_keys,
        )

    def take_action_outcomes(self) -> Counter[tuple[str, str]]:
        """Return the action outcomes collected since the last call."""
        outcomes, self._action_outcomes = self._action_outcomes, Counter()
        return outcomes

    def take_lease_stats(self) -> LeaseStats:
        """Return the lease stats collected since the last call."""
        stats = LeaseStats(self._times_to_next_request, self._num_expired)
        self._times_to_next_request, self._num_expired = [], 0
        return stats

    def on_key_inserted(self, key: OffloadKey, chunk: ChunkStatus) -> None:
        """Set `lease_cnt` on a stored key that live leases hold.

        `chunk` is still write-pending and not yet in the policy; policies read
        `chunk.retained` once it becomes evictable.
        """
        if num_leases := self._num_leases.get(key):
            self._set_resident_slots(key, chunk.num_slots)
            chunk.lease_cnt = num_leases

    def on_chunk_evicted(self, key: OffloadKey) -> None:
        """Drop a chunk that left the cache from the retained set.

        The policy removes chunks without touching `lease_cnt`, and the leases
        keep the key, so this is the only place that sees the resident retained
        set shrink.
        """
        self._set_resident_slots(key)

    @property
    def has_leases(self) -> bool:
        """Whether any retention lease is currently active."""
        return bool(self._leases)

    @property
    def has_retained(self) -> bool:
        """Whether any resident chunk is currently covered by a live lease."""
        return bool(self._retained_resident)

    @property
    def resident_retained(self) -> int:
        """Number of resident slots covered by a live lease."""
        return self._num_retained_slots

    def reset_cache(self) -> None:
        self._leases.clear()
        self._retained_resident.clear()
        self._num_retained_slots = 0
        self._num_leases.clear()
        self._expiry_heap.clear()
        self._pending_retains.clear()
        self._last_grants.clear()
