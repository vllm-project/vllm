# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import heapq
import sys
import time
from collections import Counter
from collections.abc import Collection, Iterable, Sequence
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


@dataclass(slots=True)
class _Lease:
    # Keys granted to this lease; some may have no chunk now.
    keys: set[OffloadKey]
    expires_at: float


@dataclass(slots=True)
class _PendingRetains:
    """The retains of an unfinished request, granted when it finishes."""

    # Envelope that carries them.
    message_id: str
    # lease_id -> ttl_s
    ttls: dict[str, float]
    # Whether the request also drops the chunks it stores.
    invalidate_request: bool
    # Reported keys of the request -> their end-token position.
    keys: dict[OffloadKey, int] = field(default_factory=dict)
    # Chunks the request stored or reused, retained until the grant.
    held: dict[OffloadKey, ChunkStatus] = field(default_factory=dict)


class RetentionLeases:
    """Applies `cpu.*` KV hints: retains and releases as best-effort leases,
    invalidates as keys the manager drops from the cache.

    A lease raises `lease_cnt` on its resident chunks; the policy only learns
    about 0<->1 transitions. A lease also holds keys of its requests that have
    no chunk yet or lost it, so storing one while the lease is live retains it.
    A retain adds such missing keys, head first, only while all leases together
    hold fewer than `num_chunks` of them: the cache could not retain more anyway.
    An unfinished request that carries a retain holds its chunks the same way.
    """

    def __init__(
        self, policy: CachePolicy, num_chunks: int, default_ttl_s: float
    ) -> None:
        self._policy = policy
        self._num_chunks = num_chunks
        # TTL of a `cpu.retain` that sets no `ttl_s`.
        self._default_ttl_s = default_ttl_s
        self._leases: dict[str, _Lease] = {}
        self._key_to_leases: dict[OffloadKey, set[str]] = {}
        # (expires_at, lease_id); entries older than the lease are skipped.
        self._expiry_heap: list[tuple[float, str]] = []
        # req_id -> retains of unfinished requests.
        self._pending_retains: dict[str, _PendingRetains] = {}
        # Retained resident keys -> their slots.
        self._retained_resident: dict[OffloadKey, int] = {}
        self._num_retained_slots = 0
        # The ones that a live lease covers, not only a request's hold.
        self._leased_resident: set[OffloadKey] = set()
        # (action_type, outcome) -> count for vllm:kv_offload_hint_actions.
        self._action_outcomes: Counter[tuple[str, str]] = Counter()

    def _add_lease(self, key: OffloadKey, chunk: ChunkStatus) -> None:
        chunk.lease_cnt += 1
        if chunk.lease_cnt == 1:
            self._set_resident_slots(key, chunk.num_slots)
            self._policy.on_retention_changed(key, True)

    def _drop_lease(self, key: OffloadKey, chunk: ChunkStatus) -> None:
        # Update lease_cnt first: policies read chunk.retained in the hook.
        chunk.lease_cnt -= 1
        assert chunk.lease_cnt >= 0
        if chunk.lease_cnt == 0:
            self._set_resident_slots(key)
            self._policy.on_retention_changed(key, False)

    def _pop_pending(self, req_id: str) -> None:
        """Forget a request's retains and let go of the chunks it held."""
        for key, chunk in self._pending_retains.pop(req_id).held.items():
            # An evicted chunk took its lease_cnt with it.
            if self._policy.get(key) is chunk:
                self._drop_lease(key, chunk)

    @property
    def _num_missing(self) -> int:
        """Number of leased keys without a chunk."""
        return len(self._key_to_leases) - len(self._leased_resident)

    def _set_resident_slots(self, key: OffloadKey, num_slots: int = 0) -> None:
        previous = self._retained_resident.pop(key, 0)
        if num_slots:
            self._retained_resident[key] = num_slots
        self._num_retained_slots += num_slots - previous

    def _unlink(self, key: OffloadKey, lease_id: str) -> None:
        lease_ids = self._key_to_leases[key]
        lease_ids.remove(lease_id)
        if not lease_ids:
            del self._key_to_leases[key]
            self._leased_resident.discard(key)

    def _compact_expiry_heap(self) -> None:
        # Refreshes and releases leave stale entries behind until they expire.
        if len(self._expiry_heap) >= max(64, 2 * len(self._leases)):
            self._expiry_heap = [
                (lease.expires_at, lease_id) for lease_id, lease in self._leases.items()
            ]
            heapq.heapify(self._expiry_heap)

    def _remove_lease(self, lease_id: str) -> set[OffloadKey]:
        keys = self._leases.pop(lease_id).keys
        for key in keys:
            self._unlink(key, lease_id)
            if (chunk := self._policy.get(key)) is not None:
                self._drop_lease(key, chunk)
        return keys

    def _release(self, lease_id: str, message_id: str) -> set[OffloadKey]:
        """Release a lease and return the keys it held."""
        # A release also cancels retains pending on active requests, except
        # those from its own envelope: n>1 children share one and each applies it.
        for req_id, pending in list(self._pending_retains.items()):
            if pending.message_id == message_id:
                continue
            if pending.ttls.pop(lease_id, None) is not None and not pending.ttls:
                self._pop_pending(req_id)
        if lease_id not in self._leases:
            return set()
        keys = self._remove_lease(lease_id)
        self._compact_expiry_heap()
        return keys

    def _grant(
        self,
        lease_id: str,
        resident: Sequence[tuple[OffloadKey, ChunkStatus]],
        missing: Sequence[OffloadKey],
        expires_at: float,
    ) -> bool:
        """Grant `lease_id` over `resident`; return False if `MAX_LEASES` rejects it.

        The `missing` keys join the lease without a chunk to retain, up to the
        limit of `num_chunks`: `on_key_inserted` retains the ones that are stored
        while it is live. A refresh that prunes all evicted keys and leaves the
        lease with no keys drops it instead of keeping an empty entry.
        """
        lease = self._leases.get(lease_id)
        if lease is None and len(self._leases) >= MAX_LEASES:
            logger.debug("Rejecting cpu.retain: %d leases tracked", MAX_LEASES)
            return False
        if lease is not None and self._num_missing > self._num_chunks:
            # An evicted chunk leaves a missing key without passing the limit, so
            # a lease that is refreshed for long would collect them.
            kept = set(missing)
            for key in list(lease.keys):
                if key not in kept and self._policy.get(key) is None:
                    lease.keys.remove(key)
                    self._unlink(key, lease_id)
        room = self._num_chunks - self._num_missing
        admitted: list[OffloadKey] = []
        for key in missing:
            if key not in self._key_to_leases:
                if room <= 0:
                    continue
                room -= 1
            admitted.append(key)
        if lease is None:
            if not resident and not admitted:
                return True
            lease = self._leases[lease_id] = _Lease(set(), expires_at)
            heapq.heappush(self._expiry_heap, (expires_at, lease_id))
        elif not lease.keys and not resident and not admitted:
            del self._leases[lease_id]
            self._compact_expiry_heap()
            return True
        elif expires_at > lease.expires_at:
            # Refresh extends but never shortens the lease.
            lease.expires_at = expires_at
            heapq.heappush(self._expiry_heap, (expires_at, lease_id))
            self._compact_expiry_heap()
        # A refresh also covers keys this turn added to the session.
        for key, chunk in resident:
            assert not chunk.invalidated
            if key not in lease.keys:
                lease.keys.add(key)
                self._key_to_leases.setdefault(key, set()).add(lease_id)
                self._leased_resident.add(key)
                self._add_lease(key, chunk)
        for key in admitted:
            lease.keys.add(key)
            self._key_to_leases.setdefault(key, set()).add(lease_id)
        return True

    def sweep_expired(self, now: float | None = None) -> None:
        if not self._expiry_heap:
            return
        if now is None:
            now = time.monotonic()
        while self._expiry_heap and self._expiry_heap[0][0] <= now:
            expires_at, lease_id = heapq.heappop(self._expiry_heap)
            lease = self._leases.get(lease_id)
            if lease is not None and lease.expires_at == expires_at:
                self._remove_lease(lease_id)

    def on_new_request(self, req_context: ReqContext) -> HintInvalidations:
        """Apply the request's releases and lease invalidates now, and defer
        its retains and request-scoped invalidate."""
        hints = req_context.kv_hints
        if hints is None:
            return _NO_INVALIDATIONS
        actions = parse_cpu_actions(hints, req_context.session_id, self._default_ttl_s)
        self._action_outcomes.update(actions.outcomes)
        if actions.invalidations:
            # An expired lease holds no keys, even before on_schedule_end
            # sweeps it.
            self.sweep_expired()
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
            # The GPU cache can cover the head of the prompt, which is then
            # neither loaded nor stored.
            self.hold(req_context, keys)

    def hold(self, req_context: ReqContext, keys: Iterable[OffloadKey]) -> None:
        """Retain the resident chunks among `keys` until the request finishes, if
        it carries a retain."""
        pending = self._pending_retains.get(req_context.req_id)
        if pending is None:
            return
        for key in keys:
            chunk = self._policy.get(key)
            if chunk is None or chunk.invalidated or pending.held.get(key) is chunk:
                continue
            pending.held[key] = chunk
            self._add_lease(key, chunk)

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
        pending = self._pending_retains.get(req_context.req_id)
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
        num_granted = sum(
            self._grant(lease_id, resident, missing, now + ttl_s)
            for lease_id, ttl_s in pending.ttls.items()
        )
        # After the grants, so that the chunks stay retained in between.
        self._pop_pending(req_context.req_id)
        return HintKeyOutcomes(
            applied=num_granted * len(resident),
            not_cached=num_granted * (num_keys - len(resident)),
            lease_limit=(len(pending.ttls) - num_granted) * num_keys,
        )

    def take_action_outcomes(self) -> Counter[tuple[str, str]]:
        """Return the action outcomes collected since the last call."""
        outcomes, self._action_outcomes = self._action_outcomes, Counter()
        return outcomes

    def on_key_inserted(self, key: OffloadKey, chunk: ChunkStatus) -> None:
        """Set `lease_cnt` on a stored key that live leases hold.

        `chunk` is still write-pending and not yet in the policy; policies read
        `chunk.retained` once it becomes evictable.
        """
        if (lease_ids := self._key_to_leases.get(key)) is not None:
            self._set_resident_slots(key, chunk.num_slots)
            self._leased_resident.add(key)
            chunk.lease_cnt = len(lease_ids)

    def on_chunk_evicted(self, key: OffloadKey) -> None:
        """Drop a chunk that left the cache from the retained set.

        The policy removes chunks without touching `lease_cnt`, and the leases
        keep the key, so this is the only place that sees the resident retained
        set shrink.
        """
        self._set_resident_slots(key)
        self._leased_resident.discard(key)

    def is_leased(self, key: OffloadKey) -> bool:
        """Whether a live lease covers the key; a hold alone does not count."""
        return key in self._key_to_leases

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
        """Number of resident slots that a live lease covers or a request holds."""
        return self._num_retained_slots

    def reset_cache(self) -> None:
        self._leases.clear()
        self._retained_resident.clear()
        self._num_retained_slots = 0
        self._leased_resident.clear()
        self._key_to_leases.clear()
        self._expiry_heap.clear()
        self._pending_retains.clear()
