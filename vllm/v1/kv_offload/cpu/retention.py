# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import heapq
import time
from collections import Counter
from collections.abc import Iterable, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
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


@dataclass(slots=True)
class _Lease:
    # Keys granted to this lease; some may have no chunk, or none anymore.
    keys: set[OffloadKey]
    expires_at: float


class RetentionLeases:
    """Applies `cpu.*` KV hints: retains and releases as best-effort leases,
    invalidates as keys the manager drops from the cache.

    A lease raises `lease_cnt` on its resident chunks; the policy only learns
    about 0<->1 transitions. A lease also holds keys of its requests that have
    no chunk yet or lost it, so storing one while the lease is live retains it.
    A retain adds such keys, head first, only while all leases together hold
    fewer than `num_chunks` of them: the cache could not retain more anyway.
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
        # req_id -> (envelope message_id, lease_id -> ttl_s) for active
        # requests, granted on finish.
        self._pending_retains: dict[str, tuple[str, dict[str, float]]] = {}
        # req_id -> the reported keys of active requests with a pending retain,
        # in the order of the report.
        self._request_keys: dict[str, dict[OffloadKey, None]] = {}
        # Keys whose resident chunk carries a lease. A set rather than a count:
        # every edge is then idempotent, so a repeated insert or a chunk that
        # leaves twice cannot skew it, and a gauge read never walks the leases.
        self._retained_resident: set[OffloadKey] = set()
        # (action_type, outcome) -> count for vllm:kv_offload_hint_actions.
        self._action_outcomes: Counter[tuple[str, str]] = Counter()

    def _unlink(self, key: OffloadKey, lease_id: str) -> None:
        lease_ids = self._key_to_leases[key]
        lease_ids.remove(lease_id)
        if not lease_ids:
            del self._key_to_leases[key]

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
                # Update lease_cnt first: policies read chunk.retained in the hook.
                chunk.lease_cnt -= 1
                assert chunk.lease_cnt >= 0
                if chunk.lease_cnt == 0:
                    self._retained_resident.discard(key)
                    self._policy.on_retention_changed(key, False)
        return keys

    def _release(self, lease_id: str, message_id: str) -> set[OffloadKey]:
        """Release a lease and return the keys it held."""
        # A release also cancels retains pending on active requests, except
        # those from its own envelope: n>1 children share one and each applies it.
        for req_id, (pending_message_id, retains) in list(
            self._pending_retains.items()
        ):
            if pending_message_id == message_id:
                continue
            if retains.pop(lease_id, None) is not None and not retains:
                del self._pending_retains[req_id]
        if lease_id not in self._leases:
            return set()
        keys = self._remove_lease(lease_id)
        self._compact_expiry_heap()
        return keys

    def _grant(
        self,
        lease_id: str,
        resident: Sequence[tuple[OffloadKey, ChunkStatus]],
        absent: dict[OffloadKey, None],
        expires_at: float,
    ) -> int:
        """Grant `lease_id` over `resident` and return how many keys it covers.

        The `absent` keys join the lease without a chunk to retain:
        `on_key_inserted` retains the ones that are stored while it is live.
        """
        lease = self._leases.get(lease_id)
        if lease is None:
            if len(self._leases) >= MAX_LEASES:
                logger.debug("Rejecting cpu.retain: %d leases tracked", MAX_LEASES)
                return 0
            if not resident and not absent:
                return 0
            lease = self._leases[lease_id] = _Lease(set(), expires_at)
            heapq.heappush(self._expiry_heap, (expires_at, lease_id))
        else:
            # Drop keys of earlier requests that have no chunk, which bounds a
            # refreshed lease by the cache size and its last request.
            stale = [
                key
                for key in lease.keys
                if key not in absent and self._policy.get(key) is None
            ]
            for key in stale:
                lease.keys.remove(key)
                self._unlink(key, lease_id)
            # Refresh extends but never shortens the lease.
            if expires_at > lease.expires_at:
                lease.expires_at = expires_at
                heapq.heappush(self._expiry_heap, (expires_at, lease_id))
                self._compact_expiry_heap()
        # A refresh also covers keys this turn added to the session.
        for key, chunk in resident:
            assert not chunk.invalidated
            if key not in lease.keys:
                lease.keys.add(key)
                self._key_to_leases.setdefault(key, set()).add(lease_id)
                chunk.lease_cnt += 1
                if chunk.lease_cnt == 1:
                    self._retained_resident.add(key)
                    self._policy.on_retention_changed(key, True)
        num_absent = len(self._key_to_leases) - len(self._retained_resident)
        for key in absent:
            if key not in self._key_to_leases:
                if num_absent >= self._num_chunks:
                    break
                num_absent += 1
            lease.keys.add(key)
            self._key_to_leases.setdefault(key, set()).add(lease_id)
        return len(resident)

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
            self._pending_retains[req_context.req_id] = (
                hints.message_id,
                actions.retains,
            )
        return HintInvalidations(invalidated, actions.invalidate_request)

    def on_request_keys(
        self, req_context: ReqContext, keys: Iterable[OffloadKey]
    ) -> None:
        """Remember the keys of a request that has a pending retain."""
        if req_context.req_id in self._pending_retains:
            self._request_keys.setdefault(req_context.req_id, {}).update(
                dict.fromkeys(keys)
            )

    def on_request_finished(
        self,
        req_context: ReqContext,
        keys: AbstractSet[OffloadKey],
        dropped_keys: AbstractSet[OffloadKey] | None = None,
    ) -> HintKeyOutcomes:
        """Grant the request's deferred retains over its reported keys and `keys`.

        A request-scoped invalidate passes the keys it drops as `dropped_keys`.
        Its leases cover neither those nor keys without a chunk. Each retain
        counts every key once: applied if its lease retains the key's chunk,
        not_cached if the key is not resident or already invalidated, and
        lease_limit if a new lease hit `MAX_LEASES`.
        """
        reported_keys = self._request_keys.pop(req_context.req_id, None)
        pending = self._pending_retains.pop(req_context.req_id, None)
        if pending is None:
            return HintKeyOutcomes()
        covered = dict.fromkeys((*(reported_keys or ()), *keys))
        for key in dropped_keys or ():
            covered.pop(key, None)
        _, retains = pending
        now = time.monotonic()
        self.sweep_expired(now)
        resident = [
            (key, chunk)
            for key in covered
            if (chunk := self._policy.get(key)) is not None and not chunk.invalidated
        ]
        absent: dict[OffloadKey, None] = {}
        if dropped_keys is None:
            absent = dict.fromkeys(
                key for key in covered if self._policy.get(key) is None
            )
        applied = 0
        for lease_id, ttl_s in retains.items():
            applied += self._grant(lease_id, resident, absent, now + ttl_s)
        return HintKeyOutcomes(
            applied=applied,
            not_cached=len(retains) * (len(covered) - len(resident)),
            lease_limit=len(retains) * len(resident) - applied,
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
            self._retained_resident.add(key)
            chunk.lease_cnt = len(lease_ids)

    def on_chunk_evicted(self, key: OffloadKey) -> None:
        """Drop a chunk that left the cache from the retained set.

        The policy removes chunks without touching `lease_cnt`, and the lease
        keeps the key until it is refreshed, so this is the only place that
        sees the resident retained set shrink.
        """
        self._retained_resident.discard(key)

    @property
    def resident_retained(self) -> int:
        """Number of resident chunks covered by a live lease."""
        return len(self._retained_resident)

    def reset_cache(self) -> None:
        self._leases.clear()
        self._retained_resident.clear()
        self._key_to_leases.clear()
        self._expiry_heap.clear()
        self._pending_retains.clear()
        self._request_keys.clear()
