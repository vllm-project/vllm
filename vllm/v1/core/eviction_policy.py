# SPDX-License-Identifier: Apache-2.0
"""Pluggable GPU prefix-cache eviction policies for vLLM V1.

STATUS: IMPLEMENTED (2026-12-12). Pure Python standard library only; this
module must stay importable without torch / vllm._C / FlashInfer so that the
algorithm layer can be unit-tested in a lightweight CPU environment.

Design contract (important):

* ``on_free``  -- a cached block just reached ``ref_cnt == 0`` and became an
  eviction candidate. This is the ONLY event allowed to *add* a block to a
  candidate structure.
* ``on_hit``   -- a real prefix-cache hit. It MUST update reuse/heat metadata
  even when ``ref_cnt > 0`` (block currently pinned by another request).
  This is the correctness fix over the native 4cc0dd4 ``BlockPool.touch``,
  which only removes a block from the free queue when ``ref_cnt == 0`` and
  therefore has no hit signal for an already-pinned shared block.
* ``on_pin``   -- a candidate block left the evictable set (allocated).
* ``evict``    -- return victim block_ids; every returned id must currently
  be a candidate and must have ``ref_cnt == 0``.

Identity model (important, fixed 2026-12-12 after review):

* Candidate structures (``a1in`` / ``am`` / ``t1`` / ``t2`` / heap / reuse
  counters) are keyed by **physical** ``block_id``: they describe what is
  currently resident in a specific cache slot and are only meaningful while
  the block holds that content.
* History / ghost structures (``a1out`` / ``b1`` / ``b2``) are keyed by
  **logical** ``block_hash`` (``BlockHashWithGroupId`` bytes, i.e. the hash
  already carries the KV cache group suffix). A ghost records "this *content*
  was recently evicted", which must survive the slot being repurposed.
  Keying ghosts by ``block_id`` produced two errors: a false positive when
  slot 7 was reused for different content, and a false negative when the same
  content was re-cached in another slot.
* A block without ``block_hash`` has no logical identity (it is not prefix
  cached), so it is never pushed to nor matched against a ghost history.

The policy never mutates the block objects.
"""

from __future__ import annotations

import heapq
from abc import ABC, abstractmethod
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Iterable

__all__ = [
    "Access",
    "as_access",
    "GhostKey",
    "EvictionPolicy",
    "LRUPolicy",
    "TwoQPolicy",
    "ARCPolicy",
    "PrefixCostAware2QPolicy",
    "POLICY_REGISTRY",
    "make_policy",
]

# Rough per-entry metadata cost, used for reporting only (not a measurement).
_EST_BYTES_PER_ENTRY = 96


@dataclass(slots=True)
class Access:
    """Policy-facing view of one KV cache block event.

    ``token_cost`` is the estimated prefill tokens represented by the block;
    ``prefix_position`` / ``chain_length`` describe where the block sits in a
    matched prefix chain (0 = first block). ``request_id`` is used to avoid
    counting one request's decode steps as multiple independent reuses.
    """

    block_id: int
    ref_cnt: int = 0
    block_hash: bytes | None = None
    token_cost: float = 1.0
    prefix_position: int = 0
    chain_length: int = 1
    request_id: str | None = None

    def snapshot(self) -> "Access":
        return Access(
            block_id=self.block_id,
            ref_cnt=self.ref_cnt,
            block_hash=self.block_hash,
            token_cost=self.token_cost,
            prefix_position=self.prefix_position,
            chain_length=self.chain_length,
            request_id=self.request_id,
        )


def _hash_bytes(value: Any) -> bytes | None:
    if value is None:
        return None
    if isinstance(value, bytes):
        return value
    try:
        return bytes(value)
    except (TypeError, ValueError):
        return str(value).encode("utf-8", errors="replace")


def as_access(obj: Any) -> Access:
    """Normalise a real KVCacheBlock, a fake block, or an Access into Access."""
    if isinstance(obj, Access):
        return obj
    block_id = int(getattr(obj, "block_id"))
    token_cost = getattr(obj, "token_cost", None)
    if token_cost is None:
        num_tokens = getattr(obj, "block_hash_num_tokens", None)
        token_cost = float(num_tokens) if num_tokens is not None else 1.0
    return Access(
        block_id=block_id,
        ref_cnt=int(getattr(obj, "ref_cnt", 0) or 0),
        block_hash=_hash_bytes(getattr(obj, "block_hash", None)),
        token_cost=float(token_cost),
        prefix_position=int(getattr(obj, "prefix_position", 0) or 0),
        chain_length=int(getattr(obj, "chain_length", 1) or 1),
        request_id=getattr(obj, "request_id", None),
    )


class EvictionPolicy(ABC):
    """Minimal lifecycle interface shared by all policies and the simulator."""

    def __init__(self, capacity: int, **kwargs: Any) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = int(capacity)
        self.options = dict(kwargs)
        self.hits = 0
        self.duplicate_hits = 0
        self.evictions = 0
        self.admissions = 0
        self.promotions = 0
        self._clock = 0
        self._last_request: dict[int, str | None] = {}

    # -- lifecycle ---------------------------------------------------------
    def _is_duplicate(self, a: Access) -> bool:
        """One request's repeated decode-step lookup is not a new reuse.

        Only applied when the caller supplies a request_id; unit tests that
        pass request_id=None intentionally count every hit.
        """
        if a.request_id is None:
            return False
        rid = self._last_request.get(a.block_id)
        self._last_request[a.block_id] = a.request_id
        return rid == a.request_id

    def tick(self) -> None:
        self._clock += 1

    @abstractmethod
    def on_free(self, obj: Any) -> None:
        """Block became ref_cnt == 0 and cached: add as eviction candidate."""

    @abstractmethod
    def on_hit(self, obj: Any) -> None:
        """Real prefix hit; must work even while the block is pinned."""

    @abstractmethod
    def on_pin(self, obj: Any) -> None:
        """Candidate became active: remove from evictable set."""

    @abstractmethod
    def on_evict(self, obj: Any) -> None:
        """Victim was removed from the prefix cache."""

    @abstractmethod
    def evict(self, n: int = 1) -> list[int]:
        """Return up to n victim block_ids (free, cached, unpinned)."""

    @abstractmethod
    def candidates(self) -> set[int]:
        """Current evictable block_ids (for invariant checks)."""

    def is_candidate(self, block_id: int) -> bool:
        """O(1) membership query used on the allocation hot path.

        ``candidates()`` materialises the whole set and therefore costs
        O(#candidates) per call; the scheduler only ever needs membership
        ("is this free block an evictable, cached candidate?"). Policies with
        O(1) candidate structures override this; the default keeps third-party
        policies correct but slow.
        """
        return block_id in self.candidates()

    def validate(self) -> None:
        """Raise AssertionError on any policy-state invariant violation."""
        assert self.evictions >= 0
        assert self.hits >= 0
        cand = self.candidates()
        assert len(cand) <= self.capacity + 1, "candidate set exceeds capacity"

    def stats(self) -> dict[str, int | float]:
        return {
            "hits": self.hits,
            "duplicate_hits": self.duplicate_hits,
            "evictions": self.evictions,
            "admissions": self.admissions,
            "promotions": self.promotions,
            "candidates": len(self.candidates()),
            "metadata_bytes_est": len(self.candidates()) * _EST_BYTES_PER_ENTRY,
        }

    def _clear_state(self) -> None:
        """Subclasses clear their candidate / history structures here."""

    def reset(self) -> None:
        """Full reset: counters AND candidate state (prefix cache reset)."""
        self._clear_state()
        self.hits = 0
        self.duplicate_hits = 0
        self.evictions = 0
        self.admissions = 0
        self.promotions = 0
        self._clock = 0
        self._last_request.clear()


GhostKey = bytes


def _ghost_key(a: Access) -> GhostKey | None:
    """Logical content identity used by every ghost / history structure.

    ``Access.block_hash`` comes from ``KVCacheBlock.block_hash``, which vLLM
    builds with ``BlockHashWithGroupId`` (hash bytes + KV cache group suffix).
    Group identity therefore travels with the key for free: the same token
    prefix cached for a different KV cache group is a different ghost entry.
    """
    return a.block_hash


def _assert_free(a: Access) -> None:
    if a.ref_cnt != 0:
        raise AssertionError(
            f"on_free called for pinned block {a.block_id} (ref_cnt={a.ref_cnt})"
        )


class LRUPolicy(EvictionPolicy):
    """Recency baseline: O(1) hit / free / pin / victim.

    The candidate OrderedDict is ordered oldest -> newest. A hit on a pinned
    block is still recorded in ``last_seen``; this is what the native
    FreeKVCacheBlockQueue cannot express.
    """

    def __init__(self, capacity: int, **kwargs: Any) -> None:
        super().__init__(capacity, **kwargs)
        self._evictable: OrderedDict[int, Access] = OrderedDict()
        self.last_seen: dict[int, int] = {}

    def on_free(self, obj: Any) -> None:
        a = as_access(obj)
        _assert_free(a)
        self.tick()
        self.last_seen[a.block_id] = self._clock
        self._evictable.pop(a.block_id, None)
        self._evictable[a.block_id] = a.snapshot()
        self.admissions += 1

    def on_hit(self, obj: Any) -> None:
        a = as_access(obj)
        if self._is_duplicate(a):
            self.duplicate_hits += 1
            return
        self.tick()
        self.hits += 1
        self.last_seen[a.block_id] = self._clock
        if a.block_id in self._evictable:
            self._evictable.move_to_end(a.block_id)

    def on_pin(self, obj: Any) -> None:
        self._evictable.pop(as_access(obj).block_id, None)

    def on_evict(self, obj: Any) -> None:
        bid = as_access(obj).block_id
        self._evictable.pop(bid, None)
        self.last_seen.pop(bid, None)
        self._last_request.pop(bid, None)

    def evict(self, n: int = 1) -> list[int]:
        victims: list[int] = []
        for _ in range(max(0, n)):
            if not self._evictable:
                break
            bid, a = self._evictable.popitem(last=False)
            self.on_evict(a)
            self.evictions += 1
            victims.append(bid)
        return victims

    def candidates(self) -> set[int]:
        return set(self._evictable)

    def is_candidate(self, block_id: int) -> bool:
        return block_id in self._evictable

    def _clear_state(self) -> None:
        self._evictable.clear()
        self.last_seen.clear()

    def validate(self) -> None:
        super().validate()
        for bid, a in self._evictable.items():
            assert a.ref_cnt == 0, f"candidate {bid} is pinned"
            assert a.block_id == bid


class TwoQPolicy(EvictionPolicy):
    """2Q: probationary FIFO (A1in) + protected LRU (Am) + bounded ghost A1out.

    ``pinned_hot`` records hits whose promotion must survive ``on_pin``:
    either a hit while pinned (ref_cnt > 0) or a hit on a candidate that is
    about to leave the evictable set. Such a block is promoted to Am on the
    next ``on_free``, which is the semantic fix targeted by this project.
    """

    def __init__(self, capacity: int, ghost_multiplier: int = 2, **kwargs: Any) -> None:
        super().__init__(capacity, **kwargs)
        self.ghost_limit = max(8, capacity * ghost_multiplier)
        self.a1in: OrderedDict[int, Access] = OrderedDict()
        self.am: OrderedDict[int, Access] = OrderedDict()
        # Ghost history is keyed by block_hash, not block_id: the slot can be
        # repurposed for different content while the content may reappear in
        # another slot.
        self.a1out: OrderedDict[GhostKey, None] = OrderedDict()
        self.pinned_hot: set[int] = set()

    def _ghost_push(self, a: Access) -> None:
        key = _ghost_key(a)
        if key is None:
            return
        self.a1out.pop(key, None)
        self.a1out[key] = None
        while len(self.a1out) > self.ghost_limit:
            self.a1out.popitem(last=False)

    def _promote(self, a: Access, target: OrderedDict[int, Access]) -> None:
        self.a1in.pop(a.block_id, None)
        self.am.pop(a.block_id, None)
        key = _ghost_key(a)
        if key is not None:
            self.a1out.pop(key, None)
        target[a.block_id] = a.snapshot()
        self.promotions += 1

    def on_free(self, obj: Any) -> None:
        a = as_access(obj)
        _assert_free(a)
        self.tick()
        key = _ghost_key(a)
        if a.block_id in self.pinned_hot:
            self.pinned_hot.discard(a.block_id)
            self._promote(a, self.am)
        elif key is not None and key in self.a1out:
            self._promote(a, self.am)
        else:
            self.a1in.pop(a.block_id, None)
            self.a1in[a.block_id] = a.snapshot()
            self.admissions += 1

    def on_hit(self, obj: Any) -> None:
        a = as_access(obj)
        if self._is_duplicate(a):
            self.duplicate_hits += 1
            return
        self.tick()
        self.hits += 1
        if a.block_id in self.a1in:
            self._promote(a, self.am)
            self.pinned_hot.add(a.block_id)
        elif a.block_id in self.am:
            self.am.move_to_end(a.block_id)
            self.am[a.block_id] = a.snapshot()
            self.pinned_hot.add(a.block_id)
        else:
            # Pinned or already evicted: the hit still counts.
            self.pinned_hot.add(a.block_id)
            key = _ghost_key(a)
            if key is not None:
                self.a1out.pop(key, None)

    def on_pin(self, obj: Any) -> None:
        bid = as_access(obj).block_id
        self.a1in.pop(bid, None)
        self.am.pop(bid, None)

    def on_evict(self, obj: Any) -> None:
        bid = as_access(obj).block_id
        self.a1in.pop(bid, None)
        self.am.pop(bid, None)
        self.pinned_hot.discard(bid)
        self._last_request.pop(bid, None)

    def evict(self, n: int = 1) -> list[int]:
        victims: list[int] = []
        for _ in range(max(0, n)):
            if self.a1in:
                bid, a = self.a1in.popitem(last=False)
                self._ghost_push(a)
            elif self.am:
                bid, a = self.am.popitem(last=False)
            else:
                break
            self.on_evict(a)
            self.evictions += 1
            victims.append(bid)
        return victims

    def candidates(self) -> set[int]:
        return set(self.a1in) | set(self.am)

    def is_candidate(self, block_id: int) -> bool:
        return block_id in self.a1in or block_id in self.am

    def _clear_state(self) -> None:
        self.a1in.clear()
        self.am.clear()
        self.a1out.clear()
        self.pinned_hot.clear()

    def validate(self) -> None:
        super().validate()
        assert not (set(self.a1in) & set(self.am)), "block in both 2Q queues"
        assert len(self.a1out) <= self.ghost_limit, "ghost history unbounded"
        for q in (self.a1in, self.am):
            for bid, a in q.items():
                assert a.block_id == bid and a.ref_cnt == 0


class ARCPolicy(EvictionPolicy):
    """ARC adaptation: T1 recency / T2 frequency with B1/B2 ghost histories.

    Adapted to the block lifecycle: ``on_free`` plays the role of a cache
    insertion, ``on_hit`` the role of a request hit. Pinned hits feed T2 so a
    heavily shared prefix is not discarded as merely recent.
    """

    def __init__(self, capacity: int, **kwargs: Any) -> None:
        super().__init__(capacity, **kwargs)
        self.t1: OrderedDict[int, Access] = OrderedDict()
        self.t2: OrderedDict[int, Access] = OrderedDict()
        self.b1: OrderedDict[GhostKey, None] = OrderedDict()
        self.b2: OrderedDict[GhostKey, None] = OrderedDict()
        self.p = 0
        self.pinned_hot: set[int] = set()
        # Last block re-admitted from B2; carries ARC's "c in B2" boundary
        # signal to evict(), which runs separately from the admission. This is
        # a residency marker for a physical slot, so it stays a block_id.
        self._last_b2_admit: int | None = None

    def _ghost_push(self, ghost: OrderedDict[GhostKey, None], a: Access) -> None:
        # B1/B2 are content histories, keyed by block_hash: a ghost hit must
        # survive the slot being repurposed and must still fire if the same
        # content comes back in a different slot.
        key = _ghost_key(a)
        if key is None:
            return
        ghost.pop(key, None)
        ghost[key] = None
        while len(ghost) > self.capacity:
            ghost.popitem(last=False)

    def _adjust_p(self, in_b1: bool) -> None:
        if in_b1:
            delta = max(1, len(self.b2) // max(1, len(self.b1)))
            self.p = min(self.capacity, self.p + delta)
        else:
            delta = max(1, len(self.b1) // max(1, len(self.b2)))
            self.p = max(0, self.p - delta)

    def _insert(self, a: Access, target: OrderedDict[int, Access]) -> None:
        self.t1.pop(a.block_id, None)
        self.t2.pop(a.block_id, None)
        key = _ghost_key(a)
        if key is not None:
            self.b1.pop(key, None)
            self.b2.pop(key, None)
        target[a.block_id] = a.snapshot()
        self.admissions += 1

    def on_free(self, obj: Any) -> None:
        a = as_access(obj)
        _assert_free(a)
        self.tick()
        key = _ghost_key(a)
        if a.block_id in self.pinned_hot:
            self.pinned_hot.discard(a.block_id)
            self._insert(a, self.t2)
        elif key is not None and key in self.b1:
            self._adjust_p(in_b1=True)
            self._insert(a, self.t2)
            self._last_b2_admit = None
        elif key is not None and key in self.b2:
            self._adjust_p(in_b1=False)
            self._insert(a, self.t2)
            self._last_b2_admit = a.block_id
        else:
            self._insert(a, self.t1)
            self._last_b2_admit = None

    def on_hit(self, obj: Any) -> None:
        a = as_access(obj)
        if self._is_duplicate(a):
            self.duplicate_hits += 1
            return
        self.tick()
        self.hits += 1
        bid = a.block_id
        key = _ghost_key(a)
        if bid in self.t1:
            self.t1.pop(bid)
            self.t2[bid] = a.snapshot()
            self.promotions += 1
            self.pinned_hot.add(bid)
        elif bid in self.t2:
            self.t2.move_to_end(bid)
            self.t2[bid] = a.snapshot()
            self.pinned_hot.add(bid)
        elif key is not None and (key in self.b1 or key in self.b2):
            in_b1 = key in self.b1
            self._adjust_p(in_b1=in_b1)
            self.b1.pop(key, None)
            self.b2.pop(key, None)
            # Ghost hits adapt p only; on_free is the sole admission point.
            # The boundary marker is cleared because a content hit says
            # nothing about this physical slot's residency in T2.
            self.pinned_hot.add(bid)
            self._last_b2_admit = None
        else:
            # Pinned hit: frequency signal preserved for the next free.
            self.pinned_hot.add(bid)

    def on_pin(self, obj: Any) -> None:
        bid = as_access(obj).block_id
        self.t1.pop(bid, None)
        self.t2.pop(bid, None)
        if bid == self._last_b2_admit:
            self._last_b2_admit = None

    def on_evict(self, obj: Any) -> None:
        bid = as_access(obj).block_id
        self.t1.pop(bid, None)
        self.t2.pop(bid, None)
        self.pinned_hot.discard(bid)
        if bid == self._last_b2_admit:
            self._last_b2_admit = None
        self._last_request.pop(bid, None)

    def evict(self, n: int = 1) -> list[int]:
        victims: list[int] = []
        for _ in range(max(0, n)):
            # Classic ARC rule: replace from T1 when it exceeds p, or at the
            # boundary when the B2-reinserted block is resident in T2.
            boundary = (self._last_b2_admit in self.t2
                        and len(self.t1) == self.p)
            if self.t1 and (len(self.t1) > self.p or boundary):
                bid, a = self.t1.popitem(last=False)
                self._ghost_push(self.b1, a)
            elif self.t2:
                bid, a = self.t2.popitem(last=False)
                self._ghost_push(self.b2, a)
            elif self.t1:
                bid, a = self.t1.popitem(last=False)
                self._ghost_push(self.b1, a)
            else:
                break
            self.on_evict(a)
            self.evictions += 1
            victims.append(bid)
        return victims

    def candidates(self) -> set[int]:
        return set(self.t1) | set(self.t2)

    def is_candidate(self, block_id: int) -> bool:
        return block_id in self.t1 or block_id in self.t2

    def _clear_state(self) -> None:
        self.t1.clear()
        self.t2.clear()
        self.b1.clear()
        self.b2.clear()
        self.pinned_hot.clear()
        self.p = 0
        self._last_b2_admit = None

    def validate(self) -> None:
        super().validate()
        assert not (set(self.t1) & set(self.t2)), "ARC T1/T2 overlap"
        assert not (set(self.b1) & set(self.b2)), "ARC ghosts overlap"
        assert not (self.candidates() & (set(self.b1) | set(self.b2)))
        assert (self._last_b2_admit is None
                or self._last_b2_admit in self.t2), "stale ARC B2 boundary"
        assert len(self.b1) <= self.capacity and len(self.b2) <= self.capacity
        assert 0 <= self.p <= self.capacity


class PrefixCostAware2QPolicy(EvictionPolicy):
    """Working-name policy: PrefixCostAware-2Q.

    Differentiator vs. plain 2Q: victim priority inside the protected tier is
    an *estimated prefill saving*, not pure recency::

        score = token_cost * (1 + alpha * chain_bonus) * (1 + reuse_count)
        chain_bonus = (chain_length - prefix_position) / chain_length

    A block near the head of a long shared chain is worth more because losing
    it shortens every future hit on that chain. Scores decay lazily at victim
    selection time so no per-block traversal is needed on the hot path.

    Complexity (measured structurally, not a benchmark claim):
    * admissions / hits / pins: amortized O(1)
    * protected-tier victim selection: O(|Am|) re-score at the current clock
      plus O(log N) heap operations; no scan on the hit/free/pin path

    This is an *algorithm design*, not a claim of end-to-end speedup.
    """

    def __init__(
        self,
        capacity: int,
        alpha: float = 0.6,
        decay: float = 0.02,
        ghost_multiplier: int = 2,
        **kwargs: Any,
    ) -> None:
        super().__init__(capacity, **kwargs)
        if not 0.0 <= alpha <= 2.0:
            raise ValueError("alpha must be in [0, 2]")
        if not 0.0 <= decay < 1.0:
            raise ValueError("decay must be in [0, 1)")
        self.alpha = float(alpha)
        self.decay = float(decay)
        self.ghost_limit = max(8, capacity * ghost_multiplier)
        self.a1in: OrderedDict[int, Access] = OrderedDict()
        self.am: OrderedDict[int, Access] = OrderedDict()
        self.a1out: OrderedDict[GhostKey, None] = OrderedDict()
        self.pinned_hot: set[int] = set()
        self.reuse: dict[int, int] = {}
        self.last_access: dict[int, int] = {}
        self.version: dict[int, int] = {}
        self._heap: list[tuple[float, int, int]] = []

    # -- scoring -----------------------------------------------------------
    def _base_score(self, a: Access) -> float:
        chain_bonus = (a.chain_length - a.prefix_position) / max(1, a.chain_length)
        chain_bonus = min(1.0, max(0.0, chain_bonus))
        reuse = self.reuse.get(a.block_id, 0)
        return max(0.0, a.token_cost) * (1.0 + self.alpha * chain_bonus) * (1 + reuse)

    def _decayed(self, bid: int, score: float, now: int | None = None) -> float:
        now = self._clock if now is None else now
        age = max(0, now - self.last_access.get(bid, now))
        return score * ((1.0 - self.decay) ** age)

    def _heap_push(self, a: Access) -> None:
        # Keep the lazy-deletion tail bounded even when protected-tier victims
        # are rare (otherwise a long run of hits could grow the heap).
        if len(self._heap) > 4 * max(1, len(self.am)) + 64:
            self._compact_heap()
        ver = self.version.get(a.block_id, 0) + 1
        self.version[a.block_id] = ver
        heapq.heappush(self._heap, (self._decayed(a.block_id, self._base_score(a)),
                                    a.block_id, ver))

    def _ghost_push(self, a: Access) -> None:
        # Ghost history is keyed by block_hash, not block_id.
        key = _ghost_key(a)
        if key is None:
            return
        self.a1out.pop(key, None)
        self.a1out[key] = None
        while len(self.a1out) > self.ghost_limit:
            self.a1out.popitem(last=False)

    def _insert_am(self, a: Access) -> None:
        self.a1in.pop(a.block_id, None)
        self.am.pop(a.block_id, None)
        key = _ghost_key(a)
        if key is not None:
            self.a1out.pop(key, None)
        snap = a.snapshot()
        self.am[a.block_id] = snap
        self.last_access[a.block_id] = self._clock
        self._heap_push(snap)
        self.promotions += 1

    def _compact_heap(self) -> None:
        if len(self._heap) <= 4 * max(1, len(self.am)) + 64:
            return
        self._heap = [
            entry for entry in self._heap
            if entry[1] in self.am and entry[2] == self.version.get(entry[1])
        ]
        heapq.heapify(self._heap)

    def _am_victim(self) -> int | None:
        if not self.am:
            return None
        # Heap keys are written when a block is admitted or hit, when its age
        # is zero. Decay keeps lowering the score afterwards, so re-score all
        # live protected blocks at the current clock before picking a victim.
        self._heap = [
            (self._decayed(bid, self._base_score(a)), bid, self.version.get(bid, 0))
            for bid, a in self.am.items()
        ]
        heapq.heapify(self._heap)
        while self._heap:
            _, bid, ver = heapq.heappop(self._heap)
            if bid in self.am and ver == self.version.get(bid):
                return bid
        return next(iter(self.am))

    # -- lifecycle ---------------------------------------------------------
    def on_free(self, obj: Any) -> None:
        a = as_access(obj)
        _assert_free(a)
        self.tick()
        bid = a.block_id
        key = _ghost_key(a)
        self.reuse.setdefault(bid, 0)
        if bid in self.pinned_hot:
            self.pinned_hot.discard(bid)
            self._insert_am(a)
        elif key is not None and key in self.a1out:
            self.a1out.pop(key)
            self._insert_am(a)
        else:
            snap = a.snapshot()
            self.a1in.pop(bid, None)
            self.a1in[bid] = snap
            self.last_access[bid] = self._clock
            self.version[bid] = self.version.get(bid, 0) + 1
            self.admissions += 1

    def on_hit(self, obj: Any) -> None:
        a = as_access(obj)
        if self._is_duplicate(a):
            self.duplicate_hits += 1
            return
        self.tick()
        self.hits += 1
        bid = a.block_id
        self.reuse[bid] = self.reuse.get(bid, 0) + 1
        self.last_access[bid] = self._clock
        if bid in self.a1in:
            self._insert_am(a)
            self.pinned_hot.add(bid)
        elif bid in self.am:
            self.am[bid] = a.snapshot()
            self._heap_push(a)
            self.pinned_hot.add(bid)
        else:
            # Pinned or evicted. Record the signal; promotion happens on free.
            self.pinned_hot.add(bid)
            key = _ghost_key(a)
            if key is not None:
                self.a1out.pop(key, None)

    def on_pin(self, obj: Any) -> None:
        bid = as_access(obj).block_id
        self.a1in.pop(bid, None)
        self.am.pop(bid, None)
        self.version[bid] = self.version.get(bid, 0) + 1

    def on_evict(self, obj: Any) -> None:
        bid = as_access(obj).block_id
        self.a1in.pop(bid, None)
        self.am.pop(bid, None)
        self.version[bid] = self.version.get(bid, 0) + 1
        self.reuse.pop(bid, None)
        self.last_access.pop(bid, None)
        self.pinned_hot.discard(bid)
        self._last_request.pop(bid, None)

    def evict(self, n: int = 1) -> list[int]:
        victims: list[int] = []
        if len(self._heap) > 4 * max(1, len(self.am)) + 64:
            self._compact_heap()
        for _ in range(max(0, n)):
            if self.a1in:
                bid, a = self.a1in.popitem(last=False)
                self._ghost_push(a)
            elif self.am:
                bid = self._am_victim()
                if bid is None:
                    break
                a = self.am.pop(bid)
            else:
                break
            self.on_evict(a)
            self.evictions += 1
            victims.append(bid)
        return victims

    def candidates(self) -> set[int]:
        return set(self.a1in) | set(self.am)

    def is_candidate(self, block_id: int) -> bool:
        return block_id in self.a1in or block_id in self.am

    def _clear_state(self) -> None:
        self.a1in.clear()
        self.am.clear()
        self.a1out.clear()
        self.pinned_hot.clear()
        self.reuse.clear()
        self.last_access.clear()
        self.version.clear()
        self._heap.clear()

    def validate(self) -> None:
        super().validate()
        assert not (set(self.a1in) & set(self.am)), "PC2Q tiers overlap"
        assert len(self.a1out) <= self.ghost_limit, "PC2Q ghost unbounded"
        for q in (self.a1in, self.am):
            for bid, a in q.items():
                assert a.ref_cnt == 0 and a.block_id == bid
        # Lazy deletion means stale heap entries are expected. The real
        # invariant is: every protected block has one current heap entry and
        # the stale tail stays bounded (compacted on victim selection).
        for bid in self.am:
            assert any(
                hb == bid and hv == self.version.get(bid)
                for _, hb, hv in self._heap
            ), f"missing current heap entry for protected block {bid}"
        assert len(self._heap) <= 4 * max(1, len(self.am)) + 64, "heap not compacted"

    def stats(self) -> dict[str, int | float]:
        s = super().stats()
        s.update({
            "protected": len(self.am),
            "probationary": len(self.a1in),
            "ghost": len(self.a1out),
            "heap_entries": len(self._heap),
            "pinned_hot": len(self.pinned_hot),
        })
        return s


POLICY_REGISTRY = {
    "lru": LRUPolicy,
    "2q": TwoQPolicy,
    "arc": ARCPolicy,
    "prefix_cost_2q": PrefixCostAware2QPolicy,
    "pc2q": PrefixCostAware2QPolicy,
}


def make_policy(name: str, capacity: int, **kwargs: Any) -> EvictionPolicy:
    key = name.lower().strip()
    if key not in POLICY_REGISTRY:
        raise ValueError(
            f"unknown policy {name!r}; available: {sorted(POLICY_REGISTRY)}"
        )
    return POLICY_REGISTRY[key](capacity, **kwargs)  # type: ignore[call-arg]
