"""Deterministic CPU trace simulator for GPU prefix-cache eviction policies.

STATUS: IMPLEMENTED. It models the block-level lifecycle of vLLM V1
BlockPool (hit / pin / free / evict) without torch. It is a *model*, not a
measurement of the real vLLM runtime: it is used to compare policy logic and
to select candidates for the GPU experiment.
"""

from __future__ import annotations

import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Any, Sequence

from kv_cache_opt.policies import Access, make_policy


@dataclass(slots=True)
class SimBlock:
    block_id: int
    ref_cnt: int = 0
    block_hash: bytes | None = None
    token_cost: float = 1.0
    prefix_position: int = 0
    chain_length: int = 1
    in_free: bool = True

    def access(self, request_id: str | None = None) -> Access:
        return Access(
            block_id=self.block_id,
            ref_cnt=self.ref_cnt,
            block_hash=self.block_hash,
            token_cost=self.token_cost,
            prefix_position=self.prefix_position,
            chain_length=self.chain_length,
            request_id=request_id,
        )


@dataclass
class BlockKey:
    """One prefix block of a request."""

    parent: bytes
    token_cost: float = 16.0
    prefix_position: int = 0
    chain_length: int = 1


@dataclass
class RequestSpec:
    request_id: str
    blocks: tuple[BlockKey, ...]
    label: str = ""


@dataclass
class Request:
    spec: RequestSpec
    held: list[SimBlock] = field(default_factory=list)


class SimPool:
    """Block-capacity model with native-LRU and pluggable-policy modes."""

    def __init__(
        self,
        capacity: int,
        policy: str = "lru",
        policy_kwargs: dict[str, Any] | None = None,
    ) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.blocks = [SimBlock(i) for i in range(capacity)]
        self.free_queue: OrderedDict[int, None] = OrderedDict(
            (i, None) for i in range(capacity)
        )
        self.cache: dict[bytes, int] = {}
        self.native = policy == "native_lru"
        self.policy = None if self.native else make_policy(
            policy, capacity, **(policy_kwargs or {})
        )
        self.policy_name = policy
        self._timing = {"hit_ns": 0, "free_ns": 0, "victim_ns": 0,
                        "hit_events": 0, "free_events": 0, "victim_events": 0}
        self.block_hits = 0
        self.token_hits = 0.0
        self.blocks_requested = 0
        self.recomputed_tokens = 0.0
        self.evictions = 0
        self.cached_hits_while_pinned = 0
        self.invariant_errors: list[str] = []

    # -- internals ---------------------------------------------------------
    def _detach(self, block: SimBlock) -> None:
        if block.block_hash is not None:
            self.cache.pop(block.block_hash, None)
            block.block_hash = None
        if block.in_free:
            self.free_queue.pop(block.block_id, None)
            block.in_free = False

    def _take_victim(self, request_id: str | None = None) -> SimBlock:
        """Pick a block to reuse. Repurposing a cached block IS an eviction.

        With a policy, the victim comes from ``policy.evict``; otherwise it
        comes from the head of the native LRU free queue.
        """
        t0 = time.perf_counter_ns()
        policy_handled = False
        head_bid = next(iter(self.free_queue))
        head_uncached = self.blocks[head_bid].block_hash is None
        if self.policy is None or head_uncached:
            # vLLM prepends never-cached blocks: they are reused first and
            # must not be overridden by an eviction policy.
            bid, _ = self.free_queue.popitem(last=False)
        else:
            victims = self.policy.evict(1)
            if victims and victims[0] in self.free_queue:
                bid = victims[0]
                del self.free_queue[bid]
                policy_handled = True  # evict() already called on_evict
            else:
                if victims:
                    self.invariant_errors.append(
                        f"policy returned non-free victim {victims[0]}"
                    )
                bid, _ = self.free_queue.popitem(last=False)
        self._timing["victim_ns"] += time.perf_counter_ns() - t0
        self._timing["victim_events"] += 1
        block = self.blocks[bid]
        if block.block_hash is not None:
            if self.policy is not None and not policy_handled:
                # Native-order fallback still discards cached content.
                self.policy.on_evict(block.access(request_id))
            self.cache.pop(block.block_hash, None)
            block.block_hash = None
            self.evictions += 1
        block.in_free = False
        return block

    def _hit(self, block: SimBlock, rid: str) -> None:
        t0 = time.perf_counter_ns()
        was_pinned = block.ref_cnt > 0
        if self.policy is not None:
            self.policy.on_hit(block.access(rid))
            if not was_pinned:
                self.policy.on_pin(block.access(rid))
        if was_pinned:
            self.cached_hits_while_pinned += 1
        else:
            self.free_queue.pop(block.block_id, None)
            block.in_free = False
        block.ref_cnt += 1
        self.block_hits += 1
        self.token_hits += block.token_cost
        self._timing["hit_ns"] += time.perf_counter_ns() - t0
        self._timing["hit_events"] += 1

    # -- public lifecycle --------------------------------------------------
    def allocate(self, spec: RequestSpec) -> Request:
        req = Request(spec=spec)
        for key in spec.blocks:
            self.blocks_requested += 1
            bid = self.cache.get(key.parent)
            block = self.blocks[bid] if bid is not None else None
            if (block is not None and block.block_hash == key.parent
                    and block.ref_cnt >= 0):
                self._hit(block, spec.request_id)
            else:
                # BlockPool.get_new_blocks: reuse from the free pool, which
                # evicts the cached prefix if this block had a hash.
                block = self._take_victim(spec.request_id)
                block.block_hash = key.parent
                block.token_cost = key.token_cost
                block.prefix_position = key.prefix_position
                block.chain_length = key.chain_length
                block.ref_cnt = 1
                self.cache[key.parent] = block.block_id
                self.recomputed_tokens += key.token_cost
            req.held.append(block)
        return req

    def free(self, req: Request) -> None:
        for block in reversed(req.held):
            t0 = time.perf_counter_ns()
            block.ref_cnt -= 1
            if block.ref_cnt < 0:
                self.invariant_errors.append(
                    f"negative ref_cnt on block {block.block_id}"
                )
            if block.ref_cnt == 0:
                block.in_free = True
                self.free_queue[block.block_id] = None
                if self.policy is not None and block.block_hash is not None:
                    self.policy.on_free(block.access(req.spec.request_id))
            self._timing["free_ns"] += time.perf_counter_ns() - t0
            self._timing["free_events"] += 1
        req.held.clear()

    # -- reporting ---------------------------------------------------------
    @property
    def free_blocks(self) -> int:
        return len(self.free_queue)

    def validate(self) -> None:
        if len(self.free_queue) != sum(1 for b in self.blocks if b.in_free):
            self.invariant_errors.append("free queue size mismatch")
        if self.policy is not None:
            cand = self.policy.candidates()
            expected = {
                b.block_id for b in self.blocks
                if b.in_free and b.block_hash is not None
            }
            if cand != expected:
                self.invariant_errors.append(
                    f"policy/free-queue drift: policy-only={sorted(cand - expected)}, "
                    f"queue-only={sorted(expected - cand)}"
                )
            self.policy.validate()
        if any(b.ref_cnt < 0 for b in self.blocks):
            self.invariant_errors.append("negative ref_cnt")
        if len(self.cache) > self.capacity:
            self.invariant_errors.append("cache map too large")

    def metrics(self) -> dict[str, Any]:
        t = self._timing
        hits = max(1, t["hit_events"])
        frees = max(1, t["free_events"])
        victims = max(1, t["victim_events"])
        m: dict[str, Any] = {
            "policy": self.policy_name,
            "capacity": self.capacity,
            "blocks_requested": self.blocks_requested,
            "block_hits": self.block_hits,
            "block_hit_rate": self.block_hits / max(1, self.blocks_requested),
            "token_hits": self.token_hits,
            "token_hit_rate": self.token_hits / max(1.0, self.token_hits + self.recomputed_tokens),
            "recomputed_tokens": self.recomputed_tokens,
            "evictions": self.evictions,
            "pinned_hits": self.cached_hits_while_pinned,
            "policy_hit_us": t["hit_ns"] / hits / 1000.0,
            "policy_free_us": t["free_ns"] / frees / 1000.0,
            "victim_select_us": t["victim_ns"] / victims / 1000.0,
            "invariant_errors": len(self.invariant_errors),
        }
        if self.policy is not None:
            for k, v in self.policy.stats().items():
                m[f"policy_{k}"] = v
        return m


def run_trace(
    pool: SimPool,
    specs: Sequence[RequestSpec],
    max_active: int = 4,
    validate_every: int = 25,
) -> dict[str, Any]:
    """Run a trace with bounded request concurrency and periodic validation."""
    active: deque[Request] = deque()
    for idx, spec in enumerate(specs):
        # Scheduler-style admission: bound concurrency AND make sure enough
        # blocks exist before starting a request (vLLM never over-commits).
        while active and (
            len(active) >= max_active or pool.free_blocks < len(spec.blocks)
        ):
            pool.free(active.popleft())
        if pool.free_blocks < len(spec.blocks):
            raise ValueError(
                f"capacity {pool.capacity} too small for request with "
                f"{len(spec.blocks)} blocks"
            )
        active.append(pool.allocate(spec))
        if validate_every and idx % validate_every == 0:
            pool.validate()
    for req in active:
        pool.free(req)
    pool.validate()
    return pool.metrics()
