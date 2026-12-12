"""CPU-only correctness tests for the pluggable eviction policies.

No torch / vllm._C import: the policy module is loaded by path from
vllm/v1/core/eviction_policy.py via kv_cache_opt.policies.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Any

import pytest

from kv_cache_opt.policies import (
    ARCPolicy,
    LRUPolicy,
    PrefixCostAware2QPolicy,
    TwoQPolicy,
    make_policy,
)


@dataclass
class FakeBlock:
    block_id: int
    ref_cnt: int = 0
    block_hash: bytes | None = None
    token_cost: float = 1.0
    prefix_position: int = 0
    chain_length: int = 1
    request_id: str | None = None


def freed(bid: int, **kw: Any) -> FakeBlock:
    return FakeBlock(bid, ref_cnt=0, **kw)


def pinned(bid: int, **kw: Any) -> FakeBlock:
    return FakeBlock(bid, ref_cnt=1, **kw)


def h(name: str | int, group: int = 0) -> bytes:
    """Stand-in for ``BlockHashWithGroupId``: digest + 4-byte group suffix."""
    return hashlib.sha256(str(name).encode()).digest() + group.to_bytes(4, "big")


def cached(bid: int, **kw: Any) -> FakeBlock:
    """A cached block: vLLM only calls ``on_free`` for blocks holding a hash."""
    kw.setdefault("block_hash", h(bid))
    return freed(bid, **kw)


# --------------------------------------------------------------------------
# 1. Basic LRU semantics
# --------------------------------------------------------------------------
def test_lru_basic_recency_order():
    p = LRUPolicy(capacity=4)
    for bid in (1, 2, 3):
        p.on_free(freed(bid))
    p.on_hit(freed(2))  # block 2 is in candidate set
    assert p.evict() == [1]
    assert p.evict() == [3]
    assert p.evict() == [2]
    assert p.evict() == []
    p.validate()


def test_lru_default_matches_original_free_queue_order():
    """When no extra hits occur, FIFO of on_free equals native LRU queue."""
    native_order = [1, 2, 3, 4]
    p = LRUPolicy(capacity=4)
    for bid in native_order:
        p.on_free(freed(bid))
    assert p.evict(4) == native_order


# --------------------------------------------------------------------------
# 2. 2Q admission and promotion
# --------------------------------------------------------------------------
def test_2q_new_block_stays_probationary_until_second_distinct_hit():
    p = TwoQPolicy(capacity=4)
    p.on_free(freed(1))
    assert 1 in p.a1in and 1 not in p.am
    p.on_hit(freed(1, request_id="r1"))
    assert 1 in p.am, "first distinct hit should promote probationary block"
    assert p.promotions >= 1


def test_2q_scan_does_not_evict_protected_prefix():
    p = TwoQPolicy(capacity=8)
    p.on_free(freed(1, token_cost=64))
    p.on_hit(freed(1, request_id="shared-a"))
    p.on_hit(freed(1, request_id="shared-b"))
    assert 1 in p.am
    for bid in range(100, 120):
        p.on_free(freed(bid))
    victims = p.evict(19)
    assert 1 not in victims, "one-shot scan must not displace protected prefix"
    p.validate()


# --------------------------------------------------------------------------
# 3. THE CORRECTNESS FIX: hit on a pinned (ref_cnt > 0) shared block
# --------------------------------------------------------------------------
@pytest.mark.parametrize("policy_cls", [LRUPolicy, TwoQPolicy, ARCPolicy,
                                        PrefixCostAware2QPolicy])
def test_pinned_shared_hit_updates_heat(policy_cls):
    p = policy_cls(capacity=4)
    block = pinned(7)
    p.on_hit(block)  # B hits while A holds the block
    assert p.hits == 1
    if policy_cls is LRUPolicy:
        assert p.last_seen[7] == 1
    else:
        assert 7 in p.pinned_hot, "pinned hit must be remembered for promotion"
        p.on_free(freed(7))
        if policy_cls is ARCPolicy:
            assert 7 in p.t2, "shared prefix should enter frequency tier"
        else:
            assert 7 in p.am, "shared prefix should enter protected tier"


@pytest.mark.parametrize("policy_cls", [TwoQPolicy, ARCPolicy,
                                        PrefixCostAware2QPolicy])
def test_pinned_hit_is_not_double_counted_within_same_request(policy_cls):
    p = policy_cls(capacity=4)
    p.on_hit(pinned(7, request_id="req-1"))
    p.on_hit(pinned(7, request_id="req-1"))
    p.on_hit(pinned(7, request_id="req-2"))
    assert p.hits == 2
    assert p.duplicate_hits == 1


# --------------------------------------------------------------------------
# 4. Two-request release order: candidate entered exactly once
# --------------------------------------------------------------------------
@pytest.mark.parametrize("release_order", [("A", "B"), ("B", "A")])
@pytest.mark.parametrize("policy_cls", [LRUPolicy, TwoQPolicy, ARCPolicy,
                                        PrefixCostAware2QPolicy])
def test_shared_block_enters_candidate_once(policy_cls, release_order):
    p = policy_cls(capacity=4)
    block = pinned(9)  # A holds it, ref_cnt == 1, not in any candidate queue
    p.on_hit(pinned(9, request_id="B"))  # B hits shared prefix, ref_cnt -> 2
    block.ref_cnt = 2
    assert 9 not in p.candidates()

    # A and B each hold exactly one reference: 2 -> 1 -> 0,
    # regardless of which request releases first.
    for who in release_order:
        block.ref_cnt -= 1
        if block.ref_cnt == 0:
            p.on_free(freed(9))
    assert block.ref_cnt == 0
    assert 9 in p.candidates()
    assert sum(1 for bid in p.candidates() if bid == 9) == 1
    # A pinned hit promotes on free in tiered policies; either path must
    # insert the block into exactly one candidate structure.
    assert p.stats()["admissions"] + p.stats()["promotions"] == 1
    p.validate()


# --------------------------------------------------------------------------
# 5. Randomized invariants: no duplicate / lost / pinned candidates
# --------------------------------------------------------------------------
@pytest.mark.parametrize("policy_cls", [LRUPolicy, TwoQPolicy, ARCPolicy,
                                        PrefixCostAware2QPolicy])
def test_random_operation_sequence_invariants(policy_cls):
    rng = random.Random(20261212)
    p = policy_cls(capacity=12)
    active: set[int] = set()
    candidates: set[int] = set()
    for _ in range(2000):
        op = rng.choice(["free", "hit", "pin", "evict"])
        bid = rng.randrange(30)
        if op == "free" and bid not in active and bid not in candidates:
            p.on_free(freed(bid, request_id=None,
                            token_cost=float(rng.randint(1, 16)),
                            prefix_position=rng.randint(0, 5),
                            chain_length=6))
            candidates.add(bid)
        elif op == "hit" and bid in active:
            p.on_hit(pinned(bid, request_id=f"r{rng.randrange(5)}"))
        elif op == "pin" and bid in candidates:
            p.on_pin(freed(bid))
            candidates.remove(bid)
            active.add(bid)
        elif op == "evict":
            victims = p.evict(rng.randint(1, 3))
            assert len(victims) == len(set(victims)), "duplicate victim"
            for v in victims:
                assert v in candidates, f"victim {v} was not a candidate"
                candidates.discard(v)
        p.validate()
        assert p.candidates() == candidates, (
            f"{policy_cls.__name__} state drift: {p.candidates() ^ candidates}"
        )


# --------------------------------------------------------------------------
# 6. ARC ghost hit adapts the recency/frequency parameter
# --------------------------------------------------------------------------
def test_arc_ghost_hit_adjusts_p_and_promotes():
    p = ARCPolicy(capacity=4)
    for bid in range(1, 5):
        p.on_free(cached(bid))
    p.evict(1)  # bid 1 -> B1
    assert h(1) in p.b1, "ghost history is keyed by content hash"
    before = p.p
    p.on_free(cached(1))
    assert p.p >= before
    assert 1 in p.t2
    p.validate()


def test_arc_ghost_bounded():
    p = ARCPolicy(capacity=3)
    for round_ in range(20):
        for bid in range(round_ * 10, round_ * 10 + 3):
            p.on_free(cached(bid))
        p.evict(3)
    p.validate()
    assert len(p.b1) <= 3 and len(p.b2) <= 3


# --------------------------------------------------------------------------
# 7. PrefixCostAware-2Q specific behaviour
# --------------------------------------------------------------------------
def test_pc2q_prefix_head_is_more_valuable_than_tail():
    p = PrefixCostAware2QPolicy(capacity=4)
    for bid, pos in ((10, 9), (11, 0)):
        p.on_free(freed(bid, token_cost=8, prefix_position=pos, chain_length=10))
        p.on_hit(freed(bid, request_id=f"r{bid}", token_cost=8,
                       prefix_position=pos, chain_length=10))
    assert 10 in p.am and 11 in p.am
    victims = p.evict(1)
    assert victims == [10], "tail block (low chain value) should be evicted first"


def test_pc2q_token_cost_drives_victim_choice():
    p = PrefixCostAware2QPolicy(capacity=4, alpha=0.0)
    for bid, cost in ((20, 1.0), (21, 50.0)):
        p.on_free(freed(bid, token_cost=cost))
        p.on_hit(freed(bid, request_id=f"r{bid}", token_cost=cost))
    assert p.evict(1) == [20]


def test_pc2q_heap_stale_entries_are_ignored():
    p = PrefixCostAware2QPolicy(capacity=6)
    for bid in range(6):
        p.on_free(freed(bid, token_cost=bid + 1))
        p.on_hit(freed(bid, request_id=f"r{bid}", token_cost=bid + 1))
    p.on_pin(freed(2))  # invalidate via version bump
    victims = p.evict(6)
    assert 2 not in victims
    assert len(victims) == 5
    p.validate()


def test_pc2q_scan_resistance():
    p = PrefixCostAware2QPolicy(capacity=16)
    for i in range(4):
        p.on_free(freed(i, token_cost=32, prefix_position=0, chain_length=8))
        p.on_hit(freed(i, request_id=f"hot-{i}", token_cost=32,
                       prefix_position=0, chain_length=8))
    for bid in range(100, 130):
        p.on_free(freed(bid, token_cost=4))
    victims = p.evict(26)
    assert not ({0, 1, 2, 3} & set(victims))
    p.validate()


# --------------------------------------------------------------------------
# 8. Factory / validation
# --------------------------------------------------------------------------
def test_factory_and_invalid_names():
    for name in ("lru", "2q", "ARC", "prefix_cost_2q", "pc2q"):
        p = make_policy(name, capacity=4)
        p.on_free(freed(1))
        assert 1 in p.candidates()
    with pytest.raises(ValueError):
        make_policy("mru", capacity=4)


def test_on_free_rejects_pinned_block():
    p = LRUPolicy(capacity=2)
    with pytest.raises(AssertionError):
        p.on_free(pinned(3))


# --------------------------------------------------------------------------
# 9. Regressions: candidate hit -> pin -> free, decayed victims, ARC boundary
# --------------------------------------------------------------------------
@pytest.mark.parametrize("policy_cls", [TwoQPolicy, ARCPolicy,
                                        PrefixCostAware2QPolicy])
def test_candidate_hit_keeps_heat_across_pin_and_free(policy_cls):
    """A hit on a free candidate must survive on_pin and the next on_free."""
    p = policy_cls(capacity=4)
    protected = "t2" if policy_cls is ARCPolicy else "am"
    p.on_free(freed(1))
    assert 1 not in getattr(p, protected)
    p.on_hit(freed(1, request_id="r1"))
    assert 1 in getattr(p, protected)
    p.on_pin(freed(1))
    assert 1 not in p.candidates()
    p.on_free(freed(1))
    assert 1 in getattr(p, protected), "pin/free must not discard hit heat"
    if policy_cls is PrefixCostAware2QPolicy:
        assert p.reuse[1] == 1
    p.validate()


def test_arc_ghost_hit_only_adapts_p_without_admitting():
    p = ARCPolicy(capacity=4)
    for bid in range(1, 5):
        p.on_free(cached(bid))
    p.evict(1)  # 1 -> B1
    assert h(1) in p.b1
    p.on_hit(cached(1))
    assert 1 not in p.candidates(), "only on_free may admit a candidate"
    assert 1 in p.pinned_hot
    p.on_free(cached(1))
    assert 1 in p.t2
    p.validate()


def test_arc_b2_reinsertion_uses_t1_at_p_boundary():
    p = ARCPolicy(capacity=4)
    for bid in range(1, 5):
        p.on_free(cached(bid))
    p.on_hit(cached(1, request_id="h1"))
    p.evict(1)  # 2 -> B1
    p.on_free(cached(2))  # p -> 1
    p.evict(1)  # 3 -> B1
    p.on_free(cached(3))  # p -> 2
    assert p.evict(1) == [1]  # T2 LRU -> B2
    assert p.p == 2
    p.on_free(cached(1))  # B2 reinsertion: p -> 1, 1 -> T2
    assert len(p.t1) == p.p == 1
    assert p.evict(1) == [4], "B2 reinsertion must replace T1 at the p boundary"
    assert h(4) in p.b1
    p.validate()


def test_pc2q_decay_reorders_equal_score_blocks_by_age():
    p = PrefixCostAware2QPolicy(capacity=4, alpha=0.0, decay=0.5)
    p.on_free(freed(10, token_cost=1.0))
    p.on_hit(freed(10, token_cost=1.0, request_id="older"))
    p.on_free(freed(9, token_cost=1.0))
    p.on_hit(freed(9, token_cost=1.0, request_id="newer"))
    assert p.evict(1) == [10], "older equal-score block must decay first"

    p2 = PrefixCostAware2QPolicy(capacity=4, alpha=0.0, decay=0.0)
    for bid in (10, 9):
        p2.on_free(freed(bid, token_cost=1.0))
        p2.on_hit(freed(bid, token_cost=1.0, request_id=f"r{bid}"))
    assert p2.evict(1) == [9], "decay=0 must fall back to plain score order"
