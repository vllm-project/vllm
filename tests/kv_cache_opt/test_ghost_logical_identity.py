"""Regression tests: ghost history must key on logical content, not slot id.

Bug being pinned down (found in review of 5e072b0): ``a1out`` / ``b1`` / ``b2``
were keyed by physical ``block_id``. A ``block_id`` is a VRAM slot number, not
a stable prefix identity, so the ghost history produced two classes of error:

* false positive -- slot 7 held prefix A, was evicted into ``a1out``, then was
  reallocated for prefix B; freeing B looked like "A is back" and promoted B;
* false negative -- prefix A evicted from slot 7 and later re-cached in slot
  11 never matched the ghost entry, so the reuse signal was lost.

Candidate structures (``a1in`` / ``am`` / ``t1`` / ``t2``) still describe
residency and therefore stay keyed by ``block_id``; only the histories move to
``block_hash`` (``BlockHashWithGroupId`` bytes).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import pytest

from kv_cache_opt.policies import (
    ARCPolicy,
    PrefixCostAware2QPolicy,
    TwoQPolicy,
)

GHOST_POLICIES = [TwoQPolicy, ARCPolicy, PrefixCostAware2QPolicy]


@dataclass
class FakeBlock:
    block_id: int
    ref_cnt: int = 0
    block_hash: bytes | None = None
    token_cost: float = 1.0
    prefix_position: int = 0
    chain_length: int = 1
    request_id: str | None = None


def h(name: str, group: int = 0) -> bytes:
    """Stand-in for ``BlockHashWithGroupId``: digest + 4-byte group suffix."""
    return hashlib.sha256(name.encode()).digest() + group.to_bytes(4, "big")


def freed(bid: int, **kw: Any) -> FakeBlock:
    return FakeBlock(bid, ref_cnt=0, **kw)


def tiers(policy: Any) -> tuple[Any, Any]:
    """(probationary, protected) tier of a 2Q-style or ARC policy."""
    if isinstance(policy, ARCPolicy):
        return policy.t1, policy.t2
    return policy.a1in, policy.am


def ghost_keys(policy: Any) -> set[Any]:
    if isinstance(policy, ARCPolicy):
        return set(policy.b1) | set(policy.b2)
    return set(policy.a1out)


@pytest.mark.parametrize("policy_cls", GHOST_POLICIES)
def test_slot_reuse_for_other_content_is_not_a_ghost_hit(policy_cls):
    """False positive: slot id recycled for a different prefix must not hit."""
    p = policy_cls(capacity=8)
    prefix_a, prefix_b = h("prefix-A"), h("prefix-B")

    p.on_free(freed(7, block_hash=prefix_a))
    assert p.evict(1) == [7]
    # Ghost now remembers content A; the slot number must not be stored.
    assert prefix_a in ghost_keys(p)
    assert 7 not in ghost_keys(p), "ghost history must not be keyed by block_id"

    probationary, protected = tiers(p)
    promotions_before = p.promotions
    admissions_before = p.admissions

    # Slot 7 is reallocated and now holds completely different content.
    p.on_free(freed(7, block_hash=prefix_b))

    assert 7 in probationary, "new content must enter as a fresh admission"
    assert 7 not in protected, "content B must not inherit content A's heat"
    assert p.promotions == promotions_before
    assert p.admissions == admissions_before + 1
    assert prefix_b not in ghost_keys(p)
    assert 7 not in ghost_keys(p)
    assert prefix_a in ghost_keys(p), "A's ghost entry must stay untouched"
    p.validate()


@pytest.mark.parametrize("policy_cls", GHOST_POLICIES)
def test_ghost_hit_follows_content_across_physical_slots(policy_cls):
    """False negative: same content in a different slot must still hit."""
    p = policy_cls(capacity=8)
    prefix_a = h("prefix-A")

    p.on_free(freed(7, block_hash=prefix_a))
    assert p.evict(1) == [7]
    assert prefix_a in ghost_keys(p)

    probationary, protected = tiers(p)
    # Same prefix is re-cached, but the pool hands out a different slot.
    p.on_free(freed(11, block_hash=prefix_a))

    assert 11 in protected, "content-level ghost hit must promote the block"
    assert 11 not in probationary
    assert prefix_a not in ghost_keys(p), "ghost entry is consumed by the hit"
    p.validate()


def test_ghost_identity_includes_kv_cache_group():
    """Same token prefix in another KV cache group is a different ghost."""
    p = TwoQPolicy(capacity=8)
    p.on_free(freed(7, block_hash=h("prefix-A", group=0)))
    p.evict(1)

    p.on_free(freed(11, block_hash=h("prefix-A", group=1)))
    assert 11 in p.a1in, "group-id suffix must keep the two hashes distinct"
    assert 11 not in p.am
    p.validate()


def test_hashless_block_never_enters_ghost_history():
    """Non-prefix-cached blocks have no logical identity, so no ghost entry."""
    for policy_cls in GHOST_POLICIES:
        p = policy_cls(capacity=4)
        p.on_free(freed(3))  # block_hash is None
        assert p.evict(1) == [3]
        assert ghost_keys(p) == set()
        p.validate()
