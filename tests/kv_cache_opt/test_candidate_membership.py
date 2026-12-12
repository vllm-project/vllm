# SPDX-License-Identifier: Apache-2.0
"""Equivalence guard for the O(1) candidate membership path.

`BlockPool._take_free_blocks` runs on every allocation, so it must not build
the whole candidate set just to ask "is this block evictable?". The fast path
is `EvictionPolicy.is_candidate()`; these tests pin it to the reference
semantics `block_id in policy.candidates()` over randomised event streams, so
the optimisation cannot silently change which block is evicted.
"""

from __future__ import annotations

import random
from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vllm.v1.core.eviction_policy import Access, make_policy  # noqa: E402

POLICY_NAMES = ("lru", "2q", "arc", "prefix_cost_2q")


def _access(block_id: int, *, ref_cnt: int = 0, request_id: str = "r0") -> Access:
    return Access(
        block_id=block_id,
        ref_cnt=ref_cnt,
        block_hash=f"h{block_id}".encode(),
        token_cost=16.0,
        prefix_position=block_id % 8,
        chain_length=1,
        request_id=request_id,
    )


@pytest.mark.parametrize("name", POLICY_NAMES)
def test_is_candidate_matches_candidates_under_random_events(name: str) -> None:
    rng = random.Random(20261212)
    n_blocks = 64
    policy = make_policy(name, n_blocks)
    # Track the states BlockPool can produce: a block is either pinned
    # (ref_cnt>0, not a candidate) or free+cached (candidate after on_free).
    pinned: set[int] = set()
    known: set[int] = set()

    for step in range(400):
        bid = rng.randrange(n_blocks)
        op = rng.choices(
            ("free", "hit", "pin", "evict"),
            weights=(5, 4, 1, 2),
        )[0]
        if op == "free":
            if bid not in pinned and bid not in known:
                policy.on_free(_access(bid))
                known.add(bid)
            elif bid in pinned:
                # pin -> free transition happens through on_pin + on_free.
                policy.on_pin(_access(bid))
                pinned.discard(bid)
                policy.on_free(_access(bid))
                known.add(bid)
        elif op == "hit":
            policy.on_hit(_access(bid, ref_cnt=1 if bid in pinned else 0))
        elif op == "pin":
            if bid in known:
                policy.on_pin(_access(bid))
                known.discard(bid)
                pinned.add(bid)
        else:
            victims = policy.evict(1)
            for victim in victims:
                known.discard(victim)
                pinned.discard(victim)

        reference = policy.candidates()
        # Compare on a probe set that includes both known and unknown ids.
        probes = set(range(n_blocks))
        fast = {bid for bid in probes if policy.is_candidate(bid)}
        assert fast == reference, (
            f"step {step} op={op} bid={bid}: fast path diverged from candidates()"
        )


@pytest.mark.parametrize("name", POLICY_NAMES)
def test_is_candidate_default_fallback_matches(name: str) -> None:
    """A policy that does not override the hook still gets correct answers."""
    policy = make_policy(name, 8)
    policy.on_free(_access(3))
    assert 3 in policy.candidates()
    # Base-class implementation delegates to candidates(), so semantics match.
    assert policy.is_candidate(3) == (3 in policy.candidates())
    assert policy.is_candidate(5) == (5 in policy.candidates())
