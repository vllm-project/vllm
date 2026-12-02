# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import random
from types import SimpleNamespace

import pytest

from vllm.v1.core.sched import dead_branches
from vllm.v1.core.sched.dead_branches import DeadBranches, common_prefix


def chain(*tokens: int) -> list[bytes]:
    """Block hashes of a prompt: each covers every block before it."""
    hashes, prefix = [], b""
    for token in tokens:
        prefix += bytes([token])
        hashes.append(bytes(prefix))
    return hashes


def test_common_prefix_matches_a_linear_scan():
    rng = random.Random(0)
    for _ in range(500):
        a = chain(*(rng.randrange(3) for _ in range(rng.randrange(12))))
        b = chain(*(rng.randrange(3) for _ in range(rng.randrange(12))))
        linear = next(
            (i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b))
        )
        assert common_prefix(a, b) == linear


class FakePool:
    def __init__(self):
        self.dropped: list[list] = []

    def drop_cached_blocks(self, blocks):
        blocks = list(blocks)
        self.dropped.append(blocks)
        return len(blocks)


def block(name, tokens=None):
    return SimpleNamespace(
        name=name, block_hash=f"h-{name}", block_hash_num_tokens=tokens, is_null=False
    )


def request(session, *tokens):
    return SimpleNamespace(session_id=session, block_hashes=chain(*tokens))


@pytest.fixture
def branches(monkeypatch):
    monkeypatch.setattr(dead_branches, "ENABLED", True)
    pool = FakePool()
    # Hash blocks of 16 tokens; group 0 has 32-token blocks, group 1 16-token.
    return DeadBranches(pool, hash_block_size=16, group_block_sizes=[32, 16]), pool


def test_a_rewritten_tail_is_dropped_once(branches):
    tracker, pool = branches
    old = request("s", 1, 2, 3, 4, 5, 6)  # 6 hash blocks: 96 tokens
    full = [block(f"f{i}") for i in range(3)]  # 32-token blocks
    null = SimpleNamespace(
        name="null", block_hash=None, block_hash_num_tokens=None, is_null=True
    )
    window = [null] * 3 + [block(f"w{i}") for i in range(3, 6)]  # 16-token blocks
    tracker.on_request_finished(old, [full, window])

    # The new prompt diverges after 3 hash blocks, at token 48: full-attention
    # block 1 (tokens 32-63) and 2, and sliding blocks 3 to 5, hold old tokens.
    assert tracker.on_new_request(request("s", 1, 2, 3, 9, 9)) == 5
    (dropped,) = pool.dropped
    assert [(b.name, h) for b, h in dropped] == [
        (name, f"h-{name}") for name in ("f1", "f2", "w3", "w4", "w5")
    ]
    # A later request of the family diverging at the same point drops nothing
    # twice; the blocks before the divergence stay.
    assert tracker.on_new_request(request("s", 1, 2, 3, 8)) == 0
    assert len(pool.dropped) == 1
    assert tracker.dropped_blocks == 5


def test_an_earlier_divergence_drops_more(branches):
    tracker, pool = branches
    full = [block(f"f{i}") for i in range(3)]
    tracker.on_request_finished(request("s", 1, 2, 3, 4, 5, 6), [full, []])
    assert tracker.on_new_request(request("s", 1, 2, 3, 4, 9)) == 1  # at token 64
    assert tracker.on_new_request(request("s", 1, 9)) == 2  # at token 16
    assert [[b.name for b, _ in drop] for drop in pool.dropped] == [
        ["f2"],
        ["f0", "f1"],
    ]


def test_a_partial_entry_before_the_divergence_stays(branches):
    tracker, pool = branches
    # Group 0's last block holds a partial entry for the first 48 tokens.
    full = [block("f0"), block("f1", tokens=48)]
    tracker.on_request_finished(request("s", 1, 2, 3), [full, []])
    assert tracker.on_new_request(request("s", 1, 2, 3, 4)) == 0  # extends it
    assert tracker.on_new_request(request("s", 1, 2, 9)) == 1  # at token 32
    assert [[b.name for b, _ in drop] for drop in pool.dropped] == [["f1"]]


def test_extensions_other_families_and_sessions_drop_nothing(branches):
    tracker, pool = branches
    tracker.on_request_finished(
        request("s", 1, 2, 3, 4), [[block("f0"), block("f1")], []]
    )

    assert tracker.on_new_request(request("s", 1, 2, 3, 4, 5, 6)) == 0  # extends it
    assert tracker.on_new_request(request("s", 7, 2, 3)) == 0  # other family
    assert tracker.on_new_request(request("other", 1, 9)) == 0  # other session
    assert tracker.on_new_request(request(None, 1, 9)) == 0  # no session
    assert pool.dropped == []


def test_switched_off_does_nothing(branches, monkeypatch):
    tracker, pool = branches
    monkeypatch.setattr(dead_branches, "ENABLED", False)
    tracker.on_request_finished(request("s", 1, 2, 3), [[block("f0"), block("f1")], []])
    assert tracker.on_new_request(request("s", 1, 9)) == 0
    assert pool.dropped == []


def test_block_pool_drops_only_free_unchanged_blocks():
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_utils import BlockHash, make_block_hash_with_group_id

    pool = BlockPool(num_gpu_blocks=6, enable_caching=True, hash_block_size=16)
    blocks = pool.get_new_blocks(4)  # held by a request
    hashes = [make_block_hash_with_group_id(BlockHash(bytes([i])), 0) for i in range(4)]
    for b, h in zip(blocks, hashes):
        b.set_block_hash(h)
        pool.cached_block_hash_to_block.insert(h, b)
    pool.free_blocks(blocks)  # the request finished: all four cached and free
    pool.touch([blocks[0]])  # another request reuses block 0
    pool._maybe_evict_cached_block(blocks[1])  # evicted since

    dropped = pool.drop_cached_blocks(list(zip(blocks, hashes)))

    assert dropped == 2  # blocks 2 and 3
    assert blocks[2].block_hash is None and blocks[3].block_hash is None
    assert pool.cached_block_hash_to_block.get_one_block(hashes[2]) is None
    assert pool.cached_block_hash_to_block.get_one_block(hashes[0]) is blocks[0]
    # Dropped blocks come back first, before every cached free block.
    first = pool.free_block_queue.popleft_n(2)
    assert {b.block_id for b in first} == {blocks[2].block_id, blocks[3].block_id}
