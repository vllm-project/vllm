# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import gc
import itertools
import random
from types import SimpleNamespace

import pytest

from vllm.utils.gc_utils import gc_untrack
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import BlockHash, make_block_hash_with_group_id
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


# Block names by id, for readable assertions.
NAMES: dict[int, str] = {}
_ids = itertools.count(1)


class FakePool:
    _weak_self = object()  # stands for the pool's weak reference

    def __init__(self):
        self.dropped: list[list] = []

    def drop_cached_blocks(self, blocks):
        blocks = [(NAMES[block_id], h) for block_id, h in blocks]
        self.dropped.append(blocks)
        return len(blocks)


def block(name, tokens=None, pool=FakePool._weak_self):
    block_id = next(_ids)
    NAMES[block_id] = name
    return SimpleNamespace(
        block_id=block_id,
        block_hash=f"h-{name}",
        block_hash_num_tokens=tokens,
        is_null=False,
        pool=pool,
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
        block_id=0, block_hash=None, block_hash_num_tokens=None, is_null=True
    )
    window = [null] * 3 + [block(f"w{i}") for i in range(3, 6)]  # 16-token blocks
    tracker.on_request_finished(old, [full, window])

    # The new prompt diverges after 3 hash blocks, at token 48: full-attention
    # block 1 (tokens 32-63) and 2, and sliding blocks 3 to 5, hold old tokens.
    assert tracker.on_new_request(request("s", 1, 2, 3, 9, 9)) == 5
    (dropped,) = pool.dropped
    assert dropped == [(name, f"h-{name}") for name in ("f1", "f2", "w3", "w4", "w5")]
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
    assert [[name for name, _ in drop] for drop in pool.dropped] == [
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
    assert [[name for name, _ in drop] for drop in pool.dropped] == [["f1"]]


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


def test_switching_off_forgets_every_family(branches, monkeypatch):
    tracker, pool = branches
    tracker.on_request_finished(request("s", 1, 2, 3), [[block("f0"), block("f1")], []])
    tracker.on_request_finished(request("t", 4, 5), [[block("g0")], []])
    monkeypatch.setattr(dead_branches, "ENABLED", False)
    # Even a sessionless request clears the remembered families.
    assert tracker.on_new_request(request(None, 7)) == 0
    assert not tracker._finished
    # Back on, the old prompts are gone: nothing to drop.
    monkeypatch.setattr(dead_branches, "ENABLED", True)
    assert tracker.on_new_request(request("s", 1, 9)) == 0
    assert pool.dropped == []


def test_only_the_pools_own_blocks_are_remembered(branches):
    tracker, pool = branches
    foreign = [block("other", pool=object()), block("loose", pool=None)]
    tracker.on_request_finished(request("s", 1, 2), [[block("f0"), *foreign], []])
    assert tracker.on_new_request(request("s", 1, 9)) == 1
    assert pool.dropped == [[("f0", "h-f0")]]


def cached_free_blocks(pool, num_blocks, first_hash=0):
    """`num_blocks` blocks cached by a finished request, now free."""
    blocks = pool.get_new_blocks(num_blocks)
    hashes = [
        make_block_hash_with_group_id(BlockHash(bytes([first_hash + i])), 0)
        for i in range(num_blocks)
    ]
    for b, h in zip(blocks, hashes):
        b.set_block_hash(h)
        pool.cached_block_hash_to_block.insert(h, b)
    pool.free_blocks(blocks)
    return blocks, hashes


def test_block_pool_drops_only_free_unchanged_blocks():
    pool = BlockPool(num_gpu_blocks=6, enable_caching=True, hash_block_size=16)
    blocks, hashes = cached_free_blocks(pool, 4)
    pool.touch([blocks[0]])  # another request reuses block 0
    pool._maybe_evict_cached_block(blocks[1])  # evicted since
    ids = [b.block_id for b in blocks]

    dropped = pool.drop_cached_blocks(list(zip(ids, hashes)))

    assert dropped == 2  # blocks 2 and 3
    assert blocks[2].block_hash is None and blocks[3].block_hash is None
    assert pool.cached_block_hash_to_block.get_one_block(hashes[2]) is None
    assert pool.cached_block_hash_to_block.get_one_block(hashes[0]) is blocks[0]
    # Dropped blocks come back first, before every cached free block.
    first = pool.free_block_queue.popleft_n(2)
    assert {b.block_id for b in first} == {blocks[2].block_id, blocks[3].block_id}


def test_block_pool_skips_ids_that_are_not_its_cached_blocks():
    pool = BlockPool(num_gpu_blocks=6, enable_caching=True, hash_block_size=16)
    blocks, hashes = cached_free_blocks(pool, 2)
    other = make_block_hash_with_group_id(BlockHash(b"other"), 0)
    entries = [
        (pool.null_block.block_id, hashes[0]),  # the null block
        (-1, hashes[0]),  # would wrap around to the last block
        (6, hashes[0]),  # past the pool
        (blocks[0].block_id, other),  # reused for another prefix since
        (pool.blocks[4].block_id, None),  # uncached free block
    ]
    assert pool.drop_cached_blocks(entries) == 0
    assert [b.block_hash for b in blocks] == hashes
    assert pool.get_num_free_blocks() == 5


def test_tracker_drops_a_rewritten_tail_from_a_real_pool(monkeypatch):
    monkeypatch.setattr(dead_branches, "ENABLED", True)
    pool = BlockPool(num_gpu_blocks=8, enable_caching=True, hash_block_size=16)
    tracker = DeadBranches(pool, hash_block_size=16, group_block_sizes=[16])
    old = request("s", 1, 2, 3, 4)
    blocks = pool.get_new_blocks(4)
    for i, (b, h) in enumerate(zip(blocks, old.block_hashes)):
        key = make_block_hash_with_group_id(BlockHash(h), 0)
        b.set_block_hash(key, (i + 1) * 16)
        pool.cached_block_hash_to_block.insert(key, b)
    tracker.on_request_finished(old, [blocks])
    pool.free_blocks(blocks)
    pool.touch([blocks[3]])  # another request holds the last block

    assert tracker.on_new_request(request("s", 1, 2, 9)) == 1  # at token 32
    assert [b.block_hash is None for b in blocks] == [False, False, True, False]
    assert pool.free_block_queue.popleft() is blocks[2]
    assert tracker.dropped_blocks == 1


def test_remembered_families_add_nothing_for_the_gc_to_scan(monkeypatch):
    """Families stay out of every full collection, as the startup heap does
    after `freeze_gc_heap()`."""
    monkeypatch.setattr(dead_branches, "ENABLED", True)
    rng = random.Random(0)
    pool = BlockPool(num_gpu_blocks=4096, enable_caching=True, hash_block_size=32)
    for b in pool.blocks[1:]:
        b.set_block_hash(make_block_hash_with_group_id(BlockHash(rng.randbytes(32)), 0))
    tracker = DeadBranches(pool, hash_block_size=32, group_block_sizes=[32] * 6)
    families = 1024
    # One full-attention group and five sliding-window groups per request.
    requests, groups = [], []
    for f in range(families):
        hashes = [rng.randbytes(32) for _ in range(128)]
        requests.append(SimpleNamespace(session_id=f"s{f}", block_hashes=hashes))
        sliding = [rng.sample(pool.blocks[1:], 34) for _ in range(5)]
        groups.append([rng.sample(pool.blocks[1:], 128), *sliding])
    tuples = families * (128 + 5 * 34)

    gc.collect()
    gc.freeze()
    try:
        before = len(gc.get_objects(2))
        for request_, groups_ in zip(requests, groups):
            tracker.on_request_finished(request_, groups_)
        gc.collect()
        grown = len(gc.get_objects(2)) - before

        # The same entries holding the blocks themselves, as the tracker once
        # kept them: every tuple stays for the GC to scan.
        held = gc_untrack(
            [
                [(i, b, b.block_hash, None) for i, b in enumerate(group)]
                for groups_ in groups
                for group in groups_
            ]
        )
        gc.collect()
        grown_holding_blocks = len(gc.get_objects(2)) - before - grown
    finally:
        gc.unfreeze()

    assert len(tracker._finished) == families
    assert sum(len(g) for f in tracker._finished.values() for g in f.groups) == tuples
    assert grown < 10
    assert grown_holding_blocks >= tuples
    del held
