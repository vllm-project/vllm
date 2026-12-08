# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import gc
import itertools
import random
from types import SimpleNamespace

import pytest
import torch

from vllm.sampling_params import SamplingParams
from vllm.utils.gc_utils import gc_untrack
from vllm.utils.hashing import sha256
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    get_request_block_hasher,
    init_none_hash,
    make_block_hash_with_group_id,
)
from vllm.v1.core.sched import dead_branches
from vllm.v1.core.sched.dead_branches import DeadBranches, common_prefix
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    SlidingWindowSpec,
)
from vllm.v1.request import Request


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


def request(session, *tokens, prompt_tokens=None):
    hashes = chain(*tokens)
    return SimpleNamespace(
        session_id=session,
        block_hashes=hashes,
        num_prompt_tokens=len(hashes) * 16 if prompt_tokens is None else prompt_tokens,
        prefix_cache_hit_limit=None,
    )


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
        requests.append(
            SimpleNamespace(
                session_id=f"s{f}", block_hashes=hashes, num_prompt_tokens=4096
            )
        )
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


# A Gemma-like hybrid layout under the default sparse retention: one full
# attention group and two sliding-window groups caching each prompt's replay
# checkpoint (the 2-block window before `num_prompt_tokens - 1`).
BLOCK, WINDOW = 16, 32
SYSTEM = list(range(1000, 1064))


def hybrid_manager(num_blocks: int) -> KVCacheManager:
    init_none_hash(sha256)
    swa = SlidingWindowSpec(
        block_size=BLOCK,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
        sliding_window=WINDOW,
    )
    full = FullAttentionSpec(
        block_size=BLOCK, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(["full"], full),
            KVCacheGroupSpec(["swa0"], swa),
            KVCacheGroupSpec(["swa1"], swa),
        ],
        prefix_cache_retention_interval=0,
    )
    return KVCacheManager(
        config,
        max_model_len=4096,
        enable_caching=True,
        hash_block_size=BLOCK,
        scheduler_block_size=BLOCK,
    )


def tracker_for(manager: KVCacheManager, windows: bool) -> DeadBranches:
    return DeadBranches(
        manager.block_pool,
        BLOCK,
        [BLOCK] * 3,
        sliding_windows=[None, WINDOW, WINDOW] if windows else (),
        hit_alignment=BLOCK,
    )


_request_ids = itertools.count()


def session_request(session, prompt, max_tokens=1) -> Request:
    params = SamplingParams(max_tokens=max_tokens)
    params.update_from_generation_config({}, eos_token_id=100_000)
    return Request(
        request_id=f"{session}-{next(_request_ids)}",
        prompt_token_ids=prompt,
        sampling_params=params,
        pooling_params=None,
        block_hasher=get_request_block_hasher(BLOCK, sha256),
        session_id=session,
    )


def run_turn(
    manager,
    tracker,
    session,
    prompt,
    output,
    *,
    cache_end_of_decode: bool = False,
) -> tuple[int, list[int]]:
    """Prefill `prompt` from its prefix-cache hit, decode `output`, and free the
    request as the scheduler does. Returns the hit and the request's tokens."""
    request = session_request(session, prompt, len(output))
    tracker.on_new_request(request)
    computed, hit, _ = manager.get_computed_blocks(request)
    assert manager.allocate_slots(request, len(prompt) - hit, hit, computed)
    request.num_computed_tokens = len(prompt)
    manager.remove_skipped_blocks(request.request_id, len(prompt))
    for token in output:
        request.append_output_token_ids(token)
        assert manager.allocate_slots(request, 1)
        request.num_computed_tokens += 1
        manager.remove_skipped_blocks(request.request_id, request.num_computed_tokens)
    if cache_end_of_decode and request.num_computed_tokens > request.num_prompt_tokens:
        manager.cache_finished_blocks(request, request.num_computed_tokens)
    tracker.on_request_finished(
        request, manager.coordinator.get_blocks(request.request_id)
    )
    manager.free(request)
    return hit, list(request.all_token_ids)


def chat(
    manager,
    tracker,
    session,
    turns,
    seed=1,
    *,
    cache_end_of_decode: bool = False,
) -> tuple[list[int], list[int]]:
    """A session whose every prompt extends the previous request's tokens by
    64 user tokens. Returns each turn's hit and the last request's tokens."""
    hits, history = [], SYSTEM
    for turn in range(turns):
        user = [seed * 10_000 + turn * 100 + i for i in range(64)]
        output = [seed * 10_000 + turn * 100 + 5_000 + i for i in range(64)]
        hit, history = run_turn(
            manager,
            tracker,
            session,
            history + user,
            output,
            cache_end_of_decode=cache_end_of_decode,
        )
        hits.append(hit)
    return hits, history


def cached_positions(manager, tokens, group) -> list[int]:
    """Positions of `tokens`' blocks that `group` caches."""
    hashes = session_request(None, tokens).block_hashes
    pool = manager.block_pool
    return [i for i, h in enumerate(hashes) if pool.get_cached_block(h, [group])]


def test_superseded_sliding_window_checkpoints_are_dropped(monkeypatch):
    """Each turn resumes from the previous prompt's checkpoint; the ones
    before it are dropped, except those before the session's own history (the
    first turn's, which may be shared). Hits and full-attention blocks stay."""
    monkeypatch.setattr(dead_branches, "ENABLED", True)
    kept = {}
    for windows in (False, True):
        manager = hybrid_manager(400)
        tracker = tracker_for(manager, windows)
        hits, tokens = chat(manager, tracker, "a", turns=5)
        # Each turn re-reads the previous turn's prompt and output from its
        # replay checkpoint: 112 = (128 - 1) // 16 * 16, and so on.
        assert hits == [0, 112, 240, 368, 496]
        assert cached_positions(manager, tokens, 0) == list(range(44))
        kept[windows] = [cached_positions(manager, tokens, g) for g in (1, 2)]
        assert tracker.dropped_blocks == (8 if windows else 0)
    checkpoints = [[5, 6], [13, 14], [21, 22], [29, 30], [37, 38]]
    assert kept[False] == [sum(checkpoints, [])] * 2
    # The 2nd and 3rd turns' checkpoints went; the 4th's goes when the next
    # prompt arrives.
    assert kept[True] == [[5, 6, 29, 30, 37, 38]] * 2


def test_dropped_checkpoints_keep_another_session_cached(monkeypatch):
    """Under memory pressure, a session's superseded checkpoints are reused
    before another session's resume point, which LRU alone evicts first."""
    monkeypatch.setattr(dead_branches, "ENABLED", True)
    hits = {}
    for windows in (False, True):
        manager = hybrid_manager(92)
        tracker = tracker_for(manager, windows)
        _, history_b = chat(manager, tracker, "b", turns=1, seed=2)
        chat(manager, tracker, "a", turns=4)
        hits[windows], _ = run_turn(
            manager, tracker, "b", history_b + [7] * 64, [9] * 8
        )
    assert hits == {False: 0, True: 112}


def test_a_lost_checkpoint_keeps_the_older_ones(monkeypatch):
    """When the checkpoint the next prompt resumes from is gone from any
    sliding-window group, its hit falls back to an older one: none is
    dropped."""
    monkeypatch.setattr(dead_branches, "ENABLED", True)
    manager = hybrid_manager(400)
    tracker = tracker_for(manager, windows=True)
    _, history = chat(manager, tracker, "a", turns=3)
    # Evict one block of the 3rd turn's checkpoint, in one group only.
    [lost] = manager.block_pool.get_cached_block(
        session_request(None, history).block_hashes[22], [2]
    )
    manager.block_pool.evict_blocks({lost.block_id})

    hit, _ = run_turn(manager, tracker, "a", history + [3] * 64, [4] * 8)

    assert tracker.dropped_blocks == 0
    assert hit == 240  # the 2nd turn's checkpoint


def test_end_of_decode_checkpoint_extends_hits_and_drops_superseded_tails(monkeypatch):
    """Caching the end-of-decode SWA window lets each turn hit through the
    previous assistant reply, and dead-branch eviction drops superseded prompt
    and decode checkpoints once the next turn advances past them."""
    monkeypatch.setattr(dead_branches, "ENABLED", True)
    kept = {}
    for windows in (False, True):
        manager = hybrid_manager(400)
        tracker = tracker_for(manager, windows)
        hits, tokens = chat(manager, tracker, "a", turns=5, cache_end_of_decode=True)
        assert hits == [0, 192, 320, 448, 576]
        assert cached_positions(manager, tokens, 0) == list(range(44))
        kept[windows] = [cached_positions(manager, tokens, g) for g in (1, 2)]
        assert tracker.dropped_blocks == (20 if windows else 0)
    all_checkpoints = [
        [5, 6],
        [10, 11],
        [13, 14],
        [18, 19],
        [21, 22],
        [26, 27],
        [29, 30],
        [34, 35],
        [37, 38],
        [42, 43],
    ]
    assert kept[False] == [sum(all_checkpoints, [])] * 2
    # Turn 1's blocks stay (before own_from=192); turns 2-3 and turn 4's prompt
    # checkpoint were dropped, leaving turn 4's decode tail and turn 5.
    assert kept[True] == [[5, 6, 10, 11, 34, 35, 37, 38, 42, 43]] * 2


def test_branch_at_prompt_keeps_prompt_checkpoint_and_drops_reply(monkeypatch):
    """A sibling prompt diverging right after the previous prompt drops the
    previous reply blocks while preserving the prompt checkpoint for a hit."""
    monkeypatch.setattr(dead_branches, "ENABLED", True)
    manager = hybrid_manager(400)
    tracker = tracker_for(manager, windows=True)
    prompt1 = SYSTEM + [10_000 + i for i in range(64)]
    output1 = [20_000 + i for i in range(64)]
    hit1, _ = run_turn(
        manager, tracker, "a", prompt1, output1, cache_end_of_decode=True
    )
    assert hit1 == 0

    # Branch at token 128 (end of prompt1): reply blocks (tokens 128..191) are
    # dead in full (4 blocks) and in both SWA groups (2 blocks each) = 8 drops.
    sibling_prompt = prompt1 + [30_000 + i for i in range(64)]
    hit2, _ = run_turn(
        manager, tracker, "a", sibling_prompt, [40_000 + i for i in range(8)]
    )
    assert tracker.dropped_blocks == 8
    assert hit2 == 112


def test_evicted_end_of_decode_checkpoint_falls_back_to_prompt_checkpoint(monkeypatch):
    """When the end-of-decode SWA window is missing in any group, superseded
    eviction falls back to the intact prompt checkpoint instead of dropping
    blocks needed by the fallback hit."""
    monkeypatch.setattr(dead_branches, "ENABLED", True)
    manager = hybrid_manager(400)
    tracker = tracker_for(manager, windows=True)
    _, history = chat(manager, tracker, "a", turns=3, cache_end_of_decode=True)
    dropped_before = tracker.dropped_blocks
    # Turn 3's end-of-decode checkpoint is at blocks [26, 27] (448 tokens);
    # evict block 27 in SWA group 2 so turn 4 must fall back to prompt cp 368.
    [lost] = manager.block_pool.get_cached_block(
        session_request(None, history).block_hashes[27], [2]
    )
    manager.block_pool.evict_blocks({lost.block_id})

    hit, _ = run_turn(
        manager,
        tracker,
        "a",
        history + [3] * 64,
        [4] * 8,
        cache_end_of_decode=True,
    )
    assert hit == 368
    # Turn 2's decode tail [18, 19] was still swept via the 368 prompt fallback
    # (stop = 23 - 2 - 1 - 2 = 18 -> wait: blocks < 18 only; [21, 22] kept).
    assert tracker.dropped_blocks >= dropped_before
    # Turn 3's prompt checkpoint [21, 22] remained intact to serve the 368 hit.
    assert 21 in cached_positions(manager, history, 1)
    assert 22 in cached_positions(manager, history, 1)
