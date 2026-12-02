# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A KV cache group packed as slots of the shared pool's blocks.

`SlotBlockPool` hands out one group's blocks as equal slots of the parent
pool's blocks (block-outermost rows): parent blocks are taken on demand, given
back when no slot is referenced, kept in the parent's LRU while a slot is
cached, and a parent reuse evicts those slots. The coordinator wiring packs a
sliding-window draft group beside a Mamba-hybrid target (Kimi K3.1 with a GQA
DSpark draft, scaled down).
"""

import random

import pytest
import torch

from tests.v1.core.test_prefix_caching import make_kv_cache_manager, make_request
from tests.v1.core.utils import (
    full_layer,
    mamba_layer,
    new_kv_cache_group,
    sliding_window_layer,
)
from vllm.distributed.kv_events import BlockRemoved
from vllm.utils.hashing import sha256
from vllm.v1.core.block_pool import BlockFreeClock, BlockPool, SlotBlockPool
from vllm.v1.core.kv_cache_utils import init_none_hash
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    MambaSpec,
)

pytestmark = pytest.mark.cpu_test

HASH = 16
SLOTS = 4
GROUP = 1


@pytest.fixture(autouse=True)
def _auto_init_hash_fn():
    init_none_hash(sha256)


def _pools(num_blocks: int = 6, events: bool = False):
    parent = BlockPool(
        num_blocks,
        enable_caching=True,
        hash_block_size=HASH,
        enable_kv_cache_events=events,
    )
    return parent, SlotBlockPool(parent, SLOTS)


def _cache(pool: BlockPool, request, blocks) -> None:
    """Cache `blocks` as the request's first blocks."""
    pool.cache_full_blocks(request, blocks, 0, len(blocks), HASH, GROUP)


def _request(name: str, num_blocks: int, offset: int = 0):
    tokens = list(range(offset, offset + num_blocks * HASH))
    return make_request(name, tokens, HASH, sha256)


def _rows(blocks) -> set[int]:
    return {block.block_id // SLOTS for block in blocks}


def test_stock_pool_tracks_no_lru_ticks():
    parent = BlockPool(4, enable_caching=True, hash_block_size=HASH)
    request = _request("a", 1)
    (block,) = parent.get_new_blocks(1)
    parent.cache_full_blocks(request, [block], 0, 1, HASH, 0)
    parent.free_blocks([block])
    assert parent._lru_ticks is None and not parent._slot_rows


def test_slots_share_a_parent_block_until_all_are_free():
    parent, pool = _pools()
    num_free = parent.get_num_free_blocks()
    first = pool.get_new_blocks(3)
    (row,) = _rows(first)
    assert row != 0 and parent.get_num_free_blocks() == num_free - 1
    second = pool.get_new_blocks(2)
    # The row's last slot, then a slot of a second row.
    assert second[0].block_id // SLOTS == row and len(_rows(second)) == 2
    assert parent.get_num_free_blocks() == num_free - 2
    pool.free_blocks(first)
    assert parent.get_num_free_blocks() == num_free - 2
    pool.free_blocks(second)
    assert parent.get_num_free_blocks() == num_free
    assert pool.get_num_free_blocks() == 0


def test_parent_free_routes_slots_to_their_pool():
    """The scheduler frees every group's blocks through the shared pool."""
    parent, pool = _pools()
    num_free = parent.get_num_free_blocks()
    (row_block,) = parent.get_new_blocks(1)
    slots = pool.get_new_blocks(2)
    parent.free_blocks([row_block, *slots])
    assert parent.get_num_free_blocks() == num_free
    assert not pool._held


def test_cached_slots_age_with_their_row_until_the_parent_reuses_it():
    parent, pool = _pools(events=True)
    num_free = parent.get_num_free_blocks()
    request = _request("a", SLOTS)
    slots = pool.get_new_blocks(SLOTS)
    _cache(pool, request, slots)
    pool.free_blocks(reversed(slots))
    # Given back to the parent, counted free, its slots still hit.
    assert parent.get_num_free_blocks() == num_free
    assert parent.get_num_uncached_free_blocks(num_free) < num_free
    hit = pool.get_cached_block(request.block_hashes[1], [GROUP])
    assert hit == [slots[1]]
    # A hit takes the row back, the other slots still cached.
    pool.touch(hit)
    assert parent.get_num_free_blocks() == num_free - 1
    assert pool.get_cached_block(request.block_hashes[3], [GROUP]) == [slots[3]]
    pool.free_blocks(hit)
    assert parent.get_num_free_blocks() == num_free

    # Reusing the row evicts every cached slot, with an event each.
    parent.kv_event_queue.clear()
    parent.get_new_blocks(num_free)
    assert all(
        pool.get_cached_block(block_hash, [GROUP]) is None
        for block_hash in request.block_hashes
    )
    removed = [e for e in parent.take_events() if isinstance(e, BlockRemoved)]
    assert len(removed) == SLOTS and {e.group_idx for e in removed} == {GROUP}


def test_uncached_free_slots_and_free_parent_blocks_come_before_cached_slots():
    parent, pool = _pools()
    request = _request("a", 1)
    row_a = pool.get_new_blocks(SLOTS)
    _cache(pool, request, row_a[:1])
    pool.free_blocks(row_a[:1])
    # The parent has free blocks: a new slot takes one rather than evicting.
    (new,) = pool.get_new_blocks(1)
    assert _rows([new]) != _rows(row_a)
    assert pool.get_cached_block(request.block_hashes[0], [GROUP]) == [row_a[0]]
    # Uncached free slots of held rows are used first.
    pool.free_blocks(row_a[1:2])
    assert pool.get_new_blocks(1) == [row_a[1]]


def test_one_lru_order_across_the_pools():
    """With no free uncached block anywhere, a new slot evicts whichever
    cached content joined the LRU first: a parent block or a cached slot."""
    parent, pool = _pools(num_blocks=3)  # 2 usable blocks

    def cache_in_parent(name: str, offset: int):
        request = _request(name, 1, offset=offset)
        (block,) = parent.get_new_blocks(1)
        parent.cache_full_blocks(request, [block], 0, 1, HASH, 0)
        parent.free_blocks([block])
        return request

    older = cache_in_parent("older", 1000)
    slot_request = _request("slot", 1, offset=2000)
    slots = pool.get_new_blocks(SLOTS)
    _cache(pool, slot_request, slots[:1])
    pool.free_blocks(slots[:1])
    # The parent's cached block is older than the cached slot: it goes.
    (new,) = pool.get_new_blocks(1)
    assert new.block_id // SLOTS != slots[0].block_id // SLOTS
    assert parent.get_cached_block(older.block_hashes[0], [0]) is None
    assert pool.get_cached_block(slot_request.block_hashes[0], [GROUP]) == [slots[0]]

    # Now the parent's cached block is newer than the slot: the slot goes.
    pool.free_blocks([new])
    newer = cache_in_parent("newer", 3000)
    assert pool.get_new_blocks(1) == [slots[0]]
    assert pool.get_cached_block(slot_request.block_hashes[0], [GROUP]) is None
    assert parent.get_cached_block(newer.block_hashes[0], [0]) is not None


def test_parent_block_count_bounds_what_an_allocation_takes():
    parent, pool = _pools(num_blocks=8)
    request = _request("a", SLOTS)
    held = pool.get_new_blocks(SLOTS + 1)  # one full row and a slot of another
    _cache(pool, request, held[:SLOTS])
    pool.free_blocks(held[:SLOTS])  # its row goes back to the parent, cached
    hits = [pool.get_cached_block(h, [GROUP])[0] for h in request.block_hashes]
    for num_new in range(0, 3 * SLOTS):
        bound = pool.get_num_new_parent_blocks(num_new, hits)
        num_free = parent.get_num_free_blocks()
        pool.touch(hits)
        new = pool.get_new_blocks(num_new)
        assert num_free - parent.get_num_free_blocks() <= bound
        pool.free_blocks(new + hits)
    pool.free_blocks(held[SLOTS:])
    assert parent.get_num_free_blocks() == 7


def test_settled_allocation_opens_a_settled_row():
    """A load written outside the GPU stream order takes a slot whose row was
    not freed recently, opening a settled row when every free slot sits in a
    recent one."""
    parent, pool = _pools(num_blocks=8)
    clock = BlockFreeClock(depth=2)
    parent.free_clock = pool.free_clock = clock
    clock.step_built()
    first = pool.get_new_blocks(SLOTS)
    clock.tick()
    pool.free_blocks(first[1:])  # every free slot of the held row is recent
    with clock.settled():
        (slot,) = pool.get_new_blocks(1)
    assert _rows([slot]) != _rows(first)
    assert not pool.freed_recently(slot)


def test_settled_allocation_takes_no_recent_row():
    """With only recently freed parent blocks, a settled allocation does not
    open rows (their slots would be recent too): it takes a recent slot."""
    parent, pool = _pools(num_blocks=4)  # 3 usable blocks
    clock = BlockFreeClock(depth=2)
    parent.free_clock = pool.free_clock = clock
    clock.step_built()
    first = pool.get_new_blocks(SLOTS)
    others = parent.get_new_blocks(2)
    clock.tick()
    parent.free_blocks(others)
    pool.free_blocks(first[1:])
    with clock.settled():
        (slot,) = pool.get_new_blocks(1)
    assert _rows([slot]) == _rows(first)
    assert parent.get_num_free_blocks() == 2


def test_reset_drops_every_slot_hash():
    parent, pool = _pools()
    request = _request("a", SLOTS)
    slots = pool.get_new_blocks(SLOTS)
    _cache(pool, request, slots)
    assert not pool.reset_prefix_cache()  # referenced
    pool.free_blocks(slots)
    assert parent.reset_prefix_cache() and pool.reset_prefix_cache()
    assert all(
        pool.get_cached_block(block_hash, [GROUP]) is None
        for block_hash in request.block_hashes
    )


# Kimi K3.1 with a GQA draft, scaled down: a full-attention (DSA) row of 64
# tokens, KDA states in prefix-caching ("align") mode every 64 tokens, a draft
# block at the 16-token hash unit packed 4 to a row, and a 32-token window.
BLOCK, WINDOW = 64, 32
DSA, KDA, DRAFT = 0, 1, 2


def _manager(packed: bool, num_rows: int = 64):
    draft_block = HASH if packed else BLOCK
    groups = [
        new_kv_cache_group(
            ["dsa"],
            full_layer(
                AttentionSpec(
                    block_size=BLOCK, num_kv_heads=1, head_size=1, dtype=torch.float32
                )
            ),
        ),
        new_kv_cache_group(
            ["kda"],
            mamba_layer(
                MambaSpec(block_size=BLOCK, shapes=((1, 1),), dtypes=(torch.float32,)),
                enable_prefix_caching=True,
                num_speculative_blocks=0,
            ),
        ),
        new_kv_cache_group(
            ["draft"],
            sliding_window_layer(
                AttentionSpec(
                    block_size=draft_block,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
                sliding_window=WINDOW,
            ),
            blocks_per_pool_block=SLOTS if packed else 1,
        ),
    ]
    config = KVCacheConfig(
        num_blocks=num_rows, kv_cache_tensors=[], kv_cache_groups=groups
    )
    return make_kv_cache_manager(
        config, max_model_len=4096, enable_caching=True, hash_block_size=HASH
    )


def test_unpacked_groups_share_the_stock_pool():
    manager = _manager(packed=False)
    coordinator = manager.coordinator
    assert all(
        m.block_pool is manager.block_pool for m in coordinator.single_type_managers
    )
    assert coordinator._allocation_order == [DSA, KDA, DRAFT]
    assert not coordinator._state_tail_managers


def test_packed_group_gets_a_slot_pool_and_allocates_last():
    manager = _manager(packed=True)
    coordinator = manager.coordinator
    draft = coordinator.single_type_managers[DRAFT]
    assert isinstance(draft.block_pool, SlotBlockPool)
    assert draft.block_pool.parent is manager.block_pool
    assert coordinator._allocation_order == [DSA, KDA, DRAFT]
    assert coordinator._state_tail_managers == [draft]
    assert not draft.records_new_block_ids

    calls: list[int] = []
    for i, m in enumerate(coordinator.single_type_managers):
        original = m.allocate_external_computed_blocks

        def record(*args, _i=i, _original=original, **kwargs):
            calls.append(_i)
            return _original(*args, **kwargs)

        m.allocate_external_computed_blocks = record
        original_new = m.allocate_new_blocks

        def record_new(*args, _i=i, _original=original_new, **kwargs):
            calls.append(10 + _i)
            return _original(*args, **kwargs)

        m.allocate_new_blocks = record_new

    request = make_request("r", list(range(4 * BLOCK)), HASH, sha256)
    assert manager.allocate_slots(
        request, BLOCK, num_external_computed_tokens=2 * BLOCK
    )
    # The slot group's external blocks come after the other groups' new ones.
    assert calls == [DSA, KDA, 10 + DSA, 10 + KDA, DRAFT, 10 + DRAFT]
    assert not coordinator._deferred_external


def test_admission_counts_rows_not_slots():
    manager = _manager(packed=True, num_rows=16)
    coordinator = manager.coordinator
    request = make_request("r", list(range(4 * BLOCK)), HASH, sha256)
    num_tokens = 4 * BLOCK
    counted = coordinator.get_num_blocks_to_allocate(
        request.request_id, num_tokens, ((), (), ()), 0, 0, 0, num_tokens
    )
    num_free = manager.block_pool.get_num_free_blocks()
    assert manager.allocate_slots(request, num_tokens) is not None
    pool = coordinator.single_type_managers[DRAFT].block_pool
    # 16 draft slots take 4 rows, counted as rows at admission.
    assert len(pool._held) == num_tokens // HASH // SLOTS
    assert num_free - manager.block_pool.get_num_free_blocks() <= counted
    assert counted < num_tokens // BLOCK + num_tokens // HASH


def _chunks(start: int, end: int) -> list[int]:
    """Chunk lengths ending on the KDA block boundaries."""
    bounds, pos = [], start
    while pos < end:
        pos = min(end, (pos // BLOCK + 1) * BLOCK)
        bounds.append(pos)
    return [b - a for a, b in zip([start, *bounds], bounds)]


def test_random_traffic_hits_are_exact_and_rows_balance():
    """Shared-prefix traffic with chunked prefills, decodes, frees and pool
    pressure: every hit's draft blocks hold the KV of exactly the hitting
    request's prefix, and the pools' block accounting stays consistent."""
    rng = random.Random(0)
    manager = _manager(packed=True, num_rows=48)
    pool = manager.coordinator.single_type_managers[DRAFT].block_pool
    parent = manager.block_pool
    # Draft slot -> prefix hash of the 16 tokens the worker last wrote there.
    written: dict[int, bytes] = {}

    def write(request) -> None:
        table = manager.get_block_ids(request.request_id)[DRAFT]
        for j in range(min(request.num_computed_tokens // HASH, len(table))):
            if table[j]:
                written[table[j]] = request.block_hashes[j]

    prefixes = [[rng.randrange(1000) for _ in range(700)] for _ in range(3)]
    running: list = []
    num_hits = 0
    for step in range(150):
        if running and rng.random() < 0.35:
            manager.free(running.pop(rng.randrange(len(running))))
        length = rng.randrange(100, 700)
        tokens = rng.choice(prefixes)[: length - 40]
        tokens += [rng.randrange(1000) for _ in range(40)]
        request = make_request(f"r{step}", tokens, HASH, sha256)
        blocks, num_hit, _ = manager.get_computed_blocks(request)
        assert num_hit % HASH == 0
        num_hits += num_hit > 0
        for i, block in enumerate(blocks.blocks[DRAFT]):
            if not block.is_null:
                assert written[block.block_id] == request.block_hashes[i]
        admitted = True
        for i, num_new in enumerate(_chunks(num_hit, len(tokens))):
            hit_tokens = num_hit if i == 0 else 0
            if not manager.allocate_slots(
                request, num_new, hit_tokens, blocks if i == 0 else None
            ):
                admitted = False
                break
            request.num_computed_tokens += hit_tokens + num_new
            write(request)
            manager.new_step_starts()
        if not admitted:
            manager.free(request)
            continue
        for _ in range(rng.randrange(3)):  # a few decode tokens
            request.append_output_token_ids(rng.randrange(1000))
            if not manager.allocate_slots(request, 1):
                break
            request.num_computed_tokens += 1
            write(request)
            manager.new_step_starts()
        running.append(request)

        # Held rows count their referenced slots; nothing leaks.
        for row, used in pool._num_used.items():
            assert used == sum(slot.ref_cnt > 0 for slot in pool._slots(row)) > 0
        assert not pool._held.keys() & pool._released.keys()
        used_rows = parent.num_gpu_blocks - 1 - parent.get_num_free_blocks()
        assert used_rows >= len(pool._held)
    assert num_hits > 0
    for request in running:
        manager.free(request)
    assert not pool._held
    assert parent.get_num_free_blocks() == parent.num_gpu_blocks - 1
