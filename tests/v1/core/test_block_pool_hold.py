# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A block released with a hold is not handed out until the hold is dropped.

`hold=None` must leave the pool exactly as it is today.
"""

import pytest

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    make_block_hash_with_group_id,
)

pytestmark = pytest.mark.cpu_test


def make_pool(num_blocks: int = 8) -> BlockPool:
    return BlockPool(num_blocks, enable_caching=False, hash_block_size=16)


def reserved(pool: BlockPool, num_blocks: int, hold=None) -> list:
    """Take blocks and release them, as the scheduler does for a finished req."""
    blocks = pool.get_new_blocks(num_blocks)
    pool.unpin_blocks(blocks, on_reuse=lambda block: None, hold=hold)
    return blocks


def test_a_held_block_deeper_than_the_window_is_not_handed_out():
    """A hold past the head window must still be skipped over."""
    pool = make_pool()
    blocks = pool.get_new_blocks(7)
    pool.unpin_blocks([blocks[0]], on_reuse=lambda block: None)
    pool.unpin_blocks(blocks[1:4], on_reuse=lambda block: None, hold=lambda block: True)
    pool.unpin_blocks(blocks[4:], on_reuse=lambda block: None)

    held = blocks[1:4]
    order = [block.block_id for block in pool.free_block_queue.iter_blocks_after(None)]
    assert order[0] == blocks[0].block_id
    assert order[1:4] == [block.block_id for block in held]

    got = pool.get_new_blocks(2)

    assert len(got) == 2
    assert {block.block_id for block in got}.isdisjoint(
        {block.block_id for block in held}
    )


def test_a_held_block_is_not_handed_out():
    pool = make_pool()
    held = reserved(pool, 3, hold=lambda block: True)

    got = {block.block_id for block in pool.get_new_blocks(2)}

    assert got.isdisjoint({block.block_id for block in held})


def test_the_block_is_handed_out_after_the_hold_is_dropped():
    pool = make_pool()
    held = reserved(pool, 3, hold=lambda block: True)
    pool.get_new_blocks(1)  # some other block

    for block in held:
        pool.release_hold(block.block_id)

    # Held blocks were moved to the back of the queue, so they come back once
    # the queue drains rather than on the next allocation.
    seen = {block.block_id for block in pool.get_new_blocks(pool.get_num_free_blocks())}

    assert seen & {block.block_id for block in held}


def test_hold_none_leaves_the_allocation_order_untouched():
    baseline, with_none = make_pool(), make_pool()
    reserved(baseline, 4)
    blocks = with_none.get_new_blocks(4)
    with_none.unpin_blocks(blocks, on_reuse=lambda block: None, hold=None)

    assert [b.block_id for b in baseline.get_new_blocks(3)] == [
        b.block_id for b in with_none.get_new_blocks(3)
    ]


def test_an_inert_hold_leaves_the_allocation_order_untouched():
    baseline, inert = make_pool(), make_pool()
    reserved(baseline, 4)
    blocks = inert.get_new_blocks(4)
    inert.unpin_blocks(blocks, on_reuse=lambda block: None, hold=lambda block: False)

    assert [b.block_id for b in baseline.get_new_blocks(3)] == [
        b.block_id for b in inert.get_new_blocks(3)
    ]


def test_a_handed_out_block_drops_its_hold():
    """A hold left behind on a handed-out block would under-advertise capacity."""
    pool = make_pool()
    held = reserved(pool, 2, hold=lambda block: True)
    pool.release_hold(held[0].block_id)

    pool.get_new_blocks(pool.get_num_free_blocks())

    # Nothing is queued, so a stale hold on either block would show up negative.
    assert pool.get_num_free_blocks() == 0


def test_eviction_keeps_the_hold_because_the_bytes_are_still_there():
    """Eviction forgets the hash, not the contents.

    This is the one test that reaches past the public API: `evict_blocks` only
    acts on blocks carrying a prefix-cache hash, and building one needs the
    full prefix-cache machinery, so eviction is driven directly here.
    """
    pool = make_pool()
    block = pool.get_new_blocks(1)[0]
    notified: list[int] = []
    pool.unpin_blocks(
        [block],
        on_reuse=lambda b: notified.append(1),
        hold=lambda b: True,
    )

    pool._maybe_evict_cached_block(block)

    assert notified == []
    handed = {b.block_id for b in pool.get_new_blocks(pool.get_num_free_blocks())}
    assert block.block_id not in handed


def test_every_candidate_held_raises_instead_of_handing_one_out():
    """Held blocks are not free capacity, so the pool refuses up front."""
    pool = make_pool(num_blocks=4)
    reserved(pool, 3, hold=lambda block: True)

    assert pool.get_num_free_blocks() == 0
    with pytest.raises(ValueError, match="Cannot get 3 free blocks"):
        pool.get_new_blocks(3)


def test_held_blocks_are_not_advertised_as_free():
    """A held block still counts free today, so a caller over-allocates."""
    pool = make_pool()
    free_before = pool.get_num_free_blocks()

    held = reserved(pool, 3, hold=lambda block: True)

    assert pool.get_num_free_blocks() == free_before - len(held)


def test_an_inert_hold_is_not_counted_as_used_capacity():
    """A hold whose predicate is false right now does not fence the block."""
    pool = make_pool(num_blocks=7)
    free = pool.get_num_free_blocks()
    blocks = pool.get_new_blocks(free)
    pool.unpin_blocks(blocks, on_reuse=lambda block: None, hold=lambda block: False)

    assert pool.get_num_free_blocks() == free
    assert len(pool.get_new_blocks(1)) == 1


def test_only_holds_that_are_true_right_now_are_subtracted():
    pool = make_pool(num_blocks=8)
    free = pool.get_num_free_blocks()
    blocks = pool.get_new_blocks(free)
    pool.unpin_blocks(blocks[:3], on_reuse=lambda block: None, hold=lambda block: True)
    pool.unpin_blocks(
        blocks[3:6], on_reuse=lambda block: None, hold=lambda block: False
    )
    pool.unpin_blocks(blocks[6:], on_reuse=lambda block: None)

    assert pool.get_num_free_blocks() == free - 3
    assert len(pool.get_new_blocks(free - 3)) == free - 3


def test_reset_prefix_cache_refuses_while_a_copy_is_in_flight():
    """A live hold must survive a reset rather than be cleared under it."""
    pool = make_pool()
    notified: list[int] = []
    held = pool.get_new_blocks(2)
    pool.unpin_blocks(
        held,
        on_reuse=lambda block: notified.append(1),
        hold=lambda block: True,
    )

    assert pool.reset_prefix_cache() is False
    assert notified == []

    handed = {
        block.block_id for block in pool.get_new_blocks(pool.get_num_free_blocks())
    }
    assert handed.isdisjoint({block.block_id for block in held})


def test_a_second_unpin_does_not_replace_a_live_watcher():
    """The connector unpins first with a hold; a later unpin must not evict
    the callback that drops that hold."""
    pool = make_pool()
    fired: list[str] = []

    block = pool.get_new_blocks(1)[0]
    block.ref_cnt += 1  # the connector and the request each hold a ref
    pool.unpin_blocks(
        [block],
        on_reuse=lambda b: fired.append("hold"),
        hold=lambda b: True,
    )
    pool.unpin_blocks([block], on_reuse=lambda b: fired.append("later"))
    pool.release_hold(block.block_id)

    pool.get_new_blocks(pool.get_num_free_blocks())

    assert fired == ["hold"]


def test_a_hold_on_a_touched_block_is_not_double_counted():
    """A held block that is out of the free queue must not be subtracted twice.

    `touch()` removes a block from the free queue and raises its ref_cnt while
    a hold can still be registered (an eager store on a running request). The
    block is already excluded from `num_free_blocks`, so counting it again made
    `get_num_free_blocks()` under-report and could drive it negative.
    """
    pool = make_pool()
    blocks = pool.get_new_blocks(2)
    pool.unpin_blocks([blocks[0]], on_reuse=lambda block: None, hold=lambda block: True)
    pool.touch([blocks[0]])

    assert blocks[0].ref_cnt == 1
    assert pool.get_num_free_blocks() == pool.free_block_queue.num_free_blocks

    # Once the extra ref goes the hold is live again, and a held block is
    # queued but not advertised free: one block less than the queue holds.
    pool.unpin_blocks([blocks[0]], on_reuse=lambda block: None)
    assert pool.get_num_free_blocks() == pool.free_block_queue.num_free_blocks - 1
    handed = {
        block.block_id for block in pool.get_new_blocks(pool.get_num_free_blocks())
    }
    assert blocks[0].block_id not in handed


def cache_one_block(pool: BlockPool) -> tuple:
    """Cache a block under one hash, as a finished request's prefix would."""
    block = pool.get_new_blocks(1)[0]
    block_hash = BlockHash(b"\x01" * 32)
    pool._insert_block_hash(
        make_block_hash_with_group_id(block_hash, 0), block, num_tokens=16
    )
    return block, block_hash


def test_a_held_block_is_not_a_cache_entry():
    """A block being copied out must not be re-owned by a prefix-cache hit.

    `touch()` would hand those bytes to another request while the copy is
    still reading them. The hash stays in place so whoever copied the block
    out can still record its store, but the lookup reports a miss.
    """
    pool = BlockPool(
        8, enable_caching=True, hash_block_size=16, enable_kv_cache_events=True
    )
    block, block_hash = cache_one_block(pool)
    watched: list[int] = []

    pool.unpin_blocks([block], on_reuse=watched.append, hold=lambda b: True)

    # The manager's prefix-hit path is a lookup followed by `touch()`; there
    # is no hit to touch, so the block cannot be re-owned.
    assert pool.get_cached_block(block_hash, [0]) is None
    # The mapping is intact: the copier still needs the hash to record its
    # store, and dropping it here broke that path.
    assert pool.cached_block_hash_to_block.contain(
        make_block_hash_with_group_id(block_hash, 0), block.block_id
    )
    assert block.block_hash is not None
    assert block.ref_cnt == 0
    # Queued but held: the pool advertises one block less than its queue.
    assert pool.get_num_free_blocks() == pool.free_block_queue.num_free_blocks - 1
    assert watched == []

    # Dropping the hold makes it a normal free block again.
    pool.release_hold(block.block_id)
    handed = pool.get_new_blocks(pool.get_num_free_blocks())
    assert block in handed
    assert block.ref_cnt == 1


def test_a_zero_block_request_returns_nothing_and_leaves_the_queue_alone():
    """`get_new_blocks(0)` is what the cache managers ask for when a request
    needs no new block. It must not be treated as a full window of the queue.
    """
    pool = make_pool()
    reserved(pool, 2, hold=lambda block: True)
    before = [block.block_id for block in pool.free_block_queue.iter_blocks_after(None)]

    assert pool.get_new_blocks(0) == []

    after = [block.block_id for block in pool.free_block_queue.iter_blocks_after(None)]
    assert after == before


def test_held_blocks_are_not_counted_as_hand_out_able():
    """The uncached count must not exceed the free count when holds exist.

    `get_num_uncached_free_blocks` describes the leading run `get_new_blocks`
    will return; a held block is skipped by the allocator, so counting it made
    callers size a request larger than the pool would hand out.
    """
    pool = make_pool()
    blocks = pool.get_new_blocks(7)  # drain the pool so the order is ours
    pool.unpin_blocks([blocks[0]], on_reuse=lambda block: None, hold=lambda block: True)
    pool.unpin_blocks(blocks[1:], on_reuse=lambda block: None)

    uncached = pool.get_num_uncached_free_blocks(10**6)
    free = pool.get_num_free_blocks()

    assert uncached <= free
    assert uncached == 0  # the first free block is the held one
