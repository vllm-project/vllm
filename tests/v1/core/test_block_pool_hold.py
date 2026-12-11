# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A block released with a hold is not handed out until the hold is dropped.

`hold=None` must leave the pool exactly as it is today.
"""

import pytest

from vllm.v1.core.block_pool import BlockPool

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
    assert blocks[0].block_id in pool._reuse_holds
    assert pool.get_num_free_blocks() == pool.free_block_queue.num_free_blocks
