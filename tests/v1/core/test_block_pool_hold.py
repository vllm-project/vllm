# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A block released with a hold is not handed out until the hold is dropped.

`hold=None` must leave the pool exactly as it is today.
"""

import pytest

from vllm.v1.core.block_pool import BlockPool


def make_pool(num_blocks: int = 8) -> BlockPool:
    return BlockPool(num_blocks, enable_caching=False, hash_block_size=16)


def reserved(pool: BlockPool, num_blocks: int) -> list:
    """Take blocks and release them, as the scheduler does for a finished req."""
    blocks = pool.get_new_blocks(num_blocks)
    pool.unpin_blocks(blocks, on_reuse=lambda block: None)
    return blocks


def test_a_held_block_deeper_than_the_window_is_not_handed_out():
    """A hold past the head window must still be skipped over."""
    pool = make_pool()
    blocks = pool.get_new_blocks(7)
    pool.unpin_blocks([blocks[0]], on_reuse=lambda block: None)
    pool.unpin_blocks(blocks[1:4], on_reuse=lambda block: None)
    pool.unpin_blocks(blocks[4:], on_reuse=lambda block: None)

    held = blocks[1:4]
    for block in held:
        pool._reuse_holds[block.block_id] = lambda block: True

    order = [b.block_id for b in pool.free_block_queue.iter_blocks_after(None)]
    assert order[0] == blocks[0].block_id
    assert order[1:4] == [b.block_id for b in held]

    got = pool.get_new_blocks(2)

    assert len(got) == 2
    assert {b.block_id for b in got}.isdisjoint({b.block_id for b in held})


def test_a_held_block_is_not_handed_out():
    pool = make_pool()
    held = reserved(pool, 3)
    for block in held:
        pool._reuse_holds[block.block_id] = lambda block: True

    got = {block.block_id for block in pool.get_new_blocks(2)}

    assert got.isdisjoint({block.block_id for block in held})


def test_the_block_is_handed_out_after_the_hold_is_dropped():
    pool = make_pool()
    held = reserved(pool, 3)
    for block in held:
        pool._reuse_holds[block.block_id] = lambda block: True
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
    pool = make_pool()
    held = reserved(pool, 2)
    for block in held:
        pool._reuse_holds[block.block_id] = lambda block: True
    pool.release_hold(held[0].block_id)

    # held[1] is still held, so ask only for the blocks that may be handed out.
    handed = {
        block.block_id for block in pool.get_new_blocks(pool.get_num_free_blocks())
    }

    assert handed & {held[0].block_id}
    assert held[0].block_id not in pool._reuse_holds


def test_eviction_keeps_the_hold_because_the_bytes_are_still_there():
    """Eviction forgets the hash, not the contents."""
    pool = make_pool()
    held = reserved(pool, 1)[0]
    pool._reuse_holds[held.block_id] = lambda block: True
    notifications: list[int] = []
    pool._reuse_watchers[held.block_id] = lambda block: notifications.append(1)

    pool._maybe_evict_cached_block(held)

    assert held.block_id in pool._reuse_holds
    assert held.block_id in pool._reuse_watchers


def test_every_candidate_held_raises_instead_of_handing_one_out():
    """Held blocks are not free capacity, so the pool refuses up front."""
    pool = make_pool(num_blocks=4)
    held = reserved(pool, 3)
    for block in held:
        pool._reuse_holds[block.block_id] = lambda block: True

    assert pool.get_num_free_blocks() == 0
    with pytest.raises(ValueError, match="Cannot get 3 free blocks"):
        pool.get_new_blocks(3)


def test_held_blocks_are_not_advertised_as_free():
    """A held block still counts free today, so a caller over-allocates."""
    pool = make_pool()
    held = reserved(pool, 3)
    free_before = pool.get_num_free_blocks()

    for block in held:
        pool._reuse_holds[block.block_id] = lambda block: True

    assert pool.get_num_free_blocks() == free_before - len(held)


def test_reset_prefix_cache_refuses_while_a_copy_is_in_flight():
    """A live hold must survive a reset rather than be cleared under it."""
    pool = make_pool()
    held = reserved(pool, 2)
    notified: list[int] = []
    for block in held:
        pool._reuse_holds[block.block_id] = lambda block: True
        pool._reuse_watchers[block.block_id] = lambda block: notified.append(1)

    assert pool.reset_prefix_cache() is False
    assert notified == []
    for block in held:
        assert block.block_id in pool._reuse_holds


def test_a_second_unpin_does_not_replace_a_live_watcher():
    """The connector unpins first with a hold; a later unpin must not evict
    the callback that drops that hold."""
    pool = make_pool()

    def forget_store_hold(block) -> None:
        pass

    block = pool.get_new_blocks(1)[0]
    block.ref_cnt += 1  # the connector and the request each hold a ref
    pool.unpin_blocks([block], on_reuse=forget_store_hold, hold=lambda b: True)
    pool.unpin_blocks([block], on_reuse=lambda b: None)

    assert block.block_id in pool._reuse_holds
    assert pool._reuse_watchers[block.block_id] is forget_store_hold
