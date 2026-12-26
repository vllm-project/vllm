# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for prefetch reservations: pin by hash, publish, release.

A reservation is how KV that is already offloaded gets back into the GPU pool
before the request that needs it exists. The blocks are ordinary allocations
(ref_cnt == 1) that belong to no request and carry no hash, so nothing can hit
them until they are published.
"""

import pytest

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import BlockHash

HASHES = [BlockHash(bytes([i]) * 32) for i in range(8)]


def make_pool(num_blocks: int = 32, events: bool = False) -> BlockPool:
    return BlockPool(
        num_gpu_blocks=num_blocks,
        enable_caching=True,
        hash_block_size=16,
        enable_kv_cache_events=events,
    )


def test_pin_reserves_blocks_without_hashes():
    pool = make_pool()
    free_before = pool.get_num_free_blocks()
    sets = pool.pin_blocks_by_hash(HASHES[:4], [0], 16)
    assert sets is not None
    assert len(sets) == 1
    pinned = sets[0]
    assert pinned.block_hashes == HASHES[:4]
    assert len(pinned.blocks) == 4
    assert pool.get_num_free_blocks() == free_before - 4
    for block in pinned.blocks:
        assert block.ref_cnt == 1
        assert block.block_hash is None
        assert block.prev_free_block is None
    # Invisible to prefix caching until published.
    assert pool.get_cached_block(HASHES[0], [0]) is None


def test_publish_makes_blocks_hittable_and_release_keeps_them_readable():
    pool = make_pool()
    sets = pool.pin_blocks_by_hash(HASHES[:3], [0], 16)
    assert sets
    pool.publish_pinned_hashes(sets[0])
    hit = pool.get_cached_block(HASHES[0], [0])
    assert hit is not None
    assert hit[0] is sets[0].blocks[0]
    pool.release_pinned(sets[0])
    for block in sets[0].blocks:
        assert block.ref_cnt == 0
    # Still hittable after release: the data stays readable until it is reused.
    assert pool.get_cached_block(HASHES[0], [0]) is not None


def test_a_fully_resident_plan_reserves_nothing():
    pool = make_pool()
    sets = pool.pin_blocks_by_hash(HASHES[:2], [0], 16)
    assert sets
    pool.publish_pinned_hashes(sets[0])
    assert pool.pin_blocks_by_hash(HASHES[:2], [0], 16) == []


def test_a_partly_resident_plan_is_reserved_in_full():
    """One block per hash of the plan, cached or not.

    The load that fills a reservation is keyed per chunk and lands block for
    block, so its source and destination have to be the same length.
    Reserving only the missing hashes gave it more chunks than blocks.
    """
    pool = make_pool()
    sets = pool.pin_blocks_by_hash(HASHES[:3], [0], 16)
    assert sets
    pool.publish_pinned_hashes(sets[0])
    pool.release_pinned(sets[0])
    pool.evict_blocks({sets[0].blocks[0].block_id})
    assert pool.get_cached_block(HASHES[0], [0]) is None
    assert pool.get_cached_block(HASHES[2], [0]) is not None

    again = pool.pin_blocks_by_hash(HASHES[:3], [0], 16)

    assert again is not None
    assert again[0].block_hashes == HASHES[:3]
    assert len(again[0].blocks) == 3


def test_reservation_is_declined_over_the_fraction_limit():
    pool = make_pool(num_blocks=32)
    # 31 usable blocks, so a quarter is 7.
    assert pool.pin_blocks_by_hash(HASHES[:8], [0], 16) is None
    sets = pool.pin_blocks_by_hash(HASHES[:7], [0], 16)
    assert sets is not None
    assert len(sets[0].blocks) == 7


def test_interleaved_reservations_share_one_budget():
    """Two callers before the first publishes cannot both take a quarter."""
    pool = make_pool()
    hashes = [BlockHash(bytes([i]) * 32) for i in range(14)]
    first = pool.pin_blocks_by_hash(hashes[:7], [0], 16)
    assert first is not None
    assert len(first[0].blocks) == 7
    # Nothing has been published, so the first reservation still holds its
    # blocks: the budget is spent and a second caller gets nothing.
    assert pool.pin_blocks_by_hash(hashes[7:], [0], 16) is None
    pool.release_pinned(first[0])
    second = pool.pin_blocks_by_hash(hashes[7:], [0], 16)
    assert second is not None
    assert len(second[0].blocks) == 7


def test_a_second_reservation_gets_what_is_left_of_the_budget():
    pool = make_pool()
    hashes = [BlockHash(bytes([i]) * 32) for i in range(8)]
    first = pool.pin_blocks_by_hash(hashes[:2], [0], 16)
    assert first is not None
    # 31 usable blocks, so the budget is 7 and 2 of them are already reserved.
    assert pool.pin_blocks_by_hash(hashes[2:8], [0], 16) is None
    second = pool.pin_blocks_by_hash(hashes[2:7], [0], 16)
    assert second is not None
    assert len(second[0].blocks) == 5


def test_every_group_gets_its_own_set():
    pool = make_pool()
    sets = pool.pin_blocks_by_hash(HASHES[:2], [0, 1], 16)
    assert sets is not None
    assert [s.kv_cache_group_id for s in sets] == [0, 1]
    for pinned_set in sets:
        assert len(pinned_set.blocks) == 2
    # A hash only counts as covered when every group serves it.
    pool.publish_pinned_hashes(sets[0])
    # Reservations in flight share one budget, so give this one back before
    # asking again.
    for pinned_set in sets:
        pool.release_pinned(pinned_set)
    again = pool.pin_blocks_by_hash(HASHES[:2], [0, 1], 16)
    assert again is not None
    assert len(again) == 2


def test_events_on_declines_instead_of_diverging():
    pool = make_pool(events=True)
    assert pool.pin_blocks_by_hash(HASHES[:2], [0], 16) is None


@pytest.mark.xfail(
    strict=True,
    reason=(
        "A live reservation keeps its blocks out of the free queue, so "
        "BlockPool.reset_prefix_cache() returns False and logs 'Failed to "
        "reset prefix cache because some blocks (4) are not freed yet'. "
        "Scheduler.reset_prefix_cache() resets the pools first "
        "(vllm/v1/core/sched/scheduler.py:3645) and only afterwards clears "
        "the connector (line 3678), so an in-flight prefetch "
        "cannot be released in time and a safe fix needs a core-side drain."
    ),
)
def test_reset_prefix_cache_with_a_live_reservation():
    """What a core-side fix has to deliver: a reset that is not refused."""
    pool = make_pool()
    sets = pool.pin_blocks_by_hash(HASHES[:4], [0], 16)
    assert sets
    assert pool.reset_prefix_cache() is True


def test_reset_prefix_cache_is_declined_while_a_reservation_is_live():
    """The interaction the xfail above documents, and its settled counterpart."""
    pool = make_pool()
    sets = pool.pin_blocks_by_hash(HASHES[:4], [0], 16)
    assert sets
    assert pool.reset_prefix_cache() is False
    pool.release_pinned(sets[0])
    assert pool.reset_prefix_cache() is True


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
