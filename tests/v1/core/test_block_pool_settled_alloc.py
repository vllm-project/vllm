# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Settled allocation (BlockFreeClock): blocks for a load that a KV connector
writes outside the GPU stream order avoid blocks the step still in flight may
use, so the connector can issue the load at allocation time instead of waiting
for that step. The clock is per scheduler and off unless the connector asks."""

import pytest

from vllm.v1.core.block_pool import BlockFreeClock, BlockPool

pytestmark = pytest.mark.cpu_test


def _pool(num_blocks: int = 6, depth: int = 2) -> tuple[BlockPool, BlockFreeClock]:
    pool = BlockPool(
        num_gpu_blocks=num_blocks, enable_caching=False, hash_block_size=16
    )
    clock = BlockFreeClock(depth)
    pool.free_clock = clock
    return pool, clock


def _recent_and_settled(pool: BlockPool, clock: BlockFreeClock, n_old, n_recent):
    """Free `n_old` blocks before a step is built (settled) and `n_recent`
    after (recent); uncached frees go LIFO to the front of the free queue."""
    old = pool.get_new_blocks(n_old)
    recent = pool.get_new_blocks(n_recent)
    clock.tick()
    pool.free_blocks(old)
    clock.step_built()  # a step is in flight from here on
    pool.free_blocks(recent)
    clock.tick()  # next schedule(): that step may still run
    return old, recent


def test_no_clock_is_stock():
    pool = BlockPool(num_gpu_blocks=4, enable_caching=False, hash_block_size=16)
    assert pool.free_clock is None
    blocks = pool.get_new_blocks(2)
    pool.free_blocks(blocks)
    assert all(b.free_epoch == -1 for b in blocks)
    assert not any(pool.freed_recently(b) for b in blocks)


def test_plain_allocation_reuses_recent_blocks_first():
    pool, clock = _pool()
    _, recent = _recent_and_settled(pool, clock, n_old=2, n_recent=2)
    got = pool.get_new_blocks(2)
    assert {b.block_id for b in got} == {b.block_id for b in recent}
    assert all(pool.freed_recently(b) for b in got)


def test_settled_allocation_passes_over_recent_blocks():
    pool, clock = _pool()
    old, recent = _recent_and_settled(pool, clock, n_old=2, n_recent=2)
    num_free = pool.get_num_free_blocks()
    with clock.settled():
        got = pool.get_new_blocks(2)
    assert not any(pool.freed_recently(b) for b in got)
    assert {b.block_id for b in got}.isdisjoint(b.block_id for b in recent)
    assert pool.get_num_free_blocks() == num_free - 2
    # The recent blocks stay free, at the front, for the next plain allocation.
    nxt = pool.get_new_blocks(2)
    assert {b.block_id for b in nxt} == {b.block_id for b in recent}


def test_settled_allocation_takes_recent_blocks_only_when_short():
    pool, clock = _pool(num_blocks=4)
    _recent_and_settled(pool, clock, n_old=0, n_recent=3)
    # 3 free blocks (block 0 is the null block), all recent.
    with clock.settled():
        got = pool.get_new_blocks(3)
    assert len(got) == 3
    assert pool.get_num_free_blocks() == 0
    assert all(b.ref_cnt == 1 for b in got)


def test_fenced_frees_are_settled():
    pool, clock = _pool()
    blocks = pool.get_new_blocks(2)
    clock.tick()
    clock.step_built()
    with clock.fenced():
        pool.free_blocks(blocks)
    assert not any(pool.freed_recently(b) for b in blocks)


def test_recent_until_the_freeing_step_completes():
    """With depth 2, a free after step N was built is recent while N may be in
    flight, and settled once step N+1 has been built (N has then completed)."""
    pool, clock = _pool()
    (block,) = pool.get_new_blocks(1)
    clock.tick()
    clock.step_built()  # step N
    pool.free_blocks([block])
    clock.tick()
    assert pool.freed_recently(block)
    clock.step_built()  # step N+1: N has completed
    clock.tick()
    assert not pool.freed_recently(block)


def test_unpin_stamps_the_free():
    pool, clock = _pool()
    (block,) = pool.get_new_blocks(1)
    clock.tick()
    clock.step_built()
    pool.unpin_blocks([block], on_reuse=lambda b: None)
    assert pool.freed_recently(block)


def test_sync_scheduling_has_nothing_recent():
    """Depth 1: no step is in flight during schedule()."""
    pool, clock = _pool(depth=1)
    _, recent = _recent_and_settled(pool, clock, n_old=1, n_recent=2)
    assert not any(pool.freed_recently(b) for b in recent)


def test_depth_beyond_proven_is_refused():
    with pytest.raises(ValueError):
        BlockFreeClock(3)


def test_settled_context_nests_and_resets():
    clock = BlockFreeClock()
    assert not clock.wants_settled
    with clock.settled():
        assert clock.wants_settled
        with clock.settled():
            assert clock.wants_settled
        assert clock.wants_settled
    assert not clock.wants_settled


def test_clocks_are_per_pool():
    pool_a, clock_a = _pool()
    pool_b, _ = _pool()
    (block,) = pool_a.get_new_blocks(1)
    clock_a.tick()
    clock_a.step_built()
    pool_a.free_blocks([block])
    assert pool_a.freed_recently(block)
    (other,) = pool_b.get_new_blocks(1)
    pool_b.free_blocks([other])
    assert not pool_b.freed_recently(other)
