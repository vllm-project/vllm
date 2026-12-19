# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`BlockPool.get_num_free_blocks()` must equal its plain-Python mirror.

That one method has been wrong twice in a row, and each time a reader found
one case at a time: first it subtracted holds whose predicate was false (an
inert hold is not capacity), then it subtracted holds on blocks that were
already out of the free queue (`ref_cnt > 0`, so the block was never
advertised free in the first place). Rather than add a third case-by-case
test, this one drives the pool through random sequences of its real public
operations, with a hold predicate whose truth varies per block over time, and
re-checks the counting identity after every operation.

A failing seed replays on its own: the failure message carries the seed, the
operation index, the operation and the mirror state. Re-run just that case
with `pytest -k` after pinning `SEEDS`/`STEPS`, or reproduce it verbatim by
indexing `random.Random(seed)` the same way.

The end-to-end test at the bottom covers the path that actually crashed: a
`scheduler` that asks for a slot while every free block is held must get
`None` (preempt) and not a `ValueError` out of the pool.
"""

import random
from collections.abc import Callable

import pytest
import torch

from vllm.sampling_params import SamplingParams
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig
from vllm.v1.request import Request

from .utils import new_kv_cache_group

pytestmark = pytest.mark.cpu_test

SEEDS = 200
STEPS = 200


def make_pool(num_blocks: int) -> BlockPool:
    return BlockPool(num_blocks, enable_caching=False, hash_block_size=16)


class Mirror:
    """What the pool's free queue and holds must contain, by construction.

    Queue membership is derived from the operations the test itself issued,
    not from `get_num_free_blocks`; the only pool state read back is
    `ref_cnt`, which is the reference count the operations maintain.
    """

    def __init__(self, pool: BlockPool) -> None:
        self.queue: set[int] = {
            block.block_id for block in pool.free_block_queue.iter_blocks_after(None)
        }
        # Block ids carrying a registered hold, and the current truth of that
        # hold predicate. A hold is *live* only while its truth is True.
        self.holds: set[int] = set()
        self.truth: dict[int, bool] = {}
        # Blocks the test currently owns a reference on (ref_cnt > 0).
        self.owned: dict[int, object] = {}

    def hold_predicate(self) -> Callable:
        return lambda block: self.truth.get(block.block_id, False)

    def live_held_ids(self, pool: BlockPool) -> list[int]:
        """Holds that keep a queued block out of a hand-out right now."""
        return sorted(
            block_id
            for block_id in self.holds
            if pool.blocks[block_id].ref_cnt == 0 and self.truth.get(block_id, False)
        )


def _describe(pool: BlockPool, mirror: Mirror, seed: int, step: int, op: str) -> str:
    free = pool.get_num_free_blocks()
    queue_n = pool.free_block_queue.num_free_blocks
    live = mirror.live_held_ids(pool)
    ref_cnt = {block.block_id: block.ref_cnt for block in pool.blocks}
    pool_queue = sorted(
        b.block_id for b in pool.free_block_queue.iter_blocks_after(None)
    )
    return (
        f"\n  seed={seed} op_index={step} op={op}\n"
        f"  get_num_free_blocks()={free}"
        f" mirror={queue_n - len(live)}"
        f" free_block_queue.num_free_blocks={queue_n}\n"
        f"  mirror.queue={sorted(mirror.queue)}"
        f" pool.queue={pool_queue}\n"
        f"  mirror.holds={sorted(mirror.holds)}"
        f" pool._reuse_holds={sorted(pool._reuse_holds)}\n"
        f"  mirror.live_held={live}"
        f" truth={sorted(bid for bid, t in mirror.truth.items() if t)}"
        f" mirror.owned={sorted(mirror.owned)}\n"
        f"  ref_cnt={ref_cnt} num_gpu_blocks={pool.num_gpu_blocks}"
    )


def _apply(
    pool: BlockPool,
    mirror: Mirror,
    rng: random.Random,
    op: str,
    ctx: Callable[[str], str],
) -> str:
    """Run one public operation and update the mirror the same way."""
    if op == "alloc":
        queue_n = pool.free_block_queue.num_free_blocks
        n = rng.randint(1, min(pool.num_gpu_blocks, queue_n + 2))
        before = {block.block_id: block.ref_cnt for block in pool.blocks}
        try:
            got = pool.get_new_blocks(n)
        except ValueError as exc:
            # The guard must be the *last* word: if the pool admits the
            # request on a free count that includes held blocks, the rotation
            # below finds nothing to hand out and raises from `_defer_held`.
            assert "are held until their contents are copied" not in str(exc), (
                "get_new_blocks admitted the allocation on a free count that "
                f"included held blocks, then found none to hand out: {exc}"
                + ctx(f"get_new_blocks({n})")
            )
            return f"get_new_blocks({n}) -> ValueError"
        ids = [block.block_id for block in got]
        live = [
            block_id
            for block_id in ids
            if block_id in mirror.holds and mirror.truth.get(block_id, False)
        ]
        assert not live, f"handed out a live-held block: {live}" + ctx(
            f"get_new_blocks({n})"
        )
        assert all(before[block_id] == 0 for block_id in ids), (
            "handed out a block that was still referenced" + ctx(f"get_new_blocks({n})")
        )
        for block in got:
            mirror.queue.discard(block.block_id)
            mirror.holds.discard(block.block_id)
            mirror.owned[block.block_id] = block
        return f"get_new_blocks({n}) -> {ids}"

    if op in ("release", "release_held"):
        if not mirror.owned:
            return "noop (nothing owned)"
        picks = rng.randint(1, min(3, len(mirror.owned)))
        blocks = rng.sample(sorted(mirror.owned), picks)
        blocks = [mirror.owned[block_id] for block_id in blocks]
        hold = mirror.hold_predicate() if op == "release_held" else None
        pool.unpin_blocks(blocks, on_reuse=lambda block: None, hold=hold)
        for block in blocks:
            if hold is not None:
                mirror.holds.add(block.block_id)
            if block.ref_cnt == 0:
                mirror.queue.add(block.block_id)
                mirror.owned.pop(block.block_id)
        return (
            f"unpin_blocks({[b.block_id for b in blocks]}, "
            f"hold={'pred' if hold is not None else None})"
        )

    if op == "touch":
        pool_blocks = [block for block in pool.blocks if not block.is_null]
        picks = rng.randint(1, min(3, len(pool_blocks)))
        blocks = rng.sample(pool_blocks, picks)
        for block in blocks:
            if block.ref_cnt == 0:
                mirror.queue.discard(block.block_id)
        pool.touch(blocks)
        for block in blocks:
            mirror.owned[block.block_id] = block
        return f"touch({[b.block_id for b in blocks]})"

    if op == "free":
        if not mirror.owned:
            return "noop (nothing owned)"
        picks = rng.randint(1, min(3, len(mirror.owned)))
        ids = rng.sample(sorted(mirror.owned), picks)
        blocks = [mirror.owned[block_id] for block_id in ids]
        pool.free_blocks(blocks)
        for block in blocks:
            if block.ref_cnt == 0:
                mirror.queue.add(block.block_id)
                mirror.owned.pop(block.block_id)
        return f"free_blocks({ids})"

    if op == "release_hold":
        if not mirror.holds:
            return "noop (no holds)"
        block_id = rng.choice(sorted(mirror.holds))
        pool.release_hold(block_id)
        mirror.holds.discard(block_id)
        return f"release_hold({block_id})"

    # A hold predicate whose truth varies per block over time.
    pool_blocks = [block for block in pool.blocks if not block.is_null]
    block = rng.choice(pool_blocks)
    mirror.truth[block.block_id] = not mirror.truth.get(block.block_id, False)
    return f"flip_hold_truth({block.block_id}) -> {mirror.truth[block.block_id]}"


def test_get_num_free_blocks_matches_a_plain_python_mirror():
    for seed in range(SEEDS):
        num_blocks = 4 + seed % 13
        rng = random.Random(seed)
        pool = make_pool(num_blocks)
        mirror = Mirror(pool)

        for step in range(STEPS):
            op = rng.choice(
                [
                    "alloc",
                    "release",
                    "release_held",
                    "touch",
                    "free",
                    "release_hold",
                    "flip",
                ]
            )

            def ctx(
                label: str, _pool=pool, _mirror=mirror, seed=seed, step=step
            ) -> str:
                return _describe(_pool, _mirror, seed, step, label)

            desc = _apply(pool, mirror, rng, op, ctx)
            where = ctx(desc)

            free = pool.get_num_free_blocks()
            queue_n = pool.free_block_queue.num_free_blocks
            live = mirror.live_held_ids(pool)
            expected = queue_n - len(live)

            # 1. The count is a count: never negative, never past the queue.
            assert 0 <= free <= queue_n, "free count outside [0, queue size]" + where

            # 2. It equals the mirror: queue membership plus live holds.
            actual_queue = {
                block.block_id
                for block in pool.free_block_queue.iter_blocks_after(None)
            }
            assert actual_queue == mirror.queue, (
                "free queue membership drifted from the mirror" + where
            )
            assert set(pool._reuse_holds) == mirror.holds, (
                "registered holds drifted from the mirror" + where
            )
            assert free == expected, (
                f"free count {free} disagrees with the mirror ({expected})" + where
            )

            # 3. The conservation identity. A queued block with a live hold is
            # neither referenced nor advertised free, so it cannot appear in
            # `1 (null) + referenced + free`; it is added back explicitly.
            referenced = sum(
                1 for block in pool.blocks if not block.is_null and block.ref_cnt > 0
            )
            assert 1 + referenced + free + len(live) == pool.num_gpu_blocks, (
                "block accounting identity broken"
                f" (1 + {referenced} referenced + {free} free + {len(live)} held"
                f" != {pool.num_gpu_blocks})" + where
            )

            # 5. Usage stays a fraction. (4 is asserted at the point of return.)
            assert pool.get_usage() <= 1.0, "usage above 1.0" + where


def make_kv_cache_config(block_size: int, num_blocks: int) -> KVCacheConfig:
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["layer"],
                AttentionSpec(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            )
        ],
    )


def test_allocate_slots_returns_none_when_every_free_block_is_held():
    """The crash path: a full pool whose free blocks are all held.

    `allocate_slots` must report no capacity (the scheduler preempts) instead
    of admitting the request and then raising out of `_defer_held`.
    """
    block_size, num_blocks = 16, 8
    manager = KVCacheManager(
        make_kv_cache_config(block_size, num_blocks),
        max_model_len=2048,
        scheduler_block_size=block_size,
        hash_block_size=block_size,
        enable_caching=False,
    )
    usable_tokens = (num_blocks - 1) * block_size

    first = Request(
        request_id="first",
        prompt_token_ids=list(range(usable_tokens)),
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
    )
    first_blocks = manager.allocate_slots(first, usable_tokens)
    assert first_blocks is not None
    # The request finished and its blocks went back to the pool, but their
    # contents are still being copied out, so they are held.
    manager.block_pool.unpin_blocks(
        [block for group in first_blocks.blocks for block in group],
        on_reuse=lambda block: None,
        hold=lambda block: True,
    )
    assert manager.block_pool.get_num_free_blocks() == 0

    second = Request(
        request_id="second",
        prompt_token_ids=list(range(block_size)),
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
    )
    assert manager.allocate_slots(second, block_size) is None
