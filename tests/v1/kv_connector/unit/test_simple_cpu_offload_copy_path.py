# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The copy path: a block being copied out is held, not pinned.

A store copies a GPU block to the CPU tier. The block must not be handed to a
new request while that copy is in flight, and it must go back to the allocator
when the copy lands or fails. The offload scheduler expresses the first half
with `BlockPool.unpin_blocks(..., hold=...)`: the pool counts the block free
again, and skips it until `release_hold()`. A failed copy must not read as a
landed one -- its block ids go to the engine as invalid.
"""

import queue
import threading

from vllm.distributed.kv_transfer.kv_connector.v1.simple_cpu_offload_connector import (  # noqa: E501
    SimpleCPUOffloadConnector,
)
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.simple_kv_offload import copy_backend as cb
from vllm.v1.simple_kv_offload.manager import (
    BoundaryStoreStats,
    SimpleCPUOffloadScheduler,
    TransferMeta,
)
from vllm.v1.simple_kv_offload.worker import SimpleCPUOffloadWorker


def make_pool(num_blocks: int = 8) -> BlockPool:
    return BlockPool(num_blocks, enable_caching=False, hash_block_size=16)


def make_scheduler(pool: BlockPool) -> SimpleCPUOffloadScheduler:
    """A scheduler manager with just the state the store hold needs."""
    manager = SimpleCPUOffloadScheduler.__new__(SimpleCPUOffloadScheduler)
    manager._gpu_block_pool = pool
    manager._lazy_mode = False
    manager._store_held_gpu_blocks = set()
    return manager


def free_ids(pool: BlockPool) -> list[int]:
    return [block.block_id for block in pool.free_block_queue.iter_blocks_after(None)]


def queued_store(pool: BlockPool, num_blocks: int) -> list[int]:
    """Take blocks, pin them for a transfer, and queue their store."""
    blocks = pool.get_new_blocks(num_blocks)
    pool.touch(blocks)  # the transfer pin, as prepare_store_specs takes it
    return [block.block_id for block in blocks]


def test_a_block_being_copied_is_not_handed_out_mid_copy():
    """The store's block is free but held, so no request gets it."""
    pool = make_pool()
    manager = make_scheduler(pool)
    block_ids = queued_store(pool, 3)
    # Queue the store: the transfer pin becomes a hold, so the blocks count as
    # free while the copy is in flight.
    manager._hold_store_blocks(block_ids)
    # The request finishes and releases its own refs.
    pool.unpin_blocks(
        [pool.blocks[block_id] for block_id in block_ids],
        on_reuse=lambda block: None,
    )

    assert set(block_ids) <= set(free_ids(pool))

    got = pool.get_new_blocks(1)

    assert got[0].block_id not in set(block_ids)


def test_the_hold_is_released_when_the_copy_lands():
    """A landed copy drops the hold and the block is allocatable again."""
    pool = make_pool()
    manager = make_scheduler(pool)
    block_ids = queued_store(pool, 2)
    manager._hold_store_blocks(block_ids)
    blocks = [pool.blocks[block_id] for block_id in block_ids]
    pool.unpin_blocks(blocks, on_reuse=lambda block: None)

    # The store event completes: the hold is dropped, nothing is freed twice.
    manager._finish_gpu_store_blocks(block_ids)

    assert manager._store_held_gpu_blocks == set()
    assert pool._reuse_holds == {}

    # The released blocks go to the back of the free queue, so they are not
    # necessarily the next two handed out; drain until they appear.
    handed: set[int] = set()
    for _ in range(pool.get_num_free_blocks()):
        handed |= {block.block_id for block in pool.get_new_blocks(1)}
    assert set(block_ids) <= handed


class _FailedEvent:
    """Stands in for the event a failed copy leaves unrecorded."""

    def record(self, stream: object) -> None:
        raise AssertionError("a failed copy must not record its event")

    def query(self) -> bool:
        return True


def test_a_failed_copy_reports_the_block_and_drops_the_hold(monkeypatch):
    """A raising copy reports its blocks and releases the hold it took."""

    def boom(src_blocks, dst_blocks, params):
        raise RuntimeError("dma failed")

    monkeypatch.setattr(cb, "copy_blocks", boom)
    monkeypatch.setattr(cb.current_platform, "set_device", lambda device: None)
    monkeypatch.setattr(cb.torch, "Event", _FailedEvent)

    backend = cb.DmaCopyBackend()
    load_queue: queue.SimpleQueue = queue.SimpleQueue()
    store_queue: queue.SimpleQueue = queue.SimpleQueue()
    failures: set[int] = set()
    events: list = []
    thread = threading.Thread(
        target=cb.DmaCopyBackend._copy_loop,
        args=(
            load_queue,
            store_queue,
            "cpu",
            None,
            None,
            failures,
            threading.Lock(),
        ),
        daemon=True,
    )
    thread.start()
    # A load (is_store=False) whose destination GPU blocks are 11 and 12.
    load_queue.put(([1, 2], [11, 12], None, False, 0, events, None))
    store_queue.put(None)
    thread.join(timeout=10.0)

    # The item completed, so no waiter blocks forever.
    assert events and events[0][0] == 0

    # The loop reports into the failure set it was given; the connector reads
    # the backend's drained set. Hand the loop's failures to the backend the
    # connector will read, exactly as the worker does on a real failure.
    backend._load_failures |= failures

    worker = SimpleCPUOffloadWorker.__new__(SimpleCPUOffloadWorker)
    worker._backend = backend
    connector = SimpleCPUOffloadConnector.__new__(SimpleCPUOffloadConnector)
    connector.worker_handler = worker

    assert failures == {11, 12}
    assert connector.get_block_ids_with_load_errors() == {11, 12}
    # Drained: a block id is reported once, not on every step.
    assert connector.get_block_ids_with_load_errors() == set()

    # A failed store still completes its transfer, so the hold it took on the
    # GPU blocks is dropped and they are allocatable again.
    pool = make_pool()
    manager = make_scheduler(pool)
    block_ids = queued_store(pool, 2)
    manager._hold_store_blocks(block_ids)
    blocks = [pool.blocks[block_id] for block_id in block_ids]
    pool.unpin_blocks(blocks, on_reuse=lambda block: None)
    manager._finish_gpu_store_blocks(block_ids)
    assert manager._store_held_gpu_blocks == set()
    got = pool.get_new_blocks(2)
    handed = {block.block_id for block in got}
    for _ in range(pool.get_num_free_blocks()):
        handed |= {block.block_id for block in pool.get_new_blocks(1)}
    assert set(block_ids) <= handed


def make_reset_scheduler(pool: BlockPool) -> SimpleCPUOffloadScheduler:
    """A scheduler manager with the state `reset()` walks over left empty."""
    manager = make_scheduler(pool)
    manager._pending_cpu_hits = {}
    manager._pending_local_hits = {}
    manager._store_event_to_blocks = {}
    manager._pending_finished_stores = {}
    manager._in_flight_store_gpu_blocks = set()
    manager._reqs_to_load = {}
    manager._reqs_to_store = {}
    manager._store_event_to_reqs = {}
    manager._store_event_pending_counts = {}
    manager._abandoned_store_event_to_blocks = {}
    manager._abandoned_reqs_to_load = {}
    manager.boundary_store_stats = BoundaryStoreStats()
    manager._boundary_stats_snapshot = BoundaryStoreStats()
    return manager


def test_reset_keeps_the_hold_of_an_abandoned_store():
    """A store abandoned by reset() still owns its hold, so the DMA that
    reports in later drops the hold instead of freeing the blocks again."""
    pool = make_pool()
    manager = make_reset_scheduler(pool)
    block_ids = queued_store(pool, 2)
    manager._hold_store_blocks(block_ids)
    pool.unpin_blocks(
        [pool.blocks[block_id] for block_id in block_ids],
        on_reuse=lambda block: None,
    )
    manager._store_event_to_blocks[0] = TransferMeta(
        gpu_block_ids=block_ids, cpu_block_ids=[]
    )
    manager._store_event_pending_counts = {0: 1}

    assert manager.reset() is False  # the copy may still be reading them
    assert all(block_id in pool._reuse_holds for block_id in block_ids)

    # The abandoned store reports completion: one release, no second free.
    manager._finish_gpu_store_blocks(block_ids)

    assert [pool.blocks[block_id].ref_cnt for block_id in block_ids] == [0, 0]
    assert manager._store_held_gpu_blocks == set()
    assert pool._reuse_holds == {}
