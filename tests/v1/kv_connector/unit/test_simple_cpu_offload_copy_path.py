# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The copy path: failures are reported, not swallowed.

Copies run on a background thread. A raise there used to end the thread, so
every later copy silently never completed. Each failure is recorded instead: a
failed load reports its GPU block ids to the engine as invalid so the request
is recomputed, and a failed store is reported to the manager so the transfer is
dropped instead of being cached.
"""

import queue
import threading
import time

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.simple_kv_offload import copy_backend as cb
from vllm.v1.simple_kv_offload.manager import (
    BoundaryStoreStats,
    SimpleCPUOffloadScheduler,
    TransferMeta,
)
from vllm.v1.simple_kv_offload.metadata import SimpleCPUOffloadWorkerMetadata
from vllm.v1.simple_kv_offload.worker import SimpleCPUOffloadWorker


def make_pool(num_blocks: int = 8) -> BlockPool:
    return BlockPool(num_blocks, enable_caching=False, hash_block_size=16)


def make_scheduler(pool: BlockPool) -> SimpleCPUOffloadScheduler:
    """A scheduler manager with just the state the store path touches."""
    manager = SimpleCPUOffloadScheduler.__new__(SimpleCPUOffloadScheduler)
    manager._gpu_block_pool = pool
    manager._lazy_mode = False
    return manager


def free_ids(pool: BlockPool) -> list[int]:
    return [block.block_id for block in pool.free_block_queue.iter_blocks_after(None)]


def queued_store(pool: BlockPool, num_blocks: int) -> list[int]:
    """Take blocks, pin them for a transfer, and queue their store."""
    blocks = pool.get_new_blocks(num_blocks)
    pool.touch(blocks)  # the transfer pin, as prepare_store_specs takes it
    return [block.block_id for block in blocks]


class _FailedEvent:
    """Stands in for the event a failed copy leaves unrecorded."""

    def record(self, stream: object) -> None:
        raise AssertionError("a failed copy must not record its event")

    def query(self) -> bool:
        return True


def test_a_failure_through_the_backends_own_queues_is_reported(monkeypatch):
    """`init()` must wire the copy loop to the reporting the worker reads.

    Both copy kinds go through the backend's own queues and its own thread, so
    a loop started with a private failure object -- one no caller ever drains
    -- cannot pass: the GPU block ids and the store event index must come back
    out of the public accessors, and shutdown must stop the thread.
    """

    def boom(src_blocks, dst_blocks, params):
        raise RuntimeError("dma failed")

    monkeypatch.setattr(cb, "copy_blocks", boom)
    monkeypatch.setattr(cb, "build_params", lambda *args, **kwargs: object())
    monkeypatch.setattr(cb.current_platform, "set_device", lambda device: None)
    monkeypatch.setattr(cb.torch, "Event", _FailedEvent)

    backend = cb.DmaCopyBackend()
    backend.init({}, {}, "cpu", None, None)
    events: list = []
    backend.launch_copy(
        [1, 2], [11, 12], is_store=False, event_idx=0, events_list=events
    )
    backend.launch_copy(
        [1, 2], [21, 22], is_store=True, event_idx=7, events_list=events
    )

    deadline = time.monotonic() + 10.0
    while len(events) < 2 and time.monotonic() < deadline:
        time.sleep(0.01)

    # Both items still complete, so no waiter blocks on a copy that failed.
    assert {event_idx for event_idx, _ in events} == {0, 7}
    assert backend.take_load_failures() == {11, 12}
    assert backend.take_store_failures() == {7}

    backend.shutdown()
    assert backend._thread is not None
    assert not backend._thread.is_alive()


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
    manager._store_event_failed = set()
    manager._abandoned_store_event_to_blocks = {}
    manager._abandoned_reqs_to_load = {}
    manager.boundary_store_stats = BoundaryStoreStats()
    manager._boundary_stats_snapshot = BoundaryStoreStats()
    return manager


def test_a_failure_after_a_poll_is_still_reported():
    """Taking the failures must not orphan the set the copy loop writes to.

    The loop holds a reference to the set captured at `init()`; if
    `take_load_failures` rebinds the attribute instead of clearing it in
    place, every later failure lands in a set nobody reads.
    """
    backend = cb.DmaCopyBackend()
    loop_set = backend._failures.loads  # what the background loop holds

    loop_set.update({11, 12})
    assert backend.take_load_failures() == {11, 12}

    loop_set.update({13})  # the loop keeps writing to its own reference

    assert backend.take_load_failures() == {13}


def test_the_shutdown_sentinel_ends_the_copy_loop(monkeypatch):
    """A None sentinel must stop the loop, not spin on it.

    `while item is None:` treated the sentinel as "nothing dequeued yet", so
    the loop never exited and every shutdown waited out its join timeout. The
    thread's own exception is captured so a crash cannot pass this test.
    """
    monkeypatch.setattr(cb.current_platform, "set_device", lambda device: None)
    load_queue: queue.SimpleQueue = queue.SimpleQueue()
    store_queue: queue.SimpleQueue = queue.SimpleQueue()
    caught: list[BaseException] = []

    def run() -> None:
        try:
            cb.DmaCopyBackend._copy_loop(
                load_queue, store_queue, "cpu", None, None, cb.CopyFailures()
            )
        except BaseException as exc:  # noqa: BLE001 - surfaced below
            caught.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    # `shutdown()` sends one sentinel per queue; draining must not pop the
    # second one and try to unpack it.
    load_queue.put(None)
    store_queue.put(None)
    thread.join(timeout=2.0)

    assert not caught, caught
    assert not thread.is_alive()


def test_the_shutdown_handles_a_sentinel_on_both_queues(monkeypatch):
    """Both queues get a sentinel; the drain path must not unpack the second."""
    monkeypatch.setattr(cb.current_platform, "set_device", lambda device: None)
    load_queue: queue.SimpleQueue = queue.SimpleQueue()
    store_queue: queue.SimpleQueue = queue.SimpleQueue()
    caught: list[BaseException] = []

    def run() -> None:
        try:
            cb.DmaCopyBackend._copy_loop(
                load_queue, store_queue, "cpu", None, None, cb.CopyFailures()
            )
        except BaseException as exc:  # noqa: BLE001 - surfaced below
            caught.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    load_queue.put(None)  # load sentinel lands first, then the store one
    store_queue.put(None)
    thread.join(timeout=2.0)

    assert not caught, caught
    assert not thread.is_alive()


def test_a_failed_store_is_reported_not_completed(monkeypatch):
    """A store copy that raises must not read as a landed store.

    The copy thread used to record load failures only, so a failed store
    completed its event anyway and the manager cached CPU blocks that never
    received the data. The event index must reach the worker, so the manager
    can drop the transfer instead of hashing it.
    """

    def boom(src_blocks, dst_blocks, params):
        raise RuntimeError("dma failed")

    monkeypatch.setattr(cb, "copy_blocks", boom)
    monkeypatch.setattr(cb.current_platform, "set_device", lambda device: None)
    monkeypatch.setattr(cb.torch, "Event", _FailedEvent)

    backend = cb.DmaCopyBackend()
    load_queue: queue.SimpleQueue = queue.SimpleQueue()
    store_queue: queue.SimpleQueue = queue.SimpleQueue()
    events: list = []
    caught: list[BaseException] = []

    def run() -> None:
        try:
            cb.DmaCopyBackend._copy_loop(
                load_queue, store_queue, "cpu", None, None, backend._failures
            )
        except BaseException as exc:  # noqa: BLE001 - surfaced below
            caught.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    # A store (is_store=True) of GPU blocks 1, 2 into CPU blocks 21, 22.
    store_queue.put(([1, 2], [21, 22], None, True, 7, events, None))
    store_queue.put(None)
    thread.join(timeout=10.0)

    assert not caught, caught
    assert not thread.is_alive()

    # The item still completes: no waiter blocks on a store that will never
    # land, and the failure is recorded against the event, not the CPU blocks.
    assert events and events[0][0] == 7
    assert backend._failures.loads == set()

    worker = SimpleCPUOffloadWorker.__new__(SimpleCPUOffloadWorker)
    worker._backend = backend
    worker._store_events = events
    worker._store_hwm = -1
    worker._pending_store_event_indices = {7}
    worker._completed_store_events = {}
    worker._failed_store_events = {}
    worker._store_failures = set()

    meta = worker.build_connector_worker_meta()

    assert meta is not None
    assert meta.completed_store_events == {}
    assert meta.failed_store_events == {7: 1}
    # Reported once, not on every step.
    assert backend.take_store_failures() == set()


def make_completion_scheduler(gpu_pool: BlockPool, cpu_pool: BlockPool):
    """A scheduler manager with the state a store completion walks over."""
    manager = make_scheduler(gpu_pool)
    manager.cpu_block_pool = cpu_pool
    manager._store_event_to_blocks = {}
    manager._abandoned_store_event_to_blocks = {}
    manager._store_event_pending_counts = {}
    manager._store_event_to_reqs = {}
    manager._store_event_failed = set()
    # A single worker: one report is a whole event, so it can be processed at
    # once. Multi-rank aggregation is covered separately.
    manager._expected_worker_count = 1
    manager._in_flight_store_gpu_blocks = set()
    manager._reqs_to_store = {}
    manager._pending_finished_stores = {}
    manager.enable_kv_cache_events = False
    return manager


def test_a_failed_store_leaves_no_cached_blocks():
    """A failed store releases its refs without making the CPU blocks cached."""
    gpu_pool = make_pool(4)
    cpu_pool = make_pool(4)
    manager = make_completion_scheduler(gpu_pool, cpu_pool)

    gpu_ids = queued_store(gpu_pool, 2)
    cpu_ids = [block.block_id for block in cpu_pool.get_new_blocks(2)]
    manager._store_event_to_blocks[3] = TransferMeta(
        gpu_block_ids=gpu_ids, cpu_block_ids=cpu_ids
    )

    meta = SimpleCPUOffloadWorkerMetadata(
        completed_store_events={}, failed_store_events={3: 1}
    )  # noqa: E501
    manager.update_connector_output(KVConnectorOutput(kv_connector_worker_meta=meta))

    # Nothing was hashed, so no restore can find a block that never arrived.
    assert all(block.block_hash is None for block in cpu_pool.blocks)
    assert not cpu_pool.cached_block_hashes_by_block
    # The CPU blocks are back in the pool and the GPU blocks lost their
    # transfer pin, so neither tier treats the failed transfer as pending.
    assert set(cpu_ids) <= set(free_ids(cpu_pool))
    assert cpu_pool.get_num_free_blocks() == 3  # every block but the null one
    assert not manager.has_pending_stores()


class _PollEvent:
    """A stream event that completes only when a test says so."""

    def __init__(self, done: bool = False) -> None:
        self.done = done

    def query(self) -> bool:
        return self.done


def test_a_failure_behind_an_in_flight_store_is_not_lost():
    """A drained failure survives an earlier in-flight store.

    The poll stops at the first incomplete store, so a failure recorded for a
    later event must be held until that event is polled. Dropping it with the
    local set reports the failed store as a completion on the next step.
    """
    backend = cb.DmaCopyBackend()
    backend._failures.stores.update({7})
    in_flight = _PollEvent()
    failed = _PollEvent(done=True)  # store 7 failed and completed

    worker = SimpleCPUOffloadWorker.__new__(SimpleCPUOffloadWorker)
    worker._backend = backend
    worker._store_events = [(5, in_flight), (7, failed)]
    worker._store_hwm = -1
    worker._pending_store_event_indices = {5, 7}
    worker._completed_store_events = {}
    worker._failed_store_events = {}
    worker._store_failures = set()

    # Event 5 is still copying, so nothing is reported yet.
    assert worker.build_connector_worker_meta() is None

    in_flight.done = True
    meta = worker.build_connector_worker_meta()

    assert meta is not None
    assert meta.failed_store_events == {7: 1}
    assert 7 not in meta.completed_store_events
    assert backend.take_store_failures() == set()


class _FailureThenEvent:
    """A store event whose failure is recorded just before it completes.

    This is the copy thread's order: the failure index goes into the backend's
    failure set first, the completing event is appended second. A drain that
    runs before the poll therefore misses it.
    """

    def __init__(self, backend: cb.DmaCopyBackend, event_idx: int) -> None:
        self._backend = backend
        self._event_idx = event_idx
        self._done = False

    def query(self) -> bool:
        if not self._done:
            with self._backend._failures.lock:
                self._backend._failures.stores.add(self._event_idx)
            self._done = True
        return True


def test_a_failure_recorded_by_the_poll_is_reported_as_failed():
    """A failure recorded between the drain and the poll is not a completion.

    The drain cannot run before the poll: a copy that fails while the poll is
    running has its index recorded first and its event appended second, so an
    earlier drain misses the failure and the event reads as a success.
    """
    backend = cb.DmaCopyBackend()
    worker = SimpleCPUOffloadWorker.__new__(SimpleCPUOffloadWorker)
    worker._backend = backend
    worker._store_events = [(7, _FailureThenEvent(backend, 7))]
    worker._store_hwm = -1
    worker._pending_store_event_indices = {7}
    worker._completed_store_events = {}
    worker._failed_store_events = {}
    worker._store_failures = set()

    meta = worker.build_connector_worker_meta()

    assert meta is not None
    assert meta.failed_store_events == {7: 1}
    assert meta.completed_store_events == {}
    assert backend.take_store_failures() == set()


def test_a_failure_with_no_pending_event_is_still_reported():
    """A failure whose event index is no longer pending is not stranded.

    An index left behind by an earlier misclassification must still reach the
    engine, or the store reads as landed and nobody is told it failed.
    """
    backend = cb.DmaCopyBackend()
    worker = SimpleCPUOffloadWorker.__new__(SimpleCPUOffloadWorker)
    worker._backend = backend
    worker._store_events = []
    worker._store_hwm = -1
    worker._pending_store_event_indices = set()
    worker._completed_store_events = {}
    worker._failed_store_events = {}
    worker._store_failures = {7}

    meta = worker.build_connector_worker_meta()

    assert meta is not None
    assert meta.failed_store_events == {7: 1}
    assert meta.completed_store_events == {}
    # Reported once, not on every step.
    assert worker.build_connector_worker_meta() is None
