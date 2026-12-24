# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The copy path: failures are reported, not swallowed.

Copies run on a background thread. A raise there used to end the thread, so
every later copy silently never completed. Each failure is recorded instead: a
failed load is reported as failed recving so the request is recomputed, and a
failed store is reported to the manager so the transfer is dropped instead of
being cached.
"""

import queue
import threading
import time
from types import SimpleNamespace

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.sched.scheduler import Scheduler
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


class _FreeToPool:
    """The block freeing the manager does through the KV cache manager."""

    def __init__(self, pool: BlockPool) -> None:
        self._pool = pool

    def free_block_ids(self, block_ids: list[int]) -> None:
        self._pool.free_blocks([self._pool.blocks[bid] for bid in block_ids])

    def deprioritize_block_ids(self, block_ids: list[int]) -> None:
        """The lazy path reorders the free queue; these tests run eager."""


def make_scheduler(pool: BlockPool) -> SimpleCPUOffloadScheduler:
    """A scheduler manager with just the state the store path touches."""
    manager = SimpleCPUOffloadScheduler.__new__(SimpleCPUOffloadScheduler)
    manager._kv_cache_manager = _FreeToPool(pool)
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


def test_a_failure_through_the_backend_is_reported(monkeypatch):
    """`init()` must wire the copy loop to the reporting the worker reads.

    Both copy kinds go through the backend's own thread, so a loop started with
    a private failure object -- one no caller ever drains -- cannot pass: the
    GPU block ids and the store event index must come back out of the public
    accessors, and shutdown must stop the thread.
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
    """`shutdown()` must end the copy thread before anything else is copied.

    A sentinel the loop treated as "nothing dequeued yet" left it spinning, so
    every shutdown waited out its join timeout. The thread must exit on the
    sentinel and never pick up an item queued behind it.
    """
    copied: list[list[int]] = []

    def copy_blocks(src_blocks, dst_blocks, params):
        copied.append(list(dst_blocks))

    monkeypatch.setattr(cb, "copy_blocks", copy_blocks)
    monkeypatch.setattr(cb, "build_params", lambda *args, **kwargs: object())
    monkeypatch.setattr(cb.current_platform, "set_device", lambda device: None)
    monkeypatch.setattr(
        cb.torch, "Event", lambda: SimpleNamespace(record=lambda stream: None)
    )

    backend = cb.DmaCopyBackend()
    backend.init({}, {}, "cpu", None, None)
    events: list = []
    backend.launch_copy([1], [11], is_store=False, event_idx=0, events_list=events)
    backend.shutdown()

    assert backend._thread is not None
    assert not backend._thread.is_alive()
    assert copied == [[11]]

    # The thread is gone, so a copy queued after `shutdown()` is never run.
    backend.launch_copy([2], [12], is_store=False, event_idx=1, events_list=events)
    time.sleep(0.05)
    assert copied == [[11]]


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
    q: queue.SimpleQueue = queue.SimpleQueue()
    events: list = []
    caught: list[BaseException] = []

    def run() -> None:
        try:
            cb.DmaCopyBackend._copy_loop(q, "cpu", None, None, backend._failures)
        except BaseException as exc:  # noqa: BLE001 - surfaced below
            caught.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    # A store (is_store=True) of GPU blocks 1, 2 into CPU blocks 21, 22.
    q.put(([1, 2], [21, 22], None, True, 7, events, None))
    q.put(None)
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
    # The CPU blocks are back in the pool, so nothing treats the failed
    # transfer as pending.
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


def worker_with_a_failed_load(num_groups: int) -> SimpleCPUOffloadWorker:
    """A worker holding one failed load of "r0" onto GPU blocks 11, 12."""
    backend = cb.DmaCopyBackend()
    backend._failures.loads.update({11, 12})
    backend._failures.load_events.add(0)

    worker = SimpleCPUOffloadWorker.__new__(SimpleCPUOffloadWorker)
    worker._backend = backend
    worker._load_events = []
    worker._load_hwm = -1
    worker._pending_load_event_indices = {0}
    worker._load_event_to_reqs = {0: ["r0"]}
    worker._failed_recving_req_ids = set()
    worker.kv_cache_config = SimpleNamespace(
        kv_cache_groups=[object() for _ in range(num_groups)]
    )
    return worker


def scheduler_handles_block_errors(worker: SimpleCPUOffloadWorker) -> set[str]:
    """Run the scheduler's block-level handler on what this worker reports."""
    block_ids = worker.get_block_ids_with_load_errors()
    if not block_ids:
        return set()
    scheduler = SimpleNamespace(kv_cache_config=worker.kv_cache_config)
    return Scheduler._handle_invalid_blocks(scheduler, block_ids, {})


def test_a_failed_load_on_a_multi_group_model_fails_the_request():
    """A failed load is one report, and it survives a two-group model.

    The scheduler raises on block-level load errors once a model has more than
    one KV cache group, since block ids are only unique within a group. A load
    that reported its request and its blocks would therefore drop the step
    instead of failing the request.
    """
    worker = worker_with_a_failed_load(num_groups=2)

    _, finished_recving = worker.get_finished(set())

    # The request fails, through the channel the scheduler acts on first.
    assert finished_recving == {"r0"}
    assert worker.take_failed_recving() == {"r0"}
    # Nothing rides in invalid_block_ids, so the block-level handler is never
    # reached for this connector's output.
    assert scheduler_handles_block_errors(worker) == set()


def test_a_failed_load_on_a_single_group_model_is_reported_once():
    """A single-group model reports the failure once, not through both channels.

    The scheduler acts on failed_recving first, so a block-level report of the
    same failure adds a second report of one failure.
    """
    worker = worker_with_a_failed_load(num_groups=1)

    _, finished_recving = worker.get_finished(set())

    assert finished_recving == {"r0"}
    assert worker.take_failed_recving() == {"r0"}
    # The block ids are drained so the backend cannot accumulate them, and
    # they are not reported a second time.
    assert worker.get_block_ids_with_load_errors() == set()
    assert worker._backend._failures.loads == set()


class _RaisingRecordEvent:
    """An event whose `record` raises after the copy has been queued."""

    def __init__(self, log: list[str]) -> None:
        self._log = log

    def record(self, stream: object) -> None:
        self._log.append("record")
        raise RuntimeError("record failed")

    def query(self) -> bool:
        return True


class _LoggingStream:
    """A stream that logs the synchronise the failure path must issue."""

    def __init__(self, log: list[str]) -> None:
        self._log = log

    def synchronize(self) -> None:
        self._log.append("synchronize")


class _LoggingBlockIds(set):
    """A failed-load set that logs when the failure reaches it."""

    def __init__(self, log: list[str]) -> None:
        super().__init__()
        self._log = log

    def update(self, block_ids) -> None:
        self._log.append("recorded")
        super().update(block_ids)


def test_a_raising_event_record_does_not_leave_the_copy_in_flight(monkeypatch):
    """A record that raises must not leave the copy writing reused blocks.

    `copy_blocks` queues device work before `event.record` runs, so reporting
    the load failed with that work still in flight lets the engine recompute
    into blocks the DMA is writing. The stream is waited out before the
    failure is visible, using the stream because the failed record leaves no
    event to wait on.
    """
    log: list[str] = []

    def copy_blocks(src_blocks, dst_blocks, params):
        log.append("copy")

    monkeypatch.setattr(cb, "copy_blocks", copy_blocks)
    monkeypatch.setattr(cb.current_platform, "set_device", lambda device: None)
    monkeypatch.setattr(cb.torch, "Event", lambda: _RaisingRecordEvent(log))

    failures = cb.CopyFailures()
    failures.loads = _LoggingBlockIds(log)  # type: ignore[assignment]
    q: queue.SimpleQueue = queue.SimpleQueue()
    events: list = []
    caught: list[BaseException] = []

    def run() -> None:
        try:
            cb.DmaCopyBackend._copy_loop(
                q,
                "cpu",
                _LoggingStream(log),
                None,
                failures,
            )
        except BaseException as exc:  # noqa: BLE001 - surfaced below
            caught.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    # A load (is_store=False) of CPU blocks 1, 2 into GPU blocks 11, 12.
    q.put(([1, 2], [11, 12], None, False, 0, events, None))
    q.put(None)
    thread.join(timeout=10.0)

    assert not caught, caught
    assert not thread.is_alive()

    # The blocks are reported, so the request is recomputed rather than
    # resumed on a hole, and the item still completes for any waiter.
    assert failures.loads == {11, 12}
    assert failures.load_events == {0}
    assert events and events[0][0] == 0
    # The queued copy is waited out first: the synchronise precedes the report.
    assert log == ["copy", "record", "synchronize", "recorded"]


def test_a_store_copy_failure_is_recorded_as_a_store_failure(monkeypatch):
    """A failed store is recorded against its event, not as a failed load.

    The store and load branches share one handler, so a store that raised must
    land in the store set keyed by event index. Recording it as a load would
    report block ids the manager never asked about and leave the transfer
    reading as landed.
    """

    def boom(src_blocks, dst_blocks, params):
        raise RuntimeError("dma failed")

    monkeypatch.setattr(cb, "copy_blocks", boom)
    monkeypatch.setattr(cb.current_platform, "set_device", lambda device: None)
    monkeypatch.setattr(cb.torch, "Event", _FailedEvent)

    failures = cb.CopyFailures()
    q: queue.SimpleQueue = queue.SimpleQueue()
    events: list = []
    caught: list[BaseException] = []

    def run() -> None:
        try:
            cb.DmaCopyBackend._copy_loop(q, "cpu", None, None, failures)
        except BaseException as exc:  # noqa: BLE001 - surfaced below
            caught.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    # A store (is_store=True) of GPU blocks 1, 2 into CPU blocks 21, 22.
    q.put(([1, 2], [21, 22], None, True, 7, events, None))
    q.put(None)
    thread.join(timeout=10.0)

    assert not caught, caught
    assert not thread.is_alive()
    # The event index is the store failure; nothing is reported as a load.
    assert failures.stores == {7}
    assert failures.loads == set()
    assert failures.load_events == set()
    assert events and events[0][0] == 7


class _RaisingSynchroniseStream:
    """A stream whose synchronise raises, as a lost context does."""

    def synchronize(self) -> None:
        raise RuntimeError("synchronise failed")


def test_a_raising_synchronise_still_records_the_failure(monkeypatch):
    """A synchronise that raises must not stop the failure being recorded.

    The failure path waits the stream out before reporting, and that wait can
    itself raise. Propagating would end the copy thread and strand every later
    copy, so the failure is recorded anyway and the next item still runs.
    """
    copied: list[list[int]] = []

    def copy_blocks(src_blocks, dst_blocks, params):
        copied.append(list(dst_blocks))
        if len(copied) == 1:
            raise RuntimeError("dma failed")

    monkeypatch.setattr(cb, "copy_blocks", copy_blocks)
    monkeypatch.setattr(cb.current_platform, "set_device", lambda device: None)
    monkeypatch.setattr(
        cb.torch, "Event", lambda: SimpleNamespace(record=lambda stream: None)
    )

    failures = cb.CopyFailures()
    q: queue.SimpleQueue = queue.SimpleQueue()
    events: list = []
    caught: list[BaseException] = []

    def run() -> None:
        try:
            cb.DmaCopyBackend._copy_loop(
                q, "cpu", _RaisingSynchroniseStream(), None, failures
            )
        except BaseException as exc:  # noqa: BLE001 - surfaced below
            caught.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    q.put(([1, 2], [11, 12], None, False, 0, events, None))
    q.put(([3], [13], None, False, 1, events, None))
    q.put(None)
    thread.join(timeout=10.0)

    assert not caught, caught
    assert not thread.is_alive()
    # The failure is recorded despite the raising synchronise.
    assert failures.loads == {11, 12}
    assert failures.load_events == {0}
    # The thread survived it and copied the item queued behind it.
    assert copied == [[11, 12], [13]]
    assert [event_idx for event_idx, _ in events] == [0, 1]


def test_a_failed_copy_constructs_one_event(monkeypatch):
    """The failure path must not build a second event.

    A construction inside the handler can raise, and a raise there ends the
    copy thread before the item is appended, so `get_finished` waits forever.
    The one event built before the copy serves the shipped path.
    """
    built: list[object] = []

    def record(stream: object) -> None:
        raise RuntimeError("record failed")

    def make_event():
        event = SimpleNamespace(record=record, query=lambda: True)
        built.append(event)
        return event

    monkeypatch.setattr(cb, "copy_blocks", lambda *args: None)
    monkeypatch.setattr(cb.current_platform, "set_device", lambda device: None)
    monkeypatch.setattr(cb.torch, "Event", make_event)

    failures = cb.CopyFailures()
    q: queue.SimpleQueue = queue.SimpleQueue()
    events: list = []
    caught: list[BaseException] = []

    def run() -> None:
        try:
            cb.DmaCopyBackend._copy_loop(q, "cpu", None, None, failures)
        except BaseException as exc:  # noqa: BLE001 - surfaced below
            caught.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    q.put(([1, 2], [11, 12], None, False, 0, events, None))
    q.put(None)
    thread.join(timeout=10.0)

    assert not caught, caught
    assert not thread.is_alive()
    # One event, built before the copy, and it is the one the item appends.
    assert len(built) == 1
    assert events and events[0][1] is built[0]


def test_a_raising_event_constructor_does_not_kill_the_copy_loop(monkeypatch):
    """A raising `torch.Event()` must leave the copy loop running.

    The construction runs on the copy thread, so a raise there strands every
    later copy and leaves `get_finished` waiting on an item that never
    completes. The item completes with the sentinel and the failure is
    recorded so the blocks are recomputed rather than resumed.
    """
    copied: list[list[int]] = []

    def copy_blocks(src_blocks, dst_blocks, params):
        copied.append(list(dst_blocks))

    def make_event():
        raise RuntimeError("no event")

    monkeypatch.setattr(cb, "copy_blocks", copy_blocks)
    monkeypatch.setattr(cb.current_platform, "set_device", lambda device: None)
    monkeypatch.setattr(cb.torch, "Event", make_event)

    failures = cb.CopyFailures()
    q: queue.SimpleQueue = queue.SimpleQueue()
    events: list = []
    caught: list[BaseException] = []

    def run() -> None:
        try:
            cb.DmaCopyBackend._copy_loop(q, "cpu", None, None, failures)
        except BaseException as exc:  # noqa: BLE001 - surfaced below
            caught.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    q.put(([1, 2], [11, 12], None, False, 0, events, None))

    deadline = time.monotonic() + 10.0
    while not events and time.monotonic() < deadline:
        time.sleep(0.01)

    # Still running after the raise: the loop took the next item, not the exit.
    assert thread.is_alive()

    q.put(None)
    thread.join(timeout=10.0)

    assert not caught, caught
    assert not thread.is_alive()
    # The item completes on the sentinel, so no waiter blocks on it forever.
    assert [event_idx for event_idx, _ in events] == [0]
    assert events[0][1].query()
    assert copied == []
    assert failures.loads == {11, 12}
    assert failures.load_events == {0}
