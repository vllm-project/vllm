# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DMA copy backend for GPU<->CPU block transfers."""

from __future__ import annotations

import queue
import threading

import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.v1.simple_kv_offload.cuda_mem_ops import (
    CU_MEMCPY_SRC_ACCESS_ORDER_ANY,
    CU_MEMCPY_SRC_ACCESS_ORDER_STREAM,
    BatchMemcpyParams,
    build_params,
    copy_blocks,
)

logger = init_logger(__name__)

# How long the copy thread waits on the store queue before looking for a load
# to do first. The thread is its own; this bounds a load's wait behind an idle
# store queue.
_POLL_S = 0.001


class CopyFailures:
    """What the copy thread saw fail: load block ids, store event indices.

    One object rather than a set per kind: the thread holds this object for its
    lifetime while the worker drains it, so the drained sets are always the
    live ones.
    """

    __slots__ = ("loads", "stores", "load_events", "lock")

    def __init__(self) -> None:
        self.loads: set[int] = set()
        self.stores: set[int] = set()
        self.load_events: set[int] = set()
        self.lock = threading.Lock()


class DmaCopyBackend:
    """cuMemcpyBatchAsync copy backend (background thread).

    Two FIFOs, because the two kinds of copy are not equally urgent: a
    **load** (a restore the scheduler is waiting on) outranks every **store**
    (a demotion copied ahead of need). Each class keeps its own order -- a
    store never overtakes an earlier store of the same block, and a load
    never overtakes an earlier load -- so the priority costs no correctness.
    """

    def __init__(self) -> None:
        self._store_params: BatchMemcpyParams | None = None
        self._load_params: BatchMemcpyParams | None = None
        self._load_stream: torch.cuda.Stream | None = None
        self._store_stream: torch.cuda.Stream | None = None
        self._load_queue: queue.SimpleQueue | None = None
        self._store_queue: queue.SimpleQueue | None = None
        self._thread: threading.Thread | None = None
        self._shutdown: bool = False
        # Copies that raised. A failed copy must not read as a landed one: the
        # scheduler needs the load block ids to recompute instead of trusting a
        # hole, and the store event indices to avoid caching data that was
        # never written. Written by the copy thread, drained by the worker.
        self._failures = CopyFailures()

    def init(
        self,
        gpu_caches: dict[str, torch.Tensor],
        cpu_caches: dict[str, torch.Tensor],
        device: torch.device,
        load_stream: torch.cuda.Stream,
        store_stream: torch.cuda.Stream,
    ) -> None:
        self._load_stream = load_stream
        self._store_stream = store_stream

        # Stores read the live KV cache -> STREAM (paired with the compute-done
        # wait in get_finished); loads read stable pinned host memory -> ANY.
        self._store_params = build_params(
            gpu_caches,
            cpu_caches,
            store_stream,
            src_access_order=CU_MEMCPY_SRC_ACCESS_ORDER_STREAM,
        )
        self._load_params = build_params(
            cpu_caches,
            gpu_caches,
            load_stream,
            src_access_order=CU_MEMCPY_SRC_ACCESS_ORDER_ANY,
        )

        self._load_queue = queue.SimpleQueue()
        self._store_queue = queue.SimpleQueue()
        self._thread = threading.Thread(
            target=self._copy_loop,
            args=(
                self._load_queue,
                self._store_queue,
                device,
                load_stream,
                store_stream,
                self._failures,
            ),
            daemon=True,
        )
        self._thread.start()

    def take_load_failures(self) -> set[int]:
        """Drain the block ids whose load copy failed (GPU blocks)."""
        with self._failures.lock:
            # Copy and clear in place: the background copy loop holds the
            # containing object, so rebinding a set would orphan later
            # failures.
            failed = set(self._failures.loads)
            self._failures.loads.clear()
            return failed

    def take_store_failures(self) -> set[int]:
        """Drain the event indices whose store copy failed."""
        with self._failures.lock:
            failed = set(self._failures.stores)
            self._failures.stores.clear()
            return failed

    def take_failed_load_events(self) -> set[int]:
        """Drain the event indices whose load copy failed.

        The worker maps these back to request ids, so a request whose restore
        never landed is reported as failed recving.
        """
        with self._failures.lock:
            failed = set(self._failures.load_events)
            self._failures.load_events.clear()
            return failed

    def launch_copy(
        self,
        src_blocks: list[int],
        dst_blocks: list[int],
        is_store: bool,
        event_idx: int,
        events_list: list[tuple[int, torch.Event]],
        wait_event: torch.Event | None = None,
    ) -> None:
        params = self._store_params if is_store else self._load_params
        q = self._store_queue if is_store else self._load_queue
        assert params is not None and q is not None
        q.put(
            (
                src_blocks,
                dst_blocks,
                params,
                is_store,
                event_idx,
                events_list,
                wait_event,
            )
        )

    def shutdown(self) -> None:
        if self._shutdown:
            return
        self._shutdown = True
        for q in (self._load_queue, self._store_queue):
            if q is not None:
                q.put(None)
        if self._thread is not None:
            self._thread.join(timeout=5.0)

    @staticmethod
    def _copy_loop(
        load_queue: queue.SimpleQueue,
        store_queue: queue.SimpleQueue,
        device: torch.device,
        load_stream: torch.cuda.Stream,
        store_stream: torch.cuda.Stream,
        failures: CopyFailures,
    ) -> None:
        current_platform.set_device(device)
        while True:
            # A restore waits on its load; nobody waits on a demotion. Both are
            # drained on each pass, so a load queued while the thread sits on
            # the store queue is picked up at once rather than behind the next
            # store -- blocking on the store queue alone would starve it.
            item = None
            while True:
                try:
                    item = load_queue.get_nowait()
                except queue.Empty:
                    try:
                        item = store_queue.get(timeout=_POLL_S)
                    except queue.Empty:
                        continue
                break
            if item is None:
                # Drain load work queued before the sentinel: shutdown must
                # not drop a read that the engine is already waiting on. A
                # second sentinel means the other queue is done too.
                try:
                    item = load_queue.get_nowait()
                except queue.Empty:
                    return
                if item is None:
                    return
            (
                src_blocks,
                dst_blocks,
                params,
                is_store,
                event_idx,
                events_list,
                wait_event,
            ) = item
            stream = store_stream if is_store else load_stream
            if wait_event is not None:
                stream.wait_event(wait_event)
            try:
                copy_blocks(src_blocks, dst_blocks, params)
                event = torch.Event()
                event.record(stream)
            except Exception:
                # A raise here used to end this thread, so every later copy
                # silently never completed and get_finished hung. Report the
                # blocks instead and complete the item: a record that stays
                # unrecorded queries complete, so no waiter blocks forever,
                # and the worker marks the blocks invalid so the engine
                # recomputes rather than resuming on a hole.
                logger.exception(
                    "KV copy failed (%s of %d blocks); reporting them invalid",
                    "store" if is_store else "load",
                    len(dst_blocks),
                )
                with failures.lock:
                    if is_store:
                        # Against the event, not the CPU blocks: the manager
                        # must drop the whole transfer, not cache part of it.
                        failures.stores.add(event_idx)
                    else:
                        failures.loads.update(dst_blocks)
                        failures.load_events.add(event_idx)
                event = torch.Event()
            events_list.append((event_idx, event))
