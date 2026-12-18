# SPDX-License-Identifier: Apache-2.0
"""Independent enqueue notifications; all payload memory and GET live in Worker."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import islice

import zmq

from vllm.logger import init_logger

from .data import TensorSpec
from .loading import StoreLoadWorker
from .prefetch import EmbeddingPrefetchBuffer
from .scheduler_prefetch import SchedulerEmbeddingPrefetch

logger = init_logger(__name__)


def notification_address(control_addr):
    identity = hashlib.sha256(control_addr.encode()).hexdigest()[:32]
    return "ipc://@vllm-ec-prefetch-" + identity


def encode_candidates(candidates):
    return [
        [
            request,
            [
                [key, list(spec.shape), spec.dtype, spec.nbytes]
                for key, spec in outputs.items()
            ],
        ]
        for request, outputs in candidates.items()
    ]


def decode_candidates(rows):
    if sum(len(items) for _, items in rows) > 128 * 1024:
        raise ValueError("Oversized prefetch notification")
    return {
        request: {
            key: TensorSpec(tuple(shape), dtype, nbytes)
            for key, shape, dtype, nbytes in items
        }
        for request, items in rows
    }


class PrefetchNotifier:
    """Ordered incremental events; acknowledgements never block enqueue.

    Only ADD/PRIORITY may decline optional speculation under byte backpressure.
    CANCEL and RESET are never dropped. No candidate registry or snapshots.
    """

    def __init__(self, address, timeout_s=30, max_pending_bytes=8 * 1024**2):
        self.address, self.timeout_s = address, timeout_s
        self.max_pending_bytes = max_pending_bytes
        self._condition = threading.Condition()
        self._sequence = self._ack = self._pending_bytes = 0
        self._queue = deque()
        self._closed = False
        self._error = None
        self._counts = dict(
            added_requests=0, add_backpressure=0, priority_events=0, cancel_events=0
        )
        self._thread = threading.Thread(
            target=self._run, name="ec-prefetch-notify", daemon=True
        )
        self._thread.start()

    def _enqueue(self, kind, **fields):
        event = dict(kind=kind, **fields)
        size = len(json.dumps(event).encode()) + 32
        with self._condition:
            if self._closed:
                raise RuntimeError("Prefetch notifier is closed")
            if (
                kind in ("add", "priority")
                and self._pending_bytes + size > self.max_pending_bytes
            ):
                if kind == "add":
                    self._counts["add_backpressure"] += 1
                    if self._counts["add_backpressure"] == 1:
                        logger.warning(
                            "Optional enqueue prefetch declined: notification "
                            "byte budget full; formal GET remains available"
                        )
                return False
            self._sequence += 1
            event["sequence"] = self._sequence
            if kind == "reset":
                self._queue.clear()
                self._pending_bytes = 0
            self._queue.append((event, size))
            self._pending_bytes += size
            self._condition.notify_all()
            return self._sequence

    def add(self, request_id, outputs):
        if not outputs:
            return False
        sequence = self._enqueue(
            "add",
            request=request_id,
            items=encode_candidates({request_id: outputs})[0][1],
        )
        if sequence:
            with self._condition:
                self._counts["added_requests"] += 1
        return sequence

    def cancel(self, request_id):
        sequence = self._enqueue("cancel", request=request_id)
        with self._condition:
            self._counts["cancel_events"] += 1
        return sequence

    def prioritize(self, request_ids):
        if not request_ids:
            return False
        sequence = self._enqueue("priority", requests=list(dict.fromkeys(request_ids)))
        if sequence:
            with self._condition:
                self._counts["priority_events"] += 1
        return sequence

    def stats(self):
        with self._condition:
            return dict(
                self._counts,
                pending_events=len(self._queue),
                pending_bytes=self._pending_bytes,
                sequence=self._sequence,
                acknowledged=self._ack,
            )

    def reset(self):
        self.flush(self._enqueue("reset"))

    def flush(self, sequence=None):
        deadline = time.monotonic() + self.timeout_s
        with self._condition:
            sequence = self._sequence if sequence is None else sequence
            while self._ack < sequence:
                if self._error:
                    raise RuntimeError(
                        "Worker incremental notification failed"
                    ) from self._error
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        "Worker incremental notification acknowledgement timed out"
                    )
                self._condition.wait(min(remaining, 0.05))

    def _run(self):
        context = zmq.Context()
        socket = None
        try:
            while True:
                with self._condition:
                    while not self._closed and not self._queue:
                        self._condition.wait(0.05)
                    if self._closed:
                        return
                    # Transport batching only; does not restrict Worker queue size.
                    events = [event for event, _ in islice(self._queue, 64)]
                if socket is None:
                    socket = context.socket(zmq.REQ)
                    socket.setsockopt(zmq.LINGER, 0)
                    socket.setsockopt(zmq.SNDHWM, 1)
                    socket.connect(self.address)
                try:
                    socket.send_json(
                        dict(events=[e for e in events]), flags=zmq.NOBLOCK
                    )
                except zmq.Again:
                    socket.close()
                    socket = None
                    with self._condition:
                        self._condition.wait(0.01)
                    continue
                deadline = time.monotonic() + self.timeout_s
                while not socket.poll(10):
                    with self._condition:
                        if self._closed:
                            return
                    if time.monotonic() >= deadline:
                        socket.close()
                        socket = None
                        break
                if socket is None:
                    continue
                reply = socket.recv_json()
                if not reply.get("ok"):
                    raise RuntimeError(
                        reply.get("error", "Worker rejected incremental notification")
                    )
                with self._condition:
                    self._ack = max(self._ack, reply["sequence"])
                    while self._queue and self._queue[0][0]["sequence"] <= self._ack:
                        _, size = self._queue.popleft()
                        self._pending_bytes -= size
                    self._condition.notify_all()
        except BaseException as error:
            with self._condition:
                self._error = error
                self._condition.notify_all()
        finally:
            if socket is not None:
                socket.close()
            context.term()

    def close(self):
        with self._condition:
            self._closed = True
            self._condition.notify_all()
        self._thread.join()


class WorkerPrefetchPool(SchedulerEmbeddingPrefetch):
    """Reuse the tested quota/range/lease manager, with Worker-owned pinned RAM."""

    def __init__(self, client, namespace, size, quota, prefetch_workers=4):
        self.client, self.namespace = client, namespace
        # Payload admission is byte/range bounded, independent of PUT item limits.
        self.arena = EmbeddingPrefetchBuffer(
            self._read,
            start=0,
            size=size,
            max_items=None,
            byte_limit=quota,
            workers=prefetch_workers,
        )
        self._leases, self._normal_loads, self._fallbacks = {}, {}, set()
        self._demand_executor = ThreadPoolExecutor(
            max_workers=4, thread_name_prefix="ec-worker-demand"
        )

    def stats(self):
        return {**super().stats(), "scheduler_side": 0, "worker_side": 1}

    def close(self):
        self.arena.discard_pending()
        self._demand_executor.shutdown(wait=True)
        try:
            for load_id, lease in tuple(self._normal_loads.items()):
                lease.future.result()
                self.arena.release_demand(load_id)
                del self._normal_loads[load_id]
            for lease in self._leases.values():
                lease.future.result()
                self.arena.release(lease.spec.identifier)
            self._leases.clear()
        except BaseException:
            with self.arena._lock:
                self.arena._closed = True
            self.arena._executor.shutdown(wait=True)
            raise
        self.arena.shutdown()
        # Backend owns client.close(), after all GET/H2D has drained.


class WorkerPinnedLoader(StoreLoadWorker):
    def __init__(self, client, namespace, quota, device, *, prefetch_workers=4):
        if type(prefetch_workers) is not int or prefetch_workers <= 0:
            raise ValueError("store_prefetch_workers must be a positive integer")
        super().__init__(client, namespace)
        # Allocate/register on the Worker initialization thread; receiver never
        # creates a CUDA context or touches tensor copies/streams.
        import torch

        client.prepare_read_buffer(torch.device(device))
        self.pool = WorkerPrefetchPool(
            client,
            namespace,
            client._read_buffer_bytes,
            quota,
            prefetch_workers=prefetch_workers,
        )
        self._state_lock = threading.RLock()
        # Model progress/reset serialize separately; ADD need not wait for H2D setup.
        self._progress_lock = threading.RLock()
        self._waiting = {}
        self._notification_sequence = 0
        self._notification_error = None
        self._notification_server = None
        self._request_metadata = {}
        self._request_metadata_bytes = 0
        self._metadata_limit_bytes = 64 * 1024**2
        self._event_counts = dict(
            add_events=0, cancel_events=0, priority_events=0, metadata_backpressure=0
        )

    def start_notifications(self, address):
        self._notification_server = PrefetchNotificationServer(address, self)

    def apply_notification(self, message):
        # Acquire progress before state for RESET, matching direct reset().
        # Other events only mutate guarded bookkeeping and protected CPU leases.
        if any(event["kind"] == "reset" for event in message["events"]):
            with self._progress_lock:
                return self._apply_notification(message)
        return self._apply_notification(message)

    def _apply_notification(self, message):
        with self._state_lock:
            if self._closed:
                raise RuntimeError("Worker prefetch loader is closed")
            for event in message["events"]:
                if event["sequence"] <= self._notification_sequence:
                    continue
                kind = event["kind"]
                if kind == "reset":
                    self.reset()
                elif kind == "add":
                    request_id = event["request"]
                    if request_id not in self._request_metadata:
                        size = len(json.dumps(event).encode())
                        if (
                            self._request_metadata_bytes + size
                            > self._metadata_limit_bytes
                        ):
                            self._event_counts["metadata_backpressure"] += 1
                            if self._event_counts["metadata_backpressure"] == 1:
                                logger.warning(
                                    "Optional Worker prefetch declined: descriptor "
                                    "byte budget full; formal GET remains available"
                                )
                        else:
                            outputs = decode_candidates([[request_id, event["items"]]])[
                                request_id
                            ]
                            normal_ids = {
                                lease.spec.identifier
                                for lease in self.pool._normal_loads.values()
                            }
                            self.pool.arena.enqueue_request(
                                request_id, outputs, skip_identifiers=normal_ids
                            )
                            self._request_metadata[request_id] = size
                            self._request_metadata_bytes += size
                            self._event_counts["add_events"] += 1
                elif kind == "cancel":
                    request_id = event["request"]
                    self.pool.arena.cancel_request(request_id)
                    self._request_metadata_bytes -= self._request_metadata.pop(
                        request_id, 0
                    )
                    self._event_counts["cancel_events"] += 1
                elif kind == "priority":
                    self.pool.arena.prioritize_requests(event["requests"])
                    self._event_counts["priority_events"] += 1
                else:
                    raise ValueError("Unknown Worker prefetch event: " + str(kind))
                self._notification_sequence = event["sequence"]
            return self._notification_sequence

    def _check_notifications(self):
        if self._notification_error:
            raise RuntimeError(
                "Worker prefetch receiver failed"
            ) from self._notification_error

    def submit(self, load_id, spec, device):
        with self._state_lock:
            self._check_notifications()
            if self._closed:
                raise RuntimeError("Worker loader is closed")
            if load_id not in self._reads and load_id not in self._waiting:
                # Acquire/start the one shared task before pumping speculation:
                # formal work must not accidentally launch competing reads first.
                self.pool.ready(load_id, spec)
                self._waiting[load_id] = spec
                self.pool.arena.prioritize_requests([spec.request_id])

    def progress(self, cache, device, on_loaded):
        with self._progress_lock:
            with self._state_lock:
                self._check_notifications()
                for load_id, spec in tuple(self._waiting.items()):
                    ready = self.pool.ready(load_id, spec)
                    if not ready:
                        continue
                    lease = (
                        self.pool._leases.get(load_id)
                        or self.pool._normal_loads[load_id]
                    )
                    self._reads[load_id] = lease.spec, lease.future
                    lease.dispatched = True
                    del self._waiting[load_id]
            # Only the model/progress thread owns _reads/_copying. A lease or
            # demand range keeps CPU bytes alive while notifications may cancel.
            # RESET waits for _progress_lock, never races these model-side copies.
            results, copied = super().progress(cache, device, on_loaded)
            with self._state_lock:
                self.pool.complete(results, copied)
            return results, copied

    def stats(self):
        with self._state_lock:
            self._check_notifications()
            return {
                **self.pool.stats(),
                **self._event_counts,
                "queued_request_metadata_bytes": self._request_metadata_bytes,
                "registered_prefetch_requests": len(self._request_metadata),
                "waiting_demands": len(self._waiting),
                "notification_sequence": self._notification_sequence,
            }

    def reset(self):
        with self._progress_lock:
            self._reset_locked()

    def _reset_locked(self):
        with self._state_lock:
            self.pool.arena.discard_pending()
            # Wait for normal/speculative reads and copies before dropping any
            # lease. No future may write into a range reused by the next replay.
            for lease in (
                *self.pool._leases.values(),
                *self.pool._normal_loads.values(),
            ):
                lease.future.result()
            super().reset()
            ids = set(self.pool._leases) | set(self.pool._normal_loads)
            self.pool.complete(dict.fromkeys(ids, False), set())
            self._waiting.clear()
            self.pool.reset()
            self._request_metadata.clear()
            self._request_metadata_bytes = 0

    def shutdown(self):
        if self._notification_server:
            self._notification_server.close()
            self._notification_server = None
        with self._progress_lock:
            try:
                super().shutdown()
            finally:
                self.pool.close()


class PrefetchNotificationServer:
    def __init__(self, address, loader):
        self.address, self.loader = address, loader
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._startup_error = None
        self._thread = threading.Thread(
            target=self._run, name="ec-prefetch-receiver", daemon=True
        )
        self._thread.start()
        if not self._ready.wait(10):
            raise TimeoutError("Worker notification bind timed out")
        if self._startup_error:
            raise RuntimeError(
                "Worker notification bind failed"
            ) from self._startup_error

    def _run(self):
        context = zmq.Context()
        socket = context.socket(zmq.REP)
        socket.setsockopt(zmq.LINGER, 0)
        try:
            socket.bind(self.address)
            self._ready.set()
            while not self._stop.is_set():
                if not socket.poll(10):
                    continue
                message = socket.recv_json()
                try:
                    sequence = self.loader.apply_notification(message)
                    reply = dict(ok=True, sequence=sequence)
                except BaseException as error:
                    self.loader._notification_error = error
                    reply = dict(ok=False, error=str(error))
                socket.send_json(reply)
        except BaseException as error:
            self._startup_error = error
            self.loader._notification_error = error
            self._ready.set()
        finally:
            socket.close()
            context.term()

    def close(self):
        self._stop.set()
        self._thread.join()
