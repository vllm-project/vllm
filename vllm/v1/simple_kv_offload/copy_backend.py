# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DMA copy backend for GPU<->CPU block transfers."""

from __future__ import annotations

import queue
import threading
from collections.abc import Iterable
from typing import Protocol

import torch

from vllm.platforms import current_platform
from vllm.v1.simple_kv_offload.cuda_mem_ops import (
    CU_MEMCPY_SRC_ACCESS_ORDER_ANY,
    CU_MEMCPY_SRC_ACCESS_ORDER_STREAM,
    BatchMemcpyParams,
    build_params,
    copy_blocks,
)


class CopyEvent(Protocol):
    """Completion signal for one block transfer, either backend.

    The worker submits transfers without waiting and learns they are done
    by polling these events in get_finished(): DmaCopyBackend posts real
    torch events that flip when the DMA stream reaches them;
    TorchCopyBackend appends a _PendingCopyEvent at launch and signals
    it from its background thread once the copy finishes, so the same
    poll loop serves both backends.
    """

    def query(self) -> bool: ...
    def synchronize(self) -> None: ...


class DmaCopyBackend:
    """cuMemcpyBatchAsync copy backend (background thread)."""

    def __init__(self) -> None:
        self._store_params: BatchMemcpyParams | None = None
        self._load_params: BatchMemcpyParams | None = None
        self._load_stream: torch.cuda.Stream | None = None
        self._store_stream: torch.cuda.Stream | None = None
        self._queue: queue.SimpleQueue | None = None
        self._thread: threading.Thread | None = None
        self._shutdown: bool = False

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

        self._queue = queue.SimpleQueue()
        self._thread = threading.Thread(
            target=self._copy_loop,
            args=(self._queue, device, load_stream, store_stream),
            daemon=True,
        )
        self._thread.start()

    def launch_copy(
        self,
        src_blocks: list[int],
        dst_blocks: list[int],
        is_store: bool,
        event_idx: int,
        events_list: list[tuple[int, CopyEvent]],
        wait_event: torch.Event | None = None,
    ) -> None:
        params = self._store_params if is_store else self._load_params
        assert params is not None and self._queue is not None
        self._queue.put(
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
        if self._queue is not None:
            self._queue.put(None)
        if self._thread is not None:
            self._thread.join(timeout=5.0)

    @staticmethod
    def _copy_loop(
        q: queue.SimpleQueue,
        device: torch.device,
        load_stream: torch.cuda.Stream,
        store_stream: torch.cuda.Stream,
    ) -> None:
        current_platform.set_device(device)
        while True:
            item = q.get()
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
            copy_blocks(src_blocks, dst_blocks, params)
            event = torch.Event()
            event.record(stream)
            events_list.append((event_idx, event))


class _PendingCopyEvent:
    """Completion handle appended at launch, resolved by the copy thread.

    The worker's flush path iterates the events list and synchronizes
    every entry, so an entry must be present before its copy runs:
    appending only after completion would let a flush miss in-flight
    copies, and a late append could be dropped by the flush's clear().
    """

    def __init__(self) -> None:
        self._done = threading.Event()
        self._error: BaseException | None = None
        self._sticky = False
        self._stream_event: torch.Event | None = None
        self._dropped_src_blocks: frozenset[int] = frozenset()
        self._dropped_dst_blocks: frozenset[int] = frozenset()

    def complete(
        self,
        stream_event: torch.Event | None = None,
        error: BaseException | None = None,
        sticky: bool = False,
        dropped_src_blocks: Iterable[int] | None = None,
        dropped_dst_blocks: Iterable[int] | None = None,
    ) -> None:
        # Dropped sets are written before the done event signals, so
        # the worker can read them as soon as it observes completion.
        self._dropped_src_blocks = frozenset(dropped_src_blocks or ())
        self._dropped_dst_blocks = frozenset(dropped_dst_blocks or ())
        self._stream_event = stream_event
        self._error = error
        self._sticky = sticky
        self._done.set()

    @property
    def dropped_src_blocks(self) -> frozenset[int]:
        """Source blocks dropped by bisection, once completed."""
        return self._dropped_src_blocks if self._done.is_set() else frozenset()

    @property
    def dropped_dst_blocks(self) -> frozenset[int]:
        """Destination blocks dropped by bisection, once completed."""
        return self._dropped_dst_blocks if self._done.is_set() else frozenset()

    @property
    def is_done(self) -> bool:
        return self._done.is_set()

    @property
    def error(self) -> BaseException | None:
        """The failure this event completed with, once completed."""
        return self._error if self._done.is_set() else None

    @property
    def is_sticky(self) -> bool:
        """Whether this event's failure escalated the backend to sticky."""
        return self._sticky and self.error is not None

    def query(self) -> bool:
        if not self._done.is_set():
            return False
        if self._error is not None:
            raise RuntimeError("TorchCopyBackend copy failed") from self._error
        return self._stream_event is None or self._stream_event.query()

    def synchronize(self) -> None:
        self._done.wait()
        if self._stream_event is not None:
            self._stream_event.synchronize()
        if self._error is not None:
            raise RuntimeError("TorchCopyBackend copy failed") from self._error


DEFAULT_STAGING_BYTES = 64 * 1024 * 1024


class _TransferFailed(RuntimeError):
    """Out of memory at the one-block floor: nothing more can land."""


def _is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, torch.OutOfMemoryError):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


class TorchCopyBackend:
    """Generic tensor-copy backend for pageable host caches.

    Used where host pages stay pageable: transfers are plain
    block-indexed copies run on a background thread, so the worker
    thread never stalls per transfer.

    Copies run in bounded chunks through per-device staging buffers
    allocated lazily on first use: the source blocks land in a source
    staging buffer via index_select(out=), cross-device chunks are
    copy_'d into destination staging, and the destination staging (or
    the source staging, same-device) is index_copy_'d into the cache.
    On out-of-memory the chunk size halves and the whole chunk retries
    from the first block (overwrites are idempotent) down to a
    one-block floor. A chunk that still fails is bisected recursively
    down to single blocks, so only the blocks that still fail are
    dropped and the rest land; dropped source/destination blocks are
    recorded on the completion event before it signals. A transfer
    whose every block is dropped by bisection (non-OOM) completes
    with that error but stays per-transfer: the backend remains
    alive and queued copies still run. Only out of memory at the
    one-block floor, or a failure outside the copy range (for
    example waiting on the compute-done event), escalates to the
    sticky error that refuses new launches and drains queued
    copies with the error.
    """

    def __init__(self, staging_bytes: int = DEFAULT_STAGING_BYTES) -> None:
        self._staging_bytes = staging_bytes
        self._gpu_caches: dict[str, torch.Tensor] = {}
        self._cpu_caches: dict[str, torch.Tensor] = {}
        self._device: torch.device | None = None
        self._queue: queue.SimpleQueue | None = None
        self._thread: threading.Thread | None = None
        self._shutdown: bool = False
        self._error: BaseException | None = None
        self._last_drop_error: BaseException | None = None
        self._chunk_blocks: int = 1
        self._staging: dict[tuple[str, torch.device], torch.Tensor] = {}

    def init(
        self,
        gpu_caches: dict[str, torch.Tensor],
        cpu_caches: dict[str, torch.Tensor],
        # The copy thread binds to this device before moving blocks.
        device: torch.device,
    ) -> None:
        assert list(gpu_caches.keys()) == list(cpu_caches.keys())
        self._gpu_caches = gpu_caches
        self._cpu_caches = cpu_caches
        self._device = device
        per_block_bytes = sum(
            t[0].nbytes if t.ndim else t.nbytes for t in gpu_caches.values()
        )
        if per_block_bytes > 0:
            self._chunk_blocks = max(1, self._staging_bytes // per_block_bytes)
        else:
            self._chunk_blocks = 1
        assert self._chunk_blocks >= 1
        self._queue = queue.SimpleQueue()
        self._thread = threading.Thread(
            target=self._copy_loop,
            daemon=True,
        )
        self._thread.start()

    def launch_copy(
        self,
        src_blocks: list[int],
        dst_blocks: list[int],
        is_store: bool,
        event_idx: int,
        events_list: list[tuple[int, CopyEvent]],
        wait_event: torch.Event | None = None,
    ) -> None:
        if self._error is not None:
            raise RuntimeError("TorchCopyBackend copy thread failed") from self._error
        assert self._queue is not None
        # Append the completion handle before enqueueing, so flush paths
        # that iterate the list always see this transfer (see
        # _PendingCopyEvent).
        pending = _PendingCopyEvent()
        events_list.append((event_idx, pending))
        self._queue.put((src_blocks, dst_blocks, is_store, pending, wait_event))

    def shutdown(self) -> None:
        if self._shutdown:
            return
        self._shutdown = True
        if self._queue is not None:
            self._queue.put(None)
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        if self._error is not None:
            raise RuntimeError("TorchCopyBackend copy thread failed") from self._error

    def _staging_buffer(
        self, name: str, template: torch.Tensor, device: torch.device
    ) -> torch.Tensor:
        key = (name, device)
        buf = self._staging.get(key)
        if buf is None or buf.shape[0] < self._chunk_blocks:
            buf = torch.empty(
                (self._chunk_blocks,) + tuple(template.shape[1:]),
                dtype=template.dtype,
                device=device,
            )
            self._staging[key] = buf
        return buf

    def _execute(
        self,
        src_blocks: list[int],
        dst_blocks: list[int],
        is_store: bool,
    ) -> None:
        if is_store:
            src, dst = self._gpu_caches, self._cpu_caches
        else:
            src, dst = self._cpu_caches, self._gpu_caches
        for name, src_tensor in src.items():
            dst_tensor = dst[name]
            for start in range(0, len(src_blocks), self._chunk_blocks):
                src_chunk = src_blocks[start : start + self._chunk_blocks]
                dst_chunk = dst_blocks[start : start + self._chunk_blocks]
                n = len(src_chunk)
                src_idx = torch.as_tensor(
                    src_chunk, dtype=torch.long, device=src_tensor.device
                )
                dst_idx = torch.as_tensor(
                    dst_chunk, dtype=torch.long, device=dst_tensor.device
                )
                src_stage = self._staging_buffer(
                    name, src_tensor, src_tensor.device
                ).narrow(0, 0, n)
                # Gather into preallocated staging; torch only moves a
                # tensor across devices for copy_-style ops, never for a
                # cross-device write, so the move below is explicit.
                torch.index_select(src_tensor, 0, src_idx, out=src_stage)
                if src_tensor.device == dst_tensor.device:
                    dst_tensor.index_copy_(0, dst_idx, src_stage)
                else:
                    dst_stage = self._staging_buffer(
                        name, dst_tensor, dst_tensor.device
                    ).narrow(0, 0, n)
                    dst_stage.copy_(src_stage)
                    dst_tensor.index_copy_(0, dst_idx, dst_stage)

    def _halve_chunk(self) -> None:
        """Halve the chunk size, releasing oversized staging buffers.

        Buffers cached at the old size stay allocated until dropped,
        so a later tensor's allocation on the retry can OOM against
        the stale large buffers and drive the ladder to the
        one-block floor unnecessarily. Drop every buffer larger
        than the new chunk before retrying; survivors are reused
        via narrow().
        """
        self._chunk_blocks = max(1, self._chunk_blocks // 2)
        self._staging = {
            key: buf
            for key, buf in self._staging.items()
            if buf.shape[0] <= self._chunk_blocks
        }

    def _run_transfer(
        self,
        src_blocks: list[int],
        dst_blocks: list[int],
        is_store: bool,
    ) -> None:
        while True:
            try:
                self._execute(src_blocks, dst_blocks, is_store)
                return
            except torch.OutOfMemoryError:
                if self._chunk_blocks <= 1:
                    raise
                self._halve_chunk()
            except RuntimeError as e:
                if not _is_oom_error(e) or self._chunk_blocks <= 1:
                    raise
                self._halve_chunk()

    def _copy_range(
        self,
        src_blocks: list[int],
        dst_blocks: list[int],
        is_store: bool,
    ) -> tuple[set[int], set[int]]:
        """Copy one aligned range, bisecting on failure.

        Returns ``(landed_dst, dropped_dst)``. Halves restart from
        tensor 0 and overwrites are idempotent, so a bisection retry
        can re-copy blocks a failed parent attempt already wrote; only
        chunks that complete count as landed. The halves partition
        the range, so dropped sets union without duplicates. Out of
        memory at the one-block floor raises ``_TransferFailed``
        instead of dropping: memory pressure is not a bad block.
        """
        try:
            self._run_transfer(src_blocks, dst_blocks, is_store)
            return set(dst_blocks), set()
        except Exception as e:
            if _is_oom_error(e):
                if len(src_blocks) == 1:
                    raise _TransferFailed("out of memory at the one-block floor") from e
            elif len(src_blocks) == 1:
                self._last_drop_error = e
                return set(), {dst_blocks[0]}
            mid = len(src_blocks) // 2
            landed_left, dropped_left = self._copy_range(
                src_blocks[:mid], dst_blocks[:mid], is_store
            )
            landed_right, dropped_right = self._copy_range(
                src_blocks[mid:], dst_blocks[mid:], is_store
            )
            return landed_left | landed_right, dropped_left | dropped_right

    def _copy_loop(self) -> None:
        assert self._queue is not None
        if self._device is not None and self._device.type != "cpu":
            current_platform.set_device(self._device)
        while True:
            item = self._queue.get()
            if item is None:
                return
            (src_blocks, dst_blocks, is_store, pending, wait_event) = item
            if self._error is not None:
                # Sticky: keep draining the queue so every later handle
                # is completed, or flushers waiting on it block forever.
                pending.complete(
                    error=self._error,
                    sticky=True,
                    dropped_src_blocks=src_blocks,
                    dropped_dst_blocks=dst_blocks,
                )
                continue
            try:
                if wait_event is not None:
                    # Stores read the live KV cache; the compute stream may
                    # still be writing it. Wait here so the worker thread
                    # never stalls per transfer.
                    wait_event.synchronize()
                landed, dropped_dst = self._copy_range(src_blocks, dst_blocks, is_store)
            except Exception as e:
                # Nothing landed (out of memory at the one-block floor,
                # or the wait itself failed): sticky, exactly as a
                # whole-backend failure has always behaved.
                self._error = e
                pending.complete(
                    error=e,
                    sticky=True,
                    dropped_src_blocks=src_blocks,
                    dropped_dst_blocks=dst_blocks,
                )
                continue
            if not landed and dropped_dst:
                # Every block dropped (non-OOM: OOM at the floor
                # raises above instead). This is per-transfer, not
                # sticky: complete this event with the error and
                # the full dropped sets -- the worker routes its
                # loads as failed / its store as failed whole --
                # while the backend stays alive and copies queued
                # behind it still execute. Keep the last underlying
                # failure as this event's error.
                error = self._last_drop_error or RuntimeError(
                    f"TorchCopyBackend transfer dropped all {len(dropped_dst)} block(s)"
                )
                pending.complete(
                    error=error,
                    sticky=False,
                    dropped_src_blocks=src_blocks,
                    dropped_dst_blocks=dst_blocks,
                )
                continue
            dropped_src = {
                src for src, dst in zip(src_blocks, dst_blocks) if dst in dropped_dst
            }
            # A load scatters into the GPU cache on this thread's
            # default stream; gate completion on a real stream event
            # so callers cannot race the scatter. CPU destinations
            # are synchronous and need none. Creating/recording the
            # event can surface a deferred device error, so it sits
            # inside the same sticky handling as the copy above: an
            # unguarded raise here would kill this thread with the
            # pending handle never completed.
            try:
                stream_event = None
                dst = self._cpu_caches if is_store else self._gpu_caches
                for dst_tensor in dst.values():
                    if dst_tensor.device.type not in ("cpu", "meta"):
                        stream_event = torch.Event(dst_tensor.device)
                        stream_event.record()
                        break
                # Dropped sets are written before complete() signals, so
                # the worker can route a partial transfer's requests as
                # failed (and evict dropped load sources) without the
                # backend going sticky.
                pending.complete(
                    stream_event=stream_event,
                    dropped_src_blocks=dropped_src,
                    dropped_dst_blocks=dropped_dst,
                )
            except Exception as e:
                # Sticky, exactly as a failure in the copy range above.
                # _error is set before complete() so the backend stays
                # sticky even if complete() itself raises here.
                self._error = e
                pending.complete(
                    error=e,
                    sticky=True,
                    dropped_src_blocks=src_blocks,
                    dropped_dst_blocks=dst_blocks,
                )
                continue
