# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Abstract base for filesystem-backed offloading workers."""

import os
import time
from abc import abstractmethod
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import ClassVar

import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.v1.kv_offload.base import (
    DevicePointers,
    IOCompletion,
    LoadStoreSpec,
    OffloadingWorker,
    OffloadKey,
    TransferResult,
)
from vllm.v1.kv_offload.file_mapper import FileMapper
from vllm.v1.kv_offload.fs.common import FSLoadStoreSpec
from vllm.v1.kv_offload.pointer_utils import iter_pointer_groups

logger = init_logger(__name__)


@dataclass(slots=True)
class FileOp:
    """A single device-memory <-> file transfer operation."""

    device_ptr: int
    size_bytes: int
    file_offset: int


DEFAULT_MAX_THREADS = 400


@dataclass(slots=True)
class _Transfer:
    job_id: int
    completions: list[IOCompletion]
    num_bytes: int
    start_time: float


class FSOffloadingWorker(OffloadingWorker):
    """Abstract base for device <-> filesystem offloading workers.

    Handles: key->path resolution, per-key pointer grouping, and completion
    tracking.  Subclasses control how I/O is dispatched by implementing
    submit_io().
    """

    extra_config_keys: ClassVar[frozenset[str]] = frozenset()

    def __init__(self, file_mapper: FileMapper, blocks_per_file: int):
        self._file_mapper = file_mapper
        self._blocks_per_file = blocks_per_file
        self._transfers: dict[int, _Transfer] = {}

    def make_compute_wait(self, job_ids: set[int]) -> None:
        """The I/O runs on host threads, so the host waits out the copies."""
        self.wait(job_ids)

    @abstractmethod
    def submit_io(
        self,
        file_ops: list[tuple[str, list[FileOp]]],
        is_store: bool,
        ready_event: torch.Event,
    ) -> list[IOCompletion]:
        """Submit a batch of per-file I/O operations.

        Args:
            file_ops: list of (file_path, ops) pairs.
            is_store: True for device->file, False for file->device.
            ready_event: device data is not valid until this event
                completes. Honor it with ready_event.synchronize() on an
                I/O thread, or stream.wait_event(ready_event) on a
                backend stream. Never wait on it on the calling thread.

        Returns:
            IOCompletions whose completion signals the I/O is done.

        """

    def shutdown_dispatch(self) -> None:
        """Stop accepting I/O dispatches (e.g. tear down a thread pool)."""

    def shutdown_backend(self) -> None:
        """Release backend resources (e.g. cuFileDriverClose)."""

    def submit_store(
        self, job_id: int, device_ptrs: DevicePointers, dst_spec: LoadStoreSpec
    ) -> bool:
        assert isinstance(dst_spec, FSLoadStoreSpec)
        completions, num_bytes = self._submit_io(
            device_ptrs, dst_spec.keys, is_store=True
        )
        self._transfers[job_id] = _Transfer(
            job_id=job_id,
            completions=completions,
            num_bytes=num_bytes,
            start_time=time.perf_counter(),
        )
        return True

    def submit_load(
        self,
        job_id: int,
        src_spec: LoadStoreSpec,
        device_ptrs: DevicePointers,
        expedited: bool = False,
    ) -> bool:
        assert isinstance(src_spec, FSLoadStoreSpec)
        completions, num_bytes = self._submit_io(
            device_ptrs, src_spec.keys, is_store=False
        )
        self._transfers[job_id] = _Transfer(
            job_id=job_id,
            completions=completions,
            num_bytes=num_bytes,
            start_time=time.perf_counter(),
        )
        return True

    def get_finished(self) -> list[TransferResult]:
        results: list[TransferResult] = []
        finished_ids: list[int] = []
        for job_id, t in self._transfers.items():
            if all(c.done() for c in t.completions):
                success = True
                for c in t.completions:
                    try:
                        c.result()
                    except Exception:
                        logger.exception("I/O failed for job %d", job_id)
                        success = False
                elapsed = time.perf_counter() - t.start_time
                results.append(
                    TransferResult(
                        job_id=t.job_id,
                        success=success,
                        transfer_size=t.num_bytes,
                        transfer_time=elapsed,
                    )
                )
                finished_ids.append(job_id)
        for job_id in finished_ids:
            del self._transfers[job_id]
        return results

    def wait(self, job_ids: set[int]) -> None:
        for job_id in job_ids:
            t = self._transfers.get(job_id)
            if t is not None:
                for c in t.completions:
                    c.result()

    def shutdown(self) -> None:
        try:
            for t in self._transfers.values():
                for c in t.completions:
                    c.result()
        finally:
            self._transfers.clear()
            try:
                self.shutdown_dispatch()
            finally:
                self.shutdown_backend()

    def _submit_io(
        self,
        device_ptrs: DevicePointers,
        keys: list[OffloadKey],
        is_store: bool,
    ) -> tuple[list[IOCompletion], int]:
        """Build per-file ops from device pointers and delegate to submit_io."""
        file_ops: list[tuple[str, list[FileOp]]] = []
        total_bytes = 0
        key_idx = 0

        for g in iter_pointer_groups(device_ptrs, self._blocks_per_file):
            dev_blk = 0
            for i in range(g.n_chunks):
                key = keys[key_idx]
                key_idx += 1

                file_blk_start = g.skip if i == 0 else 0
                capacity = self._blocks_per_file - file_blk_start
                n_blks = min(capacity, g.group_size - dev_blk)

                ops: list[FileOp] = []
                ref_offset = 0
                for d in range(g.n_data_refs):
                    base = g.dev_ptr_offset + d * g.group_size + dev_blk
                    blk_size = int(device_ptrs.sizes[base])
                    for b in range(n_blks):
                        idx = base + b
                        file_offset = ref_offset + (file_blk_start + b) * blk_size
                        ops.append(
                            FileOp(
                                device_ptr=int(device_ptrs.ptrs[idx]),
                                size_bytes=int(device_ptrs.sizes[idx]),
                                file_offset=file_offset,
                            )
                        )
                        total_bytes += int(device_ptrs.sizes[idx])
                    ref_offset += self._blocks_per_file * blk_size

                file_path = self._file_mapper.get_file_name(key)
                file_ops.append((file_path, ops))
                dev_blk += n_blks

        assert key_idx == len(keys)
        ready_event = torch.Event()
        ready_event.record()
        completions = self.submit_io(file_ops, is_store, ready_event)
        return completions, total_bytes


class ThreadPoolFSWorker(FSOffloadingWorker):
    """FSOffloadingWorker that dispatches per-file I/O to a thread pool.

    Subclasses implement write_block / read_block for the actual I/O. Files
    must follow the FileOp sizes and offsets: after a failed read, a file that
    ends before the last byte its ops need is removed.
    """

    def __init__(
        self,
        file_mapper: FileMapper,
        blocks_per_file: int,
        device: torch.device | None = None,
        max_io_threads: int = DEFAULT_MAX_THREADS,
        pool_initializer=None,
    ):
        super().__init__(file_mapper=file_mapper, blocks_per_file=blocks_per_file)

        def _init() -> None:
            if device is not None:
                current_platform.set_device(device)
            if pool_initializer is not None:
                pool_initializer()

        self._pool = ThreadPoolExecutor(max_workers=max_io_threads, initializer=_init)

    @abstractmethod
    def write_block(self, file_path: str, ops: list[FileOp]) -> None:
        """Write device data to a file."""

    @abstractmethod
    def read_block(self, file_path: str, ops: list[FileOp]) -> None:
        """Read file data into device memory."""

    def _load_block(self, file_path: str, ops: list[FileOp]) -> None:
        try:
            self.read_block(file_path, ops)
        except Exception:
            self._remove_if_short(file_path, ops)
            raise

    def _remove_if_short(self, file_path: str, ops: list[FileOp]) -> None:
        """Remove the file if it ends before the last byte ops need.

        Stores skip existing files, so a short one would fail every load.
        The size is checked at the path, not on the fd that was read: another
        process may have replaced the file since it was opened.
        """
        required_size = max(op.file_offset + op.size_bytes for op in ops)
        try:
            if os.path.getsize(file_path) < required_size:
                os.remove(file_path)
                logger.warning("Removed short block file %s", file_path)
        except FileNotFoundError:
            pass
        except OSError as e:
            logger.warning("Failed to check or remove block file %s: %s", file_path, e)

    def submit_io(
        self,
        file_ops: list[tuple[str, list[FileOp]]],
        is_store: bool,
        ready_event: torch.Event,
    ) -> list[IOCompletion]:
        io_fn = self.write_block if is_store else self._load_block

        def _do_io(
            event: torch.Event,
            fn,
            path: str,
            ops: list[FileOp],
        ):
            event.synchronize()
            return fn(path, ops)

        return [
            self._pool.submit(_do_io, ready_event, io_fn, path, ops)
            for path, ops in file_ops
        ]

    def shutdown_dispatch(self) -> None:
        self._pool.shutdown(wait=True)


class StreamCompletion:
    """IOCompletion backed by a CUDA event — no host thread required."""

    __slots__ = ("_event",)

    def __init__(self, event: torch.Event):
        self._event = event

    def done(self) -> bool:
        return self._event.query()

    def result(self, timeout: float | None = None) -> None:
        self._event.synchronize()
