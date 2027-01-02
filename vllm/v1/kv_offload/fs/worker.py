# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Abstract base for filesystem-backed offloading workers."""

import contextlib
import ctypes
import os
import time
import uuid
from abc import abstractmethod
from collections.abc import Generator, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import accumulate
from typing import Any, ClassVar

import torch

from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.v1.kv_offload.base import (
    CanonicalKVCaches,
    DevicePointers,
    IOCompletion,
    KVCacheAccess,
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
DEFAULT_DIRECT_IO_THREADS = 32


def get_max_io_threads(extra_config: Mapping[str, Any], key: str) -> int:
    """Read a direct-I/O backend's thread pool size, a positive integer."""
    max_io_threads = extra_config.get(key, DEFAULT_DIRECT_IO_THREADS)
    # bool is an int subclass, so compare the exact type.
    if type(max_io_threads) is not int:
        raise ValueError(f"{key} must be an integer, got {max_io_threads!r}")
    if max_io_threads <= 0:
        raise ValueError(f"{key} must be > 0, got {max_io_threads}")
    return max_io_threads


@dataclass(slots=True)
class FileIOResult:
    """Start and end in time.perf_counter() seconds and bytes transferred."""

    start: float
    end: float
    num_bytes: int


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

    @classmethod
    def kv_cache_access(cls, extra_config: Mapping[str, Any]) -> KVCacheAccess:
        """How this backend accesses the device KV cache."""
        return KVCacheAccess.IN_PROCESS

    @classmethod
    def validate_extra_config(cls, extra_config: Mapping[str, Any]) -> None:
        """Raise ValueError if this backend's own options are invalid."""

    def __init__(
        self,
        file_mapper: FileMapper,
        blocks_per_file: int,
        kv_caches: CanonicalKVCaches,
    ):
        self._file_mapper = file_mapper
        self._blocks_per_file = blocks_per_file
        self._kv_caches = kv_caches
        self._transfers: dict[int, _Transfer] = {}
        # A file is laid out like this worker's slot in a CPU row
        # (SharedOffloadRegion.create_next_worker_view): each tensor's padded
        # pages, one tensor after another.
        self._tensor_offsets = list(
            accumulate(
                (blocks_per_file * t.page_size_bytes for t in kv_caches.tensors),
                initial=0,
            )
        )

    def _completions(self, job_ids: set[int]) -> Generator[IOCompletion]:
        for job_id in job_ids:
            transfer = self._transfers.get(job_id)
            if transfer is not None:
                yield from transfer.completions

    def make_compute_wait(self, job_ids: set[int]) -> None:
        """The I/O runs on host threads, so the host waits out the copies."""
        for completion in self._completions(job_ids):
            with contextlib.suppress(Exception):
                completion.result()  # get_finished() reports the failure.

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
            IOCompletions that signal when I/O is done. Each completion's
            result() may return a FileIOResult measured after ready_event.
            If all completions return FileIOResult, the job spans the earliest
            start to the latest end and sums the bytes transferred. Otherwise,
            the job uses the submitted byte count and the time from submission
            end to completion polling. Skipped files report zero bytes.
            Writes that lose a rename race still count.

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
                file_results: list[FileIOResult] = []
                for c in t.completions:
                    try:
                        result = c.result()
                    except Exception:
                        logger.exception("I/O failed for job %d", job_id)
                        success = False
                        continue
                    if isinstance(result, FileIOResult):
                        file_results.append(result)
                if file_results and len(file_results) == len(t.completions):
                    start = min(r.start for r in file_results)
                    end = max(r.end for r in file_results)
                    elapsed = end - start
                    num_bytes = sum(r.num_bytes for r in file_results)
                else:
                    elapsed = time.perf_counter() - t.start_time
                    num_bytes = t.num_bytes
                results.append(
                    TransferResult(
                        job_id=t.job_id,
                        success=success,
                        transfer_size=num_bytes,
                        transfer_time=elapsed,
                    )
                )
                finished_ids.append(job_id)
        for job_id in finished_ids:
            del self._transfers[job_id]
        return results

    def wait(self, job_ids: set[int]) -> None:
        first_error: Exception | None = None
        for completion in self._completions(job_ids):
            try:
                completion.result()
            except Exception as exc:
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error

    def shutdown(self) -> None:
        try:
            for t in self._transfers.values():
                for c in t.completions:
                    try:
                        c.result()
                    except Exception:
                        logger.warning(
                            "In-flight I/O failed during shutdown for job %d",
                            t.job_id,
                            exc_info=True,
                        )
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
        key_idx = 0
        # Indexing a list is much cheaper than reading numpy scalars one by one.
        ptrs = device_ptrs.ptrs.tolist()
        sizes = device_ptrs.sizes.tolist()

        for g in iter_pointer_groups(device_ptrs, self._blocks_per_file):
            ref_layouts = [
                (
                    g.dev_ptr_offset + d * g.group_size,
                    self._tensor_offsets[ref.tensor_idx],
                    self._kv_caches.tensors[ref.tensor_idx].page_size_bytes,
                )
                for d, ref in enumerate(self._kv_caches.group_data_refs[g.group_idx])
            ]
            dev_blk = 0
            for i in range(g.n_chunks):
                key = keys[key_idx]
                key_idx += 1

                file_blk_start = g.skip if i == 0 else 0
                capacity = self._blocks_per_file - file_blk_start
                n_blks = min(capacity, g.group_size - dev_blk)

                ops = [
                    FileOp(
                        ptrs[ref_start + dev_blk + b],
                        sizes[ref_start + dev_blk + b],
                        tensor_offset + (file_blk_start + b) * page_size,
                    )
                    for ref_start, tensor_offset, page_size in ref_layouts
                    for b in range(n_blks)
                ]

                file_path = self._file_mapper.get_file_name(key)
                file_ops.append((file_path, ops))
                dev_blk += n_blks

        assert key_idx == len(keys)
        ready_event = torch.Event()
        ready_event.record()
        completions = self.submit_io(file_ops, is_store, ready_event)
        return completions, sum(sizes)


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
        kv_caches: CanonicalKVCaches,
        device: torch.device | None = None,
        max_io_threads: int = DEFAULT_MAX_THREADS,
        pool_initializer=None,
    ):
        super().__init__(
            file_mapper=file_mapper,
            blocks_per_file=blocks_per_file,
            kv_caches=kv_caches,
        )

        def _init() -> None:
            if device is not None:
                current_platform.set_device(device)
            if pool_initializer is not None:
                pool_initializer()

        self._pool = ThreadPoolExecutor(max_workers=max_io_threads, initializer=_init)
        self._device = device
        cuda = device is not None and device.type == "cuda"
        self._completion_stream = torch.cuda.Stream(device=device) if cuda else None
        self._cuda_rt = CudaRTLibrary() if cuda else None
        # Host callbacks must outlive the transfer: get_finished can drop it
        # after the I/O is done and before the host function runs.
        self._job_events: dict[int, _FutureEvent] = {}

    @abstractmethod
    def write_block(self, file_path: str, ops: list[FileOp]) -> int:
        """Return the bytes written, or zero if the file was skipped."""

    @abstractmethod
    def read_block(self, file_path: str, ops: list[FileOp]) -> None:
        """Read file data into device memory."""

    def _load_block(self, file_path: str, ops: list[FileOp]) -> int:
        try:
            self.read_block(file_path, ops)
        except Exception:
            self._remove_if_short(file_path, ops)
            raise
        return sum(op.size_bytes for op in ops)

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
        ) -> FileIOResult:
            event.synchronize()
            start = time.perf_counter()
            num_bytes = fn(path, ops)
            return FileIOResult(start, time.perf_counter(), num_bytes)

        return [
            self._pool.submit(_do_io, ready_event, io_fn, path, ops)
            for path, ops in file_ops
        ]

    def make_compute_wait(self, job_ids: set[int]) -> None:
        device = self._device
        if device is None or device.type != "cuda":
            super().make_compute_wait(job_ids)
            return
        stream = self._completion_stream
        runtime = self._cuda_rt
        assert stream is not None and runtime is not None
        self._job_events = {
            job_id: pending
            for job_id, pending in self._job_events.items()
            if not pending.event.query()
        }
        compute_stream = torch.accelerator.current_stream()
        with torch.accelerator.device_index(device.index):
            for job_id in job_ids:
                transfer = self._transfers.get(job_id)
                if transfer is None:
                    continue
                pending = self._job_events.get(job_id)
                if pending is None:
                    unfinished = [c for c in transfer.completions if not c.done()]
                    if not unfinished:
                        continue
                    pending = _FutureEvent(unfinished, stream, runtime)
                    self._job_events[job_id] = pending
                compute_stream.wait_event(pending.event)

    def shutdown_dispatch(self) -> None:
        self._pool.shutdown(wait=True)
        if self._completion_stream is not None:
            self._completion_stream.synchronize()
        self._job_events.clear()


def open_direct(path: str, flags: int) -> int:
    """Open a file with O_DIRECT. Returns the fd."""
    return os.open(path, flags | getattr(os, "O_DIRECT", 0), 0o644)


class DirectIOFSWorker(ThreadPoolFSWorker):
    """ThreadPoolFSWorker for libraries that move data directly between device
    memory and files (cuFile, hipFile), through the hooks below.

    All file syscalls (open, handle registration, I/O, close) run inside pool
    threads to keep the scheduler thread free of blocking operations.  The
    driver is opened and closed on the caller's thread at init/shutdown.

    open_driver() must leave the library with no POSIX fallback through bounce
    buffers: at init the worker round-trips one KV block through root_dir, so
    that success proves the direct path works on that mount.
    """

    # Prefix of the library's calls, e.g. "cuFile".
    api_name: str
    # Appended to the error raised when the direct-path probe fails.
    probe_hint: str

    def __init__(
        self,
        file_mapper: FileMapper,
        blocks_per_file: int,
        device: torch.device,
        kv_caches: CanonicalKVCaches,
        root_dir: str,
        max_io_threads: int,
    ):
        super().__init__(
            file_mapper=file_mapper,
            blocks_per_file=blocks_per_file,
            kv_caches=kv_caches,
            device=device,
            max_io_threads=max_io_threads,
        )
        self._driver_open = False
        try:
            self.open_driver()
            self._driver_open = True
            self._probe_direct_path(device, kv_caches, root_dir)
        except Exception:
            self.shutdown_dispatch()
            self.shutdown_backend()
            raise

    @abstractmethod
    def open_driver(self) -> None:
        """Disable the library's POSIX fallback, then open its driver."""

    @abstractmethod
    def close_driver(self) -> None:
        """Close the driver. Raises RuntimeError on failure."""

    @abstractmethod
    def register_handle(self, fd: int) -> Any:
        """Register an open file with the library. Returns its handle."""

    @abstractmethod
    def deregister_handle(self, handle: Any) -> None: ...

    @abstractmethod
    def write_op(self, handle: Any, op: FileOp) -> int:
        """Write device memory to the file. Returns bytes written."""

    @abstractmethod
    def read_op(self, handle: Any, op: FileOp) -> int:
        """Read the file into device memory. Returns bytes read."""

    @contextlib.contextmanager
    def _open(self, path: str, flags: int) -> Generator[Any]:
        fd = open_direct(path, flags)
        try:
            handle = self.register_handle(fd)
            try:
                yield handle
            finally:
                self.deregister_handle(handle)
        finally:
            os.close(fd)

    def _write(self, path: str, ops: list[FileOp]) -> None:
        with self._open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY) as handle:
            for op in ops:
                ret = self.write_op(handle, op)
                if ret != op.size_bytes:
                    raise RuntimeError(
                        f"{self.api_name}Write short write: {ret}/{op.size_bytes}"
                    )

    def _probe_direct_path(
        self, device: torch.device, kv_caches: CanonicalKVCaches, root_dir: str
    ) -> None:
        """Round-trip one KV block (block 0 of the first KV tensor) through a
        temp file under root_dir.

        The data is not checked, only that both transfers complete.  This runs
        before the KV cache holds any data, so the read may overwrite the
        block freely.
        """
        kv = kv_caches.tensors[0]
        ops = [FileOp(kv.tensor.data_ptr(), kv.page_size_bytes, 0)]

        os.makedirs(root_dir, exist_ok=True)
        path = os.path.join(root_dir, f".direct_io_probe_{uuid.uuid4().hex}.tmp")
        with torch.accelerator.device_index(device.index):
            try:
                self._write(path, ops)
                self.read_block(path, ops)
            except Exception as e:
                raise RuntimeError(
                    f"{self.api_name} direct-path probe failed under "
                    f"root_dir={root_dir!r} with compat mode disabled: {e}. "
                    f"{self.probe_hint}"
                ) from e
            finally:
                with contextlib.suppress(FileNotFoundError):
                    os.remove(path)
        logger.info("%s: direct path verified (compat disabled)", self.api_name)

    def write_block(self, file_path: str, ops: list[FileOp]) -> int:
        """Write to a temp file, then atomically rename it into place, so
        readers never see a partially written file."""
        # File names are content hashes: an existing file holds this block.
        if os.path.exists(file_path):
            return 0
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        tmp_path = f"{file_path}_{uuid.uuid4().hex}.tmp"
        try:
            self._write(tmp_path, ops)
            try:
                os.replace(tmp_path, file_path)
            except FileExistsError:
                # Some shared filesystems fail the rename with EEXIST instead
                # of replacing; another writer already published this block.
                with contextlib.suppress(OSError):
                    os.remove(tmp_path)
        except Exception:
            try:
                os.remove(tmp_path)
            except FileNotFoundError:
                pass
            except OSError as cleanup_exc:
                logger.warning(
                    "Failed to remove temp file %s: %s", tmp_path, cleanup_exc
                )
            raise
        return sum(op.size_bytes for op in ops)

    def read_block(self, file_path: str, ops: list[FileOp]) -> None:
        with self._open(file_path, os.O_RDONLY) as handle:
            for op in ops:
                ret = self.read_op(handle, op)
                if ret != op.size_bytes:
                    raise RuntimeError(
                        f"{self.api_name}Read short read: {ret}/{op.size_bytes}"
                    )

    def shutdown_backend(self) -> None:
        if self._driver_open:
            self._driver_open = False
            try:
                self.close_driver()
            except RuntimeError as e:
                logger.warning("%sDriverClose failed: %s", self.api_name, e)
        logger.info("%s worker shut down", self.api_name)


_HostFn = ctypes.CFUNCTYPE(None, ctypes.c_void_p)


class _FutureEvent:
    """Device event recorded after a host function waits for a job's I/O."""

    __slots__ = ("_host_fn", "event")

    def __init__(
        self,
        completions: list[IOCompletion],
        stream: torch.cuda.Stream,
        runtime: CudaRTLibrary,
    ):
        self.event = torch.Event()

        def _wait(_userdata: int) -> None:
            # Host functions must not call CUDA APIs.
            for completion in completions:
                with contextlib.suppress(BaseException):
                    completion.result()

        self._host_fn = _HostFn(_wait)
        runtime.cudaLaunchHostFunc(stream.cuda_stream, self._host_fn)
        self.event.record(stream)


class StreamCompletion:
    """IOCompletion backed by a CUDA event — no host thread required."""

    __slots__ = ("_event",)

    def __init__(self, event: torch.Event):
        self._event = event

    def done(self) -> bool:
        return self._event.query()

    def result(self, timeout: float | None = None) -> None:
        self._event.synchronize()
