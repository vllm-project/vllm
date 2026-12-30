# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Abstract base for filesystem-backed offloading workers."""

import contextlib
import os
import time
import uuid
from abc import abstractmethod
from collections.abc import Generator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, ClassVar, NamedTuple

import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.v1.kv_offload.base import (
    CanonicalKVCaches,
    CanonicalPageMapping,
    DevicePointers,
    IOCompletion,
    KVCacheAccess,
    LoadStoreSpec,
    OffloadingWorker,
    TransferResult,
    get_offload_block_hash,
)
from vllm.v1.kv_offload.canonical_layout import (
    PageFragment,
    canonical_tensor_layout,
    page_fragments,
)
from vllm.v1.kv_offload.file_mapper import FileMapper
from vllm.v1.kv_offload.fs.common import (
    FileLayout,
    FSLoadStoreSpec,
    StoreFile,
)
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
class FileTiming:
    """Start and end of a file operation in time.perf_counter() seconds."""

    start: float
    end: float


@dataclass(slots=True)
class _Transfer:
    job_id: int
    completions: list[IOCompletion]
    num_bytes: int
    start_time: float


class _FilePages(NamedTuple):
    """Where a data ref's pages are in a file, and the bytes of them that this
    worker holds."""

    mapping: CanonicalPageMapping
    offset: int
    stride: int
    fragments: list[PageFragment]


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

    def __init__(
        self,
        file_mapper: FileMapper,
        blocks_per_file: int,
        file_layout: FileLayout,
        kv_caches: CanonicalKVCaches,
    ):
        self._file_mapper = file_mapper
        self._blocks_per_file = blocks_per_file
        self._file_layout = file_layout
        self._transfers: dict[int, _Transfer] = {}
        # The tensors' pages are where a CPU row has them
        # (SharedOffloadRegion.create_next_worker_view, or for canonical pages
        # create_canonical_view).
        tensor_layout = canonical_tensor_layout(
            kv_caches.group_data_refs, len(kv_caches.tensors), packed=kv_caches.packed
        )
        # Per group, for each data ref.
        self._file_pages: list[list[_FilePages]] = []
        for refs in kv_caches.group_data_refs:
            group_pages = []
            for ref in refs:
                assert ref.mapping is not None
                offset, stride = tensor_layout[ref.tensor_idx]
                group_pages.append(
                    _FilePages(
                        ref.mapping,
                        file_layout.slot_offset + offset * blocks_per_file,
                        stride,
                        page_fragments(ref.mapping),
                    )
                )
            self._file_pages.append(group_pages)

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
        file_ops: Sequence[tuple[str | StoreFile, list[FileOp]]],
        is_store: bool,
        ready_event: torch.Event,
    ) -> list[IOCompletion]:
        """Submit a batch of per-file I/O operations.

        Args:
            file_ops: list of (file, ops) pairs. A load gets file paths. A store
                gets StoreFiles: on an I/O thread, call begin(). If it returns
                True, write the ops to tmp_path, which exists already, and
                call finish(), or discard() after a failure. A file without ops
                also needs begin() and finish().
            is_store: True for device->file, False for file->device.
            ready_event: device data is not valid until this event
                completes. Honor it with ready_event.synchronize() on an
                I/O thread, or stream.wait_event(ready_event) on a
                backend stream. Never wait on it on the calling thread.

        Returns:
            IOCompletions that signal when I/O is done. Each completion's
            result() may return a FileTiming measured after ready_event.
            If all completions return timings, the job spans the earliest
            start to the latest end. Otherwise, timing runs from the end
            of submission until get_finished() observes completion.

        """

    def shutdown_dispatch(self) -> None:
        """Stop accepting I/O dispatches (e.g. tear down a thread pool)."""

    def shutdown_backend(self) -> None:
        """Release backend resources (e.g. cuFileDriverClose)."""

    def submit_store(
        self, job_id: int, device_ptrs: DevicePointers, dst_spec: LoadStoreSpec
    ) -> bool:
        assert isinstance(dst_spec, FSLoadStoreSpec)
        completions, num_bytes = self._submit_io(device_ptrs, dst_spec, is_store=True)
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
        completions, num_bytes = self._submit_io(device_ptrs, src_spec, is_store=False)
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
                timings: list[FileTiming] = []
                for c in t.completions:
                    try:
                        result = c.result()
                    except Exception:
                        logger.exception("I/O failed for job %d", job_id)
                        success = False
                        continue
                    if isinstance(result, FileTiming):
                        timings.append(result)
                if timings and len(timings) == len(t.completions):
                    start = min(timing.start for timing in timings)
                    end = max(timing.end for timing in timings)
                    elapsed = end - start
                else:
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
        spec: FSLoadStoreSpec,
        is_store: bool,
    ) -> tuple[list[IOCompletion], int]:
        """Build per-file ops from device pointers and delegate to submit_io."""
        keys = spec.keys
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
                block_hash = int.from_bytes(get_offload_block_hash(key), "big")
                for d, (mapping, tensor_offset, page_stride, fragments) in enumerate(
                    self._file_pages[g.group_idx]
                ):
                    # Ranks that hold the same bytes take turns by file, not by block as
                    # in the CPU tier: their pages can share a disk sector.
                    if is_store and not mapping.is_writer(block_hash):
                        continue
                    base = g.dev_ptr_offset + d * g.group_size + dev_blk
                    for b in range(n_blks):
                        page_ptr = int(device_ptrs.ptrs[base + b])
                        page_offset = tensor_offset + (file_blk_start + b) * page_stride
                        for local_offset, canonical_offset, size in fragments:
                            ops.append(
                                FileOp(
                                    device_ptr=page_ptr + local_offset,
                                    size_bytes=size,
                                    file_offset=page_offset + canonical_offset,
                                )
                            )
                            total_bytes += size

                file_path = self._file_mapper.get_file_name(key)
                file_ops.append((file_path, ops))
                dev_blk += n_blks

        assert key_idx == len(keys)
        ready_event = torch.Event()
        ready_event.record()
        if not is_store:
            return self.submit_io(file_ops, False, ready_event), total_bytes
        # Ranks that each write a whole file must not share its temp file.
        store_id, layout = spec.store_id or uuid.uuid4().hex, self._file_layout
        store_ops = [(StoreFile(path, store_id, layout), ops) for path, ops in file_ops]
        return self.submit_io(store_ops, True, ready_event), total_bytes


class ThreadPoolFSWorker(FSOffloadingWorker):
    """FSOffloadingWorker that dispatches per-file I/O to a thread pool.

    Subclasses implement write_ops / read_block for the actual I/O. Files
    must follow the FileOp sizes and offsets: after a failed read, a file that
    ends before the last byte its ops need is removed.
    """

    def __init__(
        self,
        file_mapper: FileMapper,
        blocks_per_file: int,
        file_layout: FileLayout,
        kv_caches: CanonicalKVCaches,
        device: torch.device | None = None,
        max_io_threads: int = DEFAULT_MAX_THREADS,
        pool_initializer=None,
    ):
        super().__init__(
            file_mapper=file_mapper,
            blocks_per_file=blocks_per_file,
            file_layout=file_layout,
            kv_caches=kv_caches,
        )

        def _init() -> None:
            if device is not None:
                current_platform.set_device(device)
            if pool_initializer is not None:
                pool_initializer()

        self._pool = ThreadPoolExecutor(max_workers=max_io_threads, initializer=_init)

    @abstractmethod
    def write_ops(self, file_path: str, ops: list[FileOp]) -> None:
        """Write device data to a file. Other ranks may write other parts of it
        at the same time, so it can exist already and must not be truncated.
        Raise on a short write: a load cannot notice it in a padded file."""

    @abstractmethod
    def read_block(self, file_path: str, ops: list[FileOp]) -> None:
        """Read file data into device memory."""

    def _store_block(self, file: StoreFile, ops: list[FileOp]) -> None:
        if not file.begin():
            return
        try:
            self.write_ops(file.tmp_path, ops)
            file.finish()
        except Exception:
            file.discard()
            raise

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
        file_ops: Sequence[tuple[str | StoreFile, list[FileOp]]],
        is_store: bool,
        ready_event: torch.Event,
    ) -> list[IOCompletion]:
        io_fn = self._store_block if is_store else self._load_block

        def _do_io(
            event: torch.Event,
            fn,
            file: str | StoreFile,
            ops: list[FileOp],
        ) -> FileTiming:
            event.synchronize()
            start = time.perf_counter()
            fn(file, ops)
            return FileTiming(start, time.perf_counter())

        return [
            self._pool.submit(_do_io, ready_event, io_fn, file, ops)
            for file, ops in file_ops
        ]

    def shutdown_dispatch(self) -> None:
        self._pool.shutdown(wait=True)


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
        file_layout: FileLayout,
        device: torch.device,
        kv_caches: CanonicalKVCaches,
        root_dir: str,
        max_io_threads: int,
    ):
        super().__init__(
            file_mapper=file_mapper,
            blocks_per_file=blocks_per_file,
            file_layout=file_layout,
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

    def write_ops(self, file_path: str, ops: list[FileOp]) -> None:
        with self._open(file_path, os.O_CREAT | os.O_WRONLY) as handle:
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
                self.write_ops(path, ops)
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


class StreamCompletion:
    """IOCompletion backed by a CUDA event — no host thread required."""

    __slots__ = ("_event",)

    def __init__(self, event: torch.Event):
        self._event = event

    def done(self) -> bool:
        return self._event.query()

    def result(self, timeout: float | None = None) -> None:
        self._event.synchronize()
