# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""POSIX filesystem KV offloading worker using pinned host staging."""

import contextlib
import os
import queue
from collections.abc import Generator, Mapping
from dataclasses import dataclass
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.torch_utils import PIN_MEMORY
from vllm.v1.kv_offload.base import CanonicalKVCaches
from vllm.v1.kv_offload.cpu.engines.base import CopyBatch, CopyEngine, CopyStream
from vllm.v1.kv_offload.cpu.platforms.factory import get_device_runtime
from vllm.v1.kv_offload.file_mapper import FileMapper
from vllm.v1.kv_offload.fs.worker import (
    FileOp,
    ThreadPoolFSWorker,
    get_max_io_threads,
)

logger = init_logger(__name__)

_HAS_PREADV = hasattr(os, "preadv")


@dataclass(slots=True)
class _StagingSlot:
    """Reusable pinned staging buffer and transfer streams for one I/O task."""

    d2h_stream: CopyStream
    d2h_batch: CopyBatch
    h2d_stream: CopyStream
    h2d_batch: CopyBatch
    buf: torch.Tensor | None = None

    def prepare(
        self,
        num_ops: int,
        num_bytes: int,
        engine: CopyEngine,
        *,
        device_to_cpu: bool,
    ) -> tuple[torch.Tensor, CopyStream, CopyBatch]:
        if self.buf is None or self.buf.numel() < num_bytes:
            self.buf = torch.empty(num_bytes, dtype=torch.uint8, pin_memory=PIN_MEMORY)
        if device_to_cpu:
            if self.d2h_batch.capacity < num_ops:
                self.d2h_batch = engine.new_batch(num_ops)
            return self.buf, self.d2h_stream, self.d2h_batch
        if self.h2d_batch.capacity < num_ops:
            self.h2d_batch = engine.new_batch(num_ops)
        return self.buf, self.h2d_stream, self.h2d_batch


def _run_copy(stream: CopyStream, batch: CopyBatch, num_ops: int) -> None:
    try:
        stream.submit(batch, num_ops)
    except Exception:
        stream.abort()
        raise
    stream.synchronize()


def _pread_exact(fd: int, dst: memoryview, offset: int, file_path: str) -> None:
    size = len(dst)
    total = 0
    while total < size:
        if _HAS_PREADV:
            n = os.preadv(fd, [dst[total:]], offset + total)
        else:
            chunk = os.pread(fd, size - total, offset + total)
            n = len(chunk)
            if n:
                dst[total : total + n] = chunk
        if n <= 0:
            raise OSError(f"short pread from {file_path}: {total}/{size}")
        total += n


def _pwrite_exact(fd: int, src: memoryview, offset: int, tmp_path: str) -> None:
    size = len(src)
    written = 0
    while written < size:
        n = os.pwrite(fd, src[written:], offset + written)
        if n <= 0:
            raise OSError(f"short pwrite to {tmp_path}: {written}/{size}")
        written += n


class PosixFSOffloadingWorker(ThreadPoolFSWorker):
    """Stores and loads KV blocks on filesystems without cuFile or hipFile.

    Stages each file's extents through a pinned host buffer using the platform
    copy engine (synchronized before ``pwrite`` and before completing a load)
    and ``fsync`` before atomic temp-file publish.
    """

    extra_config_keys = frozenset({"posix_max_io_threads"})

    @classmethod
    def validate_extra_config(cls, extra_config: Mapping[str, Any]) -> None:
        get_max_io_threads(extra_config, "posix_max_io_threads")

    def __init__(
        self,
        file_mapper: FileMapper,
        blocks_per_file: int,
        device: torch.device,
        kv_caches: CanonicalKVCaches,
        root_dir: str,
        extra_config: Mapping[str, Any],
    ):
        io_threads = get_max_io_threads(extra_config, "posix_max_io_threads")
        runtime = get_device_runtime()
        if not runtime.capabilities.cpu_offload:
            raise RuntimeError(
                "POSIX FS offloading is not supported on "
                f"{current_platform.device_name}."
            )
        page_sizes = [t.page_size_bytes for t in kv_caches.tensors] + [
            ref.page_size_bytes for refs in kv_caches.group_data_refs for ref in refs
        ]
        max_ops = max(
            (blocks_per_file * len(refs) for refs in kv_caches.group_data_refs),
            default=1,
        )
        max_ops = max(max_ops, 1)

        os.makedirs(root_dir, exist_ok=True)
        self._d2h_engine = runtime.create_copy_engine(
            device_to_cpu=True,
            host_memory_is_pinned=PIN_MEMORY,
            page_sizes=page_sizes,
        )
        try:
            self._h2d_engine = runtime.create_copy_engine(
                device_to_cpu=False,
                host_memory_is_pinned=PIN_MEMORY,
                page_sizes=page_sizes,
            )
        except Exception:
            self._d2h_engine.close()
            raise

        self._slots: list[_StagingSlot] = []
        self._free_slots: queue.SimpleQueue[_StagingSlot] = queue.SimpleQueue()
        try:
            for _ in range(io_threads):
                slot = _StagingSlot(
                    d2h_stream=self._d2h_engine.new_stream(),
                    d2h_batch=self._d2h_engine.new_batch(max_ops),
                    h2d_stream=self._h2d_engine.new_stream(),
                    h2d_batch=self._h2d_engine.new_batch(max_ops),
                )
                self._slots.append(slot)
                self._free_slots.put(slot)
            super().__init__(
                file_mapper=file_mapper,
                blocks_per_file=blocks_per_file,
                kv_caches=kv_caches,
                device=None if device.type == "cpu" else device,
                max_io_threads=io_threads,
                pool_initializer=(
                    runtime.relax_stream_capture
                    if runtime.capabilities.async_init
                    else None
                ),
            )
        except Exception:
            self.shutdown_backend()
            raise

        logger.info(
            "PosixFSOffloadingWorker initialized (root_dir=%s, threads=%d)",
            root_dir,
            io_threads,
        )

    @contextlib.contextmanager
    def _borrow_slot(self) -> Generator[_StagingSlot]:
        slot = self._free_slots.get()
        try:
            yield slot
        finally:
            self._free_slots.put(slot)

    def _write_file(self, tmp_path: str, ops: list[FileOp]) -> None:
        active_ops = [op for op in ops if op.size_bytes > 0]
        total_bytes = sum(op.size_bytes for op in active_ops)
        with self._borrow_slot() as slot:
            view: memoryview | None = None
            if total_bytes > 0:
                buf, stream, batch = slot.prepare(
                    len(active_ops),
                    total_bytes,
                    self._d2h_engine,
                    device_to_cpu=True,
                )
                base_ptr = buf.data_ptr()
                host_offset = 0
                for i, op in enumerate(active_ops):
                    batch.src_ptrs[i] = op.device_ptr
                    batch.dst_ptrs[i] = base_ptr + host_offset
                    batch.sizes[i] = op.size_bytes
                    host_offset += op.size_bytes
                _run_copy(stream, batch, len(active_ops))
                view = memoryview(buf.numpy())

            fd = os.open(tmp_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            try:
                if view is not None:
                    host_offset = 0
                    for op in active_ops:
                        end = host_offset + op.size_bytes
                        _pwrite_exact(
                            fd, view[host_offset:end], op.file_offset, tmp_path
                        )
                        host_offset = end
                os.fsync(fd)
            finally:
                os.close(fd)

    def read_block(self, file_path: str, ops: list[FileOp]) -> None:
        active_ops = [op for op in ops if op.size_bytes > 0]
        total_bytes = sum(op.size_bytes for op in active_ops)
        with self._borrow_slot() as slot:
            buf: torch.Tensor | None = None
            stream: CopyStream | None = None
            batch: CopyBatch | None = None
            fd = os.open(file_path, os.O_RDONLY)
            try:
                if total_bytes > 0:
                    buf, stream, batch = slot.prepare(
                        len(active_ops),
                        total_bytes,
                        self._h2d_engine,
                        device_to_cpu=False,
                    )
                    view = memoryview(buf.numpy())
                    base_ptr = buf.data_ptr()
                    host_offset = 0
                    for i, op in enumerate(active_ops):
                        end = host_offset + op.size_bytes
                        _pread_exact(
                            fd, view[host_offset:end], op.file_offset, file_path
                        )
                        batch.src_ptrs[i] = base_ptr + host_offset
                        batch.dst_ptrs[i] = op.device_ptr
                        batch.sizes[i] = op.size_bytes
                        host_offset = end
            finally:
                os.close(fd)

            if stream is not None and batch is not None:
                _run_copy(stream, batch, len(active_ops))

    def shutdown_backend(self) -> None:
        self._slots.clear()
        while not self._free_slots.empty():
            with contextlib.suppress(queue.Empty):
                self._free_slots.get_nowait()
        try:
            self._h2d_engine.close()
        finally:
            self._d2h_engine.close()
