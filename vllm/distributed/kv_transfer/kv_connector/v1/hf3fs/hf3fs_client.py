# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import ctypes
import logging
import mmap
import multiprocessing.shared_memory
import os
import threading
from functools import wraps

import numpy as np
import torch

from vllm import _custom_ops as ops
from vllm.platforms import current_platform
from vllm.utils.host_memory import (
    host_error_text,
    register_host_range,
    unregister_host_range,
)
from vllm.utils.math_utils import round_up

logger = logging.getLogger(__name__)

HF3FS_AVAILABLE = True
try:
    from hf3fs_fuse.io import (
        deregister_fd,
        extract_mount_point,
        make_ioring,
        make_iovec,
        register_fd,
    )
except ImportError:
    HF3FS_AVAILABLE = False


def rsynchronized():
    def _decorator(func):
        @wraps(func)
        def wrapper(self, *args, **kwargs):
            with self.rlock:
                return func(self, *args, **kwargs)

        return wrapper

    return _decorator


def wsynchronized():
    def _decorator(func):
        @wraps(func)
        def wrapper(self, *args, **kwargs):
            with self.wlock:
                return func(self, *args, **kwargs)

        return wrapper

    return _decorator


class Hf3fsClient:
    def __init__(
        self,
        path: str,
        size: int,
        bytes_per_page: int,
        entries: int,
        device: torch.device | None = None,
    ):
        """Initialize the HF3FS client with hf3fs_fuse.

        Args:
            path: Path to the file used for storage
            size: Total size of the storage file in bytes
            bytes_per_page: Size of each page in bytes
            entries: Maximum number of concurrent operations
            device: Accelerator device the copy stream is created on
                (defaults to the current device)

        """
        if not HF3FS_AVAILABLE:
            raise ImportError(
                "hf3fs_fuse.io is not available. Please install the hf3fs_fuse package."
            )

        self.path = path
        self.size = size
        self.bytes_per_page = bytes_per_page
        self.entries = entries

        self._closed = False
        self._numel = self.bytes_per_page * self.entries

        self.file = None
        self.shm_r = None
        self.shm_w = None
        self.shm_r_tensor: torch.Tensor | None = None
        self.shm_w_tensor: torch.Tensor | None = None
        self._shm_pinned = False
        self._shm_r_ptr = 0
        self._shm_w_ptr = 0
        self.ior_r = None
        self.ior_w = None
        self.iov_r = None
        self.iov_w = None
        try:
            # Create the file if it doesn't exist and set its size
            self.file = os.open(self.path, os.O_RDWR | os.O_CREAT)
            os.ftruncate(self.file, size)
            register_fd(self.file)

            self.hf3fs_mount_point = extract_mount_point(path)
            self.bs = self.bytes_per_page
            shm_bytes = round_up(self._numel, mmap.PAGESIZE)
            self.shm_r = multiprocessing.shared_memory.SharedMemory(
                size=shm_bytes, create=True
            )
            self.shm_w = multiprocessing.shared_memory.SharedMemory(
                size=shm_bytes, create=True
            )

            self._init_shm_views()

            self.numa = -1
            self.ior_r = make_ioring(
                self.hf3fs_mount_point,
                self.entries,
                for_read=True,
                timeout=1,
                numa=self.numa,
            )
            self.ior_w = make_ioring(
                self.hf3fs_mount_point,
                self.entries,
                for_read=False,
                timeout=1,
                numa=self.numa,
            )
            self.iov_r = make_iovec(self.shm_r, self.hf3fs_mount_point)
            self.iov_w = make_iovec(self.shm_w, self.hf3fs_mount_point)
            self.shm_r.unlink()
            self.shm_w.unlink()

            self.rlock = threading.RLock()
            self.wlock = threading.RLock()

            if current_platform.is_cuda_alike():
                self.stream = torch.cuda.Stream(device=device)
            else:
                self.stream = torch.Stream(device=device)

            self._pin_shm()

        except Exception:
            # iovec creation may fail before the mappings have been unlinked.
            for shm in (self.shm_r, self.shm_w):
                if shm is not None:
                    try:
                        shm.unlink()
                    except FileNotFoundError:
                        continue
                    except OSError:
                        logger.warning("HF3FS shm unlink failed", exc_info=True)
            self._release_resources()
            raise

        logger.debug(
            "Initialized HF3FS client with file: %s, size: %s bytes", path, size
        )

    def _init_shm_views(self) -> None:
        assert self.shm_r is not None and self.shm_w is not None
        self.shm_r_tensor = torch.frombuffer(self.shm_r.buf, dtype=torch.uint8)[
            : self._numel
        ]
        self.shm_w_tensor = torch.frombuffer(self.shm_w.buf, dtype=torch.uint8)[
            : self._numel
        ]

        self._r_src_ptrs = torch.from_numpy(np.empty(self.entries, dtype=np.int64))
        self._r_dst_ptrs = torch.from_numpy(np.empty(self.entries, dtype=np.int64))
        self._r_sizes = torch.from_numpy(np.empty(self.entries, dtype=np.int64))
        self._r_src_u64 = self._r_src_ptrs.numpy().view(np.uint64)
        self._r_dst_u64 = self._r_dst_ptrs.numpy().view(np.uint64)
        self._r_sizes_np = self._r_sizes.numpy()

        self._w_src_ptrs = torch.from_numpy(np.empty(self.entries, dtype=np.int64))
        self._w_dst_ptrs = torch.from_numpy(np.empty(self.entries, dtype=np.int64))
        self._w_sizes = torch.from_numpy(np.empty(self.entries, dtype=np.int64))
        self._w_src_u64 = self._w_src_ptrs.numpy().view(np.uint64)
        self._w_dst_u64 = self._w_dst_ptrs.numpy().view(np.uint64)
        self._w_sizes_np = self._w_sizes.numpy()

    def _pin_shm(self) -> None:
        """Pin /dev/shm buffers in place for zero-copy batched CUDA/HIP DMA."""
        if not (
            current_platform.is_cuda_alike()
            and torch.cuda.is_available()
            and hasattr(torch.ops, "_C_cache_ops")
            and hasattr(torch.ops._C_cache_ops, "swap_blocks_batch")
        ):
            return
        if (
            self.shm_r is None
            or self.shm_w is None
            or self.shm_r.buf is None
            or self.shm_w.buf is None
        ):
            return

        try:
            r_ptr = ctypes.addressof(ctypes.c_char.from_buffer(self.shm_r.buf))
            r_len = len(self.shm_r.buf)
            w_ptr = ctypes.addressof(ctypes.c_char.from_buffer(self.shm_w.buf))
            w_len = len(self.shm_w.buf)
        except (TypeError, ValueError, BufferError):
            return

        page_size = mmap.PAGESIZE
        if (
            r_len <= 0
            or w_len <= 0
            or r_ptr % page_size != 0
            or w_ptr % page_size != 0
            or r_len % page_size != 0
            or w_len % page_size != 0
        ):
            return

        try:
            err_r = register_host_range(r_ptr, r_len)
            if err_r != 0:
                logger.warning(
                    "Failed to register HF3FS read shm for DMA (%s); "
                    "falling back to unpinned copies.",
                    host_error_text(err_r),
                )
                return
            self._shm_r_ptr = r_ptr

            err_w = register_host_range(w_ptr, w_len)
            if err_w != 0:
                logger.warning(
                    "Failed to register HF3FS write shm for DMA (%s); "
                    "falling back to unpinned copies.",
                    host_error_text(err_w),
                )
                self._unpin_shm()
                return
            self._shm_w_ptr = w_ptr
            self._shm_pinned = True
        except Exception as e:
            logger.warning(
                "Failed to register HF3FS shm for DMA (%s); "
                "falling back to unpinned copies.",
                e,
            )
            self._unpin_shm()

    def _unpin_shm(self) -> None:
        """Unregister any host-pinned shm ranges in reverse order."""
        self._shm_pinned = False
        for attr in ("_shm_w_ptr", "_shm_r_ptr"):
            ptr = getattr(self, attr)
            if not ptr:
                continue
            try:
                if err := unregister_host_range(ptr):
                    logger.warning(
                        "HF3FS cudaHostUnregister failed: %s", host_error_text(err)
                    )
                    continue
                setattr(self, attr, 0)
            except Exception:
                logger.warning("HF3FS cudaHostUnregister failed", exc_info=True)

    def _release_resources(self) -> None:
        """Release all acquired resources safely."""
        # iov must be released before ioring, host unpinning, and shm munmap
        for attr in ("iov_r", "iov_w", "ior_r", "ior_w"):
            obj = getattr(self, attr, None)
            if obj is not None:
                del obj
                setattr(self, attr, None)

        self._unpin_shm()

        # Drop exported buffer views before shm.close() to avoid BufferError.
        self.shm_r_tensor = None
        self.shm_w_tensor = None

        for attr, ptr in (("shm_r", self._shm_r_ptr), ("shm_w", self._shm_w_ptr)):
            # Keep a failed registration mapped until close() can retry it.
            if ptr:
                continue
            shm = getattr(self, attr, None)
            if shm is not None:
                try:
                    shm.close()
                except Exception as e:
                    logger.warning("Failed to close %s: %s", attr, e)
                setattr(self, attr, None)

        if self.file is not None:
            try:
                deregister_fd(self.file)
            except Exception as e:
                logger.warning("deregister_fd failed: %s", e)
            try:
                os.close(self.file)
            except OSError as e:
                logger.warning("os.close failed: %s", e)
            self.file = None

    @rsynchronized()
    def batch_read(self, offsets: list[int], tensors: list[torch.Tensor]) -> list[int]:
        """Read data from the file at specified offsets into tensors.

        Args:
            offsets: List of byte offsets to read from
            tensors: List of tensors to read data into

        Returns:
            List of operation results (0 for success, non-zero for error)

        """
        self.check(offsets, tensors)
        assert self.ior_r is not None
        assert self.iov_r is not None

        # prepare
        current = 0
        for offset, tensor in zip(offsets, tensors):
            size = tensor.numel() * tensor.itemsize
            self.ior_r.prepare(
                self.iov_r[current : current + size], True, self.file, offset
            )
            current += size

        # submit
        ionum = len(offsets)
        resv = self.ior_r.submit().wait(min_results=ionum)

        # results
        self._read_shm(tensors)
        results = [res.result for res in resv]

        return results

    @wsynchronized()
    def batch_write(
        self, offsets: list[int], tensors: list[torch.Tensor], event: torch.Event
    ) -> list[int]:
        """Write data from tensors to the file at specified offsets.

        Args:
            offsets: List of byte offsets to write to
            tensors: List of tensors containing data to write
            event: Accelerator event to wait on before reading the tensors

        Returns:
            List of operation results (0 for success, non-zero for error)

        """
        self.check(offsets, tensors)
        assert self.ior_w is not None
        assert self.iov_w is not None

        # prepare
        self._write_shm(tensors, event)

        current = 0
        for offset, tensor in zip(offsets, tensors):
            size = tensor.numel() * tensor.itemsize
            self.ior_w.prepare(
                self.iov_w[current : current + size], False, self.file, offset
            )
            current += size

        # submit
        ionum = len(offsets)
        resv = self.ior_w.submit().wait(min_results=ionum)

        # results
        results = [res.result for res in resv]

        return results

    @staticmethod
    def _byte_view(t: torch.Tensor) -> torch.Tensor:
        """Flat uint8 view over a contiguous tensor's storage."""
        if not t.is_contiguous():
            raise ValueError("HF3FS I/O buffers must be contiguous")
        return t.view(-1).view(torch.uint8)

    def _validate_tensors(self, tensors: list[torch.Tensor]) -> list[int]:
        """Validate batch length, contiguity, and shm bounds; return byte sizes."""
        if len(tensors) > self.entries:
            raise ValueError(
                f"Too many tensors for HF3FS batch: {len(tensors)} > {self.entries}"
            )
        sizes: list[int] = []
        cur = 0
        for t in tensors:
            if not t.is_contiguous():
                raise ValueError("HF3FS I/O buffers must be contiguous")
            n = t.numel() * t.element_size()
            if cur + n > self._numel:
                raise ValueError(
                    f"HF3FS batch size {cur + n} exceeds shm capacity {self._numel}"
                )
            sizes.append(n)
            cur += n
        return sizes

    def _read_shm(self, tensors: list[torch.Tensor]) -> None:
        """Copy packed pages directly from the read shm into `tensors`.

        When shm is host-registered on CUDA/HIP and all destination tensors are
        on CUDA, issues one batched H2D DMA directly from `shm_r`. Otherwise
        falls back to direct tensor copies from `shm_r_tensor`. The method
        synchronizes `self.stream` before returning so `rlock` is not released
        while `shm_r` is still being read.
        """
        if not tensors:
            return
        sizes = self._validate_tensors(tensors)

        if self._shm_pinned and all(t.is_cuda for t in tensors):
            cur = 0
            count = 0
            for t, n in zip(tensors, sizes):
                if n > 0:
                    self._r_src_u64[count] = self._shm_r_ptr + cur
                    self._r_dst_u64[count] = t.data_ptr()
                    self._r_sizes_np[count] = n
                    count += 1
                cur += n
            if count > 0:
                with torch.cuda.stream(self.stream):
                    ops.swap_blocks_batch(
                        self._r_src_ptrs[:count],
                        self._r_dst_ptrs[:count],
                        self._r_sizes[:count],
                        is_src_access_order_any=True,
                    )
                self.stream.synchronize()
            return

        assert self.shm_r_tensor is not None
        stream_ctx = (
            torch.cuda.stream(self.stream)
            if current_platform.is_cuda_alike()
            else self.stream
        )
        cur = 0
        with stream_ctx:
            for t, n in zip(tensors, sizes):
                if n > 0:
                    self._byte_view(t).copy_(
                        self.shm_r_tensor[cur : cur + n], non_blocking=True
                    )
                cur += n
        self.stream.synchronize()

    def _write_shm(self, tensors: list[torch.Tensor], event: torch.Event) -> None:
        """Pack `tensors` directly into the write shm once `event` has completed.

        When shm is host-registered on CUDA/HIP and all source tensors are on
        CUDA, issues one batched D2H DMA with stream-ordered source access
        after `wait_event(event)`. Synchronizes `self.stream` before returning
        so `shm_w` is complete before `ior_w.submit()`.
        """
        if not tensors:
            return
        sizes = self._validate_tensors(tensors)

        if self._shm_pinned and all(t.is_cuda for t in tensors):
            cur = 0
            count = 0
            for t, n in zip(tensors, sizes):
                if n > 0:
                    self._w_src_u64[count] = t.data_ptr()
                    self._w_dst_u64[count] = self._shm_w_ptr + cur
                    self._w_sizes_np[count] = n
                    count += 1
                cur += n
            with torch.cuda.stream(self.stream):
                self.stream.wait_event(event)
                if count > 0:
                    ops.swap_blocks_batch(
                        self._w_src_ptrs[:count],
                        self._w_dst_ptrs[:count],
                        self._w_sizes[:count],
                        is_src_access_order_any=False,
                    )
            self.stream.synchronize()
            return

        assert self.shm_w_tensor is not None
        stream_ctx = (
            torch.cuda.stream(self.stream)
            if current_platform.is_cuda_alike()
            else self.stream
        )
        cur = 0
        with stream_ctx:
            self.stream.wait_event(event)
            for t, n in zip(tensors, sizes):
                if n > 0:
                    self.shm_w_tensor[cur : cur + n].copy_(
                        self._byte_view(t), non_blocking=True
                    )
                cur += n
        self.stream.synchronize()

    def check(self, offsets: list[int], tensors: list[torch.Tensor]) -> None:
        sizes = [t.numel() * t.itemsize for t in tensors]
        if any(
            [
                len(offsets) > self.entries,
                len(offsets) != len(sizes),
                any(
                    offset < 0 or offset + size > self.size
                    for offset, size in zip(offsets, sizes)
                ),
                any(size > self.bytes_per_page for size in sizes),
            ]
        ):
            self.close()
            raise ValueError("Hf3fsClient.check Failed")

    def get_size(self) -> int:
        """Get the total size of the storage file.

        Returns:
            Size of the file in bytes

        """
        return self.size

    def close(self) -> None:
        """Close the client and clean up resources."""
        if self._closed and not (self._shm_r_ptr or self._shm_w_ptr):
            return
        self._closed = True
        self._release_resources()

    def flush(self) -> None:
        """Flush any pending writes to disk."""
        if not self._closed and self.file is not None:
            os.fsync(self.file)
