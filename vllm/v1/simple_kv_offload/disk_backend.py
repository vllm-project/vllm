# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Disk I/O backend for GPU<->NVMe block transfers via pinned staging buffers.

Uses separate IO threads for store and load so that loads (latency-critical)
never block behind stores (background work). Each thread owns its own pinned
staging buffers to avoid contention.
"""

from __future__ import annotations

import contextlib
import os
import queue
import threading

import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.host_memory import pin_tensor
from vllm.v1.simple_kv_offload.cuda_mem_ops import (
    CU_MEMCPY_SRC_ACCESS_ORDER_ANY,
    CU_MEMCPY_SRC_ACCESS_ORDER_STREAM,
    BatchMemcpyParams,
    build_params,
    copy_blocks,
)
from vllm.v1.simple_kv_offload.host_buffer import host_block_views

logger = init_logger(__name__)

O_DIRECT = getattr(os, "O_DIRECT", 0)
_ALIGNMENT = 4096


def _alloc_aligned(num_slots: int, bpb: int) -> torch.Tensor:
    """Allocate a staging buffer whose base address is O_DIRECT aligned.

    The CPU allocator only guarantees 64-byte alignment, so over-allocate by
    one alignment unit and return an aligned view. The view keeps the backing
    storage alive.
    """
    nbytes = num_slots * bpb
    raw = torch.zeros(nbytes + _ALIGNMENT, dtype=torch.int8, device="cpu")
    offset = -raw.data_ptr() % _ALIGNMENT
    return raw[offset : offset + nbytes].view(num_slots, bpb)


class DiskBackend:
    """Async disk offload backend with pipelined GPU DMA and interleaved IO.

    Architecture:
    - Separate coordinator threads for store and load (never block each other)
    - Interleaved pipeline: DMA slot N while preadv/pwritev slot N-1
    - O_DIRECT by default; page cache is opt-in via use_page_cache

    Same launch_copy interface as DmaCopyBackend so the worker can swap
    backends without changing calling code.
    """

    def __init__(self) -> None:
        self._store_params: BatchMemcpyParams | None = None
        self._load_params: BatchMemcpyParams | None = None
        self._load_stream: torch.cuda.Stream | None = None
        self._store_stream: torch.cuda.Stream | None = None
        self._store_queue: queue.SimpleQueue = queue.SimpleQueue()
        self._load_queue: queue.SimpleQueue = queue.SimpleQueue()
        self._store_thread: threading.Thread | None = None
        self._load_thread: threading.Thread | None = None
        self._shutdown: bool = False
        self._fd: int = -1
        self._disk_path: str = ""
        self._slab_bytes: int = 0
        self._blocks_per_slab: list[int] = []
        # Bytes of a block of each group, its regions side by side.
        self._block_bytes: list[int] = []
        self._store_slot_views: list[memoryview] = []
        self._load_slot_views: list[memoryview] = []

    def init(
        self,
        gpu_caches: dict[str, torch.Tensor],
        group_ids: list[int],
        device: torch.device,
        load_stream: torch.cuda.Stream,
        store_stream: torch.cuda.Stream,
        disk_path: str,
        num_disk_slabs: int,
        slab_bytes: int,
        blocks_per_slab: list[int],
        num_buffer_slots: int = 2,
        use_page_cache: bool = False,
    ) -> None:
        """The file holds `num_disk_slabs` slabs of `slab_bytes`; a slab holds
        `blocks_per_slab[g]` blocks of a group `g` side by side."""
        self._load_stream = load_stream
        self._store_stream = store_stream
        self._slab_bytes = slab_bytes
        self._blocks_per_slab = blocks_per_slab
        self._num_buffer_slots = num_buffer_slots
        self._block_bytes = [0] * len(blocks_per_slab)
        for cache, group_id in zip(gpu_caches.values(), group_ids):
            self._block_bytes[group_id] += cache[0].nbytes
        row_bytes = max(self._block_bytes)

        # The alignment is an O_DIRECT kernel-DMA requirement; buffered I/O
        # through the page cache has no alignment constraint.
        if not use_page_cache:
            assert all(n % _ALIGNMENT == 0 for n in (slab_bytes, *self._block_bytes)), (
                f"slab_bytes={slab_bytes} or block bytes {self._block_bytes} "
                f"not aligned to {_ALIGNMENT}"
            )

        # Separate staging buffers for store and load threads, a block a row
        store_buf = _alloc_aligned(num_buffer_slots, row_bytes)
        pin_tensor(store_buf)
        load_buf = _alloc_aligned(num_buffer_slots, row_bytes)
        pin_tensor(load_buf)

        # Pre-built iovec views per slot (avoid per-transfer .numpy() calls)
        self._store_slot_views = [
            memoryview(store_buf[slot].numpy()) for slot in range(num_buffer_slots)
        ]
        self._load_slot_views = [
            memoryview(load_buf[slot].numpy()) for slot in range(num_buffer_slots)
        ]

        self._store_params = build_params(
            gpu_caches,
            host_block_views(store_buf, gpu_caches, group_ids),
            group_ids,
            store_stream,
            src_access_order=CU_MEMCPY_SRC_ACCESS_ORDER_STREAM,
        )
        self._load_params = build_params(
            host_block_views(load_buf, gpu_caches, group_ids),
            gpu_caches,
            group_ids,
            load_stream,
            src_access_order=CU_MEMCPY_SRC_ACCESS_ORDER_ANY,
        )

        os.makedirs(os.path.dirname(disk_path) or ".", exist_ok=True)
        # Slot contents never outlive the process, so unlink then O_EXCL rather
        # than reopening: a pre-existing file would otherwise keep its own
        # (possibly world-readable) mode, and blocks may encode user prompts.
        with contextlib.suppress(FileNotFoundError):
            os.unlink(disk_path)
        # O_DIRECT by default: page cache would consume the very host DRAM this
        # backend exists to conserve, and doubles the copy on the store path.
        flags = os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
        if not use_page_cache:
            flags |= O_DIRECT
        self._fd = os.open(disk_path, flags, 0o600)
        self._disk_path = disk_path
        os.ftruncate(self._fd, num_disk_slabs * slab_bytes)

        logger.info(
            "DiskBackend: path=%s, slabs=%d, total=%.2f GB, buf=%dx%d bytes"
            " (page_cache=%s)",
            disk_path,
            num_disk_slabs,
            (num_disk_slabs * slab_bytes) / (1024**3),
            num_buffer_slots,
            row_bytes,
            use_page_cache,
        )

        self._store_thread = threading.Thread(
            target=self._store_loop,
            args=(device, store_stream),
            daemon=True,
        )
        self._load_thread = threading.Thread(
            target=self._load_loop,
            args=(device, load_stream),
            daemon=True,
        )
        self._store_thread.start()
        self._load_thread.start()

    def launch_copy(
        self,
        src_blocks: list[int],
        dst_blocks: list[int],
        group_ids: list[int],
        is_store: bool,
        event_idx: int,
        events_list: list[tuple[int, torch.Event]],
        wait_event: torch.Event | None = None,
    ) -> None:
        q = self._store_queue if is_store else self._load_queue
        q.put((src_blocks, dst_blocks, group_ids, event_idx, events_list, wait_event))

    def shutdown(self) -> None:
        if self._shutdown:
            return
        self._shutdown = True
        self._store_queue.put(None)
        self._load_queue.put(None)
        if self._store_thread is not None:
            self._store_thread.join(timeout=10.0)
        if self._load_thread is not None:
            self._load_thread.join(timeout=10.0)
        if self._fd < 0:
            return
        # Slot contents can encode user prompts, so drop the name now rather
        # than leaving them readable until the next run overwrites the file.
        # Unlinking only removes the directory entry: any thread still holding
        # the fd keeps writing to the (now anonymous) inode, which the kernel
        # frees once the last fd goes away.
        with contextlib.suppress(OSError):
            os.unlink(self._disk_path)
        # Closing under a still-running IO thread would let the fd number be
        # reused by an unrelated open(), turning its next pwritev into a write
        # into that file. Leaking one fd for the remaining process lifetime is
        # the cheaper failure.
        if any(
            t is not None and t.is_alive()
            for t in (self._store_thread, self._load_thread)
        ):
            logger.warning(
                "IO thread still running after shutdown timeout; leaking fd %d",
                self._fd,
            )
            return
        os.close(self._fd)
        self._fd = -1

    def _store_loop(
        self,
        device: torch.device,
        stream: torch.cuda.Stream,
    ) -> None:
        current_platform.set_device(device)
        while True:
            item = self._store_queue.get()
            if item is None:
                return
            (src_blocks, dst_blocks, group_ids, event_idx, events_list, wait_event) = (
                item
            )
            if wait_event is not None:
                stream.wait_event(wait_event)
            self._do_store(src_blocks, dst_blocks, group_ids, stream)
            event = torch.Event()
            event.record(stream)
            events_list.append((event_idx, event))

    def _file_range(self, block_id: int, group_id: int) -> tuple[int, int]:
        """Offset and size of a block of a group in the file."""
        blocks_per_slab = self._blocks_per_slab[group_id]
        size = self._block_bytes[group_id]
        slab, idx = divmod(block_id, blocks_per_slab)
        return slab * self._slab_bytes + idx * size, size

    def _writev_slot(self, buf_slot: int, file_offset: int, size: int) -> None:
        view = self._store_slot_views[buf_slot][:size]
        written = os.pwritev(self._fd, [view], file_offset)
        if written < size:
            raise OSError(f"Short write: expected {size} bytes, wrote {written}")

    def _readv_slot(self, buf_slot: int, file_offset: int, size: int) -> None:
        view = self._load_slot_views[buf_slot][:size]
        bytes_read = os.preadv(self._fd, [view], file_offset)
        if bytes_read < size:
            raise OSError(f"Short read: expected {size} bytes, read {bytes_read}")

    def _load_loop(
        self,
        device: torch.device,
        stream: torch.cuda.Stream,
    ) -> None:
        current_platform.set_device(device)
        while True:
            item = self._load_queue.get()
            if item is None:
                return
            (src_blocks, dst_blocks, group_ids, event_idx, events_list, wait_event) = (
                item
            )
            if wait_event is not None:
                stream.wait_event(wait_event)
            self._do_load(src_blocks, dst_blocks, group_ids, stream)
            event = torch.Event()
            event.record(stream)
            events_list.append((event_idx, event))

    def _do_store(
        self,
        gpu_blocks: list[int],
        disk_slots: list[int],
        group_ids: list[int],
        stream: torch.cuda.Stream,
    ) -> None:
        """GPU -> buffer (DMA) -> disk (pwritev), interleaved double-buffer."""
        assert self._store_params is not None
        n = self._num_buffer_slots
        # (DMA event, file offset, size) of the block staged in each slot.
        pending: list[tuple[torch.Event, int, int] | None] = [None] * n

        for i, (gpu_blk, disk_slot, group_id) in enumerate(
            zip(gpu_blocks, disk_slots, group_ids)
        ):
            buf_slot = i % n
            prev = pending[buf_slot]
            if prev is not None:
                prev[0].synchronize()
                self._writev_slot(buf_slot, *prev[1:])

            copy_blocks([gpu_blk], [buf_slot], [group_id], self._store_params)
            ev = torch.Event()
            ev.record(stream)
            pending[buf_slot] = (ev, *self._file_range(disk_slot, group_id))

        for slot, last in enumerate(pending):
            if last is not None:
                last[0].synchronize()
                self._writev_slot(slot, *last[1:])

    def _do_load(
        self,
        disk_slots: list[int],
        gpu_blocks: list[int],
        group_ids: list[int],
        stream: torch.cuda.Stream,
    ) -> None:
        """Disk (preadv) -> buffer -> GPU (DMA), interleaved double-buffer."""
        assert self._load_params is not None
        n = self._num_buffer_slots
        prev_dma_events: list[torch.Event | None] = [None] * n

        for i, (disk_slot, gpu_blk, group_id) in enumerate(
            zip(disk_slots, gpu_blocks, group_ids)
        ):
            buf_slot = i % n
            prev = prev_dma_events[buf_slot]
            if prev is not None:
                prev.synchronize()

            self._readv_slot(buf_slot, *self._file_range(disk_slot, group_id))

            copy_blocks([buf_slot], [gpu_blk], [group_id], self._load_params)
            ev = torch.Event()
            ev.record(stream)
            prev_dma_events[buf_slot] = ev

        for ev in prev_dma_events:
            if ev is not None:
                ev.synchronize()
