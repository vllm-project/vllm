# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""4 KiB-aligned Direct-I/O NVMe cold tier and MFlashKV IoLink adapter.

Plugs into `HiSparseSharedLRUPool.miss_filler` so missed residency units (e.g.,
4-token / 4 KiB Qwen4 QSA FP8 blocks) can be fetched from an L3 NVMe store
asynchronously during cross-layer lookahead prefetch.
"""

from __future__ import annotations

import contextlib
import ctypes
import errno
import os
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.v1.hisparse.runtime import allocate_pinned_host_pool, release_pinned_state

if TYPE_CHECKING:
    from vllm.v1.hisparse.shared_pool import HiSparseSharedLRUPool

logger = init_logger(__name__)

_PAGE_BYTES = 4096


def _load_libc() -> ctypes.CDLL:
    libc = ctypes.CDLL(None, use_errno=True)
    libc.pread.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_longlong,
    ]
    libc.pread.restype = ctypes.c_ssize_t
    libc.pwrite.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_longlong,
    ]
    libc.pwrite.restype = ctypes.c_ssize_t
    return libc


def _align_up(value: int, align: int) -> int:
    return ((value + align - 1) // align) * align


class DirectNVMeMissFiller:
    """4 KiB-aligned Direct-I/O (`O_DIRECT`) NVMe L3 miss filler.

    Uses `libc.pread` / `libc.pwrite` directly into a 4 KiB-aligned CUDA-pinned
    staging buffer across a thread pool (releasing the GIL per syscall to drive
    parallel NVMe queue depth) and scatters staged units straight into the
    shared PureLRU HBM slab via `HiSparseSharedLRUPool.scatter_staged_units`.

    When invoked during asynchronous lookahead prefetch (`async_mode=True`),
    the D2H miss-list fetch, parallel NVMe `pread`, and H2D scatter execute on
    a background coordinator thread so the main thread continues launching
    intermediate GDN + MoE layers without blocking.
    """

    def __init__(
        self,
        *,
        pool: HiSparseSharedLRUPool,
        offload_dir: str | os.PathLike[str],
        num_layers: int,
        num_host_units: int,
        unit_bytes: int,
        max_batch_keys: int,
        io_threads: int = 16,
        use_o_direct: bool = True,
        unlink_on_close: bool = True,
        host_caches: list[torch.Tensor] | None = None,
    ) -> None:
        self.pool = pool
        self.offload_dir = Path(offload_dir)
        self.offload_dir.mkdir(parents=True, exist_ok=True)
        self.num_layers = num_layers
        self.num_host_units = num_host_units
        self.unit_bytes = unit_bytes
        self.aligned_unit_bytes = _align_up(unit_bytes, _PAGE_BYTES)
        self.max_batch_keys = max_batch_keys
        self.io_threads = max(1, io_threads)
        self.unlink_on_close = unlink_on_close
        self.host_caches = host_caches
        self._libc = _load_libc()
        self._closed = False

        # Backing file sized sparsely to [num_layers, num_host_units, aligned_unit].
        self.file_path = self.offload_dir / f"hisparse_l3_kv_{os.getpid()}.bin"
        flags = os.O_RDWR | os.O_CREAT
        self.o_direct_enabled = False
        if use_o_direct and hasattr(os, "O_DIRECT"):
            try:
                self._fd = os.open(self.file_path, flags | os.O_DIRECT, 0o600)
                self.o_direct_enabled = True
            except OSError as exc:
                logger.warning(
                    "HiSparse NVMe tier: O_DIRECT open failed on %s (%s); "
                    "falling back to buffered I/O.",
                    self.file_path,
                    exc,
                )
                self._fd = os.open(self.file_path, flags, 0o600)
        else:
            self._fd = os.open(self.file_path, flags, 0o600)

        total_file_bytes = num_layers * num_host_units * self.aligned_unit_bytes
        os.ftruncate(self._fd, total_file_bytes)

        # 4 KiB-aligned pinned host staging buffer for zero-copy O_DIRECT pread.
        # Allocate outside inference_mode so background I/O threads can safely
        # update staging and scratch buffers regardless of caller mode.
        with torch.inference_mode(False):
            staging_bytes = max_batch_keys * self.aligned_unit_bytes
            self._staging_raw, self._staging_reg = allocate_pinned_host_pool(
                staging_bytes
            )
            self._staging_ptr = self._staging_raw.data_ptr()
            if self.aligned_unit_bytes == self.unit_bytes:
                self._staging_scatter_view = self._staging_raw.view(torch.uint8).view(
                    max_batch_keys, unit_bytes
                )
                self._staging_compact_reg: torch.Tensor | None = None
            else:
                compact_bytes = max_batch_keys * unit_bytes
                compact_raw, compact_reg = allocate_pinned_host_pool(compact_bytes)
                self._staging_scatter_view = compact_raw.view(torch.uint8).view(
                    max_batch_keys, unit_bytes
                )
                self._staging_compact_reg = compact_reg

            # Pinned CPU scratch for miss count and host unit IDs.
            self._num_copy_cpu = torch.empty(1, dtype=torch.int32, pin_memory=True)
            self._miss_host_cpu = torch.empty(
                max_batch_keys, dtype=torch.int32, pin_memory=True
            )
            self._miss_host_gpu, _, self._num_copy_gpu = pool.get_miss_tensors()

            # Preallocated CPU buffer for vectorized C++ NVMe pread offsets.
            self._file_offsets_cpu = torch.empty(max_batch_keys, dtype=torch.int64)
        self._ext_nvme_pread = getattr(pool._ext, "nvme_pread_batch", None)

        # Tracks which (layer_id, host_unit_id) entries are persisted on NVMe.
        self._resident_on_nvme = np.zeros((num_layers, num_host_units), dtype=np.bool_)

        self._io_pool = ThreadPoolExecutor(
            max_workers=self.io_threads, thread_name_prefix="hisparse-nvme-io"
        )
        # Single-worker FIFO coordinator overlaps async prefetch I/O with GPU compute.
        self._coord_pool = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="hisparse-nvme-coord"
        )
        self._pending_lock = threading.Lock()
        self._pending_future: Future[None] | None = None
        self._compact_event = torch.Event()
        self._device_index = pool.shared_hot_slab.device.index

        # Telemetry counters.
        self.nvme_reads = 0
        self.nvme_read_bytes = 0
        self.nvme_writes = 0
        self.nvme_write_bytes = 0
        self.dram_fallback_reads = 0

        logger.info(
            "HiSparse NVMe L3 tier initialized at %s (O_DIRECT=%s, "
            "%d layers x %d units, %d B/unit aligned to %d B, %d I/O threads).",
            self.file_path,
            self.o_direct_enabled,
            num_layers,
            num_host_units,
            unit_bytes,
            self.aligned_unit_bytes,
            self.io_threads,
        )

    def _file_offset(self, layer_id: int, host_unit_id: int) -> int:
        return (
            layer_id * self.num_host_units + host_unit_id
        ) * self.aligned_unit_bytes

    def _pread_exact(self, dst_ptr: int, nbytes: int, offset: int) -> None:
        done = 0
        while done < nbytes:
            ret = self._libc.pread(
                self._fd, dst_ptr + done, nbytes - done, offset + done
            )
            if ret <= 0:
                err = ctypes.get_errno() if ret < 0 else 0
                if ret < 0 and err == errno.EINTR:
                    continue
                raise OSError(
                    err or errno.EIO,
                    f"NVMe pread failed at offset={offset + done}, "
                    f"remaining={nbytes - done}",
                )
            done += ret

    def _pwrite_exact(self, src_ptr: int, nbytes: int, offset: int) -> None:
        done = 0
        while done < nbytes:
            ret = self._libc.pwrite(
                self._fd, src_ptr + done, nbytes - done, offset + done
            )
            if ret <= 0:
                err = ctypes.get_errno() if ret < 0 else 0
                if ret < 0 and err == errno.EINTR:
                    continue
                raise OSError(
                    err or errno.EIO,
                    f"NVMe pwrite failed at offset={offset + done}, "
                    f"remaining={nbytes - done}",
                )
            done += ret

    def write_units(
        self,
        layer_id: int,
        host_unit_ids: Sequence[int] | np.ndarray | torch.Tensor,
        data: torch.Tensor,
    ) -> None:
        """Persist `[N, unit_bytes]` unit payloads to 4 KiB-aligned NVMe slots."""
        if isinstance(host_unit_ids, torch.Tensor):
            unit_ids = host_unit_ids.detach().cpu().numpy().astype(np.int64)
        else:
            unit_ids = np.asarray(host_unit_ids, dtype=np.int64)
        n = int(unit_ids.size)
        if n == 0:
            return
        src_u8 = data.detach().cpu().contiguous().view(torch.uint8).view(n, -1)
        if src_u8.shape[1] != self.unit_bytes:
            raise ValueError(
                f"Expected unit_bytes={self.unit_bytes}, got {src_u8.shape[1]}"
            )
        # Wait for any in-flight reads before reusing the aligned staging buffer.
        self.wait_pending()

        aligned = self.aligned_unit_bytes
        staging_2d = self._staging_raw.view(torch.uint8).view(-1, aligned)
        chunk = self.max_batch_keys
        for start in range(0, n, chunk):
            end = min(start + chunk, n)
            count = end - start
            staging_2d[:count, : self.unit_bytes].copy_(src_u8[start:end])
            if aligned > self.unit_bytes:
                staging_2d[:count, self.unit_bytes :].zero_()
            chunk_ids = unit_ids[start:end]

            def _write_slice(
                t_start: int,
                t_end: int,
                _ids: np.ndarray = chunk_ids,
            ) -> None:
                for i in range(t_start, t_end):
                    hu = int(_ids[i])
                    self._pwrite_exact(
                        self._staging_ptr + i * aligned,
                        aligned,
                        self._file_offset(layer_id, hu),
                    )

            self._run_parallel(count, _write_slice)
            self._resident_on_nvme[layer_id, chunk_ids] = True
            self.nvme_writes += count
            self.nvme_write_bytes += count * aligned

    def _run_parallel(self, count: int, fn: Callable[[int, int], None]) -> None:
        if count <= 4 or self.io_threads == 1:
            fn(0, count)
            return
        workers = min(self.io_threads, count)
        stride = (count + workers - 1) // workers
        futures = []
        for w in range(workers):
            s = w * stride
            e = min(s + stride, count)
            if s < e:
                futures.append(self._io_pool.submit(fn, s, e))
        for fut in futures:
            fut.result()

    def _execute_fill(
        self, layer_id: int, wait_event: torch.Event | None, async_prefetch: bool
    ) -> None:
        with torch.no_grad():
            self._execute_fill_impl(layer_id, wait_event, async_prefetch)

    def _execute_fill_impl(
        self, layer_id: int, wait_event: torch.Event | None, async_prefetch: bool
    ) -> None:
        if self._device_index is not None:
            torch.accelerator.set_device_index(self._device_index)
        if wait_event is not None:
            wait_event.synchronize()
        else:
            torch.accelerator.current_stream().synchronize()

        pool_stream = self.pool.copy_stream
        with pool_stream:
            self._num_copy_cpu.copy_(self._num_copy_gpu, non_blocking=True)
        pool_stream.synchronize()
        n = min(int(self._num_copy_cpu[0].item()), self.max_batch_keys)
        if n <= 0:
            return

        with pool_stream:
            self._miss_host_cpu[:n].copy_(self._miss_host_gpu[:n], non_blocking=True)
        pool_stream.synchronize()
        miss_ids = self._miss_host_cpu[:n].numpy()

        aligned = self.aligned_unit_bytes
        resident = self._resident_on_nvme[layer_id]
        valid_mask = (miss_ids >= 0) & (miss_ids < self.num_host_units)
        all_nvme = bool(
            valid_mask.all() and resident[miss_ids].all()
        )
        staging_2d = self._staging_raw.view(torch.uint8).view(-1, aligned)
        nvme_count = 0
        dram_count = 0

        if all_nvme and self._ext_nvme_pread is not None:
            # Fast path: GIL-free C++ parallel O_DIRECT pread directly into
            # 4 KiB-aligned CUDA-pinned staging memory.
            base_units = layer_id * self.num_host_units
            offsets_np = (miss_ids.astype(np.int64) + base_units) * aligned
            self._file_offsets_cpu[:n].copy_(torch.from_numpy(offsets_np))
            self._ext_nvme_pread(
                self._fd,
                self._staging_ptr,
                self._file_offsets_cpu[:n],
                aligned,
                self.io_threads,
            )
            nvme_count = n
        else:
            host_layer = (
                self.host_caches[layer_id].view(torch.uint8).view(-1, self.unit_bytes)
                if self.host_caches is not None and layer_id < len(self.host_caches)
                else None
            )
            host_layer_ptr = host_layer.data_ptr() if host_layer is not None else 0
            host_layer_rows = host_layer.shape[0] if host_layer is not None else 0

            def _read_slice(t_start: int, t_end: int) -> tuple[int, int]:
                local_nvme = 0
                local_dram = 0
                unit_b = self.unit_bytes
                for i in range(t_start, t_end):
                    hu = int(miss_ids[i])
                    dst_ptr = self._staging_ptr + i * aligned
                    if 0 <= hu < self.num_host_units and resident[hu]:
                        self._pread_exact(
                            dst_ptr,
                            aligned,
                            self._file_offset(layer_id, hu),
                        )
                        local_nvme += 1
                    elif host_layer_ptr and 0 <= hu < host_layer_rows:
                        ctypes.memmove(dst_ptr, host_layer_ptr + hu * unit_b, unit_b)
                        local_dram += 1
                    else:
                        ctypes.memset(dst_ptr, 0, unit_b)
                return local_nvme, local_dram

            if n <= 4 or self.io_threads == 1:
                nvme_count, dram_count = _read_slice(0, n)
            else:
                workers = min(self.io_threads, n)
                stride = (n + workers - 1) // workers
                futs = [
                    self._io_pool.submit(
                        _read_slice, w * stride, min((w + 1) * stride, n)
                    )
                    for w in range(workers)
                    if w * stride < n
                ]
                for fut in futs:
                    c_nvme, c_dram = fut.result()
                    nvme_count += c_nvme
                    dram_count += c_dram

        self.nvme_reads += nvme_count
        self.nvme_read_bytes += nvme_count * aligned
        self.dram_fallback_reads += dram_count

        if aligned != self.unit_bytes:
            self._staging_scatter_view[:n].copy_(staging_2d[:n, : self.unit_bytes])

        with pool_stream:
            self.pool.scatter_staged_units(
                self._staging_scatter_view,
                async_prefetch=async_prefetch,
                num_units=n,
            )

    def wait_pending(self) -> None:
        """Wait for any in-flight async lookahead NVMe fill to finish queueing."""
        with self._pending_lock:
            fut = self._pending_future
            self._pending_future = None
        if fut is not None:
            fut.result()

    def submit_async(self, layer_id: int) -> None:
        """Overlap NVMe `pread` + H2D scatter off the main Python/compute thread."""
        self.wait_pending()
        self._compact_event.record(self.pool.copy_stream)
        with self._pending_lock:
            self._pending_future = self._coord_pool.submit(
                self._execute_fill, layer_id, self._compact_event, True
            )

    def __call__(
        self,
        miss_host_units_ptr: int,
        miss_dst_slots_ptr: int,
        num_to_copy_ptr: int,
        layer_id: int,
        unit_bytes: int,
        stream_ptr: int,
    ) -> None:
        """Synchronous MissFiller entrypoint (critical-path resolve)."""
        del miss_host_units_ptr, miss_dst_slots_ptr, num_to_copy_ptr, stream_ptr
        if unit_bytes != self.unit_bytes:
            raise ValueError(
                f"DirectNVMeMissFiller unit_bytes mismatch: "
                f"expected {self.unit_bytes}, got {unit_bytes}"
            )
        self.wait_pending()
        self._execute_fill(layer_id, wait_event=None, async_prefetch=False)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        with contextlib.suppress(Exception):
            self.wait_pending()
        self._coord_pool.shutdown(wait=True)
        self._io_pool.shutdown(wait=True)
        pinned = [self._staging_reg]
        if self._staging_compact_reg is not None:
            pinned.append(self._staging_compact_reg)
        with contextlib.suppress(Exception):
            release_pinned_state(pinned)
        with contextlib.suppress(OSError):
            os.close(self._fd)
        if self.unlink_on_close:
            with contextlib.suppress(OSError):
                os.unlink(self.file_path)

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()


class MFlashKVIoLinkFiller:
    """Adapter binding MiniMax MFlashKV GPU-initiated NVMe IoLink to PureLRU.

    Accepts any callable or C/CUDA symbol implementing:
        submit(miss_host_units_ptr, miss_dst_slots_ptr, num_to_copy_ptr,
               layer_id, unit_bytes, stream_ptr) -> None
    so clusters equipped with `mflashkv_target.ko` / GPUDirect Storage can drop
    in zero-CPU NVMe gathers without modifying vLLM attention or HiSparse code.
    """

    def __init__(
        self,
        submit_fn: Callable[[int, int, int, int, int, int], None],
    ) -> None:
        self._submit_fn = submit_fn
        self.calls = 0

    def __call__(
        self,
        miss_host_units_ptr: int,
        miss_dst_slots_ptr: int,
        num_to_copy_ptr: int,
        layer_id: int,
        unit_bytes: int,
        stream_ptr: int,
    ) -> None:
        self.calls += 1
        self._submit_fn(
            miss_host_units_ptr,
            miss_dst_slots_ptr,
            num_to_copy_ptr,
            layer_id,
            unit_bytes,
            stream_ptr,
        )


__all__ = ["DirectNVMeMissFiller", "MFlashKVIoLinkFiller"]
