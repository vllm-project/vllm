# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Disk I/O backend for GPU<->NVMe block transfers via zero-GIL Rust engine.

Delegates chunked GPU DMA (`cuMemcpyBatchAsync`), per-store CUDA compute-done
events, and parallel `O_DIRECT` pread/pwrite workers to `libvllm_disk_offload`
so background disk I/O never acquires the Python GIL.
"""

from __future__ import annotations

import array
import contextlib
import ctypes
import os
import sys
from pathlib import Path

import torch

from vllm.logger import init_logger
from vllm.utils.host_memory import pin_tensor, unpin_tensor

logger = init_logger(__name__)

_ALIGNMENT = 4096
# Cap each ping-pong staging slot to 64 MiB (128 MiB/dir, 256 MiB total max)
# and 64 blocks per DMA batch (64 x 819 KiB = 50 MiB/slot for Gemma-4).
_MAX_CHUNK_BLOCKS = 64
_MAX_SLOT_BYTES = 64 * 1024 * 1024
_ERR_BUF_LEN = 512
_STATS_DRAIN_CAP = 256

assert array.array("Q").itemsize == 8, "array('Q') must be 64-bit unsigned"


class _FfiCopyStat(ctypes.Structure):
    _fields_ = [
        ("is_store", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 3),
        ("blocks", ctypes.c_uint32),
        ("wall_us", ctypes.c_uint64),
    ]


class _NativeLib:
    """Loaded `libvllm_disk_offload` handles.

    Uses `PyDLL` (keeps GIL) for non-blocking sub-microsecond calls so the
    engine thread avoids GIL drop/re-acquire penalties under gVisor, and `CDLL`
    (releases GIL) for blocking calls (`create`, `flush`, `destroy`).
    """

    def __init__(self, path: str) -> None:
        self.path = path
        self.cdll = ctypes.CDLL(path)
        self.pydll = ctypes.PyDLL(path)

        u64_p = ctypes.POINTER(ctypes.c_uint64)
        sz_p = ctypes.POINTER(ctypes.c_size_t)
        i64_p = ctypes.POINTER(ctypes.c_int64)
        u8_p = ctypes.c_char_p
        vp = ctypes.c_void_p

        self.create = self.cdll.vllm_disk_offload_create
        self.create.argtypes = [
            u64_p,  # gpu_bases
            sz_p,  # per_tensor_bpb
            ctypes.c_size_t,  # num_tensors
            ctypes.c_size_t,  # num_gpu_blocks
            ctypes.c_uint64,  # load_stream
            ctypes.c_uint64,  # store_stream
            ctypes.c_size_t,  # store_staging_base
            ctypes.c_size_t,  # load_staging_base
            ctypes.c_size_t,  # pipeline_slots
            ctypes.c_size_t,  # chunk_blocks
            ctypes.c_char_p,  # disk_path
            ctypes.c_size_t,  # num_disk_slots
            ctypes.c_uint8,  # use_page_cache
            ctypes.c_size_t,  # io_workers_load
            ctypes.c_size_t,  # io_workers_store
            ctypes.c_uint8,  # use_mock_dma
            u8_p,  # err_buf
            ctypes.c_size_t,  # err_buf_len
        ]
        self.create.restype = vp

        self.launch_store = self.pydll.vllm_disk_offload_launch_store
        self.launch_store.argtypes = [
            vp,
            ctypes.c_void_p,  # gpu_blocks (uint64*)
            ctypes.c_void_p,  # disk_slots (uint64*)
            ctypes.c_size_t,  # num_blocks
            ctypes.c_int64,  # event_idx
            ctypes.c_uint64,  # compute_stream
            u8_p,
            ctypes.c_size_t,
        ]
        self.launch_store.restype = ctypes.c_int32

        self.launch_load = self.pydll.vllm_disk_offload_launch_load
        self.launch_load.argtypes = [
            vp,
            ctypes.c_void_p,  # disk_slots (uint64*)
            ctypes.c_void_p,  # gpu_blocks (uint64*)
            ctypes.c_size_t,  # num_blocks
            ctypes.c_int64,  # event_idx
            u8_p,
            ctypes.c_size_t,
        ]
        self.launch_load.restype = ctypes.c_int32

        self.poll_hwm = self.pydll.vllm_disk_offload_poll_hwm
        self.poll_hwm.argtypes = [
            vp,
            ctypes.c_uint8,
            i64_p,
            u8_p,
            ctypes.c_size_t,
        ]
        self.poll_hwm.restype = ctypes.c_int32

        self.flush = self.cdll.vllm_disk_offload_flush
        self.flush.argtypes = [vp, u8_p, ctypes.c_size_t]
        self.flush.restype = ctypes.c_int32

        self.drain_stats = self.pydll.vllm_disk_offload_drain_stats
        self.drain_stats.argtypes = [
            vp,
            ctypes.POINTER(_FfiCopyStat),
            ctypes.c_size_t,
        ]
        self.drain_stats.restype = ctypes.c_size_t

        self.destroy = self.cdll.vllm_disk_offload_destroy
        self.destroy.argtypes = [vp]
        self.destroy.restype = None


_NATIVE_LIB: _NativeLib | None = None


def _resolve_native_lib_path() -> str:
    env_path = os.environ.get("VLLM_DISK_OFFLOAD_LIB")
    if env_path:
        if os.path.isfile(env_path):
            return env_path
        raise RuntimeError(f"VLLM_DISK_OFFLOAD_LIB={env_path!r} does not exist.")

    lib_name = (
        "libvllm_disk_offload.dylib"
        if sys.platform == "darwin"
        else "libvllm_disk_offload.so"
    )
    here = Path(__file__).resolve()
    candidates = [
        here.parents[2] / lib_name,  # vllm/libvllm_disk_offload.so
        here.parent / lib_name,  # vllm/v1/simple_kv_offload/libvllm_disk_offload.so
        here.parents[3] / "rust" / "target" / "release" / lib_name,
        here.parents[3] / "rust" / "target" / "debug" / lib_name,
    ]
    for cand in candidates:
        if cand.is_file():
            return str(cand)

    searched = ", ".join(str(c) for c in candidates)
    raise RuntimeError(
        f"Native Rust disk offload library ({lib_name}) not found. "
        f"Searched: [{searched}]. Build it with "
        "`cargo build --release --manifest-path rust/Cargo.toml -p vllm-disk-offload` "
        "or set VLLM_DISK_OFFLOAD_LIB."
    )


def _get_native_lib() -> _NativeLib:
    global _NATIVE_LIB
    if _NATIVE_LIB is None:
        _NATIVE_LIB = _NativeLib(_resolve_native_lib_path())
    return _NATIVE_LIB


def _alloc_aligned(num_slots: int, bpb: int) -> torch.Tensor:
    """Allocate a contiguous staging buffer whose base address is 4096-aligned."""
    nbytes = num_slots * bpb
    raw = torch.zeros(nbytes + _ALIGNMENT, dtype=torch.int8, device="cpu")
    offset = -raw.data_ptr() % _ALIGNMENT
    return raw[offset : offset + nbytes].view(num_slots, bpb)


class DiskBackend:
    """Zero-GIL Rust disk offload backend with chunked GPU DMA and parallel IO.

    Architecture:
    - Separate Rust OS coordinator threads for store and load (zero GIL)
    - Double-buffered chunked staging (up to 64 blocks / 64 MiB per slot)
    - Separate write and read file descriptors with QD=4 parallel O_DIRECT I/O
    - Pooled per-store CUDA compute-done events and atomic HWM completion poll
    """

    def __init__(self) -> None:
        self._lib: _NativeLib | None = None
        self._handle: int | None = None
        self._shutdown: bool = False
        self._disk_path: str = ""
        self._total_block_bytes: int = 0
        self._pipeline_slots: int = 0
        self._chunk_blocks: int = 0
        self._store_staging: torch.Tensor | None = None
        self._load_staging: torch.Tensor | None = None
        self._pinned: bool = False
        self._err_buf = ctypes.create_string_buffer(_ERR_BUF_LEN)
        self._hwm_out = ctypes.c_int64(-1)
        self._stats_buf = (_FfiCopyStat * _STATS_DRAIN_CAP)()

    def init(
        self,
        gpu_caches: dict[str, torch.Tensor],
        device: torch.device,
        load_stream: torch.cuda.Stream | None,
        store_stream: torch.cuda.Stream | None,
        disk_path: str,
        num_disk_slots: int,
        total_block_bytes: int,
        num_buffer_slots: int = 2,
        use_page_cache: bool = False,
        io_workers_load: int = 4,
        io_workers_store: int = 1,
        use_mock_dma: bool = False,
    ) -> None:
        # The stride alignment is an O_DIRECT kernel-DMA requirement; buffered
        # I/O through the page cache has no alignment constraint.
        if not use_page_cache:
            assert total_block_bytes % _ALIGNMENT == 0, (
                f"total_block_bytes={total_block_bytes} not aligned to {_ALIGNMENT}"
            )

        tensors = list(gpu_caches.values())
        assert tensors, "gpu_caches must be non-empty"
        per_tensor_bpb = [t.stride(0) * t.element_size() for t in tensors]
        assert sum(per_tensor_bpb) == total_block_bytes
        num_gpu_blocks = min(t.shape[0] for t in tensors)

        pipeline_slots = 1 if num_buffer_slots == 1 else 2
        max_by_bytes = max(1, _MAX_SLOT_BYTES // total_block_bytes)
        chunk_blocks = max(1, min(_MAX_CHUNK_BLOCKS, num_disk_slots, max_by_bytes))
        total_staging_blocks = pipeline_slots * chunk_blocks

        self._store_staging = _alloc_aligned(total_staging_blocks, total_block_bytes)
        self._load_staging = _alloc_aligned(total_staging_blocks, total_block_bytes)
        try:
            pin_tensor(self._store_staging)
            try:
                pin_tensor(self._load_staging)
            except Exception:
                unpin_tensor(self._store_staging)
                raise
            self._pinned = True

            lib = _get_native_lib()
            n_tensors = len(tensors)
            gpu_bases_arr = (ctypes.c_uint64 * n_tensors)(
                *(t.data_ptr() for t in tensors)
            )
            bpbs_arr = (ctypes.c_size_t * n_tensors)(*per_tensor_bpb)

            load_stream_ptr = 0 if load_stream is None else load_stream.cuda_stream
            store_stream_ptr = 0 if store_stream is None else store_stream.cuda_stream

            handle = lib.create(
                gpu_bases_arr,
                bpbs_arr,
                n_tensors,
                num_gpu_blocks,
                load_stream_ptr,
                store_stream_ptr,
                self._store_staging.data_ptr(),
                self._load_staging.data_ptr(),
                pipeline_slots,
                chunk_blocks,
                os.fsencode(disk_path),
                num_disk_slots,
                1 if use_page_cache else 0,
                max(1, io_workers_load),
                max(1, io_workers_store),
                1 if use_mock_dma else 0,
                self._err_buf,
                _ERR_BUF_LEN,
            )
            if not handle:
                msg = self._err_buf.value.decode("utf-8", errors="replace")
                raise RuntimeError(f"Rust DiskBackend init failed: {msg}")
        except Exception:
            if self._pinned:
                if self._load_staging is not None:
                    unpin_tensor(self._load_staging)
                if self._store_staging is not None:
                    unpin_tensor(self._store_staging)
                self._pinned = False
            self._store_staging = None
            self._load_staging = None
            raise

        self._lib = lib
        self._handle = handle
        self._disk_path = disk_path
        self._total_block_bytes = total_block_bytes
        self._pipeline_slots = pipeline_slots
        self._chunk_blocks = chunk_blocks

        staging_mib = (2 * total_staging_blocks * total_block_bytes) / (1024**2)
        logger.info(
            "DiskBackend [RUST]: path=%s, slots=%d, total=%.2f GB, "
            "staging=%dx%d blocks (%.1f MiB total), io_workers=%dr/%dw "
            "(page_cache=%s, lib=%s)",
            disk_path,
            num_disk_slots,
            (num_disk_slots * total_block_bytes) / (1024**3),
            pipeline_slots,
            chunk_blocks,
            staging_mib,
            max(1, io_workers_load),
            max(1, io_workers_store),
            use_page_cache,
            lib.path,
        )

    def _raise_native_error(self, op: str) -> None:
        msg = self._err_buf.value.decode("utf-8", errors="replace")
        raise RuntimeError(f"Rust DiskBackend {op} failed: {msg}")

    def launch_store(
        self,
        gpu_blocks: list[int],
        disk_slots: list[int],
        event_idx: int,
        compute_stream: int = 0,
    ) -> None:
        assert self._lib is not None and self._handle is not None
        n = len(gpu_blocks)
        if n == 0:
            rc = self._lib.launch_store(
                self._handle,
                None,
                None,
                0,
                event_idx,
                compute_stream,
                self._err_buf,
                _ERR_BUF_LEN,
            )
        else:
            src_arr = array.array("Q", gpu_blocks)
            dst_arr = array.array("Q", disk_slots)
            rc = self._lib.launch_store(
                self._handle,
                src_arr.buffer_info()[0],
                dst_arr.buffer_info()[0],
                n,
                event_idx,
                compute_stream,
                self._err_buf,
                _ERR_BUF_LEN,
            )
        if rc != 0:
            self._raise_native_error("launch_store")

    def launch_load(
        self,
        disk_slots: list[int],
        gpu_blocks: list[int],
        event_idx: int,
    ) -> None:
        assert self._lib is not None and self._handle is not None
        n = len(disk_slots)
        if n == 0:
            rc = self._lib.launch_load(
                self._handle,
                None,
                None,
                0,
                event_idx,
                self._err_buf,
                _ERR_BUF_LEN,
            )
        else:
            src_arr = array.array("Q", disk_slots)
            dst_arr = array.array("Q", gpu_blocks)
            rc = self._lib.launch_load(
                self._handle,
                src_arr.buffer_info()[0],
                dst_arr.buffer_info()[0],
                n,
                event_idx,
                self._err_buf,
                _ERR_BUF_LEN,
            )
        if rc != 0:
            self._raise_native_error("launch_load")

    def launch_copy(
        self,
        src_blocks: list[int],
        dst_blocks: list[int],
        is_store: bool,
        event_idx: int,
        events_list: list[tuple[int, torch.Event]] | None = None,
        wait_event: torch.Event | None = None,
    ) -> None:
        """Compatibility adapter; SimpleCPUOffloadWorker calls launch_store/load."""
        if is_store:
            stream_ptr = (
                torch.cuda.current_stream().cuda_stream
                if torch.cuda.is_available()
                else 0
            )
            self.launch_store(src_blocks, dst_blocks, event_idx, stream_ptr)
        else:
            self.launch_load(src_blocks, dst_blocks, event_idx)

    def poll_hwm(self, is_store: bool) -> int:
        assert self._lib is not None and self._handle is not None
        rc = self._lib.poll_hwm(
            self._handle,
            1 if is_store else 0,
            ctypes.byref(self._hwm_out),
            self._err_buf,
            _ERR_BUF_LEN,
        )
        if rc != 0:
            self._raise_native_error("poll_hwm")
        return int(self._hwm_out.value)

    def flush_and_sync_all(self) -> None:
        assert self._lib is not None and self._handle is not None
        rc = self._lib.flush(self._handle, self._err_buf, _ERR_BUF_LEN)
        if rc != 0:
            self._raise_native_error("flush")

    def drain_stats(self) -> list[tuple[bool, int, int]]:
        if self._lib is None or self._handle is None:
            return []
        n = self._lib.drain_stats(self._handle, self._stats_buf, _STATS_DRAIN_CAP)
        if n == 0:
            return []
        return [
            (
                bool(self._stats_buf[i].is_store),
                int(self._stats_buf[i].blocks),
                int(self._stats_buf[i].wall_us),
            )
            for i in range(n)
        ]

    def shutdown(self) -> None:
        if self._shutdown:
            return
        self._shutdown = True
        if self._lib is not None and self._handle is not None:
            # Joins all Rust background threads, unlinks and closes FDs before
            # unpinning/freeing staging buffers.
            self._lib.destroy(self._handle)
            self._handle = None
        if self._pinned:
            if self._load_staging is not None:
                unpin_tensor(self._load_staging)
            if self._store_staging is not None:
                unpin_tensor(self._store_staging)
            self._pinned = False
        self._store_staging = None
        self._load_staging = None

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.shutdown()
