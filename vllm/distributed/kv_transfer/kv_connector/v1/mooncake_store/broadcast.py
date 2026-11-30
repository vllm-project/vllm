# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-NCCL intra-node NVLink broadcast for replicated Mooncake KV shards."""

import ctypes
import queue
import socket
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Hashable, Sequence
from contextlib import AbstractContextManager, nullcontext, suppress
from dataclasses import dataclass, field
from typing import Any

import torch

from vllm.distributed import get_tp_group
from vllm.distributed.device_communicators.shm_broadcast import memory_fence
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.coordinator import (
    KVCacheGroup,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.data import (
    ChunkedTokenDatabase,
)
from vllm.logger import init_logger

logger = init_logger(__name__)

# Total per-rank CUDA-IPC staging budget (split 1/factor send + (factor-1)/factor recv).
DEFAULT_NVLINK_BROADCAST_STAGING_BYTES_PER_RANK = 128 * 1024 * 1024
DEFAULT_NVLINK_BROADCAST_BARRIER_TIMEOUT_S = 60.0

_CUDA_MEMCPY_DEVICE_TO_DEVICE = 3


class _BarrierAbortedError(RuntimeError):
    """Raised when a peer aborts or tears down a replica barrier."""


def _attach_shm_untracked(name: str) -> Any:
    """Attach to an existing POSIX shared-memory segment without registering it
    with `multiprocessing.resource_tracker`.

    The creator rank unlinks the segment immediately after all local peers
    attach. Leaving non-creator ranks registered with `resource_tracker` causes
    spurious `FileNotFoundError` leaked-shm warnings on worker shutdown.
    """
    from multiprocessing.shared_memory import SharedMemory

    if sys.version_info >= (3, 13):
        return SharedMemory(name=name, create=False, track=False)
    from multiprocessing import resource_tracker

    shm = SharedMemory(name=name, create=False)
    with suppress(Exception):
        resource_tracker.unregister(
            shm._name,  # type: ignore[attr-defined]
            "shared_memory",
        )
    return shm


def _drain_cuda_error(cudart: Any) -> None:
    """Clear any sticky CUDA/HIP runtime error left on the current thread."""
    get_last_err = getattr(cudart, "cudaGetLastError", None)
    if callable(get_last_err):
        with suppress(Exception):
            get_last_err()


def _all_ranks_true(group: Any, local_ok: bool) -> bool:
    """Collective AND over a CPU process group to keep all ranks in lockstep."""
    flag = torch.tensor(int(local_ok), dtype=torch.int32, device="cpu")
    torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN, group=group)
    return bool(flag.item())


class _ShmReplicaBarrier:
    """Lock-free single-node shared-memory barrier + 1-bit error reduction.

    Each peer owns one 64-byte cache line in an anonymous POSIX shared-memory
    segment (unlinked right after all peers attach so zero files leak on crash):
      word[0..3]: 4-way double-buffered `(gen << 1) | err_flag` slots indexed by
                  `gen & 3`
      word[4]:    per-rank abort flag (0 = healthy, 1 = aborted/closing)

    Every peer must observe generation `g` from all peers before advancing to
    `g + 1`, so peers stay within 1 generation of one another and 4 slots
    prevent slot reuse while any peer is still reading an earlier slot.
    `memory_fence()` enforces release/acquire ordering across processes on
    weakly ordered architectures (such as ARM64 / Grace Hopper / Grace Blackwell).
    """

    STRIDE_WORDS = 8  # 64 bytes per rank (one cache line)
    STRIDE_BYTES = STRIDE_WORDS * 8
    _ABORT_WORD = 4

    def __init__(
        self,
        shm: Any,
        my_rank: int,
        world_size: int,
        *,
        timeout_s: float = DEFAULT_NVLINK_BROADCAST_BARRIER_TIMEOUT_S,
    ) -> None:
        required_bytes = world_size * self.STRIDE_BYTES
        if shm.buf is None or len(shm.buf) < required_bytes:
            raise ValueError(
                f"Shared memory buffer too small for world_size={world_size}: "
                f"need {required_bytes} bytes"
            )
        self._shm = shm
        self._my_rank = my_rank
        self._world_size = world_size
        self._timeout_s = max(0.01, timeout_s)
        self._gen = 0
        self._aborted = False
        self._words: memoryview | None = memoryview(shm.buf).cast("Q")

    def abort(self) -> None:
        """Signal all peers to break out of any active or future barrier."""
        self._aborted = True
        words = self._words
        if words is not None:
            with suppress(Exception):
                memory_fence()
                words[self._my_rank * self.STRIDE_WORDS + self._ABORT_WORD] = 1
                memory_fence()

    def is_aborted(self) -> bool:
        """Return True if this rank or any peer has aborted the barrier."""
        words = self._words
        if self._aborted or words is None:
            return True
        try:
            memory_fence()
            for r in range(self._world_size):
                if words[r * self.STRIDE_WORDS + self._ABORT_WORD]:
                    self._aborted = True
                    return True
        except (ValueError, TypeError):
            # Memoryview was released concurrently by close().
            self._aborted = True
            return True
        return False

    def barrier(self, err_flag: int = 0) -> int:
        if self._aborted or self._words is None:
            raise _BarrierAbortedError("Replica barrier already aborted")
        words = self._words
        self._gen += 1
        gen = self._gen
        slot = gen & 3
        my_val = (gen << 1) | (1 if err_flag else 0)
        # Release fence: make prior host/DMA work visible before publishing arrival.
        memory_fence()
        words[self._my_rank * self.STRIDE_WORDS + slot] = my_val

        abort_indices = tuple(
            r * self.STRIDE_WORDS + self._ABORT_WORD for r in range(self._world_size)
        )
        any_err = 1 if err_flag else 0
        deadline = time.monotonic() + self._timeout_s
        for peer in range(self._world_size):
            if peer == self._my_rank:
                continue
            peer_slot_idx = peer * self.STRIDE_WORDS + slot
            spins = 0
            while True:
                if self._aborted or any(words[idx] for idx in abort_indices):
                    self._aborted = True
                    raise _BarrierAbortedError(
                        f"Replica barrier aborted while waiting for peer {peer}"
                    )
                val = words[peer_slot_idx]
                if (val >> 1) >= gen:
                    if val & 1:
                        any_err = 1
                    break
                spins += 1
                if (spins & 255) == 0 and time.monotonic() > deadline:
                    self.abort()
                    raise TimeoutError(
                        f"Timed out after {self._timeout_s:.1f}s waiting on "
                        f"replica barrier peer {peer} (gen={gen})"
                    )
                if spins > 2000:
                    time.sleep(0.00005)
        # Acquire fence: order subsequent DMA reads / buffer reuse after peer arrival.
        memory_fence()
        return any_err

    def sync_error(self, had_error: bool) -> bool:
        return bool(self.barrier(1 if had_error else 0))

    def close(self) -> None:
        self.abort()
        if self._words is not None:
            with suppress(Exception):
                self._words.release()
            self._words = None
        if self._shm is not None:
            with suppress(Exception):
                self._shm.close()
            self._shm = None


def _wrap_cuda_uint8_ptr(ptr: int, nbytes: int, device: torch.device) -> torch.Tensor:
    from types import SimpleNamespace

    cai = {
        "shape": (nbytes,),
        "typestr": "|u1",
        "data": (ptr, False),
        "version": 3,
    }
    return torch.as_tensor(SimpleNamespace(__cuda_array_interface__=cai), device=device)


class _CudaIpcReplicaGroup:
    """Zero-NCCL NVLink broadcaster using CUDA IPC + Copy Engine DMA.

    Running NCCL collectives from a background thread concurrently with
    `execute_model` CUDA graphs / TP AllReduce on the same GPU can trigger
    cross-communicator ABBA deadlocks. Instead, this transport pre-allocates
    bounded raw `cudaMalloc` send (`1/factor`) and receive (`(factor-1)/factor`)
    staging buffers per rank, exchanges CUDA IPC handles for the send buffer
    once at startup, synchronizes peers on CPU via `_ShmReplicaBarrier`, and
    copies peer chunks over NVLink using `cudaMemcpyAsync` (hardware Copy Engine
    DMA, zero SMs, zero NCCL).
    """

    def __init__(
        self,
        *,
        cudart: Any,
        device: torch.device,
        my_rank: int,
        world_size: int,
        send_slot_bytes: int,
        local_send_ptr: int,
        local_recv_ptr: int,
        peer_ptrs: tuple[int, ...],
        shm_barrier: _ShmReplicaBarrier,
    ) -> None:
        self._cudart = cudart
        self._device = device
        self._my_rank = my_rank
        self._world_size = world_size
        self._send_slot_bytes = send_slot_bytes
        self._recv_bytes = (world_size - 1) * send_slot_bytes
        self._local_send_ptr = local_send_ptr
        self._local_recv_ptr = local_recv_ptr
        self._peer_ptrs = peer_ptrs
        self._shm_barrier = shm_barrier
        self._closed = False

        self.local_send_buffer: torch.Tensor | None = _wrap_cuda_uint8_ptr(
            local_send_ptr, send_slot_bytes, device
        )
        self.local_recv_buffer: torch.Tensor | None = _wrap_cuda_uint8_ptr(
            local_recv_ptr, self._recv_bytes, device
        )

    def is_healthy(self) -> bool:
        return not self._closed and not self._shm_barrier.is_aborted()

    def sync_error(self, had_error: bool) -> bool:
        try:
            return self._shm_barrier.sync_error(had_error)
        except Exception:
            self.abort()
            raise

    def abort(self) -> None:
        self._shm_barrier.abort()

    def all_gather(
        self,
        recv_bytes_view: torch.Tensor,
        send_bytes_view: torch.Tensor,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        """Pull each peer's `send_bytes_view` into `(world_size - 1)` packed
        peer slots in `recv_bytes_view` (excluding `my_rank`)."""
        chunk_bytes = send_bytes_view.numel()
        if chunk_bytes == 0:
            return
        assert chunk_bytes <= self._send_slot_bytes, (
            f"chunk_bytes={chunk_bytes} exceeds IPC send_slot_bytes="
            f"{self._send_slot_bytes}"
        )
        assert recv_bytes_view.numel() >= (self._world_size - 1) * chunk_bytes, (
            f"recv_bytes_view ({recv_bytes_view.numel()} B) smaller than "
            f"{(self._world_size - 1) * chunk_bytes} B"
        )
        stream_ptr = ctypes.c_void_p(stream.cuda_stream if stream is not None else 0)
        try:
            if send_bytes_view.data_ptr() != self._local_send_ptr:
                self._cudart.cudaMemcpyAsync(
                    ctypes.c_void_p(self._local_send_ptr),
                    ctypes.c_void_p(send_bytes_view.data_ptr()),
                    chunk_bytes,
                    stream_ptr,
                    kind=_CUDA_MEMCPY_DEVICE_TO_DEVICE,
                )

            # Ensure all local pack writes have landed in HBM before peers read.
            if stream is not None:
                stream.synchronize()
            else:
                torch.accelerator.synchronize(self._device)

            self._shm_barrier.barrier(0)

            recv_base = recv_bytes_view.data_ptr()
            slot_idx = 0
            for src in range(self._world_size):
                if src == self._my_rank:
                    continue
                self._cudart.cudaMemcpyAsync(
                    ctypes.c_void_p(recv_base + slot_idx * chunk_bytes),
                    ctypes.c_void_p(self._peer_ptrs[src]),
                    chunk_bytes,
                    stream_ptr,
                    kind=_CUDA_MEMCPY_DEVICE_TO_DEVICE,
                )
                slot_idx += 1

            # Ensure peer DMA reads finish before peers reuse their send buffers.
            if stream is not None:
                stream.synchronize()
            else:
                torch.accelerator.synchronize(self._device)

            self._shm_barrier.barrier(0)
        except Exception:
            _drain_cuda_error(self._cudart)
            self.abort()
            raise

    def destroy(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._shm_barrier.close()
        self.local_send_buffer = None
        self.local_recv_buffer = None
        with suppress(Exception):
            torch.accelerator.set_device_index(self._device)
        for idx, ptr in enumerate(self._peer_ptrs):
            if idx != self._my_rank and ptr:
                try:
                    self._cudart.cudaIpcCloseMemHandle(ctypes.c_void_p(ptr))
                except Exception:
                    _drain_cuda_error(self._cudart)
        if self._local_recv_ptr:
            try:
                self._cudart.cudaFree(ctypes.c_void_p(self._local_recv_ptr))
            except Exception:
                _drain_cuda_error(self._cudart)
            self._local_recv_ptr = 0
        if self._local_send_ptr:
            try:
                self._cudart.cudaFree(ctypes.c_void_p(self._local_send_ptr))
            except Exception:
                _drain_cuda_error(self._cudart)
            self._local_send_ptr = 0


def _as_wide_region_views(
    views: tuple[torch.Tensor, ...],
) -> tuple[tuple[torch.Tensor, ...], int]:
    """Reinterpret 2D uint8 (num_blocks, width) region views as int64 when
    every region is 8-byte aligned in storage offset, pointer, stride, and
    width so index_select/index_copy_ move 8 bytes per element."""
    if views and all(
        v.shape[1] % 8 == 0
        and v.stride(0) % 8 == 0
        and v.stride(1) == 1
        and v.storage_offset() % 8 == 0
        and v.data_ptr() % 8 == 0
        for v in views
    ):
        wide = tuple(
            torch.empty(0, dtype=torch.int64, device=v.device).set_(
                v.untyped_storage(),
                v.storage_offset() // 8,
                (v.shape[0], v.shape[1] // 8),
                (v.stride(0) // 8, 1),
            )
            for v in views
        )
        return wide, 8
    return views, 1


@dataclass
class _ShardBroadcastOp:
    """One replicated (group, shard) whose blocks are fetched striped across TCP
    and replicated across peers via NVLink broadcast."""

    replica_tp_ranks: tuple[int, ...]
    my_replica_rank: int
    region_byte_views: tuple[torch.Tensor, ...]
    # blocks_by_replica_rank[r] lists physical KV block IDs fetched by rank r.
    blocks_by_replica_rank: tuple[list[int], ...]


@dataclass
class _LoadBroadcastTicket:
    req_id: str
    tcp_done: threading.Event = field(default_factory=threading.Event)
    broadcast_ops: list[_ShardBroadcastOp] = field(default_factory=list)
    replicated_failed: bool = False
    all_replicated_block_ids: list[int] = field(default_factory=list)
    local_failed: bool = False
    local_failed_block_ids: list[int] = field(default_factory=list)


class _ReplicatedShardBroadcaster:
    """Striped-GET + intra-node NVLink broadcaster for TP-replicated KV shards.

    `start_load_kv` enqueues requests in deterministic FIFO order identical
    across all TP ranks. Recv threads fetch only `1/factor` of each replicated
    shard from Mooncake and signal `complete_tcp(...)`. This single daemon
    thread drains tickets in exact FIFO order so peer barriers stay lockstep
    even when multiple recv threads finish remote GETs out of order.
    """

    def __init__(
        self,
        communicators: dict[tuple[int, ...], Any],
        device: torch.device,
        *,
        is_hma_required: bool = False,
        staging_bytes_per_rank: int = DEFAULT_NVLINK_BROADCAST_STAGING_BYTES_PER_RANK,
        record_operation: Callable[..., None] | None = None,
    ) -> None:
        self._communicators = dict(communicators)
        self._device = device
        self._is_cuda = device.type == "cuda"
        self._stream: torch.cuda.Stream | None = (
            torch.cuda.Stream(device=device, priority=-1) if self._is_cuda else None
        )
        self._is_hma_required = is_hma_required
        self._staging_bytes_per_rank = max(1, staging_bytes_per_rank)
        self._record_operation_cb = record_operation
        self._send_buf: torch.Tensor | None = None
        self._recv_buf: torch.Tensor | None = None

        self._order_queue: queue.Queue[_LoadBroadcastTicket | None] = queue.Queue()
        self._tickets_lock = threading.Lock()
        self._tickets: dict[Hashable, deque[_LoadBroadcastTicket]] = {}
        self._done_lock = threading.Lock()
        self._finished_requests: set[str] = set()
        self._failed_requests: set[str] = set()
        self._invalid_block_ids: set[int] = set()
        self._closed = False
        self._shutdown_event = threading.Event()

        self._thread = threading.Thread(
            target=self._run,
            name="MooncakeReplicatedShardBroadcaster",
            daemon=True,
        )
        self._thread.start()

    def supports(self, replica_tp_ranks: tuple[int, ...]) -> bool:
        if self._closed:
            return False
        comm = self._communicators.get(replica_tp_ranks)
        if comm is None:
            return False
        is_healthy = getattr(comm, "is_healthy", None)
        return bool(is_healthy()) if callable(is_healthy) else True

    def abort(self) -> None:
        """Abort all replica barriers so no peer stays blocked on failure."""
        for comm in list(self._communicators.values()):
            abort_fn = getattr(comm, "abort", None)
            if callable(abort_fn):
                with suppress(Exception):
                    abort_fn()

    def enqueue_request(
        self, req_id: str, *, ticket_key: Hashable | None = None
    ) -> _LoadBroadcastTicket:
        key = ticket_key if ticket_key is not None else req_id
        ticket = _LoadBroadcastTicket(req_id=req_id)
        with self._tickets_lock:
            self._tickets.setdefault(key, deque()).append(ticket)
        self._order_queue.put(ticket)
        return ticket

    def complete_tcp(
        self,
        req_id: str,
        broadcast_ops: list[_ShardBroadcastOp],
        *,
        replicated_failed: bool,
        all_replicated_block_ids: list[int],
        local_failed: bool,
        local_failed_block_ids: list[int],
        ticket_key: Hashable | None = None,
    ) -> None:
        key = ticket_key if ticket_key is not None else req_id
        with self._tickets_lock:
            pending = self._tickets.get(key)
            if not pending and key != req_id:
                key = req_id
                pending = self._tickets.get(key)
            ticket = pending.popleft() if pending else None
            if pending is not None and not pending:
                self._tickets.pop(key, None)
        if ticket is None:
            # Allows unit tests to submit directly to the recv queue without
            # going through MooncakeStoreWorker.start_load_kv().
            ticket = _LoadBroadcastTicket(req_id=req_id)
            self._order_queue.put(ticket)
        ticket.broadcast_ops = broadcast_ops
        ticket.replicated_failed = replicated_failed
        ticket.all_replicated_block_ids = all_replicated_block_ids
        ticket.local_failed = local_failed
        ticket.local_failed_block_ids = local_failed_block_ids
        ticket.tcp_done.set()

    def _report_load_error(self, req_id: str, block_ids: list[int]) -> None:
        with self._done_lock:
            self._failed_requests.add(req_id)
            if not self._is_hma_required:
                self._invalid_block_ids.update(block_ids)

    def _mark_finished(self, req_id: str) -> None:
        with self._done_lock:
            self._finished_requests.add(req_id)

    def get_and_clear_finished_requests(self) -> set[str]:
        with self._done_lock:
            done = self._finished_requests.copy()
            self._finished_requests.clear()
        return done

    def get_and_clear_failed_requests(self) -> set[str]:
        with self._done_lock:
            failed = self._failed_requests.copy()
            self._failed_requests.clear()
        return failed

    def get_and_clear_block_ids_with_load_errors(self) -> set[int]:
        with self._done_lock:
            invalid = self._invalid_block_ids.copy()
            self._invalid_block_ids.clear()
        return invalid

    def _ensure_fallback_buffers(
        self, send_bytes: int, recv_bytes: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if send_bytes > 0 and (
            self._send_buf is None or self._send_buf.numel() < send_bytes
        ):
            self._send_buf = torch.empty(
                send_bytes, dtype=torch.uint8, device=self._device
            )
        if recv_bytes > 0 and (
            self._recv_buf is None or self._recv_buf.numel() < recv_bytes
        ):
            self._recv_buf = torch.empty(
                recv_bytes, dtype=torch.uint8, device=self._device
            )
        assert self._send_buf is not None and self._recv_buf is not None
        return self._send_buf, self._recv_buf

    def _sync_stream(self) -> None:
        if self._stream is not None:
            self._stream.synchronize()

    def _execute_group_broadcast(
        self,
        replica_tp_ranks: tuple[int, ...],
        ops: list[_ShardBroadcastOp],
        replicated_failed: bool,
    ) -> bool:
        comm = self._communicators[replica_tp_ranks]
        start_time = time.perf_counter()
        stream_ctx: AbstractContextManager[Any] = (
            torch.cuda.stream(self._stream)
            if self._stream is not None
            else nullcontext()
        )
        total_replicated_keys = 0
        total_replicated_bytes = 0
        ipc_send_buf: torch.Tensor | None = getattr(comm, "local_send_buffer", None)
        ipc_recv_buf: torch.Tensor | None = getattr(comm, "local_recv_buffer", None)
        try:
            any_err = bool(comm.sync_error(replicated_failed))
            if any_err:
                if self._record_operation_cb is not None:
                    self._record_operation_cb(
                        "load_nvlink_broadcast",
                        time.perf_counter() - start_time,
                        0,
                        num_bytes=0,
                        status="partial_failure",
                    )
                return False

            with stream_ctx:
                for op in ops:
                    factor = len(op.replica_tp_ranks)
                    my_rank = op.my_replica_rank
                    views = op.region_byte_views
                    total_block_bytes = sum(v.shape[1] for v in views)
                    max_k = max((len(b) for b in op.blocks_by_replica_rank), default=0)
                    if max_k == 0 or total_block_bytes == 0:
                        continue
                    send_budget = (
                        ipc_send_buf.numel()
                        if ipc_send_buf is not None
                        else max(1, self._staging_bytes_per_rank // factor)
                    )
                    chunk_blocks = max(1, send_budget // total_block_bytes)
                    actual_chunk = min(chunk_blocks, max_k)
                    send_needed = actual_chunk * total_block_bytes
                    recv_needed = (factor - 1) * send_needed

                    if (
                        ipc_send_buf is not None
                        and ipc_recv_buf is not None
                        and ipc_send_buf.numel() >= send_needed
                        and ipc_recv_buf.numel() >= recv_needed
                    ):
                        send_flat = ipc_send_buf
                        recv_flat = ipc_recv_buf
                    elif (
                        ipc_send_buf is not None and ipc_send_buf.numel() >= send_needed
                    ):
                        send_flat = ipc_send_buf
                        if (
                            self._recv_buf is None
                            or self._recv_buf.numel() < recv_needed
                        ):
                            self._recv_buf = torch.empty(
                                recv_needed, dtype=torch.uint8, device=self._device
                            )
                        recv_flat = self._recv_buf
                    else:
                        send_flat, recv_flat = self._ensure_fallback_buffers(
                            send_needed, recv_needed
                        )

                    wide_views, elem_bytes = _as_wide_region_views(views)
                    total_block_elems = total_block_bytes // elem_bytes
                    for offset in range(0, max_k, chunk_blocks):
                        k = min(chunk_blocks, max_k - offset)
                        send_bytes_view = send_flat[: k * total_block_bytes].view(
                            k, total_block_bytes
                        )
                        recv_bytes_view = recv_flat[
                            : (factor - 1) * k * total_block_bytes
                        ].view((factor - 1) * k, total_block_bytes)
                        use_wide = (
                            elem_bytes == 8
                            and send_bytes_view.data_ptr() % 8 == 0
                            and recv_bytes_view.data_ptr() % 8 == 0
                        )
                        active_views = wide_views if use_wide else views
                        active_width = (
                            total_block_elems if use_wide else total_block_bytes
                        )
                        if use_wide:
                            send_view = send_bytes_view.view(torch.int64).view(
                                k, active_width
                            )
                            recv_view = recv_bytes_view.view(torch.int64).view(
                                (factor - 1) * k, active_width
                            )
                        else:
                            send_view = send_bytes_view
                            recv_view = recv_bytes_view

                        my_bids = op.blocks_by_replica_rank[my_rank][
                            offset : offset + k
                        ]
                        if my_bids:
                            my_idx = torch.tensor(
                                my_bids, dtype=torch.long, device=self._device
                            )
                            if len(active_views) == 1:
                                torch.index_select(
                                    active_views[0],
                                    0,
                                    my_idx,
                                    out=send_view[: len(my_bids)],
                                )
                            else:
                                col = 0
                                n_mine = len(my_bids)
                                for view in active_views:
                                    width = view.shape[1]
                                    torch.index_select(
                                        view,
                                        0,
                                        my_idx,
                                        out=send_view[:n_mine, col : col + width],
                                    )
                                    col += width

                        comm.all_gather(
                            recv_bytes_view, send_bytes_view, stream=self._stream
                        )

                        # Unpack each peer's contiguous slice directly into KV
                        # cache regions without allocating an intermediate copy.
                        slot_idx = 0
                        for src in range(factor):
                            if src == my_rank:
                                continue
                            peer_bids = op.blocks_by_replica_rank[src][
                                offset : offset + k
                            ]
                            if peer_bids:
                                n_peer = len(peer_bids)
                                total_replicated_keys += n_peer
                                total_replicated_bytes += n_peer * total_block_bytes
                                base_row = slot_idx * k
                                peer_slice = recv_view[base_row : base_row + n_peer]
                                dst_idx = torch.tensor(
                                    peer_bids, dtype=torch.long, device=self._device
                                )
                                if len(active_views) == 1:
                                    active_views[0].index_copy_(0, dst_idx, peer_slice)
                                else:
                                    col = 0
                                    for view in active_views:
                                        width = view.shape[1]
                                        view.index_copy_(
                                            0,
                                            dst_idx,
                                            peer_slice[:, col : col + width],
                                        )
                                        col += width
                            slot_idx += 1
            self._sync_stream()
        except Exception:
            abort_fn = getattr(comm, "abort", None)
            if callable(abort_fn):
                with suppress(Exception):
                    abort_fn()
            raise

        if self._record_operation_cb is not None and total_replicated_keys > 0:
            self._record_operation_cb(
                "load_nvlink_broadcast",
                time.perf_counter() - start_time,
                total_replicated_keys,
                num_bytes=total_replicated_bytes,
                status="ok",
            )
        return True

    def _run(self) -> None:
        if self._is_cuda:
            torch.accelerator.set_device_index(self._device)
        while not self._shutdown_event.is_set():
            ticket = self._order_queue.get()
            if ticket is None:
                self._order_queue.task_done()
                break
            try:
                ticket.tcp_done.wait()
                if self._shutdown_event.is_set():
                    break
                broadcast_ok = True
                if ticket.broadcast_ops:
                    grouped_ops: dict[tuple[int, ...], list[_ShardBroadcastOp]] = {}
                    for op in ticket.broadcast_ops:
                        grouped_ops.setdefault(op.replica_tp_ranks, []).append(op)
                    for replica_tp_ranks, ops in grouped_ops.items():
                        if not self._execute_group_broadcast(
                            replica_tp_ranks, ops, ticket.replicated_failed
                        ):
                            broadcast_ok = False
                if not broadcast_ok:
                    self._report_load_error(
                        ticket.req_id,
                        ticket.all_replicated_block_ids + ticket.local_failed_block_ids,
                    )
                elif ticket.local_failed:
                    self._report_load_error(
                        ticket.req_id, ticket.local_failed_block_ids
                    )
            except Exception:
                # Abort all replica groups so peers entering any subsequent
                # partition group for this request do not block until timeout.
                self.abort()
                self._report_load_error(
                    ticket.req_id,
                    ticket.all_replicated_block_ids + ticket.local_failed_block_ids,
                )
                logger.exception(
                    "Mooncake NVLink shard broadcast failed for request %s",
                    ticket.req_id,
                )
            finally:
                self._mark_finished(ticket.req_id)
                self._order_queue.task_done()

    def close(self, timeout: float = 5.0) -> None:
        if self._closed:
            return
        self._closed = True
        deadline = time.monotonic() + timeout
        while self._order_queue.unfinished_tasks and time.monotonic() < deadline:
            time.sleep(0.05)
        self._order_queue.put(None)
        self._thread.join(timeout=max(0.5, deadline - time.monotonic()))
        if self._thread.is_alive():
            # Force-wake the worker thread whether it is blocked in a replica
            # barrier or waiting on an incomplete ticket's `tcp_done`.
            self._shutdown_event.set()
            self.abort()
            with self._tickets_lock:
                for q in self._tickets.values():
                    for pending in q:
                        pending.tcp_done.set()
                self._tickets.clear()
            self._order_queue.put(None)
            self._thread.join(timeout=2.0)
        if self._thread.is_alive():
            logger.warning(
                "Mooncake NVLink broadcaster thread still alive after close; "
                "skipping communicator teardown to avoid use-after-free."
            )
            return
        if self._stream is not None:
            with suppress(Exception):
                torch.accelerator.set_device_index(self._device)
                self._stream.synchronize()
        for comm in self._communicators.values():
            destroy = getattr(comm, "destroy", None)
            if callable(destroy):
                try:
                    destroy()
                except Exception as e:
                    logger.warning("Error destroying NVLink broadcast comm: %s", e)
        self._communicators.clear()


def _cleanup_partial_ipc(
    *,
    cudart: Any,
    communicators: dict[tuple[int, ...], Any],
    local_send_ptr: int = 0,
    local_recv_ptr: int = 0,
    opened_peer_ptrs: Sequence[int] = (),
    opened_shm: Any = None,
) -> None:
    if opened_shm is not None:
        with suppress(Exception):
            opened_shm.close()
    for ptr in opened_peer_ptrs:
        if ptr:
            try:
                cudart.cudaIpcCloseMemHandle(ctypes.c_void_p(ptr))
            except Exception:
                _drain_cuda_error(cudart)
    if local_recv_ptr:
        try:
            cudart.cudaFree(ctypes.c_void_p(local_recv_ptr))
        except Exception:
            _drain_cuda_error(cudart)
    if local_send_ptr:
        try:
            cudart.cudaFree(ctypes.c_void_p(local_send_ptr))
        except Exception:
            _drain_cuda_error(cudart)
    for comm in communicators.values():
        destroy = getattr(comm, "destroy", None)
        if callable(destroy):
            with suppress(Exception):
                destroy()
    communicators.clear()


def init_replicated_shard_broadcaster(
    *,
    enabled: bool,
    tp_rank: int,
    tp_size: int,
    kv_cache_groups: Sequence[KVCacheGroup],
    token_dbs: Sequence[ChunkedTokenDatabase],
    staging_bytes_per_rank: int,
    is_hma_required: bool,
    record_operation: Callable[..., None] | None = None,
) -> _ReplicatedShardBroadcaster | None:
    if (
        not enabled
        or tp_size <= 1
        or not torch.cuda.is_available()
        or not torch.distributed.is_initialized()
    ):
        return None

    # Collect distinct replica-group partitions (factor, stride) in a
    # deterministic order shared by all TP ranks.
    partition_to_ranks: dict[tuple[int, int], tuple[int, ...]] = {}
    partition_max_block_bytes: dict[tuple[int, ...], int] = {}
    device: torch.device | None = None
    device_consistent = True
    for group, db in zip(kv_cache_groups, token_dbs, strict=True):
        if not group.prefix_cacheable:
            continue
        for shard_id in db.store_layout.local_shard_ids:
            factor = db.store_layout.shard_replication_factor(shard_id)
            if factor <= 1:
                continue
            views = db.store_layout.region_byte_views(shard_id)
            if not views or not all(v.is_cuda for v in views):
                continue
            for v in views:
                if device is None:
                    device = v.device
                elif v.device != device:
                    device_consistent = False
            replica_tp_ranks = db.store_layout.shard_replica_tp_ranks(shard_id)
            stride = replica_tp_ranks[1] - replica_tp_ranks[0]
            partition_to_ranks[(factor, stride)] = replica_tp_ranks
            shard_block_bytes = sum(v.shape[1] for v in views)
            partition_max_block_bytes[replica_tp_ranks] = max(
                partition_max_block_bytes.get(replica_tp_ranks, 0),
                shard_block_bytes,
            )

    if not partition_to_ranks:
        return None

    tp_group = get_tp_group()
    tp_cpu_group = getattr(tp_group, "cpu_group", None)
    if tp_cpu_group is None:
        return None

    # Every rank enters the same collective consensus gates from here onward so
    # a local error on any single rank can never deadlock peers.
    cudart: Any = None
    cuda_ipc_handle_cls: Any = None
    local_ready = device is not None and device_consistent
    if local_ready:
        try:
            from vllm.distributed.device_communicators.cuda_wrapper import (
                CudaRTLibrary,
                cudaIpcMemHandle_t,
            )

            cudart = CudaRTLibrary()
            cuda_ipc_handle_cls = cudaIpcMemHandle_t
            if "cudaMemcpyAsync" not in cudart.funcs:
                raise RuntimeError("cudaMemcpyAsync/hipMemcpyAsync unavailable")
            assert device is not None
            torch.accelerator.set_device_index(device)
        except Exception as e:
            logger.warning(
                "Disabling Mooncake NVLink broadcast (CUDA IPC unavailable): %s", e
            )
            local_ready = False

    if not _all_ranks_true(tp_cpu_group, local_ready):
        return None

    assert device is not None
    assert cudart is not None
    assert cuda_ipc_handle_cls is not None

    # Fast-path skip for obvious multi-host topologies before cudaMalloc.
    # Containerized same-host setups without shared /dev/shm are caught below
    # when peers attempt to attach to the leader's SharedMemory segment.
    try:
        with open("/proc/sys/kernel/random/boot_id") as f:
            local_host_id = f.read().strip()
    except OSError:
        local_host_id = socket.gethostname()
    all_host_ids: list[str] = [""] * tp_size
    torch.distributed.all_gather_object(all_host_ids, local_host_id, group=tp_cpu_group)
    local_same_host = all(
        len({all_host_ids[r] for r in replica_tp_ranks}) == 1
        for replica_tp_ranks in partition_to_ranks.values()
    )
    if not _all_ranks_true(tp_cpu_group, local_same_host):
        if not local_same_host:
            logger.info(
                "Disabling Mooncake NVLink broadcast (a replica group spans "
                "multiple hosts)"
            )
        return None

    from multiprocessing.shared_memory import SharedMemory

    communicators: dict[tuple[int, ...], Any] = {}
    unique_partitions = [
        replica_tp_ranks for _, replica_tp_ranks in sorted(partition_to_ranks.items())
    ]
    dedup_partitions: list[tuple[int, ...]] = []
    for replica_tp_ranks in unique_partitions:
        if replica_tp_ranks not in dedup_partitions:
            dedup_partitions.append(replica_tp_ranks)

    per_partition_budget = max(256, staging_bytes_per_rank // len(dedup_partitions))
    total_staging_bytes = 0

    for replica_tp_ranks in dedup_partitions:
        my_replica_rank = replica_tp_ranks.index(tp_rank)
        world_size = len(replica_tp_ranks)
        part_max_block = partition_max_block_bytes.get(replica_tp_ranks, 0)
        aligned_max_block = ((part_max_block + 255) // 256) * 256

        # Split the total per-rank staging budget across partitions and into
        # 1 send slot + (world_size - 1) receive slots so total GPU memory stays
        # bounded by staging_bytes_per_rank (unless a single block exceeds its
        # partition send budget).
        slot_from_budget = (per_partition_budget // world_size) & ~255
        send_slot_bytes = max(aligned_max_block, slot_from_budget, 256)
        recv_bytes = (world_size - 1) * send_slot_bytes
        total_staging_bytes += send_slot_bytes + recv_bytes
        shm_size = max(4096, world_size * _ShmReplicaBarrier.STRIDE_BYTES)

        local_send_ptr = 0
        local_recv_ptr = 0
        local_handle: bytes | None = None
        local_shm_name: str | None = None
        created_shm: Any = None
        alloc_ok = True
        try:
            send_ptr_void = cudart.cudaMalloc(send_slot_bytes)
            local_send_ptr = int(send_ptr_void.value or 0)
            if not local_send_ptr:
                raise RuntimeError("cudaMalloc returned NULL for IPC send staging")
            recv_ptr_void = cudart.cudaMalloc(recv_bytes)
            local_recv_ptr = int(recv_ptr_void.value or 0)
            if not local_recv_ptr:
                raise RuntimeError("cudaMalloc returned NULL for IPC recv staging")
            local_handle = bytes(cudart.cudaIpcGetMemHandle(send_ptr_void))
            if my_replica_rank == 0:
                created_shm = SharedMemory(create=True, size=shm_size)
                assert created_shm.buf is not None
                created_shm.buf[:shm_size] = bytes(shm_size)
                local_shm_name = created_shm.name
        except Exception as e:
            _drain_cuda_error(cudart)
            logger.warning(
                "Mooncake NVLink broadcast allocation failed on tp_rank=%d: %s",
                tp_rank,
                e,
            )
            alloc_ok = False

        gathered: list[tuple[bytes | None, str | None, bool] | None] = [None] * tp_size
        torch.distributed.all_gather_object(
            gathered, (local_handle, local_shm_name, alloc_ok), group=tp_cpu_group
        )
        if not all(entry is not None and entry[2] for entry in gathered):
            if created_shm is not None:
                with suppress(Exception):
                    created_shm.unlink()
            _cleanup_partial_ipc(
                cudart=cudart,
                communicators=communicators,
                local_send_ptr=local_send_ptr,
                local_recv_ptr=local_recv_ptr,
                opened_shm=created_shm,
            )
            return None

        opened_shm: Any = created_shm
        shm_barrier: _ShmReplicaBarrier | None = None
        opened_peer_ptrs: list[int] = []
        peer_ptrs: list[int] = []
        attach_ok = True
        try:
            leader_entry = gathered[replica_tp_ranks[0]]
            assert leader_entry is not None and leader_entry[1] is not None
            if opened_shm is None:
                opened_shm = _attach_shm_untracked(leader_entry[1])
            shm_barrier = _ShmReplicaBarrier(opened_shm, my_replica_rank, world_size)
            for idx, tp_r in enumerate(replica_tp_ranks):
                if idx == my_replica_rank:
                    peer_ptrs.append(local_send_ptr)
                else:
                    peer_entry = gathered[tp_r]
                    assert peer_entry is not None and peer_entry[0] is not None
                    handle_struct = cuda_ipc_handle_cls.from_buffer_copy(peer_entry[0])
                    opened = cudart.cudaIpcOpenMemHandle(handle_struct)
                    peer_ptr = int(opened.value or 0)
                    if not peer_ptr:
                        raise RuntimeError(
                            f"cudaIpcOpenMemHandle returned NULL for peer {tp_r}"
                        )
                    opened_peer_ptrs.append(peer_ptr)
                    peer_ptrs.append(peer_ptr)
        except Exception as e:
            _drain_cuda_error(cudart)
            logger.warning(
                "Disabling Mooncake NVLink broadcast (IPC/SHM attach failed on "
                "tp_rank=%d): %s",
                tp_rank,
                e,
            )
            attach_ok = False

        # Synchronize all ranks BEFORE unlinking the SHM segment so every peer
        # either finished attaching or failed, and all ranks agree on rollback.
        all_attached = _all_ranks_true(tp_cpu_group, attach_ok)
        if created_shm is not None:
            with suppress(FileNotFoundError, OSError):
                created_shm.unlink()

        if not all_attached:
            if shm_barrier is not None:
                shm_barrier.close()
                opened_shm = None
            _cleanup_partial_ipc(
                cudart=cudart,
                communicators=communicators,
                local_send_ptr=local_send_ptr,
                local_recv_ptr=local_recv_ptr,
                opened_peer_ptrs=opened_peer_ptrs,
                opened_shm=opened_shm,
            )
            return None

        assert shm_barrier is not None
        # Construct communicator and verify actual peer-to-peer DMA at startup
        # (catches drivers/VMs where lazy cudaIpcOpenMemHandle succeeds but
        # peer cudaMemcpyAsync fails), rolling back cleanly on any failure.
        comm: _CudaIpcReplicaGroup | None = None
        probe_ok = True
        probe_stream: Any = None
        try:
            comm = _CudaIpcReplicaGroup(
                cudart=cudart,
                device=device,
                my_rank=my_replica_rank,
                world_size=world_size,
                send_slot_bytes=send_slot_bytes,
                local_send_ptr=local_send_ptr,
                local_recv_ptr=local_recv_ptr,
                peer_ptrs=tuple(peer_ptrs),
                shm_barrier=shm_barrier,
            )
            probe_stream = torch.cuda.Stream(device=device)
            probe_bytes = min(256, send_slot_bytes)
            assert comm.local_send_buffer is not None
            assert comm.local_recv_buffer is not None
            comm.all_gather(
                comm.local_recv_buffer[: (world_size - 1) * probe_bytes],
                comm.local_send_buffer[:probe_bytes],
                stream=probe_stream,
            )
        except Exception as e:
            _drain_cuda_error(cudart)
            shm_barrier.abort()
            logger.warning(
                "Disabling Mooncake NVLink broadcast (startup CUDA-IPC DMA "
                "probe failed on tp_rank=%d): %s",
                tp_rank,
                e,
            )
            probe_ok = False
        finally:
            if probe_stream is not None:
                try:
                    probe_stream.synchronize()
                except Exception:
                    _drain_cuda_error(cudart)

        if not _all_ranks_true(tp_cpu_group, probe_ok):
            if comm is not None:
                comm.destroy()
            else:
                shm_barrier.close()
                _cleanup_partial_ipc(
                    cudart=cudart,
                    communicators={},
                    local_send_ptr=local_send_ptr,
                    local_recv_ptr=local_recv_ptr,
                    opened_peer_ptrs=opened_peer_ptrs,
                )
            _cleanup_partial_ipc(cudart=cudart, communicators=communicators)
            return None

        assert comm is not None
        communicators[replica_tp_ranks] = comm

    logger.info(
        "Enabled Mooncake CUDA-IPC P2P broadcast for replicated KV shards: "
        "replica_groups=%s, total_staging_mb=%.1f (tp_rank=%d)",
        list(communicators.keys()),
        total_staging_bytes / (1024 * 1024),
        tp_rank,
    )
    return _ReplicatedShardBroadcaster(
        communicators,
        device,
        is_hma_required=is_hma_required,
        staging_bytes_per_rank=total_staging_bytes or staging_bytes_per_rank,
        record_operation=record_operation,
    )
