# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM90 NVLink P2P symmetric IPC buffer manager for multi-GPU TP=2/4/8 monokernel.

Allocates one dedicated 256 KB raw `cudaMalloc` buffer per TP rank, exchanges
CUDA IPC memory handles across the TP process group once at startup, enables
peer access, and exposes a GPU `int64[tp_size]` table of symmetric peer base
pointers for zero-launch in-kernel NVLink P2P AllReduce inside CUDA graphs.
"""

from __future__ import annotations

import ctypes
from contextlib import suppress

import torch
import torch.distributed as dist

from .config import DEFAULT_DEADLINE_NS
from .sync import P2P_DEADLINE_OFF, P2P_TOTAL_BYTES


def _check_cuda(err, what: str) -> None:
    if int(err) != 0:
        raise RuntimeError(f"CUDA error in {what}: {err}")


class SM90P2PComm:
    """Symmetric NVLink P2P IPC buffer pool across TP ranks on one NVSwitch node."""

    def __init__(
        self,
        cpu_group: dist.ProcessGroup,
        device: torch.device,
        *,
        deadline_ns: int = DEFAULT_DEADLINE_NS,
    ) -> None:
        from cuda.bindings import runtime as cudart

        self._cudart = cudart
        self.device = torch.device(device)
        self.tp_rank = dist.get_rank(cpu_group)
        self.tp_size = dist.get_world_size(cpu_group)
        self._closed = False
        self._local_ptr: int = 0
        self._peer_ptrs_to_close: list[int] = []

        if self.tp_size <= 1:
            self.peer_bases = torch.zeros(1, dtype=torch.int64, device=self.device)
            return

        torch.accelerator.set_device_index(self.device.index)
        local_dev_idx = self.device.index
        assert local_dev_idx is not None

        # Allocate dedicated raw cudaMalloc buffer (zero caching-allocator offset!)
        err, local_ptr = cudart.cudaMalloc(P2P_TOTAL_BYTES)
        _check_cuda(err, "cudaMalloc(P2P_TOTAL_BYTES)")
        self._local_ptr = int(local_ptr)

        err = cudart.cudaMemset(self._local_ptr, 0, P2P_TOTAL_BYTES)[0]
        _check_cuda(err, "cudaMemset(P2P buffer)")

        # Write hardware deadline_ns at P2P_DEADLINE_OFF (offset 16)
        dl_buf = ctypes.c_uint64(deadline_ns)
        err = cudart.cudaMemcpy(
            self._local_ptr + P2P_DEADLINE_OFF,
            ctypes.addressof(dl_buf),
            8,
            cudart.cudaMemcpyKind.cudaMemcpyHostToDevice,
        )[0]
        _check_cuda(err, "cudaMemcpy(P2P deadline)")
        torch.accelerator.synchronize()

        # Export IPC handle (64 raw bytes) + device ordinal to all peers in the TP group
        err, handle = cudart.cudaIpcGetMemHandle(self._local_ptr)
        _check_cuda(err, "cudaIpcGetMemHandle")
        handle_bytes = ctypes.string_at(handle.getPtr(), 64)

        gathered: list[tuple[int, bytes] | None] = [None] * self.tp_size
        dist.all_gather_object(gathered, (local_dev_idx, handle_bytes), group=cpu_group)

        peer_addrs: list[int] = [0] * self.tp_size
        for r, item in enumerate(gathered):
            assert item is not None
            peer_dev_idx, peer_bytes = item
            if r == self.tp_rank:
                peer_addrs[r] = self._local_ptr
                continue
            err, can = cudart.cudaDeviceCanAccessPeer(local_dev_idx, peer_dev_idx)
            _check_cuda(err, f"cudaDeviceCanAccessPeer({local_dev_idx},{peer_dev_idx})")
            if not can:
                raise RuntimeError(
                    f"NVLink P2P unavailable between GPU {local_dev_idx} "
                    f"and GPU {peer_dev_idx}"
                )
            # Ignore cudaErrorPeerAccessAlreadyEnabled (704)
            err = cudart.cudaDeviceEnablePeerAccess(peer_dev_idx, 0)[0]
            if int(err) not in (0, 704):
                _check_cuda(err, f"cudaDeviceEnablePeerAccess({peer_dev_idx})")
            ipc_h = cudart.cudaIpcMemHandle_t()
            ctypes.memmove(ipc_h.getPtr(), peer_bytes, 64)
            err, ptr = cudart.cudaIpcOpenMemHandle(
                ipc_h, cudart.cudaIpcMemLazyEnablePeerAccess
            )
            _check_cuda(err, f"cudaIpcOpenMemHandle(rank {r})")
            peer_addrs[r] = int(ptr)
            self._peer_ptrs_to_close.append(int(ptr))

        self.peer_bases = torch.tensor(
            peer_addrs, dtype=torch.int64, device=self.device
        )
        # Ensure all ranks have opened handles before any kernel launches
        dist.barrier(group=cpu_group)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for ptr in self._peer_ptrs_to_close:
            with suppress(Exception):
                self._cudart.cudaIpcCloseMemHandle(ptr)
        self._peer_ptrs_to_close.clear()
        if self._local_ptr:
            with suppress(Exception):
                self._cudart.cudaFree(self._local_ptr)
            self._local_ptr = 0

    def __del__(self) -> None:
        self.close()
