# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared-memory all-reduce of small CPU tensors, hierarchical across nodes.

Ranks that share a `/dev/shm` exchange tensors through a shared segment. With
several nodes, the lowest rank on each node (its leader) reduces the node's
tensors, runs Gloo P2P recursive doubling with the other leaders and publishes
the result back to the segment. Waiters spin briefly, then sleep on a futex.
"""

import contextlib
import ctypes
import hashlib
import mmap
import os
import platform
import sys
import time
from collections.abc import Callable
from datetime import timedelta

import numpy as np
import torch
from torch.distributed import ProcessGroup

from vllm.distributed.device_communicators.shm_broadcast import memory_fence
from vllm.distributed.utils import _gloo_cpu_all_reduce_

_SLOT_BYTES = 4096
_LINE = 64
_SPIN_S = 50e-6
_FUTEX_WAIT_TS_NS = 100_000_000  # re-checks timeout and peer liveness

_SYS_FUTEX = {
    "x86_64": 202,
    "aarch64": 98,
    "ppc64le": 221,
    "s390x": 238,
    "riscv64": 98,
}.get(platform.machine())
if sys.platform == "linux" and _SYS_FUTEX is not None:
    _syscall = ctypes.CDLL(None).syscall
    _syscall.restype = ctypes.c_long
    _int, _ptr = ctypes.c_int, ctypes.c_void_p
    # futex(uaddr, op, val, timeout, uaddr2, val3)
    _syscall.argtypes = [ctypes.c_long, _ptr, _int, ctypes.c_uint32, _ptr, _ptr, _int]
else:
    _SYS_FUTEX = None
_FUTEX_WAIT, _FUTEX_WAKE = 0, 1


class _Timespec(ctypes.Structure):
    _fields_ = [("tv_sec", ctypes.c_long), ("tv_nsec", ctypes.c_long)]


_SUPPORTED_DTYPES = frozenset(
    {
        torch.int8,
        torch.uint8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.float16,
        torch.float32,
        torch.float64,
    }
)


def _shm_domain() -> int:
    """Id shared by exactly the processes that see the same `/dev/shm` and pids."""
    if _SYS_FUTEX is None:
        return 0
    try:
        with open("/proc/sys/kernel/random/boot_id") as f:
            boot_id = f.read().strip()
        shm_dev = os.stat("/dev/shm").st_dev
        pid_ns = os.stat("/proc/self/ns/pid").st_ino
    except OSError:
        return 0
    digest = hashlib.blake2b(f"{boot_id}:{shm_dev}:{pid_ns}".encode(), digest_size=7)
    return int.from_bytes(digest.digest(), "little")


def _map(path: str, size: int, create: bool) -> mmap.mmap | None:
    try:
        fd = os.open(path, os.O_RDWR | (os.O_CREAT | os.O_EXCL if create else 0), 0o600)
        try:
            if create:
                # Unlike ftruncate, fails here rather than SIGBUS later if shm is full.
                os.posix_fallocate(fd, 0, size)
            return mmap.mmap(fd, size)
        finally:
            os.close(fd)
    except (OSError, ValueError):  # ValueError: file smaller than `size`
        return None


def _all_ok(ok: bool, group: ProcessGroup, timeout: timedelta | None) -> bool:
    t = torch.tensor([int(ok)], dtype=torch.int32)
    return int(_gloo_cpu_all_reduce_(t, group, timeout)) == group.size()


class ShmCpuAllReduce:
    """In-place SUM all-reduce of small CPU tensors over a Gloo `ProcessGroup`.

    Within a node, every rank writes its tensor to its slot of one of two
    alternating buffers and publishes the call's generation. On a single node,
    every rank then sums the slots in rank order. Otherwise only the leader
    does, all-reduces the sum across leaders and publishes it for the others.
    Either way, results are bitwise identical on all ranks.
    """

    def __init__(
        self,
        mm: mmap.mmap | None,
        local_rank: int,
        local_size: int,
        leaders: list[int] | None,
    ) -> None:
        self.local_rank = local_rank
        self.leaders = leaders
        self._gen = 0
        self.shared = mm is not None
        if mm is None:
            return
        n = local_size
        lines = np.ndarray((n, 3), np.int64, mm, _LINE, (_LINE, 8))
        self._flags, self._pids, self._sleeping = lines.T
        self._arrived = ctypes.c_uint32.from_buffer(mm, 0)
        self._done = ctypes.c_uint32.from_buffer(mm, 4)
        off = _LINE * (n + 1)
        self._slots = np.ndarray((2, n, _SLOT_BYTES), np.uint8, mm, off)
        off += 2 * n * _SLOT_BYTES
        self._result = np.ndarray((2, _SLOT_BYTES), np.uint8, mm, off)
        self._pids[local_rank] = os.getpid()
        self._ts = _Timespec(0, _FUTEX_WAIT_TS_NS)
        self._ts_addr = ctypes.addressof(self._ts)

    @classmethod
    def create(
        cls, group: ProcessGroup, timeout: timedelta | None
    ) -> "ShmCpuAllReduce | None":
        """Collective. Returns `None` if no two ranks of `group` share a node."""
        rank, world_size = group.rank(), group.size()
        info = torch.zeros(world_size, 2, dtype=torch.int64)
        info[rank, 0] = _shm_domain() or -(rank + 1)  # unique when unsupported
        info[rank, 1] = int.from_bytes(os.urandom(7), "little")
        _gloo_cpu_all_reduce_(info, group, timeout)  # all-gather
        domains = info[:, 0].tolist()
        local = [r for r in range(world_size) if domains[r] == domains[rank]]
        leaders = sorted({domains.index(d) for d in domains})
        if len(leaders) == world_size:
            return None

        path = f"/dev/shm/vllm_cpu_ar_{int(info[local[0], 1]):014x}"
        size = _LINE * (len(local) + 1) + (2 * len(local) + 2) * _SLOT_BYTES
        shared = len(local) > 1
        is_creator = shared and rank == local[0]
        mm = None
        try:
            if is_creator:
                mm = _map(path, size, create=True)
            if not _all_ok(mm is not None or not is_creator, group, timeout):
                return None
            if shared and not is_creator:
                mm = _map(path, size, create=False)
            leaders_ = leaders if len(leaders) > 1 else None
            shm = cls(mm, local.index(rank), len(local), leaders_)
            if not _all_ok(mm is not None or not shared, group, timeout):
                return None
        finally:
            if is_creator:
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(path)
        return shm

    @staticmethod
    def supports(tensor: torch.Tensor) -> bool:
        return (
            tensor.device.type == "cpu"
            and tensor.dtype in _SUPPORTED_DTYPES
            and tensor.is_contiguous()
            and tensor.numel() * tensor.element_size() <= _SLOT_BYTES
        )

    def all_reduce_(
        self,
        tensor: torch.Tensor,
        group: ProcessGroup,
        timeout: timedelta | None = None,
    ) -> torch.Tensor:
        self._gen += 1
        g = self._gen
        vals = tensor.view(-1).numpy()
        raw = vals.view(np.uint8)
        if self.shared:
            slots, flags = self._slots[g & 1], self._flags
            slots[self.local_rank, : raw.size] = raw
            memory_fence()
            flags[self.local_rank] = g
            memory_fence()  # The last two arrivals cannot both miss each other.
            if (flags >= g).all():
                self._wake(self._arrived, g)
            if self.local_rank == 0 or self.leaders is None:
                self._wait(self._arrived, g, lambda: (flags >= g).all(), timeout)
                memory_fence()
                vals[:] = slots[:, : raw.size].view(vals.dtype).sum(0, vals.dtype)
            else:
                done = self._done
                self._wait(done, g, lambda: done.value == g & 0xFFFFFFFF, timeout)
                memory_fence()
                raw[:] = self._result[g & 1, : raw.size]
                return tensor
        if self.leaders is not None:
            _gloo_cpu_all_reduce_(tensor, group, timeout, ranks=self.leaders)
            if self.shared:
                self._result[g & 1, : raw.size] = raw
                memory_fence()
                self._wake(self._done, g)
        return tensor

    def _wake(self, word: ctypes.c_uint32, g: int) -> None:
        word.value = g & 0xFFFFFFFF
        memory_fence()
        # Pairs with the fence in `_wait`: a sleeper is seen here, or it sees
        # the new `word` and does not sleep.
        if self._sleeping.any():
            addr = ctypes.addressof(word)
            _syscall(_SYS_FUTEX, addr, _FUTEX_WAKE, 0x7FFFFFFF, None, None, 0)

    def _wait(
        self,
        word: ctypes.c_uint32,
        g: int,
        ready: Callable[[], bool],
        timeout: timedelta | None,
    ) -> None:
        start = time.perf_counter()
        while not ready():
            if time.perf_counter() - start < _SPIN_S:
                continue
            seen = word.value
            if seen == g & 0xFFFFFFFF:
                continue
            # Sleeps only while `word` still equals `seen`.
            self._sleeping[self.local_rank] = 1
            memory_fence()
            addr = ctypes.addressof(word)
            _syscall(_SYS_FUTEX, addr, _FUTEX_WAIT, seen, self._ts_addr, None, 0)
            self._sleeping[self.local_rank] = 0
            if not ready():
                self._check_peers(start, timeout)

    def _check_peers(self, start: float, timeout: timedelta | None) -> None:
        if timeout and time.perf_counter() - start > timeout.total_seconds():
            raise RuntimeError(
                f"Timed out after {timeout} in shared-memory CPU all-reduce"
            )
        for pid in self._pids.tolist():
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                raise RuntimeError(
                    f"Peer process {pid} of shared-memory CPU all-reduce exited"
                ) from None
            except PermissionError:
                pass
