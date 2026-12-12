# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lock-free POSIX shared-memory all-reduce for small intra-node CPU tensors."""

import contextlib
import mmap
import os
import threading
import time
import weakref
from datetime import timedelta
from typing import Any

import numpy as np
import torch
from torch.distributed import ProcessGroup

from vllm.distributed.utils import cpu_all_reduce_, sched_yield

_SHM_INIT_TAG, _STRIDE, _SLOT_BYTES = 27099, 64, 4096
_UNSET = object()
_DTYPES = ("int8", "uint8", "int16", "int32", "int64", "float16", "float32", "float64")
_SUPPORTED_DTYPES = frozenset(getattr(torch, d) for d in _DTYPES)
_fence_lock = threading.Lock()
_SHM_CACHE: dict[int, "ShmCpuAllReduce | None"] = {}


def _open_shm(path: str, size: int, magic: bytes) -> mmap.mmap | None:
    fd = os.open(path, os.O_RDWR)
    try:
        buf = mmap.mmap(fd, size) if os.fstat(fd).st_size >= size else None
    finally:
        os.close(fd)
    if buf is not None and buf[:8] != magic:
        buf.close()
        return None
    return buf


def _rem_timeout(deadline: float | None) -> timedelta:
    if deadline is None:
        return timedelta(0)
    if (rem := deadline - time.monotonic()) <= 0:
        raise RuntimeError("Timed out during shared-memory CPU all-reduce init")
    return timedelta(seconds=rem)


class ShmCpuAllReduce:
    """Double-buffered, cache-line-isolated SUM all-reduce over `/dev/shm`."""

    def __init__(self, buf: mmap.mmap, rank: int, ws: int) -> None:
        self._buf: mmap.mmap | None = buf
        self.rank, self._gen = rank, 0
        self._flags: np.ndarray | None = np.ndarray(
            (ws,), np.int64, buf, _STRIDE, (_STRIDE,)
        )
        self._slots: np.ndarray | None = np.ndarray(
            (2, ws, _SLOT_BYTES), np.uint8, buf, _STRIDE * (1 + ws)
        )

    def all_reduce_(
        self, tensor: torch.Tensor, timeout: timedelta | None = None
    ) -> torch.Tensor:
        assert self._flags is not None and self._slots is not None
        self._gen += 1
        gen, vals = self._gen, tensor.view(-1).numpy()
        raw, slots = vals.view(np.uint8), self._slots[gen & 1]
        if raw.size:
            slots[self.rank, : raw.size] = raw
        with _fence_lock:
            pass
        self._flags[self.rank] = gen

        ts = timeout.total_seconds() if timeout else 0.0
        spins, start = 0, None
        while not (self._flags >= gen).all():
            spins += 1
            if spins < 64:
                sched_yield()
                continue
            now = time.monotonic()
            start = now if start is None else start
            elapsed = now - start
            if ts > 0 and elapsed >= ts:
                raise RuntimeError(f"Timed out after {ts:.1f}s in SHM CPU all-reduce")
            time.sleep(0.0001) if elapsed >= 0.002 else sched_yield()

        with _fence_lock:
            pass
        if raw.size:
            vals[:] = slots[:, : raw.size].view(vals.dtype).sum(0, dtype=vals.dtype)
        return tensor

    def close(self) -> None:
        if self._buf is not None:
            self._flags = self._slots = None
            with contextlib.suppress(BufferError, OSError):
                self._buf.close()
            self._buf = None


def _try_create(
    group: ProcessGroup, timeout: timedelta | None = None
) -> ShmCpuAllReduce | None:
    ws = group.size()
    if os.name != "posix" or not os.path.isdir("/dev/shm") or ws <= 1:
        return None
    rank, size = group.rank(), _STRIDE + ws * (_STRIDE + 2 * _SLOT_BYTES)
    ts = timeout.total_seconds() if timeout else 0.0
    deadline = time.monotonic() + ts if ts > 0 else None
    msg, buf, shm_path, all_ok = torch.zeros(96, dtype=torch.uint8), None, None, False
    try:
        if rank == 0:
            magic = os.urandom(8)
            cand = f"/dev/shm/vllm_cpu_ar_{os.getpid()}_{magic.hex()}"
            with contextlib.suppress(OSError):
                flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
                with open(os.open(cand, flags, 0o600), "wb") as f:
                    f.write(magic + bytes(size - 8))
                shm_path, buf, pb = cand, _open_shm(cand, size, magic), cand.encode()
                pl = bytes([len(pb)]) + magic + pb
                msg[: len(pl)] = torch.frombuffer(bytearray(pl), dtype=torch.uint8)
            for w in [group.send([msg], p, _SHM_INIT_TAG) for p in range(1, ws)]:
                w.wait(_rem_timeout(deadline))
        else:
            group.recv([msg], 0, _SHM_INIT_TAG).wait(_rem_timeout(deadline))
            raw = bytes(msg.numpy())
            if 0 < (n := raw[0]) <= 87:
                with contextlib.suppress(OSError):
                    buf = _open_shm(raw[9 : 9 + n].decode(), size, raw[1:9])
        ok = torch.tensor([1 if buf is not None else 0], dtype=torch.int32)
        rem = _rem_timeout(deadline) if deadline is not None else None
        cpu_all_reduce_(ok, group, rem, use_shm=False)
        all_ok = int(ok.item()) == ws
    finally:
        if shm_path is not None:
            with contextlib.suppress(OSError):
                os.unlink(shm_path)
        if not all_ok and buf is not None:
            buf.close()
    return ShmCpuAllReduce(buf, rank, ws) if all_ok and buf is not None else None


def _evict(gid: int) -> None:
    if (shm := _SHM_CACHE.pop(gid, None)) is not None:
        shm.close()


def shm_cpu_all_reduce_(
    t: torch.Tensor, group: ProcessGroup, timeout: timedelta | None = None
) -> bool:
    if (
        t.device.type != "cpu"
        or t.dtype not in _SUPPORTED_DTYPES
        or not t.is_contiguous()
        or t.requires_grad
        or t.numel() * t.element_size() > _SLOT_BYTES
    ):
        return False
    gid = id(group)
    shm: Any = _SHM_CACHE.get(gid, _UNSET)
    if shm is _UNSET:
        shm = _try_create(group, timeout=timeout)
        _SHM_CACHE[gid] = shm
        with contextlib.suppress(TypeError):
            weakref.finalize(group, _evict, gid)
    if shm is None:
        return False
    shm.all_reduce_(t, timeout=timeout)
    return True


def release_shm(group: ProcessGroup | None) -> None:
    if group is not None:
        _evict(id(group))
