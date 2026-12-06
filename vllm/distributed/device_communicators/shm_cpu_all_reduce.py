# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lock-free POSIX shared-memory all-reduce for small CPU tensors within one node.

Even with P2P recursive doubling, Gloo executes CPU all-reduce over loopback
TCP sockets, incurring kernel socket round-trips and tail wake-up jitter on
the per-step DP metadata sync path. When all ranks of a CPU process group
share a POSIX `/dev/shm` namespace, this module replaces those TCP exchanges
with a double-buffered, cache-line-isolated shared-memory reduction while
falling back transparently to Gloo across nodes or for unsupported tensors.
"""

import contextlib
import os
import sys
import threading
import time
import weakref
from collections.abc import Callable
from datetime import timedelta
from multiprocessing import shared_memory
from unittest.mock import patch

import numpy as np
import torch
from torch.distributed import ProcessGroup

# Dedicated P2P tag immediately preceding _CPU_ALL_REDUCE_TAG_BASE (27100)
# used once per ProcessGroup to rendezvous and verify shared-memory visibility.
_SHM_INIT_TAG = 27099

# Shared-memory layout constants (all 64-byte cache-line aligned to prevent
# false sharing between ranks).
_HEADER_BYTES = 64
_FLAG_STRIDE = 64
_SLOT_BYTES = 4096

# Fixed-size rendezvous message: [name_len (1B), magic (8B), name_utf8 (<=87B)].
_MAGIC_BYTES = 8
_MAX_NAME_BYTES = 87
_INIT_MSG_BYTES = 1 + _MAGIC_BYTES + _MAX_NAME_BYTES

# Spin tightly for the common sub-millisecond case (~10 us); transition to
# short micro-sleeps if a peer is delayed (e.g. busy in prefill/compile) so
# waiting ranks do not peg CPU cores or starve background threads.
_FAST_SPIN_ITERS = 64
_SPIN_TO_SLEEP_THRESHOLD_S = 0.002
_IDLE_POLL_SLEEP_S = 0.0001

_USE_SCHED_YIELD = sys.version_info[:3] >= (3, 11, 1)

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

_memory_fence_lock = threading.Lock()
_shm_open_lock = threading.Lock()

GlooAllReduceFn = Callable[[torch.Tensor, ProcessGroup, timedelta | None], torch.Tensor]


def _memory_fence() -> None:
    """Full sequential-consistency memory barrier across processes.

    Acquiring and releasing a Python lock issues a full hardware barrier on
    both x86_64 and weak-memory architectures such as ARM64/aarch64 (~20 ns),
    ordering payload writes before generation publication (release) and
    generation observation before reading peer payloads (acquire).
    """
    with _memory_fence_lock:
        pass


def _sched_yield() -> None:
    if _USE_SCHED_YIELD:
        os.sched_yield()
    else:
        time.sleep(0)


def _create_shm(size: int) -> shared_memory.SharedMemory:
    if sys.version_info >= (3, 13):
        return shared_memory.SharedMemory(create=True, size=size, track=False)
    return shared_memory.SharedMemory(create=True, size=size)


def _open_shm(name: str) -> shared_memory.SharedMemory:
    if sys.version_info >= (3, 13):
        return shared_memory.SharedMemory(name=name, track=False)
    # Python < 3.13 registers attached segments with the shared
    # resource_tracker even for non-creators, causing duplicate unregister
    # KeyErrors or leak warnings under mp.spawn. Suppress registration while
    # attaching (matching shm_broadcast.py), serialized by a lock.
    with (
        _shm_open_lock,
        patch(
            "multiprocessing.resource_tracker.register",
            lambda *args, **kwargs: None,
        ),
    ):
        return shared_memory.SharedMemory(name=name)


def _close_and_unlink(shm: shared_memory.SharedMemory, unlink: bool) -> None:
    with contextlib.suppress(OSError):
        shm.close()
    if unlink:
        with contextlib.suppress(FileNotFoundError, OSError):
            shm.unlink()


def _remaining_timeout(deadline: float | None) -> timedelta:
    if deadline is None:
        return timedelta(0)
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise RuntimeError(
            "Timed out waiting for peers during shared-memory CPU all-reduce init"
        )
    return timedelta(seconds=remaining)


class ShmCpuAllReduce:
    """In-place SUM all-reduce of small CPU tensors over POSIX shared memory.

    Each call writes the local tensor into this rank's slot of one of two
    alternating buffers, issues a release fence, and publishes its monotonic
    generation counter. Once every rank has published the same generation, an
    acquire fence orders subsequent reads and every rank sums all slots in
    fixed rank order ``0 .. world_size - 1``, yielding bitwise-identical
    results across ranks for both integer and floating-point tensors.

    Double buffering guarantees a fast rank running one call ahead can never
    overwrite a slot still being read by a slower rank: advancing to call
    ``g + 2`` requires first observing every peer reach call ``g + 1``.
    """

    def __init__(
        self, shm: shared_memory.SharedMemory, rank: int, world_size: int
    ) -> None:
        assert shm.buf is not None
        self._shm: shared_memory.SharedMemory | None = shm
        self.rank = rank
        self.world_size = world_size
        self._generation = 0
        self._closed = False
        self._flags: np.ndarray | None = np.ndarray(
            (world_size,),
            dtype=np.int64,
            buffer=shm.buf,
            offset=_HEADER_BYTES,
            strides=(_FLAG_STRIDE,),
        )
        self._slots: np.ndarray | None = np.ndarray(
            (2, world_size, _SLOT_BYTES),
            dtype=np.uint8,
            buffer=shm.buf,
            offset=_HEADER_BYTES + world_size * _FLAG_STRIDE,
        )

    @staticmethod
    def supports(tensor: torch.Tensor) -> bool:
        return (
            tensor.device.type == "cpu"
            and tensor.dtype in _SUPPORTED_DTYPES
            and tensor.is_contiguous()
            and not tensor.requires_grad
            and tensor.numel() * tensor.element_size() <= _SLOT_BYTES
        )

    @classmethod
    def try_create(
        cls,
        group: ProcessGroup,
        gloo_all_reduce_fn: GlooAllReduceFn,
        timeout: timedelta | None = None,
    ) -> "ShmCpuAllReduce | None":
        """Collectively establish a shared-memory segment if all ranks share a node.

        Uses only ``group.rank()``, ``group.size()``, ``group.send()``,
        ``group.recv()``, and ``gloo_all_reduce_fn``, so it works with both
        registered and stateless (unregistered) Gloo process groups.
        Returns ``None`` on all ranks if shared memory is unavailable or peers
        span multiple nodes/IPC namespaces.
        """
        if os.name != "posix":
            return None
        world_size = group.size()
        if world_size <= 1:
            return None

        rank = group.rank()
        total_size = _HEADER_BYTES + world_size * (_FLAG_STRIDE + 2 * _SLOT_BYTES)
        deadline = (
            time.monotonic() + timeout.total_seconds()
            if timeout is not None and timeout > timedelta(0)
            else None
        )

        msg = torch.zeros(_INIT_MSG_BYTES, dtype=torch.uint8)
        shm: shared_memory.SharedMemory | None = None
        created = False

        try:
            if rank == 0:
                magic = os.urandom(_MAGIC_BYTES)
                try:
                    shm = _create_shm(total_size)
                    created = True
                    assert shm.buf is not None
                    header_and_flags = _HEADER_BYTES + world_size * _FLAG_STRIDE
                    shm.buf[:header_and_flags] = bytes(header_and_flags)
                    shm.buf[:_MAGIC_BYTES] = magic
                    name_bytes = shm.name.encode("utf-8")
                    if len(name_bytes) <= _MAX_NAME_BYTES:
                        msg[0] = len(name_bytes)
                        msg[1 : 1 + _MAGIC_BYTES] = torch.tensor(
                            list(magic), dtype=torch.uint8
                        )
                        msg[1 + _MAGIC_BYTES : 1 + _MAGIC_BYTES + len(name_bytes)] = (
                            torch.tensor(list(name_bytes), dtype=torch.uint8)
                        )
                    else:
                        _close_and_unlink(shm, unlink=True)
                        shm = None
                        created = False
                except OSError:
                    if shm is not None:
                        _close_and_unlink(shm, unlink=created)
                        shm = None
                        created = False

                works = [
                    group.send([msg], peer, _SHM_INIT_TAG)
                    for peer in range(1, world_size)
                ]
                for work in works:
                    work.wait(_remaining_timeout(deadline))
            else:
                work = group.recv([msg], 0, _SHM_INIT_TAG)
                work.wait(_remaining_timeout(deadline))
                name_len = int(msg[0].item())
                if 0 < name_len <= _MAX_NAME_BYTES:
                    magic = bytes(msg[1 : 1 + _MAGIC_BYTES].tolist())
                    name = bytes(
                        msg[1 + _MAGIC_BYTES : 1 + _MAGIC_BYTES + name_len].tolist()
                    ).decode("utf-8")
                    try:
                        cand = _open_shm(name)
                        if (
                            cand.buf is not None
                            and cand.size >= total_size
                            and bytes(cand.buf[:_MAGIC_BYTES]) == magic
                        ):
                            shm = cand
                        else:
                            cand.close()
                    except OSError:
                        shm = None

            # Collective agreement + barrier: every peer has either mapped the
            # segment or failed before rank 0 unlinks the /dev/shm entry.
            ok = torch.tensor([1 if shm is not None else 0], dtype=torch.int32)
            rem = _remaining_timeout(deadline) if deadline is not None else None
            gloo_all_reduce_fn(ok, group, rem)
            all_ok = int(ok.item()) == world_size
        except BaseException:
            if shm is not None:
                _close_and_unlink(shm, unlink=created)
            raise

        if created and shm is not None:
            # Every peer holds an open mapping now; unlinking immediately ensures
            # nothing leaks in /dev/shm even if workers are killed with SIGKILL.
            with contextlib.suppress(FileNotFoundError, OSError):
                shm.unlink()

        if not all_ok or shm is None:
            if shm is not None:
                with contextlib.suppress(OSError):
                    shm.close()
            return None

        return cls(shm=shm, rank=rank, world_size=world_size)

    def all_reduce_(
        self, tensor: torch.Tensor, timeout: timedelta | None = None
    ) -> torch.Tensor:
        assert not self._closed
        assert self._flags is not None and self._slots is not None
        assert self.supports(tensor), "only small contiguous CPU tensors are supported"

        self._generation += 1
        generation = self._generation
        values = tensor.view(-1).numpy()
        raw = values.view(np.uint8)
        slots = self._slots[generation & 1]
        if raw.size:
            slots[self.rank, : raw.size] = raw

        # Release barrier: ensure slot writes are visible before flag update.
        _memory_fence()
        self._flags[self.rank] = generation

        timeout_s = (
            timeout.total_seconds()
            if timeout is not None and timeout > timedelta(0)
            else None
        )
        spin_count = 0
        start_time: float | None = None
        while not (self._flags >= generation).all():
            spin_count += 1
            if spin_count < _FAST_SPIN_ITERS:
                _sched_yield()
                continue
            now = time.monotonic()
            if start_time is None:
                start_time = now
            elapsed = now - start_time
            if timeout_s is not None and elapsed >= timeout_s:
                raise RuntimeError(
                    f"Timed out after {timeout_s:.1f}s waiting for peers in "
                    "shared-memory CPU all-reduce"
                )
            if elapsed < _SPIN_TO_SLEEP_THRESHOLD_S:
                _sched_yield()
            else:
                time.sleep(_IDLE_POLL_SLEEP_S)

        # Acquire barrier: ensure flag observation precedes reading peer slots.
        _memory_fence()
        if raw.size:
            rows = slots[:, : raw.size].view(values.dtype)
            values[:] = rows.sum(axis=0, dtype=values.dtype)
        return tensor

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        # Drop NumPy views holding exported buffer pointers before closing shm.
        self._flags = None
        self._slots = None
        if self._shm is not None:
            with contextlib.suppress(OSError):
                self._shm.close()
            self._shm = None

    def __del__(self) -> None:
        self.close()


_SHM_ALL_REDUCE_CACHE: weakref.WeakKeyDictionary[
    ProcessGroup, ShmCpuAllReduce | None
] = weakref.WeakKeyDictionary()


def get_shm_cpu_all_reduce(
    group: ProcessGroup,
    gloo_all_reduce_fn: GlooAllReduceFn,
    timeout: timedelta | None = None,
    *,
    allow_uncached: bool = False,
) -> ShmCpuAllReduce | None:
    """Return a cached ``ShmCpuAllReduce`` for ``group`` (or ``None`` if unusable).

    Caches per ``ProcessGroup`` via a ``WeakKeyDictionary`` so stateless groups
    automatically release their shared-memory mapping when garbage-collected.
    If ``group`` is not weak-referenceable, returns ``None`` unless
    ``allow_uncached=True`` (used when ``GroupCoordinator`` owns the lifetime).
    """
    try:
        if group in _SHM_ALL_REDUCE_CACHE:
            return _SHM_ALL_REDUCE_CACHE[group]
        weakref_supported = True
    except TypeError:
        weakref_supported = False
        if not allow_uncached:
            return None

    shm = ShmCpuAllReduce.try_create(group, gloo_all_reduce_fn, timeout=timeout)
    if weakref_supported:
        _SHM_ALL_REDUCE_CACHE[group] = shm
        if shm is not None:
            weakref.finalize(group, shm.close)
    return shm


def release_shm_cpu_all_reduce(group: ProcessGroup | None) -> None:
    """Close and evict any cached ``ShmCpuAllReduce`` associated with ``group``."""
    if group is None:
        return
    try:
        shm = _SHM_ALL_REDUCE_CACHE.pop(group, None)
    except TypeError:
        return
    if shm is not None:
        shm.close()
