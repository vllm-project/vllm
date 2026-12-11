# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Doorbells: wake a waiting thread when another thread of its process posts work.

This is the one wake-up mechanism for CPU-to-CPU waits that are not a
MessageQueue slot wait (those use `shm_event_queue`):

* A producer publishes its work first (for example `queue.put`), then calls
  `ring()`. `DoorbellQueue` does this on every put.
* The waiting thread (the doorbell's single owner) reads `value()` BEFORE it
  checks its work sources. If it finds no work, it parks on the doorbell
  together with a futex-mode MessageQueue reader (`Endpoint.wait_readable`:
  one `futex_waitv` call), or together with sockets through the doorbell's
  eventfd (`poll_with_doorbell`).

A ring is one atomic increment; it makes a wake syscall only when the owner is
parked, and at most one per park however many threads ring. A wait never
sleeps when a ring or the work is already there. The native doorbell is part of
the optional `vllm._shm_wait` extension; where it is unavailable, callers keep
their previous waits.
"""

from __future__ import annotations

import queue
from typing import Any

import zmq

from vllm.distributed.device_communicators.shm_utils import resolve_shm_wait_backend


def new_doorbell(backend: str = "auto", *, fd: bool = False) -> Any | None:
    """Return a native doorbell, or None when `backend` (a
    `VLLM_SHM_WAIT_BACKEND` value) resolves to stock: opted out, or where the
    platform or the installed extension does not provide one. `fd=True` adds
    an eventfd for pollers."""
    mode, _ = resolve_shm_wait_backend(backend)
    if mode != "futex":
        return None
    import vllm._shm_wait as native

    doorbell_type = getattr(native, "Doorbell", None)
    return None if doorbell_type is None else doorbell_type(fd=fd)


class SnapshotQueue(queue.Queue):
    """A `queue.Queue` whose `empty()` and `qsize()` do not take its mutex.

    Their answers are snapshots either way: another thread can put or get as
    soon as the mutex is released, so holding it adds nothing to a peek, only a
    wait while a put or get holds it. The length of the underlying deque is
    read in one step, so the answers are the ones `queue.Queue` gives. The
    engine core peeks at its input queue this way on every pass of its loop."""

    def empty(self) -> bool:
        return not self.queue

    def qsize(self) -> int:
        return len(self.queue)


class DoorbellQueue(SnapshotQueue):
    """A `SnapshotQueue` that rings `doorbell` after every put.

    `put_nowait` calls `put`, so every producer rings. The consumer reads
    `doorbell.value()` before it checks the queue, then waits on the doorbell
    together with its other sources."""

    def __init__(self, doorbell: Any, maxsize: int = 0):
        super().__init__(maxsize)
        self.doorbell = doorbell
        self._put_poller: zmq.Poller | None = None

    def put(self, item: Any, block: bool = True, timeout: float | None = None):
        super().put(item, block, timeout)
        self.doorbell.ring()

    def wait_for_put(self, timeout: float) -> None:
        """Wait up to `timeout` seconds for a put, and return as soon as one
        arrives: at once if an item is already queued, else when the doorbell
        rings (a put), is closed, or the timeout passes. The doorbell's value is
        read before the queue is checked, so a put between the check and the
        wait still ends it. Owner thread only, like `doorbell.arm_fd`; the
        doorbell needs its eventfd (fd=True)."""
        seen = self.doorbell.value()
        if self.queue:
            return
        if self._put_poller is None:  # built once: the doorbell's eventfd alone
            self._put_poller = zmq.Poller()
            self._put_poller.register(self.doorbell.fileno(), zmq.POLLIN)
        timeout_ms = round(timeout * 1000)
        poll_with_doorbell(self._put_poller, self.doorbell, seen, timeout_ms)


def poll_with_doorbell(
    poller: zmq.Poller, doorbell: Any, seen: int, timeout_ms: int | None
) -> list[tuple[Any, int]]:
    """Wait until a socket registered in `poller` is ready, the doorbell rings
    after `seen`, or `timeout_ms` passes (`None` waits indefinitely).

    `poller` must also have `doorbell.fileno()` registered for POLLIN.
    Returns the ready socket events without the doorbell's own entry; an empty
    list means the doorbell rang or the timeout passed. The doorbell's owner
    calls this from one thread at a time."""
    if not doorbell.arm_fd(seen):
        return []  # rang since `seen`: the caller rechecks its sources
    try:
        events = poller.poll(timeout_ms)
    finally:
        doorbell.disarm_fd()
    fd = doorbell.fileno()
    return [event for event in events if event[0] != fd]
