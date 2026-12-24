# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HangWatchdog: decides whether a tier's storage has stopped responding.

Storage that fails returns an error. Storage that hangs (an NFS or CephFS mount
that lost its server) returns nothing, and the thread inside the call cannot be
interrupted.

The watchdog does not look inside those threads. Each component that runs
storage I/O off-thread already drains its completed work on the scheduler
thread, and reports every drain here: how many operations it completed and how
many are still outstanding. Storage that completes nothing for `timeout_s`
while work is outstanding has stalled.

The verdict is final. Nothing here probes for recovery, so a stalled tier stays
out of service until the engine restarts.

Thread safety
-------------
observe_drain() and mark_stalled() run under the tiering manager's lock, like
every tier method. `stalled` is a plain attribute read and may be read from any
thread.
"""

import threading
import time
from collections.abc import Iterable

from vllm.logger import init_logger

logger = init_logger(__name__)

# How long join() waits once the storage has stalled: enough for idle threads
# to exit, while one blocked in I/O is left behind.
_STALLED_WAIT_BOUND_S: float = 0.5


class HangWatchdog:
    """Verdict on whether one storage backend is still making progress.

    The components that share a backend share one watchdog, so a stall seen by
    one of them takes the others out of service too.
    """

    def __init__(self, storage_name: str, timeout_s: float) -> None:
        """Args:
        storage_name: Names the storage in log messages.
        timeout_s: Seconds the storage may complete nothing, while work is
            outstanding, before it counts as stalled.

        """
        assert timeout_s > 0, f"timeout_s must be positive, got {timeout_s!r}"
        self._storage_name = storage_name
        self._timeout_s = timeout_s
        # source -> time.monotonic() from which that source has had work
        # outstanding with none of it completing.
        self._waiting_since: dict[str, float] = {}
        self._stalled = False

    @property
    def stalled(self) -> bool:
        """Whether the storage has stalled. Never reverts to False."""
        return self._stalled

    def observe_drain(self, source: str, completed: int, outstanding: int) -> None:
        """Record one drain of `source`.

        Args:
            source: Names the reporting component; each has its own clock.
            completed: Operations the drain collected.
            outstanding: Operations still submitted and not yet collected.

        """
        if self._stalled:
            return
        if not outstanding:
            self._waiting_since.pop(source, None)
            return
        now = time.monotonic()
        if completed:
            self._waiting_since[source] = now
            return
        waited = now - self._waiting_since.setdefault(source, now)
        if waited >= self._timeout_s:
            self.mark_stalled(
                f"none of {outstanding} outstanding {source} completed in {waited:.3g}s"
            )

    def mark_stalled(self, reason: str) -> None:
        """Declare the storage stalled, e.g. after a bounded wait on it expired."""
        if self._stalled:
            return
        self._stalled = True
        self._waiting_since.clear()
        logger.warning(
            "%s stopped responding (%s; hang timeout %.3gs). Taking it out of "
            "service until restart: lookups miss, and loads and stores fail.",
            self._storage_name,
            reason,
            self._timeout_s,
        )

    def join(self, threads: Iterable[threading.Thread]) -> None:
        """Join threads that run storage I/O, giving up at the wait bound.

        A thread blocked inside a storage call cannot be interrupted, so it is
        left behind and the storage is marked stalled.
        """
        bound = _STALLED_WAIT_BOUND_S if self._stalled else self._timeout_s
        deadline = time.monotonic() + bound
        blocked = []
        for thread in threads:
            thread.join(timeout=max(0.0, deadline - time.monotonic()))
            if thread.is_alive():
                blocked.append(thread.name)
        if blocked:
            self.mark_stalled(f"{len(blocked)} threads still blocked at shutdown")
            logger.warning(
                "Shutting down without %d threads blocked on %s: %s",
                len(blocked),
                self._storage_name,
                ", ".join(blocked),
            )
