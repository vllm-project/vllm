# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lightweight tracker for in-flight bulk device-to-host DMA transfers.

Shared between bulk D2H producers (e.g., CPU KV-cache offload backends) and
latency-sensitive control-plane D2H consumers (e.g., `async_copy_to_np` in
`vllm.v1.worker.gpu.async_utils`) without coupling either side to the other.
"""

import threading
from collections import deque
from collections.abc import Callable


def _always_done() -> bool:
    return True


class InflightD2HHandle:
    """Completion handle for a bulk D2H transfer registered before its GPU
    completion event is recorded.

    Reports pending (`False`) until the producer attaches an event query via
    `set_done_check(event.query)` or releases it on failure via `mark_done()`.
    """

    __slots__ = ("_is_done",)

    def __init__(self) -> None:
        self._is_done: Callable[[], bool] | None = None

    def __call__(self) -> bool:
        fn = self._is_done
        return False if fn is None else fn()

    def set_done_check(self, is_done: Callable[[], bool]) -> None:
        self._is_done = is_done

    def mark_done(self) -> None:
        self._is_done = _always_done


_LOCK = threading.Lock()
_INFLIGHT_D2H_DONE_CHECKS: deque[Callable[[], bool]] = deque()


def _drain_completed_locked() -> None:
    checks = _INFLIGHT_D2H_DONE_CHECKS
    while checks:
        try:
            if checks[0]():
                checks.popleft()
            else:
                break
        except Exception:
            checks.popleft()


def register_inflight_d2h(is_done: Callable[[], bool]) -> None:
    """Register an in-flight bulk D2H DMA transfer completion predicate."""
    with _LOCK:
        _drain_completed_locked()
        _INFLIGHT_D2H_DONE_CHECKS.append(is_done)


def begin_inflight_d2h() -> InflightD2HHandle:
    """Mark a bulk D2H transfer as pending before submission.

    The caller must later call `handle.set_done_check(event.query)` once the
    completion event is recorded, or `handle.mark_done()` if submission fails.
    """
    handle = InflightD2HHandle()
    register_inflight_d2h(handle)
    return handle


def has_inflight_d2h() -> bool:
    """Return True while at least one registered bulk D2H transfer is active."""
    if not _INFLIGHT_D2H_DONE_CHECKS:
        return False
    with _LOCK:
        _drain_completed_locked()
        return bool(_INFLIGHT_D2H_DONE_CHECKS)
