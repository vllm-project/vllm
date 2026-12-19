# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lightweight tracker for in-flight bulk device-to-host DMA transfers.

Shared between bulk D2H producers (e.g., CPU KV-cache offload backends) and
latency-sensitive control-plane D2H consumers (e.g., `async_copy_to_np` in
`vllm.v1.worker.gpu.async_utils`) without coupling either side to the other.
"""

from collections import deque
from collections.abc import Callable

# Completion predicates (e.g., `event.query`) for in-flight bulk D2H DMA
# transfers. `deque` append/popleft are atomic in CPython so background copy
# threads can register safely without locking.
_INFLIGHT_D2H_DONE_CHECKS: deque[Callable[[], bool]] = deque()


def register_inflight_d2h(is_done: Callable[[], bool]) -> None:
    """Register an in-flight bulk D2H DMA transfer completion predicate."""
    checks = _INFLIGHT_D2H_DONE_CHECKS
    while checks:
        try:
            if checks[0]():
                checks.popleft()
            else:
                break
        except Exception:
            checks.popleft()
    checks.append(is_done)


def has_inflight_d2h() -> bool:
    """Return True while at least one registered bulk D2H transfer is active."""
    checks = _INFLIGHT_D2H_DONE_CHECKS
    while checks:
        try:
            if checks[0]():
                checks.popleft()
            else:
                return True
        except Exception:
            checks.popleft()
    return False
