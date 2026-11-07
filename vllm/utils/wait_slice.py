# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Wait slices: keep a waiting CPU out of deep idle states while its work is in
flight.

A timer due within the deep idle state's target residency keeps the cpuidle
governor on a shallow state, and the event still wakes the waiter at once.
`DeadlineSlice` gives each timed park the deadline `min(caller's deadline, now +
slice, cap)`; when a slice expires with no event, the caller parks again. No
syscall is added.

Each site has its own switch, `VLLM_<SITE>_WAIT_SLICE`, an
`envs.env_with_choices` of `auto` and `off` that `slice_seconds()` reads once
at startup. Off, a site runs exactly as before. Only the engine core's step
wait has one (`VLLM_ENGINE_STEP_WAIT_SLICE`, `auto` by default).

`auto` takes its bound from one slice policy, NIQL's (`default_slice_bounds()`),
which also gives the step queue's read linger. It is read once per process, and
only when the wait backend resolves to futex; otherwise the bounds are the
constants and vllm._shm_wait is not loaded. docs/design/futex_message_queue.md
describes the policy and which other waits can use a slice.
"""

import dataclasses
import functools
import math
import os
import time
from collections.abc import Iterable

import vllm.envs as envs
from vllm.logger import init_logger

logger = init_logger(__name__)


@dataclasses.dataclass(frozen=True)
class SliceBounds:
    """One process's wait-slice bounds, in seconds, and where they came from."""

    step_s: float  # the engine core's step wait (VLLM_ENGINE_STEP_WAIT_SLICE)
    linger_s: float  # each of a step-queue reader's linger slices
    source: str


CONSTANT_BOUNDS = SliceBounds(0.020, 0.035, "constants")


def deepest_idle_state(
    cpus: Iterable[int] | None = None, sys_root: str | None = None
) -> tuple[int, int] | None:
    """(target residency, exit latency) in microseconds of the deepest idle
    state enabled on every one of `cpus` (by default the CPUs this process may
    run on): that state's smallest residency and largest exit latency over
    them, read by NIQL from `<sys_root>/sys/devices/system/cpu/cpuN/cpuidle`,
    where a state whose `disable` cannot be read is not enabled, and one whose
    residency or exit latency cannot be read is skipped. None when no state is
    enabled on all of them (one with no readable table has none), or without
    vllm._shm_wait."""
    if cpus is None:
        getaffinity = getattr(os, "sched_getaffinity", None)  # Linux only
        if getaffinity is None:
            return None
        try:
            cpus = getaffinity(0)
        except OSError:
            return None
    try:
        from vllm._shm_wait import idle_deepest
    except ImportError:
        return None
    return idle_deepest(sorted(cpus), sys_root)


def slice_bounds(state: tuple[int, int] | None) -> SliceBounds:
    """NIQL's slice bounds for a deepest idle state (residency_us,
    latency_us), or the constants without one."""
    if state is None:
        return dataclasses.replace(
            CONSTANT_BOUNDS, source="constants: no idle state enabled on every CPU"
        )
    try:
        from vllm._shm_wait import slice_policy
    except ImportError:
        return dataclasses.replace(
            CONSTANT_BOUNDS, source="constants: no vllm._shm_wait"
        )
    residency_us, latency_us = state
    policy = slice_policy(residency_us, latency_us)
    where = f"deepest idle state {residency_us} us residency, {latency_us} us exit"
    return SliceBounds(
        policy["step_slice_ms"] / 1000,
        policy["linger_cap_ms"] / 1000,
        where if policy["derived"] else f"constants: {where}",
    )


@functools.cache
def default_slice_bounds() -> SliceBounds:
    """This process's bounds, from its CPUs' idle-state table; read once, and
    logged once. Without the futex wait backend nothing parks in slices: the
    constants, with nothing read or logged."""
    if not _futex_waits():
        return dataclasses.replace(
            CONSTANT_BOUNDS, source="constants: not the futex wait backend"
        )
    bounds = slice_bounds(deepest_idle_state())
    logger.info(
        "Wait slices: step %.3g ms, linger %.3g ms (from %s)",
        bounds.step_s * 1000,
        bounds.linger_s * 1000,
        bounds.source,
    )
    return bounds


def _futex_waits() -> bool:
    """Whether VLLM_SHM_WAIT_BACKEND resolves to futex in this process. A
    setting that cannot resolve (futex where it is unsupported or not
    installed) counts as not futex here; the queue that needs it raises."""
    from vllm.distributed.device_communicators.shm_utils import (
        resolve_shm_wait_backend,
    )

    try:
        mode, _ = resolve_shm_wait_backend(envs.VLLM_SHM_WAIT_BACKEND)
    except (ImportError, ValueError):
        return False
    return mode == "futex"


def slice_seconds(name: str) -> float:
    """A site's switch, `VLLM_<SITE>_WAIT_SLICE`, in seconds: `auto` is the
    slice policy's step bound and `off` is 0.0. Read it once, at startup,
    where another value raises `ValueError`."""
    if getattr(envs, name) == "off":
        return 0.0
    return default_slice_bounds().step_s


class DeadlineSlice:
    """The deadline slice, for timed parks.

    `park_deadline(deadline)` returns the deadline for one park:
    `min(deadline, now + slice, cap)`, where the cap is `slice_for`
    seconds after the wait's first park; the last slice is clipped at the cap,
    never extended past it. Past the cap it returns `deadline`. The caller
    parks until that deadline and, when it passes with no event, parks again
    with its own unchanged deadline. A park whose deadline is the caller's own
    is the plain, final one, so a caller deadline within one slice gives one
    park.

    `slice_for=None` slices the whole wait. Call `begin()` before each wait;
    the cap then counts from that wait's first park. One instance serves one
    waiting thread. With slice 0, `park_deadline` returns `deadline` without
    reading the clock.
    """

    __slots__ = ("slice_s", "slice_for_s", "_cap_end")

    def __init__(self, slice_s: float, slice_for_s: float | None = None):
        if slice_s < 0 or (slice_for_s is not None and slice_for_s < 0):
            raise ValueError("slice and slice_for must not be negative")
        self.slice_s = slice_s
        self.slice_for_s = slice_for_s
        self._cap_end: float | None = None

    def __bool__(self) -> bool:
        return self.slice_s > 0

    def begin(self) -> None:
        """Start a new wait; its cap counts from its first park."""
        self._cap_end = None

    def park_deadline(self, deadline: float) -> float:
        if not self.slice_s:
            return deadline
        now = time.monotonic()
        if self._cap_end is None:
            cap = self.slice_for_s
            self._cap_end = math.inf if cap is None else now + cap
        if now >= self._cap_end:
            return deadline
        return min(deadline, now + self.slice_s, self._cap_end)
