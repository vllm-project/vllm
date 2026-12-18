# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Free device memory corrected for Level Zero's allocation reuse cache.

compute-runtime holds freed USM device allocations in a reuse cache for up to
maxHoldTime (~10 s) and returns them to the driver only afterwards, or when a
new allocation needs them. Free-memory readings taken right after
`torch.accelerator.empty_cache()` therefore still count them as used.
"""

import time
from collections.abc import Callable
from typing import TYPE_CHECKING

import torch

from vllm.logger import init_logger
from vllm.utils.mem_constants import GiB_bytes, MiB_bytes

if TYPE_CHECKING:
    from vllm.utils.mem_utils import MemoryProfilingResult

logger = init_logger(__name__)

# compute-runtime's maxHoldTime for the device allocation reuse cache.
HOLD_SECONDS = 10.0
POLL_INTERVAL_SECONDS = 0.5
# Unexplained non-torch growth below this is left as-is, without waiting.
MIN_UNEXPLAINED_BYTES = 64 * MiB_bytes


def _read_free_memory() -> int:
    return torch.accelerator.get_memory_info()[0]


def _sleep(seconds: float) -> None:
    time.sleep(seconds)


def _monotonic() -> float:
    return time.monotonic()


def _drain_reuse_cache(
    free_memory: int,
    target_free_memory: int | None = None,
    *,
    read_free_memory: Callable[[], int] | None = None,
    sleep: Callable[[float], None] | None = None,
    monotonic: Callable[[], float] | None = None,
    hold_seconds: float = HOLD_SECONDS,
    poll_interval_seconds: float = POLL_INTERVAL_SECONDS,
) -> int:
    """Highest free-memory reading seen while the reuse cache drains.

    Polls up to the driver's hold time, and returns early once
    `target_free_memory` is reached.
    """
    read_free_memory = read_free_memory or _read_free_memory
    sleep = sleep or _sleep
    monotonic = monotonic or _monotonic
    best = free_memory
    if target_free_memory is not None and best >= target_free_memory:
        return best
    start = monotonic()
    while (elapsed := monotonic() - start) < hold_seconds:
        sleep(min(poll_interval_seconds, hold_seconds - elapsed))
        best = max(best, read_free_memory())
        if target_free_memory is not None and best >= target_free_memory:
            break
    return best


def correct_profile_memory(
    result: "MemoryProfilingResult",
    *,
    read_free_memory: Callable[[], int] | None = None,
    sleep: Callable[[float], None] | None = None,
    monotonic: Callable[[], float] | None = None,
) -> None:
    """Correct `result` in place when freed allocations still held by the
    reuse cache are counted as consumed by the profile run."""
    before = result.before_create
    after = result.after_profile
    torch_growth = max(after.torch_memory - before.torch_memory, 0)
    unexplained = result.total_consumed - torch_growth
    if unexplained < MIN_UNEXPLAINED_BYTES:
        return
    target = min(after.free_memory + unexplained, before.free_memory)
    free_memory = _drain_reuse_cache(
        after.free_memory,
        target,
        read_free_memory=read_free_memory,
        sleep=sleep,
        monotonic=monotonic,
    )
    regained = min(free_memory, target) - after.free_memory
    if regained <= 0:
        return
    after.free_memory += regained
    after.cuda_memory -= regained
    after.non_torch_memory -= regained
    result.non_torch_increase -= regained
    result.total_consumed -= regained
    result.non_kv_cache_memory -= regained
    logger.info(
        "Free memory rose by %s GiB after profiling; sizing the KV cache "
        "without memory still held in the Level Zero reuse cache.",
        round(regained / GiB_bytes, 2),
    )


def correct_cudagraph_memory_estimate(
    estimate: int,
    *,
    read_free_memory: Callable[[], int] | None = None,
    sleep: Callable[[float], None] | None = None,
    monotonic: Callable[[], float] | None = None,
) -> int:
    """Exclude memory still held by the reuse cache from a graph-capture
    estimate, which is measured as a drop in free memory."""
    if estimate < MIN_UNEXPLAINED_BYTES:
        return estimate
    read_free_memory = read_free_memory or _read_free_memory
    free_memory = read_free_memory()
    drained = _drain_reuse_cache(
        free_memory,
        free_memory + estimate,
        read_free_memory=read_free_memory,
        sleep=sleep,
        monotonic=monotonic,
    )
    return max(estimate - (drained - free_memory), 0)
