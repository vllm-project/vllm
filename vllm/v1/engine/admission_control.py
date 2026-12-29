# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from enum import IntEnum
from typing import TYPE_CHECKING, Any, Protocol, cast

if TYPE_CHECKING:
    from vllm.v1.metrics.stats import SchedulerStats

PREEMPTION_PRESSURE_MIN_KV_USAGE = 0.5


class _SlotCounter(IntEnum):
    """Fixed counter offsets within each process's cache-line-aligned slot."""

    NUM_REQUESTS = 0
    PREEMPTION_OVERLOAD_UNTIL_NS = 1


class AdmissionCounterBuffer(Protocol):
    def __getitem__(self, index: int) -> int: ...

    def __setitem__(self, index: int, value: int) -> None: ...


class SharedAdmissionStats:
    """Lock-free admission stats shared by API server processes.

    Each process writes exclusively to its own cache-line-sized slot. Readers
    aggregate the slots, avoiding both inter-process locks and cache-line
    contention on the request path.
    """

    # Space per-process counters 64 bytes apart to avoid false sharing on CPUs
    # with 64-byte cache lines: one process's writes would otherwise invalidate
    # the cache line containing another process's counter.
    CACHE_LINE_BYTES = 64
    COUNTER_BYTES = 8
    COUNTERS_PER_SLOT = CACHE_LINE_BYTES // COUNTER_BYTES

    def __init__(
        self,
        client_addresses: dict[str, Any],
        client_count: int = 1,
        client_index: int = 0,
    ):
        self._counters = cast(
            AdmissionCounterBuffer,
            client_addresses.pop("mp_admission_counters"),
        )
        self._client_count = client_count
        self._slot_offset = client_index * self.COUNTERS_PER_SLOT

    @classmethod
    def num_counters(cls, client_count: int) -> int:
        return client_count * cls.COUNTERS_PER_SLOT

    def set_num_requests(self, count: int) -> None:
        self._counters[self._slot_offset + _SlotCounter.NUM_REQUESTS] = count

    def get_num_requests(self) -> int:
        return sum(
            self._counters[
                client_index * self.COUNTERS_PER_SLOT + _SlotCounter.NUM_REQUESTS
            ]
            for client_index in range(self._client_count)
        )

    def set_preemption_overload_until_ns(self, until_ns: int) -> None:
        self._counters[
            self._slot_offset + _SlotCounter.PREEMPTION_OVERLOAD_UNTIL_NS
        ] = max(0, int(until_ns))

    def is_preemption_overloaded(self, now_ns: int) -> bool:
        return self.get_preemption_overload_until_ns() > now_ns

    def get_preemption_overload_until_ns(self) -> int:
        """Return the latest overload deadline published by any API server."""
        return max(
            self._counters[
                client_index * self.COUNTERS_PER_SLOT
                + _SlotCounter.PREEMPTION_OVERLOAD_UNTIL_NS
            ]
            for client_index in range(self._client_count)
        )


@dataclass
class _PreemptionWindow:
    events: deque[tuple[float, int]] = field(default_factory=deque)
    count: int = 0
    deadline: float = 0.0
    under_pressure: bool = False

    def prune(self, cutoff: float) -> None:
        while self.events and self.events[0][0] <= cutoff:
            self.count -= self.events.popleft()[1]


class PreemptionRateLimiter:
    """Track per-engine preemptions and publish the latest active deadline."""

    def __init__(
        self,
        max_rate: float,
        window_seconds: float,
        shared: SharedAdmissionStats | None = None,
    ) -> None:
        self.max_rate = max_rate
        self.window_seconds = window_seconds
        self._scale = 60.0 / window_seconds
        self._shared = shared
        self._windows: defaultdict[int, _PreemptionWindow] = defaultdict(
            _PreemptionWindow
        )
        self._deadline = 0.0

    def update(
        self, stats: "SchedulerStats", engine_index: int = 0, now: float | None = None
    ) -> None:
        ts = time.monotonic() if now is None else now
        window = self._windows[engine_index]
        window.prune(ts - self.window_seconds)
        pressure = stats.num_running_reqs > 0 and (
            stats.num_waiting_reqs > 0
            or stats.num_skipped_waiting_reqs > 0
            or stats.kv_cache_usage >= PREEMPTION_PRESSURE_MIN_KV_USAGE
        )
        if stats.num_preemptions:
            window.events.append((ts, stats.num_preemptions))
            window.count += stats.num_preemptions
            # Only new events can extend the threshold crossing time.
            if window.count * self._scale >= self.max_rate:
                count = 0
                for event_ts, delta in reversed(window.events):
                    count += delta
                    if count * self._scale >= self.max_rate:
                        window.deadline = event_ts + self.window_seconds
                        break
        elif pressure == window.under_pressure:
            return

        window.under_pressure = pressure
        deadline = max(
            (w.deadline for w in self._windows.values() if w.under_pressure),
            default=0.0,
        )
        self._publish(deadline)

    def _publish(self, deadline: float) -> None:
        self._deadline = deadline
        if self._shared is not None:
            self._shared.set_preemption_overload_until_ns(int(deadline * 1e9))

    def on_drain(self) -> None:
        if self._shared is None or not self._shared.get_num_requests():
            self._windows.clear()
            self._publish(0.0)

    def is_overloaded(self, now: float | None = None) -> bool:
        ts = time.monotonic() if now is None else now
        if self._shared is not None:
            return self._shared.is_preemption_overloaded(int(ts * 1e9))
        return ts < self._deadline

    def get_rate_per_min(self, now: float | None = None) -> float:
        """Return the highest local rate across engines."""
        ts = time.monotonic() if now is None else now
        peak = 0
        for window in self._windows.values():
            window.prune(ts - self.window_seconds)
            peak = max(peak, window.count)
        return peak * self._scale

    def remaining_seconds(self) -> float:
        deadline = self._deadline
        if self._shared is not None:
            deadline = self._shared.get_preemption_overload_until_ns() / 1e9
        return max(0.0, deadline - time.monotonic())
