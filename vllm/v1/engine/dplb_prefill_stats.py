# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler observation and coordinator snapshots for prefill-token DP routing."""

from dataclasses import dataclass
from itertools import chain, islice
from queue import Queue
from typing import TYPE_CHECKING, cast

from vllm.v1.engine import EngineCoreOutputs
from vllm.v1.engine.coordinator import DPCoordinatorProc
from vllm.v1.metrics.stats import SchedulerStats

if TYPE_CHECKING:
    from vllm.v1.core.sched.interface import SchedulerInterface
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.request import Request


class _Admissions(dict[str, "Request"]):
    """Scheduler.add_request inserts once per session, never on continuation."""

    requests = 0
    tokens = 0

    def __setitem__(self, key: str, request: "Request") -> None:
        super().__setitem__(key, request)
        self.requests += 1
        self.tokens += request.num_prompt_tokens


def uncomputed_prompt_tokens(scheduler: "Scheduler") -> int:
    running = sum(
        remaining
        for req in scheduler.running
        if (remaining := req.num_prompt_tokens - req.num_computed_tokens) > 0
    )
    waiting = chain(
        scheduler.kv_holding_waiting, scheduler.waiting, scheduler.async_kv_waiting
    )
    estimate = scheduler.prefill_estimator.num_prefill_tokens
    return running + sum(map(estimate, islice(waiting, 256)))


@dataclass(slots=True)
class PrefillStats(SchedulerStats):
    uncomputed_tokens: int = 0
    admitted_requests: int = 0
    admitted_tokens: int = 0


class PrefillOutputs(EngineCoreOutputs):
    # Decode-only view. A plain EngineCoreOutputs decoder drops the extra fields.
    scheduler_stats: PrefillStats | None = None  # ty: ignore[incompatible-mutable-override]


class PrefillStatsPublisher:
    """Bind before the first admission, on engines with an internal DP coordinator."""

    def __init__(
        self,
        scheduler: "SchedulerInterface",
        output_queue: Queue[tuple[int, EngineCoreOutputs] | bytes],
        clock: object | None = None,
    ) -> None:
        from vllm.v1.core.sched.scheduler import Scheduler

        if not isinstance(scheduler, Scheduler):
            raise ValueError(
                "prefill_tokens requires the vLLM Scheduler request queues"
            )
        if scheduler.requests or type(scheduler.requests) is not dict:
            raise ValueError("prefill_tokens requires an empty stock request table")
        self.scheduler = scheduler
        self.admissions = _Admissions()
        scheduler.requests = self.admissions
        self.output_queue = output_queue
        self.clock = clock
        self.last_counts = (0, 0, 0, 0, 0)

    def __call__(self) -> None:
        scheduler = self.scheduler
        running, waiting = scheduler.get_request_counts()
        backlog = uncomputed_prompt_tokens(scheduler)
        requests, tokens = self.admissions.requests, self.admissions.tokens
        counts = (running, waiting, backlog, requests, tokens)
        if counts == self.last_counts:
            return
        self.last_counts = counts
        stats = PrefillStats(
            running,
            waiting,
            kv_cache_usage=scheduler.get_kv_cache_usage(),
            step_counter=getattr(self.clock, "step_counter", 0),
            current_wave=getattr(self.clock, "current_wave", 0),
            uncomputed_tokens=backlog,
            admitted_requests=requests,
            admitted_tokens=tokens,
        )
        self.output_queue.put_nowait((-1, EngineCoreOutputs(scheduler_stats=stats)))


class PrefillCoordinator(DPCoordinatorProc):
    output_type = PrefillOutputs
    stats_type = PrefillStats

    @staticmethod
    def _get_engine_counts(snapshot: list[SchedulerStats]) -> list[list[int | float]]:
        return [
            [
                s.num_waiting_reqs,
                s.num_running_reqs,
                s.kv_cache_usage,
                s.uncomputed_tokens,
                s.admitted_requests,
                s.admitted_tokens,
            ]
            for s in cast(list[PrefillStats], snapshot)
        ]
