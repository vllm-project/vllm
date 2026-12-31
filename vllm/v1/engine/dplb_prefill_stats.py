# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler observation and coordinator snapshots for prefill-token DP routing."""

from dataclasses import dataclass
from functools import partial
from itertools import chain, islice
from queue import Queue
from typing import TYPE_CHECKING, Any, NamedTuple, cast

from vllm.v1.engine import EngineCoreOutputs, EngineCoreRequest
from vllm.v1.engine.coordinator import DPCoordinatorProc
from vllm.v1.metrics.stats import SchedulerStats

if TYPE_CHECKING:
    from vllm.v1.core.sched.interface import SchedulerInterface
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.engine.core import EngineCoreProc
    from vllm.v1.request import Request


class Dispatch(NamedTuple):
    """A client-local attempt shared by all inputs of one session."""

    attempt: int
    continuation: bool


class PrefillRequest(EngineCoreRequest):
    dispatch: Dispatch | None = None


class DispatchOutputs(EngineCoreOutputs):
    rejected: Dispatch | None = None
    admitted: bool = False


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

    @classmethod
    def bind(cls, core: "EngineCoreProc") -> None:
        publisher = cls(core.scheduler, core.output_queue, core)
        core._maybe_publish_request_counts = publisher
        core.process_input_sockets = partial(
            core.process_input_sockets, request_cls=PrefillRequest
        )
        preprocess = core.preprocess_add_request
        reject = core._reject_add

        def preprocess_add(request: EngineCoreRequest) -> tuple["Request", int]:
            req, wave = preprocess(request)
            # Carry the marker through the queue, never consult the scheduler
            # from the socket thread.
            cast(Any, req).dispatch = cast(PrefillRequest, request).dispatch
            return req, wave

        def reject_add(request: "Request") -> bool:
            dispatch = getattr(request, "dispatch", None)
            # An already sent chunk can follow a rejected first input.
            if (
                dispatch
                and dispatch.continuation
                and not core.scheduler.has_request(request.request_id)
            ):
                return True
            if not reject(request):
                return False
            # The rejection already finished this ID for the client. Keep the
            # scheduler's worker-side cleanup, but don't finish a retry later.
            finished = publisher.scheduler.finished_req_ids_dict
            if request.abort_immediately and finished is not None:
                finished[request.client_index].discard(request.request_id)
            return True

        def send_error(
            send: Any, request: "EngineCoreRequest | Request", *args: Any, **kwargs: Any
        ) -> None:
            # Only a preprocessed Request can enter the KV cleanup path.
            outputs_cls = partial(
                DispatchOutputs,
                rejected=getattr(request, "dispatch", None),
                admitted=bool(getattr(request, "kv_transfer_params", None)),
            )
            send(request, *args, outputs_cls=outputs_cls, **kwargs)

        core.preprocess_add_request = preprocess_add
        core._reject_add = reject_add
        core._send_request_error = partial(send_error, core._send_request_error)
        core._handle_mm_cache_miss = partial(send_error, core._handle_mm_cache_miss)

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
        self.scheduler = scheduler
        self.requests = self.tokens = 0
        add = scheduler.add_request

        def add_request(request: "Request") -> None:
            new_session = not scheduler.has_request(request.request_id)
            add(request)
            if new_session:
                self.requests += 1
                self.tokens += request.num_prompt_tokens

        scheduler.add_request = add_request
        self.output_queue = output_queue
        self.clock = clock
        self.last_counts = (0, 0, 0, 0, 0)

    def __call__(self) -> None:
        scheduler = self.scheduler
        running, waiting = scheduler.get_request_counts()
        backlog = uncomputed_prompt_tokens(scheduler)
        requests, tokens = self.requests, self.tokens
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
