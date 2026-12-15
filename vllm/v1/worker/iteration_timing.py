# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Non-blocking GPU timing of engine iterations.

An iteration is timed between two CUDA events recorded on the output worker's
stream: one before `execute_model`, one after `sample_tokens` returns. The
interval covers the model forward pass, sampling and speculative drafting,
including host submission gaps.

On expert-parallel workers the iteration also carries the GPU time spent
inside EP dispatch and, separately, inside EP combine, see
vllm/distributed/ep_collective_timing.py. With data parallelism the ranks share
those times through the per-step DP all-reduce, so each rank also reports how
long it waited for the slowest rank, see EPWaitExchange.

The end event is often still pending when the iteration's own output is built,
so a finished timing leaves the worker as a record with the first reply built
after its end event has completed: the iteration's own output, a later step's
output or a dummy batch. No step waits for a timing, so the last iterations
before the engine goes idle are reported once it steps again.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import wraps
from itertools import count
from typing import TYPE_CHECKING

import torch

from vllm.logger import init_logger
from vllm.v1.core.sched.output import IterationDetails
from vllm.v1.metrics.stats import SchedulerIterationDetails
from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.distributed.ep_collective_timing import EPCollectiveTimer
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.outputs import KVConnectorOutput

logger = init_logger(__name__)


@contextmanager
def _drop_on_cuda_error() -> Generator[None]:
    """Timing must never fail a step: a CUDA error drops the affected record."""
    try:
        yield
    except RuntimeError as error:
        # The timer lives on one worker per engine, whatever its local rank.
        logger.warning_once(
            "Dropping a GPU iteration timing: %s", str(error), scope="process"
        )


def _record_event() -> torch.Event | None:
    with _drop_on_cuda_error():
        event = torch.Event(enable_timing=True)
        event.record()
        return event
    return None


@dataclass
class _TimedIteration:
    index: int
    details: IterationDetails
    is_dummy: bool
    start: torch.Event
    end: torch.Event
    # Pinned host copy of the sampled EP dispatch and combine times in ns,
    # complete with `end`, and the factor from the sampled MoE layers to all.
    ep_collective_ns: torch.Tensor | None = None
    ep_collective_scale: float | None = None
    # The DP sync made while the iteration ran, the same on every DP rank.
    dp_sync: int = 0

    def read(self) -> SchedulerIterationDetails:
        """Read the elapsed time. Both events must have completed."""
        ep_ms: list[float | None] = [None, None]
        if self.ep_collective_ns is not None and self.ep_collective_scale is not None:
            ep_ms = [
                ns * self.ep_collective_scale / 1e6
                for ns in self.ep_collective_ns.tolist()
            ]
        details = self.details
        return SchedulerIterationDetails(
            iteration_index=self.index,
            num_ctx_requests=details.num_ctx_requests,
            num_ctx_tokens=details.num_ctx_tokens,
            num_generation_requests=details.num_generation_requests,
            num_generation_tokens=details.num_generation_tokens,
            elapsed_ms=self.start.elapsed_time(self.end),
            ep_dispatch_ms=ep_ms[0],
            ep_combine_ms=ep_ms[1],
            num_encoder_inputs=details.num_encoder_inputs,
            num_encoder_output_tokens=details.num_encoder_output_tokens,
            is_dummy=self.is_dummy,
            scheduled_workload=details.scheduled_workload,
        )


class EPWaitExchange:
    """Each DP rank's wait for the slowest rank in EP dispatch and combine.

    For the same iteration, a rank's time in a collective above the fastest
    rank's is time it waited for the others. Every rank shares its finished
    iterations' times through the DP all-reduce that each step already runs
    and subtracts the minimum itself, so no extra collective runs and no
    process needs to see every engine. An iteration is named by the DP sync
    made while it ran, which is the same on every rank.

    The wait is a lower bound: the times are summed over the sampled layers
    before the subtraction, so waits in different layers can cancel.

    With `records_max_wait`, set on one rank, the rank also records the
    longest wait of any rank in the iteration (the slowest rank's time minus
    the fastest's), so a wait that several ranks shared counts once.
    """

    # Iterations shared per sync. More than the one a step finishes, so a
    # backlog drains.
    SLOTS = 2
    # Rows added to the DP all-reduce: per slot the iteration's sync number
    # (-1 for none), its dispatch time and its combine time, in us.
    NUM_ROWS = 3 * SLOTS
    # Sync numbers wrap so they fit the all-reduce's int32 rows.
    _SYNC_MASK = 2**31 - 1

    def __init__(self, records_max_wait: bool = False) -> None:
        self.records_max_wait = records_max_wait
        self.num_syncs = 0
        self._unshared: deque[tuple[int, SchedulerIterationDetails]] = deque()
        self._finished: list[SchedulerIterationDetails] = []

    def add(self, dp_sync: int, record: SchedulerIterationDetails) -> None:
        if record.ep_dispatch_ms is None or record.ep_combine_ms is None:
            self._finished.append(record)
        else:
            self._unshared.append((dp_sync, record))

    def take_finished(self) -> list[SchedulerIterationDetails]:
        finished, self._finished = self._finished, []
        return finished

    def share(self, column: torch.Tensor) -> None:
        """Fill this rank's column of the rows before the all-reduce."""
        self.num_syncs = (self.num_syncs + 1) & self._SYNC_MASK
        column[: self.SLOTS] = -1
        for slot, (dp_sync, record) in zip(range(self.SLOTS), self._unshared):
            assert record.ep_dispatch_ms is not None
            assert record.ep_combine_ms is not None
            column[slot] = dp_sync
            column[self.SLOTS + slot] = round(record.ep_dispatch_ms * 1000)
            column[2 * self.SLOTS + slot] = round(record.ep_combine_ms * 1000)

    def receive(self, rows: torch.Tensor) -> None:
        """Set the waits of the iterations every rank shared.

        `rows` holds the reduced rows, one column per live DP rank.
        """
        syncs, dispatch, combine = rows.view(3, self.SLOTS, -1)
        min_dispatch_us: dict[int, int] = {}
        min_combine_us: dict[int, int] = {}
        max_dispatch_us: dict[int, int] = {}
        max_combine_us: dict[int, int] = {}
        for slot in range(self.SLOTS):
            dp_sync = int(syncs[slot, 0])
            if dp_sync >= 0 and bool(torch.all(syncs[slot] == dp_sync)):
                min_dispatch_us[dp_sync] = int(dispatch[slot].min())
                min_combine_us[dp_sync] = int(combine[slot].min())
                max_dispatch_us[dp_sync] = int(dispatch[slot].max())
                max_combine_us[dp_sync] = int(combine[slot].max())
        # An iteration older than another rank's oldest can no longer match:
        # that rank dropped it, so it goes out without a wait.
        newest_oldest = int(syncs[0].max())
        while self._unshared:
            dp_sync, record = self._unshared[0]
            if dp_sync in min_dispatch_us:
                assert record.ep_dispatch_ms is not None
                assert record.ep_combine_ms is not None
                dispatch_us = round(record.ep_dispatch_ms * 1000)
                combine_us = round(record.ep_combine_ms * 1000)
                record.ep_dispatch_wait_ms = (
                    dispatch_us - min_dispatch_us[dp_sync]
                ) / 1000
                record.ep_combine_wait_ms = (
                    combine_us - min_combine_us[dp_sync]
                ) / 1000
                if self.records_max_wait:
                    record.ep_dispatch_max_wait_ms = (
                        max_dispatch_us[dp_sync] - min_dispatch_us[dp_sync]
                    ) / 1000
                    record.ep_combine_max_wait_ms = (
                        max_combine_us[dp_sync] - min_combine_us[dp_sync]
                    ) / 1000
            elif dp_sync >= newest_oldest:
                break
            self._finished.append(record)
            self._unshared.popleft()


class IterationTimer:
    """Times iterations on the calling thread's CUDA stream.

    Only the worker's main thread uses it, and it never waits for the GPU.
    """

    def __init__(self) -> None:
        self._indices = count()
        self._started: tuple[IterationDetails, bool, torch.Event | None] | None = None
        self._pending: deque[_TimedIteration] = deque()
        # Set by the worker once the EP group exists.
        self.ep_collective_timer: EPCollectiveTimer | None = None
        # Set by the worker with expert and data parallelism.
        self.ep_waits: EPWaitExchange | None = None

    def start(self, details: IterationDetails | None, is_dummy: bool = False) -> None:
        """Begin an iteration, dropping any that never finished.

        Without a scheduling snapshot the iteration is not timed.
        """
        self._started = None
        if details is None:
            return
        if self.ep_collective_timer is not None:
            with _drop_on_cuda_error():
                self.ep_collective_timer.reset()
        self._started = (details, is_dummy, _record_event())

    def finish(self) -> None:
        if self._started is None:
            return
        details, is_dummy, start = self._started
        self._started = None
        ep_timer, ep_ns = self.ep_collective_timer, None
        if ep_timer is not None:
            with _drop_on_cuda_error():
                ep_ns = ep_timer.snapshot()
        # An iteration whose timing failed keeps its index, so the gap shows.
        index, end = next(self._indices), _record_event()
        if start is not None and end is not None:
            self._pending.append(
                _TimedIteration(
                    index,
                    details,
                    is_dummy,
                    start,
                    end,
                    ep_ns,
                    None if ep_timer is None else ep_timer.scale,
                    0 if self.ep_waits is None else self.ep_waits.num_syncs,
                )
            )

    def take_ready(self) -> list[SchedulerIterationDetails]:
        """Pop the oldest iterations whose GPU work has completed.

        With an EP wait exchange, an iteration waits there until it has been
        shared with the other DP ranks.
        """
        records: list[SchedulerIterationDetails] = []
        while self._pending:
            with _drop_on_cuda_error():
                if not self._pending[0].end.query():
                    break
                record = self._pending[0].read()
                if self.ep_waits is None:
                    records.append(record)
                else:
                    self.ep_waits.add(self._pending[0].dp_sync, record)
            self._pending.popleft()
        if self.ep_waits is not None:
            records = self.ep_waits.take_finished()
        return records


class _WithIterationRecords(AsyncModelRunnerOutput):
    """A step's output that also carries completed iteration records."""

    def __init__(
        self,
        output: AsyncModelRunnerOutput,
        records: list[SchedulerIterationDetails],
    ) -> None:
        self._output = output
        self._records = records

    def get_output(self) -> ModelRunnerOutput:
        output = self._output.get_output()
        output.iteration_records = self._records
        return output

    def get_kv_connector_output(self) -> KVConnectorOutput | None:
        return self._output.get_kv_connector_output()


def start_iteration_timing(execute_model: Callable) -> Callable:
    """Decorates `Worker.execute_model` to record the iteration's start."""

    @wraps(execute_model)
    def wrapper(self, scheduler_output: SchedulerOutput, *args, **kwargs):
        if self.iteration_timer is not None:
            self.iteration_timer.start(scheduler_output.iteration_details)
        return execute_model(self, scheduler_output, *args, **kwargs)

    return wrapper


def finish_iteration_timing(sample_tokens: Callable) -> Callable:
    """Decorates `Worker.sample_tokens` to record the iteration's end.

    The returned output carries the iterations that have completed by then.
    """

    @wraps(sample_tokens)
    def wrapper(self, *args, **kwargs):
        output = sample_tokens(self, *args, **kwargs)
        timer = self.iteration_timer
        # Only a deferred output ends a timed iteration: sample_tokens returns
        # None when its execute_model failed.
        if timer is None or not isinstance(output, AsyncModelRunnerOutput):
            return output
        timer.finish()
        records = timer.take_ready()
        return _WithIterationRecords(output, records) if records else output

    return wrapper


def time_dummy_batch(execute_dummy_batch: Callable) -> Callable:
    """Decorates `Worker.execute_dummy_batch` to time the dummy iteration.

    Returns the iterations that have completed by then.
    """

    @wraps(execute_dummy_batch)
    def wrapper(self) -> list[SchedulerIterationDetails] | None:
        timer = self.iteration_timer
        if timer is None:
            return execute_dummy_batch(self)
        timer.start(IterationDetails(), is_dummy=True)
        execute_dummy_batch(self)
        timer.finish()
        return timer.take_ready()

    return wrapper


def make_iteration_timer(vllm_config: VllmConfig, rank: int) -> IterationTimer | None:
    """Only the worker whose output the engine reads times iterations."""
    parallel_config = vllm_config.parallel_config
    output_rank = parallel_config.world_size - (
        parallel_config.tensor_parallel_size
        * parallel_config.prefill_context_parallel_size
    )
    if vllm_config.gpu_iteration_timing and rank == output_rank:
        return IterationTimer()
    return None
