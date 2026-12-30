# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Generator
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, field

from vllm.logger import init_logger
from vllm.v1.kv_offload.base import (
    OffloadingEvent,
    OffloadingManager,
    ScheduleEndContext,
    StepEndContext,
    StepResult,
)
from vllm.v1.kv_offload.stats import OffloadingStats

logger = init_logger(__name__)


@dataclass(slots=True)
class _ManagerResults:
    """Manager results that take_events() and take_stats() have not handed out."""

    # The latest of StepResult.pending and on_schedule_end()'s answer. True
    # until the first one, so the engine steps once to ask the manager.
    pending: bool = True
    events: list[OffloadingEvent] = field(default_factory=list)
    stats: OffloadingStats | None = None
    # Whether the cached events / stats need a new StepResult: before the first
    # one, after take_events() / take_stats() consumes them, or after a
    # schedule() runs so what is cached predates it.
    events_stale: bool = True
    stats_stale: bool = True

    def add(self, result: StepResult) -> None:
        self.pending = result.pending
        self.events.extend(result.events)
        if result.stats is not None:
            if self.stats is None:
                self.stats = result.stats
            else:
                self.stats.aggregate(result.stats)
        self.events_stale = False
        self.stats_stale = False

    def take_events(self) -> list[OffloadingEvent]:
        events, self.events = self.events, []
        self.events_stale = True
        return events

    def take_stats(self) -> OffloadingStats | None:
        stats, self.stats = self.stats, None
        self.stats_stale = True
        return stats


class ManagerSession:
    """Holds the manager's exclusion and the results it reported that were not
    handed out yet: the pending flag, events and stats.

    The manager is entered from the scheduler thread and, for managers that
    run one, from a tier-poll thread. Manager methods never take their
    own lock, so the exclusion boundary lives here. manager.lock may be a
    no-op for a manager that needs no exclusion; it is entered regardless.
    Only the scheduler thread uses a session, so its own state needs no lock.

    schedule() holds one region for the whole step: opened by the first
    manager-touching hook and closed at the end of build_connector_meta.
    That span is required, not tidiness -- get_num_new_matched_tokens
    establishes lookup() HITs that update_state_after_alloc later pins with
    prepare_load(), and prepare_store() evicts after both. Releasing between
    them would let another thread evict a block the step already treated as
    present.

    Hooks outside schedule() use a short region instead, so the manager is
    free while the engine runs the model.

    The step region outlives any single call, so it cannot be a with-block;
    an ExitStack carries the entered lock from open to close instead.
    """

    def __init__(self, manager: OffloadingManager) -> None:
        self.manager = manager
        self._results = _ManagerResults()
        self._step_region: ExitStack | None = None

    def open_step(self) -> None:
        """Open the step-scoped region. Idempotent within a step."""
        if self._step_region is not None:
            return
        region = ExitStack()
        region.enter_context(self.manager.lock)
        self._step_region = region

    def close_step(self) -> None:
        """Close the step-scoped region, letting other threads in."""
        region = self._step_region
        if region is None:
            return
        self._step_region = None
        region.close()

    @contextmanager
    def outside_step(self) -> Generator[None]:
        """Hold the manager for the duration of one hook outside schedule().

        None of these hooks can legitimately run inside the step-scoped region:
        on_new_request comes from add_request, the rest from output processing
        or a client RPC. So finding the region open here means a
        previous schedule() raised between open_step() and the close in
        build_connector_meta. Recover instead of deadlocking.
        """
        if self._step_region is not None:
            logger.error(
                "Offloading manager lock was left held by a previous "
                "schedule(); releasing it before continuing."
            )
            self.close_step()
        with self.manager.lock:
            yield

    @contextmanager
    def in_step_or_alone(self) -> Generator[None]:
        """Reuse an open step region, else hold the manager for this call."""
        in_step = self._step_region is not None
        with nullcontext() if in_step else self.manager.lock:
            yield

    @property
    def pending(self) -> bool:
        return self._results.pending

    def on_schedule_end(self, context: ScheduleEndContext) -> None:
        """Call and record the manager's schedule-end answer; caller holds it."""
        self._results.pending = self.manager.on_schedule_end(context)
        # A result reported before this schedule() predates it, so the step's
        # first reader asks again unless update_connector_output() reports.
        self._results.events_stale = True
        self._results.stats_stale = True

    def on_step_end(self, context: StepEndContext) -> None:
        """Call and record the manager's step-end result; caller holds it."""
        self._results.add(self.manager.on_step_end(context))

    def _poll(self) -> None:
        """Get a StepResult when the cached view is stale (e.g. the step
        reported no transfers, or its result was already consumed)."""
        with self.outside_step():
            self.on_step_end(StepEndContext())

    def take_events(self) -> list[OffloadingEvent]:
        if self._results.events_stale:
            self._poll()
        return self._results.take_events()

    def take_stats(self) -> OffloadingStats | None:
        if self._results.stats_stale:
            self._poll()
        return self._results.take_stats()
