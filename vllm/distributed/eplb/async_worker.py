# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Async EPLB: transfer experts in the background, one layer per step.

`AsyncEplbRunner` lives on the main thread. It submits one job at a time to a
daemon worker thread and applies a layer only after every EP rank finished the
same job. A job gets its inputs as arguments and returns a result or raises.
The inputs are shared references (model maps, expert weights and buffer, load
stats, communicator); the main thread changes them only between jobs.
"""

import queue
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import Future
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any, NoReturn

import torch
from torch.distributed import ProcessGroup

from vllm.distributed.parallel_state import get_ep_group, get_eplb_group
from vllm.logger import init_logger

from .eplb_communicator import EplbCommunicator
from .eplb_utils import device_stream
from .migration_scheduler import MigrationFlow, schedule_migration_batches_for_layers
from .policy import AbstractEplbPolicy, EplbStats, PhasedEplbStats
from .rebalance_execute import TransferMetadata, transfer_layer

if TYPE_CHECKING:
    from .eplb_state import EplbModelState

logger = init_logger(__name__)


class AsyncEplbError(RuntimeError):
    """Raised on every EP rank; caused by this rank's own error, if any."""

    def __init__(self, failed: torch.Tensor) -> None:
        self.ranks: list[int] = failed.nonzero().flatten().tolist()
        super().__init__(f"EP ranks {self.ranks} failed; see their logs for the cause")


class AsyncEplbExecutor:
    """Runs async EPLB jobs one at a time on a daemon thread.

    The thread is bound to one device and owns one side stream, which every
    job receives as its first argument. It is a daemon so that a job stuck in
    a transfer with a dead peer cannot block interpreter exit;
    `ThreadPoolExecutor` threads are joined at exit.
    """

    def __init__(self, device_index: int, rank: int) -> None:
        self._rank = rank
        self._jobs: queue.SimpleQueue[tuple[Future, str, Callable[..., Any]] | None] = (
            queue.SimpleQueue()
        )
        self.thread = threading.Thread(
            target=self._run, args=(device_index,), daemon=True
        )
        self.thread.start()

    def submit(self, name: str, fn: Callable[..., Any], **kwargs: Any) -> Future:
        """Queue `fn(stream, **kwargs)`; `name` is for the log if it raises.

        Jobs run in submission order, so a job sees every event recorded
        before it was submitted.
        """
        future: Future = Future()
        self._jobs.put((future, name, partial(fn, **kwargs)))
        return future

    def shutdown(self, timeout: float | None) -> None:
        """Stop after the running job, waiting for it up to `timeout`."""
        self._jobs.put(None)
        self.thread.join(timeout)
        if self.thread.is_alive():
            logger.warning(
                "Async EPLB worker did not stop within %s seconds; "
                "continuing shutdown while the worker is still running.",
                timeout,
            )

    def _run(self, device_index: int) -> None:
        stream: torch.Stream | None = None
        while (item := self._jobs.get()) is not None:
            future, name, job = item
            try:
                if stream is None:
                    torch.accelerator.set_device_index(device_index)
                    device = torch.accelerator.current_accelerator()
                    stream = torch.Stream(device=device)
                future.set_result(job(stream))
            except BaseException as exc:
                logger.exception(
                    "Async EPLB stopped in %s (EP rank %d)", name, self._rank
                )
                future.set_exception(exc)
            # Do not keep the finished job's inputs alive while waiting.
            del item, future, job


@dataclass(slots=True)
class AsyncEplbPlan:
    """Old and new placement of one model, on CPU."""

    old_physical_to_logical_map: torch.Tensor
    new_physical_to_logical_map: torch.Tensor
    migration_batches_by_layer: list[list[list[MigrationFlow]]] | None


@dataclass(slots=True)
class AsyncEplbLayerResult:
    """One layer transferred into the expert buffer."""

    plan: AsyncEplbPlan
    transfer_metadata: TransferMetadata


@dataclass(slots=True)
class NoRebalanceState:
    """No cycle; the job of a reset cycle may still be running."""


@dataclass(slots=True)
class ActiveRebalanceState:
    """The job of the first layer in `layers_pending` is submitted or finished."""

    # Layers not applied yet, with the load stats on each model's first layer.
    layers_pending: deque[tuple["EplbModelState", int, EplbStats | None]]
    job: Future = field(init=False)
    # The workers' vote on the previous layer's apply, until it is read.
    previous_apply_vote: Future | None = None
    start_time: float = 0.0


@dataclass(slots=True)
class FinalVotePendingState:
    """Every layer is applied; the vote on the last one is not read yet."""

    apply_vote: Future


@dataclass(slots=True)
class FailedRebalanceState:
    """The cycle failed on some rank; every call raises until a reset."""

    cause: BaseException


RunnerState = (
    NoRebalanceState
    | ActiveRebalanceState
    | FinalVotePendingState
    | FailedRebalanceState
)


class AsyncEplbRunner:
    """Main-thread driver of async EPLB cycles.

    A cycle is a list of layers to rearrange. `poll()` applies a layer and
    submits the next one once every EP rank finished the current job, so all
    ranks apply the same layer in the same step.
    """

    def __init__(
        self, device_index: int, policy: AbstractEplbPolicy, migration_batching: bool
    ) -> None:
        self._executor = AsyncEplbExecutor(device_index, get_ep_group().rank_in_group)
        self._policy = policy
        self._migration_batching = migration_batching
        self._state: RunnerState = NoRebalanceState()
        # Set by a reset; the jobs of the cycle then transfer nothing.
        self._stop = threading.Event()
        # A layer failed to apply on this rank, or the device failed right after
        # it, so the ranks' placements may differ. Never cleared.
        self.apply_error: Exception | None = None

    @property
    def layers_pending(self) -> bool:
        # Only the active state has layers to apply, and it never has none.
        return self._active is not None

    @property
    def _active(self) -> ActiveRebalanceState | None:
        state = self._state
        return state if isinstance(state, ActiveRebalanceState) else None

    def start(self, cycle: list[tuple["EplbModelState", EplbStats]]) -> None:
        """Start a cycle of the given models and their load stats. Every EP rank
        must call this in the same step.
        """
        self.raise_if_failed()
        assert isinstance(self._state, NoRebalanceState)
        self._stop = threading.Event()
        active = ActiveRebalanceState(
            deque(
                (model_state, layer_idx, None if layer_idx else stats)
                for model_state, stats in cycle
                for layer_idx in range(model_state.model.num_moe_layers)
            )
        )
        if not active.layers_pending:
            return
        error, main_stream_done = None, None
        try:
            main_stream_done = torch.Event()
            main_stream_done.record()
        except Exception as exc:
            error = exc
        self._submit_job(active, None, main_stream_done, error)
        self._state = active

    def raise_if_failed(self) -> None:
        """Raise on every rank if the cycle failed on any rank.

        Reads the vote on the last apply, waiting for it if needed. Called before
        every forward, so that none runs on placements that differ. The workers
        vote while this thread prepares the forward, so it normally does not wait.
        """
        match self._state:
            case FailedRebalanceState() as failed:
                self._raise(failed)
            case ActiveRebalanceState(previous_apply_vote=Future() as vote) as active:
                if (error := vote.exception()) is not None:
                    self._fail(error)
                active.previous_apply_vote = None
            case FinalVotePendingState(apply_vote=vote):
                if (error := vote.exception()) is not None:
                    self._fail(error)
                self._state = NoRebalanceState()

    def poll(self) -> None:
        """Apply the layer if every rank finished its job. Called by every EP
        rank once per step; raises on every rank if a job failed on any rank.
        """
        self.raise_if_failed()
        if (active := self._active) is not None and self._all_ranks_done(active):
            self._finish_layer(active)

    def reset(self) -> None:
        """Drop the cycle and clear the error, for fault recovery.

        Not collective and does not wait, so it is safe while the EP groups
        are broken. Every rank must call it between the same two steps. The
        submitted job still runs, so that no peer waits for it in a
        collective, but transfers nothing unless it already started its
        transfer; nothing reads its result. The next cycle's first job runs
        after it.
        """
        self._stop.set()
        self._state = NoRebalanceState()

    def drain(self) -> None:
        """Drop the cycle once every rank finished its submitted job, so that
        the workers no longer use the EP groups and the expert buffer. Applies
        nothing; a full rearrange is expected to follow.
        """
        self.raise_if_failed()
        if (active := self._active) is None:
            return
        model_state, layer_idx, _ = active.layers_pending[0]
        name, t0 = model_state.model_name, time.perf_counter()
        logger.info("Draining the async EPLB cycle at layer %d of %s", layer_idx, name)
        while not self._all_ranks_done(active):
            time.sleep(0.001)
        self._state = NoRebalanceState()
        logger.info("Drained the async EPLB cycle in %.2f s", time.perf_counter() - t0)

    def shutdown(self, timeout: float | None) -> None:
        """Stop the worker thread after its jobs; a reset stops them first."""
        self._executor.shutdown(timeout)

    def busy_ranks(self) -> tuple["EplbModelState", int, list[int]]:
        """The layer of the running job and the EP ranks still running it.
        Called by every EP rank in the same step, while a cycle is running.
        """
        active = self._active
        assert active is not None
        model_state, layer_idx, _ = active.layers_pending[0]
        ep_group = get_ep_group()
        busy = torch.zeros(ep_group.world_size, dtype=torch.int32, device="cpu")
        busy[ep_group.rank_in_group] = int(not active.job.done())
        ep_group.cpu_all_reduce_(busy)
        return model_state, layer_idx, busy.nonzero().flatten().tolist()

    def _finish_layer(self, active: ActiveRebalanceState) -> None:
        result: AsyncEplbLayerResult | None = active.job.result()
        # Every rank resets between the same two steps, so no job here was stopped.
        assert result is not None
        model_state, layer_idx, _ = active.layers_pending.popleft()
        error, main_stream_done = None, None
        try:
            main_stream_done = torch.Event()
            model_state._move_to_workspace(
                layer_idx,
                result.plan.new_physical_to_logical_map[layer_idx],
                result.transfer_metadata,
            )
            num_layers = model_state.model.num_moe_layers
            if layer_idx == num_layers - 1 and get_ep_group().rank_in_group == 0:
                logger.info(
                    "Async EPLB rearranged %d/%d layers of %s in %.2f s.",
                    num_layers,
                    num_layers,
                    model_state.model_name,
                    time.perf_counter() - active.start_time,
                )
            # expert_buffer is on the device and this layer's copy out of it is
            # only queued on the main stream. The next job's writes are not
            # ordered against that stream (e.g. NIXL RDMA reads are host-issued),
            # so that job first waits for this event.
            main_stream_done.record()
        except Exception as exc:
            error = self.apply_error = exc
        stop, cpu_group = self._stop, get_eplb_group().cpu_group
        apply_vote = active.previous_apply_vote = self._executor.submit(
            f"the apply of layer {layer_idx} of {model_state.model_name}",
            lambda stream: _any_rank_stopped(stop, cpu_group, error),
        )
        if active.layers_pending:
            self._submit_job(active, result.plan, main_stream_done, error)
        else:
            self._state = FinalVotePendingState(apply_vote)

    def _submit_job(
        self,
        active: ActiveRebalanceState,
        plan: AsyncEplbPlan | None,
        main_stream_done: torch.Event | None,
        error: Exception | None,
    ) -> None:
        """Submit the job of the next layer, after the vote on the last apply.

        `main_stream_done`, if given, must be recorded before this call: the
        job waits for it before it touches device memory. A rank that failed
        with `error` submits the job too, so that no peer waits for it.
        """
        model_state, layer_idx, stats = active.layers_pending[0]
        if stats is not None:
            # The job of a model's first layer computes the plan.
            plan = None
            active.start_time = time.perf_counter()
        # Bound now: FT recovery replaces the group's cpu_group in place.
        eplb_group = get_eplb_group()
        active.job = self._executor.submit(
            f"the transfer of layer {layer_idx} of {model_state.model_name}",
            transfer_layer_to_buffer,
            apply_vote=active.previous_apply_vote,
            plan=plan,
            policy=self._policy,
            eplb_stats=stats,
            physical_to_logical_map=model_state.physical_to_logical_map,
            migration_batching=self._migration_batching,
            layer_idx=layer_idx,
            model_name=model_state.model_name,
            expert_weights=model_state.model.expert_weights,
            expert_buffer=model_state.expert_buffer,
            communicator=model_state.communicator,
            ep_group=eplb_group.device_group,
            ep_cpu_group=eplb_group.cpu_group,
            stop=self._stop,
            main_stream_done=main_stream_done,
            error=error,
        )

    def _all_ranks_done(self, active: ActiveRebalanceState) -> bool:
        """All-reduce over the EP ranks; raises on every rank if a job failed on
        any rank.
        """
        done = active.job.done()
        error = active.job.exception() if done else None
        ep_group = get_ep_group()
        counts = torch.tensor(
            [error is not None, not done], dtype=torch.int32, device="cpu"
        )
        ep_group.cpu_all_reduce_(counts)
        num_failed, num_busy = counts.tolist()
        if num_failed:
            # One row per rank names the failed ranks; cpu_all_reduce_ only sums.
            failed = torch.zeros(ep_group.world_size, dtype=torch.int32, device="cpu")
            if isinstance(error, AsyncEplbError):
                # The ranks whose error made this job fail.
                failed[error.ranks] = 1
            elif error is not None:
                failed[ep_group.rank_in_group] = 1
            ep_group.cpu_all_reduce_(failed)
            if not isinstance(error, AsyncEplbError):
                cause, error = error, AsyncEplbError(failed)
                error.__cause__ = cause
            self._fail(error)
        return not num_busy

    def _fail(self, cause: BaseException) -> NoReturn:
        self._state = FailedRebalanceState(cause)
        self._raise(self._state)

    def _raise(self, failed: FailedRebalanceState) -> NoReturn:
        # A new exception each time, so that tracebacks do not pile up.
        raise RuntimeError(f"Async EPLB stopped: {failed.cause}") from failed.cause


def _plan(
    stream: torch.Stream | None,
    policy: AbstractEplbPolicy,
    eplb_stats: EplbStats,
    physical_to_logical_map: torch.Tensor,
    migration_batching: bool,
    num_local_experts: int,
) -> AsyncEplbPlan:
    # Snapshot the placement and the load window on CPU.
    with device_stream(stream):
        physical_to_logical_map_cpu = physical_to_logical_map.cpu()
        eplb_stats.global_expert_load_window = (
            eplb_stats.global_expert_load_window.cpu()
        )
        if isinstance(eplb_stats, PhasedEplbStats):
            eplb_stats.prefill_expert_load_window = (
                eplb_stats.prefill_expert_load_window.cpu()
            )
    new_physical_to_logical_map = policy.rebalance_experts(
        eplb_stats, physical_to_logical_map_cpu
    )
    assert new_physical_to_logical_map.device == torch.device("cpu")
    migration_batches_by_layer = None
    if migration_batching:
        # The placement snapshots stay fixed for this rebalance cycle.
        # Precompute all layer schedules once, but execute transfers one
        # layer at a time to preserve the migration lifecycle. This
        # profiling range therefore covers scheduling for every MoE layer.
        with torch.profiler.record_function("eplb: schedule migration batches"):
            migration_batches_by_layer = schedule_migration_batches_for_layers(
                num_local_experts,
                physical_to_logical_map_cpu.numpy(),
                new_physical_to_logical_map.numpy(),
            )
    return AsyncEplbPlan(
        physical_to_logical_map_cpu,
        new_physical_to_logical_map,
        migration_batches_by_layer,
    )


def _any_rank_stopped(
    stop: threading.Event,
    ep_cpu_group: ProcessGroup,
    error: Exception | None = None,
) -> bool:
    """Vote among the workers; raises on every rank if any has an `error`."""
    # A job dropped by a reset joins this all-reduce only while its group is
    # current; the peers' jobs return here too once the group is replaced.
    if stop.is_set() and ep_cpu_group is not get_eplb_group().cpu_group:
        return True
    flags = torch.zeros(ep_cpu_group.size(), 2, dtype=torch.int32, device="cpu")
    flags[ep_cpu_group.rank(), 0] = int(stop.is_set())
    flags[ep_cpu_group.rank(), 1] = int(error is not None)
    torch.distributed.all_reduce(flags, group=ep_cpu_group)
    stopped, failed = flags.T
    if stopped.any():
        return True
    if failed.any():
        raise AsyncEplbError(failed) from error
    return False


def transfer_layer_to_buffer(
    stream: torch.Stream | None,
    *,
    plan: AsyncEplbPlan | None,
    policy: AbstractEplbPolicy,
    eplb_stats: EplbStats | None,
    physical_to_logical_map: torch.Tensor,
    migration_batching: bool,
    layer_idx: int,
    model_name: str,
    expert_weights: Sequence[Sequence[torch.Tensor]],
    expert_buffer: Sequence[torch.Tensor],
    communicator: EplbCommunicator | None,
    ep_group: ProcessGroup,
    ep_cpu_group: ProcessGroup,
    stop: threading.Event,
    main_stream_done: torch.Event | None,
    error: Exception | None,
    apply_vote: Future | None = None,
) -> AsyncEplbLayerResult | None:
    """Fetch the new experts of one layer into `expert_buffer`.

    Waits for `main_stream_done` before it touches device memory. The job of a
    model's first layer gets no `plan` and computes it from `eplb_stats` first.
    Returns None without transferring if `stop` is set on any rank; raises on
    every rank if any has an `error`, even one from before this job.
    """
    # The vote has run before this job. If it failed, the main thread raises and
    # never reads this job.
    if apply_vote is not None and apply_vote.exception():
        return None
    stopped = apply_vote is not None and apply_vote.result()
    layer_weights: Sequence[torch.Tensor] = ()
    if error is None and not stopped:
        try:
            assert communicator is not None and main_stream_done is not None
            layer_weights = expert_weights[layer_idx]
            communicator.set_stream(stream)
            main_stream_done.synchronize()
            if plan is None and not stop.is_set():
                assert eplb_stats is not None
                plan = _plan(
                    stream,
                    policy,
                    eplb_stats,
                    physical_to_logical_map,
                    migration_batching,
                    layer_weights[0].shape[0],
                )
        except Exception as exc:
            error = exc

    # No rank starts a transfer before every rank's worker has a plan and is
    # not stopped, so no peer is left waiting in the transfer.
    if stopped or _any_rank_stopped(stop, ep_cpu_group, error):
        logger.info(
            "Async EPLB dropped the transfer of layer %d of %s after a reset or "
            "shutdown (EP rank %d)",
            layer_idx,
            model_name,
            ep_cpu_group.rank(),
        )
        return None
    assert plan is not None and communicator is not None

    migration_batches_by_layer = plan.migration_batches_by_layer
    transfer_metadata = transfer_layer(
        old_layer_indices=plan.old_physical_to_logical_map[layer_idx],
        new_layer_indices=plan.new_physical_to_logical_map[layer_idx],
        expert_weights=layer_weights,
        expert_weights_buffer=expert_buffer,
        communicator=communicator,
        ep_group=ep_group,
        stream=stream,
        layer_idx=layer_idx,
        enable_migration_batching=migration_batching,
        migration_batches=(
            # This is only the current layer's schedule; it does not
            # combine transfers from different layers.
            migration_batches_by_layer[layer_idx]
            if migration_batches_by_layer is not None
            else None
        ),
    )

    # Wait until all writes to expert_buffer have finished before making the
    # result visible to the main thread.
    if stream is not None:
        stream.synchronize()
    return AsyncEplbLayerResult(plan, transfer_metadata)
