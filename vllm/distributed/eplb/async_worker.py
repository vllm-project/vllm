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
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, NoReturn

import torch
from torch.distributed import ProcessGroup

from vllm.distributed.parallel_state import get_ep_group, get_eplb_group
from vllm.logger import init_logger

from .eplb_communicator import EplbCommunicator
from .eplb_utils import device_stream
from .migration_scheduler import MigrationFlow, schedule_migration_batches_for_layers
from .policy import AbstractEplbPolicy, EplbStats
from .policy_process import EplbPolicyProcess
from .rebalance_execute import (
    AsyncEplbLayerResult,
    TransferMetadata,
    transfer_layer,
)

if TYPE_CHECKING:
    from .eplb_state import EplbModelState

logger = init_logger(__name__)

AsyncEplbJob = Callable[[torch.Stream], Any]
ApplyLayerFn = Callable[["EplbModelState", int, torch.Tensor, TransferMetadata], None]
EplbPlanner = AbstractEplbPolicy | EplbPolicyProcess


class AsyncEplbExecutor:
    """Runs async EPLB jobs one at a time on a daemon thread.

    The thread is bound to one device and owns one side stream, which every
    job receives as its first argument. It is a daemon so that a job stuck in
    a transfer with a dead peer cannot block interpreter exit;
    `ThreadPoolExecutor` threads are joined at exit.
    """

    def __init__(self, device_index: int, rank: int) -> None:
        self._rank = rank
        self._jobs: queue.SimpleQueue[tuple[Future, AsyncEplbJob] | None] = (
            queue.SimpleQueue()
        )
        self.thread = threading.Thread(
            target=self._run, args=(device_index,), daemon=True
        )
        self.thread.start()

    def submit(self, job: AsyncEplbJob) -> Future:
        future: Future = Future()
        self._jobs.put((future, job))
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
            future, job = item
            try:
                if stream is None:
                    torch.accelerator.set_device_index(device_index)
                    device = torch.accelerator.current_accelerator()
                    stream = torch.Stream(device=device)
                future.set_result(job(stream))
            except BaseException as exc:
                logger.exception("Async EPLB job failed (Rank %d)", self._rank)
                future.set_exception(exc)
            # Do not keep the finished job's inputs alive while waiting.
            del item, future, job


@dataclass
class AsyncEplbPlan:
    """Old and new placement of one model, on CPU."""

    old_physical_to_logical_map: torch.Tensor
    new_physical_to_logical_map: torch.Tensor
    migration_batches_by_layer: list[list[list[MigrationFlow]]] | None


class AsyncEplbRunner:
    """Main-thread driver of async EPLB cycles.

    A cycle is a list of layers to rearrange. `poll()` applies a layer and
    submits the next one once every EP rank finished the current job, so all
    ranks apply the same layer in the same step.
    """

    def __init__(
        self,
        device_index: int,
        apply_layer: ApplyLayerFn,
        policy: EplbPlanner,
        migration_batching: bool,
    ) -> None:
        self._executor = AsyncEplbExecutor(device_index, get_ep_group().rank_in_group)
        self._apply_layer = apply_layer
        self._policy = policy
        self._migration_batching = migration_batching
        # Layers of the running cycle that are not applied yet. The job of
        # the first one is running or finished.
        self._layers_left: deque[tuple[EplbModelState, int]] = deque()
        # The job of the first layer in `_layers_left`. A job dropped by a reset
        # is never read again.
        self._job: Future | None = None
        # The workers' vote on the last apply, until this thread read it. Not set
        # by start(): that vote may queue behind a job dropped by a reset.
        self._apply_vote: Future | None = None
        self._error: BaseException | None = None
        # A layer failed to apply on this rank, or the device failed right after
        # it, so the ranks' placements may differ. Never cleared.
        self.apply_error: Exception | None = None
        # Set by a reset; the jobs of the cycle then transfer nothing.
        self._stop = threading.Event()
        self._start_time = 0.0

    @property
    def cycle_running(self) -> bool:
        return bool(self._layers_left)

    def start(self, model_states: list["EplbModelState"]) -> None:
        """Start a cycle. Every EP rank must call this in the same step."""
        self.check_apply()
        assert not self.cycle_running
        self._stop = threading.Event()
        self._layers_left.extend(
            (model_state, layer_idx)
            for model_state in model_states
            for layer_idx in range(model_state.model.num_moe_layers)
        )
        error, main_stream_done = None, None
        try:
            main_stream_done = torch.Event()
            main_stream_done.record()
        except Exception as exc:
            error = exc
        self._submit_next(None, main_stream_done, error)

    def check_apply(self) -> None:
        """Raise on every rank if the last layer failed to apply on any rank.

        Called before every forward, so that none runs on placements that
        differ. The workers vote right after the apply, while this thread
        prepares the forward, so it normally does not wait here.
        """
        if self._error is not None:
            raise self._error
        if self._apply_vote is not None:
            error = self._apply_vote.exception()
            self._apply_vote = None
            if error is not None:
                self._fail(error)

    def poll(self) -> None:
        """Advance the cycle if every rank finished its job. Called by every EP
        rank once per step; raises on every rank if a job failed on any rank.
        """
        self.check_apply()
        if not self._layers_left:
            return
        num_waiting_models = len({id(m) for m, _ in self._layers_left}) - 1
        if self._all_ranks_done():
            self._finish_layer(apply=True)
        # step() has always done one all-reduce per model that is still being
        # rebalanced. Keep that count, although a model whose first job is not
        # submitted yet is busy on every rank.
        for _ in range(num_waiting_models):
            self._count_busy_ranks(None, busy=True)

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
        self._layers_left.clear()
        self._job = None
        self._apply_vote = None
        self._error = None

    def drain(self) -> None:
        """Run the cycle's remaining transfers in lockstep and apply none of
        them; a full rearrange is expected to follow.
        """
        self.check_apply()
        while self._layers_left:
            model_state = self._layers_left[0][0]
            logger.info(
                "Draining async EPLB worker for model %s", model_state.model_name
            )
            while self._layers_left and self._layers_left[0][0] is model_state:
                if self._all_ranks_done():
                    self._finish_layer(apply=False)
                else:
                    time.sleep(0.001)
            logger.info(
                "Async EPLB worker drained for model %s", model_state.model_name
            )
        # The caller may use the workers' process group next.
        self.check_apply()

    def shutdown(self, timeout: float | None) -> None:
        """Drop the cycle and stop the worker thread."""
        self.reset()
        self._executor.shutdown(timeout)

    def busy_ranks(self) -> tuple["EplbModelState", int, list[int]]:
        """The layer of the running job and the EP ranks still running it.
        Called by every EP rank in the same step, while a cycle is running.
        """
        assert self._job is not None
        model_state, layer_idx = self._layers_left[0]
        ep_group = get_ep_group()
        busy = torch.zeros(ep_group.world_size, dtype=torch.int32)
        busy[ep_group.rank_in_group] = int(not self._job.done())
        ep_group.cpu_all_reduce_(busy)
        return model_state, layer_idx, busy.nonzero().flatten().tolist()

    def _finish_layer(self, apply: bool) -> None:
        assert self._job is not None
        result: AsyncEplbLayerResult | None = self._job.result()
        # Every rank resets between the same two steps, so no job here was stopped.
        assert result is not None
        model_state, layer_idx = self._layers_left.popleft()
        error, main_stream_done = None, None
        try:
            main_stream_done = torch.Event()
            if apply:
                self._apply_layer(
                    model_state,
                    layer_idx,
                    result.new_physical_to_logical_map,
                    result.transfer_metadata,
                )
            num_layers = model_state.model.num_moe_layers
            if layer_idx == num_layers - 1 and get_ep_group().rank_in_group == 0:
                logger.info(
                    "Async EPLB rearranged %d/%d layers of %s in %.2f s.",
                    num_layers,
                    num_layers,
                    model_state.model_name,
                    time.perf_counter() - self._start_time,
                )
            # expert_buffer is on the device and this layer's copy out of it is
            # only queued on the main stream. The next job's writes are not
            # ordered against that stream (e.g. NIXL RDMA reads are host-issued),
            # so that job first waits for this event.
            main_stream_done.record()
        except Exception as exc:
            error = exc
            if apply:
                self.apply_error = exc
        self._apply_vote = self._submit_next(result.plan, main_stream_done, error)

    def _submit_next(
        self,
        plan: AsyncEplbPlan | None,
        main_stream_done: torch.Event | None,
        error: Exception | None,
    ) -> Future:
        """Submit and return the vote on the last apply, then submit the job of
        the next layer, if any. A rank that failed with `error` submits both too,
        so that no peer waits for it.
        """
        stop, eplb_group = self._stop, get_eplb_group()
        # Bound now: FT recovery replaces the group's cpu_group in place.
        cpu_group = eplb_group.cpu_group
        apply_vote = self._executor.submit(
            lambda stream: _any_rank_stopped(stop, cpu_group, error)
        )
        if not self._layers_left:
            self._job = None
            return apply_vote
        model_state, layer_idx = self._layers_left[0]
        if layer_idx == 0:
            # The job of a model's first layer computes the plan.
            plan = None
            self._start_time = time.perf_counter()
        assert model_state.eplb_stats is not None
        assert model_state.communicator is not None
        transfer = partial(
            transfer_layer_to_buffer,
            plan=plan,
            policy=self._policy,
            eplb_stats=model_state.eplb_stats,
            physical_to_logical_map=model_state.physical_to_logical_map,
            migration_batching=self._migration_batching,
            layer_idx=layer_idx,
            expert_weights=model_state.model.expert_weights[layer_idx],
            expert_buffer=model_state.expert_buffer,
            communicator=model_state.communicator,
            ep_group=eplb_group.device_group,
            ep_cpu_group=cpu_group,
            stop=stop,
        )

        def job(stream: torch.Stream) -> AsyncEplbLayerResult | None:
            # The vote has run before this job; if it failed, so does the job.
            # It fails whenever main_stream_done is None.
            if apply_vote.result():
                return None
            assert main_stream_done is not None
            return transfer(stream, main_stream_done=main_stream_done)

        self._job = self._executor.submit(job)
        return apply_vote

    def _all_ranks_done(self) -> bool:
        assert self._job is not None
        done = self._job.done()
        error = self._job.exception() if done else None
        return self._count_busy_ranks(error, busy=not done) == 0

    def _fail(self, cause: BaseException | None) -> NoReturn:
        self._error = RuntimeError(
            "Async EPLB worker failed on at least one rank; see the worker logs."
        )
        self._error.__cause__ = cause
        self._layers_left.clear()
        raise self._error

    def _count_busy_ranks(self, error: BaseException | None, busy: bool) -> int:
        """All-reduce over the EP ranks; raises on every rank if any has an
        `error`.
        """
        flags = torch.tensor(
            (int(error is not None), int(busy)), dtype=torch.int32, device="cpu"
        )
        # cpu_all_reduce_ only sums, so count failed and busy ranks.
        get_ep_group().cpu_all_reduce_(flags)
        num_failed, num_busy = flags.tolist()
        if num_failed:
            self._fail(error)
        return num_busy


def run_rebalance_experts(
    policy: EplbPlanner,
    eplb_stats: EplbStats,
    physical_to_logical_map_cpu: torch.Tensor,
    stream: torch.Stream | None,
) -> torch.Tensor:
    # Move the global expert load window to CPU for computation.
    with device_stream(stream):
        eplb_stats.global_expert_load_window = (
            eplb_stats.global_expert_load_window.cpu()
        )
    # Compute new expert mappings for the model
    new_physical_to_logical_map = policy.rebalance_experts(
        eplb_stats,
        physical_to_logical_map_cpu,
    )
    assert new_physical_to_logical_map.device == torch.device("cpu")

    return new_physical_to_logical_map


def _plan(
    stream: torch.Stream | None,
    policy: EplbPlanner,
    eplb_stats: EplbStats,
    physical_to_logical_map: torch.Tensor,
    migration_batching: bool,
    num_local_experts: int,
) -> AsyncEplbPlan:
    # Snapshot the physical_to_logical_map and copy it to CPU
    with device_stream(stream):
        physical_to_logical_map_cpu = physical_to_logical_map.cpu()
    new_physical_to_logical_map = run_rebalance_experts(
        policy, eplb_stats, physical_to_logical_map_cpu, stream
    )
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
    flags = torch.tensor(
        (int(stop.is_set()), int(error is not None)),
        dtype=torch.int32,
        device="cpu",
    )
    torch.distributed.all_reduce(flags, group=ep_cpu_group)
    num_stopped, num_failed = flags.tolist()
    if num_stopped:
        return True
    if error is not None:
        raise error
    if num_failed:
        raise RuntimeError("Async EPLB failed on another rank before the transfer")
    return False


def transfer_layer_to_buffer(
    stream: torch.Stream | None,
    *,
    plan: AsyncEplbPlan | None,
    policy: EplbPlanner,
    eplb_stats: EplbStats,
    physical_to_logical_map: torch.Tensor,
    migration_batching: bool,
    layer_idx: int,
    expert_weights: Sequence[torch.Tensor],
    expert_buffer: Sequence[torch.Tensor],
    communicator: EplbCommunicator,
    ep_group: ProcessGroup,
    ep_cpu_group: ProcessGroup,
    stop: threading.Event,
    main_stream_done: torch.Event,
) -> AsyncEplbLayerResult | None:
    """Fetch the new experts of one layer into `expert_buffer`.

    Waits for `main_stream_done` before it touches device memory. The job of a
    model's first layer gets no `plan` and computes it first.
    Returns None without transferring if `stop` is set on any rank.
    """
    # Set the async worker's CUDA stream on the communicator
    communicator.set_stream(stream)

    error = None
    try:
        main_stream_done.synchronize()
        if plan is None and not stop.is_set():
            plan = _plan(
                stream,
                policy,
                eplb_stats,
                physical_to_logical_map,
                migration_batching,
                expert_weights[0].shape[0],
            )
    except Exception as exc:
        error = exc

    # No rank starts a transfer before every rank's worker has a plan and is
    # not stopped, so no peer is left waiting in the transfer.
    if _any_rank_stopped(stop, ep_cpu_group, error):
        return None
    assert plan is not None

    migration_batches_by_layer = plan.migration_batches_by_layer
    transfer_metadata = transfer_layer(
        old_layer_indices=plan.old_physical_to_logical_map[layer_idx],
        new_layer_indices=plan.new_physical_to_logical_map[layer_idx],
        expert_weights=expert_weights,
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
    return AsyncEplbLayerResult(
        layer_idx=layer_idx,
        new_physical_to_logical_map=plan.new_physical_to_logical_map[layer_idx],
        transfer_metadata=transfer_metadata,
        plan=plan,
    )
