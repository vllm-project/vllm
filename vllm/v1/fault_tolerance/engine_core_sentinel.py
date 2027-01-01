# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""EngineCoreSentinel and fault_tolerant_wrapper for the engine core."""

import threading
import time
import traceback
from collections.abc import Callable
from datetime import timedelta
from typing import TYPE_CHECKING, cast

import msgspec
import torch
import torch.distributed as dist
from torch.distributed import PrefixStore, TCPStore
from torch.distributed.distributed_c10d import Backend, _get_default_timeout

from vllm.distributed import stateless_destroy_torch_distributed_process_group
from vllm.distributed.utils import (
    create_tcp_store,
    enter_steady_state,
    init_gloo_process_group,
    set_gloo_backend_timeout,
)
from vllm.logger import init_logger
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import (
    FT_STATUS_CALL_ID,
    EngineCoreOutputs,
    EngineCoreRequestType,
    EngineStatusType,
    UtilityOutput,
)
from vllm.v1.executor.abstract import WorkerRPCError
from vllm.v1.fault_tolerance.utils import (
    ALLOWED_FT_INSTRUCTIONS,
    FaultToleranceRequest,
    FaultToleranceResult,
)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import RequestStatus
from vllm.v1.serial_utils import UtilityResult, run_method

if TYPE_CHECKING:
    from vllm.v1.engine.core import DPEngineCoreProc, EngineCoreProc

logger = init_logger(__name__)

FT_UTILITY_METHOD = "handle_fault_tolerance"

# How long an engine waits for the other alive engines to check in for the
# same recovery round. This covers orchestrator dispatch skew (the
# apply POSTs are fired concurrently),.
_ROUND_CHECKIN_TIMEOUT_SEC = 10

_MAX_FAULT_INFO_MSG_LEN = 256
_MAX_FAULT_TRACEBACK_LEN = 16384


def _utf8_exception_message(exc: Exception) -> str:
    return str(exc).encode(errors="backslashreplace").decode()


def _format_fault_info(exc: Exception) -> str:
    """Return a concise single-line summary '<ExcType>: <first-line msg>'."""
    exc_type = type(exc).__name__
    raw_msg = _utf8_exception_message(exc).strip()
    if not raw_msg:
        return exc_type
    first_line = next(
        (line.strip() for line in raw_msg.splitlines() if line.strip()), ""
    )
    if not first_line:
        return exc_type
    if len(first_line) > _MAX_FAULT_INFO_MSG_LEN:
        first_line = first_line[: _MAX_FAULT_INFO_MSG_LEN - 3] + "..."
    return f"{exc_type}: {first_line}"


def _format_fault_traceback(exc: Exception) -> str:
    """Format the engine and worker tracebacks for the fault status API."""
    tb = "".join(traceback.format_exception(exc))
    # If one worker fails and another times out, the timeout's __cause__
    # contains the error reported by the first worker.
    error = exc.__cause__ if isinstance(exc, TimeoutError) else exc
    if isinstance(error, WorkerRPCError):
        # The worker stack shows where the error originated. Keep it visible
        # even if the engine stack gets truncated.
        tb = "\n".join([*error.worker_tracebacks, tb])

    encoded = tb.encode(errors="backslashreplace")
    if len(encoded) > _MAX_FAULT_TRACEBACK_LEN:
        marker = b"\n... [truncated]"
        encoded = encoded[: _MAX_FAULT_TRACEBACK_LEN - len(marker)] + marker
    # Drop any incomplete UTF-8 character at the cutoff.
    return encoded.decode(errors="ignore")


class FaultTolerancePause(Exception):
    """Controller-requested pause for fault recovery."""


class EngineCoreSentinel:
    """Manages fault tolerance state for a single engine core."""

    def __init__(self, engine: "EngineCoreProc", parallel_config):
        self.engine = engine
        self.engine_index = engine.engine_index
        self.parallel_config = parallel_config
        ft_config = parallel_config.fault_tolerance_config
        self.engine_recovery_timeout_sec = ft_config.engine_recovery_timeout_sec

        self.resumed = threading.Event()
        self.resumed.set()
        self._status_lock = threading.Lock()
        self.status_type = EngineStatusType.HEALTHY
        self.fault_info: str | None = None
        self.fault_traceback: str | None = None
        self.pause_requested = False
        self._initial_dp_size = parallel_config.data_parallel_size
        self._dead_dp_ranks: set[int] = set()
        self._recovery_store: TCPStore | None = None
        self._install_executor_failure_callback()

    @property
    def coordinator_disabled(self) -> bool:
        """True once any scale_down has committed dead ranks. The DP wave
        wake-up path depends on the DP coordinator, which has no failover;
        after a scale_down the engine never idle-pauses and keeps stepping
        dummy batches instead."""
        return bool(self._dead_dp_ranks)

    def activate_cpu_group_timeouts(self) -> None:
        """Give startup-created gloo groups the configured cpu timeout."""
        enter_steady_state()
        timeout_seconds = self.parallel_config.cpu_distributed_timeout_seconds
        if timeout_seconds is None:
            return
        if self._initial_dp_size > 1:
            set_gloo_backend_timeout(
                cast("DPEngineCoreProc", self.engine).dp_group,
                timedelta(seconds=timeout_seconds),
            )
        self.engine.model_executor.collective_rpc(
            "handle_ft_command",
            args=(
                FaultToleranceRequest(
                    instruction="activate_cpu_group_timeouts", params={}
                ),
            ),
        )

    def handle_command(self, client_idx: int, call_id: int, ft_args: dict):
        """Dispatch an FT command by instruction name."""
        ft_request = FaultToleranceRequest(**ft_args)
        context = (
            f"[FT] request_id={ft_request.request_id} "
            f"instruction={ft_request.instruction}"
        )
        start_time = time.monotonic()
        logger.info("%s started", context)
        logged_exc = False
        if ft_request.instruction not in ALLOWED_FT_INSTRUCTIONS:
            result = FaultToleranceResult(
                request_id=ft_request.request_id,
                success=False,
                reason=f"Rejecting unknown instruction '{ft_request.instruction}' "
                f"on engine {self.engine_index}",
            )
        elif ft_request.instruction == "pause":
            result = self.pause(ft_request)
        elif self.status_type != EngineStatusType.UNHEALTHY:
            result = FaultToleranceResult(
                request_id=ft_request.request_id,
                success=False,
                reason=f"Rejecting {ft_request.instruction} on engine "
                f"{self.engine_index}: status is {self.status_type.name}",
            )
        else:
            try:
                result = run_method(self, ft_request.instruction, (ft_request,), {})
            except Exception as e:
                logger.exception("%s failed", context)
                logged_exc = True
                result = FaultToleranceResult(
                    request_id=ft_request.request_id,
                    success=False,
                    reason=_utf8_exception_message(e) or type(e).__name__,
                )

        if result.success:
            if ft_request.instruction == "pause":
                logger.info("%s accepted", context)
            else:
                logger.info(
                    "%s completed; elapsed=%.3fs",
                    context,
                    time.monotonic() - start_time,
                )
        elif not logged_exc:
            logger.warning("%s failed: %s", context, result.reason)

        uo = UtilityOutput(call_id)
        uo.result = UtilityResult(msgspec.structs.asdict(result))
        self.engine.output_queue.put_nowait(
            (client_idx, EngineCoreOutputs(utility_output=uo))
        )

    def on_fault(self, exc: Exception):
        """Called by the wrapper when the busy loop raises an exception."""
        self.resumed.clear()
        if isinstance(exc, FaultTolerancePause):
            logger.info("[FT] Busy loop paused; waiting for recovery")
        else:
            logger.warning("[FT] Busy loop failed; waiting for recovery", exc_info=exc)

        engine = self.engine
        scheduler = cast(Scheduler, engine.scheduler)
        ft_config = self.parallel_config.fault_tolerance_config
        # Evict the KV blocks that the failed step may have partially written.
        self._clear_contaminated_blocks()

        if ft_config.request_failure_policy == "recompute":
            timestamp = time.monotonic()
            while scheduler.running:
                request = scheduler.running.pop()
                scheduler._preempt_request(request, timestamp)
            # Clear abandoned outputs: already-preempted requests also wait
            # for stale outputs that recovery discards.
            for request in scheduler.requests.values():
                request.num_in_flight_tokens = 0
                request.num_stale_output_tokens = 0
        else:
            aborted = scheduler.finish_requests(None, RequestStatus.FINISHED_ABORTED)
            engine._send_abort_outputs(aborted)

        with self._status_lock:
            if self.status_type == EngineStatusType.DEAD or getattr(
                engine.model_executor, "is_failed", False
            ):
                self.status_type = EngineStatusType.DEAD
            else:
                # Push DIAGNOSING first. Commands are rejected until UNHEALTHY.
                self.status_type = EngineStatusType.DIAGNOSING
                self._push_status()
        mask = None
        if self.status_type == EngineStatusType.DIAGNOSING and not isinstance(
            exc, FaultTolerancePause
        ):
            try:
                mask = self._query_mask()
            except Exception:
                logger.warning("[FT] Failed to query EP mask", exc_info=True)
                mask = None
        with self._status_lock:
            # on_executor_failed may have set DEAD concurrently.
            if self.status_type == EngineStatusType.DIAGNOSING:
                self.status_type = EngineStatusType.UNHEALTHY
            self.pause_requested = False
            self.fault_info = _format_fault_info(exc)
            self.fault_traceback = _format_fault_traceback(exc)
            logger.info(
                "[FT] status -> %s; EP mask=%s",
                self.status_type.name,
                mask,
            )
            self._push_status(mask)

    def _drain_batch_queue(self) -> None:
        """Drain the batch queue, feeding leftover kv_connector_outputs to
        the scheduler via update_from_output() with an empty SchedulerOutput.
        """
        engine = self.engine
        if engine.batch_queue is None:
            return
        scheduler = cast(Scheduler, engine.scheduler)

        while engine.batch_queue:
            future, _, _ = engine.batch_queue.pop()
            try:
                model_output = future.result()
            except Exception as e:
                # Safe to drop: the KV output was already salvaged by the
                # executor.
                logger.warning(
                    "[FT] Dropping exception from batch queue during fault "
                    "handling: %s",
                    e,
                )
                continue
            kv_connector_output = (
                model_output.kv_connector_output if model_output is not None else None
            )
            if kv_connector_output is None or kv_connector_output.is_empty():
                continue
            scheduler.update_from_output(
                SchedulerOutput.make_empty(),
                ModelRunnerOutput.with_kv_conn_output_only(kv_connector_output),
            )
        engine.batch_queue.clear()
        # Its sampling is never requested, and while set no step is scheduled.
        engine.deferred_step = None

    def _clear_contaminated_blocks(self) -> None:
        """Evict KV blocks possibly contaminated by the failed step."""
        scheduler = cast(Scheduler, self.engine.scheduler)
        kv_cache_manager = scheduler.kv_cache_manager
        dirty_block_ids: set[int] = set()

        for request in scheduler.running:
            num_written = request.num_in_flight_tokens
            if num_written <= 0:
                continue
            start = max(request.num_computed_tokens - num_written, 0)
            end = request.num_computed_tokens - 1

            for block_ids, block_size in zip(
                kv_cache_manager.get_block_ids(request.request_id),
                kv_cache_manager.group_block_sizes,
                strict=True,
            ):
                if not block_ids:
                    continue
                blk_start = start // block_size
                blk_end = end // block_size
                dirty_block_ids.update(
                    bid
                    for bid in block_ids[blk_start : blk_end + 1]
                    if bid != NULL_BLOCK_ID
                )

        if dirty_block_ids:
            kv_cache_manager.evict_blocks(dirty_block_ids)

    def _install_executor_failure_callback(self) -> None:
        """Report executor failure to the sentinel as well.

        The busy loop cannot consume EXECUTOR_FAILED while it waits for
        recovery, so the sentinel must observe the failure directly.
        """
        executor = self.engine.model_executor
        upstream_callback = getattr(executor, "failure_callback", None)
        if upstream_callback is None:
            return

        def callback() -> None:
            upstream_callback()
            self.on_executor_failed()

        executor.register_failure_callback(callback)

    def on_executor_failed(self):
        """Notify the client about the executor failure"""
        with self._status_lock:
            if self.status_type != EngineStatusType.HEALTHY:
                self.status_type = EngineStatusType.DEAD
                self._push_status()

    def _push_status(self, mask: list[int] | None = None):
        """Push current health to the client so it can refresh its cache."""
        payload = {"id": self.engine_index, "status": self.status_type.name.lower()}
        if self.status_type in (EngineStatusType.UNHEALTHY, EngineStatusType.DEAD):
            if self.fault_info is not None:
                payload["fault_info"] = self.fault_info
            if self.fault_traceback is not None:
                payload["fault_traceback"] = self.fault_traceback
            if self.status_type == EngineStatusType.UNHEALTHY and mask is not None:
                payload["mask"] = mask
        outputs = EngineCoreOutputs(
            utility_output=UtilityOutput(
                call_id=FT_STATUS_CALL_ID,
                result=UtilityResult(payload),
            )
        )
        outputs.engine_index = self.engine_index
        self.engine.output_queue.put_nowait((0, outputs))

    def _query_mask(self) -> list[int]:
        """Union of all workers' all2all masks.

        A rank is excluded if any worker suspects it.
        """
        ft_request = FaultToleranceRequest(instruction="query_mask", params={})
        results = self.engine.model_executor.collective_rpc(
            "handle_ft_command",
            args=(ft_request,),
            timeout=self.engine_recovery_timeout_sec,
        )
        return [max(bits) for bits in zip(*(r["mask"] for r in results))]

    def pause(self, ft_request: FaultToleranceRequest) -> FaultToleranceResult:
        with self._status_lock:
            if self.status_type != EngineStatusType.HEALTHY:
                return FaultToleranceResult(
                    request_id=ft_request.request_id,
                    success=False,
                    reason=f"cannot pause: status is {self.status_type.name}",
                )
            self.pause_requested = True
            # Close admission before waiting for the busy loop or device.
            self.status_type = EngineStatusType.DIAGNOSING
            self._push_status()
            self.engine.input_queue.put_nowait((EngineCoreRequestType.FT_PAUSE, None))
        return FaultToleranceResult(
            request_id=ft_request.request_id,
            success=True,
        )

    def retry(self, ft_request: FaultToleranceRequest) -> FaultToleranceResult:
        # Workers replay masks for the cumulative dead set.
        ft_request.params["dead_dp_ranks"] = sorted(self._dead_dp_ranks)
        self._prepare_round(ft_request)
        if ft_request.params.get("abort", False):
            aborted = self.engine.scheduler.finish_requests(
                None, RequestStatus.FINISHED_ABORTED
            )
            self.engine._send_abort_outputs(aborted)
        self._recover_and_vote(ft_request, terminal=False)
        return self._mark_healthy(ft_request)

    def scale_down(self, ft_request: FaultToleranceRequest) -> FaultToleranceResult:
        if self._initial_dp_size == 1:
            raise ValueError(
                "scale_down requires data_parallel_size > 1; a dp=1 "
                "engine has no ranks to remove"
            )
        removed_set = set(ft_request.params["removed_dp_ranks"])
        my_rank = self.parallel_config.data_parallel_rank
        newly_dead = removed_set - self._dead_dp_ranks
        if (
            not removed_set
            or not removed_set <= set(range(self._initial_dp_size))
            or my_rank in removed_set
            or set(range(self._initial_dp_size)) <= self._dead_dp_ranks | newly_dead
            or not newly_dead
        ):
            raise ValueError(
                f"Invalid removed_dp_ranks {sorted(removed_set)} for engine "
                f"{self.engine_index} (dp_rank={my_rank}, "
                f"dead_dp_ranks={sorted(self._dead_dp_ranks)})"
            )

        # Removing the store master (the lowest alive rank) requires the new
        # store location in the request.
        alive_before = sorted(set(range(self._initial_dp_size)) - self._dead_dp_ranks)
        if alive_before[0] in newly_dead and (
            ft_request.params.get("dp_store_port") is None
            or ft_request.params.get("dp_master_ip") is None
        ):
            raise ValueError(
                "dp_store_port and dp_master_ip required when the store "
                f"master (rank {alive_before[0]}) is removed"
            )

        new_dead = self._dead_dp_ranks | newly_dead
        ft_request.params["dead_dp_ranks"] = sorted(new_dead)
        ft_request.params["newly_dead_dp_ranks"] = sorted(newly_dead)
        self._prepare_round(ft_request, dead_ranks=new_dead)
        self._recover_and_vote(ft_request, terminal=True)
        # Commit the dead set only after the full recovery succeeded.
        self._dead_dp_ranks = new_dead
        # Wake idle survivors without disturbing a generation pause.
        engine = cast("DPEngineCoreProc", self.engine)
        if not engine.ignore_start_dp_wave:
            engine.engines_running = True
        logger.info(
            "[FT] request_id=%s scale_down removed %s, cumulative dead_dp_ranks=%s",
            ft_request.request_id,
            sorted(newly_dead),
            sorted(new_dead),
        )
        return self._mark_healthy(ft_request)

    def _prepare_round(
        self, ft_request: FaultToleranceRequest, dead_ranks: set[int] | None = None
    ) -> None:
        """Fill the round's coordination params.

        The round's rendezvous keys are namespaced by request_id, so every
        engine must carry the same one.
        """
        params = ft_request.params
        dead = self._dead_dp_ranks if dead_ranks is None else dead_ranks
        # The rebuilt gloo group contains only alive members; its internal
        # rank/size are dense over sorted(alive), while parallel_config keeps
        # the frozen original values.
        alive = sorted(set(range(self._initial_dp_size)) - dead)
        master_ip = self.parallel_config.data_parallel_master_ip
        if self._initial_dp_size > 1 and dead_ranks is not None:
            # The lowest alive rank hosts the TCPStore master; rebuild the
            # store if that rank was just removed.
            alive_before = sorted(
                set(range(self._initial_dp_size)) - self._dead_dp_ranks
            )
            if alive_before[0] in dead_ranks - self._dead_dp_ranks:
                master_ip = params["dp_master_ip"]
                self._rebuild_dp_store(
                    master_ip,
                    params["dp_store_port"],
                    is_master=(self.parallel_config.data_parallel_rank == alive[0]),
                    num_clients=len(alive),
                )
        params["dp_master_ip"] = master_ip
        params["dp_group_rank"] = alive.index(self.parallel_config.data_parallel_rank)
        params["dp_group_size"] = len(alive)
        recovery_round = ft_request.request_id
        params["recovery_round"] = recovery_round
        if self._initial_dp_size == 1:
            # dp=1 has no dp_store/dp_group; the engine still hosts the
            # recovery store for its own workers' TP group reinit.
            params["recovery_store_port"] = self._coordinate_recovery_store_port(
                master_ip, recovery_round, is_master=True
            )
            return

        store = cast("DPEngineCoreProc", self.engine).dp_store
        member_prefix = f"ft_round_member_{recovery_round}"
        store.set(f"{member_prefix}_{params['dp_group_rank']}", b"1")
        try:
            store.wait(
                [f"{member_prefix}_{r}" for r in range(len(alive))],
                timedelta(seconds=_ROUND_CHECKIN_TIMEOUT_SEC),
            )
        except Exception as e:
            raise RuntimeError(
                f"[FT] Not all engines joined recovery round "
                f"'{recovery_round}' within {_ROUND_CHECKIN_TIMEOUT_SEC}s; "
                f"the same request_id must be sent to every engine."
            ) from e

    def _rebuild_dp_store(
        self,
        host: str,
        port: int,
        is_master: bool,
        num_clients: int,
    ) -> None:
        """Rebuild dp_store when the old store master was removed."""
        timeout_seconds = self.parallel_config.cpu_distributed_timeout_seconds
        if timeout_seconds is not None:
            timeout = timedelta(seconds=timeout_seconds)
        else:
            timeout = _get_default_timeout(Backend.GLOO)
        engine = cast("DPEngineCoreProc", self.engine)

        if hasattr(engine, "dp_store"):
            del engine.dp_store
        engine.dp_store = TCPStore(
            host,
            port,
            num_clients,
            is_master=is_master,
            timeout=timeout,
        )

    def _reinit_groups(self, ft_request: FaultToleranceRequest) -> None:
        """Reinit the engine DP group (dp>1) and host the recovery store."""
        if self._initial_dp_size == 1:
            return
        params = ft_request.params
        recovery_round = params["recovery_round"]
        master_ip = params["dp_master_ip"]
        params["recovery_store_port"] = self._coordinate_recovery_store_port(
            master_ip, recovery_round, is_master=params["dp_group_rank"] == 0
        )
        self._reinit_engine_groups(
            params["dp_group_rank"], params["dp_group_size"], recovery_round
        )
        # Commit the master IP only after the group reinit succeeded, so a
        # failed recovery leaves a consistent state that can be retried.
        self.parallel_config.data_parallel_master_ip = master_ip

    def _recover_and_vote(
        self,
        ft_request: FaultToleranceRequest,
        terminal: bool,
    ) -> None:
        """Reinit the engine groups, dispatch the command to workers, then
        all surviving engines vote one success bit over the rebuilt DP group
        so they commit or fail together. Any failure is terminal when
        `terminal` is set; otherwise the engine stays UNHEALTHY, retryable."""
        engine = self.engine
        if hasattr(engine, "step_counter"):
            engine.step_counter = 0

        local_error: Exception | None = None
        try:
            self._reinit_groups(ft_request)
            engine.model_executor.collective_rpc(
                "handle_ft_command", args=(ft_request,)
            )
            self._drain_batch_queue()
        except Exception as exc:
            local_error = exc

        success = torch.tensor([local_error is None], dtype=torch.int32)
        if self._initial_dp_size > 1:
            try:
                dist.all_reduce(
                    success,
                    op=dist.ReduceOp.MIN,
                    group=cast("DPEngineCoreProc", engine).dp_group,
                )
            except Exception as exc:
                logger.error(
                    "[FT] request_id=%s recovery vote collective failed: %s",
                    ft_request.request_id,
                    exc,
                )
                if local_error is None:
                    local_error = exc
                success.zero_()
        if success.item():
            return

        if terminal:
            with self._status_lock:
                self.status_type = EngineStatusType.DEAD
                logger.error(
                    "[FT] request_id=%s status -> DEAD; "
                    "scale_down recovery failed; full restart required",
                    ft_request.request_id,
                )
                self._push_status()
        if local_error is not None:
            raise local_error
        raise RuntimeError(
            "Recovery rejected by another engine; check peer engine logs for the cause"
        )

    def _mark_healthy(self, ft_request: FaultToleranceRequest) -> FaultToleranceResult:
        with self._status_lock:
            if self.status_type == EngineStatusType.DEAD or getattr(
                self.engine.model_executor, "is_failed", False
            ):
                self.status_type = EngineStatusType.DEAD
                self._push_status()
                raise RuntimeError("Executor failed before recovery could complete")
            self.status_type = EngineStatusType.HEALTHY
            self.fault_info = None
            self.fault_traceback = None
            logger.info(
                "[FT] request_id=%s instruction=%s status -> HEALTHY",
                ft_request.request_id,
                ft_request.instruction,
            )
            self.resumed.set()
            self._push_status()
        return FaultToleranceResult(request_id=ft_request.request_id, success=True)

    def _reinit_engine_groups(
        self, dense_rank: int, dense_size: int, recovery_round: str
    ) -> None:
        """Reinit the engine DP group (dp>1). Worker group ports are
        coordinated by the workers themselves via the recovery store."""
        engine = cast("DPEngineCoreProc", self.engine)

        prefix_store = PrefixStore(f"ft_engine_dp_{recovery_round}", engine.dp_store)
        timeout = self.parallel_config.cpu_distributed_timeout
        if timeout is None:
            timeout = _get_default_timeout(Backend.GLOO)
        new_group = init_gloo_process_group(
            prefix_store=prefix_store,
            group_rank=dense_rank,
            group_size=dense_size,
            timeout=timeout,
        )
        stateless_destroy_torch_distributed_process_group(engine.dp_group)
        engine.dp_group = new_group

    def _coordinate_recovery_store_port(
        self, master_ip: str, recovery_round: str, is_master: bool
    ) -> int:
        """Create (is_master) or look up (others) the per-round TCPStore
        that workers use to coordinate reinit ports; return its port."""
        if is_master:
            store = create_tcp_store(
                master_ip, 0, is_master=True, world_size=-1, wait_for_workers=False
            )
            self._recovery_store = store
            if self._initial_dp_size > 1:
                key = f"ft_recovery_store_port_{recovery_round}"
                cast("DPEngineCoreProc", self.engine).dp_store.set(
                    key, str(store.port).encode()
                )
            return store.port
        key = f"ft_recovery_store_port_{recovery_round}"
        return int(cast("DPEngineCoreProc", self.engine).dp_store.get(key).decode())


def fault_tolerant_wrapper(busy_loop_func: Callable):
    """Wrap the busy loop to catch faults and delegate recovery."""

    def run_with_fault_tolerance(self: "EngineCoreProc"):
        if self.enable_fault_tolerance:
            self.ft_sentinel.activate_cpu_group_timeouts()
        while True:
            try:
                busy_loop_func(self)
            except SystemExit:
                raise
            except Exception as exc:
                if not self.enable_fault_tolerance:
                    raise
                self.ft_sentinel.on_fault(exc)
                recovered = self.ft_sentinel.resumed.wait(
                    timeout=self.ft_sentinel.engine_recovery_timeout_sec
                )
                if recovered:
                    continue
                logger.error(
                    "[FT] No recovery within %ds timeout.",
                    self.ft_sentinel.engine_recovery_timeout_sec,
                )
                raise

    return run_with_fault_tolerance
