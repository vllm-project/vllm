# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""EngineCoreSentinel and fault_tolerant_wrapper for the engine core."""

import queue
import threading
import time
from collections import defaultdict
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
from vllm.outputs import RequestError
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import (
    FT_STATUS_CALL_ID,
    EngineCoreOutputs,
    EngineCoreRequestType,
    EngineStatusType,
    FinishReason,
    UtilityOutput,
)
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

# Ends the requests of a DEAD engine, held and new. Retryable: the engine
# failed, not the request, so another engine can serve it.
ENGINE_DEAD_ERROR = RequestError(
    code="engine_dead",
    message="The engine failed and cannot recover. Please retry on another instance.",
    retryable=True,
)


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
        # Wakes the busy loop's wait_for_recovery().
        self._status_changed = threading.Condition(self._status_lock)
        # Set while retry or scale_down runs on the input thread, which then
        # owns the scheduler.
        self._recovering = False
        self.status_type = EngineStatusType.HEALTHY
        self.fault_info: str | None = None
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

    @property
    def is_dead(self) -> bool:
        """True once the engine is DEAD, which is final."""
        return self.status_type == EngineStatusType.DEAD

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
        if ft_request.instruction not in ALLOWED_FT_INSTRUCTIONS:
            reason = (
                f"[FT] Rejecting unknown instruction "
                f"'{ft_request.instruction}' on engine {self.engine_index}"
            )
            logger.warning(reason)
            result = FaultToleranceResult(
                request_id=ft_request.request_id,
                success=False,
                reason=reason,
            )
        elif ft_request.instruction == "pause":
            result = self.pause(ft_request)
        elif not self._begin_recovery():
            reason = (
                f"[FT] Rejecting {ft_request.instruction} on engine "
                f"{self.engine_index}: status is {self.status_type.name}"
            )
            logger.warning(reason)
            result = FaultToleranceResult(
                request_id=ft_request.request_id,
                success=False,
                reason=reason,
            )
        else:
            try:
                result = run_method(self, ft_request.instruction, (ft_request,), {})
            except Exception as e:
                logger.exception("[FT] Instruction '%s' failed", ft_request.instruction)
                result = FaultToleranceResult(
                    request_id=ft_request.request_id, success=False, reason=str(e)
                )
            finally:
                with self._status_changed:
                    self._recovering = False
                    self._status_changed.notify_all()

        uo = UtilityOutput(call_id)
        uo.result = UtilityResult(msgspec.structs.asdict(result))
        self.engine.output_queue.put_nowait(
            (client_idx, EngineCoreOutputs(utility_output=uo))
        )

    def _begin_recovery(self) -> bool:
        """Start a recovery command if the engine is UNHEALTHY."""
        with self._status_lock:
            self._recovering = self.status_type == EngineStatusType.UNHEALTHY
            return self._recovering

    def wait_for_recovery(self) -> bool:
        """Block the faulted busy loop until it may resume; True if it may.

        A DEAD engine never recovers, so its requests end at once. The process
        stays up until the timeout so the controller can read DEAD.
        """
        deadline = time.monotonic() + self.engine_recovery_timeout_sec
        with self._status_changed:
            self._status_changed.wait_for(
                lambda: self.resumed.is_set() or self._dead_and_idle(),
                timeout=self.engine_recovery_timeout_sec,
            )
            if self.resumed.is_set():
                return True
            dead = self._dead_and_idle()
        if dead:
            self._fail_requests_until(deadline)
        return False

    def _dead_and_idle(self) -> bool:
        return self.is_dead and not self._recovering

    def _mark_dead(self) -> None:
        """Enter DEAD, which is final, and wake the busy loop to fail its
        requests. The caller holds _status_lock."""
        self.status_type = EngineStatusType.DEAD
        self._status_changed.notify_all()

    def _fail_requests_until(self, deadline: float) -> None:
        """End every request with ENGINE_DEAD_ERROR. Until the deadline, reject
        new requests through _reject_add, fail utility calls and drop other inputs."""
        engine = self.engine
        failed = engine.scheduler.finish_requests(None, RequestStatus.FINISHED_ERROR)
        by_client = defaultdict[int, list[str]](list)
        for request in failed:
            by_client[request.client_index].append(request.request_id)
        for client_index, req_ids in by_client.items():
            engine._send_finish_outputs_to_client(
                req_ids, client_index, FinishReason.ERROR, ENGINE_DEAD_ERROR
            )
        logger.error(
            "[FT] Engine %d is DEAD and cannot recover; failed %d requests.",
            self.engine_index,
            len(failed),
        )
        while (remaining := deadline - time.monotonic()) > 0:
            if engine._deferred_inputs:
                request_type, request = engine._deferred_inputs.popleft()
            else:
                try:
                    request_type, request = engine.input_queue.get(timeout=remaining)
                except queue.Empty:
                    return
            if request_type == EngineCoreRequestType.ADD:
                # What _reject_add lets through (a KV cleanup marker, or an input
                # to a request still held) is dropped: a dead engine takes no work.
                engine._reject_add(request[0])
            elif request_type == EngineCoreRequestType.UTILITY:
                # Fail utility calls rather than run them on a dead engine's executor.
                client_idx, call_id, _, _ = request
                output = UtilityOutput(
                    call_id, failure_message=ENGINE_DEAD_ERROR.message
                )
                engine.output_queue.put_nowait(
                    (client_idx, EngineCoreOutputs(utility_output=output))
                )

    def on_fault(self, exc: Exception):
        """Called by the wrapper when the busy loop raises an exception."""
        self.resumed.clear()
        logger.warning(
            "[FT] Busy loop raised %s. Waiting for recovery.", type(exc).__name__
        )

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
                self._mark_dead()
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
                logger.warning("[FT] Failed to query mask for status push")
                mask = None
        with self._status_lock:
            # on_executor_failed may have set DEAD concurrently.
            if self.status_type == EngineStatusType.DIAGNOSING:
                self.status_type = EngineStatusType.UNHEALTHY
            self.pause_requested = False
            self.fault_info = f"{type(exc).__name__}"
            logger.info(
                "[FT] Engine %d status -> %s:",
                self.engine_index,
                self.status_type.name,
                exc_info=exc,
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
                self._mark_dead()
                self._push_status()

    def _push_status(self, mask: list[int] | None = None):
        """Push current health to the client so it can refresh its cache."""
        payload = {"id": self.engine_index, "status": self.status_type.name.lower()}
        if self.status_type == EngineStatusType.UNHEALTHY:
            payload["fault_info"] = self.fault_info
            if mask is not None:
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
            "[FT] Engine %d scale_down complete: removed %s, "
            "cumulative dead_dp_ranks=%s",
            self.engine_index,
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
            except Exception:
                success.zero_()
        if success.item():
            return

        if terminal:
            with self._status_lock:
                self._mark_dead()
                self.fault_info = "Recovery failed; full restart required"
                self._push_status()
        if local_error is not None:
            raise local_error
        raise RuntimeError("[FT] Recovery vote failed")

    def _mark_healthy(self, ft_request: FaultToleranceRequest) -> FaultToleranceResult:
        with self._status_lock:
            # DEAD is final: the executor can fail during the retry even when
            # its vote succeeds.
            if self.status_type == EngineStatusType.DEAD:
                return FaultToleranceResult(
                    request_id=ft_request.request_id,
                    success=False,
                    reason="Executor failed during recovery",
                )
            self.status_type = EngineStatusType.HEALTHY
            logger.info("[FT] Engine %d status -> HEALTHY", self.engine_index)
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
                if self.ft_sentinel.wait_for_recovery():
                    continue
                if self.ft_sentinel.is_dead:
                    logger.error(
                        "[FT] Engine %d is DEAD; exiting at the %ds recovery timeout.",
                        self.engine_index,
                        self.ft_sentinel.engine_recovery_timeout_sec,
                    )
                else:
                    logger.error(
                        "[FT] No recovery within %ds timeout.",
                        self.ft_sentinel.engine_recovery_timeout_sec,
                    )
                raise

    return run_with_fault_tolerance
