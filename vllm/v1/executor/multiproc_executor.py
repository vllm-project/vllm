# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import multiprocessing
import os
import pickle
import queue
import signal
import threading
import time
import traceback
import weakref
from collections import deque
from collections.abc import Callable, Sequence, Sized
from concurrent.futures import Future, InvalidStateError, ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass
from enum import Enum, auto
from functools import partial
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from multiprocessing.synchronize import Lock as LockType
from threading import Thread
from typing import Any, cast

import cloudpickle
import torch

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.distributed import destroy_distributed_environment, destroy_model_parallel
from vllm.distributed.device_communicators.shm_broadcast import Handle, MessageQueue
from vllm.distributed.ec_transfer.ec_connector.utils import ECOutputAggregator
from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
from vllm.distributed.parallel_state import (
    get_dcp_group,
    get_dp_group,
    get_ep_group,
    get_inner_dp_world_group,
    get_pcp_group,
    get_pp_group,
    get_tp_group,
    model_parallel_is_initialized,
)
from vllm.envs import enable_envs_cache
from vllm.logger import configure_logging, init_logger
from vllm.platforms import current_platform
from vllm.tracing import instrument, maybe_init_worker_tracer
from vllm.utils import numa_utils
from vllm.utils.network_utils import (
    get_file_store_init_method,
    get_ip,
)
from vllm.utils.ompmultiprocessing import OMPProcessManager
from vllm.utils.system_utils import (
    _maybe_force_spawn,
    decorate_logs,
    get_mp_context,
    set_process_title,
)
from vllm.utils.torch_utils import (
    OMP_NUM_THREADS_SET_BY_VLLM,
    set_torch_threads_for_runtime,
    startup_omp_num_threads,
)
from vllm.utils.watch_dog import get_watch_dog, start_watch_dog
from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
from vllm.v1.executor.abstract import Executor, FailureCallback
from vllm.v1.executor.vllm_net_devices import set_worker_net_device
from vllm.v1.metrics.stats import SchedulerIterationDetails
from vllm.v1.outputs import (
    AsyncModelRunnerOutput,
    DraftTokenIds,
    KVConnectorOutput,
    ModelRunnerOutput,
)
from vllm.v1.worker.worker_base import WorkerWrapperBase

logger = init_logger(__name__)


class ExceptionWithKVConnectorOutput(Exception):
    """Carries a worker's KV connector output along with its failure."""

    def __init__(self, error_msg: str, kv_connector_output: KVConnectorOutput | None):
        super().__init__(error_msg)
        self.kv_connector_output = kv_connector_output


class FutureWrapper(Future):
    def __init__(
        self,
        futures_queue: deque["FutureWrapper"],
        get_response: Callable[[], Any],
        aggregate: Callable = lambda x: x,
        response_ready: Callable[[], bool] | None = None,
        wait_for_response: Callable[[Sized, float], None] | None = None,
        late_kv: "_LateKVReplies | None" = None,
    ):
        self.late_kv = late_kv
        self.futures_queue = futures_queue
        self.get_response = get_response
        self.aggregate = aggregate
        # Non-blocking check for whether get_response() can return without
        # waiting. If None, poll() treats the response as ready (and blocks).
        self.response_ready = response_ready
        # Spins until get_response() is ready, the given collection is non-empty
        # or time.monotonic() reaches the given deadline.
        self.wait_for_response = wait_for_response
        super().__init__()
        self.futures_queue.appendleft(self)

    def result(self, timeout=None):
        if timeout is not None:
            raise RuntimeError("timeout not implemented")

        # A prior RPC's peer failure must reach the caller, even when an
        # intermediate execute_model future is never inspected.
        while not self.done():
            if self.late_kv is not None:
                self.late_kv.drain()
            future = self.futures_queue.pop()
            future._wait_for_response()
        return super().result()

    def poll(self) -> bool:
        while not self.done():
            if self.late_kv is not None and not self.late_kv.drain(block=False):
                return False
            future = self.futures_queue[-1]
            if future.response_ready is not None and not future.response_ready():
                return False
            self.futures_queue.pop()
            future._wait_for_response()
        return True

    def wait_briefly(self, pending: Sized, deadline: float) -> None:
        """Wait for the oldest uncollected response, until `pending` is non-empty
        or time.monotonic() reaches `deadline`. Call after poll() returns False."""
        if self.late_kv is not None and self.late_kv.pending is not None:
            self.late_kv.pending.wait(pending, deadline)
            return
        wait_for_response = self.futures_queue[-1].wait_for_response
        if wait_for_response is not None:
            wait_for_response(pending, deadline)

    def _wait_for_response(self):
        try:
            response = self.aggregate(self.get_response())
            with suppress(InvalidStateError):
                self.set_result(response)
        except Exception as e:
            with suppress(InvalidStateError):
                self.set_exception(e)


@dataclass(slots=True)
class _PendingKVReplies:
    # Bound to the originating RPC's ranks, call ID, deadline and reply cache.
    collect: Callable[[], list[ModelRunnerOutput | None]]
    ready: Callable[[], bool]
    wait: Callable[[Sized, float], None]


class _LateKVReplies:
    """At most one completed output can have unread peer replies."""

    def __init__(self) -> None:
        self.pending: _PendingKVReplies | None = None
        self.outputs: list[ModelRunnerOutput] = []
        self.has_sync_loads = False

    def drain(self, *, block: bool = True) -> bool:
        if self.pending is not None:
            if not block and not self.pending.ready():
                return False
            pending, self.pending = self.pending, None
            self.outputs.extend(o for o in pending.collect() if o)
        return True

    def aggregate(
        self,
        aggregator: KVOutputAggregator,
        outputs: list[ModelRunnerOutput | None],
        rank: int,
    ) -> ModelRunnerOutput | None:
        # execute_model can return None until sample_tokens supplies the output.
        if not self.outputs or outputs[rank] is None:
            return aggregator.aggregate(outputs, output_rank=rank)
        result = aggregator.aggregate(
            self.outputs + outputs, output_rank=len(self.outputs) + rank
        )
        self.outputs.clear()
        return result


class MultiprocExecutor(Executor):
    supports_pp: bool = True
    _next_rpc_id: int = 0
    _late_kv: _LateKVReplies | None = None

    def __init__(self, vllm_config: VllmConfig, monitor_workers: bool = True):
        self.monitor_workers = monitor_workers
        super().__init__(vllm_config)
        kv_config = vllm_config.kv_transfer_config
        if (
            kv_config is not None
            and kv_config.get_from_extra_config("enable_late_kv_fan_in", False) is True
            and self.parallel_config.pipeline_parallel_size == 1
            and len(self.response_mqs) > 1
        ):
            self._late_kv = _LateKVReplies()

    def drain_pending_rpc(self) -> ModelRunnerOutput | None:
        late = self._late_kv
        if late is not None:
            late.drain()
            if late.outputs:
                assert self.kv_output_aggregator is not None
                return late.aggregate(
                    self.kv_output_aggregator, [ModelRunnerOutput(req_ids=[])], 0
                )
        return None

    def _init_executor(self) -> None:
        # Call self.shutdown at exit to clean up
        # and ensure workers will be terminated.
        self._finalizer = weakref.finalize(self, self.shutdown)
        self.is_failed = False
        self.failure_callback: FailureCallback | None = None

        tp_size, pp_size, pcp_size = self._get_parallel_sizes()
        assert self.world_size == tp_size * pp_size * pcp_size, (
            f"world_size ({self.world_size}) must be equal to the "
            f"tensor_parallel_size ({tp_size}) x pipeline"
            f"_parallel_size ({pp_size}) x prefill_context"
            f"_parallel_size ({pcp_size}). "
        )

        num_local_procs = self.local_world_size * max(
            1, self.parallel_config.data_parallel_size_local
        )
        set_multiprocessing_worker_envs(num_local_procs)

        distributed_init_method = get_file_store_init_method()
        self.rpc_broadcast_mq: MessageQueue | None = None
        scheduler_output_handle: Handle | None = None
        # Initialize worker and set up message queues for SchedulerOutputs
        # and ModelRunnerOutputs
        if self.parallel_config.node_rank_within_dp == 0:
            # For leader node within each dp rank,
            # each dp will have its own leader multiproc executor.
            max_chunk_bytes = envs.VLLM_MQ_MAX_CHUNK_BYTES_MB * 1024 * 1024
            mq_connect_ip = get_ip()
            logger.info(
                "DP group leader: node_rank=%d, node_rank_within_dp=%d, "
                "master_addr=%s, mq_connect_ip=%s (local), "
                "world_size=%d, local_world_size=%d",
                self.parallel_config.node_rank,
                self.parallel_config.node_rank_within_dp,
                self.parallel_config.master_addr,
                mq_connect_ip,
                self.world_size,
                self.local_world_size,
            )
            self.rpc_broadcast_mq = MessageQueue(
                self.world_size,
                self.local_world_size,
                max_chunk_bytes=max_chunk_bytes,
                connect_ip=mq_connect_ip,
                enable_shm_tensor_arena=(self.parallel_config.enable_shm_tensor_arena),
            )
            scheduler_output_handle = self.rpc_broadcast_mq.export_handle()
        # Create workers
        context = get_mp_context()
        shared_worker_lock = context.Lock()
        unready_workers: list[UnreadyWorkerProcHandle] = []
        success = False
        try:
            global_start_rank = (
                self.local_world_size * self.parallel_config.node_rank_within_dp
            )
            # When using fork, keep track of socket file descriptors that are
            # inherited by the worker, so that we can close them in subsequent
            # workers
            inherited_fds: list[int] | None = (
                [] if context.get_start_method() == "fork" else None
            )

            # For CPU backend only, to setup OpenMP threads affinity
            cpu_omp_manager = OMPProcessManager(self.vllm_config)

            def start_worker(local_rank: int) -> UnreadyWorkerProcHandle:
                global_rank = global_start_rank + local_rank
                with cpu_omp_manager.configure_omp_envs(
                    rank=global_rank, local_rank=local_rank
                ):
                    return WorkerProc.make_worker_process(
                        vllm_config=self.vllm_config,
                        local_rank=local_rank,
                        rank=global_rank,
                        distributed_init_method=distributed_init_method,
                        input_shm_handle=scheduler_output_handle,
                        shared_worker_lock=shared_worker_lock,
                        is_driver_worker=self._is_driver_worker(global_rank),
                        inherited_fds=inherited_fds,
                    )

            # Resolve automatic binding (numa_bind=None) before choosing how to
            # start workers: otherwise it turns on inside each worker's start,
            # after the check, and the threads race on the multiprocessing
            # executable (#67851).
            numa_utils.resolve_numa_bind(self.parallel_config)
            if self._can_start_workers_concurrently(inherited_fds):
                # Start workers in parallel to overlap their slow spawn imports.
                self._start_workers_concurrently(start_worker, unready_workers)
            else:
                for local_rank in range(self.local_world_size):
                    unready_worker_handle = start_worker(local_rank)
                    unready_workers.append(unready_worker_handle)
                    if inherited_fds is not None:
                        death_writer = unready_worker_handle.death_writer
                        assert death_writer is not None
                        inherited_fds.append(death_writer.fileno())
                        inherited_fds.append(unready_worker_handle.ready_pipe.fileno())

            # Workers must be created before wait_for_ready to avoid
            # deadlock, since worker.init_device() does a device sync.

            # Wait for all local workers to be ready.
            self.workers = WorkerProc.wait_for_ready(unready_workers)

            # The workers have inherited their thread count (see
            # set_multiprocessing_worker_envs); this process only schedules, so
            # it gets no benefit from torch intra-op parallelism, just CPU
            # contention with them.
            set_torch_threads_for_runtime()

            # Start background thread to monitor worker health if not in headless mode.
            if self.monitor_workers:
                self.start_worker_monitor()

            self.response_mqs = []
            # Only leader node have remote response mqs
            if self.parallel_config.node_rank_within_dp == 0:
                for rank in range(self.world_size):
                    if rank < self.local_world_size:
                        local_message_queue = self.workers[rank].worker_response_mq
                        assert local_message_queue is not None
                        self.response_mqs.append(local_message_queue)
                    else:
                        remote_message_queue = self.workers[0].peer_worker_response_mqs[
                            rank
                        ]
                        assert remote_message_queue is not None
                        self.response_mqs.append(remote_message_queue)

            # Ensure message queues are ready. Will deadlock if re-ordered
            # Must be kept consistent with the WorkerProc.

            # Wait for all input mqs to be ready.
            if self.rpc_broadcast_mq is not None:
                self.rpc_broadcast_mq.wait_until_ready()
            # Wait for all remote response mqs to be ready.
            for response_mq in self.response_mqs:
                response_mq.wait_until_ready()

            self.futures_queue = deque[FutureWrapper]()

            self._post_init_executor()

            success = True
        finally:
            if not success:
                # Clean up the worker procs if there was a failure.
                # Close death_writers first to signal workers to exit
                for uw in unready_workers:
                    if uw.death_writer is not None:
                        uw.death_writer.close()
                        uw.death_writer = None
                self._ensure_worker_termination([uw.proc for uw in unready_workers])

        self.output_rank = self._get_output_rank()

    def get_response_mqs(self, unique_reply_rank: int = -1) -> list[MessageQueue]:
        assert unique_reply_rank >= -1 and unique_reply_rank < self.world_size, (
            f"unique_reply_rank must be -1 or < world_size,"
            f"unique_reply_rank = {unique_reply_rank}, "
            f"world_size={self.world_size}"
        )
        ranks = (
            [unique_reply_rank] if unique_reply_rank != -1 else range(self.world_size)
        )
        return [self.workers[rank].worker_response_mq for rank in ranks]

    def _get_parallel_sizes(self) -> tuple[int, int, int]:
        self.world_size = self.parallel_config.world_size
        assert self.world_size % self.parallel_config.nnodes_within_dp == 0, (
            f"global world_size ({self.parallel_config.world_size}) must be "
            f"divisible by nnodes_within_dp "
            f"({self.parallel_config.nnodes_within_dp}). "
        )
        self.local_world_size = self.parallel_config.local_world_size
        tp_size = self.parallel_config.tensor_parallel_size
        pp_size = self.parallel_config.pipeline_parallel_size
        pcp_size = self.parallel_config.prefill_context_parallel_size
        return tp_size, pp_size, pcp_size

    def _post_init_executor(self) -> None:
        pass

    def _is_driver_worker(self, rank: int) -> bool:
        return rank % self.parallel_config.tensor_parallel_size == 0

    def _can_start_workers_concurrently(self, inherited_fds: list[int] | None) -> bool:
        """Whether the local workers can be started from parallel threads.

        Only safe with spawn (fork passes inherited fds from one worker to the
        next) and when nothing changes process-global state around each start:
        OpenMP env setup on the CPU backend and the NUMA numactl wrapper both
        patch os.environ / the multiprocessing executable per worker.
        """
        return (
            inherited_fds is None
            and self.local_world_size > 1
            and not current_platform.is_cpu()
            # Already resolved by _init_executor (never None here).
            and not self.parallel_config.numa_bind
        )

    def _start_workers_concurrently(
        self,
        start_worker: Callable[[int], "UnreadyWorkerProcHandle"],
        unready_workers: list["UnreadyWorkerProcHandle"],
    ) -> None:
        """Start all local workers from threads, raising the first failure.

        Every worker that did start is appended to `unready_workers` in rank
        order, even if another one failed or the caller was interrupted, so
        that cleanup terminates it.
        """
        started: list[UnreadyWorkerProcHandle | None] = [None] * self.local_world_size

        def start_and_record(local_rank: int) -> None:
            started[local_rank] = start_worker(local_rank)

        try:
            with ThreadPoolExecutor(max_workers=self.local_world_size) as pool:
                futures = [
                    pool.submit(start_and_record, local_rank)
                    for local_rank in range(self.local_world_size)
                ]
        finally:
            unready_workers.extend(h for h in started if h is not None)
        for future in futures:
            future.result()

    def start_worker_monitor(self, inline=False) -> None:
        workers = self.workers
        self_ref = weakref.ref(self)

        # Monitors worker process liveness. If any die unexpectedly,
        # logs an error, shuts down the executor and invokes the failure
        # callback to inform the engine.
        def monitor_workers():
            sentinels = [h.proc.sentinel for h in workers]
            died = multiprocessing.connection.wait(sentinels)
            _self = self_ref()
            if not _self or getattr(_self, "shutting_down", False):
                logger.debug("MultiprocWorkerMonitor: shutdown already initiated")
                return
            _self.is_failed = True
            proc = next(h.proc for h in workers if h.proc.sentinel == died[0])
            logger.error(
                "Worker proc %s died unexpectedly (exit code: %s), "
                "shutting down executor.",
                proc.name,
                proc.exitcode,
            )
            _self.shutdown()
            callback = _self.failure_callback
            if callback is not None:
                _self.failure_callback = None
                callback()

        if not inline:
            Thread(
                target=monitor_workers, daemon=True, name="MultiprocWorkerMonitor"
            ).start()
            return

        monitor_workers()

    def register_failure_callback(self, callback: FailureCallback):
        if self.is_failed:
            callback()
        else:
            self.failure_callback = callback

    def execute_model(  # type: ignore[override]
        self, scheduler_output: SchedulerOutput, non_block: bool = False
    ) -> ModelRunnerOutput | None | Future[ModelRunnerOutput | None]:
        return self.collective_rpc(
            "execute_model",
            args=(scheduler_output,),
            unique_reply_rank=self.output_rank,
            non_block=non_block,
            timeout=envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS,
            kv_output_aggregator=self.kv_output_aggregator,
            ec_output_aggregator=self.ec_output_aggregator,
        )

    def sample_tokens(  # type: ignore[override]
        self, grammar_output: GrammarOutput | None, non_block: bool = False
    ) -> ModelRunnerOutput | Future[ModelRunnerOutput]:
        return self.collective_rpc(
            "sample_tokens",
            args=(grammar_output,),
            unique_reply_rank=self.output_rank,
            non_block=non_block,
            timeout=envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS,
            kv_output_aggregator=self.kv_output_aggregator,
            ec_output_aggregator=self.ec_output_aggregator,
        )

    def execute_dummy_batch(self) -> list[SchedulerIterationDetails] | None:
        return self.collective_rpc(
            "execute_dummy_batch",
            unique_reply_rank=self.output_rank,
            timeout=envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS,
        )

    def take_draft_token_ids(self) -> DraftTokenIds | None:
        # OPTIMIZATION: Get output only from a single worker (output_rank)
        return self.collective_rpc(
            "take_draft_token_ids",
            unique_reply_rank=self.output_rank,
            timeout=envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS,
        )

    def collective_rpc(  # type: ignore[override]
        self,
        method: str | Callable,
        timeout: float | None = None,
        args: tuple = (),
        kwargs: dict | None = None,
        non_block: bool = False,
        unique_reply_rank: int | None = None,
        kv_output_aggregator: KVOutputAggregator | None = None,
        ec_output_aggregator: ECOutputAggregator | None = None,
    ) -> Any:
        """Returns single result if unique_reply_rank and/or an output
        aggregator is provided, otherwise list."""
        assert self.rpc_broadcast_mq is not None, (
            "collective_rpc should not be called on follower node"
        )
        if self.is_failed:
            raise RuntimeError("Executor failed.")

        kwargs = kwargs or {}
        late = self._late_kv
        defer = False
        if late is not None:
            late.drain()
            # sample_tokens receives grammar data only, so remember its step.
            if method == "execute_model":
                step = args[0] if args else kwargs.get("scheduler_output")
                late.has_sync_loads = (
                    not isinstance(step, SchedulerOutput) or step.has_sync_kv_loads
                )
            defer = (
                method in ("execute_model", "sample_tokens")
                and not late.has_sync_loads
                and kv_output_aggregator is not None
                and ec_output_aggregator is None
                and unique_reply_rank == self.output_rank
            )
        deadline = None if timeout is None else time.monotonic() + timeout

        aggregators = [a for a in (kv_output_aggregator, ec_output_aggregator) if a]
        aggregate: Callable[[Any], Any]
        if aggregators:
            output_rank = None

            def _aggregate(outputs: Any) -> Any:
                # Each aggregator merges its own connector's output onto
                # outputs[output_rank] in place and returns it, so chaining is safe.
                rank = 0 if defer else (unique_reply_rank or 0)
                result = outputs[rank]
                for a in aggregators:
                    if late is not None and a is kv_output_aggregator:
                        result = late.aggregate(a, outputs, rank)
                    else:
                        result = a.aggregate(outputs, output_rank=rank)
                return result

            aggregate = _aggregate
        else:
            output_rank = unique_reply_rank
            aggregate = lambda x: x

        if isinstance(method, str):
            send_method = method
        else:
            send_method = cloudpickle.dumps(method, protocol=pickle.HIGHEST_PROTOCOL)
        self._next_rpc_id += 1
        call_id = self._next_rpc_id
        self.rpc_broadcast_mq.enqueue((call_id, send_method, args, kwargs, output_rank))

        response_mqs: Sequence[MessageQueue] = self.response_mqs
        if output_rank is not None:
            response_mqs = (response_mqs[output_rank],)

        # Cache per-rank replies already dequeued by non-blocking poll().
        received: list[tuple[WorkerProc.ResponseStatus, Any] | None] = [None] * len(
            response_mqs
        )

        ranks: Sequence[int] = range(len(response_mqs))
        peers: tuple[int, ...] = ()
        if defer:
            peers = tuple(i for i in ranks if i != unique_reply_rank)
            ranks = (self.output_rank, *peers)

        def response_ready(indices: Sequence[int] = ranks) -> bool:
            for i in indices:
                mq = response_mqs[i]
                if received[i] is not None:
                    continue
                while mq.readable():
                    try:
                        resp_call_id, status, result = mq.dequeue(timeout=0.0)
                    except TimeoutError:
                        break
                    if resp_call_id < call_id:
                        continue
                    received[i] = (status, result)
                    break
                if defer and i == unique_reply_rank:
                    reply = received[i]
                    if reply is None:
                        return deadline is not None and time.monotonic() >= deadline
                    if reply[0] == WorkerProc.ResponseStatus.SUCCESS:
                        return True
            if defer:
                return all(received[i] is not None for i in indices) or (
                    deadline is not None and time.monotonic() >= deadline
                )
            if (
                not self.vllm_config.parallel_config.enable_fault_tolerance
                or self.is_failed
            ):
                for r in received:
                    if r is None:
                        return False
                    if r[0] != WorkerProc.ResponseStatus.SUCCESS:
                        return True
                return True
            return all(r is not None for r in received)

        def collect(indices: Sequence[int] = ranks):
            responses = []
            failures = []
            timed_out = None

            for i in indices:
                mq = response_mqs[i]
                rank = i if output_rank is None else output_rank
                if (cached := received[i]) is not None:
                    status, result = cached
                else:
                    while True:
                        dequeue_timeout = (
                            None
                            if deadline is None
                            else max(0.0, deadline - time.monotonic())
                        )
                        try:
                            resp_call_id, status, result = mq.dequeue(
                                timeout=dequeue_timeout
                            )
                        except TimeoutError as e:
                            if not defer:
                                raise TimeoutError(
                                    f"RPC call to {method} timed out."
                                ) from e
                            # Still collect queued KV progress on the other ranks.
                            timed_out = e
                            break
                        if resp_call_id < call_id:
                            continue
                        received[i] = (status, result)
                        break

                    if received[i] is None:
                        continue

                if status == WorkerProc.ResponseStatus.SUCCESS:
                    responses.append(result)
                    if defer and i == unique_reply_rank:
                        break
                    continue

                has_kv_output = (
                    status == WorkerProc.ResponseStatus.FAILURE_WITH_KV_OUTPUT
                )
                error, kv_output = result if has_kv_output else (result, None)
                if (
                    not self.vllm_config.parallel_config.enable_fault_tolerance
                    or self.is_failed
                ):
                    message = (
                        f"Worker {rank} failed with error '{error}', please check the"
                        " stack trace above for the root cause"
                    )
                    if not defer:
                        raise RuntimeError(message)
                    failures.append(message)
                    continue
                failures.append(f"Worker {rank}: {error}")
                logger.error("RPC %s failed on worker %d: %s", method, rank, error)
                if has_kv_output:
                    assert isinstance(kv_output, KVConnectorOutput)
                    responses.append(kv_output)

            if failures or timed_out is not None:
                kv_connector_outputs: list[KVConnectorOutput | None] = []
                for resp in responses:
                    if isinstance(resp, KVConnectorOutput):
                        kv_connector_outputs.append(resp)
                    elif resp is not None and hasattr(resp, "kv_connector_output"):
                        kv_output = resp.kv_connector_output
                        if kv_output is not None:
                            kv_connector_outputs.append(kv_output)

                if (
                    kv_connector_outputs
                    and kv_output_aggregator is not None
                    and self.vllm_config.parallel_config.enable_fault_tolerance
                    and not self.is_failed
                ):
                    kv_output_aggregator.ft_defer_kv_connector_outputs(
                        kv_connector_outputs
                    )

                if timed_out is not None:
                    message = f"RPC call to {method} timed out."
                    if failures:
                        message += " " + "; ".join(failures)
                    raise TimeoutError(message) from timed_out
                raise RuntimeError("One or more workers failed: " + "; ".join(failures))

            return responses[0] if output_rank is not None else responses

        def wait_for_response(
            pending: Sized, until: float, *, indices: Sequence[int] = ranks
        ) -> None:
            if defer and deadline is not None:
                until = min(until, deadline)
            for i in indices:
                mq = response_mqs[i]
                if received[i] is None and not mq.readable():
                    mq.spin_until_readable(pending, until)
                    return
                if defer and i == unique_reply_rank:
                    return

        if defer:

            def get_response():
                assert late is not None
                result = collect()
                # Don't retain the output tensor payload while waiting for peers.
                received[self.output_rank] = None
                late.pending = _PendingKVReplies(
                    collect=partial(collect, peers),
                    ready=partial(response_ready, peers),
                    wait=partial(wait_for_response, indices=peers),
                )
                return result
        else:
            get_response = collect

        future = FutureWrapper(
            self.futures_queue,
            get_response=get_response,
            aggregate=aggregate,
            response_ready=response_ready,
            wait_for_response=wait_for_response,
            late_kv=late,
        )

        return future if non_block else future.result()

    @staticmethod
    def _ensure_worker_termination(worker_procs: list[BaseProcess]):
        """Ensure that all worker processes are terminated. Assumes workers have
        received termination requests. Waits for processing, then sends
        termination and kill signals if needed."""

        def wait_for_termination(procs, timeout):
            if time is None:
                # If we are in late stage shutdown, the interpreter may replace
                # `time` with `None`.
                return all(not proc.is_alive() for proc in procs)
            start_time = time.time()
            while time.time() - start_time < timeout:
                if all(not proc.is_alive() for proc in procs):
                    return True
                time.sleep(0.1)
            return False

        active_procs = lambda: [proc for proc in worker_procs if proc.is_alive()]
        initial_count = len(active_procs())

        # Give processes time to clean themselves up properly first
        logger.info(
            "[shutdown] Executor: waiting for worker exit count=%d",
            initial_count,
        )
        if wait_for_termination(
            active_procs(), timeout=envs.VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS
        ):
            logger.info_once("[shutdown] Executor: all workers exited gracefully")
            return

        # Send SIGTERM if still running
        remaining = active_procs()
        logger.warning(
            "[shutdown] Executor: workers still running after grace period; "
            "sending SIGTERM count=%d",
            len(remaining),
        )
        for p in remaining:
            p.terminate()
        if not wait_for_termination(active_procs(), 4):
            # Send SIGKILL if still running
            remaining = active_procs()
            logger.warning(
                "[shutdown] Executor: workers still running after SIGTERM; "
                "sending SIGKILL count=%d",
                len(remaining),
            )
            for p in remaining:
                p.kill()

    def shutdown(self):
        """Properly shut down the executor and its workers."""
        if not getattr(self, "shutting_down", False):
            worker_count = len(getattr(self, "workers", None) or [])
            logger.debug(
                "[shutdown] Executor: start worker_count=%d",
                worker_count,
            )
            self.shutting_down = True

            # Make sure all the worker processes are terminated first.
            if workers := getattr(self, "workers", None):
                for w in workers:
                    # Close death_writer to signal child processes to exit
                    if w.death_writer is not None:
                        w.death_writer.close()
                        w.death_writer = None
                self._ensure_worker_termination([w.proc for w in workers])

                for w in workers:
                    # Shutdown response queues
                    if w.worker_response_mq is not None:
                        w.worker_response_mq.shutdown()
                        w.worker_response_mq = None

        if rpc_broadcast_mq := getattr(self, "rpc_broadcast_mq", None):
            rpc_broadcast_mq.shutdown()
            self.rpc_broadcast_mq = None
        if response_mqs := getattr(self, "response_mqs", None):
            for mq in response_mqs:
                mq.shutdown()
            self.response_mqs = []

        logger.debug_once("[shutdown] Executor: complete")

    def check_health(self) -> None:
        self.collective_rpc("check_health", timeout=10)
        return

    def _get_output_rank(self) -> int:
        # Only returns ModelRunnerOutput from TP rank=0 and PP rank=-1
        # (the first TP worker of the last PP stage).
        # Example:
        # Assuming TP=8, PP=4, then the world_size=32
        # 0-7, PP rank 0
        # 8-15, PP rank 1
        # 16-23, PP rank 2
        # 24-31, PP rank 3
        # so world_size - tp_size = 32 - 8 = 24 should be PP rank = -1 (i.e. 3)
        return (
            self.world_size
            - self.parallel_config.tensor_parallel_size
            * self.parallel_config.prefill_context_parallel_size
        )

    @classmethod
    def supports_async_scheduling(cls) -> bool:
        return True


@dataclass(slots=True)
class UnreadyWorkerProcHandle:
    """WorkerProcess handle before READY."""

    proc: BaseProcess
    rank: int
    ready_pipe: Connection
    death_writer: Connection | None = None


@dataclass(slots=True)
class WorkerProcHandle:
    proc: BaseProcess
    rank: int
    # The worker process writes to this MQ in single-node mode
    worker_response_mq: MessageQueue | None
    # This is only non empty on driver node,
    # the peer worker process i writes to MQ
    # `peer_worker_response_mqs[i]`
    peer_worker_response_mqs: list[MessageQueue | None]
    death_writer: Connection | None = None

    @classmethod
    def from_unready_handle(
        cls,
        unready_handle: UnreadyWorkerProcHandle,
        worker_response_mq: MessageQueue | None,
        peer_worker_response_mqs: list[MessageQueue | None],
    ) -> "WorkerProcHandle":
        return cls(
            proc=unready_handle.proc,
            rank=unready_handle.rank,
            worker_response_mq=worker_response_mq,
            peer_worker_response_mqs=peer_worker_response_mqs,
            death_writer=unready_handle.death_writer,
        )


class WorkerProc:
    """Wrapper that runs one Worker in a separate process."""

    READY_STR = "READY"
    rpc_broadcast_mq: MessageQueue | None
    worker_response_mq: MessageQueue | None

    def _init_message_queues(
        self, input_shm_handle: Handle, vllm_config: VllmConfig
    ) -> None:
        if vllm_config.parallel_config.nnodes_within_dp == 1:
            # Initialize MessageQueue for receiving SchedulerOutput
            self.rpc_broadcast_mq = MessageQueue.create_from_handle(
                input_shm_handle, self.worker.rank
            )

            # Initializes a message queue for sending the model output
            self.worker_response_mq = MessageQueue(1, 1)
            self.peer_response_handles = []
        else:
            # Initialize remote MessageQueue for receiving SchedulerOutput across nodes
            self.rpc_broadcast_mq = get_inner_dp_world_group().create_mq_broadcaster(
                external_writer_handle=input_shm_handle,
                # Since there is external_writer_handle from executor proc,
                # where the ready signal from actual writer is sent out of the
                # create_mq_broadcaster method and after this setup, we make it
                # non blocking. The handshake will be triggered when
                # worker.rpc_broadcast_mq.wait_until_ready() is called
                blocking=False,
            )
            # Initializes remote message queue for sending the model output to the
            # driver worker, exposing peer_response_handles for driver worker
            # that include handles for all ranks
            self.worker_response_mq, self.peer_response_handles = (
                get_inner_dp_world_group().create_single_reader_mq_broadcasters(
                    reader_rank_in_group=0
                )
            )

    @instrument(span_name="Worker init")
    def __init__(
        self,
        vllm_config: VllmConfig,
        local_rank: int,
        rank: int,
        distributed_init_method: str,
        input_shm_handle: Handle,
        shared_worker_lock: LockType,
        is_driver_worker: bool,
    ):
        self.rank = rank
        wrapper = WorkerWrapperBase(rpc_rank=local_rank, global_rank=rank)
        # TODO: move `init_worker` to executor level as a collective rpc call
        all_kwargs: list[dict] = [
            {} for _ in range(vllm_config.parallel_config.world_size)
        ]
        all_kwargs[local_rank] = {
            "vllm_config": vllm_config,
            "local_rank": local_rank,
            "rank": rank,
            "distributed_init_method": distributed_init_method,
            "is_driver_worker": is_driver_worker,
            "shared_worker_lock": shared_worker_lock,
        }
        wrapper.init_worker(all_kwargs)
        self.worker = wrapper

        self.setup_proc_title_and_log_prefix(
            enable_ep=vllm_config.parallel_config.enable_expert_parallel
        )

        # Load model
        self.worker.init_device()
        # Update process title now that parallel groups are initialized
        self.setup_proc_title_and_log_prefix(
            enable_ep=vllm_config.parallel_config.enable_expert_parallel
        )
        if envs.VLLM_ELASTIC_EP_SCALE_UP_LAUNCH:
            self.worker.elastic_ep_execute("load_model")
        else:
            self.worker.load_model()

        scheduler_config = vllm_config.scheduler_config
        self.use_async_scheduling = scheduler_config.async_scheduling
        if self.use_async_scheduling:
            self.async_output_queue: queue.Queue = queue.Queue()
            self.async_output_copy_thread = Thread(
                target=self.async_output_busy_loop,
                daemon=True,
                name="WorkerAsyncOutputCopy",
            )
            self.async_output_copy_thread.start()

        # Set block size based on the attention backends
        current_platform.update_block_size_for_backend(vllm_config)

        # Initialize message queues after init_device() since multi-node setups
        # (nnodes_within_dp > 1) require distributed groups to be initialized
        self._init_message_queues(input_shm_handle, vllm_config)

        # Enable environment variable cache (e.g. assume no more
        # environment variable overrides after this point)
        enable_envs_cache()

    @staticmethod
    def make_worker_process(
        vllm_config: VllmConfig,
        local_rank: int,
        rank: int,
        distributed_init_method: str,
        input_shm_handle,  # Receive SchedulerOutput
        shared_worker_lock: LockType,
        is_driver_worker: bool,
        inherited_fds: list[int] | None = None,
    ) -> UnreadyWorkerProcHandle:
        context = get_mp_context()
        # Ready pipe to communicate readiness from child to parent
        ready_reader, ready_writer = context.Pipe(duplex=False)
        # Death pipe to let child detect parent process exit
        death_reader, death_writer = context.Pipe(duplex=False)
        if inherited_fds is not None:
            inherited_fds = inherited_fds.copy()
            inherited_fds.extend((ready_reader.fileno(), death_writer.fileno()))
        process_kwargs = {
            "vllm_config": vllm_config,
            "local_rank": local_rank,
            "rank": rank,
            "distributed_init_method": distributed_init_method,
            "input_shm_handle": input_shm_handle,
            "ready_pipe": ready_writer,
            "death_pipe": death_reader,
            "shared_worker_lock": shared_worker_lock,
            "is_driver_worker": is_driver_worker,
            # Have the worker close parent end of this worker's pipes too
            "inherited_fds": inherited_fds if inherited_fds is not None else [],
        }
        # Run EngineCore busy loop in background process.
        proc = context.Process(
            target=WorkerProc.worker_main,
            kwargs=process_kwargs,
            name=f"VllmWorker-{rank}",
            daemon=True,
        )

        # Apply NUMA binding if configured
        with numa_utils.configure_subprocess(
            vllm_config, local_rank, process_kind="worker"
        ):
            proc.start()

        # Close child ends of pipes here in the parent
        ready_writer.close()
        death_reader.close()
        # Keep death_writer open in parent - when parent exits,
        # death_reader in child will get EOFError
        return UnreadyWorkerProcHandle(proc, rank, ready_reader, death_writer)

    @staticmethod
    def wait_for_response_handle_ready(
        handles: dict[str, Any], proc_handle: UnreadyWorkerProcHandle
    ) -> WorkerProcHandle:
        response_handle = handles["handle"]
        worker_response_mq: MessageQueue | None = None
        if len(response_handle.local_reader_ranks) > 0:
            worker_response_mq = MessageQueue.create_from_handle(response_handle, 0)
        peer_response_handles = handles["peer_response_handles"]
        peer_worker_response_mqs = [
            MessageQueue.create_from_handle(handle, -1)
            if handle.remote_subscribe_addr is not None
            else None
            for handle in peer_response_handles
        ]
        return WorkerProcHandle.from_unready_handle(
            proc_handle,
            worker_response_mq,
            peer_worker_response_mqs=peer_worker_response_mqs,
        )

    @staticmethod
    def wait_for_ready(
        unready_proc_handles: list[UnreadyWorkerProcHandle],
    ) -> list[WorkerProcHandle]:
        e = Exception(
            "WorkerProc initialization failed due to an exception in a "
            "background process. See stack trace for root cause."
        )

        pipes = {handle.ready_pipe: handle for handle in unready_proc_handles}
        ready_proc_handles: list[WorkerProcHandle | None] = [None] * len(
            unready_proc_handles
        )
        while pipes:
            ready = multiprocessing.connection.wait(pipes.keys())
            for pipe in ready:
                assert isinstance(pipe, Connection)
                try:
                    # Wait until the WorkerProc is ready.
                    unready_proc_handle = pipes.pop(pipe)
                    response: dict[str, Any] = pipe.recv()
                    if response["status"] != "READY":
                        raise e

                    idx = unready_proc_handle.rank % len(ready_proc_handles)
                    ready_proc_handles[idx] = WorkerProc.wait_for_response_handle_ready(
                        response, unready_proc_handle
                    )
                except EOFError:
                    e.__suppress_context__ = True
                    raise e from None

                finally:
                    # Close connection.
                    pipe.close()

        return cast(list[WorkerProcHandle], ready_proc_handles)

    def shutdown(self):
        if self.rpc_broadcast_mq is not None:
            self.rpc_broadcast_mq.shutdown()
        if self.worker_response_mq is not None:
            self.worker_response_mq.shutdown()
        self.worker.shutdown()
        self.rpc_broadcast_mq = None
        self.worker_response_mq = None
        destroy_model_parallel()
        destroy_distributed_environment()

    def monitor_death_pipe(
        self, death_pipe, shutdown_requested: threading.Event, dump_on_termination: bool
    ):
        if death_pipe is None:
            return

        def death_pipe_monitor(queues_to_shutdown: list[MessageQueue]):
            try:
                # This will block until parent process exits (pipe closes)
                death_pipe.recv()
            except EOFError:
                logger.info_once("Parent process exited, terminating worker queues")
                if dump_on_termination:
                    get_watch_dog().handle_failure("shutdown")
                shutdown_requested.set()
                for mq in queues_to_shutdown:
                    if mq is not None:
                        mq.shutdown()
            except Exception as e:
                logger.warning("Death monitoring error: %s", e)

        # Pass queue references directly to avoid gc issues if passing self
        Thread(
            target=death_pipe_monitor,
            args=([self.rpc_broadcast_mq, self.worker_response_mq],),
            daemon=True,
            name="DeathPipeMonitor",
        ).start()

    @staticmethod
    def worker_main(*args, **kwargs):
        """Worker initialization and execution loops.
        This runs a background process"""
        vllm_config = kwargs["vllm_config"]
        if logging_config := getattr(vllm_config, "logging_config", None):
            configure_logging(logging_config)

        # Signal handler used for graceful termination.
        # SystemExit exception is only raised once to allow this and worker
        # processes to terminate without error
        shutdown_requested = threading.Event()

        def signal_handler(signum, frame):
            nonlocal shutdown_requested
            if not shutdown_requested.is_set():
                shutdown_requested.set()
                logger.debug(
                    "WorkerProc handling signal %d, raising SystemExit", signum
                )
                if (
                    signum == signal.SIGTERM
                    and vllm_config.watchdog_config.dump_on_termination
                ):
                    get_watch_dog().handle_failure(signal.Signals(signum).name)
                raise SystemExit()

        # Either SIGTERM or SIGINT will terminate the worker
        signal.signal(signal.SIGTERM, signal_handler)
        signal.signal(signal.SIGINT, signal_handler)

        # Publish the logical-to-physical mapping early so topology helpers
        # work before init_device (needed by set_worker_net_device below).
        assigned_physical_gpu_ids = (
            vllm_config.parallel_config.assigned_physical_gpu_ids
        )
        if assigned_physical_gpu_ids is not None:
            from vllm.platforms.interface import set_assigned_physical_gpu_ids

            set_assigned_physical_gpu_ids(
                assigned_physical_gpu_ids,
                vllm_config.parallel_config.assigned_visible_device_ids,
            )

        # Set net device env vars for the worker if VLLM_GPU_NIC_PCIE_MAPPING is set
        set_worker_net_device(kwargs.get("local_rank", 0), kwargs["vllm_config"])

        worker = None
        ready_writer = kwargs.pop("ready_pipe")
        death_pipe = kwargs.pop("death_pipe", None)

        # Close inherited pipes from parent (incl. other worker pipes)
        # Explicitly passing in existing pipes and closing them makes the pipe
        # behave when using fork. Otherwise, a hidden reference to the pipes
        # exist in the child process and prevents EOF closure.
        for fd in kwargs.pop("inherited_fds", []):
            try:
                os.close(fd)
            except Exception as e:
                logger.warning("Error closing inherited connection: %s: %s", type(e), e)

        try:
            # Initialize tracer
            rank = kwargs.get("rank", 0)
            maybe_init_worker_tracer(
                instrumenting_module_name="vllm.worker",
                process_kind="worker",
                process_name=f"Worker_{rank}",
            )

            worker = WorkerProc(*args, **kwargs)
            assert worker.worker_response_mq is not None
            if kwargs["vllm_config"].parallel_config.numa_bind:
                numa_utils.log_current_affinity_state(f"Worker_{worker.rank}")

            worker.monitor_death_pipe(
                death_pipe,
                shutdown_requested,
                vllm_config.watchdog_config.dump_on_termination,
            )

            # Send READY once we know everything is loaded
            ready_writer.send(
                {
                    "status": WorkerProc.READY_STR,
                    "handle": worker.worker_response_mq.export_handle(),
                    "peer_response_handles": worker.peer_response_handles,
                }
            )

            # Ensure message queues are ready. Will deadlock if re-ordered.
            # Must be kept consistent with the Executor
            if worker.rpc_broadcast_mq is not None:
                worker.rpc_broadcast_mq.wait_until_ready()
            worker.worker_response_mq.wait_until_ready()
            ready_writer.close()
            ready_writer = None

            start_watch_dog(f"worker_{rank}", vllm_config.watchdog_config, logger)
            worker.worker_busy_loop()

        except Exception:
            # NOTE: if an Exception arises in busy_loop, we send
            # a FAILURE message over the MQ RPC to notify the Executor,
            # which triggers system shutdown.
            # TODO(rob): handle case where the MQ itself breaks.

            if ready_writer is not None:
                logger.exception("WorkerProc failed to start.")
            elif shutdown_requested.is_set():
                logger.debug_once(
                    "[shutdown] WorkerProc: exiting after shutdown request"
                )
            else:
                logger.exception("WorkerProc failed.")

            # The parent sends a SIGTERM to all worker processes if
            # any worker dies. Set this value so we don't re-throw
            # SystemExit() to avoid zmq exceptions in __del__.
            shutdown_requested.set()

        except SystemExit as e:
            # SystemExit is raised on SIGTERM or SIGKILL, which usually indicates that
            # the graceful shutdown process did not succeed
            if shutdown_requested.is_set():
                logger.debug_once(
                    "[shutdown] WorkerProc: terminated by shutdown signal"
                )
            else:
                logger.warning("WorkerProc was terminated")
            # SystemExit must never be ignored
            raise e

        finally:
            if ready_writer is not None:
                ready_writer.close()
            if death_pipe is not None:
                death_pipe.close()
            # Clean up once worker exits busy loop
            if worker is not None:
                worker.shutdown()

    class ResponseStatus(Enum):
        SUCCESS = auto()
        FAILURE = auto()
        FAILURE_WITH_KV_OUTPUT = auto()

    def enqueue_output(self, output: Any, call_id: int = 0):
        """Prepares output from the worker and enqueues it to the
        worker_response_mq. If the output is an Exception, it is
        converted to a FAILURE response.
        """
        if isinstance(output, AsyncModelRunnerOutput):
            try:
                output = output.get_output()
            except Exception as e:
                logger.exception("Error getting async model runner output")
                kv_connector_output = output.get_kv_connector_output()
                if (
                    kv_connector_output is not None
                    and not kv_connector_output.is_empty()
                ):
                    output = ExceptionWithKVConnectorOutput(str(e), kv_connector_output)
                else:
                    output = e

        if isinstance(output, ExceptionWithKVConnectorOutput):
            result: tuple[int, WorkerProc.ResponseStatus, Any] = (
                call_id,
                WorkerProc.ResponseStatus.FAILURE_WITH_KV_OUTPUT,
                (str(output), output.kv_connector_output),
            )
        elif isinstance(output, Exception):
            result = (call_id, WorkerProc.ResponseStatus.FAILURE, str(output))
        else:
            result = (call_id, WorkerProc.ResponseStatus.SUCCESS, output)
        if (response_mq := self.worker_response_mq) is not None:
            response_mq.enqueue(result)

    def handle_output(self, output: Any, call_id: int = 0):
        """Handles output from the worker. If async scheduling is enabled,
        it is passed to the async_output_busy_loop thread. Otherwise, it is
        enqueued directly to the worker_response_mq.
        """
        if self.use_async_scheduling:
            self.async_output_queue.put((call_id, output))
        else:
            self.enqueue_output(output, call_id)

    def async_output_busy_loop(self):
        """Entrypoint for the thread which handles outputs asynchronously."""
        # set device to the worker device for the thread.
        # a thread will not inherit the context of the main thread.
        # when calling any cuda runtime functions, it will implicitly
        # create a new cuda context on device 0, consuming extra memory.
        # here we set the device to the worker device for the thread,
        # enforcing the context to be the same as the main thread.
        from vllm.platforms import current_platform

        if hasattr(self.worker, "device"):
            current_platform.set_device(self.worker.device)

        while True:
            call_id, output = self.async_output_queue.get()
            self.enqueue_output(output, call_id)

    def worker_busy_loop(self):
        """Main busy loop for Multiprocessing Workers."""
        rpc_mq = self.rpc_broadcast_mq
        watch_dog = get_watch_dog()
        assert rpc_mq is not None
        while True:
            # Poll for finished KV transfers until the next RPC arrives.
            while (poll_time := self.worker.next_kv_transfer_poll_time()) is not None:
                rpc_mq.spin_until_readable((), poll_time)
                if rpc_mq.shutting_down or rpc_mq.readable():
                    break
                watch_dog.feed()
                self.worker.poll_kv_transfers()
            with watch_dog.disable():
                rpc_request = rpc_mq.dequeue(indefinite=True)
            self._execute_worker_rpc(rpc_request)
            del rpc_request

    def _execute_worker_rpc(
        self,
        rpc_request: tuple[
            int, str | bytes, tuple[Any, ...], dict[str, Any], int | None
        ],
    ) -> None:
        """Execute one RPC in a separate frame from the dequeue loop."""
        call_id, method, args, kwargs, output_rank = rpc_request
        try:
            if isinstance(method, str):
                func = getattr(self.worker, method)
            elif isinstance(method, bytes):
                func = partial(cloudpickle.loads(method), self.worker)

            watchdog = get_watch_dog()
            watchdog.feed()
            output = func(*args, **kwargs)
            # Feed again: the RPC itself may run close to the watchdog
            # timeout, so the pre-call feed can go stale while the result
            # is serialized/enqueued in handle_output().
            watchdog.feed()

            if output_rank is None or self.rank == output_rank:
                self.handle_output(output, call_id)
        except Exception as e:
            # Notes have been introduced in python 3.11
            if hasattr(e, "add_note"):
                e.add_note(traceback.format_exc())
            logger.exception("WorkerProc hit an exception.")
            # enqueue_output converts the exception to a FAILURE response
            # containing its string representation before transport.
            if output_rank is None or self.rank == output_rank:
                self.handle_output(e, call_id)

    @staticmethod
    def setup_proc_title_and_log_prefix(enable_ep: bool) -> None:
        # Check if parallel groups are initialized first
        if not model_parallel_is_initialized():
            # Parallel groups not yet initialized, use default process name
            set_process_title(name="Worker")
            decorate_logs("Worker")
            return

        dp_size = get_dp_group().world_size
        dp_rank = get_dp_group().rank_in_group
        pp_size = get_pp_group().world_size
        pp_rank = get_pp_group().rank_in_group
        pcp_size = get_pcp_group().world_size
        pcp_rank = get_pcp_group().rank_in_group
        tp_size = get_tp_group().world_size
        tp_rank = get_tp_group().rank_in_group
        dcp_size = get_dcp_group().world_size
        dcp_rank = get_dcp_group().rank_in_group
        process_name = "Worker"
        if dp_size > 1:
            process_name += f"_DP{dp_rank}"
        if pp_size > 1:
            process_name += f"_PP{pp_rank}"
        if pcp_size > 1:
            process_name += f"_PCP{pcp_rank}"
        if tp_size > 1:
            process_name += f"_TP{tp_rank}"
        if dcp_size > 1:
            process_name += f"_DCP{dcp_rank}"
        if enable_ep:
            ep_rank = get_ep_group().rank_in_group
            process_name += f"_EP{ep_rank}"
        set_process_title(name=process_name)
        decorate_logs(process_name)


def set_multiprocessing_worker_envs(local_world_size: int = 1):
    """Set up environment variables that should be used when there are workers
    in a multiprocessing environment. This should be called by the parent
    process before worker processes are created"""
    _maybe_force_spawn()

    if current_platform.is_cpu() or "OMP_NUM_THREADS" in os.environ:
        return

    # Choose the workers' thread count here, before they start, since a worker
    # must not set its own: `torch.set_num_threads()` spawns the thread pool
    # eagerly, and doing that part way through a worker's startup either races
    # the dlopen of shared objects or, in a forked worker, deadlocks (libgomp
    # is not fork-safe).
    num_threads = startup_omp_num_threads(local_world_size)
    os.environ["OMP_NUM_THREADS"] = str(num_threads)
    os.environ[OMP_NUM_THREADS_SET_BY_VLLM] = "1"

    # A spawned worker picks the count up from the environment when it imports
    # torch. A forked worker instead inherits it from this process, so set it
    # here too. This is safe as long as we don't *use* the pool before forking:
    # a forked child whose parent had run a parallel region deadlocks, whereas
    # one whose parent merely sized the pool does not.
    torch.set_num_threads(num_threads)
    logger.debug(
        "Set OMP_NUM_THREADS=%d for %d worker process(es).",
        num_threads,
        local_world_size,
    )
