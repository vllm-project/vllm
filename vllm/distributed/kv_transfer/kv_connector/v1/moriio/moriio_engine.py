# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import threading
import time
from collections import OrderedDict, defaultdict
from collections.abc import Iterable
from math import ceil
from queue import Empty, Queue
from typing import TYPE_CHECKING, Any
from weakref import ref as weakref_ref

import msgpack
import torch
import zmq

from vllm.logger import init_logger
from vllm.utils.network_utils import (
    make_zmq_path,
    make_zmq_socket,
)

if TYPE_CHECKING:
    from mori.io import BackendType

from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_common import (
    ROLE,
    FatalTransferError,
    HandshakeError,
    LayerTransferPlan,
    MoRIIOAgentMetadata,
    MoRIIOConstants,
    MoRIIOError,
    MoRIIOTransferAck,
    RemoteAllocInfo,
    ReqMeta,
    TransferBatchState,
    TransferError,
    TransferId,
    WriteTask,
    WriteTransferState,
    fold_local_rank,
    get_port_offset,
    get_role,
    pod_index,
    supports_zero_submit_abort,
    zmq_ctx,
)
from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_tp_mapping import (
    dcp_write_runs,
)

if TYPE_CHECKING:
    from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_connector import (
        MoRIIOConnectorWorker,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_tp_mapping import (
        MoRIIOWriteTPMapping,
        WriteTarget,
    )

logger = init_logger(__name__)
try:
    from mori.io import (
        BackendType,
        EngineDesc,
        IOEngine,
        MemoryDesc,
        PollCqMode,
        RdmaBackendConfig,
        XgmiBackendConfig,
    )

    logger.info("MoRIIO is available")
except ImportError:
    logger.error("MoRIIO is not available")

try:
    from mori.io import StatusCode
except ImportError:
    StatusCode = None

"""Write task execution logic for MoRIIO connector."""


_MAX_TERMINAL_TRANSFER_IDS = 4096
_NATIVE_WAIT_SLICE_S = 0.01


WriteGeometryKey = tuple[tuple[int, ...], tuple[int, ...], torch.dtype]


def _get_write_geometry_key(kv_cache: torch.Tensor) -> WriteGeometryKey:
    return (tuple(kv_cache.shape), tuple(kv_cache.stride()), kv_cache.dtype)


class MoRIIOWriter:
    """Handles write operations for KV cache transfers.

    WRITE mode state machine:
    D sends destination block allocation, P schedules one write per layer
    after the layer CUDA event, P seals the scheduled write count after
    forward, then P notifies D and releases P blocks after all scheduled
    writes complete.
    """

    def __init__(self, worker: "MoRIIOConnectorWorker"):
        """Initialize the writer.

        Args:
            worker: Reference to the parent worker

        """
        self._worker_ref: weakref_ref[MoRIIOConnectorWorker] = weakref_ref(worker)
        self._write_task_q: Queue[WriteTask] = Queue()
        self._write_worker_started = False
        self._write_worker_lock = threading.Lock()
        self._write_state_lock = threading.Lock()
        self._deferred_tasks: list[WriteTask] = []
        self._scheduled_writes: dict[TransferId, int] = defaultdict(int)
        self._scheduled_layers: dict[TransferId, set[str]] = defaultdict(set)
        self._sealed_writes: dict[TransferId, int] = {}
        # Transfers whose handshake failed.
        self._unconnected: set[TransferId] = set()
        self._transfer_states: dict[TransferId, WriteTransferState] = {}
        self._defer_timeout = worker.moriio_config.defer_timeout

    @property
    def worker(self) -> "MoRIIOConnectorWorker":
        """Get the worker instance.

        Returns:
            The parent worker instance

        Raises:
            RuntimeError: If worker has been garbage collected

        """
        worker = self._worker_ref()
        if worker is None:
            raise RuntimeError("Parent worker has been garbage collected")
        return worker

    def ensure_worker_started(self) -> None:
        """Ensure the background write worker is running."""
        if self._write_worker_started:
            return
        self._write_worker_started = True
        with self._write_worker_lock:
            thread = threading.Thread(
                target=self._write_worker_loop, daemon=True, name="moriio-write-worker"
            )
            thread.start()
            logger.info("Started MoRIIO write worker thread")

    def schedule_write(self, task: WriteTask) -> bool:
        """Schedule a write task.

        Args:
            task: The write task to schedule

        """
        self.ensure_worker_started()
        if task.transfer_state is not None and task.transfer_state.cancelled:
            return False
        if self._is_transfer_terminal(task.transfer_id):
            return False

        with self._write_state_lock:
            if self._is_transfer_terminal(task.transfer_id):
                return False
            if task.layer_name in self._scheduled_layers[task.transfer_id]:
                return False
            if supports_zero_submit_abort(
                self.worker.world_size, task.remote_tp_size or 0, self.worker.pp_size
            ):
                task.transfer_state = self._transfer_states.setdefault(
                    task.transfer_id, task.transfer_state or WriteTransferState()
                )
                if task.transfer_state.cancelled:
                    return False
            self._scheduled_layers[task.transfer_id].add(task.layer_name)
            self._scheduled_writes[task.transfer_id] += 1
        self._write_task_q.put(task)
        return True

    def bind_transfer(self, meta: ReqMeta) -> bool:
        """Bind asynchronous handshake metadata to the same submission gate."""
        with self._write_state_lock:
            if meta.transfer_state is not None and meta.transfer_state.cancelled:
                return False
            if self._is_transfer_terminal(meta.transfer_id):
                return False
            meta.transfer_state = self._transfer_states.setdefault(
                meta.transfer_id, meta.transfer_state or WriteTransferState()
            )
            return not meta.transfer_state.cancelled

    def abort_before_write(self, request_id: str, meta: ReqMeta) -> bool:
        """Release an aborted transfer only if no transport submit has started.

        A submit attempt is irreversible here: even an exception can leave
        partially posted writes. Such transfers keep their existing completion
        path and receive no failure notification from this method.
        """
        if not supports_zero_submit_abort(
            self.worker.world_size, meta.tp_size, self.worker.pp_size
        ):
            return False
        endpoints = [
            self._resolve_notify_endpoint(meta, rank)
            for rank in range(max(meta.remote_dp_size, 1))
        ]
        wrapper = self.worker.moriio_wrapper
        with self._write_state_lock:
            state = self._transfer_states.get(meta.transfer_id)
            if state is not None and state.submit_started:
                return False
            info = wrapper.done_remote_allocate_req_dict.get(meta.transfer_id)
            if info is not None and info.completion_notified:
                return False
            with wrapper.lock:
                if wrapper._is_transfer_terminal_locked(meta.transfer_id):
                    return False
                if state is not None:
                    # Queued tasks retain this object even after the bounded
                    # terminal-ID history forgets this transfer.
                    state.cancelled = True
                wrapper._mark_transfer_terminal_locked(meta.transfer_id)
                wrapper.done_remote_allocate_req_dict.pop(meta.transfer_id, None)
                wrapper.done_req_ids.append(MoRIIOTransferAck(meta.transfer_id))
        self._clear_transfer_state(meta.transfer_id)
        for host, port in endpoints:
            try:
                wrapper.send_notify(
                    meta.transfer_id, host, port, message_type="write_failed"
                )
            except Exception:
                logger.exception("Failed to notify aborted WRITE %s", meta.transfer_id)
        logger.debug("Cancelled unsubmitted WRITE for request %s", request_id)
        return True

    def is_scheduled(self, transfer_id: TransferId, layer_name: str) -> bool:
        with self._write_state_lock:
            return layer_name in self._scheduled_layers.get(transfer_id, set())

    def mark_unconnected(self, transfer_id: TransferId) -> None:
        """Record that a transfer's handshake failed. Its writes still go to
        decode ranks that are connected; otherwise the transfer fails."""
        with self._write_state_lock:
            # A handshake callback may run after the transfer has ended.
            if not self._is_transfer_terminal(transfer_id):
                self._unconnected.add(transfer_id)

    def is_unconnected(self, transfer_id: TransferId) -> bool:
        with self._write_state_lock:
            return transfer_id in self._unconnected

    def may_handshake(self, transfer_id: TransferId) -> bool:
        with self._write_state_lock:
            return transfer_id not in self._unconnected and not (
                self._is_transfer_terminal(transfer_id)
            )

    def ack_refused_transfers(self, transfer_ids: Iterable[TransferId]) -> None:
        """Ack each transfer that ended before this step.

        Every write of such a transfer is refused, so no completion, failure or
        timeout acks its request. `resolve_moriio_transfer_ack` drops a
        duplicate of a release. Re-marking it keeps the refusal from being
        evicted while the request can still schedule writes.
        """
        wrapper = self.worker.moriio_wrapper
        with wrapper.lock:
            for transfer_id in set(transfer_ids):
                if wrapper._is_transfer_terminal_locked(transfer_id):
                    wrapper._mark_transfer_terminal_locked(transfer_id)
                    wrapper.done_req_ids.append(MoRIIOTransferAck(transfer_id))

    def seal_pending_transfers(self) -> None:
        """Seal expected WRITE counts after the model forward has run.

        `save_kv_layer` is only invoked for attention layers whose backend uses
        the standard KV connector hook. Hybrid models can register more KV
        cache tensors than the number of hooks that fire in a forward, so WRITE
        completion must be based on the tasks actually queued for the transfer.
        """
        pending: list[tuple[TransferId, RemoteAllocInfo]] = []
        with self._write_state_lock:
            for transfer_id, write_count in self._scheduled_writes.items():
                if transfer_id in self._sealed_writes:
                    continue
                self._sealed_writes[transfer_id] = write_count
                request_info = (
                    self.worker.moriio_wrapper.done_remote_allocate_req_dict.get(
                        transfer_id
                    )
                )
                if request_info is not None:
                    request_info.writes_expected = write_count
                    pending.append((transfer_id, request_info))

        for transfer_id, request_info in pending:
            self._finalize_if_complete(transfer_id, request_info)

    def _write_worker_loop(self) -> None:
        """Main loop for the write worker thread."""
        while True:
            # Process deferred tasks first
            self._process_deferred_tasks()

            # Get new task
            try:
                task = self._write_task_q.get(timeout=0.01)
            except Empty:
                continue

            if task.transfer_state is not None and task.transfer_state.cancelled:
                continue
            if self._is_transfer_terminal(task.transfer_id):
                self._clear_transfer_state(task.transfer_id, task.transfer_state)
                continue

            # Check if remote blocks are ready
            if not self._is_remote_ready(task):
                # task.retry_count += 1
                self._deferred_tasks.append(task)
                # logger.debug(
                #     "Deferred task for request %s (retry %d)",
                #     task.request_id, task.retry_count
                # )
                continue

            # Execute the task
            try:
                self._execute_write_task(task)
            except Exception:
                logger.exception(
                    "Write task failed for request %s, marking done",
                    task.request_id,
                )
                self._mark_request_done(task.transfer_id)

    def _process_deferred_tasks(self) -> None:
        """Process tasks that were previously deferred."""
        if not self._deferred_tasks:
            return

        defer_timeout = self._defer_timeout
        now = time.perf_counter()
        still_deferred: list[WriteTask] = []

        for task in self._deferred_tasks:
            if task.transfer_state is not None and task.transfer_state.cancelled:
                continue
            if self._is_transfer_terminal(task.transfer_id):
                self._clear_transfer_state(task.transfer_id, task.transfer_state)
                continue
            if self._is_remote_ready(task):
                try:
                    self._execute_write_task(task)
                except Exception:
                    logger.exception(
                        "Deferred write task failed for request %s, marking done",
                        task.request_id,
                    )
                    self._mark_request_done(task.transfer_id)
            elif (
                now - task.enqueue_time > defer_timeout
                and self.worker.moriio_wrapper.fail_unallocated_write(task.transfer_id)
            ):
                self._notify_write_failed(task, now - task.enqueue_time)
            else:
                still_deferred.append(task)

        self._deferred_tasks = still_deferred

    def _notify_write_failed(self, task: WriteTask, age: float) -> None:
        self._clear_transfer_state(task.transfer_id)
        logger.error(
            "Deferred write task for request %s timed out after %.1fs waiting "
            "for remote blocks",
            task.request_id,
            age,
        )
        self._send_write_failed(task)

    def _send_write_failed(
        self, task: WriteTask, decode_dp_rank: int | None = None
    ) -> None:
        # Decode ranks that do not own the request drop the message.
        decode_dp_ranks = (
            range(max(task.remote_dp_size, 1))
            if decode_dp_rank is None
            else (decode_dp_rank,)
        )
        for dp_rank in decode_dp_ranks:
            endpoints = self._resolve_notify_endpoints(task, dp_rank)
            for (remote_ip, remote_port), num_writers in endpoints.items():
                try:
                    self.worker.moriio_wrapper.send_notify(
                        task.transfer_id,
                        remote_ip,
                        remote_port,
                        message_type="write_failed",
                        message_fields=self._writer_fields(num_writers),
                    )
                except Exception:
                    logger.exception(
                        "Failed to notify decode DP rank %d that transfer %s failed",
                        dp_rank,
                        task.transfer_id,
                    )

    def _clear_transfer_state(
        self, transfer_id: TransferId, owner: WriteTransferState | None = None
    ) -> None:
        """Drop a transfer's write state, unless `owner` no longer holds it."""
        with self._write_state_lock:
            if owner is not None and self._transfer_states.get(transfer_id) not in (
                None,
                owner,
            ):
                return
            self._scheduled_writes.pop(transfer_id, None)
            self._scheduled_layers.pop(transfer_id, None)
            self._sealed_writes.pop(transfer_id, None)
            self._unconnected.discard(transfer_id)
            state = self._transfer_states.pop(transfer_id, None)
            if state is not None:
                state.cancelled = True

    def _is_transfer_terminal(self, transfer_id: TransferId) -> bool:
        wrapper = self.worker.moriio_wrapper
        with wrapper.lock:
            return wrapper._is_transfer_terminal_locked(transfer_id)

    def _mark_request_done(self, transfer_id: str) -> None:
        """Release a failed transfer's source blocks exactly once.

        Decode is not notified here: after a possible submit, telling it to
        reuse its blocks needs a transport fence this path does not have.
        """
        wrapper = self.worker.moriio_wrapper
        with self._write_state_lock:
            state = self._transfer_states.get(transfer_id)
            with wrapper.lock:
                terminal = wrapper._is_transfer_terminal_locked(transfer_id)
                if not terminal:
                    if state is not None:
                        state.cancelled = True
                    wrapper.done_req_ids.append(MoRIIOTransferAck(transfer_id))
                    wrapper.done_remote_allocate_req_dict.pop(transfer_id, None)
                    wrapper._mark_transfer_terminal_locked(transfer_id)
        # An ended transfer was acked already, but its write state still goes.
        self._clear_transfer_state(transfer_id, state)

    def _is_remote_ready(self, task: WriteTask) -> bool:
        """Check if remote blocks are allocated for this task.

        Args:
            task: The write task

        Returns:
            True if remote blocks are ready

        """
        return (
            task.transfer_id in self.worker.moriio_wrapper.done_remote_allocate_req_dict
        )

    def _get_remote_alloc_info(self, transfer_id: str) -> RemoteAllocInfo:
        """Get remote allocation info for a request.

        Args:
            transfer_id:TransferId The request ID

        Returns:
            Remote allocation information

        Raises:
            KeyError: If allocation info is missing

        """
        try:
            return self.worker.moriio_wrapper.done_remote_allocate_req_dict[transfer_id]
        except KeyError as e:
            raise KeyError(
                f"Remote allocation info missing for transfer {transfer_id}"
            ) from e

    def _execute_write_task(self, task: WriteTask) -> None:
        """Execute a single write task.

        Args:
            task: The write task to execute

        """
        with self._write_state_lock:
            if task.transfer_state is not None and task.transfer_state.cancelled:
                return
            request_info = self._get_remote_alloc_info(task.transfer_id)
            request_info.completion_request_id = task.request_id
            # Remember the destination engine so a transport failure can
            # invalidate exactly this peer's cached sessions.
            request_info.dst_engine_id = task.dst_engine_id
            # Resolve the final notify endpoints under the lock so finalize
            # only reads them.
            notify_targets = self._resolve_notify_endpoints(
                task, request_info.decode_dp_rank
            )
            if task.tp_mapping is None:
                (
                    request_info.completion_remote_ip,
                    request_info.completion_notify_port,
                ) = next(iter(notify_targets))
            else:
                request_info.completion_notify_targets.update(notify_targets)
                request_info.completion_targets_resolved = True
            if task.transfer_id in self._sealed_writes:
                request_info.writes_expected = self._sealed_writes[task.transfer_id]

        if request_info.block_ids is None:
            logger.debug(
                "Request remote block IDs not ready:request_id = %s, transfer_id = %s",
                task.request_id,
                task.transfer_id,
            )
            return

        is_mamba = self.worker._is_mamba_layer(task.layer_name)
        layer_mapping = task.tp_mapping
        if task.tp_mapping is not None and not is_mamba:
            # Head slices follow this layer's KV-head count, which may be
            # below the model-wide one the request's targets were sized for.
            layer_mapping = self.worker._write_tp_mapping(
                task.remote_tp_size, task.layer_name
            )
        targets: list[WriteTarget | None] = []
        for target in self._write_targets(task):
            if target is not None and not is_mamba:
                assert layer_mapping is not None
                target = next(
                    (t for t in layer_mapping.targets if t.tp_rank == target.tp_rank),
                    None,
                )
                if target is None or not target.num_heads:
                    # Another producer rank writes this attention copy.
                    continue
            targets.append(target)
        engine_ids = [
            self._target_engine_id(task, request_info.decode_dp_rank, target)
            for target in targets
        ]
        if self.is_unconnected(task.transfer_id) and not all(
            engine_id in self.worker.remote_moriio_metadata for engine_id in engine_ids
        ):
            # Tell the decode ranks, so they do not wait for KV that cannot
            # arrive.
            logger.error(
                "Failing the KV transfer of request %s: the handshake with its "
                "decode instance failed",
                task.request_id,
            )
            self._mark_request_done(task.transfer_id)
            self._send_write_failed(task, request_info.decode_dp_rank)
            return

        # Wait for CUDA event
        # The attention computation of the current layer cannot
        # overlap with the kv transfer task,
        # otherwise it will cause precision issues.
        # This event is used to synchronize the kv transfer and computation tasks.
        task.event.synchronize()

        for target, target_engine_id in zip(targets, engine_ids):
            # Get or create sessions
            try:
                sessions, remote_moriio_meta = self.worker._get_built_session(
                    target_engine_id
                )
            except KeyError:
                # The peer's cached handshake metadata was invalidated by a
                # transport failure while this task was queued (a failed
                # sibling transfer on the same peer dropped it, see
                # _invalidate_peer). Nothing has been posted for this request
                # yet, so fail it cleanly: without this the KeyError only
                # freed the blocks and the consumer waited for a write_done
                # that would never come.
                logger.error(
                    "Failing the KV transfer of request %s: the cached "
                    "handshake state with %s was invalidated by a transport "
                    "failure; notifying the consumer",
                    task.request_id,
                    target_engine_id,
                )
                self._mark_request_done(task.transfer_id)
                self._send_write_failed(task, request_info.decode_dp_rank)
                return
            if is_mamba:
                plans = self._prepare_mamba_transfer_plans(
                    task, request_info, target, remote_moriio_meta, target_engine_id
                )
            else:
                plans = [
                    self._prepare_transfer_plan(
                        task,
                        request_info,
                        remote_moriio_meta,
                        remote_engine_id=target_engine_id,
                        target=target,
                        tp_mapping=layer_mapping,
                    )
                ]
            for plan in plans:
                if task.transfer_state is None:
                    statuses = self._do_layer_write(plan, sessions)
                else:
                    statuses = self._do_layer_write(plan, sessions, task.transfer_state)
                with self._write_state_lock:
                    request_info.transfer_statuses.extend(statuses)
                    request_info.bytes_written += sum(plan.transfer_sizes)

        # Finalize if all layers complete
        self._mark_write_done(task.transfer_id, request_info)

    def _prepare_transfer_plan(
        self,
        task: WriteTask,
        request_info: RemoteAllocInfo,
        remote_moriio_meta: MoRIIOAgentMetadata,
        remote_engine_id: str | None = None,
        target: "WriteTarget | None" = None,
        tp_mapping: "MoRIIOWriteTPMapping | None" = None,
    ) -> LayerTransferPlan:
        """Prepare the transfer plan for a layer.

        Args:
            task: The write task
            request_info: Remote allocation information
            remote_moriio_meta: Metadata of the remote MoRIIO agent
            remote_engine_id: Destination engine ID used to resolve remote offsets
            target: Consumer rank and head slice to write; None writes the
                whole shard
            tp_mapping: The layer's TP mapping, `target` included; defaults
                to the request's

        Returns:
            The transfer plan

        """
        layer_cache = self.worker.kv_caches[task.layer_name]
        if remote_engine_id is None:
            remote_engine_id = task.dst_engine_id
        tp_mapping = tp_mapping or task.tp_mapping
        self.worker._check_peer_block_size(task.layer_name, remote_moriio_meta)
        target_rank = -1 if target is None else target.tp_rank
        key = (task.layer_name, *_get_write_geometry_key(layer_cache), target_rank)
        offsets = request_info.transfer_offsets.get(key)
        if offsets is None:
            group = self.worker.layer_to_group[task.layer_name]
            assert request_info.block_ids is not None
            dcp_size = remote_moriio_meta.dcp_size or 1
            dcp_write = (
                dcp_size > 1
                and self.worker.dcp_size == 1
                and self.worker._peer_shards_layer(task.layer_name, remote_moriio_meta)
            )
            skip = request_info.num_skip_blocks
            if not isinstance(skip, int):
                skip = skip[group]
            # A consumer block of a DCP-sharded layer holds dcp_size producer blocks.
            local_skip = skip * dcp_size if dcp_write else skip
            local_blocks = task.local_block_ids[group][local_skip:]
            remote_blocks = request_info.block_ids[group][skip:]
            if not dcp_write:
                # A range load can end before P's last block.
                local_blocks = local_blocks[: len(remote_blocks)]
            if self.worker._has_mamba:
                # D can reserve a tail block for the token recomputed locally.
                remote_blocks = remote_blocks[: len(local_blocks)]
            runs = None
            if dcp_write:
                block_size = self.worker.layer_to_spec[task.layer_name].block_size
                run_tokens = (
                    remote_moriio_meta.cp_kv_cache_interleave_size or block_size
                )
                tp_rank = self.worker.tp_rank if target is None else target.tp_rank
                runs = dcp_write_runs(
                    local_blocks,
                    remote_blocks,
                    block_size,
                    dcp_size,
                    run_tokens,
                    tp_rank % dcp_size,
                )
                if run_tokens == block_size:
                    # Each run is a whole block.
                    local_blocks = runs.local_blocks.tolist()
                    remote_blocks = runs.remote_blocks.tolist()
                    runs = None
            if runs is not None:
                offsets = self.worker._compute_dcp_run_offsets(
                    task.layer_name,
                    runs,
                    run_tokens,
                    remote_moriio_meta,
                    remote_engine_id=remote_engine_id,
                )
            elif (
                target is None
                or tp_mapping is None
                or (
                    tp_mapping.copies_whole_block(target)
                    and self.worker._block_copy_matches_peer(
                        task.layer_name, remote_moriio_meta
                    )
                )
            ):
                offsets = self.worker._compute_block_transfer_offsets(
                    task.layer_name,
                    local_blocks,
                    remote_blocks,
                    remote_moriio_meta,
                    remote_engine_id=remote_engine_id,
                )
            else:
                offsets = self.worker._compute_head_slice_transfer_offsets(
                    task.layer_name,
                    local_blocks,
                    remote_blocks,
                    remote_moriio_meta,
                    target,
                    remote_engine_id=remote_engine_id,
                )
            request_info.transfer_offsets[key] = offsets

        # One session per registered region; attention layers map to a single
        # index (see MoRIIOConnectorWorker._region_session_indices).
        sess_idx = self.worker._region_session_indices(task.layer_name)[0]

        local_off, remote_off, sizes = offsets

        return LayerTransferPlan(
            request_id=task.request_id,
            transfer_id=task.transfer_id,
            layer_name=task.layer_name,
            sess_idx=sess_idx,
            transfer_local_offsets=local_off,
            transfer_remote_offsets=remote_off,
            transfer_sizes=sizes,
            use_batch=True,
        )

    def _prepare_mamba_transfer_plans(
        self,
        task: WriteTask,
        request_info: RemoteAllocInfo,
        target: "WriteTarget | None" = None,
        remote_moriio_meta: MoRIIOAgentMetadata | None = None,
        remote_engine_id: str | None = None,
    ) -> list[LayerTransferPlan]:
        """Plan both registered regions as one scheduled layer write."""
        assert request_info.block_ids is not None
        local_slots = self.worker._mamba_blocks_for_layer(
            task.layer_name, task.local_block_ids
        )
        remote_slots = self.worker._mamba_blocks_for_layer(
            task.layer_name, request_info.block_ids
        )
        if len(local_slots) != 1 or len(remote_slots) != 1:
            raise MoRIIOError(
                "Hybrid WRITE requires one running-state slot per Mamba group"
            )
        if (
            target is None
            or target.local_slices == target.remote_slices == 1
            or remote_moriio_meta is None
        ):
            local, remote, sizes, n_conv = self.worker._compute_mamba_transfer_offsets(
                task.layer_name,
                local_slots,
                remote_slots,
                remote_tp_size=task.remote_tp_size,
                remote_moriio_meta=remote_moriio_meta,
            )
        else:
            local, remote, sizes, n_conv = self.worker._compute_mamba_slice_offsets(
                task.layer_name,
                local_slots,
                remote_slots,
                remote_moriio_meta,
                target,
            )
        conv_session, ssm_session = self.worker._region_session_indices(task.layer_name)
        plans = []
        for region_index, (session, region) in enumerate(
            (
                (conv_session, slice(0, n_conv)),
                (ssm_session, slice(n_conv, None)),
            )
        ):
            local_offsets, remote_offsets = self.worker._mamba_region_mr_offsets(
                task.layer_name,
                region_index,
                local[region],
                remote[region],
                remote_moriio_meta,
                remote_engine_id,
            )
            plans.append(
                LayerTransferPlan(
                    request_id=task.request_id,
                    transfer_id=task.transfer_id,
                    layer_name=task.layer_name,
                    sess_idx=session,
                    transfer_local_offsets=local_offsets,
                    transfer_remote_offsets=remote_offsets,
                    transfer_sizes=sizes[region],
                )
            )
        return plans

    def _do_layer_write(
        self,
        plan: LayerTransferPlan,
        sessions: list,
        state: WriteTransferState | None = None,
    ) -> list[Any]:
        """Perform the actual layer write.

        Args:
            plan: The transfer plan
            sessions: List of transfer sessions
            state: Shared cancellation gate for supported WRITE topologies

        """
        if not plan.transfer_sizes:
            return []
        if state is not None and not state.submit_started:
            with self._write_state_lock:
                if state.cancelled:
                    return []
                # An attempt may be accepted even when the transport raises.
                state.submit_started = True
        elif state is not None and state.cancelled:
            return []
        if plan.use_batch:
            return [
                self.worker.moriio_wrapper.write_remote_data(
                    plan.transfer_sizes,
                    plan.transfer_local_offsets,
                    plan.transfer_remote_offsets,
                    sessions[plan.sess_idx],
                )
            ]

        transfer_statuses: list[Any] = []
        for i in range(len(plan.transfer_local_offsets)):
            transfer_statuses.append(
                self.worker.moriio_wrapper.write_remote_data_single(
                    plan.transfer_sizes[i],
                    plan.transfer_local_offsets[i],
                    plan.transfer_remote_offsets[i],
                    plan.sess_idx,
                )
            )
        return transfer_statuses

    def _mark_write_done(
        self, transfer_id: TransferId, request_info: RemoteAllocInfo
    ) -> None:
        """Record one completed WRITE task and finalize if sealed."""
        with self._write_state_lock:
            request_info.writes_done += 1
        self._finalize_if_complete(transfer_id, request_info)

    def _finalize_if_complete(
        self, transfer_id: TransferId, request_info: RemoteAllocInfo
    ) -> None:
        """Finalize transfer if all scheduled writes are complete."""
        with self._write_state_lock:
            expected = request_info.writes_expected
            if expected is None or request_info.writes_done < expected:
                return
            if request_info.completion_notified:
                return
            request_id = request_info.completion_request_id
            if request_id is None or self._is_transfer_terminal(transfer_id):
                return
            notify_targets = dict(
                sorted(request_info.completion_notify_targets.items())
            )
            if not request_info.completion_targets_resolved:
                remote_port = request_info.completion_notify_port
                remote_ip = request_info.completion_remote_ip
                if remote_port is None or remote_ip is None:
                    return
                notify_targets = {(remote_ip, remote_port): 1}
            transfer_statuses = list(request_info.transfer_statuses)
            request_info.transfer_statuses.clear()
            request_info.completion_notified = True
            bytes_written = request_info.bytes_written

        # Wait for this request's transfers to complete. fail_fast=False so a
        # batch that already has one failed work request still waits for the
        # rest to settle: only then is the batch known to be terminal and the
        # FatalTransferError below reachable. Stopping at the first failure
        # left the batch "mixed" (some posted writes still pending), which is
        # classified as a plain TransferError: the consumer was never told and
        # the request sat in its deferred queue (observed on SQ-full, where
        # the statuses are a failed post plus in-flight layer writes).
        try:
            self.worker.moriio_wrapper.waiting_for_transfer_complete(
                transfer_statuses, fail_fast=False
            )
        except FatalTransferError:
            # Every work request of the batch reached a terminal transport
            # error -- a queue pair in the error state flushed them, as happens
            # after a peer restart or once an idle QP dies -- so no further
            # data will land in the consumer's blocks. Fail the transfer now:
            # tell the consumer (it fails the request instead of waiting for a
            # write_done that cannot arrive), release the source blocks, and
            # drop this peer's cached transport state so the next request
            # re-handshakes instead of reusing the dead sessions forever.
            self._abort_failed_transfer(transfer_id, request_info, notify_targets)
            return

        # Consider using RDMA immediate data in decode side
        # to eliminate the need for this notification.
        # Consider including the first gen token from prefill in the notification

        # Send completion notification
        for (remote_ip, remote_port), num_writers in notify_targets.items():
            self.worker.moriio_wrapper.send_notify(
                transfer_id,
                remote_ip,
                remote_port,
                message_type="write_done",
                # The consumer rank has its KV once every writer reported.
                message_fields=self._writer_fields(num_writers),
            )
        # mark request as done, then we can free the blocks
        with self.worker.moriio_wrapper.lock:
            self.worker.moriio_wrapper.done_req_ids.append(
                MoRIIOTransferAck(transfer_id)
            )
            self.worker.moriio_wrapper.done_remote_allocate_req_dict.pop(
                transfer_id, None
            )
            self.worker.moriio_wrapper._mark_transfer_terminal_locked(transfer_id)
        self._clear_transfer_state(transfer_id)
        logger.debug(
            "Completed transfer for (request, transfer) %s, %s, wrote %d bytes, "
            "notified %s",
            request_id,
            transfer_id,
            bytes_written,
            notify_targets,
        )

    def _writer_fields(self, num_writers: int) -> dict[str, Any] | None:
        # Every pipeline stage writes every target rank.
        num_writers *= self.worker.pp_size
        if num_writers == 1:
            return None
        return {
            "num_writers": num_writers,
            "sender": [self.worker.pp_rank, self.worker.tp_rank],
        }

    def _abort_failed_transfer(
        self,
        transfer_id: TransferId,
        request_info: RemoteAllocInfo,
        notify_targets: dict[tuple[str, int], int],
    ) -> None:
        """End a WRITE whose transport failed definitively.

        The consumer is notified with the same accounting as a completion
        (each `write_failed` reports one writer, so the consumer only
        concludes once every writer answered) and fails the request instead
        of waiting for KV that cannot arrive; the producer releases its
        source blocks exactly as a completion does; and the peer's cached
        handshake metadata and sessions are dropped so the next request
        re-handshakes. On MoRI >= 1.2.6 the deregistration also cuts the dead
        queue pairs, so the rebuilt sessions get fresh ones.
        """
        logger.error(
            "Failing the KV transfer %s for request %s: the RDMA write failed "
            "at the transport level; notifying the consumer and invalidating "
            "the cached sessions of peer %s",
            transfer_id,
            request_info.completion_request_id,
            request_info.dst_engine_id,
        )
        for (remote_ip, remote_port), num_writers in notify_targets.items():
            try:
                self.worker.moriio_wrapper.send_notify(
                    transfer_id,
                    remote_ip,
                    remote_port,
                    message_type="write_failed",
                    # The consumer rank fails the request once every writer
                    # reported, exactly as for a completion.
                    message_fields=self._writer_fields(num_writers),
                )
            except Exception:
                logger.exception(
                    "Failed to notify consumer at %s:%s that transfer %s failed",
                    remote_ip,
                    remote_port,
                    transfer_id,
                )
        dst_engine_id = request_info.dst_engine_id
        self._mark_request_done(transfer_id)
        if dst_engine_id is not None:
            self.worker._invalidate_peer(dst_engine_id)

    def _resolve_notify_endpoint(
        self,
        task: WriteTask | ReqMeta,
        decode_dp_rank: int,
        tp_rank: int | None = None,
    ) -> tuple[str, int]:
        # Wide-EP multi-pod: task.remote_ip addresses only the first pod, so
        # resolve the per-rank host from multi_pod_hosts (falls back to
        # task.remote_ip for single-pod or on any indexing miss). The port
        # offset uses the per-pod local rank, since each pod binds notify
        # sockets only for its local ranks.
        decode_dp_rank = int(decode_dp_rank)
        dp_local = task.remote_dp_size_local
        remote_ip = task.remote_host if isinstance(task, ReqMeta) else task.remote_ip
        if task.multi_pod_hosts and dp_local > 0:
            remote_pod = pod_index(decode_dp_rank, dp_local)
            if 0 <= remote_pod < len(task.multi_pod_hosts):
                remote_ip = task.multi_pod_hosts[remote_pod]
        if tp_rank is None:
            tp_rank = self.worker.tp_rank
        # Same offset the consumer binds its notify socket at (MoRIIOConfig).
        remote_port = task.remote_notify_port + get_port_offset(
            fold_local_rank(decode_dp_rank, dp_local),
            tp_rank,
            (task.tp_size if isinstance(task, ReqMeta) else task.remote_tp_size)
            or self.worker.world_size,
        )
        return remote_ip, remote_port

    def _resolve_notify_endpoints(
        self, task: WriteTask, decode_dp_rank: int
    ) -> dict[tuple[str, int], int]:
        """Notify endpoint of every target -> producer ranks writing into it."""
        if task.tp_mapping is None:
            return {self._resolve_notify_endpoint(task, decode_dp_rank): 1}
        return {
            self._resolve_notify_endpoint(
                task, decode_dp_rank, target.tp_rank
            ): target.num_writers
            for target in task.tp_mapping.targets
        }

    @staticmethod
    def _write_targets(task: WriteTask) -> list["WriteTarget | None"]:
        if task.tp_mapping is None:
            return [None]
        return list(task.tp_mapping.targets)

    def _target_engine_id(
        self, task: WriteTask, decode_dp_rank: int, target: "WriteTarget | None"
    ) -> str:
        # A single target uses the DP-keyed session the handshake built for the
        # mapped rank; fan-out keys one session per target rank.
        if (
            target is None
            or task.tp_mapping is None
            or (len(task.tp_mapping.targets) == 1)
        ):
            return self.worker.get_engine_name_with_dp(
                task.dst_engine_id, decode_dp_rank
            )
        return self.worker.get_engine_name_with_dp_tp(
            task.dst_engine_id, decode_dp_rank, target.tp_rank
        )


class MoRIIOWrapper:
    """Wrapper for MoRIIO engine operations.

    Handles both producer and consumer roles for KV cache transfers.

    Args:
        moriio_engine:  MoRIIO engine instance
        tp_rank: Tensor parallel rank
        dp_rank: Data parallel rank

    """

    # prefill_admission="after_decode_alloc": transfers the decode allocated or
    # released since the worker last reported them. None otherwise.
    new_allocated_transfer_ids: list[TransferId] | None = None

    def __init__(
        self,
        moriio_engine: "IOEngine | None" = None,
        tp_rank: int = 0,
        dp_rank: int = 0,
        transfer_timeout: float = MoRIIOConstants.DEFAULT_TRANSFER_TIMEOUT,
    ):
        self.tp_rank = tp_rank
        self.dp_rank = dp_rank
        self.moriio_engine = moriio_engine
        self.remote_memory_metadata = None
        self.local_memory_registered = False
        self.local_memory_metadata = None
        self.transfer_status: list[Any] = []
        self.remote_engine_ip: str | None = None
        self.notify_port: int | None = None
        # Notify ports of the same worker in the later pipeline stages; set on
        # the first stage of a pipeline-parallel producer only.
        self.stage_notify_ports: list[int] = []
        self._stage_socks: dict[int, zmq.Socket] = {}
        self.lock = threading.Lock()
        self.done_req_ids: list[MoRIIOTransferAck] = []
        self.done_remote_allocate_req_dict: dict[TransferId, RemoteAllocInfo] = {}
        self.done_write_cache_req_ids: list[str] = []
        self.failed_write_cache_req_ids: list[str] = []
        # Writers that reported, per transfer whose writers are not all in, and
        # whether one of them failed.
        self._write_done_senders: dict[TransferId, tuple[set[Any], bool]] = {}
        self._terminal_transfer_ids: OrderedDict[TransferId, None] = OrderedDict()
        self._transfer_timeout = transfer_timeout
        self.notify_thread: threading.Thread | None = None
        self.sessions: list[IOEngine.Session] = []
        self.paths: dict[tuple[int, str], zmq.Socket] = {}

    def set_moriio_engine(self, moriio_engine):
        assert moriio_engine is not None, (
            "You Cannot pass None engine to MoRIIOWrapper!"
        )
        self.moriio_engine = moriio_engine

    def set_backend_type(
        self,
        backend_type: "BackendType",
        qp_per_transfer: int = 1,
        post_batch_size: int = -1,
        num_workers: int = 1,
    ) -> None:
        assert self.moriio_engine is not None, "MoRIIO engine must be set first"
        if backend_type == BackendType.XGMI:
            logger.info("Using MoRIIO backend: XGMI")
            self.moriio_engine.create_backend(backend_type, XgmiBackendConfig())
        else:
            logger.info(
                "Using MoRIIO backend: RDMA "
                "(qp_per_transfer=%d, post_batch_size=%d, num_workers=%d)",
                qp_per_transfer,
                post_batch_size,
                num_workers,
            )
            rdma_cfg = RdmaBackendConfig(
                qp_per_transfer,
                post_batch_size,
                num_workers,
                PollCqMode.POLLING,
                # vLLM uses ZMQ for completion signaling
                # and never calls PopInboundTransferStatus.
                # With notifications enabled, ibv_post_send
                # ENOMEM at high concurrency permanently
                # poisons TransferStatus before the data WR
                # completes, hanging requests in
                # WAITING_FOR_REMOTE_KVS indefinitely.
                enable_notification=False,
            )
            self.moriio_engine.create_backend(backend_type, rdma_cfg)

    def get_agent_metadata(self):
        assert self.moriio_engine is not None, "MoRIIO engine must be set first"
        engine_metadata = self.moriio_engine.get_engine_desc()
        engine_metadata_packed = engine_metadata.pack()
        return engine_metadata_packed

    def register_remote_engine(self, remote_packed_engine_metadata):
        assert self.moriio_engine is not None, "MoRIIO engine must be set first"
        consumer_engine_metadata = EngineDesc.unpack(remote_packed_engine_metadata)
        self.moriio_engine.register_remote_engine(consumer_engine_metadata)
        return consumer_engine_metadata.key

    def deregister_remote_engine(self, remote_packed_engine_metadata) -> None:
        """Drop a remote engine from MoRI's transport state.

        On MoRI builds whose ``DeregisterRemoteEngine`` resets the peer
        (>= 1.2.6, ROCm/mori#1157) this cuts every queue pair to the engine,
        fails its in-flight transfers and forgets its routes, memory regions
        and cached sessions, so registering it again rebuilds them. On older
        builds it only removes the control-plane entry, which is still safe:
        the callers evict their own session caches and re-register on the next
        handshake. Absent on builds without the binding; a no-op then.
        """
        assert self.moriio_engine is not None, "MoRIIO engine must be set first"
        deregister = getattr(self.moriio_engine, "deregister_remote_engine", None)
        if deregister is None:
            return
        consumer_engine_metadata = EngineDesc.unpack(remote_packed_engine_metadata)
        deregister(consumer_engine_metadata)

    def register_local_tensor(self, tensor: torch.Tensor):
        assert self.moriio_engine is not None, "MoRIIO engine must be set first"
        try:
            self.local_memory_metadata = self.moriio_engine.register_torch_tensor(
                tensor
            )
            assert self.local_memory_metadata is not None, (
                "register_torch_tensor returned None"
            )
            local_memory_metadata_packed = self.local_memory_metadata.pack()
        except Exception as e:
            raise MoRIIOError(f"Failed to register local memory: {e}") from e
        self.local_memory_registered = True
        return local_memory_metadata_packed

    def get_unpack_memory_metadata(self, packed_memory_metadata):
        return MemoryDesc.unpack(packed_memory_metadata)

    def build_session(self, local_memory_metadata, remote_memory_metadata):
        assert self.moriio_engine is not None, "MoRIIO engine must be set first"
        return self.moriio_engine.create_session(
            local_memory_metadata, remote_memory_metadata
        )

    def read_remote_data(
        self, transfer_size_byte, local_offset=0, remote_offset=0, session=None
    ):
        assert self.local_memory_registered, "You have not register local memory data!"
        assert self.moriio_engine is not None, "MoRIIO engine must be set first"
        transfer_status = session.batch_read(
            local_offset,
            remote_offset,
            transfer_size_byte,
            self.moriio_engine.allocate_transfer_uid(),
        )

        return transfer_status

    def write_remote_data(
        self, transfer_size_byte, local_offset=0, remote_offset=0, session=None
    ):
        assert self.local_memory_registered, "You have not register local memory data!"
        assert self.moriio_engine is not None, "MoRIIO engine must be set first"
        write_uid = self.moriio_engine.allocate_transfer_uid()

        transfer_status = session.batch_write(
            local_offset, remote_offset, transfer_size_byte, write_uid
        )
        return transfer_status

    def write_remote_data_single(
        self, transfer_size_byte, local_offset=0, remote_offset=0, sess_idx=0
    ):
        assert self.local_memory_registered, "You have not register local memory data!"
        assert self.moriio_engine is not None, "MoRIIO engine must be set first"
        transfer_status = self.sessions[sess_idx].write(
            local_offset,
            remote_offset,
            transfer_size_byte,
            self.moriio_engine.allocate_transfer_uid(),
        )
        return transfer_status

    def poll_transfer_batch(self, transfer_statuses: list[Any]) -> TransferBatchState:
        """Non-blocking verdict over every status of one request.

        Judging a request by its newest status alone calls it done while an
        earlier layer is unfinished or already failed; failures do land on
        layers other than the last, because _post_read_with_backoff returns a
        failed status when the send queue never drains.

        This stays a Python scan so it does not drive the backend's progress
        callback from the engine thread alongside MoRIIO's own poller.
        """
        state = TransferBatchState.DONE
        for status in transfer_statuses:
            if status.Failed():
                return TransferBatchState.FAILED
            if not status.Succeeded():
                state = TransferBatchState.PENDING
        return state

    def waiting_for_transfer_complete(
        self, transfer_statuses: list[Any] | None = None, fail_fast: bool = True
    ):
        if transfer_statuses is None:
            with self.lock:
                transfers_to_wait = self.transfer_status[:]
                self.transfer_status.clear()
        else:
            transfers_to_wait = list(transfer_statuses)

        if not transfers_to_wait:
            return

        wait_all = getattr(self.moriio_engine, "wait_all", None)
        if wait_all is None or StatusCode is None:
            self._poll_transfers_until_done(transfers_to_wait, fail_fast)
            return

        # On MoRI's xgmi backend a bounded wait_all polls each status once and
        # then sleeps until its deadline.
        remaining = self._transfer_timeout
        deadline = time.monotonic() + remaining
        while True:
            # Zero means a nonblocking progress call in Mori, not an immediate
            # deadline. Round up so even sub-millisecond waits remain blocking.
            slice_ms = ceil(min(remaining, _NATIVE_WAIT_SLICE_S) * 1000)
            result = wait_all(transfers_to_wait, timeout_ms=slice_ms)
            if result == StatusCode.SUCCESS:
                return
            state = self.poll_transfer_batch(transfers_to_wait)
            if state is TransferBatchState.DONE:
                return
            if state is TransferBatchState.FAILED:
                if fail_fast or all(
                    status.Succeeded() or status.Failed()
                    for status in transfers_to_wait
                ):
                    break
            elif result not in (StatusCode.INIT, StatusCode.IN_PROGRESS):
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break

        details = [
            f"{status.Message()} (code={status.Code()})"
            for status in transfers_to_wait
            if status.Failed()
        ]
        if not details and result in (StatusCode.INIT, StatusCode.IN_PROGRESS):
            details.append(f"RDMA transfer timed out after {self._transfer_timeout:g}s")
        error = TransferError(
            f"MoRIIO batch wait failed ({result}): " + "; ".join(details)
        )
        if self._batch_failed_definitively(transfers_to_wait):
            raise FatalTransferError(str(error)) from error
        raise error

    @staticmethod
    def _batch_failed_definitively(transfers_to_wait: list[Any]) -> bool:
        """Whether every status is terminal with at least one failure.

        Only then is it certain that no further data will land in the
        destination blocks: a batch that still has a pending status may see a
        late write complete, so its failure stays a plain TransferError.
        """
        any_failed = False
        for status in transfers_to_wait:
            if status.Failed():
                any_failed = True
            elif not status.Succeeded():
                return False
        return any_failed

    def _poll_transfers_until_done(
        self, transfers_to_wait: list[Any], fail_fast: bool = True
    ) -> None:
        """Fallback for mori builds without the batched wait.

        With fail_fast, failure takes precedence over pending: once any status
        has failed the request is lost, so waiting out the remaining ones would
        only delay the barrier by up to transfer_timeout. Pass False when the
        statuses span several requests.
        """
        timeout = self._transfer_timeout
        deadline = time.monotonic() + timeout
        remaining = list(transfers_to_wait)
        errors: list[str] = []

        while remaining:
            timed_out = time.monotonic() > deadline
            still_waiting = []
            for status in remaining:
                if status.Succeeded():
                    continue
                if status.Failed():
                    errors.append(
                        f"RDMA transfer failed: {status.Message()} "
                        f"(code={status.Code()})"
                    )
                    continue
                if timed_out:
                    errors.append(
                        f"RDMA transfer timed out after {timeout:.0f}s. "
                        f"Check NIC queue depth or reduce concurrency; "
                        f"adjust with kv_connector_extra_config.transfer_timeout."
                    )
                else:
                    still_waiting.append(status)
            if errors and fail_fast:
                break
            remaining = still_waiting
            if remaining:
                time.sleep(0.001)
        if errors:
            error = TransferError(
                f"{len(errors)}/{len(transfers_to_wait)} transfers failed:\n"
                + "\n".join(errors)
            )
            if self._batch_failed_definitively(transfers_to_wait):
                raise FatalTransferError(str(error)) from error
            raise error

    def async_wait_reqid(self):
        assert self.notify_port is not None, "Notify port cannot be None"

        if self.notify_thread is not None:
            return

        def _async_wait():
            host = "*"
            path = make_zmq_path("tcp", host, self.notify_port)
            logger.info("Node starting to listen notify from path = %s", path)

            with zmq_ctx(zmq.ROUTER, path) as sock:
                while True:
                    try:
                        identity, msg = sock.recv_multipart()
                        self._forward_to_stages(msg)
                        self._handle_message(msg)
                    except Exception as e:
                        logger.error("Error processing message: %s", e)
                        raise HandshakeError(f"Error processing message: {e}") from e

        self.notify_thread = threading.Thread(
            target=_async_wait, daemon=True, name="moriio-notify-listener"
        )
        self.notify_thread.start()

    def _forward_to_stages(self, msg: bytes) -> None:
        """Hand a message from the decode to the later pipeline stages.

        Every stage holds its own blocks of the transfer, so each needs the
        allocation and the release. Runs on the notify listener thread, which
        owns these sockets.
        """
        for port in self.stage_notify_ports:
            sock = self._stage_socks.get(port)
            if sock is None:
                sock = make_zmq_socket(
                    ctx=zmq.Context.instance(),
                    path=make_zmq_path("tcp", "127.0.0.1", port),
                    socket_type=zmq.DEALER,
                    bind=False,
                )
                self._stage_socks[port] = sock
            sock.send(msg)

    def _handle_message(self, msg: bytes):
        """Handles incoming messages from remote nodes."""
        # Handles incoming remote messages:
        # Prefill Role:
        #   [write] mode: receives block information (allocation)
        #   [read]  mode: receives block release messages from decode side
        # Decode Role:
        #   [write] mode: receives KV cache write completion notifications
        msg_str = repr(msg)
        handled = False
        try:
            data = msgpack.loads(msg)
            if isinstance(data, dict):
                self._handle_structured_message(data)
                return
        except (
            msgpack.exceptions.ExtraData,
            msgpack.exceptions.UnpackException,
            ValueError,
        ):
            logger.debug("Failed to decode msgpack message, will try as string")
            pass

        try:
            msg_str = msg.decode("UTF-8")
            if msg_str:
                self._handle_completion_message(msg_str)
                handled = True
        except UnicodeDecodeError:
            logger.warning("Received non-UTF8 message: %r", msg)
        if not handled:
            raise MoRIIOError(f"Unhandled message format: {msg_str}")

    def _handle_structured_message(self, data: dict):
        message_type = data.get("type")
        if message_type is None and "req_id" in data:
            message_type = "remote_blocks"

        if message_type == "remote_blocks":
            self._handle_remote_blocks_message(data)
        elif message_type == "write_done":
            self._handle_write_done_message(data)
        elif message_type == "write_failed":
            self._handle_write_failed_message(data)
        elif message_type == "release":
            self._handle_release_message(data)
        else:
            raise MoRIIOError(f"Unhandled structured message type: {message_type}")

    def _handle_remote_blocks_message(self, data: dict):
        assert get_role() == ROLE.PRODUCER, "Only prefill can get block messages"
        transfer_id = data["transfer_id"]
        block_notify_list = data.get("block_notify_list", [])
        decode_dp_rank = data.get("decode_rank", 0)
        if not block_notify_list:
            raise MoRIIOError(
                "block_notify_list cannot be empty in remote allocate message"
            )

        with self.lock:
            if self._is_transfer_terminal_locked(transfer_id):
                logger.debug(
                    "Ignoring remote allocation for terminal transfer %s",
                    transfer_id,
                )
                return
            self.done_remote_allocate_req_dict[transfer_id] = RemoteAllocInfo(
                block_ids=(
                    [block_notify_list]
                    if isinstance(block_notify_list[0], int)
                    else block_notify_list
                ),
                num_skip_blocks=data.get(
                    "num_skip_blocks_per_group", data.get("num_skip_blocks", 0)
                ),
                decode_dp_rank=decode_dp_rank,
            )
            if self.new_allocated_transfer_ids is not None:
                self.new_allocated_transfer_ids.append(transfer_id)

    def _handle_write_done_message(self, data: dict):
        assert get_role() != ROLE.PRODUCER, (
            "Only decode can get WRITE completion messages"
        )
        self._record_writer_report(data, failed=False)

    def _handle_write_failed_message(self, data: dict):
        assert get_role() != ROLE.PRODUCER, "Only decode can get WRITE failure messages"
        self._record_writer_report(data, failed=True)

    def _record_writer_report(self, data: dict, failed: bool) -> None:
        transfer_id = data["transfer_id"]
        num_writers = int(data.get("num_writers", 1))
        sender = data.get("sender")
        with self.lock:
            if self._is_transfer_terminal_locked(transfer_id):
                return
            senders, any_failed = self._write_done_senders.get(
                transfer_id, (set(), False)
            )
            # Older peers do not name themselves; each of their messages counts.
            senders.add(tuple(sender) if sender is not None else object())
            any_failed = any_failed or failed
            # Another writer may still be writing into the blocks after a failure.
            if len(senders) < num_writers:
                self._write_done_senders[transfer_id] = (senders, any_failed)
                return
            self._write_done_senders.pop(transfer_id, None)
            self._mark_transfer_terminal_locked(transfer_id)
            if any_failed:
                self.failed_write_cache_req_ids.append(transfer_id)
            else:
                self.done_write_cache_req_ids.append(transfer_id)

    def _handle_release_message(self, data: dict):
        assert get_role() == ROLE.PRODUCER, (
            "Only prefill can get transfer release messages"
        )
        transfer_id = data["transfer_id"]
        consumer_tp_size = int(data.get("consumer_tp_size", 1))
        if consumer_tp_size <= 0:
            raise MoRIIOError(
                f"Invalid consumer_tp_size in release message: {consumer_tp_size}"
            )
        with self.lock:
            self.done_req_ids.append(MoRIIOTransferAck(transfer_id, consumer_tp_size))
            self.done_remote_allocate_req_dict.pop(transfer_id, None)
            self._mark_transfer_terminal_locked(transfer_id)
            # The decode will never allocate this transfer (it aborted the
            # request or needs nothing from the prefill): release any prefill
            # held for the allocation. The transfer is terminal, so its KV is
            # not written.
            if self.new_allocated_transfer_ids is not None:
                self.new_allocated_transfer_ids.append(transfer_id)

    def fail_unallocated_write(self, transfer_id: TransferId) -> bool:
        """Mark a WRITE transfer terminal and release its source blocks if
        decode never sent its allocation.

        Returns False if the transfer is already terminal or the allocation
        has arrived; the writer then drops or executes the task as usual.
        """
        with self.lock:
            if (
                self._is_transfer_terminal_locked(transfer_id)
                or transfer_id in self.done_remote_allocate_req_dict
            ):
                return False
            self._mark_transfer_terminal_locked(transfer_id)
            self.done_req_ids.append(MoRIIOTransferAck(transfer_id))
            return True

    def _handle_completion_message(self, msg: str):
        with self.lock:
            if get_role() == ROLE.PRODUCER:
                self.done_req_ids.append(MoRIIOTransferAck(msg))
                self.done_remote_allocate_req_dict.pop(msg, None)
                self._mark_transfer_terminal_locked(msg)
            else:
                self.done_write_cache_req_ids.append(msg)

    def _is_transfer_terminal_locked(self, transfer_id: TransferId) -> bool:
        return transfer_id in self._terminal_transfer_ids

    def _mark_transfer_terminal_locked(self, transfer_id: TransferId) -> None:
        self._terminal_transfer_ids[transfer_id] = None
        self._terminal_transfer_ids.move_to_end(transfer_id)
        while len(self._terminal_transfer_ids) > _MAX_TERMINAL_TRANSFER_IDS:
            self._terminal_transfer_ids.popitem(last=False)

    def send_notify(
        self,
        req_ids,
        remote_ip,
        remote_port,
        message_type: str | None = None,
        message_fields: dict[str, Any] | None = None,
    ):
        if not remote_ip or not remote_port:
            logger.warning("Missing remote_ip or remote_port for notification")
            return

        path = make_zmq_path("tcp", remote_ip, remote_port)
        # Abort replies can originate on the worker or notification listener;
        # ZMQ sockets must not be shared with the background WRITE thread.
        socket_key = (threading.get_ident(), path)

        if socket_key not in self.paths:
            ctx = zmq.Context.instance()
            sock = make_zmq_socket(
                ctx=ctx, path=path, socket_type=zmq.DEALER, bind=False
            )
            self.paths[socket_key] = sock

        req_list = req_ids if isinstance(req_ids, list) else [req_ids]

        sock = self.paths[socket_key]
        try:
            for req_id in req_list:
                if not isinstance(req_id, str):
                    logger.warning(
                        "Invalid req_id type: %s, expected str", type(req_id)
                    )
                    continue
                if message_type is None:
                    sock.send(req_id.encode("utf-8"))
                else:
                    payload = {"type": message_type, "transfer_id": req_id}
                    if message_fields:
                        payload.update(message_fields)
                    sock.send(msgpack.dumps(payload))
        except Exception as e:
            logger.error("Failed to send notification to %s: %s", path, e)
            self.paths.pop(socket_key, None)
            raise

    def pop_finished_req_ids(self):
        # Producer invocation: return every completion message since the last
        # call. Do not dedupe: heterogeneous TP can produce multiple release
        # ACKs for the same transfer_id and the caller must count each one.
        with self.lock:
            done_send = list(self.done_req_ids)
            self.done_req_ids = []
        return done_send

    def pop_finished_write_req_ids(self):
        # Call the consumer in write mode to get the collection after write completion
        with self.lock:
            done_write_cache = set(self.done_write_cache_req_ids)
            self.done_write_cache_req_ids = []
        return done_write_cache

    def pop_failed_write_req_ids(self):
        with self.lock:
            failed_write_cache = set(self.failed_write_cache_req_ids)
            self.failed_write_cache_req_ids = []
        return failed_write_cache

    def shutdown(self):
        logger.debug("Closing MoRIIOWrapper and cleaning up ZMQ sockets")
        for path, sock in self.paths.items():
            try:
                sock.close(linger=0)
                logger.debug("Closed ZMQ socket for path: %s", path)
            except Exception as e:
                logger.warning("Error closing ZMQ socket for path %s: %s", path, e)
        self.paths.clear()
        for sock in self._stage_socks.values():
            sock.close(linger=0)
        self._stage_socks.clear()
