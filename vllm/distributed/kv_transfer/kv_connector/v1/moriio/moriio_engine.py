# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import threading
import time
from collections import OrderedDict, defaultdict
from contextlib import AbstractContextManager
from math import ceil
from queue import Empty, Queue
from typing import TYPE_CHECKING, Any
from weakref import ref as weakref_ref

import msgpack
import torch
import zmq

from vllm import envs
from vllm.logger import init_logger
from vllm.utils.network_utils import (
    make_zmq_path,
    make_zmq_socket,
)

if TYPE_CHECKING:
    from mori.io import BackendType

from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_common import (
    ROLE,
    WRITE_DCP_BROADCAST_KEY,
    WRITE_DCP_KEY,
    HandshakeError,
    LayerTransferPlan,
    MoRIIOAgentMetadata,
    MoRIIOConstants,
    MoRIIOError,
    MoRIIOTransferAck,
    RemoteAllocInfo,
    TransferBatchState,
    TransferError,
    TransferId,
    WriteCancelTask,
    WriteTask,
    fold_local_rank,
    get_port_offset,
    get_role,
    pod_index,
    resolve_moriio_dcp_fanout,
    zmq_ctx,
)
from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_layout import (
    pair_write_dcp_fanout_blocks,
)

if TYPE_CHECKING:
    from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_connector import (
        MoRIIOConnectorWorker,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_tp_mapping import (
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


WriteGeometryKey = tuple[tuple[int, ...], tuple[int, ...], torch.dtype]


def _get_write_geometry_key(kv_cache: torch.Tensor) -> WriteGeometryKey:
    return (tuple(kv_cache.shape), tuple(kv_cache.stride()), kv_cache.dtype)


def _parse_skip_blocks(
    skip_blocks: Any, block_ids: list, transfer_id: TransferId
) -> list[int] | None:
    """Check the decoder's per-group skip counts from a remote_blocks message.

    A missing or bad value gives None, so P writes every block as before.
    """
    if skip_blocks is None:
        return None
    if (
        isinstance(skip_blocks, list)
        and len(skip_blocks) == len(block_ids)
        and all(
            isinstance(n, int) and 0 <= n < max(len(blocks), 1)
            for n, blocks in zip(skip_blocks, block_ids)
        )
    ):
        return skip_blocks
    logger.warning(
        "MoRIIO: ignoring bad skip_blocks %r for transfer %s; writing every block",
        skip_blocks,
        transfer_id,
    )
    return None


def _num_skip_blocks(
    request_info: RemoteAllocInfo, group: int, blocks: list[int]
) -> int:
    """Leading blocks of this group that P does not write.

    ``blocks`` is the table the count applies to: P's own table when both
    tables hold the same tokens per block, D's table under DCP fan-out. At
    least one block is kept. If the table is too short, P writes every block,
    as before.
    """
    if request_info.skip_blocks is None:
        return 0
    num_skip = request_info.skip_blocks[group]
    return num_skip if num_skip < len(blocks) else 0


def _parse_consumer_dcp(value: Any, transfer_id: TransferId) -> tuple[int, int] | None:
    """The decode's (DCP size, interleave) from a remote_blocks message.

    None if the decode did not send it. A bad value gives (0, 0), which the
    writer refuses: it must not guess the decode's layout.
    """
    if value is None:
        return None
    if (
        isinstance(value, list)
        and len(value) == 2
        and all(isinstance(n, int) and n >= 1 for n in value)
    ):
        return value[0], value[1]
    logger.warning("MoRIIO: bad dcp layout %r for transfer %s", value, transfer_id)
    return 0, 0


def _parse_consumer_broadcast(
    value: Any, block_ids: list, transfer_id: TransferId
) -> tuple[int, list[bool]] | None:
    """(prefill DCP size, per group flags) of a decode that broadcasts the
    DCP-sharded blocks it did not receive. A bad value gives (0, []), which
    the writer refuses."""
    if value is None:
        return None
    if (
        isinstance(value, list)
        and len(value) == 2
        and isinstance(value[0], int)
        and value[0] >= 1
        and isinstance(value[1], list)
        and len(value[1]) == len(block_ids)
        and all(isinstance(flag, bool) for flag in value[1])
    ):
        return value[0], list(value[1])
    logger.warning("MoRIIO: bad dcp_broadcast %r for transfer %s", value, transfer_id)
    return 0, []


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
        self._write_task_q: Queue[WriteTask | WriteCancelTask] = Queue()
        self._write_worker_started = False
        self._write_worker_lock = threading.Lock()
        self._write_state_lock = threading.Lock()
        self._write_error: Exception | None = None
        self._deferred_tasks: list[WriteTask] = []
        self._cancel_requested: set[TransferId] = set()
        self._scheduled_writes: dict[TransferId, int] = defaultdict(int)
        self._scheduled_layers: dict[TransferId, set[str]] = defaultdict(set)
        self._sealed_writes: dict[TransferId, int] = {}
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
        self.check_health()
        if self._write_worker_started:
            return
        self._write_worker_started = True
        with self._write_worker_lock:
            thread = threading.Thread(
                target=self._write_worker_loop, daemon=True, name="moriio-write-worker"
            )
            thread.start()
            logger.info("Started MoRIIO write worker thread")

    def check_health(self) -> None:
        """Surface background failures without acknowledging unfenced writes."""
        with self._write_state_lock:
            error = self._write_error
        if error is not None:
            raise MoRIIOError(
                "MoRIIO WRITE worker failed; transfers remain held"
            ) from error

    def _record_write_error(self, error: Exception) -> None:
        with self._write_state_lock:
            if self._write_error is None:
                self._write_error = error
        logger.exception("MoRIIO WRITE worker failed; retaining transfer ownership")

    def schedule_write(self, task: WriteTask) -> bool:
        """Schedule a write task.

        Args:
            task: The write task to schedule

        """
        self.ensure_worker_started()
        if self._is_transfer_terminal(task.transfer_id):
            return False

        with self._write_state_lock:
            if self._is_transfer_terminal(task.transfer_id):
                return False
            if task.transfer_id in self._cancel_requested:
                return False
            if task.layer_name in self._scheduled_layers[task.transfer_id]:
                return False
            self._scheduled_layers[task.transfer_id].add(task.layer_name)
            self._scheduled_writes[task.transfer_id] += 1
        self._write_task_q.put(task)
        return True

    def schedule_cancel(self, task: WriteCancelTask) -> None:
        self.ensure_worker_started()
        with self._write_state_lock:
            if self._is_transfer_terminal(task.transfer_id):
                return
            info = self.worker.moriio_wrapper.done_remote_allocate_req_dict.get(
                task.transfer_id
            )
            if info is not None and info.completion_notified:
                # A normal finalizer already owns the fence and notifications.
                return
            if task.transfer_id in self._cancel_requested:
                return
            self._cancel_requested.add(task.transfer_id)
        self._write_task_q.put(task)

    def _is_cancel_requested(self, transfer_id: TransferId) -> bool:
        with self._write_state_lock:
            return transfer_id in self._cancel_requested

    def _execute_cancel(self, task: WriteCancelTask) -> None:
        # The shared writer thread records all posted statuses before this fence;
        # cancellation suppresses queued and deferred writes.
        if self._is_transfer_terminal(task.transfer_id):
            # Terminal cleanup may have removed the status table.
            return
        wrapper = self.worker.moriio_wrapper
        with self._write_state_lock:
            info = wrapper.done_remote_allocate_req_dict.get(task.transfer_id)
            statuses = list(info.transfer_statuses) if info is not None else []
        # A failed fence must retain both sides' blocks.
        wrapper.waiting_for_transfer_complete(statuses)
        with wrapper.lock:
            wrapper._mark_transfer_terminal_locked(task.transfer_id)
            wrapper.done_remote_allocate_req_dict.pop(task.transfer_id, None)
        for dp_rank in range(max(task.remote_dp_size, 1)):
            for (ip, port), writers in self._resolve_notify_endpoints(
                task, dp_rank
            ).items():
                wrapper.send_notify(
                    task.transfer_id,
                    ip,
                    port,
                    message_type="write_cancelled",
                    message_fields={
                        "num_writers": writers,
                        "writer_rank": self.worker.tp_rank,
                    },
                )
        with wrapper.lock:
            wrapper.done_req_ids.append(MoRIIOTransferAck(task.transfer_id))
        self._clear_transfer_state(task.transfer_id)

    def is_scheduled(self, transfer_id: TransferId, layer_name: str) -> bool:
        with self._write_state_lock:
            return layer_name in self._scheduled_layers.get(transfer_id, set())

    def seal_pending_transfers(self) -> None:
        """Seal expected WRITE counts after the model forward has run.

        `save_kv_layer` is only invoked for attention layers whose backend uses
        the standard KV connector hook. Hybrid models can register more KV
        cache tensors than the number of hooks that fire in a forward, so WRITE
        completion must be based on the tasks actually queued for the transfer.
        """
        self.check_health()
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
            try:
                self._process_deferred_tasks()
            except Exception as error:
                self._record_write_error(error)
                return

            # Get new task
            try:
                task = self._write_task_q.get(timeout=0.01)
            except Empty:
                continue

            if isinstance(task, WriteCancelTask):
                try:
                    self._execute_cancel(task)
                except Exception as error:
                    self._record_write_error(error)
                    return
                continue
            if self._is_transfer_terminal(
                task.transfer_id
            ) or self._is_cancel_requested(task.transfer_id):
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
            except Exception as error:
                self._record_write_error(error)
                return

    def _process_deferred_tasks(self) -> None:
        """Process tasks that were previously deferred."""
        if not self._deferred_tasks:
            return

        defer_timeout = self._defer_timeout
        now = time.perf_counter()
        still_deferred: list[WriteTask] = []

        for task in self._deferred_tasks:
            if self._is_transfer_terminal(
                task.transfer_id
            ) or self._is_cancel_requested(task.transfer_id):
                continue
            if self._is_remote_ready(task):
                self._execute_write_task(task)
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
        # No remote allocation arrived, so the decode DP rank that owns the
        # request is unknown. Tell every rank; the others drop it.
        for decode_dp_rank in range(max(task.remote_dp_size, 1)):
            for remote_ip, remote_port in self._resolve_notify_endpoints(
                task, decode_dp_rank
            ):
                try:
                    self.worker.moriio_wrapper.send_notify(
                        task.transfer_id,
                        remote_ip,
                        remote_port,
                        message_type="write_failed",
                    )
                except Exception:
                    logger.exception(
                        "Failed to notify decode DP rank %d that transfer %s timed out",
                        decode_dp_rank,
                        task.transfer_id,
                    )

    def _clear_transfer_state(self, transfer_id: TransferId) -> None:
        with self._write_state_lock:
            self._cancel_requested.discard(transfer_id)
            self._scheduled_writes.pop(transfer_id, None)
            self._scheduled_layers.pop(transfer_id, None)
            self._sealed_writes.pop(transfer_id, None)

    def _is_transfer_terminal(self, transfer_id: TransferId) -> bool:
        wrapper = self.worker.moriio_wrapper
        with wrapper.lock:
            return wrapper._is_transfer_terminal_locked(transfer_id)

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
        # Get remote allocation info
        request_info = self._get_remote_alloc_info(task.transfer_id)
        with self._write_state_lock:
            request_info.completion_request_id = task.request_id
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

        # Wait for CUDA event
        # The attention computation of the current layer cannot
        # overlap with the kv transfer task,
        # otherwise it will cause precision issues.
        # This event is used to synchronize the kv transfer and computation tasks.
        task.event.synchronize()

        is_mamba = self.worker._is_mamba_layer(task.layer_name)
        targets = [
            target
            for target in self._write_targets(task)
            # Another producer rank writes this attention copy.
            if target is None or is_mamba or target.num_heads
        ]
        # Check every target's layout before anything is posted.
        resolved = []
        try:
            for target in targets:
                target_engine_id = self._target_engine_id(
                    task, request_info.decode_dp_rank, target
                )
                # Get or create sessions
                sessions, remote_moriio_meta = self.worker._get_built_session(
                    target_engine_id
                )
                self._check_consumer_dcp(task, request_info, remote_moriio_meta)
                resolved.append(
                    (target, target_engine_id, sessions, remote_moriio_meta)
                )
        except MoRIIOError as error:
            self._refuse_transfer(task, request_info, error)
            return
        transfer_statuses: list[Any] = []
        for target, target_engine_id, sessions, remote_moriio_meta in resolved:
            if (
                target is not None
                and target.dcp_only
                and not self._writes_dcp_fanout(task, request_info, is_mamba)
            ):
                # Direct DCP fan-out target: only DCP-sharded groups, only
                # for a DCP1 decode. It still gets this rank's write_done.
                continue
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
                    )
                ]
            for plan in plans:
                transfer_statuses.extend(self._do_layer_write(plan, sessions))
                if envs.VLLM_MORIIO_LOG_WRITE_BYTES and self.worker.tp_rank == 0:
                    self._tally_write_bytes(request_info, plan)
        with self._write_state_lock:
            request_info.transfer_statuses.extend(transfer_statuses)

        # Finalize if all layers complete
        self._mark_write_done(task.transfer_id, request_info)

    def _writes_dcp_fanout(
        self, task: WriteTask, request_info: RemoteAllocInfo, is_mamba: bool
    ) -> bool:
        """This layer is a DCP-sharded group fanned out to a DCP1 decode."""
        return (
            not is_mamba
            and (request_info.dcp_fanout or 1) > 1
            and self.worker.layer_to_group[task.layer_name]
            in self.worker.dcp_sharded_transfer_groups()
        )

    def _check_consumer_dcp(
        self,
        task: WriteTask,
        request_info: RemoteAllocInfo,
        remote_moriio_meta: MoRIIOAgentMetadata,
    ) -> None:
        """Decide once per transfer how the DCP-sharded groups are written
        (request_info.dcp_fanout), and check the target's handshake agrees.

        The decode's notify decides; the handshake can only refuse. A decode
        that sends no layout gets the old TP-rank-to-TP-rank write. Raises
        MoRIIOError for a pair that cannot be written.
        """
        worker = self.worker
        dcp_size = getattr(worker, "dcp_size", 1)
        interleave = getattr(worker, "dcp_interleave", 1)
        peer = (
            getattr(remote_moriio_meta, "dcp_size", 1),
            getattr(remote_moriio_meta, "cp_kv_cache_interleave_size", 1),
        )
        consumer = request_info.consumer_dcp
        if consumer is None:
            # An old decode. The handshake fields default to (1, 1), so only a
            # decode that reports another DCP layout there is refused.
            if peer[0] > 1 and (peer[0] != dcp_size or peer[1] != interleave):
                raise MoRIIOError(
                    f"MoRIIO WRITE: the decode handshake reports DCP{peer[0]} "
                    f"interleave {peer[1]}, this prefill runs DCP{dcp_size} "
                    f"interleave {interleave}, and the decode notify has no "
                    "DCP layout"
                )
            request_info.dcp_fanout = 1
            return
        if consumer != peer:
            raise MoRIIOError(
                f"MoRIIO WRITE: the decode notify reports DCP{consumer[0]} "
                f"interleave {consumer[1]}, its handshake DCP{peer[0]} "
                f"interleave {peer[1]}"
            )
        if request_info.dcp_fanout is not None:
            return
        sharded = worker.dcp_sharded_transfer_groups() if dcp_size > 1 else set()
        fanout = resolve_moriio_dcp_fanout(
            mode="WRITE",
            producer_tp_size=worker.world_size,
            producer_dcp_size=dcp_size,
            producer_interleave=interleave,
            consumer_tp_size=task.remote_tp_size or worker.world_size,
            consumer_dcp_size=consumer[0],
            consumer_interleave=consumer[1],
            dcp_block_sizes=[
                worker.layer_to_spec[name].block_size
                for name, group in worker.layer_to_group.items()
                if group in sharded
            ],
            supports_fanout=getattr(worker, "_grouped_hybrid_read", False),
        )
        broadcast = request_info.consumer_broadcast
        if fanout == 1:
            if broadcast is not None:
                raise MoRIIOError(
                    f"MoRIIO WRITE: the decode expects a DCP{broadcast[0]} "
                    f"prefill to broadcast for, this prefill runs DCP{dcp_size}"
                )
        else:
            assert request_info.block_ids is not None
            expected = [g in sharded for g in range(len(request_info.block_ids))]
            direct = task.tp_mapping is not None and task.tp_mapping.dcp_direct
            if broadcast is None and not direct:
                raise MoRIIOError(
                    f"MoRIIO WRITE: DCP{dcp_size} prefill -> DCP1 decode needs "
                    "either the decode to broadcast the blocks of the "
                    "DCP-sharded groups (kv_connector_extra_config "
                    f'"write_prefill_dcp_size": {dcp_size} on the decode) or '
                    "VLLM_MORIIO_WRITE_DCP_FANOUT_DIRECT=1 on the prefill"
                )
            # A decode that broadcasts under a direct write only copies bytes
            # it already has; it must still describe this prefill.
            if broadcast is not None and broadcast != (fanout, expected):
                raise MoRIIOError(
                    f"MoRIIO WRITE: the decode broadcasts groups {broadcast[1]} "
                    f"for a DCP{broadcast[0]} prefill; this prefill runs "
                    f"DCP{fanout} with DCP-sharded groups {expected}"
                )
            if any(
                not worker._is_replicated_attention_layer(name)
                for name, group in worker.layer_to_group.items()
                if group in sharded
            ):
                raise MoRIIOError(
                    "MoRIIO WRITE: DCP fan-out copies whole blocks between TP "
                    "ranks, so every DCP-sharded layer must be replicated over "
                    "TP (MLA)"
                )
            self._check_fanout_spans(task, request_info, sharded, fanout)
            if worker.tp_rank == 0:
                logger.info(
                    "MoRIIO WRITE: request %s (transfer %s) writes DCP-sharded "
                    "groups %s with DCP%d fan-out to a DCP1 decode, %s",
                    task.request_id,
                    task.transfer_id,
                    sorted(sharded),
                    fanout,
                    "to every decode rank"
                    if direct
                    else "to the peer rank (the decode broadcasts)",
                )
        request_info.dcp_fanout = fanout

    @staticmethod
    def _check_fanout_spans(
        task: WriteTask,
        request_info: RemoteAllocInfo,
        sharded: set[int],
        dcp_size: int,
    ) -> None:
        """Each DCP-sharded group's decode table must cover what the prefill
        ranks hold, and no more than one extra block (the decode's tail block
        for the token it recomputes)."""
        assert request_info.block_ids is not None
        for group in sorted(sharded):
            num_local = len(task.local_block_ids[group])
            num_remote = len(request_info.block_ids[group])
            if num_local and not (
                dcp_size * (num_local - 1) < num_remote <= dcp_size * num_local + 1
            ):
                raise MoRIIOError(
                    f"MoRIIO WRITE: DCP{dcp_size} fan-out span mismatch in "
                    f"group {group}: {num_local} prefill blocks per rank, "
                    f"{num_remote} decode blocks"
                )

    def _refuse_transfer(
        self, task: WriteTask, request_info: RemoteAllocInfo, error: Exception
    ) -> None:
        """Fail one transfer through the WRITE cancel path: every decode rank
        this rank writes gets write_cancelled and fails the request; this
        rank's blocks are released. Nothing has been written."""
        logger.error(
            "MoRIIO WRITE: failing request %s (transfer %s): %s",
            task.request_id,
            task.transfer_id,
            error,
        )
        self.schedule_cancel(
            WriteCancelTask(
                request_id=task.request_id,
                transfer_id=task.transfer_id,
                remote_notify_port=task.remote_notify_port,
                remote_ip=task.remote_ip,
                multi_pod_hosts=list(task.multi_pod_hosts),
                remote_dp_size_local=task.remote_dp_size_local,
                remote_dp_size=task.remote_dp_size,
                tp_mapping=task.tp_mapping,
            )
        )

    def _tally_write_bytes(
        self, request_info: RemoteAllocInfo, plan: LayerTransferPlan
    ) -> None:
        if request_info.write_bytes is None:
            request_info.write_bytes = {}
        entry = request_info.write_bytes.setdefault(plan.layer_name, [0, 0])
        entry[0] += len(plan.transfer_sizes)
        entry[1] += sum(plan.transfer_sizes)

    def _log_write_bytes(
        self, request_id: str, transfer_id: TransferId, request_info: RemoteAllocInfo
    ) -> None:
        """One line per transfer: ranges and bytes posted per KV cache group."""
        groups: dict[int, list[int]] = {}
        for layer_name, (ranges, nbytes) in (request_info.write_bytes or {}).items():
            entry = groups.setdefault(
                self.worker.layer_to_group.get(layer_name, -1), [0, 0, 0]
            )
            entry[0] += 1
            entry[1] += ranges
            entry[2] += nbytes
        total = sum(entry[2] for entry in groups.values())
        logger.info(
            "MoRIIO WRITE req=%s transfer=%s tp%d dcp_fanout=%s skip_blocks=%s "
            "write_bytes=%d (%.1f MB): %s",
            request_id,
            transfer_id,
            self.worker.tp_rank,
            request_info.dcp_fanout,
            request_info.skip_blocks,
            total,
            total / 1e6,
            "; ".join(
                f"g{gid} x{layers}: {ranges} ranges {nbytes / 1e6:.1f} MB"
                for gid, (layers, ranges, nbytes) in sorted(groups.items())
            ),
        )

    def _prepare_transfer_plan(
        self,
        task: WriteTask,
        request_info: RemoteAllocInfo,
        remote_moriio_meta: MoRIIOAgentMetadata,
        remote_engine_id: str | None = None,
        target: "WriteTarget | None" = None,
    ) -> LayerTransferPlan:
        """Prepare the transfer plan for a layer.

        Args:
            task: The write task
            request_info: Remote allocation information
            remote_moriio_meta: Metadata of the remote MoRIIO agent
            remote_engine_id: Destination engine ID used to resolve remote offsets
            target: Consumer rank and head slice to write; None writes the
                whole shard

        Returns:
            The transfer plan

        """
        layer_cache = self.worker.kv_caches[task.layer_name]
        if remote_engine_id is None:
            remote_engine_id = task.dst_engine_id
        self.worker._check_peer_block_size(task.layer_name, remote_moriio_meta)
        target_rank = -1 if target is None else target.tp_rank
        key = (task.layer_name, *_get_write_geometry_key(layer_cache), target_rank)
        offsets = request_info.transfer_offsets.get(key)
        if offsets is None:
            group = self.worker.layer_to_group[task.layer_name]
            assert request_info.block_ids is not None
            local_blocks = task.local_block_ids[group]
            remote_blocks = request_info.block_ids[group]
            dcp_fanout = request_info.dcp_fanout or 1
            if dcp_fanout > 1 and group in self.worker.dcp_sharded_transfer_groups():
                # This rank holds every dcp_fanout-th decode block; the skip
                # count is in decode blocks.
                local_blocks, remote_blocks = pair_write_dcp_fanout_blocks(
                    local_blocks,
                    remote_blocks,
                    dcp_fanout,
                    self.worker.tp_rank % dcp_fanout,
                    _num_skip_blocks(request_info, group, remote_blocks),
                )
            else:
                if num_skip := _num_skip_blocks(request_info, group, local_blocks):
                    # The decoder has these leading blocks from its prefix
                    # cache. Both tables start at the same token, so drop the
                    # same count.
                    local_blocks = local_blocks[num_skip:]
                    remote_blocks = remote_blocks[num_skip:]
                if self.worker._has_mamba:
                    # D can reserve a tail block for the token recomputed
                    # locally.
                    remote_blocks = remote_blocks[: len(local_blocks)]
            if (
                target is None
                or task.tp_mapping is None
                or (
                    task.tp_mapping.copies_whole_block(target)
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

    def _do_layer_write(self, plan: LayerTransferPlan, sessions: list) -> list[Any]:
        """Perform the actual layer write.

        Args:
            plan: The transfer plan
            sessions: List of transfer sessions

        """
        if not plan.transfer_sizes:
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
            if transfer_id in self._cancel_requested:
                return
            expected = request_info.writes_expected
            if expected is None or request_info.writes_done < expected:
                return
            if request_info.completion_notified:
                return
            request_id = request_info.completion_request_id
            if request_id is None:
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
            request_info.completion_notified = True

        # Wait for this request's transfers to complete.
        self.worker.moriio_wrapper.waiting_for_transfer_complete(transfer_statuses)
        with self._write_state_lock:
            request_info.transfer_statuses.clear()

        # Consider using RDMA immediate data in decode side
        # to eliminate the need for this notification.
        # Consider including the first gen token from prefill in the notification

        if request_info.write_bytes is not None:
            self._log_write_bytes(request_id, transfer_id, request_info)

        # Send completion notification
        for (remote_ip, remote_port), num_writers in notify_targets.items():
            self.worker.moriio_wrapper.send_notify(
                transfer_id,
                remote_ip,
                remote_port,
                message_type="write_done",
                # The consumer rank has its KV once every writer reported.
                message_fields=(
                    {"num_writers": num_writers, "writer_rank": self.worker.tp_rank}
                ),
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
            "Completed transfer for (request, transfer) %s, %s, notified %s",
            request_id,
            transfer_id,
            notify_targets,
        )

    def _resolve_notify_endpoint(
        self,
        task: WriteTask | WriteCancelTask,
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
        remote_ip = task.remote_ip
        if task.multi_pod_hosts and dp_local > 0:
            remote_pod = pod_index(decode_dp_rank, dp_local)
            if 0 <= remote_pod < len(task.multi_pod_hosts):
                remote_ip = task.multi_pod_hosts[remote_pod]
        if tp_rank is None:
            tp_rank = self.worker.tp_rank
        # Same offset the consumer binds its notify socket at (MoRIIOConfig).
        remote_port = task.remote_notify_port + get_port_offset(
            fold_local_rank(decode_dp_rank, dp_local), tp_rank
        )
        return remote_ip, remote_port

    def _resolve_notify_endpoints(
        self, task: WriteTask | WriteCancelTask, decode_dp_rank: int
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

    def __init__(
        self,
        moriio_engine: "IOEngine | None" = None,
        tp_rank: int = 0,
        dp_rank: int = 0,
        transfer_timeout: float = MoRIIOConstants.DEFAULT_TRANSFER_TIMEOUT,
        use_dmabuf_kv: bool = False,
    ):
        self.tp_rank = tp_rank
        self.dp_rank = dp_rank
        self.moriio_engine = moriio_engine
        self._dmabuf_pool = None
        self._dmabuf_device: int | None = None
        self._registered_tensors: list[torch.Tensor] = []
        if use_dmabuf_kv:
            from mori.io import make_hip_gem_mem_pool

            self._dmabuf_device = torch.accelerator.current_device_index()
            self._dmabuf_pool = make_hip_gem_mem_pool(self._dmabuf_device)
        self.remote_memory_metadata = None
        self.local_memory_registered = False
        self.local_memory_metadata = None
        self.transfer_status: list[Any] = []
        self.remote_engine_ip: str | None = None
        self.notify_port: int | None = None
        self.lock = threading.Lock()
        self.done_req_ids: list[MoRIIOTransferAck] = []
        self.done_remote_allocate_req_dict: dict[TransferId, RemoteAllocInfo] = {}
        self.done_write_cache_req_ids: list[str] = []
        self.failed_write_cache_req_ids: list[str] = []
        # write_done messages received per transfer whose writers are not all in.
        self._write_done_counts: dict[TransferId, int] = {}
        self._write_terminal_contributors: dict[str, dict[int, bool]] = {}
        self._write_terminal_expected: dict[str, int] = {}
        self._completed_write_terminals: OrderedDict[str, None] = OrderedDict()
        self._terminal_transfer_ids: OrderedDict[TransferId, None] = OrderedDict()
        self._transfer_timeout = transfer_timeout
        self.notify_thread: threading.Thread | None = None
        self.sessions: list[IOEngine.Session] = []
        self.paths: dict[str, zmq.Socket] = {}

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

    def register_local_tensor(self, tensor: torch.Tensor):
        assert self.moriio_engine is not None, "MoRIIO engine must be set first"
        try:
            if self._dmabuf_pool is not None:
                from mori.io import hip_gem_lookup

                allocation = hip_gem_lookup(tensor.data_ptr())
                if allocation is None:
                    raise ValueError("KV tensor was not allocated by MoRI HIP GEM")
                base, size, device = allocation
                end = tensor.data_ptr() + tensor.numel() * tensor.element_size()
                if device != self._dmabuf_device or end > base + size:
                    raise ValueError("KV tensor exceeds its MoRI HIP GEM allocation")
            self.local_memory_metadata = self.moriio_engine.register_torch_tensor(
                tensor
            )
            assert self.local_memory_metadata is not None, (
                "register_torch_tensor returned None"
            )
            local_memory_metadata_packed = self.local_memory_metadata.pack()
            # The native registration contains pointers, not tensor references.
            self._registered_tensors.append(tensor)
        except Exception as e:
            raise MoRIIOError(f"Failed to register local memory: {e}") from e
        self.local_memory_registered = True
        return local_memory_metadata_packed

    def get_mem_pool_context(self) -> AbstractContextManager | None:
        if self._dmabuf_pool is None:
            return None
        return torch.cuda.use_mem_pool(self._dmabuf_pool, device=self._dmabuf_device)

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

        # wait_all waits on every status until the deadline; a failure does not
        # end it early, so fail_fast only applies to the polling fallback.
        # Zero means a nonblocking progress call in Mori, not an immediate
        # deadline. Round up so even sub-millisecond waits remain blocking.
        timeout_ms = ceil(self._transfer_timeout * 1000)
        result = wait_all(transfers_to_wait, timeout_ms=timeout_ms)
        if result != StatusCode.SUCCESS:
            details = [
                f"{status.Message()} (code={status.Code()})"
                for status in transfers_to_wait
                if status.Failed()
            ]
            if not details and result in (StatusCode.INIT, StatusCode.IN_PROGRESS):
                details.append(
                    f"RDMA transfer timed out after {self._transfer_timeout:g}s"
                )
            raise TransferError(
                f"MoRIIO batch wait failed ({result}): " + "; ".join(details)
            )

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
            raise TransferError(
                f"{len(errors)}/{len(transfers_to_wait)} transfers failed:\n"
                + "\n".join(errors)
            )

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
                        self._handle_message(msg)
                    except Exception as e:
                        logger.error("Error processing message: %s", e)
                        raise HandshakeError(f"Error processing message: {e}") from e

        self.notify_thread = threading.Thread(
            target=_async_wait, daemon=True, name="moriio-notify-listener"
        )
        self.notify_thread.start()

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
        elif message_type == "write_cancelled":
            self._handle_write_terminal_message(data, cancelled=True)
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
            block_ids = (
                [block_notify_list]
                if isinstance(block_notify_list[0], int)
                else block_notify_list
            )
            self.done_remote_allocate_req_dict[transfer_id] = RemoteAllocInfo(
                block_ids=block_ids,
                skip_blocks=_parse_skip_blocks(
                    data.get("skip_blocks"), block_ids, transfer_id
                ),
                consumer_dcp=_parse_consumer_dcp(data.get(WRITE_DCP_KEY), transfer_id),
                consumer_broadcast=_parse_consumer_broadcast(
                    data.get(WRITE_DCP_BROADCAST_KEY), block_ids, transfer_id
                ),
                decode_dp_rank=decode_dp_rank,
            )

    def _handle_write_terminal_message(self, data: dict, cancelled: bool) -> None:
        assert get_role() != ROLE.PRODUCER
        transfer_id = data["transfer_id"]
        expected = int(data["num_writers"])
        rank = int(data["writer_rank"])
        if expected < 1 or rank < 0:
            raise MoRIIOError("Invalid WRITE terminal contributor")
        with self.lock:
            if transfer_id in self._completed_write_terminals:
                return
            previous = self._write_terminal_expected.setdefault(transfer_id, expected)
            if previous != expected:
                raise MoRIIOError("Inconsistent WRITE terminal contributor count")
            contributors = self._write_terminal_contributors.setdefault(transfer_id, {})
            if rank in contributors and contributors[rank] != cancelled:
                raise MoRIIOError("Conflicting WRITE terminal contributor state")
            contributors[rank] = cancelled
            if len(contributors) < expected:
                return
            if len(contributors) != expected:
                raise MoRIIOError("Too many WRITE terminal contributors")
            (
                self.failed_write_cache_req_ids
                if any(contributors.values())
                else self.done_write_cache_req_ids
            ).append(transfer_id)
            del self._write_terminal_contributors[transfer_id]
            del self._write_terminal_expected[transfer_id]
            self._completed_write_terminals[transfer_id] = None
            while len(self._completed_write_terminals) > _MAX_TERMINAL_TRANSFER_IDS:
                self._completed_write_terminals.popitem(last=False)

    def _handle_write_done_message(self, data: dict):
        if "writer_rank" in data:
            self._handle_write_terminal_message(data, cancelled=False)
            return
        assert get_role() != ROLE.PRODUCER, (
            "Only decode can get WRITE completion messages"
        )
        transfer_id = data["transfer_id"]
        num_writers = int(data.get("num_writers", 1))
        with self.lock:
            received = self._write_done_counts.get(transfer_id, 0) + 1
            if received < num_writers:
                self._write_done_counts[transfer_id] = received
                return
            self._write_done_counts.pop(transfer_id, None)
            self.done_write_cache_req_ids.append(transfer_id)

    def _handle_write_failed_message(self, data: dict):
        assert get_role() != ROLE.PRODUCER, "Only decode can get WRITE failure messages"
        transfer_id = data["transfer_id"]
        with self.lock:
            self._write_done_counts.pop(transfer_id, None)
            self.failed_write_cache_req_ids.append(transfer_id)

    def _handle_release_message(self, data: dict):
        assert get_role() == ROLE.PRODUCER, (
            "Only prefill can get transfer release messages"
        )
        transfer_id = data["transfer_id"]
        consumer_tp_size = int(data.get("consumer_tp_size", 1))
        readers = int(data.get("readers", 0))
        if consumer_tp_size <= 0 or readers < 0:
            raise MoRIIOError(
                f"Invalid consumer_tp_size {consumer_tp_size} / readers "
                f"{readers} in release message"
            )
        with self.lock:
            self.done_req_ids.append(
                MoRIIOTransferAck(transfer_id, consumer_tp_size, readers)
            )
            self.done_remote_allocate_req_dict.pop(transfer_id, None)
            self._mark_transfer_terminal_locked(transfer_id)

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

        if path not in self.paths:
            ctx = zmq.Context.instance()
            sock = make_zmq_socket(
                ctx=ctx, path=path, socket_type=zmq.DEALER, bind=False
            )
            self.paths[path] = sock

        req_list = req_ids if isinstance(req_ids, list) else [req_ids]

        sock = self.paths[path]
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
            self.paths.pop(path, None)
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
