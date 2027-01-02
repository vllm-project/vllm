# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import contextlib
import errno
import functools
import ipaddress
import logging
import math
import os
import queue
import select
import socket
import threading
import time
from collections import OrderedDict, defaultdict
from collections.abc import Collection
from concurrent.futures import Future, ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, cast

import msgpack
import msgspec
import numpy as np
import regex as re
import torch
import zmq

from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import KVTransferConfig, VllmConfig
from vllm.config.kv_transfer import KVCacheAccess
from vllm.distributed.kv_transfer.kv_connector.utils import (
    BlockIds,
    clip_ssm_state_blocks,
    get_current_attn_backends,
    reject_mixed_dcp_sizes,
    sliding_window_transfer_blocks,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    KVConnectorTransferResults,
    KVConnectorWorkerMetadata,
    KVLoadRange,
    SupportsHMA,
)
from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_common import (
    ROLE,
    EngineId,
    HandshakeError,
    HandshakeRefusedError,
    MoRIIOAgentMetadata,
    MoRIIOConfig,
    MoRIIOConnectorMetadata,
    MoRIIOConnectorWorkerMetadata,
    MoRIIOConstants,
    MoRIIOError,
    MoRIIOMode,
    MoRIIOTransferAck,
    ReqId,
    ReqMeta,
    TransferBatchState,
    TransferError,
    TransferId,
    WriteTask,
    WriteTransferState,
    _positive_finite_timeout,
    fill_remote_pod_from_config,
    fold_local_rank,
    get_moriio_mode,
    get_peer_zmq_from_request_id,
    get_port_offset,
    get_role,
    parse_moriio_zmq_address,
    pod_index,
    resolve_host_ip,
    set_role,
    supports_zero_submit_abort,
    validate_peer_window_reaches,
    zmq_ctx,
)
from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_engine import (
    _MAX_HEARTBEAT_IDS_PER_MESSAGE,
    MoRIIOWrapper,
    MoRIIOWriter,
)
from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_engine import (
    _MAX_TERMINAL_TRANSFER_IDS as _MAX_HEARTBEAT_OFFERS,
)
from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_heartbeat import (
    MoRIIOHeartbeat,
)
from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_layout import (
    HeadLayout,
    LayerTransferGeometry,
    MambaOffsetTemplate,
    MambaStateLayout,
    apply_mamba_offset_template,
    build_mamba_offset_template,
    compute_block_transfer_offsets,
    compute_head_slice_offsets,
    compute_mamba_conv_split_count,
    compute_mamba_slice_offsets,
    compute_token_run_offsets,
    get_layer_head_layout,
    get_layer_transfer_geometry,
    get_mamba_state_layout,
    get_nvfp4_page_split,
    get_token_run_table,
    is_mla_cache_layer,
    is_tp_replicated_layer,
    iter_layer_registration_regions,
    kda_conv_ssm,
    validate_transfer_block_ids,
)
from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_tp_mapping import (
    DCPWriteRuns,
    MoRIIOWriteTPMapping,
    WriteTarget,
    compute_write_tp_mapping,
    validate_peer_dcp_layout,
)
from vllm.distributed.kv_transfer.kv_connector.v1.ssm_conv_transfer_utils import (
    MambaConvSplitInfo,
    derive_mamba_conv_split,
)
from vllm.distributed.parallel_state import (
    get_tensor_model_parallel_world_size,
    get_tp_group,
    get_world_group,
)
from vllm.forward_context import ForwardContext
from vllm.logger import init_logger
from vllm.model_executor.models.utils import extract_layer_index
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.utils.math_utils import cdiv
from vllm.utils.network_utils import (
    make_zmq_path,
    make_zmq_socket,
)
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.kv_cache_utils import is_mamba_group, resolve_dcp_kv_block_size
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    MambaSpec,
    prefix_lookup_groups,
)
from vllm.v1.metrics.cache_hit_source import CacheHitSource
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import RequestStatus

if TYPE_CHECKING:
    from vllm.v1.attention.backend import AttentionMetadata
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.request import Request

logger = init_logger(__name__)

# Backoff bounds for re-posting an RDMA READ that the NIC rejected because the
# send queue was full. A separate CQ-poll thread drains completions, so the
# wait only needs to be long enough for it to make progress.
_SQ_FULL_BACKOFF_INITIAL_S = 0.001
_SQ_FULL_BACKOFF_MAX_S = 0.05
_MAX_LOCAL_MAMBA_TAIL_BLOCKS = 1
# A WRITE failure is broadcast to every decode DP rank, so ranks that never
# see the request would otherwise keep its transfer id forever.
_MAX_UNMATCHED_WRITE_FAILURES = 4096
_MAX_FINISHED_TRANSFER_IDS = 4096


class _PrefillProbe:
    """A non-blocking TCP connect to a prefill's notify port.

    An accepted connection only shows that a process listens there: the
    kernel accepts for a stopped or busy prefill too. It proves nothing about
    writes, so a receive's blocks are never freed on its result. Anything but
    a numeric address, or any socket error, counts as not accepted.
    """

    def __init__(self, host: str, port: int, timeout: float):
        self._sock: socket.socket | None = None
        self._deadline = time.monotonic() + timeout
        self.accepted: bool | None = None
        self.done_at = 0.0
        try:
            family = (
                socket.AF_INET6
                if ipaddress.ip_address(host).version == 6
                else socket.AF_INET
            )
            self._sock = socket.socket(family, socket.SOCK_STREAM)
            self._sock.setblocking(False)
            self._poller = select.poll()
            self._poller.register(self._sock, select.POLLOUT)
            err = self._sock.connect_ex((host, port))
        except (OSError, ValueError, OverflowError):
            err = errno.EINVAL
        if err not in (0, errno.EINPROGRESS, errno.EINTR):
            self._finish(False)

    def poll(self) -> bool | None:
        """Whether the connection was accepted; None while undecided."""
        if self._sock is not None:
            try:
                if self._poller.poll(0):
                    err = self._sock.getsockopt(socket.SOL_SOCKET, socket.SO_ERROR)
                    self._finish(err == 0)
                elif time.monotonic() >= self._deadline:
                    self._finish(False)
            except OSError:
                self._finish(False)
        return self.accepted

    def close(self) -> None:
        if self._sock is not None:
            self._finish(False)

    def _finish(self, accepted: bool) -> None:
        if self._sock is not None:
            with contextlib.suppress(OSError):
                self._sock.close()
            self._sock = None
        self.accepted = accepted
        self.done_at = time.monotonic()


try:
    from mori.io import (
        BackendType,
        IOEngine,
        IOEngineConfig,
    )

    logger.info("MoRIIO is available")
    MoRIIO_enabled = True
except ImportError:
    logger.error("MoRIIO is not available")
    MoRIIO_enabled = False


def is_moriio_available() -> bool:
    return MoRIIO_enabled


def _describe_memory(memory_desc: Any) -> str:
    """Identify a MoRI memory descriptor for error messages."""
    fields = ("engine_key", "device_id", "device_bus_id", "size")
    return (
        "{"
        + ", ".join(f"{name}={getattr(memory_desc, name, '?')}" for name in fields)
        + "}"
    )


def get_moriio_remote_tp_rank(
    local_tp_rank: int, local_tp_size: int, remote_tp_size: int
) -> int:
    if local_tp_size <= 0 or remote_tp_size <= 0:
        raise ValueError("TP sizes must be positive")
    if local_tp_rank < 0 or local_tp_rank >= local_tp_size:
        raise ValueError(
            f"local_tp_rank {local_tp_rank} must be in [0, {local_tp_size})"
        )
    if remote_tp_size == local_tp_size:
        return local_tp_rank
    if remote_tp_size > local_tp_size:
        if remote_tp_size % local_tp_size != 0:
            raise ValueError(
                f"remote tp_size {remote_tp_size} must be a multiple of local "
                f"tp_size {local_tp_size} for heterogeneous-TP P/D"
            )
        return local_tp_rank * (remote_tp_size // local_tp_size)
    if local_tp_size % remote_tp_size != 0:
        raise ValueError(
            f"local tp_size {local_tp_size} must be a multiple of remote "
            f"tp_size {remote_tp_size} for heterogeneous-TP P/D"
        )
    return local_tp_rank // (local_tp_size // remote_tp_size)


def get_moriio_read_holder_tp_ranks(
    local_tp_rank: int, local_tp_size: int, remote_tp_size: int
) -> tuple[int, ...]:
    """Remote TP ranks that hold a local rank's share of a READ request.

    Each of them frees its blocks only once this rank releases it.
    """
    first = get_moriio_remote_tp_rank(local_tp_rank, local_tp_size, remote_tp_size)
    if remote_tp_size <= local_tp_size:
        return (first,)
    return tuple(range(first, first + remote_tp_size // local_tp_size))


def validate_moriio_heterogeneous_tp_kv_heads(
    local_tp_size: int,
    remote_tp_size: int,
    total_num_kv_heads: int,
    is_mla: bool,
) -> None:
    if is_mla or local_tp_size == remote_tp_size:
        return
    if local_tp_size <= 0 or remote_tp_size <= 0 or total_num_kv_heads <= 0:
        raise ValueError("TP sizes and total_num_kv_heads must be positive")
    if min(local_tp_size, remote_tp_size) >= total_num_kv_heads:
        return
    raise NotImplementedError(
        "MoRIIO heterogeneous TP requires replicated KV heads on both "
        f"prefill and decode. Got total_num_kv_heads={total_num_kv_heads}, "
        f"local_tp_size={local_tp_size}, remote_tp_size={remote_tp_size}."
    )


def get_moriio_peer_tp_size(params: dict[str, Any] | None, local_tp_size: int) -> int:
    """TP size of the peer named in `kv_transfer_params`; unknown means equal."""
    params = params or {}
    return int(params.get("remote_tp_size") or params.get("tp_size") or local_tp_size)


def get_moriio_expected_ack_count(producer_tp_size: int, consumer_tp_size: int) -> int:
    if producer_tp_size <= 0 or consumer_tp_size <= 0:
        raise ValueError("TP sizes must be positive")
    if consumer_tp_size <= producer_tp_size:
        return 1
    if consumer_tp_size % producer_tp_size != 0:
        raise ValueError(
            f"consumer tp_size {consumer_tp_size} must be a multiple of "
            f"producer tp_size {producer_tp_size} for heterogeneous-TP P/D"
        )
    return consumer_tp_size // producer_tp_size


def resolve_moriio_transfer_ack(
    ack: MoRIIOTransferAck | TransferId,
    producer_tp_size: int,
    live_transfer_ids: Collection[TransferId],
    notification_counts: dict[TransferId, int],
    completed_transfer_ids: set[TransferId],
) -> TransferId | None:
    if isinstance(ack, str):
        ack = MoRIIOTransferAck(ack)
    transfer_id = ack.transfer_id
    if transfer_id not in live_transfer_ids:
        return None
    if transfer_id in completed_transfer_ids:
        return None

    expected_acks = get_moriio_expected_ack_count(
        producer_tp_size, ack.consumer_tp_size
    )
    count = notification_counts.get(transfer_id, 0) + 1
    if count < expected_acks:
        notification_counts[transfer_id] = count
        return None

    notification_counts.pop(transfer_id, None)
    completed_transfer_ids.add(transfer_id)
    return transfer_id


class MoRIIOConnector(KVConnectorBase_V1, SupportsHMA):
    _cache_hit_source = CacheHitSource.P2P

    @classmethod
    def kv_cache_access(cls, kv_transfer_config: KVTransferConfig) -> KVCacheAccess:
        # Registers the device KV cache with an RDMA engine.
        return KVCacheAccess.REGISTERS

    @classmethod
    def supports_sleep_mode(cls, kv_transfer_config: KVTransferConfig) -> bool:
        return False

    @classmethod
    def get_required_kvcache_layout(cls, vllm_config: VllmConfig) -> str | None:
        """Prefer a head-major block layout (LBHNC) for non-MLA models.

        With heterogeneous TP (e.g. a TP4 producer feeding a TP1 consumer) each
        producer rank writes only its own KV heads into the consumer's blocks.
        In a token-major layout (LBNHC) those heads are interleaved per token,
        so one block needs block_size RDMA writes of a single head slice each
        instead of one contiguous write, and long prompts exceed the QP send
        queue depth ("SQ full"). Same choice as NixlConnector, including its
        MLA rule: an MLA cache has one latent head replicated on every rank, so
        the layout does not matter there.

        The AITER shuffle KV layout is left to the attention backend: its decode
        kernel needs K and V as separate dense planes (LHBNC), which LBHNC
        breaks. LHBNC keeps heads outside tokens, so transfers stay contiguous.
        """
        if vllm_config.model_config is None:
            return None
        if vllm_config.model_config.use_mla:
            return None
        if rocm_aiter_ops.is_shuffle_kv_cache_enabled():
            return None
        logger.info_once(
            "MoRIIOConnector setting KV cache layout to LBHNC (head-major blocks: "
            "one RDMA write per block per head slice)."
        )
        return "LBHNC"

    @property
    def supports_divergent_local_hybrid_hits(self) -> bool:
        # READ transfers the recurrent-state slot whenever external tokens
        # remain. A full local hit transfers nothing, because the scheduler then
        # reconciles to the boundary every group agrees on.
        if self.mode == MoRIIOMode.READ:
            return self._transfers_mamba_state
        sched = self.connector_scheduler
        return sched is not None and sched.write_completes_divergent_hits

    @property
    def supports_transfer_polling(self) -> bool:
        return True

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig",
    ):
        super().__init__(vllm_config, role, kv_cache_config)
        assert vllm_config.kv_transfer_config is not None, (
            "kv_transfer_config must be set for MoRIIOConnector"
        )
        reject_mixed_dcp_sizes(vllm_config)

        self.kv_transfer_config = vllm_config.kv_transfer_config
        self._set_port_defaults(vllm_config)

        self.engine_id = (
            str(resolve_host_ip(self.kv_transfer_config.kv_connector_extra_config))
            + ":"
            + str(self.kv_transfer_config.kv_connector_extra_config["handshake_port"])
        )
        self.mode = get_moriio_mode(self.kv_transfer_config)
        parallel_config = vllm_config.parallel_config
        if parallel_config.pipeline_parallel_size > 1 and (
            self.mode != MoRIIOMode.WRITE
            or self.kv_transfer_config.kv_role != "kv_producer"
        ):
            raise NotImplementedError(
                "MoRIIOConnector supports pipeline_parallel_size > 1 only on "
                "the producer in WRITE mode, got kv_role="
                f"{self.kv_transfer_config.kv_role!r} in {self.mode.value} mode"
            )
        if (
            parallel_config.pipeline_parallel_size > 1
            and parallel_config.nnodes_within_dp > 1
        ):
            # The first stage forwards the decode's allocations and releases
            # to the other stages on its own host.
            raise NotImplementedError(
                "MoRIIOConnector with pipeline_parallel_size > 1 requires all "
                "pipeline stages on one node, got "
                f"{parallel_config.nnodes_within_dp} nodes"
            )
        self._transfers_mamba_state = any(
            group.enable_kv_transfer and is_mamba_group(group)
            for group in kv_cache_config.kv_cache_groups
        )
        if role == KVConnectorRole.SCHEDULER:
            self.connector_scheduler: MoRIIOConnectorScheduler | None = (
                MoRIIOConnectorScheduler(vllm_config, self.engine_id, kv_cache_config)
            )
            self.connector_worker: MoRIIOConnectorWorker | None = None
        elif role == KVConnectorRole.WORKER:
            self.connector_scheduler = None
            self.connector_worker = MoRIIOConnectorWorker(
                vllm_config, self.engine_id, kv_cache_config
            )
        logger.info(
            "Initialized MoRIIO Connector,engine_id:%s,role: %s",
            self.engine_id,
            role.value,
        )

    ############################################################
    # Scheduler Side Methods
    ############################################################

    def _set_port_defaults(self, vllm_config: VllmConfig):
        assert vllm_config.kv_transfer_config is not None, (
            "kv_transfer_config must be set for MoRIIOConnector"
        )
        kv_transfer_config = vllm_config.kv_transfer_config
        extra_config = kv_transfer_config.kv_connector_extra_config

        if "handshake_port" not in extra_config or not extra_config["handshake_port"]:
            extra_config["handshake_port"] = MoRIIOConstants.DEFAULT_HANDSHAKE_PORT

        if "notify_port" not in extra_config or not extra_config["notify_port"]:
            extra_config["notify_port"] = MoRIIOConstants.DEFAULT_NOTIFY_PORT

    def get_num_new_matched_tokens(
        self, request: "Request", num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.get_num_new_matched_tokens(
            request, num_computed_tokens
        )

    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ):
        assert self.connector_scheduler is not None
        return self.connector_scheduler.update_state_after_alloc(
            request, blocks, num_external_tokens, self.connector_worker
        )

    @property
    def supports_load_range(self) -> bool:
        # WRITE on D: P skips each full-attention group's blocks before the
        # range and still pushes every sliding window, ring buffer and Mamba
        # state.
        sched = self.connector_scheduler
        groups = self._kv_cache_config.kv_cache_groups
        return (
            sched is not None
            and sched.mode == MoRIIOMode.WRITE
            and not sched.is_producer
            # Only the hybrid notify sends every group's blocks.
            and (len(groups) == 1 or sched._is_hma_required)
            and self._kv_cache_config.transfer_group_ids == tuple(range(len(groups)))
            and all(
                issubclass(
                    g.manager_cls,
                    (
                        FullAttentionManager,
                        SlidingWindowManager,
                        MambaManager,
                        CircularBufferManager,
                    ),
                )
                for g in groups
            )
        )

    @functools.cached_property
    def _range_block_sizes(self) -> list[int | None]:
        """Each group's block size, None for groups P pushes whole."""
        dcp_size = self._vllm_config.parallel_config.decode_context_parallel_size
        return [
            resolve_dcp_kv_block_size(g, dcp_size)
            if issubclass(g.manager_cls, FullAttentionManager)
            else None
            for g in self._kv_cache_config.kv_cache_groups
        ]

    @functools.cached_property
    def load_range_alignment(self) -> int | None:
        # A range start must end a block in every full-attention group.
        return math.lcm(*(b for b in self._range_block_sizes if b is not None))

    def get_loadable_window_group_ids(
        self, request: "Request", end_token: int
    ) -> tuple[int, ...]:
        if not self.supports_load_range:
            return ()
        # Only the endpoint of this request's WRITE load has complete states.
        end, _ = self.get_num_new_matched_tokens(request, 0)
        if not end or end_token != end:
            return ()
        return tuple(i for i, b in enumerate(self._range_block_sizes) if b is None)

    def update_state_after_alloc_for_range(
        self, request: "Request", blocks: "KVCacheBlocks", load_range: KVLoadRange
    ) -> None:
        assert self.connector_scheduler is not None
        sizes = self._range_block_sizes
        # Nonempty ranges start on block boundaries. A window-only load
        # also skips the partial final block owned by the preceding source.
        skips = [0 if b is None else cdiv(load_range.start_token, b) for b in sizes]
        max_blocks = None
        if len(sizes) == 1 and sizes[0] is not None:
            # One full-attention group: P stops at the range end.
            max_blocks = cdiv(load_range.end_token, sizes[0])
        self.connector_scheduler.update_state_after_alloc(
            request,
            blocks,
            load_range.num_tokens,
            self.connector_worker,
            min_skip_blocks=skips[0] if len(skips) == 1 else skips,
            max_blocks=max_blocks,
            window_load=bool(load_range.window_group_ids),
        )

    def on_new_request(self, request: "Request") -> None:
        """Fired when the scheduler admits a request, before any allocation."""
        assert self.connector_scheduler is not None
        self.connector_scheduler.on_new_request(request)

    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput,
    ) -> KVConnectorMetadata:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.build_connector_meta(scheduler_output)

    def request_finished(
        self,
        request: "Request",
        block_ids: list[int],
    ) -> tuple[bool, dict[str, Any] | None]:
        assert self.connector_scheduler is not None
        delay_free, params = self.connector_scheduler.request_finished(
            request, (block_ids,)
        )
        self.connector_scheduler.write_heartbeat_on_finished(
            request.request_id, delay_free
        )
        return delay_free, params

    def request_finished_all_groups(
        self,
        request: "Request",
        block_ids: BlockIds,
    ) -> tuple[bool, dict[str, Any] | None]:
        assert self.connector_scheduler is not None
        if (
            self.connector_scheduler._has_mamba
            and self.connector_scheduler.mode == MoRIIOMode.READ
        ):
            attn_block_ids, mamba_block_groups = (
                self.connector_scheduler.split_block_groups(block_ids, request=request)
            )
            delay_free, params = self.connector_scheduler.request_finished(
                request, attn_block_ids, mamba_block_groups
            )
        else:
            delay_free, params = self.connector_scheduler.request_finished(
                request, block_ids
            )
        self.connector_scheduler.write_heartbeat_on_finished(
            request.request_id, delay_free
        )
        return delay_free, params

    def update_connector_output(self, connector_output: KVConnectorOutput) -> None:
        assert self.connector_scheduler is not None
        self.connector_scheduler.update_connector_output(connector_output)

    def take_unavailable_requests(self) -> set[str]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.take_unavailable_requests()

    ############################################################
    # Worker Side Methods
    ############################################################
    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]):
        assert self.connector_worker is not None
        self.connector_worker.register_kv_caches(kv_caches)

    def get_finished(self, finished_req_ids: set[str]) -> tuple[set[str], set[str]]:
        """Get the finished recving and sending requests."""
        assert self.connector_worker is not None
        return self.connector_worker.get_finished()

    def get_transfer_results(
        self, finished_req_ids: set[str]
    ) -> KVConnectorTransferResults:
        assert self.connector_worker is not None
        return self.connector_worker.get_transfer_results()

    def get_block_ids_with_load_errors(self) -> set[int]:
        """Blocks whose MoRIIO read failed, for the scheduler to recompute."""
        if self.connector_worker is None:
            return set()
        return self.connector_worker.get_block_ids_with_load_errors()

    def build_connector_worker_meta(self) -> KVConnectorWorkerMetadata | None:
        if self.connector_worker is None:
            return None
        return self.connector_worker.build_connector_worker_meta()

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs) -> None:
        assert self.connector_worker is not None
        if self.mode == MoRIIOMode.WRITE and get_role() == ROLE.CONSUMER:
            self.connector_worker.moriio_wrapper.async_wait_reqid()

        assert isinstance(self._connector_metadata, MoRIIOConnectorMetadata)
        self.connector_worker.start_load_kv(self._connector_metadata)

    def wait_for_layer_load(self, layer_name: str) -> None:
        """READs are awaited in start_load_kv, before the forward."""
        pass

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: "AttentionMetadata",
        **kwargs,
    ) -> None:
        # Only producer/prefill saves KV Cache
        if get_role() == ROLE.CONSUMER:
            return
        assert self.connector_worker is not None, (
            "save_kv_layer called on scheduler role"
        )

        assert isinstance(self._connector_metadata, MoRIIOConnectorMetadata), (
            "Connector metadata not initialized yet"
        )
        self.connector_worker.save_kv_layer(
            self._connector_metadata, layer_name, kv_layer, attn_metadata, **kwargs
        )

        return None

    def wait_for_save(self):
        if self.mode != MoRIIOMode.WRITE or get_role() != ROLE.PRODUCER:
            return
        assert self.connector_worker is not None
        assert isinstance(self._connector_metadata, MoRIIOConnectorMetadata), (
            "Connector metadata not initialized yet"
        )
        self.connector_worker.wait_for_save(self._connector_metadata)

    def has_pending_push_work(self) -> bool:
        return (
            self.mode == MoRIIOMode.WRITE
            and self.connector_scheduler is not None
            and bool(
                self.connector_scheduler._deferred_send_deadlines
                # Steps renew the transfers of finished requests.
                or self.connector_scheduler._write_heartbeat_deadlines
            )
        )

    def get_loaded_kv_cache_group_ids(self, request: "Request") -> tuple[int, ...]:
        return self._kv_cache_config.transfer_group_ids

    def shutdown(self):
        if self.connector_worker is not None:
            self.connector_worker.shutdown()
        if self.connector_scheduler is not None:
            self.connector_scheduler.shutdown()

    def has_connector_metadata(self) -> bool:
        """Check whether the connector metadata is currently set.

        Returns:
            bool: True if connector metadata exists, False otherwise.

        """
        try:
            return self._connector_metadata is not None
        except AttributeError:
            return False


def _can_route_read_release(request_id: str, params: dict[str, Any]) -> bool:
    """Whether add_new_req can build a READ release for this request."""
    if (
        not params.get("transfer_id")
        or "remote_engine_id" not in params
        or "remote_block_ids" not in params
    ):
        return False
    if get_peer_zmq_from_request_id(request_id, is_producer=False) is not None:
        return True
    try:
        int(params["remote_handshake_port"])
        int(params["remote_notify_port"])
    except (KeyError, TypeError, ValueError):
        return False
    return bool(params.get("remote_host"))


# MoRI-IO failure messages reported before a transfer's work requests have all
# completed, so DMA may still be in flight. MoRI-IO has no distinct status code
# for them, so match its messages, as _is_sq_full_status does.
_MORI_PRE_COMPLETION_FAILURES = (
    "SQ full",
    "SQ request exceeds capacity",
    "ibv_post_send",
    "rejecting new submissions",
    "submission rejected",
    "verbs async event",
)


def _split_kv_cache_group_kinds(
    kv_cache_config: "KVCacheConfig",
) -> tuple[list[int], list[int]]:
    """Classify kv_cache_groups into (attention_group_indices,
    mamba_group_indices) by whether each group is a Mamba group.

    Groups that opt out of external transfer are absent from
    `KVCacheConfig.transfer_groups`. Returned indices address that filtered
    sequence and therefore also the connector's transfer block payload.
    """
    attn: list[int] = []
    mamba: list[int] = []
    for gi, group in enumerate(kv_cache_config.transfer_groups):
        if is_mamba_group(group):
            mamba.append(gi)
        else:
            attn.append(gi)
    return attn, mamba


def _validate_hybrid_speculation(vllm_config: VllmConfig) -> None:
    speculative_config = vllm_config.speculative_config
    if speculative_config is None:
        return
    # Other hybrid speculative methods need their own transfer validation.
    if not speculative_config.use_dspark():
        raise MoRIIOError(
            "MoRIIO hybrid WRITE supports DSpark speculative decoding only, got "
            f"method={speculative_config.method!r}"
        )


def _validate_mamba_specs(specs: Collection[MambaSpec]) -> MambaSpec | None:
    """Validate the common packed-state contract and return its representative."""
    specs = tuple(specs)
    if not specs:
        return None
    for spec in specs:
        if len(spec.shapes) != 2 or len(spec.dtypes) != 2:
            raise MoRIIOError(
                "MoRIIO hybrid transfer supports exactly two Mamba states "
                "(conv and SSM), got "
                f"{len(spec.shapes)} shapes and {len(spec.dtypes)} dtypes"
            )
    reference = specs[0]
    if any(spec != reference for spec in specs[1:]):
        raise MoRIIOError(
            "MoRIIO hybrid transfer requires all transferable Mamba groups "
            "to use the same cache spec"
        )
    return reference


_PREFILL_ADMISSION_MODES = ("immediate", "after_decode_alloc")


def _prefill_waits_for_decode_alloc(
    kv_transfer_config: KVTransferConfig, mode: MoRIIOMode
) -> bool:
    """Read `kv_connector_extra_config["prefill_admission"]`.

    "immediate" (default): the prefill computes a request as soon as it is
    scheduled. "after_decode_alloc": in WRITE mode the prefill computes a
    request only after the decode has allocated its blocks. READ mode ignores
    the option, since the decode allocates before it reads.
    """
    extra = kv_transfer_config.kv_connector_extra_config
    policy = extra.get("prefill_admission", "immediate")
    if policy not in _PREFILL_ADMISSION_MODES:
        raise ValueError(
            f"Unknown prefill_admission {policy!r}; expected one of "
            f"{_PREFILL_ADMISSION_MODES}"
        )
    return mode == MoRIIOMode.WRITE and policy == "after_decode_alloc"


class MoRIIOConnectorScheduler:
    """Implementation of Scheduler side methods."""

    # Prompt tokens the decode computes itself instead of loading in non-Mamba
    # WRITE mode (0 or 1); set in __init__, see the comment there.
    _write_load_backoff: int = 0
    _wait_for_decode_alloc = False

    def __init__(
        self,
        vllm_config: VllmConfig,
        engine_id: str,
        kv_cache_config: "KVCacheConfig",
    ):
        self.vllm_config = vllm_config
        self.kv_cache_config = kv_cache_config
        assert vllm_config.kv_transfer_config is not None, (
            "kv_transfer_config must be set for MoRIIOConnector"
        )
        self.kv_transfer_config = vllm_config.kv_transfer_config
        self.mode = get_moriio_mode(self.kv_transfer_config)
        self._attn_group_ids, self._mamba_group_ids = _split_kv_cache_group_kinds(
            kv_cache_config
        )
        self._has_mamba = bool(self._mamba_group_ids)
        mamba_spec = None
        if self._has_mamba:
            if not self._attn_group_ids:
                raise MoRIIOError("MoRIIO hybrid transfer requires an attention group")
            mamba_specs = [
                cast(MambaSpec, spec)
                for group_id in self._mamba_group_ids
                for spec in kv_cache_config.transfer_groups[
                    group_id
                ].kv_cache_specs.values()
            ]
            mamba_spec = _validate_mamba_specs(mamba_specs)
            if self.mode == MoRIIOMode.WRITE:
                _validate_hybrid_speculation(vllm_config)
        self._num_ssm_scratch_blocks = 0
        self._mamba_align_block_size: int | None = None
        if mamba_spec is not None:
            mamba_group = kv_cache_config.transfer_groups[self._mamba_group_ids[0]]
            mamba_config = mamba_group.manager_config
            assert isinstance(mamba_config.params, MambaManager.Params)
            self._num_ssm_scratch_blocks = mamba_config.params.num_speculative_blocks
            if mamba_config.params.enable_prefix_caching:
                self._mamba_align_block_size = mamba_group.block_size
        self._mamba_block_size = mamba_spec.block_size if mamba_spec is not None else 0
        self.block_size = vllm_config.cache_config.block_size
        attn_block_size = self.block_size
        max_decode_tail_tokens = 1 + vllm_config.num_lookahead_tokens
        # Per attention group: tokens per page if READ can select by token
        # range, i.e. full attention sharing one prefix-cache lookup (groups
        # looked up separately, e.g. an EAGLE drafter's, may hit shorter);
        # else None.
        self._attn_read_block_sizes: list[int | None] = []
        if self._has_mamba:
            attn_groups = [
                kv_cache_config.transfer_groups[group_id]
                for group_id in self._attn_group_ids
            ]
            dcp_size = vllm_config.parallel_config.decode_context_parallel_size
            attn_block_sizes = [
                resolve_dcp_kv_block_size(g, dcp_size) for g in attn_groups
            ]
            shared_lookup = (
                sum(
                    issubclass(lookup.manager_cls, FullAttentionManager)
                    for lookup in prefix_lookup_groups(attn_groups)
                )
                <= 1
            )
            self._attn_read_block_sizes = [
                block_size
                if shared_lookup and issubclass(g.manager_cls, FullAttentionManager)
                else None
                for g, block_size in zip(attn_groups, attn_block_sizes, strict=True)
            ]
            # The smallest attention block bounds every group's local tail.
            attn_block_size = min(attn_block_sizes)
            # Admission can pad the final prompt token to 1 + num_spec rows;
            # allocate_slots reserves drafter lookahead in addition to those.
            max_decode_tail_tokens += vllm_config.num_speculative_tokens
        self._max_decode_tail_blocks = cdiv(max_decode_tail_tokens, attn_block_size)
        self.engine_id: EngineId = engine_id

        self._is_hma_required = (
            not vllm_config.scheduler_config.disable_hybrid_kv_cache_manager
            and any(
                not issubclass(g.manager_cls, FullAttentionManager)
                for g in kv_cache_config.transfer_groups
            )
        )
        if self._is_hma_required:
            # MoRIIO handles sliding-window and mamba/KDA groups in READ mode.
            # Circular-buffer groups are handled alongside mamba/KDA in READ
            # mode, and without mamba/KDA in WRITE mode, which writes each
            # ring's single block like an attention block. Other hybrid cache
            # specs still fail closed.
            allow_circular_buffer = (
                self._has_mamba if self.mode == MoRIIOMode.READ else not self._has_mamba
            )
            unsupported = [
                g.manager_cls.__name__
                for g in kv_cache_config.transfer_groups
                if not (
                    issubclass(g.manager_cls, FullAttentionManager)
                    or issubclass(g.manager_cls, SlidingWindowManager)
                    or is_mamba_group(g)
                    or (
                        allow_circular_buffer
                        and issubclass(g.manager_cls, CircularBufferManager)
                    )
                )
            ]
            if unsupported:
                raise NotImplementedError(
                    "MoRIIO only supports sliding-window hybrid models (e.g. "
                    "Gemma) and mamba/KDA groups under the hybrid KV cache "
                    "manager. Unsupported KV "
                    f"cache group manager(s): {sorted(set(unsupported))}. Pass "
                    "--disable-hybrid-kv-cache-manager to run without HMA."
                )

        self.blocks_per_sw = [
            sliding_window_transfer_blocks(g) for g in kv_cache_config.transfer_groups
        ]
        # Per-group token span of a block over transfer_groups (matching
        # blocks_per_sw and the connector's block payload; a DCP-sharded group's
        # block spans dcp_size times its local block size), used to clamp each
        # group to its prompt span on the WRITE save path.
        dcp_size = vllm_config.parallel_config.decode_context_parallel_size
        self._group_block_sizes = [
            resolve_dcp_kv_block_size(g, dcp_size)
            for g in kv_cache_config.transfer_groups
        ]
        # Per-group sliding-window reach in tokens over transfer_groups (0: not
        # a sliding-window group): the window minus one plus the cache
        # manager's extra retained tokens, used to select a sliding-window
        # group's retained prompt span on the WRITE path (_prompt_block_span).
        self._group_window_reach = [
            g.sliding_window_reach for g in kv_cache_config.transfer_groups
        ]
        # Without Mamba, a WRITE decode of a sliding-window model loads one
        # prompt token less and computes the last one itself, as the Mamba
        # path does. Loading all N tokens would make its allocation retire the
        # blocks below N - reach, while the recomputed token N - 1 still
        # attends to N - sliding_window: without extra retained tokens, one
        # position the decoder would read from the null block. Both peers cut
        # the transfer at N - 1 (_write_prompt_tokens). There is no switch for
        # it: it follows from the mode and the KV cache groups, so peers with
        # the same mode and hybrid-KV-cache-manager setting agree on it (the
        # handshake checks the groups' sliding-window reaches).
        self._write_load_backoff = int(
            self.mode == MoRIIOMode.WRITE
            and not self._has_mamba
            and self._is_hma_required
            and any(self._group_window_reach)
        )
        # Without Mamba, the WRITE-mode prompt-block clamp selects the same
        # prompt span on both peers for sliding-window groups too, so
        # speculative lookahead blocks no longer misalign them. The Mamba
        # hybrid path selects its sliding-window groups at the producer-computed
        # prefix instead (_prompt_window_blocks).
        if (
            self.mode == MoRIIOMode.WRITE
            and vllm_config.speculative_config is not None
            and any(bps != 0 for bps in self.blocks_per_sw)
            and self.kv_transfer_config.kv_role == "kv_producer"
            and not getattr(
                vllm_config.speculative_config, "prefill_context_kv_only", False
            )
        ):
            logger.warning(
                "MoRIIO WRITE with speculative decoding on a sliding-window "
                "model: set prefill_context_kv_only in the prefill "
                "instance's speculative config, so it reserves no "
                "lookahead KV slots and runs no drafts. The transfer "
                "drops lookahead blocks either way."
            )
        # In WRITE mode and chunked prefill, we perform the write after the last chunk.
        # Hence we need to track once we are in the last chunk. We do this by computing
        # len(block_ids[g]) * block_size[g] for a full attn group g, as hybrid groups
        # may be clipped and hence not reflect the full sequence length. Here we store
        # g and block_size[g] for later.
        self._full_attn_group_idx = 0
        self._full_attn_block_size = self.block_size
        for gi, group in enumerate(kv_cache_config.kv_cache_groups):
            if issubclass(group.manager_cls, FullAttentionManager):
                self._full_attn_group_idx = gi
                self._full_attn_block_size = group.block_size
                break

        self.host_ip = resolve_host_ip(
            self.kv_transfer_config.kv_connector_extra_config
        )
        self.handshake_port = self.kv_transfer_config.kv_connector_extra_config[
            "handshake_port"
        ]
        logger.info("Initializing MoRIIO Scheduler engine_id = %s", engine_id)

        self.side_notify_port = self.kv_transfer_config.kv_connector_extra_config[
            "notify_port"
        ]
        self.tp_size = self.vllm_config.parallel_config.tensor_parallel_size
        # Local DP rank (0..dp_local-1) for port arithmetic; fold_local_rank
        # handles the external-DP sentinel (dp_local==0) so the arithmetic
        # can't ZeroDivisionError at init.
        _pc = self.vllm_config.parallel_config
        self.dp_rank = fold_local_rank(
            _pc.data_parallel_rank, _pc.data_parallel_size_local
        )
        # Only first-pod ranks originate notify to avoid duplicates. Guarding
        # via pod_index keeps _is_kv_master True for the external-DP sentinel
        # (single pod) instead of being silently stuck False.
        self._is_kv_master = (
            pod_index(_pc.data_parallel_rank, _pc.data_parallel_size_local) == 0
        )
        # Global DP rank for pinned request ownership check.
        self._global_dp_rank = self.vllm_config.parallel_config.data_parallel_rank
        self.is_producer = self.kv_transfer_config.kv_role == "kv_producer"
        # Requests that need to start recv/send.
        # New requests are added by update_state_after_alloc in
        # the scheduler. Used to make metadata passed to Worker.
        self._reqs_need_recv: dict[ReqId, tuple[Request, BlockIds]] = {}
        self._reqs_need_save: dict[ReqId, tuple[Request, BlockIds]] = {}
        self._failed_read_block_ids_to_zero: set[int] = set()
        self._reqs_need_abort: dict[ReqId, ReqMeta] = {}
        # Snapshot of kv_transfer_params for chunked prefill recovery.
        self._req_kv_params: dict[ReqId, dict] = {}

        # For chunked prefill, we perform layer-wise access within the final chunk.
        # TODO: Perform transfer at end chunk.
        self._reqs_need_pending_save: dict[ReqId, tuple[Request, BlockIds]] = {}

        if self.is_producer:
            set_role(ROLE.PRODUCER)
        else:
            set_role(ROLE.CONSUMER)
        # Reqs to send and their expiration time
        self._reqs_need_send: dict[ReqId, float] = {}
        # Requests whose block freeing is deferred. READ mode uses the deadline
        # as a missing-ACK watchdog; WRITE mode waits for the worker ACK because
        # only the worker can mark the transfer terminal before blocks are freed.
        # Value: (deadline, transfer_id) for unmapping after completion.
        self._deferred_send_deadlines: dict[ReqId, tuple[float, TransferId | None]] = {}
        self._defer_timeout = float(
            self.kv_transfer_config.kv_connector_extra_config.get(
                "defer_timeout", MoRIIOConstants.DEFAULT_DEFER_TIMEOUT
            )
        )
        # WRITE: P prefills a request only once D has allocated its blocks, so
        # computed KV never waits on P for D blocks (and times out).
        self._wait_for_decode_alloc = _prefill_waits_for_decode_alloc(
            self.kv_transfer_config, self.mode
        )
        self._allocated_transfer_ids: set[TransferId] = set()
        # Transfers whose request finished. The decode allocation or release
        # can still arrive, and nothing would clear it once recorded.
        self._finished_transfer_ids: OrderedDict[TransferId, None] = OrderedDict()
        # Held transfers: the time after which the prefill stops waiting for
        # the decode allocation (first hold + defer_timeout).
        self._admission_deadlines: dict[TransferId, float] = {}
        # Buffer for early ACKs that arrive before request_finished.
        self._pending_sent_acks: dict[ReqId, float] = {}
        self._unfinished_write_sends: set[ReqId] = set()
        self.paths: dict[str, zmq.Socket] = {}
        self.transfer_id_to_request_id: dict[TransferId, ReqId] = {}
        self.request_id_to_transfer_id: dict[ReqId, TransferId] = {}
        # WRITE consumer: requests whose producer push has not been reported
        # in finished_recving yet, mapped to their write_recv_timeout deadline,
        # or None once the request finished (e.g. aborted or timed out). A
        # finished one keeps its transfer_id mapping so the late write_done can
        # still release its delayed-free blocks.
        self._write_recvs_in_flight: dict[ReqId, float | None] = {}
        self._write_recv_timeout = _positive_finite_timeout(
            "kv_connector_extra_config.write_recv_timeout",
            self.kv_transfer_config.kv_connector_extra_config.get(
                "write_recv_timeout", MoRIIOConstants.DEFAULT_WRITE_RECV_TIMEOUT
            ),
        )
        # WRITE lease (P -> D, docs/design/nixl_kv_cache_lease.md reversed).
        # D: a renewed receive fails once silent for 2/3 of the lease; until
        # the first renewal, write_recv_timeout applies (older producers never
        # renew).
        self._kv_lease_duration = _positive_finite_timeout(
            "kv_connector_extra_config.kv_lease_duration",
            self.kv_transfer_config.kv_connector_extra_config.get(
                "kv_lease_duration", MoRIIOConstants.DEFAULT_KV_LEASE_DURATION
            ),
        )
        # Receives P renewed or a decode rank's writers reported -> whether a
        # heartbeat may shorten the deadline (False once writers reported).
        self._write_recvs_renewed: dict[ReqId, bool] = {}
        # Renewed receives past their deadline -> (steps scheduled, time) when
        # this side first saw it.
        self._write_recv_expired_at: dict[ReqId, tuple[int, float]] = {}
        self._num_scheduled_steps = 0
        self._num_outputs = 0
        # A renewed receive whose lease runs out is kept while its prefill's
        # first notify port still accepts connections (a stopped or long step),
        # up to write_recv_timeout after its last heartbeat. Blocks are never
        # freed on a probe: a closed port does not prove that writes stopped.
        self._write_recv_peers: dict[ReqId, tuple[str, int]] = {}
        self._write_recv_heard: dict[ReqId, float] = {}
        self._write_probes: dict[tuple[str, int], _PrefillProbe] = {}
        # P: transfers renewed from admission (on_new_request) until their
        # ACK. After the request finished, renewal stops at the latest when the
        # writer's own bounds (defer_timeout + transfer_timeout) have passed,
        # so a stuck writer cannot hold the decode forever.
        self._write_heartbeat_reqs: dict[ReqId, TransferId] = {}
        self._write_heartbeat_deadlines: dict[ReqId, float] = {}
        self._write_heartbeat_start: dict[TransferId, tuple[list[str], int]] = {}
        self._write_heartbeat_stop: set[TransferId] = set()
        self._write_heartbeat_after_finish = self._defer_timeout + float(
            self.kv_transfer_config.kv_connector_extra_config.get(
                "transfer_timeout", MoRIIOConstants.DEFAULT_TRANSFER_TIMEOUT
            )
        )

    @property
    def write_completes_divergent_hits(self) -> bool:
        """Whether D may keep a local hit that only full-attention groups
        reach: P then writes every other group, so each prefix-cacheable group
        must be transferred."""
        return (
            self.mode == MoRIIOMode.WRITE
            and not self.is_producer
            and (self._has_mamba or self._is_hma_required)
            and all(
                group.enable_kv_transfer
                for group in self.kv_cache_config.kv_cache_groups
                if group.prefix_cacheable
            )
        )

    def get_exchange_clipped_blocks(
        self,
        block_ids: BlockIds,
    ) -> BlockIds:
        """Clip the block list based on the layer type.

        Behavior:
        - sliding window: keep only the last window size blocks
        - full attention: keep all blocks
        """
        if len(block_ids) == 0:
            return []
        if len(block_ids) == len(self.kv_cache_config.kv_cache_groups):
            block_ids = self.kv_cache_config.select_transfer_block_ids(block_ids)
        if not self._is_hma_required:
            return [list(blocks) for blocks in block_ids]
        return [
            blocks[-self.blocks_per_sw[i] :] if self.blocks_per_sw[i] > 0 else blocks
            for i, blocks in enumerate(block_ids)
        ]

    def map_request_id(self, request_id: ReqId, transfer_id: TransferId):
        self.transfer_id_to_request_id[transfer_id] = request_id
        self.request_id_to_transfer_id[request_id] = transfer_id

    def unmap_request_id(
        self, request_id: ReqId, transfer_id: TransferId | None = None
    ):
        """Unmap request_id/transfer_id. Uses transfer_id for lookup if
        exact request_id match fails (handles input_processor mutation)."""
        if request_id in self.request_id_to_transfer_id:
            tid = self.request_id_to_transfer_id[request_id]
            del self.request_id_to_transfer_id[request_id]
            if tid in self.transfer_id_to_request_id:
                del self.transfer_id_to_request_id[tid]
            return

        # Fallback: use transfer_id to find original request_id.
        if transfer_id is not None and transfer_id in self.transfer_id_to_request_id:
            original_rid = self.transfer_id_to_request_id[transfer_id]
            if original_rid != request_id:
                logger.debug(
                    "MoRI-IO unmap via transfer_id: %r -> %r", request_id, original_rid
                )
            if original_rid in self.request_id_to_transfer_id:
                del self.request_id_to_transfer_id[original_rid]
            del self.transfer_id_to_request_id[transfer_id]
            return

        logger.warning(
            "MoRI-IO unmap MISS: rid=%r transfer_id=%r table_size=%d",
            request_id,
            transfer_id,
            len(self.request_id_to_transfer_id),
        )

    def get_num_new_matched_tokens(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> tuple[int | None, bool]:
        """For remote prefill, pull all prompt blocks from remote
        asynchronously relative to engine execution.

        Args:
            request (Request): the request object.
            num_computed_tokens (int): the number of locally
                computed tokens for this request
        Returns:
            * the number of tokens that can be loaded from the
              external KV cache beyond what is already computed.
            * true if the external KV cache tokens will be loaded
              asynchronously (between scheduler steps).

        """
        if self.is_producer:
            # The P-side prompt truncation for hybrid models happens in
            # on_new_request, before the scheduler looks the request up in the
            # prefix cache.
            params = request.kv_transfer_params or {}
            transfer_id = cast(TransferId, params.get("transfer_id"))
            if (
                self._wait_for_decode_alloc
                and params.get("do_remote_decode")
                and transfer_id not in self._allocated_transfer_ids
            ):
                now = time.monotonic()
                deadline = self._admission_deadlines.setdefault(
                    transfer_id, now + self._defer_timeout
                )
                if now < deadline:
                    return None, False
                # The decode never allocated (it rejected the request before
                # scheduling it, or it is gone). Prefill anyway so the request
                # is not held forever; the write then fails after
                # defer_timeout unless the allocation arrives meanwhile.
                logger.warning(
                    "Decode did not allocate blocks for transfer %s within "
                    "%.0f s; prefilling request %s without waiting further.",
                    transfer_id,
                    self._defer_timeout,
                    request.request_id,
                )
                # Stay admitted if this step cannot schedule the request.
                self._allocated_transfer_ids.add(transfer_id)
            return 0, False

        num_prompt_tokens = request.num_prompt_tokens
        num_external_tokens = max(num_prompt_tokens - num_computed_tokens, 0)
        params = request.kv_transfer_params or {}
        if not params.get("do_remote_prefill"):
            return 0, False
        if self.mode == MoRIIOMode.WRITE:
            if self._has_mamba:
                # P pushes h(N-1). Do not publish it under the N-token hash
                # when the scheduler caches a completed asynchronous load.
                num_external_tokens = max(num_external_tokens - 1, 0)
            elif self._write_load_backoff:
                # Computing the last prompt token here keeps its sliding window
                # in this allocation (see _write_load_backoff).
                num_external_tokens = max(num_external_tokens - 1, 0)
            return num_external_tokens, num_external_tokens > 0

        # READ mode always recomputes the last token locally on the decoder.
        #
        # The second element declares who waits for the KV, not whether it has
        # arrived. False keeps the wait on this side: the forward runs in the
        # same step, and the connector blocks in start_load_kv, before the
        # forward, until the KV is really there.
        return max(num_external_tokens - 1, 0), False

    def on_new_request(self, request: "Request") -> None:
        """Scheduler hook fired when a request is admitted.

        The hybrid P-side truncation must land here rather than in
        `get_num_new_matched_tokens`: the scheduler runs the local prefix
        cache lookup first and only then asks the connector, so truncating
        there shortens a prompt whose cache hit was already measured against
        the full length. On a full hit that leaves `num_computed_tokens ==
        num_tokens` and trips the scheduler's `num_new_tokens > 0` assert.
        """
        params = request.kv_transfer_params
        if not (self.is_producer and params and params.get("do_remote_decode")):
            return
        if self.mode == MoRIIOMode.WRITE:
            self._start_write_heartbeat(request.request_id, params)
        if self._has_mamba:
            self._truncate_mamba_request_for_prefill(request)

    def _start_write_heartbeat(self, request_id: ReqId, params: dict[str, Any]) -> None:
        """Renew this WRITE transfer on its decode while the request is here,
        queued or not. Heartbeats go only to the request's decode hosts."""
        transfer_id = params.get("transfer_id") or f"sidecar-{request_id}"
        params = dict(params)
        fill_remote_pod_from_config(
            params, self.kv_transfer_config.kv_connector_extra_config, True
        )
        peer_zmq = get_peer_zmq_from_request_id(request_id, is_producer=True)
        host = (
            parse_moriio_zmq_address(peer_zmq)[0]
            if peer_zmq is not None
            else params.get("remote_host")
        )
        hosts = params.get("remote_hosts") or [host]
        hosts = [str(h) for h in (hosts if isinstance(hosts, list) else [hosts]) if h]
        dp_local = int(params.get("remote_dp_size_local") or 0)
        if not hosts or transfer_id in self._write_heartbeat_reqs.values():
            return
        self._write_heartbeat_reqs[request_id] = transfer_id
        self._write_heartbeat_start[transfer_id] = (hosts, dp_local)

    def _write_stop_heartbeat(self, request_id: ReqId) -> None:
        transfer_id = self._write_heartbeat_reqs.pop(request_id, None)
        self._write_heartbeat_deadlines.pop(request_id, None)
        if transfer_id is not None:
            # Also drops an offer the worker already holds.
            self._write_heartbeat_start.pop(transfer_id, None)
            self._write_heartbeat_stop.add(transfer_id)

    def write_heartbeat_on_finished(self, request_id: ReqId, delay_free: bool) -> None:
        if request_id not in self._write_heartbeat_reqs:
            return
        if not delay_free:
            self._write_stop_heartbeat(request_id)
        else:
            self._write_heartbeat_deadlines.setdefault(
                request_id, time.monotonic() + self._write_heartbeat_after_finish
            )

    def _truncate_mamba_request_for_prefill(self, request: "Request") -> None:
        """P-side only: drop the last prompt token so the prefiller computes
        h(N-1) instead of h(N).

        The decoder recomputes the last token locally to derive h(N) correctly
        (see the READ len-1 accounting in get_num_new_matched_tokens). Guarded
        by `_p_side_truncated` to avoid repeated truncation across a
        preemption/reschedule. Mirrors the NIXL scheduler.
        """
        params = request.kv_transfer_params
        if (
            params is not None
            and not params.get("_p_side_truncated")
            and request.num_prompt_tokens > 1
        ):
            if request.prompt_token_ids is not None:
                request.prompt_token_ids.pop()
            elif request.prompt_embeds is not None:
                request.prompt_embeds = request.prompt_embeds[:-1]
            else:
                return

            request._all_token_ids.pop()
            request.num_prompt_tokens -= 1
            request.max_tokens = 1
            hash_block_size = self.kv_cache_config.hash_block_size
            assert hash_block_size is not None
            request.truncate_block_hashes(
                hash_block_size, self.vllm_config.num_hash_lookahead_tokens
            )
            params["_p_side_truncated"] = True

    def send_notify_block(
        self,
        req_id: ReqId,
        transfer_id: TransferId,
        block_notify_list: list,
        host=None,
        port=None,
        num_skip_blocks: int | list[int] = 0,
    ):
        path = make_zmq_path("tcp", host, port)
        if path not in self.paths:
            ctx = zmq.Context.instance()
            sock = make_zmq_socket(
                ctx=ctx, path=path, socket_type=zmq.DEALER, bind=False
            )
            self.paths[path] = sock

        data = {
            "req_id": req_id,
            "transfer_id": transfer_id,
            "block_notify_list": block_notify_list or [],
            # GLOBAL decode dp rank: producer derives the per-pod notify offset
            # (% dp_local), owning pod index (// dp_local), and write-target
            # from it. Sending the LOCAL rank made child-pod consumers look
            # like master rank 0 and hang in WAITING_FOR_REMOTE_KVS. Single-pod:
            # local == global.
            "decode_rank": self._global_dp_rank,
            "type": "remote_blocks",
            # Opt in to heartbeats on this DP rank's TP rank 0 notify port.
            "heartbeat_port": int(self.side_notify_port)
            + get_port_offset(self.dp_rank, 0, self.tp_size),
            "kv_lease_duration": self._kv_lease_duration,
        }
        if isinstance(num_skip_blocks, list):
            # An older P reads only the int key and writes every block.
            data["num_skip_blocks_per_group"] = num_skip_blocks
        elif num_skip_blocks:
            data["num_skip_blocks"] = num_skip_blocks
        serialized_data = msgpack.dumps(data)
        self.paths[path].send(serialized_data)

    def _send_transfer_release(self, transfer_id: TransferId, host: str, port: int):
        path = make_zmq_path("tcp", host, port)
        if path not in self.paths:
            ctx = zmq.Context.instance()
            sock = make_zmq_socket(
                ctx=ctx, path=path, socket_type=zmq.DEALER, bind=False
            )
            self.paths[path] = sock

        # Unlike the READ-mode release in _pop_done_transfers, which every
        # decode rank sends, this one comes from the decode scheduler once per
        # prefill rank on behalf of all decode ranks. It is the only ACK the
        # prefill rank gets, so advertise a single consumer
        # (get_moriio_expected_ack_count).
        self.paths[path].send(
            msgpack.dumps(
                {
                    "type": "release",
                    "transfer_id": transfer_id,
                    "consumer_tp_size": 1,
                }
            )
        )

    def _release_write_prefill_blocks(self, request_id: ReqId, params: dict[str, Any]):
        transfer_id = params.get("transfer_id")
        if transfer_id is None:
            logger.warning(
                "Cannot release WRITE prefill blocks for request %s: "
                "missing transfer_id",
                request_id,
            )
            return

        remote_dp_rank = params.get("remote_dp_rank", 0)
        remote_host = params.get("remote_host")
        remote_notify_port = params.get("remote_notify_port")
        if remote_host is None or remote_notify_port is None:
            try:
                peer_zmq = get_peer_zmq_from_request_id(request_id, is_producer=False)
                if peer_zmq is None:
                    raise ValueError("no peer zmq address for request")
                remote_host, _, remote_notify_port = parse_moriio_zmq_address(peer_zmq)
            except ValueError:
                logger.warning(
                    "Cannot release WRITE prefill blocks for request %s: "
                    "missing remote notify address",
                    request_id,
                )
                return

        remote_notify_port = int(remote_notify_port)
        dp_local = int(params.get("remote_dp_size_local") or 0)
        hosts = params.get("remote_hosts") or []
        pod_idx = pod_index(remote_dp_rank, dp_local)
        if dp_local > 0 and pod_idx < len(hosts):
            remote_host = hosts[pod_idx]
        local_dp_rank = fold_local_rank(remote_dp_rank, dp_local)
        peer_tp_size = get_moriio_peer_tp_size(params, self.tp_size)
        for tp_index in range(peer_tp_size):
            target_port = remote_notify_port + get_port_offset(
                local_dp_rank, tp_index, peer_tp_size
            )
            self._send_transfer_release(transfer_id, remote_host, target_port)

    def update_state_after_alloc(
        self,
        request: "Request",
        blocks: "KVCacheBlocks",
        num_external_tokens: int,
        connector_worker: "MoRIIOConnectorWorker | None" = None,
        min_skip_blocks: int | list[int] = 0,
        max_blocks: int | None = None,
        window_load: bool = False,
    ):
        """Scheduler-side post-allocation hook (decode leg in WRITE mode).

        In WRITE mode this fires the decode->prefill "blocks ready" notify
        that lets the producer RDMA-Write its KV into the freshly allocated
        decode blocks.

        In hybrid READ mode `blocks` must be the request's complete block
        table (`KVCacheManager.get_blocks`), locally cached prefix included,
        not only the external suffix: full-attention groups are sliced by
        token range, and a table not covering it raises `MoRIIOError`.

        DP-rank routing contract (router-authoritative)
        ------------------------------------------------
        Both legs of a disagg pair must agree on a single prefill DP rank,
        otherwise the notify lands on a rank that never handshook and the
        request hangs until `VLLM_MORIIO_DEFERRED_TIMEOUT_S`.

        The routing authority is the external router/sidecar, NOT the
        connector. The llm-d routing sidecar computes `H = pickDPRank(uuid,
        dp_size)` (see `dp_rank.go`) once and pins BOTH legs to `H` two
        ways: the `X-data-parallel-rank` dispatch header (which vLLM engine
        the leg lands on) and `kv_transfer_params.remote_dp_rank=H` (which
        prefill rank this notify targets), with `remote_dp_rank_override=True`.

        The connector consumes `remote_dp_rank` verbatim and does NOT
        self-derive a rank: an independent hash here could disagree with the
        router's dispatch pin and misroute the notify. For the returnable paths
        (READ / serial WRITE) the prefill leg also echoes back the rank it ran
        on via `request_finished` so routing is pure propagation.

        The owning rank is the only one that originates the notify
        (`remote_dp_rank_override` -> global-rank match; otherwise the
        `_is_kv_master` anti-duplicate gate). See the inline comments
        below for the exactly-once-across-pods reasoning.
        """
        params = request.kv_transfer_params
        if not params:
            return
        # LLM-D sidecar compat: the nixlv2 routing sidecar emits NIXL-shaped
        # kv_transfer_params without MoRI-IO's transfer_id. Synthesize one
        # deterministically from request_id so producer and consumer agree
        # without a sidecar wire-protocol change.
        transfer_id = params.get("transfer_id") or f"sidecar-{request.request_id}"
        params.setdefault("transfer_id", transfer_id)
        fill_remote_pod_from_config(
            params, self.kv_transfer_config.kv_connector_extra_config, self.is_producer
        )
        request_id = request.request_id
        self.map_request_id(request_id, transfer_id)
        # A range load can leave no token here but still the windows and
        # states P writes where it stops.
        expects_write = num_external_tokens > 0 or window_load
        if (
            not self.is_producer
            and self.mode == MoRIIOMode.WRITE
            and params.get("do_remote_prefill")
            and expects_write
        ):
            self._write_recvs_in_flight.setdefault(
                request_id, time.monotonic() + self._write_recv_timeout
            )
        if params.get("do_remote_decode") and self.mode == MoRIIOMode.WRITE:
            local_block_ids: BlockIds = blocks.get_block_ids()
            self._reqs_need_save[request.request_id] = (request, local_block_ids)
            self._unfinished_write_sends.add(request_id)
            # Snapshot params now so chunked-prefill build_connector_meta
            # can recover them on the final chunk even if the live
            # request.kv_transfer_params has been mutated/cleared.
            self._req_kv_params[request.request_id] = dict(params)

        if params is not None and params.get("do_remote_prefill"):
            if self.mode == MoRIIOMode.READ:
                if remote_block_ids := params.get("remote_block_ids"):
                    # remote_engine_id is returned by the prefill's request_finished.
                    # host/ports come from the request_id (parsed in add_new_req).
                    if "remote_engine_id" in params:
                        adjusted_remote_block_ids = remote_block_ids
                        if num_external_tokens > 0:
                            if self._has_mamba:
                                # READ is synchronous, so allocate_slots may hash
                                # destination blocks before this hook runs. Pair
                                # the attention and recurrent-state suffixes
                                # independently.
                                block_ids = blocks.get_block_ids()
                                attn_block_groups, mamba_block_groups = (
                                    self.split_block_groups(block_ids, request=request)
                                )
                                num_attn = len(attn_block_groups)
                                if len(remote_block_ids) != num_attn + len(
                                    mamba_block_groups
                                ):
                                    raise MoRIIOError(
                                        "MoRIIO hybrid READ block group "
                                        "count mismatch: local="
                                        f"{num_attn + len(mamba_block_groups)}, "
                                        f"remote={len(remote_block_ids)}"
                                    )
                                remote_mamba_groups = [
                                    list(group) for group in remote_block_ids[num_attn:]
                                ]
                                aligned_local_attn: list[list[int]] = []
                                aligned_remote_attn: list[list[int]] = []
                                for local_group, remote_group, read_block_size in zip(
                                    attn_block_groups,
                                    remote_block_ids[:num_attn],
                                    self._attn_read_block_sizes,
                                    strict=True,
                                ):
                                    if read_block_size is None:
                                        aligned_local, aligned_remote = (
                                            self._align_read_blocks(
                                                local_group,
                                                list(remote_group),
                                                self._max_decode_tail_blocks,
                                            )
                                        )
                                    else:
                                        aligned_local, aligned_remote = (
                                            self._select_read_attention(
                                                request,
                                                num_external_tokens,
                                                local_group,
                                                list(remote_group),
                                                read_block_size,
                                            )
                                        )
                                    aligned_local_attn.append(aligned_local)
                                    aligned_remote_attn.append(aligned_remote)
                                aligned_local_mamba: list[list[int]] = []
                                aligned_remote_mamba: list[list[int]] = []
                                # split_block_groups removed the scratch
                                # slots. One running-state slot remains, plus
                                # the block cached for N-1 tokens when they end
                                # a block.
                                cached_state_blocks = self._cached_prompt_state_blocks(
                                    request, block_ids
                                )
                                for local_group, remote_group, cached_state in zip(
                                    mamba_block_groups,
                                    remote_mamba_groups,
                                    cached_state_blocks,
                                    strict=True,
                                ):
                                    aligned_local, aligned_remote = (
                                        self._align_read_blocks(
                                            local_group,
                                            remote_group,
                                            _MAX_LOCAL_MAMBA_TAIL_BLOCKS,
                                        )
                                    )
                                    # A later full local hit resumes from
                                    # the block cached for N-1 tokens.
                                    if (
                                        aligned_remote
                                        and cached_state is not None
                                        and cached_state not in aligned_local
                                    ):
                                        aligned_local = [cached_state, *aligned_local]
                                        aligned_remote = [
                                            aligned_remote[-1],
                                            *aligned_remote,
                                        ]
                                    aligned_local_mamba.append(aligned_local)
                                    aligned_remote_mamba.append(aligned_remote)
                                local_block_ids = [
                                    *aligned_local_attn,
                                    *aligned_local_mamba,
                                ]
                                adjusted_remote_block_ids = [
                                    *aligned_remote_attn,
                                    *aligned_remote_mamba,
                                ]
                            else:
                                # Preserve main's per-group HMA representation
                                # for attention-only hybrid models while
                                # accounting for the locally recomputed tail.
                                local_block_ids = self.get_exchange_clipped_blocks(
                                    blocks.get_block_ids()
                                )
                                adjusted_remote_block_ids = []
                                aligned_local_block_ids: list[list[int]] = []
                                for local_group, remote_group in zip(
                                    local_block_ids,
                                    remote_block_ids,
                                    strict=True,
                                ):
                                    aligned_local, aligned_remote = (
                                        self._align_read_blocks(
                                            local_group,
                                            remote_group,
                                            self._max_decode_tail_blocks,
                                        )
                                    )
                                    aligned_local_block_ids.append(aligned_local)
                                    adjusted_remote_block_ids.append(aligned_remote)
                                local_block_ids = aligned_local_block_ids
                        else:
                            # A read here would race the forward. One empty
                            # list per group still lets the worker release P.
                            local_block_ids = [[] for _ in remote_block_ids]

                        self._reqs_need_recv[request.request_id] = (
                            request,
                            local_block_ids,
                        )
                        # Snapshot params for chunked prefill consumption
                        # in build_connector_meta (see comment above).
                        saved_params = dict(params)
                        if num_external_tokens > 0:
                            saved_params["remote_block_ids"] = adjusted_remote_block_ids
                        self._req_kv_params[request.request_id] = saved_params
                    else:
                        logger.warning(
                            "Got invalid KVTransferParams: %s. This "
                            "request will not utilize KVTransfer",
                            params,
                        )

            else:
                # WRITE mode, decode side: notify P that blocks are ready
                assert request.kv_transfer_params is not None, (
                    "kv_transfer_params should not be None"
                )

                remote_dp_rank = request.kv_transfer_params.get("remote_dp_rank", 0)

                # Effective DP fan-out for the per-pod port/host math below
                # (see _remote_dp_rank_for_port / _pod_idx). Capped to the
                # per-pod local size when the router advertises it (Wide-EP).
                _dp_size = int(request.kv_transfer_params.get("remote_dp_size", 1) or 1)
                try:
                    _dp_local = int(
                        request.kv_transfer_params.get("remote_dp_size_local", 0) or 0
                    )
                    if _dp_local > 0:
                        _dp_size = min(_dp_size, _dp_local)
                except (TypeError, ValueError):
                    _dp_local = 0

                # Rank routing is ROUTER-AUTHORITATIVE: honor the router-pinned
                # remote_dp_rank (matched to the X-data-parallel-rank dispatch
                # pin). Self-deriving a rank could disagree and notify a rank
                # that never served the request. If unpinned in a multi-rank
                # deployment, warn instead of guessing.
                if (
                    _dp_size > 1
                    and "remote_dp_rank" not in request.kv_transfer_params
                    and "is_request_leader" not in request.kv_transfer_params
                ):
                    logger.warning(
                        "MoRI-IO decode notify: remote_dp_size=%d but the router "
                        "did not pin remote_dp_rank for request %s; defaulting to "
                        "rank 0. The router must set remote_dp_rank (and the "
                        "X-data-parallel-rank dispatch header) so the prefill and "
                        "decode legs agree on the same rank.",
                        _dp_size,
                        request.request_id,
                    )

                # Only the owning rank originates notify (exactly-once).
                # Priority: is_request_leader > remote_dp_rank_override > _is_kv_master
                _leader_flag = request.kv_transfer_params.get("is_request_leader")
                if _leader_flag is not None:
                    _should_notify = bool(_leader_flag)
                elif request.kv_transfer_params.get("remote_dp_rank_override"):
                    _should_notify = self._global_dp_rank == remote_dp_rank
                else:
                    _should_notify = self._is_kv_master
                if _should_notify and not expects_write:
                    # Nothing left to fetch (full local prefix hit), so release
                    # the producer's blocks instead of sending an empty
                    # allocation, which it rejects.
                    self._release_write_prefill_blocks(
                        request.request_id, request.kv_transfer_params
                    )
                elif _should_notify:
                    peer_zmq = get_peer_zmq_from_request_id(
                        request.request_id, is_producer=False
                    )
                    if peer_zmq is not None:
                        remote_host, _, remote_notify_port = parse_moriio_zmq_address(
                            peer_zmq
                        )
                    else:
                        # Sidecar fallback: use explicit params fields.
                        params = request.kv_transfer_params or {}
                        remote_host = params.get("remote_host") or ""
                        try:
                            remote_notify_port = int(
                                params.get("remote_notify_port") or 0
                            )
                        except (TypeError, ValueError):
                            remote_notify_port = 0
                        if not remote_host or not remote_notify_port:
                            raise ValueError(
                                f"request {request.request_id!r}: "
                                f"request_id has no embedded peer "
                                f"zmq_address and kv_transfer_params is "
                                f"missing remote_host / remote_notify_port "
                                f"(got remote_host={remote_host!r}, "
                                f"remote_notify_port={remote_notify_port!r})"
                            )

                    block_notify_list: list[int] | list[list[int]]
                    num_skip_blocks: int | list[int] = 0
                    if self._has_mamba or self._is_hma_required:
                        block_notify_list = list(
                            self._clamp_to_prompt_blocks(
                                request, blocks.get_block_ids()
                            )
                        )
                        skips = self._local_hit_skip_blocks(
                            request, blocks, block_notify_list
                        )
                        # A range load gives P one skip count per group.
                        if isinstance(min_skip_blocks, list):
                            skips = [
                                max(a, b)
                                for a, b in zip(skips, min_skip_blocks, strict=True)
                            ]
                        if any(skips):
                            num_skip_blocks = skips
                    else:
                        block_ids = blocks.get_block_ids()[0]
                        # The hashed leading blocks are the local prefix-cache
                        # hit and already hold this KV; P writes the rest, up
                        # to the end of a range load.
                        num_skip_blocks = max(
                            len(block_ids)
                            - len(blocks.get_unhashed_block_ids_all_groups()[0]),
                            min_skip_blocks,
                        )
                        block_notify_list = block_ids[:max_blocks]

                    # Wide-EP multi-pod: a pod binds notify sockets only for
                    # its LOCAL ranks, so the port offset must use the per-pod
                    # local rank (% dp_local), not the global rank. Single-pod
                    # is bit-identical (modulus is a no-op).
                    _remote_dp_rank_for_port = fold_local_rank(
                        remote_dp_rank, _dp_local
                    )
                    # The target rank may live on a child pod at a different IP,
                    # so resolve the per-pod host (pod_idx = global // dp_local).
                    # Otherwise a notify for child ranks lands on the master
                    # pod and the request hangs in WAITING_FOR_REMOTE_KVS.
                    _notify_host = remote_host
                    _kvp = request.kv_transfer_params or {}
                    _remote_hosts = _kvp.get("remote_hosts") or []
                    if _dp_local > 0 and _remote_hosts:
                        _pod_idx = pod_index(remote_dp_rank, _dp_local)
                        if 0 <= _pod_idx < len(_remote_hosts):
                            _notify_host = _remote_hosts[_pod_idx]
                    # Every prefill TP rank needs the allocation; ports past
                    # the prefill TP size are not bound.
                    peer_tp_size = get_moriio_peer_tp_size(_kvp, self.tp_size)
                    for tp_index in range(peer_tp_size):
                        target_port = remote_notify_port + get_port_offset(
                            _remote_dp_rank_for_port, tp_index, peer_tp_size
                        )
                        if tp_index == 0 and request_id in self._write_recvs_in_flight:
                            # Probed when the receive's lease runs out.
                            self._write_recv_peers[request_id] = (
                                _notify_host,
                                target_port,
                            )

                        self.send_notify_block(
                            req_id=request.request_id,
                            transfer_id=request.kv_transfer_params["transfer_id"],
                            block_notify_list=block_notify_list,
                            host=_notify_host,
                            port=target_port,
                            num_skip_blocks=num_skip_blocks,
                        )

            # Only trigger 1 KV transfer per request.

            params["do_remote_prefill"] = False

    def _local_hit_skip_blocks(
        self,
        req: "Request",
        blocks: "KVCacheBlocks",
        block_notify_list: list[list[int]],
    ) -> list[int]:
        """Per notified group, the leading blocks P must not write: D's null
        slots and prefix-cache hits. P still writes every Mamba state and ring
        buffer, and each group's last block."""
        writable = blocks.get_unhashed_block_mask()
        # Same group order and span start as _clamp_to_prompt_blocks: the
        # skip counts from the first notified block of each group.
        config = self.kv_cache_config
        groups = config.transfer_groups
        if len(writable) != len(groups):
            writable = [writable[i] for i in config.transfer_group_ids]
        if self._has_mamba:
            # Sliding-window groups start at the window (_prompt_window_blocks).
            starts = [
                self._prompt_window_span(req, g)[0]
                if issubclass(g.manager_cls, SlidingWindowManager)
                else 0
                for g in groups
            ]
        else:
            num_tokens = self._write_prompt_tokens(req)
            starts = [
                self._prompt_block_span(g, num_tokens)[0]
                for g in range(len(block_notify_list))
            ]
        skips: list[int] = []
        for group, flags, notified, start in zip(
            groups, writable, block_notify_list, starts, strict=True
        ):
            num_skip = 0
            if issubclass(
                group.manager_cls, (FullAttentionManager, SlidingWindowManager)
            ):
                flags = flags[start : start + max(len(notified) - 1, 0)]
                num_skip = next((i for i, f in enumerate(flags) if f), len(flags))
            skips.append(num_skip)
        return skips

    def _clamp_to_prompt_blocks(self, req: "Request", block_ids: BlockIds) -> BlockIds:
        """Select prompt blocks for WRITE, excluding speculative lookahead.

        Args:
            req: Request being saved.
            block_ids: Per-KV-cache-group local block ids.

        Returns:
            `block_ids` with every group cut to its prompt span (see
            `_prompt_block_span`): full-attention groups keep their
            `ceil(num_prompt_tokens / block_size)` leading blocks; without
            Mamba, sliding-window groups keep the blocks from the decoder's
            retained window up to the same end; grouped Mamba transfers
            select sliding-window groups at the producer-computed prefix
            (`_prompt_window_blocks`).

        """
        if self._has_mamba:
            # WRITE preserves transfer-group order, including a separate drafter
            # attention group. READ retains its attention-first wire format.
            transfer_blocks = self.kv_cache_config.select_transfer_block_ids(block_ids)
            dcp_size = self.vllm_config.parallel_config.decode_context_parallel_size
            clamped_hybrid: list[list[int]] = []
            for group, blocks in zip(
                self.kv_cache_config.transfer_groups, transfer_blocks, strict=True
            ):
                config = group.manager_config
                if isinstance(config.params, MambaManager.Params):
                    clamped_hybrid.append(
                        clip_ssm_state_blocks(
                            list(blocks), config.params.num_speculative_blocks
                        )
                    )
                elif issubclass(group.manager_cls, SlidingWindowManager):
                    clamped_hybrid.append(
                        self._prompt_window_blocks(req, group, list(blocks))
                    )
                else:
                    block_size = resolve_dcp_kv_block_size(group, dcp_size)
                    clamped_hybrid.append(
                        list(blocks[: cdiv(req.num_prompt_tokens, block_size)])
                    )
            return clamped_hybrid
        # The worker indexes the payload by transfer group
        # (transfer_group_index_by_layer), as blocks_per_sw is.
        if len(block_ids) != len(self.blocks_per_sw) and len(block_ids) == len(
            self.kv_cache_config.kv_cache_groups
        ):
            block_ids = list(self.kv_cache_config.select_transfer_block_ids(block_ids))
        num_tokens = self._write_prompt_tokens(req)
        # Schedulers built without __init__ (unit-test stand-ins) carry no
        # per-group windows; leave their sliding-window groups untouched, as
        # the clamp did before sliding-window spans.
        has_windows = getattr(self, "_group_window_reach", None) is not None
        clamped = list(block_ids)
        changed = False
        for g, group_blocks in enumerate(block_ids):
            if not has_windows and self.blocks_per_sw[g]:
                continue
            start, end = self._prompt_block_span(g, num_tokens)
            if start > 0 or len(group_blocks) > end:
                clamped[g] = list(group_blocks[start:end])
                changed = True
        return clamped if changed else block_ids

    def _prompt_window_span(
        self, request: "Request", group: KVCacheGroup
    ) -> tuple[int, int]:
        computed = request.num_prompt_tokens
        if not self.is_producer:
            computed = max(1, computed - 1)
        block_size = resolve_dcp_kv_block_size(
            group, self.vllm_config.parallel_config.decode_context_parallel_size
        )
        start = max(0, computed - group.sliding_window_reach) // block_size
        return start, cdiv(computed, block_size)

    def _prompt_window_blocks(
        self, request: "Request", group: KVCacheGroup, blocks: list[int]
    ) -> list[int]:
        start, end = self._prompt_window_span(request, group)
        return blocks[start:end]

    def _write_prompt_tokens(self, req: "Request") -> int:
        """Prompt tokens a non-Mamba WRITE transfers: all of them, or all
        but the last when the decode computes that one (_write_load_backoff).
        Both peers derive it from the same prompt length."""
        return max(req.num_prompt_tokens - self._write_load_backoff, 1)

    def _prompt_block_span(self, group: int, num_prompt_tokens: int) -> tuple[int, int]:
        """[start, end) of a transfer group's prompt blocks, the same on both
        WRITE peers since it depends only on the prompt length, the group's
        block size, its sliding-window reach and whether the hybrid KV cache
        manager is on (the handshake rejects peers whose reaches differ:
        validate_peer_window_reaches).

        Block tables are indexed by absolute token position (a sliding-window
        group pads its retired leading blocks with the null block), and the
        WRITE engine pairs the producer's and consumer's lists front-aligned,
        so both peers must cut the same span:
        - end drops speculative-lookahead blocks past the prompt on either
          side (the consumer of an asynchronous load holds none; a producer
          without prefill_context_kv_only does).
        - start (sliding-window groups) is the first block the consumer keeps
          after loading `num_prompt_tokens` tokens: its allocation retires the
          blocks below `num_prompt_tokens - sliding_window_reach` (the window
          minus one, plus the cache manager's extra retained tokens) to the
          null block, and the producer, which computed at most
          N - 1 <= num_prompt_tokens tokens before its final chunk, has
          retired no more. Starting there never writes into the consumer's
          null block, and never reads a block the producer already freed
          (chunked prefill keeps those ids in its accumulated list).
        Block sizes are the groups' token spans under DCP
        (`resolve_dcp_kv_block_size`).

        Args:
            group: Transfer-group index.
            num_prompt_tokens: Prompt tokens transferred
                (`_write_prompt_tokens`).

        """
        block_size = self._group_block_sizes[group]
        end = cdiv(num_prompt_tokens, block_size)
        # Without per-group windows (a scheduler built without __init__),
        # every group reaching here is a full-attention one.
        reaches = getattr(self, "_group_window_reach", None)
        reach = reaches[group] if reaches else 0
        if not reach or not self._is_hma_required:
            return 0, end
        start = max(0, num_prompt_tokens - reach) // block_size
        return min(start, end), end

    def _is_final_prefill_chunk(
        self, req: "Request", scheduler_output: SchedulerOutput
    ) -> bool:
        """Whether this step completes the prompt.

        `build_connector_meta` runs before `_update_after_schedule`, so
        `num_computed_tokens` excludes the current chunk; add this step's
        scheduled tokens. Token progress is lookahead-safe unlike block counts.
        """
        num_scheduled = scheduler_output.num_scheduled_tokens.get(req.request_id, 0)
        return req.num_computed_tokens + num_scheduled >= req.num_prompt_tokens

    def _get_write_blocks(
        self, req: "Request", block_ids: BlockIds, scheduler_output: SchedulerOutput
    ) -> BlockIds:
        if self._has_mamba:
            # Mamba state slots can move without appending a new block.
            # Resolve the authoritative table at the final prefill step.
            block_state = scheduler_output.kv_connector_block_state
            assert block_state is not None
            current_blocks = block_state.get_block_ids(req.request_id)
            assert current_blocks is not None
            block_ids = current_blocks
        return self._clamp_to_prompt_blocks(req, block_ids)

    def _compute_stream_writes_read_destinations(
        self, scheduler_output: SchedulerOutput
    ) -> bool:
        read_dst_block_ids = {
            block_id
            for _, block_ids in self._reqs_need_recv.values()
            for group in block_ids
            for block_id in group
        }
        if not read_dst_block_ids:
            return False
        if not scheduler_output.has_sync_kv_loads:
            return False
        stream_written_block_ids = {
            *(scheduler_output.new_block_ids_to_zero or ()),
            *(c.dst_block_id for c in scheduler_output.kv_cache_block_copies or ()),
        }
        if not read_dst_block_ids.isdisjoint(stream_written_block_ids):
            return True
        return any(
            self._mamba_state_precopy_crosses_block(req, scheduler_output)
            for req, _ in self._reqs_need_recv.values()
        )

    def _mamba_state_precopy_crosses_block(
        self, req: "Request", scheduler_output: SchedulerOutput
    ) -> bool:
        # With prefix caching, MambaHybridModelState.preprocess_state copies the
        # running Mamba state into the block of the step's last token whenever
        # the step crosses a block boundary. For a READ that block is the state
        # destination.
        block_size = self._mamba_align_block_size
        if block_size is None:
            return False
        num_scheduled = scheduler_output.num_scheduled_tokens.get(req.request_id, 0)
        num_computed = req.num_computed_tokens
        if num_scheduled == 0 or num_computed == 0:
            return False
        last_token = num_computed + num_scheduled - 1
        return (num_computed - 1) // block_size != last_token // block_size

    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput,
    ) -> KVConnectorMetadata:
        meta = MoRIIOConnectorMetadata()
        meta.transfer_id_to_request_id = self.transfer_id_to_request_id

        if self.mode == MoRIIOMode.WRITE and get_role() == ROLE.PRODUCER:
            # This is the logic for checking against chunked prefill.
            # When the last chunk is identified,
            # It places the request metadata into the saving queue.

            for i, req_id in enumerate(scheduler_output.scheduled_cached_reqs.req_ids):
                # Non-disagg requests aren't registered here; skip them
                # instead of KeyError-ing.
                if req_id not in self._reqs_need_pending_save:
                    continue
                req, existing_blocks = self._reqs_need_pending_save[req_id]
                # The final chunk may allocate no new blocks (the previous chunk
                # reserved speculative-lookahead slack), so new_block_ids is None;
                # still fall through to the final-chunk check below.
                new_block_ids = scheduler_output.scheduled_cached_reqs.new_block_ids[i]
                if new_block_ids is not None and not self._has_mamba:
                    existing_blocks = [
                        old + new
                        for old, new in zip(existing_blocks, new_block_ids, strict=True)
                    ]
                    self._reqs_need_pending_save[req_id] = (req, existing_blocks)
                if not self._is_final_prefill_chunk(req, scheduler_output):
                    continue
                # Live kv_transfer_params may be cleared; prefer the
                # update_state_after_alloc snapshot.
                kv_params = self._req_kv_params.pop(
                    req_id, req.kv_transfer_params or {}
                )
                save_block_ids = self._get_write_blocks(
                    req, existing_blocks, scheduler_output
                )
                meta.add_new_req(
                    request_id=req_id,
                    local_block_ids=save_block_ids,
                    kv_transfer_params=kv_params,
                    write_mode=True,
                )
                del self._reqs_need_pending_save[req_id]

        # Loop through scheduled reqs and convert to ReqMeta.
        for req_id, (req, block_ids) in self._reqs_need_recv.items():
            kv_params = self._req_kv_params.get(req_id, req.kv_transfer_params or {})
            meta.add_new_req(
                request_id=req_id,
                local_block_ids=block_ids,
                kv_transfer_params=kv_params,
            )
        if self.mode == MoRIIOMode.READ:
            new_block_ids_to_zero = scheduler_output.new_block_ids_to_zero
            if self._failed_read_block_ids_to_zero:
                # Failed reads left these destinations unzeroed, and the
                # scheduler may recompute into them.
                new_block_ids_to_zero = [
                    *(new_block_ids_to_zero or ()),
                    *sorted(self._failed_read_block_ids_to_zero),
                ]
                self._failed_read_block_ids_to_zero.clear()
            if new_block_ids_to_zero:
                # A READ writes every byte of its destination pages, so zeroing
                # them first adds nothing and races the host-posted reads.
                # Hybrid READ metadata puts the aligned attention groups first.
                read_dst_block_ids = {
                    b
                    for _, block_ids in self._reqs_need_recv.values()
                    for group in block_ids[: len(self._attn_group_ids)]
                    for b in group
                }
                meta.unzeroed_read_block_ids = read_dst_block_ids.intersection(
                    new_block_ids_to_zero
                )
                new_block_ids_to_zero = [
                    b for b in new_block_ids_to_zero if b not in read_dst_block_ids
                ]
            scheduler_output.new_block_ids_to_zero = new_block_ids_to_zero
        meta.order_reads_after_compute_stream = (
            self._compute_stream_writes_read_destinations(scheduler_output)
        )

        for req_id, (req, block_ids) in self._reqs_need_save.items():
            kv_params = self._req_kv_params.get(req_id, req.kv_transfer_params or {})
            if not self._is_final_prefill_chunk(req, scheduler_output):
                self._reqs_need_pending_save[req_id] = (req, block_ids)
                continue
            save_block_ids = self._get_write_blocks(req, block_ids, scheduler_output)
            meta.add_new_req(
                request_id=req_id,
                local_block_ids=save_block_ids,
                kv_transfer_params=kv_params,
                write_mode=True,
            )
        # Clear the list once workers start the transfers

        meta.reqs_to_send = self._reqs_need_send
        meta.reqs_to_abort = self._reqs_need_abort
        self._reqs_need_abort = {}

        # Reclaim snapshot cache entries that completed this step. Keep
        # entries that are still pending (chunked prefill not yet at the
        # final chunk) — those will be popped above on the final chunk.
        for req_id in self._reqs_need_recv:
            self._req_kv_params.pop(req_id, None)
        for req_id in self._reqs_need_save:
            if req_id not in self._reqs_need_pending_save:
                self._req_kv_params.pop(req_id, None)

        self._reqs_need_recv.clear()
        self._reqs_need_save.clear()
        self._reqs_need_send = {}

        if not self.is_producer:
            self._num_scheduled_steps += 1
            return meta
        now = time.monotonic()
        for req_id, deadline in list(self._write_heartbeat_deadlines.items()):
            if now < deadline:
                break  # Same bound for all: insertion order.
            logger.warning(
                "MoRI-IO WRITE: request %s finished %.0fs ago and its transfer "
                "is still not acknowledged; no longer renewing it on the decode.",
                req_id,
                self._write_heartbeat_after_finish,
            )
            self._write_stop_heartbeat(req_id)
        meta.heartbeat_start = self._write_heartbeat_start
        meta.heartbeat_stop = self._write_heartbeat_stop
        self._write_heartbeat_start = {}
        self._write_heartbeat_stop = set()

        return meta

    def shutdown(self):
        for path, sock in self.paths.items():
            try:
                sock.close(linger=0)
                logger.debug("Closed ZMQ socket for path: %s", path)
            except Exception as e:
                logger.warning("Error closing ZMQ socket for path %s: %s", path, e)
        self.paths.clear()
        for probe in self._write_probes.values():
            probe.close()
        self._write_probes.clear()

    def split_block_groups(
        self,
        block_ids: list[list[int]] | tuple[list[int], ...],
        *,
        request: "Request | None" = None,
    ) -> tuple[list[list[int]], list[list[int]]]:
        """Select transferable attention and Mamba block groups.

        The wire payload stores every attention group first, followed by every
        Mamba group, each in transfer-group order. Sliding-window groups keep
        only their window; Mamba groups only their running-state slot.
        """
        if not block_ids:
            return [], []
        if not self._has_mamba:
            raise MoRIIOError("Mamba block groups requested for a non-hybrid model")
        # Also window-clips sliding-window attention groups.
        transfer_block_ids = list(self.get_exchange_clipped_blocks(block_ids))
        if request is not None and self._is_hma_required and any(self.blocks_per_sw):
            raw_blocks = self.kv_cache_config.select_transfer_block_ids(block_ids)
            for group_id in self._attn_group_ids:
                group = self.kv_cache_config.transfer_groups[group_id]
                if not issubclass(group.manager_cls, SlidingWindowManager):
                    continue
                # Bound the window by P's computed prefix, not D's allocated
                # lookahead tail. Otherwise equal-length lists can be shifted.
                transfer_block_ids[group_id] = self._prompt_window_blocks(
                    request, group, list(raw_blocks[group_id])
                )
        attn = [list(transfer_block_ids[group_id]) for group_id in self._attn_group_ids]
        mamba_groups = [
            clip_ssm_state_blocks(
                list(transfer_block_ids[group_id]),
                self._num_ssm_scratch_blocks,
            )
            for group_id in self._mamba_group_ids
        ]
        return attn, mamba_groups

    def _cached_prompt_state_blocks(
        self, request: "Request", block_ids: BlockIds
    ) -> list[int | None]:
        """Per Mamba group, the block cached for the state after the first N-1
        prompt tokens, or None when N-1 does not end a block."""
        num_state_tokens = request.num_prompt_tokens - 1
        if num_state_tokens <= 0 or num_state_tokens % self._mamba_block_size:
            return [None] * len(self._mamba_group_ids)
        state_idx = num_state_tokens // self._mamba_block_size - 1
        transfer_block_ids = self.get_exchange_clipped_blocks(block_ids)
        groups = [transfer_block_ids[group_id] for group_id in self._mamba_group_ids]
        return [g[state_idx] if state_idx < len(g) else None for g in groups]

    @staticmethod
    def _select_read_attention(
        request: "Request",
        num_external_tokens: int,
        local_block_ids: list[int],
        remote_block_ids: list[int],
        block_size: int,
    ) -> tuple[list[int], list[int]]:
        """Select missing pages from complete P/D attention block tables."""
        # READ imports through N-1; D computes the final prompt token. Use the
        # final allocation count, not a prior lookup or receive-page hashes.
        remote_end = request.num_prompt_tokens - 1
        local_end = remote_end - num_external_tokens
        first_block = local_end // block_size
        end_block = cdiv(remote_end, block_size)
        if not (
            0 <= local_end < remote_end
            and end_block <= len(local_block_ids)
            and end_block <= len(remote_block_ids)
        ):
            raise MoRIIOError(
                "MoRIIO hybrid READ attention tables do not cover "
                f"token range [{local_end}, {remote_end}): "
                f"local={len(local_block_ids)}, remote={len(remote_block_ids)}, "
                f"block_size={block_size}"
            )
        return (
            local_block_ids[first_block:end_block],
            remote_block_ids[first_block:end_block],
        )

    @staticmethod
    def _align_read_blocks(
        local_block_ids: list[int],
        remote_block_ids: list[int],
        max_decode_tail_blocks: int,
    ) -> tuple[list[int], list[int]]:
        """Pair a decode suffix with the corresponding prefill blocks.

        Prefix hits can make the decode's unhashed suffix shorter than the
        prefill's full list, so read from the matching remote suffix. The
        decoder can instead have extra tail blocks for the locally recomputed
        final token and speculative slots; these have no remote source and are
        not transferred. Neither are the decode's null slots (a drafter window's
        prefix hit).
        """
        if len(local_block_ids) > len(remote_block_ids):
            extra_decode_blocks = len(local_block_ids) - len(remote_block_ids)
            if extra_decode_blocks > max_decode_tail_blocks:
                raise ValueError(
                    "decode block ids exceed prefill block ids beyond the "
                    f"allowed local tail ({max_decode_tail_blocks} blocks): "
                    f"{len(local_block_ids)} > {len(remote_block_ids)}"
                )
            local_block_ids = local_block_ids[: len(remote_block_ids)]
        elif len(local_block_ids) < len(remote_block_ids):
            remote_block_ids = (
                remote_block_ids[-len(local_block_ids) :] if local_block_ids else []
            )
        kept = [i for i, b in enumerate(local_block_ids) if b != NULL_BLOCK_ID]
        return [local_block_ids[i] for i in kept], [remote_block_ids[i] for i in kept]

    def request_finished(
        self,
        request: "Request",
        block_ids: BlockIds | list[int],
        mamba_block_groups: list[list[int]] | None = None,
    ) -> tuple[bool, dict[str, Any] | None]:
        """Once a request is finished, determine whether request blocks
        should be freed now or will be sent asynchronously and freed later.

        `block_ids` normally contains all cache groups. Hybrid READ callers from
        `request_finished_all_groups` pass the attention groups and the
        recurrent-state groups separately in `mamba_block_groups`.
        """
        request_id = request.request_id
        params = request.kv_transfer_params
        if self._wait_for_decode_alloc and params:
            transfer_id = cast(TransferId, params.get("transfer_id"))
            self._allocated_transfer_ids.discard(transfer_id)
            self._admission_deadlines.pop(transfer_id, None)
            self._finished_transfer_ids[transfer_id] = None
            if len(self._finished_transfer_ids) > _MAX_FINISHED_TRANSFER_IDS:
                self._finished_transfer_ids.popitem(last=False)
        if (
            self.is_producer
            and request.status == RequestStatus.FINISHED_ABORTED
            and self.mode == MoRIIOMode.WRITE
        ):
            params = self._req_kv_params.get(request_id, params)
        # Consumer: can unmap transfer_id<->request_id once done_recving has
        #   fired (i.e. KV has been transferred). A WRITE request finished while
        #   still waiting keeps the mapping: the scheduler holds its blocks until
        #   finished_recving, which the worker can only report for a mapped
        #   transfer_id. update_connector_output unmaps it then.
        # Producer: must keep the mapping until we get notification that blocks can
        #   be freed, which may be several scheduler steps later.
        if not self.is_producer:
            transfer_id = params.get("transfer_id") if params else None
            owner = (
                self.transfer_id_to_request_id.get(transfer_id)
                if transfer_id is not None
                else None
            )
            if owner != request_id and owner in self._write_recvs_in_flight:
                # Rejection cleanup must not unmap or release an active receive.
                return False, None
            if request_id in self._write_recvs_in_flight:
                self._write_recvs_in_flight[request_id] = None
            else:
                self.unmap_request_id(request_id, transfer_id=transfer_id)
        else:
            self._unfinished_write_sends.discard(request_id)
        logger.debug(
            "MoriioConnector request_finished, request_status=%s, "
            "kv_transfer_params=%s",
            request.status,
            params,
        )
        if not params:
            return False, None

        if (
            self.is_producer
            and request.status == RequestStatus.FINISHED_ABORTED
            and self.mode == MoRIIOMode.WRITE
            and params.get("do_remote_decode")
            and supports_zero_submit_abort(
                self.tp_size,
                int(params.get("remote_tp_size") or params.get("tp_size") or 0),
                self.vllm_config.parallel_config.pipeline_parallel_size,
            )
        ):
            transfer_id = params.setdefault("transfer_id", f"sidecar-{request_id}")
            fill_remote_pod_from_config(
                params, self.kv_transfer_config.kv_connector_extra_config, True
            )
            abort_meta = MoRIIOConnectorMetadata()
            try:
                abort_meta.add_new_req(
                    request_id=request_id,
                    local_block_ids=[],
                    kv_transfer_params={
                        "remote_engine_id": "",
                        "remote_block_ids": [],
                        **params,
                    },
                    write_mode=True,
                )
            except ValueError:
                if request_id in self._req_kv_params:
                    raise
                # No allocation or advertised peer: there is no WRITE to cancel.
                return False, None
            self._reqs_need_abort.update(abort_meta.reqs_to_save)
            self._reqs_need_save.pop(request_id, None)
            self._reqs_need_pending_save.pop(request_id, None)
            self._req_kv_params.pop(request_id, None)
            self._reqs_need_send.pop(request_id, None)
            self.map_request_id(request_id, transfer_id)
            self._deferred_send_deadlines[request_id] = (
                time.monotonic() + self._defer_timeout,
                transfer_id,
            )
            # Even an unallocated request keeps its mapping until the worker
            # ACK: only the worker can close the submission gate safely.
            return True, None

        if params.get("do_remote_prefill"):
            # If do_remote_prefill is still True when the request is finished,
            # update_state_after_alloc must not have been called (the request
            # must have been aborted before it was scheduled).
            # To avoid stranding the prefill blocks in the prefill instance,
            # READ mode adds empty block_ids to _reqs_need_recv so the worker
            # side notifies the prefill instance. WRITE mode should notify the
            # producer directly: there is no decode allocation for the producer
            # to write into, and a plain request_id may not contain router-
            # embedded MoRIIO ZMQ addresses.
            if self.mode == MoRIIOMode.WRITE:
                fill_remote_pod_from_config(
                    params,
                    self.kv_transfer_config.kv_connector_extra_config,
                    self.is_producer,
                )
                self._release_write_prefill_blocks(request.request_id, params)
            elif not _can_route_read_release(request.request_id, params):
                # Prefill frees the blocks after its deferred-send timeout.
                logger.warning(
                    "Cannot release READ prefill blocks for request %s: "
                    "missing remote notify address",
                    request.request_id,
                )
            else:
                # Carry the actually-allocated blocks (incl. the per-request KDA
                # mamba slot) instead of []: a do_remote_prefill request finishing
                # before update_state_after_alloc still has blocks, and dropping the
                # mamba slot here would re-trip the KDA guard in _read_blocks.
                if mamba_block_groups:
                    recv_blocks: BlockIds = [
                        *[list(group) for group in cast(BlockIds, block_ids)],
                        *[list(group) for group in mamba_block_groups],
                    ]
                elif block_ids and isinstance(block_ids[0], int):
                    recv_blocks = [list(cast(list[int], block_ids))]
                else:
                    grouped_block_ids = cast(BlockIds, block_ids)
                    recv_blocks = (
                        [list(group) for group in grouped_block_ids]
                        if self._has_mamba
                        else [[] for _ in self.blocks_per_sw]
                    )
                self._reqs_need_recv[request.request_id] = (request, recv_blocks)
            params["do_remote_prefill"] = False
            return False, None

        if (
            not params.get("do_remote_decode")
            or request.status != RequestStatus.FINISHED_LENGTH_CAPPED
        ):
            return False, None

        # On producer
        if mamba_block_groups is not None:
            computed_block_ids: BlockIds = [
                *[list(group) for group in cast(BlockIds, block_ids)],
                *[list(group) for group in mamba_block_groups],
            ]
        elif self._has_mamba and self.mode == MoRIIOMode.WRITE:
            computed_block_ids = self._clamp_to_prompt_blocks(
                request, cast(BlockIds, block_ids)
            )
        elif self._has_mamba:
            raise MoRIIOError("Hybrid request completion requires all KV cache groups")
        else:
            computed_block_ids = self.get_exchange_clipped_blocks(
                cast(BlockIds, block_ids)
            )
        delay_free_blocks = any(len(group) > 0 for group in computed_block_ids)

        if delay_free_blocks:
            # Prefill request on remote. It will be read from D upon completion
            self._reqs_need_send[request.request_id] = (
                time.perf_counter()
                + MoRIIOConstants.VLLM_MORI_READ_ABORT_REQUEST_TIMEOUT
            )
            self._deferred_send_deadlines[request.request_id] = (
                time.monotonic() + self._defer_timeout,
                params.get("transfer_id") if params else None,
            )

        # Return KV transfer params forwarded verbatim to the decode instance by
        # the router. remote_dp_rank is the rank THIS prefill leg actually ran
        # on: on the returnable paths (READ / serial WRITE) the router forwards
        # it to the decode leg, so the decode->prefill notify is routed by pure
        # propagation of the producer's real rank -- no hashing, no reliance on
        # the router independently pinning the same rank. remote_dp_rank_override
        # makes the decode side honor it via the global-rank match gate.
        return delay_free_blocks, dict(
            do_remote_prefill=True,
            do_remote_decode=False,
            remote_block_ids=computed_block_ids,
            remote_engine_id=self.engine_id,
            remote_host=self.host_ip,
            remote_handshake_port=self.handshake_port,
            remote_notify_port=self.side_notify_port,
            remote_dp_rank=self._global_dp_rank,
            remote_dp_rank_override=True,
            remote_dp_size=self.vllm_config.parallel_config.data_parallel_size,
            remote_dp_size_local=(
                self.vllm_config.parallel_config.data_parallel_size_local
            ),
            tp_size=self.vllm_config.parallel_config.tensor_parallel_size,
            transfer_id=params["transfer_id"],
        )

    def take_unavailable_requests(self) -> set[ReqId]:
        """The WRITE receives past their deadline: write_recv_timeout after
        allocation, or 2/3 kv_lease_duration after the producer's last
        heartbeat.

        This runs before the step's update_connector_output, so a renewed
        receive is reported only once the output of a step scheduled after its
        expiry was seen brought no heartbeat: a long step here does not fail
        it. write_recv_timeout bounds that wait.
        """
        now = time.monotonic()
        interval = self._kv_lease_duration / 6
        for peer, probe in list(self._write_probes.items()):
            # Poll undecided probes, drop results no longer current.
            if probe.poll() is not None and now - probe.done_at >= interval:
                del self._write_probes[peer]
        expired: set[ReqId] = set()
        for req_id, deadline in self._write_recvs_in_flight.items():
            if deadline is None or now < deadline:
                continue
            if req_id in self._write_recvs_renewed:
                step, seen = self._write_recv_expired_at.setdefault(
                    req_id, (self._num_scheduled_steps, now)
                )
                if self._num_outputs <= step and now < seen + self._write_recv_timeout:
                    continue
                still_there = self._prefill_still_there(req_id)
                if still_there is None:
                    continue
                del self._write_recv_expired_at[req_id]
                if still_there:
                    continue
            expired.add(req_id)
            logger.warning(
                "MoRI-IO WRITE: no write_done for request %s by its deadline "
                "(write_recv_timeout, or kv_lease_duration since the producer's "
                "last heartbeat). Its blocks stay allocated because the "
                "producer may still write them.",
                req_id,
            )
        return expired

    def _prefill_still_there(self, req_id: ReqId) -> bool | None:
        """Whether the prefill of a renewed receive past its lease still
        listens (None: not known yet). If it does, within write_recv_timeout
        of the last heartbeat, the receive waits another 2/3 lease."""
        peer = self._write_recv_peers.get(req_id)
        heard = self._write_recv_heard.get(req_id)
        now = time.monotonic()
        # Only receives P still renews: a written one is on its own deadline.
        if not self._write_recvs_renewed[req_id] or peer is None or heard is None:
            return False
        cap = heard + self._write_recv_timeout
        if now >= cap:
            return False
        if (probe := self._write_probes.get(peer)) is None:
            probe = self._write_probes[peer] = _PrefillProbe(
                *peer, self._kv_lease_duration / 6
            )
        if (accepted := probe.poll()) is not None and accepted:
            self._write_recvs_in_flight[req_id] = min(
                now + self._kv_lease_duration * 2 / 3, cap
            )
        return accepted

    def _renew_write_recvs(self, meta: MoRIIOConnectorWorkerMetadata) -> None:
        """A heartbeat moves its receive's deadline to 2/3 of a lease from now.

        Once the writers of one decode rank reported, the receive may still
        wait on other ranks or another connector, which P no longer renews:
        its deadline is then at least write_recv_timeout away, and heartbeats
        only extend it. A finished receive (None) stays finished, and an
        unknown id is ignored.
        """
        now = time.monotonic()
        lease = self._kv_lease_duration * 2 / 3
        written = meta.written_transfer_ids
        for transfer_id in meta.heartbeat_transfer_ids | written:
            req_id = self.transfer_id_to_request_id.get(transfer_id)
            deadline = self._write_recvs_in_flight.get(req_id) if req_id else None
            if req_id is None or deadline is None:
                continue
            if transfer_id in written:
                self._write_recvs_renewed[req_id] = False
                deadline = max(deadline, now + max(self._write_recv_timeout, lease))
            elif self._write_recvs_renewed.setdefault(req_id, True):
                self._write_recv_heard[req_id] = now
                deadline = now + lease
            else:
                deadline = max(deadline, now + lease)
            self._write_recvs_in_flight[req_id] = deadline
            self._write_recv_expired_at.pop(req_id, None)

    def update_connector_output(self, connector_output: KVConnectorOutput) -> None:
        """Reconcile worker finished_sending ACKs with the producer lifecycle.

        Called every scheduler step (when there is KV connector output),
        BEFORE the scheduler's finished_sending free loop. We rewrite
        `connector_output.finished_sending` in place so it contains
        exactly the producer requests that are safe for the scheduler to
        free this step, letting the scheduler keep the plain upstream
        `assert req_id in self.requests` + `_free_blocks` path:

        * An ACK whose request is in `_deferred_send_deadlines`
          (request_finished ran with delay_free_blocks=True, so the
          scheduler is holding its blocks) is surfaced -> freed now.
        * An ACK that arrives BEFORE its request finished is parked in
          `_pending_sent_acks` and released on a later step once the
          request enters `_deferred_send_deadlines`. In WRITE mode it is
          kept while its request is unfinished, because decode can release a
          transfer before prefill finishes computing it.
        * In READ mode, a deferred send whose ACK never arrives is reaped
          after `_defer_timeout`. WRITE-mode timeouts are owned by the worker,
          which marks the transfer terminal before ACKing the block release.
        * Any other parked ACK that never matches a deferral before its own
          deadline is a stale duplicate (e.g. a real ACK landing after the
          send was already reaped) and is dropped.

        Consumers never populate finished_sending (they report
        finished_recving). They unmap in request_finished, except for a WRITE
        request that finished while still waiting, which is unmapped here once
        its finished_recving arrives. For them this also queues the
        destinations of failed READs that skipped zeroing, so that the next
        step zeroes them.
        """
        if not self.is_producer:
            self._num_outputs += 1
            for req_id in connector_output.finished_recving or ():
                self._write_recvs_renewed.pop(req_id, None)
                self._write_recv_peers.pop(req_id, None)
                self._write_recv_heard.pop(req_id, None)
                self._write_recv_expired_at.pop(req_id, None)
                if self._write_recvs_in_flight.pop(req_id, 0.0) is None:
                    self.unmap_request_id(req_id)
            worker_meta = connector_output.kv_connector_worker_meta
            if worker_meta is not None:
                assert isinstance(worker_meta, MoRIIOConnectorWorkerMetadata)
                self._failed_read_block_ids_to_zero |= worker_meta.blocks_to_zero
                self._renew_write_recvs(worker_meta)
            return

        if self._wait_for_decode_alloc:
            worker_meta = connector_output.kv_connector_worker_meta
            if isinstance(worker_meta, MoRIIOConnectorWorkerMetadata):
                self._allocated_transfer_ids |= (
                    worker_meta.allocated_transfer_ids
                    - self._finished_transfer_ids.keys()
                )
        incoming = set(connector_output.finished_sending or ())
        for req_id in incoming:
            self._write_stop_heartbeat(req_id)
        now = time.monotonic()

        # Surface ACKs whose request is already finished (blocks held for
        # delayed free); park the rest until their request finishes.
        safe: set[ReqId] = set()
        for req_id in incoming:
            if req_id in self._deferred_send_deadlines:
                safe.add(req_id)
            else:
                self._pending_sent_acks.setdefault(req_id, now + self._defer_timeout)

        # Release previously parked ACKs whose request has since finished.
        for req_id in self._pending_sent_acks:
            if req_id in self._deferred_send_deadlines:
                safe.add(req_id)

        # Reap deferred sends whose ACK never arrived (avoid leaking blocks).
        expired = [
            req_id
            for req_id, (deadline, _) in self._deferred_send_deadlines.items()
            if self.mode == MoRIIOMode.READ and now >= deadline
        ]
        if expired:
            safe.update(expired)
            logger.warning(
                "Reaped %d deferred sends with no finished_sending "
                "notification after %.0fs. This indicates lost async KV "
                "completion notifications from the KV connector.",
                len(expired),
                self._defer_timeout,
            )

        # Finalize the requests we are surfacing: drop their deferral/park
        # bookkeeping and unmap their transfer ids.
        for req_id in safe:
            deferred_info = self._deferred_send_deadlines.pop(req_id, None)
            transfer_id = deferred_info[1] if deferred_info else None
            self._pending_sent_acks.pop(req_id, None)
            self.unmap_request_id(req_id, transfer_id=transfer_id)

        # Drop stale parked ACKs that never matched a deferral in time.
        stale = [
            req_id
            for req_id, deadline in self._pending_sent_acks.items()
            if now >= deadline and req_id not in self._unfinished_write_sends
        ]
        for req_id in stale:
            self._pending_sent_acks.pop(req_id, None)

        connector_output.finished_sending = safe or None


class MoRIIOConnectorWorker:
    """Implementation of Worker side methods."""

    # A pipeline stage under a block-outermost layout: its block stride is
    # shorter than the peer's.
    _block_stride_differs_from_peer = False
    _wait_for_decode_alloc = False

    def __init__(
        self,
        vllm_config: VllmConfig,
        engine_id: str,
        kv_cache_config: "KVCacheConfig",
    ):
        if not is_moriio_available():
            raise RuntimeError(
                "MoRIIO is not available. Please ensure the 'mori' package "
                "is installed and properly configured."
            )

        assert vllm_config.kv_transfer_config is not None
        self.moriio_config = MoRIIOConfig.from_vllm_config(vllm_config)
        self.mode = (
            MoRIIOMode.READ if self.moriio_config.read_mode else MoRIIOMode.WRITE
        )

        logger.info("Initializing MoRIIO worker %s", engine_id)

        logging.getLogger("aiter").disabled = True

        # Config.
        self.vllm_config = vllm_config
        assert vllm_config.kv_transfer_config is not None, (
            "kv_transfer_config must be set for MoRIIOConnector"
        )
        self.kv_transfer_config = vllm_config.kv_transfer_config
        self.is_producer = self.kv_transfer_config.is_kv_producer
        self.layer_to_spec = {
            name: spec
            for group in kv_cache_config.kv_cache_groups
            for name, spec in group.kv_cache_specs.items()
        }
        # we transfer by layer, but store by kv cache group
        self.layer_to_group = dict(kv_cache_config.transfer_group_index_by_layer)
        self.sliding_window_reaches = [
            int(g.sliding_window_reach) for g in kv_cache_config.transfer_groups
        ]
        self._transfer_layer_names = set(self.layer_to_group)
        self._single_kv_cache_group = len(kv_cache_config.kv_cache_groups) == 1
        attn_transfer_group_ids, mamba_transfer_group_ids = _split_kv_cache_group_kinds(
            kv_cache_config
        )
        self._num_attn_transfer_groups = len(attn_transfer_group_ids)
        self._num_mamba_transfer_groups = len(mamba_transfer_group_ids)
        # Hybrid READ payload order: attention groups, then Mamba groups.
        self._hybrid_payload_index_by_layer = {
            layer_name: group_id if self.mode == MoRIIOMode.WRITE else payload_index
            for payload_index, group_id in enumerate(
                [*attn_transfer_group_ids, *mamba_transfer_group_ids]
            )
            for layer_name in kv_cache_config.transfer_groups[group_id].layer_names
        }

        if self.is_producer:
            set_role(ROLE.PRODUCER)
        else:
            set_role(ROLE.CONSUMER)
        # mori engine
        self._rank = get_world_group().rank
        self._local_rank = get_world_group().local_rank
        self.tp_rank = self.moriio_config.tp_rank
        self.dp_rank = self.moriio_config.dp_rank
        self.pp_rank = self.moriio_config.pp_rank
        self.pp_size = self.moriio_config.pp_size
        # Peers address each other's blocks by the advertised per-layer stride.
        cache_config = vllm_config.cache_config
        self._block_stride_differs_from_peer = (
            self.pp_size > 1
            and cache_config.get_resolved_kv_cache_layout().is_block_outermost
        )

        self.local_ip = self.moriio_config.local_ip
        self.local_kv_port = self.moriio_config.local_kv_port
        self.proxy_ip = self.moriio_config.proxy_ip
        self.local_ping_port = self.moriio_config.local_ping_port
        self.proxy_ping_port = self.moriio_config.proxy_ping_port
        self.http_port = self.moriio_config.http_port
        self.handshake_port = self.moriio_config.handshake_port
        self.notify_port = self.moriio_config.notify_port

        self.zmq_context = zmq.Context()
        self.metadata_address = (
            f"{self.moriio_config.local_ip}:{self.moriio_config.local_ping_port}"
        )
        self.request_address = (
            f"{self.moriio_config.local_ip}:{self.moriio_config.http_port}"
        )

        self.moriio_engine = None
        self._handle_request_thread = None
        self._heartbeat: MoRIIOHeartbeat | None = None
        self._writer = MoRIIOWriter(self)
        # Completions that arrived before transfer_id_to_request_id was populated.
        # Retried each step until the mapping is established.
        self._unmatched_write_completions: set[str] = set()
        self._unmatched_write_failures: OrderedDict[TransferId, None] = OrderedDict()
        # Producer-side READ-mode ACK fan-in. When decode TP is larger than
        # prefill TP, multiple decode ranks can read from one prefill rank and
        # notify the same transfer_id. Blocks are reusable only after all ACKs.
        self._consumer_notification_counts: dict[TransferId, int] = {}
        self._completed_consumer_notifications: set[TransferId] = set()
        self._completed_notification_owners: dict[TransferId, ReqId] = {}

        role = "producer" if self.is_producer else "consumer"
        engine_suffix = (
            f"{self.moriio_config.local_ip}:{self.moriio_config.handshake_port}:"
            f"tp{self.tp_rank}:dp{self.dp_rank}"
        )
        if self.pp_size > 1:
            # MoRI peers address engines by this key; stages need distinct keys.
            engine_suffix += f":pp{self.pp_rank}"
        self.moriio_engine = IOEngine(
            f"{role}:{engine_suffix}",
            IOEngineConfig(
                self.moriio_config.local_ip, self.moriio_config.local_kv_port
            ),
        )
        logger.debug(
            "build MORI IOEngine %s (ip=%s port=%s)",
            f"{role}:{engine_suffix}",
            self.moriio_config.local_ip,
            self.moriio_config.local_kv_port,
        )

        if self._rank == 0 and self.moriio_config.proxy_ip:
            self._heartbeat = self._start_heartbeat()

        logger.info(
            "Initializing MoRIIO Engine, engine = %s, role = %s",
            self.moriio_engine,
            "producer" if self.is_producer else "consumer",
        )

        # Agent.
        self.moriio_wrapper = MoRIIOWrapper(
            tp_rank=self.tp_rank,
            dp_rank=self.dp_rank,
            transfer_timeout=self.moriio_config.transfer_timeout,
        )
        self.moriio_wrapper.set_moriio_engine(self.moriio_engine)
        backend = (
            BackendType.XGMI
            if self.moriio_config.backend == "xgmi"
            else BackendType.RDMA
        )
        self.moriio_wrapper.set_backend_type(
            backend,
            qp_per_transfer=self.moriio_config.qp_per_transfer,
            post_batch_size=self.moriio_config.post_batch_size,
            num_workers=self.moriio_config.num_workers,
        )
        self.moriio_wrapper.notify_port = self.moriio_config.notify_port
        self._wait_for_decode_alloc = _prefill_waits_for_decode_alloc(
            self.kv_transfer_config, self.mode
        )
        if self._wait_for_decode_alloc:
            self.moriio_wrapper.new_allocated_transfer_ids = []
        # One heartbeat sender per WRITE producer engine.
        self._sends_write_heartbeats = (
            self.is_producer
            and self.mode == MoRIIOMode.WRITE
            and self.tp_rank == 0
            and self.pp_rank == 0
        )
        if self._sends_write_heartbeats:
            self.moriio_wrapper.new_heartbeat_offers = []
        # The decode notifies the first stage only, as it would a pipeline-free
        # producer, and the first stage hands each message to the later ones.
        self.moriio_wrapper.stage_notify_ports = (
            self.moriio_config.later_stage_notify_ports()
        )
        self.local_kv_cache_metadata: list[bytes] = []
        self.local_kv_cache_size: list[int] = []
        self.layer_name_to_local_kv_cache_metadata: dict[str, list[bytes]] = {}

        self.remote_kv_cache_metadata: list[bytes] = []
        self.remote_kv_cache_size: list[int] = []
        self.layer_name_to_remote_kv_cache_metadata: dict[str, dict[str, list[Any]]] = (
            dict()
        )
        self.remote_moriio_metadata: dict[EngineId, MoRIIOAgentMetadata] = {}
        self.slot_size_bytes = 0

        self.load_ready_flag: dict[str, bool] = {}
        self.write_ready_flags: dict[str, bool] = {}
        self.kv_cache_shape = None
        self.block_shape = None
        self.kv_element_size = 0
        self.kv_cache_shapes: dict[str, torch.Size] = {}
        self.block_lens: dict[str, int] = {}

        # Map of engine_id -> {agent_name0, agent_name1..}.
        self._remote_agents: dict[EngineId, set[str]] = {}

        self.side_channel_port: int = (
            self.moriio_config.handshake_port + self.moriio_config.port_offset
        )
        self.engine_id: EngineId = engine_id

        self.world_size = get_tensor_model_parallel_world_size()
        self.tp_group = get_tp_group()

        # KV Caches and moriio tracking data.
        self.kv_caches: dict[str, torch.Tensor] = {}
        self.kv_layer_mr_offset: dict[str, int] = {}
        self.kv_region_mr_offsets: dict[str, list[int]] = {}
        self.layer_base_addr_index: dict[str, int] = {}

        # Map of engine_id -> kv_caches_base_addr. For TP case, each local
        # rank will still only pull from a single remote TP worker.
        self.kv_caches_base_addr: dict[EngineId, list[int]] = {}

        # Number of MoRIIO regions. Currently one region per cache
        # (so 1 per layer for MLA, otherwise 2 per layer)
        self.num_regions = 0
        self.num_layers = 0

        # Map of engine_id -> num_blocks. All ranks in the same deployment will
        # have the same number of blocks.
        self.dst_num_blocks: dict[EngineId, int] = {}
        # In-progress READ transfers: req_id -> {layer_name: [statuses]}.
        # A KDA layer posts two reads (conv + ssm), so a layer maps to a list.
        self._recving_transfers: defaultdict[ReqId, dict] = defaultdict(dict)
        # (host, notify ports of the prefill ranks to release, transfer id).
        self._recving_transfers_callback_addr: dict[
            ReqId, tuple[str, tuple[str, ...], str]
        ] = {}
        # Monotonic-clock start times for each in-flight recv transfer.
        # Used by _pop_done_transfers to abort transfers whose RDMA
        # completion is lost, instead of hanging forever.
        self._recving_transfers_start: dict[str, float] = {}
        # Destination attention blocks per in-flight recv. Failed non-HMA reads
        # report these to the scheduler's single-group recovery path.
        self._recving_local_blocks: dict[ReqId, list[int]] = {}
        # Drained by get_block_ids_with_load_errors.
        self._invalid_block_ids: set[int] = set()
        # Failed reads the scheduler recovers per request; drained by
        # get_transfer_results.
        self._failed_sync_recving: set[ReqId] = set()
        self._unzeroed_read_block_ids: set[int] = set()
        self._failed_read_block_ids_to_zero: set[int] = set()
        # WRITE producer, first worker only: renewed transfer -> decode hosts,
        # per-pod DP size, and (zmq path, interval) once the decode offered
        # heartbeats; offers that arrived before their transfer was renewed.
        self._write_heartbeats: dict[
            TransferId, tuple[list[str], int, tuple[str, float] | None]
        ] = {}
        self._write_heartbeat_offers: OrderedDict[
            TransferId, tuple[int, tuple[int, float]]
        ] = OrderedDict()
        # WRITE consumer: transfers whose writers all reported since last step.
        self._written_transfer_ids: set[TransferId] = set()
        self._write_heartbeat_due: dict[str, float] = {}
        self._write_heartbeat_socks: dict[str, zmq.Socket] = {}
        # This step's posted reads, awaited in start_load_kv before the forward.
        self._reads_issued_this_step: list = []

        # Background thread for handling new handshake requests.
        self._moriio_handshake_listener_t: threading.Thread | None = None
        # Background thread for initializing new MoRIIO handshakes.
        self._handshake_initiation_executor = ThreadPoolExecutor(
            # MoRIIO is not guaranteed to be thread-safe, limit 1 worker.
            max_workers=1,
            thread_name_prefix="vllm-moriio-handshake-initiator",
        )
        self._ready_requests = queue.Queue[tuple[ReqId, ReqMeta]]()
        self._handshake_futures: dict[EngineId, Future[set[str]]] = {}
        # Protects _handshake_futures and _remote_agents.
        self._handshake_lock = threading.RLock()
        # Remote engines already covered by the eager pre-forward handshake.
        self._eager_handshaked_engines: set[EngineId] = set()
        # Failed engine -> (references left to fail without a new handshake,
        # cooldown after the next failure). Counted in references, not time, so
        # every TP worker makes the same decision without another vote.
        self._handshake_cooldowns: dict[EngineId, tuple[int, int]] = {}

        self.block_size = vllm_config.cache_config.block_size
        self.model_config = vllm_config.model_config
        self.cache_config = vllm_config.cache_config

        self.block_window_per_layer: list[int | None] = []
        self.use_mla = self.model_config.use_mla
        self.dcp_size = vllm_config.parallel_config.decode_context_parallel_size
        self.cp_kv_cache_interleave_size = (
            vllm_config.parallel_config.cp_kv_cache_interleave_size
        )
        # Hybrid (mamba/KDA) recurrent-state transfer. Populated in
        # register_kv_caches when the model has a MambaSpec kv_cache group.
        self._has_mamba = False
        self._conv_decomp: MambaConvSplitInfo | None = None
        self._mamba_offset_templates: dict[str, MambaOffsetTemplate] = {}
        # layer_name -> flat session indices (one per registered region:
        # 1 for attention, 2 (conv, ssm) for a KDA layer). Built once lazily.
        self._region_session_index: dict[str, list[int]] | None = None
        self.built_session = False
        self.built_write_session: defaultdict[str, list] = defaultdict(list)
        backends = get_current_attn_backends(self.vllm_config)
        self.backend_name = backends[0].get_name()
        logger.debug("Detected attention backend %s", self.backend_name)

        self.transfer_id_to_request_id: dict[TransferId, ReqId] = {}
        # READ-mode producer: a decode release-ACK can arrive BEFORE
        # start_load_kv populates transfer_id_to_request_id (the notify races
        # ahead of the scheduler->worker sync). Buffer such ACKs and retry them
        # next get_finished tick instead of dropping them -- dropping loses the
        # completion, so the request is never marked done_sending, its KV blocks
        # leak, and the prefill KV cache wedges at high concurrency. Buffered
        # BEFORE resolve_moriio_transfer_ack, so each ACK is counted exactly once
        # (on the tick its mapping exists) -- the heterogeneous-TP ack-counting
        # is preserved.
        self._pending_unmapped_acks: list[tuple[Any, float]] = []

    def schedule_write_blocks(
        self,
        request_id: ReqId,
        transfer_id: TransferId,
        dst_engine_id: str,
        local_block_ids: BlockIds,
        remote_block_ids: BlockIds | None,
        layer_name: str,
        kv_layer: torch.Tensor,
        remote_notify_port: int,
        remote_ip: str,
        multi_pod_hosts: list[str],
        remote_dp_size_local: int,
        remote_dp_size: int,
        remote_tp_size: int | None = None,
        tp_mapping: MoRIIOWriteTPMapping | None = None,
        transfer_state: WriteTransferState | None = None,
    ) -> None:
        """Schedule a block write operation.

        Args:
            request_id: Unique identifier for the request
            transfer_id: Unique identifier for the transfer
            dst_engine_id: Destination engine ID
            local_block_ids: Local block IDs to transfer
            remote_block_ids: Hint for remote block IDs
            layer_name: Name of the layer
            kv_layer: KV cache tensor
            remote_notify_port: Port for completion notification
            remote_ip: IP address of remote node
            multi_pod_hosts: List of pod IPs for multi-pod Wide-EP
            remote_dp_size_local: Per-pod DP size for multi-pod
            remote_dp_size: Global DP size of the decode instance
            remote_tp_size: Tensor parallel size advertised by the peer
            tp_mapping: Decode ranks this rank writes and what each receives
            transfer_state: Shared gate retained by pending handshakes

        """
        # synchronization to prevent dirty reads between
        # transfer and attention operations
        # we can consider removing this synchronization after ibgda is enabled.
        # when mori-io supports ibgda functionality

        stream = torch.cuda.current_stream()
        event = torch.cuda.Event()
        event.record(stream)

        task = WriteTask(
            request_id=request_id,
            transfer_id=transfer_id,
            dst_engine_id=dst_engine_id,
            local_block_ids=local_block_ids,
            remote_block_ids_hint=remote_block_ids,
            layer_name=layer_name,
            event=event,
            remote_notify_port=remote_notify_port,
            remote_ip=remote_ip,
            multi_pod_hosts=multi_pod_hosts,
            remote_dp_size_local=remote_dp_size_local,
            remote_dp_size=remote_dp_size,
            remote_tp_size=remote_tp_size,
            tp_mapping=tp_mapping,
            transfer_state=transfer_state,
        )
        self._writer.schedule_write(task)

    def _get_built_session(self, remote_engine_id):
        if remote_engine_id not in self.built_write_session:
            remote_layer_map = self.layer_name_to_remote_kv_cache_metadata[
                remote_engine_id
            ]
            cur_remote_engine_sessions: list[Any] = []
            for ln, local_metas in self.layer_name_to_local_kv_cache_metadata.items():
                remote_metas = remote_layer_map[ln]
                if len(remote_metas) != len(local_metas):
                    # Sessions are addressed by region index, so a peer that
                    # registered a different number of regions for this layer
                    # would not just lose a region to zip(): every later index
                    # would point into the wrong layer's session.
                    raise MoRIIOError(
                        f"peer {remote_engine_id} registered "
                        f"{len(remote_metas)} region(s) for layer {ln}, this "
                        f"engine has {len(local_metas)}; the two sides must run "
                        "the same model and KV cache layout"
                    )
                # One session per registered region, in registration order:
                # attention layers have a single region; KDA layers have two
                # (conv then ssm). This flat layout is indexed via
                # _region_session_indices(layer_name).
                for local_meta, remote_meta in zip(local_metas, remote_metas):
                    unpacked_local_memory_meta = (
                        self.moriio_wrapper.get_unpack_memory_metadata(local_meta)
                    )
                    unpacked_remote_memory_meta = (
                        self.moriio_wrapper.get_unpack_memory_metadata(remote_meta)
                    )
                    session = self.moriio_wrapper.build_session(
                        unpacked_local_memory_meta, unpacked_remote_memory_meta
                    )
                    if session is None:
                        raise MoRIIOError(
                            f"MoRI could not open a session from layer {ln} to "
                            f"peer {remote_engine_id} (region "
                            f"{len(cur_remote_engine_sessions)}, local "
                            f"{_describe_memory(unpacked_local_memory_meta)}, "
                            "remote "
                            f"{_describe_memory(unpacked_remote_memory_meta)})"
                        )
                    cur_remote_engine_sessions.append(session)
            self.built_write_session[remote_engine_id] = cur_remote_engine_sessions
        return self.built_write_session[remote_engine_id], self.remote_moriio_metadata[
            remote_engine_id
        ]

    def _start_heartbeat(self) -> MoRIIOHeartbeat:
        payload = {
            "type": "P" if self.is_producer else "D",
            "http_address": self.request_address,
            "zmq_address": (
                f"host:{self.local_ip},handshake:{self.handshake_port},"
                f"notify:{self.notify_port}"
            ),
            "dp_size": self.moriio_config.dp_size,
            "tp_size": self.moriio_config.tp_size,
            "transfer_mode": self.mode.name,
        }
        return MoRIIOHeartbeat(
            f"tcp://{self.proxy_ip}:{self.proxy_ping_port}",
            payload,
            MoRIIOConstants.PING_INTERVAL,
            MoRIIOConstants.MAX_PING_RETRIES,
        )

    def shutdown(self):
        heartbeat = getattr(self, "_heartbeat", None)
        if heartbeat is not None:
            heartbeat.shutdown()
            self._heartbeat = None

        if hasattr(self, "moriio_wrapper") and self.moriio_wrapper:
            self.moriio_wrapper.shutdown()

        for sock in getattr(self, "_write_heartbeat_socks", {}).values():
            sock.close(linger=0)

        if hasattr(self, "_handshake_initiation_executor"):
            self._handshake_initiation_executor.shutdown(wait=False)

        if (
            hasattr(self, "_moriio_handshake_listener_t")
            and self._moriio_handshake_listener_t
        ):
            self._moriio_handshake_listener_t.join(timeout=0)

        if hasattr(self, "zmq_context") and self.zmq_context:
            self.zmq_context.destroy(linger=0)
            self.zmq_context = None

    def __del__(self):
        self.shutdown()

    @staticmethod
    def _moriio_handshake_listener(
        metadata: MoRIIOAgentMetadata,
        ready_event: threading.Event,
        base_port: int,
        tp_rank: int,
        dp_rank: int,
        layer_name_to_local_kv_cache_metadata: dict,
    ):
        """Background thread for getting new MoRIIO handshakes."""
        encoder = msgspec.msgpack.Encoder()
        encoded_data = encoder.encode(metadata)
        size_in_bytes = len(encoded_data)
        logger.debug(
            "Size of encoded MoRIIOAgentMetadata: %s bytes", str(size_in_bytes)
        )

        # Listen for new requests for metadata.
        host = "*"

        path = make_zmq_path("tcp", host, base_port)
        logger.debug("mori handshake starting listening on path: %s", path)

        with zmq_ctx(zmq.ROUTER, path) as sock:
            ready_event.set()
            while True:
                identity, msg = sock.recv_multipart()
                if (
                    msg != MoRIIOConstants.GET_META_MSG
                    and msg != MoRIIOConstants.POP_DONE_RECV
                ):
                    logger.error("Connection listener got unexpected message")
                    raise HandshakeError("handshake failed, unexpected msg type")
                elif msg == MoRIIOConstants.GET_META_MSG:
                    sock.send_multipart(
                        (identity, b"", encoded_data)
                    )  # send local mori io engine meta data
                    logger.debug("MoRIIO handshake listener sent metadata")
                    # now we send tensor meta data for each block
                    buf = msgpack.dumps(layer_name_to_local_kv_cache_metadata)
                    sock.send_multipart((identity, b"", buf))
                elif msg == MoRIIOConstants.POP_DONE_RECV:
                    _, req_id = sock.recv_multipart()
                    logger.debug(
                        "MoRIIO handshake listener received done recv for req",
                        req_id.decode(),
                    )

    def _moriio_handshake(
        self,
        host: str,
        port: int,
        remote_tp_size: int,
        expected_engine_id: str,
        remote_dp_rank: int = 0,
        remote_tp_rank: int | None = None,
    ) -> set[str]:
        """Do a MoRIIO handshake with a remote instance.

        remote_tp_rank: explicit remote TP index to dial. Flexible-read callers
        pass the chosen prefill TP rank so the handshake, the (dp, tp) session
        key and the notify port all address the SAME rank. None falls back to the
        local-rank mapping _remote_tp_rank -- byte-identical for callers not yet
        TP-aware.
        """
        start_time = time.perf_counter()

        # NOTE(rob): we need each rank to have a unique port. This is
        # a hack to keep us moving. We will switch when moving to etcd
        # or where we have a single ZMQ socket in the scheduler.

        dial_tp_rank = (
            self._remote_tp_rank(remote_tp_size)
            if remote_tp_rank is None
            else int(remote_tp_rank)
        )
        port_offset = get_port_offset(remote_dp_rank, dial_tp_rank, remote_tp_size)
        path = make_zmq_path("tcp", host, port + port_offset)
        logger.debug("handshake Querying metadata on path: %s", path)

        # Send query for the request.
        with zmq_ctx(zmq.DEALER, path) as sock:
            logger.debug("prepare send msg INSTAZNCE: %s", path)
            sock.send(MoRIIOConstants.GET_META_MSG)
            received_frame = sock.recv_multipart()
            if len(received_frame) != 2 or received_frame[0] != b"":
                raise HandshakeError(f"Unexpected frame! {received_frame = }")

            metadata_bytes = received_frame[1]
            decoder = msgspec.msgpack.Decoder(MoRIIOAgentMetadata)
            metadata = decoder.decode(metadata_bytes)
            try:
                validate_peer_dcp_layout(
                    self.dcp_size,
                    self.cp_kv_cache_interleave_size,
                    metadata.dcp_size,
                    metadata.cp_kv_cache_interleave_size,
                    writes_into_peer=self.is_producer and self.mode == MoRIIOMode.WRITE,
                    block_size=self.block_size,
                    non_mla_layer=self._non_mla_dcp_layer(metadata),
                    whole_block_layer=self._whole_block_dcp_layer(
                        metadata.cp_kv_cache_interleave_size, metadata
                    ),
                    tp_size=self.world_size,
                    peer_tp_size=metadata.tp_size,
                )
                if self.mode == MoRIIOMode.WRITE or self._has_mamba:
                    validate_peer_window_reaches(
                        self.sliding_window_reaches, metadata.sliding_window_reaches
                    )
                self._validate_peer_strides(metadata)
                # The request's TP size, which the write mapping uses.
                self._validate_write_fan_in(
                    remote_tp_size or metadata.tp_size or self.world_size
                )
            except ValueError as e:
                raise HandshakeRefusedError(
                    f"Cannot transfer KV with {expected_engine_id}: {e}"
                ) from e
            got_metadata_time = time.perf_counter()
            logger.info(
                "MoRIIO handshake: get metadata took: %s",
                got_metadata_time - start_time,
            )

            self.moriio_wrapper.remote_engine_ip = host
            remote_agent_name = self.moriio_wrapper.register_remote_engine(
                metadata.agent_metadata
            )

            logger.debug(
                "MoRIIO handshake: registered"
                "remote agent %s for engine ID %s, path = %s",
                remote_agent_name,
                expected_engine_id,
                path,
            )

            if len(self.local_kv_cache_metadata) > 0:
                logger.warning(
                    "len(self.local_kv_cache_metadata) = %s,"
                    "maybe you didnt clear this buffer correctly",
                    len(self.local_kv_cache_metadata),
                )
                self.local_kv_cache_metadata = []
            if len(self.remote_kv_cache_metadata) > 0:
                logger.warning(
                    "len(self.remote_kv_cache_metadata) = %s,"
                    "maybe you didnt clear this buffer correctly",
                    len(self.remote_kv_cache_metadata),
                )
                self.remote_kv_cache_metadata = []

            received_frame = sock.recv_multipart()
            if len(received_frame) != 2 or received_frame[0] != b"":
                raise HandshakeError(f"unexpected frame! {received_frame = }")
            buf = received_frame[1]
            self.layer_name_to_remote_kv_cache_metadata[expected_engine_id] = (
                msgpack.loads(buf)
            )
            self.remote_moriio_metadata[expected_engine_id] = metadata
            setup_agent_time = time.perf_counter()
            logger.debug(
                "MoRIIO handshake: add agent took: %s",
                setup_agent_time - got_metadata_time,
            )

        return {remote_agent_name}

    def _remote_tp_rank(self, remote_tp_size: int) -> int:
        # 0/unknown remote TP == homogeneous (avoids collapsing all ranks to 0).
        if remote_tp_size == 0:
            remote_tp_size = self.world_size
        return get_moriio_remote_tp_rank(self.tp_rank, self.world_size, remote_tp_size)

    def _background_moriio_handshake(
        self, req_id: ReqId, remote_engine_id: EngineId, meta: ReqMeta
    ):
        # Do MoRIIO handshake in background and add to _ready_requests when done.
        fut = None
        if remote_engine_id is not None:
            fut = self._handshake_futures.get(remote_engine_id)
        if fut is None:
            host = meta.remote_host
            port = int(meta.remote_handshake_port)
            tp_size = int(meta.tp_size)
            remote_dp_size = int(meta.remote_dp_size)
            # Wide-EP multi-pod: remote DP ranks span pods at different IPs
            # (ranks per pod = dp_local), so resolve the host per cur_dp_rank
            # below instead of using a single host for all ranks.
            pod_hosts = list(meta.multi_pod_hosts) if meta.multi_pod_hosts else [host]
            remote_dp_size_local = int(meta.remote_dp_size_local) or remote_dp_size

        def request_ready(f: Future[Any], entry=(req_id, meta)):
            if f.exception() is None:
                logger.info("MoRIIO handshake done for request %s", req_id)
            elif self.is_producer and self.mode == MoRIIOMode.WRITE:
                logger.error("MoRIIO handshake failed for request %s", req_id)
                self._writer.mark_unconnected(entry[1].transfer_id)
            self._ready_requests.put(entry)
            self.load_ready_flag[remote_engine_id] = True
            self.write_ready_flags[remote_engine_id] = True

        fut_list = []

        write_target_tp_ranks: tuple[int, ...] = ()
        if self.mode == MoRIIOMode.WRITE and self.is_producer:
            targets = self._write_tp_mapping(tp_size).target_tp_ranks
            if len(targets) > 1:
                write_target_tp_ranks = targets

        # In dp(prefill)<->dp(decode) communication, we require an all-to-all handshake.

        for cur_dp_rank in range(remote_dp_size):
            _pod_idx = pod_index(cur_dp_rank, remote_dp_size_local)
            if _pod_idx >= len(pod_hosts):
                _pod_idx = 0
            _per_rank_host = pod_hosts[_pod_idx]
            # The handshake port offset must use the per-pod local rank, since
            # each pod binds sockets only for its local ranks; dp_engine_id
            # keeps the global rank for uniqueness. Single-pod is bit-identical.
            _per_rank_local_dp = fold_local_rank(cur_dp_rank, remote_dp_size_local)
            target_tp_ranks: tuple[int | None, ...] = (
                tuple(write_target_tp_ranks) if write_target_tp_ranks else (None,)
            )
            for target_tp_rank in target_tp_ranks:
                if target_tp_rank is None:
                    target_engine_id = self.get_engine_name_with_dp(
                        remote_engine_id, cur_dp_rank
                    )
                else:
                    target_engine_id = self.get_engine_name_with_dp_tp(
                        remote_engine_id, cur_dp_rank, target_tp_rank
                    )
                future = self._handshake_initiation_executor.submit(
                    self._moriio_handshake,
                    _per_rank_host,
                    port,
                    tp_size,
                    target_engine_id,
                    _per_rank_local_dp,
                    target_tp_rank,
                )
                fut_list.append(future)

                def done_callback(f: Future[set[str]], eid=target_engine_id):
                    with self._handshake_lock:
                        self._handshake_futures.pop(eid, None)
                        try:
                            self._remote_agents[eid] = f.result()
                        except Exception:
                            logger.exception("Handshake with %s failed", eid)

                future.add_done_callback(done_callback)
                self._handshake_futures[target_engine_id] = future

        # fut = fut_list
        def wait_all_dp():
            for future in fut_list:
                future.result()
            return True

        all_done_future = self._handshake_initiation_executor.submit(wait_all_dp)
        all_done_future.add_done_callback(request_ready)

    def _is_mla_cache_layer(self, layer_name: str) -> bool:
        return is_mla_cache_layer(self.layer_to_spec, layer_name)

    def _is_tp_replicated_layer(self, layer_name: str) -> bool:
        return is_tp_replicated_layer(self.layer_to_spec, layer_name)

    def _is_mamba_layer(self, layer_name: str) -> bool:
        """True for a hybrid/KDA layer backed by a packed state page."""
        return isinstance(self.layer_to_spec.get(layer_name), MambaSpec)

    @staticmethod
    def _contiguous_byte_alias(tensor: torch.Tensor) -> torch.Tensor:
        """Return a contiguous uint8 view over `tensor`'s full byte extent.

        KDA conv/ssm caches are slot-strided views (`stride(0)` may exceed the
        per-slot element count), so they are non-contiguous and cannot be passed
        to `register_torch_tensor`. This aliases the same storage (zero-copy,
        identical `data_ptr`) as a flat uint8 tensor spanning
        `shape[0] * stride(0)` elements -- the full slot-strided extent that
        transfer offsets (`slot * stride(0) * elem`) address.
        """
        esz = tensor.element_size()
        storage_nbytes = tensor.untyped_storage().nbytes()
        offset_bytes = tensor.storage_offset() * esz
        extent_bytes = tensor.shape[0] * tensor.stride(0) * esz
        # Clamp to the bytes remaining from the view's storage offset. In a
        # packed page, the ssm view starts after conv, so its slot-strided extent
        # would otherwise run past the backing allocation.
        extent_bytes = min(extent_bytes, storage_nbytes - offset_bytes)
        assert extent_bytes > 0, (
            "KDA byte alias empty: storage_offset="
            f"{tensor.storage_offset()} * esz={esz} >= "
            f"storage_nbytes={storage_nbytes}"
        )
        alias = torch.empty(0, dtype=torch.uint8, device=tensor.device)
        alias.set_(
            tensor.untyped_storage(),
            tensor.storage_offset() * esz,
            (extent_bytes,),
            (1,),
        )
        return alias

    def _get_layer_transfer_geometry(
        self, layer_name: str, remote_num_blocks: int | None = None
    ) -> LayerTransferGeometry:
        geometry = get_layer_transfer_geometry(
            layer_name,
            self.kv_caches[layer_name],
            self.layer_to_spec,
            remote_num_blocks,
        )
        # get_layer_transfer_geometry also serves mamba layers, whose geometry
        # is a different NamedTuple with no block fields. Every caller here is
        # on the attention path (mamba layers return before reaching it), so
        # narrow the type instead of leaking the union.
        assert isinstance(geometry, LayerTransferGeometry), (
            f"layer {layer_name} is a mamba layer; use get_mamba_transfer_geometry"
        )
        return geometry

    def _iter_layer_registration_regions(
        self, layer_name: str
    ) -> list[tuple[torch.Tensor, int]]:
        return iter_layer_registration_regions(
            layer_name,
            self.kv_caches[layer_name],
            self.layer_to_spec,
        )

    def _build_shared_kv_mr(
        self, kv_caches: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, dict[str, int]]:
        regions = {
            name: self._iter_layer_registration_regions(name) for name in kv_caches
        }
        backing = next(iter(regions.values()))[0][0]
        nbytes = backing.untyped_storage().nbytes()
        base = torch.empty(0, dtype=torch.uint8, device=backing.device)
        base.set_(backing.untyped_storage(), 0, (nbytes,), (1,))
        ptr = base.data_ptr()
        end = 0
        for layer_regions in regions.values():
            for cache, region_len in layer_regions:
                end = max(end, cache.data_ptr() - ptr + region_len)
        if end > nbytes:
            raise ValueError(
                f"shared KV backing too small for MR: need {end}, have {nbytes}"
            )
        # Register the allocation base once; packed views can start inside a
        # page, which the RDMA dmabuf registration path cannot export directly.
        reg = base
        mr_ptr = reg.data_ptr()
        self.kv_region_mr_offsets = {
            name: [cache.data_ptr() - mr_ptr for cache, _ in layer_regions]
            for name, layer_regions in regions.items()
        }
        return reg, {
            name: offsets[0] for name, offsets in self.kv_region_mr_offsets.items()
        }

    def _remote_layer_mr_offset(
        self,
        layer_name: str,
        remote_moriio_meta: MoRIIOAgentMetadata,
        remote_engine_id: EngineId | None,
        region: int = 0,
    ) -> int:
        if not self.kv_layer_mr_offset or not remote_engine_id:
            return 0
        if remote_moriio_meta.layer_base_addr_index:
            idx = remote_moriio_meta.layer_base_addr_index.get(layer_name)
            if idx is None:
                raise MoRIIOError(
                    f"peer {remote_engine_id} registered no KV cache for layer "
                    f"{layer_name}"
                )
        elif len(remote_moriio_meta.kv_caches_base_addr) == self.num_regions:
            # Older peers send no index; equal region counts are taken to mean
            # the same layers in the same order.
            idx = self.layer_base_addr_index[layer_name]
        else:
            raise MoRIIOError(
                f"peer {remote_engine_id} registered "
                f"{len(remote_moriio_meta.kv_caches_base_addr)} KV cache regions, "
                f"this worker {self.num_regions}, and does not advertise where "
                "each layer starts; run the same vLLM version on both sides"
            )
        idx += region
        metas = self.layer_name_to_remote_kv_cache_metadata.get(
            remote_engine_id, {}
        ).get(layer_name)
        if not metas or idx >= len(remote_moriio_meta.kv_caches_base_addr):
            return 0
        mr_base = self.moriio_wrapper.get_unpack_memory_metadata(metas[region]).data
        return remote_moriio_meta.kv_caches_base_addr[idx] - mr_base

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]):
        """Register the KV Cache data in moriio."""
        kv_caches = {
            layer_name: kv_cache
            for layer_name, kv_cache in kv_caches.items()
            if layer_name in self._transfer_layer_names
        }
        if not kv_caches:
            raise MoRIIOError("MoRIIO has no transfer-enabled KV cache layers")
        self.kv_caches = kv_caches  # layer name to kv cache
        self._has_mamba = any(
            self._is_mamba_layer(layer_name) for layer_name in kv_caches
        )
        if self._has_mamba:
            mamba_specs = [
                cast(MambaSpec, self.layer_to_spec[layer_name])
                for layer_name in kv_caches
                if self._is_mamba_layer(layer_name)
            ]
            mamba_spec = _validate_mamba_specs(mamba_specs)
            assert mamba_spec is not None

            from vllm.model_executor.layers.mamba.mamba_utils import (
                is_conv_state_dim_first,
            )

            if not is_conv_state_dim_first():
                raise MoRIIOError(
                    "MoRIIO KDA conv transfer requires the DS (dim-first) "
                    "state layout; set VLLM_SSM_CONV_STATE_LAYOUT=DS"
                )
            self._conv_decomp = derive_mamba_conv_split(mamba_spec)
        # KDA layers use packed pages with different geometry; only record
        # attention tensor shapes here.
        self.kv_cache_shapes = {
            layer_name: kv_cache.shape
            for layer_name, kv_cache in kv_caches.items()
            if not self._is_mamba_layer(layer_name)
        }

        # Geometry selection must pick an attention layer (never a KDA tuple):
        # prefer a standard 5-D K/V layer, else the first attention layer.
        attn_items = [
            (layer_name, kv_cache)
            for layer_name, kv_cache in kv_caches.items()
            if not self._is_mamba_layer(layer_name)
        ]
        first_layer_name, first_kv_cache = next(
            (
                (layer_name, kv_cache)
                for layer_name, kv_cache in attn_items
                if (
                    not self._is_mla_cache_layer(layer_name)
                    and len(kv_cache.shape) == 5
                    and (kv_cache.shape[0] == 2 or kv_cache.shape[1] == 2)
                )
            ),
            attn_items[0] if attn_items else next(iter(kv_caches.items())),
        )
        kv_elem_size = first_kv_cache.element_size()

        use_mla = self._is_mla_cache_layer(first_layer_name)
        first_geometry = self._get_layer_transfer_geometry(first_layer_name)

        if use_mla:
            # MLA case.
            block_rank = 2  # [block_size, latent_dim]
            block_shape = first_kv_cache.shape[-block_rank:]
        else:
            # [2, num_blocks, ...] or [num_blocks, 2, ...]
            block_rank = 3  # [block_size, kv_heads, head_dim]
            block_shape = first_kv_cache.shape[-block_rank:]
        self.num_blocks = first_geometry.num_blocks
        self.slot_size_bytes = first_geometry.slot_size_bytes
        if first_geometry.block_size != self.block_size:
            # DeepSeek-V3 / MLA backends (e.g. FlashMLA) override the
            # configured block_size at attention-layer creation time, so
            # the KV cache tensor is laid out with a different (usually
            # larger) block_size than vllm_config.cache_config.block_size.
            # Trust the actual tensor shape and reconcile.
            logger.info(
                "KV cache block_size=%d differs from config block_size=%d; "
                "using actual tensor shape (attention backend override).",
                first_geometry.block_size,
                self.block_size,
            )
            self.block_size = first_geometry.block_size
        # block size in bytes
        self.block_len = first_geometry.block_len
        self.kv_cache_shape = first_kv_cache.shape
        self.block_shape = block_shape
        self.kv_element_size = kv_elem_size

        self.dst_num_blocks[self.engine_id] = self.num_blocks
        kv_caches_base_addr = []
        caches_data = []
        self.layer_base_addr_index = {}
        base_addr_idx = 0
        # HMA (#53721 Gemma4 SWA, GLM-5.2 DSA, MiniMax): transfers already
        # size RDMA from per-layer geometry, so allow divergent block_len
        # (bytes) always, and divergent block_size (tokens/page) only when
        # the hybrid KV cache manager is enabled. Without HMA, block_size
        # must stay uniform for the peer page handshake.
        hma_enabled = (
            not self.vllm_config.scheduler_config.disable_hybrid_kv_cache_manager
        )

        for layer_name in kv_caches:
            self.layer_base_addr_index[layer_name] = base_addr_idx
            if self._is_mamba_layer(layer_name):
                # KDA layer: two whole-tensor regions (conv, ssm); no block-size
                # geometry (recurrent state is per-slot, not paged).
                for cache, region_len in self._iter_layer_registration_regions(
                    layer_name
                ):
                    base_addr = cache.data_ptr()
                    caches_data.append((base_addr, region_len, cache.device.index, ""))
                    kv_caches_base_addr.append(base_addr)
                    base_addr_idx += 1
                continue
            geometry = self._get_layer_transfer_geometry(layer_name)
            if geometry.block_size != self.block_size:
                if not hma_enabled:
                    raise ValueError(
                        "MoRIIO KV cache block size mismatch for layer "
                        f"{layer_name}: {geometry.block_size} != "
                        f"{self.block_size}"
                    )
                logger.debug(
                    "MoRIIO HMA per-layer block_size for %s: %d "
                    "(page/default %d); continuing with per-layer sizes.",
                    layer_name,
                    geometry.block_size,
                    self.block_size,
                )
            if geometry.block_len != self.block_len:
                # Unlike block_size above, divergent block_len is allowed
                # unconditionally (not gated on hma_enabled) -- it covers
                # non-hybrid models too, e.g. GLM-5.2 DSA's per-layer
                # geometry. Don't attribute it to HMA in the log.
                logger.debug(
                    "MoRIIO per-layer block_len for %s: %d "
                    "(page/default %d); continuing with per-layer sizes.",
                    layer_name,
                    geometry.block_len,
                    self.block_len,
                )
            # num_blocks is advertised as a single scalar to the peer, so must it
            # be uniform
            if geometry.num_blocks != self.num_blocks:
                raise ValueError(
                    "MoRIIO KV cache num_blocks mismatch for layer "
                    f"{layer_name}: {geometry.num_blocks} != {self.num_blocks}"
                )
            self.block_lens[layer_name] = geometry.block_len
            for cache, region_len in self._iter_layer_registration_regions(layer_name):
                base_addr = cache.data_ptr()
                caches_data.append((base_addr, region_len, cache.device.index, ""))
                kv_caches_base_addr.append(base_addr)
                base_addr_idx += 1

        registration_tensors = [
            cache
            for name in kv_caches
            for cache, _ in self._iter_layer_registration_regions(name)
        ]
        shared_backing = (
            len({cache.untyped_storage().data_ptr() for cache in registration_tensors})
            == 1
        )
        shared_mr = None
        if shared_backing:
            reg_tensor, self.kv_layer_mr_offset = self._build_shared_kv_mr(kv_caches)
            shared_mr = self.moriio_wrapper.register_local_tensor(reg_tensor)

        # Say it out loud when the groups disagree. This is expected on a hybrid
        # model and used to be fatal, so a run that silently had one page size
        # and a run that has three should not look identical in the log.
        distinct_block_lens = sorted(set(self.block_lens.values()))
        if len(distinct_block_lens) > 1:
            self.block_len = max(distinct_block_lens)
            logger.info(
                "MoRIIO registered %d attention layers with %d distinct block "
                "lengths (bytes): %s; transfer sizes and strides are per layer, "
                "and %d is the page advertised to the peer.",
                len(self.block_lens),
                len(distinct_block_lens),
                distinct_block_lens,
                self.block_len,
            )

        for layer_name, kv_cache in kv_caches.items():
            if layer_name not in self.layer_name_to_local_kv_cache_metadata:
                self.layer_name_to_local_kv_cache_metadata[layer_name] = []

            if self._is_mamba_layer(layer_name):
                # Register conv and ssm as two whole-tensor regions, appending
                # both metadata blobs (order: conv then ssm) so the session
                # layout matches iter_layer_registration_regions. conv/ssm are
                # slot-strided views and are not contiguous, which
                # register_torch_tensor rejects; register a contiguous uint8
                # alias over each tensor's full byte extent instead (zero-copy:
                # same storage and data_ptr).
                conv, ssm = kda_conv_ssm(
                    kv_cache, cast(MambaSpec, self.layer_to_spec[layer_name])
                )
                logger.debug(
                    "MoRIIO KDA register %s: conv shape=%s stride=%s contig=%s "
                    "storage_nbytes=%s ; ssm shape=%s stride=%s contig=%s "
                    "storage_nbytes=%s",
                    layer_name,
                    tuple(conv.shape),
                    tuple(conv.stride()),
                    conv.is_contiguous(),
                    conv.untyped_storage().nbytes(),
                    tuple(ssm.shape),
                    tuple(ssm.stride()),
                    ssm.is_contiguous(),
                    ssm.untyped_storage().nbytes(),
                )
                for tensor in (conv, ssm):
                    alias = self._contiguous_byte_alias(tensor)
                    meta = shared_mr or self.moriio_wrapper.register_local_tensor(alias)
                    self.layer_name_to_local_kv_cache_metadata[layer_name].append(meta)
                    self.local_kv_cache_size.append(alias.numel())
            else:
                moriio_mem_metadata = shared_mr or (
                    self.moriio_wrapper.register_local_tensor(kv_cache)
                )
                self.layer_name_to_local_kv_cache_metadata[layer_name].append(
                    moriio_mem_metadata
                )
                self.local_kv_cache_size.append(
                    kv_cache.nelement() * kv_cache.element_size()
                )

        self.kv_caches_base_addr[self.engine_id] = kv_caches_base_addr
        self.num_regions = len(caches_data)
        self._record_slice_layouts(kv_caches)
        self.num_layers = len(self.kv_caches.keys())

        # Report the prevalidated KDA decomposition after registration.
        if self._has_mamba:
            assert self._conv_decomp is not None
            logger.info(
                "MoRIIO registered %d KDA (conv+ssm) layer(s); ssm sizes=%s",
                sum(1 for ln in kv_caches if self._is_mamba_layer(ln)),
                self._conv_decomp.ssm_sizes,
            )
        # Optimization for models with local attention (Llama 4)
        if self.vllm_config.model_config.hf_config.model_type == "llama4":
            from transformers import Llama4TextConfig

            assert isinstance(
                self.vllm_config.model_config.hf_text_config, Llama4TextConfig
            )
            llama4_config = self.vllm_config.model_config.hf_text_config
            no_rope_layers = llama4_config.no_rope_layers
            chunk_size = llama4_config.attention_chunk_size
            chunk_block_size = math.ceil(chunk_size / self.block_size)
            for layer_idx in range(self.num_layers):
                # no_rope_layers[layer_idx] == 0 means NoPE (global)
                # Any other value means RoPE (local chunked)
                is_local_attention = no_rope_layers[layer_idx] != 0
                block_window = chunk_block_size if is_local_attention else None
                self.block_window_per_layer.append(block_window)
            logger.debug(
                "Llama 4 block window per layer mapping: %s",
                self.block_window_per_layer,
            )
            assert len(self.block_window_per_layer) == self.num_layers

        metadata = MoRIIOAgentMetadata(
            engine_id=self.engine_id,
            agent_metadata=self.moriio_wrapper.get_agent_metadata(),
            kv_caches_base_addr=self.kv_caches_base_addr[self.engine_id],
            num_blocks=self.num_blocks,
            block_len=self.block_len,
            attn_backend_name=self.backend_name,
            kv_head_layouts={
                name: layout.to_wire() for name, layout in self.kv_head_layouts.items()
            },
            mamba_state_layouts={
                name: layout.to_wire()
                for name, layout in self.mamba_state_layouts.items()
            },
            attention_block_sizes=self.attention_block_sizes,
            attention_block_strides=self.attention_block_strides,
            dcp_replicated_layers=[
                name
                for name in self.kv_caches
                if isinstance(spec := self.layer_to_spec.get(name), AttentionSpec)
                and not spec.dcp_sharded
            ],
            layer_base_addr_index=self.layer_base_addr_index,
            dcp_size=self.dcp_size,
            cp_kv_cache_interleave_size=self.cp_kv_cache_interleave_size,
            tp_size=self.world_size,
            sliding_window_reaches=self.sliding_window_reaches,
        )
        ready_event = threading.Event()
        self._moriio_handshake_listener_t = threading.Thread(
            target=self._moriio_handshake_listener,
            args=(
                metadata,
                ready_event,
                self.side_channel_port,
                self.tp_rank,
                self.dp_rank,
                self.layer_name_to_local_kv_cache_metadata,
            ),
            daemon=True,
            name="moriio_handshake_listener",
        )
        self._moriio_handshake_listener_t.start()
        ready_event.wait()  # Wait for listener ZMQ socket to be ready.
        self.moriio_wrapper.async_wait_reqid()

    def _record_slice_layouts(self, kv_caches: dict[str, torch.Tensor]) -> None:
        """Record how to address head and state slices of each layer.

        A peer with a different TP size writes slices of these caches, so the
        layouts are advertised in the handshake. Layers whose layout cannot be
        sliced by head are left out; a heterogeneous-TP write to them fails.
        """
        self.kv_head_layouts: dict[str, HeadLayout] = {}
        self.mamba_state_layouts: dict[str, MambaStateLayout] = {}
        self.attention_block_sizes: dict[str, int] = {}
        self.attention_block_strides: dict[str, int] = {}
        for layer_name, kv_cache in kv_caches.items():
            if not self._is_mamba_layer(layer_name):
                geometry = self._get_layer_transfer_geometry(layer_name)
                self.attention_block_sizes[layer_name] = geometry.block_size
                self.attention_block_strides[layer_name] = (
                    geometry.block_stride * kv_cache.element_size()
                )
            if self._is_mamba_layer(layer_name):
                assert self._conv_decomp is not None
                conv, ssm = kda_conv_ssm(
                    kv_cache, cast(MambaSpec, self.layer_to_spec[layer_name])
                )
                self.mamba_state_layouts[layer_name] = get_mamba_state_layout(
                    conv, ssm, self._conv_decomp
                )
            elif not self._is_mla_cache_layer(layer_name):
                with contextlib.suppress(ValueError):
                    self.kv_head_layouts[layer_name] = get_layer_head_layout(
                        layer_name, kv_cache, self.layer_to_spec
                    )

    def get_finished(self) -> tuple[set[str], set[str]]:
        """Get requests that are done sending or recving on this specific worker.
        The scheduler process (via the MultiprocExecutor) will use this output
        to track which workers are done.
        """
        done_sending, done_recving = set(), set()

        if self.is_producer:
            # pop_finished_req_ids returns release ACKs sent by decode. Keep
            # duplicate ACKs because heterogeneous TP can fan multiple decode
            # ranks into one prefill rank for the same transfer_id.
            # Combine freshly-arrived ACKs with any buffered from prior ticks
            # whose transfer_id wasn't mapped yet (notify raced ahead of
            # start_load_kv); retry the lookup every tick. Buffered before
            # resolve_moriio_transfer_ack so each ACK is counted exactly once.
            now = time.monotonic()
            finished_acks = self._pending_unmapped_acks + [
                (ack, now) for ack in self.moriio_wrapper.pop_finished_req_ids()
            ]
            self._pending_unmapped_acks = []
            resolved_transfer_ids: set[TransferId] = set()
            for ack, first_seen in finished_acks:
                transfer_id = ack if isinstance(ack, str) else ack.transfer_id
                if transfer_id not in self.transfer_id_to_request_id:
                    # Mapping not populated yet -- buffer and retry next tick,
                    # do NOT drop (dropping leaks producer KV at high conc and
                    # wedges the prefill). After defer_timeout no request can
                    # still match it (e.g. a duplicate release), so drop it.
                    if now - first_seen > self.moriio_config.defer_timeout:
                        logger.debug("Dropping unmatched release %s", transfer_id)
                    else:
                        self._pending_unmapped_acks.append((ack, first_seen))
                    continue
                resolved_transfer_id = resolve_moriio_transfer_ack(
                    ack,
                    producer_tp_size=self.world_size,
                    live_transfer_ids=self.transfer_id_to_request_id.keys(),
                    notification_counts=self._consumer_notification_counts,
                    completed_transfer_ids=(self._completed_consumer_notifications),
                )
                if resolved_transfer_id is not None:
                    resolved_transfer_ids.add(resolved_transfer_id)
                    self._completed_notification_owners[resolved_transfer_id] = (
                        self.transfer_id_to_request_id[resolved_transfer_id]
                    )
            done_sending = {
                self.transfer_id_to_request_id[xfer_id]
                for xfer_id in resolved_transfer_ids
            }
        else:
            if self.mode == MoRIIOMode.WRITE:
                fresh = self.moriio_wrapper.pop_finished_write_req_ids()
                self._written_transfer_ids |= fresh
                # Accumulate with any completions that arrived before their
                # transfer_id was registered in transfer_id_to_request_id.
                self._unmatched_write_completions |= fresh
                done_recving = self._unmatched_write_completions
            # READ mode loads are synchronous (load_kv_async=False): requests
            # go directly to RUNNING, so finished reads are never reported
            # here. start_load_kv() releases them on the prefill side, once
            # awaited and before this step's load error query.

        done_recving = {
            self.transfer_id_to_request_id[id]
            for id in filter(
                lambda id: id in self.transfer_id_to_request_id, done_recving
            )
        }
        if self.mode == MoRIIOMode.WRITE and not self.is_producer:
            # Remove the ones we successfully matched; leave unmatched for retry.
            matched_xfer_ids = {
                id
                for id in self._unmatched_write_completions
                if id in self.transfer_id_to_request_id
            }
            self._unmatched_write_completions -= matched_xfer_ids

        return done_sending, done_recving

    def get_transfer_results(self) -> KVConnectorTransferResults:
        done_sending, done_recving = self.get_finished()
        failed_recving: set[ReqId] = set()

        if self.mode == MoRIIOMode.WRITE and not self.is_producer:
            pending = self._unmatched_write_failures
            mapping = self.transfer_id_to_request_id
            for transfer_id in self.moriio_wrapper.pop_failed_write_req_ids():
                pending[transfer_id] = None
                self._written_transfer_ids.add(transfer_id)
            for transfer_id in [t for t in pending if t in mapping]:
                del pending[transfer_id]
                failed_recving.add(mapping[transfer_id])
            while len(pending) > _MAX_UNMATCHED_WRITE_FAILURES:
                pending.popitem(last=False)
            done_recving |= failed_recving

        failed_sync_recving, self._failed_sync_recving = (
            self._failed_sync_recving,
            set(),
        )
        return KVConnectorTransferResults(
            finished_sending=done_sending,
            finished_recving=done_recving,
            failed_recving=failed_recving,
            failed_sync_recving=failed_sync_recving,
        )

    def _pop_done_transfers(self) -> set[str]:
        done_req_ids: set[str] = set()
        _xfer_timeout = self.moriio_config.recv_abort_timeout
        with self.moriio_wrapper.lock:
            to_remove = []
            for req_id, status_by_layer in self._recving_transfers.items():
                # Every layer's read must land before the request is complete,
                # so the whole batch is polled rather than just the newest
                # status.
                statuses = [
                    status
                    for layer_statuses in status_by_layer.values()
                    for status in layer_statuses
                ]
                state = self.moriio_wrapper.poll_transfer_batch(statuses)
                if statuses and state is TransferBatchState.DONE:
                    host, ports, xfer_id = self._recving_transfers_callback_addr[req_id]
                    done_req_ids.add(xfer_id)
                    self._send_read_release(xfer_id, host, ports)
                    to_remove.append(req_id)
                elif state is TransferBatchState.FAILED:
                    failed_status = next(
                        (status for status in statuses if status.Failed()), None
                    )
                    logger.error(
                        "RDMA transfer failed for request %s: %s (code=%s). "
                        "Notifying prefill to free blocks and recording the "
                        "load error where scheduler recovery is supported.",
                        req_id,
                        failed_status.Message() if failed_status else "unknown",
                        failed_status.Code() if failed_status else "unknown",
                    )
                    self._record_failed_recv(req_id)
                    host, ports, xfer_id = self._recving_transfers_callback_addr[req_id]
                    try:
                        self._send_read_release(xfer_id, host, ports)
                    except Exception:
                        logger.exception(
                            "Failed to send error notification for request %s",
                            req_id,
                        )
                    to_remove.append(req_id)
                    # Deliberately not in done_req_ids: the decode KV is
                    # incomplete, so this is a load error rather than a
                    # completion.
                elif req_id in self._recving_transfers_start:
                    # Abort still-in-flight transfers that exceed the
                    # configured deadline. Otherwise a lost RDMA
                    # completion would leave the decode worker hung
                    # indefinitely on this request.
                    _age = time.monotonic() - self._recving_transfers_start[req_id]
                    if _age > _xfer_timeout:
                        logger.error(
                            "RDMA read TIMED OUT for req %s after %.1fs "
                            "(kv_connector_extra_config.recv_abort_timeout=%.0f)",
                            req_id,
                            _age,
                            _xfer_timeout,
                        )
                        self._record_failed_recv(req_id)
                        to_remove.append(req_id)
            for req_id in to_remove:
                del self._recving_transfers[req_id]
                del self._recving_transfers_callback_addr[req_id]
                self._recving_transfers_start.pop(req_id, None)
                self._recving_local_blocks.pop(req_id, None)

            return done_req_ids

    def _await_reads_issued_this_step(self) -> None:
        """Block until every READ posted this step has landed.

        load_kv_async=False promises the KV is in place before the forward. A
        per-layer barrier can't keep it: illegal under FULL cudagraph, and absent
        for mamba/KDA state and indexer caches.

        A READ still in flight when the wait gives up fails the step in both
        modes: RDMA may still write into its blocks, so the forward must not
        consume them. If every READ is terminal, the failed requests are
        reported to the scheduler once _pop_done_transfers sees them, except
        when request-level recovery would free blocks that a failed transfer
        may still write into (see _failed_reads_are_quiet).
        """
        statuses = self._reads_issued_this_step
        self._reads_issued_this_step = []
        if not statuses:
            return
        try:
            self.moriio_wrapper.waiting_for_transfer_complete(statuses, fail_fast=False)
        except TransferError:
            in_flight = sum(not (s.Succeeded() or s.Failed()) for s in statuses)
            if in_flight:
                logger.exception(
                    "MoRIIO READ barrier failed with %d/%d reads still in "
                    "flight; failing the step.",
                    in_flight,
                    len(statuses),
                )
                raise
            if not (
                self._block_load_errors_supported
                or self._failed_reads_are_quiet(statuses)
            ):
                logger.exception(
                    "MoRIIO READ failed before the forward; failing the step "
                    "because a failed transfer may still be writing into its "
                    "blocks (qp_per_transfer > 1, xGMI, or a failure while "
                    "posting)."
                )
                raise
            logger.exception(
                "MoRIIO reads did not complete before the forward; proceeding "
                "to transfer cleanup."
            )

    def _failed_reads_are_quiet(self, statuses: list[Any]) -> bool:
        """Whether failed READs whose statuses are all terminal have stopped
        writing, so request-level recovery may release their blocks.

        MoRI-IO reports a transfer failed at its first error completion. On a
        single QP, later work requests are flushed without DMA; with several QPs
        per transfer, the others may still be writing. A failure reported before
        completion (while posting, or an endpoint or port failure) leaves work
        requests posted before it free to keep writing. An xGMI failure never
        shows that the queued copies finished: MoRI-IO picks the transport per
        memory pair, and its xGMI messages start with "XGMI:".
        """
        return self._qp_per_transfer == 1 and not any(
            message.startswith("XGMI:")
            or any(marker in message for marker in _MORI_PRE_COMPLETION_FAILURES)
            for message in (s.Message() or "" for s in statuses if s.Failed())
        )

    @property
    def _qp_per_transfer(self) -> int:
        """QPs per transfer as MoRI-IO runs them: MORI_IO_QP_PER_TRANSFER, when
        it parses as a positive integer, overrides the configured value."""
        raw = os.environ.get("MORI_IO_QP_PER_TRANSFER", "")
        if re.fullmatch(r"\s*[+-]?\d+", raw, flags=re.ASCII) and int(raw) > 0:
            return int(raw)
        return self.moriio_config.qp_per_transfer

    @property
    def _block_load_errors_supported(self) -> bool:
        """Whether the scheduler can recover a read failure from block IDs.

        Block IDs are only unique within a KV cache group, and a partially
        valid recurrent state cannot be resumed.
        """
        return self._single_kv_cache_group and not self._has_mamba

    def _record_failed_recv(
        self, req_id: ReqId, dst_block_ids: Collection[int] | None = None
    ) -> None:
        """Hand a failed read to scheduler recovery.

        Block-level recovery needs one KV cache group and no recurrent state;
        otherwise the scheduler recovers the whole request.

        Block-level destinations, by default those of the request's posted
        reads, that skipped zeroing are also returned through
        `build_connector_worker_meta`, for the scheduler to zero them before
        they are reused.
        """
        if not self._block_load_errors_supported:
            self._failed_sync_recving.add(req_id)
            return
        dst = (
            self._recving_local_blocks.get(req_id, ())
            if dst_block_ids is None
            else dst_block_ids
        )
        self._invalid_block_ids.update(dst)
        self._failed_read_block_ids_to_zero.update(
            self._unzeroed_read_block_ids.intersection(dst)
        )

    def get_block_ids_with_load_errors(self) -> set[int]:
        """Drain the blocks whose read failed, for the scheduler to recompute."""
        invalid, self._invalid_block_ids = self._invalid_block_ids, set()
        return invalid

    def build_connector_worker_meta(self) -> MoRIIOConnectorWorkerMetadata | None:
        allocated: set[TransferId] = set()
        if self._wait_for_decode_alloc:
            wrapper = self.moriio_wrapper
            with wrapper.lock:
                allocated = set(wrapper.new_allocated_transfer_ids or ())
                wrapper.new_allocated_transfer_ids = []
        renewed: set[TransferId] = set()
        written: set[TransferId] = set()
        if self.mode == MoRIIOMode.WRITE and not self.is_producer:
            renewed = self.moriio_wrapper.pop_heartbeat_transfer_ids()
            written, self._written_transfer_ids = self._written_transfer_ids, set()
        if not (self._failed_read_block_ids_to_zero or allocated or renewed or written):
            return None
        blocks_to_zero = self._failed_read_block_ids_to_zero
        self._failed_read_block_ids_to_zero = set()
        return MoRIIOConnectorWorkerMetadata(
            blocks_to_zero, allocated, renewed, written
        )

    def _send_write_heartbeats(self, metadata: MoRIIOConnectorMetadata) -> None:
        """Renew this engine's WRITE transfers on their decodes: one message
        per decode endpoint every lease/6, and newly offered transfers at once.

        Sends never block and never raise: an unreachable decode loses them.
        """
        heartbeats, offers = self._write_heartbeats, self._write_heartbeat_offers
        for transfer_id, dp_rank, offer in self.moriio_wrapper.pop_heartbeat_offers():
            offers[transfer_id] = (dp_rank, offer)
            if len(offers) > _MAX_HEARTBEAT_OFFERS:
                offers.popitem(last=False)
        for transfer_id in metadata.heartbeat_stop:
            heartbeats.pop(transfer_id, None)
            offers.pop(transfer_id, None)
        for transfer_id, (hosts, dp_local) in metadata.heartbeat_start.items():
            heartbeats[transfer_id] = (hosts, dp_local, None)
        batches: dict[str, tuple[float, list[TransferId]]] = {}
        new: dict[str, list[TransferId]] = defaultdict(list)
        for transfer_id, (hosts, dp_local, target) in heartbeats.items():
            if target is None:
                if (offered := offers.pop(transfer_id, None)) is None:
                    continue
                dp_rank, (port, lease) = offered
                pod = pod_index(dp_rank, dp_local)
                host = hosts[pod] if 0 <= pod < len(hosts) else hosts[0]
                target = (make_zmq_path("tcp", host, port), lease / 6)
                heartbeats[transfer_id] = (hosts, dp_local, target)
                new[target[0]].append(transfer_id)
            batches.setdefault(target[0], (target[1], []))[1].append(transfer_id)
        for path in self._write_heartbeat_socks.keys() - batches.keys():
            self._write_heartbeat_socks.pop(path).close(linger=0)
            self._write_heartbeat_due.pop(path, None)
        now = time.monotonic()
        for path, (interval, transfer_ids) in batches.items():
            if now >= self._write_heartbeat_due.get(path, 0.0):
                self._write_heartbeat_due[path] = now + interval
            elif path in new:
                transfer_ids = new[path]
            else:
                continue
            sock = self._write_heartbeat_socks.get(path)
            try:
                if sock is None:
                    # Bounded queue, set before connecting.
                    sock = zmq.Context.instance().socket(zmq.DEALER)
                    sock.setsockopt(zmq.SNDHWM, 8)
                    sock.setsockopt(zmq.LINGER, 0)
                    sock.connect(path)
                    self._write_heartbeat_socks[path] = sock
                for i in range(0, len(transfer_ids), _MAX_HEARTBEAT_IDS_PER_MESSAGE):
                    batch = transfer_ids[i : i + _MAX_HEARTBEAT_IDS_PER_MESSAGE]
                    msg = {"type": "heartbeat", "transfer_ids": batch}
                    sock.send(msgpack.dumps(msg), zmq.NOBLOCK)
            except zmq.Again:
                pass
            except zmq.ZMQError as e:
                if path not in self._write_heartbeat_socks:
                    if sock is not None:
                        sock.close(linger=0)
                    self._write_heartbeat_due.pop(path, None)
                logger.warning("MoRI-IO WRITE: heartbeat to %s failed: %s", path, e)

    def save_kv_layer(
        self,
        metadata: MoRIIOConnectorMetadata,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: "AttentionMetadata | None",
        **kwargs,
    ):
        if not self.is_producer:
            return
        if self.mode == MoRIIOMode.READ:
            return
        if layer_name not in self._transfer_layer_names:
            return
        remote_engine_id = None

        for req_id, meta in metadata.reqs_to_save.items():
            if meta.transfer_state is not None:
                if meta.transfer_state.cancelled:
                    continue
            elif supports_zero_submit_abort(
                self.world_size, meta.tp_size, self.pp_size
            ) and not self._writer.bind_transfer(meta):
                continue
            # we only need to check if dp0 in rank
            remote_engine_id = (
                str(meta.remote_host) + ":" + str(meta.remote_handshake_port)
            )

            meta.remote_engine_id = remote_engine_id

            write_targets = self._write_tp_mapping(int(meta.tp_size)).target_tp_ranks
            is_fanout = len(write_targets) > 1
            dp0_remote_engine_id = self.get_engine_name_with_dp(remote_engine_id, 0)
            if not write_targets:
                # Another producer rank writes everything this one holds: no
                # session is needed, and waiting for a handshake that never
                # starts would stall this rank, and its TP peers, every layer.
                self.write_ready_flags[remote_engine_id] = True
            # A failed target handshake must be retried, so check every target
            # session rather than write_ready_flags, which is set either way.
            handshake_ready = (
                all(
                    self.get_engine_name_with_dp_tp(remote_engine_id, 0, tp_rank)
                    in self._remote_agents
                    for tp_rank in write_targets
                )
                if is_fanout
                else not write_targets or dp0_remote_engine_id in self._remote_agents
            )
            # A request whose handshake failed is not retried; its writes
            # reach the decode ranks that are connected or fail the request.
            if not handshake_ready and self._writer.may_handshake(meta.transfer_id):
                # Initiate handshake with remote engine to exchange metadata.
                with self._handshake_lock:
                    if remote_engine_id not in self._remote_agents:
                        self._background_moriio_handshake(
                            req_id, remote_engine_id, meta
                        )

                        continue
            self._write_blocks_for_req(req_id, meta, layer_name, kv_layer)

        if remote_engine_id is None:
            return
        _deadline = time.monotonic() + self.moriio_config.transfer_timeout
        while True:
            if (
                self._ready_requests.empty()
                and remote_engine_id not in self.write_ready_flags
            ):
                if time.monotonic() > _deadline:
                    logger.warning(
                        "Timed out waiting for write_ready_flags[%s]; "
                        "adjust with kv_connector_extra_config.transfer_timeout",
                        remote_engine_id,
                    )
                    break
                time.sleep(0.001)
                continue
            elif not self._ready_requests.empty() and (
                remote_engine_id in self.write_ready_flags
            ):
                self._write_blocks_for_req(
                    *self._ready_requests.get_nowait(), layer_name, kv_layer
                )
                break
            else:
                break

    def get_engine_name_with_dp(self, engine_name, dp_rank):
        return f"{engine_name}_dp{dp_rank}"

    def get_engine_name_with_dp_tp(self, engine_name, dp_rank, tp_rank):
        # Per-(dp, tp) session key. The flexible mirror read keys sessions per
        # (dp, tp) so one decode worker can hold a session to EACH prefill TP
        # rank and spread reads across them; other configs keep the DP-only key.
        return f"{engine_name}_dp{dp_rank}_tp{tp_rank}"

    def _eager_handshake_all_dp_ranks(
        self, metadata: MoRIIOConnectorMetadata
    ) -> set[EngineId]:
        """Handshake EVERY remote prefill DP rank BEFORE the decode forward pass,
        identically across all local TP workers.

        Why this exists (the deadlock it prevents): with heterogeneous DP prefill
        a decode TP worker reads KV from whichever prefill DP rank owns the
        request, so across requests every worker must reach several prefill DP
        ranks. The decode forward issues per-layer TP collectives (e.g. an
        all-gather) that all local TP workers must enter together. If the
        handshakes are left to fire lazily on the read path, the workers diverge:
        a worker whose target rank is already cached races ahead into the forward
        collective while a peer is still blocked in a handshake recv(). The first
        worker then waits inside the collective for the stuck peer -> 600s NCCL
        timeout / hang. This was observed directly with mixed TP<->DP configs.

        Fix: complete ALL prefill-DP-rank handshakes for every referenced remote
        engine HERE, before any read enters the forward, so no worker is still
        handshaking once its peers reach a collective. Fires ONCE per remote
        engine (first contact), gated by _eager_handshaked_engines. The engine
        set comes from scheduler-built metadata (identical on every TP worker),
        so all workers run the same handshakes in the same order and reach the
        all-reduce barrier below together.

        Failure handling: handshake exceptions are caught, never raised before
        the collective (raising early would hang the peers still waiting for it).
        Every worker reaches the all-reduce(MIN) vote, so every worker agrees on
        which engines failed, including those that only refused the peer's
        layout. A failed engine is returned rather than raised so only its
        requests fail. It is not handshaked again on the next step that
        references it, then on twice as many after each further failure: a
        handshake that times out stalls the whole batch. Releases carry no blocks
        and need no handshake, so they are left out.

        Returns:
            Remote engines whose handshake failed on at least one TP worker.

        """
        import torch.distributed as dist

        # Distinct remote engines referenced this step, in metadata (==
        # scheduler) order so every TP worker iterates engines identically.
        engines: dict[str, ReqMeta] = {}
        failed: set[EngineId] = set()
        for _req_id, meta in metadata.reqs_to_recv.items():
            if not any(meta.local_block_ids):
                continue
            remote_engine_id = (
                str(meta.remote_host) + ":" + str(meta.remote_handshake_port)
            )
            engines.setdefault(remote_engine_id, meta)

        for remote_engine_id, meta in engines.items():
            if remote_engine_id in self._eager_handshaked_engines:
                continue
            left, next_cooldown = self._handshake_cooldowns.get(
                remote_engine_id, (0, MoRIIOConstants.HANDSHAKE_FAILURE_COOLDOWN)
            )
            if left > 0:
                self._handshake_cooldowns[remote_engine_id] = (left - 1, next_cooldown)
                failed.add(remote_engine_id)
                continue

            remote_dp_size = int(meta.remote_dp_size)
            port = int(meta.remote_handshake_port)
            tp_size = int(meta.tp_size)

            # Flexible mirror (TP prefill + MLA, world_size==1 decode): the read
            # round-robins over prefill TP ranks, so pre-warm a session to EVERY
            # (dp, tp) rank. Other configs pre-warm per DP rank (tp resolved by
            # the fixed local-rank mapping) -- byte-identical to before. The
            # mirror's decode is DP+EP, whose forward all-to-all is the collective
            # that the eager barrier keeps everyone in step for.
            flexible = (
                self._spreads_replicated_reads()
                and self.world_size == 1
                and self.use_mla
                and remote_dp_size == 1
                and tp_size > 1
            )
            # (engine_id, dp_rank, tp_rank_or_None); tp_rank is None on the legacy
            # path so _moriio_handshake falls back to its _remote_tp_rank mapping.
            targets: list[tuple[Any, int, int | None]]
            if flexible:
                targets = [
                    (self.get_engine_name_with_dp_tp(remote_engine_id, dp, tp), dp, tp)
                    for dp in range(remote_dp_size)
                    for tp in range(max(1, tp_size))
                ]
            else:
                targets = [
                    (self.get_engine_name_with_dp(remote_engine_id, dp), dp, None)
                    for dp in range(remote_dp_size)
                ]

            # Submit handshakes for every not-yet-known target UNDER the lock; do
            # NOT hold it across the join or the collective (a stalled recv must
            # not block another thread's lock acquisition). Gate on BOTH
            # _remote_agents AND layer metadata: a rank with an agent entry but no
            # layer metadata is half-handshaked and would KeyError at read time.
            futures: list[tuple[str, Future[set[str]]]] = []
            with self._handshake_lock:
                for eid, cur_dp_rank, cur_tp_rank in targets:
                    if (
                        eid in self._remote_agents
                        and eid in self.layer_name_to_remote_kv_cache_metadata
                    ):
                        continue
                    fut = self._handshake_initiation_executor.submit(
                        self._moriio_handshake,
                        meta.remote_host,
                        port,
                        tp_size,
                        eid,
                        cur_dp_rank,
                        cur_tp_rank,
                    )
                    futures.append((eid, fut))

            # Join outside the lock. Bounded handshake errors are recorded here
            # and reported after the all-reduce.
            all_ok = True
            refused = True
            results: dict[str, set[str]] = {}
            for eid, fut in futures:
                try:
                    results[eid] = fut.result()
                except Exception as e:
                    logger.exception("Eager MoRIIO handshake failed for %s", eid)
                    all_ok = False
                    refused = refused and isinstance(e, HandshakeRefusedError)

            with self._handshake_lock:
                for eid, agents in results.items():
                    self._remote_agents[eid] = agents

            logger.info(
                "Eager MoRIIO handshake: engine=%s dp_size=%d new_ranks=%d "
                "ok=%s tp_rank=%d",
                remote_engine_id,
                remote_dp_size,
                len(futures),
                all_ok,
                self.tp_rank,
            )
            # CPU all-reduce = TP-uniform success vote AND lockstep barrier: it
            # blocks until every TP worker arrives, gives them the same verdict,
            # and stays off the model compute stream.
            # 2: connected, 1: only refusals of the peer's layout, 0: failed.
            vote = torch.tensor(
                [2 if all_ok else int(refused)], device="cpu", dtype=torch.int32
            )
            dist.all_reduce(vote, group=self.tp_group.cpu_group, op=dist.ReduceOp.MIN)
            if int(vote.item()) < 2:
                self._handshake_cooldowns[remote_engine_id] = (
                    next_cooldown,
                    min(
                        2 * next_cooldown,
                        MoRIIOConstants.MAX_HANDSHAKE_FAILURE_COOLDOWN,
                    ),
                )
                failed.add(remote_engine_id)
                continue

            self._handshake_cooldowns.pop(remote_engine_id, None)
            self._eager_handshaked_engines.add(remote_engine_id)
        return failed

    def start_load_kv(self, metadata: MoRIIOConnectorMetadata):
        """Start loading by triggering non-blocking moriio_xfer.
        We check for these trnxs to complete in each step().
        """
        if (heartbeat := getattr(self, "_heartbeat", None)) is not None:
            heartbeat.check_health()
        self.transfer_id_to_request_id = metadata.transfer_id_to_request_id
        if self.is_producer:
            if self.mode == MoRIIOMode.WRITE:
                self._writer.ack_refused_transfers(
                    meta.transfer_id
                    for meta in (
                        *metadata.reqs_to_save.values(),
                        *metadata.reqs_to_abort.values(),
                    )
                )
                for request_id, meta in metadata.reqs_to_abort.items():
                    self._writer.abort_before_write(request_id, meta)
                if self._sends_write_heartbeats:
                    self._send_write_heartbeats(metadata)
            live_transfer_ids = set(self.transfer_id_to_request_id)
            self._consumer_notification_counts = {
                transfer_id: count
                for transfer_id, count in self._consumer_notification_counts.items()
                if transfer_id in live_transfer_ids
            }
            # A request that reuses a transfer id must not see its ack as a duplicate.
            self._completed_notification_owners = {
                transfer_id: req_id
                for transfer_id, req_id in self._completed_notification_owners.items()
                if self.transfer_id_to_request_id.get(transfer_id) == req_id
            }
            self._completed_consumer_notifications.intersection_update(
                self._completed_notification_owners
            )
            self.moriio_wrapper.async_wait_reqid()
            return
        if self.mode == MoRIIOMode.WRITE:
            return
        self._unzeroed_read_block_ids = metadata.unzeroed_read_block_ids

        # Handshake every referenced remote prefill rank up front, before any
        # read enters the forward pass. A lazy per-rank handshake on the read
        # path lets TP workers diverge into a forward collective while a peer is
        # still blocked handshaking -> NCCL hang (see below).
        failed_engines = self._eager_handshake_all_dp_ranks(metadata)

        if metadata.order_reads_after_compute_stream:
            # MoRI's reads are not ordered after work on the compute stream.
            with gpu_sync_allowed():
                torch.cuda.current_stream().synchronize()

        wait_handshake_readd_req = False
        remote_engine_id = None

        for req_id, meta in metadata.reqs_to_recv.items():
            remote_engine_id = (
                str(meta.remote_host) + ":" + str(meta.remote_handshake_port)
            )
            meta.remote_engine_id = remote_engine_id
            if not any(meta.local_block_ids):
                # A release only notifies prefill; it needs no handshake.
                self._read_blocks_for_req(req_id, meta)
                continue
            if remote_engine_id in failed_engines:
                self._fail_recv_without_read(req_id, meta)
                continue
            # The eager handshake above already covered every referenced engine
            # (and keys the mirror per (dp, tp), which the DP-only dp0 probe below
            # would miss). Only fall back to the lazy background handshake for an
            # engine it did not cover.
            dp0_remote_engine_id = self.get_engine_name_with_dp(remote_engine_id, 0)
            if (
                remote_engine_id not in self._eager_handshaked_engines
                and dp0_remote_engine_id not in self._remote_agents
            ):
                # Initiate handshake with remote engine to exchange metadata.
                with self._handshake_lock:
                    if remote_engine_id not in self._remote_agents:
                        self._background_moriio_handshake(
                            req_id, remote_engine_id, meta
                        )
                        wait_handshake_readd_req = True

                        continue

            # Handshake already completed, start the read xfer.
            self._read_blocks_for_req(req_id, meta)
        # Start transfers for requests whose handshakes have now finished.

        if remote_engine_id is None and not wait_handshake_readd_req:
            self._await_reads_issued_this_step()
            self._pop_done_transfers()
            return
        _deadline = time.monotonic() + self.moriio_config.transfer_timeout
        while True:
            if (
                self._ready_requests.empty()
                and remote_engine_id not in self.load_ready_flag
                and wait_handshake_readd_req
            ):
                if time.monotonic() > _deadline:
                    logger.warning(
                        "Timed out waiting for load_ready_flag[%s]; "
                        "adjust with kv_connector_extra_config.transfer_timeout",
                        remote_engine_id,
                    )
                    break
                time.sleep(0.001)
                continue
            elif (
                not self._ready_requests.empty()
                and remote_engine_id in self.load_ready_flag
            ):
                self._read_blocks_for_req(*self._ready_requests.get_nowait())
                break
            else:
                break

        self._await_reads_issued_this_step()
        self._pop_done_transfers()

    def wait_for_save(self, metadata: MoRIIOConnectorMetadata):
        if self.mode == MoRIIOMode.WRITE and self.is_producer:
            for layer_name, kv_layer in self.kv_caches.items():
                self.save_kv_layer(metadata, layer_name, kv_layer, None)
            self._writer.seal_pending_transfers()

    def _next_flex_tp_rank(self, remote_tp_size: int) -> int:
        """Deterministic round-robin over prefill tp0..N-1 for the flexible read.

        Round-robin (not random): exactly uniform and testable, with the same
        prefill-NIC balancing. Seeded from this decode rank's dp_rank so
        concurrent decode DP ranks are phase-staggered -- at a given read index
        distinct decode ranks target distinct prefill TP ranks.
        """
        rr = getattr(self, "_flex_tp_rr", None)
        if rr is None:
            rr = int(getattr(self, "dp_rank", 0) or 0)
        self._flex_tp_rr = rr + 1
        return rr % remote_tp_size

    def _spreads_replicated_reads(self) -> bool:
        """Whether the flexible mirror round-robins over prefill TP ranks.

        The round-robin spreads RDMA reads over the prefill NICs. xGMI uses
        none, and MoRI cannot open an xGMI session to a peer GPU whose device
        index this process does not see, so xGMI reads the fixed source.
        """
        return self.moriio_config.backend != "xgmi"

    def _resolve_read_source(self, meta: ReqMeta) -> tuple[int, bool]:
        """Resolve (chosen_tp, flexible) for reading this request's KV.

        Flexible mirror (decode world_size==1 + MLA + pure-TP prefill): MLA
        replicates the latent KV across the prefill TP ranks, so any is a valid
        source; round-robin across them to spread RDMA/NIC load. Otherwise the
        source TP rank is fixed by the local-rank mapping (_remote_tp_rank) --
        forward DP8EP->TP8 -> tp0; symmetric TP -> tp_rank -- byte-identical to
        prior behaviour. chosen_tp is the single value threaded into the (dp, tp)
        session key, the handshake dial and the notify port, so all three address
        the SAME prefill rank (drift -> read one rank but notify another -> the
        read rank's prefill buffer is never freed).
        """
        remote_tp_size = int(meta.tp_size)
        flexible = (
            self._spreads_replicated_reads()
            and self.world_size == 1
            and self.use_mla
            and int(meta.remote_dp_size) == 1
            and remote_tp_size > 1
        )
        if flexible:
            chosen_tp = self._next_flex_tp_rank(remote_tp_size)
        else:
            chosen_tp = self._remote_tp_rank(remote_tp_size)
        return chosen_tp, flexible

    def _read_blocks_for_req(self, req_id: str, meta: ReqMeta):
        logger.debug(
            "Remote agent %s available, calling _read_blocks for req %s",
            meta.remote_engine_id,
            req_id,
        )
        chosen_tp, flexible = self._resolve_read_source(meta)
        self._read_blocks(
            request_id=req_id,
            transfer_id=meta.transfer_id,
            dst_engine_id=meta.remote_engine_id,
            local_block_ids=meta.local_block_ids,
            remote_block_ids=meta.remote_block_ids,
            remote_host=meta.remote_host,
            remote_notify_port=meta.remote_notify_port,
            remote_tp_size=meta.tp_size,
            remote_dp_rank=meta.remote_dp_rank,
            chosen_tp=chosen_tp,
            flexible=flexible,
        )

    def _layer_total_num_kv_heads(self, layer_name: str | None = None) -> int:
        """KV heads of a layer across all TP ranks.

        Layers may differ from the model-wide count, which is their maximum:
        Gemma4's sliding and full attention layers, or a draft model's layers.
        Without a layer: the model-wide count.
        """
        if layer_name is None:
            return self.model_config.get_total_num_kv_heads()
        spec = cast(AttentionSpec, self.layer_to_spec[layer_name])
        if spec.num_kv_heads > 1 or self.world_size == 1:
            return spec.num_kv_heads * self.world_size
        # With one head per rank, up to world_size ranks share each head, so the
        # spec cannot tell the count: take it from the config of the model the
        # layer belongs to.
        model_config = self.model_config
        is_draft = self._is_draft_layer(layer_name)
        if is_draft:
            spec_config = self.vllm_config.speculative_config
            assert spec_config is not None and spec_config.draft_model_config
            model_config = spec_config.draft_model_config
        arch = model_config.model_arch_config
        total = model_config.get_total_num_kv_heads()
        if arch.per_layer_overrides is not None:
            layer_idx = extract_layer_index(layer_name)
            if is_draft:
                # Drafters may number their layers after the target's (EAGLE).
                assert self._draft_layer_start is not None
                layer_idx -= self._draft_layer_start
            total = arch[layer_idx].total_num_kv_heads
        return min(total, self.world_size)

    def _is_draft_layer(self, layer_name: str) -> bool:
        layer = self.vllm_config.compilation_config.static_forward_context.get(
            layer_name
        )
        return bool(getattr(layer, "is_draft_layer", False))

    @functools.cached_property
    def _draft_layer_start(self) -> int | None:
        """Index of the first draft model layer with its own KV cache."""
        indices = [
            extract_layer_index(name)
            for name in self.layer_to_spec
            if self._is_draft_layer(name)
        ]
        return min(indices, default=None)

    @functools.cached_property
    def _widest_gqa_layer_in_mla(self) -> tuple[str, int] | None:
        """The GQA KV cache layer with the most KV heads in an MLA model (e.g.
        a DSpark drafter's), and that count."""
        if not self.use_mla:
            return None
        return max(
            (
                (name, self._layer_total_num_kv_heads(name))
                for name in self._transfer_layer_names
                if not self._is_mamba_layer(name)
                and not self._is_tp_replicated_layer(name)
            ),
            key=lambda layer: layer[1],
            default=None,
        )

    def _write_tp_mapping(
        self, remote_tp_size: int | None, layer_name: str | None = None
    ) -> MoRIIOWriteTPMapping:
        """Decode ranks this prefill rank writes, and what each receives."""
        # A cache identical on every TP rank (an MLA latent, or a cache with
        # one TP shard such as MiniMax-M3's indexer keys or a sparse indexer's
        # tail ring) is copied whole rather than sliced by head.
        # Per layer when known: an MLA model's drafter can have GQA layers
        # (Kimi-K3.1's DSpark), whose heads split over TP like any GQA cache.
        is_mla = (
            self.use_mla
            if layer_name is None
            else self._is_tp_replicated_layer(layer_name)
        )
        return compute_write_tp_mapping(
            self.tp_rank,
            self.world_size,
            remote_tp_size or self.world_size,
            1 if is_mla else self._layer_total_num_kv_heads(layer_name),
            is_mla,
            self._has_mamba,
        )

    def _validate_write_fan_in(self, peer_tp_size: int) -> None:
        """The MLA mapping has one producer per decode rank write. A GQA
        layer with more heads than decode ranks holds different heads on
        those producers, and the others' would be dropped."""
        if (
            not (self.is_producer and self.mode == MoRIIOMode.WRITE)
            or peer_tp_size >= self.world_size
        ):
            return
        name, num_heads = self._widest_gqa_layer_in_mla or ("", 0)
        if num_heads > peer_tp_size:
            raise ValueError(
                f"MoRIIO WRITE cannot fan in TP {self.world_size} -> "
                f"{peer_tp_size}: GQA layer {name} of an MLA model has "
                f"{num_heads} KV heads, more than the decode ranks"
            )

    def _write_blocks_for_req(self, req_id: ReqId, meta: ReqMeta, layer_name, kv_layer):
        if meta.transfer_state is not None and meta.transfer_state.cancelled:
            return
        # Raises before any write is queued for a TP pair the mapping rejects.
        tp_mapping = self._write_tp_mapping(int(meta.tp_size))
        # Compute per-request values to pass through the task (no shared state).
        # This avoids race conditions when concurrent requests target different
        # decode pods - each WriteTask carries its own routing info.
        hosts = (
            list(meta.multi_pod_hosts) if meta.multi_pod_hosts else [meta.remote_host]
        )
        dp_local = (
            int(meta.remote_dp_size_local)
            if meta.remote_dp_size_local
            else int(meta.remote_dp_size)
        )
        self.schedule_write_blocks(
            request_id=req_id,
            transfer_id=meta.transfer_id,
            dst_engine_id=meta.remote_engine_id,
            local_block_ids=meta.local_block_ids,
            remote_block_ids=meta.remote_block_ids,
            layer_name=layer_name,
            kv_layer=kv_layer,
            remote_notify_port=meta.remote_notify_port,
            remote_ip=meta.remote_host,
            multi_pod_hosts=hosts,
            remote_dp_size_local=dp_local,
            remote_dp_size=int(meta.remote_dp_size),
            remote_tp_size=int(meta.tp_size),
            tp_mapping=tp_mapping,
            transfer_state=meta.transfer_state,
        )

    def merge_contiguous_blocks(
        self,
        offsets_local: list[int],
        offsets_remote: list[int],
        sizes: list[int],
        assume_sorted: bool = False,
    ) -> tuple[list[int], list[int], list[int]]:
        n = len(offsets_local)
        if n == 0:
            return [], [], []
        if not (n == len(offsets_remote) == len(sizes)):
            raise ValueError("Input list lengths mismatch")
        local_arr = np.fromiter(offsets_local, dtype=np.int64, count=n)
        remote_arr = np.fromiter(offsets_remote, dtype=np.int64, count=n)
        sizes_arr = np.fromiter(sizes, dtype=np.int64, count=n)

        if assume_sorted:
            local_sorted = local_arr
            remote_sorted = remote_arr
            sizes_sorted = sizes_arr
        else:
            if np.all(local_arr[:-1] <= local_arr[1:]):
                local_sorted = local_arr
                remote_sorted = remote_arr
                sizes_sorted = sizes_arr
            else:
                sort_idx = np.argsort(local_arr, kind="stable")
                local_sorted = local_arr[sort_idx]
                remote_sorted = remote_arr[sort_idx]
                sizes_sorted = sizes_arr[sort_idx]

        if n == 1:
            return (
                [int(local_sorted[0])],
                [int(remote_sorted[0])],
                [int(sizes_sorted[0])],
            )

        diff_local = local_sorted[1:] - local_sorted[:-1]
        diff_remote = remote_sorted[1:] - remote_sorted[:-1]
        prev_size = sizes_sorted[:-1]

        contiguous = (diff_local == prev_size) & (diff_remote == prev_size)

        if not contiguous.any():
            return local_sorted.tolist(), remote_sorted.tolist(), sizes_sorted.tolist()

        if contiguous.all():
            total_size = int(sizes_sorted.sum())
            return [int(local_sorted[0])], [int(remote_sorted[0])], [total_size]

        break_positions = np.flatnonzero(~contiguous) + 1
        segment_starts = np.concatenate(([0], break_positions))
        segment_ends = np.concatenate((break_positions, [n]))

        seg_count = len(segment_starts)
        merged_local = [0] * seg_count
        merged_remote = [0] * seg_count
        merged_sizes = [0] * seg_count

        for si in range(seg_count):
            s = segment_starts[si]
            e = segment_ends[si]
            merged_local[si] = int(local_sorted[s])
            merged_remote[si] = int(remote_sorted[s])

            merged_sizes[si] = int(
                local_sorted[e - 1] + sizes_sorted[e - 1] - local_sorted[s]
            )

        return merged_local, merged_remote, merged_sizes

    def _compute_block_transfer_offsets(
        self,
        layer_name: str,
        local_block_ids: list[int],
        remote_block_ids: list[int],
        remote_moriio_meta: MoRIIOAgentMetadata,
        remote_tp_size: int | None = None,
        remote_engine_id: EngineId | None = None,
    ) -> tuple[list[int], list[int], list[int]]:
        """Compute transfer offsets for block data.

        Args:
            layer_name: Name of the layer to transfer
            local_block_ids: IDs of local blocks
            remote_block_ids: IDs of remote blocks
            remote_moriio_meta: Metadata of the remote MoRIIO agent
            remote_tp_size: Tensor parallel size of the remote engine. Falls
                back to the locally recorded value when None.
            remote_engine_id: Id of the remote engine the blocks live on.

        Returns:
            Tuple of (local_offsets, remote_offsets, transfer_sizes)

        """
        validate_moriio_heterogeneous_tp_kv_heads(
            local_tp_size=self.world_size,
            remote_tp_size=(
                remote_tp_size
                if remote_tp_size and remote_tp_size > 0
                else self.world_size
            ),
            total_num_kv_heads=self._layer_total_num_kv_heads(layer_name),
            is_mla=self._is_tp_replicated_layer(layer_name),
        )
        local, remote, sizes = compute_block_transfer_offsets(
            layer_name=layer_name,
            kv_cache=self.kv_caches[layer_name],
            layer_to_spec=self.layer_to_spec,
            local_block_ids=local_block_ids,
            remote_block_ids=remote_block_ids,
            remote_num_blocks=remote_moriio_meta.num_blocks,
            merge_fn=lambda local, remote, sizes: self.merge_contiguous_blocks(
                local, remote, sizes, assume_sorted=False
            ),
            remote_block_stride_bytes=self._peer_block_stride(
                layer_name, remote_moriio_meta
            ),
        )
        return self._apply_layer_mr_offsets(
            layer_name, (local, remote, sizes), remote_moriio_meta, remote_engine_id
        )

    def _validate_peer_strides(self, metadata: MoRIIOAgentMetadata) -> None:
        """A pipeline stage under a block-outermost layout addresses the
        peer's blocks and state slots by the strides the peer advertises."""
        if not self._block_stride_differs_from_peer:
            return
        missing = sorted(
            (self._transfer_layer_names & self.attention_block_strides.keys())
            - metadata.attention_block_strides.keys()
            | (self._transfer_layer_names & self.mamba_state_layouts.keys())
            - metadata.mamba_state_layouts.keys()
        )
        if missing:
            raise ValueError(
                "MoRIIOConnector with pipeline_parallel_size > 1 and a "
                "block-outermost KV cache layout needs the peer's strides of "
                f"layers {missing}; the peer runs an older vLLM"
            )

    def _peer_block_stride(
        self, layer_name: str, remote_moriio_meta: MoRIIOAgentMetadata
    ) -> int | None:
        """The peer's block stride of `layer_name` in bytes, None if it is
        not advertised (an older peer, whose stride must then equal ours)."""
        stride = remote_moriio_meta.attention_block_strides.get(layer_name)
        if stride is None and self._block_stride_differs_from_peer:
            raise MoRIIOError(
                "MoRIIOConnector with pipeline_parallel_size > 1 and a "
                "block-outermost KV cache layout needs the peer's block stride "
                f"of layer {layer_name}; the peer runs an older vLLM"
            )
        return stride

    def _compute_dcp_run_offsets(
        self,
        layer_name: str,
        runs: DCPWriteRuns,
        run_tokens: int,
        remote_moriio_meta: MoRIIOAgentMetadata,
        remote_engine_id: EngineId | None = None,
    ) -> tuple[list[int], list[int], list[int]]:
        """Offsets writing runs of `run_tokens` tokens into the blocks of
        one consumer DCP rank."""
        offsets = compute_token_run_offsets(
            layer_name,
            self.kv_caches[layer_name],
            self.layer_to_spec,
            runs,
            run_tokens,
            remote_moriio_meta.num_blocks,
            self._mla_latent_size,
            merge_fn=lambda local, remote, sizes: self.merge_contiguous_blocks(
                local, remote, sizes, assume_sorted=False
            ),
            remote_block_stride_bytes=self._peer_block_stride(
                layer_name, remote_moriio_meta
            ),
        )
        return self._apply_layer_mr_offsets(
            layer_name, offsets, remote_moriio_meta, remote_engine_id
        )

    def _peer_shards_layer(
        self, layer_name: str, remote_moriio_meta: MoRIIOAgentMetadata
    ) -> bool:
        """Whether the peer shards `layer_name` over DCP. A DCP=1 worker
        cannot tell from its own spec: a decode draft that runs without DCP
        under a DCP target keeps its cache replicated."""
        return (
            self.layer_to_spec[layer_name].dcp_sharded
            and layer_name not in remote_moriio_meta.dcp_replicated_layers
        )

    def _whole_block_dcp_layer(
        self,
        interleave_size: int | None,
        remote_moriio_meta: MoRIIOAgentMetadata,
    ) -> str | None:
        """A DCP-sharded layer that cannot be written in runs of
        `interleave_size` tokens, only in whole blocks."""
        if (
            not interleave_size
            or interleave_size >= self.block_size
            or self.block_size % interleave_size
        ):
            return None
        return next(
            (
                layer_name
                for layer_name, kv_cache in self.kv_caches.items()
                if self._peer_shards_layer(layer_name, remote_moriio_meta)
                and get_token_run_table(
                    layer_name,
                    kv_cache,
                    self.layer_to_spec,
                    interleave_size,
                    self._mla_latent_size,
                )
                is None
            ),
            None,
        )

    def _non_mla_dcp_layer(self, remote_moriio_meta: MoRIIOAgentMetadata) -> str | None:
        """A DCP-sharded layer that is not MLA. A draft model that the decode
        instance runs without DCP is unsharded there, so it is not one."""
        return next(
            (
                layer_name
                for layer_name in self.kv_caches
                if self._peer_shards_layer(layer_name, remote_moriio_meta)
                and not self._is_mla_cache_layer(layer_name)
            ),
            None,
        )

    @property
    def _mla_latent_size(self) -> int | None:
        return self.model_config.get_head_size() if self.use_mla else None

    def _apply_layer_mr_offsets(
        self,
        layer_name: str,
        offsets: tuple[list[int], list[int], list[int]],
        remote_moriio_meta: MoRIIOAgentMetadata,
        remote_engine_id: EngineId | None,
    ) -> tuple[list[int], list[int], list[int]]:
        local, remote, sizes = offsets
        if self.kv_layer_mr_offset:
            local_off = self.kv_layer_mr_offset[layer_name]
            remote_off = self._remote_layer_mr_offset(
                layer_name, remote_moriio_meta, remote_engine_id
            )
            local = [x + local_off for x in local]
            remote = [x + remote_off for x in remote]
        return local, remote, sizes

    def _check_peer_block_size(
        self, layer_name: str, remote_moriio_meta: MoRIIOAgentMetadata
    ) -> None:
        """Blocks are copied as units, so both sides must hold as many tokens."""
        remote = remote_moriio_meta.attention_block_sizes.get(layer_name)
        local = self.attention_block_sizes.get(layer_name)
        if remote is not None and local is not None and remote != local:
            raise MoRIIOError(
                f"Layer {layer_name} holds {local} tokens per block here and "
                f"{remote} on the peer. Hybrid models size attention blocks to "
                "the per-rank recurrent state, so MLA models with different "
                "prefill and decode TP sizes get different block sizes; pass the "
                "same --block-size to both instances"
            )

    def _block_copy_matches_peer(
        self, layer_name: str, remote_moriio_meta: MoRIIOAgentMetadata
    ) -> bool:
        """A raw block copy puts every head and token where the peer reads it.

        Prefill and decode can order heads and tokens differently (different
        attention backends), and some layouts do not keep a block contiguous;
        those need the head-slice path even when all heads are moved.
        """
        local = self.kv_head_layouts.get(layer_name)
        remote_wire = remote_moriio_meta.kv_head_layouts.get(layer_name)
        if local is None or remote_wire is None:
            # MLA latents, or a peer that does not advertise layouts.
            return True
        return local.is_dense and HeadLayout.from_wire(remote_wire) == local

    def _compute_read_attention_offsets(
        self,
        layer_name: str,
        local_block_ids: list[int],
        remote_block_ids: list[int],
        remote_moriio_meta: MoRIIOAgentMetadata,
        remote_tp_size: int,
        remote_engine_id: EngineId,
    ) -> tuple[list[int], list[int], list[int]]:
        """(local, remote, sizes) reading this rank's whole shard of a layer.

        A raw block copy only lands right when both sides lay out heads and
        tokens the same way; otherwise every head is moved one by one.
        """
        if self._block_copy_matches_peer(layer_name, remote_moriio_meta):
            return self._compute_block_transfer_offsets(
                layer_name,
                local_block_ids,
                remote_block_ids,
                remote_moriio_meta,
                remote_tp_size=remote_tp_size,
                remote_engine_id=remote_engine_id,
            )
        local_layout = self.kv_head_layouts[layer_name]
        remote_layout = HeadLayout.from_wire(
            remote_moriio_meta.kv_head_layouts[layer_name]
        )
        if remote_layout.num_heads != local_layout.num_heads:
            raise MoRIIOError(
                f"Layer {layer_name} holds {local_layout.num_heads} KV heads per "
                f"rank here and {remote_layout.num_heads} on the peer"
            )
        validate_transfer_block_ids(
            local_block_ids,
            remote_block_ids,
            self.num_blocks,
            remote_moriio_meta.num_blocks,
        )
        # The prefill side is the source: compute its offsets as local and swap.
        source_offsets, local_offsets, sizes = compute_head_slice_offsets(
            remote_layout,
            local_layout,
            list(remote_block_ids[: len(local_block_ids)]),
            list(local_block_ids),
            0,
            0,
            local_layout.num_heads,
            merge_fn=lambda src, dst, sizes: self.merge_contiguous_blocks(
                src, dst, sizes, assume_sorted=False
            ),
        )
        return self._apply_layer_mr_offsets(
            layer_name,
            (local_offsets, source_offsets, sizes),
            remote_moriio_meta,
            remote_engine_id,
        )

    def _compute_head_slice_transfer_offsets(
        self,
        layer_name: str,
        local_block_ids: list[int],
        remote_block_ids: list[int],
        remote_moriio_meta: MoRIIOAgentMetadata,
        target: WriteTarget,
        remote_engine_id: EngineId | None = None,
    ) -> tuple[list[int], list[int], list[int]]:
        """Offsets writing `target`'s KV heads of a block into the peer."""
        remote_wire = remote_moriio_meta.kv_head_layouts.get(layer_name)
        local_layout = self.kv_head_layouts.get(layer_name)
        if remote_wire is None or local_layout is None:
            raise MoRIIOError(
                f"Heterogeneous-TP WRITE of layer {layer_name} needs a KV head "
                "layout on both sides; the cache layout of this layer cannot "
                "be sliced by head, or the peer runs an older vLLM"
            )
        # The mapping counts a replicated cache as one head: move all its slots.
        num_heads = (
            local_layout.num_heads
            if self._is_tp_replicated_layer(layer_name)
            else target.num_heads
        )
        offsets = compute_head_slice_offsets(
            local_layout,
            HeadLayout.from_wire(remote_wire),
            local_block_ids,
            remote_block_ids,
            target.local_head,
            target.remote_head,
            num_heads,
            merge_fn=lambda local, remote, sizes: self.merge_contiguous_blocks(
                local, remote, sizes, assume_sorted=False
            ),
            # A packed NVFP4 page's head slots are not per-head rows.
            nvfp4_split=get_nvfp4_page_split(self.layer_to_spec.get(layer_name)),
        )
        return self._apply_layer_mr_offsets(
            layer_name, offsets, remote_moriio_meta, remote_engine_id
        )

    def _compute_mamba_slice_offsets(
        self,
        layer_name: str,
        local_slots: list[int],
        remote_slots: list[int],
        remote_moriio_meta: MoRIIOAgentMetadata,
        target: WriteTarget,
    ) -> tuple[list[int], list[int], list[int], int]:
        """(local, remote, sizes, n_conv) writing `target`'s state slice."""
        remote_wire = remote_moriio_meta.mamba_state_layouts.get(layer_name)
        if remote_wire is None:
            raise MoRIIOError(
                f"Heterogeneous-TP WRITE of mamba layer {layer_name} needs the "
                "peer's state layout; the peer runs an older vLLM"
            )
        return compute_mamba_slice_offsets(
            self.mamba_state_layouts[layer_name],
            MambaStateLayout.from_wire(remote_wire),
            local_slots,
            remote_slots,
            target.local_slice,
            target.local_slices,
            target.remote_slice,
            target.remote_slices,
        )

    def _region_session_indices(self, layer_name: str) -> list[int]:
        """Flat session indices for a layer's registered regions.

        Sessions are built one per region in registration order (see
        _get_built_session), so an attention layer maps to a single index and a
        KDA layer to two indices ([conv, ssm]). Built once and cached.
        """
        if self._region_session_index is None:
            mapping: dict[str, list[int]] = {}
            idx = 0
            for ln, metas in self.layer_name_to_local_kv_cache_metadata.items():
                mapping[ln] = list(range(idx, idx + len(metas)))
                idx += len(metas)
            self._region_session_index = mapping
        return self._region_session_index[layer_name]

    def _mamba_tp_ratio(self, remote_tp_size: int | None) -> int:
        """Validate the homogeneous-TP KDA contract."""
        remote = self.world_size if remote_tp_size is None else remote_tp_size
        if remote != self.world_size:
            raise NotImplementedError(
                "heterogeneous-TP mamba/KDA transfer is not supported yet "
                f"(local_tp={self.world_size}, remote_tp={remote}); use equal "
                "prefill/decode TP for hybrid models"
            )
        return 1

    def _mamba_blocks_for_layer(
        self,
        layer_name: str,
        block_groups: BlockIds,
    ) -> list[int]:
        payload_index = self._hybrid_payload_index_by_layer.get(layer_name)
        if payload_index is None or payload_index >= len(block_groups):
            raise MoRIIOError(
                f"KDA layer {layer_name} has no block group in the transfer payload"
            )
        return list(block_groups[payload_index])

    def _compute_mamba_transfer_offsets(
        self,
        layer_name: str,
        local_slots: list[int],
        remote_slots: list[int],
        remote_tp_size: int | None = None,
        remote_moriio_meta: MoRIIOAgentMetadata | None = None,
    ) -> tuple[list[int], list[int], list[int], int]:
        """Compute (local, remote, sizes, n_conv) for a KDA layer.

        Entries [:n_conv] address the conv region/session; entries [n_conv:]
        address the ssm region/session.
        """
        tp_ratio = self._mamba_tp_ratio(remote_tp_size)
        remote_wire = (
            None
            if remote_moriio_meta is None
            else remote_moriio_meta.mamba_state_layouts.get(layer_name)
        )
        if remote_wire is not None:
            local_layout = self.mamba_state_layouts[layer_name]
            remote_layout = MambaStateLayout.from_wire(remote_wire)
            if remote_layout != local_layout:
                # The peer's slots are strided differently: under a
                # block-outermost layout a slot is a whole block row, whose
                # size depends on the layers each side holds.
                return compute_mamba_slice_offsets(
                    local_layout, remote_layout, local_slots, remote_slots, 0, 1, 0, 1
                )
        elif self._block_stride_differs_from_peer:
            raise MoRIIOError(
                "MoRIIOConnector with pipeline_parallel_size > 1 and a "
                "block-outermost KV cache layout needs the peer's state layout "
                f"of layer {layer_name}"
            )
        assert self._conv_decomp is not None, "KDA decomposition not derived"
        conv, ssm = kda_conv_ssm(
            self.kv_caches[layer_name],
            cast(MambaSpec, self.layer_to_spec[layer_name]),
        )
        # Cache the slot-independent geometry per layer; only the per-request
        # slot bases vary, and heterogeneous TP is rejected above.
        template = self._mamba_offset_templates.get(layer_name)
        if template is None:
            template = build_mamba_offset_template(
                conv,
                ssm,
                self._conv_decomp,
                tp_ratio,
            )
            self._mamba_offset_templates[layer_name] = template
        local_offs, remote_offs, sizes = apply_mamba_offset_template(
            template, local_slots, remote_slots
        )
        n_conv = compute_mamba_conv_split_count(local_slots, self._conv_decomp)
        return local_offs, remote_offs, sizes, n_conv

    def _post_mamba_reads(
        self,
        layer_name: str,
        sessions: list,
        region_sessions: list[int],
        local_slots: list[int],
        remote_slots: list[int],
        remote_tp_size: int,
        request_id: str,
        deadline: float,
        remote_moriio_meta: MoRIIOAgentMetadata | None = None,
        remote_engine_id: EngineId | None = None,
    ) -> list:
        """Post one KDA layer's conv and ssm reads; return their statuses.

        The layer owns two registered regions, so the offset list is split at
        the conv/ssm boundary and each half goes to its own session. A half
        with nothing to move is skipped rather than posted empty.
        """
        local, remote, sizes, n_conv = self._compute_mamba_transfer_offsets(
            layer_name,
            local_slots,
            remote_slots,
            remote_tp_size=remote_tp_size,
            remote_moriio_meta=remote_moriio_meta,
        )
        statuses: list = []
        for region, (sess_idx, sl) in enumerate(
            (
                (region_sessions[0], slice(0, n_conv)),
                (region_sessions[1], slice(n_conv, None)),
            )
        ):
            region_sizes = sizes[sl]
            if not region_sizes:
                continue
            local_offsets, remote_offsets = self._mamba_region_mr_offsets(
                layer_name,
                region,
                local[sl],
                remote[sl],
                remote_moriio_meta,
                remote_engine_id,
            )
            statuses.append(
                self._post_read_with_backoff(
                    sessions[sess_idx],
                    region_sizes,
                    local_offsets,
                    remote_offsets,
                    request_id,
                    layer_name,
                    deadline,
                )
            )
        return statuses

    def _mamba_region_mr_offsets(
        self,
        layer_name: str,
        region: int,
        local: list[int],
        remote: list[int],
        remote_moriio_meta: MoRIIOAgentMetadata | None,
        remote_engine_id: EngineId | None,
    ) -> tuple[list[int], list[int]]:
        offsets = self.kv_region_mr_offsets.get(layer_name)
        if offsets is None:
            return local, remote
        if remote_moriio_meta is None or remote_engine_id is None:
            raise MoRIIOError("Packed KDA transfer requires peer MR metadata")
        remote_offset = self._remote_layer_mr_offset(
            layer_name, remote_moriio_meta, remote_engine_id, region
        )
        return (
            [x + offsets[region] for x in local],
            [x + remote_offset for x in remote],
        )

    def _post_read_with_backoff(
        self,
        session,
        sizes: list[int],
        local_offsets: list[int],
        remote_offsets: list[int],
        request_id: str,
        layer_name: str,
        deadline: float,
    ):
        """Post one RDMA READ, backing off on transient SQ-full rejection.

        read_remote_data posts synchronously, so a send-queue-full rejection is
        a Failed() status on return; a separate CQ-poll thread drains
        completions and frees SQ depth, so we back off and re-post until
        transfer_timeout, then store the failed status (get_finished notifies
        prefill and drops the request non-fatally).
        """
        _backoff = _SQ_FULL_BACKOFF_INITIAL_S
        while True:
            transfer_status = self.moriio_wrapper.read_remote_data(
                sizes, local_offsets, remote_offsets, session
            )
            if not self._is_sq_full_status(transfer_status):
                break
            if time.monotonic() > deadline:
                logger.warning(
                    "MoRIIO READ send queue stayed full past "
                    "transfer_timeout for req %s layer %s; storing failed "
                    "status (get_finished notifies prefill and drops the "
                    "request). Raise qp_per_transfer if frequent.",
                    request_id,
                    layer_name,
                )
                break
            time.sleep(_backoff)
            _backoff = min(_backoff * 2, _SQ_FULL_BACKOFF_MAX_S)
        return transfer_status

    @staticmethod
    def _is_sq_full_status(status) -> bool:
        """True if a MoRIIO transfer status is a transient RDMA send-queue-full
        rejection (retryable backpressure), not a terminal failure.

        read_remote_data posts the RDMA READ synchronously (the mori executor
        joins its worker before returning and marks the status on the calling
        thread), so a send-queue-full rejection is a Failed() status the moment
        the call returns. mori surfaces it as a generic ERR_RDMA_OP carrying
        "SQ full" in the message (no distinct code), so we match the message.
        Only meaningful once status.Failed() is True.
        """
        try:
            return bool(status.Failed()) and "SQ full" in (status.Message() or "")
        except Exception:
            return False

    def _read_blocks(
        self,
        local_block_ids: BlockIds,
        remote_block_ids: BlockIds,
        dst_engine_id: str,
        request_id: str,
        transfer_id: str,
        remote_host: str,
        remote_notify_port: int,
        remote_tp_size: int,
        remote_dp_rank: int = 0,
        chosen_tp: int | None = None,
        flexible: bool = False,
    ) -> None:
        if self.mode == MoRIIOMode.WRITE:
            return
        # 0 means the peer did not advertise its TP size: homogeneous TP.
        remote_tp_size = int(remote_tp_size) or self.world_size

        # Read from the prefill rank that actually computed this request's KV
        # (forwarded by the proxy). Hardcoding DP0 reads from a different rank's
        # memory registration; per-rank num_blocks differ, so high block ids can
        # overrun the wrong rank's region.
        #
        # eff_tp = the remote TP rank this read targets. The flexible mirror
        # reads from a round-robin-chosen prefill TP rank and keys the session
        # per (dp, tp); other configs use the fixed local-rank mapping (eff_tp ==
        # _remote_tp_rank), byte-identical to before. This key MUST match the one
        # the eager handshake stored the session under.
        eff_tp = (
            int(chosen_tp)
            if chosen_tp is not None
            else self._remote_tp_rank(remote_tp_size)
        )
        notify_ports = self._read_notify_ports(
            remote_notify_port, remote_tp_size, int(remote_dp_rank), eff_tp
        )
        if not any(local_block_ids):
            # A request aborted before decode allocation still carries the
            # producer's block table. There is no local destination or forward,
            # so release the producer blocks without building sessions or
            # posting RDMA reads.
            self._send_read_release(transfer_id, remote_host, notify_ports)
            return

        if self._has_mamba:
            num_attn = self._num_attn_transfer_groups
            expected_groups = num_attn + self._num_mamba_transfer_groups
            if (
                len(local_block_ids) != expected_groups
                or len(remote_block_ids) != expected_groups
            ):
                raise MoRIIOError(
                    "MoRIIO hybrid READ block group count mismatch: "
                    f"expected={expected_groups}, local={len(local_block_ids)}, "
                    f"remote={len(remote_block_ids)}"
                )
            local_attn = [b for group in local_block_ids[:num_attn] for b in group]
            remote_attn = [b for group in remote_block_ids[:num_attn] for b in group]
            self._mamba_tp_ratio(remote_tp_size)
        else:
            local_attn = remote_attn = []

        if flexible:
            remote_dp_engine_id = self.get_engine_name_with_dp_tp(
                dst_engine_id, int(remote_dp_rank), eff_tp
            )
        else:
            remote_dp_engine_id = self.get_engine_name_with_dp(
                dst_engine_id, int(remote_dp_rank)
            )
        sessions, remote_moriio_meta = self._get_built_session(remote_dp_engine_id)

        # SQ-full backpressure deadline, shared across this request's layers.
        _sq_deadline = time.monotonic() + self.moriio_config.transfer_timeout
        # TODO: apply multi-session batch-read when MoRIIO supports it.
        for layer_name in self.layer_name_to_local_kv_cache_metadata:
            region_sessions = self._region_session_indices(layer_name)
            statuses = []
            if self._is_mamba_layer(layer_name):
                local_mamba = self._mamba_blocks_for_layer(layer_name, local_block_ids)
                remote_mamba = self._mamba_blocks_for_layer(
                    layer_name, remote_block_ids
                )
                # KDA layer: pull conv (sub-projection offsets) and ssm at the
                # request's recurrent-state slot. Two regions -> two sessions.
                if not local_mamba or not remote_mamba:
                    if not local_attn and not remote_attn:
                        # Whole-request no-op (e.g. full prefix cache hit):
                        # nothing to transfer for any layer.
                        continue
                    # A KDA layer must have its recurrent-state slot in the
                    # block-id tuple; missing it (while attention blocks are
                    # present) means the mamba KV-cache group is absent -> bug.
                    raise MoRIIOError(
                        f"KDA layer {layer_name}: missing mamba recurrent-state "
                        f"block ids (local={local_mamba}, remote={remote_mamba}) "
                        f"with attention blocks present for request {request_id}; "
                        "the mamba KV-cache group is absent from the transfer "
                        "block-id tuple"
                    )
                statuses = self._post_mamba_reads(
                    layer_name,
                    sessions,
                    region_sessions,
                    local_mamba,
                    remote_mamba,
                    remote_tp_size,
                    request_id,
                    _sq_deadline,
                    remote_moriio_meta,
                    remote_dp_engine_id,
                )
            else:
                group_idx = (
                    self._hybrid_payload_index_by_layer
                    if self._has_mamba
                    else self.layer_to_group
                )[layer_name]
                local_layer_blocks = local_block_ids[group_idx]
                remote_layer_blocks = remote_block_ids[group_idx]
                offs = self._compute_read_attention_offsets(
                    layer_name,
                    local_layer_blocks,
                    remote_layer_blocks,
                    remote_moriio_meta,
                    remote_tp_size,
                    remote_dp_engine_id,
                )
                statuses.append(
                    self._post_read_with_backoff(
                        sessions[region_sessions[0]],
                        offs[2],
                        offs[0],
                        offs[1],
                        request_id,
                        layer_name,
                        _sq_deadline,
                    )
                )
            with self.moriio_wrapper.lock:
                self._recving_transfers[request_id][layer_name] = statuses
                self._recving_transfers_start.setdefault(request_id, time.monotonic())
                # Destination blocks, kept for _record_failed_recv.
                if self._has_mamba:
                    failed_recv_blocks = local_attn
                else:
                    failed_recv_blocks = [
                        block_id for group in local_block_ids for block_id in group
                    ]
                self._recving_local_blocks.setdefault(
                    request_id, list(failed_recv_blocks)
                )
                self._reads_issued_this_step.extend(statuses)
                self._recving_transfers_callback_addr[request_id] = (
                    remote_host,
                    notify_ports,
                    transfer_id,
                )

    def _read_notify_ports(
        self,
        remote_notify_port: int,
        remote_tp_size: int,
        remote_dp_rank: int,
        eff_tp: int,
    ) -> tuple[str, ...]:
        """Notify ports of every prefill rank holding this rank's READ share.

        Each holder frees its blocks only once released, including the ones
        whose identical copy is not read.
        """
        holders = (
            (eff_tp,)
            if remote_tp_size == self.world_size
            else get_moriio_read_holder_tp_ranks(
                self.tp_rank, self.world_size, remote_tp_size
            )
        )
        return tuple(
            str(
                remote_notify_port
                + get_port_offset(remote_dp_rank, tp_rank, remote_tp_size)
            )
            for tp_rank in holders
        )

    def _fail_recv_without_read(self, req_id: ReqId, meta: ReqMeta) -> None:
        """Fail a READ whose prefill handshake failed, without posting it.

        Its blocks go to load-error recovery, and prefill is asked, best
        effort, to release its copy instead of waiting for its timeout.
        """
        logger.error(
            "MoRIIO handshake with %s failed; reporting a load error for "
            "request %s without reading it.",
            meta.remote_engine_id,
            req_id,
        )
        self._record_failed_recv(
            req_id, [block_id for group in meta.local_block_ids for block_id in group]
        )
        remote_tp_size = int(meta.tp_size) or self.world_size
        ports = self._read_notify_ports(
            meta.remote_notify_port,
            remote_tp_size,
            int(meta.remote_dp_rank),
            self._remote_tp_rank(remote_tp_size),
        )
        try:
            self._send_read_release(meta.transfer_id, meta.remote_host, ports)
        except Exception:
            logger.exception(
                "Failed to ask prefill to release request %s after a failed handshake",
                req_id,
            )

    def _send_read_release(
        self, transfer_id: str, host: str, ports: tuple[str, ...]
    ) -> None:
        """Release a READ's blocks on every prefill rank that holds them."""
        for port in ports:
            self.moriio_wrapper.send_notify(
                transfer_id,
                host,
                port,
                message_type="release",
                message_fields={"consumer_tp_size": self.world_size},
            )
