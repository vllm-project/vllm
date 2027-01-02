# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import contextlib
import math
import os
import threading
import time
from collections.abc import Generator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple

import msgspec
import regex as re
import torch
import zmq

from vllm.config import KVTransferConfig, VllmConfig
from vllm.distributed.kv_transfer.kv_connector.utils import BlockIds
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorMetadata,
    KVConnectorWorkerMetadata,
)
from vllm.distributed.parallel_state import (
    get_pipeline_model_parallel_rank,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.logger import init_logger
from vllm.utils.network_utils import (
    get_ip,
    get_open_port,
    make_zmq_socket,
)

if TYPE_CHECKING:
    from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_tp_mapping import (
        MoRIIOWriteTPMapping,
    )

from dataclasses import field
from enum import Enum

logger = init_logger(__name__)


def coerce_kv_int_param(
    params: dict[str, Any],
    key: str,
    default: int,
) -> int:
    """Coerce a supplied integer, defaulting only absent or `None` values."""
    if key not in params:
        return default
    raw = params[key]
    if raw is None:
        return default
    try:
        return int(raw)
    except (TypeError, ValueError, OverflowError) as e:
        raise ValueError(
            f"kv_transfer_params[{key!r}] must be an integer, got {raw!r}"
        ) from e


def get_remote_tp_size(params: dict[str, Any], default: int = 0) -> int:
    """Resolve the current and legacy peer TP fields."""
    if params.get("remote_tp_size") not in (None, 0):
        return coerce_kv_int_param(params, "remote_tp_size", 0)
    if params.get("tp_size") not in (None, 0):
        return coerce_kv_int_param(params, "tp_size", default)
    return default


Transfer = tuple[int, float]
EngineId = str
ReqId = str
TransferId = str
# (layer, cache shape, cache stride, dtype, destination TP rank)
TransferOffsetsKey = tuple[str, tuple[int, ...], tuple[int, ...], torch.dtype, int]


def _positive_finite_timeout(name: str, value: Any) -> float:
    timeout = float(value)
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError(f"{name} must be finite and greater than zero")
    return timeout


class MoRIIOTransferAck(NamedTuple):
    transfer_id: TransferId
    consumer_tp_size: int = 1


@dataclass(slots=True)
class WriteTransferState:
    """Submission gate shared by queued tasks; not a transport fence."""

    submit_started: bool = False
    cancelled: bool = False


@dataclass(slots=True)
class WriteTask:
    request_id: ReqId
    transfer_id: TransferId
    dst_engine_id: str
    local_block_ids: BlockIds
    remote_block_ids_hint: BlockIds | None
    layer_name: str
    event: torch.cuda.Event
    remote_notify_port: int
    remote_ip: str
    remote_tp_size: int | None = None
    multi_pod_hosts: list[str] = field(default_factory=list)
    remote_dp_size_local: int = 0
    remote_dp_size: int = 1
    # Consumer ranks this producer rank writes, and what each receives. None
    # writes the whole shard to the consumer rank with this producer's index.
    tp_mapping: "MoRIIOWriteTPMapping | None" = None
    enqueue_time: float = field(default_factory=time.perf_counter)
    retried: int = 0
    transfer_state: WriteTransferState | None = None


@dataclass(slots=True)
class LayerTransferPlan:
    """Plan for transferring a single layer."""

    request_id: ReqId
    transfer_id: TransferId
    layer_name: str
    sess_idx: int
    transfer_local_offsets: list[int]
    transfer_remote_offsets: list[int]
    transfer_sizes: list[int]
    use_batch: bool = True


@dataclass(slots=True)
class RemoteAllocInfo:
    """Information about remote block allocation."""

    block_ids: BlockIds | None
    # Leading blocks the consumer already holds or loads from another source,
    # for every group or per group.
    num_skip_blocks: int | list[int] = 0
    writes_done: int = 0
    writes_expected: int | None = None
    decode_dp_rank: int = 0
    completion_request_id: str | None = None
    completion_notify_port: int | None = None
    completion_remote_ip: str | None = None
    # (ip, notify port) -> producer ranks writing into that consumer rank.
    completion_notify_targets: dict[tuple[str, int], int] = field(default_factory=dict)
    # Set once the targets above are known, even when there are none (a
    # producer whose copy another producer writes still has to finish).
    completion_targets_resolved: bool = False
    completion_notified: bool = False
    bytes_written: int = 0
    transfer_statuses: list[Any] = field(default_factory=list)
    transfer_offsets: dict[
        TransferOffsetsKey,
        tuple[list[int], list[int], list[int]],
    ] = field(default_factory=dict)


class ROLE(Enum):
    PRODUCER = "producer"
    CONSUMER = "consumer"
    NOTINIT = "notinit"


class MoRIIOAgentMetadata(
    msgspec.Struct,
    omit_defaults=True,  # type: ignore[call-arg]
    # required for @cached_property.d
    dict=True,
):
    engine_id: str
    agent_metadata: bytes
    kv_caches_base_addr: list[int]
    num_blocks: int
    block_len: int
    attn_backend_name: str
    # Per-layer HeadLayout / MambaStateLayout wire forms, so a producer with a
    # different TP size can address head and state slices of these caches.
    kv_head_layouts: dict[str, list[int]] = {}
    mamba_state_layouts: dict[str, list[int]] = {}
    # Tokens per block of each attention layer. Hybrid models size attention
    # blocks to the recurrent-state page, which depends on the TP size.
    attention_block_sizes: dict[str, int] = {}
    # Bytes between consecutive blocks of each attention layer. A block-outer
    # layout packs every layer a worker holds into one block row, so a pipeline
    # stage's row is shorter than the peer's.
    attention_block_strides: dict[str, int] = {}
    # Attention layers this worker does not shard over DCP, e.g. a draft that
    # runs without DCP under a DCP target.
    dcp_replicated_layers: list[str] = []
    # Layer name -> index of its first region in kv_caches_base_addr. Peers can
    # register different layers (a pipeline stage holds a slice of them).
    layer_base_addr_index: dict[str, int] = {}
    # None: a peer that does not advertise its DCP layout.
    dcp_size: int | None = None
    cp_kv_cache_interleave_size: int | None = None
    tp_size: int | None = None
    # Per-transfer-group sliding-window reach in tokens (0: not a
    # sliding-window group). WRITE and Mamba-hybrid READ peers cut
    # sliding-window prompt spans from it, so they must agree. None: a peer
    # that does not advertise it.
    sliding_window_reaches: list[int] | None = None


def validate_peer_window_reaches(
    local: list[int] | None, remote: list[int] | None
) -> None:
    """WRITE peers and Mamba-hybrid READ peers select a sliding-window
    group's prompt blocks from N - reach, and the two block lists are paired
    front-aligned, so a different reach (e.g. different speculative configs
    on the two instances, which set the cache manager's extra retained
    tokens) would shift the sliding-window KV by whole blocks without any
    error."""
    if local is None or remote is None or list(local) == list(remote):
        return
    raise ValueError(
        f"sliding-window reach per transfer group differs: {list(local)} here, "
        f"{list(remote)} on the peer. It is the window minus one plus the "
        "cache manager's extra retained tokens, which depend on the "
        "speculative config; run both instances with the same speculative "
        "config (method and number of speculative tokens)"
    )


class RoleManager:
    """Manages role state across the connector."""

    _instance: "RoleManager | None" = None
    _lock = threading.Lock()

    def __init__(self) -> None:
        self._role: ROLE = ROLE.NOTINIT

    @classmethod
    def get_instance(cls) -> "RoleManager":
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    def set_role(self, role: ROLE) -> None:
        """Set the current role."""
        with self._lock:
            self._role = role

    def get_role(self) -> ROLE:
        """Get the current role."""
        return self._role


def set_role(role: ROLE):
    """Set the global role."""
    RoleManager.get_instance().set_role(role)


def get_role() -> ROLE:
    """Get the global role."""
    return RoleManager.get_instance().get_role()


class MoRIIOMode(Enum):
    READ = "read"
    WRITE = "write"


class TransferBatchState(Enum):
    """Verdict for a group of transfer statuses that belong to one request.

    A request's KV transfer is spread over one status per layer (two for a KDA
    layer), so a single status never decides the request: PENDING means at
    least one is still in flight and none has failed, FAILED means at least
    one failed, DONE means all succeeded.
    """

    DONE = "done"
    FAILED = "failed"
    PENDING = "pending"


class MoRIIOError(Exception):
    """Base exception for MoRIIO operations."""

    pass


class HandshakeError(MoRIIOError):
    """Exception raised when handshake fails."""

    pass


class HandshakeRefusedError(HandshakeError):
    """The peer's KV cache layout cannot be transferred with; a retry fails
    the same way."""


class TransferError(MoRIIOError):
    """Exception raised when transfer fails."""

    pass


def get_moriio_mode(kv_transfer_config: KVTransferConfig) -> MoRIIOMode:
    read_mode = str(
        kv_transfer_config.kv_connector_extra_config.get("read_mode", "false")
    ).lower().strip() in ("true", "1")
    logger.debug("MoRIIO Connector read_mode: %s", read_mode)
    if read_mode:
        return MoRIIOMode.READ
    else:
        return MoRIIOMode.WRITE


def get_port_offset(
    dp_rank: int,
    tp_rank: int,
    tp_size: int,
    pp_rank: int = 0,
    pp_stride: int = 0,
) -> int:
    """Port offset of a worker; tp_size is the TP size of the instance that
    owns the port, so listeners and senders agree."""
    return pp_rank * pp_stride + dp_rank * tp_size + tp_rank


def get_pp_port_stride(tp_size: int, dp_size: int) -> int:
    return tp_size * dp_size


def fold_local_rank(global_dp_rank: int, dp_size_local: int) -> int:
    """Fold a global DP rank into its pod-local rank [0, dp_size_local).

    `dp_size_local == 0` is the external-DP sentinel (local size unknown):
    return the rank unchanged, since a global DP rank is always < the global
    DP size so no folding is needed and the modulo is skipped (never divides
    by zero).
    """
    return global_dp_rank % dp_size_local if dp_size_local else global_dp_rank


def pod_index(global_dp_rank: int, dp_size_local: int) -> int:
    """Pod index (0-based) a global DP rank lives on for Wide-EP multi-pod.

    `dp_size_local == 0` (external-DP sentinel) collapses to a single pod.
    """
    return global_dp_rank // dp_size_local if dp_size_local else 0


def fill_remote_pod_from_config(
    params: dict[str, Any], extra_config: dict, is_producer: bool
) -> None:
    """Use serve-config peer hosts when the router did not send them."""
    hosts = extra_config.get("remote_hosts")
    dp_local = int(extra_config.get("remote_dp_size_local") or 0)
    if not hosts or not dp_local or params.get("remote_hosts"):
        return
    params["remote_hosts"] = hosts
    params["remote_dp_size_local"] = dp_local
    if not is_producer and (
        "remote_dp_rank" in params
        or min(int(params.get("remote_dp_size") or 1), dp_local) <= 1
    ):
        params.setdefault("is_request_leader", True)


def resolve_host_ip(extra_config: dict) -> str:
    """The IP this MoRIIO process advertises for KV transfer.

    Honors an explicit `host_ip` in `kv_connector_extra_config` before
    falling back to `get_ip()`. An external router/orchestrator can set it to
    the node's routable address; this is required under frameworks (e.g. Ray)
    where `get_ip()` resolves to an unroutable public IP and `VLLM_HOST_IP`
    cannot be propagated to the worker processes that bind the transfer engine.
    """
    return extra_config.get("host_ip") or get_ip()


_DEPRECATED_ENV_VARS: dict[str, str] = {
    "VLLM_MORIIO_CONNECTOR_READ_MODE": "read_mode",
    "VLLM_MORIIO_QP_PER_TRANSFER": "qp_per_transfer",
    "VLLM_MORIIO_POST_BATCH_SIZE": "post_batch_size",
    "VLLM_MORIIO_NUM_WORKERS": "num_workers",
}


def _warn_deprecated_env_vars() -> None:
    for env_var, new_key in _DEPRECATED_ENV_VARS.items():
        if env_var in os.environ:
            logger.warning_once(
                "The environment variable %s is deprecated and ignored. "
                "Set %r inside kv_transfer_config.kv_connector_extra_config "
                "instead.",
                env_var,
                new_key,
            )


@dataclass(slots=True)
class MoRIIOConfig:
    local_ip: str
    local_kv_port: int
    proxy_ip: str
    local_ping_port: int
    proxy_ping_port: int
    http_port: int
    handshake_port: int
    notify_port: int
    tp_rank: int
    dp_rank: int
    dp_size: int
    tp_size: int
    transfer_timeout: float
    defer_timeout: float
    recv_abort_timeout: float
    pp_rank: int = 0
    pp_size: int = 1
    # Port distance between the same worker of consecutive pipeline stages.
    pp_port_stride: int = 0
    port_offset: int = 0
    read_mode: bool = False
    qp_per_transfer: int = 1
    post_batch_size: int = -1
    num_workers: int = 1
    backend: str = "rdma"

    def later_stage_notify_ports(self) -> list[int]:
        """Notify ports of this worker's counterparts in the later pipeline
        stages, to which the first stage forwards the decode's messages."""
        if self.pp_rank != 0:
            return []
        return [
            self.notify_port + stage * self.pp_port_stride
            for stage in range(1, self.pp_size)
        ]

    @classmethod
    def from_vllm_config(cls, vllm_config: VllmConfig) -> "MoRIIOConfig":
        # Port Configuration:
        # local_ping_port   -> Outgoing heartbeat to proxy
        # proxy_ping_port   -> Remote proxy's heartbeat ingress port
        # http_port         -> Instance's HTTP service endpoint
        # local_kv_port     -> service port for mori engine
        # notify_port       -> For synchronizing stages between prefill and decode
        # handshake_port    -> For initial handshake between mori engine

        # Optional tuning knobs
        # read_mode        -> If true, run the connector in READ mode (consumer
        #                     pulls KV from producer) instead of the default
        #                     WRITE mode.
        # transfer_timeout -> Timeout for waiting_for_transfer_complete before
        #                     raising TransferError (sec).
        # defer_timeout    -> Timeout for deferred WRITE allocation or a missing
        #                     READ release notification (sec).
        # recv_abort_timeout -> Timeout before an in-flight recv whose RDMA
        #                     completion never arrived is aborted (sec).

        # Knobs for RDMA transfers, ignored if on xgmi backend
        # qp_per_transfer  -> Number of RDMA Queue Pairs per KV transfer.
        # post_batch_size  -> Batch size for posting transfer work requests
        #                     (-1 lets the MoRI backend choose).
        # num_workers      -> Number of background worker threads the MoRI
        #                     engine uses for transfer processing.

        # TODO : merge notify_port and handshake_port to simplify port management
        #        supports non-contiguous ports
        assert vllm_config.kv_transfer_config is not None, (
            "kv_transfer_config must be set for MoRIIOConnector"
        )
        _warn_deprecated_env_vars()
        kv_transfer_config = vllm_config.kv_transfer_config
        extra_config = kv_transfer_config.kv_connector_extra_config
        tp_rank = get_tensor_model_parallel_rank()
        # Fold the global data_parallel_rank back to [0, dp_size_local) for
        # per-node port allocation (handles the external-DP sentinel).
        pc = vllm_config.parallel_config
        dp_rank = fold_local_rank(pc.data_parallel_rank, pc.data_parallel_size_local)
        base_notify_port = int(extra_config["notify_port"])
        tp_size = get_tensor_model_parallel_world_size()
        pp_size = pc.pipeline_parallel_size
        pp_rank = get_pipeline_model_parallel_rank() if pp_size > 1 else 0
        pp_port_stride = get_pp_port_stride(
            tp_size, pc.data_parallel_size_local or pc.data_parallel_size
        )
        port_offset = get_port_offset(
            dp_rank, tp_rank, tp_size, pp_rank=pp_rank, pp_stride=pp_port_stride
        )
        backend = str(extra_config.get("backend", "rdma")).lower()
        if backend not in ("rdma", "xgmi"):
            raise ValueError(
                f"Invalid MoRIIO backend {backend!r} in kv_connector_extra_config; "
                "must be one of 'rdma' or 'xgmi'."
            )

        transfer_timeout = _positive_finite_timeout(
            "kv_connector_extra_config.transfer_timeout",
            extra_config.get(
                "transfer_timeout", MoRIIOConstants.DEFAULT_TRANSFER_TIMEOUT
            ),
        )
        defer_timeout = _positive_finite_timeout(
            "kv_connector_extra_config.defer_timeout",
            extra_config.get("defer_timeout", MoRIIOConstants.DEFAULT_DEFER_TIMEOUT),
        )
        legacy_recv_abort_timeout = os.environ.get("VLLM_MORIIO_TRANSFER_TIMEOUT_S")
        if legacy_recv_abort_timeout is not None:
            logger.warning_once(
                "The environment variable VLLM_MORIIO_TRANSFER_TIMEOUT_S is "
                "deprecated. Set 'recv_abort_timeout' inside "
                "kv_transfer_config.kv_connector_extra_config instead."
            )
        recv_abort_timeout = _positive_finite_timeout(
            "kv_connector_extra_config.recv_abort_timeout",
            extra_config.get(
                "recv_abort_timeout",
                legacy_recv_abort_timeout or MoRIIOConstants.DEFAULT_RECV_ABORT_TIMEOUT,
            ),
        )

        return cls(
            local_ip=resolve_host_ip(extra_config),
            local_kv_port=get_open_port(),
            proxy_ip=extra_config.get("proxy_ip", ""),
            local_ping_port=get_open_port(),
            proxy_ping_port=int(extra_config.get("proxy_ping_port", 0)),
            http_port=int(extra_config["http_port"]),
            handshake_port=int(extra_config["handshake_port"]),
            notify_port=base_notify_port + port_offset,
            tp_rank=tp_rank,
            dp_rank=dp_rank,
            # Advertise the GLOBAL DP world size to the routing proxy so it can
            # address every rank across pods; dp_size_local above is only for
            # per-pod port folding, not for routing.
            dp_size=pc.data_parallel_size,
            tp_size=tp_size,
            pp_rank=pp_rank,
            pp_size=pp_size,
            pp_port_stride=pp_port_stride,
            port_offset=port_offset,
            read_mode=get_moriio_mode(kv_transfer_config) == MoRIIOMode.READ,
            qp_per_transfer=int(extra_config.get("qp_per_transfer", 1)),
            post_batch_size=int(extra_config.get("post_batch_size", -1)),
            num_workers=int(extra_config.get("num_workers", 1)),
            backend=backend,
            transfer_timeout=transfer_timeout,
            defer_timeout=defer_timeout,
            recv_abort_timeout=recv_abort_timeout,
        )


def supports_zero_submit_abort(
    local_tp_size: int, remote_tp_size: int, pp_size: int = 1
) -> bool:
    """Admission shared by scheduler retention and worker cancellation.

    Unknown peer TP (0) follows the existing homogeneous-TP convention.
    Heterogeneous-TP and pipeline-parallel transfers have several writers per
    decode rank, so they retain their pre-existing behavior.
    """
    return pp_size == 1 and remote_tp_size in (0, local_tp_size)


class MoRIIOConstants:
    """Constants for MoRIIO connector."""

    # ZMQ message types
    GET_META_MSG = b"get_meta_msg"
    POP_DONE_RECV = b"pop_done_recv"
    OVER = b"OVER"
    COMPLETION_PREFIX = "cmpl"
    TRANSFER_PREFIX = "tx"

    PING_INTERVAL = 3
    MAX_PING_RETRIES = 100
    # Steps referencing a failed engine that fail its requests without a new
    # handshake, doubling on each further failure.
    HANDSHAKE_FAILURE_COOLDOWN = 1
    MAX_HANDSHAKE_FAILURE_COOLDOWN = 512
    DEFAULT_HANDSHAKE_PORT = "6301"
    DEFAULT_NOTIFY_PORT = "61005"

    VLLM_MORI_READ_ABORT_REQUEST_TIMEOUT = 3600

    # Timeout (seconds) for waiting_for_transfer_complete before raising TransferError.
    # Overridable via kv_connector_extra_config["transfer_timeout"].
    DEFAULT_TRANSFER_TIMEOUT = 30.0
    # Timeout (seconds) for deferred WRITE allocation or a missing READ release
    # notification.
    # Overridable via kv_connector_extra_config["defer_timeout"].
    DEFAULT_DEFER_TIMEOUT = 60.0
    # Timeout (seconds) before an in-flight recv whose RDMA completion was lost
    # is aborted, so the decode worker does not hang on it forever.
    # Overridable via kv_connector_extra_config["recv_abort_timeout"].
    DEFAULT_RECV_ABORT_TIMEOUT = 120.0


# The router embeds both zmq_addresses in the request_id:
#   "___prefill_addr_{zmq}___decode_addr_{zmq}_{32-hex-uuid}"
# MoRIIO zmq_address format: "host:IP,handshake:PORT,notify:PORT"
#
# This lets each connector side parse the peer's connection info without
# requiring the router to pass it explicitly in kv_transfer_params.
_PREFILL_ZMQ_RE = re.compile(r"___prefill_addr_(.+?)___decode_addr_")
# vLLM wraps the router's X-Request-Id as "cmpl-<id>-<seq>-<hex>" so there may
# be a trailing "-<seq>-<hex>" suffix after the 32-char UUID.  Allow it.
_DECODE_ZMQ_RE = re.compile(r"___decode_addr_(.+)_[0-9a-f]{32}(?:-.*)?$")


def parse_moriio_zmq_address(
    zmq_address: str,
) -> tuple[str, int, int]:
    """Parse the MoRI-IO zmq address into its components.

    Parses `"host:IP,handshake:PORT,notify:PORT"` into
        (host, handshake_port, notify_port).

    Each key-value pair is split on the *first* colon so that IPv6 addresses
    (e.g. `host:::1`) are handled correctly.  Raises `ValueError` if any
    of `host`, `handshake`, or `notify` keys are absent or if the port
    values are non-numeric.
    """
    parts: dict[str, str] = {}
    for segment in zmq_address.split(","):
        key, _, val = segment.partition(":")
        parts[key.strip()] = val.strip()
    try:
        host = parts["host"]
        handshake_port = int(parts["handshake"])
        notify_port = int(parts["notify"])
    except (KeyError, ValueError) as e:
        raise ValueError(
            f"Malformed zmq_address {zmq_address!r}: expected "
            f"'host:IP,handshake:PORT,notify:PORT' format"
        ) from e
    return host, handshake_port, notify_port


def get_peer_zmq_from_request_id(request_id: str, is_producer: bool) -> str | None:
    """Extract the *peer's* zmq_address from the vLLM router request_id.

    The producer (prefill) needs the decode's address; the consumer (decode)
    needs the prefill's address.

    Returns `None` when the request_id does not encode peer info. The
    llm-d routing sidecar (`llm-d-inference-scheduler`) does not embed
    addresses in `request_id`; instead it passes `remote_host`,
    `remote_handshake_port` and `remote_notify_port` explicitly in
    `kv_transfer_params`. Callers must handle the `None` return by
    falling back to those fields. See `add_new_req` for the canonical
    fallback path.
    """
    if is_producer:
        m = _DECODE_ZMQ_RE.search(request_id)
    else:
        m = _PREFILL_ZMQ_RE.search(request_id)
    if m is None:
        return None
    return m.group(1)


def get_moriio_write_notify_address(
    request_id: str, params: dict[str, Any], *, prefer_explicit: bool = False
) -> tuple[str, int]:
    """Resolve the producer notification address for a WRITE consumer."""
    peer_zmq = get_peer_zmq_from_request_id(request_id, is_producer=False)
    host = params.get("remote_host")
    explicit_address = host is not None and params.get("remote_notify_port") is not None
    if peer_zmq is not None and not (prefer_explicit and explicit_address):
        host, _, port = parse_moriio_zmq_address(peer_zmq)
    else:
        port = coerce_kv_int_param(params, "remote_notify_port", 0)
    if not isinstance(host, str) or not host or not 1 <= port <= 65535:
        raise ValueError(
            "MoRIIO WRITE requires remote_host and a valid remote_notify_port "
            "in the request ID or kv_transfer_params"
        )
    return host, port


@dataclass(slots=True)
class ReqMeta:
    """Metadata for a single request."""

    transfer_id: TransferId
    local_block_ids: BlockIds
    remote_block_ids: BlockIds
    remote_host: str
    remote_port: int
    remote_handshake_port: int
    remote_notify_port: int
    remote_engine_id: str
    tp_size: int
    remote_dp_size: int
    # Prefill DP rank that owns this request's KV (forwarded by the proxy). The
    # read must target this rank's memory registration; the default 0 preserves
    # the symmetric single-DP behaviour.
    remote_dp_rank: int = 0
    # Multi-pod: list of remote pod IPs indexed by pod_idx.
    multi_pod_hosts: list[str] = field(default_factory=list)
    # Per-pod DP size; 0 means fallback to remote_dp_size.
    remote_dp_size_local: int = 0

    transfer_state: WriteTransferState | None = None


@dataclass
class MoRIIOConnectorWorkerMetadata(KVConnectorWorkerMetadata):
    blocks_to_zero: set[int]
    # WRITE producer: transfers whose decode blocks arrived, or that the decode
    # released without allocating (prefill_admission="after_decode_alloc").
    allocated_transfer_ids: set[TransferId] = field(default_factory=set)

    def aggregate(
        self, other: KVConnectorWorkerMetadata
    ) -> "MoRIIOConnectorWorkerMetadata":
        assert isinstance(other, MoRIIOConnectorWorkerMetadata)
        return MoRIIOConnectorWorkerMetadata(
            self.blocks_to_zero | other.blocks_to_zero,
            self.allocated_transfer_ids | other.allocated_transfer_ids,
        )


class MoRIIOConnectorMetadata(KVConnectorMetadata):
    def __init__(self):
        self.reqs_to_recv: dict[ReqId, ReqMeta] = {}
        self.reqs_to_save: dict[ReqId, ReqMeta] = {}
        self.reqs_to_abort: dict[ReqId, ReqMeta] = {}
        self.reqs_to_send: dict[ReqId, float] = {}
        self.transfer_id_to_request_id: dict[TransferId, ReqId] = {}
        self.order_reads_after_compute_stream = False
        self.unzeroed_read_block_ids: set[int] = set()

    def __repr__(self):
        return (
            f"MoRIIOConnectorMetadata: reqs_to_recv={self.reqs_to_recv}, "
            f"reqs_to_save={self.reqs_to_save}, "
            f"reqs_to_abort={self.reqs_to_abort}, "
            f"reqs_to_send={self.reqs_to_send}, "
            f"transfer_id_to_request_id={self.transfer_id_to_request_id}, "
            f"order_reads_after_compute_stream="
            f"{self.order_reads_after_compute_stream}, "
            f"unzeroed_read_block_ids={self.unzeroed_read_block_ids}"
        )

    def add_new_req(
        self,
        request_id: ReqId,
        local_block_ids: BlockIds,
        kv_transfer_params: dict[str, Any],
        write_mode=False,
    ):
        """Ingest a peer's `kv_transfer_params` into a typed `ReqMeta`.

        This is the single place peer info enters the connector. The
        `kv_transfer_params` contract (as produced by the llm-d sidecar /
        vLLM router, or echoed by the prefill leg's `request_finished`):

        Required (always):
          * `transfer_id`        -- stable id shared by both legs.
          * `remote_engine_id`   -- peer engine id for the handshake table.
          * `remote_block_ids`   -- peer block ids (may be [] in WRITE mode,
                                      where decode allocates its own blocks).

        Peer address -- ONE of the following two must resolve:
          * embedded in `request_id` (vLLM-router PD id form), OR
          * explicit `remote_host` + `remote_handshake_port` +
            `remote_notify_port` (llm-d sidecar / returnable path).
          If neither resolves we raise -- there is no safe default host/port.

        Optional (defaulted):
          * `tp_size`              (default 1) -- peer TP size.
          * `remote_dp_size`       (default 1) -- peer GLOBAL DP size.
          * `remote_dp_size_local` (default = `remote_dp_size`) -- per-pod
                                      DP size for Wide-EP multi-pod port/host
                                      folding; 0/absent means single-pod.
          * `remote_hosts`         (default [remote_host]) -- per-pod IP list
                                      indexed by `pod_idx = rank // dp_local`.

        Routing keys consumed elsewhere (NOT here): `remote_dp_rank` /
        `remote_dp_rank_override` gate the decode->prefill notify target in
        MoRIIOConnectorScheduler; they are router-authoritative and never
        self-derived (see that class's request routing contract).
        """
        transfer_id = kv_transfer_params["transfer_id"]

        # Try request_id embedded address first, fallback to explicit params.
        peer_zmq = get_peer_zmq_from_request_id(request_id, is_producer=write_mode)
        if peer_zmq is not None:
            remote_host, remote_handshake_port, remote_notify_port = (
                parse_moriio_zmq_address(peer_zmq)
            )
        else:
            try:
                remote_host = kv_transfer_params["remote_host"]
                if not remote_host:
                    raise ValueError(
                        f"request_id {request_id!r} does not embed a peer "
                        f"zmq_address and kv_transfer_params['remote_host'] is "
                        f"empty; cannot route MoRI-IO transfer"
                    )
                remote_handshake_port = int(kv_transfer_params["remote_handshake_port"])
                remote_notify_port = int(kv_transfer_params["remote_notify_port"])
            except (KeyError, TypeError, ValueError) as e:
                raise ValueError(
                    f"request_id {request_id!r} does not embed a peer "
                    f"zmq_address and kv_transfer_params is missing one or "
                    f"more sidecar-fallback keys (need remote_host, "
                    f"remote_handshake_port, remote_notify_port): {e}"
                ) from e

        # Multi-pod: use multi_pod_hosts list or fallback to single host.
        _pod_hosts = kv_transfer_params.get("remote_hosts") or [remote_host]
        if not isinstance(_pod_hosts, list):
            _pod_hosts = [_pod_hosts]
        _pod_hosts = [str(h) for h in _pod_hosts]
        _remote_dp_size = (
            coerce_kv_int_param(kv_transfer_params, "remote_dp_size", 1) or 1
        )
        _remote_dp_size_local = coerce_kv_int_param(
            kv_transfer_params, "remote_dp_size_local", _remote_dp_size
        )
        _remote_dp_rank = coerce_kv_int_param(kv_transfer_params, "remote_dp_rank", 0)

        _req = ReqMeta(
            transfer_id=transfer_id,
            local_block_ids=local_block_ids,
            remote_block_ids=kv_transfer_params["remote_block_ids"],
            remote_engine_id=kv_transfer_params["remote_engine_id"],
            remote_host=remote_host,
            remote_port=int(remote_handshake_port),
            remote_handshake_port=int(remote_handshake_port),
            remote_notify_port=int(remote_notify_port),
            # Remote peer TP degree (used as remote_tp_size downstream). The
            # decode side must know the prefiller's TP degree to map producer
            # ranks onto the correct decode rank (and vice versa). The old plain
            # "tp_size" key (#46332) is absent on WRITE producer requests and
            # defaulted to 1, collapsing every producer rank onto decode rank 0
            # and corrupting the transfer; prefer "remote_tp_size". 0 == unknown
            # (treated as homogeneous downstream).
            tp_size=get_remote_tp_size(kv_transfer_params),
            remote_dp_size=_remote_dp_size,
            remote_dp_rank=_remote_dp_rank,
            multi_pod_hosts=_pod_hosts,
            remote_dp_size_local=_remote_dp_size_local,
        )
        if write_mode:
            self.reqs_to_save[request_id] = _req
        else:
            self.reqs_to_recv[request_id] = _req


@contextlib.contextmanager
def zmq_ctx(socket_type: Any, addr: str) -> Generator[zmq.Socket]:
    """Context manager for a ZMQ socket."""
    if socket_type not in (zmq.ROUTER, zmq.REQ, zmq.DEALER):
        raise ValueError(f"Unexpected socket type: {socket_type}")

    ctx: zmq.Context | None = None
    try:
        ctx = zmq.Context()  # type: ignore[attr-defined]
        yield make_zmq_socket(
            ctx=ctx, path=addr, socket_type=socket_type, bind=socket_type == zmq.ROUTER
        )
    finally:
        if ctx is not None:
            ctx.destroy(linger=0)
