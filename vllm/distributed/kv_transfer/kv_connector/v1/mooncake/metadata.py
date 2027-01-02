# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

from vllm.distributed.kv_transfer.kv_connector.utils import EngineId
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorHandshakeMetadata,
    KVConnectorMetadata,
)
from vllm.utils.network_utils import make_zmq_path, split_host_port

ReqId = str  # Internal scheduler request ID
TransferId = str  # KV transfer coordination ID (shared by P/D)
WorkerKey = tuple[str, int, int, int]
PeerKey = tuple[str, int, int, int, int]

# The map is carried in request metadata, so keep malformed or unexpectedly
# large payloads from consuming unbounded scheduler/worker resources.
_MAX_REMOTE_TP_RANKS = 256
_MAX_REMOTE_PP_RANKS = 256
_MAX_REMOTE_WORKERS = 4096
_MAX_REMOTE_ENDPOINT_LENGTH = 512


@dataclass(frozen=True)
class PushReqMeta:
    req_id: str
    transfer_id: str
    block_ids: tuple[tuple[int, ...], ...]
    scheduled_end_tokens: int
    num_prompt_tokens: int
    num_computed_tokens: int = 0


@dataclass(frozen=True, slots=True)
class MooncakeHandshakeMetadata(KVConnectorHandshakeMetadata):
    """Producer worker ZMQ endpoint reported to the scheduler at startup."""

    worker_addr: str


def _parse_worker_addr(raw: Any) -> str | None:
    """Validate and normalize one producer worker TCP endpoint."""
    if not isinstance(raw, str) or not raw or len(raw) > _MAX_REMOTE_ENDPOINT_LENGTH:
        return None
    if raw != raw.strip() or any(ord(char) < 32 or ord(char) == 127 for char in raw):
        return None

    try:
        if "://" in raw:
            parsed = urlsplit(raw)
            if (
                parsed.scheme != "tcp"
                or parsed.username is not None
                or parsed.password is not None
                or parsed.path
                or parsed.query
                or parsed.fragment
            ):
                return None
            host = parsed.hostname or ""
            port = parsed.port
        else:
            host, port = split_host_port(raw)
    except (ValueError, TypeError):
        return None

    if not host or host == "*" or not isinstance(port, int) or not 1 <= port <= 65535:
        return None
    if any(char.isspace() or char in "/?#@" for char in host):
        return None

    # Return the form accepted by make_zmq_socket even when a legacy peer
    # supplied a bare host:port endpoint.
    return make_zmq_path("tcp", host, port)


def _parse_rank(raw: Any) -> int | None:
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        rank = raw
    elif isinstance(raw, str) and raw.isascii() and raw.isdigit():
        rank = int(raw)
    else:
        return None
    return rank if rank >= 0 else None


def _parse_remote_worker_addrs(raw: Any) -> dict[int, dict[int, str]] | None:
    """Validate and normalize `{tp_rank: {pp_rank: worker_addr}}`."""
    if not isinstance(raw, dict) or not raw or len(raw) > _MAX_REMOTE_TP_RANKS:
        return None
    parsed: dict[int, dict[int, str]] = {}
    pp_ranks: set[int] | None = None
    total_workers = 0
    try:
        for tp_key, pp_map in raw.items():
            tp_rank = _parse_rank(tp_key)
            if (
                tp_rank is None
                or not isinstance(pp_map, dict)
                or not pp_map
                or len(pp_map) > _MAX_REMOTE_PP_RANKS
            ):
                return None
            parsed_pp: dict[int, str] = {}
            for pp_key, addr in pp_map.items():
                pp_rank = _parse_rank(pp_key)
                normalized_addr = _parse_worker_addr(addr)
                if pp_rank is None or normalized_addr is None:
                    return None
                parsed_pp[pp_rank] = normalized_addr
            if len(parsed_pp) != len(pp_map):
                return None
            current_pp_ranks = set(parsed_pp)
            if pp_ranks is None:
                pp_ranks = current_pp_ranks
            elif current_pp_ranks != pp_ranks:
                return None
            total_workers += len(parsed_pp)
            if total_workers > _MAX_REMOTE_WORKERS:
                return None
            parsed[tp_rank] = parsed_pp
    except (TypeError, ValueError, OverflowError):
        return None
    if (
        len(parsed) != len(raw)
        or set(parsed) != set(range(len(parsed)))
        or pp_ranks is None
        or pp_ranks != set(range(len(pp_ranks)))
    ):
        return None
    return parsed


def _has_remote_prefill_peer(params: dict[str, Any]) -> bool:
    return _parse_remote_worker_addrs(
        params.get("remote_worker_addrs")
    ) is not None or bool(params.get("remote_bootstrap_addr"))


@dataclass(slots=True)
class PullReqMeta:
    d_req_id: ReqId
    transfer_id: TransferId
    local_block_ids: list[list[int]]
    remote_engine_id: EngineId
    remote_bootstrap_addr: str | None = None
    # Set expire time to avoid infinitely sending requests.
    expire_time: float = float("inf")
    # Designed for one D pairing to multiple P
    pull_tasks_count: int = 0
    # A failure is sticky; still settle later peer results before releasing
    # destination blocks to prevent write-after-free from delayed peer writes.
    failed: bool = False
    num_external_tokens: int = 0
    remote_worker_addrs: dict[int, dict[int, str]] | None = None


@dataclass(slots=True)
class SendBlockMeta:
    p_req_id: ReqId
    transfer_id: TransferId
    local_block_ids: list[list[int]]
    ready: asyncio.Event
    expire_time: float = float("inf")
    need_send: int = 0
    sent: int = 0
    sending: int = 0
    # Set when the prefiller drops the transfer, so a connector whose peer
    # waits for these blocks stops waiting instead of running into its own
    # timeout.
    aborted: asyncio.Event = field(default_factory=asyncio.Event)
    kv_checksums: bytes | None = None
    cancelled: bool = False
    # Armed before request_finished(): completion is reported on commit.
    awaiting_commit: bool = False
    # Consumer workers currently sending or already served for this transfer.
    claimed_peers: set[PeerKey] = field(default_factory=set)


@dataclass(slots=True)
class LeaseHeartbeat:
    """Transfers that one P engine holds for this D engine under a lease."""

    remote_bootstrap_addr: str | None
    transfer_ids: list[TransferId]
    remote_worker_addrs: dict[int, dict[int, str]] | None = None


class MooncakeConnectorMetadata(KVConnectorMetadata):
    def __init__(self):
        # Use (engine_id, dp_rank) to group reqs with same dp.
        # See comments in MooncakeBootstrapServer.
        self.reqs_to_recv: dict[EngineId, dict[ReqId, PullReqMeta]] = defaultdict(dict)
        self.reqs_to_send: dict[ReqId, tuple[TransferId, list[list[int]]]] = {}
        # P side: prompt blocks whose last prefill chunk runs this step, sent
        # once its forward completes; committed or cancelled after finish.
        self.reqs_to_arm: dict[ReqId, tuple[TransferId, list[list[int]]]] = {}
        self.reqs_to_commit: set[TransferId] = set()
        self.reqs_not_processed: set[TransferId] = set()
        # KV checksums of finished reqs_to_send, sent to D with their KV.
        self.kv_checksums: dict[ReqId, bytes] = {}
        # D side: lease renewals to send this step, by remote P engine.
        self.lease_heartbeats: dict[EngineId, LeaseHeartbeat] = {}
        self.requests: tuple[PushReqMeta, ...] = ()
        self.aborted_reqs: dict[ReqId, TransferId] = {}
        self.finished_req_ids: set[str] = set()
        self.preempted_req_ids: set[str] = set()

    def add_new_req(
        self,
        request_id: ReqId,
        local_block_ids: list[list[int]],
        kv_transfer_params: dict[str, Any],
        load_remote_cache: bool = True,
        num_external_tokens: int = 0,
    ):
        if load_remote_cache:
            transfer_id = kv_transfer_params["transfer_id"]
            remote_engine_id = kv_transfer_params["remote_engine_id"]
            self.reqs_to_recv[remote_engine_id][request_id] = PullReqMeta(
                d_req_id=request_id,
                local_block_ids=local_block_ids,
                remote_engine_id=remote_engine_id,
                remote_bootstrap_addr=kv_transfer_params.get("remote_bootstrap_addr"),
                transfer_id=transfer_id,
                num_external_tokens=num_external_tokens,
                remote_worker_addrs=_parse_remote_worker_addrs(
                    kv_transfer_params.get("remote_worker_addrs")
                ),
            )
        else:
            transfer_id = kv_transfer_params.get("transfer_id") or request_id
            self.reqs_to_send[request_id] = (transfer_id, local_block_ids)
