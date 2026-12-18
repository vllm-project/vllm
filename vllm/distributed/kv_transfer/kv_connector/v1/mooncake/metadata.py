# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.utils import EngineId
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorHandshakeMetadata,
    KVConnectorMetadata,
)

ReqId = str  # Internal scheduler request ID
TransferId = str  # KV transfer coordination ID (shared by P/D)
WorkerKey = tuple[str, int, int, int]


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


def _parse_remote_worker_addrs(raw: Any) -> dict[int, dict[int, str]] | None:
    """Validate and normalize `{tp_rank: {pp_rank: worker_addr}}`."""
    if not isinstance(raw, dict) or not raw:
        return None
    parsed: dict[int, dict[int, str]] = {}
    try:
        for tp_key, pp_map in raw.items():
            if isinstance(tp_key, bool):
                return None
            tp_rank = int(tp_key)
            if tp_rank < 0 or not isinstance(pp_map, dict) or not pp_map:
                return None
            parsed_pp: dict[int, str] = {}
            for pp_key, addr in pp_map.items():
                if isinstance(pp_key, bool):
                    return None
                pp_rank = int(pp_key)
                if pp_rank < 0 or not isinstance(addr, str) or not addr:
                    return None
                parsed_pp[pp_rank] = addr
            if len(parsed_pp) != len(pp_map):
                return None
            parsed[tp_rank] = parsed_pp
    except (TypeError, ValueError):
        return None
    if len(parsed) != len(raw) or set(parsed) != set(range(len(parsed))):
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


def _get_kv_lease_duration(kv_transfer_config: KVTransferConfig) -> float | None:
    """Return `kv_lease_duration` in seconds, or None when leases are off."""
    duration = kv_transfer_config.get_from_extra_config("kv_lease_duration", None)
    if duration is None:
        return None
    duration = float(duration)
    if duration <= 0:
        raise ValueError(f"kv_lease_duration must be positive, got {duration}.")
    return duration


def _use_layerwise(config: KVTransferConfig | None) -> bool:
    assert config is not None
    mode = config.get_from_extra_config("transfer_mode", "request")
    if mode not in ("request", "layerwise"):
        raise ValueError("Mooncake transfer_mode must be request or layerwise")
    return mode == "layerwise"


def _get_layerwise_transfer_interval(config: KVTransferConfig) -> int:
    interval = config.get_from_extra_config("layerwise_transfer_interval", 1)
    if type(interval) is not int or interval < 1:
        raise ValueError(
            "Mooncake layerwise_transfer_interval must be a positive integer"
        )
    return interval
