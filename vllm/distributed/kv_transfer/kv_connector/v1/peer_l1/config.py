# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Configure peer sharing."""

import hashlib
import ipaddress
import math
import os
from dataclasses import dataclass, field
from typing import Any, cast
from urllib.parse import urlsplit

import regex as re

from vllm.config import VllmConfig
from vllm.distributed.kv_events import ZmqEventPublisher

from .data import PeerRole
from .transport import transport_loader

# Bound inactivity after the first RDMA post.
_DEFAULT_READ_TIMEOUT_S = 1.0
MIN_GAIN_BLOCKS = 4

_MAX_CONTROL_PORT = 65535
_MAX_SEEDS = 128


def tcp_address(endpoint: str) -> tuple[str, int]:
    parsed = urlsplit(endpoint)
    host, port = parsed.hostname or "", parsed.port
    ip = ipaddress.ip_address(host)
    authority = f"[{host}]" if ip.version == 6 else host
    if (
        ip.is_unspecified
        or port is None
        or not 0 < port <= _MAX_CONTROL_PORT
        or endpoint != f"tcp://{authority}:{port}"
    ):
        raise ValueError("Expected a numeric TCP endpoint.")
    return host, port


def feed_endpoint(endpoint: str) -> str:
    _, port = tcp_address(endpoint)
    if port == _MAX_CONTROL_PORT:
        raise ValueError("index_endpoint must leave room for its PUB port.")
    return f"{endpoint.rsplit(':', 1)[0]}:{port + 1}"


def rebuild_sliding_window_enabled(options: dict[str, Any]) -> bool:
    enabled = options.get("rebuild_sliding_window", False)
    if not isinstance(enabled, bool):
        raise ValueError("rebuild_sliding_window must be a JSON boolean.")
    return enabled


@dataclass(frozen=True)
class PeerL1Config:
    """An empty instance ID selects IPC within the local DP group."""

    instance_id: str = ""
    kv_compatibility_id: str = ""
    host: str = ""
    port: int = 0
    seeds: tuple[str, ...] = ()
    credential: bytes = field(default=b"", repr=False)
    role: PeerRole = "full"
    rdma_transport: str | None = None
    protected_cap_blocks: int | None = None
    timeout_s: float = _DEFAULT_READ_TIMEOUT_S
    index_endpoint: str = ""

    @classmethod
    def from_options(cls, options: dict[str, Any]) -> "PeerL1Config":
        allowed = {
            "role",
            "instance_id",
            "kv_compatibility_id",
            "control_host",
            "control_port",
            "peer_seeds",
            "index_endpoint",
            "shared_secret_env",
            "rdma_transport",
            "protected_cap_blocks",
            "read_timeout_s",
            "rebuild_sliding_window",
        }
        unknown = options.keys() - allowed
        if unknown:
            raise ValueError(
                "PeerL1Connector does not support the following options: "
                f"{', '.join(sorted(unknown))}."
            )
        rebuild_sliding_window_enabled(options)
        secret = ""
        secret_env = str(options.get("shared_secret_env", ""))
        if secret_env:
            secret = os.environ.get(secret_env, "")
            if not secret:
                raise ValueError(
                    "shared_secret_env must name an environment variable with a "
                    "nonempty value."
                )
        if options.get("control_host") and not secret_env:
            raise ValueError("control_host requires shared_secret_env.")
        result = cls(
            index_endpoint=options.get("index_endpoint", ""),
            instance_id=str(options.get("instance_id", "")),
            kv_compatibility_id=str(options.get("kv_compatibility_id", "")),
            host=str(options.get("control_host", "")),
            port=int(options.get("control_port", 0)),
            seeds=tuple(options.get("peer_seeds", ())),
            credential=hashlib.sha256(secret.encode()).digest() if secret else b"",
            role=cast(PeerRole, str(options.get("role", "full"))),
            rdma_transport=options.get("rdma_transport"),
            protected_cap_blocks=(
                int(options["protected_cap_blocks"])
                if "protected_cap_blocks" in options
                else None
            ),
            timeout_s=float(options.get("read_timeout_s", _DEFAULT_READ_TIMEOUT_S)),
        )
        if result.role not in ("full", "decode"):
            raise ValueError("role must be full or decode.")
        if result.protected_cap_blocks is not None and result.protected_cap_blocks < 0:
            raise ValueError("protected_cap_blocks must be nonnegative.")
        if not math.isfinite(result.timeout_s) or result.timeout_s <= 0:
            raise ValueError("read_timeout_s must be finite and positive.")
        if result.rdma_transport is not None:
            transport_loader(result.rdma_transport)
        cross_instance = bool(result.instance_id or result.kv_compatibility_id)
        if "index_endpoint" in options:
            if not isinstance(result.index_endpoint, str) or not result.index_endpoint:
                raise ValueError("index_endpoint must be a nonempty TCP endpoint.")
            feed_endpoint(result.index_endpoint)
            if result.rdma_transport and not cross_instance:
                raise ValueError(
                    "An indexed RDMA transport requires cross-instance IDs."
                )
            if result.seeds:
                raise ValueError("Omit peer_seeds when using index_endpoint.")
        elif result.host or result.port or result.seeds:
            cross_instance = True
        if cross_instance or result.index_endpoint:
            if cross_instance and not (
                result.instance_id and result.kv_compatibility_id
            ):
                raise ValueError(
                    "PeerL1Connector requires instance_id, kv_compatibility_id, "
                    f"control_host and a control_port from 1 to {_MAX_CONTROL_PORT} "
                    "for cross-instance sharing."
                )
            if not result.host or not 0 < result.port <= _MAX_CONTROL_PORT:
                raise ValueError(
                    "Peer L1 TCP requires control_host and a valid control_port."
                )
            address = ipaddress.ip_address(result.host)
            if address.version == 6:
                raise ValueError(
                    "control_host must be IPv4 for the KV events publisher."
                )
            if address.is_unspecified:
                raise ValueError(
                    "control_host must be a numeric IP address reachable by peers."
                )
            if len(result.seeds) > _MAX_SEEDS or not all(
                isinstance(seed, str) and seed.startswith("tcp://")
                for seed in result.seeds
            ):
                raise ValueError("peer_seeds must contain at most 128 TCP endpoints.")
        return result

    def endpoint(self, rank: int) -> str:
        port = self.port + rank
        if not 0 < port <= _MAX_CONTROL_PORT:
            raise ValueError(
                "control_port must leave room for each rank's control port."
            )
        return f"tcp://{self.host}:{port}"


def kv_events_endpoint(config: VllmConfig, control_host: str) -> str:
    events = config.kv_events_config
    if not events or not events.enable_kv_cache_events or events.publisher != "zmq":
        raise ValueError(
            "PeerL1Connector requires --kv-events-config with "
            'enable_kv_cache_events=true and publisher="zmq".'
        )
    port = re.fullmatch(r"tcp://\*:([0-9]{1,5})", events.endpoint)
    index = config.parallel_config.data_parallel_index
    if not port or not 0 < int(port[1]) <= 65535 - index:
        raise ValueError(
            "PeerL1Connector requires a fixed --kv-events-config endpoint "
            "tcp://*:<port> with a valid port for each DP rank."
        )
    endpoint = ZmqEventPublisher.offset_endpoint_port(events.endpoint, index)
    assert endpoint is not None
    return endpoint.replace("*", control_host or "127.0.0.1")
