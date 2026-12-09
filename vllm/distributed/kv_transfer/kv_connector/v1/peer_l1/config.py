# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Configure peer sharing."""

import hashlib
import ipaddress
import math
import os
from dataclasses import dataclass, field
from typing import Any

import regex as re

from vllm.config import VllmConfig
from vllm.distributed.kv_events import ZmqEventPublisher

from .transport import transport_loader

# Bound inactivity after the first RDMA post.
_DEFAULT_READ_TIMEOUT_S = 1.0
MIN_GAIN_BLOCKS = 4

_MAX_CONTROL_PORT = 65535
_MAX_SEEDS = 128


@dataclass(frozen=True)
class PeerL1Config:
    """An empty instance ID selects IPC within the local DP group."""

    instance_id: str = ""
    kv_compatibility_id: str = ""
    host: str = ""
    port: int = 0
    seeds: tuple[str, ...] = ()
    credential: bytes = field(default=b"", repr=False)
    rdma_transport: str | None = None
    timeout_s: float = _DEFAULT_READ_TIMEOUT_S

    @classmethod
    def from_options(cls, options: dict[str, Any]) -> "PeerL1Config":
        allowed = {
            "instance_id",
            "kv_compatibility_id",
            "control_host",
            "control_port",
            "peer_seeds",
            "shared_secret_env",
            "rdma_transport",
            "read_timeout_s",
        }
        unknown = options.keys() - allowed
        if unknown:
            raise ValueError(
                "PeerL1Connector does not support the following options: "
                f"{', '.join(sorted(unknown))}."
            )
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
            instance_id=str(options.get("instance_id", "")),
            kv_compatibility_id=str(options.get("kv_compatibility_id", "")),
            host=str(options.get("control_host", "")),
            port=int(options.get("control_port", 0)),
            seeds=tuple(options.get("peer_seeds", ())),
            credential=hashlib.sha256(secret.encode()).digest() if secret else b"",
            rdma_transport=options.get("rdma_transport"),
            timeout_s=float(options.get("read_timeout_s", _DEFAULT_READ_TIMEOUT_S)),
        )
        if not math.isfinite(result.timeout_s) or result.timeout_s <= 0:
            raise ValueError("read_timeout_s must be finite and positive.")
        if result.rdma_transport is not None:
            transport_loader(result.rdma_transport)
        configured = (
            result.instance_id
            or result.kv_compatibility_id
            or result.host
            or result.port
            or result.seeds
        )
        if configured:
            if not (
                result.instance_id
                and result.kv_compatibility_id
                and result.host
                and 0 < result.port <= _MAX_CONTROL_PORT
            ):
                raise ValueError(
                    "PeerL1Connector requires instance_id, kv_compatibility_id, "
                    f"control_host and a control_port from 1 to {_MAX_CONTROL_PORT} "
                    "for cross-instance sharing."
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
