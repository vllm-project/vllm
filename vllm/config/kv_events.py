# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


import ipaddress
from typing import TYPE_CHECKING, Any, Literal

from vllm.config.utils import config
from vllm.utils.network_utils import split_zmq_path

if TYPE_CHECKING:
    from vllm.config.parallel import ParallelConfig
else:
    ParallelConfig = Any


def _canonicalize_bind_host(host: str) -> tuple[str, int | None]:
    """Return (canonical_host, ip_version_or_None), unwrapping IPv4-mapped IPv6."""
    if host == "*":
        return "*", None
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return host.lower(), None
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    return str(addr), addr.version


def _bind_hosts_overlap(host_a: str, host_b: str) -> bool:
    """Whether two TCP bind hosts can collide on the same local port."""
    norm_a, ver_a = _canonicalize_bind_host(host_a)
    norm_b, ver_b = _canonicalize_bind_host(host_b)
    if norm_a == norm_b:
        return True
    if norm_a in ("*", "::") or norm_b in ("*", "::"):
        return True
    if norm_a == "0.0.0.0":
        return ver_b != 6
    if norm_b == "0.0.0.0":
        return ver_a != 6
    return False


@config
class PublisherConfig:
    """Transport settings shared by all cache event publishers.

    Subclasses add the switch that gates the events they publish and override
    `enable_events`, which resolves `publisher` to "null" when they are off.
    """

    publisher: Literal["null", "zmq"] = None  # type: ignore[assignment]
    """The publisher to use for publishing cache events. Can be "null", "zmq".
    """

    endpoint: str = "tcp://*:5557"
    """The zmq endpoint to use for publishing cache events.
    """

    replay_endpoint: str | None = None
    """The zmq endpoint to use for replaying cache events.
    """

    buffer_steps: int = 10_000
    """The number of steps to cache for replay endpoint. Will only save
    events from the last N steps for the replay endpoint.

    The replay socket's send high-water mark is 2 * (buffer_steps + 1).
    """

    hwm: int = 100_000
    """The zmq high water mark for the event publisher. After queueing N events,
    events will start dropping if the consumer is not keeping up.
    """

    max_queue_size: int = 100_000
    """The maximum number of events to queue while waiting for publishing.
    """

    topic: str = ""
    """The topic to use for the event publisher. Consumers can subscribe to
    this topic to receive events.
    """

    @property
    def enable_events(self) -> bool:
        """Whether the events gated by this config are enabled."""
        return True

    def __post_init__(self):
        if self.publisher is None:
            self.publisher = "zmq" if self.enable_events else "null"

    def verify_with_parallel_config(self, parallel_config: ParallelConfig) -> None:
        """Reject event endpoints that collide or overflow across local DP ranks."""
        local_rank = max(parallel_config.data_parallel_rank_local or 0, 0)
        local_size = max(parallel_config.data_parallel_size_local, local_rank + 1)
        self.verify_with_dp_ports(
            data_parallel_size=parallel_config.data_parallel_size,
            data_parallel_size_local=local_size,
            data_parallel_rank=parallel_config.data_parallel_rank,
        )

    def verify_with_dp_ports(
        self,
        *,
        data_parallel_size: int,
        data_parallel_size_local: int,
        data_parallel_rank: int = 0,
    ) -> None:
        """Reject ZMQ event endpoints that overflow or collide across local DP ranks."""
        if not self.enable_events or self.publisher != "zmq":
            return

        max_dp_rank = max(data_parallel_size - 1, data_parallel_rank, 0)
        parsed_tcp: dict[str, tuple[str, int]] = {}
        for field_name, ep in (
            ("endpoint", self.endpoint),
            ("replay_endpoint", self.replay_endpoint),
        ):
            if ep is None:
                continue
            if ep.startswith("ipc://") and max_dp_rank > 0:
                raise ValueError(
                    f"Event publisher {field_name} ({ep!r}) does not support "
                    "ipc:// with data_parallel_size > 1; use tcp:// or inproc://."
                )
            if ep.startswith("tcp://"):
                _, host, port_str = split_zmq_path(ep)
                port = int(port_str)
                if port != 0 and port + max_dp_rank > 65535:
                    raise ValueError(
                        f"Event publisher {field_name} ({ep!r}) port {port} "
                        f"overflows TCP port 65535 for DP rank {max_dp_rank} "
                        f"({port + max_dp_rank} > 65535)."
                    )
                parsed_tcp[field_name] = (host, port)

        if self.replay_endpoint is None:
            return

        # Mirror ZmqEventPublisher._is_bind_endpoint: only bind-mode pub
        # endpoints can collide locally with the bound replay socket.
        if not (
            "*" in self.endpoint
            or "::" in self.endpoint
            or self.endpoint.startswith(("ipc://", "inproc://"))
        ):
            return

        if self.endpoint.startswith(("inproc://", "ipc://")):
            if self.endpoint == self.replay_endpoint:
                raise ValueError(
                    f"Event publisher endpoint ({self.endpoint!r}) and "
                    f"replay_endpoint ({self.replay_endpoint!r}) must be "
                    "distinct."
                )
            return

        if "endpoint" not in parsed_tcp or "replay_endpoint" not in parsed_tcp:
            return

        local_dp_size = max(data_parallel_size_local, 1)
        pub_host, pub_port = parsed_tcp["endpoint"]
        replay_host, replay_port = parsed_tcp["replay_endpoint"]
        if pub_port == 0 or replay_port == 0:
            return

        if not _bind_hosts_overlap(pub_host, replay_host):
            return

        if abs(replay_port - pub_port) < local_dp_size:
            min_replay_port = pub_port + local_dp_size
            suggestion = (
                f" (for example, replay_endpoint port >= {min_replay_port})"
                if min_replay_port + max_dp_rank <= 65535
                else ""
            )
            raise ValueError(
                f"Event publisher endpoint ({self.endpoint!r}) and "
                f"replay_endpoint ({self.replay_endpoint!r}) ports collide "
                f"across {local_dp_size} local DP rank(s): each rank offsets "
                "both ports by its DP rank, so the ports must be at least "
                f"{local_dp_size} apart{suggestion}."
            )


@config
class _KVEventsToggle:
    """The original first positional argument of `KVEventsConfig`."""

    enable_kv_cache_events: bool = False
    """If True, enable KV cache events for tracking block storage and removal.
    Events can be published externally by zmq using the event publisher config.
    """


@config
class KVEventsConfig(PublisherConfig, _KVEventsToggle):
    """Configuration for KV event publishing."""

    _frontend_endpoint: str | None = None
    """Private address the Rust frontend reads events from, bound in addition
    to `endpoint`. Set from the engine's startup handshake, not by users."""

    snapshot_endpoint: str | None = None
    """The zmq ROUTER endpoint that serves snapshots of the current KV cache
    state, so a consumer that starts late can catch up and then follow the live
    stream. Setting it also adds a publisher identity to every live batch and
    sends an empty batch every second while idle. See the KV event snapshots
    docs for the protocol.
    """

    snapshot_max_blocks: int = 1_000_000
    """The most block records the snapshot recorder keeps, and separately the
    most live block references across all tiers. Going over either stops
    snapshots until the engine restarts.
    """

    snapshot_max_response_bytes: int = 256 * 1024 * 1024
    """The most encoded bytes in one snapshot reply. A larger snapshot stops
    snapshots until the engine restarts.
    """

    # Dataclasses collect base fields in reverse MRO, so the toggle stays first.
    @property
    def enable_events(self) -> bool:
        return self.enable_kv_cache_events
