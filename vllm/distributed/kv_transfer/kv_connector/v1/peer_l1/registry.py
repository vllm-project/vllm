# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Validated instance settings and scheduler-process background peer discovery."""

import hashlib
import ipaddress
import math
import os
import queue
import threading
from dataclasses import dataclass, field
from itertools import groupby
from time import monotonic
from typing import Any, NamedTuple, cast
from urllib.parse import urlsplit

import msgspec
import numpy as np

from vllm.logger import init_logger

from .data import PeerMemory, PeerRole
from .native import IPC_LEASE_MS, RPC_TIMEOUT_MS, PlacementReplica, description
from .transport import transport_loader

logger = init_logger(__name__)

# Bound inactivity after the first RDMA post.
_DEFAULT_READ_TIMEOUT_S = 1.0
RDMA_LEASE_MS = 30000
MIN_GAIN_BLOCKS = 4


# Identify the membership payload format at discovery.
MANIFEST_VERSION = 1
# Leave room above the configured base for per-rank port pairs.
_MAX_BASE_PORT = 65000
# Reserve the next TCP port for subscriptions.
_MAX_CONTROL_PORT = 65535
# Bound the number of seed groups queried per refresh.
_MAX_SEEDS = 128
# Bound membership verification and the combined placement snapshot.
_MAX_MEMBERS = 256
# Retry transient failures promptly.
_INITIAL_RETRY_S = 0.05
# Limit backoff when an instance stays unavailable.
_MAX_RETRY_S = 5.0
# Refresh healthy instances once a second.
_REFRESH_S = 1.0
# Keep the last verified manifest through transient outages.
_MANIFEST_TTL_S = 10.0
# Check invalidations between scheduled refreshes.
_DISCOVERY_POLL_S = 0.02


def rebuild_sliding_window_enabled(options: dict[str, Any]) -> bool:
    enabled = options.get("rebuild_sliding_window", False)
    if not isinstance(enabled, bool):
        raise ValueError("rebuild_sliding_window must be a JSON boolean")
    return enabled


@dataclass(frozen=True)
class PeerL1Config:
    """Hold immutable sharing settings in each scheduler and worker process.

    An empty instance ID selects same-instance IPC; explicit instances require
    compatible identity, control endpoints and a shared credential.
    """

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

    @property
    def lease_ms(self) -> int:
        return RDMA_LEASE_MS if self.instance_id else IPC_LEASE_MS

    @classmethod
    def from_options(cls, options: dict[str, Any]) -> "PeerL1Config":
        """Validate public options and read the configured inherited secret."""
        allowed = {
            "role",
            "instance_id",
            "kv_compatibility_id",
            "control_host",
            "control_port",
            "peer_seeds",
            "shared_secret_env",
            "rdma_transport",
            "protected_cap_blocks",
            "read_timeout_s",
            "rebuild_sliding_window",
        }
        unknown = options.keys() - allowed
        if unknown:
            raise ValueError(f"Unknown peer L1 options: {', '.join(sorted(unknown))}")
        rebuild_sliding_window_enabled(options)
        secret = ""
        secret_env = str(options.get("shared_secret_env", ""))
        if secret_env:
            secret = os.environ.get(secret_env, "")
            if not secret:
                raise ValueError("Peer shared_secret_env is not set")
        if options.get("control_host") and not secret_env:
            raise ValueError("Peer L1 control_host requires shared_secret_env")
        result = cls(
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
            raise ValueError("Peer L1 role must be full or decode")
        if result.protected_cap_blocks is not None and result.protected_cap_blocks < 0:
            raise ValueError("Peer L1 protected_cap_blocks must be nonnegative")
        if not math.isfinite(result.timeout_s) or result.timeout_s <= 0:
            raise ValueError("Peer L1 read_timeout_s must be finite and positive")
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
                and 0 < result.port < _MAX_BASE_PORT
            ):
                raise ValueError(
                    "Cross-instance peers require instance_id, kv_compatibility_id, "
                    "control_host and control_port"
                )
            if ipaddress.ip_address(result.host).is_unspecified:
                raise ValueError(
                    "control_host must be an advertised, reachable numeric IP"
                )
            if len(result.seeds) > _MAX_SEEDS or not all(
                isinstance(seed, str) and seed.startswith("tcp://")
                for seed in result.seeds
            ):
                raise ValueError("peer_seeds must contain at most 128 TCP endpoints")
        return result

    def endpoint(self, rank: int) -> str:
        host = f"[{self.host}]" if ":" in self.host else self.host
        port = self.port + 2 * rank
        if not 0 < port < _MAX_CONTROL_PORT:
            raise ValueError(
                "Peer control/subscription ports exceed the TCP port range"
            )
        return f"tcp://{host}:{port}"


@dataclass(frozen=True)
class Manifest:
    schema_version: int
    instance_id: str
    members: tuple[PeerMemory, ...]
    world_size: int


def compatible(local: PeerMemory, remote: PeerMemory) -> bool:
    try:
        endpoint = urlsplit(remote.endpoint)
        if (
            endpoint.scheme != "tcp"
            or endpoint.port is None
            or not 0 < endpoint.port < _MAX_CONTROL_PORT
        ):
            return False
        ipaddress.ip_address(endpoint.hostname or "")
    except ValueError:
        return False
    return bool(
        local.kv_compatibility_id
        and remote.role in ("full", "decode")
        and (local.role != "decode" or remote.role == "full")
        and local.kv_compatibility_id == remote.kv_compatibility_id
        and local.compatibility == remote.compatibility
        and local.hash_settings == remote.hash_settings
        and remote.rdma
        and local.rdma_transport == remote.rdma_transport
        and remote.num_blocks > 1
        and remote.epoch > 0
        and math.isfinite(remote.lease_s)
        and remote.lease_s > 0
        and remote.endpoint.startswith("tcp://")
        and not remote.handles
    )


@dataclass(frozen=True)
class InstanceReplica:
    members: tuple[PeerMemory, ...]
    replica: PlacementReplica


@dataclass(frozen=True)
class RemoteSnapshot:
    version: int
    members: tuple[PeerMemory, ...]
    instances: tuple[InstanceReplica, ...]


class _Retry(NamedTuple):
    at: float
    delay: float


class _VerifiedManifest(NamedTuple):
    manifest: Manifest
    verified_at: float


class Resolver:
    """Discover compatible owners off the scheduler's request path.

    The Python discovery thread performs bounded RPCs and swaps snapshots under
    `_lock`; the scheduler claims a snapshot until it adopts its replacement.
    """

    def __init__(
        self,
        peer_config: PeerL1Config,
        local: PeerMemory,
        timeout_ms: int = RPC_TIMEOUT_MS,
    ):
        self.peer_config = peer_config
        self.local = local
        self.timeout_ms = timeout_ms
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._refresh_lock = threading.Lock()
        self._snapshot: RemoteSnapshot | None = None
        self._retired: list[RemoteSnapshot] = []
        self._claimed: set[int] = set()
        self._next: dict[str, _Retry] = {}
        self._invalidated: queue.SimpleQueue[str] = queue.SimpleQueue()
        self._instances: dict[str, _VerifiedManifest] = {}
        self._endpoint_instances: dict[str, str] = {}
        self._rotations: dict[str, int] = {}
        self._thread = threading.Thread(
            target=self._run, daemon=True, name="peer-resolver"
        )

    def start(self) -> None:
        self._thread.start()

    def snapshot(self) -> RemoteSnapshot | None:
        """Claim the current replica under a short lock without network I/O."""
        with self._lock:
            if self._snapshot is not None:
                self._claimed.add(self._snapshot.version)
            return self._snapshot

    def acknowledge(self, version: int) -> None:
        """Keep the adopted version claimed and allow older replicas to close."""
        with self._lock:
            self._claimed = {version}

    def invalidate(self, endpoint: str) -> None:
        """Queue an early discovery retry without network I/O on the scheduler."""
        self._invalidated.put(endpoint)

    def _fetch(self, seed: str) -> Manifest:
        raw = description(
            seed,
            0,
            members=True,
            credential=self.peer_config.credential,
            timeout_ms=self.timeout_ms,
        )
        manifest = msgspec.json.decode(raw, type=Manifest)
        if (
            manifest.schema_version != MANIFEST_VERSION
            or not manifest.instance_id
            or not 0 < len(manifest.members) <= _MAX_MEMBERS
            or manifest.world_size != len(manifest.members)
        ):
            raise ValueError("Unsupported or incomplete MEMBERS snapshot")
        owners = set()
        previous = self._instances.get(manifest.instance_id)
        verified = (
            {}
            if previous is None
            else {m.endpoint: m for m in previous.manifest.members}
        )
        for member in manifest.members:
            if self._stop.is_set():
                raise ConnectionError("Resolver is closing")
            if (
                member.instance_id != manifest.instance_id
                or member.rank in owners
                or member.epoch <= 0
            ):
                raise ValueError("Inconsistent MEMBERS snapshot")
            owners.add(member.rank)
            if verified.get(member.endpoint) == member:
                continue
            hello = description(
                member.endpoint,
                member.epoch,
                credential=self.peer_config.credential,
                timeout_ms=self.timeout_ms,
            )
            if msgspec.json.decode(hello, type=PeerMemory) != member:
                raise ValueError("HELLO differs from MEMBERS")
        if owners != set(range(manifest.world_size)):
            raise ValueError("MEMBERS ranks are not a complete instance")
        return manifest

    def _refresh_instances(self, now: float) -> None:
        while True:
            try:
                endpoint = self._invalidated.get_nowait()
                self._next.pop(self._endpoint_instances.get(endpoint, endpoint), None)
            except queue.Empty:
                break
        groups: dict[str, list[str]] = {}
        for seed in self.peer_config.seeds:
            groups.setdefault(self._endpoint_instances.get(seed, seed), []).append(seed)
        for manifest, _ in self._instances.values():
            groups.setdefault(manifest.instance_id, []).extend(
                m.endpoint for m in manifest.members
            )
        attempted: set[str] = set()
        for key, endpoints in list(groups.items())[:_MAX_SEEDS]:
            if self._stop.is_set():
                break
            endpoints = list(dict.fromkeys(endpoints))
            if key in attempted or any(
                self._endpoint_instances.get(e) in attempted for e in endpoints
            ):
                continue
            at, delay = self._next.get(key, _Retry(0.0, _INITIAL_RETRY_S))
            if now < at:
                continue
            attempted.add(key)
            rotation = self._rotations.get(key, 0)
            seed = endpoints[rotation % len(endpoints)]
            try:
                manifest = self._fetch(seed)
                attempted.add(manifest.instance_id)
                if manifest.instance_id != self.peer_config.instance_id:
                    self._instances[manifest.instance_id] = _VerifiedManifest(
                        manifest, now
                    )
                self._next[manifest.instance_id] = _Retry(
                    now + _REFRESH_S, _INITIAL_RETRY_S
                )
                self._rotations[manifest.instance_id] = rotation
                for endpoint in (seed, *(m.endpoint for m in manifest.members)):
                    self._endpoint_instances[endpoint] = manifest.instance_id
                if key != manifest.instance_id:
                    self._next.pop(key, None)
            except (ValueError, ConnectionError, RuntimeError) as exc:
                self._next[key] = _Retry(now + delay, min(_MAX_RETRY_S, delay * 2))
                self._rotations[key] = rotation + 1
                logger.debug(
                    "Peer MEMBERS unavailable endpoint=%s reason=%s", seed, exc
                )
        self._instances = {
            k: v
            for k, v in self._instances.items()
            if now - v.verified_at < _MANIFEST_TTL_S
        }
        active = (
            set(groups)
            | set(self._instances)
            | {
                self._endpoint_instances.get(seed, seed)
                for seed in self.peer_config.seeds
            }
        )
        self._next = {k: v for k, v in self._next.items() if k in active}

    def _publish_snapshot(self) -> None:
        members = tuple(
            sorted(
                (
                    member
                    for manifest, _ in self._instances.values()
                    for member in manifest.members
                    if compatible(self.local, member)
                ),
                key=lambda m: (m.instance_id, m.rank),
            )
        )
        members = members[:_MAX_MEMBERS]
        with self._lock:
            current = self._snapshot
        if members != (() if current is None else current.members):
            previous = (
                {}
                if current is None
                else {part.members[0].instance_id: part for part in current.instances}
            )
            instances = []
            created = []
            try:
                for instance, group in groupby(members, key=lambda m: m.instance_id):
                    group_members = tuple(group)
                    part = previous.get(instance)
                    if part is None or part.members != group_members:
                        replica = PlacementReplica.for_members(
                            group_members, self.peer_config.credential
                        )
                        created.append(replica)
                        part = InstanceReplica(group_members, replica)
                    instances.append(part)
            except Exception:
                for replica in created:
                    replica.close()
                raise
            with self._lock:
                if current is not None:
                    self._retired.append(current)
                self._snapshot = RemoteSnapshot(
                    1 if current is None else current.version + 1,
                    members,
                    tuple(instances),
                )
        with self._lock:
            retired = [s for s in self._retired if s.version not in self._claimed]
            self._retired = [s for s in self._retired if s.version in self._claimed]
            live = list(self._retired)
            if self._snapshot is not None:
                live.append(self._snapshot)
        for replica in self._replicas(retired) - self._replicas(live):
            replica.close()

    @staticmethod
    def _replicas(snapshots: list[RemoteSnapshot]) -> set[PlacementReplica]:
        return {part.replica for snapshot in snapshots for part in snapshot.instances}

    def refresh(self) -> None:
        """Serialize discovery; may block on multiple RPCs and replica shutdown."""
        with self._refresh_lock:
            self._refresh_instances(monotonic())
            self._publish_snapshot()

    def _run(self) -> None:
        while not self._stop.is_set():
            self.refresh()
            self._stop.wait(_DISCOVERY_POLL_S)

    def close(self) -> None:
        """Join discovery and close replicas after the scheduler stops querying them."""
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join()
        with self._refresh_lock:
            snapshots = self._retired.copy()
            if self._snapshot is not None:
                snapshots.append(self._snapshot)
            for replica in self._replicas(snapshots):
                replica.close()


class CandidateReplicas:
    """Present local and per-instance hints in sorted scheduler peer order."""

    def __init__(
        self,
        local: PlacementReplica,
        local_count: int,
        instances: tuple[InstanceReplica, ...],
    ):
        parts = ((local, local_count),) + tuple(
            (part.replica, len(part.members)) for part in instances
        )
        self._replicas = tuple(replica for replica, _ in parts)
        self._peers = [
            (replica, index) for replica, count in parts for index in range(count)
        ]

    def generation(self, peer: int) -> int:
        replica, index = self._peers[peer]
        return replica.generation(index)

    def window(self, peer: int) -> int:
        replica, index = self._peers[peer]
        return replica.window(index)

    def query(self, keys: list[bytes]) -> np.ndarray:
        return np.concatenate(
            [replica.query(keys) for replica in self._replicas], axis=1
        )

    def capacity(self, peer: int) -> int:
        replica, index = self._peers[peer]
        return replica.capacity(index)

    def first_misses(
        self, keys: list[bytes], starts: np.ndarray, peers: list[int]
    ) -> np.ndarray:
        result = np.empty(len(peers), dtype=np.int64)
        entries = (
            (position, *self._peers[peer]) for position, peer in enumerate(peers)
        )
        for replica, group in groupby(entries, key=lambda entry: entry[1]):
            positions, _, indices = zip(*group, strict=True)
            result[list(positions)] = replica.first_misses(keys, starts, list(indices))
        return result

    def try_query_any(self, keys: list[bytes]) -> np.ndarray | None:
        result = np.zeros(len(keys), dtype=np.uint8)
        for replica in self._replicas:
            hits = replica.try_query_any(keys)
            if hits is None:
                return None
            result |= hits
        return result
