# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Configure peer sharing and discover compatible instances."""

import ipaddress
import math
import queue
import threading
from dataclasses import dataclass
from time import monotonic
from typing import NamedTuple
from urllib.parse import urlsplit

import msgspec

from vllm.logger import init_logger

from .config import _MAX_CONTROL_PORT, _MAX_SEEDS, PeerL1Config, tcp_address
from .data import PeerMemory
from .placement import PlacementListener, PlacementReplica, PlacementSlot
from .session import RPC_TIMEOUT_MS, fetch_descriptor

logger = init_logger(__name__)

MANIFEST_VERSION = 1
_MAX_MEMBERS = 256
_INITIAL_RETRY_S = 0.05
_MAX_RETRY_S = 5.0
_REFRESH_S = 1.0
# Keep the last verified manifest through transient outages.
_MANIFEST_TTL_S = 10.0
_DISCOVERY_POLL_S = 0.02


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
            or not 0 < endpoint.port <= _MAX_CONTROL_PORT
        ):
            return False
        events = urlsplit(remote.kv_events_endpoint)
        if (
            not events.port
            or remote.kv_events_endpoint != f"tcp://{endpoint.hostname}:{events.port}"
        ):
            return False
        ipaddress.IPv4Address(endpoint.hostname or "")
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
        and not remote.ipc_endpoint
        and not remote.handles
    )


@dataclass(frozen=True)
class RemoteSnapshot:
    version: int
    members: tuple[PeerMemory, ...]
    slots: tuple[PlacementSlot, ...]


class _Retry(NamedTuple):
    at: float
    delay: float


class _VerifiedManifest(NamedTuple):
    manifest: Manifest
    verified_at: float


def _read_manifest(seed: str, credential: bytes, timeout_ms: int) -> Manifest:
    raw = fetch_descriptor(
        seed,
        0,
        members=True,
        credential=credential,
        timeout_ms=timeout_ms,
    )
    manifest = msgspec.json.decode(raw, type=Manifest)
    if (
        manifest.schema_version != MANIFEST_VERSION
        or not manifest.instance_id
        or not 0 < len(manifest.members) <= _MAX_MEMBERS
        or manifest.world_size != len(manifest.members)
    ):
        raise ValueError("Peer L1 MEMBERS snapshot is unsupported or incomplete.")
    return manifest


def _verify_hello(member: PeerMemory, credential: bytes, timeout_ms: int) -> None:
    raw = fetch_descriptor(
        member.endpoint, member.epoch, credential=credential, timeout_ms=timeout_ms
    )
    if msgspec.json.decode(raw, type=PeerMemory) != member:
        raise ValueError("Peer L1 owner descriptor differs from its membership entry.")


def fetch_manifest(
    seed: str,
    credential: bytes,
    timeout_ms: int,
    instances: dict[str, _VerifiedManifest],
    stop: threading.Event,
    *,
    index_registration: bool = False,
) -> Manifest:
    manifest = _read_manifest(seed, credential, timeout_ms)
    if index_registration and (
        not any(m.rank == 0 and m.endpoint == seed for m in manifest.members)
        or len({m.endpoint for m in manifest.members}) != len(manifest.members)
    ):
        raise ValueError("Peer L1 index registration requires a unique rank-zero seed.")
    owners = set()
    previous = instances.get(manifest.instance_id)
    verified = (
        {} if previous is None else {m.endpoint: m for m in previous.manifest.members}
    )
    for member in manifest.members:
        if stop.is_set():
            raise ConnectionError("Peer L1 resolver is closing.")
        if (
            member.instance_id != manifest.instance_id
            or member.rank in owners
            or member.epoch <= 0
        ):
            raise ValueError(
                "Peer L1 MEMBERS snapshot contains a mismatched instance, "
                "duplicate rank, or invalid epoch."
            )
        owners.add(member.rank)
        if verified.get(member.endpoint) == member:
            continue
        if index_registration:
            control_host, _ = tcp_address(member.endpoint)
            events_host, _ = tcp_address(member.kv_events_endpoint)
            if (
                member.epoch >= 1 << 64
                or events_host != control_host
                or member.handles
                or member.ipc_endpoint
                or member.num_blocks <= 0
            ):
                raise ValueError("Invalid Peer L1 index owner descriptor.")
        _verify_hello(member, credential, timeout_ms)
    if owners != set(range(manifest.world_size)):
        raise ValueError(
            "Peer L1 MEMBERS snapshot does not contain every rank in the instance."
        )
    return manifest


class ReplicaResolver:
    poll_interval = _DISCOVERY_POLL_S

    def __init__(
        self,
        peer_config: PeerL1Config,
        local: PeerMemory,
        listener: PlacementListener,
    ):
        self.peer_config = peer_config
        self.local = local
        self.listener = listener
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._refresh_lock = threading.Lock()
        self._snapshot: RemoteSnapshot | None = None
        self._thread = threading.Thread(
            target=self._run, daemon=True, name="peer-resolver"
        )

    def start(self) -> None:
        self._thread.start()

    def snapshot(self) -> RemoteSnapshot | None:
        with self._lock:
            return self._snapshot

    def _subscribe(
        self, members: tuple[PeerMemory, ...], slots: tuple[PlacementSlot, ...]
    ) -> None:
        self.listener.set_remotes(slots)

    def _publish_members(self, members: tuple[PeerMemory, ...]) -> None:
        with self._lock:
            current = self._snapshot
        previous = (
            {
                (m.endpoint, m.epoch, m.kv_events_endpoint): slot
                for m, slot in zip(current.members, current.slots, strict=True)
            }
            if current is not None
            else {}
        )
        keys = [(m.endpoint, m.epoch, m.kv_events_endpoint) for m in members]
        new = [key for key in keys if key not in previous]
        replica = PlacementReplica(len(new))
        for i, key in enumerate(new):
            previous[key] = PlacementSlot(key[2], replica, i)
        slots = tuple(previous[key] for key in keys)
        self._subscribe(members, slots)
        with self._lock:
            self._snapshot = RemoteSnapshot(
                1 if current is None else current.version + 1,
                members,
                tuple(slots),
            )

    def refresh(self) -> None:
        with self._refresh_lock:
            self._refresh()

    def _refresh(self) -> None:
        raise NotImplementedError

    def _run(self) -> None:
        while not self._stop.is_set():
            self.refresh()
            self._stop.wait(self.poll_interval)

    def close(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join()
        with self._refresh_lock:
            self._subscribe((), ())


class Resolver(ReplicaResolver):
    def __init__(
        self,
        peer_config: PeerL1Config,
        local: PeerMemory,
        listener: PlacementListener,
        timeout_ms: int = RPC_TIMEOUT_MS,
    ):
        super().__init__(peer_config, local, listener)
        self.timeout_ms = timeout_ms
        self._next: dict[str, _Retry] = {}
        self._invalidated: queue.SimpleQueue[str] = queue.SimpleQueue()
        self._instances: dict[str, _VerifiedManifest] = {}
        self._endpoint_instances: dict[str, str] = {}
        self._rotations: dict[str, int] = {}

    def invalidate(self, endpoint: str) -> None:
        self._invalidated.put(endpoint)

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
                manifest = fetch_manifest(
                    seed,
                    self.peer_config.credential,
                    self.timeout_ms,
                    self._instances,
                    self._stop,
                )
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
                    "Peer L1 could not retrieve the MEMBERS snapshot. endpoint=%s "
                    "reason=%s",
                    seed,
                    exc,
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

    def _refresh(self) -> None:
        self._refresh_instances(monotonic())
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
        if members != (() if self._snapshot is None else self._snapshot.members):
            self._publish_members(members)


class CandidateReplicas(PlacementReplica):
    """Address surviving placement columns in current scheduler peer order."""

    def __init__(self, local: PlacementReplica, slots: tuple[PlacementSlot, ...]):
        self.slots = local.slots + [slot.replica.slots[slot.index] for slot in slots]
