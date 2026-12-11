# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Configure peer sharing and discover compatible instances."""

import ipaddress
import math
import queue
import sys
import threading
from dataclasses import dataclass, replace
from itertools import groupby
from time import monotonic
from typing import NamedTuple
from urllib.parse import urlsplit

import msgspec
import numpy as np

from vllm.logger import init_logger

from .config import _MAX_CONTROL_PORT, _MAX_SEEDS, PeerL1Config, tcp_address
from .data import PeerMemory
from .native import (
    _EVENT_BYTES,
    RPC_TIMEOUT_MS,
    DescriptorEpochChanged,
    PlacementReplica,
    ReplicaPeer,
    fetch_descriptor,
)

logger = init_logger(__name__)

MANIFEST_VERSION = 1
_MAX_MEMBERS = 256
# Reserve 25% above full snapshots in the relay backlog.
_MAX_INDEX_PEER_KEYS = sys.maxsize // (
    (_EVENT_BYTES + _EVENT_BYTES // 4) * _MAX_MEMBERS * _MAX_SEEDS
)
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
    feed: PlacementReplica | None = None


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


def _replacement_member(
    member: PeerMemory, manifest: Manifest, credential: bytes, timeout_ms: int
) -> PeerMemory:
    # A surviving seed can retain its DP handshake across a sibling restart.
    current = _read_manifest(member.endpoint, credential, timeout_ms)
    if (
        current.instance_id != manifest.instance_id
        or current.world_size != manifest.world_size
        or {(m.rank, m.endpoint) for m in current.members}
        != {(m.rank, m.endpoint) for m in manifest.members}
    ):
        raise ValueError("Peer L1 owner and seed disagree on membership.")
    live = next(m for m in current.members if m.rank == member.rank)
    if live.instance_id != member.instance_id or not 0 < live.epoch < 1 << 64:
        raise ValueError("Invalid replacement owner incarnation.")
    _verify_hello(live, credential, timeout_ms)
    return live


def fetch_manifest(
    seed: str,
    credential: bytes,
    timeout_ms: int,
    instances: dict[str, _VerifiedManifest],
    stop: threading.Event,
    *,
    probe: int | None = None,
) -> Manifest:
    manifest = _read_manifest(seed, credential, timeout_ms)
    if probe is not None and (
        not any(m.rank == 0 and m.endpoint == seed for m in manifest.members)
        or len({m.endpoint for m in manifest.members}) != len(manifest.members)
    ):
        raise ValueError("Peer L1 index registration requires a unique rank-zero seed.")
    owners = set()
    previous = instances.get(manifest.instance_id)
    verified = (
        {} if previous is None else {m.endpoint: m for m in previous.manifest.members}
    )
    members = list(manifest.members)
    probe_rank = (
        1 + probe % (manifest.world_size - 1)
        if probe is not None and manifest.world_size > 1
        else None
    )
    for i, member in enumerate(members):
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
        cached = verified.get(member.endpoint)
        if probe is not None:
            tcp_address(member.endpoint)
            if member.epoch >= 1 << 64:
                raise ValueError("Invalid Peer L1 owner epoch.")
        if cached == member and member.rank != probe_rank:
            continue
        try:
            _verify_hello(member, credential, timeout_ms)
        except DescriptorEpochChanged:
            if probe is None or member.rank == 0:
                raise
            members[i] = member = _replacement_member(
                member, manifest, credential, timeout_ms
            )
        except ConnectionError:
            if probe is not None and cached == member:
                continue
            raise
        if probe is not None and (
            member.handles
            or member.num_blocks <= 0
            or ReplicaPeer.from_member(member).peer_key_limit > _MAX_INDEX_PEER_KEYS
        ):
            raise ValueError("Invalid Peer L1 index owner descriptor.")
    if owners != set(range(manifest.world_size)):
        raise ValueError(
            "Peer L1 MEMBERS snapshot does not contain every rank in the instance."
        )
    return manifest if probe is None else replace(manifest, members=tuple(members))


class ReplicaResolver:
    """Keep superseded replicas alive until the scheduler adopts their replacement."""

    poll_interval = _DISCOVERY_POLL_S

    def __init__(
        self,
        peer_config: PeerL1Config,
        local: PeerMemory,
    ):
        self.peer_config = peer_config
        self.local = local
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._refresh_lock = threading.Lock()
        self._snapshot: RemoteSnapshot | None = None
        self._retired: list[RemoteSnapshot] = []
        self._claimed: set[int] = set()
        self._thread = threading.Thread(
            target=self._run, daemon=True, name="peer-resolver"
        )

    def start(self) -> None:
        self._thread.start()

    def snapshot(self) -> RemoteSnapshot | None:
        with self._lock:
            if self._snapshot is not None:
                self._claimed.add(self._snapshot.version)
            return self._snapshot

    def acknowledge(self, version: int) -> None:
        with self._lock:
            self._claimed = {version}

    def _replace(self, snapshot: RemoteSnapshot) -> None:
        with self._lock:
            if self._snapshot is not None:
                self._retired.append(self._snapshot)
            self._snapshot = snapshot

    def _reap(self) -> None:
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
        return {part.replica for s in snapshots for part in s.instances} | {
            s.feed for s in snapshots if s.feed is not None
        }

    def refresh(self) -> None:
        with self._refresh_lock:
            self._refresh()
            self._reap()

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
            snapshots = self._retired.copy()
            if self._snapshot is not None:
                snapshots.append(self._snapshot)
            for replica in self._replicas(snapshots):
                replica.close()


class Resolver(ReplicaResolver):
    def __init__(
        self,
        peer_config: PeerL1Config,
        local: PeerMemory,
        timeout_ms: int = RPC_TIMEOUT_MS,
    ):
        super().__init__(peer_config, local)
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
            self._replace(
                RemoteSnapshot(
                    1 if current is None else current.version + 1,
                    members,
                    tuple(instances),
                )
            )

    def _refresh(self) -> None:
        self._refresh_instances(monotonic())
        self._publish_snapshot()


class CandidateReplicas:
    """Query local and remote placement replicas in scheduler peer order."""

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

    def pin_window(self, peer: int) -> int:
        replica, index = self._peers[peer]
        return replica.pin_window(index)

    def query(self, peer_keys: list[bytes]) -> np.ndarray:
        return np.concatenate(
            [replica.query(peer_keys) for replica in self._replicas], axis=1
        )

    def capacity(self, peer: int) -> int:
        replica, index = self._peers[peer]
        return replica.capacity(index)

    def first_misses(
        self, peer_keys: list[bytes], starts: np.ndarray, peers: list[int]
    ) -> np.ndarray:
        result = np.empty(len(peers), dtype=np.int64)
        entries = (
            (position, *self._peers[peer]) for position, peer in enumerate(peers)
        )
        for replica, group in groupby(entries, key=lambda entry: entry[1]):
            positions, _, indices = zip(*group, strict=True)
            result[list(positions)] = replica.first_misses(
                peer_keys, starts, list(indices)
            )
        return result

    def try_query_any(self, peer_keys: list[bytes]) -> np.ndarray | None:
        result = np.zeros(len(peer_keys), dtype=np.uint8)
        for replica in self._replicas:
            hits = replica.try_query_any(peer_keys)
            if hits is None:
                return None
            result |= hits
        return result
