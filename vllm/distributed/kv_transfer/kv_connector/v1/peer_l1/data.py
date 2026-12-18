# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Serializable peer memory descriptions and scheduler/worker messages."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorHandshakeMetadata,
    KVConnectorMetadata,
    KVConnectorWorkerMetadata,
)

RDMA_LEASE_S = 30.0


@dataclass(frozen=True)
class Grant:
    endpoint: str
    epoch: int
    sequence: int
    sent_at: float
    remaining_s: float


if TYPE_CHECKING:
    PeerRole = Literal["full", "decode"]
else:
    # Discovery filters unsupported roles per member after decoding the manifest.
    PeerRole = str

# Group, then layer in spec order, then (offset, block stride, length) in bytes.
Geometry = tuple[tuple[tuple[tuple[int, int, int], ...], ...], ...]


@dataclass(frozen=True)
class PeerMemory:
    rank: int
    endpoint: str
    kv_events_endpoint: str
    epoch: int
    host: str
    compatibility: str
    num_blocks: int
    geometry: Geometry
    # IPC handles are exported once per receiver, then removed before scheduling.
    handles: dict[int, tuple[Any, ...]] = field(repr=False)
    ipc_endpoint: str = ""
    instance_id: str = ""
    kv_compatibility_id: str = ""
    hash_settings: str = ""
    rdma: bytes = field(default=b"", repr=False)
    rdma_transport: str = ""
    lease_s: float = RDMA_LEASE_S
    role: PeerRole = "full"
    layout: str = "LBNHC"
    backing_bytes: int = 0


@dataclass
class PeerHandshake(KVConnectorHandshakeMetadata):
    members: list[PeerMemory]
    credential: bytes = field(default=b"", repr=False)


@dataclass(frozen=True)
class CopyJob:
    peer: int
    # (cache group, source block, destination block).
    blocks: tuple[tuple[int, int, int], ...]
    grant: Grant | None = None
    request_id: str = ""
    memory: PeerMemory | None = None


@dataclass
class PeerMetadata(KVConnectorMetadata):
    step: int
    jobs: tuple[CopyJob, ...] = ()


@dataclass
class PeerWorkerMetadata(KVConnectorWorkerMetadata):
    completed_step: int
    quarantined: dict[str, tuple[int, ...]] = field(default_factory=dict)
    retired: list[tuple[str, int, int]] = field(default_factory=list)
    drained: set[str] = field(default_factory=set)
    failed_peers: set[str] = field(default_factory=set)
    successful_peers: dict[str, float] = field(default_factory=dict)

    def aggregate(self, other: KVConnectorWorkerMetadata) -> "PeerWorkerMetadata":
        if not isinstance(other, PeerWorkerMetadata):
            raise TypeError("Peer L1 can only aggregate PeerWorkerMetadata.")
        return PeerWorkerMetadata(
            completed_step=min(self.completed_step, other.completed_step),
            quarantined={**self.quarantined, **other.quarantined},
            retired=self.retired + other.retired,
            drained=self.drained | other.drained,
            failed_peers=self.failed_peers | other.failed_peers,
            successful_peers={
                key: max(
                    self.successful_peers.get(key, float("-inf")),
                    other.successful_peers.get(key, float("-inf")),
                )
                for key in self.successful_peers.keys() | other.successful_peers.keys()
            },
        )
