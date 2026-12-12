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

from .session import Grant

if TYPE_CHECKING:
    PeerRole = Literal["full", "decode"]
else:
    # Discovery filters unsupported roles per member after decoding the manifest.
    PeerRole = str


@dataclass(frozen=True)
class TensorGeometry:
    layers: tuple[int, ...]
    offset: int
    layer_stride: int
    block_stride: int
    runs: tuple[tuple[int, int], ...]  # (Offset from block zero, size in bytes).
    page_bytes: int


@dataclass(frozen=True)
class PeerMemory:
    rank: int
    endpoint: str
    epoch: int
    host: str
    compatibility: str
    num_blocks: int
    geometry: tuple[tuple[TensorGeometry, ...], ...]
    # IPC handles are exported once per receiver, then removed before scheduling.
    handles: dict[int, tuple[Any, ...]] = field(repr=False)
    instance_id: str = ""
    kv_compatibility_id: str = ""
    hash_settings: str = ""
    rdma: bytes = field(default=b"", repr=False)
    rdma_transport: str = ""
    lease_s: float = 1.0
    role: PeerRole = "full"
    layout: str = "LBNHC"
    backing_bytes: int = 0


@dataclass
class PeerHandshake(KVConnectorHandshakeMetadata):
    members: list[PeerMemory]
    credential: bytes = field(default=b"", repr=False)


@dataclass(frozen=True)
class CopyJob:
    peer: int | str
    grant: Grant
    # (cache group, source block, destination block).
    blocks: tuple[tuple[int, int, int], ...]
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
    drained: set[str] = field(default_factory=set)
    failed_peers: set[str] = field(default_factory=set)
    successful_peers: dict[str, float] = field(default_factory=dict)

    def aggregate(self, other: KVConnectorWorkerMetadata) -> "PeerWorkerMetadata":
        if not isinstance(other, PeerWorkerMetadata):
            raise TypeError("Peer L1 can only aggregate PeerWorkerMetadata.")
        return PeerWorkerMetadata(
            completed_step=min(self.completed_step, other.completed_step),
            quarantined={**self.quarantined, **other.quarantined},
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
