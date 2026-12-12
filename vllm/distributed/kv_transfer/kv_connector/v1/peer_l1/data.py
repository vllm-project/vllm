# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Serializable peer memory descriptions and scheduler/worker messages."""

from dataclasses import dataclass, field
from typing import Any

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorHandshakeMetadata,
    KVConnectorMetadata,
    KVConnectorWorkerMetadata,
)

from .session import Grant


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
    hash_settings: str = ""
    layout: str = "LBNHC"
    backing_bytes: int = 0


@dataclass
class PeerHandshake(KVConnectorHandshakeMetadata):
    members: list[PeerMemory]
    credential: bytes = field(default=b"", repr=False)


@dataclass(frozen=True)
class CopyJob:
    peer: int
    grant: Grant
    # (cache group, source block, destination block).
    blocks: tuple[tuple[int, int, int], ...]


@dataclass
class PeerMetadata(KVConnectorMetadata):
    step: int
    jobs: tuple[CopyJob, ...] = ()


@dataclass
class PeerWorkerMetadata(KVConnectorWorkerMetadata):
    completed_step: int

    def aggregate(self, other: KVConnectorWorkerMetadata) -> "PeerWorkerMetadata":
        if not isinstance(other, PeerWorkerMetadata):
            raise TypeError("Peer L1 can only aggregate PeerWorkerMetadata.")
        return PeerWorkerMetadata(
            completed_step=min(self.completed_step, other.completed_step),
        )
