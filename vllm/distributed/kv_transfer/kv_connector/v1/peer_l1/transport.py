# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker transport interfaces for reading registered peer memory."""

from abc import ABC, abstractmethod
from collections.abc import Callable
from enum import Enum
from typing import ClassVar, Protocol

import torch

from .ranges import ByteRanges


class ReadState(Enum):
    PENDING = "pending"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class ReadBatch(Protocol):
    """The I/O and model threads can poll a submitted batch without blocking."""

    def state(self) -> ReadState:
        """A failed batch may have DMA in flight. A successful batch has drained."""
        ...

    def drained(self) -> bool:
        """Return whether DMA has finished accessing the batch."""
        ...


class RemoteSession(Protocol):
    """Prepare and post reads for one owner on the RDMA I/O thread."""

    def prepare(self, ranges: ByteRanges) -> ReadBatch: ...

    def post(self, batch: ReadBatch) -> None:
        """Post a prepared batch.

        An exception can follow a partial post, so the caller must retain the source and
        target resources.
        """
        ...


class PeerReadTransport(ABC):
    """Register KV memory at startup and open remote sessions on the I/O thread."""

    name: ClassVar[str]
    max_ranges_per_post: ClassVar[int]
    max_range_bytes: ClassVar[int]
    max_bytes_per_post: ClassVar[int]
    max_outstanding_posts: ClassVar[int]
    max_outstanding_bytes: ClassVar[int]

    @classmethod
    @abstractmethod
    def available(cls) -> bool: ...

    @abstractmethod
    def __init__(self, storage: torch.UntypedStorage, host: str) -> None: ...

    @abstractmethod
    def advertisement(self) -> bytes: ...

    @abstractmethod
    def open(self, advertisement: bytes) -> RemoteSession: ...

    @abstractmethod
    def close(self) -> None:
        """Keep registrations alive for remote reads that may outlast the worker
        transport.
        """
        ...


def _mori_transport() -> type[PeerReadTransport]:
    from .transports.mori import MoRITransport

    return MoRITransport


TRANSPORTS: dict[str, Callable[[], type[PeerReadTransport]]] = {"mori": _mori_transport}


def transport_loader(name: str) -> Callable[[], type[PeerReadTransport]]:
    if name not in TRANSPORTS:
        raise ValueError(
            f"rdma_transport={name!r} is unknown. Choose one of {list(TRANSPORTS)}."
        )
    return TRANSPORTS[name]


def get_transport(name: str | None = None) -> type[PeerReadTransport]:
    if name is not None:
        cls = transport_loader(name)()
        if not cls.available():
            raise RuntimeError(
                f"rdma_transport={name!r} is unavailable. Check its dependencies."
            )
        return cls
    available = []
    for load in TRANSPORTS.values():
        cls = load()
        if cls.available():
            available.append(cls)
    if len(available) != 1:
        raise RuntimeError(
            "PeerL1Connector could not select an RDMA transport. Check the "
            "dependencies and set rdma_transport to an available implementation. "
            f"available={[cls.name for cls in available]}, "
            f"registered={list(TRANSPORTS)}"
        )
    return available[0]
