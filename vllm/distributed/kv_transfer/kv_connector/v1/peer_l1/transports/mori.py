# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MoRI-IO implementation of registered peer reads."""

import os
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

import msgspec
import torch

from ..ranges import ByteRanges
from ..transport import PeerReadTransport, ReadBatch, ReadState

# Identify the MoRI registration metadata format.
_ADVERTISEMENT_VERSION = 1


@dataclass(frozen=True)
class Advertisement:
    version: int
    engine: bytes
    memory: bytes


class MoRIBatch:
    """Keep owned submission arguments and status alive across both worker threads."""

    def __init__(self, status: Any, arguments: tuple[Any, ...]):
        self.status = status
        self.arguments = arguments

    def state(self) -> ReadState:
        if self.status.Succeeded():
            return ReadState.SUCCEEDED
        if self.status.Failed():
            return ReadState.FAILED
        return ReadState.PENDING

    def quiesced(self) -> bool:
        return self.status.Succeeded()


class MoRISession:
    """Prepare and post MoRI reads on the worker I/O thread.

    The session and remote memory descriptors are keep-alives for submissions.
    """

    def __init__(self, wrapper: Any, session: Any, memory: Any):
        self.wrapper = wrapper
        self.session = session
        self.memory = memory

    def prepare(self, ranges: ByteRanges) -> MoRIBatch:
        from mori import cpp

        engine = self.wrapper.moriio_engine
        assert engine is not None and self.wrapper.local_memory_registered
        status = cpp.TransferStatus()
        return MoRIBatch(
            status,
            (
                [self.wrapper.local_memory_metadata],
                [ranges.target.tolist()],
                [self.memory],
                [ranges.source.tolist()],
                [ranges.sizes.tolist()],
                [status],
                [engine.allocate_transfer_uid()],
            ),
        )

    def post(self, batch: ReadBatch) -> None:
        assert isinstance(batch, MoRIBatch)
        self.wrapper.moriio_engine._engine.BatchRead(*batch.arguments)


class MoRITransport(PeerReadTransport):
    """Register worker KV memory at startup and open MoRI sessions on its I/O thread."""

    name = "mori"
    max_ranges_per_post = 64
    max_range_bytes = 16 << 20
    max_bytes_per_post = 64 << 20
    max_outstanding_posts = 4
    max_outstanding_bytes = 128 << 20

    @classmethod
    def available(cls) -> bool:
        try:
            import mori.io  # noqa: F401
        except ImportError:
            return False
        return True

    def __init__(self, storage: torch.UntypedStorage, host: str) -> None:
        os.environ.setdefault("MORI_DISABLE_AUTO_XGMI", "1")
        if os.environ["MORI_DISABLE_AUTO_XGMI"] != "1":
            raise ValueError("RDMA peers require MORI_DISABLE_AUTO_XGMI=1")
        from mori.io import BackendType, IOEngine, IOEngineConfig

        from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_engine import (
            MoRIIOWrapper,
        )

        self.tensor = torch.empty(0, dtype=torch.uint8, device=storage.device).set_(
            storage, 0, (storage.nbytes(),), (1,)
        )
        self.engine = IOEngine(
            f"peer-l1-{uuid4().hex}", IOEngineConfig(host=host, port=0)
        )
        self.wrapper = MoRIIOWrapper(self.engine)
        self.wrapper.set_backend_type(BackendType.RDMA)
        memory = self.wrapper.register_local_tensor(self.tensor)
        self._advertisement = msgspec.json.encode(
            Advertisement(
                _ADVERTISEMENT_VERSION, self.wrapper.get_agent_metadata(), memory
            )
        )

    def advertisement(self) -> bytes:
        return self._advertisement

    def open(self, advertisement: bytes) -> MoRISession:
        advertised = msgspec.json.decode(advertisement, type=Advertisement)
        if advertised.version != _ADVERTISEMENT_VERSION:
            raise ValueError("Unsupported MoRI peer advertisement version")
        self.wrapper.register_remote_engine(advertised.engine)
        memory = self.wrapper.get_unpack_memory_metadata(advertised.memory)
        session = self.wrapper.build_session(self.wrapper.local_memory_metadata, memory)
        if session is None:
            raise RuntimeError("MoRI could not create an RDMA read session")
        return MoRISession(self.wrapper, session, memory)

    def close(self) -> None:
        # Published registrations cannot be revoked safely.
        pass
