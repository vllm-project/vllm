# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import msgspec

from vllm.distributed.kv_transfer.kv_connector.v1.compression import BufferSpan

if TYPE_CHECKING:
    from zmq.asyncio import Socket

from ..metadata import ReqId, TransferId
from ..protocol import MooncakeXferMetadata


class CompressionSessionOpen(  # type: ignore[call-arg]
    msgspec.Struct, tag=True, frozen=True
):
    metadata: MooncakeXferMetadata
    nonce: str = ""
    profile: str = ""


class CompressionSessionOpened(  # type: ignore[call-arg]
    msgspec.Struct, tag=True, frozen=True
):
    logical_block_count: int
    total_chunks: int
    error: str | None = None
    profile: str = ""


class CompressionChunkPull(  # type: ignore[call-arg]
    msgspec.Struct, tag=True, frozen=True
):
    transfer_id: TransferId
    d_req_id: ReqId
    chunk_id: int
    buffers: tuple[BufferSpan, ...]
    nonce: str = ""


class CompressionChunkReady(  # type: ignore[call-arg]
    msgspec.Struct, tag=True, frozen=True
):
    chunk_id: int
    lengths: tuple[int, ...] = ()
    descriptor: bytes = b""
    error: str | None = None


class CompressionAbort(  # type: ignore[call-arg]
    msgspec.Struct, tag=True, frozen=True
):
    transfer_id: TransferId
    d_req_id: ReqId
    reason: str
    nonce: str = ""


class CompressionAbortAck(  # type: ignore[call-arg]
    msgspec.Struct, tag=True, frozen=True
):
    transfer_id: TransferId
    d_req_id: ReqId
    nonce: str
    error: str | None = None


CompressionRequest = CompressionSessionOpen | CompressionChunkPull | CompressionAbort
CompressionResponse = (
    CompressionSessionOpened | CompressionChunkReady | CompressionAbortAck
)


async def wait_for_abort_ack(
    socket: Socket,
    decoder: msgspec.msgpack.Decoder,
    abort: CompressionAbort,
    timeout: float,
) -> None:
    """Wait for the producer to confirm that it has drained the session."""
    async with asyncio.timeout(timeout):
        while True:
            reply = decoder.decode(await socket.recv())
            # Replies to operations issued before Abort can already be queued.
            if isinstance(reply, (CompressionSessionOpened, CompressionChunkReady)):
                continue
            if (
                isinstance(reply, CompressionAbortAck)
                and reply.transfer_id == abort.transfer_id
                and reply.d_req_id == abort.d_req_id
                and reply.nonce == abort.nonce
                and not reply.error
            ):
                return
            raise RuntimeError("Producer did not acknowledge safe session cancellation")
