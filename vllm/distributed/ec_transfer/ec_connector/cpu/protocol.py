# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler-side wire types for the ECCPUConnector.

Two peer-to-peer message types exchanged between consumer and producer over
ZMQ (XferReq, XferAck) plus a peer-compatibility fingerprint
(compute_ec_compatibility_hash) sent on every XferReq so a producer refuses
to serve a mismatched peer.
"""

import enum
import hashlib
import json

import msgspec

# Bump when the wire format or tensor/block layout changes in a
# backward-incompatible way. Peers reject mismatched versions.
EC_CONNECTOR_VERSION: int = 4


class XferStatus(enum.IntEnum):
    """Outcome the producer reports for an XferReq."""

    OK = 0
    NACK_MISSING = 1  # producer no longer holds the encoding
    NACK_INCOMPAT = 2  # peer-compatibility hash mismatch
    NACK_VERSION = 3  # connector wire-version mismatch
    NACK_INTERNAL = 4  # producer hit an unexpected error
    NACK_NOT_READY = 5  # announced, but its GPU->mmap save has not landed yet


# The producer expects a retryable condition to clear on its own, so the
# consumer re-requests the read rather than giving up on the encoding.
RETRYABLE_NACKS = frozenset((XferStatus.NACK_NOT_READY,))
# Ordinary outcomes rather than signs of a broken peer.
EXPECTED_NACKS = RETRYABLE_NACKS | {XferStatus.NACK_MISSING}


class XferReq(  # type: ignore[call-arg]
    msgspec.Struct,
    tag="req",
):
    """Consumer → Producer: I want to READ mm_hash; pin it and tell me where.

    omit_defaults is intentionally left off so connector_version is always
    serialized on the wire; otherwise a pre-v4 producer decoding an omitted
    connector_version would assume its own default (v3) instead of returning
    NACK_VERSION.
    """

    mm_hash: str
    compatibility_hash: str
    # Consumer's session identity. Together with request_id and mm_hash it
    # uniquely identifies this transfer attempt on both sides: the producer
    # keys its active grants by (session_id, request_id, mm_hash), and the
    # NIXL notif_msg carries the same tuple.
    session_id: str = ""
    request_id: int = 0
    connector_version: int = EC_CONNECTOR_VERSION
    # A speculative reader has not seen the producer's layout announcement.
    # Only grant the READ if the actual encoder output matches its reservation.
    expected_shape: tuple[int, int] | None = None


class XferAck(  # type: ignore[call-arg]
    msgspec.Struct,
    tag="ack",
    omit_defaults=True,
):
    """Producer → Consumer: response to an XferReq.

    On status == OK: producer has pinned source blocks and returns their
    indices plus fresh NIXL metadata for the consumer to register and READ.
    On any NACK_*: optional fields are empty; consumer falls back to local encode.
    """

    mm_hash: str
    status: XferStatus
    # Consumer's session_id and request_id echoed back from XferReq on every
    # response (OK and NACK) so the consumer can drop stale replies from timed-
    # out attempts and build a per-grant completion notif_msg.
    session_id: str = ""
    request_id: int = 0
    src_block_indices: list[int] = []
    agent_metadata: bytes = b""
    mem_descriptor: bytes = b""


def compute_ec_compatibility_hash(
    vllm_version: str,
    model: str,
    dtype: str,
    block_size_bytes: int,
) -> str:
    """Peer-compatibility fingerprint over the four factors that determine
    byte-layout compatibility. Producer NACKs any XferReq whose hash differs.
    """
    factors = json.dumps(
        [vllm_version, model, dtype, block_size_bytes],
        separators=(",", ":"),
    )
    return hashlib.sha256(factors.encode("utf-8")).hexdigest()
