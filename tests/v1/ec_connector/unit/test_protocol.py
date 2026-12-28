# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import msgspec

from vllm.distributed.ec_transfer.ec_connector.cpu.p2p.protocol import (
    EC_CONNECTOR_VERSION,
    XferAck,
    XferReq,
    XferStatus,
    compute_ec_compatibility_hash,
)


def test_xferreq_roundtrip():
    req = XferReq(mm_hash="h1", compatibility_hash="c1", session_id="s1", request_id=7)
    data = msgspec.msgpack.encode(req)
    out = msgspec.msgpack.decode(data, type=XferReq)
    assert out.mm_hash == "h1"
    assert out.compatibility_hash == "c1"
    assert out.session_id == "s1"
    assert out.request_id == 7
    assert out.connector_version == EC_CONNECTOR_VERSION


def test_xferack_roundtrip_ok():
    ack = XferAck(
        mm_hash="h1",
        status=XferStatus.OK,
        session_id="s1",
        request_id=7,
        src_block_indices=[1, 2],
        agent_metadata=b"meta",
        mem_descriptor=b"desc",
    )
    out = msgspec.msgpack.decode(msgspec.msgpack.encode(ack), type=XferAck)
    assert out.status == XferStatus.OK
    assert out.session_id == "s1"
    assert out.request_id == 7
    assert out.src_block_indices == [1, 2]


def test_compat_hash_deterministic_and_sensitive():
    a = compute_ec_compatibility_hash("0.1", "m", "float16", 64)
    b = compute_ec_compatibility_hash("0.1", "m", "float16", 64)
    c = compute_ec_compatibility_hash("0.1", "m", "float16", 128)
    assert a == b
    assert a != c


def test_xferreq_always_serializes_connector_version_for_v3_decoders():
    """A pre-v4 producer whose XferReq defaults connector_version=3 must see
    EC_CONNECTOR_VERSION on the wire rather than its own default."""

    class _V3XferReq(msgspec.Struct, tag="req", omit_defaults=True):
        mm_hash: str
        compatibility_hash: str
        session_id: str = ""
        connector_version: int = 3

    req = XferReq(mm_hash="h1", compatibility_hash="c1", session_id="s1", request_id=1)
    wire = msgspec.msgpack.encode(req)
    v3_decoded = msgspec.msgpack.decode(wire, type=_V3XferReq)
    assert v3_decoded.connector_version == EC_CONNECTOR_VERSION
    assert v3_decoded.connector_version != 3
