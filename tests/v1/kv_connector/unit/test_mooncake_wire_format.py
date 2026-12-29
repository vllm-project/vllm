# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Wire-format contract tests for Mooncake P2P push and pull structs."""

import json

import msgspec
import pytest

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_utils import (
    RegisterWorkerPayload,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.protocol import (
    MooncakeLeaseHeartbeat,
    MooncakePullDone,
    MooncakePullDoneAck,
    MooncakePullReading,
    MooncakePullRequest,
    MooncakeXferMetadata,
    MooncakeXferResponse,
    MooncakeXferResponseStatus,
    PullMessage,
    TransferRegion,
)

pytestmark = pytest.mark.cpu_test

_ENCODER = msgspec.msgpack.Encoder()


def test_transfer_region_array_like_wire_contract():
    region = TransferRegion(
        layer_name="model.layers.0.self_attn.attn",
        base_addr=0x1000,
        block_stride=4096,
        page_size=2048,
        group_index=1,
        row_offset=512,
        span_offsets=(0, 1024),
        views={"k": (0, (1, 2, 4), (8, 4, 1))},
    )
    raw = _ENCODER.encode(region)
    decoded_generic = msgspec.msgpack.decode(raw)
    assert isinstance(decoded_generic, list)
    assert len(decoded_generic) == 8
    # Positional field-order golden check (array_like=True relies on index order).
    assert decoded_generic[0] == "model.layers.0.self_attn.attn"
    assert decoded_generic[1] == 0x1000
    assert decoded_generic[2] == 4096
    assert decoded_generic[3] == 2048
    assert decoded_generic[4] == 1
    assert decoded_generic[5] == 512
    assert decoded_generic[6] == [0, 1024]
    assert decoded_generic[7] == {"k": [0, [1, 2, 4], [8, 4, 1]]}
    decoded = msgspec.msgpack.decode(raw, type=TransferRegion)
    assert decoded == region

    # Older peer payload omitting optional trailing fields must still decode.
    legacy_raw = _ENCODER.encode(["l0", 0x1000, 1024, 1024])
    legacy = msgspec.msgpack.decode(legacy_raw, type=TransferRegion)
    assert legacy == TransferRegion("l0", 0x1000, 1024, 1024)


def test_heartbeat_and_pull_tagged_union_are_disjoint():
    """Lease heartbeat payloads must not decode as PullMessage and vice versa."""
    hb_raw = _ENCODER.encode(MooncakeLeaseHeartbeat(lease_transfer_ids=["t1"]))
    pull_decoder = msgspec.msgpack.Decoder(PullMessage)
    with pytest.raises(msgspec.DecodeError):
        pull_decoder.decode(hb_raw)

    pull_raw = _ENCODER.encode(
        MooncakePullDone(engine_id="d0", tp_rank=0, pp_rank=0, transfer_ids=["t1"])
    )
    assert msgspec.msgpack.decode(pull_raw, type=MooncakeLeaseHeartbeat) == (
        MooncakeLeaseHeartbeat(lease_transfer_ids=[])
    )


def test_push_response_status_and_minimal_bytes():
    assert MooncakeXferResponseStatus.FINISH == 0
    assert MooncakeXferResponseStatus.CONTINUE == 1
    assert MooncakeXferResponseStatus.ERROR == 2
    assert MooncakeXferResponseStatus.LAYOUT_MISS == 3

    expected = bytes.fromhex("81a673746174757300")
    resp = MooncakeXferResponse(status=MooncakeXferResponseStatus.FINISH)
    assert _ENCODER.encode(resp) == expected
    assert msgspec.msgpack.decode(expected, type=MooncakeXferResponse) == resp


def test_xfer_metadata_and_response_roundtrip():
    region = TransferRegion("l0", 0x2000, 1024, 1024)
    meta = MooncakeXferMetadata(
        remote_hostname="10.0.0.1",
        remote_port=5555,
        remote_tp_size=2,
        remote_tp_rank=1,
        req_blocks={"r1": ("t1", [[1, 2]])},
        regions=[region],
        remote_pp_size=2,
        layout_id=99,
        requires_draft_context_kv=True,
        read_lease_timeout_s=30.0,
        remote_engine_id="eng-0",
        remote_pp_rank=1,
        remote_pcp_rank=0,
        remote_pcp_size=2,
        cache_specs={"l0": "spec"},
        logical_block_size=16,
        physical_blocks_per_group=[1],
        protocol_version=1,
        req_num_external_tokens={"r1": 32},
    )
    resp = MooncakeXferResponse(
        status=MooncakeXferResponseStatus.CONTINUE,
        ok_reqs=["r1"],
        metadata=meta,
        layout_id=99,
        covered_layers=["l0"],
        kv_checksums={"r1": b"\x01\x02\x03\x04"},
    )
    raw = _ENCODER.encode(resp)
    assert msgspec.msgpack.decode(raw, type=MooncakeXferResponse) == resp


def test_lease_heartbeat_wire_contract():
    hb = MooncakeLeaseHeartbeat(lease_transfer_ids=["t1", "t2"])
    raw = _ENCODER.encode(hb)
    assert msgspec.msgpack.decode(raw, type=MooncakeLeaseHeartbeat) == hb

    # Non-heartbeat wire payload decodes to an empty heartbeat list.
    non_hb = _ENCODER.encode(
        MooncakeXferResponse(status=MooncakeXferResponseStatus.FINISH)
    )
    decoded = msgspec.msgpack.decode(non_hb, type=MooncakeLeaseHeartbeat)
    assert decoded.lease_transfer_ids == []


def test_pull_wire_structs_and_tagged_union():
    req = MooncakePullRequest(
        engine_id="d0",
        tp_rank=0,
        tp_size=2,
        pp_rank=0,
        pp_size=1,
        reqs={"r1": ("t1", True)},
        want_regions=True,
    )
    reading = MooncakePullReading(
        engine_id="d0", tp_rank=0, pp_rank=0, transfer_ids=["t1"]
    )
    done = MooncakePullDone(engine_id="d0", tp_rank=0, pp_rank=0, transfer_ids=["t1"])
    ack = MooncakePullDoneAck(transfer_ids=["t"])

    pull_decoder = msgspec.msgpack.Decoder(PullMessage)
    for msg, expected_kind in (
        (req, "read"),
        (reading, "reading"),
        (done, "done"),
    ):
        raw = _ENCODER.encode(msg)
        assert msgspec.msgpack.decode(raw)["kind"] == expected_kind
        assert pull_decoder.decode(raw) == msg

    expected_ack = bytes.fromhex(
        "82a46b696e64a8646f6e655f61636bac7472616e736665725f69647391a174"
    )
    assert _ENCODER.encode(ack) == expected_ack
    assert msgspec.msgpack.decode(expected_ack, type=MooncakePullDoneAck) == ack
    with pytest.raises(msgspec.ValidationError):
        pull_decoder.decode(expected_ack)
    with pytest.raises(msgspec.ValidationError):
        msgspec.msgpack.decode(expected_ack, type=MooncakeXferResponse)


def test_register_worker_payload_json_contract():
    payload = RegisterWorkerPayload(
        engine_id="p0",
        dp_rank=0,
        tp_rank=1,
        pp_rank=0,
        addr="tcp://127.0.0.1:12345",
    )
    raw = json.dumps(payload.model_dump())
    assert json.loads(raw) == {
        "engine_id": "p0",
        "dp_rank": 0,
        "tp_rank": 1,
        "pp_rank": 0,
        "addr": "tcp://127.0.0.1:12345",
    }
    assert RegisterWorkerPayload.model_validate_json(raw) == payload
