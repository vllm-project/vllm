# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Wire-format contract tests for Mooncake P2P push and pull structs."""

import msgspec
import pytest

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.protocol import (
    MooncakeLeaseHeartbeat,
    MooncakePullDone,
    MooncakePullDoneAck,
    MooncakePullReading,
    MooncakePullRequest,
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
    assert decoded_generic == [
        "model.layers.0.self_attn.attn",
        0x1000,
        4096,
        2048,
        1,
        512,
        [0, 1024],
        {"k": [0, [1, 2, 4], [8, 4, 1]]},
    ]
    assert msgspec.msgpack.decode(raw, type=TransferRegion) == region

    # Older peer payload omitting optional trailing fields must still decode.
    legacy_raw = _ENCODER.encode(["l0", 0x1000, 1024, 1024])
    assert msgspec.msgpack.decode(legacy_raw, type=TransferRegion) == TransferRegion(
        "l0", 0x1000, 1024, 1024
    )


def test_heartbeat_and_pull_wire_disjointness():
    """Lease heartbeats must never decode as PullMessage and non-heartbeats
    must decode to empty lease_transfer_ids."""
    hb = MooncakeLeaseHeartbeat(lease_transfer_ids=["t1", "t2"])
    hb_raw = _ENCODER.encode(hb)
    assert msgspec.msgpack.decode(hb_raw, type=MooncakeLeaseHeartbeat) == hb

    pull_decoder = msgspec.msgpack.Decoder(PullMessage)
    with pytest.raises(msgspec.DecodeError):
        pull_decoder.decode(hb_raw)

    for non_hb in (
        MooncakePullDone(engine_id="d0", tp_rank=0, pp_rank=0, transfer_ids=["t1"]),
        MooncakeXferResponse(status=MooncakeXferResponseStatus.FINISH),
    ):
        decoded = msgspec.msgpack.decode(
            _ENCODER.encode(non_hb), type=MooncakeLeaseHeartbeat
        )
        assert decoded.lease_transfer_ids == []


def test_push_response_status_and_minimal_bytes():
    assert MooncakeXferResponseStatus.FINISH == 0
    assert MooncakeXferResponseStatus.CONTINUE == 1
    assert MooncakeXferResponseStatus.ERROR == 2
    assert MooncakeXferResponseStatus.LAYOUT_MISS == 3

    expected = bytes.fromhex("81a673746174757300")
    resp = MooncakeXferResponse(status=MooncakeXferResponseStatus.FINISH)
    assert _ENCODER.encode(resp) == expected
    assert msgspec.msgpack.decode(expected, type=MooncakeXferResponse) == resp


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
    for msg, expected_kind in ((req, "read"), (reading, "reading"), (done, "done")):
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
