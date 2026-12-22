# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import msgspec
import pytest

from vllm.v1.kv_hints.actions import ClearPriority, Invalidate, SetPriority
from vllm.v1.kv_hints.fields import BlockHashes, OutputTokens, TokenRange

pytestmark = pytest.mark.cpu_test


_ACTION_FIELDS: dict[type, dict] = {
    SetPriority: {"priority": 50, "ttl_unit": "sec", "ttl_value": 60},
    ClearPriority: {},
    Invalidate: {},
}


def _payload(blocks: dict, action: type = SetPriority, **overrides) -> dict:
    return {
        "apply_at": "completion",
        "blocks": blocks,
        "location": "GPU",
        **_ACTION_FIELDS[action],
        **overrides,
    }


def _decode(payload: dict, action: type = SetPriority):
    return msgspec.convert(payload, type=action, strict=True)


@pytest.mark.parametrize("action", [SetPriority, ClearPriority, Invalidate])
@pytest.mark.parametrize(
    ("apply_at", "blocks", "expected"),
    [
        # Hand-written from the README example; no producer emits this action yet.
        (
            "admission",
            {"type": "block_hashes", "block_hashes": [7, 9]},
            BlockHashes(block_hashes=[7, 9]),
        ),
        (
            "completion",
            {"type": "token_range", "start": 0, "end": 1200},
            TokenRange(start=0, end=1200),
        ),
        ("completion", {"type": "output_tokens"}, OutputTokens()),
    ],
)
def test_each_blocks_type_decodes_at_its_allowed_hooks(
    action, apply_at, blocks, expected
):
    decoded = _decode(_payload(blocks, action, apply_at=apply_at), action)

    assert decoded.apply_at == apply_at
    assert decoded.blocks == expected


@pytest.mark.parametrize("action", [SetPriority, ClearPriority, Invalidate])
@pytest.mark.parametrize(
    "blocks", [{"type": "token_range", "start": 0}, {"type": "output_tokens"}]
)
def test_blocks_the_request_creates_are_rejected_at_admission(action, blocks):
    with pytest.raises(msgspec.ValidationError, match="apply_at: completion"):
        _decode(_payload(blocks, action, apply_at="admission"), action)


def test_block_hashes_keep_all_64_bits_from_json():
    # The wire carries hashes as JSON integers; values above 2^53 must survive.
    wire = b"[0, 9007199254740993, 18446744073709551615]"
    hashes = msgspec.json.decode(wire)
    action = _decode(_payload({"type": "block_hashes", "block_hashes": hashes}))

    assert action.blocks == BlockHashes(block_hashes=[0, 2**53 + 1, 2**64 - 1])


@pytest.mark.parametrize(("priority", "expected"), [(None, 1), (1, 1), (100, 100)])
def test_priority_is_optional_and_defaults_to_the_lowest(priority, expected):
    payload = _payload({"type": "output_tokens"}, priority=priority)
    if priority is None:
        del payload["priority"]

    assert _decode(payload).priority == expected


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param(
            _payload({"type": "output_tokens"}, apply_at="ingress"), id="apply-at"
        ),
        pytest.param(_payload({"type": "output_tokens"}, location="G1"), id="location"),
        pytest.param(_payload({"type": "output_tokens"}, priority=101), id="priority"),
        # 0 once meant release; a sender that still sends it must not get a hold.
        pytest.param(_payload({"type": "output_tokens"}, priority=0), id="priority-0"),
        pytest.param(_payload({"type": "output_tokens"}, ttl_value=0), id="ttl-value"),
        pytest.param(
            _payload({"type": "token_range", "start": 8, "end": 8}), id="empty-range"
        ),
        pytest.param(
            _payload({"type": "block_hashes", "block_hashes": []}), id="no-hashes"
        ),
        pytest.param(
            _payload({"type": "block_hashes", "block_hashes": [2**64]}),
            id="hash-over-64-bits",
        ),
        pytest.param(
            _payload({"type": "block_hashes", "block_hashes": [-1]}),
            id="negative-hash",
        ),
    ],
)
def test_payload_outside_the_contract_is_rejected(payload):
    with pytest.raises(msgspec.ValidationError):
        _decode(payload)
