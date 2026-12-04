# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import msgspec
import pytest

from vllm.v1.kv_hints.actions import SetPriority
from vllm.v1.kv_hints.primitives import BlockHashes, OutputTokens, TokenRange

pytestmark = pytest.mark.cpu_test


def _payload(blocks: dict, **overrides) -> dict:
    return {
        "apply_at": "completion",
        "blocks": blocks,
        "location": "GPU",
        "priority": 50,
        "ttl_unit": "sec",
        "ttl_value": 60,
        **overrides,
    }


def _decode(payload: dict) -> SetPriority:
    return msgspec.convert(payload, type=SetPriority, strict=True)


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
            {"type": "block_hashes", "block_hashes": [7]},
            BlockHashes(block_hashes=[7]),
        ),
        (
            "completion",
            {"type": "token_range", "start": 0, "end": 1200},
            TokenRange(start=0, end=1200),
        ),
        (
            "completion",
            {"type": "token_range", "start": 1200, "end": None},
            TokenRange(start=1200, end=None),
        ),
        ("completion", {"type": "output_tokens"}, OutputTokens()),
    ],
)
def test_each_blocks_type_decodes_at_its_allowed_hooks(apply_at, blocks, expected):
    action = _decode(_payload(blocks, apply_at=apply_at))

    assert action.apply_at == apply_at
    assert action.blocks == expected


def test_block_hashes_keep_all_64_bits_from_json():
    # The wire carries hashes as JSON integers; values above 2^53 must survive.
    wire = b"[0, 9007199254740993, 18446744073709551615]"
    hashes = msgspec.json.decode(wire)
    action = _decode(_payload({"type": "block_hashes", "block_hashes": hashes}))

    assert action.blocks == BlockHashes(block_hashes=[0, 2**53 + 1, 2**64 - 1])


@pytest.mark.parametrize("location", ["GPU", "CPU", "STORAGE"])
def test_every_medium_is_a_valid_location(location):
    # Whether this engine serves a medium is the dispatcher's question, not the
    # schema's, so a valid CPU hint is not malformed.
    action = _decode(_payload({"type": "output_tokens"}, location=location))

    assert action.location == location


@pytest.mark.parametrize(("priority", "expected"), [(None, 1), (1, 1), (100, 100)])
def test_priority_is_optional_and_defaults_to_the_lowest(priority, expected):
    payload = _payload({"type": "output_tokens"}, priority=priority)
    if priority is None:
        del payload["priority"]

    assert _decode(payload).priority == expected


@pytest.mark.parametrize(
    ("unit", "value", "seconds"),
    [("sec", 600, 600.0), ("ms", 1500, 1.5), ("us", 250, 250e-6)],
)
def test_ttl_seconds_converts_each_unit(unit, value, seconds):
    action = _decode(
        _payload({"type": "output_tokens"}, ttl_unit=unit, ttl_value=value)
    )

    assert action.ttl_seconds == pytest.approx(seconds)


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param(
            _payload({"type": "token_range", "start": 0}, apply_at="admission"),
            id="token-range-at-admission",
        ),
        pytest.param(
            _payload({"type": "output_tokens"}, apply_at="admission"),
            id="output-tokens-at-admission",
        ),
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
