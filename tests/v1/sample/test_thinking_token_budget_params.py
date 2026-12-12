# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.exceptions import VLLMValidationError
from vllm.sampling_params import (
    SamplingParams,
    validate_thinking_budget_mode,
    validate_thinking_token_budget,
)


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [
        (None, None),
        (-1, None),
        (10, 10),
        (0, 0),
    ],
)
def test_validate_thinking_token_budget(raw_value, expected):
    assert validate_thinking_token_budget(raw_value) == expected


def test_sampling_params_minus_one_normalizes_to_none():
    params = SamplingParams(thinking_token_budget=-1)
    assert params.thinking_token_budget is None


@pytest.mark.parametrize("invalid_budget", [-2, 0.6, 10.5, True])
def test_validate_thinking_token_budget_rejects_invalid(invalid_budget):
    with pytest.raises(VLLMValidationError, match="thinking_token_budget"):
        validate_thinking_token_budget(invalid_budget)


@pytest.mark.parametrize("invalid_budget", [-2, 0.6, 10.5])
def test_thinking_budget_invalid_budget_rejected(invalid_budget):
    with pytest.raises(VLLMValidationError, match="thinking_token_budget"):
        SamplingParams(thinking_token_budget=invalid_budget)


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [
        (None, "per_block"),
        ("per_block", "per_block"),
        ("total", "total"),
    ],
)
def test_validate_thinking_budget_mode(raw_value, expected):
    assert validate_thinking_budget_mode(raw_value) == expected


@pytest.mark.parametrize("invalid_mode", ["cumulative", "block", "", 0, True])
def test_validate_thinking_budget_mode_rejects_invalid(invalid_mode):
    with pytest.raises(VLLMValidationError, match="thinking_budget_mode"):
        validate_thinking_budget_mode(invalid_mode)


def test_sampling_params_thinking_budget_mode_defaults_and_roundtrip():
    import msgspec

    default_params = SamplingParams()
    assert default_params.thinking_budget_mode == "per_block"

    total_params = SamplingParams(
        thinking_token_budget=16,
        thinking_budget_mode="total",
    )
    assert total_params.thinking_budget_mode == "total"

    encoded = msgspec.msgpack.encode(total_params)
    decoded = msgspec.msgpack.decode(encoded, type=SamplingParams)
    assert decoded.thinking_token_budget == 16
    assert decoded.thinking_budget_mode == "total"

    from_opt = SamplingParams.from_optional(
        thinking_token_budget=16,
        thinking_budget_mode="total",
    )
    assert from_opt.thinking_budget_mode == "total"

    with pytest.raises(VLLMValidationError, match="thinking_budget_mode"):
        SamplingParams(thinking_token_budget=16, thinking_budget_mode="invalid")
