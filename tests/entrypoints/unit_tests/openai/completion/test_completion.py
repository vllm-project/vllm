# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


import pytest

from vllm.entrypoints.openai.completion.protocol import CompletionRequest
from vllm.exceptions import VLLMValidationError
from vllm.sampling_params import SamplingParams


# Unit tests for bad_words in CompletionRequest.to_sampling_params()
def test_completion_request_bad_words_to_sampling_params():
    """bad_words should be forwarded to SamplingParams (parity with chat)."""
    request = CompletionRequest(
        model="test-model",
        prompt="Hello",
        bad_words=["foo", "bar"],
        max_tokens=10,
    )

    sampling_params = request.to_sampling_params(
        max_tokens=10,
        default_sampling_params={},
    )

    assert isinstance(sampling_params, SamplingParams)
    assert sampling_params.bad_words == ["foo", "bar"]


def test_completion_request_bad_words_default_empty():
    """bad_words defaults to an empty list, matching the chat endpoint."""
    request = CompletionRequest(
        model="test-model",
        prompt="Hello",
        max_tokens=10,
    )

    assert request.bad_words == []
    sampling_params = request.to_sampling_params(
        max_tokens=10,
        default_sampling_params={},
    )
    assert sampling_params.bad_words == []


def test_completion_request_forwards_routed_experts_prompt_start():
    request = CompletionRequest(
        model="test-model",
        prompt="Hello",
        max_tokens=10,
        routed_experts_prompt_start=3,
    )

    sampling_params = request.to_sampling_params(
        max_tokens=10,
        default_sampling_params={},
    )

    assert sampling_params.routed_experts_prompt_start == 3


@pytest.mark.parametrize(
    "field_name",
    [
        "max_tokens",
        "min_tokens",
        "n",
        "seed",
        "top_k",
        "truncate_prompt_tokens",
        "priority",
        "routed_experts_prompt_start",
        "stream_interval",
    ],
)
@pytest.mark.parametrize("value", [True, False])
def test_completion_request_rejects_boolean_integer_fields(field_name, value):
    """JSON/Python booleans must not be coerced to 0/1 for integer fields."""
    with pytest.raises(VLLMValidationError, match=f"`{field_name}` must be an integer"):
        CompletionRequest.model_validate(
            {
                "model": "test-model",
                "prompt": "Hello",
                field_name: value,
            }
        )


def test_completion_request_rejects_boolean_max_tokens_in_json():
    """model_validate_json must reject JSON boolean false for max_tokens."""
    with pytest.raises(VLLMValidationError, match="`max_tokens` must be an integer"):
        CompletionRequest.model_validate_json(
            '{"model": "test-model", "prompt": "Hello", "max_tokens": false}'
        )


def test_completion_request_rejects_boolean_max_tokens_before_echo_zero_check():
    """max_tokens=False must fail integer validation before max_tokens == 0."""
    with pytest.raises(VLLMValidationError, match="`max_tokens` must be an integer"):
        CompletionRequest.model_validate(
            {
                "model": "test-model",
                "prompt": "Hello",
                "logprobs": 1,
                "logprob_token_ids": [1],
                "echo": True,
                "max_tokens": False,
            }
        )


def test_completion_request_accepts_valid_integer_fields():
    """Valid integer values remain accepted for CompletionRequest fields."""
    request = CompletionRequest.model_validate(
        {
            "model": "test-model",
            "prompt": "Hello",
            "max_tokens": 16,
            "min_tokens": 1,
            "n": 2,
            "seed": 42,
            "top_k": 50,
            "truncate_prompt_tokens": 128,
            "priority": 0,
            "routed_experts_prompt_start": 0,
            "stream_interval": 2,
        }
    )
    assert request.max_tokens == 16
    assert request.min_tokens == 1
    assert request.n == 2
    assert request.seed == 42
    assert request.top_k == 50
    assert request.truncate_prompt_tokens == 128
    assert request.priority == 0
    assert request.routed_experts_prompt_start == 0
    assert request.stream_interval == 2
