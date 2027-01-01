# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


import pytest

from vllm.entrypoints.openai.completion.protocol import CompletionRequest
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
    "stream,return_token_ids,prompt_logprobs,expected",
    [
        (True, True, None, None),
        (True, True, 0, 0),
        (True, False, None, 2),
        (False, True, None, 2),
        (False, False, None, 2),
    ],
)
def test_echo_prompt_logprobs(stream, return_token_ids, prompt_logprobs, expected):
    request = CompletionRequest(
        prompt=[1, 2, 3],
        echo=True,
        logprobs=2,
        stream=stream,
        return_token_ids=return_token_ids,
        prompt_logprobs=prompt_logprobs,
    )

    params = request.to_sampling_params(max_tokens=4, default_sampling_params={})

    assert params.logprobs == 2
    assert params.prompt_logprobs == expected
    assert params.skip_reading_prefix_cache == (expected is not None)
