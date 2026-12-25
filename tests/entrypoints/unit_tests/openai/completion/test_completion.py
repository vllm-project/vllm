# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


import pytest

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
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


@pytest.mark.parametrize("chat", [False, True])
@pytest.mark.parametrize("window", [(0, None), (10, 20), (10, None), (10, 10), None])
def test_openai_aux_output_window_reaches_sampling_params(chat, window):
    cls = ChatCompletionRequest if chat else CompletionRequest
    prompt = (
        {"messages": [{"role": "user", "content": "Hi"}]} if chat else {"prompt": "Hi"}
    )
    request = cls.model_validate({"model": "m", **prompt, "aux_output_range": window})
    params = request.to_sampling_params(max_tokens=4, default_sampling_params={})
    assert params.aux_output_range == window
    if window != (0, None):
        with pytest.raises(VLLMValidationError, match="beam search"):
            request.to_beam_search_params(max_tokens=4, default_sampling_params={})


@pytest.mark.parametrize("chat", [False, True])
@pytest.mark.parametrize("window", [(-1, 2), (5, 4)])
def test_openai_aux_output_window_rejects_invalid_bounds(chat, window):
    cls = ChatCompletionRequest if chat else CompletionRequest
    prompt = (
        {"messages": [{"role": "user", "content": "Hi"}]} if chat else {"prompt": "Hi"}
    )
    request = cls(model="m", **prompt, aux_output_range=window)
    with pytest.raises(VLLMValidationError, match="aux_output_range"):
        request.to_sampling_params(max_tokens=4, default_sampling_params={})
