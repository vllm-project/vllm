# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.completion.protocol import CompletionRequest
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.exceptions import VLLMValidationError


@pytest.mark.parametrize("raw_value", [-2, 0.6, 10.5])
def test_chat_completion_request_rejects_invalid_thinking_token_budget(raw_value):
    with pytest.raises(VLLMValidationError, match="thinking_token_budget"):
        ChatCompletionRequest.model_validate(
            {
                "model": "qwen",
                "messages": [{"role": "user", "content": "hello"}],
                "thinking_token_budget": raw_value,
            }
        )


def test_chat_completion_request_accepts_valid_thinking_token_budget():
    request = ChatCompletionRequest.model_validate(
        {
            "model": "qwen",
            "messages": [{"role": "user", "content": "hello"}],
            "thinking_token_budget": 10,
        }
    )
    assert request.thinking_token_budget == 10


def test_chat_completion_request_accepts_minus_one_as_unlimited():
    request = ChatCompletionRequest.model_validate(
        {
            "model": "qwen",
            "messages": [{"role": "user", "content": "hello"}],
            "thinking_token_budget": -1,
        }
    )
    assert request.thinking_token_budget is None


@pytest.mark.parametrize("raw_value", [0.6, 3.14, -2])
def test_completion_request_rejects_invalid_thinking_token_budget(raw_value):
    with pytest.raises(VLLMValidationError, match="thinking_token_budget"):
        CompletionRequest.model_validate(
            {
                "model": "qwen",
                "prompt": "hello",
                "thinking_token_budget": raw_value,
            }
        )


def test_completion_request_accepts_valid_thinking_token_budget():
    request = CompletionRequest.model_validate(
        {
            "model": "qwen",
            "prompt": "hello",
            "thinking_token_budget": 5,
        }
    )
    assert request.thinking_token_budget == 5


def test_completion_request_accepts_minus_one_as_unlimited():
    request = CompletionRequest.model_validate(
        {
            "model": "qwen",
            "prompt": "hello",
            "thinking_token_budget": -1,
        }
    )
    assert request.thinking_token_budget is None


@pytest.mark.parametrize("mode", ["per_block", "total"])
def test_chat_completion_request_accepts_thinking_budget_mode(mode):
    request = ChatCompletionRequest.model_validate(
        {
            "model": "qwen",
            "messages": [{"role": "user", "content": "hello"}],
            "thinking_token_budget": 16,
            "thinking_budget_mode": mode,
        }
    )
    assert request.thinking_budget_mode == mode
    sp = request.to_sampling_params(max_tokens=32, default_sampling_params={})
    assert sp.thinking_token_budget == 16
    assert sp.thinking_budget_mode == mode


@pytest.mark.parametrize("mode", ["per_block", "total"])
def test_completion_request_accepts_thinking_budget_mode(mode):
    request = CompletionRequest.model_validate(
        {
            "model": "qwen",
            "prompt": "hello",
            "thinking_token_budget": 16,
            "thinking_budget_mode": mode,
        }
    )
    assert request.thinking_budget_mode == mode
    sp = request.to_sampling_params(max_tokens=32, default_sampling_params={})
    assert sp.thinking_budget_mode == mode


@pytest.mark.parametrize("mode", ["per_block", "total"])
def test_responses_request_accepts_thinking_budget_mode(mode):
    request = ResponsesRequest.model_validate(
        {
            "model": "qwen",
            "input": "hello",
            "thinking_token_budget": 16,
            "thinking_budget_mode": mode,
        }
    )
    assert request.thinking_budget_mode == mode
    sp = request.to_sampling_params(default_max_tokens=32, default_sampling_params={})
    assert sp.thinking_budget_mode == mode


@pytest.mark.parametrize("bad_mode", ["cumulative", "invalid", 123])
def test_requests_reject_invalid_thinking_budget_mode(bad_mode):
    with pytest.raises(VLLMValidationError, match="thinking_budget_mode"):
        ChatCompletionRequest.model_validate(
            {
                "model": "qwen",
                "messages": [{"role": "user", "content": "hello"}],
                "thinking_budget_mode": bad_mode,
            }
        )
    with pytest.raises(VLLMValidationError, match="thinking_budget_mode"):
        CompletionRequest.model_validate(
            {
                "model": "qwen",
                "prompt": "hello",
                "thinking_budget_mode": bad_mode,
            }
        )
    with pytest.raises(VLLMValidationError, match="thinking_budget_mode"):
        ResponsesRequest.model_validate(
            {
                "model": "qwen",
                "input": "hello",
                "thinking_budget_mode": bad_mode,
            }
        )
