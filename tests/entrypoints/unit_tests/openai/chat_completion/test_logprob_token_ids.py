# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the `logprob_token_ids` field on the OpenAI-compat
chat-completion endpoint.

`logprob_token_ids` lets a caller pin the set of vocab ids whose logprobs
should appear in the response, independent of where those ids would rank in
the natural top-k distribution. This is the primitive that multilabel
scoring postprocessors use to gather logprobs at a fixed small label
vocabulary (e.g. PII detection where each label corresponds to a known
digit-token vocab id).
"""

import pytest

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.completion.protocol import CompletionRequest
from vllm.exceptions import VLLMValidationError

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"


def test_chat_request_decouples_top_k_from_explicit_token_ids():
    request = ChatCompletionRequest(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": "Hello"}],
        logprobs=True,
        top_logprobs=5,
        logprob_token_ids=[5000],
    )

    sampling_params = request.to_sampling_params(
        max_tokens=1, default_sampling_params={}
    )

    assert sampling_params.logprobs is None
    assert sampling_params.logprob_token_ids == [5000]
    assert sampling_params.num_logprobs == 1


def test_completion_request_decouples_top_k_from_explicit_token_ids():
    request = CompletionRequest(
        model=MODEL_NAME,
        prompt="Hello",
        logprobs=5,
        logprob_token_ids=[5000],
    )

    sampling_params = request.to_sampling_params(max_tokens=1)

    assert sampling_params.logprobs is None
    assert sampling_params.logprob_token_ids == [5000]
    assert sampling_params.num_logprobs == 1


def test_completion_rejects_explicit_token_ids_without_generated_tokens():
    with pytest.raises(VLLMValidationError, match="no output tokens are generated"):
        CompletionRequest(
            model=MODEL_NAME,
            prompt="Hello",
            echo=True,
            max_tokens=0,
            logprobs=5,
            logprob_token_ids=[5000],
        )


def test_requests_reject_explicit_token_ids_with_beam_search():
    with pytest.raises(VLLMValidationError, match="not supported with beam search"):
        ChatCompletionRequest(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": "Hello"}],
            logprobs=True,
            logprob_token_ids=[5000],
            use_beam_search=True,
        )

    with pytest.raises(VLLMValidationError, match="not supported with beam search"):
        CompletionRequest(
            model=MODEL_NAME,
            prompt="Hello",
            logprobs=5,
            logprob_token_ids=[5000],
            use_beam_search=True,
        )


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("top_p", 0.5),
        ("top_k", 5),
        ("min_p", 0.1),
        ("seed", 0),
        ("min_tokens", 2),
        ("frequency_penalty", 0.5),
        ("presence_penalty", 0.5),
        ("repetition_penalty", 1.2),
        ("logit_bias", {"5000": 1.0}),
        ("bad_words", ["Hello"]),
        ("stop_token_ids", [5000]),
        ("thinking_token_budget", 64),
    ],
)
def test_requests_reject_sampling_params_beam_search_ignores(name, value):
    """Beam search does not apply these options, so they must fail instead of
    being dropped silently."""
    beam = {"use_beam_search": True, name: value}
    for request_cls, prompt in (
        (ChatCompletionRequest, {"messages": [{"role": "user", "content": "Hi"}]}),
        (CompletionRequest, {"prompt": "Hi"}),
    ):
        with pytest.raises(VLLMValidationError, match=f"`{name}` is not supported"):
            request_cls(model=MODEL_NAME, **prompt, **beam)


def test_requests_accept_default_sampling_params_with_beam_search():
    defaults = dict(
        top_p=1.0, top_k=-1, min_p=0.0, repetition_penalty=1.0, thinking_token_budget=-1
    )
    ChatCompletionRequest(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": "Hi"}],
        use_beam_search=True,
        **defaults,
    )
    CompletionRequest(model=MODEL_NAME, prompt="Hi", use_beam_search=True, **defaults)
