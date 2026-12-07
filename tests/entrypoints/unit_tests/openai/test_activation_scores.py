# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

import pytest

from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
    ChatCompletionResponseChoice,
    ChatMessage,
)
from vllm.entrypoints.openai.completion.protocol import (
    CompletionRequest,
    CompletionResponseChoice,
)
from vllm.exceptions import VLLMValidationError


def test_activation_scores_rejected_for_prompt_only_echo():
    """A prompt-only request generates no tokens for the client, so it is
    rejected like `logprob_token_ids`."""
    request = dict(model="m", prompt="hi", echo=True, return_activation_scores=True)
    with pytest.raises(VLLMValidationError, match="max_tokens=0"):
        CompletionRequest(**request, max_tokens=0)
    CompletionRequest(**request, max_tokens=1)


def test_activation_scores_rejected_with_beam_search():
    """Beam search returns no activation scores, so the flag is rejected."""
    with pytest.raises(VLLMValidationError, match="beam search"):
        CompletionRequest(
            model="m", prompt="hi", use_beam_search=True, return_activation_scores=True
        )
    with pytest.raises(VLLMValidationError, match="beam search"):
        ChatCompletionRequest(
            model="m",
            messages=[{"role": "user", "content": "hi"}],
            use_beam_search=True,
            return_activation_scores=True,
        )


@pytest.mark.parametrize(
    "make_request",
    [
        lambda **kwargs: CompletionRequest(model="m", prompt="hi", **kwargs),
        lambda **kwargs: ChatCompletionRequest(
            model="m", messages=[{"role": "user", "content": "hi"}], **kwargs
        ),
    ],
    ids=["completion", "chat"],
)
def test_activation_scores_flag_reaches_sampling_params(make_request):
    params = make_request().to_sampling_params(1, {})
    assert not params.return_activation_scores
    params = make_request(return_activation_scores=True).to_sampling_params(1, {})
    assert params.return_activation_scores


@pytest.mark.parametrize(
    "make_choice",
    [
        lambda: CompletionResponseChoice(index=0, text="x"),
        lambda: ChatCompletionResponseChoice(
            index=0, message=ChatMessage(role="assistant", content="x")
        ),
    ],
    ids=["completion", "chat"],
)
def test_activation_scores_omitted_when_absent(make_choice):
    """Clients that never use activation monitors keep their response shape."""
    choice = make_choice()
    assert "activation_scores" not in json.loads(choice.model_dump_json())
    choice.activation_scores = [[0.5]]
    assert "activation_scores" in json.loads(choice.model_dump_json())
