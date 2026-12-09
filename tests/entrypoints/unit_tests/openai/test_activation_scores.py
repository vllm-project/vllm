# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

import pytest
from pydantic import ValidationError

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

MAKE_REQUEST = pytest.mark.parametrize(
    "make_request",
    [
        lambda **kwargs: CompletionRequest(model="m", prompt="hi", **kwargs),
        lambda **kwargs: ChatCompletionRequest(
            model="m", messages=[{"role": "user", "content": "hi"}], **kwargs
        ),
    ],
    ids=["completion", "chat"],
)


@pytest.mark.parametrize(
    ("echo", "max_tokens", "rejected"),
    [
        (True, 0, True),
        (True, "0", True),
        ("true", 0, True),
        (True, 1, False),
        (False, 0, False),
        ("false", 0, False),
    ],
    ids=["0", "string-0", "string-echo", "1", "no-echo", "string-no-echo"],
)
def test_activation_scores_rejected_for_prompt_only_echo(echo, max_tokens, rejected):
    """A prompt-only request generates no tokens for the client, so it is
    rejected like `logprob_token_ids`. The rule reads the parsed values, so a
    JSON string such as `"0"` cannot slip past it."""
    request = dict(
        model="m",
        prompt="hi",
        echo=echo,
        max_tokens=max_tokens,
        return_activation_scores=True,
    )
    if rejected:
        with pytest.raises(
            VLLMValidationError,
            match=r"max_tokens=0.*parameter=return_activation_scores",
        ):
            CompletionRequest(**request)
    else:
        CompletionRequest(**request)


@MAKE_REQUEST
@pytest.mark.parametrize(
    ("use_beam_search", "return_activation_scores", "rejected"),
    [
        (True, True, True),
        ("true", True, True),
        ("false", True, False),
        (True, "false", False),
    ],
    ids=["both", "string-beam", "string-no-beam", "string-no-scores"],
)
def test_activation_scores_rejected_with_beam_search(
    make_request, use_beam_search, return_activation_scores, rejected
):
    """Beam search returns no activation scores, so the flag is rejected when
    both are on, judged by the parsed booleans."""
    kwargs = dict(
        use_beam_search=use_beam_search,
        return_activation_scores=return_activation_scores,
    )
    if rejected:
        with pytest.raises(
            VLLMValidationError,
            match=r"beam search.*parameter=return_activation_scores",
        ):
            make_request(**kwargs)
    else:
        make_request(**kwargs)


@MAKE_REQUEST
@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({}, False),
        ({"return_activation_scores": False}, False),
        ({"return_activation_scores": True}, True),
    ],
    ids=["omitted", "false", "true"],
)
def test_activation_scores_flag_reaches_sampling_params(make_request, kwargs, expected):
    params = make_request(**kwargs).to_sampling_params(1, {})
    assert params.return_activation_scores is expected


@MAKE_REQUEST
def test_activation_scores_null_is_rejected(make_request):
    """`null` is not a boolean; the server answers it with a 400."""
    with pytest.raises(ValidationError, match="return_activation_scores"):
        make_request(return_activation_scores=None)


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
