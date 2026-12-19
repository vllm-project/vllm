# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Reject sampling integers that cannot round-trip through engine transport."""

from io import BytesIO

import pytest
from fastapi import UploadFile
from pydantic import ValidationError

from vllm.entrypoints.anthropic.protocol import AnthropicMessagesRequest
from vllm.entrypoints.openai.chat_completion.protocol import (
    BatchChatCompletionRequest,
    ChatCompletionRequest,
)
from vllm.entrypoints.openai.completion.protocol import CompletionRequest
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.entrypoints.speech_to_text.transcription.protocol import TranscriptionRequest
from vllm.entrypoints.speech_to_text.translation.protocol import TranslationRequest
from vllm.exceptions import VLLMValidationError
from vllm.sampling_params import SamplingParams

pytestmark = pytest.mark.cpu_test

_INT64_MAX = 2**63 - 1
_OVERFLOW = 2**64
_CHAT_MESSAGES = [{"role": "user", "content": "hi"}]
_STREAM_REQUESTS = [
    (CompletionRequest, {"model": "m", "prompt": "hi"}),
    (ChatCompletionRequest, {"model": "m", "messages": _CHAT_MESSAGES}),
]


@pytest.mark.parametrize(("cls", "kwargs"), _STREAM_REQUESTS)
@pytest.mark.parametrize("value", [-1, _OVERFLOW])
def test_invalid_stream_interval_rejected(cls, kwargs, value):
    with pytest.raises(ValidationError, match="stream_interval"):
        cls(**kwargs, stream_interval=value)


@pytest.mark.parametrize(("cls", "kwargs"), _STREAM_REQUESTS)
def test_max_stream_interval_accepted(cls, kwargs):
    req = cls(**kwargs, stream_interval=_INT64_MAX)
    assert req.stream_interval == _INT64_MAX


@pytest.mark.parametrize(
    ("cls", "kwargs"),
    [
        *_STREAM_REQUESTS,
        (BatchChatCompletionRequest, {"model": "m", "messages": [_CHAT_MESSAGES]}),
        (ResponsesRequest, {"model": "m", "input": "hi"}),
        (
            AnthropicMessagesRequest,
            {"model": "m", "max_tokens": 1, "messages": _CHAT_MESSAGES},
        ),
        (TranscriptionRequest, {"file": UploadFile(BytesIO())}),
        (TranslationRequest, {"file": UploadFile(BytesIO())}),
    ],
)
def test_top_k_bounds(cls, kwargs):
    assert cls(**kwargs, top_k=-1).top_k == -1
    for value in (-2, _OVERFLOW):
        with pytest.raises(ValidationError, match="top_k"):
            cls(**kwargs, top_k=value)


@pytest.mark.parametrize("kwargs", [{"top_k": 2**64}, {"stream_interval": 2**64}])
def test_sampling_params_reject_integers_beyond_messagepack(kwargs: dict):
    with pytest.raises(VLLMValidationError, match="must be at most"):
        SamplingParams(**kwargs)


def test_sampling_params_accept_messagepack_integer_boundaries():
    SamplingParams(top_k=2**64 - 1, stream_interval=2**64 - 1)
