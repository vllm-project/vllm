# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Non-object JSON bodies must fail validation cleanly (4xx), not AttributeError (500).

mode=before validators that call data.get(...) without an isinstance(data, dict)
guard raise AttributeError for string/list/scalar bodies and surface as HTTP 500.

This extends the chat completion coverage added in #51654 to the remaining
request models whose before-validators were missing the same guard.
"""

import pytest
from pydantic import ValidationError

from vllm.entrypoints.generate.generative_scoring.serving import (
    GenerativeScoringRequest,
)
from vllm.entrypoints.generate.structured_decisions.protocol import (
    StructuredDecisionRequest,
)
from vllm.entrypoints.openai.chat_completion.protocol import (
    BatchChatCompletionRequest,
    ChatCompletionRequest,
)
from vllm.entrypoints.openai.completion.protocol import CompletionRequest
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.entrypoints.pooling.classify.protocol import ClassificationChatRequest
from vllm.entrypoints.pooling.embed.protocol import (
    CohereEmbedRequest,
    EmbeddingChatRequest,
)
from vllm.entrypoints.pooling.pooling.protocol import PoolingChatRequest
from vllm.entrypoints.scale_out.token_in_token_out.protocol import GenerateRequest
from vllm.entrypoints.serve.tokenize.protocol import TokenizeChatRequest
from vllm.entrypoints.speech_to_text.transcription.protocol import TranscriptionRequest
from vllm.entrypoints.speech_to_text.translation.protocol import TranslationRequest
from vllm.exceptions import VLLMValidationError

pytestmark = pytest.mark.skip_global_cleanup

REQUEST_MODELS = [
    GenerativeScoringRequest,
    CompletionRequest,
    ResponsesRequest,
    EmbeddingChatRequest,
    ClassificationChatRequest,
    PoolingChatRequest,
    TokenizeChatRequest,
    TranscriptionRequest,
    TranslationRequest,
]


@pytest.mark.parametrize("request_model", REQUEST_MODELS, ids=lambda m: m.__name__)
@pytest.mark.parametrize(
    "payload",
    [
        "this is not valid json{{{",
        ["not", "an", "object"],
        42,
        None,
        True,
    ],
)
def test_request_models_reject_non_object_body(request_model, payload):
    with pytest.raises(ValidationError):
        request_model.model_validate(payload)


def test_completion_request_still_validates_dict_bodies():
    """The guard must not swallow real field-level errors on object bodies."""
    with pytest.raises(VLLMValidationError, match="prompt"):
        CompletionRequest.model_validate({"model": "qwen", "prompt": ""})


_MESSAGES = [{"role": "user", "content": "hello"}]
GENERATION_FLAG_MODELS = [
    (ChatCompletionRequest, {"messages": _MESSAGES}),
    (BatchChatCompletionRequest, {"messages": [_MESSAGES]}),
    (TokenizeChatRequest, {"messages": _MESSAGES}),
    (EmbeddingChatRequest, {"messages": _MESSAGES}),
    (CohereEmbedRequest, {"texts": ["hello"]}),
]


@pytest.mark.parametrize("request_model,payload", GENERATION_FLAG_MODELS)
def test_request_models_reject_conflicting_generation_flags(request_model, payload):
    with pytest.raises(VLLMValidationError, match="Cannot set both"):
        request_model.model_validate(
            {**payload, "continue_final_message": True, "add_generation_prompt": True}
        )


@pytest.mark.parametrize("request_model,payload", GENERATION_FLAG_MODELS)
@pytest.mark.parametrize("flag", ["add_generation_prompt", "continue_final_message"])
@pytest.mark.parametrize("value", [0, 1, "false", "true"])
def test_request_models_reject_coerced_generation_flags(
    request_model, payload, flag, value
):
    flags = {"add_generation_prompt": True, "continue_final_message": True}
    flags[flag] = value
    with pytest.raises(ValidationError, match=flag):
        request_model.model_validate({**payload, **flags})


@pytest.mark.parametrize(
    "flags",
    [
        {},
        {"add_generation_prompt": None, "continue_final_message": None},
        {"add_generation_prompt": False, "continue_final_message": True},
        {"add_generation_prompt": True, "continue_final_message": False},
    ],
)
def test_chat_request_preserves_generation_flags(flags):
    request = ChatCompletionRequest.model_validate({"messages": _MESSAGES, **flags})
    assert request.add_generation_prompt is flags.get("add_generation_prompt")
    assert request.continue_final_message is flags.get("continue_final_message")


CACHE_SALT_MODELS = [
    (
        GenerativeScoringRequest,
        {
            "query": "Is this city the capital of France?",
            "items": ["Paris"],
            "label_token_ids": [9454, 2753],
        },
    ),
    (
        StructuredDecisionRequest,
        {
            "state": "hello",
            "questions": {
                "lang": {
                    "type": "choice",
                    "criteria": {"English": "Text written in English."},
                }
            },
        },
    ),
    (CompletionRequest, {"prompt": "hello"}),
    (ChatCompletionRequest, {"messages": [{"role": "user", "content": "hello"}]}),
    (ResponsesRequest, {"input": "hello"}),
    (GenerateRequest, {"token_ids": [1], "sampling_params": {}}),
]


@pytest.mark.parametrize(
    ("request_model", "payload"),
    CACHE_SALT_MODELS,
    ids=[m.__name__ for m, _ in CACHE_SALT_MODELS],
)
def test_request_models_reject_forbidden_cache_salt(request_model, payload):
    with pytest.raises(VLLMValidationError, match="cache_salt"):
        request_model.model_validate({**payload, "cache_salt": "/"})


def test_request_models_reject_overlong_cache_salt():
    with pytest.raises(VLLMValidationError, match="cache_salt"):
        CompletionRequest.model_validate({"prompt": "hello", "cache_salt": "a" * 129})


def test_request_models_accept_safe_cache_salt():
    request = CompletionRequest.model_validate(
        {"prompt": "hello", "cache_salt": "safe-cache_salt-123"}
    )
    assert request.cache_salt == "safe-cache_salt-123"
