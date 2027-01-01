# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import copy
from argparse import Namespace
from dataclasses import dataclass, field
from http import HTTPStatus
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from vllm.config.multimodal import MultiModalConfig
from vllm.entrypoints.openai.models.protocol import BaseModelPath
from vllm.entrypoints.openai.models.serving import OpenAIServingModels
from vllm.entrypoints.serve.exception_handling.register import init_exception_handler
from vllm.entrypoints.serve.tokenize.api_router import attach_router
from vllm.entrypoints.serve.tokenize.protocol import (
    DetokenizeRequest,
    DetokenizeResponse,
    TokenizeChatRequest,
    TokenizeCompletionRequest,
    TokenizeResponse,
)
from vllm.entrypoints.serve.tokenize.serving import ServingTokenization
from vllm.exceptions import VLLMNotFoundError, VLLMValidationError
from vllm.renderers.online_renderer import OnlineRenderer
from vllm.v1.engine.async_llm import AsyncLLM

MODEL_NAME = "openai-community/gpt2"
BASE_MODEL_PATHS = [
    BaseModelPath(name=MODEL_NAME, model_path=MODEL_NAME),
]


@dataclass(slots=True)
class MockHFConfig:
    model_type: str = "any"


@dataclass(slots=True)
class MockModelConfig:
    task = "generate"
    runner_type = "generate"
    model = MODEL_NAME
    served_model_name = MODEL_NAME
    tokenizer = MODEL_NAME
    trust_remote_code = False
    tokenizer_mode = "auto"
    max_model_len = 100
    tokenizer_revision = None
    multimodal_config = MultiModalConfig()
    hf_config = MockHFConfig()
    hf_text_config = MockHFConfig()
    logits_processors: list[str] | None = None
    diff_sampling_param: dict | None = None
    allowed_local_media_path: str = ""
    allowed_media_domains: list[str] | None = None
    encoder_config = None
    generation_config: str = "auto"
    media_io_kwargs: dict[str, dict[str, Any]] = field(default_factory=dict)
    skip_tokenizer_init: bool = False
    is_encoder_decoder: bool = False
    is_multimodal_model: bool = False
    supports_multimodal_inputs: bool = False
    renderer_num_workers: int = 1

    def get_diff_sampling_param(self):
        return self.diff_sampling_param or {}


def _build_serving_tokenization(engine: AsyncLLM) -> ServingTokenization:
    models = OpenAIServingModels(
        engine_client=engine,
        base_model_paths=BASE_MODEL_PATHS,
    )
    online_renderer = OnlineRenderer(
        model_config=engine.model_config,
        renderer=engine.renderer,
        request_logger=None,
    )
    return ServingTokenization(
        models,
        online_renderer=online_renderer,
    )


@pytest.mark.asyncio
async def test_tokenize_chat_skips_mm_cache_for_renderer_only_path():
    mock_engine = MagicMock(spec=AsyncLLM)
    mock_engine.errored = False
    mock_engine.model_config = MockModelConfig()
    mock_engine.input_processor = MagicMock()
    mock_engine.renderer = MagicMock()

    serving = _build_serving_tokenization(mock_engine)
    serving.online_renderer.preprocess_chat = AsyncMock(  # type: ignore[method-assign]
        return_value=(
            [{"role": "user", "content": "Test"}],
            [{"prompt_token_ids": [1, 2, 3]}],
        )
    )

    request = TokenizeChatRequest(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": "Test prompt"}],
    )

    response = await serving.create_tokenize(request, MagicMock(headers={}))

    assert isinstance(response, TokenizeResponse) and response.tokens == [1, 2, 3]
    assert (
        serving.online_renderer.preprocess_chat.call_args.kwargs["skip_mm_cache"]
        is True
    )


@pytest.mark.skip_global_cleanup
def test_tokenize_chat_forwards_response_format_to_renderer():
    """Structured formats must affect Mistral tokenization, not just generation."""
    response_format = {
        "type": "json_schema",
        "json_schema": {
            "name": "answer",
            "schema": {"type": "object", "properties": {"value": {"type": "string"}}},
            "strict": True,
        },
    }
    request = TokenizeChatRequest.model_validate(
        {
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": "Return JSON"}],
            "response_format": response_format,
        }
    )

    params = request.build_chat_params()

    assert params.response_format is not None
    assert (
        params.response_format.model_dump(mode="json", by_alias=True, exclude_none=True)
        == response_format
    )


@pytest.mark.asyncio
async def test_tokenize_completion_skips_mm_cache_for_renderer_only_path():
    mock_engine = MagicMock(spec=AsyncLLM)
    mock_engine.errored = False
    mock_engine.model_config = MockModelConfig()
    mock_engine.input_processor = MagicMock()
    mock_engine.renderer = MagicMock()

    serving = _build_serving_tokenization(mock_engine)
    serving.online_renderer.preprocess_completion = AsyncMock(  # type: ignore[method-assign]
        return_value=[{"prompt_token_ids": [1, 2, 3]}]
    )

    request = TokenizeCompletionRequest(
        model=MODEL_NAME,
        prompt="Test prompt",
    )

    response = await serving.create_tokenize(request, MagicMock(headers={}))

    assert isinstance(response, TokenizeResponse) and response.tokens == [1, 2, 3]
    assert (
        serving.online_renderer.preprocess_completion.call_args.kwargs["skip_mm_cache"]
        is True
    )


@pytest.mark.asyncio
async def test_detokenize_validates_token_ids():
    mock_engine = MagicMock(spec=AsyncLLM)
    mock_engine.errored = False
    mock_engine.model_config = MockModelConfig()
    mock_engine.input_processor = MagicMock()
    mock_engine.renderer = MagicMock()

    serving = _build_serving_tokenization(mock_engine)

    request = DetokenizeRequest(model=MODEL_NAME, tokens=[1, 2, 999999999])
    raw_request = MagicMock(headers={})

    mock_engine.renderer.validate_token_ids.side_effect = VLLMValidationError(
        "Token id 999999999 is out of vocabulary", parameter="tokens"
    )

    with pytest.raises(
        VLLMValidationError, match="Token id 999999999 is out of vocabulary"
    ) as exc_info:
        await serving.create_detokenize(request, raw_request)

    assert exc_info.value.parameter == "tokens"
    mock_engine.renderer.validate_token_ids.assert_called_once_with(
        [1, 2, 999999999], parameter="tokens"
    )


@pytest.mark.asyncio
async def test_detokenize_passes_valid_token_ids():
    mock_engine = MagicMock(spec=AsyncLLM)
    mock_engine.errored = False
    mock_engine.model_config = MockModelConfig()
    mock_engine.input_processor = MagicMock()
    mock_engine.renderer = MagicMock()
    mock_engine.renderer.tokenize_prompt_async = AsyncMock(
        return_value={"prompt": "Hello world"}
    )

    serving = _build_serving_tokenization(mock_engine)

    request = DetokenizeRequest(model=MODEL_NAME, tokens=[1, 2, 3])
    raw_request = MagicMock(headers={})

    response = await serving.create_detokenize(request, raw_request)

    assert isinstance(response, DetokenizeResponse)
    assert response.prompt == "Hello world"
    mock_engine.renderer.validate_token_ids.assert_called_once_with(
        [1, 2, 3], parameter="tokens"
    )


class TestDetokenizeClientErrorResponses:
    """Client-caused errors from /detokenize are 4xx, not 500.

    /detokenize used to wrap `create_detokenize` in a blanket
    `except Exception` that reported every failure as 500, while its
    sibling /tokenize let exceptions propagate to the global exception
    handlers, which map client-caused errors to 4xx and keep genuine
    server errors at 500. These tests pin the shared contract for both
    endpoints. See #52246 for the same fix in the Anthropic entrypoint.
    """

    @staticmethod
    def _make_api_app(handler: MagicMock) -> FastAPI:
        app = FastAPI()
        app.state.args = Namespace(log_error_stack=False)
        app.state.serving_tokenization = handler
        attach_router(app)
        init_exception_handler(app)
        return app

    def _post(self, handler: MagicMock, path: str = "/detokenize"):
        app = self._make_api_app(handler)
        body: dict[str, Any] = {"model": "test-model"}
        if path == "/detokenize":
            body["tokens"] = [1, 2, 3]
        else:
            body["prompt"] = "Hello"
        with TestClient(app, raise_server_exceptions=False) as client:
            return client.post(path, json=body)

    def test_vllm_validation_error_returns_bad_request(self):
        handler = MagicMock(spec=ServingTokenization)
        handler.create_detokenize.side_effect = VLLMValidationError(
            "invalid token ids", parameter="tokens"
        )

        response = self._post(handler)

        assert response.status_code == HTTPStatus.BAD_REQUEST
        error = response.json()["error"]
        assert error["type"] == "BadRequestError"
        assert error["param"] == "tokens"

    def test_vllm_not_found_error_returns_not_found(self):
        handler = MagicMock(spec=ServingTokenization)
        handler.create_detokenize.side_effect = VLLMNotFoundError(
            "LoRA adapter nonexistent-lora not found"
        )

        response = self._post(handler)

        assert response.status_code == HTTPStatus.NOT_FOUND
        assert response.json()["error"]["type"] == "NotFoundError"

    def test_value_error_returns_bad_request(self):
        handler = MagicMock(spec=ServingTokenization)
        handler.create_detokenize.side_effect = ValueError("bad input")

        response = self._post(handler)

        assert response.status_code == HTTPStatus.BAD_REQUEST
        assert response.json()["error"]["type"] == "BadRequestError"

    def test_overflow_error_returns_bad_request(self):
        """Fast tokenizers raise OverflowError for out-of-range token ids.

        This used to be special-cased into a RequestValidationError; the
        global OverflowError handler keeps the same 400 status code.
        """
        handler = MagicMock(spec=ServingTokenization)
        handler.create_detokenize.side_effect = OverflowError(
            "out of range integral type conversion attempted"
        )

        response = self._post(handler)

        assert response.status_code == HTTPStatus.BAD_REQUEST
        assert response.json()["error"]["type"] == "BadRequestError"

    def test_server_error_still_returns_internal_server_error(self):
        """Genuine server bugs keep the existing 500 behaviour."""
        handler = MagicMock(spec=ServingTokenization)
        handler.create_detokenize.side_effect = RuntimeError("boom")

        response = self._post(handler)

        assert response.status_code == HTTPStatus.INTERNAL_SERVER_ERROR
        assert response.json()["error"]["type"] == "InternalServerError"

    def test_tokenize_and_detokenize_agree_on_client_errors(self):
        """The two sibling endpoints report the same client error alike."""
        statuses = {}
        for path, method in (
            ("/tokenize", "create_tokenize"),
            ("/detokenize", "create_detokenize"),
        ):
            handler = MagicMock(spec=ServingTokenization)
            getattr(handler, method).side_effect = VLLMValidationError(
                "invalid input", parameter="model"
            )
            statuses[path] = self._post(handler, path=path).status_code

        assert statuses["/tokenize"] == HTTPStatus.BAD_REQUEST
        assert statuses["/detokenize"] == HTTPStatus.BAD_REQUEST


def test_tokenize_chat_materializes_tool_calls_and_serializable():
    """Verify assistant messages with content=None and tool_calls are
    materialized to lists and safely pickleable/copyable (#57738).
    """
    payload = {
        "messages": [
            {"role": "user", "content": "hello"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "foo", "arguments": "{}"},
                    }
                ],
                "reasoning_content": "let me call foo",
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "result"},
        ]
    }
    req = TokenizeChatRequest.model_validate(payload)
    assistant_msg = req.messages[1]
    assert isinstance(assistant_msg, dict)
    assert isinstance(assistant_msg["tool_calls"], list)
    assert assistant_msg.get("reasoning") == "let me call foo"
    # Verify deepcopy / pickle serialization succeeds without ValidatorIterator errors
    copied_messages = copy.deepcopy(req.messages)
    assert copied_messages[1]["tool_calls"] == assistant_msg["tool_calls"]
