# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import json
from argparse import Namespace
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from vllm.config import ModelConfig, SchedulerConfig, VllmConfig
from vllm.config.multimodal import MultiModalConfig
from vllm.entrypoints.anthropic.api_router import attach_router as attach_messages_route
from vllm.entrypoints.anthropic.serving import AnthropicServingMessages
from vllm.entrypoints.openai.chat_completion.api_router import attach_router
from vllm.entrypoints.openai.chat_completion.protocol import (
    BatchChatCompletionRequest,
    ChatCompletionRequest,
)
from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat
from vllm.entrypoints.openai.models.protocol import BaseModelPath
from vllm.entrypoints.openai.models.serving import OpenAIServingModels
from vllm.entrypoints.scale_out.render.serving import ServingRender
from vllm.entrypoints.serve.engine.protocol import ErrorResponse
from vllm.entrypoints.serve.exception_handling.register import init_exception_handler
from vllm.exceptions import GenerationError, QueueOverflowError, VLLMValidationError
from vllm.outputs import CompletionOutput, RequestOutput
from vllm.reasoning import ReasoningParserManager
from vllm.reasoning.identity_reasoning_parser import IdentityReasoningParser
from vllm.renderers.hf import HfRenderer
from vllm.renderers.online_renderer import OnlineRenderer
from vllm.renderers.types import ChatTemplateConfig, MultiModalRequestPolicy
from vllm.tokenizers.registry import cached_tokenizer_from_config
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.engine.core_client import BackgroundResources, EngineCoreClient
from vllm.v1.executor import Executor

MODEL_NAME = "openai-community/gpt2"
MODEL_NAME_SHORT = "gpt2"
BASE_MODEL_PATHS = [
    BaseModelPath(name=MODEL_NAME, model_path=MODEL_NAME),
    BaseModelPath(name=MODEL_NAME_SHORT, model_path=MODEL_NAME_SHORT),
]


@dataclass(slots=True)
class MockHFConfig:
    model_type: str = "any"


@dataclass
class MockModelConfig:
    task = "generate"
    runner_type = "generate"
    model = MODEL_NAME
    served_model_name = MODEL_NAME
    tokenizer = MODEL_NAME
    trust_remote_code = False
    tokenizer_mode = "auto"
    max_model_len = 100
    revision = None
    code_revision = None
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


@dataclass(slots=True)
class MockParallelConfig:
    _api_process_rank: int = 0


@dataclass(slots=True)
class MockVllmConfig:
    model_config: MockModelConfig
    parallel_config: MockParallelConfig


def _build_renderer(model_config: MockModelConfig):
    return HfRenderer(
        MockVllmConfig(model_config, parallel_config=MockParallelConfig()),
        cached_tokenizer_from_config(model_config),
    )


def _build_serving_chat(
    engine: AsyncLLM, monkeypatch: pytest.MonkeyPatch
) -> OpenAIServingChat:
    models = OpenAIServingModels(
        engine_client=engine,
        base_model_paths=BASE_MODEL_PATHS,
    )
    online_renderer = OnlineRenderer(
        model_config=engine.model_config,
        renderer=engine.renderer,
        request_logger=None,
    )

    serving_chat = OpenAIServingChat(
        engine,
        models,
        response_role="assistant",
        online_renderer=online_renderer,
        request_logger=None,
    )

    async def _fake_preprocess_chat(*args, **kwargs):
        # return conversation, engine_inputs
        return (
            [{"role": "user", "content": "Test"}],
            [{"prompt_token_ids": [1, 2, 3]}],
        )

    monkeypatch.setattr(
        serving_chat.online_renderer,
        "preprocess_chat",
        AsyncMock(side_effect=_fake_preprocess_chat),
    )
    return serving_chat


@pytest.mark.asyncio
async def test_chat_error_non_stream(monkeypatch: pytest.MonkeyPatch):
    """Test finish_reason='error' returns 500 InternalServerError (non-streaming)."""
    mock_engine = MagicMock(spec=AsyncLLM)
    mock_engine.errored = False
    mock_engine.model_config = MockModelConfig()
    mock_engine.input_processor = MagicMock()
    mock_engine.renderer = _build_renderer(mock_engine.model_config)

    serving_chat = _build_serving_chat(mock_engine, monkeypatch)

    completion_output = CompletionOutput(
        index=0,
        text="",
        token_ids=[],
        cumulative_logprob=None,
        logprobs=None,
        finish_reason="error",
    )

    request_output = RequestOutput(
        request_id="test-id",
        prompt="Test prompt",
        prompt_token_ids=[1, 2, 3],
        prompt_logprobs=None,
        outputs=[completion_output],
        finished=True,
        metrics=None,
        lora_request=None,
        encoder_prompt=None,
        encoder_prompt_token_ids=None,
    )

    async def mock_generate(*args, **kwargs):
        yield request_output

    mock_engine.generate = MagicMock(side_effect=mock_generate)

    request = ChatCompletionRequest(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": "Test prompt"}],
        max_tokens=10,
        stream=False,
    )

    with pytest.raises(GenerationError):
        await serving_chat.create_chat_completion(request)


@pytest.mark.asyncio
async def test_openai_chat_keeps_mm_cache_for_engine_execution(
    monkeypatch: pytest.MonkeyPatch,
):
    mock_engine = MagicMock(spec=AsyncLLM)
    mock_engine.errored = False
    mock_engine.model_config = MockModelConfig()
    mock_engine.input_processor = MagicMock()
    mock_engine.renderer = _build_renderer(mock_engine.model_config)

    serving_chat = _build_serving_chat(mock_engine, monkeypatch)

    request = ChatCompletionRequest(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": "Test prompt"}],
    )

    result = await serving_chat.render_chat_request(request)

    assert isinstance(result, tuple)
    preprocess_chat = serving_chat.online_renderer.preprocess_chat
    assert isinstance(preprocess_chat, AsyncMock)
    assert preprocess_chat.call_args.kwargs["skip_mm_cache"] is False


def _build_serving_render(
    engine: AsyncLLM, monkeypatch: pytest.MonkeyPatch
) -> ServingRender:
    models = OpenAIServingModels(
        engine_client=engine,
        base_model_paths=BASE_MODEL_PATHS,
    )
    online_renderer = OnlineRenderer(
        model_config=engine.model_config,
        renderer=engine.renderer,
        request_logger=None,
    )

    serving_render = ServingRender(models, online_renderer)

    async def _fake_preprocess_chat(*args, **kwargs):
        # return conversation, engine_inputs
        return (
            [{"role": "user", "content": "Test"}],
            [{"prompt_token_ids": [1, 2, 3]}],
        )

    monkeypatch.setattr(
        serving_render.online_renderer,
        "preprocess_chat",
        AsyncMock(side_effect=_fake_preprocess_chat),
    )
    return serving_render


@pytest.mark.asyncio
async def test_renderer_only_chat_request_skips_mm_cache(
    monkeypatch: pytest.MonkeyPatch,
):
    mock_engine = MagicMock(spec=AsyncLLM)
    mock_engine.errored = False
    mock_engine.model_config = MockModelConfig()
    mock_engine.input_processor = MagicMock()
    mock_engine.renderer = _build_renderer(mock_engine.model_config)

    serving_render = _build_serving_render(mock_engine, monkeypatch)

    request = ChatCompletionRequest(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": "Test prompt"}],
    )

    result = await serving_render.render_chat_request(request)

    assert not isinstance(result, ErrorResponse)
    assert result.token_ids == [1, 2, 3]
    preprocess_chat = serving_render.online_renderer.preprocess_chat
    assert isinstance(preprocess_chat, AsyncMock)
    assert preprocess_chat.call_args.kwargs["skip_mm_cache"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("include_usage", [False, True])
async def test_chat_error_stream(include_usage: bool, monkeypatch: pytest.MonkeyPatch):
    """Test finish_reason='error' returns 500 InternalServerError (streaming)."""
    mock_engine = MagicMock(spec=AsyncLLM)
    mock_engine.errored = False
    mock_engine.model_config = MockModelConfig()
    mock_engine.input_processor = MagicMock()
    mock_engine.renderer = _build_renderer(mock_engine.model_config)

    serving_chat = _build_serving_chat(mock_engine, monkeypatch)

    completion_output_1 = CompletionOutput(
        index=0,
        text="Hello",
        token_ids=[100],
        cumulative_logprob=None,
        logprobs=None,
        finish_reason=None,
    )

    request_output_1 = RequestOutput(
        request_id="test-id",
        prompt="Test prompt",
        prompt_token_ids=[1, 2, 3],
        prompt_logprobs=None,
        outputs=[completion_output_1],
        finished=False,
        metrics=None,
        lora_request=None,
        encoder_prompt=None,
        encoder_prompt_token_ids=None,
    )

    completion_output_2 = CompletionOutput(
        index=0,
        text="Hello",
        token_ids=[100],
        cumulative_logprob=None,
        logprobs=None,
        finish_reason="error",
    )

    request_output_2 = RequestOutput(
        request_id="test-id",
        prompt="Test prompt",
        prompt_token_ids=[1, 2, 3],
        prompt_logprobs=None,
        outputs=[completion_output_2],
        finished=True,
        metrics=None,
        lora_request=None,
        encoder_prompt=None,
        encoder_prompt_token_ids=None,
    )

    async def mock_generate(*args, **kwargs):
        yield request_output_1
        yield request_output_2

    mock_engine.generate = MagicMock(side_effect=mock_generate)
    # Streaming requests are admitted eagerly via generate_admitted().
    mock_engine.generate_admitted = AsyncMock(side_effect=mock_engine.generate)

    request = ChatCompletionRequest(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": "Test prompt"}],
        max_tokens=10,
        stream=True,
        stream_options={"include_usage": include_usage},
    )

    response = await serving_chat.create_chat_completion(request)

    assert isinstance(response, AsyncGenerator)
    chunks = []
    async for chunk in response:
        chunks.append(chunk)

    assert len(chunks) >= 2
    assert any("Internal server error" in chunk for chunk in chunks), (
        f"Expected error message in chunks: {chunks}"
    )
    assert chunks[-1] == "data: [DONE]\n\n"


@pytest.mark.asyncio
@pytest.mark.parametrize("include_usage", [False, True])
async def test_chat_error_stream_first_chunk(
    include_usage: bool, monkeypatch: pytest.MonkeyPatch
):
    """An error before the first token must reach the streaming client."""
    mock_engine = MagicMock(spec=AsyncLLM)
    mock_engine.errored = False
    mock_engine.model_config = MockModelConfig()
    mock_engine.input_processor = MagicMock()
    mock_engine.renderer = _build_renderer(mock_engine.model_config)

    serving_chat = _build_serving_chat(mock_engine, monkeypatch)

    completion_output = CompletionOutput(
        index=0,
        text="",
        token_ids=[],
        cumulative_logprob=None,
        logprobs=None,
        finish_reason="error",
    )

    request_output = RequestOutput(
        request_id="test-id",
        prompt="Test prompt",
        prompt_token_ids=[1, 2, 3],
        prompt_logprobs=None,
        outputs=[completion_output],
        finished=True,
        metrics=None,
        lora_request=None,
        encoder_prompt=None,
        encoder_prompt_token_ids=None,
    )

    async def mock_generate(*args, **kwargs):
        yield request_output

    mock_engine.generate = MagicMock(side_effect=mock_generate)
    # Streaming requests are admitted eagerly via generate_admitted().
    mock_engine.generate_admitted = AsyncMock(side_effect=mock_engine.generate)

    request = ChatCompletionRequest(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": "Test prompt"}],
        max_tokens=10,
        stream=True,
        stream_options={"include_usage": include_usage},
    )

    response = await serving_chat.create_chat_completion(request)

    assert isinstance(response, AsyncGenerator)
    chunks = []
    async for chunk in response:
        chunks.append(chunk)

    assert len(chunks) >= 2
    assert any("Internal server error" in chunk for chunk in chunks), (
        f"Expected error message in chunks: {chunks}"
    )
    assert chunks[-1] == "data: [DONE]\n\n"


@pytest.mark.parametrize(
    "image_content",
    [
        [{"type": "image_url", "image_url": {"url": "https://example.com/image.jpg"}}],
        [{"image_url": {"url": "https://example.com/image.jpg"}}],
    ],
)
def test_system_message_warns_on_image(image_content):
    """Test that system messages with image content trigger a warning."""
    with patch(
        "vllm.entrypoints.openai.chat_completion.protocol.logger"
    ) as mock_logger:
        ChatCompletionRequest(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "system",
                    "content": image_content,
                }
            ],
        )

    mock_logger.warning_once.assert_called()
    call_args = str(mock_logger.warning_once.call_args)
    assert "System messages should only contain text" in call_args
    assert "image_url" in call_args


def test_system_message_accepts_text():
    """Test that system messages can contain text content."""
    # Should not raise an exception
    request = ChatCompletionRequest(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
        ],
    )
    assert request.messages[0]["role"] == "system"


def test_system_message_accepts_text_array():
    """Test that system messages can contain an array with text content."""
    # Should not raise an exception
    request = ChatCompletionRequest(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": [{"type": "text", "text": "You are a helpful assistant."}],
            },
        ],
    )
    assert request.messages[0]["role"] == "system"


def test_user_message_accepts_image():
    """Test that user messages can still contain image content."""
    # Should not raise an exception
    request = ChatCompletionRequest(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What's in this image?"},
                    {
                        "type": "image_url",
                        "image_url": {"url": "https://example.com/image.jpg"},
                    },
                ],
            },
        ],
    )
    assert request.messages[0]["role"] == "user"


@pytest.mark.parametrize(
    "audio_content",
    [
        [
            {
                "type": "input_audio",
                "input_audio": {"data": "base64data", "format": "wav"},
            }
        ],
        [{"input_audio": {"data": "base64data", "format": "wav"}}],
    ],
)
def test_system_message_warns_on_audio(audio_content):
    """Test that system messages with audio content trigger a warning."""
    with patch(
        "vllm.entrypoints.openai.chat_completion.protocol.logger"
    ) as mock_logger:
        ChatCompletionRequest(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "system",
                    "content": audio_content,
                }
            ],
        )

    mock_logger.warning_once.assert_called()
    call_args = str(mock_logger.warning_once.call_args)
    assert "System messages should only contain text" in call_args
    assert "input_audio" in call_args


@pytest.mark.parametrize(
    "video_content",
    [
        [{"type": "video_url", "video_url": {"url": "https://example.com/video.mp4"}}],
        [{"video_url": {"url": "https://example.com/video.mp4"}}],
    ],
)
def test_system_message_warns_on_video(video_content):
    """Test that system messages with video content trigger a warning."""
    with patch(
        "vllm.entrypoints.openai.chat_completion.protocol.logger"
    ) as mock_logger:
        ChatCompletionRequest(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "system",
                    "content": video_content,
                }
            ],
        )

    mock_logger.warning_once.assert_called()
    call_args = str(mock_logger.warning_once.call_args)
    assert "System messages should only contain text" in call_args
    assert "video_url" in call_args


def test_json_schema_response_format_missing_schema():
    """When response_format type is 'json_schema' but the json_schema field
    is not provided, request construction should raise a validation error
    so the API returns 400 instead of 500."""
    with pytest.raises(Exception, match="json_schema.*must be provided"):
        ChatCompletionRequest(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": "hello"}],
            response_format={"type": "json_schema"},
        )


@pytest.fixture
def mm_policy_renderer():
    renderer = HfRenderer(
        MockVllmConfig(MockModelConfig(), MockParallelConfig()), tokenizer=None
    )
    try:
        yield renderer
    finally:
        renderer.shutdown()


@pytest.mark.asyncio
async def test_online_renderer_rejects_mm_processor_kwargs_by_default(
    mm_policy_renderer,
):
    online_renderer = OnlineRenderer(
        model_config=mm_policy_renderer.model_config,
        renderer=mm_policy_renderer,
        request_logger=None,
    )

    request = ChatCompletionRequest(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": "hello"}],
        mm_processor_kwargs={
            "patch_size": 1,
            "vision_min_num_patches": 3_000_000_000,
        },
    )

    with pytest.raises(
        VLLMValidationError,
        match="Per-request mm_processor_kwargs are disabled",
    ):
        await online_renderer.preprocess_chat(
            request,
            request.messages,
        )


@pytest.mark.asyncio
async def test_online_renderer_rejects_media_io_kwargs_by_default(mm_policy_renderer):
    online_renderer = OnlineRenderer(
        model_config=mm_policy_renderer.model_config,
        renderer=mm_policy_renderer,
        request_logger=None,
    )

    request = ChatCompletionRequest(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": "hello"}],
        media_io_kwargs={"video": {"num_frames": 1_000_000}},
    )

    with pytest.raises(
        VLLMValidationError,
        match="Per-request media_io_kwargs are disabled",
    ):
        await online_renderer.preprocess_chat(
            request,
            request.messages,
        )


def test_trust_request_mm_kwargs_opt_in_allows_overrides(mm_policy_renderer):
    mm_policy_renderer.set_mm_request_policy(
        MultiModalRequestPolicy(trust_request_mm_kwargs=True)
    )
    mm_policy_renderer.validate_request_mm_kwargs(
        mm_processor_kwargs={"use_audio_in_video": True},
        media_io_kwargs={"video": {"num_frames": 4}},
    )


@pytest.mark.parametrize("format_value", [None, {}])
def test_structural_tag_response_format_invalid(format_value):
    """Malformed structural tags should be rejected during request validation."""
    with pytest.raises(
        VLLMValidationError,
        match="Invalid response_format structural_tag",
    ):
        ChatCompletionRequest(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": "hello"}],
            response_format={"type": "structural_tag", "format": format_value},
        )


@pytest.mark.parametrize("format_value", [None, {}])
def test_batch_structural_tag_response_format_invalid(format_value):
    """Batch chat should reject malformed structural tags at request parsing."""
    with pytest.raises(
        VLLMValidationError,
        match="Invalid response_format structural_tag",
    ):
        BatchChatCompletionRequest(
            model=MODEL_NAME,
            messages=[[{"role": "user", "content": "hello"}]],
            response_format={"type": "structural_tag", "format": format_value},
        )


@pytest.mark.parametrize(
    "structural_tag",
    [
        "not json",
        "",
        # json.loads raises a plain ValueError, not JSONDecodeError
        '{"type": "structural_tag", "x": ' + "1" * 5000 + "}",
    ],
)
def test_structured_outputs_structural_tag_invalid(structural_tag):
    """Malformed direct structured_outputs structural tags should be rejected."""
    with pytest.raises(
        VLLMValidationError,
        match="Invalid structured_outputs structural_tag",
    ):
        ChatCompletionRequest(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": "hello"}],
            structured_outputs={"structural_tag": structural_tag},
        )


@pytest.mark.parametrize("field", ["response_format", "structured_outputs"])
def test_deeply_nested_structural_tag_rejected(field):
    """Structural tags are compiled during request parsing, so a deeply nested
    one must be rejected there instead of blocking the server while converting,
    and reported as too deep rather than malformed."""
    schema = '{"type": "array", "items": ' * 200 + "{}" + "}" * 200
    tag = (
        '{"type": "structural_tag", "format": {"type": "json_schema", '
        f'"json_schema": {schema}}}}}'
    )
    value = json.loads(tag) if field == "response_format" else {"structural_tag": tag}
    with pytest.raises(VLLMValidationError, match="nested too deeply"):
        ChatCompletionRequest(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": "hello"}],
            **{field: value},
        )


@pytest.mark.parametrize("field_name", ["prompt_logprobs", "top_logprobs"])
def test_non_numeric_logprobs_rejected(field_name):
    """A non-numeric logprobs value must be a clean 400 validation error, not a
    TypeError from the mode='before' comparison (which surfaces as HTTP 500)."""
    with pytest.raises(VLLMValidationError, match=f"`{field_name}` must be an integer"):
        ChatCompletionRequest(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": "hello"}],
            **{field_name: "2"},
        )


@pytest.mark.parametrize("field_name", ["prompt_logprobs", "top_logprobs"])
@pytest.mark.parametrize("value", [1.5, -0.5, True, False])
def test_non_integer_logprobs_rejected(field_name, value):
    with pytest.raises(VLLMValidationError, match=f"`{field_name}` must be an integer"):
        ChatCompletionRequest(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": "hello"}],
            **{field_name: value},
        )


def test_chat_streaming_admission_rejection_is_http_503(
    monkeypatch: pytest.MonkeyPatch,
):
    engine = MagicMock(spec=AsyncLLM)
    engine.errored = False
    engine.model_config = MockModelConfig()
    engine.input_processor = MagicMock()
    engine.renderer = _build_renderer(engine.model_config)
    engine.generate_admitted = AsyncMock(side_effect=QueueOverflowError())

    async def reject_lazily(*args, **kwargs):
        raise QueueOverflowError()
        yield

    engine.generate = reject_lazily
    serving = _build_serving_chat(engine, monkeypatch)

    app = FastAPI()
    app.state.args = Namespace(log_error_stack=False, sse_keep_alive_interval=0)
    app.state.openai_serving_chat = serving
    attach_router(app)
    init_exception_handler(app)

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": MODEL_NAME,
                "messages": [{"role": "user", "content": "Test"}],
                "stream": True,
                "max_tokens": 1,
            },
        )

    assert response.status_code == 503, response.text
    assert response.headers["content-type"].startswith("application/json")
    error = response.json()["error"]
    assert error["code"] == 503
    assert "engine is currently busy" in error["message"]


def _chat_http_app(engine: AsyncLLM, serving_cls: type[OpenAIServingChat], **kwargs):
    model = engine.model_config
    template = "{% for m in messages %}{{ m.content }}{% endfor %}"
    engine.renderer.set_chat_template_config(
        ChatTemplateConfig(
            chat_template=template,
            chat_template_content_format="string",
        )
    )
    renderer = OnlineRenderer(
        model_config=model,
        renderer=engine.renderer,
        request_logger=None,
    )
    serving = serving_cls(
        engine,
        OpenAIServingModels(engine_client=engine, base_model_paths=BASE_MODEL_PATHS),
        response_role="assistant",
        online_renderer=renderer,
        request_logger=None,
        **kwargs,
    )
    app = FastAPI()
    app.state.args = Namespace(log_error_stack=False, sse_keep_alive_interval=0)
    init_exception_handler(app)
    return app, serving


async def _wait_for_engine_output():
    await asyncio.Event().wait()


def _http_test_engine(monkeypatch, *, submit, abort=None):
    # Use the real AsyncLLM and renderer, replacing only its subprocess IPC.
    core = MagicMock(spec=EngineCoreClient)
    core.resources = MagicMock(spec=BackgroundResources, engine_dead=False)
    core.add_request_async.side_effect = submit
    core.abort_requests_async.side_effect = abort
    core.get_supported_tasks_async.return_value = ("generate",)
    core.get_output_async.side_effect = _wait_for_engine_output
    monkeypatch.setattr(EngineCoreClient, "make_async_mp_client", lambda **_: core)
    config = VllmConfig(
        model_config=ModelConfig(model=MODEL_NAME, max_model_len=100),
        scheduler_config=SchedulerConfig(
            runner_type="generate", max_model_len=100, is_encoder_decoder=False
        ),
    )
    return AsyncLLM(config, Executor.get_class(config), log_stats=False)


def test_chat_streaming_parser_setup_failure_reclaims_request(monkeypatch):
    """No engine request may remain when a per-choice parser cannot be built."""
    pending: set[str] = set()
    parser_name = "test_choice_parser_setup_failure"

    class FailingChoiceParser(IdentityReasoningParser):
        request_instances = 0

        def __init__(self, tokenizer, *args, **kwargs):
            if kwargs.get("chat_template_kwargs") is not None:
                type(self).request_instances += 1
                if self.request_instances == 2:
                    raise VLLMValidationError("choice parser setup failed")
            super().__init__(tokenizer, *args, **kwargs)

    async def add_request(request):
        pending.add(request.request_id)

    async def abort_requests(request_ids):
        pending.difference_update(request_ids)

    engine = _http_test_engine(monkeypatch, submit=add_request, abort=abort_requests)
    ReasoningParserManager.register_module(
        parser_name, module=FailingChoiceParser, force=False
    )
    try:
        app, serving = _chat_http_app(
            engine, OpenAIServingChat, reasoning_parser=parser_name
        )
        app.state.openai_serving_chat = serving
        attach_router(app)
        with TestClient(app) as client:
            response = client.post(
                "/v1/chat/completions",
                json={
                    "model": MODEL_NAME,
                    "messages": [{"role": "user", "content": "Test"}],
                    "stream": True,
                    "max_tokens": 1,
                },
            )
        assert "choice parser setup failed" in response.text
        assert response.status_code == 200
        assert "data: [DONE]" in response.text
        assert not pending
        assert engine.get_num_unfinished_requests() == 0
    finally:
        engine.shutdown()
        ReasoningParserManager.reasoning_parsers.pop(parser_name)


@pytest.mark.parametrize("api", ["anthropic", "cohere"])
def test_chat_adapter_streaming_admission_rejection_stays_in_band(
    monkeypatch: pytest.MonkeyPatch, api: str
):
    """The OpenAI-only status fix must not change the adapter wire formats."""
    if api == "anthropic":
        serving_cls = AnthropicServingMessages
        path, state_attr = "/v1/messages", "anthropic_serving_messages"
        attach = attach_messages_route
    else:
        pytest.importorskip("cohere")
        from vllm.entrypoints.cohere.api_router import attach_router as attach
        from vllm.entrypoints.cohere.serving import CohereServingChatV2

        monkeypatch.setenv("VLLM_ENABLE_COHERE_API", "1")
        serving_cls = CohereServingChatV2
        path, state_attr = "/cohere/v2/chat", "cohere_serving_chat_v2"

    async def reject(_request):
        raise QueueOverflowError()

    engine = _http_test_engine(monkeypatch, submit=reject)
    try:
        app, serving = _chat_http_app(engine, serving_cls)
        setattr(app.state, state_attr, serving)
        attach(app)
        with TestClient(app) as client:
            response = client.post(
                path,
                json={
                    "model": MODEL_NAME,
                    "messages": [{"role": "user", "content": "Test"}],
                    "stream": True,
                    "max_tokens": 1,
                },
            )
        assert response.status_code == 200, response.text
        assert response.headers["content-type"].startswith("text/event-stream")
        if api == "anthropic":
            assert "event: error" in response.text
            assert "overloaded_error" in response.text
        else:
            assert '"finish_reason": "ERROR"' in response.text
            assert "data: [DONE]" in response.text
        assert "engine is currently busy" in response.text
        assert engine.get_num_unfinished_requests() == 0
    finally:
        engine.shutdown()
