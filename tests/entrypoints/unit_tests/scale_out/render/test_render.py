# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Tests for the /render endpoints that expose prompt preprocessing."""

import json
from http import HTTPStatus
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import meteorjson
import pytest
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from tests.entrypoints.unit_tests.openai.chat_completion.test_serving_chat import (
    MockModelConfig,
    MockParallelConfig,
    MockVllmConfig,
)
from tests.parser.test_beam_parser import PROMPT_TOKEN_IDS, BeamTokenizer
from vllm.entrypoints.anthropic.protocol import (
    AnthropicCountTokensRequest,
    AnthropicCountTokensResponse,
    AnthropicMessagesRequest,
)
from vllm.entrypoints.anthropic.serving import (
    AnthropicServingMessages,
    DisabledThinkingEffortResolver,
)
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.completion.protocol import CompletionRequest
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.entrypoints.scale_out.render.api_router import router
from vllm.entrypoints.scale_out.render.serving import ServingRender
from vllm.entrypoints.scale_out.token_in_token_out.protocol import (
    GenerateRequest,
    MultiModalFeatures,
    PlaceholderRangeInfo,
)
from vllm.entrypoints.serve.engine.protocol import ErrorResponse
from vllm.entrypoints.serve.exception_handling.register import init_exception_handler
from vllm.entrypoints.serve.utils.api_utils import create_json_response
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.renderers.hf import HfRenderer
from vllm.renderers.online_renderer import OnlineRenderer
from vllm.renderers.types import ChatTemplateConfig
from vllm.sampling_params import SamplingParams

MODEL_NAME = "vllm/tiny-random-LlamaForCausalLM"


@pytest.mark.parametrize("multiple", [False, True])
@pytest.mark.skip_global_cleanup
def test_render_response_serializes_multimodal_data_with_meteorjson(
    monkeypatch, multiple
):
    request = GenerateRequest(
        token_ids=[1, 2, 3],
        token_offsets=[(0, 1), (1, 2), (2, 3)],
        sampling_params=SamplingParams(max_tokens=1, logit_bias={1: -1.0}),
        model="测试模型",
        features=MultiModalFeatures(
            mm_hashes={"image": ["hash"]},
            mm_placeholders={"image": [PlaceholderRangeInfo(offset=1, length=1)]},
            kwargs_data={"image": ["abc" * 10000]},
        ),
    )
    result = [request, request] if multiple else request
    content = (
        [request.model_dump(), request.model_dump()]
        if multiple
        else request.model_dump()
    )

    expected = json.loads(JSONResponse(content=content).body)
    encode_json = MagicMock(wraps=meteorjson.dumps)
    monkeypatch.setattr(meteorjson, "dumps", encode_json)
    response = create_json_response(result)

    encode_json.assert_called_once()
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/json"
    assert int(response.headers["content-length"]) == len(response.body)
    assert json.loads(response.body) == expected


def _build_serving_render(monkeypatch: pytest.MonkeyPatch) -> ServingRender:
    serving = ServingRender.__new__(ServingRender)
    serving.model_config = MockModelConfig()
    serving.default_sampling_params = {}
    serving.override_max_tokens = None
    serving.tool_server = MagicMock()
    config = MockVllmConfig(serving.model_config, MockParallelConfig())
    renderer = HfRenderer(config, tokenizer=None)
    renderer.set_chat_template_config(
        ChatTemplateConfig(trust_request_chat_template=True)
    )
    serving.online_renderer = OnlineRenderer(
        serving.model_config, renderer, request_logger=None
    )
    monkeypatch.setattr(serving, "_check_model", AsyncMock(return_value=None))
    return serving


def _render_http_client(serving: ServingRender) -> TestClient:
    app = FastAPI()
    init_exception_handler(app)
    app.include_router(router)
    app.state.serving_render = serving
    app.state.args = SimpleNamespace(log_error_stack=False)
    return TestClient(app)


@pytest.mark.skip_global_cleanup
def test_placeholder_metadata_fields_reuse_renderer_mm_processor(
    monkeypatch: pytest.MonkeyPatch,
):
    serving = _build_serving_render(monkeypatch)
    monkeypatch.setattr(
        MULTIMODAL_REGISTRY,
        "create_processor",
        MagicMock(side_effect=AssertionError("built a new processor")),
    )
    assert serving._placeholder_metadata_fields("image") == set()

    mm_processor = MagicMock()
    fields = mm_processor.info.data_parser.placeholder_metadata_fields
    fields.return_value = {"image_grid_thw"}
    serving.online_renderer.renderer.mm_processor = mm_processor

    assert serving._placeholder_metadata_fields("image") == {"image_grid_thw"}
    fields.assert_called_once_with("image")


@pytest.mark.asyncio
@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize(
    "configured_effort, thinking, expected_effort",
    [
        ("auto", {"type": "disabled"}, "low"),
        ("high", {"type": "disabled"}, "high"),
        ("none", {"type": "disabled"}, "none"),
        ("high", None, "medium"),
    ],
)
async def test_render_messages_resolves_disabled_thinking(
    monkeypatch: pytest.MonkeyPatch, configured_effort, thinking, expected_effort
):
    serving = _build_serving_render(monkeypatch)
    serving._merge_inline_system = False
    serving._disabled_thinking_effort_resolver = DisabledThinkingEffortResolver(
        serving.online_renderer, configured_effort
    )

    async def render_chat(request, **kwargs):
        if configured_effort == "auto" and request.reasoning_effort == "none":
            raise ValueError("This renderer does not support reasoning_effort=none")
        return [], [{"prompt_token_ids": [7, 8, 9]}]

    render_chat_mock = AsyncMock(side_effect=render_chat)
    monkeypatch.setattr(serving.online_renderer, "render_chat", render_chat_mock)
    request = AnthropicMessagesRequest(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=12,
        thinking=thinking,
        output_config={"effort": "medium"},
    )

    response = await serving.render_messages_request(request)

    assert isinstance(response, GenerateRequest)
    assert response.token_ids == [7, 8, 9]
    assert render_chat_mock.await_args is not None
    rendered_request = render_chat_mock.await_args.args[0]
    assert rendered_request.reasoning_effort == expected_effort
    assert render_chat_mock.await_count == (2 if configured_effort == "auto" else 1)


@pytest.mark.asyncio
@pytest.mark.skip_global_cleanup
async def test_scale_out_reuses_token_counting_effort_probe(
    monkeypatch: pytest.MonkeyPatch,
):
    from vllm.entrypoints.scale_out.factories import init_scale_out_state

    renderer = MagicMock()
    renderer.model_config.is_encoder_decoder = False
    renderer.model_config.get_diff_sampling_param.return_value = {}
    renderer.chat_template_config.chat_template = None

    async def render_chat(request, raw_request=None, **kwargs):
        if request.reasoning_effort == "none":
            raise ValueError("unsupported none")
        return [], [{"prompt_token_ids": [7, 8, 9]}]

    renderer.render_chat = AsyncMock(side_effect=render_chat)
    messages = AnthropicServingMessages.__new__(AnthropicServingMessages)
    messages._merge_inline_system = False
    messages.disabled_thinking_effort_resolver = DisabledThinkingEffortResolver(
        renderer
    )
    monkeypatch.setattr(messages, "render_chat_request", renderer.render_chat)
    state = SimpleNamespace(
        anthropic_serving_messages=messages,
        online_renderer=renderer,
        online_derenderer=MagicMock(),
        openai_serving_models=MagicMock(),
        tool_server=None,
    )
    init_scale_out_state(
        state, MagicMock(mm_tensor_refs_config=None), MagicMock(), None
    )
    # Exercise conversion through both handlers without sampling or generation.
    state.serving_render.render_chat_request = renderer.render_chat
    fields = dict(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": "Hello"}],
        thinking={"type": "disabled"},
    )
    count = await messages.count_tokens(AnthropicCountTokensRequest(**fields))
    assert isinstance(count, AnthropicCountTokensResponse)
    assert count.input_tokens == 3
    _, (rendered,) = await state.serving_render.render_messages_request(
        AnthropicMessagesRequest(**fields, max_tokens=12)
    )
    assert rendered["prompt_token_ids"] == [7, 8, 9]
    assert [
        call.args[0].reasoning_effort for call in renderer.render_chat.await_args_list
    ] == ["none", "low", "low"]


@pytest.mark.asyncio
@pytest.mark.skip_global_cleanup
async def test_render_completion_rejects_beam_search(monkeypatch: pytest.MonkeyPatch):
    serving = _build_serving_render(monkeypatch)
    render_completion = AsyncMock(return_value=[{"prompt_token_ids": [7, 8, 9]}])
    monkeypatch.setattr(serving.online_renderer, "render_completion", render_completion)
    request = CompletionRequest(
        model=MODEL_NAME,
        prompt="Test prompt",
        use_beam_search=True,
        n=2,
        length_penalty=0.7,
    )

    response = await serving.render_completion_request(request)

    assert isinstance(response, ErrorResponse)
    assert response.error.code == 400
    assert (
        response.error.message == "Beam search is not supported by the render endpoint"
    )
    render_completion.assert_not_awaited()


@pytest.mark.skip_global_cleanup
def test_responses_render_route_is_registered():
    assert any(route.path == "/v1/responses/render" for route in router.routes)


@pytest.mark.skip_global_cleanup
def test_responses_render_route_documents_not_implemented():
    route = next(
        route for route in router.routes if route.path == "/v1/responses/render"
    )

    assert HTTPStatus.NOT_IMPLEMENTED.value in route.responses


@pytest.mark.asyncio
@pytest.mark.skip_global_cleanup
async def test_render_responses_returns_generate_request_without_stored_state(
    monkeypatch: pytest.MonkeyPatch,
):
    serving = _build_serving_render(monkeypatch)
    render_responses = AsyncMock(
        return_value=MagicMock(
            messages=[{"role": "user", "content": "Test prompt"}],
            engine_input={"prompt_token_ids": [7, 8, 9]},
        )
    )
    monkeypatch.setattr(serving.online_renderer, "render_responses", render_responses)
    request = ResponsesRequest(
        model=MODEL_NAME,
        input="Test prompt",
        max_output_tokens=12,
        stream=True,
        cache_salt="request-salt",
        priority=3,
        kv_transfer_params={"do_remote_prefill": True},
        ec_transfer_params={"remote": True},
    )

    response = await serving.render_responses_request(request)

    assert isinstance(response, GenerateRequest)
    assert response.token_ids == [7, 8, 9]
    assert response.request_id == request.request_id
    assert response.reasoning_parser_kwargs is None
    assert response.sampling_params.max_tokens == 12
    assert response.model == MODEL_NAME
    assert response.stream is True
    assert response.cache_salt == "request-salt"
    assert response.priority == 3
    assert response.kv_transfer_params == {"do_remote_prefill": True}
    assert response.ec_transfer_params == {"remote": True}
    assert response.sampling_params.extra_args is None
    render_responses.assert_awaited_once_with(
        request,
        previous_messages=None,
        previous_response_outputs=None,
        tool_server=serving.tool_server,
        skip_mm_cache=True,
    )


@pytest.mark.asyncio
@pytest.mark.skip_global_cleanup
async def test_render_chat_hoists_transfer_params_out_of_extra_args(
    monkeypatch: pytest.MonkeyPatch,
):
    serving = _build_serving_render(monkeypatch)
    monkeypatch.setattr(
        serving.online_renderer,
        "render_chat",
        AsyncMock(return_value=([], [{"prompt_token_ids": [7, 8, 9]}])),
    )
    request = ChatCompletionRequest(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": "Test prompt"}],
        chat_template_kwargs={"enable_thinking": False},
        kv_transfer_params={"do_remote_prefill": True},
        ec_transfer_params={"remote": True},
        vllm_xargs={"foo": 1},
    )

    response = await serving.render_chat_request(request)

    assert isinstance(response, GenerateRequest)
    assert response.reasoning_parser_kwargs is None
    assert response.parse_context is not None
    assert response.parse_context.chat_template_kwargs["enable_thinking"] is False
    assert response.kv_transfer_params == {"do_remote_prefill": True}
    assert response.ec_transfer_params == {"remote": True}
    assert response.sampling_params.extra_args == {"foo": 1}


@pytest.mark.asyncio
@pytest.mark.skip_global_cleanup
async def test_render_completion_hoists_transfer_params_for_every_prompt(
    monkeypatch: pytest.MonkeyPatch,
):
    serving = _build_serving_render(monkeypatch)
    monkeypatch.setattr(
        serving.online_renderer,
        "render_completion",
        AsyncMock(
            return_value=[
                {"prompt_token_ids": [7, 8, 9]},
                {"prompt_token_ids": [4, 5]},
            ]
        ),
    )
    request = CompletionRequest(
        model=MODEL_NAME,
        prompt=["a", "b"],
        kv_transfer_params={"remote_engine_id": "e0"},
        ec_transfer_params={"remote": True},
    )

    responses = await serving.render_completion_request(request)

    assert not isinstance(responses, ErrorResponse)
    assert len(responses) == 2
    for response in responses:
        assert response.kv_transfer_params == {"remote_engine_id": "e0"}
        assert response.ec_transfer_params == {"remote": True}
        assert response.sampling_params.extra_args is None


@pytest.mark.asyncio
@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize("return_token_ids", [None, True])
async def test_render_forwards_return_token_ids(
    monkeypatch: pytest.MonkeyPatch, return_token_ids
):
    """The engine only returns prompt_token_ids which derender needs to
    answer `return_token_ids` when the GenerateRequest asks for them."""
    serving = _build_serving_render(monkeypatch)
    monkeypatch.setattr(
        serving.online_renderer,
        "render_chat",
        AsyncMock(return_value=([], [{"prompt_token_ids": [7, 8, 9]}])),
    )
    monkeypatch.setattr(
        serving.online_renderer,
        "render_completion",
        AsyncMock(return_value=[{"prompt_token_ids": [7, 8, 9]}]),
    )

    chat = await serving.render_chat_request(
        ChatCompletionRequest(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": "Test prompt"}],
            return_token_ids=return_token_ids,
        )
    )
    completions = await serving.render_completion_request(
        CompletionRequest(
            model=MODEL_NAME, prompt="a", return_token_ids=return_token_ids
        )
    )

    assert isinstance(chat, GenerateRequest)
    assert not isinstance(completions, ErrorResponse)
    (completion,) = completions
    assert chat.return_token_ids == return_token_ids
    assert completion.return_token_ids == return_token_ids


@pytest.mark.asyncio
@pytest.mark.skip_global_cleanup
async def test_render_responses_rejects_previous_response_id(
    monkeypatch: pytest.MonkeyPatch,
):
    serving = _build_serving_render(monkeypatch)
    render_responses = AsyncMock()
    monkeypatch.setattr(serving.online_renderer, "render_responses", render_responses)
    request = ResponsesRequest(
        model=MODEL_NAME,
        input="Test prompt",
        previous_response_id="resp_previous",
    )

    response = await serving.render_responses_request(request)

    assert isinstance(response, ErrorResponse)
    assert response.error.code == 400
    assert response.error.param == "previous_response_id"
    render_responses.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.skip_global_cleanup
async def test_render_responses_rejects_empty_token_ids(
    monkeypatch: pytest.MonkeyPatch,
):
    serving = _build_serving_render(monkeypatch)
    monkeypatch.setattr(
        serving.online_renderer,
        "render_responses",
        AsyncMock(
            return_value=MagicMock(
                messages=[],
                engine_input={"prompt_token_ids": []},
            )
        ),
    )

    response = await serving.render_responses_request(
        ResponsesRequest(model=MODEL_NAME, input="Test prompt")
    )

    assert isinstance(response, ErrorResponse)
    assert response.error.message == "No token_ids rendered"


@pytest.mark.asyncio
@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize("use_harmony", [False, True])
async def test_render_responses_carries_reasoning_parser_kwargs(
    monkeypatch: pytest.MonkeyPatch, use_harmony: bool
):
    """/v1/responses gives the engine's reasoning parser the effective template
    kwargs, so the rendered request must carry them to generate."""
    serving = _build_serving_render(monkeypatch)
    online = serving.online_renderer
    online.use_harmony = use_harmony
    online.parser = MagicMock(reasoning_parser_cls=object)
    online.chat_template_config.chat_template = None
    online.chat_template_config.chat_template_content_format = "auto"
    online.chat_template_config.default_chat_template_kwargs = {"enable_thinking": True}
    monkeypatch.setattr(
        online,
        "render_responses",
        AsyncMock(
            return_value=MagicMock(messages=[], engine_input={"prompt_token_ids": [7]})
        ),
    )
    request = ResponsesRequest(
        model=MODEL_NAME,
        input="Test prompt",
        chat_template_kwargs={"enable_thinking": False},
    )

    response = await serving.render_responses_request(request)

    assert not isinstance(response, ErrorResponse)
    assert response.reasoning_parser_kwargs is not None
    kwargs = response.reasoning_parser_kwargs.chat_template_kwargs
    if use_harmony:
        assert kwargs == {}
    else:
        assert kwargs["enable_thinking"] is False


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize("prompt", [[9999999], [1, 9999999]])
def test_completions_render_rejects_out_of_vocab_token_ids_over_http(
    monkeypatch: pytest.MonkeyPatch, prompt: list[int]
):
    """POST /v1/completions/render must reject OOV token ids, not only
    private _process_tokens helpers."""
    serving = _build_serving_render(monkeypatch)
    response = _render_http_client(serving).post(
        "/v1/completions/render",
        json={"model": MODEL_NAME, "prompt": prompt},
    )

    assert response.status_code == 400
    error = response.json()["error"]
    assert error["type"] == "BadRequestError"
    assert "out of vocabulary" in error["message"]


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize(
    ("prompt_token_ids", "expected_reasoning_ended"),
    [
        (PROMPT_TOKEN_IDS, True),
        (PROMPT_TOKEN_IDS + [201, 101, 202, 103], None),
    ],
)
def test_responses_render_forwards_parser_grammar_reasoning_ended(
    monkeypatch: pytest.MonkeyPatch,
    prompt_token_ids: list[int],
    expected_reasoning_ended: bool | None,
):
    """A parser grammar that already covers reasoning sets `_grammar_from_parser`
    during `render_responses`, so `/v1/responses/render` must forward
    `reasoning_ended=True` to `/inference/v1/generate` like `/v1/responses`."""
    serving = _build_serving_render(monkeypatch)
    config = MockVllmConfig(serving.model_config, MockParallelConfig())
    renderer = HfRenderer(config, tokenizer=BeamTokenizer())
    renderer.set_chat_template_config(
        ChatTemplateConfig(trust_request_chat_template=True)
    )
    monkeypatch.setattr(
        renderer,
        "render_chat_async",
        AsyncMock(return_value=([[]], [{"prompt_token_ids": list(prompt_token_ids)}])),
    )
    serving.online_renderer = OnlineRenderer(
        serving.model_config,
        renderer,
        request_logger=None,
        reasoning_parser="beam",
        tool_parser="beam",
        enable_auto_tools=True,
    )

    response = _render_http_client(serving).post(
        "/v1/responses/render",
        json={
            "model": MODEL_NAME,
            "input": "Weather?",
            "tools": [
                {
                    "type": "function",
                    "name": "get_weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                    },
                }
            ],
            "tool_choice": "required",
        },
    )

    assert response.status_code == 200, response.text
    data = response.json()
    assert data["sampling_params"]["structured_outputs"]["structural_tag"] is not None
    assert data.get("reasoning_ended") is expected_reasoning_ended
