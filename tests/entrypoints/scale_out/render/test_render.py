# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Tests for the /render endpoints that expose prompt preprocessing."""

import json
from http import HTTPStatus
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import numpy as np
import orjson
import pytest
import pytest_asyncio
import torch
from fastapi.responses import JSONResponse
from PIL import Image

from tests.utils import RemoteLaunchRenderServer
from vllm.config import ModelConfig, VllmConfig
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
from vllm.entrypoints.openai.models.protocol import BaseModelPath
from vllm.entrypoints.openai.models.serving import OpenAIModelRegistry
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.entrypoints.scale_out.render.api_router import router
from vllm.entrypoints.scale_out.render.serving import ServingRender
from vllm.entrypoints.scale_out.token_in_token_out.mm_serde import (
    decode_mm_kwargs_item,
)
from vllm.entrypoints.scale_out.token_in_token_out.protocol import (
    GenerateRequest,
    MultiModalFeatures,
    PlaceholderRangeInfo,
)
from vllm.entrypoints.serve.engine.protocol import ErrorResponse
from vllm.entrypoints.serve.utils.api_utils import create_json_response
from vllm.multimodal.utils import encode_image_url, encode_video_url
from vllm.renderers import renderer_from_config
from vllm.renderers.online_renderer import OnlineRenderer
from vllm.sampling_params import SamplingParams
from vllm.utils.serial_utils import tensor2base64

MODEL_NAME = "vllm/tiny-random-LlamaForCausalLM"
GPT_OSS_MODEL_NAME = "openai/gpt-oss-20b"
DEEPSEEK_V41_MODEL_NAME = "deepseek-ai/DeepSeek-V4.1-Flash"


@pytest.mark.parametrize("multiple", [False, True])
@pytest.mark.skip_global_cleanup
def test_render_response_serializes_multimodal_data_with_orjson(monkeypatch, multiple):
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
    encode_json = MagicMock(wraps=orjson.dumps)
    monkeypatch.setattr(orjson, "dumps", encode_json)
    response = create_json_response(result)

    encode_json.assert_called_once()
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/json"
    assert int(response.headers["content-length"]) == len(response.body)
    assert json.loads(response.body) == expected


def _build_serving_render(monkeypatch: pytest.MonkeyPatch) -> ServingRender:
    serving = ServingRender.__new__(ServingRender)
    serving.model_config = SimpleNamespace(
        max_model_len=100,
        is_encoder_decoder=False,
    )
    serving.default_sampling_params = {}
    serving.override_max_tokens = None
    serving.tool_server = MagicMock()
    serving.online_renderer = MagicMock()
    serving.online_renderer.create_error_response = (
        OnlineRenderer.create_error_response.__get__(serving.online_renderer)
    )
    serving.online_renderer.validate_chat_template = (
        OnlineRenderer.validate_chat_template.__get__(serving.online_renderer)
    )
    serving.online_renderer.trust_request_chat_template = True
    serving.online_renderer.parser = None
    monkeypatch.setattr(serving, "_check_model", AsyncMock(return_value=None))
    return serving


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
    serving.online_renderer.model_config = serving.model_config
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
    renderer.chat_template = None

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


@pytest.fixture(scope="module")
def qwen2_vl_serving_render() -> ServingRender:
    model_config = ModelConfig(
        QWEN2_VL_MODEL, limit_mm_per_prompt={"image": 1}, enable_prompt_embeds=True
    )
    online_renderer = OnlineRenderer(
        model_config=model_config,
        renderer=renderer_from_config(VllmConfig(model_config=model_config)),
        request_logger=None,
        chat_template=None,
        chat_template_content_format="auto",
    )
    models = OpenAIModelRegistry(
        model_config=model_config,
        base_model_paths=[
            BaseModelPath(name=QWEN2_VL_MODEL, model_path=QWEN2_VL_MODEL)
        ],
    )
    return ServingRender(models, online_renderer)


def _spy_image_transform(
    monkeypatch: pytest.MonkeyPatch, serving: ServingRender
) -> list[tuple[int, int]]:
    image_processor = (
        serving.online_renderer.renderer.get_mm_processor().info.get_image_processor()
    )
    seen_sizes: list[tuple[int, int]] = []
    preprocess = image_processor.preprocess

    def spy(images, *args, **kwargs):
        image_list = images if isinstance(images, list) else [images]
        seen_sizes.extend(image.size for image in image_list)
        return preprocess(images, *args, **kwargs)

    monkeypatch.setattr(image_processor, "preprocess", spy)
    return seen_sizes


@pytest.mark.asyncio
@pytest.mark.parametrize("mm_payload", ["tensors", "none"])
async def test_render_with_prompt_embeds_transforms_images_only_for_tensors(
    monkeypatch: pytest.MonkeyPatch,
    qwen2_vl_serving_render: ServingRender,
    mm_payload: str,
):
    """A chat mixing prompt embeds with an image follows the same rule.

    Prompt embeds have no metadata, so "metadata" is rejected and not tested here.
    """
    serving = qwen2_vl_serving_render
    seen_sizes = _spy_image_transform(monkeypatch, serving)
    hidden_size = serving.online_renderer.model_config.get_hidden_size()
    embeds = tensor2base64(torch.zeros(3, hidden_size, dtype=torch.bfloat16))
    image = Image.new("RGB", (452, 341), color=(len(mm_payload), 7, 59))

    response = await serving.render_chat_request(
        ChatCompletionRequest(
            model=QWEN2_VL_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "prompt_embeds", "data": embeds},
                        {
                            "type": "image_url",
                            "image_url": {"url": encode_image_url(image)},
                        },
                    ],
                }
            ],
            mm_payload=mm_payload,
        )
    )

    assert not isinstance(response, ErrorResponse), response
    assert ((452, 341) in seen_sizes) is (mm_payload == "tensors")


@pytest.mark.asyncio
@pytest.mark.parametrize("mm_payload", ["tensors", "metadata", "none"])
@pytest.mark.parametrize("endpoint", ["chat", "responses"])
async def test_render_transforms_input_images_only_for_tensors(
    monkeypatch: pytest.MonkeyPatch,
    qwen2_vl_serving_render: ServingRender,
    endpoint: str,
    mm_payload: str,
):
    """The input image reaches the HF transform only when tensors are requested."""
    serving = qwen2_vl_serving_render
    seen_sizes = _spy_image_transform(monkeypatch, serving)
    # A color per case, so the processor cache cannot serve an earlier case.
    color = (len(endpoint), len(mm_payload), 59)
    image = Image.new("RGB", (452, 341), color=color)
    url = encode_image_url(image)
    if endpoint == "chat":
        response = await serving.render_chat_request(
            ChatCompletionRequest(
                model=QWEN2_VL_MODEL,
                messages=[
                    {
                        "role": "user",
                        "content": [{"type": "image_url", "image_url": {"url": url}}],
                    }
                ],
                mm_payload=mm_payload,
            )
        )
    else:
        response = await serving.render_responses_request(
            ResponsesRequest(
                model=QWEN2_VL_MODEL,
                input=[
                    {
                        "role": "user",
                        "content": [{"type": "input_image", "image_url": url}],
                    }
                ],
                mm_payload=mm_payload,
            )
        )

    assert not isinstance(response, ErrorResponse), response
    assert ((452, 341) in seen_sizes) is (mm_payload == "tensors")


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
        mm_metadata_only=False,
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
        kv_transfer_params={"do_remote_prefill": True},
        ec_transfer_params={"remote": True},
        vllm_xargs={"foo": 1},
    )

    response = await serving.render_chat_request(request)

    assert isinstance(response, GenerateRequest)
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
        kv_transfer_params={"do_remote_prefill": True},
        ec_transfer_params={"remote": True},
    )

    responses = await serving.render_completion_request(request)

    assert not isinstance(responses, ErrorResponse)
    assert len(responses) == 2
    for response in responses:
        assert response.kv_transfer_params == {"do_remote_prefill": True}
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
async def test_render_responses_carries_reasoning_parser_kwargs(
    monkeypatch: pytest.MonkeyPatch,
):
    """/v1/responses gives the engine's reasoning parser the effective template
    kwargs, so the rendered request must carry them to generate."""
    serving = _build_serving_render(monkeypatch)
    online = serving.online_renderer
    online.parser = MagicMock(reasoning_parser_cls=object)
    online.chat_template = None
    online.chat_template_content_format = "auto"
    online.default_chat_template_kwargs = {"enable_thinking": True}
    monkeypatch.setattr(
        online,
        "effective_chat_template_kwargs",
        (OnlineRenderer.effective_chat_template_kwargs.__get__(online)),
    )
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
    assert kwargs["enable_thinking"] is False


@pytest.fixture(scope="module")
def server():
    args: list[str] = ["--trust-request-chat-template"]

    with RemoteLaunchRenderServer(MODEL_NAME, args) as remote_server:
        yield remote_server


def test_cohere_request_template_rejected_with_server_template():
    pytest.importorskip("cohere_melody")
    model = "facebook/opt-125m"
    args = [
        "--tokenizer-mode",
        "cohere",
        "--served-model-name",
        model,
        "--trust-request-chat-template",
        "--chat-template",
        "{{ 'Configured template' }}",
        "--chat-template-content-format",
        "openai",
    ]
    with RemoteLaunchRenderServer(model, args) as cohere_server:
        chat = {
            "model": model,
            "messages": [{"role": "user", "content": "Hello"}],
        }
        for endpoint in ("v1/chat/completions/render", "tokenize"):
            url = cohere_server.url_for(endpoint)
            valid = httpx.post(url, json=chat, timeout=10)
            assert valid.status_code == 200
            invalid = httpx.post(
                url,
                json={**chat, "chat_template": "{{ 'Request template' }}"},
                timeout=10,
            )
            assert invalid.status_code == 400
            assert invalid.json()["error"]["param"] == "chat_template"

        invalid_responses = httpx.post(
            cohere_server.url_for("v1/responses/render"),
            json={
                "model": model,
                "input": "Hello",
                "chat_template_kwargs": {"chat_template": "{{ 'Request template' }}"},
            },
            timeout=10,
        )
        assert invalid_responses.status_code == 400
        assert invalid_responses.json()["error"]["param"] == "chat_template"


@pytest_asyncio.fixture
async def client(server):
    async with httpx.AsyncClient(
        base_url=server.url_for(""), timeout=30.0
    ) as http_client:
        yield http_client


@pytest.mark.asyncio
async def test_responses_render_basic(client):
    response = await client.post(
        "/v1/responses/render",
        json={
            "model": MODEL_NAME,
            "input": "When should a Responses handler return an empty string?",
            "max_output_tokens": 7,
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert data["model"] == MODEL_NAME
    assert data["request_id"].startswith("resp_")
    assert data["sampling_params"]["max_tokens"] == 7
    assert data["token_ids"]


@pytest.mark.asyncio
async def test_responses_render_input_list_reports_only_first_invalid_item(client):
    invalid_item = {"type": "message", "role": "user"}
    first = await client.post(
        "/v1/responses/render", json={"model": MODEL_NAME, "input": [invalid_item]}
    )
    multiple = await client.post(
        "/v1/responses/render",
        json={"model": MODEL_NAME, "input": [invalid_item, invalid_item]},
    )

    assert first.status_code == multiple.status_code == 400
    first_summary = first.json()["error"]["message"].splitlines()[0]
    assert multiple.json()["error"]["message"].splitlines()[0] == first_summary


@pytest.mark.asyncio
async def test_responses_render_includes_prior_input_items(client):
    current_turn = {
        "role": "user",
        "content": "Which color should I remember?",
    }
    current_turn_response = await client.post(
        "/v1/responses/render",
        json={"model": MODEL_NAME, "input": [current_turn]},
    )
    multi_turn_response = await client.post(
        "/v1/responses/render",
        json={
            "model": MODEL_NAME,
            "input": [
                {"role": "user", "content": "Remember the color cobalt."},
                {"role": "assistant", "content": "I will remember cobalt."},
                current_turn,
            ],
        },
    )

    assert current_turn_response.status_code == 200
    assert multi_turn_response.status_code == 200
    current_turn_token_ids = current_turn_response.json()["token_ids"]
    multi_turn_token_ids = multi_turn_response.json()["token_ids"]
    assert len(multi_turn_token_ids) > len(current_turn_token_ids)


@pytest.mark.asyncio
async def test_responses_render_rejects_previous_response_id_over_http(client):
    response = await client.post(
        "/v1/responses/render",
        json={
            "model": MODEL_NAME,
            "input": "Continue the previous response.",
            "previous_response_id": "resp_previous",
        },
    )

    assert response.status_code == 400
    error = response.json()["error"]
    assert error["type"] == "invalid_request_error"
    assert error["param"] == "previous_response_id"


@pytest.mark.asyncio
async def test_completion_render_basic(client):
    """Test basic completion render endpoint."""
    # Make request to render endpoint
    response = await client.post(
        "/v1/completions/render",
        json={
            "model": MODEL_NAME,
            "prompt": "When should a chat-completions handler return an empty string?",
        },
    )

    assert response.status_code == 200
    data = response.json()

    # Verify response structure - list of GenerateRequest
    assert isinstance(data, list)
    assert len(data) > 0

    # Verify first prompt is a GenerateRequest
    first_prompt = data[0]
    assert "token_ids" in first_prompt
    assert "sampling_params" in first_prompt
    assert "model" in first_prompt
    assert "request_id" in first_prompt
    assert isinstance(first_prompt["token_ids"], list)
    assert len(first_prompt["token_ids"]) > 0
    assert first_prompt["model"] == MODEL_NAME
    assert first_prompt["request_id"].startswith("cmpl-")


@pytest.mark.asyncio
async def test_chat_completion_render_basic(client):
    """Test basic chat completion render endpoint."""
    # Make request to render endpoint
    response = await client.post(
        "/v1/chat/completions/render",
        json={
            "model": MODEL_NAME,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Returning an empty string for the prompt may be confusing."
                    ),
                }
            ],
        },
    )

    assert response.status_code == 200
    data = response.json()

    # Verify response structure - should be a GenerateRequest
    assert isinstance(data, dict)
    assert "token_ids" in data
    assert isinstance(data["token_ids"], list)
    assert len(data["token_ids"]) > 0

    # Verify token IDs are integers and BOS token is present
    token_ids = data["token_ids"]
    assert all(isinstance(tid, int) for tid in token_ids)
    assert token_ids[0] == 1


@pytest.mark.asyncio
async def test_completion_render_multiple_prompts(client):
    """Test completion render with multiple prompts."""
    response = await client.post(
        "/v1/completions/render",
        json={
            "model": MODEL_NAME,
            "prompt": ["Hello world", "Goodbye world"],
        },
    )

    assert response.status_code == 200
    data = response.json()

    # Should return two GenerateRequest items
    assert isinstance(data, list)
    assert len(data) == 2

    # Verify both prompts have GenerateRequest fields
    for prompt in data:
        assert "token_ids" in prompt
        assert "sampling_params" in prompt
        assert "model" in prompt
        assert "request_id" in prompt
        assert len(prompt["token_ids"]) > 0
        assert prompt["request_id"].startswith("cmpl-")


CHAT_BODY = {
    "model": MODEL_NAME,
    "messages": [{"role": "user", "content": "Hello"}],
}


@pytest.mark.asyncio
async def test_chat_render_honors_body_request_id(client):
    response = await client.post(
        "/v1/chat/completions/render", json={**CHAT_BODY, "request_id": "abc"}
    )

    assert response.status_code == 200
    assert response.json()["request_id"] == "chatcmpl-abc"


@pytest.mark.asyncio
async def test_chat_render_header_request_id_wins(client):
    response = await client.post(
        "/v1/chat/completions/render",
        json={**CHAT_BODY, "request_id": "abc"},
        headers={"X-Request-Id": "hdr"},
    )

    assert response.status_code == 200
    assert response.json()["request_id"] == "chatcmpl-hdr"


@pytest.mark.asyncio
async def test_chat_render_generates_unique_request_ids(client):
    ids = set()
    for _ in range(2):
        response = await client.post("/v1/chat/completions/render", json=CHAT_BODY)
        assert response.status_code == 200
        request_id = response.json()["request_id"]
        assert request_id.startswith("chatcmpl-")
        ids.add(request_id)

    assert len(ids) == 2


@pytest.mark.asyncio
async def test_completion_render_request_id_single_prompt(client):
    response = await client.post(
        "/v1/completions/render",
        json={"model": MODEL_NAME, "prompt": "Hello world", "request_id": "abc"},
    )

    assert response.status_code == 200
    assert [r["request_id"] for r in response.json()] == ["cmpl-abc"]


@pytest.mark.asyncio
async def test_completion_render_request_id_multiple_prompts(client):
    response = await client.post(
        "/v1/completions/render",
        json={
            "model": MODEL_NAME,
            "prompt": ["Hello world", "Goodbye world"],
            "request_id": "abc",
        },
        headers={"X-Request-Id": "hdr"},
    )

    assert response.status_code == 200
    assert [r["request_id"] for r in response.json()] == ["cmpl-hdr-0", "cmpl-hdr-1"]


@pytest.mark.asyncio
async def test_chat_completion_render_multi_turn(client):
    """Test chat completion render with multi-turn conversation."""
    response = await client.post(
        "/v1/chat/completions/render",
        json={
            "model": MODEL_NAME,
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi there!"},
                {"role": "user", "content": "How are you?"},
            ],
        },
    )

    assert response.status_code == 200
    data = response.json()

    # Verify tokenization occurred
    assert isinstance(data, dict)
    assert "token_ids" in data
    assert isinstance(data["token_ids"], list)
    assert len(data["token_ids"]) > 0


@pytest.mark.asyncio
async def test_chat_completion_render_with_stream_true(client):
    """Render accepts stream params but still returns JSON (non-streamed)."""
    response = await client.post(
        "/v1/chat/completions/render",
        json={
            "model": MODEL_NAME,
            "stream": True,
            "stream_options": {
                "include_usage": True,
                "continuous_usage_stats": True,
            },
            "messages": [
                {
                    "role": "user",
                    "content": "Stream options should be accepted by /render.",
                }
            ],
        },
    )

    assert response.status_code == 200
    assert response.headers.get("content-type", "").startswith("application/json")

    data = response.json()
    assert isinstance(data, dict)
    assert "token_ids" in data
    assert isinstance(data["token_ids"], list)
    assert len(data["token_ids"]) > 0

    # /render should preserve stream fields on the returned token-in request.
    assert data.get("stream") is True
    assert isinstance(data.get("stream_options"), dict)
    assert data["stream_options"].get("include_usage") is True
    assert data["stream_options"].get("continuous_usage_stats") is True


@pytest.mark.asyncio
async def test_completion_render_error_invalid_model(client):
    """Test completion render with invalid model returns error."""
    response = await client.post(
        "/v1/completions/render",
        json={
            "model": "invalid-model-name",
            "prompt": "Hello",
        },
    )

    assert response.status_code == 404
    data = response.json()
    assert "error" in data


@pytest.mark.asyncio
async def test_chat_completion_render_error_invalid_model(client):
    """Test chat completion render with invalid model returns error."""
    response = await client.post(
        "/v1/chat/completions/render",
        json={
            "model": "invalid-model-name",
            "messages": [{"role": "user", "content": "Hello"}],
        },
    )

    assert response.status_code == 404
    data = response.json()
    assert "error" in data


@pytest.mark.asyncio
async def test_completion_render_no_generation(client):
    """Verify render endpoint does not generate text."""
    # This test verifies that calling render is fast (no generation)
    import time

    start = time.perf_counter()
    response = await client.post(
        "/v1/completions/render",
        json={
            "model": MODEL_NAME,
            "prompt": "Tell me a very long story about " * 10,
        },
    )
    elapsed = time.perf_counter() - start

    assert response.status_code == 200
    # Render should be fast (< 1 second) since no generation
    assert elapsed < 1.0


@pytest.mark.asyncio
async def test_chat_completion_render_with_sampling_params(client):
    """Verify sampling params are correctly returned by /render."""
    response = await client.post(
        "/v1/chat/completions/render",
        json={
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": "Test sampling params"}],
            "temperature": 0.123,
            "top_p": 0.456,
            "frequency_penalty": 1.1,
        },
    )

    assert response.status_code == 200
    data = response.json()

    assert "sampling_params" in data
    sampling_params = data["sampling_params"]

    assert sampling_params.get("temperature") == 0.123
    assert sampling_params.get("top_p") == 0.456
    assert sampling_params.get("frequency_penalty") == 1.1

    # Check that internal fields are not present
    assert "_all_stop_token_ids" not in sampling_params


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "max_tokens", [{"max_tokens": 16}, {}], ids=["sixteen", "omitted"]
)
async def test_completion_render_keeps_default_max_tokens(client, max_tokens):
    """`max_tokens=16` (also the completions default) equals the
    `SamplingParams` default; /render must still return it, or generate
    treats it as unset."""
    response = await client.post(
        "/v1/completions/render",
        json={"model": MODEL_NAME, "prompt": "Hello, world.", **max_tokens},
    )

    assert response.status_code == 200
    assert response.json()[0]["sampling_params"].get("max_tokens") == 16


@pytest.mark.asyncio
async def test_completion_render_emits_token_offsets(client):
    """With return_token_offsets, /v1/completions/render returns per-token
    (start, end) char offsets aligned with token_ids."""
    prompt = "Hello, world."
    response = await client.post(
        "/v1/completions/render",
        json={
            "model": MODEL_NAME,
            "prompt": prompt,
            "return_token_offsets": True,
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    offsets = data[0]["token_offsets"]
    assert offsets is not None
    assert len(offsets) == len(data[0]["token_ids"])
    for start, end in offsets:
        assert isinstance(start, int) and isinstance(end, int)
        assert 0 <= start <= end <= len(prompt)


@pytest.mark.asyncio
async def test_completion_render_default_no_token_offsets(client):
    """Without the flag, token_offsets must be null (existing responses
    unchanged)."""
    response = await client.post(
        "/v1/completions/render",
        json={
            "model": MODEL_NAME,
            "prompt": "Hello, world.",
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert data[0]["token_offsets"] is None


@pytest.mark.asyncio
async def test_chat_render_emits_token_offsets(client):
    """With return_token_offsets, /v1/chat/completions/render returns
    per-token offsets relative to the templated prompt string."""
    response = await client.post(
        "/v1/chat/completions/render",
        json={
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": "Hello, world."}],
            "return_token_offsets": True,
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, dict)
    offsets = data["token_offsets"]
    assert offsets is not None
    assert len(offsets) == len(data["token_ids"])
    for start, end in offsets:
        assert isinstance(start, int) and isinstance(end, int)
        assert 0 <= start <= end


@pytest.mark.asyncio
async def test_chat_render_default_no_token_offsets(client):
    """Without the flag, chat render token_offsets must be null."""
    response = await client.post(
        "/v1/chat/completions/render",
        json={
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": "Hello, world."}],
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert data["token_offsets"] is None


@pytest.mark.asyncio
async def test_completion_render_truncated_token_offsets(client):
    """Truncation must shorten token_offsets together with token_ids.

    An explicit truncation_side turns off tokenizer-level truncation, so the
    tokenizer returns offsets for the whole prompt and they are reduced
    afterwards -- separately from token_ids. GenerateRequest documents that the
    two lists have equal length.
    """
    prompt = "The quick brown fox jumps over the lazy dog."
    keep = 4
    response = await client.post(
        "/v1/completions/render",
        json={
            "model": MODEL_NAME,
            "prompt": prompt,
            "return_token_offsets": True,
            "truncate_prompt_tokens": keep,
            "truncation_side": "left",
        },
    )

    assert response.status_code == 200
    data = response.json()
    token_ids = data[0]["token_ids"]
    offsets = data[0]["token_offsets"]

    assert len(token_ids) == keep
    assert len(offsets) == len(token_ids)

    # Equal length is not enough: truncating from the left keeps the *last*
    # tokens, so the surviving offsets must cover the end of the prompt.
    assert offsets[-1][1] == len(prompt)
    assert offsets[0][0] > 0


@pytest.mark.asyncio
async def test_completion_render_multiple_prompts_token_offsets(client):
    """Each prompt in a batch gets its own offsets aligned with its tokens."""
    prompts = ["Hello, world.", "Goodbye, world."]
    response = await client.post(
        "/v1/completions/render",
        json={
            "model": MODEL_NAME,
            "prompt": prompts,
            "return_token_offsets": True,
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert len(data) == len(prompts)
    for item, prompt in zip(data, prompts):
        offsets = item["token_offsets"]
        assert offsets is not None
        assert len(offsets) == len(item["token_ids"])
        for start, end in offsets:
            assert 0 <= start <= end <= len(prompt)


@pytest.mark.asyncio
async def test_messages_render_basic(client):
    """Test basic Anthropic Messages render endpoint."""
    response = await client.post(
        "/v1/messages/render",
        json={
            "model": MODEL_NAME,
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "Render this Anthropic message."}],
        },
    )

    assert response.status_code == 200
    data = response.json()

    # Single GenerateRequest, like chat render.
    assert isinstance(data, dict)
    assert "token_ids" in data
    assert "sampling_params" in data
    assert "model" in data
    assert data["model"] == MODEL_NAME

    token_ids = data["token_ids"]
    assert isinstance(token_ids, list)
    assert len(token_ids) > 0
    assert all(isinstance(tid, int) for tid in token_ids)
    assert token_ids[0] == 1  # BOS


@pytest.mark.asyncio
async def test_messages_render_system_and_multi_turn(client):
    """System field + multi-turn messages render to a single prompt."""
    response = await client.post(
        "/v1/messages/render",
        json={
            "model": MODEL_NAME,
            "max_tokens": 16,
            "system": "You are a helpful assistant.",
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi! How can I help?"},
                {"role": "user", "content": "What is 2 + 2?"},
            ],
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, dict)
    assert len(data["token_ids"]) > 0
    assert data["token_ids"][0] == 1  # BOS


@pytest.mark.asyncio
async def test_messages_render_merges_inline_system(client):
    """Inline system messages merge into the leading system block.

    The model's chat template rejects non-leading system messages, so the
    /v1/messages server path detects merge_inline_system=True and render must
    produce the same tokens as the manually pre-merged request.
    """
    inline = await client.post(
        "/v1/messages/render",
        json={
            "model": MODEL_NAME,
            "max_tokens": 16,
            "system": "You are a helpful assistant.",
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi! How can I help?"},
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": "What is 2 + 2?"},
            ],
        },
    )
    assert inline.status_code == 200

    merged = await client.post(
        "/v1/messages/render",
        json={
            "model": MODEL_NAME,
            "max_tokens": 16,
            "system": "You are a helpful assistant.Be brief.",
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi! How can I help?"},
                {"role": "user", "content": "What is 2 + 2?"},
            ],
        },
    )
    assert merged.status_code == 200

    assert inline.json()["token_ids"] == merged.json()["token_ids"]


@pytest.mark.asyncio
async def test_messages_render_error_invalid_model(client):
    """Messages render with an invalid model returns an error."""
    response = await client.post(
        "/v1/messages/render",
        json={
            "model": "invalid-model-name",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "Hello"}],
        },
    )

    assert response.status_code == 404
    data = response.json()
    assert "error" in data


@pytest.fixture(scope="module")
def gpt_oss_server():
    with RemoteLaunchRenderServer(GPT_OSS_MODEL_NAME, []) as remote_server:
        yield remote_server


@pytest.mark.asyncio
async def test_tokenize_matches_chat_render_for_gpt_oss(gpt_oss_server):
    """GPT-OSS chats are rendered with Harmony in /tokenize, as on the chat route."""
    messages = [
        {"role": "system", "content": "Answer in one word."},
        {"role": "user", "content": "What is the capital of France?"},
    ]
    async with httpx.AsyncClient(
        base_url=gpt_oss_server.url_for(""), timeout=30.0
    ) as client:
        render = await client.post(
            "/v1/chat/completions/render", json={"messages": messages}
        )
        tokenize = await client.post("/tokenize", json={"messages": messages})

    assert render.status_code == tokenize.status_code == 200
    assert tokenize.json()["tokens"] == render.json()["token_ids"]


@pytest.fixture(scope="module")
def deepseek_v41_server():
    args = [
        "--tokenizer-mode",
        "deepseek_v41",
        "--tool-call-parser",
        "deepseek_v41",
        "--enable-auto-tool-choice",
        "--language-model-only",
    ]
    with RemoteLaunchRenderServer(DEEPSEEK_V41_MODEL_NAME, args) as remote_server:
        yield remote_server


@pytest.mark.asyncio
async def test_messages_render_tool_search_result_for_deepseek_v41(
    deepseek_v41_server,
):
    """A tool search result renders as one result naming the tools it found,
    followed by a system turn listing them, as in deepseek-recipe."""
    request = {
        "model": DEEPSEEK_V41_MODEL_NAME,
        "max_tokens": 16,
        "tools": [
            {"name": "tool_search", "input_schema": {"type": "object"}},
            {"name": "read_file", "input_schema": {"type": "object"}},
            {
                "name": "get_weather",
                "input_schema": {"type": "object"},
                "defer_loading": True,
            },
        ],
        "messages": [
            {"role": "user", "content": "Read notes.txt and find a weather tool."},
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "tool_search",
                        "input": {"query": "weather"},
                    },
                    {
                        "type": "tool_use",
                        "id": "toolu_2",
                        "name": "read_file",
                        "input": {"path": "notes.txt"},
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_1",
                        "content": [
                            {"type": "tool_reference", "tool_name": "get_weather"}
                        ],
                    },
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_2",
                        "content": "notes",
                    },
                ],
            },
        ],
    }
    async with httpx.AsyncClient(
        base_url=deepseek_v41_server.url_for(""), timeout=30.0
    ) as client:
        render = await client.post("/v1/messages/render", json=request)
        assert render.status_code == 200, render.text
        detokenize = await client.post(
            "/detokenize", json={"tokens": render.json()["token_ids"]}
        )

    assert detokenize.status_code == 200
    assert (
        "<｜User｜><tool_result>get_weather</tool_result>\n\n"
        "<tool_result>notes</tool_result><｜System｜>\n\n### Updated Tool Schemas\n\n"
        '{"name": "get_weather", "parameters": {"type": "object"}}<｜Assistant｜>'
    ) in detokenize.json()["prompt"]


@pytest.mark.asyncio
@pytest.mark.parametrize("token", ["<think>", "<｜deepseek_image｜>"])
async def test_chat_render_keeps_reserved_tokens_as_text_for_deepseek_v41(
    deepseek_v41_server, token
):
    """As in deepseek-recipe, a reserved token in client text is plain text."""
    async with httpx.AsyncClient(
        base_url=deepseek_v41_server.url_for(""), timeout=30.0
    ) as client:
        tokenize = await client.post("/tokenize", json={"prompt": token})
        assert tokenize.status_code == 200, tokenize.text
        token_id = tokenize.json()["tokens"][-1]

        async def count(text):
            render = await client.post(
                "/v1/chat/completions/render",
                json={
                    "model": DEEPSEEK_V41_MODEL_NAME,
                    "messages": [{"role": "user", "content": text}],
                },
            )
            assert render.status_code == 200, render.text
            return render.json()["token_ids"].count(token_id)

        assert await count(f"a {token} b") == await count("a b")


@pytest.mark.asyncio
@pytest.mark.parametrize("override", ["omitted", None, False, True])
async def test_render_omits_null_token_id_override(client, override):
    """Default requests must not send a new field to older generate nodes."""
    body = {"model": MODEL_NAME, "messages": [{"role": "user", "content": "Hi"}]}
    if override != "omitted":
        body["return_tokens_as_token_ids"] = override
    response = await client.post("/v1/chat/completions/render", json=body)
    response.raise_for_status()
    context = response.json()["parse_context"]
    if override is None or override == "omitted":
        assert "return_tokens_as_token_ids" not in context
    else:
        assert context["return_tokens_as_token_ids"] is override


_IMAGE_PART = {
    "type": "image_url",
    "image_url": {"url": encode_image_url(Image.new("RGB", (224, 224)))},
}
_VIDEO_PART = {
    "type": "video_url",
    "video_url": {"url": encode_video_url(np.zeros((8, 224, 224, 3), dtype=np.uint8))},
}
QWEN2_VL_MODEL = "Qwen/Qwen2-VL-2B-Instruct"
LLAVA_OV_MODEL = "llava-hf/llava-onevision-qwen2-7b-ov-hf"


@pytest.fixture(scope="module")
def qwen2_vl_server():
    with RemoteLaunchRenderServer(QWEN2_VL_MODEL, []) as remote_server:
        yield remote_server


@pytest.fixture(scope="module")
def llava_ov_server():
    with RemoteLaunchRenderServer(LLAVA_OV_MODEL, []) as remote_server:
        yield remote_server


def _render_mm_payloads(
    remote_server: RemoteLaunchRenderServer,
    model: str,
    content: list[dict],
) -> dict[str, httpx.Response]:
    return {
        mm_payload: httpx.post(
            remote_server.url_for("v1/chat/completions/render"),
            json={
                "model": model,
                "messages": [{"role": "user", "content": content}],
                "mm_payload": mm_payload,
            },
            timeout=120,
        )
        for mm_payload in ("tensors", "metadata", "none")
    }


@pytest.mark.parametrize("content", [[_IMAGE_PART], [_IMAGE_PART, _VIDEO_PART]])
def test_chat_render_metadata_payload_omits_tensors_only(qwen2_vl_server, content):
    responses = _render_mm_payloads(qwen2_vl_server, QWEN2_VL_MODEL, content)

    assert {r.status_code for r in responses.values()} == {HTTPStatus.OK}
    tensors = responses["tensors"].json()
    metadata = responses["metadata"].json()
    assert metadata["token_ids"] == tensors["token_ids"]
    assert metadata["features"]["kwargs_data"] is None
    assert metadata["features"]["mm_metadata"] is not None
    for key in ("mm_hashes", "mm_placeholders", "mm_metadata"):
        assert metadata["features"][key] == tensors["features"][key]
    assert responses["none"].json()["features"]["mm_metadata"] is None


def test_chat_render_tensors_after_metadata_keep_pixel_values(qwen2_vl_server):
    """A tensors render after a metadata render of the same image keeps pixel_values."""
    image = Image.new("RGB", (448, 336), color=(7, 99, 201))
    content = [{"type": "image_url", "image_url": {"url": encode_image_url(image)}}]
    responses = {
        mm_payload: httpx.post(
            qwen2_vl_server.url_for("v1/chat/completions/render"),
            json={
                "model": QWEN2_VL_MODEL,
                "messages": [{"role": "user", "content": content}],
                "mm_payload": mm_payload,
            },
            timeout=120,
        )
        for mm_payload in ("metadata", "tensors")
    }

    assert {r.status_code for r in responses.values()} == {HTTPStatus.OK}
    metadata = responses["metadata"].json()
    tensors = responses["tensors"].json()
    assert metadata["token_ids"] == tensors["token_ids"]
    for key in ("mm_hashes", "mm_placeholders", "mm_metadata"):
        assert metadata["features"][key] == tensors["features"][key]
    (item,) = tensors["features"]["kwargs_data"]["image"]
    assert "pixel_values" in decode_mm_kwargs_item(item)


def test_chat_render_metadata_payload_rejects_modality_without_metadata(
    llava_ov_server,
):
    """LLaVA-OneVision has `keep_on_cpu` image fields but none for video."""
    responses = _render_mm_payloads(
        llava_ov_server, LLAVA_OV_MODEL, [_IMAGE_PART, _VIDEO_PART]
    )

    assert responses["metadata"].status_code == HTTPStatus.BAD_REQUEST
    assert "requires metadata for every modality" in responses["metadata"].text
    for mm_payload in ("tensors", "none"):
        assert responses[mm_payload].status_code == HTTPStatus.OK
        assert responses[mm_payload].json()["features"]["mm_metadata"] is None
    assert set(responses["tensors"].json()["features"]["kwargs_data"]) == {
        "image",
        "video",
    }


def test_chat_render_metadata_payload_keeps_complete_metadata(llava_ov_server):
    responses = _render_mm_payloads(llava_ov_server, LLAVA_OV_MODEL, [_IMAGE_PART])

    assert {r.status_code for r in responses.values()} == {HTTPStatus.OK}
    metadata = responses["metadata"].json()["features"]
    assert metadata["kwargs_data"] is None
    assert metadata["mm_metadata"] is not None
    assert (
        metadata["mm_metadata"]
        == responses["tensors"].json()["features"]["mm_metadata"]
    )
