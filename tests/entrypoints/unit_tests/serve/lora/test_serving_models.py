# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from http import HTTPStatus
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from vllm import PoolingParams
from vllm.config import ModelConfig
from vllm.engine.protocol import EngineClient
from vllm.entrypoints.openai.models.protocol import BaseModelPath
from vllm.entrypoints.openai.models.serving import OpenAIServingModels
from vllm.entrypoints.pooling.base.serving import PoolingBaseServing
from vllm.entrypoints.pooling.types import PoolingServeContext
from vllm.entrypoints.serve.engine.protocol import ErrorResponse
from vllm.entrypoints.serve.engine.serving import BaseServing
from vllm.entrypoints.serve.lora.protocol import (
    LoadLoRAAdapterRequest,
    UnloadLoRAAdapterRequest,
)
from vllm.exceptions import VLLMNotFoundError
from vllm.lora.request import LoRARequest

MODEL_NAME = "vllm/tiny-random-LlamaForCausalLM"
BASE_MODEL_PATHS = [BaseModelPath(name=MODEL_NAME, model_path=MODEL_NAME)]
LORA_LOADING_SUCCESS_MESSAGE = "Success: LoRA adapter '{lora_name}' added successfully."
LORA_UNLOADING_SUCCESS_MESSAGE = (
    "Success: LoRA adapter '{lora_name}' removed successfully."
)


async def _async_serving_models_init_with_mock() -> tuple[
    OpenAIServingModels, MagicMock
]:
    mock_engine_client = MagicMock(spec=EngineClient)
    # Set the max_model_len attribute to avoid missing attribute
    mock_model_config = MagicMock(spec=ModelConfig)
    mock_model_config.max_model_len = 2048
    mock_engine_client.model_config = mock_model_config
    mock_engine_client.input_processor = MagicMock()
    mock_engine_client.renderer = MagicMock()

    serving_models = OpenAIServingModels(
        engine_client=mock_engine_client,
        base_model_paths=BASE_MODEL_PATHS,
        lora_modules=None,
    )
    await serving_models.init_static_loras()

    # The mock is returned separately: `engine_client` is typed as the protocol,
    # so assertion helpers are not visible through it.
    return serving_models, mock_engine_client


async def _async_serving_models_init() -> OpenAIServingModels:
    serving_models, _ = await _async_serving_models_init_with_mock()
    return serving_models


@pytest.mark.asyncio
async def test_serving_model_name():
    serving_models = await _async_serving_models_init()
    assert serving_models.model_name(None) == MODEL_NAME
    request = LoRARequest(
        lora_name="adapter", lora_path="/path/to/adapter2", lora_int_id=1
    )
    assert serving_models.model_name(request) == request.lora_name


@pytest.mark.asyncio
async def test_load_lora_adapter_success():
    serving_models = await _async_serving_models_init()
    request = LoadLoRAAdapterRequest(lora_name="adapter", lora_path="/path/to/adapter2")
    response = await serving_models.load_lora_adapter(request)
    assert response == LORA_LOADING_SUCCESS_MESSAGE.format(lora_name="adapter")
    assert len(serving_models.lora_requests) == 1
    assert "adapter" in serving_models.lora_requests
    assert serving_models.lora_requests["adapter"].lora_name == "adapter"


@pytest.mark.asyncio
async def test_load_lora_adapter_missing_fields():
    serving_models = await _async_serving_models_init()
    request = LoadLoRAAdapterRequest(lora_name="", lora_path="")
    response = await serving_models.load_lora_adapter(request)
    assert isinstance(response, ErrorResponse)
    assert response.error.type == "InvalidUserInput"
    assert response.error.code == HTTPStatus.BAD_REQUEST


@pytest.mark.asyncio
async def test_load_lora_adapter_duplicate():
    serving_models = await _async_serving_models_init()
    request = LoadLoRAAdapterRequest(
        lora_name="adapter1", lora_path="/path/to/adapter1"
    )
    response = await serving_models.load_lora_adapter(request)
    assert response == LORA_LOADING_SUCCESS_MESSAGE.format(lora_name="adapter1")
    assert len(serving_models.lora_requests) == 1

    request = LoadLoRAAdapterRequest(
        lora_name="adapter1", lora_path="/path/to/adapter1"
    )
    response = await serving_models.load_lora_adapter(request)
    assert isinstance(response, ErrorResponse)
    assert response.error.type == "InvalidUserInput"
    assert response.error.code == HTTPStatus.BAD_REQUEST
    assert len(serving_models.lora_requests) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("load_inplace", [False, True])
async def test_load_lora_adapter_base_model_name(load_inplace: bool):
    """A LoRA named after a served model would shadow it for all requests."""
    serving_models, mock_engine_client = await _async_serving_models_init_with_mock()
    request = LoadLoRAAdapterRequest(
        lora_name=MODEL_NAME, lora_path="/path/to/adapter", load_inplace=load_inplace
    )
    response = await serving_models.load_lora_adapter(request)
    assert isinstance(response, ErrorResponse)
    assert response.error.type == "InvalidUserInput"
    assert response.error.code == HTTPStatus.BAD_REQUEST
    assert len(serving_models.lora_requests) == 0
    mock_engine_client.add_lora.assert_not_called()


@pytest.mark.asyncio
async def test_unload_lora_adapter_success():
    serving_models = await _async_serving_models_init()
    request = LoadLoRAAdapterRequest(
        lora_name="adapter1", lora_path="/path/to/adapter1"
    )
    response = await serving_models.load_lora_adapter(request)
    assert len(serving_models.lora_requests) == 1

    unload_request = UnloadLoRAAdapterRequest(lora_name="adapter1")
    response = await serving_models.unload_lora_adapter(unload_request)
    assert response == LORA_UNLOADING_SUCCESS_MESSAGE.format(lora_name="adapter1")
    assert len(serving_models.lora_requests) == 0


@pytest.mark.asyncio
async def test_unload_lora_adapter_missing_fields():
    serving_models = await _async_serving_models_init()
    request = UnloadLoRAAdapterRequest(lora_name="", lora_int_id=None)
    response = await serving_models.unload_lora_adapter(request)
    assert isinstance(response, ErrorResponse)
    assert response.error.type == "InvalidUserInput"
    assert response.error.code == HTTPStatus.BAD_REQUEST


@pytest.mark.asyncio
async def test_unload_lora_adapter_not_found():
    serving_models = await _async_serving_models_init()
    request = UnloadLoRAAdapterRequest(lora_name="nonexistent_adapter")
    response = await serving_models.unload_lora_adapter(request)
    assert isinstance(response, ErrorResponse)
    assert response.error.type == "NotFoundError"
    assert response.error.code == HTTPStatus.NOT_FOUND


class _ConcretePoolingServing(PoolingBaseServing):
    """Minimal concrete subclass used only in these unit tests."""

    request_id_prefix = "test"

    def get_io_processor(self, request):
        raise NotImplementedError

    def _build_response(self, ctx):
        raise NotImplementedError


def _make_pooling_serving(lora_name: str) -> _ConcretePoolingServing:
    lora_request = LoRARequest(
        lora_name=lora_name, lora_int_id=1, lora_path="/path/to/lora"
    )
    mock_models = MagicMock()
    mock_models.lora_requests = {lora_name: lora_request}
    mock_models.is_base_model.side_effect = lambda name: name == MODEL_NAME
    mock_models.skip_model_name_validation = False

    serving = object.__new__(_ConcretePoolingServing)
    serving.models = mock_models
    return serving


def _make_pooling_ctx(
    model_name: str, serving: PoolingBaseServing
) -> PoolingServeContext:
    mock_request = MagicMock()
    mock_request.model = model_name
    return PoolingServeContext(
        request=mock_request,
        model_name=MODEL_NAME,
        request_id="test-id",
        pooling_params=PoolingParams(),
        lora_request=serving._maybe_get_adapters(mock_request),
        priorities=0,
        prompt_extras=None,
    )


def test_pooling_maybe_get_adapters_lora_name_sets_lora_request():
    """LoRA adapter name must populate ctx.lora_request without raising."""
    lora_name = "bot-embed-lora"
    serving = _make_pooling_serving(lora_name)
    ctx = _make_pooling_ctx(lora_name, serving)

    assert ctx.lora_request is not None
    assert ctx.lora_request.lora_name == lora_name


def test_pooling_maybe_get_adapters_unknown_model_raises():
    """An unrecognised model name must still raise VLLMNotFoundError."""
    serving = _make_pooling_serving("some-lora")

    with pytest.raises(VLLMNotFoundError):
        _make_pooling_ctx("unknown-model", serving)


@pytest.mark.parametrize(
    ("content_type", "part"),
    [
        ("audio_url", {"audio_url": {"url": "http://example.com/a.wav"}}),
        ("input_audio", {"input_audio": {"data": "abc", "format": "wav"}}),
    ],
)
def test_get_message_types_maps_audio_parts_to_audio(content_type, part):
    """Both "audio_url" and OpenAI-style "input_audio" parts must resolve to the
    "audio" modality so a default multimodal LoRA keyed on "audio" can match."""
    serving = object.__new__(BaseServing)
    request = SimpleNamespace(
        messages=[{"role": "user", "content": [{"type": content_type, **part}]}]
    )

    assert serving._get_message_types(request) == {"audio"}


def test_get_message_types_ignores_string_and_non_string_type_parts():
    """String items (even containing the substring 'type') and malformed
    non-string `type` values in content lists must not crash."""
    serving = object.__new__(BaseServing)
    request = SimpleNamespace(
        messages=[
            {
                "role": "user",
                "content": [
                    "What type of video is this?",
                    {"type": None},
                    {"type": 123, "image_url": "http://example.com/ignored.png"},
                    {"type": ""},
                    {"type": "video_url", "video_url": {"url": "http://example.com/v"}},
                ],
            }
        ]
    )

    assert serving._get_message_types(request) == {"video"}


@pytest.mark.parametrize(
    ("part", "expected_modality"),
    [
        ({"image_url": "http://example.com/a.png"}, "image"),
        ({"image_pil": object()}, "image"),
        ({"image_embeds": "base64data"}, "image"),
        ({"type": None, "image_url": "http://example.com/a.png"}, "image"),
        ({"audio_url": "http://example.com/a.wav"}, "audio"),
        ({"input_audio": {"data": "abc", "format": "wav"}}, "audio"),
        ({"audio_embeds": "base64data"}, "audio"),
        ({"video_url": "http://example.com/v.mp4"}, "video"),
        ({"video_embeds": "base64data", "audio_embeds": "track"}, "video"),
    ],
)
def test_get_message_types_infers_typeless_multimodal_parts(part, expected_modality):
    """Typeless shorthand multimodal content dicts must resolve to their
    modality so default multimodal LoRAs activate."""
    serving = _make_pooling_serving(expected_modality)
    request = SimpleNamespace(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": ["Describe this media", part]}],
    )

    assert serving._get_message_types(request) == {expected_modality}
    lora = serving._maybe_get_adapters(request, supports_default_mm_loras=True)
    assert lora is not None
    assert lora.lora_name == expected_modality
