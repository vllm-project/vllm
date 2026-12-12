# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from http import HTTPStatus
from unittest.mock import MagicMock

import pytest

from vllm.entrypoints.generate.base.serving import GenerateBaseServing
from vllm.entrypoints.openai.models.protocol import BaseModelPath
from vllm.entrypoints.openai.models.serving import (
    OpenAIModelRegistry,
    OpenAIServingModels,
)
from vllm.exceptions import GenerationError


@pytest.mark.asyncio
async def test_raise_if_error_raises_generation_error():
    """Test _raise_if_error raises GenerationError."""
    # create a minimal GenerateBaseServing instance
    mock_engine = MagicMock()
    mock_engine.model_config = MagicMock()
    mock_engine.model_config.max_model_len = 100
    mock_models = MagicMock()

    serving = GenerateBaseServing(
        engine_client=mock_engine,
        models=mock_models,
        request_logger=None,
    )

    # test that error finish_reason raises GenerationError
    with pytest.raises(GenerationError) as exc_info:
        serving._raise_if_error("error", "test-request-id")

    assert str(exc_info.value) == "Internal server error"
    assert exc_info.value.status_code == HTTPStatus.INTERNAL_SERVER_ERROR

    # test that other finish_reasons don't raise
    serving._raise_if_error("stop", "test-request-id")  # should not raise
    serving._raise_if_error("length", "test-request-id")  # should not raise
    serving._raise_if_error(None, "test-request-id")  # should not raise


@pytest.mark.asyncio
async def test_convert_generation_error_to_streaming_response():
    """Test _convert_generation_error_to_streaming_response output."""
    mock_engine = MagicMock()
    mock_engine.model_config = MagicMock()
    mock_engine.model_config.max_model_len = 100
    mock_models = MagicMock()

    serving = GenerateBaseServing(
        engine_client=mock_engine,
        models=mock_models,
        request_logger=None,
    )

    # create a GenerationError
    gen_error = GenerationError("Internal server error")

    # convert to streaming error response
    error_json = serving._convert_generation_error_to_streaming_response(gen_error)

    assert isinstance(error_json, str)
    assert "Internal server error" in error_json
    assert "InternalServerError" in error_json


@pytest.mark.parametrize("skip", [False, True])
@pytest.mark.parametrize(
    "models_cls", [OpenAIServingModels, OpenAIModelRegistry], ids=["serve", "render"]
)
def test_is_model_supported_skip_model_name_validation(models_cls, skip: bool) -> None:
    """With --skip-model-name-validation, accept any model id."""
    mock_engine = MagicMock()
    mock_engine.model_config = MagicMock()
    mock_engine.model_config.max_model_len = 100
    models = models_cls(
        mock_engine if models_cls is OpenAIServingModels else mock_engine.model_config,
        [BaseModelPath(name="served", model_path="served")],
        skip_model_name_validation=skip,
    )

    serving = GenerateBaseServing(
        engine_client=mock_engine,
        models=models,
        request_logger=None,
    )

    assert serving._is_model_supported("served") is True
    assert serving._is_model_supported("not-a-registered-model") is skip
