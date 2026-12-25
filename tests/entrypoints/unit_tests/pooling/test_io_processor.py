# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Iterator
from types import SimpleNamespace
from typing import cast

import pytest

from tests.entrypoints.unit_tests.openai.chat_completion.test_serving_chat import (
    MockModelConfig,
    MockParallelConfig,
    MockVllmConfig,
)
from vllm import PoolingParams
from vllm.entrypoints.pooling.base.io_processor import PoolingIOProcessor
from vllm.entrypoints.pooling.base.protocol import ChatRequestOptionsMixin
from vllm.entrypoints.pooling.classify.protocol import ClassificationChatRequest
from vllm.entrypoints.pooling.types import (
    EncodeChatRenderParams,
    OfflineEncodeInputsContext,
    PoolingServeContext,
)
from vllm.exceptions import VLLMValidationError
from vllm.renderers import TokenizeParams
from vllm.renderers.hf import HfRenderer
from vllm.renderers.types import ChatTemplateConfig


@pytest.fixture
def processor() -> PoolingIOProcessor:
    return object.__new__(PoolingIOProcessor)


@pytest.fixture
def renderer() -> Iterator[HfRenderer]:
    renderer = HfRenderer(
        MockVllmConfig(MockModelConfig(), parallel_config=MockParallelConfig()),
        tokenizer=None,
    )
    try:
        yield renderer
    finally:
        renderer.shutdown()


def test_rejects_untrusted_request_chat_template(renderer: HfRenderer):
    processor = PoolingIOProcessor(renderer.config, renderer, None)
    request = ChatRequestOptionsMixin(chat_template="template")
    with pytest.raises(VLLMValidationError) as exc_info:
        processor._resolve_chat_params(request.build_chat_params())

    assert str(exc_info.value) == (
        "Chat template is passed with request, but "
        "--trust-request-chat-template is not set. "
        "Refused request with untrusted chat template."
    )
    assert exc_info.value.parameter is None
    assert exc_info.value.value is None


def test_pooling_chat_uses_explicit_template_config(renderer: HfRenderer):
    renderer.set_chat_template_config(ChatTemplateConfig(chat_template="server"))
    config = ChatTemplateConfig(
        chat_template="pooling",
        chat_template_content_format="string",
        trust_request_chat_template=True,
        default_chat_template_kwargs={"enable_thinking": False},
    )
    processor = PoolingIOProcessor(renderer.config, renderer, config)

    request = ChatRequestOptionsMixin(chat_template="")
    params = processor._resolve_chat_params(request.build_chat_params())

    assert params.chat_template == "pooling"
    assert params.chat_template_content_format == "string"
    assert params.chat_template_kwargs["enable_thinking"] is False


@pytest.mark.parametrize(
    "flags, expected",
    [
        ({}, (True, False)),
        ({"add_generation_prompt": None}, (True, False)),
        ({"chat_template_kwargs": {"add_generation_prompt": False}}, (False, False)),
        (
            {"add_generation_prompt": False, "continue_final_message": True},
            (False, True),
        ),
    ],
)
def test_pooling_generation_flags(renderer: HfRenderer, flags, expected):
    config = ChatTemplateConfig(
        default_chat_template_kwargs={"add_generation_prompt": True}
    )
    renderer.set_chat_template_config(config)
    request = ChatRequestOptionsMixin(**flags)
    params = renderer.resolve_chat_params(request.build_chat_params())
    assert (params.add_generation_prompt, params.continue_final_message) == expected


def test_pooling_chat_uses_current_renderer_config(renderer: HfRenderer):
    renderer.set_chat_template_config(ChatTemplateConfig(chat_template="first"))
    processor = PoolingIOProcessor(renderer.config, renderer, None)
    request = ClassificationChatRequest(messages=[{"role": "user", "content": "Hi"}])
    ctx = PoolingServeContext(
        request=request,
        model_name="test-model",
        request_id="test",
        pooling_params=request.to_pooling_params(),
        lora_request=None,
        priorities=None,
        prompt_extras=None,
    )

    (first,) = processor.get_request_factory_online(ctx)
    first = cast(EncodeChatRenderParams, first)
    assert first["chat_params"].chat_template == "first"

    renderer.set_chat_template_config(ChatTemplateConfig(chat_template="second"))
    (second,) = processor.get_request_factory_online(ctx)
    second = cast(EncodeChatRenderParams, second)
    assert second["chat_params"].chat_template == "second"

    renderer.set_chat_template_config(None)
    (cleared,) = processor.get_request_factory_online(ctx)
    cleared = cast(EncodeChatRenderParams, cleared)
    assert cleared["chat_params"].chat_template is None
    assert cleared["chat_params"].add_generation_prompt is False


def test_rejects_mismatched_pooling_params(processor: PoolingIOProcessor):
    with pytest.raises(VLLMValidationError) as exc_info:
        processor._params_to_seq([PoolingParams()], num_requests=2)

    assert str(exc_info.value) == (
        "The lengths of prompts (2) and params (1) must be the same."
    )
    assert exc_info.value.parameter is None
    assert exc_info.value.value is None


def test_rejects_mismatched_lora_requests(processor: PoolingIOProcessor):
    with pytest.raises(VLLMValidationError) as exc_info:
        processor._lora_request_to_seq([None], num_requests=2)

    assert str(exc_info.value) == (
        "The lengths of prompts (2) and lora_request (1) must be the same."
    )
    assert exc_info.value.parameter is None
    assert exc_info.value.value is None


def test_rejects_conflicting_pooling_task(processor: PoolingIOProcessor):
    processor.model_config = SimpleNamespace(is_encoder_decoder=False)
    processor.renderer = SimpleNamespace(
        default_cmpl_tok_params=TokenizeParams(max_total_tokens=None)
    )
    ctx = OfflineEncodeInputsContext(
        pooling_task="embed",
        tokenization_kwargs=None,
        lora_request=None,
        priorities=None,
        prompts=[[1]],
        pooling_params=PoolingParams(task="classify"),
    )

    with pytest.raises(VLLMValidationError) as exc_info:
        processor.get_request_factory_offline(ctx)

    assert str(exc_info.value) == (
        "You cannot overwrite param.task='classify' with pooling_task='embed'!"
    )
    assert exc_info.value.parameter is None
    assert exc_info.value.value is None


def test_qwen3_reranker_warns_without_chat_template(monkeypatch):
    from unittest.mock import MagicMock

    from vllm.entrypoints.pooling.scoring.io_processor import CrossEncoderIOProcessor

    monkeypatch.setattr(
        "vllm.model_executor.model_loader.get_model_cls", lambda *_: MagicMock()
    )
    monkeypatch.setattr(
        "vllm.model_executor.models.interfaces.supports_score_template",
        lambda *_: False,
    )

    mock_logger = MagicMock()
    monkeypatch.setattr(
        "vllm.entrypoints.pooling.scoring.io_processor.logger",
        mock_logger,
    )

    model_config = MagicMock()
    model_config.architecture = "Qwen3ForSequenceClassification"
    model_config.model = "Qwen/Qwen3-Reranker-0.6B"
    model_config.hf_config.is_original_qwen3_reranker = True
    model_config.use_sep_token = False
    model_config.is_multimodal_model = False
    model_config.max_model_len = 8192

    vllm_config = MagicMock(model_config=model_config)
    tokenizer = MagicMock()
    tokenizer.pad_token_id = 0
    renderer = MagicMock(is_mistral_tokenizer=False)
    renderer.get_tokenizer.return_value = tokenizer
    chat_template_config = MagicMock(chat_template=None)

    CrossEncoderIOProcessor(
        vllm_config=vllm_config,
        renderer=renderer,
        chat_template_config=chat_template_config,
    )

    mock_logger.warning.assert_called_once()
    warning_call = mock_logger.warning.call_args
    assert "Qwen/Qwen3-Reranker-0.6B" in warning_call[0][1]
    assert "qwen3_reranker.jinja" in warning_call[0][2]


def test_qwen3_vl_reranker_warns_with_vl_template(monkeypatch):
    from unittest.mock import MagicMock

    from vllm.entrypoints.pooling.scoring.io_processor import CrossEncoderIOProcessor

    monkeypatch.setattr(
        "vllm.model_executor.model_loader.get_model_cls", lambda *_: MagicMock()
    )
    monkeypatch.setattr(
        "vllm.model_executor.models.interfaces.supports_score_template",
        lambda *_: False,
    )

    mock_logger = MagicMock()
    monkeypatch.setattr(
        "vllm.entrypoints.pooling.scoring.io_processor.logger",
        mock_logger,
    )

    model_config = MagicMock()
    model_config.architecture = "Qwen3VLForSequenceClassification"
    model_config.model = "Qwen/Qwen3-VL-Reranker-2B"
    model_config.hf_config.is_original_qwen3_reranker = True
    model_config.use_sep_token = False
    model_config.is_multimodal_model = True
    model_config.max_model_len = 8192

    vllm_config = MagicMock(model_config=model_config)
    tokenizer = MagicMock()
    tokenizer.pad_token_id = 0
    renderer = MagicMock(is_mistral_tokenizer=False)
    renderer.get_tokenizer.return_value = tokenizer
    chat_template_config = MagicMock(chat_template=None)

    CrossEncoderIOProcessor(
        vllm_config=vllm_config,
        renderer=renderer,
        chat_template_config=chat_template_config,
    )

    mock_logger.warning.assert_called_once()
    warning_call = mock_logger.warning.call_args
    assert "Qwen/Qwen3-VL-Reranker-2B" in warning_call[0][1]
    assert "qwen3_vl_reranker.jinja" in warning_call[0][2]


def test_qwen3_reranker_no_warning_when_template_provided(monkeypatch):
    from unittest.mock import MagicMock

    from vllm.entrypoints.pooling.scoring.io_processor import CrossEncoderIOProcessor

    monkeypatch.setattr(
        "vllm.model_executor.model_loader.get_model_cls", lambda *_: MagicMock()
    )
    monkeypatch.setattr(
        "vllm.model_executor.models.interfaces.supports_score_template",
        lambda *_: False,
    )

    mock_logger = MagicMock()
    monkeypatch.setattr(
        "vllm.entrypoints.pooling.scoring.io_processor.logger",
        mock_logger,
    )

    model_config = MagicMock()
    model_config.architecture = "Qwen3ForSequenceClassification"
    model_config.model = "Qwen/Qwen3-Reranker-0.6B"
    model_config.hf_config.is_original_qwen3_reranker = True
    model_config.use_sep_token = False
    model_config.is_multimodal_model = False
    model_config.max_model_len = 8192

    vllm_config = MagicMock(model_config=model_config)
    tokenizer = MagicMock()
    tokenizer.pad_token_id = 0
    renderer = MagicMock(is_mistral_tokenizer=False)
    renderer.get_tokenizer.return_value = tokenizer
    chat_template_config = MagicMock(chat_template="custom template")

    CrossEncoderIOProcessor(
        vllm_config=vllm_config,
        renderer=renderer,
        chat_template_config=chat_template_config,
    )

    mock_logger.warning.assert_not_called()


# =============================================================================
# Prompt Extras Isolation
# =============================================================================


def _make_prompt_token_ids_dict():
    return {"prompt_token_ids": [11, 12, 13]}


def _call_copy_prompt_for_render(prompt):
    return PoolingIOProcessor._copy_prompt_for_render(prompt)


class TestRequestLocalPromptExtras:
    """Extras belong to each rendered request and never persist on caller input."""

    def test_reused_prompt_dict_does_not_carry_mm_processor_kwargs(self):
        prompt = _make_prompt_token_ids_dict()

        first_request = _call_copy_prompt_for_render(prompt)
        first_request["mm_processor_kwargs"] = {"do_rescale": False}
        second_request = _call_copy_prompt_for_render(prompt)

        assert "mm_processor_kwargs" not in prompt
        assert "mm_processor_kwargs" not in second_request
        assert first_request["mm_processor_kwargs"] == {"do_rescale": False}

    def test_encoder_decoder_prompt_copies_each_target_mapping(self):
        encoder_prompt = {"prompt_token_ids": [1, 2]}
        decoder_prompt = {"prompt_token_ids": [3]}
        prompt = {
            "encoder_prompt": encoder_prompt,
            "decoder_prompt": decoder_prompt,
        }

        copied = _call_copy_prompt_for_render(prompt)
        copied["encoder_prompt"]["mm_processor_kwargs"] = {"do_rescale": False}
        copied["decoder_prompt"]["mm_processor_kwargs"] = {"do_rescale": False}

        assert "mm_processor_kwargs" not in encoder_prompt
        assert "mm_processor_kwargs" not in decoder_prompt
