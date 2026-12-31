# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.config.multimodal import MultiModalConfig
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.completion.protocol import CompletionRequest
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.entrypoints.serve.tokenize.protocol import (
    TokenizeChatRequest,
    TokenizeCompletionRequest,
)
from vllm.exceptions import VLLMValidationError
from vllm.renderers.params import MMParams, RawMMParams
from vllm.renderers.types import MultiModalRequestPolicy


class TestValidateRequestMMParamsUntrusted:
    """Without trust, either override must be rejected (fail closed)."""

    def test_mm_processor_kwargs_raises(self) -> None:
        with pytest.raises(VLLMValidationError, match="mm_processor_kwargs"):
            MultiModalRequestPolicy().validate(
                RawMMParams(mm_processor_kwargs={"x": 1})
            )

    def test_media_io_kwargs_raises(self) -> None:
        with pytest.raises(VLLMValidationError, match="media_io_kwargs"):
            MultiModalRequestPolicy().validate(
                RawMMParams(media_io_kwargs={"image": {"x": 1}})
            )

    def test_mm_processor_kwargs_checked_first(self) -> None:
        with pytest.raises(VLLMValidationError, match="mm_processor_kwargs"):
            MultiModalRequestPolicy().validate(
                RawMMParams(
                    mm_processor_kwargs={"a": 1},
                    media_io_kwargs={"image": {"b": 2}},
                )
            )


class TestValidateRequestMMParamsEmpty:
    """`None` / empty payloads are not overrides and skip the trust gate."""

    def test_empty_payload_accepted_without_trust(self) -> None:
        policy = MultiModalRequestPolicy()
        policy.validate(RawMMParams())
        policy.validate(RawMMParams(mm_processor_kwargs={}, media_io_kwargs={}))
        with pytest.raises(VLLMValidationError):
            policy.validate(RawMMParams(mm_processor_kwargs={"x": 1}))


class TestResolveMMParams:
    def test_preserves_mm_processor_kwargs(self, make_renderer) -> None:
        expected = {"fps": None, "num_frames": 16, "detail": "auto"}
        request = RawMMParams(mm_processor_kwargs=expected.copy())
        resolved = make_renderer().resolve_mm_params(request)
        assert resolved.mm_processor_kwargs == expected

    def test_configured_gpu_backend_survives_request(self, make_renderer) -> None:
        renderer = make_renderer()
        renderer.model_config.multimodal_config = MultiModalConfig(
            media_io_kwargs={"video": {"backend": "deepstream", "pool_size": 2}}
        )
        mm_params = RawMMParams(
            media_io_kwargs={"video": {"backend": "deepstream", "pool_size": 4}}
        )
        resolved = renderer.resolve_mm_params(mm_params)
        assert resolved.media_io_kwargs == {
            "video": {"backend": "deepstream", "pool_size": 2}
        }

    @pytest.mark.parametrize("media_io_kwargs", [None, {}])
    def test_empty_media_io_kwargs_resolve_to_none(
        self, make_renderer, media_io_kwargs
    ) -> None:
        request = RawMMParams(media_io_kwargs=media_io_kwargs)
        assert make_renderer().resolve_mm_params(request) == MMParams()

    @pytest.mark.parametrize(
        "processor", [None, {}, {"image": {"crop": None}, "detail": "auto"}]
    )
    def test_video_request_drops_only_startup_options(
        self, make_renderer, processor
    ) -> None:
        media = {"video": {"num_frames": 8, "max_width": 512}}
        raw = RawMMParams(media_io_kwargs=media, mm_processor_kwargs=processor)
        resolved = make_renderer().resolve_mm_params(raw)
        assert resolved == MMParams(
            media_io_kwargs={"video": {"num_frames": 8}}, mm_processor_kwargs=processor
        )
        assert raw.media_io_kwargs == {"video": {"num_frames": 8, "max_width": 512}}


@pytest.mark.parametrize(
    ("request_cls", "payload"),
    [
        (ChatCompletionRequest, {"messages": [{"role": "user", "content": "Hi"}]}),
        (ResponsesRequest, {"input": "Hi"}),
        (TokenizeChatRequest, {"messages": [{"role": "user", "content": "Hi"}]}),
    ],
)
def test_request_forwards_tools_and_mm_params(request_cls, payload):
    media = {"video": {"num_frames": 8}}
    processor = {"image": {"size": 2}}
    tools = [{"type": "function", "function": {"name": "weather"}}]
    request = request_cls(
        model="test-model",
        media_io_kwargs=media,
        mm_processor_kwargs=processor,
        **payload,
    )
    chat = request.build_chat_params(tools=tools)
    assert chat.tools == tools
    text_request = request_cls(model="test-model", **payload)
    assert chat == text_request.build_chat_params(tools=tools)
    assert RawMMParams.from_request(request) == RawMMParams(
        media_io_kwargs=media, mm_processor_kwargs=processor
    )


@pytest.mark.parametrize("request_cls", [CompletionRequest, TokenizeCompletionRequest])
def test_completion_mm_extras_preserve_empty_overrides(request_cls):
    assert RawMMParams.from_request(request_cls(prompt="Hi")) == RawMMParams()
    media = {"video": {"num_frames": 8}}
    request = request_cls(prompt="Hi", media_io_kwargs=media, mm_processor_kwargs={})
    assert RawMMParams.from_request(request) == RawMMParams(
        media_io_kwargs=media, mm_processor_kwargs={}
    )
