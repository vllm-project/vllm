# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.config.multimodal import MultiModalConfig
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.entrypoints.serve.tokenize.protocol import TokenizeChatRequest
from vllm.exceptions import VLLMValidationError
from vllm.renderers.params import RawChatParams


class TestValidateRequestMMKwargsUntrusted:
    """Without trust, either override must be rejected (fail closed)."""

    def test_mm_processor_kwargs_raises(self, make_renderer) -> None:
        renderer = make_renderer()
        with pytest.raises(VLLMValidationError, match="mm_processor_kwargs"):
            renderer.validate_request_mm_kwargs(
                mm_processor_kwargs={"x": 1}, media_io_kwargs=None
            )

    def test_media_io_kwargs_raises(self, make_renderer) -> None:
        renderer = make_renderer()
        with pytest.raises(VLLMValidationError, match="media_io_kwargs"):
            renderer.validate_request_mm_kwargs(
                mm_processor_kwargs=None, media_io_kwargs={"image": {"x": 1}}
            )

    def test_mm_processor_kwargs_checked_first(self, make_renderer) -> None:
        renderer = make_renderer()
        with pytest.raises(VLLMValidationError, match="mm_processor_kwargs"):
            renderer.validate_request_mm_kwargs(
                mm_processor_kwargs={"a": 1},
                media_io_kwargs={"image": {"b": 2}},
            )


class TestValidateRequestMMKwargsEmpty:
    """`None` / empty payloads are not overrides and skip the trust gate."""

    def test_empty_payload_accepted_without_trust(self, make_renderer) -> None:
        renderer = make_renderer()
        renderer.validate_request_mm_kwargs(
            mm_processor_kwargs=None, media_io_kwargs=None
        )
        renderer.validate_request_mm_kwargs(mm_processor_kwargs={}, media_io_kwargs={})
        with pytest.raises(VLLMValidationError):
            renderer.validate_request_mm_kwargs(
                mm_processor_kwargs={"x": 1}, media_io_kwargs=None
            )


class TestResolveChatParamsMediaIOKwargs:
    """Filter startup-only video options regardless of other defaults."""

    def test_configured_gpu_backend_survives_request(self, make_renderer) -> None:
        renderer = make_renderer()
        renderer.model_config.multimodal_config = MultiModalConfig(
            media_io_kwargs={"video": {"backend": "deepstream", "pool_size": 2}}
        )
        request = RawChatParams(
            media_io_kwargs={"video": {"backend": "deepstream", "pool_size": 4}}
        )
        resolved = renderer.resolve_chat_params(request)
        assert resolved.media_io_kwargs == {
            "video": {"backend": "deepstream", "pool_size": 2}
        }

    @pytest.mark.parametrize("media_io_kwargs", [None, {}])
    def test_empty_media_io_kwargs_resolve_to_none(
        self, make_renderer, media_io_kwargs
    ) -> None:
        request = RawChatParams(media_io_kwargs=media_io_kwargs)
        assert make_renderer().resolve_chat_params(request).media_io_kwargs is None

    @pytest.mark.parametrize(
        "defaults",
        [
            {},
            {"tools": []},
            {"mm_processor_kwargs": {"image": {"crop": None}, "detail": "auto"}},
        ],
        ids=["none", "tools", "processor"],
    )
    def test_video_request_drops_only_startup_options(
        self, make_renderer, defaults
    ) -> None:
        request = RawChatParams(
            media_io_kwargs={"video": {"num_frames": 8, "max_width": 512}},
            **defaults,
        )
        renderer = make_renderer()
        params = request.resolve(renderer.chat_template_config)
        assert params.media_io_kwargs == request.media_io_kwargs
        assert params.mm_processor_kwargs == request.mm_processor_kwargs

        resolved = renderer.resolve_chat_params(request)
        assert resolved.mm_processor_kwargs == request.mm_processor_kwargs
        assert resolved.media_io_kwargs == {"video": {"num_frames": 8}}
        assert request.media_io_kwargs == {"video": {"num_frames": 8, "max_width": 512}}


@pytest.mark.parametrize(
    ("request_cls", "payload"),
    [
        (ChatCompletionRequest, {"messages": [{"role": "user", "content": "Hi"}]}),
        (ResponsesRequest, {"input": "Hi"}),
        (TokenizeChatRequest, {"messages": [{"role": "user", "content": "Hi"}]}),
    ],
)
def test_request_forwards_tools_and_processor_kwargs(request_cls, payload):
    processor = {"image": {"size": 2}}
    tools = [{"type": "function", "function": {"name": "weather"}}]
    request = request_cls(model="test-model", mm_processor_kwargs=processor, **payload)
    raw = request.build_chat_params(tools=tools)
    assert raw.tools == tools
    assert raw.mm_processor_kwargs == processor
