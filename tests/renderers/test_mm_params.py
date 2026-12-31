# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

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


# =========================================================================
# Request validation
# =========================================================================
class TestMultiModalRequestPolicy:
    """Reject nonempty untrusted overrides, checking processor options first."""

    @pytest.mark.parametrize(
        ("processor", "media", "expected"),
        [
            ({"x": 1}, None, "mm_processor_kwargs"),
            (None, {"image": {"x": 1}}, "media_io_kwargs"),
            ({"x": 1}, {"image": {"x": 1}}, "mm_processor_kwargs"),
        ],
        ids=["processor", "media", "processor-first"],
    )
    def test_untrusted_overrides_rejected(self, processor, media, expected) -> None:
        params = RawMMParams(mm_processor_kwargs=processor, media_io_kwargs=media)
        with pytest.raises(VLLMValidationError, match=expected) as exc:
            MultiModalRequestPolicy().validate(params)
        assert exc.value.parameter == expected

    def test_empty_payload_accepted_without_trust(self) -> None:
        policy = MultiModalRequestPolicy()
        policy.validate(RawMMParams())
        policy.validate(RawMMParams(mm_processor_kwargs={}, media_io_kwargs={}))
        with pytest.raises(VLLMValidationError):
            policy.validate(RawMMParams(mm_processor_kwargs={"x": 1}))


# =========================================================================
# Media defaults and request overrides
# =========================================================================
class TestResolveMMParams:
    """Request options override media defaults except for startup-only settings."""

    @pytest.mark.parametrize(
        "processor",
        [
            None,
            {},
            {"fps": None, "num_frames": 16, "detail": "auto"},
            {"image": {"crop": None}, "do_resize": False},
        ],
    )
    def test_processor_overrides_are_preserved(self, processor) -> None:
        raw = RawMMParams(mm_processor_kwargs=processor)
        assert raw.resolve(None).mm_processor_kwargs == processor

    @pytest.mark.parametrize("media", [None, {}])
    def test_empty_overrides_keep_media_defaults(self, media) -> None:
        raw = RawMMParams(media_io_kwargs=media)
        defaults = {"image": {"image_mode": "RGB"}}
        assert raw.resolve(None) == MMParams()
        assert raw.resolve(defaults) == MMParams(media_io_kwargs=defaults)

    def test_explicit_none_overrides_only_the_requested_option(self) -> None:
        defaults = {"image": {"image_mode": "RGB", "max_filesize_mb": 10}}
        raw = RawMMParams(media_io_kwargs={"image": {"image_mode": None}})
        assert raw.resolve(defaults).media_io_kwargs == {
            "image": {"image_mode": None, "max_filesize_mb": 10}
        }
        assert defaults["image"]["image_mode"] == "RGB"
        assert raw.media_io_kwargs == {"image": {"image_mode": None}}

    def test_configured_gpu_backend_keeps_startup_pool_size(self) -> None:
        defaults = {"video": {"backend": "deepstream", "pool_size": 2}}
        raw = RawMMParams(
            media_io_kwargs={"video": {"backend": "deepstream", "pool_size": 4}}
        )
        assert raw.resolve(defaults).media_io_kwargs == {
            "video": {"backend": "deepstream", "pool_size": 2}
        }

    def test_video_request_drops_only_startup_options(self) -> None:
        raw = RawMMParams(
            media_io_kwargs={"video": {"num_frames": 8, "max_width": 512}},
            mm_processor_kwargs={"do_resize": False},
        )
        assert raw.resolve(None) == MMParams(
            media_io_kwargs={"video": {"num_frames": 8}},
            mm_processor_kwargs={"do_resize": False},
        )
        assert raw.media_io_kwargs == {"video": {"num_frames": 8, "max_width": 512}}


# =========================================================================
# Request extraction
# =========================================================================
class TestMMParamsFromRequest:
    """Media options stay separate from chat settings and preserve empty overrides."""

    @pytest.mark.parametrize(
        ("request_cls", "payload"),
        [
            (ChatCompletionRequest, {"messages": [{"role": "user", "content": "Hi"}]}),
            (ResponsesRequest, {"input": "Hi"}),
            (TokenizeChatRequest, {"messages": [{"role": "user", "content": "Hi"}]}),
        ],
    )
    def test_media_options_leave_chat_params_unchanged(self, request_cls, payload):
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

    @pytest.mark.parametrize(
        "request_cls", [CompletionRequest, TokenizeCompletionRequest]
    )
    def test_completion_preserves_empty_processor_overrides(self, request_cls):
        assert RawMMParams.from_request(request_cls(prompt="Hi")) == RawMMParams()
        media = {"video": {"num_frames": 8}}
        request = request_cls(
            prompt="Hi", media_io_kwargs=media, mm_processor_kwargs={}
        )
        assert RawMMParams.from_request(request) == RawMMParams(
            media_io_kwargs=media, mm_processor_kwargs={}
        )
