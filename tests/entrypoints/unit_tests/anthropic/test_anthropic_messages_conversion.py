# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for Anthropic-to-OpenAI request conversion.

Tests the image source handling and tool_result content parsing in
AnthropicServingMessages.to_chat_completion_request().

Also covers extended-thinking edge cases such as `redacted_thinking`
blocks echoed back by Anthropic clients, and streaming conversion in
`message_stream_converter`.

Also covers cache usage computation in `_build_anthropic_usage`.
"""

import json
from argparse import Namespace
from http import HTTPStatus
from types import SimpleNamespace
from typing import Annotated
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field, ValidationError

from vllm.entrypoints.anthropic.api_router import attach_router
from vllm.entrypoints.anthropic.protocol import (
    AnthropicContentBlock,
    AnthropicCountTokensRequest,
    AnthropicCountTokensResponse,
    AnthropicMessagesRequest,
    AnthropicMessagesResponse,
    AnthropicUsage,
)
from vllm.entrypoints.anthropic.serving import (
    AnthropicServingMessages,
    DisabledThinkingEffortResolver,
    _build_anthropic_usage,
)
from vllm.entrypoints.generate.base.protocol import (
    DeltaFunctionCall,
    DeltaMessage,
    DeltaToolCall,
    FunctionCall,
    ToolCall,
)
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
    ChatCompletionResponseStreamChoice,
    ChatCompletionStreamResponse,
    ChatMessage,
)
from vllm.entrypoints.serve.engine.protocol import (
    CompletionTokenUsageInfo,
    PromptTokenUsageInfo,
    UsageInfo,
)
from vllm.entrypoints.serve.exception_handling.error_response import (
    create_error_response,
)
from vllm.entrypoints.serve.exception_handling.handlers.validation import (
    validation_exception_handler,
)
from vllm.exceptions import VLLMValidationError
from vllm.renderers import BaseRenderer
from vllm.renderers.types import ChatTemplateConfig

_convert = AnthropicServingMessages.to_chat_completion_request
_img_url = AnthropicServingMessages._convert_image_source_to_url


def _make_request(
    messages: list[dict],
    **kwargs,
) -> AnthropicMessagesRequest:
    return AnthropicMessagesRequest(
        model="test-model",
        max_tokens=128,
        messages=messages,
        **kwargs,
    )


# ======================================================================
# _convert_image_source_to_url
# ======================================================================


class TestConvertImageSourceToUrl:
    def test_base64_source(self):
        source = {
            "type": "base64",
            "media_type": "image/jpeg",
            "data": "iVBORw0KGgo=",
        }
        assert _img_url(source) == "data:image/jpeg;base64,iVBORw0KGgo="

    def test_base64_png(self):
        source = {
            "type": "base64",
            "media_type": "image/png",
            "data": "AAAA",
        }
        assert _img_url(source) == "data:image/png;base64,AAAA"

    def test_url_source(self):
        source = {
            "type": "url",
            "url": "https://example.com/image.jpg",
        }
        assert _img_url(source) == "https://example.com/image.jpg"

    def test_missing_type_defaults_to_base64(self):
        """When 'type' is absent, treat as base64."""
        source = {
            "media_type": "image/webp",
            "data": "UklGR",
        }
        assert _img_url(source) == "data:image/webp;base64,UklGR"

    def test_missing_media_type_defaults_to_jpeg(self):
        source = {"type": "base64", "data": "abc123"}
        assert _img_url(source) == "data:image/jpeg;base64,abc123"

    def test_url_source_missing_url_returns_empty(self):
        source = {"type": "url"}
        assert _img_url(source) == ""

    def test_empty_source_returns_data_uri_shell(self):
        source: dict = {}
        assert _img_url(source) == "data:image/jpeg;base64,"


# ======================================================================
# Image blocks inside user messages
# ======================================================================


class TestImageContentBlocks:
    def test_base64_image_in_user_message(self):
        request = _make_request(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Describe this image"},
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/jpeg",
                                "data": "iVBORw0KGgo=",
                            },
                        },
                    ],
                }
            ]
        )

        result = _convert(request)
        user_msg = result.messages[0]
        assert user_msg["role"] == "user"

        parts = user_msg["content"]
        assert len(parts) == 2
        assert parts[0] == {"type": "text", "text": "Describe this image"}
        assert parts[1] == {
            "type": "image_url",
            "image_url": {"url": "data:image/jpeg;base64,iVBORw0KGgo="},
        }

    def test_url_image_in_user_message(self):
        request = _make_request(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What is this?"},
                        {
                            "type": "image",
                            "source": {
                                "type": "url",
                                "url": "https://example.com/cat.png",
                            },
                        },
                    ],
                }
            ]
        )

        result = _convert(request)
        parts = result.messages[0]["content"]
        assert parts[1] == {
            "type": "image_url",
            "image_url": {"url": "https://example.com/cat.png"},
        }


# ======================================================================
# vllm_xargs pass-through
# ======================================================================


class TestVllmXargs:
    def test_vllm_xargs_passed_through(self):
        request = _make_request(
            [{"role": "user", "content": "Hello"}],
            vllm_xargs={
                "kv_cache_report_mode": "full",
                "existing_extension": 7,
            },
        )

        result = _convert(request)

        assert result.vllm_xargs == {
            "kv_cache_report_mode": "full",
            "existing_extension": 7,
        }

    def test_vllm_xargs_reaches_sampling_params_with_kv_transfer(self):
        kv_transfer_params = {
            "do_remote_decode": True,
            "do_remote_prefill": False,
        }
        request = _make_request(
            [{"role": "user", "content": "Hello"}],
            vllm_xargs={
                "kv_cache_report_mode": "full",
                "existing_extension": "kept",
            },
            kv_transfer_params=kv_transfer_params,
        )

        converted = _convert(request)
        sampling_params = converted.to_sampling_params(
            max_tokens=converted.max_completion_tokens or 0,
            default_sampling_params={},
        )

        assert converted.kv_transfer_params == kv_transfer_params
        assert sampling_params.extra_args == {
            "kv_cache_report_mode": "full",
            "existing_extension": "kept",
            "kv_transfer_params": kv_transfer_params,
        }


# ======================================================================
# tool_result content handling
# ======================================================================


_TEXT_DOCUMENT = {
    "type": "document",
    "title": "Release notes",
    "context": "Internal draft",
    "citations": {"enabled": True},
    "source": {
        "type": "text",
        "media_type": "text/plain",
        "data": "The scheduler now batches prefill.",
    },
}
_PDF_DOCUMENT = {
    "type": "document",
    "source": {"type": "base64", "media_type": "application/pdf", "data": "JVBERi0="},
}
_SEARCH_RESULT = {
    "type": "search_result",
    "title": "vLLM docs",
    "source": "https://docs.vllm.ai",
    "content": [{"type": "text", "text": "Serve with vllm serve."}],
}
_TEXT_DOCUMENT_TEXT = (
    "Title: Release notes\nContext: Internal draft\nThe scheduler now batches prefill."
)
_SEARCH_RESULT_TEXT = (
    "Title: vLLM docs\nSource: https://docs.vllm.ai\nServe with vllm serve."
)
_DOCUMENT_OMITTED = "[Document omitted: only inline text documents can be read.]"
_PNG = {"type": "base64", "media_type": "image/png", "data": "AAAA"}


class TestToolResultContent:
    def _make_tool_result_request(
        self, tool_result_content
    ) -> AnthropicMessagesRequest:
        """Build a request with assistant tool_use followed by user
        tool_result."""
        return _make_request(
            [
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "call_001",
                            "name": "read_file",
                            "input": {"path": "/tmp/img.png"},
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "call_001",
                            "content": tool_result_content,
                        }
                    ],
                },
            ]
        )

    @pytest.mark.parametrize(
        ("content", "expected"),
        [
            ([_TEXT_DOCUMENT], _TEXT_DOCUMENT_TEXT),
            (
                [_PDF_DOCUMENT, {"type": "text", "text": "done"}],
                _DOCUMENT_OMITTED + "\ndone",
            ),
            (
                [_SEARCH_RESULT, _SEARCH_RESULT],
                _SEARCH_RESULT_TEXT + "\n" + _SEARCH_RESULT_TEXT,
            ),
        ],
        ids=["text-document", "pdf-document", "search-results"],
    )
    def test_tool_result_documents_and_search_results(self, content, expected):
        result = _convert(self._make_tool_result_request(content))

        tool_msg = [m for m in result.messages if m["role"] == "tool"]
        assert tool_msg[0]["content"] == expected

    def test_tool_result_string_content(self):
        request = self._make_tool_result_request("file contents here")
        result = _convert(request)

        tool_msg = [m for m in result.messages if m["role"] == "tool"]
        assert len(tool_msg) == 1
        assert tool_msg[0]["content"] == "file contents here"
        assert tool_msg[0]["tool_call_id"] == "call_001"

    def test_tool_result_text_blocks(self):
        request = self._make_tool_result_request(
            [
                {"type": "text", "text": "line 1"},
                {"type": "text", "text": "line 2"},
            ]
        )
        result = _convert(request)

        tool_msg = [m for m in result.messages if m["role"] == "tool"]
        assert len(tool_msg) == 1
        assert tool_msg[0]["content"] == "line 1\nline 2"

    def test_tool_result_with_image(self):
        """Image in tool_result should produce a follow-up user message."""
        request = self._make_tool_result_request(
            [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": "AAAA",
                    },
                }
            ]
        )
        result = _convert(request)

        tool_msg = [m for m in result.messages if m["role"] == "tool"]
        assert len(tool_msg) == 1
        assert tool_msg[0]["content"] == ""

        # The image should be injected as a follow-up user message
        follow_up = [
            m
            for m in result.messages
            if m["role"] == "user" and isinstance(m.get("content"), list)
        ]
        assert len(follow_up) == 1
        img_parts = follow_up[0]["content"]
        assert len(img_parts) == 1
        assert img_parts[0] == {
            "type": "image_url",
            "image_url": {"url": "data:image/png;base64,AAAA"},
        }

    def test_tool_result_with_text_and_image(self):
        """Mixed text+image tool_result: text in tool msg, image in user
        msg."""
        request = self._make_tool_result_request(
            [
                {"type": "text", "text": "Here is the screenshot"},
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": "QUFB",
                    },
                },
            ]
        )
        result = _convert(request)

        tool_msg = [m for m in result.messages if m["role"] == "tool"]
        assert len(tool_msg) == 1
        assert tool_msg[0]["content"] == "Here is the screenshot"

        follow_up = [
            m
            for m in result.messages
            if m["role"] == "user" and isinstance(m.get("content"), list)
        ]
        assert len(follow_up) == 1
        content = follow_up[0]["content"]
        assert isinstance(content, list)
        image = content[0]
        assert image["type"] == "image_url"
        assert image["image_url"]["url"] == "data:image/jpeg;base64,QUFB"

    def test_tool_result_with_multiple_images(self):
        request = self._make_tool_result_request(
            [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": "IMG1",
                    },
                },
                {
                    "type": "image",
                    "source": {
                        "type": "url",
                        "url": "https://example.com/img2.jpg",
                    },
                },
            ]
        )
        result = _convert(request)

        follow_up = [
            m
            for m in result.messages
            if m["role"] == "user" and isinstance(m.get("content"), list)
        ]
        assert len(follow_up) == 1
        content = follow_up[0]["content"]
        assert isinstance(content, list)
        urls = []
        for part in content:
            assert part["type"] == "image_url"
            urls.append(part["image_url"]["url"])
        assert urls == [
            "data:image/png;base64,IMG1",
            "https://example.com/img2.jpg",
        ]

    def test_tool_result_with_tool_references(self):
        """A tool_result with tool_reference items stays one tool message, with
        the references first, so templates pair one result with one call."""
        request = self._make_tool_result_request(
            [
                {"type": "text", "text": "2 tools found"},
                {"type": "tool_reference", "tool_name": "get_weather"},
                {"type": "tool_reference", "tool_name": "get_time"},
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": "AAAA",
                    },
                },
            ]
        )
        result = _convert(request)

        assert [m["role"] for m in result.messages] == ["assistant", "tool", "user"]
        assert result.messages[1] == {
            "role": "tool",
            "tool_call_id": "call_001",
            "content": [
                {"type": "tool_reference", "name": "get_weather"},
                {"type": "tool_reference", "name": "get_time"},
                {"type": "text", "text": "2 tools found"},
            ],
        }

    def test_tool_result_none_content(self):
        request = self._make_tool_result_request(None)
        result = _convert(request)

        tool_msg = [m for m in result.messages if m["role"] == "tool"]
        assert len(tool_msg) == 1
        assert tool_msg[0]["content"] == ""

    def test_tool_result_no_follow_up_when_no_images(self):
        """Ensure no extra user message is added when there are no images."""
        request = self._make_tool_result_request(
            [
                {"type": "text", "text": "just text"},
            ]
        )
        result = _convert(request)

        user_follow_ups = [
            m
            for m in result.messages
            if m["role"] == "user" and isinstance(m.get("content"), list)
        ]
        assert len(user_follow_ups) == 0


# ======================================================================
# Attribution header stripping
# ======================================================================


class TestDocumentAndSearchResultBlocks:
    @pytest.mark.parametrize(
        ("block", "expected"),
        [
            (_TEXT_DOCUMENT, _TEXT_DOCUMENT_TEXT),
            (
                {
                    "type": "document",
                    "source": {
                        "type": "content",
                        "content": [
                            {"type": "text", "text": "part one"},
                            {"type": "image", "source": _PNG},
                            {"type": "text", "text": "part two"},
                        ],
                    },
                },
                "part one\npart two\n[Document images omitted.]",
            ),
            (
                {"type": "document", "source": {"type": "content", "content": "plain"}},
                "plain",
            ),
            (_PDF_DOCUMENT, _DOCUMENT_OMITTED),
            (
                {"type": "document", "source": {"type": "file", "file_id": "f1"}},
                _DOCUMENT_OMITTED,
            ),
            (_SEARCH_RESULT, _SEARCH_RESULT_TEXT),
        ],
        ids=["text", "content", "content-string", "pdf", "file", "search_result"],
    )
    def test_user_block_becomes_text_before_the_question(self, block, expected):
        request = _make_request(
            [
                {
                    "role": "user",
                    "content": [block, {"type": "text", "text": "Summarise it."}],
                }
            ]
        )

        result = _convert(request)

        assert result.messages[0]["content"] == [
            {"type": "text", "text": expected},
            {"type": "text", "text": "Summarise it."},
        ]

    def test_empty_text_document_adds_nothing(self):
        empty = {"type": "document", "source": {"type": "text", "data": ""}}
        request = _make_request(
            [{"role": "user", "content": [empty, {"type": "text", "text": "Hi"}]}]
        )

        assert _convert(request).messages[0]["content"] == "Hi"

    @pytest.mark.parametrize(
        "request_kwargs",
        [
            {
                "messages": [{"role": "user", "content": "Hi"}],
                "system": [_SEARCH_RESULT],
            },
            {
                "messages": [
                    {"role": "user", "content": "Hi"},
                    {"role": "assistant", "content": [_TEXT_DOCUMENT]},
                ]
            },
            {
                "messages": [
                    {"role": "user", "content": "Hi"},
                    {"role": "system", "content": [_TEXT_DOCUMENT]},
                ]
            },
        ],
        ids=["system-field", "assistant-message", "system-message"],
    )
    def test_block_outside_user_content_is_rejected(self, request_kwargs):
        with pytest.raises(
            ValidationError, match='only allowed in messages with role "user"'
        ):
            _make_request(**request_kwargs)

    @pytest.mark.parametrize(
        "block",
        [
            {"type": "document"},
            {"type": "document", "source": "https://example.com/a.pdf"},
            {"type": "document", "source": {"type": "typo"}},
            {"type": "document", "source": {"type": "text", "data": 42}},
            {"type": "document", "source": {"type": "content", "content": 42}},
            {
                "type": "document",
                "source": {"type": "content", "content": [{"type": "audio"}]},
            },
            {"type": "search_result", "title": "t", "source": {"url": "https://e"}},
            {"type": "search_result", "title": "t", "content": []},
            {"type": "search_result", "source": "https://e", "content": []},
            {"type": "search_result", "title": "t", "source": "https://e"},
            {
                "type": "search_result",
                "title": "t",
                "source": "https://e",
                "content": [{"type": "image"}],
            },
        ],
    )
    @pytest.mark.parametrize("nested", [False, True], ids=["user", "tool_result"])
    def test_malformed_block_is_rejected(self, block, nested):
        if nested:
            block = {"type": "tool_result", "tool_use_id": "call_1", "content": [block]}

        with pytest.raises(ValidationError):
            _make_request([{"role": "user", "content": [block]}])

    def test_image_source_must_stay_an_object(self):
        image = {"type": "image", "source": "https://example.com/a.png"}

        with pytest.raises(ValidationError, match="image source must be an object"):
            _make_request([{"role": "user", "content": [image]}])


class TestAttributionHeaderStripping:
    def test_billing_header_stripped_from_system(self):
        """Claude Code's x-anthropic-billing-header block should be
        stripped to preserve prefix caching."""
        request = _make_request(
            [{"role": "user", "content": "Hello"}],
            system=[
                {"type": "text", "text": "You are a helpful assistant."},
                {
                    "type": "text",
                    "text": "x-anthropic-billing-header: "
                    "cc_version=2.1.37.abc; cc_entrypoint=cli;",
                },
            ],
        )
        result = _convert(request)
        system_msg = result.messages[0]
        assert system_msg["role"] == "system"
        assert system_msg["content"] == "You are a helpful assistant."

    def test_system_without_billing_header_unchanged(self):
        """Normal system blocks should pass through unchanged."""
        request = _make_request(
            [{"role": "user", "content": "Hello"}],
            system=[
                {"type": "text", "text": "You are a helpful assistant."},
                {"type": "text", "text": " Be concise."},
            ],
        )
        result = _convert(request)
        system_msg = result.messages[0]
        assert system_msg["content"] == "You are a helpful assistant. Be concise."

    def test_system_string_unchanged(self):
        """String system prompts should pass through unchanged."""
        request = _make_request(
            [{"role": "user", "content": "Hello"}],
            system="You are a helpful assistant.",
        )
        result = _convert(request)
        system_msg = result.messages[0]
        assert system_msg["content"] == "You are a helpful assistant."


# ======================================================================
# Thinking block conversion (Anthropic → OpenAI)
# ======================================================================


class TestThinkingBlockConversion:
    """Verify that thinking blocks in assistant messages are correctly
    moved to the `reasoning` field and stripped from `content` during
    the Anthropic→OpenAI conversion.

    This is the Anthropic-endpoint path: the client echoes back the full
    assistant message (including thinking blocks emitted by vllm) in
    subsequent requests.
    """

    def test_thinking_plus_text_in_assistant_message(self):
        """Thinking + text → reasoning field + plain-string content."""
        request = _make_request(
            [
                {"role": "user", "content": "Write me some code."},
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "thinking",
                            "thinking": "I should write a simple example.",
                            "signature": "sig_abc123",
                        },
                        {"type": "text", "text": "Sure! Here is the code."},
                    ],
                },
                {"role": "user", "content": "Can you fix the bug?"},
            ]
        )
        result = _convert(request)

        # Find the assistant message in the converted output.
        asst_msgs = [m for m in result.messages if m.get("role") == "assistant"]
        assert len(asst_msgs) == 1
        asst = asst_msgs[0]

        # Thinking content must be in reasoning, NOT in content.
        assert asst.get("reasoning") == "I should write a simple example."
        assert asst.get("content") == "Sure! Here is the code."

    def test_thinking_only_in_assistant_message(self):
        """Assistant message with only a thinking block (no visible text).

        This can happen when the model emits reasoning but no final answer
        yet (e.g. a mid-turn reasoning step).  Content should be None.
        """
        request = _make_request(
            [
                {"role": "user", "content": "Hello"},
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "thinking",
                            "thinking": "Just thinking...",
                            "signature": "sig_xyz",
                        }
                    ],
                },
                {"role": "user", "content": "Go on."},
            ]
        )
        result = _convert(request)

        asst_msgs = [m for m in result.messages if m.get("role") == "assistant"]
        assert len(asst_msgs) == 1
        asst = asst_msgs[0]

        assert asst.get("reasoning") == "Just thinking..."
        # No visible text → content should be absent or None.
        assert asst.get("content") is None

    def test_thinking_plus_tool_use_in_assistant_message(self):
        """Thinking + tool_use: reasoning field set, tool_calls populated."""
        request = _make_request(
            [
                {"role": "user", "content": "What is 2+2?"},
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "thinking",
                            "thinking": "I need to call the calculator.",
                            "signature": "sig_tool",
                        },
                        {
                            "type": "tool_use",
                            "id": "call_001",
                            "name": "calculator",
                            "input": {"expression": "2+2"},
                        },
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "call_001",
                            "content": "4",
                        }
                    ],
                },
            ]
        )
        result = _convert(request)

        asst_msgs = [m for m in result.messages if m.get("role") == "assistant"]
        assert len(asst_msgs) == 1
        asst = asst_msgs[0]

        assert asst.get("reasoning") == "I need to call the calculator."
        tool_calls = asst.get("tool_calls")
        assert tool_calls is not None
        assert len(tool_calls) == 1
        assert tool_calls[0]["function"]["name"] == "calculator"
        # No text content alongside reasoning + tool_use.
        assert asst.get("content") is None

    def test_multiple_thinking_blocks_concatenated(self):
        """Multiple thinking blocks should be joined in order."""
        request = _make_request(
            [
                {"role": "user", "content": "Think hard."},
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "thinking",
                            "thinking": "First thought. ",
                            "signature": "s1",
                        },
                        {
                            "type": "thinking",
                            "thinking": "Second thought.",
                            "signature": "s2",
                        },
                        {"type": "text", "text": "Done."},
                    ],
                },
            ]
        )
        result = _convert(request)

        asst_msgs = [m for m in result.messages if m.get("role") == "assistant"]
        assert len(asst_msgs) == 1
        asst = asst_msgs[0]

        assert asst.get("reasoning") == "First thought. Second thought."
        assert asst.get("content") == "Done."

    def test_no_thinking_blocks_unchanged(self):
        """Messages without thinking blocks must not be modified."""
        request = _make_request(
            [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello!"},
            ]
        )
        result = _convert(request)

        asst_msgs = [m for m in result.messages if m.get("role") == "assistant"]
        assert len(asst_msgs) == 1
        asst = asst_msgs[0]

        assert asst.get("content") == "Hello!"
        assert "reasoning" not in asst

    def test_multi_turn_with_thinking_blocks(self):
        """Full multi-turn conversation: previous assistant messages that
        include thinking blocks must all be converted without a 400 error.

        This is the primary regression scenario from the bug report:
        upgrading vllm from v0.15.1 → v0.17.0 introduced thinking-block
        support in responses, but echoing those responses back in subsequent
        requests caused a Pydantic validation failure.
        """
        request = _make_request(
            [
                {"role": "user", "content": "Turn 1 question"},
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "thinking",
                            "thinking": "Reasoning for turn 1.",
                            "signature": "s_t1",
                        },
                        {"type": "text", "text": "Answer for turn 1."},
                    ],
                },
                {"role": "user", "content": "Turn 2 question"},
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "thinking",
                            "thinking": "Reasoning for turn 2.",
                            "signature": "s_t2",
                        },
                        {"type": "text", "text": "Answer for turn 2."},
                    ],
                },
                {"role": "user", "content": "Turn 3 question"},
            ]
        )
        # Must not raise a ValidationError / 400.
        result = _convert(request)

        asst_msgs = [m for m in result.messages if m.get("role") == "assistant"]
        assert len(asst_msgs) == 2

        assert asst_msgs[0].get("reasoning") == "Reasoning for turn 1."
        assert asst_msgs[0].get("content") == "Answer for turn 1."
        assert asst_msgs[1].get("reasoning") == "Reasoning for turn 2."
        assert asst_msgs[1].get("content") == "Answer for turn 2."

    def test_redacted_thinking_block_is_accepted(self):
        """Anthropic clients may echo back redacted thinking blocks.

        vLLM should accept these blocks (to avoid 400 validation errors)
        and ignore them when constructing the OpenAI-format prompt.
        """
        request = _make_request(
            [
                {"role": "user", "content": "Hello"},
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "thinking",
                            "thinking": "Thinking...",
                            "signature": "sig_think",
                        },
                        {
                            "type": "redacted_thinking",
                            "data": "BASE64_OR_OTHER_OPAQUE_DATA",
                        },
                        {"type": "text", "text": "Hi!"},
                    ],
                },
                {"role": "user", "content": "Continue"},
            ]
        )
        result = _convert(request)

        asst_msgs = [m for m in result.messages if m.get("role") == "assistant"]
        assert len(asst_msgs) == 1
        asst = asst_msgs[0]

        # Redacted thinking is ignored, normal thinking still becomes reasoning.
        assert asst.get("reasoning") == "Thinking..."
        assert asst.get("content") == "Hi!"


# ======================================================================
# Cache usage computation
# ======================================================================


class TestBuildAnthropicUsage:
    """Tests for _build_anthropic_usage helper.

    Anthropic defines: total_input = input_tokens + cache_read + cache_creation
    vLLM's prompt_tokens is the total.
    """

    def test_cache_hit(self):
        """When cache is hit, input_tokens excludes cached tokens."""
        usage = UsageInfo(
            prompt_tokens=100,
            completion_tokens=10,
            prompt_tokens_details=PromptTokenUsageInfo(
                cached_tokens=80, created_cache_tokens=10
            ),
        )
        result = _build_anthropic_usage(usage)
        assert result.input_tokens == 10  # 100 - 80 - 10
        assert result.output_tokens == 10
        assert result.cache_read_input_tokens == 80
        assert result.cache_creation_input_tokens == 10

    def test_zero_cached_tokens(self):
        """Zero cached tokens should still set cache_creation to 0."""
        usage = UsageInfo(
            prompt_tokens=100,
            completion_tokens=10,
            prompt_tokens_details=PromptTokenUsageInfo(
                cached_tokens=0, created_cache_tokens=0
            ),
        )
        result = _build_anthropic_usage(usage)
        assert result.input_tokens == 100  # 100 - 0 - 0
        assert result.cache_read_input_tokens == 0
        assert result.cache_creation_input_tokens == 0

    def test_all_tokens_cached(self):
        """When all tokens are cached, input_tokens should be 0."""
        usage = UsageInfo(
            prompt_tokens=100,
            completion_tokens=10,
            prompt_tokens_details=PromptTokenUsageInfo(
                cached_tokens=100, created_cache_tokens=0
            ),
        )
        result = _build_anthropic_usage(usage)
        assert result.input_tokens == 0
        assert result.cache_read_input_tokens == 100
        assert result.cache_creation_input_tokens == 0

    def test_no_prompt_tokens_details(self):
        """UsageInfo without prompt_tokens_details returns no cache info."""
        usage = UsageInfo(prompt_tokens=100, completion_tokens=10)
        result = _build_anthropic_usage(usage)
        assert result.input_tokens == 100
        assert result.cache_read_input_tokens is None
        assert result.cache_creation_input_tokens is None
        assert result.output_tokens_details is None

    def test_thinking_tokens_passthrough(self):
        """Reasoning tokens map to upstream's thinking_tokens, inside
        output_tokens."""
        usage = UsageInfo(
            prompt_tokens=100,
            completion_tokens=10,
            completion_tokens_details=CompletionTokenUsageInfo(reasoning_tokens=7),
        )
        result = _build_anthropic_usage(usage)
        assert result.output_tokens == 10
        assert result.output_tokens_details is not None
        assert result.output_tokens_details.thinking_tokens == 7


class TestInlineSystemMessageInMessagesArray:
    """Verify that `role: system` messages embedded inside the `messages`
    array are preserved in their original position.

    Unlike the previous approach that merged all system messages into a single
    leading system message (breaking prefix caching), this preserves the
    conversation structure so KV-cache hits remain intact.
    """

    def test_inline_system_merged_with_top_level_system(self):
        """Full integration: inline system + top-level system + user message."""
        request = _make_request(
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "<system-reminder>\n.....\n</system-reminder>\n\n",
                        },
                        {
                            "type": "text",
                            "text": "help?",
                            "cache_control": {"type": "ephemeral"},
                        },
                    ],
                },
                {
                    "role": "system",
                    "content": ".....",
                },
            ],
            system=[
                {
                    "type": "text",
                    "text": "x-anthropic-billing-header: "
                    "cc_version=2.1.160.bca; cc_entrypoint=cli; cch=d1d48;",
                },
                {
                    "type": "text",
                    "text": "You are Claude Code, Anthropic's official CLI for Claude.",
                    "cache_control": {"type": "ephemeral"},
                },
                {
                    "type": "text",
                    "text": "....",
                    "cache_control": {"type": "ephemeral"},
                },
            ],
            tools=[],
        )

        result = _convert(request)

        # First message: top-level system prompt (billing header stripped).
        assert result.messages[0]["role"] == "system"
        assert (
            result.messages[0]["content"]
            == "You are Claude Code, Anthropic's official CLI for Claude."
            "...."
        )

        # Second message: user message, content preserved at original position.
        assert result.messages[1]["role"] == "user"
        user_content = result.messages[1]["content"]
        assert len(user_content) == 2
        assert user_content[0] == {
            "type": "text",
            "text": "<system-reminder>\n.....\n</system-reminder>\n\n",
        }
        assert user_content[1] == {
            "type": "text",
            "text": "help?",
        }

        # Third message: inline system stays in original position
        # (after user, not merged into leading system).
        assert result.messages[2]["role"] == "system"
        assert result.messages[2]["content"] == "....."

    def test_inline_system_string_only(self):
        """Only an inline system string, no top-level system."""
        request = _make_request(
            [
                {"role": "user", "content": "Hello"},
                {"role": "system", "content": "Be concise."},
            ]
        )
        result = _convert(request)

        # Inline system stays in its original position.
        assert result.messages[0]["role"] == "user"
        assert result.messages[0]["content"] == "Hello"
        assert result.messages[1]["role"] == "system"
        assert result.messages[1]["content"] == "Be concise."

    def test_inline_system_list_content(self):
        """Inline system with list content blocks."""
        request = _make_request(
            [
                {"role": "user", "content": "Hi"},
                {
                    "role": "system",
                    "content": [
                        {"type": "text", "text": "Part one. "},
                        {"type": "text", "text": "Part two."},
                    ],
                },
            ]
        )
        result = _convert(request)

        # Inline system stays in its original position;
        # text blocks are concatenated (same as top-level system).
        assert result.messages[0]["role"] == "user"
        assert result.messages[0]["content"] == "Hi"
        assert result.messages[1]["role"] == "system"
        assert result.messages[1]["content"] == "Part one. Part two."

    def test_multiple_inline_system_messages(self):
        """Multiple inline system messages each stay in their position."""
        request = _make_request(
            [
                {"role": "system", "content": "First system."},
                {"role": "user", "content": "Hello"},
                {"role": "system", "content": "Second system."},
            ]
        )
        result = _convert(request)

        # Each system message stays in its original position.
        assert result.messages[0]["role"] == "system"
        assert result.messages[0]["content"] == "First system."
        assert result.messages[1]["role"] == "user"
        assert result.messages[1]["content"] == "Hello"
        assert result.messages[2]["role"] == "system"
        assert result.messages[2]["content"] == "Second system."

    def test_inline_system_with_top_level_string(self):
        """Top-level system is a string, inline system is also present."""
        request = _make_request(
            [
                {"role": "user", "content": "Hello"},
                {"role": "system", "content": "Inline hint."},
            ],
            system="Top-level prompt.",
        )
        result = _convert(request)

        # Top-level system goes first; inline system stays in position.
        assert result.messages[0]["role"] == "system"
        assert result.messages[0]["content"] == "Top-level prompt."
        assert result.messages[1]["role"] == "user"
        assert result.messages[1]["content"] == "Hello"
        assert result.messages[2]["role"] == "system"
        assert result.messages[2]["content"] == "Inline hint."

    def test_inline_system_billing_header_stripped(self):
        """Inline system that is only a billing header is omitted."""
        request = _make_request(
            [
                {"role": "user", "content": "Hello"},
                {
                    "role": "system",
                    "content": "x-anthropic-billing-header: cc_version=2.1.160",
                },
                {"role": "assistant", "content": "Hi there"},
            ]
        )
        result = _convert(request)

        # Billing-header-only system message should be dropped entirely.
        assert len(result.messages) == 2
        assert result.messages[0]["role"] == "user"
        assert result.messages[1]["role"] == "assistant"

    def test_inline_system_billing_header_mixed_with_content(self):
        """Inline system with billing header block + real content."""
        request = _make_request(
            [
                {"role": "user", "content": "Hello"},
                {
                    "role": "system",
                    "content": [
                        {
                            "type": "text",
                            "text": "x-anthropic-billing-header: "
                            "cc_version=2.1.160.bca; cch=d1d48;",
                        },
                        {"type": "text", "text": "Real system content."},
                    ],
                },
            ]
        )
        result = _convert(request)

        # Billing header stripped, real content preserved in position.
        assert len(result.messages) == 2
        assert result.messages[0]["role"] == "user"
        assert result.messages[0]["content"] == "Hello"
        assert result.messages[1]["role"] == "system"
        assert result.messages[1]["content"] == "Real system content."


# ======================================================================
# Streaming conversion: message_stream_converter
# ======================================================================


def _make_stream_converter():
    obj = MagicMock(spec=AnthropicServingMessages)
    obj.message_stream_converter = (
        AnthropicServingMessages.message_stream_converter.__get__(obj)
    )
    return obj


def _parse_sse_events(raw_events: list[str]) -> list[tuple[str, dict]]:
    results = []
    for raw in raw_events:
        headers = dict(
            line.split(": ", 1) for line in raw.strip().split("\n") if ": " in line
        )
        if "event" in headers and "data" in headers:
            results.append((headers["event"], json.loads(headers["data"])))
    return results


def _make_stream_chunk(
    *,
    delta: DeltaMessage | None = None,
    finish_reason: str | None = None,
    stop_reason: int | str | None = None,
    choices: list[ChatCompletionResponseStreamChoice] | None = None,
    usage: UsageInfo | None = None,
) -> ChatCompletionStreamResponse:
    if choices is None:
        choices = [
            ChatCompletionResponseStreamChoice(
                index=0,
                delta=delta or DeltaMessage(),
                finish_reason=finish_reason,
                stop_reason=stop_reason,
            )
        ]
    chunk = ChatCompletionStreamResponse(
        id="chatcmpl-test",
        created=0,
        model="test-model",
        choices=choices,
        usage=usage,
    )
    return chunk


def _tc(*, args, id=None, name=None):
    return DeltaToolCall(
        index=0,
        id=id,
        function=DeltaFunctionCall(name=name, arguments=args),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("block_type", [None, "text", "thinking", "tool_use"])
async def test_stream_error_preserves_message_and_closes_block(block_type):
    async def source():
        if block_type is not None:
            yield _make_stream_chunk(delta=DeltaMessage(role="assistant"))
            if block_type == "text":
                delta = DeltaMessage(content="Hello")
            elif block_type == "thinking":
                delta = DeltaMessage(reasoning="Thinking")
            else:
                delta = DeltaMessage(
                    tool_calls=[_tc(id="call_1", name="search", args='{"q":')]
                )
            yield _make_stream_chunk(delta=delta)
        yield create_error_response(ValueError("backend failed"))

    converter = _make_stream_converter()
    events = _parse_sse_events(
        [event async for event in converter.message_stream_converter(source())]
    )
    # The ErrorResponse produced by create_error_response(ValueError) carries
    # HTTP 400, and the SSE path reuses the non-streaming status->type mapping.
    assert events[-1] == (
        "error",
        {
            "type": "error",
            "error": {"type": "invalid_request_error", "message": "backend failed"},
        },
    )
    assert not any(event_type == "message_stop" for event_type, _ in events)
    if block_type is not None:
        assert events[-2][0] == "content_block_stop"


class TestMessageStreamConverterToolUseContentBuffering:
    """Regression test for tool_use arguments being silently dropped.

    With speculative decoding or multi-token prediction, a single delta
    can carry both the final tool_call argument fragment and trailing
    content.
    """

    @pytest.mark.asyncio
    async def test_tool_use_args_not_dropped_when_content_in_same_chunk(
        self,
    ):
        async def chunk_input():
            yield _make_stream_chunk(
                delta=DeltaMessage(role="assistant"),
                usage=UsageInfo(prompt_tokens=10, total_tokens=10),
            )
            yield _make_stream_chunk(
                delta=DeltaMessage(
                    tool_calls=[
                        _tc(id="call_abc123", name="read_file", args=""),
                    ]
                )
            )
            yield _make_stream_chunk(
                delta=DeltaMessage(
                    tool_calls=[
                        _tc(args='{"path":"/tmp/f"'),
                    ]
                )
            )
            # BUG TRIGGER: final tool_call args and trailing content in
            # one delta, as happens with spec decoding / multi-token
            # prediction where multiple tokens land in a single chunk.
            yield _make_stream_chunk(
                delta=DeltaMessage(
                    content="\nOkay",
                    tool_calls=[_tc(args="}")],
                )
            )
            yield _make_stream_chunk(finish_reason="tool_calls")
            yield _make_stream_chunk(
                choices=[],
                usage=UsageInfo(
                    prompt_tokens=10,
                    total_tokens=30,
                    completion_tokens=20,
                ),
            )

        converter = _make_stream_converter()
        output = []
        async for event in converter.message_stream_converter(chunk_input()):
            output.append(event)

        events = _parse_sse_events(output)

        assert events[0][0] == "message_start"

        arg_fragments = [
            data["delta"]["partial_json"]
            for _, data in events
            if data.get("delta", {}).get("type") == "input_json_delta"
        ]
        full_args = "".join(arg_fragments)
        assert full_args == '{"path":"/tmp/f"}'

        text_deltas = [
            data["delta"]["text"]
            for _, data in events
            if data.get("delta", {}).get("type") == "text_delta"
        ]
        assert text_deltas == ["\nOkay"]

        block_starts = [
            (data["content_block"]["type"], data.get("index"))
            for ev_type, data in events
            if ev_type == "content_block_start"
        ]
        assert block_starts[0] == ("tool_use", 0)
        assert block_starts[1] == ("text", 1)

        msg_deltas = [data for ev_type, data in events if ev_type == "message_delta"]
        assert msg_deltas[0]["delta"]["stop_reason"] == "tool_use"

        assert events[-1][0] == "message_stop"

    @pytest.mark.asyncio
    async def test_buffered_content_flushed_on_done_without_usage_chunk(self):
        """Content buffered during tool_use must be emitted even if the
        stream jumps straight from finish_reason to [DONE], skipping the
        empty-choices usage chunk."""

        async def chunk_input():
            yield _make_stream_chunk(
                delta=DeltaMessage(role="assistant"),
                usage=UsageInfo(prompt_tokens=10, total_tokens=10),
            )
            yield _make_stream_chunk(
                delta=DeltaMessage(
                    tool_calls=[
                        _tc(id="call_xyz", name="get_weather", args=""),
                    ]
                )
            )
            yield _make_stream_chunk(
                delta=DeltaMessage(
                    tool_calls=[_tc(args='{"city":"NYC"}')],
                )
            )
            yield _make_stream_chunk(
                delta=DeltaMessage(content="\nDone"),
                finish_reason="tool_calls",
            )
            # No empty-choices usage chunk — go straight to [DONE].

        converter = _make_stream_converter()
        output = []
        async for event in converter.message_stream_converter(chunk_input()):
            output.append(event)

        events = _parse_sse_events(output)

        text_deltas = [
            data["delta"]["text"]
            for _, data in events
            if data.get("delta", {}).get("type") == "text_delta"
        ]
        assert text_deltas == ["\nDone"]

        block_starts = [
            data["content_block"]["type"]
            for ev_type, data in events
            if ev_type == "content_block_start"
        ]
        assert "tool_use" in block_starts
        assert "text" in block_starts

        assert events[-1][0] == "message_stop"


class TestMessageStartIncludesTypeAndRole:
    """Regression test for issue #45367: the streaming message_start event is
    serialized with exclude_unset=True, which silently dropped the
    default-valued `type`/`role` fields of the nested message object.
    Strict Anthropic SDK clients (e.g. Claude Code) validate
    `message_start.message.type`/`role` and reject the whole stream when
    they are missing.
    """

    @pytest.mark.asyncio
    async def test_message_start_contains_message_type_and_role(self):
        async def chunk_input():
            yield _make_stream_chunk(
                delta=DeltaMessage(content="Hello"),
                usage=UsageInfo(
                    prompt_tokens=20,
                    total_tokens=20,
                    completion_tokens=0,
                ),
            )
            yield _make_stream_chunk(finish_reason="stop")

        converter = _make_stream_converter()
        output = []
        async for event in converter.message_stream_converter(chunk_input()):
            output.append(event)

        events = _parse_sse_events(output)

        assert events[0][0] == "message_start"
        message = events[0][1]["message"]
        assert message["type"] == "message"
        assert message["role"] == "assistant"


class TestStreamingCacheUsageSemantics:
    """Locks in the documented streaming behavior of cache usage fields.

    vLLM's OpenAI chat completion streaming only attaches
    `prompt_tokens_details` to the terminal usage chunk. The Anthropic layer
    mirrors that contract: cache fields are omitted on `message_start` (key
    absence signals "unknown") and populated on `message_delta` (the final
    cumulative count). This is intentionally consistent with vLLM's OpenAI
    behavior, even though Anthropic's upstream API populates cache fields on
    `message_start`; closing that gap requires plumbing cache info into the
    first chunk at the OpenAI layer, which is out of scope here.
    """

    @pytest.mark.asyncio
    async def test_streaming_cache_fields_absent_then_populated(self):
        """First chunk lacks prompt_tokens_details (vLLM contract);
        message_start omits cache fields. The final chunk carries
        prompt_tokens_details, so message_delta carries resolved values."""

        async def chunk_input():
            yield _make_stream_chunk(
                delta=DeltaMessage(role="assistant", content="hi"),
                usage=UsageInfo(prompt_tokens=100, total_tokens=100),
            )
            yield _make_stream_chunk(finish_reason="stop")
            yield _make_stream_chunk(
                choices=[],
                usage=UsageInfo(
                    prompt_tokens=100,
                    completion_tokens=5,
                    total_tokens=105,
                    prompt_tokens_details=PromptTokenUsageInfo(
                        cached_tokens=80, created_cache_tokens=10
                    ),
                ),
            )

        converter = _make_stream_converter()
        output = []
        async for event in converter.message_stream_converter(chunk_input()):
            output.append(event)
        events = _parse_sse_events(output)

        # message_start: cache fields unknown → omitted from JSON entirely.
        start_usage = events[0][1]["message"]["usage"]
        assert events[0][0] == "message_start"
        assert start_usage["input_tokens"] == 100
        assert "cache_read_input_tokens" not in start_usage
        assert "cache_creation_input_tokens" not in start_usage

        # message_delta: authoritative usage with cache fields populated.
        delta_usage = next(
            data["usage"] for ev, data in events if ev == "message_delta"
        )
        assert delta_usage["input_tokens"] == 10  # 100 - 80 - 10
        assert delta_usage["cache_read_input_tokens"] == 80
        assert delta_usage["cache_creation_input_tokens"] == 10

    @pytest.mark.asyncio
    async def test_streaming_no_cache_hit(self):
        """When the final chunk reports cached_tokens=0, message_delta carries
        cache fields = 0 (cache miss); message_start still omits them."""

        async def chunk_input():
            yield _make_stream_chunk(
                delta=DeltaMessage(role="assistant"),
                usage=UsageInfo(prompt_tokens=50, total_tokens=50),
            )
            yield _make_stream_chunk(finish_reason="stop")
            yield _make_stream_chunk(
                choices=[],
                usage=UsageInfo(
                    prompt_tokens=50,
                    completion_tokens=5,
                    total_tokens=55,
                    prompt_tokens_details=PromptTokenUsageInfo(
                        cached_tokens=0, created_cache_tokens=0
                    ),
                ),
            )

        converter = _make_stream_converter()
        output = []
        async for event in converter.message_stream_converter(chunk_input()):
            output.append(event)
        events = _parse_sse_events(output)

        start_usage = events[0][1]["message"]["usage"]
        delta_usage = next(
            data["usage"] for ev, data in events if ev == "message_delta"
        )
        assert start_usage["input_tokens"] == 50
        assert "cache_read_input_tokens" not in start_usage
        assert "cache_creation_input_tokens" not in start_usage
        assert delta_usage["input_tokens"] == 50  # 50 - 0 - 0
        assert delta_usage["cache_read_input_tokens"] == 0
        assert delta_usage["cache_creation_input_tokens"] == 0

    @pytest.mark.asyncio
    async def test_streaming_no_prompt_tokens_details_at_all(self):
        """If --enable-prompt-tokens-details is off, no chunk carries cache
        info; both message_start and message_delta omit cache fields."""

        async def chunk_input():
            yield _make_stream_chunk(
                delta=DeltaMessage(role="assistant"),
                usage=UsageInfo(prompt_tokens=30, total_tokens=30),
            )
            yield _make_stream_chunk(finish_reason="stop")
            yield _make_stream_chunk(
                choices=[],
                usage=UsageInfo(prompt_tokens=30, completion_tokens=2, total_tokens=32),
            )

        converter = _make_stream_converter()
        output = []
        async for event in converter.message_stream_converter(chunk_input()):
            output.append(event)
        events = _parse_sse_events(output)

        start_usage = events[0][1]["message"]["usage"]
        delta_usage = next(
            data["usage"] for ev, data in events if ev == "message_delta"
        )
        assert "cache_read_input_tokens" not in start_usage
        assert "cache_creation_input_tokens" not in start_usage
        assert "cache_read_input_tokens" not in delta_usage
        assert "cache_creation_input_tokens" not in delta_usage


class TestStreamingThinkingTokensSemantics:
    """`output_tokens_details` is reported only on the final `message_delta`,
    even though the first chunk's usage carries `reasoning_tokens=0`."""

    @pytest.mark.asyncio
    async def test_thinking_tokens_absent_on_start_populated_on_delta(self):
        def usage(completion_tokens: int, reasoning_tokens: int) -> UsageInfo:
            return UsageInfo(
                prompt_tokens=100,
                completion_tokens=completion_tokens,
                total_tokens=100 + completion_tokens,
                completion_tokens_details=CompletionTokenUsageInfo(
                    reasoning_tokens=reasoning_tokens
                ),
            )

        async def chunk_input():
            yield _make_stream_chunk(
                delta=DeltaMessage(role="assistant", content="hi"), usage=usage(0, 0)
            )
            yield _make_stream_chunk(finish_reason="stop")
            yield _make_stream_chunk(choices=[], usage=usage(20, 7))

        converter = _make_stream_converter()
        output = [e async for e in converter.message_stream_converter(chunk_input())]
        events = dict(_parse_sse_events(output))

        start_usage = events["message_start"]["message"]["usage"]
        assert "output_tokens_details" not in start_usage
        assert events["message_delta"]["usage"]["output_tokens_details"] == {
            "thinking_tokens": 7
        }


# ======================================================================
# Auto-detection of system-first template requirement
# ======================================================================


Q35_TEMPLATE = (
    "{%- for message in messages %}"
    "{%- if message.role == 'system' %}"
    "{%- if not loop.first %}"
    "{{- raise_exception('System message must be at the beginning.') }}"
    "{%- endif %}"
    "{%- endif %}"
    "{%- endfor %}"
)

PERMISSIVE_TEMPLATE = (
    "{%- for message in messages %}{{- message.role }}: {{ message.content }}\n"
    "{%- endfor %}"
)


class TestDetectMergeInlineSystem:
    """Verify _detect_merge_inline_system auto-detection.

    Tests three scenarios:
    1. Template with system-first guard (e.g. Qwen) → merge needed
    2. Template without restrictions → no merge, cache-friendly
    3. No template provided → safe default: merge
    """

    @pytest.mark.asyncio
    async def test_server_template_merges_inline_system_and_keeps_kwargs(self):
        from tests.config_utils import create_test_vllm_config
        from vllm.renderers.hf import HfRenderer
        from vllm.renderers.online_renderer import OnlineRenderer
        from vllm.tokenizers import get_tokenizer

        tokenizer = get_tokenizer("vllm/tiny-random-LlamaForCausalLM")
        renderer = HfRenderer(create_test_vllm_config(), tokenizer)
        template = Q35_TEMPLATE + (
            "{% for m in messages %}{{ m.role }} {% endfor %}{{ suffix }}"
        )
        renderer.set_chat_template_config(
            ChatTemplateConfig(chat_template=template, trust_request_chat_template=True)
        )
        online = OnlineRenderer(renderer.model_config, renderer, request_logger=None)
        request = _make_request(
            [
                {"role": "user", "content": "Hello"},
                {"role": "system", "content": "Reminder"},
                {"role": "user", "content": "Continue"},
            ],
            chat_template_kwargs={"suffix": "done"},
        )
        try:
            merge = AnthropicServingMessages._should_merge_inline_system(online)
            chat_request = _convert(request, merge_inline_system=merge)
            result = await online.render_chat(chat_request)
        finally:
            renderer.shutdown()

        assert isinstance(result, tuple)
        _, (prompt,) = result
        assert prompt["type"] == "token"
        assert prompt["prompt_token_ids"] == tokenizer.encode(
            "system user user done", add_special_tokens=False
        )

    def test_qwen_template_requires_merge(self):
        """Template with loop.first guard rejects mid-conversation system."""
        assert (
            AnthropicServingMessages._detect_merge_inline_system(Q35_TEMPLATE) is True
        )

    def test_no_restriction_no_merge(self):
        """Template without restriction accepts mid-conversation system."""
        assert (
            AnthropicServingMessages._detect_merge_inline_system(PERMISSIVE_TEMPLATE)
            is False
        )

    def test_no_template_defaults_merge(self):
        """No chat_template → conservative default: merge."""
        assert AnthropicServingMessages._detect_merge_inline_system(None) is True

    def test_tools_none_check_template_merges(self):
        """OLMo 3-style `tools | tojson` on undefined tools falls back to merge."""
        template = (
            "{% if tools is none %}{% else %}{{ tools | tojson }}{% endif %}"
            "{% for m in messages %}{{ m.content }}{% endfor %}"
        )
        assert AnthropicServingMessages._detect_merge_inline_system(template) is True

    def test_tools_loop_template_no_merge(self):
        """Hermes-style `for tool in tools` must not raise in the probe."""
        template = (
            "{% for tool in tools %}{{ tool | tojson }}{% endfor %}"
            "{% for m in messages %}{{ m.content }}{% endfor %}"
        )
        assert AnthropicServingMessages._detect_merge_inline_system(template) is False

    def test_non_template_error_defaults_merge(self):
        """A non-TemplateError render failure must not abort startup."""
        template = "{{ undefined_var | tojson }}"
        assert AnthropicServingMessages._detect_merge_inline_system(template) is True

    @pytest.mark.parametrize(
        ("resolved", "expected"),
        [(PERMISSIVE_TEMPLATE, False), (Q35_TEMPLATE, True)],
    )
    def test_probes_resolved_template_without_cli_override(
        self, monkeypatch, resolved, expected
    ):
        """Without --chat-template, probe the tokenizer's template (#58727).

        Merging defeats prefix caching, so it is warned about at startup.
        """
        import vllm.entrypoints.anthropic.serving as serving_mod
        from vllm.renderers.hf import HfRenderer

        mock_logger = MagicMock()
        monkeypatch.setattr(serving_mod, "logger", mock_logger)
        renderer = MagicMock(spec=HfRenderer)
        renderer.tokenizer = MagicMock()
        renderer.resolve_chat_template.return_value = resolved
        online_renderer = SimpleNamespace(renderer=renderer)
        assert (
            AnthropicServingMessages._should_merge_inline_system(online_renderer)
            is expected
        )
        assert mock_logger.warning_once.called is expected

    @pytest.mark.parametrize(
        ("model", "expected"),
        [
            # Renders inline system messages as system turns; merging them
            # would break prefix caching for Claude Code's per-turn reminders.
            ("deepseek-ai/DeepSeek-V4.1-Flash", False),
            # Appends inline system text to the preceding user turn (#46710).
            ("deepseek-ai/DeepSeek-V4-Flash", True),
            # Puts a trailing system message after the generation prompt.
            ("deepseek-ai/DeepSeek-V3.2-Exp", True),
        ],
    )
    def test_probes_non_jinja_renderer(self, model, expected):
        """Encoder-based renderers are probed by rendering, not registered."""
        from vllm.config import ModelConfig, VllmConfig
        from vllm.renderers import renderer_from_config
        from vllm.renderers.online_renderer import OnlineRenderer

        model_config = ModelConfig(model=model)
        online_renderer = OnlineRenderer(
            model_config=model_config,
            renderer=renderer_from_config(VllmConfig(model_config=model_config)),
            request_logger=None,
        )
        assert (
            AnthropicServingMessages._should_merge_inline_system(online_renderer)
            is expected
        )

    def test_non_jinja_probe_uses_server_chat_template(self):
        """Renderers that honor --chat-template (e.g. Cohere) probe with it."""
        config = ChatTemplateConfig(
            chat_template="custom",
            chat_template_content_format="string",
            default_chat_template_kwargs={
                "thinking": False,
                "add_generation_prompt": False,
                "continue_final_message": True,
            },
        )
        renderer = MagicMock(chat_template_config=config)
        renderer.resolve_chat_params = BaseRenderer.resolve_chat_params.__get__(
            renderer
        )
        renderer.render_messages.side_effect = ValueError
        online_renderer = SimpleNamespace(
            renderer=renderer,
            chat_template_config=config,
        )
        AnthropicServingMessages._should_merge_inline_system(online_renderer)
        params = renderer.render_messages.call_args.args[1]
        assert params.chat_template == "custom"
        assert params.chat_template_content_format == "string"
        assert params.chat_template_kwargs == {
            "thinking": False,
            "add_generation_prompt": True,
            "continue_final_message": False,
        }

    def test_non_jinja_merge_warning_omits_chat_template_hint(self, monkeypatch):
        """--chat-template may not apply to non-jinja renderers (e.g. V4)."""
        import vllm.entrypoints.anthropic.serving as serving_mod

        mock_logger = MagicMock()
        monkeypatch.setattr(serving_mod, "logger", mock_logger)
        renderer = MagicMock(chat_template_config=ChatTemplateConfig())
        renderer.resolve_chat_params = BaseRenderer.resolve_chat_params.__get__(
            renderer
        )
        renderer.render_messages.side_effect = ValueError
        online_renderer = SimpleNamespace(
            renderer=renderer,
            chat_template_config=ChatTemplateConfig(
                chat_template=None,
                chat_template_content_format="auto",
                default_chat_template_kwargs={},
            ),
        )
        assert AnthropicServingMessages._should_merge_inline_system(online_renderer)
        assert "--chat-template" not in mock_logger.warning_once.call_args.args[0]


# ======================================================================
# Full (non-streaming) response conversion: messages_full_converter
# ======================================================================


def _make_full_converter():
    obj = MagicMock(spec=AnthropicServingMessages)
    obj.messages_full_converter = (
        AnthropicServingMessages.messages_full_converter.__get__(obj)
    )
    return obj


class TestMessagesFullConverter:
    def test_empty_completion_emits_one_text_block(self):
        """An empty completion still yields exactly one (empty) text block."""
        generator = ChatCompletionResponse(
            id="chatcmpl-empty",
            model="test-model",
            choices=[
                ChatCompletionResponseChoice(
                    index=0,
                    message=ChatMessage(role="assistant", content=None),
                    finish_reason="stop",
                )
            ],
            usage=UsageInfo(prompt_tokens=10, completion_tokens=0, total_tokens=10),
        )

        result = _make_full_converter().messages_full_converter(generator)

        assert len(result.content) == 1
        assert result.content[0].type == "text"
        assert result.content[0].text == ""


class TestZeroTokenPrewarm:
    @pytest.mark.parametrize("stream", [False, True])
    def test_zero_token_request_is_rejected_by_messages_route(self, stream):
        app, handler = TestCacheSalt._make_api_app()

        with TestClient(app, raise_server_exceptions=False) as client:
            response = client.post(
                "/v1/messages",
                json={
                    "model": "test-model",
                    "max_tokens": 0,
                    "messages": [{"role": "user", "content": "Hello"}],
                    "stream": stream,
                },
            )

        assert response.status_code == HTTPStatus.BAD_REQUEST
        message = response.json()["error"]["message"]
        assert "max_tokens=0" in message
        assert "max_tokens=1" in message
        handler.create_messages.assert_not_awaited()

    def test_negative_max_tokens_are_rejected_by_messages_route(self):
        app, handler = TestCacheSalt._make_api_app()

        with TestClient(app, raise_server_exceptions=False) as client:
            response = client.post(
                "/v1/messages",
                json={
                    "model": "test-model",
                    "max_tokens": -1,
                    "messages": [{"role": "user", "content": "Hello"}],
                },
            )

        assert response.status_code == HTTPStatus.BAD_REQUEST
        assert "max_tokens must be positive" in response.json()["error"]["message"]
        handler.create_messages.assert_not_awaited()

    def test_positive_max_tokens_still_reaches_messages_handler(self):
        app, handler = TestCacheSalt._make_api_app()
        handler.create_messages.side_effect = None
        handler.create_messages.return_value = AnthropicMessagesResponse(
            id="msg-positive",
            content=[],
            model="test-model",
            usage={"input_tokens": 1, "output_tokens": 0},
        )

        with TestClient(app) as client:
            response = client.post(
                "/v1/messages",
                json={
                    "model": "test-model",
                    "max_tokens": 1,
                    "messages": [{"role": "user", "content": "Hello"}],
                },
            )

        assert response.status_code == HTTPStatus.OK
        handler.create_messages.assert_awaited_once()


# ======================================================================
# cache_salt pass-through (Issue #46688)
# ======================================================================


class TestCacheSalt:
    def test_cache_salt_passed_through(self):
        """cache_salt on the Anthropic request reaches the converted
        ChatCompletionRequest so prefix-cache isolation works via /v1/messages."""
        request = _make_request(
            [{"role": "user", "content": "Hello"}],
            cache_salt="tenant-abc-secret-salt",
        )
        result = _convert(request)
        assert result.cache_salt == "tenant-abc-secret-salt"

    def test_cache_salt_defaults_to_none(self):
        """Omitting cache_salt leaves it unset (unchanged default behavior)."""
        request = _make_request([{"role": "user", "content": "Hello"}])
        result = _convert(request)
        assert result.cache_salt is None

    @staticmethod
    def _make_api_app():
        app = FastAPI()
        attach_router(app)
        app.state.args = Namespace(log_error_stack=False)
        app.exception_handler(RequestValidationError)(validation_exception_handler)

        handler = MagicMock(spec=AnthropicServingMessages)
        handler.create_messages.side_effect = AssertionError(
            "invalid requests must not reach the serving handler"
        )
        app.state.anthropic_serving_messages = handler
        return app, handler

    def test_cache_salt_openapi_requires_non_empty_string(self):
        app, _ = self._make_api_app()
        field_schema = app.openapi()["components"]["schemas"][
            "AnthropicMessagesRequest"
        ]["properties"]["cache_salt"]
        string_schema = next(
            option for option in field_schema["anyOf"] if option.get("type") == "string"
        )

        assert string_schema["minLength"] == 1

    def test_empty_cache_salt_returns_bad_request(self):
        app, handler = self._make_api_app()
        with TestClient(app, raise_server_exceptions=False) as client:
            response = client.post(
                "/v1/messages",
                json={
                    "model": "test-model",
                    "max_tokens": 1,
                    "messages": [{"role": "user", "content": "Hello"}],
                    "cache_salt": "",
                },
            )

        assert response.status_code == HTTPStatus.BAD_REQUEST
        handler.create_messages.assert_not_awaited()


class TestStopSequenceReason:
    """When generation stops because a configured stop string matched, the
    Anthropic Messages API must report `stop_reason="stop_sequence"` and echo
    the matched string in `stop_sequence`. vLLM surfaces the matched string in
    the OpenAI choice's `stop_reason` field (a str) while `finish_reason`
    stays `"stop"`. A natural EOS (stop_reason None) or a stop token id (int)
    must still map to `end_turn`.
    """

    def test_non_streaming_stop_string_maps_to_stop_sequence(self):
        converter = _make_full_converter()
        response = ChatCompletionResponse(
            id="chatcmpl-test",
            model="test-model",
            choices=[
                ChatCompletionResponseChoice(
                    index=0,
                    message=ChatMessage(role="assistant", content="hello"),
                    finish_reason="stop",
                    stop_reason="</tool>",
                )
            ],
            usage=UsageInfo(prompt_tokens=5, total_tokens=8, completion_tokens=3),
        )

        result = converter.messages_full_converter(response)

        assert result.stop_reason == "stop_sequence"
        assert result.stop_sequence == "</tool>"

    def test_non_streaming_natural_eos_maps_to_end_turn(self):
        converter = _make_full_converter()
        response = ChatCompletionResponse(
            id="chatcmpl-test",
            model="test-model",
            choices=[
                ChatCompletionResponseChoice(
                    index=0,
                    message=ChatMessage(role="assistant", content="hello"),
                    finish_reason="stop",
                    stop_reason=None,
                )
            ],
            usage=UsageInfo(prompt_tokens=5, total_tokens=8, completion_tokens=3),
        )

        result = converter.messages_full_converter(response)

        assert result.stop_reason == "end_turn"
        assert result.stop_sequence is None

    def test_non_streaming_stop_token_id_maps_to_end_turn(self):
        converter = _make_full_converter()
        response = ChatCompletionResponse(
            id="chatcmpl-test",
            model="test-model",
            choices=[
                ChatCompletionResponseChoice(
                    index=0,
                    message=ChatMessage(role="assistant", content="hello"),
                    finish_reason="stop",
                    stop_reason=128009,
                )
            ],
            usage=UsageInfo(prompt_tokens=5, total_tokens=8, completion_tokens=3),
        )

        result = converter.messages_full_converter(response)

        assert result.stop_reason == "end_turn"
        assert result.stop_sequence is None

    @pytest.mark.asyncio
    async def test_streaming_stop_string_maps_to_stop_sequence(self):
        async def chunk_input():
            yield _make_stream_chunk(
                delta=DeltaMessage(content="hi"),
                usage=UsageInfo(prompt_tokens=5, total_tokens=5, completion_tokens=0),
            )
            yield _make_stream_chunk(finish_reason="stop", stop_reason="</tool>")
            yield _make_stream_chunk(
                choices=[],
                usage=UsageInfo(prompt_tokens=5, total_tokens=8, completion_tokens=3),
            )

        converter = _make_stream_converter()
        output = []
        async for event in converter.message_stream_converter(chunk_input()):
            output.append(event)

        events = _parse_sse_events(output)
        msg_deltas = [data for ev_type, data in events if ev_type == "message_delta"]
        assert msg_deltas[0]["delta"]["stop_reason"] == "stop_sequence"
        assert msg_deltas[0]["delta"]["stop_sequence"] == "</tool>"

    @pytest.mark.asyncio
    async def test_streaming_no_stop_string_emits_explicit_null_stop_sequence(self):
        """exclude_unset=True drops stop_sequence unless it is set explicitly."""

        async def chunk_input():
            yield _make_stream_chunk(delta=DeltaMessage(role="assistant"))
            yield _make_stream_chunk(delta=DeltaMessage(content="hi"))
            yield _make_stream_chunk(finish_reason="stop")
            yield _make_stream_chunk(
                choices=[],
                usage=UsageInfo(prompt_tokens=5, total_tokens=8, completion_tokens=3),
            )

        converter = _make_stream_converter()
        output = []
        async for event in converter.message_stream_converter(chunk_input()):
            output.append(event)

        events = _parse_sse_events(output)
        msg_deltas = [data for ev_type, data in events if ev_type == "message_delta"]
        assert len(msg_deltas) == 1
        assert msg_deltas[0]["delta"]["stop_reason"] == "end_turn"
        assert "stop_sequence" in msg_deltas[0]["delta"]
        assert msg_deltas[0]["delta"]["stop_sequence"] is None


class TestToolUseStopReason:
    """A response carrying a tool_use block reports `stop_reason="tool_use"`
    even when the chat layer says `finish_reason="stop"`, as it does for a
    forced (named) tool. A call cut short by max_tokens or a stop string does not.
    """

    @pytest.mark.parametrize(
        ("finish_reason", "stop_reason", "expected"),
        [
            ("stop", None, "tool_use"),
            ("tool_calls", "</x>", "tool_use"),
        ],
    )
    def test_non_streaming(self, finish_reason, stop_reason, expected):
        tool_call = ToolCall(
            function=FunctionCall(name="get_weather", arguments='{"city": "Paris"}')
        )
        response = ChatCompletionResponse(
            id="chatcmpl-test",
            model="test-model",
            choices=[
                ChatCompletionResponseChoice(
                    index=0,
                    message=ChatMessage(role="assistant", tool_calls=[tool_call]),
                    finish_reason=finish_reason,
                    stop_reason=stop_reason,
                )
            ],
            usage=UsageInfo(prompt_tokens=5, total_tokens=8, completion_tokens=3),
        )

        result = _make_full_converter().messages_full_converter(response)

        assert result.content[0].type == "tool_use"
        assert result.stop_reason == expected

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("args", "finish_reason", "stop_reason", "expected"),
        [
            ('{"city": "Paris"}', "stop", None, "tool_use"),
            ('{"city": "Pa', "length", None, "max_tokens"),
            ('{"city": "Paris"}', "tool_calls", "</x>", "tool_use"),
            ('{"city": "Pa', "tool_calls", "</x>", "stop_sequence"),
        ],
    )
    async def test_streaming(self, args, finish_reason, stop_reason, expected):
        async def chunk_input():
            yield _make_stream_chunk(delta=DeltaMessage(role="assistant"))
            yield _make_stream_chunk(
                delta=DeltaMessage(
                    tool_calls=[_tc(id="call_1", name="get_weather", args=args)]
                )
            )
            yield _make_stream_chunk(
                finish_reason=finish_reason, stop_reason=stop_reason
            )
            yield _make_stream_chunk(
                choices=[],
                usage=UsageInfo(prompt_tokens=5, total_tokens=8, completion_tokens=3),
            )

        converter = _make_stream_converter()
        events = _parse_sse_events(
            [e async for e in converter.message_stream_converter(chunk_input())]
        )

        msg_deltas = [data for ev_type, data in events if ev_type == "message_delta"]
        assert msg_deltas[0]["delta"]["stop_reason"] == expected


# ======================================================================
# Client-caused errors are 4xx, not 500 (Issue #52088)
# ======================================================================


class TestClientErrorResponses:
    @staticmethod
    def _make_api_app(handler: MagicMock | None = None):
        app = FastAPI()
        attach_router(app)
        app.state.args = Namespace(log_error_stack=False)
        app.exception_handler(RequestValidationError)(validation_exception_handler)
        app.state.anthropic_serving_messages = handler
        return app

    @staticmethod
    def _request_body() -> dict:
        return {
            "model": "test-model",
            "max_tokens": 1,
            "messages": [{"role": "user", "content": "Hello"}],
        }

    @staticmethod
    def _conversion_error() -> ValidationError:
        """A real pydantic ValidationError like the one ChatCompletionRequest
        construction raises when Anthropic input violates the OpenAI schema."""

        class _StubRequest(BaseModel):
            stop: Annotated[list[str], Field(max_length=4)] | None = None

        with pytest.raises(ValidationError) as exc_info:
            _StubRequest(stop=["a"] * 6)
        return exc_info.value

    @pytest.mark.parametrize("suffix", ["", "/count_tokens", "/render"])
    @pytest.mark.parametrize("nested", [False, True])
    def test_rejects_chat_template_override(self, suffix, nested):
        from vllm.entrypoints.scale_out.render.api_router import router

        app = self._make_api_app()
        app.include_router(router)
        body = self._request_body()
        if suffix == "/count_tokens":
            del body["max_tokens"]
        override = {"chat_template": "{{ messages }}"}
        body.update({"chat_template_kwargs": override} if nested else override)
        with TestClient(app) as client:
            response = client.post(f"/v1/messages{suffix}", json=body)

        assert response.status_code == HTTPStatus.BAD_REQUEST
        assert "chat_template" in response.json()["error"]["message"]

    def test_validation_error_returns_bad_request(self):
        """A pydantic ValidationError during Anthropic->OpenAI conversion is
        surfaced as a 400 invalid_request_error, not a 500."""
        handler = MagicMock(spec=AnthropicServingMessages)
        handler.create_messages.side_effect = self._conversion_error()

        app = self._make_api_app(handler)
        with TestClient(app, raise_server_exceptions=False) as client:
            response = client.post("/v1/messages", json=self._request_body())

        assert response.status_code == HTTPStatus.BAD_REQUEST
        body = response.json()
        assert body["type"] == "error"
        assert body["error"]["type"] == "invalid_request_error"
        assert "at most 4 items" in body["error"]["message"]

    def test_vllm_client_error_returns_bad_request(self):
        """VLLMClientError raised by the serving layer maps to 400."""
        handler = MagicMock(spec=AnthropicServingMessages)
        handler.create_messages.side_effect = VLLMValidationError(
            "Invalid value for stop", parameter="stop"
        )

        app = self._make_api_app(handler)
        with TestClient(app, raise_server_exceptions=False) as client:
            response = client.post("/v1/messages", json=self._request_body())

        assert response.status_code == HTTPStatus.BAD_REQUEST
        assert response.json()["error"]["type"] == "invalid_request_error"

    def test_generic_error_still_returns_internal_server_error(self):
        """Non-client errors keep the existing 500 behaviour."""
        handler = MagicMock(spec=AnthropicServingMessages)
        handler.create_messages.side_effect = RuntimeError("boom")

        app = self._make_api_app(handler)
        with TestClient(app, raise_server_exceptions=False) as client:
            response = client.post("/v1/messages", json=self._request_body())

        assert response.status_code == HTTPStatus.INTERNAL_SERVER_ERROR
        assert response.json()["error"]["type"] == "api_error"

    def test_count_tokens_validation_error_returns_bad_request(self):
        """The count_tokens route maps conversion errors to 400 as well."""
        handler = MagicMock(spec=AnthropicServingMessages)
        handler.count_tokens.side_effect = self._conversion_error()

        app = self._make_api_app(handler)
        with TestClient(app, raise_server_exceptions=False) as client:
            response = client.post(
                "/v1/messages/count_tokens", json=self._request_body()
            )

        assert response.status_code == HTTPStatus.BAD_REQUEST
        assert response.json()["error"]["type"] == "invalid_request_error"


# ======================================================================
# tool definitions
# ======================================================================


class TestToolDefinitions:
    @pytest.mark.parametrize(
        "tool",
        [
            {"type": "web_search_20250305", "name": "web_search", "max_uses": 8},
            {"type": "bash_20250124", "name": "bash"},
        ],
    )
    def test_anthropic_defined_tool_is_rejected_by_type(self, tool):
        with pytest.raises(ValidationError) as exc_info:
            _make_request([{"role": "user", "content": "Hi"}], tools=[tool])

        errors = exc_info.value.errors()
        assert len(errors) == 1
        assert f"{tool['type']!r} is not supported" in errors[0]["msg"]

    @pytest.mark.parametrize("extra", [{}, {"type": "custom"}])
    def test_custom_tool_is_accepted(self, extra):
        request = _make_request(
            [{"role": "user", "content": "Hi"}],
            tools=[{"name": "get_weather", "input_schema": {}, **extra}],
        )
        assert request.tools is not None
        assert request.tools[0].input_schema == {"type": "object"}

    def test_custom_tool_still_requires_input_schema(self):
        with pytest.raises(ValidationError, match="input_schema"):
            _make_request(
                [{"role": "user", "content": "Hi"}],
                tools=[{"type": "custom", "name": "get_weather"}],
            )


# ======================================================================
# thinking configuration pass-through
# ======================================================================


class TestThinkingConfig:
    def test_absent_thinking_leaves_reasoning_untouched(self):
        """Requests without `thinking` must convert exactly as before."""
        request = _make_request([{"role": "user", "content": "Hello"}])

        result = _convert(request)
        assert result.reasoning_effort is None
        assert result.thinking_token_budget is None
        assert result.include_reasoning is True

    def test_disabled_clears_reasoning_effort(self):
        """`disabled` maps to reasoning_effort="none", which is what clears
        enable_thinking for templates that honor it."""
        request = _make_request(
            [{"role": "user", "content": "Hello"}],
            thinking={"type": "disabled"},
        )

        result = _convert(request)
        assert result.reasoning_effort == "none"

    def test_disabled_overrides_output_config_effort(self):
        """`thinking` is applied after output_config so an explicit opt-out wins
        over an inherited effort ceiling."""
        request = _make_request(
            [{"role": "user", "content": "Hello"}],
            output_config={"effort": "high"},
            thinking={"type": "disabled"},
        )

        result = _convert(request)
        assert result.reasoning_effort == "none"

    def test_enabled_sets_thinking_token_budget(self):
        request = AnthropicMessagesRequest(
            model="test-model",
            max_tokens=4096,
            messages=[{"role": "user", "content": "Hello"}],
            thinking={"type": "enabled", "budget_tokens": 2048},
        )

        result = _convert(request)
        assert result.thinking_token_budget == 2048
        assert result.reasoning_effort is None

    @pytest.mark.parametrize(
        "thinking",
        [
            pytest.param({"budget_tokens": 2048}, id="missing-type"),
            pytest.param({"type": "enabled"}, id="enabled-missing-budget"),
            pytest.param(
                {"type": "enabled", "budget_tokens": 1023}, id="budget-below-1024"
            ),
            pytest.param(
                {"type": "enabled", "budget_tokens": 4096}, id="budget-not-below-max"
            ),
            pytest.param({"type": "adaptive", "display": "full"}, id="bad-display"),
        ],
    )
    def test_rejects_invalid_thinking(self, thinking):
        """Mirror the Anthropic API's BetaThinkingConfigParam constraints."""
        with pytest.raises(ValidationError):
            AnthropicMessagesRequest(
                model="test-model",
                max_tokens=4096,
                messages=[{"role": "user", "content": "Hello"}],
                thinking=thinking,
            )

    def test_pd_prefill_leg_skips_budget_check(self):
        """P/D sidecars resend the request to the prefill node with
        max_tokens=1; the budget is enforced on the decode leg instead."""
        thinking = {"type": "enabled", "budget_tokens": 1024}
        request = AnthropicMessagesRequest(
            model="test-model",
            max_tokens=1,
            messages=[{"role": "user", "content": "Hello"}],
            thinking=thinking,
            kv_transfer_params={"do_remote_decode": True},
        )

        assert _convert(request).thinking_token_budget == 1024
        with pytest.raises(ValidationError):
            AnthropicMessagesRequest(
                model="test-model",
                max_tokens=1,
                messages=[{"role": "user", "content": "Hello"}],
                thinking=thinking,
                kv_transfer_params={"do_remote_decode": False},
            )

    def test_adaptive_pins_nothing_and_keeps_effort_ceiling(self):
        """`adaptive` lets the model choose depth, so only the ceiling from
        output_config.effort should survive."""
        request = _make_request(
            [{"role": "user", "content": "Hello"}],
            output_config={"effort": "low"},
            thinking={"type": "adaptive"},
        )

        result = _convert(request)
        assert result.reasoning_effort == "low"
        assert result.thinking_token_budget is None

    def test_between_tools_disables_upfront_thinking(self):
        """`between_tools` disables upfront thinking even with an effort cap."""
        request = _make_request(
            [{"role": "user", "content": "Hello"}],
            output_config={"effort": "low"},
            thinking={"type": "between_tools"},
        )

        result = _convert(request, disabled_thinking_effort="none")
        assert result.reasoning_effort == "none"
        assert result.thinking_token_budget is None
        assert result.include_reasoning is True

    def test_between_tools_uses_disabled_effort_fallback(self):
        """Models that cannot honor `none` use the configured fallback effort."""
        request = _make_request(
            [{"role": "user", "content": "Hello"}],
            thinking={"type": "between_tools"},
        )

        result = _convert(request, disabled_thinking_effort="low")
        assert result.reasoning_effort == "low"
        assert result.thinking_token_budget is None

    def test_disabled_uses_configured_effort(self):
        """Models that always think (GLM-5.3) or reject "none" (Harmony) are
        served with a low effort instead."""
        request = _make_request(
            [{"role": "user", "content": "Hello"}],
            thinking={"type": "disabled"},
        )

        result = _convert(request, disabled_thinking_effort="low")
        assert result.reasoning_effort == "low"

    @pytest.mark.parametrize("display", ["omitted", "summarized", "updates"])
    def test_display_keeps_reasoning_included(self, display):
        """Suppressing reasoning would mark it ended for structured outputs and
        drop it from multi-turn history, so `display` is ignored."""
        request = _make_request(
            [{"role": "user", "content": "Hello"}],
            thinking={"type": "adaptive", "display": display},
        )

        result = _convert(request)
        assert result.include_reasoning is True

    def test_claude_code_payload(self):
        """The combination Claude Code sends on every request: an effort ceiling
        plus adaptive thinking with reasoning display omitted."""
        request = _make_request(
            [{"role": "user", "content": "Hello"}],
            output_config={"effort": "high"},
            thinking={"type": "adaptive", "display": "omitted"},
        )

        result = _convert(request)
        assert result.reasoning_effort == "high"
        assert result.include_reasoning is True
        assert result.thinking_token_budget is None

    @pytest.mark.parametrize(
        "config",
        [
            pytest.param({"output_config": {"effort": "low"}}, id="effort"),
            pytest.param({"thinking": {"type": "disabled"}}, id="disabled"),
            pytest.param(
                {"thinking": {"type": "enabled", "budget_tokens": 2048}},
                id="enabled",
            ),
            pytest.param(
                {"thinking": {"type": "between_tools"}},
                id="between_tools",
            ),
        ],
    )
    def test_count_tokens_matches_messages(self, config):
        """Effort and thinking change the rendered prompt, so count_tokens must
        apply them the same way /v1/messages does."""
        messages = [{"role": "user", "content": "Hello"}]
        expected = _convert(
            AnthropicMessagesRequest(
                model="test-model", max_tokens=4096, messages=messages, **config
            )
        )
        result = _convert(
            AnthropicCountTokensRequest(model="test-model", messages=messages, **config)
        )
        assert result.reasoning_effort == expected.reasoning_effort
        assert result.thinking_token_budget == expected.thinking_token_budget

    def test_between_tools_tool_round_trip_keeps_history_and_settings(self):
        """Echoed thinking + tool_use and the tool_result must survive conversion
        while between_tools disables upfront thinking."""
        request = _make_request(
            [
                {"role": "user", "content": "What is the weather in Paris?"},
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "thinking",
                            "thinking": "I should call get_weather.",
                            "signature": "sig_1",
                        },
                        {
                            "type": "tool_use",
                            "id": "call_1",
                            "name": "get_weather",
                            "input": {"city": "Paris"},
                        },
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "call_1",
                            "content": "18C and cloudy",
                        }
                    ],
                },
            ],
            output_config={"effort": "low"},
            thinking={"type": "between_tools"},
            tools=[
                {
                    "name": "get_weather",
                    "description": "Get the weather.",
                    "input_schema": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                    },
                }
            ],
        )

        result = _convert(request)

        assert result.reasoning_effort == "none"
        assert result.thinking_token_budget is None
        asst = [m for m in result.messages if m.get("role") == "assistant"]
        assert len(asst) == 1
        assert asst[0].get("reasoning") == "I should call get_weather."
        tool_calls = asst[0].get("tool_calls")
        assert isinstance(tool_calls, list)
        assert tool_calls[0]["function"]["name"] == "get_weather"
        tool_msgs = [m for m in result.messages if m.get("role") == "tool"]
        assert tool_msgs and "18C and cloudy" in tool_msgs[0]["content"]

    def test_between_tools_streaming_matches_non_streaming_settings(self):
        """Streaming preserves the disabled-thinking mapping."""
        messages = [{"role": "user", "content": "Hello"}]
        streaming = _convert(
            _make_request(
                messages,
                output_config={"effort": "high"},
                thinking={"type": "between_tools"},
                stream=True,
            )
        )
        non_streaming = _convert(
            _make_request(
                messages,
                output_config={"effort": "high"},
                thinking={"type": "between_tools"},
            )
        )

        assert streaming.stream is True
        assert streaming.reasoning_effort == non_streaming.reasoning_effort == "none"
        assert streaming.thinking_token_budget is None
        assert non_streaming.thinking_token_budget is None


class TestBetweenToolsEntryPoint:
    """`thinking.type=between_tools` must be accepted by the native Messages
    routes instead of failing the request model's union with 400."""

    @staticmethod
    def _response() -> AnthropicMessagesResponse:
        return AnthropicMessagesResponse(
            id="msg_between_tools",
            content=[AnthropicContentBlock(type="text", text="ok")],
            model="test-model",
            stop_reason="end_turn",
            usage=AnthropicUsage(input_tokens=5, output_tokens=1),
        )

    def test_messages_accepts_between_tools(self):
        handler = MagicMock(spec=AnthropicServingMessages)

        async def create_messages(request, raw_request):
            converted = _convert(request)
            assert converted.reasoning_effort == "none"
            return self._response()

        handler.create_messages.side_effect = create_messages

        app = TestClientErrorResponses._make_api_app(handler)
        with TestClient(app, raise_server_exceptions=False) as client:
            response = client.post(
                "/v1/messages",
                json={
                    "model": "test-model",
                    "max_tokens": 256,
                    "messages": [{"role": "user", "content": "Reply with ok."}],
                    "output_config": {"effort": "high"},
                    "thinking": {"type": "between_tools"},
                },
            )

        assert response.status_code == HTTPStatus.OK, response.text
        handler.create_messages.assert_awaited_once()
        sent = handler.create_messages.await_args.args[0]
        assert sent.thinking.type == "between_tools"

    def test_count_tokens_accepts_between_tools(self):
        handler = MagicMock(spec=AnthropicServingMessages)
        handler.count_tokens.return_value = AnthropicCountTokensResponse(input_tokens=5)

        app = TestClientErrorResponses._make_api_app(handler)
        with TestClient(app, raise_server_exceptions=False) as client:
            response = client.post(
                "/v1/messages/count_tokens",
                json={
                    "model": "test-model",
                    "messages": [{"role": "user", "content": "Reply with ok."}],
                    "thinking": {"type": "between_tools"},
                },
            )

        assert response.status_code == HTTPStatus.OK, response.text
        handler.count_tokens.assert_awaited_once()


class TestProbeDisabledThinkingEffort:
    """`auto` falls back to `low` when `none` cannot turn thinking off."""

    @staticmethod
    async def _probe(render):
        renderer = MagicMock()
        renderer.model_config.is_encoder_decoder = False
        renderer.render_chat = AsyncMock(
            side_effect=lambda req: (
                [],
                [{"prompt_token_ids": render(req.reasoning_effort)}],
            )
        )
        resolver = DisabledThinkingEffortResolver(renderer)
        request = _make_request(
            [{"role": "user", "content": "Hello"}], thinking={"type": "disabled"}
        )
        return await resolver.resolve_for(request)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("render", "configured", "expected"),
        [
            pytest.param(lambda effort: [1], "auto", "none", id="template ignores it"),
            pytest.param(lambda effort: [1], "low", "none", id="explicit, ignored"),
            pytest.param(
                lambda effort: [0] if effort == "none" else [1],
                "auto",
                "none",
                id="template honours none",
            ),
            pytest.param(
                lambda effort: [9] if effort in ("none", "max") else [1],
                "auto",
                "low",
                id="none renders as max",
            ),
            pytest.param(
                lambda effort: [0] if effort == "none" else [1],
                "high",
                "high",
                id="explicit, honoured",
            ),
        ],
    )
    async def test_rendered_effort_is_none_unless_the_prompt_differs(
        self, render, configured, expected
    ):
        """The render fingerprint records this value. Two servers that render
        disabled thinking alike must report the same one, whichever effort each
        uses; a frontend without this option always uses `none`."""
        renderer = MagicMock()
        renderer.model_config.is_encoder_decoder = False
        renderer.render_chat = AsyncMock(
            side_effect=lambda req: (
                [],
                [{"prompt_token_ids": render(req.reasoning_effort)}],
            )
        )
        resolver = DisabledThinkingEffortResolver(renderer, configured)

        assert await resolver.rendered_effort() == expected

    @pytest.mark.asyncio
    async def test_rendered_effort_is_none_when_no_prompt_renders(self):
        """A model without a chat template renders no chat prompt, so the
        option cannot change one."""
        renderer = MagicMock()
        renderer.render_chat = AsyncMock(side_effect=ValueError("no chat template"))

        assert (
            await DisabledThinkingEffortResolver(renderer).rendered_effort() == "none"
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("expected_effort", ["low", "none"])
    async def test_resolution_is_cached(self, expected_effort):
        renderer = MagicMock()
        renderer.model_config.is_encoder_decoder = False

        def render(request):
            if expected_effort == "low":
                raise ValueError("unsupported none")
            return [], [{"prompt_token_ids": [int(request.reasoning_effort == "none")]}]

        renderer.render_chat = AsyncMock(side_effect=render)
        resolver = DisabledThinkingEffortResolver(renderer)
        calls = []
        for request_cls, request_kwargs in (
            (AnthropicMessagesRequest, {"max_tokens": 16}),
            (AnthropicCountTokensRequest, {}),
        ):
            request = request_cls(
                model="test",
                messages=[{"role": "user", "content": "Hello"}],
                thinking={"type": "disabled"},
                **request_kwargs,
            )
            assert await resolver.resolve_for(request) == expected_effort
            calls.append(renderer.render_chat.await_count)
        assert calls[0] == calls[1] > 0

    @pytest.mark.asyncio
    async def test_between_tools_uses_disabled_effort_resolution(self):
        renderer = MagicMock()

        def render(request):
            if request.reasoning_effort == "none":
                raise ValueError("unsupported none")
            return [], [{"prompt_token_ids": [1]}]

        renderer.render_chat = AsyncMock(side_effect=render)
        resolver = DisabledThinkingEffortResolver(renderer)
        request = _make_request(
            [{"role": "user", "content": "Hello"}],
            thinking={"type": "between_tools"},
        )

        assert await resolver.resolve_for(request) == "low"
        renderer.render_chat.assert_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("effort", ["none", "low", "medium", "high", "max"])
    async def test_explicit_effort_skips_probe(self, effort):
        renderer = MagicMock()
        renderer.render_chat = AsyncMock()
        resolver = DisabledThinkingEffortResolver(renderer, effort)
        request = _make_request(
            [{"role": "user", "content": "Hello"}], thinking={"type": "disabled"}
        )
        assert await resolver.resolve_for(request) == effort
        renderer.render_chat.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "thinking",
        [None, {"type": "enabled", "budget_tokens": 1024}, {"type": "adaptive"}],
    )
    async def test_other_thinking_modes_skip_probe(self, thinking):
        renderer = MagicMock()
        renderer.render_chat = AsyncMock(side_effect=ValueError("unsupported none"))
        resolver = DisabledThinkingEffortResolver(renderer)
        request = AnthropicMessagesRequest(
            model="test",
            max_tokens=2048,
            messages=[{"role": "user", "content": "Hello"}],
            thinking=thinking,
        )
        assert await resolver.resolve_for(request) == "none"
        renderer.render_chat.assert_not_awaited()
        request = _make_request(
            [{"role": "user", "content": "Hello"}], thinking={"type": "disabled"}
        )
        assert await resolver.resolve_for(request) == "low"
        renderer.render_chat.assert_awaited_once()

    @staticmethod
    def _reject_none(effort):
        """Harmony (gpt-oss) raises on `none`."""
        if effort == "none":
            raise ValueError(f"unsupported {effort=}")
        return [1]

    @staticmethod
    def _none_as_max(effort):
        """GLM-5.3 treats efforts other than low/high as max."""
        return [1, {"low": 0, "high": 1}.get(effort, 2)]

    @pytest.mark.asyncio
    async def test_template_honors_none(self):
        assert await self._probe(lambda effort: [1, int(effort == "none")]) == "none"

    @pytest.mark.asyncio
    async def test_template_ignores_effort(self):
        assert await self._probe(lambda effort: [1]) == "low"

    @pytest.mark.asyncio
    async def test_template_renders_none_as_thinking_effort(self):
        assert await self._probe(self._none_as_max) == "low"

    @pytest.mark.asyncio
    async def test_renderer_rejects_none(self):
        assert await self._probe(self._reject_none) == "low"


class TestMidConversationToolChanges:
    """`tool_addition`/`tool_removal` blocks decide which tools the chat
    template is given, since it has no other way to see them."""

    @staticmethod
    def _convert_tools(*changes: dict) -> dict[str, bool | None]:
        request = _make_request(
            [
                {"role": "user", "content": "Hello"},
                {
                    "role": "system",
                    "content": [{"type": "text", "text": "Tools changed."}, *changes],
                },
            ],
            tools=[
                {"name": "bash", "input_schema": {}},
                {"name": "search", "input_schema": {}, "defer_loading": True},
                {"name": "fetch", "input_schema": {}, "defer_loading": True},
            ],
        )
        result = _convert(request)
        assert result.messages[-1] == {"role": "system", "content": "Tools changed."}
        assert result.tools is not None
        return {t.function.name: t.function.defer_loading for t in result.tools}

    @staticmethod
    def _change(block_type: str, name: str) -> dict:
        return {"type": block_type, "tool": {"type": "tool_reference", "name": name}}

    def test_addition_loads_deferred_tool(self):
        tools = self._convert_tools(self._change("tool_addition", "search"))
        assert tools == {"bash": None, "search": None, "fetch": True}

    def test_removal_withdraws_tool_until_added_again(self):
        removal = self._change("tool_removal", "bash")
        assert "bash" not in self._convert_tools(removal)
        readded = self._convert_tools(removal, self._change("tool_addition", "bash"))
        assert list(readded) == ["bash", "search", "fetch"]

    def test_addition_defines_tool_by_value(self):
        definition = {"name": "db_query", "input_schema": {}}
        tools = self._convert_tools(
            {
                "type": "tool_addition",
                "tool": {"type": "tool_definition", "definition": definition},
            }
        )
        assert list(tools) == ["bash", "search", "fetch", "db_query"]

    def test_unknown_tool_reference_is_rejected(self):
        with pytest.raises(ValueError, match="not declared in tools"):
            self._convert_tools(self._change("tool_addition", "missing"))

    def test_removal_by_value_is_rejected(self):
        definition = {"name": "bash", "input_schema": {}}
        with pytest.raises(ValidationError, match="only accepts a tool_reference"):
            self._convert_tools(
                {
                    "type": "tool_removal",
                    "tool": {"type": "tool_definition", "definition": definition},
                }
            )

    @pytest.mark.parametrize(
        "request_cls", [AnthropicMessagesRequest, AnthropicCountTokensRequest]
    )
    @pytest.mark.parametrize("in_top_level_system", [False, True])
    def test_tool_change_outside_system_message_is_rejected(
        self, request_cls, in_top_level_system
    ):
        change = self._change("tool_addition", "search")
        if in_top_level_system:
            fields = {
                "messages": [{"role": "user", "content": "Hi"}],
                "system": [change],
            }
        else:
            fields = {"messages": [{"role": "user", "content": [change]}]}
        with pytest.raises(
            ValidationError, match='only allowed in messages with role "system"'
        ):
            request_cls(model="test-model", max_tokens=128, **fields)


class TestWatermarking:
    def test_defaults_to_unspecified(self):
        request = _make_request([{"role": "user", "content": "hi"}])

        assert _convert(request).watermarking is None

    def test_forwards_explicit_enable(self):
        request = _make_request([{"role": "user", "content": "hi"}], watermarking=True)

        assert _convert(request).watermarking is True

    def test_forwards_the_opt_out(self):
        request = _make_request([{"role": "user", "content": "hi"}], watermarking=False)

        assert _convert(request).watermarking is False

    @pytest.mark.parametrize("watermarking", [None, True, False])
    def test_reaches_sampling_params(self, watermarking):
        request = _make_request(
            [{"role": "user", "content": "hi"}], watermarking=watermarking
        )

        params = _convert(request).to_sampling_params(16, {})

        assert params.watermarking is watermarking
