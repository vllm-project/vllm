# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Raw tool-call arguments must reach the K3 encoder untouched.

The K3 checkpoint's encoder parses `arguments` itself: it keeps number
literals and spacing (`1e2`, `1.50`, `{ "unit" : "c" }`) and renders a
non-object (a truncated JSON string, `" "` or `"[1,2]"`) as a raw block.
Generic parsing json-decodes `arguments` into a dict and replaces anything
that is not a JSON object with `{}`, so the K3 renderer opts out via
`parse_tool_call_arguments=False`. The default path is unchanged.
"""

from typing import Any

import pytest
from transformers import LlamaConfig

from vllm.config import ModelConfig
from vllm.renderers.chat_utils import parse_chat_messages
from vllm.renderers.chat_utils.types import ConversationMessage


@pytest.fixture
def model_config(tmp_path):
    """A text-only ModelConfig, the shape parse_chat_messages needs."""
    LlamaConfig().save_pretrained(tmp_path)
    return ModelConfig(model=str(tmp_path))


def _history(arguments: str) -> list[dict]:
    return [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "f", "arguments": arguments},
                }
            ],
        },
    ]


def _assistant_arguments(conversation: list[ConversationMessage]) -> Any:
    """The arguments of the assistant message's first tool call."""
    tool_calls = conversation[1]["tool_calls"]
    assert tool_calls is not None
    return tool_calls[0]["function"]["arguments"]


def test_raw_arguments_kept_when_asked(model_config):
    """With parse_tool_call_arguments=False the argument string is untampered."""
    for raw in ['{"a": 1e2, "b": 1.50}', " ", "[1,2]", '{"location":"x"']:
        conversation, _, _ = parse_chat_messages(
            _history(raw), model_config, "openai", parse_tool_call_arguments=False
        )
        assert _assistant_arguments(conversation) == raw


def test_arguments_still_parsed_by_default(model_config):
    """The default path keeps coercing arguments to dicts for other renderers."""
    conversation, _, _ = parse_chat_messages(
        _history('{"a": 1}'), model_config, "openai"
    )
    assert _assistant_arguments(conversation) == {"a": 1}
    conversation, _, _ = parse_chat_messages(_history("[1,2]"), model_config, "openai")
    assert _assistant_arguments(conversation) == {}
