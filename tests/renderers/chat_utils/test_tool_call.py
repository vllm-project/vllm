# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import warnings
from types import SimpleNamespace
from typing import Any, cast

import pytest

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.renderers.chat_utils import ConversationMessage
from vllm.renderers.chat_utils.chat_message import (
    _postprocess_messages,
    parse_chat_messages,
)


def _assistant_tool_call(arguments, name="write"):
    return [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_0",
                    "type": "function",
                    "function": {"name": name, "arguments": arguments},
                }
            ],
        }
    ]


def _assistant_tool_calls(calls):
    return [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": calls,
        }
    ]


def test_tool_call_arguments_dict_passthrough(caplog):
    messages = _assistant_tool_call({"a": 1})
    _postprocess_messages(messages)
    args = messages[0]["tool_calls"][0]["function"]["arguments"]
    assert args == {"a": 1}
    assert not caplog.records


def test_tool_call_arguments_valid_object_string(caplog):
    messages = _assistant_tool_call('{"a": 1}')
    _postprocess_messages(messages)
    args = messages[0]["tool_calls"][0]["function"]["arguments"]
    assert args == {"a": 1}
    assert not caplog.records


def test_tool_call_arguments_malformed_json_small(caplog):
    bad = '{"cmd": "mkdir -p /tmp/mmadtest && cat > /tmp/mmadtest'
    messages = _assistant_tool_call(bad, name="exec")
    _postprocess_messages(messages)
    args = messages[0]["tool_calls"][0]["function"]["arguments"]
    assert args == {}

    assert len(caplog.records) == 1
    assert "coercing to an empty object" in caplog.records[0].message


def test_tool_call_arguments_malformed_json_large(caplog):
    bad = '{"filepath": "src/main.py", "contents": "' + ("x" * 18000)
    messages = _assistant_tool_call(bad, name="write")
    _postprocess_messages(messages)
    args = messages[0]["tool_calls"][0]["function"]["arguments"]
    assert args == {}

    assert len(caplog.records) == 1
    assert "coercing to an empty object" in caplog.records[0].message
    assert f"{len(bad)} chars" in caplog.records[0].message


@pytest.mark.parametrize("non_obj", ["[]", "42", "true", '"hello"', "null"])
def test_tool_call_arguments_valid_json_non_object(caplog, non_obj):
    messages = _assistant_tool_call(non_obj, name="bad_tool")
    _postprocess_messages(messages)
    args = messages[0]["tool_calls"][0]["function"]["arguments"]
    assert args == {}

    if non_obj == "null":
        # null parses to None, so no warning is emitted according to requirements
        assert not caplog.records
    else:
        assert len(caplog.records) == 1
        assert "not a JSON object" in caplog.records[0].message


@pytest.mark.parametrize("missing", [None, ""])
def test_tool_call_arguments_missing_or_empty(caplog, missing):
    messages = _assistant_tool_call(missing)
    if missing is None:
        del messages[0]["tool_calls"][0]["function"]["arguments"]
    _postprocess_messages(messages)
    args = messages[0]["tool_calls"][0]["function"]["arguments"]
    assert args == {}
    assert not caplog.records


def test_tool_call_arguments_multiple_independent(caplog):
    calls = [
        {
            "id": "call_0",
            "type": "function",
            "function": {"name": "good", "arguments": '{"a": 1}'},
        },
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "bad", "arguments": '{"cmd": "'},
        },
    ]
    messages = _assistant_tool_calls(calls)
    _postprocess_messages(messages)

    tool_calls = messages[0]["tool_calls"]
    assert tool_calls[0]["function"]["arguments"] == {"a": 1}
    assert tool_calls[1]["function"]["arguments"] == {}

    assert len(caplog.records) == 1
    assert "coercing to an empty object" in caplog.records[0].message


def test_postprocess_messages_null_arguments_string():
    """arguments="null" must not reach the chat template as Python None.

    json.loads("null") returns None, which causes Jinja2 templates that call
    tc.arguments.items() to raise 'None' has no attribute 'items'.
    The function should coerce it to {} instead.
    """
    messages: list[ConversationMessage] = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_current_time", "arguments": "null"},
                }
            ],
        }
    ]
    _postprocess_messages(messages)
    tool_calls = messages[0]["tool_calls"]
    assert tool_calls is not None
    assert tool_calls[0]["function"]["arguments"] == {}


@pytest.mark.parametrize("container_type", [list, tuple, iter])
def test_parse_chat_messages_does_not_mutate_caller_tool_calls(container_type):
    raw_calls = [
        {
            "id": "call_0",
            "type": "function",
            "function": {"name": "good", "arguments": '{"a": 1}'},
        },
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "bad", "arguments": '{"cmd": "'},
        },
        {
            "id": "call_2",
            "type": "function",
            "function": {"name": "arr", "arguments": "[1, 2]"},
        },
    ]
    messages: list[Any] = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": container_type(raw_calls),
        }
    ]
    model_config = cast(Any, SimpleNamespace(multimodal_config=None))

    conversation, _, _ = parse_chat_messages(
        messages,
        model_config,
        content_format="string",
    )

    caller_args = [call["function"]["arguments"] for call in raw_calls]
    assert caller_args == ['{"a": 1}', '{"cmd": "', "[1, 2]"]
    assert all(isinstance(arg, str) for arg in caller_args)

    conv_tool_calls = conversation[0]["tool_calls"]
    assert isinstance(conv_tool_calls, list)
    assert [call["function"]["arguments"] for call in conv_tool_calls] == [
        {"a": 1},
        {},
        {},
    ]


def test_parse_chat_messages_keeps_chat_request_model_dump_warning_free():
    req = ChatCompletionRequest(
        model="test",
        messages=[
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_0",
                        "type": "function",
                        "function": {"name": "f", "arguments": '{"a": 1}'},
                    }
                ],
            }
        ],
    )
    model_config = cast(Any, SimpleNamespace(multimodal_config=None))

    parse_chat_messages(req.messages, model_config, content_format="string")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        req.model_dump_json(exclude_unset=True)

    pydantic_warnings = [
        w
        for w in caught
        if "Pydantic serializer warnings" in str(w.message)
        or "PydanticSerializationUnexpectedValue" in str(w.message)
    ]
    assert pydantic_warnings == []
