# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
from pydantic import ValidationError

from vllm.entrypoints.openai.chat_completion.protocol import (
    BatchChatCompletionRequest,
    ChatCompletionNamedToolChoiceParam,
    ChatCompletionRequest,
)
from vllm.exceptions import VLLMValidationError

OMITTED = object()
NAMED_TOOL_CHOICE = {
    "type": "function",
    "function": {"name": "get_weather"},
}
MISSING_TOOL_CHOICE = {
    "type": "function",
    "function": {"name": "missing_tool"},
}

SAMPLE_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the weather",
        "parameters": {
            "type": "object",
            "properties": {"location": {"type": "string"}},
        },
    },
}


def _request_payload(tools, tool_choice):
    payload = {
        "messages": [{"role": "user", "content": "Hello"}],
        "model": "facebook/opt-125m",
    }
    if tools is not OMITTED:
        payload["tools"] = tools
    if tool_choice is not OMITTED:
        payload["tool_choice"] = tool_choice
    return payload


TOOLS_CASES = [
    ("omitted", OMITTED),
    ("null", None),
    ("empty", []),
    ("provided", [SAMPLE_TOOL]),
]
TOOL_CHOICE_CASES = [
    ("omitted", OMITTED),
    ("null", None),
    ("none", "none"),
    ("auto", "auto"),
    ("required", "required"),
    ("named", NAMED_TOOL_CHOICE),
    ("missing", MISSING_TOOL_CHOICE),
]
EXPECTED: dict[str, dict[str, tuple[bool, str | None] | None]] = {
    "omitted": {
        "omitted": (False, "none"),
        "null": (False, "none"),
        "none": (False, "none"),
        "auto": (False, "none"),
        "required": None,
        "named": None,
        "missing": None,
    },
    "null": {
        "omitted": (False, "none"),
        "null": (False, "none"),
        "none": (False, "none"),
        "auto": (False, "none"),
        "required": None,
        "named": None,
        "missing": None,
    },
    "empty": {
        "omitted": (False, "none"),
        "null": (False, "none"),
        "none": (False, "none"),
        "auto": (False, "none"),
        "required": None,
        "named": None,
        "missing": None,
    },
    "provided": {
        "omitted": (True, "auto"),
        "null": (True, "auto"),
        "none": (True, "none"),
        "auto": (True, "auto"),
        "required": (True, "required"),
        "named": (True, "named"),
        "missing": None,
    },
}


@pytest.mark.parametrize("tools_name,tools", TOOLS_CASES)
@pytest.mark.parametrize("tool_choice_name,tool_choice", TOOL_CHOICE_CASES)
def test_chat_completion_request_tool_choice_matrix(
    tools_name, tools, tool_choice_name, tool_choice
):
    """Validate tool_choice defaults and requirements for every tool state."""
    expected = EXPECTED[tools_name][tool_choice_name]
    payload = _request_payload(tools, tool_choice)
    if expected is None:
        with pytest.raises(VLLMValidationError):
            ChatCompletionRequest.model_validate(payload)
        return

    expected_has_tools, expected_tool_choice = expected
    request = ChatCompletionRequest.model_validate(payload)
    assert (request.tools is not None) is expected_has_tools
    if expected_has_tools:
        assert len(request.tools) == 1

    if expected_tool_choice == "named":
        assert isinstance(request.tool_choice, ChatCompletionNamedToolChoiceParam)
        assert request.tool_choice.function.name == "get_weather"
    else:
        assert request.tool_choice == expected_tool_choice


def test_reasoning_content_normalized_to_reasoning():
    request = ChatCompletionRequest.model_validate(
        {
            "messages": [
                {"role": "user", "content": "What is 2+2?"},
                {
                    "role": "assistant",
                    "content": "4",
                    "reasoning_content": "2+2 equals 4",
                },
                {"role": "user", "content": "Are you sure?"},
            ],
            "model": "facebook/opt-125m",
        }
    )
    assistant_msg = request.messages[1]
    assert assistant_msg.get("reasoning") == "2+2 equals 4"
    assert "reasoning_content" not in assistant_msg


def test_reasoning_takes_precedence_over_reasoning_content():
    request = ChatCompletionRequest.model_validate(
        {
            "messages": [
                {"role": "user", "content": "What is 2+2?"},
                {
                    "role": "assistant",
                    "content": "4",
                    "reasoning": "from reasoning field",
                    "reasoning_content": "from reasoning_content field",
                },
            ],
            "model": "facebook/opt-125m",
        }
    )
    assistant_msg = request.messages[1]
    assert assistant_msg.get("reasoning") == "from reasoning field"
    assert "reasoning_content" not in assistant_msg


def test_no_reasoning_fields_unchanged():
    request = ChatCompletionRequest.model_validate(
        {
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi"},
            ],
            "model": "facebook/opt-125m",
        }
    )
    assistant_msg = request.messages[1]
    assert assistant_msg.get("reasoning") is None
    assert "reasoning_content" not in assistant_msg


def test_structured_outputs_with_named_tool_choice_rejected():
    """structured_outputs cannot be combined with a named tool_choice."""
    with pytest.raises(
        VLLMValidationError,
        match="structured outputs or tools, not both",
    ):
        ChatCompletionRequest.model_validate(
            {
                "messages": [{"role": "user", "content": "Hello"}],
                "model": "facebook/opt-125m",
                "tools": [SAMPLE_TOOL],
                "tool_choice": {
                    "type": "function",
                    "function": {"name": "get_weather"},
                },
                "structured_outputs": {"json": {"type": "object"}},
            }
        )


def test_structured_outputs_with_auto_tool_choice_allowed():
    """structured_outputs with tool_choice 'auto' should be allowed."""
    request = ChatCompletionRequest.model_validate(
        {
            "messages": [{"role": "user", "content": "Hello"}],
            "model": "facebook/opt-125m",
            "tools": [SAMPLE_TOOL],
            "tool_choice": "auto",
            "structured_outputs": {"json": {"type": "object"}},
        }
    )
    assert request.tool_choice == "auto"


def test_multiple_structured_outputs_rejected():
    """Only one kind of structured output constraint is allowed."""
    with pytest.raises(
        VLLMValidationError,
        match="You can only use one kind of constraints",
    ):
        ChatCompletionRequest.model_validate(
            {
                "messages": [{"role": "user", "content": "Hello"}],
                "model": "facebook/opt-125m",
                "structured_outputs": {
                    "json": {"type": "object"},
                    "regex": ".*",
                },
            }
        )


SAMPLE_TOOL_CALL = {
    "id": "call_1",
    "type": "function",
    "function": {"name": "get_weather", "arguments": "{}"},
}


def test_generator_tool_calls_are_materialized():
    """One-shot tool_calls generators must be consumed into a list."""

    def tool_calls():
        yield SAMPLE_TOOL_CALL

    request = ChatCompletionRequest.model_validate(
        {
            "messages": [
                {"role": "user", "content": "weather?"},
                {"role": "assistant", "content": None, "tool_calls": tool_calls()},
            ],
            "model": "facebook/opt-125m",
        }
    )
    assistant_msg = request.messages[1]
    assert isinstance(assistant_msg["tool_calls"], list)
    assert assistant_msg["tool_calls"][0]["id"] == "call_1"
    assert assistant_msg["tool_calls"][0]["function"]["name"] == "get_weather"


def test_tuple_tool_calls_are_materialized():
    request = ChatCompletionRequest.model_validate(
        {
            "messages": [
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": (SAMPLE_TOOL_CALL,),
                }
            ],
            "model": "facebook/opt-125m",
        }
    )
    assert isinstance(request.messages[0]["tool_calls"], list)
    assert request.messages[0]["tool_calls"][0]["id"] == "call_1"


@pytest.mark.parametrize("tool_calls", [1, True, 1.5, object()])
def test_non_iterable_tool_calls_are_validation_errors(tool_calls):
    """Non-iterable tool_calls must be HTTP 400, not an uncaught TypeError."""
    with pytest.raises(ValidationError):
        ChatCompletionRequest.model_validate(
            {
                "messages": [
                    {
                        "role": "assistant",
                        "content": "hi",
                        "tool_calls": tool_calls,
                    }
                ],
                "model": "facebook/opt-125m",
            }
        )


@pytest.mark.parametrize(
    "field_name",
    [
        "max_tokens",
        "max_completion_tokens",
        "min_tokens",
        "n",
        "seed",
        "top_k",
        "truncate_prompt_tokens",
        "priority",
        "routed_experts_prompt_start",
        "stream_interval",
    ],
)
@pytest.mark.parametrize("value", [True, False])
def test_chat_completion_request_rejects_boolean_integer_fields(field_name, value):
    """JSON/Python booleans must not be coerced to 0/1 for integer fields."""
    with pytest.raises(VLLMValidationError, match=f"`{field_name}` must be an integer"):
        ChatCompletionRequest.model_validate(
            {
                "model": "facebook/opt-125m",
                "messages": [{"role": "user", "content": "Hello"}],
                field_name: value,
            }
        )


def test_chat_completion_request_rejects_boolean_max_completion_tokens_in_json():
    """model_validate_json must reject JSON boolean false for max_completion_tokens."""
    with pytest.raises(
        VLLMValidationError, match="`max_completion_tokens` must be an integer"
    ):
        ChatCompletionRequest.model_validate_json(
            '{"model": "facebook/opt-125m", '
            '"messages": [{"role": "user", "content": "Hello"}], '
            '"max_completion_tokens": false}'
        )


@pytest.mark.parametrize(
    "field_name",
    [
        "top_logprobs",
        "max_tokens",
        "max_completion_tokens",
        "n",
        "seed",
        "best_of",
        "top_k",
        "priority",
    ],
)
@pytest.mark.parametrize("value", [True, False])
def test_batch_chat_completion_request_rejects_boolean_integer_fields(
    field_name, value
):
    """BatchChatCompletionRequest must reject boolean inputs on integer fields."""
    with pytest.raises(VLLMValidationError, match=f"`{field_name}` must be an integer"):
        BatchChatCompletionRequest.model_validate(
            {
                "model": "facebook/opt-125m",
                "messages": [[{"role": "user", "content": "Hello"}]],
                field_name: value,
            }
        )


def test_chat_and_batch_requests_accept_valid_integer_fields():
    """Valid integers remain accepted for chat and batch completion requests."""
    chat_req = ChatCompletionRequest.model_validate(
        {
            "model": "facebook/opt-125m",
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 16,
            "max_completion_tokens": 32,
            "min_tokens": 1,
            "n": 2,
            "seed": 42,
            "top_k": 50,
            "truncate_prompt_tokens": 128,
            "priority": 0,
            "routed_experts_prompt_start": 0,
            "stream_interval": 2,
        }
    )
    assert chat_req.max_tokens == 16
    assert chat_req.max_completion_tokens == 32
    assert chat_req.stream_interval == 2

    batch_req = BatchChatCompletionRequest.model_validate(
        {
            "model": "facebook/opt-125m",
            "messages": [[{"role": "user", "content": "Hello"}]],
            "max_tokens": 16,
            "max_completion_tokens": 32,
            "n": 1,
            "seed": 42,
            "best_of": 1,
            "top_k": 50,
            "priority": 0,
        }
    )
    assert batch_req.max_tokens == 16
    assert batch_req.max_completion_tokens == 32
    assert batch_req.n == 1
