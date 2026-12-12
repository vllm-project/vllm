# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from unittest.mock import patch

import pytest
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from openai.types.responses import (
    CustomTool,
    FunctionTool,
    NamespaceTool,
    ResponseCustomToolCall,
    ResponseToolSearchCall,
    ToolSearchTool,
)
from openai.types.responses.response_function_tool_call import ResponseFunctionToolCall
from openai.types.responses.response_function_tool_call_output_item import (
    ResponseFunctionToolCallOutputItem,
)
from openai.types.responses.response_output_message import ResponseOutputMessage
from openai.types.responses.response_output_text import ResponseOutputText
from openai.types.responses.response_reasoning_item import (
    Content,
    ResponseReasoningItem,
    Summary,
)

from vllm.entrypoints.generate.base.protocol import FunctionCall
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.entrypoints.openai.responses.utils import (
    _construct_message_from_response_item,
    build_response_output_items,
    construct_chat_messages_with_tool_call,
    construct_input_messages,
    construct_tool_dicts,
    decode_custom_tool_input,
    decode_custom_tool_input_prefix,
    should_continue_final_message,
)
from vllm.exceptions import VLLMValidationError
from vllm.tool_parsers.utils import custom_tool_parameters

pytestmark = pytest.mark.skip_global_cleanup


def _single_chat_message(item):
    message = _construct_message_from_response_item(item)
    assert message is not None
    return message


def make_output_message(
    text: str,
    *,
    id: str = "msg_1",
    status: str = "completed",
) -> ResponseOutputMessage:
    return ResponseOutputMessage(
        id=id,
        content=[
            ResponseOutputText(
                annotations=[],
                text=text,
                type="output_text",
                logprobs=None,
            )
        ],
        role="assistant",
        status=status,
        type="message",
    )


def make_reasoning_item(
    *,
    content_text: str | None = None,
    summary_text: str | None = None,
    content: list[Content] | None = None,
    summary: list[Summary] | None = None,
    encrypted_content: str | None = None,
    id: str = "reasoning_1",
    status: str | None = None,
) -> ResponseReasoningItem:
    if content is None and content_text is not None:
        content = [Content(text=content_text, type="reasoning_text")]
    if summary is None and summary_text is not None:
        summary = [Summary(text=summary_text, type="summary_text")]

    return ResponseReasoningItem(
        id=id,
        summary=[] if summary is None else summary,
        type="reasoning",
        content=content,
        encrypted_content=encrypted_content,
        status=status,
    )


def make_function_call(
    *,
    call_id: str,
    name: str = "test_function",
    arguments: str = "{}",
    id: str = "tool_id",
    status: str | None = None,
) -> ResponseFunctionToolCall:
    kwargs = {
        "type": "function_call",
        "id": id,
        "call_id": call_id,
        "name": name,
        "arguments": arguments,
    }
    if status is not None:
        kwargs["status"] = status

    return ResponseFunctionToolCall(**kwargs)


def make_function_call_output(
    *,
    call_id: str,
    output: str = "42",
    id: str = "output_1",
    status: str = "completed",
) -> ResponseFunctionToolCallOutputItem:
    return ResponseFunctionToolCallOutputItem(
        id=id,
        type="function_call_output",
        call_id=call_id,
        output=output,
        status=status,
    )


class TestResponsesUtils:
    """Tests for Responses API utils."""

    def test_construct_chat_messages_with_tool_call(self):
        """Test construction of chat messages with tool calls."""
        reasoning_item = ResponseReasoningItem(
            id="lol",
            summary=[],
            type="reasoning",
            content=[
                Content(
                    text="Leroy Jenkins",
                    type="reasoning_text",
                )
            ],
            encrypted_content=None,
            status=None,
        )
        mcp_tool_item = ResponseFunctionToolCall(
            id="mcp_123",
            call_id="call_123",
            type="function_call",
            status="completed",
            name="python",
            arguments='{"code": "123+456"}',
        )
        input_items = [reasoning_item, mcp_tool_item]
        messages = construct_chat_messages_with_tool_call(input_items)

        assert len(messages) == 1
        message = messages[0]
        assert message["role"] == "assistant"
        assert message["reasoning"] == "Leroy Jenkins"
        assert message["tool_calls"] is not None
        assert message["tool_calls"][0]["id"] == "call_123"
        assert message["tool_calls"][0]["function"]["name"] == "python"
        assert (
            message["tool_calls"][0]["function"]["arguments"] == '{"code": "123+456"}'
        )

    def test_construct_chat_messages_preserves_single_item_conversions(self):
        item = ResponseReasoningItem(
            id="lol",
            summary=[],
            type="reasoning",
            content=[
                Content(
                    text="Leroy Jenkins",
                    type="reasoning_text",
                )
            ],
            encrypted_content=None,
            status=None,
        )
        formatted_item = _single_chat_message(item)
        assert formatted_item["role"] == "assistant"
        assert formatted_item["reasoning"] == "Leroy Jenkins"

        item = ResponseReasoningItem(
            id="lol",
            summary=[
                Summary(
                    text='Hmm, the user has just started with a simple "Hello,"',
                    type="summary_text",
                )
            ],
            type="reasoning",
            content=None,
            encrypted_content=None,
            status=None,
        )

        formatted_item = _single_chat_message(item)
        assert formatted_item["role"] == "assistant"
        assert (
            formatted_item["reasoning"]
            == 'Hmm, the user has just started with a simple "Hello,"'
        )

        tool_call_output = ResponseFunctionToolCallOutputItem(
            id="temp_id",
            type="function_call_output",
            call_id="temp",
            output="1234",
            status="completed",
        )
        formatted_item = _single_chat_message(tool_call_output)
        assert formatted_item["role"] == "tool"
        assert formatted_item["content"] == "1234"
        assert formatted_item["tool_call_id"] == "temp"

        formatted_item = _single_chat_message(
            {
                "type": "function_call_output",
                "call_id": "temp_dict",
                "output": "5678",
            }
        )
        assert formatted_item["role"] == "tool"
        assert formatted_item["content"] == "5678"
        assert formatted_item["tool_call_id"] == "temp_dict"

        item = ResponseReasoningItem(
            id="lol",
            summary=[],
            type="reasoning",
            content=None,
            encrypted_content="TOP_SECRET_MESSAGE",
            status=None,
        )
        with pytest.raises(VLLMValidationError) as exc_info:
            construct_chat_messages_with_tool_call([item])
        assert exc_info.value.parameter == "input"

        output_item = ResponseOutputMessage(
            id="msg_bf585bbbe3d500e0",
            content=[
                ResponseOutputText(
                    annotations=[],
                    text="dongyi",
                    type="output_text",
                    logprobs=None,
                )
            ],
            role="assistant",
            status="completed",
            type="message",
        )

        formatted_item = _single_chat_message(output_item)
        assert formatted_item["role"] == "assistant"
        assert formatted_item["content"] == "dongyi"

        # Assistant messages with empty content (e.g. tool-only turns) should
        # not crash; they map to empty string content.
        empty_output_item = ResponseOutputMessage(
            id="msg_empty_content",
            content=[],
            role="assistant",
            status="completed",
            type="message",
        )
        formatted_item = _single_chat_message(empty_output_item)
        assert formatted_item["role"] == "assistant"
        assert formatted_item["content"] == ""

    def test_build_output_items_keeps_empty_reasoning(self):
        """An empty reasoning block ("") is kept as a reasoning item so clients
        can replay it; None still means the model produced no reasoning."""
        items = build_response_output_items(
            reasoning="", content="Hello", tool_calls=None
        )
        assert isinstance(items[0], ResponseReasoningItem)
        assert items[0].content[0].text == ""
        assert isinstance(items[1], ResponseOutputMessage)

        items = build_response_output_items(
            reasoning=None, content="Hello", tool_calls=None
        )
        assert len(items) == 1
        assert isinstance(items[0], ResponseOutputMessage)


class TestCustomTools:
    def test_custom_tools_are_rendered_as_function_shims(self):
        grammar = {"type": "grammar", "syntax": "lark", "definition": 'start: "pwd"'}
        request = ResponsesRequest.model_validate(
            {
                "input": "hi",
                "tools": [
                    {
                        "type": "custom",
                        "name": "emit_command",
                        "description": "Emit a command.",
                    },
                    {
                        "type": "custom",
                        "name": "apply_patch",
                        "description": "Edit files.",
                        "format": grammar,
                        "defer_loading": True,
                    },
                ],
            }
        )

        custom, patched = request.tools
        assert isinstance(custom, CustomTool)
        assert isinstance(patched, CustomTool)
        assert custom.format is None
        assert patched.format is not None
        assert patched.format.type == "grammar"

        tool_dicts = construct_tool_dicts(request.template_tools(), request.tool_choice)
        assert tool_dicts is not None
        emit, patch = (tool["function"] for tool in tool_dicts)
        assert [emit["name"], patch["name"]] == ["emit_command", "apply_patch"]
        assert emit["description"] == "Emit a command."
        assert patch["description"].startswith("Edit files.")
        assert patch["defer_loading"] is True
        assert grammar["definition"] in patch["description"]
        for function in (emit, patch):
            assert function["parameters"] == custom_tool_parameters()

    def test_namespaced_custom_tool_is_rendered_as_function_shim(self):
        grammar = {"type": "grammar", "syntax": "lark", "definition": 'start: "pwd"'}
        request = ResponsesRequest.model_validate(
            {
                "input": [
                    {
                        "type": "additional_tools",
                        "role": "developer",
                        "tools": [
                            {
                                "type": "namespace",
                                "name": "crm",
                                "description": "CRM",
                                "tools": [
                                    {
                                        "type": "custom",
                                        "name": "lookup",
                                        "format": grammar,
                                        "defer_loading": True,
                                    }
                                ],
                            }
                        ],
                    }
                ],
            }
        )

        [namespace] = request.tools
        assert isinstance(namespace, NamespaceTool)

        tool_dicts = construct_tool_dicts(request.template_tools(), request.tool_choice)
        assert tool_dicts is not None
        [lookup] = (tool["function"] for tool in tool_dicts)
        assert lookup["name"] == "crm__lookup"
        assert lookup["parameters"] == custom_tool_parameters()
        assert lookup["defer_loading"] is True
        assert grammar["definition"] in lookup["description"]

    def test_custom_tool_call_output_items(self):
        tools = [
            CustomTool(type="custom", name="emit_command", format={"type": "text"}),
            NamespaceTool(
                type="namespace",
                name="crm",
                description="CRM",
                tools=[CustomTool(type="custom", name="apply_patch")],
            ),
            FunctionTool(
                type="function", name="get_weather", parameters={}, strict=None
            ),
        ]
        custom, namespaced, function = build_response_output_items(
            reasoning=None,
            content=None,
            tool_calls=[
                FunctionCall(
                    id="call_1", name="emit_command", arguments='{"input": "pwd"}'
                ),
                FunctionCall(
                    id="call_2",
                    name="crm__apply_patch",
                    arguments='{"input": "patch"}',
                ),
                FunctionCall(
                    id="call_3", name="get_weather", arguments='{"city": "Paris"}'
                ),
            ],
            tools=tools,
        )
        assert isinstance(custom, ResponseCustomToolCall)
        assert (custom.call_id, custom.name, custom.namespace, custom.input) == (
            "call_1",
            "emit_command",
            None,
            "pwd",
        )
        assert custom.id.startswith("ctc_")
        assert isinstance(namespaced, ResponseCustomToolCall)
        assert (
            namespaced.call_id,
            namespaced.name,
            namespaced.namespace,
            namespaced.input,
        ) == ("call_2", "apply_patch", "crm", "patch")
        assert isinstance(function, ResponseFunctionToolCall)
        assert function.arguments == '{"city": "Paris"}'

    @pytest.mark.parametrize(
        ("namespace", "expected_name"),
        [(None, "emit_command"), ("crm", "crm__emit_command")],
    )
    def test_custom_tool_history_replays_through_function_shim(
        self, namespace, expected_name
    ):
        messages = construct_chat_messages_with_tool_call(
            [
                make_reasoning_item(content_text="Run pwd."),
                ResponseCustomToolCall(
                    type="custom_tool_call",
                    id="ctc_1",
                    call_id="call_exec",
                    name="emit_command",
                    namespace=namespace,
                    input='echo "hi"',
                ),
                {
                    "type": "custom_tool_call_output",
                    "call_id": "call_exec",
                    "output": "hi",
                },
                {"role": "user", "content": "Continue"},
            ]
        )
        assert messages == [
            {
                "role": "assistant",
                "reasoning": "Run pwd.",
                "tool_calls": [
                    {
                        "id": "call_exec",
                        "type": "function",
                        "function": {
                            "name": expected_name,
                            "arguments": '{"input": "echo \\"hi\\""}',
                        },
                    }
                ],
            },
            {"role": "tool", "content": "hi", "tool_call_id": "call_exec"},
            {"role": "user", "content": "Continue"},
        ]

    def test_decode_custom_tool_input(self):
        assert decode_custom_tool_input('{"input": "pwd"}') == "pwd"
        assert decode_custom_tool_input('{"cmd": "pwd"}') == '{"cmd": "pwd"}'
        assert decode_custom_tool_input('{"file": "a.py"}') == '{"file": "a.py"}'
        assert decode_custom_tool_input('{"input": 7}') == '{"input": 7}'
        assert decode_custom_tool_input("pwd") == "pwd"

    def test_decode_custom_tool_input_prefix(self):
        assert decode_custom_tool_input_prefix('{"inp') == ""
        assert decode_custom_tool_input_prefix('{"input": "ls \\"dir') == 'ls "dir'
        assert decode_custom_tool_input_prefix('{"input": "a\\') == "a"
        assert decode_custom_tool_input_prefix('{"input": "\\ud83d') == ""
        assert (
            decode_custom_tool_input_prefix('{"input": "\\ud83d\\ude00!"}')
            == "\U0001f600!"
        )


class TestReasoningItemContentPriority:
    """Tests that content is prioritized over summary for reasoning items."""

    def test_content_preferred_over_summary(self):
        """When both content and summary are present, content should win."""
        item = ResponseReasoningItem(
            id="reasoning_1",
            summary=[
                Summary(
                    text="This is a summary",
                    type="summary_text",
                )
            ],
            type="reasoning",
            content=[
                Content(
                    text="This is the actual content",
                    type="reasoning_text",
                )
            ],
            encrypted_content=None,
            status=None,
        )
        formatted = _single_chat_message(item)
        assert formatted["reasoning"] == "This is the actual content"

    def test_content_only(self):
        """When only content is present (no summary), content is used."""
        item = ResponseReasoningItem(
            id="reasoning_2",
            summary=[],
            type="reasoning",
            content=[
                Content(
                    text="Content without summary",
                    type="reasoning_text",
                )
            ],
            encrypted_content=None,
            status=None,
        )
        formatted = _single_chat_message(item)
        assert formatted["reasoning"] == "Content without summary"

    @patch("vllm.entrypoints.openai.responses.utils.logger")
    def test_summary_fallback_when_no_content(self, mock_logger):
        """When content is absent, summary is used as fallback with warning."""
        item = ResponseReasoningItem(
            id="reasoning_3",
            summary=[
                Summary(
                    text="Fallback summary text",
                    type="summary_text",
                )
            ],
            type="reasoning",
            content=None,
            encrypted_content=None,
            status=None,
        )
        formatted = _single_chat_message(item)
        assert formatted["reasoning"] == "Fallback summary text"
        mock_logger.warning.assert_called_once()
        assert (
            "summary text as reasoning content" in mock_logger.warning.call_args[0][0]
        )

    @patch("vllm.entrypoints.openai.responses.utils.logger")
    def test_summary_fallback_when_content_empty(self, mock_logger):
        """When content is an empty list, summary is used as fallback."""
        item = ResponseReasoningItem(
            id="reasoning_4",
            summary=[
                Summary(
                    text="Summary when content empty",
                    type="summary_text",
                )
            ],
            type="reasoning",
            content=[],
            encrypted_content=None,
            status=None,
        )
        formatted = _single_chat_message(item)
        assert formatted["reasoning"] == "Summary when content empty"
        mock_logger.warning.assert_called_once()
        assert (
            "summary text as reasoning content" in mock_logger.warning.call_args[0][0]
        )

    def test_neither_content_nor_summary(self):
        """When neither content nor summary is present, reasoning is empty."""
        item = ResponseReasoningItem(
            id="reasoning_5",
            summary=[],
            type="reasoning",
            content=None,
            encrypted_content=None,
            status=None,
        )
        formatted = _single_chat_message(item)
        assert formatted["reasoning"] == ""

    def test_encrypted_content_raises(self):
        """Encrypted content should raise VLLMValidationError."""
        item = ResponseReasoningItem(
            id="reasoning_6",
            summary=[
                Summary(
                    text="Some summary",
                    type="summary_text",
                )
            ],
            type="reasoning",
            content=[
                Content(
                    text="Some content",
                    type="reasoning_text",
                )
            ],
            encrypted_content="ENCRYPTED",
            status=None,
        )
        with pytest.raises(VLLMValidationError) as exc_info:
            construct_chat_messages_with_tool_call([item])
        assert exc_info.value.parameter == "input"

    @patch("vllm.entrypoints.openai.responses.utils.logger")
    def test_summary_with_multiple_entries_uses_first(self, mock_logger):
        """When multiple summary entries exist, the first one is used."""
        item = ResponseReasoningItem(
            id="reasoning_7",
            summary=[
                Summary(
                    text="First summary",
                    type="summary_text",
                ),
                Summary(
                    text="Second summary",
                    type="summary_text",
                ),
            ],
            type="reasoning",
            content=None,
            encrypted_content=None,
            status=None,
        )
        formatted = _single_chat_message(item)
        assert formatted["reasoning"] == "First summary"
        mock_logger.warning.assert_called_once()
        assert (
            "summary text as reasoning content" in mock_logger.warning.call_args[0][0]
        )

    @patch("vllm.entrypoints.openai.responses.utils.logger")
    def test_no_warning_when_content_used(self, mock_logger):
        """No warning should be emitted when content is available."""
        item = ResponseReasoningItem(
            id="reasoning_8",
            summary=[
                Summary(
                    text="Summary text",
                    type="summary_text",
                )
            ],
            type="reasoning",
            content=[
                Content(
                    text="Content text",
                    type="reasoning_text",
                )
            ],
            encrypted_content=None,
            status=None,
        )
        construct_chat_messages_with_tool_call([item])
        mock_logger.warning.assert_not_called()


class TestShouldContinueFinalMessage:
    """Tests for should_continue_final_message function.

    This function enables Anthropic-style partial message completion, where
    users can provide an incomplete assistant message and have the model
    continue from where it left off.
    """

    def test_string_input_returns_false(self):
        """String input is always a user message, so should not continue."""
        assert should_continue_final_message("Hello, world!") is False

    def test_empty_list_returns_false(self):
        """Empty list should not continue."""
        assert should_continue_final_message([]) is False

    def test_completed_message_returns_false(self):
        """Completed message should not be continued."""
        output_item = ResponseOutputMessage(
            id="msg_123",
            content=[
                ResponseOutputText(
                    annotations=[],
                    text="The answer is 42.",
                    type="output_text",
                    logprobs=None,
                )
            ],
            role="assistant",
            status="completed",
            type="message",
        )
        assert should_continue_final_message([output_item]) is False

    def test_in_progress_message_returns_true(self):
        """In-progress message should be continued.

        This is the key use case for partial message completion.
        Example: The user provides "The best answer is (" and wants
        the model to continue from there.
        """
        output_item = ResponseOutputMessage(
            id="msg_123",
            content=[
                ResponseOutputText(
                    annotations=[],
                    text="The best answer is (",
                    type="output_text",
                    logprobs=None,
                )
            ],
            role="assistant",
            status="in_progress",
            type="message",
        )
        assert should_continue_final_message([output_item]) is True

    def test_incomplete_message_returns_true(self):
        """Incomplete message should be continued."""
        output_item = ResponseOutputMessage(
            id="msg_123",
            content=[
                ResponseOutputText(
                    annotations=[],
                    text="The answer",
                    type="output_text",
                    logprobs=None,
                )
            ],
            role="assistant",
            status="incomplete",
            type="message",
        )
        assert should_continue_final_message([output_item]) is True

    def test_in_progress_reasoning_returns_true(self):
        """In-progress reasoning should be continued."""
        reasoning_item = ResponseReasoningItem(
            id="reasoning_123",
            summary=[],
            type="reasoning",
            content=[
                Content(
                    text="Let me think about this...",
                    type="reasoning_text",
                )
            ],
            encrypted_content=None,
            status="in_progress",
        )
        assert should_continue_final_message([reasoning_item]) is True

    def test_incomplete_reasoning_returns_true(self):
        """Incomplete reasoning should be continued."""
        reasoning_item = ResponseReasoningItem(
            id="reasoning_123",
            summary=[],
            type="reasoning",
            content=[
                Content(
                    text="Let me think",
                    type="reasoning_text",
                )
            ],
            encrypted_content=None,
            status="incomplete",
        )
        assert should_continue_final_message([reasoning_item]) is True

        reasoning_item = {
            "id": "reasoning_123",
            "summary": [],
            "type": "reasoning",
            "content": [],
            "status": "incomplete",
        }
        assert should_continue_final_message([reasoning_item]) is True

    def test_completed_reasoning_returns_false(self):
        """Completed reasoning should not be continued."""
        reasoning_item = ResponseReasoningItem(
            id="reasoning_123",
            summary=[],
            type="reasoning",
            content=[
                Content(
                    text="I have thought about this.",
                    type="reasoning_text",
                )
            ],
            encrypted_content=None,
            status="completed",
        )
        assert should_continue_final_message([reasoning_item]) is False

    def test_reasoning_with_none_status_returns_false(self):
        """Reasoning with None status should not be continued."""
        reasoning_item = ResponseReasoningItem(
            id="reasoning_123",
            summary=[],
            type="reasoning",
            content=[
                Content(
                    text="Some reasoning",
                    type="reasoning_text",
                )
            ],
            encrypted_content=None,
            status=None,
        )
        assert should_continue_final_message([reasoning_item]) is False

    def test_only_last_item_matters(self):
        """Only the last item in the list determines continuation."""
        completed_item = ResponseOutputMessage(
            id="msg_1",
            content=[
                ResponseOutputText(
                    annotations=[],
                    text="Complete message.",
                    type="output_text",
                    logprobs=None,
                )
            ],
            role="assistant",
            status="completed",
            type="message",
        )
        in_progress_item = ResponseOutputMessage(
            id="msg_2",
            content=[
                ResponseOutputText(
                    annotations=[],
                    text="Partial message...",
                    type="output_text",
                    logprobs=None,
                )
            ],
            role="assistant",
            status="in_progress",
            type="message",
        )

        # In-progress as last item -> should continue
        assert should_continue_final_message([completed_item, in_progress_item]) is True

        # Completed as last item -> should not continue
        assert (
            should_continue_final_message([in_progress_item, completed_item]) is False
        )

    def test_tool_call_returns_false(self):
        """Tool calls should not trigger continuation."""
        tool_call = ResponseFunctionToolCall(
            id="fc_123",
            call_id="call_123",
            type="function_call",
            status="in_progress",
            name="get_weather",
            arguments='{"location": "NYC"}',
        )
        assert should_continue_final_message([tool_call]) is False

        tool_call = {
            "id": "msg_123",
            "call_id": "call_123",
            "type": "function_call",
            "status": "in_progress",
            "name": "get_weather",
            "arguments": '{"location": "NYC"}',
        }
        assert should_continue_final_message([tool_call]) is False

    # Tests for dict inputs (e.g., from curl requests)
    def test_dict_in_progress_message_returns_true(self):
        """Dict with in_progress status should be continued (curl input)."""
        dict_item = {
            "id": "msg_123",
            "type": "message",
            "role": "assistant",
            "status": "in_progress",
            "content": [{"type": "output_text", "text": "The answer is ("}],
        }
        assert should_continue_final_message([dict_item]) is True

    def test_dict_incomplete_message_returns_true(self):
        """Dict with incomplete status should be continued (curl input)."""
        dict_item = {
            "id": "msg_123",
            "type": "message",
            "role": "assistant",
            "status": "incomplete",
            "content": [{"type": "output_text", "text": "Partial answer"}],
        }
        assert should_continue_final_message([dict_item]) is True

    def test_dict_completed_message_returns_false(self):
        """Dict with completed status should not be continued (curl input)."""
        dict_item = {
            "id": "msg_123",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "Complete answer."}],
        }
        assert should_continue_final_message([dict_item]) is False

    def test_dict_reasoning_in_progress_returns_true(self):
        """Dict reasoning item with in_progress status should be continued."""
        dict_item = {
            "id": "reasoning_123",
            "type": "reasoning",
            "status": "in_progress",
            "content": [{"type": "reasoning_text", "text": "Let me think..."}],
        }
        assert should_continue_final_message([dict_item]) is True

    def test_dict_without_status_returns_false(self):
        """Dict without status field should not be continued."""
        dict_item = {
            "id": "msg_123",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "Some text"}],
        }
        assert should_continue_final_message([dict_item]) is False

    def test_dict_with_none_status_returns_false(self):
        """Dict with None status should not be continued."""
        dict_item = {
            "id": "msg_123",
            "type": "message",
            "role": "assistant",
            "status": None,
            "content": [{"type": "output_text", "text": "Some text"}],
        }
        assert should_continue_final_message([dict_item]) is False


class TestConstructChatMessagesCombinePolicy:
    """Tests for contiguous assistant-side merging."""

    @pytest.mark.parametrize(
        ("items", "expected_content", "expected_reasoning", "expected_tool_call_ids"),
        [
            pytest.param(
                [
                    make_reasoning_item(content_text="Let me think"),
                    make_output_message("Hello"),
                ],
                "Hello",
                "Let me think",
                None,
                id="reasoning-output-messages",
            ),
            pytest.param(
                [
                    make_function_call(call_id="call_123"),
                    make_function_call(call_id="call_456"),
                ],
                None,
                None,
                ["call_123", "call_456"],
                id="consecutive-tool-calls",
            ),
            pytest.param(
                [
                    make_reasoning_item(content_text="Let me think"),
                    make_function_call(call_id="call_123"),
                ],
                None,
                "Let me think",
                ["call_123"],
                id="reasoning-tool-call",
            ),
            pytest.param(
                [
                    make_output_message("Hello"),
                    make_function_call(call_id="call_123"),
                ],
                "Hello",
                None,
                ["call_123"],
                id="output-tool-call",
            ),
            pytest.param(
                [
                    make_reasoning_item(content_text="Thinking"),
                    make_output_message("Hello"),
                    make_function_call(call_id="call_123"),
                    make_function_call(call_id="call_456"),
                ],
                "Hello",
                "Thinking",
                ["call_123", "call_456"],
                id="reasoning-output-tool-call",
            ),
            pytest.param(
                [
                    make_reasoning_item(content_text="Let me think"),
                    {"type": "message", "role": "assistant", "content": "Hello"},
                ],
                "Hello",
                "Let me think",
                None,
                id="reasoning-easyinput-assistant",
            ),
        ],
    )
    def test_assistant_side_items_merge_until_tool_output(
        self,
        items,
        expected_content,
        expected_reasoning,
        expected_tool_call_ids,
    ):
        messages = construct_chat_messages_with_tool_call(items)

        assert len(messages) == 1
        assert messages[0]["role"] == "assistant"
        if expected_content is None:
            assert "content" not in messages[0]
        else:
            assert messages[0]["content"] == expected_content
        if expected_reasoning is None:
            assert "reasoning" not in messages[0]
        else:
            assert messages[0]["reasoning"] == expected_reasoning
        if expected_tool_call_ids is None:
            assert "tool_calls" not in messages[0]
        else:
            assert messages[0]["tool_calls"] is not None
            assert [tool_call["id"] for tool_call in messages[0]["tool_calls"]] == (
                expected_tool_call_ids
            )

    @pytest.mark.parametrize(
        ("items", "num_expected_messages"),
        [
            pytest.param(
                [
                    make_output_message("Hello"),
                    make_output_message("World"),
                ],
                2,
                id="consecutive-output-messages",
            ),
            pytest.param(
                [
                    make_reasoning_item(content_text="Let me think"),
                    make_reasoning_item(content_text="Let me think more"),
                ],
                2,
                id="consecutive-reasoning-messages",
            ),
            pytest.param(
                [
                    make_function_call(call_id="call_123"),
                    make_function_call_output(call_id="call_123", output="42"),
                    make_function_call(call_id="call_456"),
                ],
                3,
                id="interrupted-by-non-assistant-item",
            ),
        ],
    )
    def test_merge_chain_breaks(self, items, num_expected_messages):
        messages = construct_chat_messages_with_tool_call(items)
        assert len(messages) == num_expected_messages


class TestConstructInputMessagesContentParts:
    """Renderers such as Mistral's forward messages to strict chat-only validators,
    so Responses content parts must already be chat parts."""

    IMAGE_URL = "https://example.com/cat.png"

    @staticmethod
    def _convert(content):
        messages = construct_input_messages(
            request_input=[{"role": "user", "content": content}]
        )
        assert len(messages) == 1
        assert messages[0]["role"] == "user"
        return messages[0]["content"]

    @pytest.mark.parametrize("part_type", ["input_text", "output_text"])
    def test_text_parts_become_chat_text(self, part_type):
        assert self._convert([{"type": part_type, "text": "hello"}]) == [
            {"type": "text", "text": "hello"}
        ]

    @pytest.mark.parametrize("detail", ["auto", "low", "high"])
    def test_input_image_becomes_chat_image_url_with_detail(self, detail):
        part = {"type": "input_image", "image_url": self.IMAGE_URL, "detail": detail}
        assert self._convert([part]) == [
            {
                "type": "image_url",
                "image_url": {"url": self.IMAGE_URL, "detail": detail},
            }
        ]

    def test_input_image_drops_detail_chat_parts_cannot_carry(self):
        part = {
            "type": "input_image",
            "image_url": self.IMAGE_URL,
            "detail": "original",
        }
        assert self._convert([part]) == [
            {"type": "image_url", "image_url": {"url": self.IMAGE_URL}}
        ]

    def test_converted_parts_pass_mistral_common_validation(self):
        content = self._convert(
            [
                {"type": "input_text", "text": "Describe this."},
                {
                    "type": "input_image",
                    "image_url": self.IMAGE_URL,
                    "detail": "low",
                    "file_id": "file_1",
                },
            ]
        )

        request = ChatCompletionRequest.from_openai(
            messages=[{"role": "user", "content": content}]
        )

        text_chunk, image_chunk = request.messages[0].content
        assert text_chunk.text == "Describe this."
        assert image_chunk.image_url.url == self.IMAGE_URL
        assert image_chunk.image_url.detail == "low"

    @pytest.mark.parametrize(
        "item",
        [
            pytest.param({"type": "function_call_output"}, id="function"),
            pytest.param(
                {
                    "type": "function_call_output",
                    "id": "fco_1",
                    "status": "completed",
                    "created_by": "resp_1",
                },
                id="function_output_item",
            ),
            pytest.param({"type": "custom_tool_call_output"}, id="custom"),
            pytest.param(
                {
                    "type": "custom_tool_call_output",
                    "id": "ctco_1",
                    "status": "completed",
                },
                id="custom_output_item",
            ),
        ],
    )
    def test_tool_output_parts_become_chat_parts(self, item):
        request = ResponsesRequest(
            model="test",
            input=[
                {
                    **item,
                    "call_id": "call_1",
                    "output": [{"type": "input_text", "text": "22C"}],
                }
            ],
        )

        assert construct_input_messages(request_input=request.input) == [
            {
                "role": "tool",
                "content": [{"type": "text", "text": "22C"}],
                "tool_call_id": "call_1",
            }
        ]

    def test_extra_part_fields_survive_conversion(self):
        cache_control = {"type": "ephemeral"}
        converted = self._convert(
            [
                {"type": "input_text", "text": "hi", "cache_control": cache_control},
                {
                    "type": "input_image",
                    "image_url": self.IMAGE_URL,
                    "detail": "auto",
                    "file_id": "file_1",
                    "uuid": "cat",
                },
            ]
        )
        assert converted == [
            {"type": "text", "text": "hi", "cache_control": cache_control},
            {
                "type": "image_url",
                "image_url": {"url": self.IMAGE_URL, "detail": "auto"},
                "file_id": "file_1",
                "uuid": "cat",
            },
        ]

    @pytest.mark.parametrize(
        "part",
        [
            pytest.param(
                {"type": "input_image", "detail": "auto", "file_id": "file_1"},
                id="file_id_only_image",
            ),
            pytest.param(
                {"type": "input_image", "detail": "auto", "image_url": None},
                id="null_image_url",
            ),
            pytest.param({"type": "input_file", "file_id": "file_1"}, id="input_file"),
            pytest.param({"type": "text", "text": "hello"}, id="chat_text"),
            pytest.param(
                {"type": "image_url", "image_url": {"url": IMAGE_URL}},
                id="chat_image_url",
            ),
        ],
    )
    def test_other_parts_are_preserved(self, part):
        assert self._convert([part]) == [part]


class TestConstructInputMessagesInstructionsLeak:
    """Regression tests for #37697: instructions from a prior response
    should NOT leak through previous_response_id."""

    def test_old_instructions_stripped_from_prev_msg(self):
        """System message in prev_msg must be dropped so the new request's
        instructions are the only system message in the conversation."""
        prev = [
            {"role": "system", "content": "old instructions"},
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "content": "4"},
        ]
        msgs = construct_input_messages(
            request_instructions="new instructions",
            request_input="What is 3+3?",
            prev_msg=prev,
        )
        system_msgs = [m for m in msgs if m.get("role") == "system"]
        assert len(system_msgs) == 1
        assert system_msgs[0]["content"] == "new instructions"

    def test_no_instructions_in_new_request(self):
        """If the new request has no instructions, old ones should still
        be stripped -- they must not carry over."""
        prev = [
            {"role": "system", "content": "old instructions"},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
        ]
        msgs = construct_input_messages(
            request_instructions=None,
            request_input="What is 3+3?",
            prev_msg=prev,
        )
        system_msgs = [m for m in msgs if m.get("role") == "system"]
        assert len(system_msgs) == 0

    def test_non_system_messages_preserved(self):
        """User/assistant messages from prev_msg must remain intact."""
        prev = [
            {"role": "system", "content": "old instructions"},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
        ]
        msgs = construct_input_messages(
            request_instructions="new instructions",
            request_input="Follow up",
            prev_msg=prev,
        )
        roles = [m["role"] for m in msgs]
        assert roles == ["system", "user", "assistant", "user"]
        assert msgs[0]["content"] == "new instructions"
        assert msgs[1]["content"] == "Hi"
        assert msgs[2]["content"] == "Hello"
        assert msgs[3]["content"] == "Follow up"

    def test_no_prev_msg(self):
        """Baseline: when there's no prev_msg, instructions work normally."""
        msgs = construct_input_messages(
            request_instructions="be helpful",
            request_input="hello",
            prev_msg=None,
        )
        assert len(msgs) == 2
        assert msgs[0] == {"role": "system", "content": "be helpful"}
        assert msgs[1] == {"role": "user", "content": "hello"}


class TestBuildResponseOutputItemsStatus:
    """Item `status` must follow the finish reason of the generation
    (#57998): a `length` cut marks the item that was cut `incomplete`."""

    _CALLS = [
        FunctionCall(name="get_weather", arguments='{"city": "Paris"}'),
        FunctionCall(name="get_weather", arguments='{"city": "Tok'),
    ]

    def test_length_marks_truncated_message_incomplete(self):
        (item,) = build_response_output_items(
            reasoning=None, content="cut mid sen", tool_calls=[], finish_reason="length"
        )
        assert item.type == "message"
        assert item.status == "incomplete"

    def test_length_marks_only_last_tool_call_incomplete(self):
        message, first, last = build_response_output_items(
            reasoning=None, content="hi", tool_calls=self._CALLS, finish_reason="length"
        )
        assert message.status == "completed"
        assert first.status == "completed"
        assert last.status == "incomplete"


class TestToolSearch:
    JIRA = {
        "type": "function",
        "name": "jira_search",
        "description": "Search Jira",
        "defer_loading": True,
        "parameters": {"type": "object", "properties": {"jql": {"type": "string"}}},
    }

    def test_client_tool_search_is_shown_as_a_function(self):
        tools = [
            ToolSearchTool(type="tool_search", execution="client"),
            FunctionTool.model_validate(self.JIRA),
        ]
        tool_dicts = construct_tool_dicts(tools, "auto") or []
        names = [t["function"]["name"] for t in tool_dicts]
        assert names == ["tool_search", "jira_search"]

    def test_client_tool_search_keeps_its_own_schema(self):
        parameters = {"type": "object", "properties": {"q": {"type": "string"}}}
        tool = ToolSearchTool(
            type="tool_search",
            execution="client",
            description="Find tools",
            parameters=parameters,
        )
        [shown] = construct_tool_dicts([tool], "auto") or []
        assert shown["function"]["description"] == "Find tools"
        assert shown["function"]["parameters"] == parameters

    def test_hosted_tool_search_is_not_shown(self):
        tools = [
            ToolSearchTool(type="tool_search"),
            FunctionTool.model_validate(self.JIRA),
        ]
        tool_dicts = construct_tool_dicts(tools, "auto") or []
        names = [t["function"]["name"] for t in tool_dicts]
        assert names == ["jira_search"]

    def test_tool_search_call_output_item(self):
        tools = [ToolSearchTool(type="tool_search", execution="client")]
        [item] = build_response_output_items(
            reasoning=None,
            content=None,
            tool_calls=[
                FunctionCall(
                    id="call_1", name="tool_search", arguments='{"query": "jira"}'
                )
            ],
            tools=tools,
        )
        assert isinstance(item, ResponseToolSearchCall)
        assert item.id.startswith("tsc_")
        assert (item.call_id, item.execution, item.status) == (
            "call_1",
            "client",
            "completed",
        )
        assert item.arguments == {"query": "jira"}

    def test_tool_search_history_replays_as_tool_call_and_result(self):
        messages = construct_chat_messages_with_tool_call(
            [
                {"role": "user", "content": "Find my open bugs"},
                {
                    "type": "tool_search_call",
                    "id": "tsc_1",
                    "call_id": "call_1",
                    "execution": "client",
                    "status": "completed",
                    "arguments": {"query": "jira"},
                },
                {
                    "type": "tool_search_output",
                    "id": "tso_1",
                    "call_id": "call_1",
                    "execution": "client",
                    "status": "completed",
                    "tools": [
                        self.JIRA,
                        {
                            "type": "namespace",
                            "name": "github",
                            "description": "GitHub",
                            "tools": [
                                {
                                    "type": "function",
                                    "name": "open_pr",
                                    "description": "Open a PR",
                                    "parameters": {"type": "object"},
                                }
                            ],
                        },
                    ],
                },
            ]
        )
        assert messages[1] == {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "tool_search",
                        "arguments": '{"query": "jira"}',
                    },
                }
            ],
        }
        assert messages[2]["role"] == "tool"
        assert messages[2]["tool_call_id"] == "call_1"
        content = messages[2]["content"]
        assert isinstance(content, str)
        loaded = [json.loads(line) for line in content.splitlines()]
        assert [tool["name"] for tool in loaded] == ["jira_search", "github__open_pr"]
        assert loaded[0]["parameters"] == self.JIRA["parameters"]
        assert "defer_loading" not in loaded[0]

    GITHUB = {
        "type": "namespace",
        "name": "github",
        "description": "GitHub",
        "tools": [
            {
                "type": "function",
                "name": "open_pr",
                "description": "Open a PR",
                "parameters": {"type": "object"},
            }
        ],
    }

    def _search_result(self, tool_reference_names):
        messages = construct_chat_messages_with_tool_call(
            [
                {
                    "type": "tool_search_call",
                    "call_id": "call_1",
                    "arguments": {"query": "jira"},
                },
                {
                    "type": "tool_search_output",
                    "call_id": "call_1",
                    "tools": [self.JIRA, self.GITHUB],
                },
            ],
            tool_reference_names=tool_reference_names,
        )
        return messages[-1]["content"]

    def test_declared_tools_are_sent_as_tool_reference(self):
        # Template renders tool_reference and is given both functions.
        content = self._search_result(frozenset({"jira_search", "github__open_pr"}))
        assert content == [
            {"type": "tool_reference", "name": "jira_search"},
            {"type": "tool_reference", "name": "github__open_pr"},
        ]

    @pytest.mark.parametrize(
        "tool_reference_names",
        [None, frozenset(), frozenset({"jira_search"})],
        ids=["template_lacks_it", "no_declared_tools", "one_undeclared"],
    )
    def test_schema_lines_otherwise(self, tool_reference_names):
        # References and schema lines are never mixed in one result.
        content = self._search_result(tool_reference_names)
        assert isinstance(content, str)
        names = [json.loads(line)["name"] for line in content.splitlines()]
        assert names == ["jira_search", "github__open_pr"]
