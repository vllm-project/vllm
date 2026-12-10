# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from collections.abc import Iterable
from typing import Any, Literal, cast

import partial_json_parser
from openai.types.chat import (
    ChatCompletionAssistantMessageParam,
    ChatCompletionMessageToolCallParam,
    ChatCompletionToolMessageParam,
)
from openai.types.chat.chat_completion_message_tool_call_param import (
    Function as FunctionCallTool,
)
from openai.types.responses import (
    FunctionTool,
    ResponseCustomToolCall,
    ResponseFunctionToolCall,
    ResponseOutputItem,
    ResponseOutputMessage,
    ResponseOutputText,
    ResponseReasoningItem,
    ResponseToolSearchCall,
)
from openai.types.responses.response import ToolChoice
from openai.types.responses.response_function_tool_call_output_item import (
    ResponseFunctionToolCallOutputItem,
)
from openai.types.responses.response_output_text import Logprob
from openai.types.responses.response_reasoning_item import (
    Content as ResponseReasoningTextContent,
)
from openai.types.responses.tool import Tool
from partial_json_parser.core.options import Allow

from vllm import envs
from vllm.entrypoints.generate.base.protocol import FunctionCall, FunctionDefinition
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionMessageParam,
    ChatCompletionToolsParam,
)
from vllm.entrypoints.openai.responses.protocol import (
    RESPONSES_TOOL_ADAPTER,
    ResponseInputOutputItem,
)
from vllm.exceptions import VLLMValidationError
from vllm.logger import init_logger
from vllm.renderers.chat_utils import make_tool_call_id
from vllm.tool_parsers.utils import (
    CUSTOM_TOOL_INPUT_KEY,
    TOOL_SEARCH_LOADABLE_TYPES,
    TOOL_SEARCH_TOOL_NAME,
    build_responses_tool_call_name_map,
    flat_namespace_tool_name,
    get_function_tools,
    is_client_tool_search,
    iter_response_function_tool_dicts,
    resolve_responses_tool_call_name,
)
from vllm.utils import random_uuid

logger = init_logger(__name__)


def custom_tool_names(tools: list[Tool] | None) -> frozenset[str]:
    return frozenset(tool.name for tool in tools or [] if tool.type == "custom")


def tool_search_names(tools: list[Tool] | None) -> frozenset[str]:
    """Names of the functions that are client-executed `tool_search` calls."""
    if any(is_client_tool_search(tool) for tool in tools or []):
        return frozenset({TOOL_SEARCH_TOOL_NAME})
    return frozenset()


def decode_tool_search_arguments(arguments: str) -> object:
    """Arguments of a `tool_search_call`; text that is not JSON is kept as is."""
    try:
        return json.loads(arguments)
    except ValueError:
        return arguments


def _loaded_function_tools(
    tools: Iterable[Any],
) -> list[ChatCompletionToolsParam | FunctionTool]:
    """The functions a `tool_search_output` loads, named as the model sees
    them (namespace members as `<namespace>__<name>`). Tool types that cannot
    be loaded are skipped."""
    loadable = [
        tool
        for tool in map(RESPONSES_TOOL_ADAPTER.validate_python, tools)
        if tool.type in TOOL_SEARCH_LOADABLE_TYPES
    ]
    return get_function_tools(loadable)


def _function_tool_name(tool: ChatCompletionToolsParam | FunctionTool) -> str:
    if isinstance(tool, ChatCompletionToolsParam):
        return tool.function.name
    return tool.name


def has_tool_search_output(request_input: str | list[Any]) -> bool:
    return not isinstance(request_input, str) and any(
        _item_type(item) == "tool_search_output" for item in request_input
    )


def render_loaded_tools(tools: Iterable[Any]) -> str:
    """Tool-message text for a `tool_search_output`: one schema per line.

    Each loaded function is written the way the chat template is given
    functions, so the model can call it by that name.
    """
    return "\n".join(map(_schema_line, _loaded_function_tools(tools)))


def _schema_line(function_tool: ChatCompletionToolsParam | FunctionTool) -> str:
    schema = function_tool.model_dump(
        exclude_none=True, exclude={"defer_loading", "strict"}
    )
    return json.dumps(schema, ensure_ascii=False)


def _tool_reference_names(message: Any) -> list[str] | None:
    """The names a tool message references, if its content is only
    `tool_reference` parts (a rendered tool search result)."""
    if not isinstance(message, dict) or message.get("role") != "tool":
        return None
    content = message.get("content")
    if not isinstance(content, list) or not content:
        return None
    names: list[str] = []
    for part in content:
        if not isinstance(part, dict) or part.get("type") != "tool_reference":
            return None
        name = part.get("name")
        if not isinstance(name, str):
            return None
        names.append(name)
    return names


def has_tool_references(messages: Iterable[Any]) -> bool:
    return any(_tool_reference_names(message) for message in messages)


def resolve_stored_tool_references(
    messages: list[Any],
    loaded_tools: Iterable[Any],
    tool_reference_names: frozenset[str] | None,
) -> list[Any]:
    """Stored tool search results, as the chat template can render them now.

    With `previous_response_id`, earlier tool messages are replayed as they
    were rendered. A result rendered as `tool_reference` parts needs every
    referenced function in the template's tools; when one is missing (a later
    request no longer declares it, tools are excluded, or the template does
    not get the parts), the result becomes schema lines, as resending the
    history gives, with the latest loaded definition of each function (the
    stored parts hold only names). See `tool_search_output_content`.
    """
    functions = {
        _function_tool_name(tool): tool for tool in _loaded_function_tools(loaded_tools)
    }
    resolved = []
    for message in messages:
        names = _tool_reference_names(message)
        if (
            names is None
            or (tool_reference_names and all(n in tool_reference_names for n in names))
            or not all(name in functions for name in names)
        ):
            resolved.append(message)
            continue
        lines = [_schema_line(functions[name]) for name in names]
        resolved.append({**message, "content": "\n".join(lines)})
    return resolved


def tool_search_output_content(
    tools: Iterable[Any], tool_reference_names: frozenset[str] | None
) -> str | list[dict[str, str]]:
    """Tool-message content for a `tool_search_output`.

    `tool_reference_names` is set when the chat template renders
    `tool_reference` parts (GLM-5.3 prints each referenced definition from
    `tools`) and holds the functions the template is given. If every loaded
    function is one of them, the result is one `tool_reference` part per
    function, as `/v1/messages` sends tool search results. Otherwise it is one
    schema line per function: the template cannot expand a reference to a
    function it is not given, and GLM-5.3 renders only the references when the
    first part is one, so the two are not mixed.
    """
    if tool_reference_names:
        names = [_function_tool_name(t) for t in _loaded_function_tools(tools)]
        if names and all(name in tool_reference_names for name in names):
            return [{"type": "tool_reference", "name": name} for name in names]
    return render_loaded_tools(tools)


def make_tool_search_call(
    call_id: str,
    arguments: str,
    status: Literal["in_progress", "completed", "incomplete"],
    item_id: str | None = None,
) -> ResponseToolSearchCall:
    return ResponseToolSearchCall(
        id=item_id or f"tsc_{random_uuid()}",
        call_id=call_id,
        type="tool_search_call",
        execution="client",
        status=status,
        arguments=decode_tool_search_arguments(arguments) if arguments else {},
    )


def encode_custom_tool_input(payload: str) -> str:
    return json.dumps({CUSTOM_TOOL_INPUT_KEY: payload}, ensure_ascii=False)


def _custom_tool_payload(parsed: Any) -> str | None:
    if not isinstance(parsed, dict):
        return None
    value = parsed.get(CUSTOM_TOOL_INPUT_KEY)
    return value if isinstance(value, str) else None


def decode_custom_tool_input(arguments: str) -> str:
    """Payload of a completed shim call; bare text is passed through."""
    try:
        payload = _custom_tool_payload(json.loads(arguments))
    except ValueError:
        return arguments
    return arguments if payload is None else payload


def decode_custom_tool_input_prefix(arguments: str) -> str:
    """Longest decodable payload prefix of partial shim arguments, so that
    streamed `custom_tool_call_input` deltas stay a prefix of the final input."""
    try:
        parsed = partial_json_parser.loads(arguments, Allow.STR | Allow.OBJ)
    except (ValueError, IndexError, AssertionError):
        return ""
    payload = _custom_tool_payload(parsed) or ""
    if payload and "\ud800" <= payload[-1] <= "\udbff":
        payload = payload[:-1]
    return payload


_CUSTOM_TOOL_INPUT_HEAD = encode_custom_tool_input("")[:-2]


def extend_custom_tool_input_prefix(
    arguments: str, payload: str, end: int
) -> tuple[str, int] | None:
    """`decode_custom_tool_input_prefix` of *arguments*, decoding only
    `arguments[end:]`. *payload* and *end* come from the previous call on a
    prefix of *arguments* (`""` and 0 at first). Returns None when the
    arguments do not start as `encode_custom_tool_input` writes them,
    or once the payload string closes; only a full decode is exact then."""
    if not end:
        if not arguments.startswith(_CUSTOM_TOOL_INPUT_HEAD):
            return ("", 0) if _CUSTOM_TOOL_INPUT_HEAD.startswith(arguments) else None
        end = len(_CUSTOM_TOOL_INPUT_HEAD)
    # partial_json_parser strips trailing whitespace before it completes the
    # string. Decode up to the last complete escape, holding back a high
    # surrogate so that a pair is never split between calls.
    tail = arguments[end:].rstrip()
    i = cut = 0
    high_end = -1
    while i < len(tail):
        if tail[i] == "\\":
            if tail[i + 1 : i + 2] == "u":
                if "d800" <= tail[i + 2 : i + 6].lower() <= "dbff":
                    high_end = i + 6
                i += 6
            else:
                i += 2
            if i > len(tail):
                break
        else:
            i += 1
        cut = i
    if cut == high_end:
        cut -= 6
    try:
        chunk = json.loads(f'"{tail[:cut]}"')
    except ValueError:
        return None
    if chunk and "\ud800" <= chunk[-1] <= "\udbff":
        return None
    return payload + chunk, end + cut


def _item_type(item: ResponseInputOutputItem) -> str | None:
    return item.get("type") if isinstance(item, dict) else getattr(item, "type", None)


def _item_dict(item: ResponseInputOutputItem) -> dict[str, Any]:
    return item if isinstance(item, dict) else item.model_dump()


def response_item_status(
    finish_reason: str | None,
) -> Literal["completed", "incomplete"]:
    """Status of the output item that ended a generation with `finish_reason`."""
    return "incomplete" if finish_reason == "length" else "completed"


def build_response_output_items(
    reasoning: str | None,
    content: str | None,
    tool_calls: list[FunctionCall] | None,
    logprobs: list[Logprob] | None = None,
    tools: list[Tool] | None = None,
    finish_reason: str | None = None,
) -> list[ResponseOutputItem]:
    """Build the output items of one generation.

    Only the last item can have been cut short, so `finish_reason` decides
    that item's status and every earlier item is `completed`.
    """
    outputs: list[ResponseOutputItem] = []
    tool_call_name_map = build_responses_tool_call_name_map(tools)
    custom_names = custom_tool_names(tools)
    search_names = tool_search_names(tools)
    last_item_status = response_item_status(finish_reason)

    if reasoning is not None:
        outputs.append(
            ResponseReasoningItem(
                id=f"rs_{random_uuid()}",
                summary=[],
                type="reasoning",
                content=[
                    ResponseReasoningTextContent(text=reasoning, type="reasoning_text")
                ],
                status=None,
            )
        )

    if content:
        outputs.append(
            ResponseOutputMessage(
                id=f"msg_{random_uuid()}",
                content=[
                    ResponseOutputText(
                        text=content,
                        annotations=[],
                        type="output_text",
                        logprobs=logprobs,
                    )
                ],
                role="assistant",
                status="completed" if tool_calls else last_item_status,
                type="message",
            )
        )

    if tool_calls:
        for idx, tool_call in enumerate(tool_calls):
            is_last = idx == len(tool_calls) - 1
            call_id = tool_call.id or make_tool_call_id(
                func_name=tool_call.name, idx=idx
            )
            if tool_call.name in custom_names:
                outputs.append(
                    ResponseCustomToolCall(
                        id=f"ctc_{random_uuid()}",
                        call_id=call_id,
                        type="custom_tool_call",
                        name=tool_call.name,
                        input=decode_custom_tool_input(tool_call.arguments),
                    )
                )
                continue
            if tool_call.name in search_names:
                outputs.append(
                    make_tool_search_call(
                        call_id,
                        tool_call.arguments,
                        last_item_status if is_last else "completed",
                    )
                )
                continue
            call_name = resolve_responses_tool_call_name(
                tool_call.name, tool_call_name_map=tool_call_name_map
            )
            outputs.append(
                ResponseFunctionToolCall(
                    id=f"fc_{random_uuid()}",
                    call_id=call_id,
                    type="function_call",
                    status=last_item_status if is_last else "completed",
                    name=call_name.name,
                    namespace=call_name.namespace,
                    arguments=tool_call.arguments,
                )
            )

    return outputs


def reuse_streamed_item_ids(
    items: list[ResponseOutputItem],
    streamed_items: list[ResponseOutputItem],
) -> None:
    """Give rebuilt output items the ids already streamed for the same message.

    Items are paired by type in order; an item without a streamed counterpart
    keeps its own id.
    """
    remaining = list(streamed_items)
    for item in items:
        for i, streamed in enumerate(remaining):
            if streamed.type != item.type:
                continue
            item.id = streamed.id
            if isinstance(item, ResponseFunctionToolCall):
                assert isinstance(streamed, ResponseFunctionToolCall)
                item.call_id = streamed.call_id
            elif isinstance(item, ResponseToolSearchCall):
                assert isinstance(streamed, ResponseToolSearchCall)
                item.call_id = streamed.call_id
            del remaining[i]
            break


def should_continue_final_message(
    request_input: str | list[ResponseInputOutputItem],
) -> bool:
    """Determine if the last input message is a partial assistant message
    that should be continued rather than starting a new generation.

    This enables partial message completion similar to Anthropic's Messages API,
    where users can provide an incomplete assistant message and have the model
    continue from where it left off.

    A message is considered partial if:
    1. It's a ResponseOutputMessage or ResponseReasoningItem
    2. Its status is "in_progress" or "incomplete"

    Args:
        request_input: The input to the Responses API request

    Returns:
        True if the final message should be continued, False otherwise

    """
    if isinstance(request_input, str):
        # Simple string input is always a user message
        return False

    if not request_input:
        return False

    last_item = request_input[-1]

    # Check if the last item is a partial assistant message
    if isinstance(last_item, ResponseOutputMessage):
        return last_item.status in ("in_progress", "incomplete")

    # Check if the last item is a partial reasoning item
    if isinstance(last_item, ResponseReasoningItem):
        return last_item.status in ("in_progress", "incomplete")

    if isinstance(last_item, dict):
        # only support partial completion for messages for now
        if last_item.get("type", "message") not in ("message", "reasoning"):
            return False
        return last_item.get("status") in ("in_progress", "incomplete")

    return False


def construct_input_messages(
    *,
    request_instructions: str | None = None,
    request_input: str | list[ResponseInputOutputItem],
    prev_msg: list[ChatCompletionMessageParam] | None = None,
    prev_response_output: list[ResponseOutputItem] | None = None,
    tool_reference_names: frozenset[str] | None = None,
):
    messages: list[ChatCompletionMessageParam] = []
    if request_instructions:
        messages.append(
            {
                "role": "system",
                "content": request_instructions,
            }
        )

    # Prepend the conversation history.
    if prev_msg is not None:
        # Filter out system messages from previous conversation -- per the
        # OpenAI spec, instructions should NOT carry over across responses.
        # The current request's instructions (if any) were already added above.
        messages.extend(m for m in prev_msg if m.get("role") != "system")
    if prev_response_output is not None:
        # Add the previous output.
        for output_item in prev_response_output:
            # NOTE: We skip the reasoning output.
            if isinstance(output_item, ResponseOutputMessage):
                for content in output_item.content:
                    messages.append(
                        {
                            "role": "assistant",
                            "content": content.text,
                        }
                    )

    # Append the new input.
    # Responses API supports simple text inputs without chat format.
    if isinstance(request_input, str):
        messages.append({"role": "user", "content": request_input})
    else:
        input_messages = construct_chat_messages_with_tool_call(
            request_input, tool_reference_names=tool_reference_names
        )
        messages.extend(input_messages)
    return messages


def construct_chat_messages_with_tool_call(
    input_messages: list[ResponseInputOutputItem],
    tool_reference_names: frozenset[str] | None = None,
) -> list[ChatCompletionMessageParam]:
    """Build chat messages from response items.

    Some chat messages span multiple response items (e.g., reasoning + tool calls).
    See `tool_search_output_content` for `tool_reference_names`.
    """
    messages: list[ChatCompletionMessageParam] = []
    for item in input_messages:
        message = _construct_message_from_response_item(
            item,
            prev_msg=messages[-1] if messages else None,
            tool_reference_names=tool_reference_names,
        )
        if message is not None:
            messages.append(message)

    return messages


def _construct_message_from_response_item(
    item: ResponseInputOutputItem,
    prev_msg: ChatCompletionMessageParam | None = None,
    tool_reference_names: frozenset[str] | None = None,
) -> ChatCompletionMessageParam | None:
    """Returns a new message or None. If `None`, `prev_msg` might be updated.
    If `prev_msg` is `None`, a new message is always returned.
    """
    prev_assistant_msg = (
        prev_msg if prev_msg and prev_msg.get("role") == "assistant" else None
    )

    tool_call: ChatCompletionMessageToolCallParam | None = None
    if isinstance(item, ResponseFunctionToolCall):
        tool_name = item.name
        if item.namespace:
            tool_name = flat_namespace_tool_name(item.namespace, item.name)
        tool_call = ChatCompletionMessageToolCallParam(
            id=item.call_id,
            function=FunctionCallTool(
                name=tool_name,
                arguments=item.arguments,
            ),
            type="function",
        )
    elif _item_type(item) == "custom_tool_call":
        call = _item_dict(item)
        tool_call = ChatCompletionMessageToolCallParam(
            id=call["call_id"],
            function=FunctionCallTool(
                name=call["name"],
                arguments=encode_custom_tool_input(call.get("input") or ""),
            ),
            type="function",
        )
    elif _item_type(item) == "tool_search_call":
        call = _item_dict(item)
        arguments = call.get("arguments")
        tool_call = ChatCompletionMessageToolCallParam(
            # Request validation fills both; a caller passing raw items may not.
            id=call.get("call_id") or call.get("id") or make_tool_call_id(),
            function=FunctionCallTool(
                name=TOOL_SEARCH_TOOL_NAME,
                arguments=arguments
                if isinstance(arguments, str)
                else json.dumps(arguments or {}, ensure_ascii=False),
            ),
            type="function",
        )
    if tool_call is not None:
        if prev_assistant_msg:
            tool_calls = prev_assistant_msg.get("tool_calls")
            if tool_calls is None:
                prev_assistant_msg["tool_calls"] = [tool_call]
                return None
            if isinstance(tool_calls, list):
                tool_calls.append(tool_call)
                return None
            if isinstance(tool_calls, Iterable) and not isinstance(
                tool_calls, (dict, str)
            ):
                tool_calls = list(tool_calls)
                tool_calls.append(tool_call)
                prev_assistant_msg["tool_calls"] = tool_calls
                return None
            logger.warning(
                "Previous assistant message has unknown tool_calls format. "
                "Tool call merging is skipped and a new assistant message is created. "
                "Call %s",
                tool_call["id"],
            )
        return ChatCompletionAssistantMessageParam(
            role="assistant",
            tool_calls=[tool_call],
        )
    if isinstance(item, ResponseReasoningItem):
        reasoning = ""
        if item.encrypted_content:
            raise VLLMValidationError(
                "Encrypted content is not supported.",
                parameter="input",
            )
        elif item.content and len(item.content) >= 1:
            reasoning = item.content[0].text
        elif len(item.summary) >= 1:
            reasoning = item.summary[0].text
            logger.warning(
                "Using summary text as reasoning content for item %s. "
                "Please use content instead of summary for "
                "reasoning items.",
                item.id,
            )

        if prev_assistant_msg:
            previous_reasoning = prev_assistant_msg.get("reasoning")
            if previous_reasoning is None:
                prev_assistant_msg["reasoning"] = reasoning
                return None
        return {
            "role": "assistant",
            "reasoning": reasoning,
        }
    elif isinstance(item, ResponseOutputMessage):
        # Assistant messages may legitimately have empty content (e.g. when the
        # assistant emitted only a tool call). Fall back to empty string instead
        # of crashing on item.content[0].text.
        output_text = item.content[0].text if item.content else ""
        if prev_assistant_msg:
            previous_content = prev_assistant_msg.get("content")
            if previous_content is None:
                prev_assistant_msg["content"] = output_text
                return None
        return {
            "role": "assistant",
            "content": output_text,
        }
    elif isinstance(item, ResponseFunctionToolCallOutputItem):
        return ChatCompletionToolMessageParam(
            role="tool",
            content=item.output,
            tool_call_id=item.call_id,
        )
    elif _item_type(item) in ("function_call_output", "custom_tool_call_output"):
        output = _item_dict(item)
        return ChatCompletionToolMessageParam(
            role="tool",
            content=output.get("output"),
            tool_call_id=output.get("call_id"),
        )
    elif _item_type(item) == "tool_search_output":
        output = _item_dict(item)
        return ChatCompletionToolMessageParam(
            role="tool",
            # tool_reference parts are a vLLM content part type.
            content=cast(
                Any,
                tool_search_output_content(
                    output.get("tools") or [], tool_reference_names
                ),
            ),
            tool_call_id=output.get("call_id")
            or output.get("id")
            or make_tool_call_id(),
        )
    elif isinstance(item, dict) and item.get("type") == "reasoning":
        # Dict-form reasoning item (e.g. from TypedDict union parsing).
        # Pydantic may leave Iterable fields as ValidatorIterator objects,
        # so materialise them with list() before indexing.
        reasoning_content = ""
        content = item.get("content")
        summary = item.get("summary")
        if content:
            content = list(content)
            if len(content) >= 1:
                text = content[0]
                reasoning_content = (
                    text.get("text", "") if isinstance(text, dict) else text
                )
        elif summary:
            summary = list(summary)
            if len(summary) >= 1:
                s = summary[0]
                reasoning_content = s.get("text", "") if isinstance(s, dict) else s
        if prev_assistant_msg:
            previous_reasoning = prev_assistant_msg.get("reasoning")
            if previous_reasoning is None:
                prev_assistant_msg["reasoning"] = reasoning_content
                return None
        return {
            "role": "assistant",
            "reasoning": reasoning_content,
        }
    elif isinstance(item, dict) and item.get("role") == "assistant":
        # Dict-form assistant message (e.g. from TypedDict union parsing).
        content = item.get("content")
        if content and not isinstance(content, str):
            content = list(content)
            if len(content) >= 1:
                first = content[0]
                text = first.get("text", "") if isinstance(first, dict) else first
            else:
                text = ""
        elif isinstance(content, str):
            text = content
        else:
            text = ""
        if prev_assistant_msg:
            previous_content = prev_assistant_msg.get("content")
            if previous_content is None:
                prev_assistant_msg["content"] = text
                return None
        return {
            "role": "assistant",
            "content": text,
        }
    if isinstance(item, dict) and "role" in item:
        return item  # type: ignore[return-value]
    item_type = item.get("type") if isinstance(item, dict) else item.type
    raise VLLMValidationError(
        f"Unsupported input item type: {item_type}",
        parameter="input",
    )


def extract_function_tool_names(tools: list[Tool]) -> frozenset[str]:
    names = []
    for tool in tools:
        if tool.type == "function":
            names.append(tool.name)
        elif tool.type == "namespace":
            names.extend(
                flat_namespace_tool_name(tool.name, namespaced_tool.name)
                for namespaced_tool in tool.tools
                if namespaced_tool.type == "function"
            )
    return frozenset(names)


def extract_tool_types(tools: list[Tool]) -> set[str]:
    """Extracts the tool types from the given tools."""
    tool_types: set[str] = set()
    for tool in tools:
        if tool.type == "mcp":
            # Allow the MCP Tool type to enable built in tools if the
            # server_label is allowlisted in
            # envs.VLLM_GPT_OSS_SYSTEM_TOOL_MCP_LABELS
            if tool.server_label in envs.VLLM_GPT_OSS_SYSTEM_TOOL_MCP_LABELS:
                tool_types.add(tool.server_label)
        else:
            tool_types.add(tool.type)
    return tool_types


def convert_tool_responses_to_completions_format(
    tool: dict,
) -> ChatCompletionToolsParam:
    """Convert a flat Responses tool schema:
        {"type": "function", "name": "...", "description": "...", "parameters": {...}}
    into a Chat Completions tool param for chat-template rendering.
    """
    return ChatCompletionToolsParam(
        type="function",
        function=FunctionDefinition.model_validate(
            {k: v for k, v in tool.items() if k != "type"}
        ),
    )


def construct_tool_dicts(
    tools: list[Tool],
    tool_choice: ToolChoice,
    exclude_tools_when_tool_choice_none: bool = False,
) -> list[dict[str, Any]] | None:
    if not tools or (tool_choice == "none" and exclude_tools_when_tool_choice_none):
        return None
    _warn_unloadable_deferred_tools(tools)
    return [
        convert_tool_responses_to_completions_format(tool).model_dump()
        for tool in iter_response_function_tool_dicts(tools)
    ]


def _warn_unloadable_deferred_tools(tools: list[Tool]) -> None:
    """Warn about tools the model is told to load but cannot.

    Only a client-executed `tool_search` is shown to the model, so with any
    other setup a chat template that lists deferred functions without their
    schema leaves the model to guess the arguments. Templates that ignore
    `defer_loading` still show the full schema, so this is not an error.
    """
    if any(is_client_tool_search(tool) for tool in tools):
        return
    if any(tool.type == "tool_search" for tool in tools):
        logger.warning_once(
            "tool_search tools are only supported with execution='client'; "
            "the tool_search tool is not shown to the model."
        )
    for function_tool in get_function_tools(tools):
        if getattr(function_tool, "defer_loading", None):
            logger.warning_once(
                "Request has defer_loading tools but no tool_search tool with "
                "execution='client', so the model cannot load their schemas."
            )
            return
