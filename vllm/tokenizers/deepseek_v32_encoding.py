# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


# copy from https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/main/encoding/encoding_dsv32.py
import copy
import json
from typing import Any

# flake8: noqa: E501
TOOLS_SYSTEM_TEMPLATE = """## Tools
You have access to a set of tools you can use to answer the user's question.
You can invoke functions by writing a "<{dsml_token}function_calls>" block like the following as part of your reply to the user:
<{dsml_token}function_calls>
<{dsml_token}invoke name="$FUNCTION_NAME">
<{dsml_token}parameter name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</{dsml_token}parameter>
...
</{dsml_token}invoke>
<{dsml_token}invoke name="$FUNCTION_NAME2">
...
</{dsml_token}invoke>
</{dsml_token}function_calls>
String and scalar parameters should be specified as is without any escaping or quotes, while lists and objects should use JSON format. The "string" attribute should be set to "true" for string type parameters and "false" for other types (numbers, booleans, arrays, objects).
If the thinking_mode is enabled, then after function results you should strongly consider outputting a thinking block. Here is an example:
<{dsml_token}function_calls>
...
</{dsml_token}function_calls>
<function_results>
...
</function_results>
{thinking_start_token}...thinking about results{thinking_end_token}
Here are the functions available in JSONSchema format:
<functions>
{tool_schemas}
</functions>
"""

bos_token: str = "<｜begin▁of▁sentence｜>"
eos_token: str = "<｜end▁of▁sentence｜>"
thinking_start_token: str = "<think>"
thinking_end_token: str = "</think>"
dsml_token: str = "｜DSML｜"
system_msg_template: str = "{content}"
user_msg_template: str = "<｜User｜>{content}"
assistant_msg_template: str = "{reasoning}{content}{tool_calls}<｜end▁of▁sentence｜>"
assistant_msg_wo_eos_template: str = "{reasoning}{content}{tool_calls}"
thinking_template = "{reasoning}"

response_format_template: str = "## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n{schema}"
tool_call_template: str = (
    '<{dsml_token}invoke name="{name}">\n{arguments}\n</{dsml_token}invoke>'
)
tool_calls_template = (
    "<{dsml_token}function_calls>\n{tool_calls}\n</{dsml_token}function_calls>"
)

tool_output_template: str = "\n<result>{content}</result>"


def to_json(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False)
    except Exception:
        return json.dumps(value, ensure_ascii=True)


def tools_from_openai_format(tools):
    return [tool["function"] for tool in tools]


def tool_calls_from_openai_format(tool_calls):
    return [
        {
            "name": tool_call["function"]["name"],
            "arguments": tool_call["function"]["arguments"],
        }
        for tool_call in tool_calls
    ]


def encode_arguments_to_dsml(tool_call: dict[str, str]) -> str:
    p_dsml_template = """<{dsml_token}parameter name="{key}" string="{is_str}">{value}</{dsml_token}parameter>"""
    P_dsml_strs = []
    if isinstance(tool_call["arguments"], str):
        arguments = json.loads(tool_call["arguments"])
    else:
        arguments = tool_call["arguments"]

    for k, v in arguments.items():
        p_dsml_str = p_dsml_template.format(
            dsml_token=dsml_token,
            key=k,
            is_str="true" if isinstance(v, str) else "false",
            value=v if isinstance(v, str) else to_json(v),
        )

        P_dsml_strs.append(p_dsml_str)

    return "\n".join(P_dsml_strs)


def render_tools(tools: list[dict[str, str | dict[str, Any]]]) -> str:
    tools_json = [to_json(t) for t in tools]

    return TOOLS_SYSTEM_TEMPLATE.format(
        tool_schemas="\n".join(tools_json),
        dsml_token=dsml_token,
        thinking_start_token=thinking_start_token,
        thinking_end_token=thinking_end_token,
    )


def find_last_user_index(messages: list[dict[str, Any]]) -> int:
    last_user_index = -1
    for idx in range(len(messages) - 1, -1, -1):
        if messages[idx].get("role") in ["user", "developer"]:
            last_user_index = idx
            break
    return last_user_index


def render_transition(opens_thinking: bool) -> str:
    return "<｜Assistant｜>" + (
        thinking_start_token if opens_thinking else thinking_end_token
    )


def render_message(
    index: int,
    messages: list[dict[str, Any]],
    thinking_mode: str,
    last_user_idx: int | None = None,
    last_assistant_idx: int | None = None,
    add_generation_prompt: bool = True,
    continue_final_message: bool = False,
) -> tuple[str, str]:
    """Render one message and the transition to the turn that follows it."""
    if not (0 <= index < len(messages)):
        raise ValueError(
            f"Index {index} out of range for messages list of length {len(messages)}"
        )
    if thinking_mode not in ["chat", "thinking"]:
        raise ValueError(f"Invalid thinking_mode `{thinking_mode}`")

    last_user_idx = (
        find_last_user_index(messages) if last_user_idx is None else last_user_idx
    )

    prompt = ""
    transition = ""
    msg = messages[index]

    role = msg.get("role")
    content = msg.get("content")
    tools = msg.get("tools")
    response_format = msg.get("response_format")
    tool_calls = msg.get("tool_calls")
    reasoning = msg.get("reasoning")
    is_prefix = msg.get("prefix", False)

    if tools:
        tools = tools_from_openai_format(tools)
    if tool_calls:
        tool_calls = tool_calls_from_openai_format(tool_calls)

    if role == "system":
        prompt += system_msg_template.format(content=content or "")
        if tools:
            prompt += "\n\n" + render_tools(tools)

        if response_format:
            prompt += "\n\n" + response_format_template.format(
                schema=to_json(response_format)
            )

    elif role == "developer":
        if not content:
            raise ValueError(f"Invalid message for role `{role}`: {msg}")
        content_developer = ""
        if tools:
            content_developer += "\n\n" + render_tools(tools)

        if response_format:
            content_developer += "\n\n" + response_format_template.format(
                schema=to_json(response_format)
            )

        content_developer += f"\n\n# The user's message is: {content}"

        prompt += user_msg_template.format(content=content_developer)
        if add_generation_prompt:
            opens_thinking = index == last_user_idx and thinking_mode == "thinking"
            transition = render_transition(opens_thinking)

    elif role == "user":
        prompt += user_msg_template.format(content=content)

        if add_generation_prompt:
            opens_thinking = index == last_user_idx and thinking_mode == "thinking"
            transition = render_transition(opens_thinking)

    elif role == "tool":
        if last_assistant_idx is not None:
            prev_assistant_idx = last_assistant_idx
            assistant_msg = messages[prev_assistant_idx]
        else:
            prev_assistant_idx = index - 1
            assistant_msg = messages[prev_assistant_idx]
            while prev_assistant_idx >= 0 and assistant_msg.get("role") == "tool":
                prev_assistant_idx -= 1
                assistant_msg = messages[prev_assistant_idx]

        if not (
            index == 0
            or prev_assistant_idx >= 0
            and assistant_msg.get("role") == "assistant"
        ):
            raise ValueError(f"Invalid messages at {index}:\n{assistant_msg}")

        tool_call_order = index - prev_assistant_idx
        assistant_tool_calls = assistant_msg.get("tool_calls")
        if not (assistant_tool_calls and len(assistant_tool_calls) >= tool_call_order):
            raise ValueError("No tool calls but found tool output")

        if tool_call_order == 1:
            prompt += "\n\n<function_results>"

        prompt += tool_output_template.format(content=content)

        if tool_call_order == len(assistant_tool_calls):
            prompt += "\n</function_results>"

            if index >= last_user_idx and thinking_mode == "thinking":
                transition = "\n\n" + thinking_start_token
            else:
                transition = "\n\n" + thinking_end_token

    elif role == "assistant":
        prev_assistant_idx = index
        thinking_part = ""

        tool_calls_content = ""
        if tool_calls:
            tool_calls = [
                tool_call_template.format(
                    dsml_token=dsml_token,
                    name=tool_call.get("name"),
                    arguments=encode_arguments_to_dsml(tool_call),
                )
                for tool_call in tool_calls
            ]
            tool_calls_content += "\n\n" + tool_calls_template.format(
                dsml_token=dsml_token, tool_calls="\n".join(tool_calls)
            )

        summary_content = content or ""

        if thinking_mode == "thinking" and index > last_user_idx:
            if not (reasoning or tool_calls):
                raise ValueError(
                    f"ThinkingMode: {thinking_mode}, invalid message without reasoning/tool_calls `{msg}` after last user message"
                )
            thinking_part = thinking_template.format(reasoning=reasoning or "")
            if not (
                continue_final_message
                and index == len(messages) - 1
                and not summary_content
                and not tool_calls
            ):
                thinking_part += thinking_end_token

        if not tool_calls and is_prefix:
            prompt += summary_content
        elif continue_final_message and index == len(messages) - 1:
            prompt += assistant_msg_wo_eos_template.format(
                reasoning=thinking_part,
                content=summary_content,
                tool_calls=tool_calls_content,
            )
        else:
            prompt += assistant_msg_template.format(
                reasoning=thinking_part,
                content=summary_content,
                tool_calls=tool_calls_content,
            )
    else:
        raise ValueError(f"Invalid role: {role}")

    if (
        role in ("system", "assistant")
        and add_generation_prompt
        and index == len(messages) - 1
    ):
        transition = render_transition(thinking_mode == "thinking")

    return prompt, transition


def drop_thinking_messages(
    messages: list[dict[str, Any]], last_user_idx: int
) -> list[dict[str, Any]]:
    messages_wo_thinking: list[dict[str, Any]] = []
    for idx, msg in enumerate(messages):
        role = msg.get("role")
        if role in ["user", "system", "tool"] or idx >= last_user_idx:
            messages_wo_thinking.append(msg)
            continue

        elif role == "assistant":
            msg_wo_thinking = copy.copy(msg)
            msg_wo_thinking.pop("reasoning", None)
            messages_wo_thinking.append(msg_wo_thinking)

    return messages_wo_thinking


def encode_messages(
    messages: list[dict[str, Any]],
    thinking_mode: str,
    context: list[dict[str, Any]] | None = None,
    drop_thinking: bool = True,
    add_default_bos_token: bool = True,
    add_generation_prompt: bool = True,
    continue_final_message: bool = False,
) -> str:
    if continue_final_message:
        add_generation_prompt = False
        if not messages or messages[-1].get("role") != "assistant":
            raise ValueError(
                "Cannot set `continue_final_message` to True when the "
                "last message is not from the assistant."
            )

    context = context if context else []
    full_messages = context + messages

    prompt = bos_token if add_default_bos_token and len(context) == 0 else ""

    if thinking_mode == "thinking" and drop_thinking:
        last_user_idx = find_last_user_index(full_messages)
        full_messages = drop_thinking_messages(full_messages, last_user_idx)

    last_user_idx = find_last_user_index(full_messages)

    last_turn_idx = max(
        (i for i, msg in enumerate(full_messages) if msg.get("role") != "system"),
        default=-1,
    )
    last_assistant_idx: int | None = None
    transition = ""
    for idx in range(len(messages)):
        message_idx = idx + len(context)
        role = full_messages[message_idx].get("role")
        if role == "assistant":
            last_assistant_idx = message_idx
        message_prompt, message_transition = render_message(
            message_idx,
            full_messages,
            thinking_mode=thinking_mode,
            last_user_idx=last_user_idx,
            last_assistant_idx=last_assistant_idx,
            add_generation_prompt=(
                message_idx < last_turn_idx or add_generation_prompt
            ),
            continue_final_message=(
                continue_final_message and message_idx + 1 == len(full_messages)
            ),
        )
        # A system turn stays on the input side of the pending transition.
        if role == "system":
            prompt += message_prompt
            transition = transition or message_transition
        else:
            prompt += transition + message_prompt
            transition = message_transition

    return prompt + transition
