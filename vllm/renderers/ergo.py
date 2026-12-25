# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo chat renderer: messages are encoded straight to token ids.

A turn is `<label><ctrl0>body<ctrl100>`, turns are joined by a newline, and
the generation header opens an assistant turn in reasoning.
"""

import json
from collections.abc import Mapping, Sequence
from typing import Any

from vllm.config import VllmConfig
from vllm.renderers.chat_utils import (
    ChatCompletionMessageParam,
    ConversationMessage,
    parse_chat_messages,
    parse_chat_messages_async,
)
from vllm.tokenizers.ergo import (
    FUNCTION_END,
    FUNCTION_START,
    INTERACTION_END,
    INTERACTION_START,
    REASONING_END,
    REASONING_START,
    ErgoTokenizer,
    resolve_thinking,
)
from vllm.utils.async_utils import make_async

from .base import BaseRenderer
from .inputs import DictPrompt
from .inputs.preprocess import parse_dec_only_prompt
from .params import ChatParams

DEFAULT_SYSTEM_PROMPT = (
    "You are Ergo, a model built by Amazon. You are a helpful agent that is good "
    "at everything. Do not present yourself as a real human being; act as a "
    "helpful assistant."
)
_LABELS = {
    "system": "System",
    "developer": "System",
    "user": "User",
    "assistant": "Assistant",
    "tool": "CodeExecutor",
    "function": "CodeExecutor",
}
# Text-bearing content part types and the key holding their text, as in
# vllm/renderers/chat_utils/chat_message.py.
_TEXT_PART_KEYS = {
    "text": "text",
    "input_text": "text",
    "output_text": "text",
    "refusal": "refusal",
}


def _text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts = []
    for part in content:
        part_type = part.get("type") if isinstance(part, dict) else None
        if part_type not in _TEXT_PART_KEYS:
            raise ValueError(
                "Ergo chat messages accept only text content parts, "
                f"got type {part_type!r}"
            )
        parts.append(part[_TEXT_PART_KEYS[part_type]])
    return "".join(parts)


def _tool_definition(tool: Mapping[str, Any]) -> dict[str, Any]:
    """Keep the name, description and full parameters schema in client key
    order, adding only a missing root `type` (first) and `properties` (after
    `type`)."""
    function = tool.get("function", tool)
    name = function.get("name")
    parameters = function.get("parameters")
    if parameters is None:
        parameters = {}
    if not isinstance(parameters, Mapping):
        raise ValueError(f"tool {name!r}: parameters must be a JSON object")
    if "type" not in parameters:
        parameters = {"type": "object", **parameters}
    if "properties" not in parameters:
        items = list(parameters.items())
        at = list(parameters).index("type") + 1
        parameters = dict([*items[:at], ("properties", {}), *items[at:]])
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": function.get("description") or "",
            "parameters": dict(parameters),
        },
    }


def _tool_definitions_block(tools: Sequence[Mapping[str, Any]]) -> str:
    payload = json.dumps(
        [_tool_definition(tool) for tool in tools],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return f"\nThe tool definition is:\n\n```json\n{payload}\n```"


def _order_tool_results(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Order each run of tool results after an assistant turn by the position
    of its call; unmatched results go last."""
    ordered: list[dict[str, Any]] = []
    i = 0
    while i < len(messages):
        message = messages[i]
        ordered.append(message)
        i += 1
        if message.get("role") != "assistant" or not message.get("tool_calls"):
            continue
        call_ids = [call.get("id") for call in message["tool_calls"]]
        end = i
        while end < len(messages) and messages[end].get("role") in ("tool", "function"):
            end += 1

        def position(result: dict[str, Any], call_ids=call_ids) -> int:
            call_id = result.get("tool_call_id")
            return call_ids.index(call_id) if call_id in call_ids else len(call_ids)

        ordered.extend(sorted(messages[i:end], key=position))
        i = end
    return ordered


def _tool_call_payload(call: dict[str, Any]) -> str:
    function = call["function"]
    arguments = function.get("arguments")
    if arguments is None:
        arguments = {}
    elif isinstance(arguments, str):
        arguments = json.loads(arguments) if arguments.strip() else {}
    if not isinstance(arguments, dict):
        raise ValueError("Ergo tool-call arguments must be a JSON object")
    return json.dumps(
        {"name": function["name"], "arguments": arguments},
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _continues_assistant(
    messages: list[ChatCompletionMessageParam], continue_final_message: bool
) -> bool:
    return (
        continue_final_message
        and bool(messages)
        and messages[-1].get("role") == "assistant"
    )


def encode_ergo_messages(
    messages: list[ChatCompletionMessageParam],
    tokenizer: ErgoTokenizer,
    *,
    tools: list[dict[str, Any]] | None = None,
    thinking: bool = True,
    add_generation_prompt: bool = True,
    continue_final_message: bool = False,
) -> list[int]:
    ctrl = tokenizer.control_ids

    def enc(text: str) -> list[int]:
        return tokenizer.encode(text, add_special_tokens=False)

    msgs: list[dict[str, Any]] = [dict(m) for m in messages]  # type: ignore[arg-type]
    if not any(m.get("role") in ("system", "developer") for m in msgs):
        msgs.insert(0, {"role": "system", "content": DEFAULT_SYSTEM_PROMPT})
    msgs = _order_tool_results(msgs)
    continuing = _continues_assistant(messages, continue_final_message)

    tool_block = _tool_definitions_block(tools) if tools else None
    ids: list[int] = []
    for i, msg in enumerate(msgs):
        role = msg.get("role")
        if role not in _LABELS:
            raise ValueError(f"Ergo chat does not support role {role!r}")
        if i > 0:
            ids += enc("\n")
        ids += enc(_LABELS[role])
        ids.append(ctrl[INTERACTION_START])
        if role == "assistant":
            reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
            ids.append(ctrl[REASONING_START])
            ids += enc(reasoning)
            ids.append(ctrl[REASONING_END])
            ids += enc(_text(msg.get("content")))
            for call in msg.get("tool_calls") or []:
                ids.append(ctrl[FUNCTION_START])
                ids += enc(_tool_call_payload(call))
                ids.append(ctrl[FUNCTION_END])
        else:
            text = _text(msg.get("content"))
            if tool_block is not None and role in ("system", "developer"):
                # One string, so a system prompt ending in "\n" merges with
                # the block's leading "\n" as in training.
                text += tool_block
                tool_block = None
            ids += enc(text)
        if not (continuing and i == len(msgs) - 1):
            ids.append(ctrl[INTERACTION_END])

    if continuing or not add_generation_prompt:
        return ids
    ids += enc("\nAssistant")
    ids += [ctrl[INTERACTION_START], ctrl[REASONING_START]]
    if not thinking:
        ids.append(ctrl[REASONING_END])
    return ids


class ErgoRenderer(BaseRenderer[ErgoTokenizer]):
    def __init__(self, config: VllmConfig, tokenizer: ErgoTokenizer | None) -> None:
        super().__init__(config, tokenizer)
        self._render_async = make_async(self._render, executor=self._executor)

    def continues_chat_message(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
    ) -> bool:
        return _continues_assistant(messages, params.continue_final_message)

    def _render(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
    ) -> list[int]:
        kwargs = params.chat_template_kwargs
        try:
            return encode_ergo_messages(
                messages,
                self.get_tokenizer(),
                tools=kwargs.get("tools"),
                thinking=resolve_thinking(kwargs),
                add_generation_prompt=params.add_generation_prompt,
                continue_final_message=params.continue_final_message,
            )
        except (TypeError, KeyError) as e:
            raise ValueError(f"Invalid Ergo chat request: {e}") from e

    def get_eos_token_id(self) -> int | None:
        # A chat turn ends with <ctrl100>; the config's EOS still stops via
        # the generation config.
        tokenizer = self.tokenizer
        if isinstance(tokenizer, ErgoTokenizer):
            return tokenizer.control_ids[INTERACTION_END]
        return super().get_eos_token_id()

    def render_messages(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
    ) -> tuple[list[ConversationMessage], DictPrompt]:
        conversation, _, _ = parse_chat_messages(
            messages,
            self.model_config,
            content_format="string",
            media_io_kwargs=params.media_io_kwargs,
            mm_processor_kwargs=params.mm_processor_kwargs,
        )
        return conversation, parse_dec_only_prompt(self._render(messages, params))

    async def render_messages_async(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
    ) -> tuple[list[ConversationMessage], DictPrompt]:
        conversation, _, _ = await parse_chat_messages_async(
            messages,
            self.model_config,
            content_format="string",
            media_io_kwargs=params.media_io_kwargs,
            mm_processor_kwargs=params.mm_processor_kwargs,
        )
        token_ids = await self._render_async(messages, params)
        return conversation, parse_dec_only_prompt(token_ids)
