# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MiniMax M3 parser for namespace-delimited XML-style tool calls.

MiniMax M3 prefixes every structural tag with the `]<]minimax[>[` marker::

    ]<]minimax[>[<tool_call>
    ]<]minimax[>[<invoke name="create_order">
    ]<]minimax[>[<user_id>42]<]minimax[>[</user_id>
    ]<]minimax[>[<items>
    ]<]minimax[>[<item>]<]minimax[>[<sku>book-001]<]minimax[>[</sku>]<]minimax[>[</item>
    ]<]minimax[>[</items>
    ]<]minimax[>[</invoke>
    ]<]minimax[>[</tool_call>

Each `<invoke>` becomes one tool call. Parameters are elements named after
the argument and may nest: an element holding child elements becomes an
object, or an array when its schema says so (the chat template renders list
items as `<item>`). Arguments are emitted once the whole `<invoke>` is
parsed. Reasoning is handled by `MiniMaxM3ReasoningParser`.

Unmatched parameter closing tags are ignored. Open parameters are closed at
their ancestor's closing tag or at the end of the parseable invoke body.
Declared siblings can be recovered from an unclosed top-level scalar.
Exceeding the depth limit discards the open parameter and logs a warning.
"""

from __future__ import annotations

import functools
import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from vllm.logger import init_logger
from vllm.parser.engine.events import EventType
from vllm.parser.engine.parser_engine import ParserEngine
from vllm.parser.engine.parser_engine_config import (
    ParserEngineConfig,
    ParserState,
    Transition,
)
from vllm.tool_parsers.utils import (
    coerce_to_schema_type,
    extract_types_from_schema,
    find_tool_properties,
)

if TYPE_CHECKING:
    from vllm.entrypoints.generate.base.protocol import ExtractedToolCallInformation
    from vllm.entrypoints.openai.chat_completion.protocol import (
        ChatCompletionRequest,
    )
    from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
    from vllm.tokenizers import TokenizerLike
    from vllm.tool_parsers.abstract_tool_parser import Tool

logger = init_logger(__name__)

NAMESPACE = "]<]minimax[>["
TOOL_CALL_START = f"{NAMESPACE}<tool_call>"
TOOL_CALL_END = f"{NAMESPACE}</tool_call>"
INVOKE_PREFIX_DQ = f'{NAMESPACE}<invoke name="'
INVOKE_PREFIX_SQ = f"{NAMESPACE}<invoke name='"
INVOKE_PREFIX_UNQUOTED = f"{NAMESPACE}<invoke name="
INVOKE_END = f"{NAMESPACE}</invoke>"
NAME_END_DQ = '">'
NAME_END_SQ = "'>"
NAME_END_UNQUOTED = ">"
ELEMENT_START = f"{NAMESPACE}<"
MIXED_TEXT_FIELD = "$text"
MAX_ELEMENT_DEPTH = 128

# An element value: its text, or its ``(name, value)`` children in order.
_Element = str | list[tuple[str, "_Element"]]


@dataclass(slots=True)
class _OpenElement:
    name: str
    text_parts: list[str] = field(default_factory=list)
    children: list[tuple[str, _Element]] = field(default_factory=list)
    text_parts_before_children: int = 0

    def recover_siblings(
        self, properties: dict[str, Any]
    ) -> list[tuple[str, _Element]] | None:
        schema = properties.get(self.name)
        if not self.children or not isinstance(schema, dict):
            return None
        if schema.get("type") not in ("string", "integer", "number", "boolean", "null"):
            return None
        if any(name not in properties for name, _ in self.children):
            return None
        split = self.text_parts_before_children
        if any(part.strip() for part in self.text_parts[split:]):
            return None
        return [(self.name, "".join(self.text_parts[:split])), *self.children]

    def finish(self) -> tuple[str, _Element]:
        body_text = "".join(self.text_parts)
        if not self.children:
            return self.name, body_text
        if body_text.strip():
            # Keep mixed text under a reserved field that no child uses.
            field_name = MIXED_TEXT_FIELD
            child_names = {name for name, _ in self.children}
            while field_name in child_names:
                field_name = "$" + field_name
            self.children.append((field_name, body_text))
        return self.name, self.children


def _parse_invoke_params(
    raw_args: str, properties: dict[str, Any] | None = None
) -> list[tuple[str, _Element]]:
    """Parse one `<invoke>` body, repairing mismatched parameter tags."""
    params: list[tuple[str, _Element]] = []
    stack: list[_OpenElement] = []
    stray_closers = ancestor_repairs = 0
    depth_exceeded = False
    stop_reason = None
    pos = 0

    def close_element() -> None:
        element = stack.pop().finish()
        if stack:
            parent = stack[-1]
            if not parent.children:
                parent.text_parts_before_children = len(parent.text_parts)
            parent.children.append(element)
        else:
            params.append(element)

    while True:
        if stack:
            marker = raw_args.find(NAMESPACE, pos)
            if marker < 0:
                stack[-1].text_parts.append(raw_args[pos:])
                break
            stack[-1].text_parts.append(raw_args[pos:marker])
        else:
            while pos < len(raw_args) and raw_args[pos].isspace():
                pos += 1
            marker = pos

        if not raw_args.startswith(ELEMENT_START, marker):
            if not stack and marker < len(raw_args):
                stop_reason = "Unexpected text while parsing"
            break
        name_start = marker + len(ELEMENT_START)
        name_end = raw_args.find(">", name_start)
        if name_end <= name_start:
            break
        name = raw_args[name_start:name_end]
        pos = name_end + 1

        if name.startswith("/"):
            closing_name = name[1:]
            for index in range(len(stack) - 1, -1, -1):
                if stack[index].name == closing_name:
                    ancestor_repairs += len(stack) - index - 1
                    while len(stack) > index:
                        close_element()
                    break
            else:
                stray_closers += 1
        elif not name.strip():
            break
        elif len(stack) >= MAX_ELEMENT_DEPTH:
            depth_exceeded = True
            stop_reason = "Depth limit exceeded while parsing"
            break
        else:
            stack.append(_OpenElement(name))

    end_repairs = 0 if depth_exceeded else len(stack)
    recovered_siblings = 0
    if end_repairs:
        for _ in range(end_repairs - 1):
            close_element()
        root = stack.pop()
        recovered = root.recover_siblings(properties or {})
        if recovered is None:
            params.append(root.finish())
        else:
            params.extend(recovered)
            recovered_siblings = len(recovered) - 1

    if stray_closers or ancestor_repairs or end_repairs or stop_reason:
        logger.warning(
            "%s MiniMax M3 tool arguments (ignored closing tags: %d, "
            "elements closed before ancestor: %d, elements closed at end: %d, "
            "recovered sibling parameters: %d). Kept %d parameters "
            "(up to eight names: %r).",
            stop_reason or "Repaired",
            stray_closers,
            ancestor_repairs,
            end_repairs,
            recovered_siblings,
            len(params),
            [name[:64] for name, _ in params[:8]],
        )
    return params


def _container_schema(schema: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    """Return the first `array` or `object` alternative of `schema`."""
    types = schema.get("type")
    for kind in ("array", "object"):
        if types == kind or (isinstance(types, list) and kind in types):
            return kind, schema
    if types is None:
        if "items" in schema:
            return "array", schema
        if "properties" in schema or "additionalProperties" in schema:
            return "object", schema
    for choice_field in ("anyOf", "oneOf"):
        for choice in schema.get(choice_field) or ():
            if isinstance(choice, dict) and (found := _container_schema(choice)):
                return found
    return None


def _convert_element(value: _Element, schema: Any) -> Any:
    if not isinstance(schema, dict):
        schema = None
    container = _container_schema(schema) if schema is not None else None

    if isinstance(value, str):
        if schema is None:
            return value
        types = extract_types_from_schema(schema)
        # The template renders an empty list or dict as an empty element.
        if container is not None and "string" not in types and not value.strip():
            return [] if container[0] == "array" else {}
        return coerce_to_schema_type(value, types)

    if container is not None and container[0] == "array":
        items = container[1].get("items")
        return [_convert_element(child, items) for _, child in value]
    return _convert_object(value, container[1] if container is not None else None)


def _convert_object(
    elements: list[tuple[str, _Element]], schema: dict[str, Any] | None
) -> dict[str, Any]:
    """Convert named elements to an object; repeated names collect into a list."""
    properties = (schema or {}).get("properties") or {}
    additional = (schema or {}).get("additionalProperties")
    result: dict[str, Any] = {}
    repeated: set[str] = set()
    for name, element in elements:
        converted = _convert_element(element, properties.get(name, additional))
        if name not in result:
            result[name] = converted
        elif name in repeated:
            result[name].append(converted)
        else:
            result[name] = [result[name], converted]
            repeated.add(name)
    return result


def _minimax_m3_arg_converter(
    raw_args: str,
    partial: bool,
    properties: dict[str, Any] | None = None,
) -> str:
    params = _parse_invoke_params(raw_args, properties)
    arguments = _convert_object(params, {"properties": properties or {}})
    return json.dumps(arguments, ensure_ascii=False)


@functools.cache
def minimax_m3_config() -> ParserEngineConfig:
    return ParserEngineConfig(
        name="minimax_m3",
        initial_state=ParserState.CONTENT,
        terminals={
            "TOOL_START": TOOL_CALL_START,
            "TOOL_END": TOOL_CALL_END,
            "INVOKE_PREFIX_DQ": INVOKE_PREFIX_DQ,
            "INVOKE_PREFIX_SQ": INVOKE_PREFIX_SQ,
            "INVOKE_PREFIX_UNQUOTED": INVOKE_PREFIX_UNQUOTED,
            "INVOKE_END": INVOKE_END,
            "NAME_END_DQ": NAME_END_DQ,
            "NAME_END_SQ": NAME_END_SQ,
            "NAME_END_UNQUOTED": NAME_END_UNQUOTED,
        },
        transitions={
            (ParserState.CONTENT, "TOOL_START"): Transition(
                ParserState.TOOL_PREAMBLE,
                (),
            ),
            **{
                (state, terminal): Transition(
                    ParserState.TOOL_NAME,
                    (EventType.TOOL_CALL_START,),
                )
                for state in (ParserState.TOOL_PREAMBLE, ParserState.TOOL_BETWEEN)
                for terminal in (
                    "INVOKE_PREFIX_DQ",
                    "INVOKE_PREFIX_SQ",
                    "INVOKE_PREFIX_UNQUOTED",
                )
            },
            **{
                (ParserState.TOOL_NAME, terminal): Transition(
                    ParserState.TOOL_ARGS,
                    (),
                )
                for terminal in ("NAME_END_DQ", "NAME_END_SQ", "NAME_END_UNQUOTED")
            },
            # Nested parameter elements are argument text; only the invoke
            # closer ends the call.
            (ParserState.TOOL_ARGS, "INVOKE_END"): Transition(
                ParserState.TOOL_BETWEEN,
                (EventType.TOOL_CALL_END,),
            ),
            # The tool block ends the message: stay in TOOL_BETWEEN so any
            # text after it is dropped.
            (ParserState.TOOL_PREAMBLE, "TOOL_END"): Transition(
                ParserState.TOOL_BETWEEN,
                (),
            ),
            (ParserState.TOOL_BETWEEN, "TOOL_END"): Transition(
                ParserState.TOOL_BETWEEN,
                (),
            ),
        },
        arg_converter=_minimax_m3_arg_converter,
        # Emit arguments once per `<invoke>`: converted values are not
        # prefix-stable while elements arrive, e.g. a repeated parameter name
        # turns an already streamed scalar into a list.
        stream_arg_deltas=False,
        tool_args_json=False,
        strip_content_whitespace_with_tools=False,
    )


class MinimaxM3Parser(ParserEngine):
    """MiniMax M3 tool-call parser backed by the declarative parser engine."""

    def __init__(
        self,
        tokenizer: TokenizerLike,
        tools: list[Tool] | None = None,
        **kwargs,
    ) -> None:
        kwargs.setdefault("parser_engine_config", minimax_m3_config())
        super().__init__(tokenizer, tools, **kwargs)
        self._arg_converter = self._convert_args

    def adjust_request(
        self, request: ChatCompletionRequest | ResponsesRequest
    ) -> ChatCompletionRequest | ResponsesRequest:
        # The M3 markers are non-special added tokens, so they decode with
        # special tokens skipped.
        return request

    def extract_tool_calls(
        self,
        model_output: str,
        request: ChatCompletionRequest | ResponsesRequest,
    ) -> ExtractedToolCallInformation:
        self._check_skip_tool_parsing(request)
        _, content, tool_calls = self._single_pass_parse(model_output, [])
        tool_calls.content = content
        return tool_calls

    def _flush_arg_converter(self, idx: int) -> str | None:
        # Stream finalization can repeat the end event for an emitted invoke.
        if not self._stream_arg_deltas and self._tool_slots[idx].streamed_json:
            return None
        return super()._flush_arg_converter(idx)

    def _convert_args(self, raw_args: str, partial: bool) -> str:
        func_name = next(
            (slot.name for slot in self._tool_slots if slot.args == raw_args), ""
        )
        properties = find_tool_properties(self._tools, func_name.strip())
        return _minimax_m3_arg_converter(raw_args, partial, properties)
