# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi K2 parser for reasoning and tool calls.

Kimi K2 tool call format::

    <|tool_calls_section_begin|>
    <|tool_call_begin|>functions.get_weather:0
    <|tool_call_argument_begin|>{"city": "Tokyo"}<|tool_call_end|>
    <|tool_calls_section_end|>

The header before `<|tool_call_argument_begin|>` is Kimi's native tool
call id. The function name is the final component before `:N`.
"""

from __future__ import annotations

import enum
import functools
import json
from collections.abc import Sequence
from typing import TYPE_CHECKING

import regex as re

from vllm.entrypoints.generate.base.protocol import DeltaFunctionCall, DeltaToolCall
from vllm.parser.engine.events import EventType
from vllm.parser.engine.parser_engine import ParserEngine
from vllm.parser.engine.parser_engine_config import (
    ParserEngineConfig,
    ParserState,
    Transition,
)
from vllm.tool_parsers.utils import extract_types_from_schema, find_tool_properties

if TYPE_CHECKING:
    from vllm.entrypoints.openai.chat_completion.protocol import (
        ChatCompletionRequest,
    )
    from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
    from vllm.tokenizers import TokenizerLike
    from vllm.tool_parsers.abstract_tool_parser import Tool

THINK_START = "<think>"
THINK_END = "</think>"
TOOL_SECTION_START = "<|tool_calls_section_begin|>"
TOOL_SECTION_END = "<|tool_calls_section_end|>"
TOOL_CALL_START = "<|tool_call_begin|>"
TOOL_CALL_END = "<|tool_call_end|>"
TOOL_ARG_START = "<|tool_call_argument_begin|>"

_TOOL_ID_RE = re.compile(r"(?P<id>.+:\d+)")


_NULL_STRING = '"null"'
_UNICODE_ESCAPE_RE = re.compile(r"\\u([0-9a-fA-F]{4})")
_PARTIAL_ESCAPE_RE = re.compile(r"\\(u[0-9a-fA-F]{0,3})?$")


def _decode_unless_quote(match: re.Match[str]) -> str:
    char = chr(int(match[1], 16))
    return match[0] if char == '"' else char


def _lowered_without_unicode_escapes(raw_value: str) -> str:
    complete = _PARTIAL_ESCAPE_RE.sub("", raw_value)
    return _UNICODE_ESCAPE_RE.sub(_decode_unless_quote, complete).lower()


def _is_utf8_encodable(text: str) -> bool:
    try:
        text.encode()
    except UnicodeEncodeError:
        return False
    return True


def _is_unchanged_by_coercion(first_char: str, schema: dict) -> bool:
    if first_char == '"':
        return set(extract_types_from_schema(schema)) == {"string"}
    if first_char == "[":
        return not isinstance(schema.get("items"), dict)
    if first_char == "{":
        return not isinstance(schema.get("properties"), dict)
    return False


class _ValuePhase(enum.Enum):
    KEY = enum.auto()
    BEFORE_VALUE = enum.auto()
    VALUE = enum.auto()


class _ArgTypeRewriter:
    def __init__(self, properties: dict) -> None:
        self._properties = properties
        self._depth = 0
        self._in_string = False
        self._escaped = False
        self._string: list[str] = []
        self._key: str | None = None
        self._phase = _ValuePhase.KEY
        self._held_schema: dict | None = None
        self._is_nullable_string = False
        self._pending: list[str] = []

    def feed(self, text: str) -> str:
        if not self._properties:
            return text
        return "".join(self._feed_char(char) for char in text)

    def flush(self) -> str:
        return self._take_pending()

    def _take_pending(self) -> str:
        pending = "".join(self._pending)
        self._pending.clear()
        self._held_schema = None
        return pending

    def _feed_char(self, char: str) -> str:
        if self._phase is _ValuePhase.BEFORE_VALUE and not char.isspace():
            self._start_value(char)
        released = ""
        at_top_level = self._depth == 1 and not self._in_string
        if self._phase is _ValuePhase.VALUE and at_top_level and char in ",}":
            released = self._end_value()
        self._track_structure(char)
        if self._held_schema is None:
            return released + char
        self._pending.append(char)
        if self._is_nullable_string:
            released += self._release_unless_null()
        return released

    def _start_value(self, first_char: str) -> None:
        self._phase = _ValuePhase.VALUE
        self._is_nullable_string = False
        schema = self._properties.get(self._key)
        if not isinstance(schema, dict) or _is_unchanged_by_coercion(
            first_char, schema
        ):
            return
        if first_char == '"':
            types = set(extract_types_from_schema(schema))
            self._is_nullable_string = types == {"string", "null"}
        self._held_schema = schema

    def _release_unless_null(self) -> str:
        lowered = _lowered_without_unicode_escapes("".join(self._pending))
        if not _NULL_STRING.startswith(lowered):
            self._is_nullable_string = False
            return self._take_pending()
        if lowered == _NULL_STRING:
            self._is_nullable_string = False
        return ""

    def _end_value(self) -> str:
        self._phase = _ValuePhase.KEY
        schema = self._held_schema
        if schema is None:
            return ""
        raw = self._take_pending()
        value = raw.rstrip()
        trailing_space = raw[len(value) :]
        try:
            coerced, changed = ParserEngine._coerce_value(json.loads(value), schema)
            if changed:
                rewritten = json.dumps(coerced, ensure_ascii=False)
                if _is_utf8_encodable(rewritten):
                    value = rewritten
        except (ValueError, RecursionError):
            pass
        return value + trailing_space

    def _track_structure(self, char: str) -> None:
        if self._in_string:
            self._track_string(char)
        elif char == '"':
            self._in_string = True
            self._string = [char]
        elif char in "{[":
            self._depth += 1
        elif char in "}]":
            self._depth -= 1
        elif char == ":" and self._depth == 1 and self._phase is _ValuePhase.KEY:
            self._phase = _ValuePhase.BEFORE_VALUE

    def _track_string(self, char: str) -> None:
        at_key = self._depth == 1 and self._phase is _ValuePhase.KEY
        if at_key:
            self._string.append(char)
        if self._escaped:
            self._escaped = False
        elif char == "\\":
            self._escaped = True
        elif char == '"':
            self._in_string = False
            if at_key:
                self._key = self._decode_key("".join(self._string))

    @staticmethod
    def _decode_key(raw_key: str) -> str | None:
        try:
            return json.loads(raw_key, strict=False)
        except ValueError:
            return None


@functools.cache
def kimi_k2_config(thinking: bool = True) -> ParserEngineConfig:
    reasoning_terminals = (
        {
            "THINK_START": THINK_START,
            "THINK_END": THINK_END,
        }
        if thinking
        else {}
    )
    reasoning_transitions = (
        {
            (ParserState.REASONING, "THINK_START"): Transition(
                ParserState.REASONING,
                (),
            ),
            (ParserState.REASONING, "THINK_END"): Transition(
                ParserState.CONTENT,
                (EventType.REASONING_END,),
            ),
            (ParserState.CONTENT, "THINK_END"): Transition(
                ParserState.CONTENT,
                (),
            ),
        }
        if thinking
        else {}
    )

    return ParserEngineConfig(
        name="kimi_k2",
        initial_state=ParserState.REASONING if thinking else ParserState.CONTENT,
        wait_for_reasoning=thinking,
        terminals={
            **reasoning_terminals,
            "TOOL_SECTION_START": TOOL_SECTION_START,
            "TOOL_SECTION_END": TOOL_SECTION_END,
            "TOOL_START": TOOL_CALL_START,
            "TOOL_END": TOOL_CALL_END,
            "ARG_START": TOOL_ARG_START,
        },
        token_id_terminals={
            **reasoning_terminals,
            "TOOL_SECTION_START": TOOL_SECTION_START,
            "TOOL_SECTION_END": TOOL_SECTION_END,
            "TOOL_START": TOOL_CALL_START,
            "TOOL_END": TOOL_CALL_END,
            "ARG_START": TOOL_ARG_START,
        },
        transitions={
            **reasoning_transitions,
            (ParserState.REASONING, "TOOL_SECTION_START"): Transition(
                ParserState.TOOL_PREAMBLE,
                (EventType.REASONING_END,),
            ),
            (ParserState.CONTENT, "TOOL_SECTION_START"): Transition(
                ParserState.TOOL_PREAMBLE,
                (),
            ),
            (ParserState.TOOL_PREAMBLE, "TOOL_START"): Transition(
                ParserState.TOOL_NAME,
                (EventType.TOOL_CALL_START,),
            ),
            (ParserState.TOOL_NAME, "ARG_START"): Transition(
                ParserState.TOOL_ARGS,
                (),
            ),
            (ParserState.TOOL_ARGS, "TOOL_END"): Transition(
                ParserState.TOOL_BETWEEN,
                (EventType.TOOL_CALL_END,),
            ),
            (ParserState.TOOL_ARGS, "TOOL_SECTION_END"): Transition(
                ParserState.TOOL_PREAMBLE,
                (EventType.TOOL_CALL_END,),
            ),
            (ParserState.TOOL_BETWEEN, "TOOL_START"): Transition(
                ParserState.TOOL_NAME,
                (EventType.TOOL_CALL_START,),
            ),
            # Keep the parser in a tool state after the section closes so
            # trailing model text after native tool calls is suppressed.
            (ParserState.TOOL_PREAMBLE, "TOOL_SECTION_END"): Transition(
                ParserState.TOOL_PREAMBLE,
                (),
            ),
            (ParserState.TOOL_BETWEEN, "TOOL_SECTION_END"): Transition(
                ParserState.TOOL_PREAMBLE,
                (),
            ),
        },
        stream_arg_deltas=True,
        tool_args_json=True,
        strip_trailing_reasoning_whitespace=True,
        drop_whitespace_only_content_before_tools=True,
        strip_content_whitespace_with_tools=False,
        validate_tool_names=False,
    )


class KimiK2Parser(ParserEngine):
    """Kimi K2 parser backed by the declarative parser engine."""

    def __init__(
        self,
        tokenizer: TokenizerLike,
        tools: list[Tool] | None = None,
        **kwargs,
    ) -> None:
        chat_kwargs = kwargs.get("chat_template_kwargs", {}) or {}
        thinking = chat_kwargs.get("thinking", None)
        enable_thinking = chat_kwargs.get("enable_thinking", None)
        self.thinking_enabled = (
            True
            if thinking is None and enable_thinking is None
            else bool(thinking) or bool(enable_thinking)
        )
        kwargs.setdefault(
            "parser_engine_config",
            kimi_k2_config(thinking=self.thinking_enabled),
        )
        super().__init__(tokenizer, tools, **kwargs)

        self._arg_rewriters: dict[int, _ArgTypeRewriter] = {}
        vocab = self.vocab
        self._start_token_id = vocab.get(THINK_START)
        self._end_token_id = vocab.get(THINK_END)
        self._tool_section_start_token_id = vocab.get(TOOL_SECTION_START)

    def _reset(self, initial_state: ParserState | None = None) -> None:
        super()._reset(initial_state)
        self._arg_rewriters = {}

    def _new_rewriter(self, func_name: str) -> _ArgTypeRewriter:
        return _ArgTypeRewriter(find_tool_properties(self._tools, func_name) or {})

    def _compute_arg_delta(self, idx: int, raw_delta: str) -> str | None:
        if idx not in self._arg_rewriters:
            self._arg_rewriters[idx] = self._new_rewriter(self._tool_slots[idx].name)
        return self._arg_rewriters[idx].feed(raw_delta) or None

    def _flush_arg_converter(self, idx: int) -> str | None:
        rewriter = self._arg_rewriters.get(idx)
        return (rewriter.flush() or None) if rewriter else None

    def _fix_arg_types(self, args_json: str, func_name: str, streamed: str = "") -> str:
        rewriter = self._new_rewriter(func_name)
        fixed = rewriter.feed(args_json) + rewriter.flush()
        return fixed if fixed.startswith(streamed) else args_json

    @staticmethod
    def _extract_tool_id_and_name(header: str | None) -> tuple[str | None, str | None]:
        if header is None:
            return None, None
        match = _TOOL_ID_RE.match(header.strip())
        if not match:
            return None, None

        tool_id = match.group("id").strip()
        tool_name = tool_id.split(":")[0].removeprefix("functions.")
        return tool_id, tool_name

    def _emit_name_delta(
        self,
        idx: int,
        deltas: list[DeltaToolCall],
        name: str | None,
    ) -> None:
        tool_id, tool_name = self._extract_tool_id_and_name(name)
        if not tool_name:
            if 0 <= idx < len(self._tool_slots):
                self._tool_slots[idx].name = ""
            return

        slot = self._tool_slots[idx]
        slot.id = tool_id or ""
        super()._emit_name_delta(idx, deltas, tool_name)

    def _handle_tool_end(self, event, deltas) -> None:
        idx = event.tool_index
        if 0 <= idx < len(self._tool_slots) and not self._tool_slots[idx].name_sent:
            tool_id, tool_name = self._extract_tool_id_and_name(
                self._tool_slots[idx].name
            )
            if tool_name:
                self._tool_slots[idx].id = tool_id or ""
                self._tool_slots[idx].name = tool_name
        super()._handle_tool_end(event, deltas)

    def _handle_arg_chunk(self, event, deltas) -> None:
        idx = event.tool_index
        name_sent_before = (
            0 <= idx < len(self._tool_slots) and self._tool_slots[idx].name_sent
        )
        super()._handle_arg_chunk(event, deltas)
        if (
            event.value
            and not name_sent_before
            and 0 <= idx < len(self._tool_slots)
            and self._tool_slots[idx].name_sent
            and self._emit_arg_deltas
            and (arguments := self._compute_arg_delta(idx, event.value))
        ):
            deltas.append(
                DeltaToolCall(
                    index=idx,
                    function=DeltaFunctionCall(arguments=arguments),
                )
            )

    def _extract_args_json(self, raw_args: str, func_name: str) -> str:
        return raw_args.strip() or "{}"

    def extract_content_ids(self, input_ids: list[int]) -> list[int]:
        if not self.thinking_enabled:
            return input_ids

        end_id = self._end_token_id
        if end_id is not None and end_id in input_ids:
            end_idx = len(input_ids) - 1 - input_ids[::-1].index(end_id)
            return input_ids[end_idx + 1 :]

        tool_section_id = self._tool_section_start_token_id
        if tool_section_id is not None and tool_section_id in input_ids:
            section_idx = len(input_ids) - 1 - input_ids[::-1].index(tool_section_id)
            return input_ids[section_idx:]

        return []

    def extract_reasoning(
        self,
        model_output: str,
        request: ChatCompletionRequest | ResponsesRequest,
    ) -> tuple[str | None, str | None]:
        if not self.thinking_enabled:
            return None, model_output
        return super().extract_reasoning(model_output, request)

    def count_reasoning_tokens(self, token_ids: Sequence[int]) -> int:
        if not self.thinking_enabled:
            return 0
        return super().count_reasoning_tokens(token_ids)
