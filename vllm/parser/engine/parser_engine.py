# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Parser engine base that handles both reasoning and tool call
extraction with a single `StreamingParserEngine`.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from functools import cached_property
from typing import TYPE_CHECKING, NamedTuple

import regex as re

from vllm.entrypoints.generate.base.protocol import (
    DeltaFunctionCall,
    DeltaMessage,
    DeltaToolCall,
    ExtractedToolCallInformation,
    FunctionCall,
    ToolCall,
)
from vllm.logger import init_logger
from vllm.parser.abstract_parser import Parser, StreamState
from vllm.parser.engine.events import EventType, SemanticEvent
from vllm.parser.engine.parser_engine_config import (
    ArgValueExtender,
    ParserEngineConfig,
    ParserState,
)
from vllm.parser.engine.streaming_parser_engine import StreamingParserEngine
from vllm.renderers.chat_utils import get_tool_call_id_type, make_tool_call_id
from vllm.tool_parsers.utils import (
    coerce_to_schema_type,
    extract_types_from_schema,
    find_tool_name,
    find_tool_properties,
)
from vllm.v1.token_buffer import rfind_tokens

if TYPE_CHECKING:
    from vllm.entrypoints.openai.chat_completion.protocol import (
        ChatCompletionRequest,
    )
    from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
    from vllm.tokenizers import TokenizerLike
    from vllm.tool_parsers.abstract_tool_parser import Tool

logger = init_logger(__name__)

_JSON_DECODER = json.JSONDecoder()
_JSON_WS_STR = " \t\n\r"
_JSON_WS = frozenset(_JSON_WS_STR)

_PHASE_EXPECT_KEY = 0
_PHASE_IN_KEY = 1
_PHASE_EXPECT_COLON = 2
_PHASE_EXPECT_VAL = 3
_PHASE_STREAM_STR = 4
_PHASE_BUFFER_VAL = 5
_PHASE_AFTER_STR_VAL = 6


def _skip_json_ws(s: str, idx: int) -> int:
    n = len(s)
    while idx < n and s[idx] in _JSON_WS_STR:
        idx += 1
    return idx


class _JsonStreamCursor:
    """Incremental frontier scanner for streaming verbatim JSON object args.

    Maintains top-level JSON object boundaries across deltas so streamable
    strings flush immediately, nested containers/coercible scalars buffer
    without re-parsing, and each top-level member is validated/coerced at most
    once when delimited by `,` or `}`.
    """

    __slots__ = (
        "_properties",
        "_string_keys",
        "started",
        "is_object",
        "closed",
        "failed",
        "_depth",
        "_in_string",
        "_escape",
        "_phase",
        "_seen_member",
        "_pending",
        "_key_parts",
        "_current_key",
        "_val_parts",
    )

    def __init__(
        self,
        properties: dict | None,
        string_keys: set[str] | None,
    ) -> None:
        self._properties = properties
        self._string_keys = string_keys
        self.started = False
        self.is_object = False
        self.closed = False
        self.failed = False
        self._depth = 0
        self._in_string = False
        self._escape = False
        self._phase = _PHASE_EXPECT_KEY
        self._seen_member = False
        self._pending: list[str] = []
        self._key_parts: list[str] = []
        self._current_key = ""
        self._val_parts: list[str] = []

    def _finish_buffered_value(self, out: list[str], delimiter: str) -> bool:
        raw_val = "".join(self._val_parts)
        self._val_parts.clear()
        val_text = raw_val.rstrip(_JSON_WS_STR)
        trailing_ws = raw_val[len(val_text) :]
        schema = (
            self._properties.get(self._current_key)
            if self._properties is not None
            else None
        )
        coerced = ParserEngine._coerce_member_json(val_text, schema)
        if coerced is None:
            self.failed = True
            return False
        if delimiter == ",":
            self._pending.append(coerced)
            if trailing_ws:
                self._pending.append(trailing_ws)
            self._pending.append(",")
            self._phase = _PHASE_EXPECT_KEY
            return True
        out.append(coerced)
        if trailing_ws:
            out.append(trailing_ws)
        out.append("}")
        self._depth = 0
        self.closed = True
        return True

    def feed(self, raw_delta: str) -> str:
        """Advance state by *raw_delta* and return any newly streamable JSON."""
        if not raw_delta or self.closed or self.failed:
            return ""
        if self.started and not self.is_object:
            return ""

        phase = self._phase
        if (
            phase == _PHASE_STREAM_STR
            and not self._escape
            and '"' not in raw_delta
            and "\\" not in raw_delta
        ):
            return raw_delta
        if (
            phase == _PHASE_BUFFER_VAL
            and self._depth > 1
            and self._in_string
            and not self._escape
            and '"' not in raw_delta
            and "\\" not in raw_delta
        ):
            self._val_parts.append(raw_delta)
            return ""

        out: list[str] = []
        for ch in raw_delta:
            if not self.started:
                if ch in _JSON_WS:
                    continue
                self.started = True
                if ch != "{":
                    self.is_object = False
                    return ""
                self.is_object = True
                self._depth = 1
                self._phase = _PHASE_EXPECT_KEY
                self._pending.append("{")
                continue

            phase = self._phase
            if phase == _PHASE_STREAM_STR:
                out.append(ch)
                if self._escape:
                    self._escape = False
                elif ch == "\\":
                    self._escape = True
                elif ch == '"':
                    self._in_string = False
                    self._phase = _PHASE_AFTER_STR_VAL
            elif phase == _PHASE_BUFFER_VAL:
                if self._in_string:
                    self._val_parts.append(ch)
                    if self._escape:
                        self._escape = False
                    elif ch == "\\":
                        self._escape = True
                    elif ch == '"':
                        self._in_string = False
                elif ch == '"':
                    self._val_parts.append(ch)
                    self._in_string = True
                elif ch in ("{", "["):
                    self._val_parts.append(ch)
                    self._depth += 1
                elif self._depth > 1:
                    self._val_parts.append(ch)
                    if ch in ("}", "]"):
                        self._depth -= 1
                elif ch == "," or ch == "}":
                    if not self._finish_buffered_value(out, ch):
                        return ""
                    if self.closed:
                        return "".join(out)
                elif ch == "]":
                    self.failed = True
                    return ""
                else:
                    self._val_parts.append(ch)
            elif phase == _PHASE_EXPECT_KEY:
                if ch in _JSON_WS:
                    self._pending.append(ch)
                elif ch == "}":
                    if self._seen_member:
                        self.failed = True
                        return ""
                    out.extend(self._pending)
                    self._pending.clear()
                    out.append("}")
                    self._depth = 0
                    self.closed = True
                    return "".join(out)
                elif ch == '"':
                    self._pending.append('"')
                    self._key_parts = ['"']
                    self._in_string = True
                    self._escape = False
                    self._phase = _PHASE_IN_KEY
                else:
                    self.failed = True
                    return ""
            elif phase == _PHASE_IN_KEY:
                self._pending.append(ch)
                self._key_parts.append(ch)
                if self._escape:
                    self._escape = False
                elif ch == "\\":
                    self._escape = True
                elif ch == '"':
                    self._in_string = False
                    key_raw = "".join(self._key_parts)
                    try:
                        key, key_end = _JSON_DECODER.raw_decode(key_raw)
                    except json.JSONDecodeError:
                        self.failed = True
                        return ""
                    if not isinstance(key, str) or key_end != len(key_raw):
                        self.failed = True
                        return ""
                    self._current_key = key
                    self._key_parts.clear()
                    self._phase = _PHASE_EXPECT_COLON
            elif phase == _PHASE_EXPECT_COLON:
                if ch in _JSON_WS:
                    self._pending.append(ch)
                elif ch == ":":
                    self._pending.append(":")
                    out.extend(self._pending)
                    self._pending.clear()
                    self._seen_member = True
                    self._phase = _PHASE_EXPECT_VAL
                else:
                    self.failed = True
                    return ""
            elif phase == _PHASE_EXPECT_VAL:
                if ch in _JSON_WS:
                    out.append(ch)
                elif ch == '"' and (
                    self._string_keys is None or self._current_key in self._string_keys
                ):
                    out.append('"')
                    self._in_string = True
                    self._escape = False
                    self._phase = _PHASE_STREAM_STR
                elif ch in (",", "}", "]"):
                    self.failed = True
                    return ""
                else:
                    self._val_parts = [ch]
                    self._phase = _PHASE_BUFFER_VAL
                    self._escape = False
                    if ch == '"':
                        self._in_string = True
                    elif ch in ("{", "["):
                        self._depth += 1
            elif phase == _PHASE_AFTER_STR_VAL:
                if ch in _JSON_WS:
                    self._pending.append(ch)
                elif ch == ",":
                    self._pending.append(",")
                    self._phase = _PHASE_EXPECT_KEY
                elif ch == "}":
                    out.extend(self._pending)
                    self._pending.clear()
                    out.append("}")
                    self._depth = 0
                    self.closed = True
                    return "".join(out)
                else:
                    self.failed = True
                    return ""

        return "".join(out) if out else ""

    def flush_pending(self) -> str | None:
        """Flush buffered partial suffix when the stream ends before `}`."""
        if not self._pending and not self._val_parts:
            return None
        remaining = "".join(self._pending) + "".join(self._val_parts)
        self._pending.clear()
        self._val_parts.clear()
        if not self._in_string:
            remaining = remaining.rstrip(_JSON_WS_STR)
        return remaining or None


class ReasoningEnd(NamedTuple):
    """Where reasoning ends in a token sequence."""

    offset: int  # index of the first end token, or the sequence length
    implicit: bool  # the end token is also content, e.g. a tool-call start


class ToolCallSlot:
    __slots__ = (
        "id",
        "name",
        "_args_parts",
        "_args_joined",
        "_args_len",
        "name_sent",
        "string_keys",
        "_streamed_parts",
        "_streamed_joined",
        "extend_open_value",
        "open_value_streams",
        "json_cursor",
        "_name_window",
        "_name_parts_seen",
        "_json_name",
    )

    def __init__(self) -> None:
        self.id: str = ""
        self.name: str = ""
        self._args_parts: list[str] = []
        self._args_joined: str | None = ""
        self._args_len: int = 0
        self.name_sent: bool = False
        self.string_keys: set[str] | None = None
        self._streamed_parts: list[str] = []
        self._streamed_joined: str | None = ""
        self.extend_open_value: ArgValueExtender | None = None
        self.open_value_streams: bool = False
        self.json_cursor: _JsonStreamCursor | None = None
        self._name_window = ""
        self._name_parts_seen = 0
        self._json_name: str | None = None

    @property
    def args(self) -> str:
        if self._args_joined is None:
            self._args_joined = "".join(self._args_parts)
        return self._args_joined

    def append_args(self, value: str) -> None:
        self._args_parts.append(value)
        self._args_len += len(value)
        self._args_joined = None

    def search_name(self, pattern: re.Pattern[str]) -> str | None:
        """Group 1 of the leftmost `pattern` match in the args, or `None`.

        Each call scans only the args appended since the last call, plus the
        tail where a partial match may still complete. The first match is
        kept as the slot's name for its lifetime, so every call must pass the
        same name pattern.
        """
        if self._json_name is None:
            text = self._name_window + "".join(
                self._args_parts[self._name_parts_seen :]
            )
            self._name_parts_seen = len(self._args_parts)
            m = pattern.search(text)
            if m is None:
                partial = pattern.search(text, partial=True)
                self._name_window = text[partial.start() :] if partial else ""
                return None
            self._json_name = m.group(1)
        return self._json_name

    @property
    def streamed_json(self) -> str:
        if self._streamed_joined is None:
            self._streamed_joined = "".join(self._streamed_parts)
        return self._streamed_joined

    @streamed_json.setter
    def streamed_json(self, value: str) -> None:
        self._streamed_parts = [value]
        self._streamed_joined = value

    def append_streamed(self, value: str) -> None:
        self._streamed_parts.append(value)
        self._streamed_joined = None


class ParserEngine(Parser):
    """A `Parser` backed by a single declarative engine config.

    Subclasses set the `ParserEngineConfig` in `__init__` to define the
    complete output format for a model (reasoning + tool calls).
    """

    _streaming_engine_cls: type[StreamingParserEngine] = StreamingParserEngine

    def __init__(
        self,
        tokenizer: TokenizerLike,
        tools: list[Tool] | None = None,
        *,
        parser_engine_config: ParserEngineConfig,
        model_config=None,
        **kwargs,
    ) -> None:
        self.model_tokenizer = tokenizer
        self._tools = tools
        self._stream_state = StreamState(
            tool_call_id_type=(
                get_tool_call_id_type(model_config)
                if model_config is not None
                else "random"
            ),
        )
        self._reasoning_parser = None
        self._tool_parser = None
        self.parser_engine_config = parser_engine_config
        self._engine = self._streaming_engine_cls(
            parser_engine_config, tokenizer, vocab=self.vocab
        )

        self._has_reasoning = (
            "THINK_END" in parser_engine_config.token_id_terminals
            or "THINK_START" in parser_engine_config.terminals
            or "THINK_END" in parser_engine_config.terminals
            or parser_engine_config.initial_state == ParserState.REASONING
        )
        self._reasoning_ended: bool = not self._has_reasoning
        self._prompt_closes_reasoning: bool = False
        self._streaming_initialized: bool = False
        self._prompt_streaming_prepared: bool = False

        self._tool_slots: list[ToolCallSlot] = []
        self._deferred_content: str = ""
        self._deferred_reasoning: str = ""
        self._content_has_nonws: bool = False
        self._suppress_tool_calls: bool = False
        # Off during a single-pass parse: `_build_extracted_result` converts
        # each call's raw arguments once, so argument deltas would go unused.
        self._emit_arg_deltas: bool = True

        self._arg_converter = parser_engine_config.arg_converter
        self._complete_tool_call_validator = (
            parser_engine_config.complete_tool_call_validator
        )
        self._arg_structural_chars = parser_engine_config.arg_structural_chars
        self._arg_value_extender = parser_engine_config.arg_value_extender
        self._incremental_json_args = parser_engine_config.incremental_json_args
        self._stream_arg_deltas = parser_engine_config.stream_arg_deltas
        self._strip_trailing_reasoning_ws = (
            parser_engine_config.strip_trailing_reasoning_whitespace
        )
        self._drop_ws_only_content_before_tools = (
            parser_engine_config.drop_whitespace_only_content_before_tools
        )
        self._strip_content_ws_with_tools = (
            parser_engine_config.strip_content_whitespace_with_tools
        )

        vocab = self.vocab
        self._reasoning_start_token_id: int | None = None
        self._reasoning_end_token_id: int | None = None

        start_text = parser_engine_config.token_id_terminals.get("THINK_START")
        end_text = parser_engine_config.token_id_terminals.get("THINK_END")
        if start_text:
            self._reasoning_start_token_id = vocab.get(start_text)
        if end_text:
            self._reasoning_end_token_id = vocab.get(end_text)
        self._turn_boundary_token_ids: frozenset[int] = frozenset(
            token_id
            for token in parser_engine_config.turn_boundary_tokens
            if (token_id := vocab.get(token)) is not None
        )
        self._reasoning_end_token_ids: frozenset[int] = (
            self._derive_reasoning_end_token_ids(parser_engine_config, vocab)
        )
        # The tokens is_reasoning_end looks for, newest first.
        self._reasoning_boundary_token_ids: frozenset[int | None] = frozenset(
            {
                *self._reasoning_end_token_ids,
                self._reasoning_start_token_id,
                *self._turn_boundary_token_ids,
            }
        )

    @property
    def reasoning_start_str(self) -> str | None:
        return self.parser_engine_config.terminal_literal("THINK_START")

    @property
    def reasoning_end_str(self) -> str | None:
        return self.parser_engine_config.terminal_literal("THINK_END")

    @cached_property
    def vocab(self) -> dict[str, int]:
        return self.model_tokenizer.get_vocab()

    # ── Engine lifecycle ──────────────────────────────────────────────

    @property
    def skip_tool_parsing(self) -> bool:
        return self._engine.skip_tool_parsing

    @skip_tool_parsing.setter
    def skip_tool_parsing(self, value: bool) -> None:
        self._engine.skip_tool_parsing = value

    @property
    def skip_reasoning_parsing(self) -> bool:
        return self._engine.skip_reasoning_parsing

    @skip_reasoning_parsing.setter
    def skip_reasoning_parsing(self, value: bool) -> None:
        self._engine.skip_reasoning_parsing = value

    @property
    def reasoning_ended(self) -> bool:
        return self._reasoning_ended

    def initialize_streaming(
        self,
        initial_state: ParserState | None = None,
    ) -> None:
        if not self._streaming_initialized:
            self._streaming_initialized = True
            self._reset(initial_state=initial_state)

    def set_prompt_token_ids(self, prompt_token_ids: Sequence[int]) -> None:
        """Start parsing in content when the prompt already closes reasoning,
        as with continue_final_message or a template that switches thinking
        off. Only configs with turn boundaries can tell a closed block in
        this turn from one in an earlier turn, so others are left as is.
        """
        self._prompt_closes_reasoning = (
            self.parser_engine_config.initial_state is ParserState.REASONING
            and bool(self._turn_boundary_token_ids)
            and self.is_reasoning_end(prompt_token_ids)
        )

    def adjust_initial_state_from_prompt(self, prompt_token_ids: Sequence[int]) -> None:
        """See `ReasoningParser.adjust_initial_state_from_prompt`."""
        return

    def finish_streaming(self) -> DeltaMessage | None:
        events = self._engine.finish()
        if events or self._deferred_content:
            return self._events_to_delta(events, finished=True)
        return None

    def _reset(self, initial_state: ParserState | None = None) -> None:
        prompt_closed = initial_state is None and self._prompt_closes_reasoning
        self._engine.reset(
            initial_state=ParserState.CONTENT if prompt_closed else initial_state
        )
        self._reasoning_ended = not self._has_reasoning or prompt_closed
        self._tool_slots.clear()
        self._deferred_content = ""
        self._deferred_reasoning = ""
        self._content_has_nonws = False
        self._prompt_streaming_prepared = False

    def adjust_request(
        self, request: ChatCompletionRequest | ResponsesRequest
    ) -> ChatCompletionRequest | ResponsesRequest:
        request.skip_special_tokens = False
        return request

    def _preprocess_feed(
        self,
        delta_text: str,
        delta_token_ids: Sequence[int],
    ) -> tuple[str, Sequence[int]]:
        return delta_text, delta_token_ids

    def _feed(
        self,
        delta_text: str,
        delta_token_ids: Sequence[int],
    ) -> list[SemanticEvent]:
        delta_text, delta_token_ids = self._preprocess_feed(delta_text, delta_token_ids)
        return self._engine.feed(delta_text, delta_token_ids)

    # ── Schema-aware type correction ─────────────────────────────────

    @staticmethod
    def _coerce_scalar(value: object, schema: dict) -> tuple[object, bool]:
        """Coerce a scalar JSON value according to its schema.

        Returns `(coerced_value, changed)`.
        """
        types = extract_types_from_schema(schema)
        if isinstance(value, str):
            coerced = coerce_to_schema_type(value, types)
            if coerced is not value:
                return coerced, True
            return value, False

        as_str = json.dumps(value, ensure_ascii=False)
        coerced = coerce_to_schema_type(as_str, types)
        if type(coerced) is not type(value) or coerced != value:
            return coerced, True
        return value, False

    @classmethod
    def _collect_value_edits(
        cls,
        s: str,
        val_start: int,
        val_end: int,
        val: object,
        schema: dict,
        edits: list[tuple[int, int, str]],
    ) -> None:
        if isinstance(val, dict):
            nested_props = schema.get("properties")
            if isinstance(nested_props, dict):
                cls._collect_object_edits(
                    s, val_start, nested_props, edits, allow_partial_tail=False
                )
            return

        if isinstance(val, list):
            items_schema = schema.get("items")
            if isinstance(items_schema, dict):
                cls._collect_array_edits(s, val_start, items_schema, edits)
            return

        coerced, changed = cls._coerce_scalar(val, schema)
        if changed:
            edits.append((val_start, val_end, json.dumps(coerced, ensure_ascii=False)))

    @classmethod
    def _collect_object_edits(
        cls,
        s: str,
        start: int,
        properties: dict,
        edits: list[tuple[int, int, str]],
        *,
        allow_partial_tail: bool,
    ) -> int | None:
        i = _skip_json_ws(s, start)
        if i >= len(s) or s[i] != "{":
            return None
        i = _skip_json_ws(s, i + 1)
        if i < len(s) and s[i] == "}":
            return i + 1

        while i < len(s):
            i = _skip_json_ws(s, i)
            if i >= len(s) or s[i] != '"':
                return None
            try:
                key, key_end = _JSON_DECODER.raw_decode(s, i)
            except json.JSONDecodeError:
                return None
            colon = _skip_json_ws(s, key_end)
            if colon >= len(s) or s[colon] != ":":
                return None
            val_start = _skip_json_ws(s, colon + 1)
            if val_start >= len(s):
                return None
            try:
                val, val_end = _JSON_DECODER.raw_decode(s, val_start)
            except json.JSONDecodeError:
                return None

            after_val = _skip_json_ws(s, val_end)
            if allow_partial_tail and (
                after_val >= len(s) or s[after_val] not in (",", "}")
            ):
                # Do not coerce a trailing value before a delimiter confirms
                # the token is finished.
                return None

            prop = properties.get(key) if isinstance(key, str) else None
            if isinstance(prop, dict):
                cls._collect_value_edits(s, val_start, val_end, val, prop, edits)

            if after_val >= len(s):
                return None
            if s[after_val] == "}":
                return after_val + 1
            if s[after_val] != ",":
                return None
            i = after_val + 1
        return None

    @classmethod
    def _collect_array_edits(
        cls,
        s: str,
        start: int,
        items_schema: dict,
        edits: list[tuple[int, int, str]],
    ) -> int | None:
        i = _skip_json_ws(s, start)
        if i >= len(s) or s[i] != "[":
            return None
        i = _skip_json_ws(s, i + 1)
        if i < len(s) and s[i] == "]":
            return i + 1

        while i < len(s):
            val_start = _skip_json_ws(s, i)
            if val_start >= len(s):
                return None
            try:
                val, val_end = _JSON_DECODER.raw_decode(s, val_start)
            except json.JSONDecodeError:
                return None
            cls._collect_value_edits(s, val_start, val_end, val, items_schema, edits)
            after_val = _skip_json_ws(s, val_end)
            if after_val >= len(s):
                return None
            if s[after_val] == "]":
                return after_val + 1
            if s[after_val] != ",":
                return None
            i = after_val + 1
        return None

    @staticmethod
    def _safe_arg_prefix(
        json_str: str, string_keys: set[str] | None = None
    ) -> tuple[str, bool]:
        """Return the prefix of *json_str* up to the last top-level value.

        Middle values (followed by a comma) are stable across streaming
        ticks and included.  The trailing value is excluded for non-string
        values because type coercion may change its serialised form between
        ticks, which would violate the `startswith(prev)` prefix invariant.
        String values for keys in `string_keys` are prefix-stable, so stream
        their unterminated content instead of buffering long arguments until
        the closing tag arrives.

        Also returns whether the returned prefix stops inside that trailing
        string, so streamed text may be appended to it.  This holds even when
        *json_str* closes the string: converters serialise an open raw value
        as a closed JSON string.
        """
        last_colon = -1
        last_key: str | None = None
        pending_key: str | None = None
        in_string = False
        escape = False
        string_start = -1
        depth = 0
        for i, c in enumerate(json_str):
            if escape:
                escape = False
                continue
            if in_string:
                if c == "\\":
                    escape = True
                elif c == '"':
                    in_string = False
                    if depth == 1 and string_start >= 0:
                        pending_key = json_str[string_start + 1 : i]
                continue
            if c == '"':
                in_string = True
                string_start = i
            elif c in ("{", "["):
                depth += 1
            elif c in ("}", "]"):
                depth -= 1
            elif c == ":" and depth == 1:
                last_colon = i
                last_key = pending_key
                pending_key = None
        if last_colon < 0:
            return "", False
        end = last_colon + 1
        while end < len(json_str) and json_str[end] in (" ", "\t", "\n", "\r"):
            end += 1
        if end >= len(json_str) or json_str[end] != '"':
            return json_str[:end], False
        if string_keys is not None and last_key not in string_keys:
            return json_str[:end], False

        escape = False
        for i in range(end + 1, len(json_str)):
            c = json_str[i]
            if escape:
                escape = False
                continue
            if c == "\\":
                escape = True
                continue
            if c == '"':
                if depth > 0:
                    return json_str[: i + 1], False
                return json_str[:i], True
        return json_str, True

    @staticmethod
    def _streamable_string_keys(properties: dict) -> set[str] | None:
        """Return keys whose trailing string values can safely stream.

        `None` means there is no schema, so all string values keep their
        JSON representation as strings.  With a schema, only fields that can
        remain strings are safe to emit before the value is closed; fields
        coerced to bool/number/null/object/array may serialize differently.
        """
        if not properties:
            return None

        streamable: set[str] = set()
        for key, schema in properties.items():
            if set(extract_types_from_schema(schema)) == {"string"}:
                streamable.add(key)
        return streamable

    @staticmethod
    def _apply_edits(text: str, edits: list[tuple[int, int, str]]) -> str:
        out: list[str] = []
        cursor = 0
        for start, end, replacement in edits:
            out.append(text[cursor:start])
            out.append(replacement)
            cursor = end
        out.append(text[cursor:])
        return "".join(out)

    @classmethod
    def _coerce_member_json(cls, val_text: str, schema: dict | None) -> str | None:
        """Decode, validate, and coerce one complete JSON member value slice."""
        try:
            val, end = _JSON_DECODER.raw_decode(val_text)
        except json.JSONDecodeError:
            return None
        if end != len(val_text):
            return None
        if not isinstance(schema, dict):
            return val_text
        edits: list[tuple[int, int, str]] = []
        cls._collect_value_edits(val_text, 0, end, val, schema, edits)
        return cls._apply_edits(val_text, edits) if edits else val_text

    def _fix_arg_types(
        self, args_json: str, func_name: str, *, partial: bool = False
    ) -> str:
        """Correct parameter types in place using the tool schema.

        Only the value spans that actually coerce are rewritten so surrounding
        whitespace and uncoerced prefixes remain byte-identical for streaming.
        When `partial=True`, finalized earlier members are coerced even if a
        trailing member is still incomplete.
        """
        if not self._tools or not func_name:
            return args_json

        properties = find_tool_properties(self._tools, func_name)
        if not properties:
            return args_json

        edits: list[tuple[int, int, str]] = []
        obj_end = self._collect_object_edits(
            args_json, 0, properties, edits, allow_partial_tail=partial
        )
        if not partial and (
            obj_end is None or _skip_json_ws(args_json, obj_end) != len(args_json)
        ):
            return args_json
        if not edits:
            return args_json

        return self._apply_edits(args_json, edits)

    def _is_valid_tool_name(self, name: str) -> bool:
        if not self.parser_engine_config.validate_tool_names:
            return True
        if not self._tools:
            return True
        return find_tool_name(self._tools, name)

    def _accept_tool_name(self, name: str) -> bool:
        return bool(name) and self._is_valid_tool_name(name)

    # ── Private helpers ─────────────────────────────────────────────

    def _check_skip_tool_parsing(
        self,
        request: ChatCompletionRequest | ResponsesRequest,
    ) -> None:
        tools = getattr(request, "tools", None)
        if tools:
            self._tools = tools
        if not self.skip_tool_parsing and not self._suppress_tool_calls:
            tool_choice = getattr(request, "tool_choice", None)
            if tool_choice == "none" and tools:
                self._suppress_tool_calls = True

    def _strip_content_whitespace(
        self,
        content: str,
        tools_called: bool,
    ) -> str | None:
        if tools_called:
            if self._strip_content_ws_with_tools:
                content = content.strip()
            elif self._drop_ws_only_content_before_tools and not content.strip():
                content = ""
        return content or None

    # ── Streaming: parse_delta ────────────────────────────────────────

    def parse_delta(
        self,
        delta_text: str,
        delta_token_ids: list[int],
        request: ChatCompletionRequest | ResponsesRequest,
        prompt_token_ids: list[int] | None = None,
        *,
        finished: bool,
    ) -> DeltaMessage | None:
        self._initialize_history_tool_call_cnt(request)
        if not self._prompt_streaming_prepared and prompt_token_ids is not None:
            # NOTE: call the hook BEFORE setting the flag, because the hook
            # may invoke ``_reset`` (e.g. via ``initialize_streaming``) which
            # clears ``_prompt_streaming_prepared``.
            self.adjust_initial_state_from_prompt(prompt_token_ids)
            self._prompt_streaming_prepared = True
        self._check_skip_tool_parsing(request)
        events = self._feed(delta_text, delta_token_ids)
        if finished:
            events.extend(self._engine.finish())
        result = self._events_to_delta(events, finished=finished)
        result = self._strip_trailing_reasoning(result)

        # Suppress reasoning deltas if not requested
        if result and not request.include_reasoning:
            result.reasoning = None
            if not result.content and not result.tool_calls:
                result = None

        return result

    def _strip_trailing_reasoning(
        self,
        delta: DeltaMessage | None,
    ) -> DeltaMessage | None:
        """Strip trailing whitespace from reasoning, deferring it until we
        know whether more reasoning follows or reasoning has ended.

        Runs in `parse_delta` *after* `_events_to_delta` (and any
        subclass overrides) so that overrides see the raw reasoning text.

        Gated by `strip_trailing_reasoning_whitespace`; when disabled,
        passes through unchanged.
        """
        if not self._strip_trailing_reasoning_ws:
            return delta
        if delta is not None and delta.reasoning is not None:
            combined = self._deferred_reasoning + delta.reasoning
            trimmed = combined.rstrip()
            self._deferred_reasoning = combined[len(trimmed) :]
            delta.reasoning = trimmed or None
            if (
                delta.reasoning is None
                and delta.content is None
                and not delta.tool_calls
            ):
                return None
        elif self._deferred_reasoning and self._reasoning_ended:
            self._deferred_reasoning = ""
        return delta

    # ── Non-streaming: extract_reasoning ──────────────────────────────

    def extract_reasoning(
        self,
        model_output: str,
        request: ChatCompletionRequest | ResponsesRequest,
    ) -> tuple[str | None, str | None]:
        self._reset()
        events = self._feed(model_output, [])
        events.extend(self._engine.finish())

        reasoning_parts: list[str] = []
        content_parts: list[str] = []

        for event in events:
            if event.type == EventType.REASONING_CHUNK:
                reasoning_parts.append(event.value)
            elif event.type == EventType.TEXT_CHUNK:
                content_parts.append(event.value)
            elif event.type == EventType.REASONING_END:
                self._reasoning_ended = True

        raw_reasoning = "".join(reasoning_parts)
        if self._strip_trailing_reasoning_ws:
            raw_reasoning = raw_reasoning.rstrip()
        reasoning = raw_reasoning or None
        content = "".join(content_parts) or None
        return reasoning, content

    # ── Non-streaming: extract_reasoning_streaming ────────────────────

    def extract_reasoning_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: Sequence[int],
        current_token_ids: Sequence[int],
        delta_token_ids: Sequence[int],
    ) -> DeltaMessage | None:
        self.initialize_streaming()
        events = self._feed(delta_text, delta_token_ids)
        return self._strip_trailing_reasoning(self._events_to_delta(events))

    # ── Non-streaming: extract_tool_calls ─────────────────────────────

    def extract_tool_calls(
        self,
        model_output: str,
        request: ChatCompletionRequest | ResponsesRequest,
    ) -> ExtractedToolCallInformation:
        if (
            self._complete_tool_call_validator is not None
            and self._complete_tool_call_validator(model_output) is False
        ):
            return ExtractedToolCallInformation(
                tools_called=False,
                tool_calls=[],
                content=model_output,
            )
        self._reset()
        self._streaming_initialized = True
        result = self.extract_tool_calls_streaming(
            previous_text="",
            current_text=model_output,
            delta_text=model_output,
            previous_token_ids=[],
            current_token_ids=[],
            delta_token_ids=[],
            request=request,
        )
        finish_delta = self.finish_streaming()
        return self._build_extracted_result(result, finish_delta)

    def extract_tool_calls_from_content(
        self,
        content: str,
        request: ChatCompletionRequest,
    ) -> ExtractedToolCallInformation:
        """Extract tool calls from reasoning-stripped content.

        Unlike `extract_tool_calls` which re-parses the full model
        output, this method starts the parser engine in `CONTENT` state
        so it can parse content that has already had reasoning stripped.
        """
        self._check_skip_tool_parsing(request)
        _, parsed_content, tool_call_info = self._single_pass_parse(
            content,
            [],
            initial_state=ParserState.CONTENT,
        )
        if parsed_content is not None and tool_call_info.content is None:
            tool_call_info = ExtractedToolCallInformation(
                tools_called=tool_call_info.tools_called,
                tool_calls=tool_call_info.tool_calls,
                content=parsed_content,
            )
        return tool_call_info

    def extract_tool_calls_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: Sequence[int],
        current_token_ids: Sequence[int],
        delta_token_ids: Sequence[int],
        request: ChatCompletionRequest | ResponsesRequest,
    ) -> DeltaMessage | None:
        self.initialize_streaming()
        self._check_skip_tool_parsing(request)
        events = self._feed(delta_text, delta_token_ids)
        return self._strip_trailing_reasoning(self._events_to_delta(events))

    # ── Reasoning state queries ───────────────────────────────────────

    @staticmethod
    def _derive_reasoning_end_token_ids(
        config: ParserEngineConfig, vocab: dict[str, int]
    ) -> frozenset[int]:
        end_terminals: dict[str, ParserState] = {}
        for (state, terminal), transition in config.transitions.items():
            if state != ParserState.REASONING:
                continue
            if EventType.REASONING_END in transition.events:
                end_terminals.setdefault(terminal, transition.next_state)
            elif transition.next_state != ParserState.REASONING:
                return frozenset()

        token_ids: set[int] = set()
        for terminal, next_state in end_terminals.items():
            text = config.token_id_terminals.get(terminal)
            token_id = vocab.get(text) if text is not None else None
            if token_id is not None:
                token_ids.add(token_id)
            elif next_state == ParserState.CONTENT:
                return frozenset()
        return frozenset(token_ids)

    @property
    def reasoning_end_token_ids(self) -> frozenset[int]:
        return self._reasoning_end_token_ids

    @property
    def implicit_reasoning_end_token_ids(self) -> frozenset[int]:
        """Reasoning-end tokens that are also content, e.g. a tool-call start."""
        return self._reasoning_end_token_ids - {self._reasoning_end_token_id}

    def find_reasoning_end(self, token_ids: Sequence[int]) -> ReasoningEnd | None:
        """First reasoning end in `token_ids`, and if its token is content."""
        end_ids = self._reasoning_end_token_ids
        if not end_ids:
            return None
        for offset, token_id in enumerate(token_ids):
            if token_id in end_ids:
                return ReasoningEnd(offset, token_id != self._reasoning_end_token_id)
        return ReasoningEnd(len(token_ids), False)

    def is_reasoning_end(self, input_ids: Sequence[int]) -> bool:
        config = self.parser_engine_config
        wait_for_reasoning = config.wait_for_reasoning
        if wait_for_reasoning is None:
            wait_for_reasoning = config.initial_state is ParserState.REASONING
        start_transition = config.transitions.get((config.initial_state, "THINK_START"))
        start_opens_reasoning = (
            start_transition is not None
            and start_transition.next_state is ParserState.REASONING
        )
        # The newest end, start or turn-boundary token decides; a start that
        # doesn't open reasoning, or a boundary, leaves the default.
        i = rfind_tokens(input_ids, self._reasoning_boundary_token_ids)
        if i >= 0:
            token_id = input_ids[i]
            if token_id in self._reasoning_end_token_ids:
                return True
            if token_id == self._reasoning_start_token_id and start_opens_reasoning:
                return False
        return not wait_for_reasoning

    def extract_content_ids(self, input_ids: list[int]) -> list[int]:
        config = self.parser_engine_config
        wait_for_reasoning = config.wait_for_reasoning
        if wait_for_reasoning is None:
            wait_for_reasoning = config.initial_state is ParserState.REASONING
        if not wait_for_reasoning:
            return input_ids

        end_id = self._reasoning_end_token_id
        if end_id is not None:
            for i in range(len(input_ids) - 1, -1, -1):
                if input_ids[i] == end_id:
                    return input_ids[i + 1 :]

        end_ids = self._reasoning_end_token_ids
        if end_ids:
            turn_start = 0
            boundary_ids = self._turn_boundary_token_ids
            for i in range(len(input_ids) - 1, -1, -1):
                if input_ids[i] in boundary_ids:
                    turn_start = i + 1
                    break
            for i in range(turn_start, len(input_ids)):
                if input_ids[i] in end_ids:
                    return input_ids[i:]
        return input_ids

    def get_streaming_fallback_content(
        self,
        text: str,
        request: ChatCompletionRequest | ResponsesRequest,
    ) -> str | None:
        return None

    def count_reasoning_tokens(self, token_ids: Sequence[int]) -> int:
        """Return reasoning tokens observed by the parser engine so far."""
        return self._engine.reasoning_token_count

    # ── Single-pass parse helper ────────────────────────────────────────

    def _single_pass_parse(
        self,
        text: str,
        token_ids: Sequence[int],
        initial_state: ParserState | None = None,
    ) -> tuple[str | None, str | None, ExtractedToolCallInformation]:
        """Reset, feed, finish, and extract results in one pass.

        Must be called as a unit — `_events_to_delta` populates tool
        state that `_build_extracted_result` reads.
        """
        if (
            self._complete_tool_call_validator is not None
            and self._complete_tool_call_validator(text) is False
        ):
            return (
                None,
                text or None,
                ExtractedToolCallInformation(
                    tools_called=False,
                    tool_calls=[],
                    content=text,
                ),
            )
        self._reset(initial_state=initial_state)
        events = self._feed(text, token_ids)
        events.extend(self._engine.finish())

        self._emit_arg_deltas = False
        try:
            delta = self._events_to_delta(events, finished=True)
        finally:
            self._emit_arg_deltas = True
        tool_call_info = self._build_extracted_result()

        reasoning = delta.reasoning if delta else None
        if reasoning and self._strip_trailing_reasoning_ws:
            reasoning = reasoning.rstrip() or None

        content = delta.content if delta else None
        if content:
            content = self._strip_content_whitespace(
                content, tool_call_info.tools_called
            )

        return reasoning, content, tool_call_info

    # ── Non-streaming: parse ───────────────────────────────────────────

    def parse(
        self,
        model_output: str,
        request: ChatCompletionRequest | ResponsesRequest,
        enable_auto_tools: bool = False,
        model_output_token_ids: Sequence[int] = (),
    ) -> tuple[str | None, str | None, list[FunctionCall] | None]:
        self._initialize_history_tool_call_cnt(request)
        self._check_skip_tool_parsing(request)
        reasoning, content, tool_call_info = self._single_pass_parse(
            model_output,
            model_output_token_ids,
        )

        tool_calls: list[FunctionCall] | None = None
        if tool_call_info.tools_called:
            tool_calls = [
                FunctionCall(
                    id=tc.id,
                    name=tc.function.name,
                    arguments=tc.function.arguments,
                )
                for tc in tool_call_info.tool_calls
            ]

        return reasoning, content, tool_calls

    # ── Event-to-delta conversion ─────────────────────────────────────

    def _events_to_delta(
        self,
        events: list[SemanticEvent],
        finished: bool = False,
    ) -> DeltaMessage | None:
        if not events and not self._deferred_content:
            return None

        tool_call_deltas: list[DeltaToolCall] = []
        content_parts: list[str] = []
        reasoning_parts: list[str] = []

        carried_deferred = self._deferred_content
        seen_tool_event = False
        suppress = self._suppress_tool_calls
        for event in events:
            match event.type:
                case EventType.TEXT_CHUNK:
                    if seen_tool_event:
                        self._deferred_content += event.value
                    else:
                        content_parts.append(event.value)
                case EventType.REASONING_CHUNK:
                    reasoning_parts.append(event.value)
                case EventType.REASONING_END:
                    self._reasoning_ended = True
                case EventType.TOOL_CALL_START:
                    if not suppress:
                        seen_tool_event = True
                        self._ensure_slot(event.tool_index)
                case EventType.TOOL_NAME:
                    if not suppress:
                        seen_tool_event = True
                        self._handle_tool_name(event)
                case EventType.ARG_VALUE_CHUNK:
                    if not suppress:
                        seen_tool_event = True
                        self._handle_arg_chunk(event, tool_call_deltas)
                case EventType.TOOL_CALL_END:
                    if not suppress:
                        seen_tool_event = True
                        self._handle_tool_end(event, tool_call_deltas)
                case EventType.REASONING_START:
                    pass  # no delta-level effect

        if len(tool_call_deltas) > 1:
            tool_call_deltas = self._coalesce_tool_call_deltas(tool_call_deltas)

        if self._deferred_content and (not seen_tool_event or not tool_call_deltas):
            # Deferred content carried in from a previous delta precedes this
            # delta's content; content deferred during this call (text after
            # an unpromoted tool event) follows it.
            deferred_now = self._deferred_content[len(carried_deferred) :]
            if carried_deferred:
                content_parts.insert(0, carried_deferred)
            if deferred_now:
                content_parts.append(deferred_now)
            self._deferred_content = ""

        content_str = "".join(content_parts)

        if self._content_has_nonws:
            pass
        elif content_str:
            stripped = content_str.strip()
            if stripped:
                self._content_has_nonws = True
            elif self._tool_slots:
                if self._drop_ws_only_content_before_tools:
                    content_str = ""
            elif not finished:
                self._deferred_content = content_str
                content_str = ""

        content = content_str or None
        reasoning = "".join(reasoning_parts) or None

        if content or tool_call_deltas or reasoning:
            kwargs: dict[str, object] = {}
            if content is not None:
                kwargs["content"] = content
            if reasoning is not None:
                kwargs["reasoning"] = reasoning
            if tool_call_deltas:
                kwargs["tool_calls"] = tool_call_deltas
            return DeltaMessage(**kwargs)
        return None

    def _ensure_slot(self, idx: int) -> None:
        while len(self._tool_slots) <= idx:
            self._tool_slots.append(ToolCallSlot())

    def _ensure_tool_id(self, slot: ToolCallSlot, name: str) -> None:
        if not slot.id:
            state = self._stream_state
            slot.id = make_tool_call_id(
                id_type=state.tool_call_id_type,
                func_name=name,
                idx=state.history_tool_call_cnt,
            )
            state.history_tool_call_cnt += 1

    def _handle_tool_name(self, event: SemanticEvent) -> None:
        idx = event.tool_index
        self._tool_slots[idx].name += event.value

    def _emit_name_delta(
        self,
        idx: int,
        deltas: list[DeltaToolCall],
        name: str | None,
    ) -> None:
        if name is None or not self._accept_tool_name(name):
            return
        slot = self._tool_slots[idx]
        slot.name = name
        slot.name_sent = True
        slot.string_keys = self._streamable_string_keys(
            find_tool_properties(self._tools, name)
        )
        self._ensure_tool_id(slot, name)
        deltas.append(
            DeltaToolCall(
                index=idx,
                id=slot.id,
                type="function",
                function=DeltaFunctionCall(name=name),
            )
        )

    def _handle_arg_chunk(
        self,
        event: SemanticEvent,
        deltas: list[DeltaToolCall],
    ) -> None:
        idx = event.tool_index
        slot = self._tool_slots[idx]
        if event.value:
            slot.append_args(event.value)

        if not slot.name_sent:
            if slot.name:
                self._emit_name_delta(idx, deltas, slot.name)
            elif event.value:
                # Name not yet known — try to extract from accumulated args
                name = self._try_extract_name(idx)
                self._emit_name_delta(idx, deltas, name)
        elif event.value and self._emit_arg_deltas:
            # Name already sent — emit arg delta
            self._append_arg_delta(idx, event.value, deltas)

    def _append_arg_delta(
        self, idx: int, raw_delta: str, deltas: list[DeltaToolCall]
    ) -> None:
        if not raw_delta or not self._emit_arg_deltas:
            return
        arg_delta = self._compute_arg_delta(idx, raw_delta)
        if arg_delta:
            deltas.append(
                DeltaToolCall(
                    index=idx,
                    function=DeltaFunctionCall(arguments=arg_delta),
                )
            )

    def _handle_tool_end(
        self,
        event: SemanticEvent,
        deltas: list[DeltaToolCall],
    ) -> None:
        idx = event.tool_index
        if idx >= len(self._tool_slots):
            return

        remaining = self._flush_arg_converter(idx) if self._emit_arg_deltas else None
        slot = self._tool_slots[idx]

        if not slot.name_sent:
            name = slot.name or self._try_extract_name(idx) or ""
            if self._accept_tool_name(name):
                slot.name = name
                slot.name_sent = True
                slot.string_keys = self._streamable_string_keys(
                    find_tool_properties(self._tools, name)
                )
                self._ensure_tool_id(slot, name)
                deltas.append(
                    DeltaToolCall(
                        index=idx,
                        id=slot.id,
                        type="function",
                        function=DeltaFunctionCall(
                            name=name,
                            arguments=remaining or "",
                        ),
                    )
                )
                remaining = None

        if remaining and slot.name_sent:
            deltas.append(
                DeltaToolCall(
                    index=idx,
                    function=DeltaFunctionCall(arguments=remaining),
                )
            )

    # ── Tool-call delta coalescing ──────────────────────────────────────

    @staticmethod
    def _coalesce_tool_call_deltas(
        deltas: list[DeltaToolCall],
    ) -> list[DeltaToolCall]:
        """Merge entries that share the same index into one per index."""
        merged: dict[int, DeltaToolCall] = {}
        for tc in deltas:
            existing = merged.get(tc.index)
            if existing is None:
                merged[tc.index] = tc
                continue
            if tc.id is not None and existing.id is None:
                existing.id = tc.id
            if tc.type is not None and existing.type is None:
                existing.type = tc.type
            if tc.function is not None:
                if existing.function is None:
                    existing.function = tc.function
                else:
                    if tc.function.name is not None and existing.function.name is None:
                        existing.function.name = tc.function.name
                    if tc.function.arguments is not None:
                        if existing.function.arguments is None:
                            existing.function.arguments = tc.function.arguments
                        else:
                            existing.function.arguments += tc.function.arguments
        if len(merged) == len(deltas):
            return deltas
        return list(merged.values())

    # ── Arg conversion helpers ─────────────────────────────────────────

    def _hold_open_value(self, slot) -> None:
        # Nothing has streamed yet, so the open value is the first one.
        # Hold it with the extender until its tag closes.
        if self._arg_value_extender is not None and not slot.streamed_json:
            slot.extend_open_value = self._arg_value_extender(slot.args)
            slot.open_value_streams = False

    def _compute_arg_delta(self, idx: int, raw_delta: str) -> str | None:
        converter = self._arg_converter
        if converter is None:
            return raw_delta

        if not self._stream_arg_deltas:
            return None

        slot = self._tool_slots[idx]
        if self._incremental_json_args:
            if slot.json_cursor is None and slot._args_len == len(raw_delta):
                props = (
                    find_tool_properties(self._tools, slot.name)
                    if (self._tools and slot.name)
                    else None
                )
                slot.json_cursor = _JsonStreamCursor(props or None, slot.string_keys)
            cursor = slot.json_cursor
            if cursor is not None and not cursor.failed:
                cursor_diff = cursor.feed(raw_delta)
                if not cursor.failed:
                    if cursor_diff:
                        slot.append_streamed(cursor_diff)
                        return cursor_diff
                    return None

        structural = self._arg_structural_chars
        if slot.extend_open_value is not None:
            diff = slot.extend_open_value(raw_delta)
            if diff is not None:
                if not diff or not slot.open_value_streams:
                    return None
                slot.append_streamed(diff)
                return diff
            slot.extend_open_value = None
        elif structural is not None and structural.isdisjoint(raw_delta):
            return None

        try:
            current_json = converter(slot.args, True)
        except (json.JSONDecodeError, ValueError, TypeError):
            logger.debug("arg converter failed (streaming): %s", slot.args[:80])
            return None

        if not current_json:
            self._hold_open_value(slot)
            return None

        if slot.name:
            current_json = self._fix_arg_types(current_json, slot.name, partial=True)

        prev = slot.streamed_json
        safe_json, value_streams = self._safe_arg_prefix(current_json, slot.string_keys)

        if not safe_json:
            self._hold_open_value(slot)
            return None
        if prev and not safe_json.startswith(prev):
            if self._arg_value_extender is not None:
                # A repeated key replaced a streamed value. Deltas that only
                # extend the new value skip the conversion until it closes.
                slot.extend_open_value = self._arg_value_extender(slot.args)
                slot.open_value_streams = False
            return None

        slot.streamed_json = safe_json
        if self._arg_value_extender is not None:
            # Deltas that only extend the open value skip the conversion above.
            slot.extend_open_value = self._arg_value_extender(slot.args)
            slot.open_value_streams = value_streams
        return safe_json[len(prev) :] or None

    def _flush_arg_converter(self, idx: int) -> str | None:
        converter = self._arg_converter
        if converter is None:
            return None

        slot = self._tool_slots[idx]
        cursor = slot.json_cursor
        if cursor is not None and not cursor.failed:
            if cursor.closed:
                return None
            if cursor.started and cursor.is_object:
                diff = cursor.flush_pending()
                if diff:
                    slot.append_streamed(diff)
                    return diff
                return None

        try:
            final_json = converter(slot.args, False)
        except (json.JSONDecodeError, ValueError, TypeError):
            logger.debug("arg converter failed (flush): %s", slot.args[:80])
            return None

        if final_json:
            final_json = self._fix_arg_types(final_json, slot.name)

        prev = slot.streamed_json
        if final_json and len(final_json) > len(prev):
            if prev and not final_json.startswith(prev):
                return None
            diff = final_json[len(prev) :]
            slot.streamed_json = final_json
            return diff
        return None

    _NAME_RE = re.compile(r'"name"\s*:\s*"([^"]*)"')

    def _try_extract_name(self, idx: int) -> str | None:
        return self._tool_slots[idx].search_name(self._NAME_RE) or None

    # ── Build ExtractedToolCallInformation ─────────────────────────────

    def _build_extracted_result(
        self,
        *deltas: DeltaMessage | None,
    ) -> ExtractedToolCallInformation:
        content_parts: list[str] = []
        for delta in deltas:
            if delta is not None and delta.content:
                content_parts.append(delta.content)

        tool_calls: list[ToolCall] = []
        for slot in self._tool_slots:
            if not slot.name and not slot.args:
                continue

            name = slot.name.strip()
            raw_body = slot.args

            if not name and raw_body.strip():
                name, args_json = self._extract_name_and_args(raw_body)
            elif raw_body.strip():
                converter = self._arg_converter
                if converter is not None:
                    try:
                        args_json = converter(raw_body, False)
                    except (json.JSONDecodeError, ValueError, TypeError):
                        logger.debug(
                            "arg converter failed (extract): %s", raw_body[:80]
                        )
                        args_json = self._extract_args_json(raw_body, name)
                else:
                    args_json = self._extract_args_json(raw_body, name)
            else:
                args_json = "{}"

            if self._accept_tool_name(name):
                self._ensure_tool_id(slot, name)
                args_json = self._fix_arg_types(args_json, name)
                tool_calls.append(
                    ToolCall(
                        id=slot.id,
                        function=FunctionCall(name=name, arguments=args_json),
                    )
                )

        content_str = "".join(content_parts)
        content = self._strip_content_whitespace(content_str, len(tool_calls) > 0)

        return ExtractedToolCallInformation(
            tools_called=len(tool_calls) > 0,
            tool_calls=tool_calls,
            content=content,
        )

    @staticmethod
    def _extract_args_value(parsed: dict) -> str | None:
        for key in ("arguments", "parameters"):
            if key in parsed:
                val = parsed[key]
                if isinstance(val, str):
                    return val
                return json.dumps(val, ensure_ascii=False)
        return None

    def _extract_name_and_args(
        self,
        raw_body: str,
    ) -> tuple[str, str]:
        raw_body = raw_body.strip()
        try:
            parsed = json.loads(raw_body)
        except json.JSONDecodeError:
            return "", raw_body

        if not isinstance(parsed, dict):
            return "", raw_body

        name = parsed.get("name", "")
        args = self._extract_args_value(parsed)
        if args is not None:
            return name, args

        without_name = {k: v for k, v in parsed.items() if k != "name"}
        return name, json.dumps(without_name, ensure_ascii=False)

    def _extract_args_json(self, raw_args: str, func_name: str) -> str:
        if not raw_args.strip():
            return "{}"
        _, args = self._extract_name_and_args(raw_args)
        return args
