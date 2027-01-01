# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

from openai.types.responses import ResponseFunctionToolCall

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.responses.protocol import (
    ResponseInputOutputItem,
    ResponsesRequest,
)
from vllm.renderers.chat_utils import ChatCompletionMessageParam

if TYPE_CHECKING:
    from vllm.parser.engine.parser_engine_config import ArgValueExtender


def count_tool_calls(tool_calls: object) -> int:
    if tool_calls is None:
        return 0
    if isinstance(tool_calls, (str, bytes, dict)):
        return 1
    if isinstance(tool_calls, Iterable):
        return sum(1 for _ in tool_calls)
    return 1


def count_chat_history_tool_calls(
    messages: Sequence[ChatCompletionMessageParam],
) -> int:
    return sum(
        count_tool_calls(msg.get("tool_calls"))
        for msg in messages
        if isinstance(msg, dict) and msg.get("role") == "assistant"
    )


def count_response_history_tool_calls(
    response_items: Sequence[ResponseInputOutputItem],
) -> int:
    count = 0
    for item in response_items:
        if isinstance(item, ResponseFunctionToolCall):
            count += 1
            continue

        if isinstance(item, dict):
            item_type = item.get("type")
            if item_type == "function_call":
                count += 1
            elif item.get("role") == "assistant":
                count += count_tool_calls(item.get("tool_calls"))

    return count


def count_history_tool_calls(
    request: ChatCompletionRequest | ResponsesRequest,
) -> int:
    if isinstance(request, ChatCompletionRequest):
        return count_chat_history_tool_calls(request.messages)

    request_input = request.input
    if isinstance(request_input, str):
        return 0

    return count_response_history_tool_calls(request_input)


_JSON_WS = " \t\r\n"


def scan_json_object_end(raw: str, start: int) -> int | None:
    """Return the end index (exclusive) of the JSON object starting at
    `raw[start]` (which must be `{`), or `None` when it is still
    unterminated. String- and escape-aware so braces inside strings do not
    mislead the depth count."""
    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(raw)):
        ch = raw[i]
        if escape:
            escape = False
            continue
        if in_string:
            if ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i + 1
    return None


def extract_json_member_object(raw: str, key: str) -> str | None:
    """Extract the raw text span of the top-level object-valued member `key`
    from a (possibly incomplete) `{...}` JSON wrapper.

    Returns the verbatim substring (prefix-stable as the input grows, which
    the engine's argument-delta diffing relies on), possibly an unterminated
    object prefix; `None` when the value has not started. Raises
    `ValueError` when the member is present but its value is not a JSON
    object. A verbatim substring (not re-serialized JSON) is required because
    the engine diffs successive converter outputs and expects each to extend
    the previous one; the scanner is string/escape-aware so a matching literal
    inside another value cannot mislead it, and it recovers a partial span when
    the wrapper is truncated (where `json.loads` would fail)."""
    depth = 0
    in_string = False
    escape = False
    string_start = -1
    last_string: str | None = None
    for i, ch in enumerate(raw):
        if escape:
            escape = False
            continue
        if in_string:
            if ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
                if depth == 1:
                    last_string = raw[string_start + 1 : i]
            continue
        if ch == '"':
            in_string = True
            string_start = i
        elif ch == ":" and depth == 1 and last_string == key:
            value_start = i + 1
            while value_start < len(raw) and raw[value_start] in _JSON_WS:
                value_start += 1
            if value_start >= len(raw):
                return None
            if raw[value_start] != "{":
                raise ValueError(f"member {key!r} must be a JSON object")
            value_end = scan_json_object_end(raw, value_start)
            if value_end is None:
                return raw[value_start:]
            return raw[value_start:value_end]
        elif ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
    return None


def json_member_value_extender(raw_args: str, key: str) -> "ArgValueExtender | None":
    """Extend the open trailing value of the `key` object until it closes.

    For an `arg_converter` that returns the verbatim span of `key` from
    `extract_json_member_object`: while the last member value is open every
    delta appends to the converted JSON as is, so a string streams it and other
    values are held by the engine without re-running the converter. Returns
    None before the value starts, so the converter decides whether a string
    value may stream.
    """
    scan = JsonMemberScan(key)
    scan.feed(raw_args)
    return scan.extender()


def _open_value_extender(
    depth: int, in_string: bool, escape: bool
) -> "ArgValueExtender":
    is_string = in_string and depth == 1

    def extend(delta: str) -> str | None:
        nonlocal depth, in_string, escape
        for ch in delta:
            if in_string:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_string = False
                    if is_string:
                        return None
            elif ch == '"':
                in_string = True
            elif ch in "{[":
                depth += 1
            elif ch in "}]":
                depth -= 1
                if depth <= 1:
                    return None
            elif depth == 1 and ch in ", \t\r\n":
                return None
        return delta

    return extend


class JsonMemberScan:
    """Scan a `{..., "<key>": {...}}` tool-call wrapper as it grows.

    Each character is read once. The state gives what
    `extract_json_member_object`, `json_member_value_extender` and
    `ParserEngine._safe_arg_prefix` derive by rescanning the whole text.
    """

    def __init__(self, key: str) -> None:
        self.key = key
        self.parts_seen = self.pos = self.depth = self.obj_depth = 0
        self.value_start = self.end = self.last_colon = -1
        self.in_string = self.escape = self.after_colon = False
        self.error = self.in_value = False
        self.str_parts: list[str] | None = None
        self.last_string: str | None = None
        self.last_key: str | None = None
        self.pending_key: str | None = None
        self.last_char = ""
        self.last_span: str | None = None

    def feed(self, text: str) -> None:
        for ch in text:
            i = self.pos
            self.pos += 1
            if self.error or self.end >= 0:
                continue
            in_value = self.value_start >= 0
            if not in_value and self.after_colon:
                if ch in _JSON_WS:
                    continue
                if ch != "{":
                    self.error = True
                    continue
                self.value_start, self.depth, in_value = i, 0, True
            if in_value:
                self.last_char = ch
            if self.escape:
                self.escape = False
            elif self.in_string:
                if ch == "\\":
                    self.escape = True
                elif ch == '"':
                    self.in_string = False
                    if self.str_parts is not None:
                        closed = "".join(self.str_parts)
                        self.str_parts = None
                        if in_value:
                            self.pending_key = closed
                        else:
                            self.last_string = closed
                    continue
            elif ch == '"':
                self.in_string = True
                self.str_parts = [] if self.depth == 1 else None
                continue
            elif ch in "{[":
                self.depth += 1
                self.obj_depth += ch == "{" and in_value
            elif ch in "}]":
                self.depth -= 1
                if ch == "}" and in_value:
                    self.obj_depth -= 1
                    if self.obj_depth == 0:
                        self.end = i + 1
            elif self.depth == 1 and ch in ":,":
                if not in_value:
                    self.after_colon = ch == ":" and self.last_string == self.key
                else:
                    self.in_value = ch == ":"
                    if self.in_value:
                        self.last_colon = i - self.value_start
                        self.last_key, self.pending_key = self.pending_key, None
            if self.str_parts is not None:
                self.str_parts.append(ch)

    def span(self, raw: str) -> str | None:
        """`extract_json_member_object(raw, key)` for the text fed so far."""
        if self.error:
            raise ValueError(f"member {self.key!r} must be a JSON object")
        if self.value_start < 0:
            return None
        stop = self.end if self.end >= 0 else self.pos
        span = self.last_span
        if span is None or len(span) != stop - self.value_start:
            span = self.last_span = raw[self.value_start : stop]
        return span

    def extender(self) -> "ArgValueExtender | None":
        """`json_member_value_extender(raw, key)` for the text fed so far."""
        if self.error:
            raise ValueError(f"member {self.key!r} must be a JSON object")
        if (
            self.value_start < 0
            or self.depth < 1
            or not self.in_value
            or self.last_char in ": \t\r\n"
        ):
            return None
        return _open_value_extender(self.depth, self.in_string, self.escape)


class JsonStringMemberScan:
    """Scan a `{..., "<key>": "..."}` JSON object for a top-level string member.

    Each character is read once. Tracks JSON nesting depth and string/escape
    boundaries so nested members (e.g. `{"arguments": {"name": "Alice"},
    "name": "create_contact"}`) and quoted text inside values cannot shadow
    the top-level key.
    """

    def __init__(self, key: str) -> None:
        self.key = key
        self.parts_seen = 0
        self.depth = 0
        self.in_string = False
        self.escape = False
        self.expecting_key = False
        self.after_key = False
        self.matched_key = False
        self.awaiting_value = False
        self.capturing_value = False
        self.done = False
        self.str_parts: list[str] | None = None
        self.value: str | None = None

    @staticmethod
    def _decode_json_string(raw: str) -> str:
        if "\\" not in raw:
            return raw
        try:
            decoded = json.loads(f'"{raw}"')
        except json.JSONDecodeError:
            return raw
        return decoded if isinstance(decoded, str) else raw

    def feed(self, text: str) -> None:
        for ch in text:
            if self.done:
                return
            if self.in_string:
                if self.escape:
                    self.escape = False
                    if self.str_parts is not None:
                        self.str_parts.append(ch)
                    continue
                if ch == "\\":
                    self.escape = True
                    if self.str_parts is not None:
                        self.str_parts.append(ch)
                    continue
                if ch == '"':
                    self.in_string = False
                    if self.str_parts is not None:
                        decoded = self._decode_json_string("".join(self.str_parts))
                        self.str_parts = None
                        if self.capturing_value:
                            self.capturing_value = False
                            self.value = decoded
                            if decoded:
                                self.done = True
                        else:
                            self.matched_key = decoded == self.key
                            self.expecting_key = False
                            self.after_key = True
                    continue
                if self.str_parts is not None:
                    self.str_parts.append(ch)
                continue

            if ch in _JSON_WS:
                continue

            if self.awaiting_value:
                self.awaiting_value = False
                if ch == '"':
                    self.in_string = True
                    self.capturing_value = True
                    self.str_parts = []
                    continue

            if self.after_key:
                self.after_key = False
                if ch == ":" and self.depth == 1:
                    if self.matched_key:
                        self.awaiting_value = True
                    self.matched_key = False
                    continue
                self.matched_key = False

            if ch == '"':
                self.in_string = True
                if self.depth == 1 and self.expecting_key:
                    self.str_parts = []
                continue
            if ch in "{[":
                if self.depth == 0:
                    if ch == "{":
                        self.depth = 1
                        self.expecting_key = True
                    else:
                        # A root JSON array cannot have top-level object keys.
                        self.done = True
                else:
                    self.depth += 1
                continue
            if ch in "}]":
                if self.depth > 0:
                    self.depth -= 1
                    if self.depth == 0:
                        self.done = True
                continue
            if ch == "," and self.depth == 1:
                self.expecting_key = True
                self.matched_key = False
                self.after_key = False
                self.awaiting_value = False
