# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import math
from collections.abc import Iterable, Sequence

import regex as re
from openai.types.responses import ResponseFunctionToolCall

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.responses.protocol import (
    ResponseInputOutputItem,
    ResponsesRequest,
)
from vllm.exceptions import GenerationError
from vllm.renderers.chat_utils import ChatCompletionMessageParam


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


_JSON_WHITESPACE = frozenset(" \t\n\r")
_JSON_SCALAR_RE = re.compile(r"[-+.0-9A-Za-z]*")
_JSON_NUMBER_RE = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][-+]?[0-9]+)?")
_JSON_STRING_STOP_RE = re.compile(r'["\\]')
_JSON_LOW_SURROGATE_RE = re.compile(r"\\u[dD][c-fC-F][0-9a-fA-F]{2}")

# JsonContainerStreamer states.
_VALUE, _AFTER_VALUE, _KEY, _COLON, _STRING, _KEY_STRING, _SCALAR, _DONE, _SKIP = range(
    9
)


def _json_escape_end(text: str, start: int) -> int | None:
    """End of the escape at `text[start]`, or `None` if it may still grow.

    A high surrogate escape followed by a low surrogate escape is one
    character to `json.loads`, so the pair is never split.
    """
    if start + 1 >= len(text):
        return None
    if text[start + 1] != "u":
        return start + 2
    end = start + 6
    if end > len(text):
        return None
    if text[start + 2] not in "dD" or text[start + 3] not in "89abAB":
        return end
    if _JSON_LOW_SURROGATE_RE.match(text, end):
        return end + 6
    if _JSON_LOW_SURROGATE_RE.fullmatch(text, end, partial=True):
        return None
    return end


def _reencode_json_string(raw: str) -> str:
    """Re-escape raw JSON string contents as `json.dumps` writes them."""
    return json.dumps(json.loads(f'"{raw}"'), ensure_ascii=False)[1:-1]


class JsonContainerStreamer:
    """Re-serialise a JSON array or object while its text is generated.

    For unique keys, each delta extends the canonical JSON prefix.
    Strings stream as they arrive. Separators and keys wait for the next
    value, and scalars wait for a delimiter. Duplicate keys are preserved.

    Once a container starts, malformed or incomplete input aborts the stream.
    Other top-level values are left to the converter.
    """

    def __init__(self) -> None:
        self._state = _VALUE
        # Whether each open container is an object.
        self._stack: list[bool] = []
        # Whether the innermost container has no element yet.
        self._empty = False
        # Separator and key waiting for the next value to start.
        self._pending = ""
        # Scalar token, or the unfinished escape of a string.
        self._buf = ""
        self._key_parts: list[str] = []

    def feed(self, text: str) -> str:
        """Feed raw text and return the output it adds."""
        if self._state == _SKIP:
            return ""
        out: list[str] = []
        try:
            self._feed(text, out)
        except ValueError:
            raise GenerationError("Invalid JSON in streamed tool argument") from None
        return "".join(out)

    def close(self) -> None:
        if self._stack:
            raise GenerationError("Invalid JSON in streamed tool argument")

    def _feed(self, text: str, out: list[str]) -> None:
        i, n = 0, len(text)
        while i < n:
            state = self._state
            if state in (_STRING, _KEY_STRING):
                i = self._feed_string(text, i, out)
                continue
            if state == _SCALAR:
                end = _JSON_SCALAR_RE.match(text, i).end()
                self._buf += text[i:end]
                i = end
                if i < n:
                    self._end_scalar(out)
                continue
            c = text[i]
            i += 1
            if c in _JSON_WHITESPACE:
                continue
            if state == _VALUE:
                if not self._stack and c not in "[{":
                    self._state = _SKIP
                    return
                self._start_value(c, out)
            elif state == _AFTER_VALUE:
                self._after_value(c, out)
            elif state == _KEY and c == '"':
                self._empty = False
                self._state = _KEY_STRING
            elif state == _KEY and c == "}" and self._empty:
                self._close(c, out)
            elif state == _COLON and c == ":":
                self._state = _VALUE
            else:
                raise ValueError(c)

    def _start_value(self, c: str, out: list[str]) -> None:
        if c == "]" and self._empty and not self._stack[-1]:
            self._close(c, out)
            return
        self._empty = False
        if c in "[{":
            out.append(self._pending + c)
            self._stack.append(c == "{")
            self._empty = True
            self._state = _KEY if c == "{" else _VALUE
        elif c == '"':
            out.append(self._pending + c)
            self._state = _STRING
        elif c == "-" or c.isdigit() or (c.isascii() and c.isalpha()):
            self._buf = c
            self._state = _SCALAR
            return
        else:
            raise ValueError(c)
        self._pending = ""

    def _after_value(self, c: str, out: list[str]) -> None:
        in_object = self._stack[-1]
        if c == ",":
            self._pending = ", "
            self._state = _KEY if in_object else _VALUE
        elif c == ("}" if in_object else "]"):
            self._close(c, out)
        else:
            raise ValueError(c)

    def _close(self, c: str, out: list[str]) -> None:
        out.append(c)
        self._stack.pop()
        self._empty = False
        self._state = _AFTER_VALUE if self._stack else _DONE

    def _end_scalar(self, out: list[str]) -> None:
        token = self._buf
        if token in ("true", "false", "null"):
            text = token
        elif _JSON_NUMBER_RE.fullmatch(token):
            value = json.loads(token)
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(token)
            text = json.dumps(value)
        else:
            raise ValueError(token)
        out.append(self._pending + text)
        self._pending = self._buf = ""
        self._state = _AFTER_VALUE

    def _feed_string(self, text: str, i: int, out: list[str]) -> int:
        held = len(self._buf)
        buf = self._buf + text[i:]
        pos = 0
        close = -1
        while (m := _JSON_STRING_STOP_RE.search(buf, pos)) is not None:
            if buf[m.start()] == '"':
                close = m.start()
                break
            end = _json_escape_end(buf, m.start())
            if end is None:
                pos = m.start()
                break
            pos = end
        else:
            pos = len(buf)
        if close >= 0:
            pos = close

        if self._state == _STRING:
            if pos:
                out.append(_reencode_json_string(buf[:pos]))
        else:
            self._key_parts.append(buf[:pos])
        self._buf = buf[pos:] if close < 0 else ""
        if close < 0:
            return len(text)

        if self._state == _STRING:
            out.append('"')
            self._state = _AFTER_VALUE
        else:
            key = json.loads('"' + "".join(self._key_parts) + '"')
            self._key_parts.clear()
            self._pending += json.dumps(key, ensure_ascii=False) + ": "
            self._state = _COLON
        return i + close + 1 - held
