# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import math

import regex as re

from vllm.exceptions import GenerationError
from vllm.parser.engine.parser_engine_config import ArgValueExtender
from vllm.tool_parsers.utils import extract_types_from_schema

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
        if self._buf and self._state in (_STRING, _KEY_STRING):
            text = self._buf + text
            self._buf = ""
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
        pos = i
        while (m := _JSON_STRING_STOP_RE.search(text, pos)) is not None:
            pos = m.start()
            if text[pos] == '"':
                break
            end = _json_escape_end(text, pos)
            if end is None:
                self._buf = text[pos:]
                break
            pos = end
        else:
            pos = len(text)

        if pos > i:
            raw = text[i:pos]
            if self._state == _STRING:
                out.append(_reencode_json_string(raw))
            else:
                self._key_parts.append(raw)
        if pos == len(text) or self._buf:
            return len(text)

        if self._state == _STRING:
            out.append('"')
            self._state = _AFTER_VALUE
        else:
            key = json.loads('"' + "".join(self._key_parts) + '"')
            self._key_parts.clear()
            self._pending += json.dumps(key, ensure_ascii=False) + ": "
            self._state = _COLON
        return pos + 1


class JsonArgumentStream:
    """Wire values for XML arguments that stream as JSON in one tool call."""

    def __init__(self, keys: set[str]) -> None:
        self.keys = keys
        self.values: dict[str, str] = {}
        self.started = False

    @classmethod
    def from_schema(cls, properties: dict) -> "JsonArgumentStream | None":
        keys = set()
        for key, schema in properties.items():
            types = set(extract_types_from_schema(schema))
            if types <= {"object", "array", "null"} and types & {"object", "array"}:
                keys.add(key)
        return cls(keys) if keys else None

    def extend_value(
        self, extend: ArgValueExtender, converted_json: str
    ) -> tuple[ArgValueExtender, str] | None:
        args = json.loads(converted_json)
        if not isinstance(args, dict) or not args:
            return None
        key, raw = next(reversed(args.items()))
        if key not in self.keys or key in self.values or not isinstance(raw, str):
            return None
        streamer = JsonContainerStreamer()
        head = streamer.feed(raw)
        parts = [head] if head else []
        if head:
            self.started = True

        def extend_json(delta: str) -> str | None:
            diff = extend(delta)
            if diff is None:
                streamer.close()
                if parts:
                    self.values[key] = "".join(parts)
                return None
            chunk = streamer.feed(json.loads(f'"{diff}"'))
            if chunk:
                self.started = True
                parts.append(chunk)
            return chunk

        return extend_json, head

    def wire_json(self, args_json: str, *, final: bool = False) -> str:
        """Keep emitted members verbatim, including any duplicate nested keys."""
        if not self.values:
            return args_json
        args = json.loads(args_json)
        if final and not self.values.keys() <= args.keys():
            raise GenerationError("A streamed tool argument changed")
        members = []
        for key, value in args.items():
            wire = self.values.get(key)
            if wire is None:
                wire = json.dumps(value, ensure_ascii=False)
            elif final:
                expected = json.dumps(value, ensure_ascii=False)
                # Compare JSON, not Python equality (true, 1 and 1.0 differ).
                if (
                    wire != expected
                    and json.dumps(json.loads(wire), ensure_ascii=False) != expected
                ):
                    raise GenerationError("A streamed tool argument changed")
            members.append(json.dumps(key, ensure_ascii=False) + ": " + wire)
        return "{" + ", ".join(members) + "}"
