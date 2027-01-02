# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from dataclasses import dataclass, field
from io import StringIO
from typing import TYPE_CHECKING

from vllm.entrypoints.generate.base.protocol import (
    DeltaFunctionCall,
    DeltaMessage,
    DeltaToolCall,
)
from vllm.renderers.chat_utils import make_tool_call_id
from vllm.utils.mistral import is_mistral_tokenizer

if TYPE_CHECKING:
    from vllm.tokenizers import TokenizerLike
else:
    TokenizerLike = object


def extract_named_tool_call_streaming(
    *,
    delta_text: str,
    function_name: str,
    function_name_returned: bool,
    tool_call_idx: int | None,
    tool_call_id_type: str,
    tokenizer: "TokenizerLike",
    tool_call_array_index: int = 0,
) -> tuple[DeltaMessage | None, bool]:
    """Build a streaming tool-call delta for forced named tool choice."""
    if function_name_returned:
        delta_tool_call = DeltaToolCall(
            function=DeltaFunctionCall(arguments=delta_text),
            index=tool_call_array_index,
        )
    else:
        if is_mistral_tokenizer(tokenizer):
            # Import mistral_common only if we need it.
            from vllm.parser.mistral import MistralToolCall

            tool_call_id = MistralToolCall.generate_random_id()
        else:
            tool_call_id = make_tool_call_id(
                id_type=tool_call_id_type,
                func_name=function_name,
                idx=tool_call_idx,
            )
        delta_tool_call = DeltaToolCall(
            id=tool_call_id,
            type="function",
            function=DeltaFunctionCall(
                name=function_name,
                arguments=delta_text,
            ),
            index=tool_call_array_index,
        )
        function_name_returned = True
    return (
        DeltaMessage(tool_calls=[delta_tool_call]),
        function_name_returned,
    )


@dataclass(slots=True)
class _RequiredToolCallSpan:
    """Where one element of a `tool_choice="required"` array sits in the text.

    The model output for `tool_choice="required"` is a JSON array of
    `{"name": ..., "parameters": ...}` objects. `name` is only set once
    its string value is closed and decodes as JSON; `name_end` is the
    offset just past that closing quote. `args_start`/`args_end` are the
    character offsets of the `parameters` value (`args_end` is `None`
    while the value is still being generated).

    All offsets are prefix-stable: scanning any prefix of the text yields the
    same spans truncated to that prefix. That is what lets one scan of the
    current text tell what an earlier, shorter text had already revealed.
    """

    name: str | None = None
    name_end: int | None = None
    args_start: int | None = None
    args_end: int | None = None

    def ready_at(self, length: int) -> bool:
        """Whether the first `length` characters of the text already made
        this call streamable: its name was complete and its parameters value
        had started."""
        return (
            self.name is not None
            and self.name_end is not None
            and self.name_end <= length
            and self.args_start is not None
            and self.args_start < length
        )

    @property
    def ready(self) -> bool:
        return self.name is not None and self.args_start is not None


# Parse states for one element object of the required-tool-call array.
_EXPECT_KEY = 0
_EXPECT_COLON = 1
_EXPECT_VALUE = 2
_IN_STRING_VALUE = 3
_IN_CONTAINER_VALUE = 4
_IN_SCALAR_VALUE = 5
_AFTER_VALUE = 6


@dataclass(slots=True)
class RequiredToolCallScanner:
    """Incremental scanner owning the text of one required-tool-call stream."""

    spans: list[_RequiredToolCallSpan] = field(default_factory=list)
    next_span_idx: int = 0
    text_len: int = 0
    _buffer: StringIO = field(default_factory=StringIO, repr=False)
    _closed_ready: bool = False
    depth: int = 0
    in_string: bool = False
    escaped: bool = False
    string_start: int = 0
    cur: _RequiredToolCallSpan | None = None
    expect: int = _EXPECT_KEY
    key: str | None = None
    value_start: int = 0
    done: bool = False

    @property
    def text(self) -> str:
        return self._buffer.getvalue()

    def text_slice(self, start: int, end: int) -> str:
        """Read a range spanning deltas and restore the append position."""
        self._buffer.seek(start)
        result = self._buffer.read(max(0, end - start))
        self._buffer.seek(self.text_len)
        return result

    @property
    def has_ready_span(self) -> bool:
        # A malformed earlier element may block emission of a later ready call.
        return self._closed_ready or (self.cur is not None and self.cur.ready)

    def _span_for_update(self) -> _RequiredToolCallSpan:
        assert self.cur is not None
        # A repeated key can change the last call after its arguments closed.
        if self.next_span_idx == len(self.spans):
            self.next_span_idx -= 1
        return self.cur

    def scan(self, delta_text: str) -> list[_RequiredToolCallSpan]:
        """Append and scan new text, retaining lexical state across deltas."""
        start = self.text_len
        self._buffer.write(delta_text)
        self.text_len += len(delta_text)
        if self.done:
            return self.spans

        def end_value(pos: int) -> None:
            if self.key == "parameters":
                self._span_for_update().args_end = pos
            elif self.key == "name" and self.expect == _IN_STRING_VALUE:
                span = self._span_for_update()
                try:
                    span.name = json.loads(self.text_slice(self.value_start, pos))
                    span.name_end = pos
                except json.JSONDecodeError:
                    # Not a valid JSON string: the call can never become ready,
                    # which matches the non-streaming path rejecting the array.
                    span.name = None
            self.expect = _AFTER_VALUE

        def start_value(pos: int, value_state: int) -> None:
            self.value_start = pos
            if self.key == "parameters":
                self._span_for_update().args_start = pos
            self.expect = value_state

        for i, ch in enumerate(delta_text, start):
            if self.in_string:
                if self.escaped:
                    self.escaped = False
                elif ch == "\\":
                    self.escaped = True
                elif ch == '"':
                    self.in_string = False
                    if self.depth == 2 and self.cur is not None:
                        if self.expect == _EXPECT_KEY:
                            self.key = self.text_slice(self.string_start + 1, i)
                            self.expect = _EXPECT_COLON
                        elif self.expect == _IN_STRING_VALUE:
                            end_value(i + 1)
                continue

            if ch == '"':
                self.in_string = True
                self.string_start = i
                if (
                    self.depth == 2
                    and self.cur is not None
                    and self.expect == _EXPECT_VALUE
                ):
                    start_value(i, _IN_STRING_VALUE)
                continue

            if ch in "{[":
                if self.depth == 0:
                    if ch != "[":
                        self.done = True
                        return self.spans
                elif self.depth == 1:
                    if ch != "{":
                        self.done = True
                        return self.spans
                    self.cur = _RequiredToolCallSpan()
                    self.spans.append(self.cur)
                    self.expect = _EXPECT_KEY
                    self.key = None
                elif (
                    self.depth == 2
                    and self.cur is not None
                    and self.expect == _EXPECT_VALUE
                ):
                    start_value(i, _IN_CONTAINER_VALUE)
                self.depth += 1
                continue

            if ch in "}]":
                if (
                    self.depth == 2
                    and self.cur is not None
                    and self.expect == _IN_SCALAR_VALUE
                ):
                    end_value(i)
                self.depth -= 1
                if (
                    self.depth == 2
                    and self.cur is not None
                    and self.expect == _IN_CONTAINER_VALUE
                ):
                    end_value(i + 1)
                elif self.depth == 1:
                    if self.cur is not None and self.cur.ready:
                        self._closed_ready = True
                    self.cur = None
                elif self.depth <= 0:
                    self.done = True
                    return self.spans
                continue

            if self.depth != 2 or self.cur is None:
                continue

            if ch == ":":
                if self.expect == _EXPECT_COLON:
                    self.expect = _EXPECT_VALUE
            elif ch == ",":
                if self.expect == _IN_SCALAR_VALUE:
                    end_value(i)
                self.expect = _EXPECT_KEY
                self.key = None
            elif ch.isspace():
                if self.expect == _IN_SCALAR_VALUE:
                    end_value(i)
            elif self.expect == _EXPECT_VALUE:
                start_value(i, _IN_SCALAR_VALUE)

        return self.spans


def extract_required_tool_call_streaming(
    *,
    delta_text: str,
    scanner: RequiredToolCallScanner,
    tool_call_idx: int | None,
    tool_call_id_type: str,
) -> tuple[DeltaMessage | None, bool]:
    """Stream required tool calls from new text using a per-stream scanner.

    The first chunk of each call carries its id, name and available arguments;
    subsequent chunks carry only new argument text. A delta may start several
    calls. The scanner owns accumulated text and lexical state.
    """
    sent_len = scanner.text_len
    spans = scanner.scan(delta_text)

    tool_calls: list[DeltaToolCall] = []
    started = 0
    for index in range(scanner.next_span_idx, len(spans)):
        span = spans[index]
        if not span.ready:
            break
        assert span.args_start is not None
        end = span.args_end
        if end is None:
            end = scanner.text_len
        else:
            # This delta emits any remaining arguments for the completed call.
            scanner.next_span_idx = index + 1
        if span.ready_at(sent_len):
            if end > sent_len:
                tool_calls.append(
                    DeltaToolCall(
                        index=index,
                        function=DeltaFunctionCall(
                            # OpenAI API returns None instead of name every time
                            name=None,
                            arguments=delta_text[: end - sent_len],
                        ),
                    )
                )
            continue

        idx = None if tool_call_idx is None else tool_call_idx + started
        started += 1
        tool_calls.append(
            DeltaToolCall(
                id=make_tool_call_id(
                    id_type=tool_call_id_type, func_name=span.name, idx=idx
                ),
                type="function",
                index=index,
                function=DeltaFunctionCall(
                    name=span.name,
                    arguments=scanner.text_slice(span.args_start, end),
                ),
            )
        )

    if not tool_calls:
        return None, scanner.has_ready_span
    return DeltaMessage(tool_calls=tool_calls), True
