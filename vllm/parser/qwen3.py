# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen3 parser for tool calls and reasoning.

Qwen3 XML tool call format::

    <tool_call>
    <function=func_name>
    <parameter=key>value</parameter>
    </function>
    </tool_call>

The argument body consists of `<parameter=NAME>VALUE</parameter>` tags.
The `_qwen3_arg_converter` parses these into a JSON object.
"""

from __future__ import annotations

import functools
import json
from collections.abc import Sequence
from typing import TYPE_CHECKING

import regex as re

from vllm.entrypoints.generate.base.protocol import ExtractedToolCallInformation
from vllm.parser.engine.events import EventType, SemanticEvent
from vllm.parser.engine.parser_engine import ParserEngine
from vllm.parser.engine.parser_engine_config import (
    ArgValueExtender,
    ParserEngineConfig,
    ParserState,
    Transition,
)
from vllm.parser.engine.streaming_parser_engine import StreamingParserEngine
from vllm.parser.engine.token_id_scanner import DROP_TERMINAL

if TYPE_CHECKING:
    from vllm.entrypoints.openai.chat_completion.protocol import (
        ChatCompletionRequest,
    )
    from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
    from vllm.tokenizers import TokenizerLike
    from vllm.tool_parsers.abstract_tool_parser import Tool

THINK_START = "<think>"
THINK_END = "</think>"
TOOL_CALL_START = "<tool_call>"
TOOL_CALL_END = "</tool_call>"
CHATML_TURN_BOUNDARIES = frozenset(("<|im_start|>", "<|im_end|>"))
FUNC_PREFIX = "<function="
FUNC_END = "</function>"
PARAM_START = "<parameter="
PARAM_END = "</parameter>"

_PARAM_RE = re.compile(
    r"<\s*parameter\s*=\s*([^>]*)>"
    r"(.*?)"
    r"(?:<\s*/\s*parameter\s*>"
    r"(?=\s*(?:<\s*parameter\s*=|<\s*/\s*function\s*>\s*(?:<\s*/\s*tool_call\s*>\s*)?$|$))"
    r"|(?=<\s*parameter\s*=))",
    re.DOTALL,
)
_PARTIAL_PARAM_RE = re.compile(r"<\s*parameter\s*=\s*([^>]+)>(.*)$", re.DOTALL)
_PARAM_OPENER_RE = re.compile(r"<\s*parameter\s*=")
_WS_PARAM_OPENER_RE = re.compile(r"\s*<\s*parameter\s*=")
_PARAM_END_TAG_RE = re.compile(r"<\s*/\s*parameter\s*>")


def _find_pending_param_end(value: str) -> int | None:
    """Return the start of a trailing `</parameter>` whose role is still
    ambiguous during streaming, or `None` if no such tail is present.

    A `</parameter>` at the end of an open parameter value followed only by
    optional whitespace (and possibly an incomplete `<parameter=` prefix)
    could still be either the real closing tag or literal parameter data.
    """
    if "parameter" not in value:
        return None
    last_match: re.Match | None = None
    for match in _PARAM_END_TAG_RE.finditer(value):
        last_match = match
    if last_match is None:
        return None
    tail = value[last_match.end() :].lstrip()
    if not tail:
        return last_match.start()
    if (
        tail.startswith("<")
        and _PARAM_OPENER_RE.fullmatch(tail, partial=True) is not None
        and _PARAM_OPENER_RE.fullmatch(tail) is None
    ):
        return last_match.start()
    return None


def _trim_wrapping_newlines(value: str) -> str:
    """Strip one leading and one trailing newline (the Qwen3 template markup)."""
    if value.startswith("\n"):
        value = value[1:]
    if value.endswith("\n"):
        value = value[:-1]
    return value


class _ClosedParams:
    """Closed parameters of a raw argument text, reused by longer texts.

    Raw arguments only grow while a call streams, so a parse of a text that
    extends `text` resumes after its last closed parameter.
    """

    __slots__ = ("text", "end", "params", "outside")

    def __init__(self) -> None:
        self.text = ""  # raw text the closed parameters depend on
        self.end = 0  # end of the last closed parameter in ``text``
        self.params: dict[str, str] = {}
        self.outside = ""  # text before ``end`` outside the closed parameters


def _qwen3_parse_params(
    raw_args: str,
    partial: bool,
    closed: _ClosedParams | None = None,
    *,
    trim_newlines: bool = True,
) -> tuple[dict[str, str], re.Match | None]:
    """Return the closed parameters and the open trailing one."""
    params: dict[str, str] = {}
    outside: list[str] = []
    pos = 0
    if closed is not None and raw_args.startswith(closed.text):
        params.update(closed.params)
        outside.append(closed.outside)
        pos = closed.end
    start = pos

    # During streaming (`partial=True`), a `</parameter>` is only confirmed as
    # closing once a following `<parameter=` opener has arrived. Scanning up to
    # the end of the last `<parameter=` opener lets `_PARAM_RE` close every
    # preceding parameter while leaving the trailing parameter open until
    # either a next opener arrives or the function closes (`partial=False`).
    scan_end: int | None = len(raw_args)
    if partial:
        opener_count = 0
        last_opener_end = pos
        for opener_match in _PARAM_OPENER_RE.finditer(raw_args, pos):
            opener_count += 1
            last_opener_end = opener_match.end()
        scan_end = last_opener_end if opener_count >= 2 else None

    if scan_end is not None:
        for match in _PARAM_RE.finditer(raw_args, pos, scan_end):
            outside.append(raw_args[pos : match.start()])
            val = match.group(2)
            params[match.group(1)] = (
                _trim_wrapping_newlines(val) if trim_newlines else val
            )
            pos = match.end()

    if closed is not None and pos > start:
        # A closed value confirmed by a following `<parameter=` opener holds
        # only while that opener remains present at `pos`. A trailing value
        # closed only by end-of-string (`partial=False`, no following opener)
        # must not be cached for reuse on longer strings that extend past it.
        opener = _WS_PARAM_OPENER_RE.match(raw_args, pos)
        if opener is not None:
            closed.text = raw_args[: opener.end()]
            closed.end = pos
            closed.params = dict(params)
            closed.outside = "".join(outside)

    open_param = None
    if partial:
        open_param = _PARTIAL_PARAM_RE.search("".join(outside) + raw_args[pos:])
    return params, open_param


def _qwen3_arg_converter(
    raw_args: str, partial: bool, closed: _ClosedParams | None = None
) -> str:
    params, open_param = _qwen3_parse_params(raw_args, partial, closed)
    if open_param is not None and open_param.group(1):
        value = open_param.group(2)
        pending = _find_pending_param_end(value)
        if pending is not None:
            value = value[:pending]
        params[open_param.group(1)] = _trim_wrapping_newlines(value)

    return json.dumps(params, ensure_ascii=False)


# What ends an open value in ``_PARAM_RE``: a closing tag or the next opener.
_PARAM_VALUE_END_RE = re.compile(r"<\s*/\s*parameter\s*>|<\s*parameter\s*=")


def _param_value_end_window(text: str) -> str:
    """Return the suffix of *text* that may still grow into a value end."""
    start = text.rfind("<")
    if start == -1:
        return ""
    tail = text[start:]
    return tail if _PARAM_VALUE_END_RE.fullmatch(tail, partial=True) else ""


def _param_value_extender(
    raw_args: str, trim_newlines: bool, closed: _ClosedParams | None = None
) -> ArgValueExtender | None:
    """Extend the open trailing `<parameter=...>` value of *raw_args*.

    The extender streams exactly what the converter would for the same text.
    With *trim_newlines* it follows `_trim_wrapping_newlines`: it drops a
    leading newline of the value and holds back a trailing one.
    """
    closed_params, match = _qwen3_parse_params(
        raw_args, True, closed, trim_newlines=trim_newlines
    )
    if match is None:
        return None
    name, value = match.group(1), match.group(2)
    # A repeated key keeps its first position, so its value is not last.
    if name in closed_params:
        return None
    # Wait for the next delta via the converter when a trailing `</parameter>`
    # is still awaiting disambiguation.
    if _find_pending_param_end(value) is not None:
        return None

    window = _param_value_end_window(value)
    started = bool(value)
    held = "\n" if trim_newlines and value.endswith("\n") and value != "\n" else ""

    def extend(delta: str) -> str | None:
        nonlocal window, started, held
        text = window + delta
        if _PARAM_VALUE_END_RE.search(text):
            return None
        window = _param_value_end_window(text)
        if trim_newlines:
            text = held + delta
            if not started and text:
                started = True
                text = text.removeprefix("\n")
            held = "\n" if text.endswith("\n") else ""
            text = text[: len(text) - len(held)]
        else:
            text = delta
        return json.dumps(text, ensure_ascii=False)[1:-1]

    return extend


def _qwen3_arg_value_extender(
    raw_args: str, closed: _ClosedParams | None = None
) -> ArgValueExtender | None:
    return _param_value_extender(raw_args, trim_newlines=True, closed=closed)


@functools.cache
def qwen3_config(
    thinking: bool = True,
    *,
    name: str = "qwen3",
    think_start: str = THINK_START,
    think_end: str = THINK_END,
    tool_start: str = TOOL_CALL_START,
    tool_end: str = TOOL_CALL_END,
    turn_boundary_tokens: frozenset[str] = frozenset(),
) -> ParserEngineConfig:
    return ParserEngineConfig(
        name=name,
        initial_state=ParserState.REASONING if thinking else ParserState.CONTENT,
        wait_for_reasoning=thinking,
        turn_boundary_tokens=turn_boundary_tokens,
        terminals={
            # Reasoning terminals
            "THINK_START": think_start,
            "THINK_END": think_end,
            # Tool call terminals
            "TOOL_START": tool_start,
            "TOOL_END": tool_end,
            "FUNC_PREFIX": FUNC_PREFIX,
            "FUNC_END": FUNC_END,
            "PARAM_START": PARAM_START,
            "PARAM_END": PARAM_END,
            "CLOSE_ANGLE": ">",
        },
        token_id_terminals={
            "THINK_START": think_start,
            "THINK_END": think_end,
            "TOOL_START": tool_start,
            "TOOL_END": tool_end,
        },
        transitions={
            # -- Reasoning transitions --
            (ParserState.REASONING, "THINK_START"): Transition(
                ParserState.REASONING,
                (),
            ),
            (ParserState.REASONING, "THINK_END"): Transition(
                ParserState.CONTENT,
                (EventType.REASONING_END,),
            ),
            # Absorb duplicate </think> — model may emit it after
            # already transitioning to CONTENT; drop it silently.
            (ParserState.CONTENT, "THINK_END"): Transition(
                ParserState.CONTENT,
                (),
            ),
            # Tool call directly from reasoning (implicit end)
            (ParserState.REASONING, "TOOL_START"): Transition(
                ParserState.TOOL_PREAMBLE,
                (EventType.REASONING_END, EventType.TOOL_CALL_START),
            ),
            # -- Tool call transitions --
            (ParserState.CONTENT, "TOOL_START"): Transition(
                ParserState.TOOL_PREAMBLE,
                (EventType.REASONING_END, EventType.TOOL_CALL_START),
            ),
            # Fallback: <function= without a preceding <tool_call>
            (ParserState.CONTENT, "FUNC_PREFIX"): Transition(
                ParserState.TOOL_NAME,
                (EventType.TOOL_CALL_START,),
            ),
            (ParserState.TOOL_PREAMBLE, "TOOL_END"): Transition(
                ParserState.CONTENT,
                (EventType.TOOL_CALL_END,),
            ),
            (ParserState.TOOL_PREAMBLE, "FUNC_PREFIX"): Transition(
                ParserState.TOOL_NAME,
                (),
            ),
            (ParserState.TOOL_NAME, "CLOSE_ANGLE"): Transition(
                ParserState.TOOL_ARGS,
                (),
            ),
            # Malformed: </function> while still in TOOL_NAME (no closing >)
            (ParserState.TOOL_NAME, "FUNC_END"): Transition(
                ParserState.TOOL_BETWEEN,
                (EventType.TOOL_CALL_END,),
            ),
            # regression issue 58227
            # <function=...</tool_call>
            # function name is not closed, go to content
            (ParserState.TOOL_NAME, "TOOL_END"): Transition(
                ParserState.CONTENT,
                (EventType.TOOL_CALL_END,),
            ),
            # regression issue 58227
            # <function=...<tool_call>
            # unclosed tool call followed by another tool call
            (ParserState.TOOL_NAME, "TOOL_START"): Transition(
                ParserState.TOOL_PREAMBLE,
                (EventType.TOOL_CALL_END, EventType.TOOL_CALL_START),
            ),
            # regression issue 58227
            # <function=...<function=
            # unclosed function name followed by another function name
            (ParserState.TOOL_NAME, "FUNC_PREFIX"): Transition(
                ParserState.TOOL_NAME,
                (EventType.TOOL_CALL_END, EventType.TOOL_CALL_START),
            ),
            (ParserState.TOOL_ARGS, "FUNC_END"): Transition(
                ParserState.TOOL_BETWEEN,
                (EventType.TOOL_CALL_END,),
            ),
            # regression issue 58227
            # <function=abc>...<function=
            (ParserState.TOOL_ARGS, "FUNC_PREFIX"): Transition(
                ParserState.TOOL_NAME,
                (EventType.TOOL_CALL_END, EventType.TOOL_CALL_START),
            ),
            (ParserState.TOOL_ARGS, "PARAM_START"): Transition(
                ParserState.TOOL_ARGS,
                (EventType.ARG_VALUE_CHUNK,),
            ),
            (ParserState.TOOL_ARGS, "PARAM_END"): Transition(
                ParserState.TOOL_ARGS,
                (EventType.ARG_VALUE_CHUNK,),
            ),
            (ParserState.TOOL_BETWEEN, "TOOL_END"): Transition(
                ParserState.CONTENT,
                (),
            ),
            # Consecutive tool call without closing </tool_call>
            (ParserState.TOOL_BETWEEN, "TOOL_START"): Transition(
                ParserState.TOOL_PREAMBLE,
                (EventType.TOOL_CALL_START,),
            ),
            (ParserState.TOOL_BETWEEN, "FUNC_PREFIX"): Transition(
                ParserState.TOOL_NAME,
                (EventType.TOOL_CALL_START,),
            ),
        },
        arg_converter=_qwen3_arg_converter,
        arg_value_extender=_qwen3_arg_value_extender,
        stream_arg_deltas=True,
        strip_trailing_reasoning_whitespace=False,
        tool_args_json=False,
    )


_PYTHON_STR_PREFIXES = frozenset({"r", "f", "b", "u", "rf", "fr", "rb", "br"})
_QUOTE_OPEN_PRECEDERS = frozenset(" \t\r\n([={:,+-*/<>!&|?;~^%")
_QUOTE_CHARS = frozenset("\"'`")
_MULTILINE_QUOTE_DELIMS = frozenset(('"""', "'''", "```"))


class Qwen3StreamingParserEngine(StreamingParserEngine):
    """Streaming parser engine for Qwen3-family XML tool calls.

    Buffers candidate `</function>` / `</tool_call>` closures inside
    `TOOL_ARGS` until lookahead confirms they sit at a genuine structural
    boundary rather than embedded inside a parameter value (e.g. code strings
    containing literal `</parameter></function></tool_call>`).
    """

    def reset(self, initial_state: ParserState | None = None) -> None:
        super().reset(initial_state)
        self._reset_func_state()

    def _reset_param_quote_state(self) -> None:
        self._quote_delim: str | None = None
        self._quote_escape = False
        self._quote_chars_since_open = 0
        self._triple_close_run = 0
        self._just_closed_empty_quote = ""
        self._ident_prefix = ""
        self._quote_prev_char = ""

    def _reset_func_state(self) -> None:
        self._param_multiline = False
        self._saw_param = False
        self._in_param_header = False
        self._awaiting_param_first_char = False
        self._param_closed_tail = False
        self._param_end_had_nl = False
        self._after_param_end_has_nl = False
        self._param_end_in_quote = False
        self._param_end_in_multiline_quote = False
        self._last_arg_char = ""
        self._reset_param_quote_state()
        self._clear_pending_close()

    def _clear_pending_close(self) -> None:
        self._pending_close: list[tuple[str | None, str, int]] = []
        self._pending_saw_tool_end = False
        self._pending_func_end_had_param_close = False
        self._pending_func_end_param_end_had_nl = False
        self._pending_func_end_after_param_has_nl = False
        self._pending_func_end_in_quote = False
        self._pending_func_end_in_multiline_quote = False

    def _update_quote_state(self, text: str) -> None:
        if not text:
            return
        delim = self._quote_delim
        # Fast path: plain text outside quotes with no quote characters.
        if (
            delim is None
            and not self._just_closed_empty_quote
            and '"' not in text
            and "'" not in text
            and "`" not in text
        ):
            last = text[-1]
            self._quote_prev_char = last
            if last.isalnum() or last == "_":
                i = len(text) - 1
                limit = max(0, len(text) - 3)
                while i > limit and (text[i - 1].isalnum() or text[i - 1] == "_"):
                    i -= 1
                tail_word = text[i:]
                if i == 0:
                    if len(self._ident_prefix) <= 2:
                        self._ident_prefix = (self._ident_prefix + tail_word)[:3]
                else:
                    self._ident_prefix = tail_word[:3]
            else:
                self._ident_prefix = ""
            return

        # Fast path: inside a quote with no delimiter, escape, or newline.
        if (
            delim is not None
            and not self._quote_escape
            and delim[0] not in text
            and "\\" not in text
            and (len(delim) == 3 or "\n" not in text)
        ):
            self._quote_chars_since_open += len(text)
            self._triple_close_run = 0
            self._quote_prev_char = text[-1]
            return

        for ch in text:
            if self._quote_delim is not None:
                d = self._quote_delim
                if self._quote_escape:
                    self._quote_escape = False
                    self._triple_close_run = 0
                    self._quote_chars_since_open += 1
                    self._quote_prev_char = ch
                    continue
                if ch == "\\":
                    self._quote_escape = True
                    self._triple_close_run = 0
                    self._quote_chars_since_open += 1
                    self._quote_prev_char = ch
                    continue
                if len(d) == 3:
                    if ch == d[0]:
                        self._triple_close_run += 1
                        if self._triple_close_run == 3:
                            self._quote_delim = None
                            self._triple_close_run = 0
                            self._quote_chars_since_open = 0
                            self._just_closed_empty_quote = ""
                            self._ident_prefix = ""
                    else:
                        self._triple_close_run = 0
                        self._quote_chars_since_open += 1
                else:
                    if ch == "\n":
                        self._quote_delim = None
                        self._quote_chars_since_open = 0
                        self._just_closed_empty_quote = ""
                        self._ident_prefix = ""
                    elif ch == d:
                        was_empty = self._quote_chars_since_open == 0
                        self._quote_delim = None
                        self._quote_chars_since_open = 0
                        self._just_closed_empty_quote = d if was_empty else ""
                        self._ident_prefix = ""
                    else:
                        self._quote_chars_since_open += 1
                self._quote_prev_char = ch
                continue

            if ch in _QUOTE_CHARS:
                if self._just_closed_empty_quote == ch:
                    self._quote_delim = ch * 3
                    self._quote_escape = False
                    self._quote_chars_since_open = 0
                    self._triple_close_run = 0
                    self._just_closed_empty_quote = ""
                    self._ident_prefix = ""
                else:
                    self._just_closed_empty_quote = ""
                    can_open = (
                        ch == "`"
                        or not self._quote_prev_char
                        or self._quote_prev_char in _QUOTE_OPEN_PRECEDERS
                        or self._ident_prefix.lower() in _PYTHON_STR_PREFIXES
                    )
                    if can_open:
                        self._quote_delim = ch
                        self._quote_escape = False
                        self._quote_chars_since_open = 0
                        self._triple_close_run = 0
                    self._ident_prefix = ""
            else:
                self._just_closed_empty_quote = ""
                if ch.isalnum() or ch == "_":
                    if len(self._ident_prefix) <= 2:
                        self._ident_prefix += ch
                else:
                    self._ident_prefix = ""
            self._quote_prev_char = ch

    def _observe_arg_text(self, text: str, terminal: str | None = None) -> None:
        if terminal == "PARAM_START":
            self._saw_param = True
            self._in_param_header = True
            self._param_multiline = False
            self._awaiting_param_first_char = False
            self._param_closed_tail = False
            self._param_end_had_nl = False
            self._after_param_end_has_nl = False
            self._param_end_in_quote = False
            self._param_end_in_multiline_quote = False
            self._reset_param_quote_state()
            self._last_arg_char = "="
            return

        if terminal == "PARAM_END":
            self._in_param_header = False
            self._awaiting_param_first_char = False
            self._param_closed_tail = True
            self._param_end_had_nl = self._last_arg_char == "\n"
            self._after_param_end_has_nl = False
            self._param_end_in_quote = self._quote_delim is not None
            self._param_end_in_multiline_quote = (
                self._quote_delim in _MULTILINE_QUOTE_DELIMS
            )
            self._update_quote_state(text)
            self._last_arg_char = ">"
            return

        if not text:
            return

        if self._in_param_header:
            gt = text.find(">")
            if gt >= 0:
                self._in_param_header = False
                after_gt = text[gt + 1 :]
                if after_gt:
                    self._param_multiline = after_gt.startswith("\n")
                    self._awaiting_param_first_char = False
                    self._update_quote_state(after_gt)
                else:
                    self._awaiting_param_first_char = True
            self._last_arg_char = text[-1]
            return

        if self._awaiting_param_first_char:
            self._param_multiline = text.startswith("\n")
            self._awaiting_param_first_char = False

        if self._param_closed_tail:
            if text.isspace():
                if "\n" in text:
                    self._after_param_end_has_nl = True
            else:
                self._param_closed_tail = False
                self._after_param_end_has_nl = False

        self._update_quote_state(text)
        self._last_arg_char = text[-1]

    def _is_valid_structural_close(self) -> bool:
        if not self._saw_param:
            return True
        if not self._pending_func_end_had_param_close:
            return False
        if self._pending_func_end_in_multiline_quote:
            return False
        if self._param_multiline:
            return self._pending_func_end_param_end_had_nl
        # Inline parameter (`<parameter=k>val</parameter>`): whitespace between
        # closing tags is optional, but a compact `</parameter></function>`
        # inside an open quoted literal is embedded data rather than a close.
        return not (
            not self._pending_func_end_after_param_has_nl
            and self._pending_func_end_in_quote
        )

    def _cancel_pending_close(self) -> list[SemanticEvent]:
        pending = self._pending_close
        self._clear_pending_close()
        if not pending:
            return []
        text = "".join(item_text for _, item_text, _ in pending)
        token_count = sum(tc for _, _, tc in pending)
        self._observe_arg_text(text)
        return super()._emit_for_state(text, token_count)

    def _confirm_pending_close(self) -> list[SemanticEvent]:
        pending = self._pending_close
        saw_tool_end = self._pending_saw_tool_end
        self._clear_pending_close()
        if not pending:
            return []
        func_term, func_val, func_tc = pending[0]
        assert func_term == "FUNC_END"
        events = super()._on_terminal(func_term, func_val, func_tc)
        if saw_tool_end:
            trailing_ws: list[tuple[str, int]] = []
            passed_tool_end = False
            for term, val, tc in pending[1:]:
                if term == "TOOL_END" and not passed_tool_end:
                    events.extend(super()._on_terminal(term, val, tc))
                    passed_tool_end = True
                elif passed_tool_end and val:
                    trailing_ws.append((val, tc))
            for val, tc in trailing_ws:
                events.extend(super()._emit_for_state(val, tc))
        return events

    def _apply_transition(
        self,
        transition: Transition,
        value: str,
        token_count: int = 0,
    ) -> list[SemanticEvent]:
        prev_state = self.state
        events = super()._apply_transition(transition, value, token_count)
        if self.state in (
            ParserState.TOOL_PREAMBLE,
            ParserState.TOOL_NAME,
            ParserState.CONTENT,
        ) or (
            self.state == ParserState.TOOL_ARGS and prev_state != ParserState.TOOL_ARGS
        ):
            self._reset_func_state()
        return events

    def _flush_pending_with_arg(
        self, text: str, token_count: int = 0
    ) -> list[SemanticEvent]:
        events = self._cancel_pending_close()
        self._observe_arg_text(text)
        events.extend(super()._emit_for_state(text, token_count))
        return events

    def _emit_for_state(self, text: str, token_count: int = 0) -> list[SemanticEvent]:
        if not self.skip_tool_parsing and self.state == ParserState.TOOL_ARGS:
            if self._pending_close:
                if not text or text.isspace():
                    self._pending_close.append((None, text, token_count))
                    return []
                return self._flush_pending_with_arg(text, token_count)
            self._observe_arg_text(text)
        return super()._emit_for_state(text, token_count)

    def _on_terminal(
        self, terminal: str, value: str, token_count: int = 0
    ) -> list[SemanticEvent]:
        if self.skip_tool_parsing or self.state != ParserState.TOOL_ARGS:
            return super()._on_terminal(terminal, value, token_count)

        if self._has_drops and terminal == DROP_TERMINAL:
            return []

        if self._pending_close:
            if terminal == "TOOL_END":
                if not self._pending_saw_tool_end:
                    if self._is_valid_structural_close():
                        events = self._confirm_pending_close()
                        events.extend(
                            super()._on_terminal(terminal, value, token_count)
                        )
                        return events
                    self._pending_close.append((terminal, value, token_count))
                    self._pending_saw_tool_end = True
                    return []
                return self._flush_pending_with_arg(value, token_count)

            if terminal == "TOOL_START":
                if self._pending_saw_tool_end or self._is_valid_structural_close():
                    events = self._confirm_pending_close()
                    events.extend(super()._on_terminal(terminal, value, token_count))
                    return events
                return self._flush_pending_with_arg(value, token_count)

            if terminal == "FUNC_PREFIX":
                if not self._pending_saw_tool_end and self._is_valid_structural_close():
                    events = self._confirm_pending_close()
                    events.extend(super()._on_terminal(terminal, value, token_count))
                    return events
                return self._flush_pending_with_arg(value, token_count)

            if terminal == "FUNC_END":
                events = self._cancel_pending_close()
                self._start_pending_func_end(value, token_count)
                return events

            events = self._cancel_pending_close()
            if terminal in ("PARAM_START", "PARAM_END"):
                self._observe_arg_text(value, terminal)
            events.extend(super()._on_terminal(terminal, value, token_count))
            return events

        if terminal == "FUNC_END":
            self._start_pending_func_end(value, token_count)
            return []

        if terminal in ("PARAM_START", "PARAM_END"):
            self._observe_arg_text(value, terminal)
        return super()._on_terminal(terminal, value, token_count)

    def _start_pending_func_end(self, value: str, token_count: int) -> None:
        self._pending_close = [("FUNC_END", value, token_count)]
        self._pending_saw_tool_end = False
        self._pending_func_end_had_param_close = self._param_closed_tail
        self._pending_func_end_param_end_had_nl = self._param_end_had_nl
        self._pending_func_end_after_param_has_nl = self._after_param_end_has_nl
        self._pending_func_end_in_quote = self._param_end_in_quote
        self._pending_func_end_in_multiline_quote = self._param_end_in_multiline_quote

    def finish(self) -> list[SemanticEvent]:
        events = self._process_scanner_items(self._scanner.flush_pending())
        events.extend(self._process_lex_tokens(self._lexer.flush()))
        if self._pending_close:
            events.extend(self._confirm_pending_close())
            if self.state == ParserState.TOOL_BETWEEN:
                self.state = ParserState.CONTENT
        self._record_reasoning_tokens(events)
        events.extend(super().finish())
        return events


class Qwen3Parser(ParserEngine):
    """Qwen3 parser: `<think>`/`</think>` reasoning +
    `<tool_call>` XML tool calls in a single engine.

    - `<tool_call>` as implicit reasoning end (a grammar transition, so it
      also feeds `is_reasoning_end` and the structured-output gate)

    Subclasses that share the grammar but differ only in the four wrapper
    token strings (reasoning + tool-call) override the class attributes
    below; everything else is inherited unchanged.
    """

    _streaming_engine_cls = Qwen3StreamingParserEngine
    CONFIG_NAME = "qwen3"
    THINK_START = THINK_START
    THINK_END = THINK_END
    TOOL_START = TOOL_CALL_START
    TOOL_END = TOOL_CALL_END
    TURN_BOUNDARIES: frozenset[str] = CHATML_TURN_BOUNDARIES

    def __init__(
        self,
        tokenizer: TokenizerLike,
        tools: list[Tool] | None = None,
        **kwargs,
    ) -> None:
        chat_kwargs = kwargs.get("chat_template_kwargs", {}) or {}
        thinking = chat_kwargs.get("enable_thinking", True)
        if "parser_engine_config" not in kwargs:
            kwargs["parser_engine_config"] = qwen3_config(
                thinking=thinking,
                name=self.CONFIG_NAME,
                think_start=self.THINK_START,
                think_end=self.THINK_END,
                tool_start=self.TOOL_START,
                tool_end=self.TOOL_END,
                turn_boundary_tokens=self.TURN_BOUNDARIES,
            )
        self.thinking_enabled = thinking
        super().__init__(
            tokenizer,
            tools,
            **kwargs,
        )
        # Each streaming conversion resumes after the last closed parameter.
        self._closed_params: _ClosedParams | None = None
        if self._arg_converter is _qwen3_arg_converter:
            closed = _ClosedParams()
            self._closed_params = closed
            self._arg_converter = functools.partial(_qwen3_arg_converter, closed=closed)
            self._arg_value_extender = functools.partial(
                _qwen3_arg_value_extender, closed=closed
            )

    def _reset(self, initial_state: ParserState | None = None) -> None:
        super()._reset(initial_state=initial_state)
        if self._closed_params is not None:
            self._closed_params.text = ""
            self._closed_params.end = 0
            self._closed_params.params.clear()
            self._closed_params.outside = ""

    def _single_pass_parse(
        self,
        text: str,
        token_ids: Sequence[int],
        initial_state: ParserState | None = None,
    ) -> tuple[str | None, str | None, ExtractedToolCallInformation]:
        saved_strip = self._strip_content_ws_with_tools
        self._strip_content_ws_with_tools = False
        try:
            reasoning, content, tool_call_info = super()._single_pass_parse(
                text, token_ids, initial_state=initial_state
            )
        finally:
            self._strip_content_ws_with_tools = saved_strip

        trailing = self._deferred_content
        self._deferred_content = ""
        combined = (content or "") + trailing
        final_content = (
            self._strip_content_whitespace(combined, tool_call_info.tools_called)
            if combined
            else None
        )
        if final_content != tool_call_info.content:
            tool_call_info = ExtractedToolCallInformation(
                tools_called=tool_call_info.tools_called,
                tool_calls=tool_call_info.tool_calls,
                content=final_content,
            )
        return reasoning, final_content, tool_call_info

    def extract_reasoning(
        self,
        model_output: str,
        request: ChatCompletionRequest | ResponsesRequest,
    ) -> tuple[str | None, str | None]:
        if not self.thinking_enabled:
            return None, model_output
        return super().extract_reasoning(model_output, request)
