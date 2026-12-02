# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ricursive Ripple parser for reasoning and tool calls.

Ripple decides per turn whether to think; the generation prompt does not open
`<think>`. Tool calls are JSON objects in Hermes-style tags::

    <think>
    ...reasoning...
    </think>
    ...content...
    <tool_call>
    {"name": "get_weather", "arguments": {"city": "Paris"}}
    </tool_call>

The markers are plain text, not special tokens.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

from vllm.parser.engine.events import EventType, SemanticEvent
from vllm.parser.engine.parser_engine import ParserEngine
from vllm.parser.engine.parser_engine_config import (
    ParserEngineConfig,
    ParserState,
    Transition,
)
from vllm.parser.engine.streaming_parser_engine import StreamingParserEngine
from vllm.parser.utils import extract_json_member_object

if TYPE_CHECKING:
    from vllm.tokenizers import TokenizerLike
    from vllm.tool_parsers.abstract_tool_parser import Tool

THINK_START = "<think>"
THINK_END = "</think>"
TOOL_CALL_START = "<tool_call>"
TOOL_CALL_END = "</tool_call>"


def _framed(marker: str, before: bool = True, after: bool = True) -> tuple[str, ...]:
    """Spellings of `marker` with its optional framing newlines, longest first."""
    heads = ("\n", "") if before else ("",)
    tails = ("\n", "") if after else ("",)
    spellings = {head + marker + tail for head in heads for tail in tails}
    return tuple(sorted(spellings, key=len, reverse=True))


def _ripple_arg_converter(raw_args: str, partial: bool) -> str:
    args = extract_json_member_object(raw_args, "arguments")
    return args if args is not None else ("" if partial else "{}")


@functools.cache
def ripple_config() -> ParserEngineConfig:
    return ParserEngineConfig(
        name="ripple",
        initial_state=ParserState.CONTENT,
        # Reasoning is optional, so structured output applies from the first
        # token and the model answers directly.
        wait_for_reasoning=False,
        terminals={
            # The chat template frames each marker with newlines
            # ("<think>\n...\n</think>\n", "\n<tool_call>\n...\n</tool_call>"),
            # so they belong to the markers rather than the content. The
            # tool-call opener additionally requires the trailing newline so
            # that prose merely mentioning it stays literal text.
            "THINK_START": _framed(THINK_START, before=False),
            # The reasoning closer needs a newline on at least one side, so a
            # mention inside a sentence of reasoning stays literal text.
            "THINK_END": (
                "\n" + THINK_END + "\n",
                "\n" + THINK_END,
                THINK_END + "\n",
            ),
            "TOOL_START": ("\n" + TOOL_CALL_START + "\n", TOOL_CALL_START + "\n"),
            "TOOL_END": _framed(TOOL_CALL_END, after=False),
        },
        transitions={
            (ParserState.CONTENT, "THINK_START"): Transition(
                ParserState.REASONING,
                (EventType.REASONING_START,),
            ),
            (ParserState.REASONING, "THINK_END"): Transition(
                ParserState.CONTENT,
                (EventType.REASONING_END,),
            ),
            (ParserState.CONTENT, "THINK_END"): Transition(ParserState.CONTENT),
            # Ripple closes reasoning before calling, so a call block inside
            # reasoning is held: it is a call only if the output ends after
            # it (see RippleStreamingParserEngine._hold_terminal).
            (ParserState.REASONING, "TOOL_START"): Transition(
                ParserState.TOOL_ARGS,
                (EventType.REASONING_END, EventType.TOOL_CALL_START),
            ),
            (ParserState.CONTENT, "TOOL_START"): Transition(
                ParserState.TOOL_ARGS,
                (EventType.TOOL_CALL_START,),
            ),
            (ParserState.TOOL_ARGS, "TOOL_END"): Transition(
                ParserState.CONTENT,
                (EventType.TOOL_CALL_END,),
            ),
        },
        arg_converter=_ripple_arg_converter,
        # Streaming cannot retract text it already sent, so keep the
        # non-streaming content the same.
        strip_content_whitespace_with_tools=False,
    )


_PLAIN_STATES = (ParserState.CONTENT, ParserState.REASONING)
_THINK_TERMINALS = ("THINK_START", "THINK_END")
_CALL_BODY_KEYS = ('"name"', '"arguments"')


def _call_body_verdict(body: str) -> bool | None:
    """Whether the text after a tool-call opener starts a call object.

    Returns True once it reads `{"name":` (or `{"arguments":`), False as soon
    as it cannot, and None while undecided.
    """
    rest = body.lstrip()
    if not rest:
        return None
    if rest[0] != "{":
        return False
    rest = rest[1:].lstrip()
    if not rest:
        return None
    for key in _CALL_BODY_KEYS:
        if key.startswith(rest):
            return None
        if rest.startswith(key):
            after = rest[len(key) :].lstrip()
            return None if not after else after[0] == ":"
    return False


class RippleStreamingParserEngine(StreamingParserEngine):
    def reset(self, initial_state: ParserState | None = None) -> None:
        super().reset(initial_state)
        self._content_started = False
        # A tool-call opener is held until the text after it shows whether a
        # call object follows; otherwise it was prose and is emitted as text.
        self._pending_open: tuple[str, int] | None = None
        self._pending_body = ""
        self._pending_token_count = 0
        # Call blocks met inside reasoning, held as (terminal or None, text,
        # token count) until what follows shows whether they were real calls.
        self._held: list[tuple[str | None, str, int]] | None = None
        self._held_after_call = False
        self._held_body = ""
        self._held_verdict: bool | None = None

    def _emit_for_state(self, text: str, token_count: int = 0) -> list[SemanticEvent]:
        if self._held is not None:
            return self._hold_text(text, token_count)
        if self._pending_open is not None:
            self._pending_body += text
            self._pending_token_count += token_count
            verdict = _call_body_verdict(self._pending_body)
            return [] if verdict is None else self._resolve_pending(verdict)
        # A tool call forwarded as text by the reasoning pass is not the answer.
        if (
            not self._content_started
            and self.state is ParserState.CONTENT
            and not self._in_skipped_tool_span
            and text.strip()
        ):
            self._content_started = True
        return super()._emit_for_state(text, token_count)

    def _resolve_pending(self, is_call: bool) -> list[SemanticEvent]:
        assert self._pending_open is not None
        value, token_count = self._pending_open
        body, body_token_count = self._pending_body, self._pending_token_count
        self._pending_open = None
        self._pending_body = ""
        self._pending_token_count = 0
        if not is_call:
            return self._emit_for_state(value + body, token_count + body_token_count)
        events = self._apply_terminal("TOOL_START", value, token_count)
        if body:
            events.extend(self._emit_for_state(body, body_token_count))
        return events

    def _hold_text(self, text: str, token_count: int) -> list[SemanticEvent]:
        assert self._held is not None
        self._held.append((None, text, token_count))
        if not self._held_after_call:
            if self._held_verdict is None:
                self._held_body += text
                self._held_verdict = _call_body_verdict(self._held_body)
            return [] if self._held_verdict is not False else self._release_held(False)
        # Text after the call block: a real call ends the output.
        return [] if not text.strip() else self._release_held(False)

    def _hold_terminal(
        self, terminal: str, value: str, token_count: int
    ) -> list[SemanticEvent]:
        assert self._held is not None
        if not self._held_after_call:
            if self._held_verdict is not True:
                # A marker before any call object: the block was text.
                if terminal == "TOOL_END":
                    self._held.append((None, value, token_count))
                    return self._release_held(False)
                return self._release_held(False) + self._on_terminal(
                    terminal, value, token_count
                )
            # Markers inside a call body are argument text, as in TOOL_ARGS.
            self._held.append((terminal, value, token_count))
            self._held_after_call = terminal == "TOOL_END"
            return []
        if terminal == "TOOL_START":
            # Back-to-back calls are judged together.
            self._held.append((terminal, value, token_count))
            self._held_after_call = False
            self._held_body = ""
            self._held_verdict = None
            return []
        return self._release_held(False) + self._on_terminal(
            terminal, value, token_count
        )

    def _release_held(self, is_call: bool) -> list[SemanticEvent]:
        assert self._held is not None
        items, self._held = self._held, None
        self._held_after_call = False
        self._held_body = ""
        self._held_verdict = None
        if not is_call:
            text = "".join(value for _, value, _ in items)
            return self._emit_for_state(text, sum(count for _, _, count in items))
        _, value, token_count = items[0]
        events = self._apply_terminal("TOOL_START", value, token_count)
        for terminal, value, token_count in items[1:]:
            if terminal is None:
                events.extend(self._emit_for_state(value, token_count))
            else:
                events.extend(self._on_terminal(terminal, value, token_count))
        return events

    def _on_terminal(
        self, terminal: str, value: str, token_count: int = 0
    ) -> list[SemanticEvent]:
        if self._held is not None:
            return self._hold_terminal(terminal, value, token_count)
        events: list[SemanticEvent] = []
        if self._pending_open is not None:
            # Another marker arrived before a call object did.
            events = self._resolve_pending(
                _call_body_verdict(self._pending_body) is True
            )
        if terminal in _THINK_TERMINALS and (
            # Reasoning markers inside a forwarded tool call are argument text.
            self._in_skipped_tool_span
            or (self._content_started and self.state is ParserState.CONTENT)
        ):
            return events + self._emit_for_state(value, token_count)
        if (
            terminal == "TOOL_START"
            and self.state in _PLAIN_STATES
            and not self._in_skipped_tool_span
        ):
            if self.state is ParserState.REASONING:
                self._held = [(terminal, value, token_count)]
                return events
            self._pending_open = (value, token_count)
            return events
        return events + self._apply_terminal(terminal, value, token_count)

    def _apply_terminal(
        self, terminal: str, value: str, token_count: int = 0
    ) -> list[SemanticEvent]:
        content_started = self._content_started
        events = super()._on_terminal(terminal, value, token_count)
        if self.skip_tool_parsing and terminal in self._tool_terminals:
            # Forwarded tool-call markers are not answer content either.
            self._content_started = content_started
        return events

    def finish(self) -> list[SemanticEvent]:
        events = self._process_scanner_items(self._scanner.flush_pending())
        events.extend(self._process_lex_tokens(self._lexer.flush()))
        if self._held is not None:
            # The output ended after the held call block: it was a real call.
            events.extend(self._release_held(self._held_verdict is True))
        if self._pending_open is not None:
            # The output ended before a call object: the opener was text.
            events.extend(self._resolve_pending(False))
        self._record_reasoning_tokens(events)
        return events + super().finish()


class RippleParser(ParserEngine):
    CONFIG_NAME = "ripple"
    _streaming_engine_cls = RippleStreamingParserEngine

    def __init__(
        self,
        tokenizer: TokenizerLike,
        tools: list[Tool] | None = None,
        **kwargs,
    ) -> None:
        # The chat template has no thinking switch.
        kwargs.pop("chat_template_kwargs", None)
        kwargs.setdefault("parser_engine_config", ripple_config())
        super().__init__(tokenizer, tools, **kwargs)

    @property
    def reasoning_end_str(self) -> str:
        # The thinking budget matches this as token ids. The template's leading
        # newline merges into the previous token, so leave it out.
        return THINK_END + "\n"
