# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Streaming parser engine that orchestrates token ID scanning,
incremental lexing, and state-machine-driven semantic event emission."""

from __future__ import annotations

import functools
from collections.abc import Sequence
from dataclasses import dataclass

from vllm.parser.engine.events import EventType, SemanticEvent
from vllm.parser.engine.incremental_lexer import (
    CONTENT_TERMINAL,
    IncrementalLexer,
    LexerShape,
    LexToken,
    TerminalDef,
    terminals_from_literals,
)
from vllm.parser.engine.parser_engine_config import (
    ParserEngineConfig,
    ParserState,
    ToolCallBodyCollection,
    Transition,
)
from vllm.parser.engine.token_id_scanner import (
    DROP_TERMINAL,
    LexerInput,
    PreLexedTerminal,
    TextChunk,
    TokenIDScanner,
)


@dataclass(slots=True)
class _DropInfo:
    lexer_shape: LexerShape
    extra_token_ids: dict[int, str]


def _build_drop_info(
    config: ParserEngineConfig,
    tokenizer,
) -> _DropInfo | None:
    try:
        special_tokens = tuple(tokenizer.all_special_tokens)
        special_ids = tuple(tokenizer.all_special_ids)
    except (AttributeError, NotImplementedError):
        return None

    configured_texts = (
        frozenset(config.token_id_terminals.values())
        | config.terminal_literals
        | config.preserve_tokens
    )
    return _compute_drop_info(
        tuple(config.terminals.items()),
        configured_texts,
        special_tokens,
        special_ids,
    )


@functools.lru_cache(maxsize=32)
def _compute_drop_info(
    terminals: tuple[tuple[str, str | tuple[str, ...]], ...],
    configured_texts: frozenset[str],
    special_tokens: tuple[str, ...],
    special_ids: tuple[int, ...],
) -> _DropInfo | None:
    if not special_tokens:
        return None

    extra_token_ids: dict[int, str] = {}
    drop_texts: set[str] = set()
    for text, tid in zip(special_tokens, special_ids):
        if text not in configured_texts:
            extra_token_ids[tid] = DROP_TERMINAL
            drop_texts.add(text)

    if not drop_texts:
        return None

    import regex as re

    drop_terminal_defs = [
        TerminalDef(
            name=DROP_TERMINAL,
            pattern=re.compile(re.escape(text)),
            is_literal=True,
            literal=text,
        )
        for text in drop_texts
    ]

    all_terminal_defs = terminals_from_literals(dict(terminals)) + drop_terminal_defs
    lexer_shape = LexerShape(all_terminal_defs)

    return _DropInfo(
        lexer_shape=lexer_shape,
        extra_token_ids=extra_token_ids,
    )


class StreamingParserEngine:
    """Consumes `(delta_text, delta_token_ids)` pairs and produces a
    stream of `SemanticEvent` instances.

    This is the main entry point for streaming parsing.
    Create one per request (it is stateful).

    The pipeline is::

        delta_text + delta_token_ids
            → TokenIDScanner  (special token pre-lexing)
            → IncrementalLexer  (text → terminal tokens with prefix buffering)
            → State Machine  (terminal → semantic events)
            → list[SemanticEvent]

    Usage::

        engine = StreamingParserEngine(config, tokenizer)
        for each streaming delta:
            events = engine.feed(delta_text, delta_token_ids)
            # convert events to DeltaMessage
    """

    def __init__(
        self,
        config: ParserEngineConfig,
        tokenizer,
        initial_state: ParserState | None = None,
        vocab: dict[str, int] | None = None,
    ) -> None:
        self.config = config

        resolved_token_ids: dict[int, str] = {}
        if tokenizer is not None:
            if vocab is None:
                vocab = tokenizer.get_vocab()
            if config.token_id_terminals:
                for terminal_name, token_text in config.token_id_terminals.items():
                    tid = vocab.get(token_text)
                    if tid is not None:
                        resolved_token_ids[tid] = terminal_name

        drop_info: _DropInfo | None = None
        if tokenizer is not None:
            drop_info = _build_drop_info(config, tokenizer)

        lexer_shape = config.lexer_shape
        if drop_info is not None:
            resolved_token_ids.update(drop_info.extra_token_ids)
            lexer_shape = drop_info.lexer_shape

        self._resolved_token_ids = resolved_token_ids
        self._has_drops = drop_info is not None

        self._scanner = TokenIDScanner(
            resolved_token_ids,
            tokenizer,
        )

        self._token_id_terminal_names: frozenset[str] = frozenset(
            resolved_token_ids.values()
        )

        self._lexer = IncrementalLexer(lexer_shape, content_terminal=CONTENT_TERMINAL)

        self._tool_terminals: frozenset[str] = frozenset(
            terminal
            for (state, terminal), tr in config.transitions.items()
            if tr.next_state in self._TOOL_STATES or state in self._TOOL_STATES
        )
        # TOOL_CALL_END may close an inner call rather than its lexical wrapper,
        # as in MiniMax, so identify exits from state transitions instead.
        self._tool_exit_terminals: frozenset[str] = frozenset(
            terminal
            for (state, terminal), tr in config.transitions.items()
            if state in self._TOOL_STATES and tr.next_state not in self._TOOL_STATES
        )

        self._reasoning_markup_terminals: frozenset[str] = (
            self._compute_reasoning_markup_terminals()
        )

        self.skip_tool_parsing = False
        self.skip_reasoning_parsing = False
        self.reset(initial_state=initial_state)

    @property
    def reasoning_token_count(self) -> int:
        return self._reasoning_token_count

    def _record_reasoning_tokens(self, events: Sequence[SemanticEvent]) -> None:
        self._reasoning_token_count += sum(
            event.token_count
            for event in events
            if event.type == EventType.REASONING_CHUNK
        )

    def _reset_args_state(self) -> None:
        self._args_buffer: str = ""
        self._args_safe_end: int = 0
        self._args_brace_depth: int = 0
        self._args_in_string: bool = False
        self._args_escape_next: bool = False

    def _reset_json_collection_state(self) -> None:
        # State shared by JSON-array and semicolon-separated tool bodies.
        self._json_collection_started: bool = False
        self._json_collection_in_element: bool = False
        self._json_collection_had_element: bool = False
        self._json_collection_separator_seen: bool = False

    def reset(self, initial_state: ParserState | None = None) -> None:
        """Reset mutable state for reuse across requests.

        Preserves cached immutable structures (compiled terminals,
        resolved token IDs, lexer shape, token text cache) to avoid
        redundant initialization work.
        """
        self.state = (
            initial_state if initial_state is not None else self.config.initial_state
        )
        self.tool_index = -1
        self._ever_had_token_ids = False
        self._reasoning_token_count = 0
        # DO NOT reset skip_tool_parsing here — callers set it before
        # calling methods that trigger reset() (e.g. extract_reasoning),
        # and clearing it silently breaks non-streaming tool-call-as-
        # implicit-reasoning-end (content returns None).
        self._scanner.reset()
        self._lexer.reset()
        self._message_header_buffer = ""
        self._message_header_token_count = 0
        self._in_skipped_tool_span = False
        self._reset_args_state()
        self._reset_json_collection_state()
        self._reset_code_context()
        self._reset_pending_open()

    def _reset_code_context(self) -> None:
        # Markdown code context for `tool_start_requires_prose`: the open
        # fenced block's backtick-run length, the open inline span's run
        # length, and whether only whitespace has been seen since the last
        # newline. Tracked from plain-state text only and reset at
        # reasoning/content boundaries (each block is its own document).
        self._md_fence_len = 0
        self._md_inline_len = 0
        self._md_at_line_start = True

    def _reset_pending_open(self) -> None:
        # `tool_start_lookahead` hold-state: the transition we deferred
        # and the buffered post-open content. Reset by commit/cancel.
        self._pending_open_transition: Transition | None = None
        self._pending_open_terminal: str = ""
        self._pending_open_value: str = ""
        self._pending_open_token_count: int = 0
        self._pending_open_content: list[tuple[str, int]] = []
        self._pending_open_content_count: int = 0

    def _start_pending_open(
        self,
        transition: Transition,
        terminal: str,
        value: str,
        token_count: int,
    ) -> None:
        # Capture identity + literal so commit/cancel can replay or
        # emit from the unchanged CONTENT state.
        self._pending_open_transition = transition
        self._pending_open_terminal = terminal
        self._pending_open_value = value or self.config.terminal_literal(terminal) or ""
        self._pending_open_token_count = token_count
        self._pending_open_content = []
        self._pending_open_content_count = 0

    def _commit_pending_open(self) -> list[SemanticEvent]:
        # Apply the held transition now that a structural token followed
        # the open; replay buffered content in TOOL_NAME so func-name
        # chunks route under the post-transition state.
        transition = self._pending_open_transition
        value = self._pending_open_value
        token_count = self._pending_open_token_count
        buffered = self._pending_open_content
        self._reset_pending_open()
        if transition is None:
            return []
        events = self._apply_transition(transition, value, token_count)
        for chunk, count in buffered:
            events.extend(self._emit_for_state(chunk, count))
        return events

    def _cancel_pending_open(self) -> list[SemanticEvent]:
        # Emit the held literal as text plus the buffered content under
        # CONTENT (state never moved), so callers see the full quoted
        # region as one continuous text stream.
        value = self._pending_open_value
        token_count = self._pending_open_token_count
        buffered = self._pending_open_content
        self._reset_pending_open()
        events = self._emit_for_state(value, token_count)
        for chunk, count in buffered:
            events.extend(self._emit_for_state(chunk, count))
        return events

    def feed(
        self,
        delta_text: str,
        delta_token_ids: Sequence[int],
    ) -> list[SemanticEvent]:
        if delta_token_ids:
            self._ever_had_token_ids = True

        # Fast path: skip scanner and lexer when the delta is plain
        # content with no special tokens and no terminal-starting chars.
        # Skipped while `tool_start_lookahead` is holding an open — that
        # path consults `_pending_open_content_count` per content delta
        # and may need to cancel.
        if (
            delta_text
            and not self._lexer.buffer
            and not self._scanner._deferred_terminals
            and self._lexer._literal_first_chars.isdisjoint(delta_text)
            and self._pending_open_transition is None
        ):
            has_special = False
            for tid in delta_token_ids:
                if tid in self._resolved_token_ids:
                    has_special = True
                    break
            if not has_special:
                events = self._emit_for_state(
                    delta_text, token_count=len(delta_token_ids)
                )
                self._record_reasoning_tokens(events)
                return events

        scanner_items = self._scanner.scan(delta_text, delta_token_ids)

        if len(scanner_items) == 1 and isinstance(scanner_items[0], TextChunk):
            item = scanner_items[0]
            lex_tokens = self._lexer.feed(item.text, item.token_texts, item.token_count)
            if (
                len(lex_tokens) == 1
                and lex_tokens[0].terminal == CONTENT_TERMINAL
                and self._pending_open_transition is None
            ):
                events = self._emit_for_state(
                    lex_tokens[0].value,
                    token_count=lex_tokens[0].token_count,
                )
            else:
                events = self._process_lex_tokens(lex_tokens)
            self._record_reasoning_tokens(events)
            return events

        events = self._process_scanner_items(scanner_items)
        self._record_reasoning_tokens(events)
        return events

    def _process_scanner_items(
        self, items: Sequence[LexerInput]
    ) -> list[SemanticEvent]:
        events: list[SemanticEvent] = []
        for item in items:
            if isinstance(item, PreLexedTerminal):
                events.extend(self._process_lex_tokens(self._lexer.flush()))
                events.extend(self._on_terminal(item.terminal, item.text))
            elif isinstance(item, TextChunk):
                if not item.text and item.token_count:
                    events.extend(
                        self._emit_for_state("", token_count=item.token_count)
                    )
                else:
                    events.extend(
                        self._process_lex_tokens(
                            self._lexer.feed(
                                item.text, item.token_texts, item.token_count
                            )
                        )
                    )
        return events

    def finish(self) -> list[SemanticEvent]:
        # If a `tool_start_lookahead` open was still undecided at end of
        # stream, treat it as prose (no structural marker arrived). Emit
        # the buffered content as text first so the consumer sees the
        # full quoted region as one continuous text stream.
        pending_drain: list[SemanticEvent] = []
        if self._pending_open_transition is not None:
            pending_drain.extend(self._cancel_pending_open())

        events = self._process_scanner_items(self._scanner.flush_pending())

        events.extend(self._process_lex_tokens(self._lexer.flush()))

        if pending_drain:
            events = pending_drain + events

        if self._args_buffer:
            events.append(
                SemanticEvent(
                    EventType.ARG_VALUE_CHUNK,
                    value=self._args_buffer,
                    tool_index=self.tool_index,
                )
            )
            self._args_buffer = ""
            self._args_safe_end = 0

        if self.state in (
            ParserState.TOOL_PREAMBLE,
            ParserState.TOOL_ARGS,
            ParserState.TOOL_NAME,
            ParserState.TOOL_BETWEEN,
        ):
            # In collection mode a closed element has already emitted its
            # TOOL_CALL_END; only a truncated (still-open) element needs one.
            end_open_call = (
                self._json_collection_in_element
                if self.config.tool_call_body_collection is not None
                else True
            )
            if end_open_call and self.tool_index >= 0:
                events.append(
                    SemanticEvent(
                        EventType.TOOL_CALL_END,
                        tool_index=self.tool_index,
                    )
                )
            self.state = ParserState.CONTENT
        elif self.state == ParserState.REASONING:
            events.append(
                SemanticEvent(EventType.REASONING_END, tool_index=self.tool_index)
            )
            self.state = ParserState.CONTENT
        elif self.state == ParserState.MESSAGE_HEADER:
            if self._message_header_buffer:
                events.append(
                    SemanticEvent(
                        EventType.TEXT_CHUNK,
                        value=self._message_header_buffer,
                        tool_index=self.tool_index,
                        token_count=self._message_header_token_count,
                    )
                )
                self._message_header_buffer = ""
                self._message_header_token_count = 0
            self.state = ParserState.CONTENT

        self._record_reasoning_tokens(events)
        return events

    def parse_complete(self, text: str) -> list[SemanticEvent]:
        token_ids: list[int] = []
        events = self.feed(text, token_ids)
        events.extend(self.finish())
        return events

    def _process_lex_tokens(self, tokens: list[LexToken]) -> list[SemanticEvent]:
        events: list[SemanticEvent] = []
        strict = self._token_id_terminal_names if self._ever_had_token_ids else None
        for tok in tokens:
            if tok.terminal == CONTENT_TERMINAL or (strict and tok.terminal in strict):
                events.extend(self._on_content(tok.value, tok.token_count))
            else:
                events.extend(
                    self._on_terminal(tok.terminal, tok.value, tok.token_count)
                )
        return events

    _TOOL_STATES = frozenset(
        {
            ParserState.TOOL_PREAMBLE,
            ParserState.TOOL_NAME,
            ParserState.TOOL_ARGS,
            ParserState.TOOL_BETWEEN,
        }
    )

    _PLAIN_STATES = frozenset({ParserState.CONTENT, ParserState.REASONING})

    _REASONING_EVENTS = frozenset({EventType.REASONING_START, EventType.REASONING_END})

    # Plain-content tokens that may follow a held `tool_start_lookahead`
    # open while waiting on the next grammar token. Generous enough to
    # survive a func-name word split across tiny streaming chunks.
    _TOOL_START_LOOKAHEAD_CONTENT_LIMIT = 16

    def _compute_reasoning_markup_terminals(self) -> frozenset[str]:
        """Terminals the `skip_reasoning_parsing` bypass may neutralize.

        Only reasoning-exclusive markers qualify: every transition they
        participate in stays within CONTENT/REASONING and emits nothing
        but reasoning events. Inkling's `<|end_message|>` is labelled
        THINK_END yet also closes text, header, and tool blocks;
        bypassing a shared marker would eat that structure, so one impure
        marker disables the bypass for the whole config.
        """
        markers = frozenset(
            terminal
            for (state, terminal), tr in self.config.transitions.items()
            if ParserState.REASONING in (state, tr.next_state)
            and tr.next_state not in self._TOOL_STATES
        )
        for (state, terminal), tr in self.config.transitions.items():
            if terminal not in markers:
                continue
            if (
                state not in self._PLAIN_STATES
                or tr.next_state not in self._PLAIN_STATES
                or not self._REASONING_EVENTS.issuperset(tr.events)
            ):
                return frozenset()
        return markers

    def _on_terminal(
        self, terminal: str, value: str, token_count: int = 0
    ) -> list[SemanticEvent]:
        events: list[SemanticEvent] = []

        # Resolve any held `tool_start_lookahead` open before consulting
        # the transition table: `</tool_call>` cancels, any other
        # terminal commits (real call ≥ one structural marker follows).
        if self._pending_open_transition is not None:
            if terminal == "TOOL_END":
                events.extend(self._cancel_pending_open())
                events.extend(self._emit_for_state(value, token_count))
                return events
            events.extend(self._commit_pending_open())

        key = (self.state, terminal)
        transition = self.config.transitions.get(key)

        if transition is None:
            if self._has_drops and terminal == DROP_TERMINAL:
                return events
            # The projected skip state may not define the wrapper closer.
            if self.skip_tool_parsing and terminal in self._tool_exit_terminals:
                self._in_skipped_tool_span = False
            events.extend(self._emit_for_state(value, token_count))
            return events

        # A tool-opening terminal inside markdown code is a quotation, not a
        # call: the model emits the same token for both, so only the code
        # context distinguishes them. Emit the marker as literal text.
        if (
            self.config.tool_start_requires_prose
            and self.state in self._PLAIN_STATES
            and transition.next_state in self._TOOL_STATES
            and (self._md_fence_len or self._md_inline_len)
        ):
            literal = value or self.config.terminal_literal(terminal) or ""
            events.extend(self._emit_for_state(literal, token_count))
            return events

        # A tool-opening terminal in plain prose is held back when
        # `tool_start_lookahead` is on, so the next grammar token can
        # disambiguate a real call from a quoted marker. Skip the hold
        # under `skip_tool_parsing` / `skip_reasoning_parsing` — those
        # modes want tool blocks to flow through as content.
        if (
            self.config.tool_start_lookahead
            and transition.next_state in self._TOOL_STATES
            and self.state in self._PLAIN_STATES
            and not (self._md_fence_len or self._md_inline_len)
            and not self.skip_tool_parsing
            and not self.skip_reasoning_parsing
        ):
            self._start_pending_open(transition, terminal, value, token_count)
            return events

        if self.skip_reasoning_parsing and terminal in self._reasoning_markup_terminals:
            events.extend(self._emit_for_state(value, token_count))
            return events

        if self.skip_tool_parsing and terminal in self._tool_terminals:
            # Inkling reuses one terminal for tool, text, and reasoning exits.
            # Outside a forwarded tool span, apply its normal transition.
            is_opener = transition.next_state in self._TOOL_STATES
            is_exit = terminal in self._tool_exit_terminals
            used_as_plain_closer = (
                is_exit and not is_opener and not self._in_skipped_tool_span
            )
            if not used_as_plain_closer:
                if is_opener:
                    self._in_skipped_tool_span = True
                elif is_exit:
                    self._in_skipped_tool_span = False
                leaving_message_header = self.state == ParserState.MESSAGE_HEADER
                if leaving_message_header:
                    self._message_header_buffer = ""
                    self._message_header_token_count = 0
                # A tool terminal that implicitly ends reasoning must report
                # that even from the header state, or the reasoning pass never
                # hands the block to the tool pass.
                if EventType.REASONING_END in transition.events:
                    self.state = ParserState.CONTENT
                    events.append(
                        SemanticEvent(
                            EventType.REASONING_END,
                            value=value,
                            tool_index=self.tool_index,
                        ),
                    )
                    events.append(
                        SemanticEvent(
                            EventType.TEXT_CHUNK,
                            value=value,
                            tool_index=self.tool_index,
                        ),
                    )
                    return events
                elif leaving_message_header:
                    self.state = ParserState.CONTENT
                    events.append(
                        SemanticEvent(
                            EventType.TEXT_CHUNK,
                            value=value,
                            tool_index=self.tool_index,
                        ),
                    )
                    return events
                content_type = self.config.content_events.get(self.state)
                if content_type is not None:
                    events.append(
                        SemanticEvent(
                            content_type, value=value, tool_index=self.tool_index
                        ),
                    )
                    return events
                return events

        if transition.skip_in_token_id_mode and self._ever_had_token_ids:
            events.extend(self._emit_for_state(value, token_count))
            return events

        events.extend(self._apply_transition(transition, value, token_count))
        return events

    def _track_code_context(self, text: str) -> None:
        """Update markdown code state from plain-state text.

        A fenced block opens with a backtick run of 3+ at line start and
        closes at line start with a run at least as long; elsewhere a
        backtick run opens an inline span that the next equal-length run
        closes. Inline spans reset at a newline so an unclosed one cannot
        outlive its line and hide a real call.
        """
        i = 0
        n = len(text)
        while i < n:
            c = text[i]
            if c == "\n":
                self._md_inline_len = 0
                self._md_at_line_start = True
                i += 1
                continue
            if c == "`":
                j = i
                while j < n and text[j] == "`":
                    j += 1
                run = j - i
                if self._md_fence_len:
                    if self._md_at_line_start and run >= self._md_fence_len:
                        self._md_fence_len = 0
                elif self._md_at_line_start and run >= 3:
                    self._md_fence_len = run
                elif self._md_inline_len:
                    if run == self._md_inline_len:
                        self._md_inline_len = 0
                else:
                    self._md_inline_len = run
                self._md_at_line_start = False
                i = j
                continue
            if c not in " \t":
                self._md_at_line_start = False
            i += 1

    def _emit_for_state(self, text: str, token_count: int = 0) -> list[SemanticEvent]:
        # Either prose-position flag needs the markdown context tracked:
        # `tool_start_requires_prose` cancels openers inside code, and
        # `tool_start_lookahead`'s hold gate excludes them. Tracking on
        # only one flag would leave the other reading stale state.
        if (
            self.config.tool_start_requires_prose or self.config.tool_start_lookahead
        ) and self.state in self._PLAIN_STATES:
            self._track_code_context(text)
        if self.state == ParserState.MESSAGE_HEADER:
            self._message_header_buffer += text
            self._message_header_token_count += token_count
            return []
        if self.state == ParserState.TOOL_ARGS:
            if self.config.tool_call_body_collection is not None:
                return self._feed_json_collection_text(text)
            if self.config.tool_args_json:
                return self._feed_args_text(text)
            return [
                SemanticEvent(
                    EventType.ARG_VALUE_CHUNK,
                    value=text,
                    tool_index=self.tool_index,
                    token_count=token_count,
                )
            ]
        content_type = self.config.content_events.get(self.state)
        if content_type is not None:
            return [
                SemanticEvent(
                    content_type,
                    value=text,
                    tool_index=self.tool_index,
                    token_count=token_count,
                )
            ]
        return []

    def _on_content(self, text: str, token_count: int = 0) -> list[SemanticEvent]:
        if not text:
            return []
        if self._pending_open_transition is not None:
            # Buffer plain content while a `tool_start_lookahead` open is
            # held. If the lookahead budget is exhausted, no structural
            # terminal arrived — cancel and emit the buffered stream as
            # text, including the held opener.
            self._pending_open_content.append((text, token_count))
            self._pending_open_content_count += 1
            if (
                self._pending_open_content_count
                > self._TOOL_START_LOOKAHEAD_CONTENT_LIMIT
            ):
                return self._cancel_pending_open()
            return []
        return self._emit_for_state(text, token_count)

    def _apply_transition(
        self,
        transition: Transition,
        value: str,
        token_count: int = 0,
    ) -> list[SemanticEvent]:
        events: list[SemanticEvent] = []
        previous_state = self.state
        message_header = ""
        message_header_token_count = 0

        # Reasoning and content are separate markdown documents: a fence left
        # open in one must not hide (or reveal) a call in the other.
        if (
            (self.config.tool_start_requires_prose or self.config.tool_start_lookahead)
            and previous_state in self._PLAIN_STATES
            and transition.next_state in self._PLAIN_STATES
            and previous_state is not transition.next_state
        ):
            self._reset_code_context()

        if (
            self.state == ParserState.TOOL_ARGS
            and transition.next_state != ParserState.TOOL_ARGS
            and self._args_buffer
        ):
            events.append(
                SemanticEvent(
                    EventType.ARG_VALUE_CHUNK,
                    value=self._args_buffer,
                    tool_index=self.tool_index,
                )
            )
            self._args_buffer = ""

        if previous_state == ParserState.MESSAGE_HEADER:
            message_header = self._message_header_buffer
            message_header_token_count = self._message_header_token_count
            self._message_header_buffer = ""
            self._message_header_token_count = 0

        self.state = transition.next_state

        for event_type in transition.events:
            if event_type == EventType.TOOL_CALL_START:
                self.tool_index += 1
            event_value = (
                message_header
                if previous_state == ParserState.MESSAGE_HEADER
                and event_type == EventType.TEXT_CHUNK
                else value
            )
            if event_type == EventType.TEXT_CHUNK and not event_value:
                continue
            events.append(
                SemanticEvent(
                    event_type,
                    value=event_value,
                    tool_index=self.tool_index,
                    token_count=(
                        message_header_token_count
                        if previous_state == ParserState.MESSAGE_HEADER
                        and event_type == EventType.TEXT_CHUNK
                        else token_count
                    ),
                )
            )

        if self.state == ParserState.TOOL_ARGS:
            self._args_brace_depth = 0
            self._args_in_string = False
            self._args_escape_next = False
            self._args_safe_end = 0
            if self.config.tool_call_body_collection is not None:
                self._reset_json_collection_state()

        return events

    def _feed_args_text(self, text: str) -> list[SemanticEvent]:
        """Feed text into the JSON argument streaming buffer.

        Streams argument characters incrementally while holding back
        closing braces/brackets that might change as more input arrives.
        """
        events: list[SemanticEvent] = []
        for ch in text:
            result = self._feed_args_char(ch)
            events.extend(result)
        return events

    def _feed_args_char(self, ch: str) -> list[SemanticEvent]:
        self._args_buffer += ch

        if self._args_escape_next:
            self._args_escape_next = False
            self._args_safe_end = len(self._args_buffer)
            return self._flush_safe_args()

        if self._args_in_string:
            if ch == "\\":
                self._args_escape_next = True
            elif ch == '"':
                self._args_in_string = False
            self._args_safe_end = len(self._args_buffer)
            return self._flush_safe_args()

        if ch == '"':
            self._args_in_string = True
            self._args_safe_end = len(self._args_buffer)
            return self._flush_safe_args()

        if ch in ("{", "["):
            self._args_brace_depth += 1
            self._args_safe_end = len(self._args_buffer)
            return self._flush_safe_args()

        if ch in ("}", "]"):
            if self._args_brace_depth > 0:
                self._args_brace_depth -= 1
            if self._args_brace_depth == 0:
                return []
            self._args_safe_end = len(self._args_buffer)
            return self._flush_safe_args()

        self._args_safe_end = len(self._args_buffer)
        return self._flush_safe_args()

    def _flush_safe_args(self) -> list[SemanticEvent]:
        """Emit buffered argument characters up to the safe-end watermark.

        Top-level closing braces are held back (safe_end not advanced)
        until confirmed safe by a subsequent character or finish().
        """
        if self._args_safe_end == 0:
            return []
        to_emit = self._args_buffer[: self._args_safe_end]
        self._args_buffer = self._args_buffer[self._args_safe_end :]
        self._args_safe_end = 0
        return [
            SemanticEvent(
                EventType.ARG_VALUE_CHUNK,
                value=to_emit,
                tool_index=self.tool_index,
            )
        ]

    # ── Multi-object JSON tool bodies ───────────────────────────────────

    def _feed_json_collection_text(self, text: str) -> list[SemanticEvent]:
        """Split a framed sequence of JSON objects into individual tool calls."""
        events: list[SemanticEvent] = []
        for i, ch in enumerate(text):
            if self.state != ParserState.TOOL_ARGS:
                # The collection closed or parsing bailed out mid-chunk.
                events.extend(self._emit_for_state(text[i:]))
                break
            events.extend(self._feed_json_collection_char(ch))
        return events

    def _feed_json_collection_char(self, ch: str) -> list[SemanticEvent]:
        if self._json_collection_in_element:
            events = self._feed_args_char(ch)
            # Element object closed: top-level '}' with all braces balanced.
            if (
                ch == "}"
                and not self._args_in_string
                and not self._args_escape_next
                and self._args_brace_depth == 0
            ):
                events.extend(self._end_json_element())
            return events

        # Delimiters are interpreted only between complete JSON objects, never
        # inside strings or nested values.
        if ch in " \t\r\n":
            return []

        mode = self.config.tool_call_body_collection
        if mode is ToolCallBodyCollection.JSON_ARRAY:
            return self._feed_json_array_delimiter(ch)
        if mode is ToolCallBodyCollection.SEMICOLON_SEQUENCE:
            return self._feed_semicolon_sequence_delimiter(ch)
        raise AssertionError("JSON collection parser used without a collection mode")

    def _feed_json_array_delimiter(self, ch: str) -> list[SemanticEvent]:
        if not self._json_collection_started:
            if ch == "[":
                self._json_collection_started = True
                return []
            return self._bail_json_collection_to_content(ch)
        if ch == ",":
            return []
        if ch == "{":
            return self._start_json_element(ch)
        if ch == "]":
            self.state = ParserState.CONTENT
            self._reset_json_collection_state()
            return []
        return self._bail_json_collection_to_content(ch)

    def _feed_semicolon_sequence_delimiter(self, ch: str) -> list[SemanticEvent]:
        if ch == ";":
            if (
                self._json_collection_had_element
                and not self._json_collection_separator_seen
            ):
                self._json_collection_separator_seen = True
                return []
            return self._bail_json_collection_to_content(ch)
        if ch == "{":
            if (
                self._json_collection_had_element
                and not self._json_collection_separator_seen
            ):
                return self._bail_json_collection_to_content(ch)
            self._json_collection_started = True
            self._json_collection_separator_seen = False
            return self._start_json_element(ch)
        return self._bail_json_collection_to_content(ch)

    def _start_json_element(self, ch: str) -> list[SemanticEvent]:
        self.tool_index += 1
        self._reset_args_state()
        self._json_collection_in_element = True
        events = [SemanticEvent(EventType.TOOL_CALL_START, tool_index=self.tool_index)]
        events.extend(self._feed_args_char(ch))
        return events

    def _end_json_element(self) -> list[SemanticEvent]:
        self._json_collection_in_element = False
        self._json_collection_had_element = True
        events: list[SemanticEvent] = []
        # Flush the held closing '}' so the slot body is the full element.
        if self._args_buffer:
            events.append(
                SemanticEvent(
                    EventType.ARG_VALUE_CHUNK,
                    value=self._args_buffer,
                    tool_index=self.tool_index,
                )
            )
            self._args_buffer = ""
            self._args_safe_end = 0
        events.append(
            SemanticEvent(EventType.TOOL_CALL_END, tool_index=self.tool_index)
        )
        return events

    def _bail_json_collection_to_content(self, ch: str) -> list[SemanticEvent]:
        # A malformed outer frame returns the remaining text to normal content.
        self.state = ParserState.CONTENT
        self._reset_json_collection_state()
        return self._emit_for_state(ch)
