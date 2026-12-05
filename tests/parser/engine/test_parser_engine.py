# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for `ParserEngine` — the glue layer between
`StreamingParserEngine` events and the serving layer's
DeltaMessage / ExtractedToolCallInformation protocol.
"""

from __future__ import annotations

import dataclasses
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import regex as re
from prometheus_client import REGISTRY

from tests.parser.engine.conftest import make_mock_tokenizer
from vllm.entrypoints.generate.base.protocol import (
    DeltaFunctionCall,
    DeltaToolCall,
    FunctionDefinition,
)
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
    ChatCompletionToolsParam,
)
from vllm.parser import abstract_parser as abstract_parser_module
from vllm.parser import metrics as parser_metrics
from vllm.parser.abstract_parser import DelegatingParser
from vllm.parser.engine import parser_engine as parser_engine_module
from vllm.parser.engine.adapters import (
    ParserEngineReasoningAdapter,
    ParserEngineToolAdapter,
    make_adapters,
)
from vllm.parser.engine.events import EventType, SemanticEvent
from vllm.parser.engine.parser_engine import ParserEngine, ReasoningEnd
from vllm.parser.engine.parser_engine_config import (
    ParserEngineConfig,
    ParserState,
    Transition,
)
from vllm.parser.glm47_moe import glm47_moe_config
from vllm.parser.parser_manager import ParserManager
from vllm.parser.qwen3 import Qwen3Parser

# ── Shared test configs ──────────────────────────────────────────────

_VOCAB: dict[str, int] = {
    "<think>": 200,
    "</think>": 201,
    "<tool_call>": 202,
    "</tool_call>": 203,
}


def _combined_config() -> ParserEngineConfig:
    """Config with reasoning tags and tool-call tags."""
    return ParserEngineConfig(
        name="combined_test",
        terminals={
            "THINK_START": "<think>",
            "THINK_END": "</think>",
            "TOOL_START": "<tool_call>",
            "TOOL_END": "</tool_call>",
        },
        token_id_terminals={
            "THINK_START": "<think>",
            "THINK_END": "</think>",
            "TOOL_START": "<tool_call>",
            "TOOL_END": "</tool_call>",
        },
        transitions={
            (ParserState.REASONING, "THINK_END"): Transition(
                ParserState.CONTENT,
                (EventType.REASONING_END,),
            ),
            (ParserState.CONTENT, "THINK_START"): Transition(
                ParserState.REASONING,
                (EventType.REASONING_START,),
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
        initial_state=ParserState.REASONING,
        content_events={
            ParserState.CONTENT: EventType.TEXT_CHUNK,
            ParserState.REASONING: EventType.REASONING_CHUNK,
            ParserState.TOOL_ARGS: EventType.ARG_VALUE_CHUNK,
        },
    )


def _hermes_config() -> ParserEngineConfig:
    """Tool-call-only config (no reasoning)."""
    return ParserEngineConfig(
        name="hermes_test",
        terminals={
            "TOOL_START": "<tool_call>",
            "TOOL_END": "</tool_call>",
        },
        token_id_terminals={
            "TOOL_START": "<tool_call>",
            "TOOL_END": "</tool_call>",
        },
        transitions={
            (ParserState.CONTENT, "TOOL_START"): Transition(
                ParserState.TOOL_ARGS,
                (EventType.TOOL_CALL_START,),
            ),
            (ParserState.TOOL_ARGS, "TOOL_END"): Transition(
                ParserState.CONTENT,
                (EventType.TOOL_CALL_END,),
            ),
        },
        content_events={
            ParserState.CONTENT: EventType.TEXT_CHUNK,
            ParserState.TOOL_ARGS: EventType.ARG_VALUE_CHUNK,
        },
    )


def _make_engine(
    config: ParserEngineConfig | None = None,
    tools: list | None = None,
    vocab: dict[str, int] | None = None,
    special_tokens: list[str] | None = None,
) -> ParserEngine:
    tokenizer = make_mock_tokenizer(vocab or _VOCAB, special_tokens=special_tokens)
    cfg = config or _combined_config()
    return ParserEngine(
        tokenizer,
        tools=tools,
        parser_engine_config=cfg,
    )


# ── TestReasoningEndTokenIds ─────────────────────────────────────────


def _with_reasoning_exits(
    *exits: tuple[str, ParserState, tuple[EventType, ...]],
) -> ParserEngineConfig:
    """Combined config plus extra transitions out of REASONING."""
    base = _combined_config()
    transitions = dict(base.transitions)
    for terminal, next_state, events in exits:
        transitions[(ParserState.REASONING, terminal)] = Transition(next_state, events)
    return dataclasses.replace(base, transitions=transitions)


class TestReasoningEndTokenIds:
    """ParserEngine derives the reasoning-end token set from its config."""

    def test_every_reasoning_end_exit_contributes(self):
        cfg = _with_reasoning_exits(
            (
                "TOOL_START",
                ParserState.TOOL_ARGS,
                (EventType.REASONING_END, EventType.TOOL_CALL_START),
            ),
        )
        engine = _make_engine(cfg)
        assert engine.reasoning_end_token_ids == {201, 202}
        assert engine.implicit_reasoning_end_token_ids == {202}
        assert engine.find_reasoning_end([5, 201]) == ReasoningEnd(1, False)
        assert engine.find_reasoning_end([5, 202]) == ReasoningEnd(1, True)

    def test_transition_staying_in_reasoning_is_ignored(self):
        cfg = _with_reasoning_exits(("THINK_START", ParserState.REASONING, ()))
        engine = _make_engine(cfg)
        assert engine.reasoning_end_token_ids == {201}
        assert engine.implicit_reasoning_end_token_ids == frozenset()

    def test_unreported_exit_fails_closed(self):
        cfg = _with_reasoning_exits(
            ("TOOL_START", ParserState.TOOL_ARGS, (EventType.TOOL_CALL_START,)),
        )
        assert _make_engine(cfg).reasoning_end_token_ids == frozenset()

    def test_unresolved_think_end_fails_closed(self):
        vocab = {k: v for k, v in _VOCAB.items() if k != "</think>"}
        assert _make_engine(vocab=vocab).reasoning_end_token_ids == frozenset()

        text_only = dataclasses.replace(
            _combined_config(), token_id_terminals={"THINK_START": "<think>"}
        )
        assert _make_engine(text_only).reasoning_end_token_ids == frozenset()

    def test_config_without_reasoning_has_empty_set(self):
        assert _make_engine(_hermes_config()).reasoning_end_token_ids == frozenset()

    def test_find_reasoning_end_returns_first_match(self):
        engine = _make_engine()
        assert engine.find_reasoning_end([5, 201, 6, 201]) == ReasoningEnd(1, False)
        assert engine.find_reasoning_end([5, 6]) == ReasoningEnd(2, False)
        assert engine.find_reasoning_end([]) == ReasoningEnd(0, False)
        # Rejected-draft placeholders never match.
        assert engine.find_reasoning_end([-1, 201]) == ReasoningEnd(1, False)

    def test_find_reasoning_end_with_empty_set_returns_none(self):
        engine = _make_engine(_hermes_config())
        assert engine.find_reasoning_end([201]) is None


@pytest.mark.parametrize(
    ("config", "implicit_token"),
    [
        pytest.param(glm47_moe_config(), "<tool_call>", id="glm47_moe"),
    ],
)
def test_implicit_reasoning_end_of_parsers(
    config: ParserEngineConfig, implicit_token: str
):
    literals = sorted(set(config.token_id_terminals.values()))
    vocab = {literal: 1000 + i for i, literal in enumerate(literals)}
    engine = _make_engine(config, vocab=vocab)
    implicit_ids = set()
    for token_id in engine.reasoning_end_token_ids:
        end = engine.find_reasoning_end([5, token_id, 6])
        assert end is not None and end.offset == 1
        kept = engine.extract_content_ids([5, token_id, 6]) == [token_id, 6]
        assert end.implicit == kept
        if end.implicit:
            implicit_ids.add(token_id)
    assert implicit_ids == {vocab[implicit_token]}


# ── TestEventsToDelta ────────────────────────────────────────────────


class TestEventsToDelta:
    """Unit tests for ParserEngine._events_to_delta()."""

    def test_text_chunk_produces_content(self):
        engine = _make_engine()
        delta = engine._events_to_delta(
            [
                SemanticEvent(EventType.TEXT_CHUNK, "Hello world"),
            ]
        )
        assert delta is not None
        assert delta.content == "Hello world"
        assert not delta.tool_calls

    def test_reasoning_chunk_produces_reasoning(self):
        engine = _make_engine()
        delta = engine._events_to_delta(
            [
                SemanticEvent(EventType.REASONING_CHUNK, "Let me think"),
            ]
        )
        assert delta is not None
        assert delta.reasoning == "Let me think"
        assert delta.content is None

    def test_empty_events_returns_none(self):
        engine = _make_engine()
        delta = engine._events_to_delta([])
        assert delta is None

    def test_tool_call_produces_tool_call_delta(self):
        engine = _make_engine()
        events = [
            SemanticEvent(EventType.TOOL_CALL_START, tool_index=0),
            SemanticEvent(EventType.TOOL_NAME, "get_weather", tool_index=0),
            SemanticEvent(
                EventType.ARG_VALUE_CHUNK,
                '{"location": "NYC"}',
                tool_index=0,
            ),
            SemanticEvent(EventType.TOOL_CALL_END, tool_index=0),
        ]
        delta = engine._events_to_delta(events)
        assert delta is not None
        assert len(delta.tool_calls) > 0
        names = [
            tc.function.name
            for tc in delta.tool_calls
            if tc.function and tc.function.name
        ]
        assert "get_weather" in names

    def test_reasoning_end_sets_flag(self):
        engine = _make_engine()
        assert engine._reasoning_ended is False
        engine._events_to_delta([SemanticEvent(EventType.REASONING_END)])
        assert engine._reasoning_ended is True

    def test_mixed_content_and_reasoning(self):
        engine = _make_engine()
        events = [
            SemanticEvent(EventType.REASONING_CHUNK, "thinking..."),
            SemanticEvent(EventType.REASONING_END),
            SemanticEvent(EventType.TEXT_CHUNK, "answer"),
        ]
        delta = engine._events_to_delta(events)
        assert delta is not None
        assert delta.reasoning == "thinking..."
        assert delta.content == "answer"

    @pytest.mark.parametrize(
        "events,expected,excluded",
        [
            (
                [SemanticEvent(EventType.TEXT_CHUNK, "Hello world")],
                "content",
                ["tool_calls", "reasoning"],
            ),
            (
                [SemanticEvent(EventType.REASONING_CHUNK, "Let me think")],
                "reasoning",
                ["tool_calls", "content"],
            ),
            (
                [
                    SemanticEvent(EventType.TOOL_CALL_START, tool_index=0),
                    SemanticEvent(EventType.TOOL_NAME, "fn", tool_index=0),
                    SemanticEvent(EventType.ARG_VALUE_CHUNK, '{"k":1}', tool_index=0),
                    SemanticEvent(EventType.TOOL_CALL_END, tool_index=0),
                ],
                "tool_calls",
                ["content", "reasoning"],
            ),
        ],
        ids=["content_only", "reasoning_only", "tool_call_only"],
    )
    def test_delta_excludes_unset_fields(self, events, expected, excluded):
        engine = _make_engine()
        delta = engine._events_to_delta(events)
        assert delta is not None
        dumped = delta.model_dump(exclude_unset=True)
        assert expected in dumped
        for field in excluded:
            assert field not in dumped

    def test_kimi_k2_tool_call_id_includes_func_name(self):
        engine = _make_engine()
        engine._stream_state.tool_call_id_type = "kimi_k2"
        events = [
            SemanticEvent(EventType.TOOL_CALL_START, tool_index=0),
            SemanticEvent(EventType.TOOL_NAME, "get_weather", tool_index=0),
            SemanticEvent(
                EventType.ARG_VALUE_CHUNK,
                '{"city": "NYC"}',
                tool_index=0,
            ),
            SemanticEvent(EventType.TOOL_CALL_END, tool_index=0),
        ]
        delta = engine._events_to_delta(events)
        assert delta is not None
        assert len(delta.tool_calls) == 1
        assert delta.tool_calls[0].id == "functions.get_weather:0"

    def test_multiple_arg_chunks_same_batch_coalesced(self):
        """Multiple events for the same tool in one batch must produce
        at most one DeltaToolCall per index."""
        engine = _make_engine()
        events = [
            SemanticEvent(EventType.TOOL_CALL_START, tool_index=0),
            SemanticEvent(EventType.TOOL_NAME, "get_weather", tool_index=0),
            SemanticEvent(
                EventType.ARG_VALUE_CHUNK,
                '{"city": ',
                tool_index=0,
            ),
            SemanticEvent(
                EventType.ARG_VALUE_CHUNK,
                '"Tokyo"}',
                tool_index=0,
            ),
            SemanticEvent(EventType.TOOL_CALL_END, tool_index=0),
        ]
        delta = engine._events_to_delta(events)
        assert delta is not None
        indices = [tc.index for tc in delta.tool_calls]
        assert len(indices) == len(set(indices)), (
            f"Duplicate indices in tool_calls: {delta.tool_calls}"
        )
        function = delta.tool_calls[0].function
        assert function is not None
        assert function.name == "get_weather"
        assert delta.tool_calls[0].id is not None


# ── TestCoalesceToolCallDeltas ──────────────────────────────────────


class TestCoalesceToolCallDeltas:
    """Unit tests for ParserEngine._coalesce_tool_call_deltas()."""

    def test_no_duplicates_unchanged(self):
        deltas = [
            DeltaToolCall(
                index=0,
                id="a",
                type="function",
                function=DeltaFunctionCall(name="f"),
            ),
            DeltaToolCall(
                index=1,
                function=DeltaFunctionCall(arguments="{}"),
            ),
        ]
        result = ParserEngine._coalesce_tool_call_deltas(deltas)
        assert len(result) == 2
        assert result[0].index == 0
        assert result[1].index == 1

    def test_name_and_args_same_index_merged(self):
        deltas = [
            DeltaToolCall(
                index=0,
                id="call_1",
                type="function",
                function=DeltaFunctionCall(name="get_weather"),
            ),
            DeltaToolCall(
                index=0,
                function=DeltaFunctionCall(arguments='{"city":'),
            ),
            DeltaToolCall(
                index=0,
                function=DeltaFunctionCall(arguments='"Tokyo"}'),
            ),
        ]
        result = ParserEngine._coalesce_tool_call_deltas(deltas)
        assert len(result) == 1
        assert result[0].index == 0
        assert result[0].id == "call_1"
        assert result[0].type == "function"
        function = result[0].function
        assert function is not None
        assert function.name == "get_weather"
        assert function.arguments == '{"city":"Tokyo"}'

    def test_empty_list(self):
        assert ParserEngine._coalesce_tool_call_deltas([]) == []

    def test_single_element(self):
        tc = DeltaToolCall(
            index=0,
            function=DeltaFunctionCall(name="f"),
        )
        result = ParserEngine._coalesce_tool_call_deltas([tc])
        assert result == [tc]

    def test_partial_duplicates(self):
        deltas = [
            DeltaToolCall(
                index=0,
                id="a",
                type="function",
                function=DeltaFunctionCall(name="f1"),
            ),
            DeltaToolCall(
                index=1,
                id="b",
                type="function",
                function=DeltaFunctionCall(name="f2"),
            ),
            DeltaToolCall(
                index=0,
                function=DeltaFunctionCall(arguments='{"x":1}'),
            ),
        ]
        result = ParserEngine._coalesce_tool_call_deltas(deltas)
        assert len(result) == 2
        assert result[0].index == 0
        function = result[0].function
        assert function is not None
        assert function.name == "f1"
        assert function.arguments == '{"x":1}'
        assert result[1].index == 1

    def test_id_type_from_later_entry(self):
        deltas = [
            DeltaToolCall(
                index=0,
                function=DeltaFunctionCall(arguments='{"a":1}'),
            ),
            DeltaToolCall(
                index=0,
                id="call_1",
                type="function",
                function=DeltaFunctionCall(name="f"),
            ),
        ]
        result = ParserEngine._coalesce_tool_call_deltas(deltas)
        assert len(result) == 1
        assert result[0].id == "call_1"
        assert result[0].type == "function"
        function = result[0].function
        assert function is not None
        assert function.name == "f"
        assert function.arguments == '{"a":1}'


# ── TestContentWhitespaceHandling ────────────────────────────────────


class TestContentWhitespaceHandling:
    """Unit tests for whitespace deferral / dropping in _events_to_delta."""

    def test_whitespace_only_deferred_until_next_tick(self):
        engine = _make_engine()
        d1 = engine._events_to_delta(
            [SemanticEvent(EventType.TEXT_CHUNK, "  \n")],
        )
        assert d1 is None
        d2 = engine._events_to_delta(
            [SemanticEvent(EventType.TEXT_CHUNK, "hello")],
        )
        assert d2 is not None
        assert d2.content == "  \nhello"

    def test_whitespace_only_emitted_on_finished(self):
        engine = _make_engine()
        d = engine._events_to_delta(
            [SemanticEvent(EventType.TEXT_CHUNK, "  \n")],
            finished=True,
        )
        assert d is not None
        assert d.content == "  \n"

    def test_whitespace_dropped_before_tool_call(self):
        engine = _make_engine()
        engine._events_to_delta(
            [
                SemanticEvent(EventType.TEXT_CHUNK, "  \n"),
                SemanticEvent(EventType.TOOL_CALL_START, tool_index=0),
            ]
        )
        d = engine._events_to_delta(
            [
                SemanticEvent(EventType.TOOL_NAME, "f", tool_index=0),
                SemanticEvent(
                    EventType.ARG_VALUE_CHUNK,
                    '{"a":1}',
                    tool_index=0,
                ),
                SemanticEvent(EventType.TOOL_CALL_END, tool_index=0),
            ]
        )
        assert d is not None
        assert d.content is None
        assert d.tool_calls

    def test_real_content_before_tool_preserved(self):
        engine = _make_engine()
        d = engine._events_to_delta(
            [
                SemanticEvent(EventType.TEXT_CHUNK, "prefix"),
                SemanticEvent(EventType.TOOL_CALL_START, tool_index=0),
            ]
        )
        assert d is not None
        assert d.content == "prefix"

    def test_whitespace_after_nonws_content_preserved(self):
        engine = _make_engine()
        engine._events_to_delta(
            [SemanticEvent(EventType.TEXT_CHUNK, "hello")],
        )
        d = engine._events_to_delta(
            [SemanticEvent(EventType.TEXT_CHUNK, "  \n")],
        )
        assert d is not None
        assert d.content == "  \n"

    def test_whitespace_after_nonws_not_dropped_with_tools(self):
        engine = _make_engine()
        engine._events_to_delta(
            [SemanticEvent(EventType.TEXT_CHUNK, "hello")],
        )
        d = engine._events_to_delta(
            [
                SemanticEvent(EventType.TEXT_CHUNK, "  \n"),
                SemanticEvent(EventType.TOOL_CALL_START, tool_index=0),
            ]
        )
        assert d is not None
        assert d.content == "  \n"


# ── TestPostToolContentDeferral ──────────────────────────────────────


class TestPostToolContentDeferral:
    """Regression: content after TOOL_CALL_END in the same batch must not
    produce a mixed DeltaMessage(content=..., tool_calls=...) — that causes
    split_delta to reorder content before tool_calls, breaking the Responses
    API state machine."""

    def test_text_after_tool_end_deferred(self):
        engine = _make_engine()
        events = [
            SemanticEvent(EventType.TOOL_CALL_START, tool_index=0),
            SemanticEvent(EventType.TOOL_NAME, "get_weather", tool_index=0),
            SemanticEvent(EventType.ARG_VALUE_CHUNK, '{"city":"NYC"}', tool_index=0),
            SemanticEvent(EventType.TOOL_CALL_END, tool_index=0),
            SemanticEvent(EventType.TEXT_CHUNK, "\nHere is the result"),
        ]
        delta = engine._events_to_delta(events)
        assert delta is not None
        assert delta.tool_calls
        assert delta.content is None

        deferred = engine._events_to_delta([])
        assert deferred is not None
        assert deferred.content == "\nHere is the result"
        assert not deferred.tool_calls

    def test_text_after_tool_deferred_even_when_finished(self):
        engine = _make_engine()
        events = [
            SemanticEvent(EventType.TOOL_CALL_START, tool_index=0),
            SemanticEvent(EventType.TOOL_NAME, "f", tool_index=0),
            SemanticEvent(EventType.ARG_VALUE_CHUNK, "{}", tool_index=0),
            SemanticEvent(EventType.TOOL_CALL_END, tool_index=0),
            SemanticEvent(EventType.TEXT_CHUNK, "done"),
        ]
        delta = engine._events_to_delta(events, finished=True)
        assert delta is not None
        assert delta.tool_calls
        assert delta.content is None

    def test_text_before_tool_not_deferred(self):
        engine = _make_engine()
        engine._content_has_nonws = True
        events = [
            SemanticEvent(EventType.TEXT_CHUNK, "hello"),
            SemanticEvent(EventType.TOOL_CALL_START, tool_index=0),
            SemanticEvent(EventType.TOOL_NAME, "f", tool_index=0),
            SemanticEvent(EventType.ARG_VALUE_CHUNK, "{}", tool_index=0),
            SemanticEvent(EventType.TOOL_CALL_END, tool_index=0),
        ]
        delta = engine._events_to_delta(events)
        assert delta is not None
        assert delta.content == "hello"
        assert delta.tool_calls

    def test_deferred_content_not_flushed_during_arg_continuation(self):
        """Deferred content from batch N must not mix with arg-continuation
        tool events in batch N+1 — that creates a DeltaMessage with both
        content and nameless tool_calls, which crashes the Responses API
        state machine (name=None → Pydantic ValidationError)."""
        engine = _make_engine()
        engine._content_has_nonws = True

        batch1 = [
            SemanticEvent(EventType.TOOL_CALL_START, tool_index=0),
            SemanticEvent(EventType.TOOL_NAME, "get_weather", tool_index=0),
            SemanticEvent(EventType.ARG_VALUE_CHUNK, '{"city":', tool_index=0),
            SemanticEvent(EventType.TEXT_CHUNK, "\n"),
        ]
        delta1 = engine._events_to_delta(batch1)
        assert delta1 is not None
        assert delta1.tool_calls
        assert delta1.content is None

        batch2 = [
            SemanticEvent(EventType.ARG_VALUE_CHUNK, '"NYC"}', tool_index=0),
        ]
        delta2 = engine._events_to_delta(batch2)
        assert delta2 is not None
        assert delta2.tool_calls
        assert delta2.content is None

        flush = engine._events_to_delta([])
        assert flush is not None
        assert flush.content == "\n"
        assert not flush.tool_calls


# ── TestFixArgTypes ──────────────────────────────────────────────────


def _make_tool(name: str, properties: dict) -> ChatCompletionToolsParam:
    return ChatCompletionToolsParam(
        type="function",
        function=FunctionDefinition(
            name=name,
            parameters={"type": "object", "properties": properties},
        ),
    )


class TestFixArgTypes:
    """Tests for ParserEngine._fix_arg_types()."""

    def test_string_param_reverted_from_int(self):
        tool = _make_tool("f", {"zipcode": {"type": "string"}})
        engine = _make_engine(tools=[tool])
        result = engine._fix_arg_types('{"zipcode": 12345}', "f")
        assert '"zipcode": "12345"' in result

    def test_string_param_reverted_from_bool(self):
        tool = _make_tool("f", {"flag": {"type": "string"}})
        engine = _make_engine(tools=[tool])
        result = engine._fix_arg_types('{"flag": true}', "f")
        assert '"flag": "true"' in result

    def test_string_param_reverted_from_null(self):
        tool = _make_tool("f", {"val": {"type": "string"}})
        engine = _make_engine(tools=[tool])
        result = engine._fix_arg_types('{"val": null}', "f")
        assert '"val": "null"' in result

    def test_int_param_not_changed(self):
        tool = _make_tool("f", {"count": {"type": "integer"}})
        engine = _make_engine(tools=[tool])
        result = engine._fix_arg_types('{"count": 42}', "f")
        assert '"count": 42' in result

    def test_no_tools_returns_unchanged(self):
        engine = _make_engine(tools=None)
        original = '{"a": 1}'
        assert engine._fix_arg_types(original, "f") == original

    def test_unknown_function_returns_unchanged(self):
        tool = _make_tool("known", {"x": {"type": "string"}})
        engine = _make_engine(tools=[tool])
        original = '{"x": 1}'
        assert engine._fix_arg_types(original, "unknown") == original

    def test_invalid_json_returns_unchanged(self):
        tool = _make_tool("f", {"x": {"type": "string"}})
        engine = _make_engine(tools=[tool])
        original = "not json"
        assert engine._fix_arg_types(original, "f") == original

    def test_string_value_not_touched(self):
        tool = _make_tool("f", {"name": {"type": "string"}})
        engine = _make_engine(tools=[tool])
        original = '{"name": "Alice"}'
        assert engine._fix_arg_types(original, "f") == original

    @pytest.mark.parametrize(
        "properties, input_json, expected_substr",
        [
            ({"count": {"type": "integer"}}, '{"count": "42"}', '"count": 42'),
            ({"score": {"type": "number"}}, '{"score": "3.14"}', '"score": 3.14'),
            ({"flag": {"type": "boolean"}}, '{"flag": "true"}', '"flag": true'),
            ({"flag": {"type": "boolean"}}, '{"flag": "false"}', '"flag": false'),
            ({"val": {"type": "null"}}, '{"val": "null"}', '"val": null'),
            ({"val": {"type": ["string", "null"]}}, '{"val": "null"}', '"val": null'),
            ({"score": {"type": "number"}}, '{"score": "108."}', '"score": 108'),
        ],
        ids=[
            "string_to_int",
            "string_to_float",
            "string_to_bool_true",
            "string_to_bool_false",
            "string_to_null",
            "string_to_null_union",
            "trailing_dot_float",
        ],
    )
    def test_string_coerced_to_schema_type(
        self,
        properties,
        input_json,
        expected_substr,
    ):
        tool = _make_tool("f", properties)
        engine = _make_engine(tools=[tool])
        result = engine._fix_arg_types(input_json, "f")
        assert expected_substr in result

    def test_mixed_types_coerced(self):
        tool = _make_tool(
            "f",
            {
                "count": {"type": "integer"},
                "active": {"type": "boolean"},
                "score": {"type": "number"},
            },
        )
        engine = _make_engine(tools=[tool])
        result = engine._fix_arg_types(
            '{"count": "42", "active": "true", "score": "3.14"}', "f"
        )
        parsed = json.loads(result)
        assert parsed["count"] == 42
        assert parsed["active"] is True
        assert parsed["score"] == 3.14

    def test_nested_object_coercion(self):
        tool = _make_tool(
            "f",
            {
                "inner": {
                    "type": "object",
                    "properties": {
                        "count": {"type": "integer"},
                    },
                },
            },
        )
        engine = _make_engine(tools=[tool])
        result = engine._fix_arg_types('{"inner": {"count": "42"}}', "f")
        parsed = json.loads(result)
        assert parsed["inner"]["count"] == 42

    def test_array_item_coercion(self):
        tool = _make_tool(
            "f",
            {
                "nums": {
                    "type": "array",
                    "items": {"type": "integer"},
                },
            },
        )
        engine = _make_engine(tools=[tool])
        result = engine._fix_arg_types('{"nums": ["42", "5"]}', "f")
        parsed = json.loads(result)
        assert parsed["nums"] == [42, 5]

    def test_array_mixed_item_types(self):
        tool = _make_tool(
            "f",
            {
                "vals": {
                    "type": "array",
                    "items": {"type": "number"},
                },
            },
        )
        engine = _make_engine(tools=[tool])
        result = engine._fix_arg_types('{"vals": ["42", "3.14"]}', "f")
        parsed = json.loads(result)
        assert parsed["vals"] == [42, 3.14]


# ── TestBuildExtractedResult ─────────────────────────────────────────


class TestBuildExtractedResult:
    """Tests for ParserEngine._build_extracted_result()."""

    def test_no_tool_calls(self):
        engine = _make_engine()
        result = engine._build_extracted_result()
        assert result.tools_called is False
        assert result.tool_calls == []

    def test_single_tool_call(self):
        engine = _make_engine(_hermes_config())
        text = '<tool_call>{"name": "f", "arguments": {"a": 1}}</tool_call>'
        events = engine._engine.feed(text, [])
        events.extend(engine._engine.finish())
        delta = engine._events_to_delta(events)
        result = engine._build_extracted_result(delta)
        assert result.tools_called is True
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0].function.name == "f"

    def test_content_passthrough(self):
        engine = _make_engine(_hermes_config())
        text = "Hello world"
        events = engine._engine.feed(text, [])
        events.extend(engine._engine.finish())
        delta = engine._events_to_delta(events, finished=True)
        result = engine._build_extracted_result(delta)
        assert result.tools_called is False
        assert result.content == "Hello world"


# ── TestEngineBasedPath ──────────────────────────────────────────────


class TestEngineBasedPath:
    """Tests for the _engine_based accumulation behavior in
    DelegatingParser.parse_delta."""

    def test_engine_based_true_when_both_parsers_engine(self):
        r = SimpleNamespace(engine_based_streaming=True)
        t = SimpleNamespace(engine_based_streaming=True)
        engine_based = r.engine_based_streaming and t.engine_based_streaming
        assert engine_based is True

    def test_engine_based_false_when_reasoning_parser_not_engine(self):
        r = SimpleNamespace(engine_based_streaming=False)
        t = SimpleNamespace(engine_based_streaming=True)
        engine_based = r.engine_based_streaming and t.engine_based_streaming
        assert engine_based is False

    def test_parse_delta_streaming(self, mock_request):
        """Engine's parse_delta returns content from streaming events."""
        engine = _make_engine(_hermes_config())
        engine._streaming_initialized = True
        result = engine.parse_delta(
            "Hello",
            [],
            mock_request,
            finished=False,
        )
        assert result is not None
        assert result.content == "Hello"

    def test_parse_delta_tool_call(self, mock_request):
        """Engine's parse_delta handles tool calls in streaming."""
        engine = _make_engine(_hermes_config())
        engine._streaming_initialized = True
        result = engine.parse_delta(
            '<tool_call>{"name": "f", "arguments": {}}</tool_call>',
            [],
            mock_request,
            finished=True,
        )
        assert result is not None
        assert len(result.tool_calls) > 0

    def test_parse_delta_skips_reasoning_only_and_records_content(
        self, mock_request, monkeypatch
    ):
        recorder = MagicMock()
        monkeypatch.setattr(
            parser_engine_module,
            "record_tool_parser_invocation",
            recorder,
            raising=False,
        )
        engine = _make_engine(_combined_config())
        engine.initialize_streaming()

        engine.parse_delta("thinking", [], mock_request, finished=False)
        recorder.assert_not_called()

        engine.parse_delta("</think>", [], mock_request, finished=False)
        recorder.assert_called_once_with(
            is_tool_called=False,
            is_streaming=True,
            request=mock_request,
        )

        engine.parse_delta("Hello", [], mock_request, finished=False)
        assert recorder.call_count == 2

    def test_parse_delta_skips_unfinished_reasoning_at_stream_end(
        self, mock_request, monkeypatch
    ):
        recorder = MagicMock()
        monkeypatch.setattr(
            parser_engine_module,
            "record_tool_parser_invocation",
            recorder,
            raising=False,
        )
        engine = _make_engine(_combined_config())
        engine.initialize_streaming()

        engine.parse_delta("thinking", [], mock_request, finished=True)

        recorder.assert_not_called()

    @pytest.mark.parametrize(
        ("text", "expected_tool_call"),
        [
            ("Hello", False),
            ('<tool_call>{"name": "f", "arguments": {}}</tool_call>', True),
        ],
        ids=["no_tool_call", "tool_call"],
    )
    def test_parse_records_tool_parser_invocation(
        self, mock_request, monkeypatch, text, expected_tool_call
    ):
        recorder = MagicMock()
        monkeypatch.setattr(
            parser_engine_module,
            "record_tool_parser_invocation",
            recorder,
            raising=False,
        )
        engine = _make_engine(_hermes_config())

        _, _, tool_calls = engine.parse(text, mock_request, enable_auto_tools=True)

        assert bool(tool_calls) is expected_tool_call
        recorder.assert_called_once_with(
            is_tool_called=expected_tool_call,
            is_streaming=False,
            request=mock_request,
        )

    def test_parse_skips_metrics_without_auto_tools(self, monkeypatch):
        recorder = MagicMock()
        monkeypatch.setattr(
            parser_engine_module,
            "record_tool_parser_invocation",
            recorder,
            raising=False,
        )
        request = ChatCompletionRequest(messages=[], model="test")
        engine = _make_engine(_hermes_config())

        engine.parse("Hello", request)

        recorder.assert_not_called()

    @pytest.mark.parametrize(
        ("text", "expected_tool_call"),
        [
            ("Hello", False),
            ('<tool_call>{"name": "f", "arguments": {}}</tool_call>', True),
        ],
        ids=["no_tool_call", "tool_call"],
    )
    def test_parse_delta_records_tool_parser_invocation(
        self, mock_request, monkeypatch, text, expected_tool_call
    ):
        recorder = MagicMock()
        monkeypatch.setattr(
            parser_engine_module,
            "record_tool_parser_invocation",
            recorder,
            raising=False,
        )
        engine = _make_engine(_hermes_config())
        engine._streaming_initialized = True

        result = engine.parse_delta(text, [], mock_request, finished=True)

        assert bool(result and result.tool_calls) is expected_tool_call
        recorder.assert_called_once_with(
            is_tool_called=expected_tool_call,
            is_streaming=True,
            request=mock_request,
        )

    def test_parse_records_parser_exception(self, mock_request, monkeypatch):
        recorder = MagicMock()
        monkeypatch.setattr(
            parser_engine_module,
            "record_tool_parser_invocation",
            recorder,
            raising=False,
        )
        engine = _make_engine(_hermes_config())
        error = RuntimeError("parser failure")

        def fail(*args, **kwargs):
            raise error

        monkeypatch.setattr(engine, "_single_pass_parse", fail)

        with pytest.raises(RuntimeError, match="parser failure"):
            engine.parse("Hello", mock_request, enable_auto_tools=True)

        recorder.assert_called_once_with(
            is_tool_called=error,
            is_streaming=False,
            request=mock_request,
        )

    def test_parse_delta_records_parser_exception(self, mock_request, monkeypatch):
        recorder = MagicMock()
        monkeypatch.setattr(
            parser_engine_module,
            "record_tool_parser_invocation",
            recorder,
            raising=False,
        )
        engine = _make_engine(_hermes_config())
        engine._streaming_initialized = True
        error = RuntimeError("parser failure")

        def fail(*args, **kwargs):
            raise error

        monkeypatch.setattr(engine, "_feed", fail)

        with pytest.raises(RuntimeError, match="parser failure"):
            engine.parse_delta("Hello", [], mock_request, finished=False)

        recorder.assert_called_once_with(
            is_tool_called=error,
            is_streaming=True,
            request=mock_request,
        )

    def test_parse_records_prometheus_metrics(self):
        model_name = f"parser-engine-test-{id(self)}"
        labels = {
            "model_name": model_name,
            "outcome": "no_tool_call",
            "request_type": "chat_completions",
        }
        metric_name = "vllm:tool_call_parser_invocations"
        previous_model_name = parser_metrics._model_name
        previous_counter = parser_metrics._tool_call_parser_invocations
        previous_collector = REGISTRY._names_to_collectors.get(metric_name)
        test_counter = None
        try:
            parser_metrics.init_parser_metrics(model_name=model_name)
            test_counter = parser_metrics._tool_call_parser_invocations
            request = ChatCompletionRequest(
                messages=[],
                model="test",
                tools=[_make_tool("f", {})],
                tool_choice="auto",
            )

            non_streaming_labels = {**labels, "mode": "non_streaming"}
            assert (
                REGISTRY.get_sample_value(
                    "vllm:tool_call_parser_invocations_total",
                    non_streaming_labels,
                )
                == 0
            )
            engine = _make_engine(_hermes_config())
            engine.parse("Hello", request, enable_auto_tools=True)
            assert (
                REGISTRY.get_sample_value(
                    "vllm:tool_call_parser_invocations_total",
                    non_streaming_labels,
                )
                == 1
            )

            streaming_labels = {**labels, "mode": "streaming"}
            engine.initialize_streaming()
            engine.parse_delta("Hello", [], request, finished=False)
            engine.parse_delta("", [], request, finished=True)
            assert (
                REGISTRY.get_sample_value(
                    "vllm:tool_call_parser_invocations_total", streaming_labels
                )
                == 2
            )
        finally:
            parser_metrics._model_name = previous_model_name
            parser_metrics._tool_call_parser_invocations = previous_counter
            if previous_collector is None and test_counter is not None:
                REGISTRY.unregister(test_counter)


# ── TestParseTokenIdPassthrough ────────────────────────────────────


class TestParseTokenIdPassthrough:
    """parse() must forward model_output_token_ids to _single_pass_parse
    so that token-ID-based strict terminal matching is active."""

    def test_literal_tool_tag_in_content_preserved_with_token_ids(self, mock_request):
        engine = _make_engine(_hermes_config())
        text = (
            "Use <tool_call> to call tools."
            '<tool_call>{"name": "f", "arguments": {"a": 1}}</tool_call>'
        )
        token_ids = [
            65,
            66,
            67,
            68,
            69,
            70,
            71,  # "Use <tool_call> to call tools."
            202,  # real <tool_call>
            72,
            73,
            74,  # '{"name": "f", ...}'
            203,  # real </tool_call>
        ]

        _, content, tool_calls = engine.parse(
            text, mock_request, model_output_token_ids=token_ids
        )

        assert content is not None
        assert "<tool_call>" in content
        assert content == "Use <tool_call> to call tools."
        assert tool_calls is not None
        assert len(tool_calls) == 1
        assert tool_calls[0].name == "f"

    def test_parse_with_token_ids_basic(self, mock_request):
        engine = _make_engine(_hermes_config())
        text = '<tool_call>{"name": "h", "arguments": {"x": 1}}</tool_call>'
        token_ids = [202, 65, 66, 67, 203]

        _, content, tool_calls = engine.parse(
            text, mock_request, model_output_token_ids=token_ids
        )

        assert tool_calls is not None
        assert len(tool_calls) == 1
        assert tool_calls[0].name == "h"

    def test_parse_without_token_ids_backward_compat(self, mock_request):
        engine = _make_engine(_hermes_config())
        text = '<tool_call>{"name": "g", "arguments": {}}</tool_call>'

        _, content, tool_calls = engine.parse(text, mock_request)

        assert tool_calls is not None
        assert len(tool_calls) == 1
        assert tool_calls[0].name == "g"


# ── TestAdapterFinishOnStreamEnd ────────────────────────────────────


class _CombinedTestEngine(ParserEngine):
    def __init__(self, tokenizer, tools=None, **kwargs):
        super().__init__(
            tokenizer, tools, parser_engine_config=_combined_config(), **kwargs
        )


_CombinedReasoningAdapter, _CombinedToolAdapter = make_adapters(_CombinedTestEngine)


class _UnsupportedChoiceToolAdapter(ParserEngineToolAdapter):
    _parser_engine_cls = _CombinedTestEngine
    supports_required_and_named = False


class _CombinedDelegating(DelegatingParser):
    reasoning_parser_cls = _CombinedReasoningAdapter
    tool_parser_cls = _CombinedToolAdapter


def _make_tool_choice_request(tool_choice: str) -> ChatCompletionRequest:
    parsed_tool_choice: str | dict[str, object] = tool_choice
    if tool_choice == "named":
        parsed_tool_choice = {
            "type": "function",
            "function": {"name": "f"},
        }
    else:
        parsed_tool_choice = tool_choice
    return ChatCompletionRequest(
        messages=[],
        model="test",
        tools=[_make_tool("f", {}).model_dump()],
        tool_choice=parsed_tool_choice,
    )


def test_parser_manager_preserves_tool_choice_capability(monkeypatch):
    monkeypatch.setattr(
        ParserManager,
        "get_reasoning_parser",
        classmethod(lambda cls, name: _CombinedReasoningAdapter),
    )
    monkeypatch.setattr(
        ParserManager,
        "get_tool_parser",
        classmethod(lambda cls, name, enabled, model: _UnsupportedChoiceToolAdapter),
    )

    parser_cls = ParserManager.get_parser(
        tool_parser_name="combined",
        reasoning_parser_name="combined",
        enable_auto_tools=True,
    )

    assert parser_cls is not None
    assert issubclass(parser_cls, DelegatingParser)
    assert parser_cls.tool_parser_cls is _UnsupportedChoiceToolAdapter


def _make_parser_manager_parser(monkeypatch, tool_parser_cls):
    monkeypatch.setattr(
        ParserManager,
        "get_reasoning_parser",
        classmethod(lambda cls, name: _CombinedReasoningAdapter),
    )
    monkeypatch.setattr(
        ParserManager,
        "get_tool_parser",
        classmethod(lambda cls, name, enabled, model: tool_parser_cls),
    )
    parser_cls = ParserManager.get_parser(
        tool_parser_name="combined",
        reasoning_parser_name="combined",
        enable_auto_tools=True,
    )
    assert parser_cls is not None
    return parser_cls(make_mock_tokenizer(_VOCAB))


@pytest.mark.parametrize(
    ("tool_parser_cls", "expected_calls"),
    [
        pytest.param(_CombinedToolAdapter, 0, id="standard_choice_path"),
        pytest.param(_UnsupportedChoiceToolAdapter, 1, id="tool_parser_path"),
    ],
)
@pytest.mark.parametrize("tool_choice", ["required", "named"])
@pytest.mark.parametrize(
    "streaming",
    [
        pytest.param(False, id="non_streaming"),
        pytest.param(True, id="streaming"),
    ],
)
def test_parser_manager_metrics_respect_tool_choice_boundary(
    monkeypatch, tool_parser_cls, expected_calls, tool_choice, streaming
):
    recorder = MagicMock()
    monkeypatch.setattr(
        abstract_parser_module,
        "record_tool_parser_invocation",
        recorder,
    )
    parser = _make_parser_manager_parser(monkeypatch, tool_parser_cls)
    request = _make_tool_choice_request(tool_choice)

    if streaming:
        parser.parse_delta("</think>", [201], request, finished=False)
        parser.parse_delta("Hello", [], request, finished=False)
        expected_calls *= 2
    else:
        parser.parse("</think>Hello", request, enable_auto_tools=True)

    assert recorder.call_count == expected_calls
    for call in recorder.call_args_list:
        assert call.kwargs["is_streaming"] is streaming
        assert call.kwargs["request"] is request


@pytest.mark.parametrize("tool_choice", ["required", "named"])
@pytest.mark.parametrize(
    ("tool_parser_cls", "expected_calls"),
    [
        pytest.param(_CombinedToolAdapter, 0, id="standard_choice_path"),
        pytest.param(_UnsupportedChoiceToolAdapter, 1, id="tool_parser_path"),
    ],
)
def test_engine_metrics_respect_tool_choice_boundary(
    monkeypatch, tool_choice, tool_parser_cls, expected_calls
):
    recorder = MagicMock()
    monkeypatch.setattr(
        parser_engine_module,
        "record_tool_parser_invocation",
        recorder,
        raising=False,
    )
    monkeypatch.setattr(
        _CombinedTestEngine,
        "tool_parser_cls",
        tool_parser_cls,
    )
    engine = _CombinedTestEngine(make_mock_tokenizer(_VOCAB))
    request = _make_tool_choice_request(tool_choice)

    engine.parse("Hello", request, enable_auto_tools=True)

    assert recorder.call_count == expected_calls
    if expected_calls:
        recorder.assert_called_once_with(
            is_tool_called=False,
            is_streaming=False,
            request=request,
        )


@pytest.mark.parametrize("tool_choice", ["required", "named"])
@pytest.mark.parametrize(
    ("tool_parser_cls", "expected_calls"),
    [
        pytest.param(_CombinedToolAdapter, 0, id="standard_choice_path"),
        pytest.param(_UnsupportedChoiceToolAdapter, 2, id="tool_parser_path"),
    ],
)
def test_engine_streaming_metrics_respect_tool_choice_boundary(
    monkeypatch, tool_choice, tool_parser_cls, expected_calls
):
    recorder = MagicMock()
    monkeypatch.setattr(
        parser_engine_module,
        "record_tool_parser_invocation",
        recorder,
        raising=False,
    )
    monkeypatch.setattr(
        _CombinedTestEngine,
        "tool_parser_cls",
        tool_parser_cls,
    )
    engine = _CombinedTestEngine(make_mock_tokenizer(_VOCAB))
    request = _make_tool_choice_request(tool_choice)
    engine.initialize_streaming()

    engine.parse_delta("</think>", [201], request, finished=False)
    engine.parse_delta("Hello", [], request, finished=False)

    assert recorder.call_count == expected_calls


def test_parser_manager_preserves_shared_engine_adapters(monkeypatch):
    monkeypatch.setattr(
        ParserManager,
        "get_reasoning_parser",
        classmethod(lambda cls, name: _CombinedReasoningAdapter),
    )
    monkeypatch.setattr(
        ParserManager,
        "get_tool_parser",
        classmethod(lambda cls, name, enabled, model: _CombinedToolAdapter),
    )

    parser_cls = ParserManager.get_parser(
        tool_parser_name="combined",
        reasoning_parser_name="combined",
        enable_auto_tools=True,
    )

    assert parser_cls is not None
    assert issubclass(parser_cls, DelegatingParser)
    parser = parser_cls(make_mock_tokenizer(_VOCAB))
    assert isinstance(parser.reasoning_parser, ParserEngineReasoningAdapter)
    assert isinstance(parser.tool_parser, ParserEngineToolAdapter)
    assert parser.reasoning_parser._parser_engine_cls is _CombinedTestEngine
    assert parser.tool_parser._parser_engine_cls is _CombinedTestEngine
    request = _make_delegating_request()
    token_ids = [ord("a"), ord("b"), 201, ord("c")]
    reasoning, content, _ = parser.parse(
        "ab</think>c",
        request,
        model_output_token_ids=token_ids,
    )
    assert reasoning == "ab"
    assert content == "c"
    assert parser.count_reasoning_tokens(token_ids) == 2


def test_parser_manager_preserves_shared_engine_reasoning_wiring():
    parser_cls = ParserManager.get_parser(
        tool_parser_name="qwen3_xml",
        reasoning_parser_name="qwen3",
        enable_auto_tools=True,
    )

    assert parser_cls is not None
    parser = parser_cls(
        make_mock_tokenizer(_VOCAB),
        chat_template_kwargs={"enable_thinking": False},
    )
    assert isinstance(parser.reasoning_parser, ParserEngineReasoningAdapter)
    engine = parser.reasoning_parser._parser_engine
    assert isinstance(engine, Qwen3Parser)
    assert engine.thinking_enabled is False


@pytest.mark.parametrize(
    ("chat_template_kwargs", "thinking"),
    [
        ({}, True),
        ({"reasoning_effort": "low"}, True),
        ({"reasoning_effort": "off"}, False),
        ({"reasoning_effort": "none"}, False),
        ({"reasoning_effort": "none", "enable_thinking": False}, False),
        ({"thinking": False}, False),
        ({"thinking": True, "enable_thinking": False}, True),
    ],
)
def test_qwen4_parser_follows_native_thinking_controls(chat_template_kwargs, thinking):
    # Qwen4's renderer ends a thinking-off prompt with `<think></think>`, so the
    # parser must start in content for every control the encoder accepts.
    parser_cls = ParserManager.get_parser(
        tool_parser_name="qwen4",
        reasoning_parser_name="qwen4",
        enable_auto_tools=True,
    )
    assert parser_cls is not None
    parser = parser_cls(
        make_mock_tokenizer(_VOCAB), chat_template_kwargs=chat_template_kwargs
    )
    reasoning, content, _ = parser.parse(
        "ab", _make_delegating_request(), model_output_token_ids=[ord("a"), ord("b")]
    )
    assert (reasoning, content) == (("ab", None) if thinking else (None, "ab"))


def test_qwen4_parser_opens_tool_calls_only_on_control_tokens():
    # Matches the checkpoint parser: tool-call markup spelled with ordinary
    # tokens stays content; only the real `<tool_call>` token opens a call.
    # Streaming sees token IDs; non-streaming `parse` is text-only, so there only
    # the bare `<function=` case (a grammar rule) is token-independent.
    parser_cls = ParserManager.get_parser(
        tool_parser_name="qwen4", reasoning_parser_name="qwen4", enable_auto_tools=True
    )
    assert parser_cls is not None
    call = "<function=f>\n<parameter=a>\n1\n</parameter>\n</function>\n"
    wrapped = f"<tool_call>\n{call}</tool_call>"
    request = _make_delegating_request()
    request.tools = [MagicMock()]
    token_text = {v: k for k, v in _VOCAB.items()}

    def make_parser():
        return parser_cls(
            make_mock_tokenizer(_VOCAB), chat_template_kwargs={"thinking": False}
        )

    def stream(token_ids):
        parser = make_parser()
        content, names = "", []
        for i, token_id in enumerate(token_ids):
            delta = parser.parse_delta(
                token_text.get(token_id, chr(token_id)),
                [token_id],
                request,
                prompt_token_ids=[1],
                finished=i == len(token_ids) - 1,
            )
            if delta is None:
                continue
            content += delta.content or ""
            names += [c.function.name for c in delta.tool_calls or [] if c.function]
        return content, [name for name in names if name]

    assert stream([ord(c) for c in call]) == (call, [])
    assert stream([ord(c) for c in wrapped]) == (wrapped, [])
    control = [_VOCAB["<tool_call>"], *map(ord, f"\n{call}"), _VOCAB["</tool_call>"]]
    assert stream(control) == ("", ["f"])

    _, content, tool_calls = make_parser().parse(
        call,
        request,
        enable_auto_tools=True,
        model_output_token_ids=[ord(c) for c in call],
    )
    assert content == call
    assert not tool_calls


@pytest.mark.parametrize(
    ("request_kwargs", "spaces"),
    [({}, False), ({"spaces_between_special_tokens": True}, True)],
)
def test_qwen4_parser_decodes_without_spaces_around_special_tokens(
    request_kwargs, spaces
):
    # Qwen4's slow tokenizer would otherwise decode `</think>391` as `</think> 391`;
    # an explicit request setting still wins.
    parser_cls = ParserManager.get_parser(
        tool_parser_name="qwen4", reasoning_parser_name="qwen4", enable_auto_tools=True
    )
    assert parser_cls is not None
    request = ChatCompletionRequest(
        model="m", messages=[{"role": "user", "content": "hi"}], **request_kwargs
    )
    request = parser_cls(make_mock_tokenizer(_VOCAB)).adjust_request(request)
    params = request.to_sampling_params(max_tokens=8, default_sampling_params={})
    assert params.skip_special_tokens is False
    assert params.spaces_between_special_tokens is spaces


def test_parser_manager_preserves_reasoning_only_adapter(monkeypatch):
    monkeypatch.setattr(
        ParserManager,
        "get_reasoning_parser",
        classmethod(lambda cls, name: _CombinedReasoningAdapter),
    )
    monkeypatch.setattr(
        ParserManager,
        "get_tool_parser",
        classmethod(lambda cls, name, enabled, model: None),
    )

    parser_cls = ParserManager.get_parser(reasoning_parser_name="combined")

    assert parser_cls is not None
    parser = parser_cls(make_mock_tokenizer(_VOCAB))
    assert parser.reasoning_parser is not None
    assert parser.tool_parser is None
    reasoning, content, _ = parser.parse(
        'ab</think><tool_call>{"name":"h","arguments":{}}</tool_call>',
        _make_delegating_request(),
        model_output_token_ids=[ord("a"), ord("b"), 201],
    )
    assert reasoning == "ab"
    assert content == '<tool_call>{"name":"h","arguments":{}}</tool_call>'
    assert parser.count_reasoning_tokens([ord("a"), ord("b"), 201]) == 2


def test_parser_manager_preserves_tool_only_adapter(monkeypatch):
    monkeypatch.setattr(
        ParserManager,
        "get_reasoning_parser",
        classmethod(lambda cls, name: None),
    )
    monkeypatch.setattr(
        ParserManager,
        "get_tool_parser",
        classmethod(lambda cls, name, enabled, model: _CombinedToolAdapter),
    )

    parser_cls = ParserManager.get_parser(
        tool_parser_name="combined", enable_auto_tools=True
    )

    assert parser_cls is not None
    parser = parser_cls(make_mock_tokenizer(_VOCAB))
    assert parser.reasoning_parser is None
    assert parser.tool_parser is not None
    reasoning, content, tool_calls = parser.parse(
        "<think>ab</think>c",
        _make_delegating_request(),
        model_output_token_ids=[200, ord("a"), ord("b"), 201, ord("c")],
    )
    assert reasoning is None
    assert content == "<think>ab</think>c"
    assert tool_calls == []


def test_reasoning_adapter_counts_after_final_non_streaming_parse():
    parser = _CombinedReasoningAdapter(make_mock_tokenizer(_VOCAB))
    request = _make_delegating_request()
    token_ids = [ord("a"), ord("b"), 201, ord("c")]

    parser.extract_reasoning_streaming(
        "",
        "ab</think>c",
        "ab</think>c",
        [],
        token_ids,
        token_ids,
    )
    parser.extract_reasoning("ab</think>c", request)

    assert parser.count_reasoning_tokens(token_ids) == 2


def _make_delegating_request():
    req = MagicMock(spec=ChatCompletionRequest)
    req.tools = []
    req.tool_choice = "auto"
    req.include_reasoning = True
    return req


class TestAdapterFinishOnStreamEnd:
    """Engine adapters must flush buffered text when streaming ends.

    When a DelegatingParser wraps engine adapters, the underlying
    StreamingParserEngine.finish() must be called on the last
    parse_delta(finished=True) so that lexer-buffered text (terminal
    prefixes) and scanner-deferred terminals are not silently lost.
    """

    def test_lexer_buffer_flushed_on_finished(self):
        """Text buffered as a potential terminal prefix must be emitted
        as content when the stream ends."""
        tokenizer = make_mock_tokenizer(_VOCAB)
        parser = _CombinedDelegating(tokenizer)
        request = _make_delegating_request()

        # Feed reasoning then content with a trailing '<' that looks like
        # the start of a terminal ('<think>' or '<tool_call>').
        parser.parse_delta("</think>", [201], request, finished=False)
        delta = parser.parse_delta("Hello world<", [], request, finished=True)
        # The '<' must NOT be silently dropped.
        assert delta is not None
        assert delta.content is not None
        assert "<" in delta.content, (
            "Trailing '<' lost: lexer buffer was not flushed on finish"
        )

    def test_args_buffer_flushed_on_finished(self):
        """Pending arg buffer text must be emitted when stream ends
        mid-tool-call (closing brace held back in buffer)."""
        tokenizer = make_mock_tokenizer(_VOCAB)
        parser = _CombinedDelegating(tokenizer)
        request = _make_delegating_request()

        parser.parse_delta("</think>", [201], request, finished=False)
        parser.parse_delta("<tool_call>", [202], request, finished=False)
        parser.parse_delta('{"name": "f"}', [], request, finished=False)
        # The closing } is held back in args buffer, waiting for
        # a TOOL_END terminal. Stream ends without one — finish()
        # must flush the buffer.
        delta = parser.parse_delta("", [], request, finished=True)
        assert delta is not None, (
            "Engine finish should produce a delta with flushed args/end"
        )


# ── TestReasoningOnlyDelegatingParser ─────────────────────────────


class _ReasoningOnlyDelegating(DelegatingParser):
    """DelegatingParser with reasoning adapter but NO tool adapter."""

    reasoning_parser_cls = _CombinedReasoningAdapter
    tool_parser_cls = None


class TestReasoningOnlyEndTokenLeak:
    """When there is no tool parser, the content passthrough must not
    re-emit the end-of-reasoning marker (e.g. `</think>`) as content.

    Regression test for the scenario where `</think>` arrives as a
    single-token delta: the engine correctly consumes it (emitting
    REASONING_END with no content), but the content passthrough
    fired because `delta_message is None` and reasoning had just ended.
    """

    def test_think_end_not_leaked_as_content(self):
        tokenizer = make_mock_tokenizer(_VOCAB)
        parser = _ReasoningOnlyDelegating(tokenizer)
        request = _make_delegating_request()

        # Feed reasoning text.
        d1 = parser.parse_delta(
            "I am thinking",
            [],
            request,
            finished=False,
        )
        assert d1 is not None
        assert d1.reasoning is not None
        assert d1.content is None

        # Feed </think> as a single-token delta.
        d2 = parser.parse_delta(
            "</think>",
            [201],
            request,
            finished=False,
        )
        # The end-of-reasoning marker must NOT appear as content.
        if d2 is not None:
            assert d2.content is None, f"</think> leaked as content: {d2.content!r}"

        # Feed content after reasoning.
        d3 = parser.parse_delta(
            "\n\nHello!",
            [],
            request,
            finished=False,
        )
        assert d3 is not None
        assert d3.content is not None
        assert "</think>" not in d3.content

    def test_streaming_content_matches_non_streaming(self):
        """Concatenated streaming content must match extract_reasoning."""
        tokenizer = make_mock_tokenizer(_VOCAB)
        # No <think> in input: the combined config starts in REASONING
        # state, so all text before </think> is reasoning.
        full_text = "reasoning</think>\n\nHello!"

        # Non-streaming extraction.
        parser_ns = _ReasoningOnlyDelegating(tokenizer)
        request = _make_delegating_request()
        reasoning, content = parser_ns.extract_reasoning(full_text, request)
        assert reasoning == "reasoning"
        assert content == "\n\nHello!"

        # Streaming extraction — simulate per-token deltas.
        parser_s = _ReasoningOnlyDelegating(tokenizer)
        deltas = [
            ("reasoning", []),
            ("</think>", [201]),
            ("\n\n", []),
            ("Hello!", []),
        ]
        content_parts: list[str] = []
        for text, ids in deltas:
            dm = parser_s.parse_delta(text, ids, request, finished=False)
            if dm is not None and dm.content:
                content_parts.append(dm.content)
        dm = parser_s.parse_delta("", [], request, finished=True)
        if dm is not None and dm.content:
            content_parts.append(dm.content)

        streaming_content = "".join(content_parts)
        assert streaming_content == content, (
            f"Streaming content {streaming_content!r} "
            f"does not match non-streaming {content!r}"
        )

    def test_multi_token_delta_preserves_content_after_think_end(self):
        """Content after </think> in the same delta must not be lost."""
        tokenizer = make_mock_tokenizer(_VOCAB)
        parser = _ReasoningOnlyDelegating(tokenizer)
        request = _make_delegating_request()

        # Feed reasoning text.
        d1 = parser.parse_delta(
            "thinking",
            [],
            request,
            finished=False,
        )
        assert d1 is not None
        assert d1.reasoning is not None

        # Feed </think> and content in the same delta (e.g. speculative
        # decoding accepting multiple tokens at once).  Token IDs must
        # cover all text so the scanner can split correctly.
        # chr(10)='\n', chr(72)='H', chr(105)='i', chr(33)='!'
        d2 = parser.parse_delta(
            "</think>\n\nHi!",
            [201, 10, 10, 72, 105, 33],
            request,
            finished=False,
        )
        assert d2 is not None, "Content after </think> in multi-token delta was lost"
        assert d2.content is not None, (
            "Content after </think> in multi-token delta was nullified"
        )
        assert "</think>" not in d2.content
        assert "Hi!" in d2.content


class TestSkipToolSpanForwarding:
    """Reasoning (skip_tool_parsing) pass: tool syntax is forwarded verbatim
    for the tool pass, and the lexical passthrough flag never goes stale.

    `_combined_config` defines `</tool_call>` only from `TOOL_ARGS`; the
    skip pass stays in `CONTENT`, so the closer arrives with no current-state
    transition. It must still be forwarded and must clear the span — otherwise
    `_in_skipped_tool_span` stays True for the rest of the request. This is the
    shape of every current engine grammar whose wrapper closer has no CONTENT
    transition (qwen3, deepseek, glm47_moe, nemotron_v3).
    """

    _TOOL_VOCAB = {**_VOCAB, '{"a":1}': 300}
    _TOOL_CALL = '<tool_call>{"a":1}</tool_call>'
    _TOOL_IDS = [202, 300, 203]

    def _skip_engine(self):
        engine = _make_engine(
            vocab=self._TOOL_VOCAB,
            special_tokens=list(_VOCAB.keys()),
        )
        engine._engine.skip_tool_parsing = True
        engine._engine.reset(initial_state=ParserState.CONTENT)
        return engine

    def test_tool_syntax_forwarded_and_span_cleared(self):
        engine = self._skip_engine()
        events = engine._engine.feed(self._TOOL_CALL, self._TOOL_IDS)
        forwarded = "".join(e.value for e in events if e.type == EventType.TEXT_CHUNK)
        assert forwarded == self._TOOL_CALL
        assert engine._engine._in_skipped_tool_span is False

    def test_span_not_stale_across_two_tool_calls(self):
        engine = self._skip_engine()
        engine._engine.feed(self._TOOL_CALL, self._TOOL_IDS)
        assert engine._engine._in_skipped_tool_span is False
        events = engine._engine.feed(self._TOOL_CALL, self._TOOL_IDS)
        forwarded = "".join(e.value for e in events if e.type == EventType.TEXT_CHUNK)
        assert forwarded == self._TOOL_CALL
        assert engine._engine._in_skipped_tool_span is False

    def test_content_after_transitionless_closer_observable(self):
        """Observable lifecycle contract (not just the private flag): after a
        tool closer with no CONTENT transition, a later *shared* block-ender
        that also closes text blocks must be consumed, not leaked as content.

        The config combines the two real patterns — a qwen3-style tool-only
        closer with no CONTENT transition (`</a>`) and an inkling-style token
        that closes both tool and text blocks (`</b>`). A stale span would
        route the trailing `</b>` down the forward path and leak it.
        """
        ts, close_a, close_b = "<tc>", "</a>", "</b>"
        cfg = ParserEngineConfig(
            name="shared_closer_test",
            terminals={"TOOL_START": ts, "CLOSE_A": close_a, "CLOSE_B": close_b},
            transitions={
                (ParserState.CONTENT, "TOOL_START"): Transition(
                    ParserState.TOOL_ARGS, (EventType.TOOL_CALL_START,)
                ),
                (ParserState.TOOL_ARGS, "CLOSE_A"): Transition(
                    ParserState.CONTENT, (EventType.TOOL_CALL_END,)
                ),
                (ParserState.TOOL_ARGS, "CLOSE_B"): Transition(
                    ParserState.CONTENT, (EventType.TOOL_CALL_END,)
                ),
                (ParserState.CONTENT, "CLOSE_B"): Transition(ParserState.CONTENT, ()),
            },
            initial_state=ParserState.CONTENT,
            content_events={
                ParserState.CONTENT: EventType.TEXT_CHUNK,
                ParserState.TOOL_ARGS: EventType.ARG_VALUE_CHUNK,
            },
        )
        engine = _make_engine(config=cfg, vocab={ts: 210, close_a: 211, close_b: 212})
        engine._engine.skip_tool_parsing = True
        engine._engine.reset(initial_state=ParserState.CONTENT)

        events = engine._engine.feed(f"{ts}args{close_a}text{close_b}", [])
        content = "".join(e.value for e in events if e.type == EventType.TEXT_CHUNK)

        assert content == f"{ts}args{close_a}text"
        assert close_b not in content
        assert engine._engine._in_skipped_tool_span is False


# ── TestToolAdapterForwardsKwargs ──────────────────────────────────


class TestToolAdapterForwardsKwargs:
    """ParserEngineToolAdapter.__init__ must forward **kwargs to the
    parser engine class so chat_template_kwargs reach model parsers."""

    @pytest.mark.parametrize(
        "enable_thinking,expected_state",
        [
            (False, ParserState.CONTENT),
            (True, ParserState.REASONING),
        ],
    )
    def test_kwargs_forwarded_to_parser_engine(self, enable_thinking, expected_state):
        from vllm.parser.qwen3 import Qwen3Parser

        vocab = {"<think>": 100, "</think>": 101}
        tokenizer = make_mock_tokenizer(vocab)

        _, ToolAdapter = make_adapters(Qwen3Parser)
        adapter = ToolAdapter(
            tokenizer,
            tools=None,
            chat_template_kwargs={"enable_thinking": enable_thinking},
        )
        engine = adapter._parser_engine
        assert engine.parser_engine_config.initial_state == expected_state


# ── TestExtractContentIdsNoEmptyReturn ─────────────────────────────


class TestExtractContentIdsNoEmptyReturn:
    """extract_content_ids must return input_ids (not []) when there is
    no THINK_END token ID and _reasoning_ended is True."""

    _NO_THINK_CONFIG = ParserEngineConfig(name="no_think_end", token_id_terminals={})

    @pytest.mark.parametrize("input_ids", [[1, 2, 3], []])
    def test_returns_input_ids_without_think_end(self, input_ids):
        engine = _make_engine(self._NO_THINK_CONFIG)
        assert engine._reasoning_end_token_id is None
        engine._reasoning_ended = True
        assert engine.extract_content_ids(input_ids) == input_ids


# ── TestValuePostprocessorRemoved ──────────────────────────────────


class TestValuePostprocessorRemoved:
    """ParserEngineConfig no longer has a value_postprocessor field."""

    def test_no_value_postprocessor_field(self):
        config = ParserEngineConfig(name="test")
        assert not hasattr(config, "value_postprocessor")

    def test_constructor_rejects_value_postprocessor(self):
        with pytest.raises(TypeError):
            ParserEngineConfig(
                name="test",
                value_postprocessor=lambda x: x,  # type: ignore[call-arg]
            )


# ── TestArgDeltaWithConverter ─────────────────────────────────────


_KV_RE = re.compile(r"(\w+)=(\S+)")


def _kv_converter(raw_args: str, partial: bool) -> str:
    params: dict[str, str] = {}
    for m in _KV_RE.finditer(raw_args):
        params[m.group(1)] = m.group(2)
    return json.dumps(params, ensure_ascii=False)


def _converter_config(
    converter=_kv_converter,
    name: str = "converter_test",
) -> ParserEngineConfig:
    return ParserEngineConfig(
        name=name,
        terminals={
            "TOOL_START": "<tool_call>",
            "TOOL_END": "</tool_call>",
        },
        token_id_terminals={
            "TOOL_START": "<tool_call>",
            "TOOL_END": "</tool_call>",
        },
        transitions={
            (ParserState.CONTENT, "TOOL_START"): Transition(
                ParserState.TOOL_ARGS,
                (EventType.TOOL_CALL_START,),
            ),
            (ParserState.TOOL_ARGS, "TOOL_END"): Transition(
                ParserState.CONTENT,
                (EventType.TOOL_CALL_END,),
            ),
        },
        content_events={
            ParserState.CONTENT: EventType.TEXT_CHUNK,
            ParserState.TOOL_ARGS: EventType.ARG_VALUE_CHUNK,
        },
        arg_converter=converter,
        stream_arg_deltas=True,
    )


def _collect_arg_deltas(deltas: list) -> str:
    parts: list[str] = []
    for d in deltas:
        if d is None:
            continue
        for tc in d.tool_calls or []:
            if tc.function and tc.function.arguments:
                parts.append(tc.function.arguments)
    return "".join(parts)


def _run_streaming_tool(engine, name: str, chunks: list[str]) -> dict:
    deltas = []
    deltas.append(
        engine._events_to_delta(
            [SemanticEvent(EventType.TOOL_CALL_START, tool_index=0)]
        )
    )
    deltas.append(
        engine._events_to_delta(
            [SemanticEvent(EventType.TOOL_NAME, name, tool_index=0)]
        )
    )
    for chunk in chunks:
        deltas.append(
            engine._events_to_delta(
                [SemanticEvent(EventType.ARG_VALUE_CHUNK, chunk, tool_index=0)]
            )
        )
    deltas.append(
        engine._events_to_delta([SemanticEvent(EventType.TOOL_CALL_END, tool_index=0)])
    )
    return json.loads(_collect_arg_deltas(deltas))


class TestArgDeltaWithConverter:
    """Exercise _compute_arg_delta with arg_converter + stream_arg_deltas.

    The startswith guard on line 814 of parser_engine.py validates that
    converted JSON grows prefix-monotonically across streaming ticks.
    These tests exercise that path with a synthetic config.
    """

    def test_streaming_arg_deltas_prefix_monotonic(self):
        engine = _make_engine(_converter_config())
        deltas = []

        deltas.append(
            engine._events_to_delta(
                [SemanticEvent(EventType.TOOL_CALL_START, tool_index=0)],
            )
        )
        deltas.append(
            engine._events_to_delta(
                [SemanticEvent(EventType.TOOL_NAME, "f", tool_index=0)],
            )
        )
        deltas.append(
            engine._events_to_delta(
                [
                    SemanticEvent(
                        EventType.ARG_VALUE_CHUNK,
                        "a=hello ",
                        tool_index=0,
                    )
                ],
            )
        )
        deltas.append(
            engine._events_to_delta(
                [
                    SemanticEvent(
                        EventType.ARG_VALUE_CHUNK,
                        "b=world ",
                        tool_index=0,
                    )
                ],
            )
        )
        deltas.append(
            engine._events_to_delta(
                [
                    SemanticEvent(
                        EventType.ARG_VALUE_CHUNK,
                        "c=ok",
                        tool_index=0,
                    )
                ],
            )
        )
        deltas.append(
            engine._events_to_delta(
                [SemanticEvent(EventType.TOOL_CALL_END, tool_index=0)],
            )
        )

        all_args = _collect_arg_deltas(deltas)
        assert json.loads(all_args) == {
            "a": "hello",
            "b": "world",
            "c": "ok",
        }

    def test_streaming_arg_deltas_with_type_coercion(self):
        tool = _make_tool(
            "f",
            {
                "count": {"type": "integer"},
                "name": {"type": "string"},
            },
        )
        engine = _make_engine(_converter_config(), tools=[tool])
        deltas = []

        deltas.append(
            engine._events_to_delta(
                [SemanticEvent(EventType.TOOL_CALL_START, tool_index=0)],
            )
        )
        deltas.append(
            engine._events_to_delta(
                [SemanticEvent(EventType.TOOL_NAME, "f", tool_index=0)],
            )
        )
        deltas.append(
            engine._events_to_delta(
                [
                    SemanticEvent(
                        EventType.ARG_VALUE_CHUNK,
                        "count=5 ",
                        tool_index=0,
                    )
                ],
            )
        )
        deltas.append(
            engine._events_to_delta(
                [
                    SemanticEvent(
                        EventType.ARG_VALUE_CHUNK,
                        "name=test",
                        tool_index=0,
                    )
                ],
            )
        )
        deltas.append(
            engine._events_to_delta(
                [SemanticEvent(EventType.TOOL_CALL_END, tool_index=0)],
            )
        )

        all_args = _collect_arg_deltas(deltas)
        parsed = json.loads(all_args)
        assert parsed == {"count": 5, "name": "test"}
        assert isinstance(parsed["count"], int)

    def test_streamable_string_keys_cached_after_name_delta(self, monkeypatch):
        tool = _make_tool(
            "f",
            {
                "name": {"type": "string"},
                "count": {"type": "integer"},
            },
        )
        engine = _make_engine(_converter_config(), tools=[tool])

        original = ParserEngine._streamable_string_keys
        calls: list[dict] = []

        def wrapped(properties: dict) -> set[str] | None:
            calls.append(properties)
            return original(properties)

        monkeypatch.setattr(
            ParserEngine,
            "_streamable_string_keys",
            staticmethod(wrapped),
        )

        _run_streaming_tool(
            engine,
            "f",
            ["name=alice ", "count=4", "2"],
        )

        assert calls == [
            {
                "name": {"type": "string"},
                "count": {"type": "integer"},
            }
        ]


# ── TestArgValueExtender ──────────────────────────────────────────


def _extender_config(structural: frozenset[str] | None = None) -> ParserEngineConfig:
    """`_kv_converter` plus an extender for its trailing `k=v` record,
    which is open until whitespace follows it; mirrors
    `_glm47_arg_value_extender`."""

    def factory(raw_args: str):
        if re.search(r"\w+=\S+$", raw_args) is None:
            return None

        def extend(delta: str) -> str | None:
            if re.search(r"\s", delta):
                return None
            return json.dumps(delta, ensure_ascii=False)[1:-1]

        return extend

    return dataclasses.replace(
        _converter_config(),
        arg_value_extender=factory,
        arg_structural_chars=structural,
    )


class TestArgValueExtender:
    """Engine contract for `ParserEngineConfig.arg_value_extender`."""

    def test_live_extender_sees_deltas_without_structural_chars(self):
        """A delta without structural chars must still reach the live
        extender: gating it out drops `el` from the streamed value and the
        next accepted delta `l=` lands on the gap, so the converted JSON
        no longer extends what was streamed."""
        engine = _make_engine(_extender_config(structural=frozenset("= ")))
        assert _run_streaming_tool(engine, "f", ["a", "=h", "el", "l=", "o "]) == {
            "a": "hell=o"
        }

    @pytest.mark.parametrize(
        "overrides",
        [
            {"arg_converter": None},
            {"stream_arg_deltas": False},
        ],
    )
    def test_extender_requires_streaming_conversion(self, overrides):
        with pytest.raises(ValueError, match="arg_value_extender"):
            dataclasses.replace(_extender_config(), **overrides)


# ── TestSafeArgPrefix ────────────────────────────────────────────


class TestSafeArgPrefix:
    """Unit tests for ParserEngine._safe_arg_prefix."""

    @pytest.mark.parametrize(
        "json_str, expected",
        [
            ('{"a": 1}', '{"a": '),
            ('{"a": 1, "b": 2}', '{"a": 1, "b": '),
            ('{"a": "hello", "b": "world"}', '{"a": "hello", "b": "world'),
            ('{"obj": {"x": 1}, "b": 2}', '{"obj": {"x": 1}, "b": '),
            ('{"url": "http://x:80", "b": 1}', '{"url": "http://x:80", "b": '),
            ('{"a": 1', '{"a": '),
            ("{}", ""),
            ("{", ""),
            ("", ""),
            ('{"k":1}', '{"k":'),
            ('{"k": 1, "v":2}', '{"k": 1, "v":'),
            ('{"k":"value"}', '{"k":"value'),
            ('{"k":"unterminated', '{"k":"unterminated'),
            (r'{"k":"escaped \" quote"}', r'{"k":"escaped \" quote'),
        ],
    )
    def test_safe_arg_prefix(self, json_str, expected):
        assert ParserEngine._safe_arg_prefix(json_str)[0] == expected


# ── Coercion instability regression tests ────────────────────────


def _growing_kv_converter(raw_args: str, partial: bool) -> str:
    """Converter that produces growing bare values (no delimiter)."""
    params: dict[str, str] = {}
    for part in raw_args.split(" "):
        if "=" in part:
            k, v = part.split("=", 1)
            params[k] = v
    return json.dumps(params, ensure_ascii=False)


class TestCoercionInstabilityRegression:
    """Regression tests for _fix_arg_types coercion instability.

    These tests exercise scenarios where a trailing value's coercion
    status changes between ticks (e.g. "4" coerces to int but "4e"
    does not).  Before the _safe_arg_prefix fix, these would violate
    the startswith prefix invariant and permanently drop deltas.
    """

    def test_coercion_flip_does_not_corrupt_stream(self):
        tool = _make_tool(
            "f",
            {
                "count": {"type": "integer"},
                "flag": {"type": "string"},
            },
        )
        engine = _make_engine(_converter_config(), tools=[tool])
        parsed = _run_streaming_tool(
            engine,
            "f",
            ["count=42 ", "flag=ok"],
        )
        assert parsed == {"count": 42, "flag": "ok"}
        assert isinstance(parsed["count"], int)

    def test_bool_partial_value_coercion_is_safe(self):
        """Boolean value building char by char must not break prefix."""
        tool = _make_tool(
            "f",
            {
                "name": {"type": "string"},
                "flag": {"type": "boolean"},
            },
        )
        cfg = _converter_config(_growing_kv_converter)
        engine = _make_engine(cfg, tools=[tool])
        parsed = _run_streaming_tool(
            engine,
            "f",
            ["name=hello ", "flag=t", "r", "u", "e"],
        )
        assert parsed == {"name": "hello", "flag": True}
        assert isinstance(parsed["flag"], bool)

    def test_int_partial_value_flip_is_safe(self):
        """Integer that becomes non-coercible must not break prefix.

        A dummy first arg is needed so the name emission consumes the
        first ARG_VALUE_CHUNK, ensuring _compute_arg_delta runs for the
        chunk where val="4" coerces to int 4.  On the next chunk val
        grows to "4e" which is NOT a valid int, flipping the coercion.
        """
        tool = _make_tool(
            "f",
            {
                "dummy": {"type": "string"},
                "val": {"type": "integer"},
                "extra": {"type": "string"},
            },
        )
        cfg = _converter_config(_growing_kv_converter)
        engine = _make_engine(cfg, tools=[tool])
        parsed = _run_streaming_tool(
            engine,
            "f",
            ["dummy=x ", "val=4", "e ", "extra=ok"],
        )
        assert parsed["dummy"] == "x"
        assert parsed["val"] == "4e"
        assert isinstance(parsed["val"], str)
        assert parsed["extra"] == "ok"


_DROP_VOCAB: dict[str, int] = {
    **_VOCAB,
    "<bos>": 204,
    "<eos>": 205,
}


class TestDropSpecialTokens:
    """Special token dropping via the __DROP__ terminal mechanism."""

    def test_drops_special_token_by_id_from_content(self):
        """A special token (not a configured terminal) is dropped when
        it arrives as its actual token ID."""
        config = ParserEngineConfig(
            name="drop_content_test",
            terminals={},
            token_id_terminals={},
            transitions={},
            initial_state=ParserState.CONTENT,
            content_events={ParserState.CONTENT: EventType.TEXT_CHUNK},
        )
        engine = _make_engine(
            config=config,
            vocab=_DROP_VOCAB,
            special_tokens=list(_DROP_VOCAB.keys()),
        )
        engine._engine.reset()
        events = engine._engine.feed("hello<bos>world", [72, 204, 73])
        delta = engine._events_to_delta(events)
        assert delta is not None
        assert delta.content is not None
        assert "<bos>" not in delta.content
        assert delta.content == "helloworld"

    def test_drops_special_token_by_id_from_reasoning(self):
        engine = _make_engine(
            vocab=_DROP_VOCAB,
            special_tokens=list(_DROP_VOCAB.keys()),
        )
        engine._engine.reset()
        events = engine._engine.feed("thinking<eos>more", [72, 205, 73])
        delta = engine._events_to_delta(events)
        assert delta is not None
        assert delta.reasoning is not None
        assert "<eos>" not in delta.reasoning
        assert delta.reasoning == "thinkingmore"

    def test_drops_via_text_fallback_when_no_token_ids(self):
        """When no token IDs are provided, text-based lexer catches
        drop tokens as a fallback."""
        engine = _make_engine(
            vocab=_DROP_VOCAB,
            special_tokens=list(_DROP_VOCAB.keys()),
        )
        engine._engine.reset()
        events = engine._engine.feed("hello<bos>world", [])
        delta = engine._events_to_delta(events)
        assert delta is not None
        assert delta.reasoning is not None
        assert "<bos>" not in delta.reasoning

    def test_regular_tokens_spelling_special_survive(self):
        """Regular tokens that spell out a drop-token string survive
        when token IDs prove they are not the special token."""
        vocab = {**_DROP_VOCAB, "h": 72, "<": 73, "bos": 74, ">": 75, "w": 76}
        engine = _make_engine(
            vocab=vocab,
            special_tokens=list(_DROP_VOCAB.keys()),
        )
        engine._engine.reset()
        # Feed regular token IDs (73, 74, 75) that spell <bos>,
        # not the special token ID 204.
        events = engine._engine.feed("h<bos>w", [72, 73, 74, 75, 76])
        delta = engine._events_to_delta(events)
        assert delta is not None
        assert delta.reasoning is not None
        assert "<bos>" in delta.reasoning

    def test_configured_terminal_not_treated_as_drop(self):
        """Tokens already in config.terminals (like <think>) are handled
        by the state machine, not the drop mechanism."""
        engine = _make_engine(
            vocab=_DROP_VOCAB,
            special_tokens=list(_DROP_VOCAB.keys()),
        )
        # Start from CONTENT so <think> triggers REASONING_START
        engine._engine.reset(initial_state=ParserState.CONTENT)
        events = engine._engine.feed("<think>", [200])
        has_reasoning_start = any(e.type == EventType.REASONING_START for e in events)
        assert has_reasoning_start

    def test_tool_name_not_affected_by_drops(self):
        engine = _make_engine(
            vocab=_DROP_VOCAB,
            special_tokens=list(_DROP_VOCAB.keys()),
        )
        engine._engine.reset()
        events = [
            SemanticEvent(EventType.TOOL_CALL_START, tool_index=0),
            SemanticEvent(EventType.TOOL_NAME, "get_weather", tool_index=0),
            SemanticEvent(EventType.ARG_VALUE_CHUNK, '{"city": "NYC"}', tool_index=0),
            SemanticEvent(EventType.TOOL_CALL_END, tool_index=0),
        ]
        delta = engine._events_to_delta(events)
        assert delta is not None
        assert delta.tool_calls is not None
        names = [
            tc.function.name
            for tc in delta.tool_calls
            if tc.function and tc.function.name
        ]
        assert "get_weather" in names

    def test_adjacent_drop_tokens_by_id(self):
        engine = _make_engine(
            vocab=_DROP_VOCAB,
            special_tokens=list(_DROP_VOCAB.keys()),
        )
        engine._engine.reset()
        events = engine._engine.feed("<bos><eos>", [204, 205])
        delta = engine._events_to_delta(events)
        assert delta is None

    def test_no_special_tokens_means_no_drops(self):
        """Engine with no special tokens passes all text through."""
        engine = _make_engine(special_tokens=[])
        engine._engine.reset()
        events = engine._engine.feed("hello<bos>world", [])
        delta = engine._events_to_delta(events)
        assert delta is not None
        assert delta.reasoning is not None
        assert "<bos>" in delta.reasoning

    def test_drops_applied_with_skip_tool_parsing(self):
        """Drop tokens are always dropped, even with skip_tool_parsing.
        DROP_TERMINALs have no transitions by construction, so no parser
        pass can use them."""
        for initial_state in (ParserState.REASONING, ParserState.CONTENT):
            engine = _make_engine(
                vocab=_DROP_VOCAB,
                special_tokens=list(_DROP_VOCAB.keys()),
            )
            engine._engine.skip_tool_parsing = True
            engine._engine.reset(initial_state=initial_state)
            events = engine._engine.feed("hello<bos>world", [72, 204, 73])
            delta = engine._events_to_delta(events)
            assert delta is not None
            output = (delta.reasoning or "") + (delta.content or "")
            assert "<bos>" not in output, f"<bos> leaked in state {initial_state}"

    def test_transitions_unaffected_by_drop_in_reasoning_with_skip_tool_parsing(self):
        """With skip_tool_parsing in REASONING state, drop tokens are
        removed but configured terminals still fire their transitions."""
        engine = _make_engine(
            vocab=_DROP_VOCAB,
            special_tokens=list(_DROP_VOCAB.keys()),
        )
        engine._engine.skip_tool_parsing = True
        engine._engine.reset()
        events = engine._engine.feed("thought<bos></think>answer", [72, 204, 201, 73])
        types = [e.type for e in events]
        assert EventType.REASONING_CHUNK in types
        assert EventType.REASONING_END in types
        assert EventType.TEXT_CHUNK in types
        reasoning_text = "".join(
            e.value for e in events if e.type == EventType.REASONING_CHUNK
        )
        assert "<bos>" not in reasoning_text

    def test_drops_in_tool_args_state(self):
        """Drop tokens in TOOL_ARGS state are silently discarded."""
        vocab = {**_DROP_VOCAB, '{"a":1}': 300}
        engine = _make_engine(
            vocab=vocab,
            special_tokens=list(_DROP_VOCAB.keys()),
        )
        engine._engine.reset(initial_state=ParserState.CONTENT)
        events = engine._engine.feed(
            '<tool_call>{"a":1}<bos></tool_call>',
            [202, 300, 204, 203],
        )
        arg_chunks = [e.value for e in events if e.type == EventType.ARG_VALUE_CHUNK]
        combined = "".join(arg_chunks)
        assert "<bos>" not in combined
        assert '{"a":1}' in combined

    def test_mixed_configured_and_drop_terminals(self):
        """Configured terminals trigger transitions while drop terminals
        are silently removed in the same stream."""
        engine = _make_engine(
            vocab=_DROP_VOCAB,
            special_tokens=list(_DROP_VOCAB.keys()),
        )
        engine._engine.reset()
        events = engine._engine.feed("thought<bos></think>answer", [72, 204, 201, 73])
        types = [e.type for e in events]
        assert EventType.REASONING_CHUNK in types
        assert EventType.REASONING_END in types
        assert EventType.TEXT_CHUNK in types
        reasoning_text = "".join(
            e.value for e in events if e.type == EventType.REASONING_CHUNK
        )
        assert "<bos>" not in reasoning_text


# ── TestTruncatedToolOpenerStreamParity ──────────────────────────────


class TestTruncatedToolOpenerStreamParity:
    """Regression tests for #47137: when generation terminates inside a
    `<tool_call>` opener that has not been promoted to a tool call
    (via `max_tokens` or a `stop` string), the non-streaming path
    must drop the incomplete markup, matching the streaming path."""

    _QWEN3_VOCAB = {
        "<tool_call>": 100,
        "</tool_call>": 101,
    }

    def _make_parser(self):
        from vllm.parser.parser_manager import ParserManager

        parser_cls = ParserManager.get_parser(
            tool_parser_name="qwen3_coder",
            enable_auto_tools=True,
        )
        assert parser_cls is not None
        tokenizer = make_mock_tokenizer(self._QWEN3_VOCAB)
        return parser_cls(tokenizer, [])

    def _stream_content(self, request, chunks: list[str]) -> str:
        parser = self._make_parser()
        content = ""
        for i, chunk in enumerate(chunks):
            delta_token_ids = [
                tid for text, tid in self._QWEN3_VOCAB.items() if text in chunk
            ]
            delta = parser.parse_delta(
                chunk,
                delta_token_ids,
                request,
                prompt_token_ids=[1],
                finished=(i == len(chunks) - 1),
            )
            if delta and delta.content:
                content += delta.content
        return content

    @pytest.mark.parametrize(
        "chunks",
        [
            ["<tool_call>"],
            ["<tool_call>", "\n"],
            ["<tool_call>", "\n", "<"],
            ["<tool_call>", "\n", "<function"],
        ],
    )
    def test_truncated_opener_dropped_in_both_paths(self, mock_request, chunks):
        """A cutoff inside the opener yields no content and no tool calls
        in both the non-streaming and streaming paths."""
        text = "".join(chunks)

        _, content, tool_calls = self._make_parser().parse(
            text, mock_request, enable_auto_tools=True
        )
        streamed = self._stream_content(mock_request, chunks)

        assert not tool_calls
        assert (content or "") == streamed == ""

    def test_content_before_truncated_opener_preserved(self, mock_request):
        """Only the incomplete markup is dropped; content generated before
        the opener is returned identically by both paths."""
        chunks = ["Checking the weather. ", "<tool_call>", "\n", "<function"]
        text = "".join(chunks)

        _, content, tool_calls = self._make_parser().parse(
            text, mock_request, enable_auto_tools=True
        )
        streamed = self._stream_content(mock_request, chunks)

        assert not tool_calls
        assert content == streamed == "Checking the weather. "

    def test_content_around_unpromoted_tool_block_stays_ordered(self, mock_request):
        """Text surrounding a complete-but-unparsable tool block keeps its
        original order in the non-streaming path, matching streaming."""
        chunks = ["A ", "<tool_call>", "garbage", "</tool_call>", " B"]
        text = "".join(chunks)

        _, content, tool_calls = self._make_parser().parse(
            text, mock_request, enable_auto_tools=True
        )
        streamed = self._stream_content(mock_request, chunks)

        assert not tool_calls
        assert content == streamed == "A  B"

    def test_complete_tool_call_still_promoted(self, mock_request):
        """Sanity check: a complete tool call still parses in the
        non-streaming path after the truncation fix."""
        text = (
            "<tool_call>\n"
            "<function=get_weather>\n"
            "<parameter=city>Tokyo</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        _, content, tool_calls = self._make_parser().parse(
            text, mock_request, enable_auto_tools=True
        )
        assert tool_calls is not None and len(tool_calls) == 1
        assert tool_calls[0].name == "get_weather"
        assert not content


class TestThinkMarkupWithoutReasoningParser:
    """With no reasoning parser configured, reasoning markup is plain
    content: engine-backed tool parsers must return it verbatim in both
    the non-streaming and streaming paths, not consume the markers or
    reclassify the block as reasoning and drop it."""

    _VOCAB = {
        "<think>": 90,
        "</think>": 91,
        "<tool_call>": 100,
        "</tool_call>": 101,
    }

    # Two distinct failure modes are covered: qwen3_coder consumed a
    # stray </think> marker in CONTENT state (unbalanced markup),
    # deepseek_v4 re-entered REASONING on <think> and dropped the block
    # from non-streaming content entirely.
    _PARSERS = ["qwen3_coder", "deepseek_v4"]

    def _make_parser(self, tool_parser_name):
        from vllm.parser.parser_manager import ParserManager

        parser_cls = ParserManager.get_parser(
            tool_parser_name=tool_parser_name,
            enable_auto_tools=True,
        )
        assert parser_cls is not None
        tokenizer = make_mock_tokenizer(self._VOCAB)
        return parser_cls(tokenizer, [])

    def _stream(self, tool_parser_name, request, chunks):
        parser = self._make_parser(tool_parser_name)
        content, reasoning = "", ""
        for i, chunk in enumerate(chunks):
            delta_token_ids = [
                tid for text, tid in self._VOCAB.items() if text in chunk
            ]
            delta = parser.parse_delta(
                chunk,
                delta_token_ids,
                request,
                prompt_token_ids=[1],
                finished=(i == len(chunks) - 1),
            )
            if delta and delta.content:
                content += delta.content
            if delta and delta.reasoning:
                reasoning += delta.reasoning
        return content, reasoning

    @pytest.mark.parametrize("tool_parser_name", _PARSERS)
    def test_think_block_passes_through_both_paths(
        self, mock_request, tool_parser_name
    ):
        chunks = ["<think>", "reasoning here", "</think>", "the answer"]
        text = "".join(chunks)

        reasoning, content, tool_calls = self._make_parser(tool_parser_name).parse(
            text, mock_request, enable_auto_tools=True
        )
        streamed_content, streamed_reasoning = self._stream(
            tool_parser_name, mock_request, chunks
        )

        assert not tool_calls
        assert reasoning is None
        assert streamed_reasoning == ""
        assert content == streamed_content == text

    def test_think_block_preserved_alongside_tool_call(self, mock_request):
        """The tools-called branch also returns the tool parser's content;
        a think block preceding a promoted tool call must survive in it."""
        think = "<think>plan</think>"
        text = think + (
            "<tool_call>\n"
            "<function=get_weather>\n"
            "<parameter=city>Tokyo</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        _, content, tool_calls = self._make_parser("qwen3_coder").parse(
            text, mock_request, enable_auto_tools=True
        )
        assert tool_calls is not None and len(tool_calls) == 1
        assert tool_calls[0].name == "get_weather"
        assert content == think
