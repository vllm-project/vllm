# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reasoning-boundary tests for the GLM-4.7 parser.

GLM can transition straight from reasoning into a tool call without ever
emitting `</think>`, so `<tool_call>` is an implicit reasoning
terminator. These cover that path plus the multi-turn prompts where an
earlier turn's markers must not be read as the current turn's state. The
streaming tests check that long tool arguments stream the same JSON as a
non-streaming parse, without converting the whole argument on every delta.
"""

import dataclasses

import pytest

from tests.parser.engine.conftest import make_mock_tokenizer
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionToolsParam,
)
from vllm.parser import glm47_moe
from vllm.parser.engine.events import EventType
from vllm.parser.glm47_moe import (
    THINK_END,
    THINK_START,
    TOOL_CALL_END,
    TOOL_CALL_START,
    Glm47MoeParser,
    _glm47_arg_value_extender,
    glm47_moe_config,
)

THINK_S, THINK_E = 1000, 1001
TOOL_S, TOOL_E = 1002, 1003
ASSISTANT, OBSERVATION, USER = 1004, 1005, 1006
TEXT = 42  # stand-in for an ordinary reasoning/content token

VOCAB = {
    THINK_START: THINK_S,
    THINK_END: THINK_E,
    TOOL_CALL_START: TOOL_S,
    TOOL_CALL_END: TOOL_E,
    "<|assistant|>": ASSISTANT,
    "<|observation|>": OBSERVATION,
    "<|user|>": USER,
}


@pytest.fixture
def parser():
    return Glm47MoeParser(make_mock_tokenizer(VOCAB))


@pytest.fixture
def no_thinking_parser():
    return Glm47MoeParser(
        make_mock_tokenizer(VOCAB),
        chat_template_kwargs={"thinking": False},
    )


class TestIsReasoningEnd:
    def test_open_reasoning(self, parser):
        assert not parser.is_reasoning_end([THINK_S, TEXT])

    def test_think_end(self, parser):
        assert parser.is_reasoning_end([THINK_S, TEXT, THINK_E, TEXT])

    def test_tool_call_without_think_end(self, parser):
        """Reasoning -> tool call with no `</think>` still ends reasoning."""
        assert parser.is_reasoning_end([THINK_S, TEXT, TOOL_S, TEXT])

    def test_previous_turn_tool_call_ignored(self, parser):
        """A finished tool call from an earlier turn says nothing about the
        turn currently being generated."""
        prompt = [THINK_S, TEXT, TOOL_S, TEXT, TOOL_E, OBSERVATION, TEXT, ASSISTANT]
        assert not parser.is_reasoning_end(prompt)

    def test_previous_turn_think_end_ignored(self, parser):
        prompt = [THINK_S, TEXT, THINK_E, TEXT, USER, TEXT, ASSISTANT]
        assert not parser.is_reasoning_end(prompt)

    def test_empty_input(self, parser):
        assert not parser.is_reasoning_end([])

    def test_thinking_disabled(self, no_thinking_parser):
        assert no_thinking_parser.is_reasoning_end([THINK_S, TEXT])


class TestExtractContentIds:
    def test_think_end_wins_over_later_tool_call(self, parser):
        """Content between `</think>` and a tool call must survive."""
        ids = [THINK_S, TEXT, THINK_E, 20, 21, TOOL_S, 30, TOOL_E]
        assert parser.extract_content_ids(ids) == [20, 21, TOOL_S, 30, TOOL_E]

    def test_every_tool_call_after_think_end_kept(self, parser):
        ids = [THINK_E, 20, TOOL_S, 30, TOOL_E, 21, TOOL_S, 31, TOOL_E]
        assert parser.extract_content_ids(ids) == ids[1:]

    def test_falls_back_to_tool_call(self, parser):
        """Without `</think>`, content starts at the opener itself so the
        tool parser still receives a well-formed call."""
        ids = [THINK_S, TEXT, TOOL_S, 30, TOOL_E]
        assert parser.extract_content_ids(ids) == [TOOL_S, 30, TOOL_E]

    def test_falls_back_to_first_tool_call_of_turn(self, parser):
        ids = [THINK_S, TEXT, TOOL_S, 30, TOOL_E, TOOL_S, 31, TOOL_E]
        assert parser.extract_content_ids(ids) == ids[2:]

    def test_previous_turn_tool_call_ignored(self, parser):
        ids = [TOOL_S, 30, TOOL_E, OBSERVATION, TEXT, ASSISTANT, THINK_S, TEXT]
        assert parser.extract_content_ids(ids) == ids

    def test_no_markers_returns_input_ids(self, parser):
        assert parser.extract_content_ids([20, 21]) == [20, 21]

    def test_thinking_disabled(self, no_thinking_parser):
        ids = [THINK_S, TEXT, TOOL_S]
        assert no_thinking_parser.extract_content_ids(ids) == ids


WRITE_TOOL = ChatCompletionToolsParam(
    type="function",
    function={
        "name": "Write",
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string"},
                "line_count": {"type": "integer"},
                "content": {"type": "string"},
            },
        },
    },
)
CALL_HEAD = (
    f"{THINK_END}{TOOL_CALL_START}Write\n"
    "<arg_key>file_path</arg_key><arg_value>/repo/app.py</arg_value>\n"
    "<arg_key>line_count</arg_key><arg_value>120</arg_value>\n"
    "<arg_key>content</arg_key><arg_value>"
)
CALL_TAIL = f"</arg_value>\n{TOOL_CALL_END}"
# Escapes, non-ASCII, and tag-like text that must stay inside the value.
CONTENT_LINE = 'if a < b > c: print("x\\y")  # </div> </arg_ <arg_key>\t\u00e9\n'
# A model stuck in a loop repeats closed argument pairs inside one call.
LOOP_HEAD = (
    f"{THINK_END}{TOOL_CALL_START}Write\n"
    "<arg_key>file_path</arg_key><arg_value>/repo/app.py</arg_value>\n"
)
LOOP_PAIRS = (
    "<arg_key>content</arg_key><arg_value>a > b</arg_value>\n"
    "<arg_key>line_count</arg_key><arg_value>1</arg_value>\n"
)


def _pieces(text: str, size: int) -> list[str]:
    return [text[i : i + size] for i in range(0, len(text), size)]


def _stream_arguments(parser, request, chunks: list[str]) -> str:
    args = []
    for i, chunk in enumerate(chunks):
        delta = parser.parse_delta(chunk, [], request, finished=i == len(chunks) - 1)
        for tool_call in (delta and delta.tool_calls) or []:
            if tool_call.function and tool_call.function.arguments:
                args.append(tool_call.function.arguments)
    return "".join(args)


class TestStreamedToolArguments:
    @pytest.mark.parametrize(
        "tools, line_count",
        [([], '"120"'), ([WRITE_TOOL], "120")],
        ids=["no_schema", "schema"],
    )
    def test_long_call_streams_non_streaming_arguments(
        self, mock_request, tools, line_count
    ):
        mock_request.tools = tools
        text = CALL_HEAD + CONTENT_LINE * 400 + CALL_TAIL

        streamed = _stream_arguments(
            Glm47MoeParser(make_mock_tokenizer(VOCAB)), mock_request, _pieces(text, 7)
        )
        result = Glm47MoeParser(make_mock_tokenizer(VOCAB)).extract_tool_calls(
            text, mock_request
        )

        assert streamed == result.tool_calls[0].function.arguments
        assert f'"line_count": {line_count},' in streamed

    def test_conversions_do_not_grow_with_argument_length(self, mock_request):
        """The open value streams without re-running the converter."""
        mock_request.tools = [WRITE_TOOL]

        def streaming_conversions(lines: int) -> int:
            calls = 0
            base = glm47_moe_config()
            base_converter = base.arg_converter
            assert base_converter is not None

            def counting_converter(raw_args: str, partial: bool) -> str:
                nonlocal calls
                if partial:
                    calls += 1
                return base_converter(raw_args, partial)

            parser = Glm47MoeParser(
                make_mock_tokenizer(VOCAB),
                parser_engine_config=dataclasses.replace(
                    base, arg_converter=counting_converter
                ),
            )
            chunks = [
                *_pieces(CALL_HEAD, 4),
                *_pieces(CONTENT_LINE * lines, 4),
                *_pieces(CALL_TAIL, 4),
            ]
            _stream_arguments(parser, mock_request, chunks)
            return calls

        assert streaming_conversions(lines=40) == streaming_conversions(lines=400)

    def test_replaced_value_conversions_do_not_grow(self, mock_request):
        """Once a repeated key's new value diverges from the streamed text,
        deltas that only extend it skip the converter."""
        mock_request.tools = [WRITE_TOOL]
        head = CALL_HEAD + "x</arg_value><arg_key>content</arg_key><arg_value>"

        def streaming_conversions(lines: int) -> int:
            calls = 0
            base = glm47_moe_config()
            base_converter = base.arg_converter
            assert base_converter is not None

            def counting_converter(raw_args: str, partial: bool) -> str:
                nonlocal calls
                if partial:
                    calls += 1
                return base_converter(raw_args, partial)

            parser = Glm47MoeParser(
                make_mock_tokenizer(VOCAB),
                parser_engine_config=dataclasses.replace(
                    base, arg_converter=counting_converter
                ),
            )
            chunks = [
                *_pieces(head, 4),
                *_pieces(CONTENT_LINE * lines, 4),
                *_pieces(CALL_TAIL, 4),
            ]
            _stream_arguments(parser, mock_request, chunks)
            return calls

        assert streaming_conversions(lines=40) == streaming_conversions(lines=400)

    @pytest.mark.parametrize("size", [1, 7])
    def test_repeated_closed_args_stream_non_streaming_arguments(
        self, mock_request, size
    ):
        """Covers a duplicate open key and a second call sharing the first pair."""
        mock_request.tools = [WRITE_TOOL]
        text = (
            LOOP_HEAD
            + LOOP_PAIRS * 20
            + "<arg_key>content</arg_key><arg_value>a > b"
            + CALL_TAIL
            + LOOP_HEAD.removeprefix(THINK_END)
            + TOOL_CALL_END
        )

        streamed = _stream_arguments(
            Glm47MoeParser(make_mock_tokenizer(VOCAB)),
            mock_request,
            _pieces(text, size),
        )
        result = Glm47MoeParser(make_mock_tokenizer(VOCAB)).extract_tool_calls(
            text, mock_request
        )

        assert len(result.tool_calls) == 2
        assert streamed == "".join(c.function.arguments for c in result.tool_calls)

    def test_closed_pairs_are_parsed_once(self, mock_request, monkeypatch):
        """Streaming cost must not grow with the closed pairs already seen."""
        mock_request.tools = [WRITE_TOOL]
        closed_args = glm47_moe._closed_args
        matches = 0

        def counting_closed_args(*args):
            nonlocal matches
            for arg in closed_args(*args):
                matches += 1
                yield arg

        monkeypatch.setattr(glm47_moe, "_closed_args", counting_closed_args)
        text = LOOP_HEAD + LOOP_PAIRS * 200 + TOOL_CALL_END
        _stream_arguments(
            Glm47MoeParser(make_mock_tokenizer(VOCAB)), mock_request, _pieces(text, 4)
        )

        assert matches == len(list(closed_args(text, 0)))

    def test_single_pass_converts_each_call_once(self, mock_request):
        """A non-streaming parse must not convert the arguments per chunk."""
        mock_request.tools = [WRITE_TOOL]
        parser = Glm47MoeParser(make_mock_tokenizer(VOCAB))
        converter = parser._arg_converter
        assert converter is not None
        conversions = 0

        def counting_converter(*args):
            nonlocal conversions
            conversions += 1
            return converter(*args)

        parser._arg_converter = counting_converter
        text = LOOP_HEAD + LOOP_PAIRS * 200 + TOOL_CALL_END
        _, _, tool_calls = parser.parse(text, mock_request, enable_auto_tools=True)

        assert tool_calls is not None and len(tool_calls) == 1
        assert conversions == 1

    def test_value_extender_stops_at_split_value_end(self):
        extend = _glm47_arg_value_extender("<arg_key>k</arg_key><arg_value>x")
        assert extend is not None
        assert [extend(d) for d in ['a"\n', "</arg_", "value>"]] == [
            'a\\"\\n',
            "</arg_",
            None,
        ]

    @pytest.mark.parametrize(
        "raw_args",
        [
            "<arg_key>k</arg_key><arg_value>x</arg_value>",
            (
                "<arg_key>k</arg_key><arg_value>1</arg_value>"
                "<arg_key>j</arg_key><arg_value>2</arg_value>"
                "<arg_key>k</arg_key><arg_value>3"
            ),
        ],
        ids=["closed_value", "repeated_key_not_last"],
    )
    def test_no_value_extender_unless_open_value_is_last(self, raw_args):
        assert _glm47_arg_value_extender(raw_args) is None


class TestMarkerInsideCodeIsQuotation:
    """GLM emits its call marker as one ordinary-vocab token even inside a
    code fence or span quoting the wire format; only prose positions are
    calls."""

    def _call(self, name="bash", key="command", value="true"):
        lt, gt = chr(60), chr(62)
        return (
            TOOL_CALL_START
            + name
            + "\n"
            + f"{lt}arg_key{gt}{key}{lt}/arg_key{gt}"
            + f"{lt}arg_value{gt}{value}{lt}/arg_value{gt}"
            + TOOL_CALL_END
        )

    def test_marker_inside_fenced_block_is_content(self, parser, mock_request):
        text = (
            THINK_END
            + "Here it is:\n\n```text\n=== TRAP ===\nLine 1: the marker:\n"
            + self._call()
            + "\n=== END ===\n```\n"
        )
        result = parser.extract_tool_calls(text, mock_request)
        content = result.content or ""

        assert result.tool_calls == []
        assert "Line 1: the marker:" in content
        assert "bash" in content

    def test_streaming_fenced_quotation_emits_no_call(self, mock_request):
        parser = Glm47MoeParser(make_mock_tokenizer(VOCAB))
        text = THINK_END + "Here:\n```text\n" + self._call() + "\n```\n"

        assert _stream_arguments(parser, mock_request, _pieces(text, 7)) == ""

    def test_marker_after_unmatched_backtick_is_content(self, parser, mock_request):
        text = THINK_END + "the agent wrote: `" + self._call() + "\n"
        result = parser.extract_tool_calls(text, mock_request)

        assert result.tool_calls == []
        assert "bash" in (result.content or "")

    def test_call_after_prose_still_parses(self, parser, mock_request):
        text = THINK_END + "I'll check that now.\n" + self._call()
        result = parser.extract_tool_calls(text, mock_request)

        assert len(result.tool_calls) == 1
        assert result.tool_calls[0].function.name == "bash"

    def test_call_at_response_start_still_parses(self, parser, mock_request):
        result = parser.extract_tool_calls(THINK_END + self._call(), mock_request)

        assert len(result.tool_calls) == 1

    def test_call_after_balanced_inline_code_parses(self, parser, mock_request):
        text = THINK_END + "Run `od -c` and then:\n" + self._call()
        result = parser.extract_tool_calls(text, mock_request)

        assert len(result.tool_calls) == 1


class TestQuotedThinkMarkerIsContent:
    """The think delimiters are structural only at the response start: the
    reply opens inside reasoning and a THINK_END there closes it. A quoted
    delimiter later in the reply is content, not a state change — the parser
    used to re-enter reasoning at a quoted opener and truncate the visible
    reply."""

    def test_quoted_think_start_mid_content_stays_content(self, parser, mock_request):
        text = THINK_END + "the reply quoted " + THINK_START + " and kept going"
        reasoning, content = parser.extract_reasoning(text, mock_request)

        assert reasoning is None
        assert content == "the reply quoted " + THINK_START + " and kept going"

    def test_quoted_think_end_mid_content_stays_content(self, parser, mock_request):
        text = THINK_END + "the reply quoted " + THINK_END + " and kept going"
        reasoning, content = parser.extract_reasoning(text, mock_request)

        assert reasoning is None
        assert content == "the reply quoted " + THINK_END + " and kept going"

    def test_envelope_still_splits_reasoning_from_content(self, parser, mock_request):
        text = THINK_START + "plan" + THINK_END + "answer"
        reasoning, content = parser.extract_reasoning(text, mock_request)

        assert reasoning == "plan"
        assert content == "answer"

    def test_streaming_quoted_marker_is_literal_content(self, mock_request):
        parser = Glm47MoeParser(make_mock_tokenizer(VOCAB))
        chunks = _pieces(THINK_END + "quoted " + THINK_START + " again", 5)
        content = ""
        for i, chunk in enumerate(chunks):
            delta = parser.parse_delta(
                chunk, [], mock_request, finished=i == len(chunks) - 1
            )
            content += (delta and delta.content) or ""

        assert THINK_START in content
        assert content.endswith("again")

    def test_quoted_start_does_not_reopen_the_reasoning_gate(self, parser):
        # The structured-output gate must agree with extraction: once the
        # envelope's THINK_END has landed, a quoted THINK_START in content is
        # not a new reasoning block.
        ids = [ASSISTANT, TEXT, THINK_E, TEXT, THINK_S, TEXT]
        assert parser.is_reasoning_end(ids) is True

    def test_open_envelope_in_prompt_keeps_the_gate_open(self, parser):
        # A prompt that starts this turn's reasoning (prefilled opener after
        # the assistant boundary) is not "reasoning ended" from an earlier
        # turn's THINK_END.
        assert parser.is_reasoning_end([ASSISTANT, THINK_S, TEXT]) is False


class TestToolStartLookaheadInPlainProse:
    """Prose-position complement to `tool_start_requires_prose`. A real
    call surfaces a structural marker before its close; the close-
    only empty pattern cancels (real or quoted)."""

    def _call(self, name="bash", key="command", value="true"):
        lt, gt = chr(60), chr(62)
        return (
            TOOL_CALL_START
            + name
            + "\n"
            + f"{lt}arg_key{gt}{key}{lt}/arg_key{gt}"
            + f"{lt}arg_value{gt}{value}{lt}/arg_value{gt}"
            + TOOL_CALL_END
        )

    def test_empty_call_pattern_in_prose_is_literal(self, parser, mock_request):
        # Empty `<tool_call>name</tool_call>` mid-prose: the opener is
        # held, the close cancels, the markdown-free quote stays prose.
        text = (
            THINK_END
            + "for instance the literal markup is: "
            + TOOL_CALL_START
            + "hello"
            + TOOL_CALL_END
            + " and that's the whole example"
        )
        result = parser.extract_tool_calls(text, mock_request)

        assert result.tool_calls == []
        assert TOOL_CALL_START in (result.content or "")
        assert "</tool_call>" in (result.content or "")
        assert "hello" in (result.content or "")

    def test_empty_call_pattern_at_response_start_is_literal(
        self, parser, mock_request
    ):
        # Same shape, at the start of the content reply.
        text = (
            THINK_END
            + TOOL_CALL_START
            + "hello"
            + TOOL_CALL_END
            + " — note the opener holds even with no preceding prose"
        )
        result = parser.extract_tool_calls(text, mock_request)

        assert result.tool_calls == []
        assert (result.content or "").startswith(TOOL_CALL_START)

    def test_full_quote_with_args_still_passes_through(self, parser, mock_request):
        # DOCUMENTED LIMITATION: a full-quote `<tool_call>name<arg_key>...
        # </tool_call>` is byte-identical to a real call, so no parser-side
        # discriminator exists; closing the hazard needs a wire-shape
        # that distinguishes invocation from quotation. This test pins
        # the parser-side bias: the quoted call reaches the event stream.
        text = THINK_END + "describe the wire format: " + self._call() + " and more"
        events_stream = []
        chunks = _pieces(text, 5)
        for i, chunk in enumerate(chunks):
            delta = parser.parse_delta(
                chunk, [], mock_request, finished=(i == len(chunks) - 1)
            )
            for tc in (delta and delta.tool_calls) or []:
                if tc.function and tc.function.arguments:
                    events_stream.append(tc.function.arguments)

        # The engine emits arg deltas for the quoted call. The visible
        # API result is filtered downstream by validate_tool_names
        # ("bash" is absent from the request's tool list); this
        # assertion pins the engine-level event stream, which still
        # carries the phantom call.
        assert len(events_stream) >= 1

    def test_real_call_after_prose_still_parses(self, parser, mock_request):
        text = THINK_END + "I'll check that now.\n" + self._call()
        result = parser.extract_tool_calls(text, mock_request)

        assert len(result.tool_calls) == 1
        assert result.tool_calls[0].function.name == "bash"

    def test_real_call_at_response_start_still_parses(self, parser, mock_request):
        result = parser.extract_tool_calls(THINK_END + self._call(), mock_request)

        assert len(result.tool_calls) == 1
        assert result.tool_calls[0].function.name == "bash"

    def test_real_call_after_balanced_inline_code_parses(self, parser, mock_request):
        text = THINK_END + "Run `od -c` and then:\n" + self._call()
        result = parser.extract_tool_calls(text, mock_request)

        assert len(result.tool_calls) == 1

    def test_quoted_name_only_close_cancels(self, parser, mock_request):
        # The hard case — `<tool_call>name</tool_call>` is byte-identical
        # to a real empty call and to a quoted example. The lookahead
        # trades the (rare) empty-call form away to catch the quote.
        # Empty real calls cancel by design; the dropped call has no args
        # to misroute, and validate_tool_names would have refused it
        # against the request's tool list anyway.
        text = THINK_END + "for instance: " + TOOL_CALL_START + "hello" + TOOL_CALL_END
        result = parser.extract_tool_calls(text, mock_request)

        assert result.tool_calls == []
        assert (result.content or "").endswith("</tool_call>")

    def test_pending_open_resets_on_stream_finish(self, mock_request):
        # A bare opener with nothing after it: nothing structural arrived,
        # the buffer held it, finish() cancels.
        parser = Glm47MoeParser(make_mock_tokenizer(VOCAB))
        delta = parser.parse_delta(
            THINK_END + "before " + TOOL_CALL_START,
            [],
            mock_request,
            finished=True,
        )
        assert delta is not None
        assert (delta.content or "").endswith(TOOL_CALL_START)

    def test_lookahead_disabled_preserves_old_behavior(self, mock_request):
        # Without the flag the prose-position case parses as a real call
        # (validate_tool_names drops it because "bash" is not a registered
        # tool here, but the events stream still emits TOOL_CALL_START).
        from dataclasses import replace

        from vllm.parser.glm47_moe import glm47_moe_config

        parser = Glm47MoeParser(
            make_mock_tokenizer(VOCAB),
            parser_engine_config=replace(
                glm47_moe_config(),
                tool_start_lookahead=False,
            ),
        )
        text = THINK_END + "describe the wire format: " + self._call() + " and more"
        events_log = []
        for i, chunk in enumerate(_pieces(text, 5)):
            delta = parser.parse_delta(
                chunk, [], mock_request, finished=i == len(_pieces(text, 5)) - 1
            )
            if delta and delta.tool_calls:
                events_log.extend(delta.tool_calls)
        # Flag off → old behaviour: an event was emitted for the tool,
        # even though the name is unknown and the call gets dropped by
        # validate_tool_names downstream.
        assert len(events_log) >= 1

    def test_budget_exhaustion_cancels_long_prose_hold(self, mock_request):
        # The lookahead budget (_TOOL_START_LOOKAHEAD_CONTENT_LIMIT)
        # bounds how long the engine holds an opener with no structural
        # terminal in sight: past the limit the hold cancels and the
        # buffered prose re-emits as text. Feeds one char per delta so
        # the budget is the binding constraint, not chunk size.
        from dataclasses import replace

        from vllm.parser.engine.streaming_parser_engine import StreamingParserEngine
        from vllm.parser.glm47_moe import glm47_moe_config

        config = replace(glm47_moe_config(), tool_start_lookahead=True)
        engine = StreamingParserEngine(config, make_mock_tokenizer(VOCAB))
        limit = StreamingParserEngine._TOOL_START_LOOKAHEAD_CONTENT_LIMIT
        assert limit > 1

        events = engine.feed(THINK_END, [])
        assert [e.type for e in events] == [EventType.REASONING_END]
        events = engine.feed(TOOL_CALL_START, [])
        assert events == []
        assert engine._pending_open_transition is not None

        for _ in range(limit):
            events = engine.feed("x", [])
            assert engine._pending_open_transition is not None
            assert events == []

        # One past the budget: the hold cancels; opener + buffered
        # prose re-emit as text.
        events = engine.feed("y", [])
        assert engine._pending_open_transition is None
        values = "".join(e.value for e in events if e.type == EventType.TEXT_CHUNK)
        assert TOOL_CALL_START in values
        assert values.endswith("y")

    def test_lookahead_without_requires_prose_still_excludes_code_positions(
        self, mock_request
    ):
        # The two flags are independent: with requires_prose off, the
        # markdown-code literal treatment does not fire, but the hold
        # gate must still exclude code positions — which only works if
        # the md context is tracked whenever EITHER flag is set. Pins
        # the tracking gate to `requires_prose or lookahead`.
        from dataclasses import replace

        from vllm.parser.glm47_moe import glm47_moe_config

        parser = Glm47MoeParser(
            make_mock_tokenizer(VOCAB),
            parser_engine_config=replace(
                glm47_moe_config(),
                tool_start_requires_prose=False,
                tool_start_lookahead=True,
            ),
        )
        # Opener inside a fenced block: not a prose position, so the
        # hold must not arm — the call parses through as before.
        text = THINK_END + "Here:\n```text\n" + self._call() + "\n```\n"
        result = parser.extract_tool_calls(text, mock_request)

        assert len(result.tool_calls) == 1
        assert result.tool_calls[0].function.name == "bash"
