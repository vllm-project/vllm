# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import random
from types import SimpleNamespace

import pytest
from openai.types.responses import (
    CustomTool,
    NamespaceTool,
    ResponseCustomToolCall,
    ResponseFunctionWebSearch,
    ResponseStreamEvent,
    ResponseToolSearchCall,
    ToolSearchTool,
)
from openai.types.responses.response_output_text import Logprob
from openai_harmony import Message, Role
from pydantic import TypeAdapter

from vllm.entrypoints.generate.base.protocol import (
    DeltaFunctionCall,
    DeltaMessage,
    DeltaToolCall,
)
from vllm.entrypoints.openai.responses import utils as responses_utils
from vllm.entrypoints.openai.responses.streaming_events import (
    SimpleStreamingEventProcessor,
    StreamingState,
    _StateType,
    emit_browser_tool_events,
    emit_reasoning_delta_events,
    emit_reasoning_done_events,
    split_delta,
)
from vllm.entrypoints.openai.responses.utils import (
    decode_custom_tool_input,
    decode_custom_tool_input_prefix,
)


def test_browser_find_uses_responses_action_type():
    """Both streaming output items must use the Responses find action type."""
    message = (
        Message.from_role_and_content(
            Role.ASSISTANT, '{"pattern": "vLLM", "cursor": 42}'
        )
        .with_channel("analysis")
        .with_recipient("browser.find")
    )

    events = emit_browser_tool_events(message, StreamingState())

    added, done = events[0], events[-1]
    assert added.type == "response.output_item.added"
    assert done.type == "response.output_item.done"
    for event in (added, done):
        assert isinstance(event.item, ResponseFunctionWebSearch)
        assert event.item.action.type == "find_in_page"
        assert event.item.action.pattern == "vLLM"
        assert event.item.action.url == "cursor:42"


@pytest.mark.parametrize("harmony", [False, True], ids=["simple", "harmony"])
def test_reasoning_content_parts_use_sdk_events(harmony):
    text = "Let me think."
    if harmony:
        state = StreamingState()
        events = emit_reasoning_delta_events(text, state)
        events.extend(emit_reasoning_done_events(text, state))
    else:
        processor = SimpleStreamingEventProcessor()
        events = _run_through_processor(processor, DeltaMessage(reasoning=text))
        events.extend(processor.close_current())

    assert [event.type for event in events] == [
        "response.output_item.added",
        "response.content_part.added",
        "response.reasoning_text.delta",
        "response.reasoning_text.done",
        "response.content_part.done",
        "response.output_item.done",
    ]
    added, part_added, delta, text_done, part_done, done = events
    assert part_added.part.type == part_done.part.type == "reasoning_text"
    assert part_added.part.text == ""
    assert delta.delta == text_done.text == part_done.part.text == text
    assert done.item.content[0].text == text
    assert done.item.id == added.item.id
    for event in events[1:-1]:
        assert event.item_id == added.item.id
        assert event.content_index == part_added.content_index
    validator = TypeAdapter(ResponseStreamEvent)
    for event in events:
        assert event.output_index == added.output_index
        validator.validate_python(event.model_dump())


def _make_tool_call(
    index: int, name: str | None = None, arguments: str | None = None
) -> DeltaToolCall:
    fn = DeltaFunctionCall(name=name, arguments=arguments)
    return DeltaToolCall(index=index, function=fn)


class TestSplitDelta:
    def test_all_three_fields(self):
        tc = _make_tool_call(0, name="f")
        delta = DeltaMessage(reasoning="r", content="c", tool_calls=[tc])
        result = split_delta(delta)

        assert len(result) == 3
        assert result[0].reasoning == "r" and result[0].content is None
        assert result[1].content == "c" and result[1].reasoning is None
        assert len(result[2].tool_calls) == 1 and result[2].content is None

    def test_tool_calls_grouped_by_index(self):
        tc0 = _make_tool_call(0, name="f1")
        tc1 = _make_tool_call(1, name="f2")
        tc0b = _make_tool_call(0, arguments='{"a":1}')

        # Different indices → split
        result = split_delta(DeltaMessage(tool_calls=[tc0, tc1]))
        assert len(result) == 2
        assert result[0].tool_calls == [tc0]
        assert result[1].tool_calls == [tc1]

        # Same index → stays together
        delta = DeltaMessage(tool_calls=[tc0, tc0b])
        result = split_delta(delta)
        assert len(result) == 1
        assert result[0] is delta


def _run_through_processor(
    processor: SimpleStreamingEventProcessor,
    delta_message: DeltaMessage,
) -> list:
    """Simulate the streaming loop from serving.py for a single delta."""
    events = []
    for dm in split_delta(delta_message):
        target_state, tool_call = processor.resolve_target_state(dm)
        if target_state == _StateType.NONE:
            continue
        if processor.needs_transition(target_state, tool_call):
            events.extend(processor.close_current())
            events.extend(processor.open(target_state, tool_call))
        events.extend(processor.emit_delta(dm, None))
    return events


class TestProcessorCompoundDeltas:
    def test_all_three_states(self):
        tc = _make_tool_call(0, name="f", arguments="{}")
        delta = DeltaMessage(reasoning="r", content="c", tool_calls=[tc])

        processor = SimpleStreamingEventProcessor()
        events = _run_through_processor(processor, delta)

        types = [e.type for e in events]
        r_idx = types.index("response.reasoning_text.delta")
        c_idx = types.index("response.output_text.delta")
        fc_idx = types.index("response.function_call_arguments.delta")
        assert r_idx < c_idx < fc_idx

    def test_parallel_tool_calls(self):
        tc0 = _make_tool_call(0, name="f1", arguments='{"a":1}')
        tc1 = _make_tool_call(1, name="f2", arguments='{"b":2}')
        delta = DeltaMessage(tool_calls=[tc0, tc1])

        processor = SimpleStreamingEventProcessor()
        events = _run_through_processor(processor, delta)

        added = [e for e in events if e.type == "response.output_item.added"]
        deltas = [
            e for e in events if e.type == "response.function_call_arguments.delta"
        ]
        assert len(added) == 2
        assert len(deltas) == 2

    def test_split_name_and_args_same_index(self):
        """Regression: parsers like KimiK2 emit name and args as separate
        DeltaToolCalls at the same index within one DeltaMessage."""
        tc_name = _make_tool_call(0, name="get_weather")
        tc_args = _make_tool_call(0, arguments='{"city":"SF"}')
        delta = DeltaMessage(tool_calls=[tc_name, tc_args])

        processor = SimpleStreamingEventProcessor()
        events = _run_through_processor(processor, delta)

        deltas = [
            e for e in events if e.type == "response.function_call_arguments.delta"
        ]
        assert len(deltas) == 1
        assert deltas[0].delta == '{"city":"SF"}'

    def test_reasoning_to_content_transition(self):
        """Regression: the old special case in emit_delta handled this;
        now split_delta handles it generically."""
        processor = SimpleStreamingEventProcessor()
        _run_through_processor(processor, DeltaMessage(reasoning="think"))
        assert processor.state.current_state == _StateType.REASONING

        events = _run_through_processor(
            processor, DeltaMessage(reasoning="more", content="answer")
        )
        types = [e.type for e in events]
        assert "response.reasoning_text.delta" in types
        assert "response.output_text.delta" in types


def _step(text: str, tokens: list[str]) -> SimpleNamespace:
    return SimpleNamespace(text=text, tokens=tokens)


def _token_logprobs(output: SimpleNamespace) -> list[Logprob]:
    return [
        Logprob(token=t, bytes=[], logprob=-1.0, top_logprobs=[]) for t in output.tokens
    ]


def _stream_steps(
    processor: SimpleStreamingEventProcessor,
    steps: list[tuple[str, list[str]] | tuple[str, list[str], str]],
) -> list:
    """Feed (text, tokens[, content]) steps the way serving.py does per engine
    output. `content` is what the parser returns, `text` unless given."""
    events = []
    for text, tokens, *content in steps:
        output = _step(text, tokens)
        delta = DeltaMessage(content=content[0] if content else text)
        if processor.resolve_target_state(delta)[0] == _StateType.NONE:
            processor.defer_logprobs(output, _token_logprobs)
            continue
        if processor.needs_transition(_StateType.CONTENT, None):
            events.extend(processor.close_current())
            events.extend(processor.open(_StateType.CONTENT))
        events.extend(processor.emit_delta(delta, output, _token_logprobs))
    return events


class TestDeferredLogprobs:
    def test_empty_text_step_logprobs_join_next_content_delta(self):
        """Regression for #66436: logprobs of tokens with empty text deltas
        (e.g. a multi-token UTF-8 character) must not be dropped."""
        processor = SimpleStreamingEventProcessor()
        events = _stream_steps(
            processor, [("", ["t1"]), ("", ["t2"]), ("\U0001fabf", ["t3"])]
        )

        deltas = [e for e in events if e.type == "response.output_text.delta"]
        assert [d.delta for d in deltas] == ["\U0001fabf"]
        assert [lp.token for lp in deltas[0].logprobs] == ["t1", "t2", "t3"]

    def test_trailing_empty_text_logprobs_not_on_content_part(self):
        """The content part has the logprobs of its text deltas, so a token
        that produced no text after the last delta is left out."""
        processor = SimpleStreamingEventProcessor()
        _stream_steps(processor, [("hi", ["t1"]), ("", ["<|im_end|>"])])
        processor.close_current()

        assert [lp.token for lp in processor.state.accumulated_logprobs] == ["t1"]

    def test_tool_call_markup_logprobs_not_on_content_part(self):
        processor = SimpleStreamingEventProcessor()
        _stream_steps(processor, [("Let me check.", ["t1"]), ("", ["<tool_call>"])])
        tc = _make_tool_call(0, name="get_weather")
        events = _run_through_processor(processor, DeltaMessage(tool_calls=[tc]))

        done = [e for e in events if e.type == "response.content_part.done"]
        assert [lp.token for lp in done[0].part.logprobs] == ["t1"]
        assert processor.pending_logprobs == []

    @pytest.mark.parametrize(
        "steps,expected",
        [
            pytest.param(
                [("</think>", ["</think>"], ""), ("\n\n", ["\n\n"])],
                ["\n\n"],
                id="consumed_markup_dropped",
            ),
            pytest.param(
                [("<", ["<"], ""), ("3", ["3"], "<3")],
                ["<", "3"],
                id="buffered_text_kept",
            ),
            pytest.param(
                [("<", ["<"], ""), ("", ["<|im_end|>"], "<")],
                ["<", "<|im_end|>"],
                id="buffered_text_flushed_at_end",
            ),
            pytest.param(
                [
                    ("</think>", ["</think>"], ""),
                    ("", ["t1"]),
                    ("", ["t2"]),
                    ("\U0001fabf", ["t3"]),
                ],
                ["t1", "t2", "t3"],
                id="empty_text_after_markup_kept",
            ),
            pytest.param(
                [
                    ("</think>", ["</think>"], ""),
                    ("<", ["<"], ""),
                    ("3 <", ["3", " <"], "<3 "),
                ],
                ["<", "3", " <"],
                id="buffered_text_after_markup_kept",
            ),
            pytest.param(
                [("</think>", ["</think>"], ""), ("\n\nHi", ["\n\n", "Hi"], "Hi")],
                ["\n\n", "Hi"],
                id="parser_strips_text_after_markup",
            ),
            pytest.param(
                [("<a>", ["<a>"], ""), ("", ["t1"]), ("x", ["t2"], "rewritten")],
                ["t1", "t2"],
                id="rewritten_text_keeps_empty_steps_only",
            ),
        ],
    )
    def test_held_logprobs_follow_the_content_text(self, steps, expected):
        processor = SimpleStreamingEventProcessor()
        events = _stream_steps(processor, steps)
        processor.close_current()

        deltas = [e for e in events if e.type == "response.output_text.delta"]
        assert [lp.token for lp in deltas[0].logprobs] == expected
        assert [lp.token for lp in processor.state.accumulated_logprobs] == expected

    def test_empty_step_inside_tool_call_is_not_deferred(self):
        processor = SimpleStreamingEventProcessor()
        tc = _make_tool_call(0, name="f", arguments="{}")
        _run_through_processor(processor, DeltaMessage(tool_calls=[tc]))
        assert processor.state.current_state == _StateType.TOOL_CALL

        processor.defer_logprobs(_step("", ["t1"]), _token_logprobs)
        assert processor.pending_logprobs == []

    def test_logprobs_held_before_reasoning_stay_out_of_content(self):
        processor = SimpleStreamingEventProcessor()
        processor.defer_logprobs(_step("", ["<think>"]), _token_logprobs)
        _run_through_processor(processor, DeltaMessage(reasoning="hmm"))
        events = _stream_steps(processor, [("answer", ["t1"])])

        deltas = [e for e in events if e.type == "response.output_text.delta"]
        assert [lp.token for lp in deltas[0].logprobs] == ["t1"]


class TestSimpleToolCallShapes:
    def test_arguments_done_emitted_without_deltas(self):
        processor = SimpleStreamingEventProcessor()
        events = _run_through_processor(
            processor, DeltaMessage(tool_calls=[_make_tool_call(0, name="noop")])
        )
        events += processor.close_current()
        assert [e.type for e in events] == [
            "response.output_item.added",
            "response.function_call_arguments.done",
            "response.output_item.done",
        ]


class TestCustomToolStreaming:
    def test_custom_tool_input_events(self):
        processor = SimpleStreamingEventProcessor(
            tools=[CustomTool(type="custom", name="emit_command")]
        )
        events = _run_through_processor(
            processor,
            DeltaMessage(
                tool_calls=[
                    _make_tool_call(0, name="emit_command", arguments='{"input": "ls ')
                ]
            ),
        )
        events += _run_through_processor(
            processor,
            DeltaMessage(tool_calls=[_make_tool_call(0, arguments='-la \\"x\\""}')]),
        )
        events += processor.close_current()

        assert [e.type for e in events] == [
            "response.output_item.added",
            "response.custom_tool_call_input.delta",
            "response.custom_tool_call_input.delta",
            "response.custom_tool_call_input.done",
            "response.output_item.done",
        ]
        done = events[-1].item
        assert isinstance(done, ResponseCustomToolCall)
        assert done.input == 'ls -la "x"'
        assert "".join(e.delta for e in events[1:3]) == done.input
        assert events[3].input == done.input
        assert events[0].item.type == "custom_tool_call"
        assert events[0].item.id == done.id
        assert done.id.startswith("ctc_")
        assert events[0].item.call_id == done.call_id

    def test_namespaced_custom_tool_events(self):
        processor = SimpleStreamingEventProcessor(
            tools=[
                NamespaceTool(
                    type="namespace",
                    name="crm",
                    description="CRM",
                    tools=[CustomTool(type="custom", name="apply_patch")],
                )
            ]
        )
        events = _run_through_processor(
            processor,
            DeltaMessage(
                tool_calls=[
                    _make_tool_call(
                        0, name="crm__apply_patch", arguments='{"input": "patch"}'
                    )
                ]
            ),
        )
        events += processor.close_current()

        assert [e.type for e in events] == [
            "response.output_item.added",
            "response.custom_tool_call_input.delta",
            "response.custom_tool_call_input.done",
            "response.output_item.done",
        ]
        added, done = events[0].item, events[-1].item
        assert isinstance(done, ResponseCustomToolCall)
        assert (added.type, added.name, added.namespace) == (
            "custom_tool_call",
            "apply_patch",
            "crm",
        )
        assert (done.name, done.namespace, done.input) == (
            "apply_patch",
            "crm",
            "patch",
        )

    def test_unrelated_keys_are_not_streamed_as_payload(self):
        """Review repro: chunks of an object whose input key arrives last must
        not leak fragments of other keys into the payload."""
        processor = SimpleStreamingEventProcessor(
            tools=[CustomTool(type="custom", name="emit_command")]
        )
        events = _run_through_processor(
            processor,
            DeltaMessage(
                tool_calls=[
                    _make_tool_call(0, name="emit_command", arguments='{"a": "xy"')
                ]
            ),
        )
        events += _run_through_processor(
            processor,
            DeltaMessage(
                tool_calls=[_make_tool_call(0, arguments=', "input": "hello"}')]
            ),
        )
        events += processor.close_current()

        deltas = [
            e for e in events if e.type == "response.custom_tool_call_input.delta"
        ]
        done_input = next(
            e for e in events if e.type == "response.custom_tool_call_input.done"
        ).input
        item = events[-1].item
        assert "".join(e.delta for e in deltas) == "hello"  # "xy" never leaks
        assert done_input == "hello"
        assert item.input == "hello"
        assert decode_custom_tool_input('{"a": "xy", "input": "hello"}') == "hello"

    @staticmethod
    def _stream_custom_tool_input(arguments: list[str]):
        processor = SimpleStreamingEventProcessor(
            tools=[CustomTool(type="custom", name="emit_command")]
        )
        _run_through_processor(
            processor,
            DeltaMessage(tool_calls=[_make_tool_call(0, name="emit_command")]),
        )
        for chunk in arguments:
            _run_through_processor(
                processor,
                DeltaMessage(tool_calls=[_make_tool_call(0, arguments=chunk)]),
            )
            yield processor.state

    @pytest.mark.parametrize("ensure_ascii", [False, True])
    def test_streamed_payload_matches_prefix_decode(self, ensure_ascii):
        rng = random.Random(0)
        alphabet = ["a", " ", '"', "\\", "/", "\n", "\t", "\x01", "\x1f", "\x85"]
        alphabet += ["\u00e9", "\u3000", "\U0001f600"]
        for _ in range(200):
            payload = "".join(rng.choices(alphabet, k=rng.randint(0, 40)))
            arguments = json.dumps({"input": payload}, ensure_ascii=ensure_ascii)
            cuts = sorted(rng.sample(range(1, len(arguments)), k=len(arguments) // 3))
            chunks = [arguments[i:j] for i, j in zip([0, *cuts], [*cuts, None])]
            for state in self._stream_custom_tool_input(chunks):
                assert state.tool_call_payload == decode_custom_tool_input_prefix(
                    state.accumulated_text
                )

    def test_payload_deltas_do_not_reparse_the_input(self, monkeypatch):
        """Streaming cost must not grow with the input already streamed."""
        loads = responses_utils.partial_json_parser.loads
        calls = 0

        def counting_loads(*args, **kwargs):
            nonlocal calls
            calls += 1
            return loads(*args, **kwargs)

        monkeypatch.setattr(
            responses_utils.partial_json_parser, "loads", counting_loads
        )

        def full_decodes(lines: int) -> int:
            nonlocal calls
            calls = 0
            arguments = json.dumps({"input": 'echo "a > b"\n' * lines})
            chunks = [arguments[i : i + 4] for i in range(0, len(arguments), 4)]
            for _ in self._stream_custom_tool_input(chunks):
                pass
            return calls

        assert full_decodes(lines=10) == full_decodes(lines=100)

    def test_done_reported_authoritative_payload_on_mismatch(self):
        """If the final decode is not an extension of what was streamed, the
        done event and item carry the authoritative value and a correcting
        delta is emitted rather than dropping the divergence."""
        processor = SimpleStreamingEventProcessor(
            tools=[CustomTool(type="custom", name="emit_command")]
        )
        processor.state.current_state = _StateType.TOOL_CALL
        processor.state.tool_call_is_custom = True
        processor.state.tool_call_payload = "xy"  # stale fragment already streamed
        processor.state.accumulated_text = '{"a": "xy", "input": "hello"}'

        events = processor.close_current()
        delta = next(
            e for e in events if e.type == "response.custom_tool_call_input.delta"
        )
        done_input = next(
            e for e in events if e.type == "response.custom_tool_call_input.done"
        ).input
        assert delta.delta == "hello"  # full authoritative resend, not a dropped suffix
        assert done_input == "hello"
        assert events[-1].item.input == "hello"


class TestToolSearchStreaming:
    def test_tool_search_call_events(self):
        processor = SimpleStreamingEventProcessor(
            tools=[ToolSearchTool(type="tool_search", execution="client")]
        )
        events = _run_through_processor(
            processor,
            DeltaMessage(
                tool_calls=[_make_tool_call(0, name="tool_search", arguments='{"qu')]
            ),
        )
        events += _run_through_processor(
            processor,
            DeltaMessage(tool_calls=[_make_tool_call(0, arguments='ery": "jira"}')]),
        )
        events += processor.close_current()

        # The SDK has no argument delta event for tool_search_call.
        assert [e.type for e in events] == [
            "response.output_item.added",
            "response.output_item.done",
        ]
        added, done = events[0].item, events[1].item
        assert isinstance(added, ResponseToolSearchCall)
        assert added.status == "in_progress"
        assert isinstance(done, ResponseToolSearchCall)
        assert (done.status, done.execution) == ("completed", "client")
        assert done.arguments == {"query": "jira"}
        assert (added.id, added.call_id) == (done.id, done.call_id)
        assert done.id.startswith("tsc_")

    def test_namespace_function_named_tool_search_stays_a_function_call(self):
        processor = SimpleStreamingEventProcessor(
            tools=[
                ToolSearchTool(type="tool_search", execution="client"),
                NamespaceTool(
                    type="namespace",
                    name="catalog",
                    description="Catalog",
                    tools=[
                        {
                            "type": "function",
                            "name": "tool_search",
                            "parameters": {"type": "object"},
                        }
                    ],
                ),
            ]
        )
        events = _run_through_processor(
            processor,
            DeltaMessage(
                tool_calls=[
                    _make_tool_call(0, name="catalog__tool_search", arguments="{}")
                ]
            ),
        )
        events += _run_through_processor(
            processor,
            DeltaMessage(
                tool_calls=[_make_tool_call(1, name="tool_search", arguments="{}")]
            ),
        )
        events += processor.close_current()

        done = [e.item for e in events if e.type == "response.output_item.done"]
        assert [item.type for item in done] == ["function_call", "tool_search_call"]
        assert (done[0].namespace, done[0].name) == ("catalog", "tool_search")
