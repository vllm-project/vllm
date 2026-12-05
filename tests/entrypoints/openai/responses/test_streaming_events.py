# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import random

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

    def test_tool_call_tail_emitted_before_content(self) -> None:
        """Verify that an in-flight tool call argument tail (name is None)
        is emitted before following reasoning and content."""
        tc_tail = _make_tool_call(0, arguments='{"city":"NYC"}')
        delta = DeltaMessage(reasoning="think", content="answer", tool_calls=[tc_tail])
        result = split_delta(delta)
        assert len(result) == 3
        assert result[0].tool_calls == [tc_tail]
        assert result[1].reasoning == "think"
        assert result[2].content == "answer"

    def test_new_tool_call_emitted_after_content(self) -> None:
        """Verify that a newly starting tool call (name is present)
        is emitted after preceding reasoning and content."""
        tc_new = _make_tool_call(0, name="get_weather", arguments='{"city":"NYC"}')
        delta = DeltaMessage(reasoning="think", content="answer", tool_calls=[tc_new])
        result = split_delta(delta)
        assert len(result) == 3
        assert result[0].reasoning == "think"
        assert result[1].content == "answer"
        assert result[2].tool_calls == [tc_new]

    def test_mixed_continuation_and_new_tool_calls_ordering(self) -> None:
        """Verify that when a DeltaMessage contains both a continuation group
        and a new tool call group, continuation precedes content and the new
        call follows content."""
        tc_tail = _make_tool_call(0, arguments='{"tail":1}')
        tc_new = _make_tool_call(1, name="calc", arguments='{"x":2}')
        delta = DeltaMessage(
            reasoning="think",
            content="answer",
            tool_calls=[tc_tail, tc_new],
        )
        result = split_delta(delta)
        assert len(result) == 4
        assert result[0].tool_calls == [tc_tail]
        assert result[1].reasoning == "think"
        assert result[2].content == "answer"
        assert result[3].tool_calls == [tc_new]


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

    def test_speculative_boundary_crossing_tool_call_tail_and_content(
        self,
    ) -> None:
        """Regression test for #55284: verify that multi-token/speculative
        decoding steps spanning a tool call finish and subsequent content
        do not trigger a nameless tool call open or crash with a Pydantic
        ValidationError."""
        processor = SimpleStreamingEventProcessor()

        # Step 1: Tool call opens
        step1 = DeltaMessage(
            tool_calls=[_make_tool_call(0, name="get_weather", arguments="")]
        )
        events1 = _run_through_processor(processor, step1)
        assert any(e.type == "response.output_item.added" for e in events1)
        assert processor.state.current_state == _StateType.TOOL_CALL

        # Step 2: Boundary crossing step (closing arguments + post-tool content)
        step2 = DeltaMessage(
            content="Here is the weather result.",
            tool_calls=[_make_tool_call(0, arguments='{"city":"NYC"}')],
        )
        events2 = _run_through_processor(processor, step2)

        types = [e.type for e in events2]
        assert "response.function_call_arguments.delta" in types
        assert "response.function_call_arguments.done" in types
        assert "response.output_text.delta" in types

        # Completed tool item must retain the original tool call name
        done_items = [e.item for e in events2 if e.type == "response.output_item.done"]
        assert done_items[0].name == "get_weather"
        assert done_items[0].arguments == '{"city":"NYC"}'

    def test_nameless_tool_call_open_fallback(self) -> None:
        """Verify that an unexpected nameless tool call open does not crash
        with a Pydantic ValidationError and uses a safe fallback."""
        processor = SimpleStreamingEventProcessor()
        tc = _make_tool_call(0, arguments='{"a":1}')
        # Force open without preceding state
        events = processor.open(_StateType.TOOL_CALL, tc)
        assert len(events) == 1
        assert events[0].item.name == "unknown"

    def test_closed_tool_call_does_not_leak_name_to_subsequent_nameless_tool_call(
        self,
    ) -> None:
        """Verify that when a tool call closes and content follows, a subsequent
        isolated nameless tool call open falls back to 'unknown' rather than
        leaking the previous tool call name."""
        processor = SimpleStreamingEventProcessor()

        # Step 1: Open and complete a named tool call
        step1 = DeltaMessage(
            tool_calls=[_make_tool_call(0, name="named_tool", arguments="{}")]
        )
        _run_through_processor(processor, step1)

        # Step 2: Content closes tool call and opens content
        step2 = DeltaMessage(content="Here is some text.")
        _run_through_processor(processor, step2)
        assert processor.state.current_state == _StateType.CONTENT
        assert processor.state.tool_call_name is None

        # Step 3: Isolated nameless tool call arrives
        tc_nameless = _make_tool_call(1, arguments='{"key":"val"}')
        events3 = processor.open(_StateType.TOOL_CALL, tc_nameless)
        assert len(events3) == 1
        assert events3[0].item.name == "unknown"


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

    def test_same_index_tail_after_content(self):
        p = SimpleStreamingEventProcessor()
        head = _make_tool_call(0, name="get_weather", arguments='{"city":')
        head.id = "call_weather"
        tail = _make_tool_call(0, arguments='"SF"}')
        events = _run_through_processor(p, DeltaMessage(tool_calls=[head]))
        opened = events[0].item
        events += _run_through_processor(p, DeltaMessage(content="Checking."))
        events += _run_through_processor(p, DeltaMessage(tool_calls=[tail]))
        events += p.close_current()

        args = [
            e
            for e in events
            if e.type == "response.function_call_arguments.done"
        ]
        done = [
            e.item
            for e in events
            if e.type == "response.output_item.done"
            and e.item.type == "function_call"
        ]
        assert len(args) == len(done) == 1
        assert done[0].id == args[0].item_id == opened.id
        assert (done[0].call_id, done[0].name) == (
            "call_weather",
            "get_weather",
        )
        assert args[0].arguments == done[0].arguments == '{"city":"SF"}'
