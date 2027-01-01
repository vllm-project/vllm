# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the engine-based Qwen3 reasoning parser.

Validates that `Qwen3Parser` correctly handles
`<think>`/`</think>` reasoning with Qwen3-specific extensions:
- `<tool_call>` as implicit reasoning end (terminal + token ID)
- Stripping `<think>` from generated output (old template compat)
- No terminal text (`</think>`, `<tool_call>`) leaks into output
"""

import dataclasses

import pytest

from tests.parser.engine.conftest import make_mock_tokenizer
from tests.parser.engine.replay_harness import _test_request
from tests.parser.engine.streaming_helpers import simulate_reasoning_streaming
from vllm.parser.abstract_parser import DelegatingParser
from vllm.parser.engine.parser_engine_config import ParserState
from vllm.parser.engine.registered_adapters import (
    Qwen3ParserReasoningAdapter,
    Qwen3ParserToolAdapter,
)
from vllm.parser.qwen3 import Qwen3Parser, qwen3_config

_THINK_START_ID = 50
_THINK_END_ID = 51
_TOOL_CALL_ID = 60
_TOOL_CALL_END_ID = 61
_IM_START_ID = 70
_IM_END_ID = 71
_TEXT_ID = 100

_QWEN3_VOCAB = {
    "<think>": _THINK_START_ID,
    "</think>": _THINK_END_ID,
    "<tool_call>": _TOOL_CALL_ID,
    "</tool_call>": _TOOL_CALL_END_ID,
    "<|im_start|>": _IM_START_ID,
    "<|im_end|>": _IM_END_ID,
}


class _Qwen3DelegatingParser(DelegatingParser):
    reasoning_parser_cls = Qwen3ParserReasoningAdapter
    tool_parser_cls = Qwen3ParserToolAdapter


@pytest.fixture
def mock_tokenizer():
    return make_mock_tokenizer(_QWEN3_VOCAB)


@pytest.fixture
def parser(mock_tokenizer):
    return Qwen3Parser(mock_tokenizer)


class TestNonStreaming:
    def test_reasoning_then_content(self, parser):
        text = "<think>Let me analyze.</think>The answer is 42."
        reasoning, content = parser.extract_reasoning(text, None)
        assert reasoning == "Let me analyze."
        assert content == "The answer is 42."

    def test_no_start_token_in_output(self, parser):
        """Qwen3.5+ style: <think> in prompt, only </think> in output."""
        text = "Let me think about this.</think>The answer is 42."
        reasoning, content = parser.extract_reasoning(text, None)
        assert reasoning == "Let me think about this."
        assert content == "The answer is 42."

    def test_reasoning_only(self, parser):
        text = "<think>Still thinking...</think>"
        reasoning, content = parser.extract_reasoning(text, None)
        assert reasoning == "Still thinking..."
        assert content is None

    def test_no_end_tag_all_reasoning(self, parser):
        """No </think> means truncated output — everything is reasoning."""
        text = "Hello, no reasoning here."
        reasoning, content = parser.extract_reasoning(text, None)
        assert reasoning == "Hello, no reasoning here."
        assert content is None

    def test_multiline_reasoning(self, parser):
        text = (
            "<think>Step 1: parse.\nStep 2: compute.\nStep 3: output.</think>Result: 7."
        )
        reasoning, content = parser.extract_reasoning(text, None)
        assert "Step 1" in reasoning
        assert "Step 3" in reasoning
        assert content == "Result: 7."

    def test_tool_call_implicit_end(self, parser):
        """<tool_call> without </think> acts as implicit reasoning end."""
        text = (
            "<think>I need to read the file.\n\n"
            "<tool_call>\n<function=bash>\n"
            "<parameter=cmd>ls</parameter>\n"
            "</function>\n</tool_call>"
        )
        reasoning, content = parser.extract_reasoning(text, None)
        assert reasoning == "I need to read the file.\n\n"
        assert "</think>" not in reasoning
        assert "<tool_call>" not in reasoning

    def test_tool_call_implicit_end_no_think(self, parser):
        """<tool_call> as implicit end, no <think> in output."""
        text = (
            "I need to read the file.\n\n"
            "<tool_call>\n<function=bash>\n"
            "<parameter=cmd>ls</parameter>\n"
            "</function>\n</tool_call>"
        )
        reasoning, content = parser.extract_reasoning(text, None)
        assert reasoning == "I need to read the file.\n\n"
        assert "<tool_call>" not in reasoning

    def test_live_scenario_think_end_before_tool_call(self, parser):
        """Real model output: </think> immediately before <tool_call>.

        Regression test for the bug where </think> and <parameter=...>
        leaked into reasoning content.
        """
        text = (
            "The user wants to see what files are in the current directory"
            " and their contents. Let me start by listing the directory."
            "</think><tool_call><function=read>"
            "<parameter=filePath>/Users/test/demo</parameter>"
            "</function></tool_call>"
        )
        reasoning, content = parser.extract_reasoning(text, None)
        expected_reasoning = (
            "The user wants to see what files are in the current directory"
            " and their contents. Let me start by listing the directory."
        )
        assert reasoning == expected_reasoning
        assert "</think>" not in reasoning
        assert "<tool_call>" not in reasoning
        assert "<parameter=" not in reasoning

    def test_no_terminal_text_in_reasoning(self, parser):
        """Terminal text must never appear in reasoning output."""
        text = "Reasoning here.</think>Content here."
        reasoning, content = parser.extract_reasoning(text, None)
        assert "</think>" not in (reasoning or "")
        assert "<think>" not in (reasoning or "")

    def test_no_terminal_text_in_content(self, parser):
        """Terminal text must never appear in content output."""
        text = "Reasoning here.</think>Content here."
        reasoning, content = parser.extract_reasoning(text, None)
        assert "</think>" not in (content or "")
        assert "<think>" not in (content or "")

    def test_duplicate_think_end_absorbed(self, parser):
        """Duplicate </think> in CONTENT state must not leak."""
        text = "Reasoning here.</think>Content here.</think>More content."
        reasoning, content = parser.extract_reasoning(text, None)
        assert reasoning == "Reasoning here."
        assert content == "Content here.More content."


class TestIsReasoningEnd:
    def test_think_end_token(self, parser):
        assert parser.is_reasoning_end([_THINK_START_ID, 1, _THINK_END_ID])

    def test_no_end_token(self, parser):
        assert not parser.is_reasoning_end([_THINK_START_ID, 1, 2])

    def test_start_after_end_means_not_ended(self, parser):
        assert not parser.is_reasoning_end([_THINK_END_ID, _THINK_START_ID, 1])

    def test_tool_call_as_implicit_end(self, parser):
        """Unpaired <tool_call> is implicit reasoning end."""
        assert parser.is_reasoning_end([_THINK_START_ID, 1, _TOOL_CALL_ID])

    def test_prompt_tool_example_before_generation_think_not_end(self, parser):
        """Tool examples before the generation <think> must not end reasoning."""
        assert not parser.is_reasoning_end([_TOOL_CALL_ID, _TEXT_ID, _THINK_START_ID])

    def test_completed_tool_call_after_open_think_is_end(self, parser):
        assert parser.is_reasoning_end(
            [_THINK_START_ID, 1, _TOOL_CALL_ID, 2, _TOOL_CALL_END_ID]
        )

    def test_tool_call_after_think_end(self, parser):
        """<tool_call> after </think> — already ended."""
        assert parser.is_reasoning_end(
            [_THINK_START_ID, 1, _THINK_END_ID, _TOOL_CALL_ID]
        )

    def test_empty_ids(self, parser):
        assert not parser.is_reasoning_end([])


class TestIsReasoningEndDerivedFromGrammar:
    @pytest.mark.parametrize(
        ("ids", "thinking", "ended"),
        [
            # Explicit close, and the implicit close on <tool_call>.
            ([_THINK_START_ID, 1, _THINK_END_ID], True, True),
            ([_THINK_START_ID, 1, _TOOL_CALL_ID], True, True),
            # Still inside the block.
            ([_THINK_START_ID, 1], True, False),
            ([_THINK_END_ID, _THINK_START_ID, 1], True, False),
            # Uncommitted: a bare turn, an empty sequence. Thinking on starts
            # in REASONING, so reasoning is expected.
            ([_IM_END_ID, _IM_START_ID, 1], True, False),
            ([], True, False),
            # Thinking off starts in CONTENT with no way into REASONING, so
            # a <think> the template left behind is inert, and a silent tail
            # is ended because no block is expected.
            ([_THINK_START_ID, 1], False, True),
            ([_THINK_START_ID, 1], None, True),
            ([_THINK_END_ID, _THINK_START_ID, 1], False, True),
            ([_IM_END_ID, _IM_START_ID, 1], False, True),
            ([], False, True),
        ],
    )
    def test_is_reasoning_end(self, mock_tokenizer, ids, thinking, ended):
        parser = Qwen3Parser(
            mock_tokenizer, chat_template_kwargs={"enable_thinking": thinking}
        )
        assert parser.is_reasoning_end(ids) is ended

    @pytest.mark.parametrize("thinking", [True, False])
    def test_wait_for_reasoning_follows_thinking(self, mock_tokenizer, thinking):
        parser = Qwen3Parser(
            mock_tokenizer, chat_template_kwargs={"enable_thinking": thinking}
        )
        assert parser.parser_engine_config.wait_for_reasoning is thinking


class TestIsReasoningEndTurnBoundaries:
    """Reasoning markers from earlier turns must not mark the new turn's
    reasoning as finished (think-marker injection / interleaved-thinking
    replay).
    """

    def test_injected_think_end_in_history_not_end(self, parser):
        assert not parser.is_reasoning_end(
            [_IM_START_ID, _TEXT_ID, _THINK_END_ID, _IM_END_ID, _IM_START_ID]
        )

    def test_replayed_reasoning_block_in_history_not_end(self, parser):
        assert not parser.is_reasoning_end(
            [
                _IM_START_ID,
                _THINK_START_ID,
                _TEXT_ID,
                _THINK_END_ID,
                _TEXT_ID,
                _IM_END_ID,
                _IM_START_ID,
            ]
        )

    def test_think_end_in_current_turn_is_end(self, parser):
        assert parser.is_reasoning_end(
            [_IM_START_ID, _TEXT_ID, _IM_END_ID, _IM_START_ID, _THINK_END_ID]
        )

    def test_unpaired_tool_call_in_history_not_end(self, parser):
        assert not parser.is_reasoning_end(
            [_TOOL_CALL_ID, _TEXT_ID, _IM_END_ID, _IM_START_ID]
        )

    def test_continued_turn_with_closed_thinking_is_end(self, parser):
        assert parser.is_reasoning_end(
            [_IM_START_ID, _THINK_START_ID, _TEXT_ID, _THINK_END_ID, _TEXT_ID]
        )

    def test_continued_turn_with_open_thinking_not_end(self, parser):
        assert not parser.is_reasoning_end([_IM_START_ID, _THINK_START_ID, _TEXT_ID])

    def test_empty_boundary_config_keeps_global_walk(self):
        """Configs without turn_boundary_tokens keep the pre-existing
        behavior: any </think> in the sequence ends reasoning."""
        cfg = qwen3_config(turn_boundary_tokens=frozenset())
        parser = Qwen3Parser(
            make_mock_tokenizer(_QWEN3_VOCAB), parser_engine_config=cfg
        )
        assert parser.is_reasoning_end(
            [_IM_START_ID, _TEXT_ID, _THINK_END_ID, _IM_END_ID, _IM_START_ID]
        )

    def test_boundary_tokens_missing_from_vocab_keep_global_walk(self):
        """Boundary tokens absent from the vocabulary resolve to nothing,
        so subclasses reusing the default on a non-ChatML vocab keep the
        pre-existing behavior."""
        vocab = {
            token: token_id
            for token, token_id in _QWEN3_VOCAB.items()
            if not token.startswith("<|im_")
        }
        parser = Qwen3Parser(make_mock_tokenizer(vocab))
        assert parser.is_reasoning_end([_TEXT_ID, _THINK_END_ID, _TEXT_ID])

    def test_boundary_with_thinking_disabled_is_end(self, mock_tokenizer):
        """With thinking disabled (initial state CONTENT) a walk that stops at a turn
        boundary must report reasoning as ended: the model never emits a marker."""
        parser = Qwen3Parser(
            mock_tokenizer, chat_template_kwargs={"enable_thinking": False}
        )
        assert parser.is_reasoning_end([_IM_START_ID, _TEXT_ID])

    def test_boundary_with_thinking_enabled_not_end(self, parser):
        """With thinking disabled (initial state REASONING) a walk that stops at a turn
        boundary must keep reasoning open"""
        assert not parser.is_reasoning_end([_IM_START_ID, _TEXT_ID])


class TestDelegatingPromptDetection:
    def test_prompt_tool_example_does_not_skip_streaming_reasoning(
        self, mock_tokenizer, mock_request
    ):
        parser = _Qwen3DelegatingParser(mock_tokenizer)
        prompt_ids = [_TOOL_CALL_ID, _TEXT_ID, _THINK_START_ID]

        delta = parser.parse_delta(
            "thinking",
            [_TEXT_ID],
            mock_request,
            prompt_token_ids=prompt_ids,
            finished=False,
        )

        assert delta is not None
        assert delta.reasoning == "thinking"
        assert delta.content is None

    def test_injected_think_end_in_history_keeps_streaming_reasoning(
        self, mock_tokenizer, mock_request
    ):
        parser = _Qwen3DelegatingParser(mock_tokenizer)
        prompt_ids = [
            _IM_START_ID,
            _TEXT_ID,
            _THINK_END_ID,
            _TEXT_ID,
            _IM_END_ID,
            _IM_START_ID,
        ]

        delta = parser.parse_delta(
            "thinking",
            [_TEXT_ID],
            mock_request,
            prompt_token_ids=prompt_ids,
            finished=False,
        )

        assert delta is not None
        assert delta.reasoning == "thinking"
        assert delta.content is None

    def test_think_end_in_generation_prompt_still_seeds_reasoning_ended(
        self, mock_tokenizer, mock_request
    ):
        parser = _Qwen3DelegatingParser(mock_tokenizer)
        prompt_ids = [
            _IM_START_ID,
            _TEXT_ID,
            _IM_END_ID,
            _IM_START_ID,
            _THINK_START_ID,
            _THINK_END_ID,
        ]

        delta = parser.parse_delta(
            "answer",
            [_TEXT_ID],
            mock_request,
            prompt_token_ids=prompt_ids,
            finished=False,
        )

        assert delta is not None
        assert delta.reasoning is None
        assert delta.content == "answer"

    def test_prior_turn_think_end_keeps_non_streaming_reasoning(
        self, mock_tokenizer, mock_request
    ):
        parser = _Qwen3DelegatingParser(mock_tokenizer)
        parser.set_prompt_token_ids([_THINK_END_ID, _IM_END_ID, _IM_START_ID, _TEXT_ID])
        output_ids = [ord("a"), _THINK_END_ID, ord("b")]

        reasoning, content, _ = parser.parse(
            mock_tokenizer.decode(output_ids),
            mock_request,
            model_output_token_ids=output_ids,
        )

        assert reasoning == "a"
        assert content == "b"
        assert parser.count_reasoning_tokens(output_ids) > 0

    def test_think_end_in_current_turn_parses_output_as_content(
        self, mock_tokenizer, mock_request
    ):
        parser = _Qwen3DelegatingParser(mock_tokenizer)
        parser.set_prompt_token_ids([_IM_START_ID, _THINK_START_ID, _THINK_END_ID])
        output_ids = [ord("a"), ord("b")]

        reasoning, content, _ = parser.parse(
            mock_tokenizer.decode(output_ids),
            mock_request,
            model_output_token_ids=output_ids,
        )

        assert reasoning is None
        assert content == "ab"
        assert parser.count_reasoning_tokens(output_ids) == 0


class TestStreaming:
    def test_basic_streaming(self, parser):
        reasoning, content = simulate_reasoning_streaming(
            parser,
            ["<think>", "thinking", " hard", "</think>", "done"],
            [
                (_THINK_START_ID,),
                (1,),
                (2,),
                (_THINK_END_ID,),
                (3,),
            ],
        )
        assert reasoning == "thinking hard"
        assert content == "done"

    def test_streaming_no_start_token(self, parser):
        """Qwen3.5 style: no <think> in output, just reasoning then </think>."""
        reasoning, content = simulate_reasoning_streaming(
            parser,
            ["reasoning ", "text", "</think>", "content"],
            [
                (1,),
                (2,),
                (_THINK_END_ID,),
                (3,),
            ],
        )
        assert reasoning == "reasoning text"
        assert content == "content"

    def test_streaming_start_token_stripped(self, parser):
        """<think> in output (old template) should be stripped."""
        reasoning, content = simulate_reasoning_streaming(
            parser,
            ["<think>reasoning", "</think>", "content"],
            [
                (_THINK_START_ID, 1),
                (_THINK_END_ID,),
                (2,),
            ],
        )
        assert reasoning == "reasoning"
        assert content == "content"

    def test_streaming_tool_call_implicit_end(self, parser):
        """<tool_call> ends reasoning implicitly during streaming."""
        reasoning, content = simulate_reasoning_streaming(
            parser,
            ["I need to check.", "<tool_call>", "\n<function=test>"],
            [
                (1,),
                (_TOOL_CALL_ID,),
                (2,),
            ],
        )
        assert reasoning == "I need to check."
        assert "<tool_call>" not in reasoning
        assert "</think>" not in reasoning
        assert content is not None

    def test_streaming_content_after_think_end(self, parser):
        """Content deltas after </think> are routed as content."""
        reasoning, content = simulate_reasoning_streaming(
            parser,
            ["reasoning", "</think>", "content1", " content2"],
            [
                (1,),
                (_THINK_END_ID,),
                (2,),
                (3,),
            ],
        )
        assert reasoning == "reasoning"
        assert content == "content1 content2"

    def test_streaming_content_after_tool_call(self, parser):
        """Content deltas after <tool_call> are routed as content."""
        reasoning, content = simulate_reasoning_streaming(
            parser,
            ["thinking", "<tool_call>", "<function=f>"],
            [
                (1,),
                (_TOOL_CALL_ID,),
                (2,),
            ],
        )
        assert reasoning == "thinking"
        assert "<tool_call>" not in reasoning
        assert content is not None

    def test_streaming_end_grouped_with_content(self, parser):
        """</think> grouped with following content in one delta."""
        reasoning, content = simulate_reasoning_streaming(
            parser,
            ["reasoning", "</think>the answer"],
            [
                (1,),
                (_THINK_END_ID, 2),
            ],
        )
        assert reasoning == "reasoning"
        assert content == "the answer"

    def test_streaming_think_and_end_in_one_delta(self, parser):
        """<think> and </think> in the same delta."""
        reasoning, content = simulate_reasoning_streaming(
            parser,
            ["<think>reasoning</think>"],
            [
                (_THINK_START_ID, 1, _THINK_END_ID),
            ],
        )
        assert reasoning == "reasoning"
        assert content == ""

    def test_streaming_pure_content_no_think(self, parser):
        """No think tokens at all — everything is reasoning (truncated)."""
        reasoning, content = simulate_reasoning_streaming(
            parser,
            ["hello ", "world"],
            [
                (1,),
                (2,),
            ],
        )
        assert reasoning == "hello world"
        assert content == ""

    def test_streaming_think_end_and_tool_call_same_delta(self, parser):
        """</think> and <tool_call> in the same delta — no leakage.

        Regression test: the old override split at <tool_call> without
        stripping </think>, causing </think> to leak into reasoning.
        """
        reasoning, content = simulate_reasoning_streaming(
            parser,
            [
                "Let me list the directory.",
                "</think><tool_call>",
                "<function=read>",
                "<parameter=filePath>/tmp</parameter>",
            ],
            [
                (1,),
                (_THINK_END_ID, _TOOL_CALL_ID),
                (2,),
                (3,),
            ],
        )
        assert reasoning == "Let me list the directory."
        assert "</think>" not in reasoning
        assert "<tool_call>" not in reasoning
        assert "<parameter=" not in reasoning
        assert content is not None

    def test_streaming_no_terminal_text_leaks(self, parser):
        """Terminal text must never appear in reasoning or content."""
        reasoning, content = simulate_reasoning_streaming(
            parser,
            ["reasoning", "</think>", "content"],
            [
                (1,),
                (_THINK_END_ID,),
                (2,),
            ],
        )
        assert "</think>" not in reasoning
        assert "</think>" not in content
        assert "<think>" not in reasoning

    def test_streaming_duplicate_think_end_absorbed(self, parser):
        """Duplicate </think> token in CONTENT state must not leak."""
        reasoning, content = simulate_reasoning_streaming(
            parser,
            ["reasoning", "</think>", "content", "</think>", "more"],
            [
                (1,),
                (_THINK_END_ID,),
                (2,),
                (_THINK_END_ID,),
                (3,),
            ],
        )
        assert reasoning == "reasoning"
        assert content == "contentmore"


class TestReasoningEndSeparator:
    """The chat template writes `</think>\\n\\n` before the answer. That
    separator is not part of the content, like in the Rust parser."""

    @staticmethod
    def _stream(parser, chunks):
        def token_ids(chunk):
            # One text token per character, plus the `</think>` token
            ids = []
            for i, part in enumerate(chunk.split("</think>")):
                if i:
                    ids.append(_THINK_END_ID)
                ids += [_TEXT_ID] * len(part)
            return tuple(ids)

        reasoning, content = simulate_reasoning_streaming(
            parser, chunks, [token_ids(chunk) for chunk in chunks]
        )
        delta = parser.finish_streaming()
        if delta is not None and delta.content:
            content += delta.content
        return reasoning, content

    @pytest.mark.parametrize(
        ("output", "expected"),
        [
            ("Reasoning.</think>\n\nOK", "OK"),
            # Only the separator is consumed
            ("Reasoning.</think>\n\n\nOK", "\nOK"),
            # Output that doesn't start with the separator is left alone
            ("Reasoning.</think>\nOK", "\nOK"),
            ("Reasoning.</think>OK", "OK"),
        ],
    )
    def test_non_streaming(self, parser, output, expected):
        reasoning, content = parser.extract_reasoning(output, None)
        assert reasoning == "Reasoning."
        assert content == expected

    @pytest.mark.parametrize(
        ("chunks", "expected"),
        [
            (["Reasoning.", "</think>", "\n\nOK"], "OK"),
            # The separator is split across deltas
            (["Reasoning.", "</think>", "\n", "\n", "OK"], "OK"),
            (["Reasoning.</think>\n", "\nO", "K"], "OK"),
            (["Reasoning.", "</think>", "\n", "OK"], "\nOK"),
            # A partial separator at the end of the output is kept
            (["Reasoning.", "</think>", "\n"], "\n"),
        ],
    )
    def test_streaming(self, parser, chunks, expected):
        reasoning, content = self._stream(parser, chunks)
        assert reasoning == "Reasoning."
        assert content == expected

    def test_separator_before_tool_call(self, parser):
        text = (
            "Reasoning.</think>\n\n<tool_call>\n<function=bash>\n"
            "<parameter=cmd>ls</parameter>\n</function>\n</tool_call>"
        )
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "bash",
                    "parameters": {
                        "type": "object",
                        "properties": {"cmd": {"type": "string"}},
                    },
                },
            }
        ]
        reasoning, content, tool_calls = parser.parse(
            text, _test_request(tools=tools), enable_auto_tools=True
        )
        assert reasoning == "Reasoning."
        assert content is None
        assert tool_calls is not None and tool_calls[0].name == "bash"


class TestTrailingWhitespaceStripping:
    """When strip_trailing_reasoning_whitespace is True,
    trailing whitespace before </think> must be stripped.

    Models often generate trailing newlines before </think>, and these
    accumulate across multi-turn conversations via a feedback loop.
    """

    @pytest.fixture
    def parser_with_strip(self):
        cfg = dataclasses.replace(
            qwen3_config(),
            strip_trailing_reasoning_whitespace=True,
        )
        return Qwen3Parser(make_mock_tokenizer(_QWEN3_VOCAB), parser_engine_config=cfg)

    def test_non_streaming_trailing_newline(self, parser_with_strip):
        text = "Reasoning here.\n</think>Content."
        reasoning, content = parser_with_strip.extract_reasoning(text, None)
        assert reasoning == "Reasoning here."
        assert content == "Content."

    def test_non_streaming_multiple_trailing_newlines(self, parser_with_strip):
        text = "Reasoning here.\n\n\n</think>Content."
        reasoning, content = parser_with_strip.extract_reasoning(text, None)
        assert reasoning == "Reasoning here."
        assert content == "Content."

    def test_non_streaming_internal_newlines_preserved(self, parser_with_strip):
        text = "Step 1.\n\nStep 2.\n\nStep 3.</think>Answer."
        reasoning, content = parser_with_strip.extract_reasoning(text, None)
        assert reasoning == "Step 1.\n\nStep 2.\n\nStep 3."
        assert content == "Answer."

    def test_non_streaming_only_newlines_becomes_none(self, parser_with_strip):
        text = "\n\n\n</think>Content."
        reasoning, content = parser_with_strip.extract_reasoning(text, None)
        assert reasoning is None
        assert content == "Content."

    def test_streaming_trailing_newline_stripped(self, parser_with_strip):
        reasoning, content = simulate_reasoning_streaming(
            parser_with_strip,
            ["thinking.\n", "</think>", "done"],
            [
                (1,),
                (_THINK_END_ID,),
                (2,),
            ],
        )
        assert reasoning == "thinking."
        assert content == "done"

    def test_streaming_multiple_trailing_newlines_stripped(self, parser_with_strip):
        reasoning, content = simulate_reasoning_streaming(
            parser_with_strip,
            ["thinking.\n", "\n", "\n", "</think>", "done"],
            [
                (1,),
                (2,),
                (3,),
                (_THINK_END_ID,),
                (4,),
            ],
        )
        assert reasoning == "thinking."
        assert content == "done"

    def test_streaming_internal_newlines_preserved(self, parser_with_strip):
        reasoning, content = simulate_reasoning_streaming(
            parser_with_strip,
            ["Step 1.\n", "\nStep 2.\n", "</think>", "Answer"],
            [
                (1,),
                (2,),
                (_THINK_END_ID,),
                (3,),
            ],
        )
        assert reasoning == "Step 1.\n\nStep 2."
        assert content == "Answer"

    def test_streaming_trailing_newlines_before_tool_call(self, parser_with_strip):
        """Trailing newlines before implicit <tool_call> end are stripped."""
        reasoning, content = simulate_reasoning_streaming(
            parser_with_strip,
            ["I'll check.\n\n", "<tool_call>", "<function=test>"],
            [
                (1,),
                (_TOOL_CALL_ID,),
                (2,),
            ],
        )
        assert reasoning == "I'll check."
        assert "<tool_call>" not in reasoning


class TestWhitespaceStrippingDisabled:
    """When strip_trailing_reasoning_whitespace is False,
    trailing whitespace in reasoning must be preserved."""

    @pytest.fixture
    def parser_no_strip(self):
        cfg = dataclasses.replace(
            qwen3_config(),
            strip_trailing_reasoning_whitespace=False,
        )
        return Qwen3Parser(make_mock_tokenizer(_QWEN3_VOCAB), parser_engine_config=cfg)

    def test_non_streaming_preserves_trailing_newline(self, parser_no_strip):
        text = "Reasoning here.\n</think>Content."
        reasoning, content = parser_no_strip.extract_reasoning(text, None)
        assert reasoning == "Reasoning here.\n"
        assert content == "Content."

    def test_streaming_preserves_trailing_newlines(self, parser_no_strip):
        reasoning, content = simulate_reasoning_streaming(
            parser_no_strip,
            ["thinking.\n", "\n", "</think>", "done"],
            [
                (1,),
                (2,),
                (_THINK_END_ID,),
                (3,),
            ],
        )
        assert reasoning == "thinking.\n\n"
        assert content == "done"


class TestThinkingDisabled:
    """When `enable_thinking=False`, the chat template pre-fills a closed
    `<think>\\n\\n</think>\\n\\n` block.  The model output starts in content
    state, so the parser's initial state must be CONTENT — not REASONING.
    """

    def test_thinking_disabled_initial_state_is_content(self, mock_tokenizer):
        p = Qwen3Parser(
            mock_tokenizer,
            chat_template_kwargs={"enable_thinking": False},
        )
        assert p.parser_engine_config.initial_state == ParserState.CONTENT

    def test_thinking_enabled_initial_state_is_reasoning(self, mock_tokenizer):
        p = Qwen3Parser(
            mock_tokenizer,
            chat_template_kwargs={"enable_thinking": True},
        )
        assert p.parser_engine_config.initial_state == ParserState.REASONING

    def test_default_initial_state_is_reasoning(self, mock_tokenizer):
        p = Qwen3Parser(mock_tokenizer)
        assert p.parser_engine_config.initial_state == ParserState.REASONING

    def test_thinking_disabled_streaming_content_only(self, mock_tokenizer):
        """Plain text with thinking disabled must stream as content, not
        reasoning.  Before the fix, the REASONING initial state caused all
        output to be emitted as reasoning chunks."""
        p = Qwen3Parser(
            mock_tokenizer,
            chat_template_kwargs={"enable_thinking": False},
        )
        reasoning, content = simulate_reasoning_streaming(
            p,
            ["The answer", " is 42."],
            [
                (_TEXT_ID,),
                (_TEXT_ID,),
            ],
        )
        assert content == "The answer is 42."
        assert reasoning == ""

    @pytest.mark.parametrize("enable_thinking", [False, None])
    def test_thinking_disabled_non_streaming(self, mock_tokenizer, enable_thinking):
        p = Qwen3Parser(
            mock_tokenizer,
            chat_template_kwargs={"enable_thinking": enable_thinking},
        )
        reasoning, content = p.extract_reasoning("The answer is 42.", None)
        assert reasoning is None
        assert content == "The answer is 42."
