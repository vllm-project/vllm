# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for https://github.com/vllm-project/vllm/issues/74696.

When tool calls are not returned — `tool_choice="none"`, or `tool_choice=None`
with no `tools` (the spec default in that case) — engine-based parsers used
to consume the tool-call markup, so its text ended up in neither `content`
nor `tool_calls`. The generated text must instead stay in `content` verbatim,
matching legacy parsers, on both the streaming and non-streaming paths.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from tests.parser.engine.replay_harness import DUMMY_TOOLS, make_mock_tokenizer
from tests.parser.engine.trace_builder import build_samples
from vllm.entrypoints.openai.chat_completion.message_assembly import (
    assemble_chat_message_fields,
)
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.chat_completion.stream_processor import ChatStreamProcessor
from vllm.parser.abstract_parser import DelegatingParser
from vllm.parser.parser_manager import ParserManager
from vllm.reasoning.basic_parsers import BaseThinkingReasoningParser
from vllm.tool_parsers.hermes_tool_parser import Hermes2ProToolParser

# Engine parser name -> trace_builder sample family.
ENGINE_PARSERS = {"glm47": "glm47_moe", "deepseek_v41": "deepseek_v41"}
SAMPLE_SCENARIOS = ("think-content-tool", "tool-only")

# (label, tools, tool_choice): "none" with tools, and null without tools.
NO_TOOL_CALL_CASES = [("none-with-tools", True, "none"), ("null-no-tools", False, None)]


def _engine_parser_cls(name: str, tokenizer) -> type[DelegatingParser]:
    return ParserManager.get_parser(
        tool_parser_name=name,
        reasoning_parser_name=name,
        enable_auto_tools=True,
        tokenizer=tokenizer,
        model_name="m",
    )


def _request(tools: list | None, tool_choice) -> ChatCompletionRequest:
    request = ChatCompletionRequest(
        model="m", messages=[{"role": "user", "content": "hi"}], tools=tools
    )
    # Assign directly to bypass the API-level validator, so the parser sees
    # the raw tool_choice (as internal callers can produce).
    request.tool_choice = tool_choice
    return request


def _sample(engine_family: str, scenario: str):
    return next(
        s for s in build_samples(engine_family) if s.id.endswith(f"-{scenario}")
    )


def _after_reasoning_text(parser: DelegatingParser, sample) -> str:
    """The raw generated text after the reasoning block (tool markup kept)."""
    cfg = parser._tool_parser._parser_engine.parser_engine_config
    full_text = "".join(text for _, text in sample.tokens)
    reasoning = sample.expected_reasoning or ""
    think_end = cfg.terminal_literal("THINK_END") or ""
    idx = full_text.find(reasoning)
    after = full_text[idx + len(reasoning) :] if idx >= 0 else full_text
    if think_end:
        pos = after.find(think_end)
        if pos >= 0:
            after = after[pos + len(think_end) :]
    return after


def _stream(request, parser_cls, tokenizer, sample, tokens=None):
    """Feed the sample through ChatStreamProcessor, return (content, n_tool_deltas)."""
    tokens = tokens if tokens is not None else sample.tokens
    parser = parser_cls(tokenizer, request.tools, chat_template_kwargs={})
    processor = ChatStreamProcessor(
        request, parser, enable_auto_tools=True, parser_cls=parser_cls
    )
    content, n_tool_deltas = "", 0
    for i, (tid, text) in enumerate(tokens):
        finish = "length" if i == len(tokens) - 1 else None
        step = processor.step(
            text, [tid], finish, (sample.prompt_token_ids or []) if i == 0 else None
        )
        if step.delta is not None:
            content += step.delta.content or ""
            n_tool_deltas += len(step.delta.tool_calls or [])
    return content, n_tool_deltas


def _batch(request, parser_cls, tokenizer, sample):
    """Run Parser.parse + assemble_chat_message_fields on the full text."""
    full_text = "".join(text for _, text in sample.tokens)
    all_ids = [tid for tid, _ in sample.tokens]
    parser = parser_cls(tokenizer, request.tools, chat_template_kwargs={})
    reasoning, content, tool_calls = parser.parse(
        full_text, request, enable_auto_tools=True, model_output_token_ids=all_ids
    )
    return assemble_chat_message_fields(
        request, reasoning, content, tool_calls,
        enable_auto_tools=True, parser_cls=parser_cls,
    )


@pytest.mark.parametrize("parser_name", list(ENGINE_PARSERS))
@pytest.mark.parametrize("scenario", SAMPLE_SCENARIOS)
@pytest.mark.parametrize("label,with_tools,tool_choice", NO_TOOL_CALL_CASES)
def test_no_tool_calls_returned_preserves_text_non_streaming(
    parser_name, scenario, label, with_tools, tool_choice
):
    sample = _sample(ENGINE_PARSERS[parser_name], scenario)
    tokenizer = make_mock_tokenizer(sample)
    parser_cls = _engine_parser_cls(parser_name, tokenizer)
    tools = sample.tools if with_tools else None
    request = _request(tools, tool_choice)

    fields = _batch(request, parser_cls, tokenizer, sample)
    parser = parser_cls(tokenizer, tools, chat_template_kwargs={})

    assert fields.tool_calls == []
    # Character conservation: the whole post-reasoning text, tool-call markup
    # included, is returned as content.
    assert fields.content == _after_reasoning_text(parser, sample)


@pytest.mark.parametrize("parser_name", list(ENGINE_PARSERS))
@pytest.mark.parametrize("scenario", SAMPLE_SCENARIOS)
@pytest.mark.parametrize("label,with_tools,tool_choice", NO_TOOL_CALL_CASES)
def test_no_tool_calls_returned_preserves_text_streaming(
    parser_name, scenario, label, with_tools, tool_choice
):
    sample = _sample(ENGINE_PARSERS[parser_name], scenario)
    tokenizer = make_mock_tokenizer(sample)
    parser_cls = _engine_parser_cls(parser_name, tokenizer)
    tools = sample.tools if with_tools else None
    request = _request(tools, tool_choice)

    content, n_tool_deltas = _stream(request, parser_cls, tokenizer, sample)
    parser = parser_cls(tokenizer, tools, chat_template_kwargs={})

    assert n_tool_deltas == 0
    expected = _after_reasoning_text(parser, sample)
    # Streaming and non-streaming agree, and no text is dropped.
    assert content == expected
    fields = _batch(request, parser_cls, tokenizer, sample)
    assert fields.tool_calls == []
    assert fields.content == content


@pytest.mark.parametrize("parser_name", list(ENGINE_PARSERS))
def test_truncated_tool_call_text_is_not_dropped_streaming(parser_name):
    """A tool-call span cut off by max_tokens is preserved as content too."""
    sample = _sample(ENGINE_PARSERS[parser_name], "tool-only")
    tokenizer = make_mock_tokenizer(sample)
    parser_cls = _engine_parser_cls(parser_name, tokenizer)
    request = _request(sample.tools, "none")

    tokens = sample.tokens[: len(sample.tokens) // 2]
    content, n_tool_deltas = _stream(request, parser_cls, tokenizer, sample, tokens)
    expected_prefix = "".join(text for _, text in tokens)
    # The reasoning engine consumes a leading think-end marker.
    parser = parser_cls(tokenizer, request.tools, chat_template_kwargs={})
    think_end = (
        parser._tool_parser._parser_engine.parser_engine_config.terminal_literal(
            "THINK_END"
        )
        or ""
    )
    if think_end and expected_prefix.startswith(think_end):
        expected_prefix = expected_prefix[len(think_end) :]

    assert n_tool_deltas == 0
    assert content == expected_prefix


@pytest.mark.parametrize("parser_name", list(ENGINE_PARSERS))
@pytest.mark.parametrize("scenario", SAMPLE_SCENARIOS)
def test_auto_tool_choice_still_extracts(parser_name, scenario):
    """Control: tool_choice="auto" with tools is unaffected by the fix."""
    sample = _sample(ENGINE_PARSERS[parser_name], scenario)
    tokenizer = make_mock_tokenizer(sample)
    parser_cls = _engine_parser_cls(parser_name, tokenizer)
    request = _request(sample.tools, "auto")

    fields = _batch(request, parser_cls, tokenizer, sample)
    assert [tc.function.name for tc in fields.tool_calls] == [
        tc["name"] for tc in sample.expected_tool_calls
    ]
    content, n_tool_deltas = _stream(request, parser_cls, tokenizer, sample)
    assert n_tool_deltas > 0
    assert content == (fields.content or "")


class _ThinkParser(BaseThinkingReasoningParser):
    @property
    def start_token(self) -> str:
        return "<|start|>think"

    @property
    def end_token(self) -> str:
        return "<|end|>"


def test_legacy_parser_none_keeps_tool_text():
    """Legacy (non-engine) parsers already kept the markup; engine-based
    parsers must match them for tool_choice="none"."""

    class LegacyParser(DelegatingParser):
        reasoning_parser_cls = _ThinkParser
        tool_parser_cls = Hermes2ProToolParser

    vocab = {
        "<|start|>think": 100,
        "<|end|>": 101,
        "<tool_call>": 102,
        "</tool_call>": 103,
    }
    tokenizer = MagicMock()
    tokenizer.get_vocab.return_value = vocab
    tokenizer.all_special_tokens = list(vocab)
    tokenizer.all_special_ids = list(vocab.values())

    tool_markup = (
        '<tool_call>\n{"name": "get_weather", '
        '"arguments": {"city": "Dallas"}}\n</tool_call>'
    )
    text = f"<|start|>thinkplan<|end|>Hello.{tool_markup}"
    tools = DUMMY_TOOLS
    request = _request(tools, "none")

    parser = LegacyParser(tokenizer, tools)
    reasoning, content, tool_calls = parser.parse(text, request, enable_auto_tools=True)
    assert tool_calls == []
    assert content == f"Hello.{tool_markup}"

    # Streaming: one delta for the whole output (token boundaries are
    # irrelevant for the legacy branch, which passes delta_text through).
    streaming_parser = LegacyParser(tokenizer, tools)
    delta = streaming_parser.parse_delta(
        text, [], request, prompt_token_ids=[0], finished=True
    )
    assert delta is not None
    assert delta.tool_calls == []
    assert delta.content == text  # raw passthrough after reasoning handling
