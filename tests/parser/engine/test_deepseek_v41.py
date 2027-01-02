# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

import pytest

from tests.parser.engine.replay_harness import (
    DUMMY_TOOLS,
    MockTokenizer,
    _test_request,
    collect_output,
    replay_streaming,
)
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.exceptions import RetryableRequestError
from vllm.parser.deepseek_v41 import deepseek_v41_config
from vllm.parser.parser_manager import ParserManager

CALLS = (
    '\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="get_weather">\n'
    '<｜DSML｜ parameter name="city" string="true">杭州</｜DSML｜ parameter>\n'
    '<｜DSML｜ parameter name="count" string="false">42</｜DSML｜ parameter>\n'
    '</｜DSML｜ invoke>\n<｜DSML｜ invoke name="add">\n'
    '<｜DSML｜ parameter name="x" string="false">1.5</｜DSML｜ parameter>\n'
    '<｜DSML｜ parameter name="y" string="false">2.25</｜DSML｜ parameter>\n'
    "</｜DSML｜ invoke>\n</｜DSML｜ calls>"
)

# V4's ``tool_calls`` wrapper name with V4.1's spacing (#62051).
V4_NAMED_CALLS = CALLS.replace("｜DSML｜ calls>", "｜DSML｜ tool_calls>")


def tokenizer_for(text, special_calls):
    vocab = {"<think>": 50, "</think>": 51, "<｜User｜>": 54, "<｜Assistant｜>": 55}
    if special_calls:
        vocab |= {"<｜DSML｜ calls>": 52, "</｜DSML｜ calls>": 53}
    tokens: list[tuple[int, str]] = []
    while text:
        special = next((marker for marker in vocab if text.startswith(marker)), None)
        piece = special or text[0]
        tokens.append((vocab[piece] if special else 100 + len(tokens), piece))
        text = text[len(piece) :]
    return MockTokenizer(vocab, tokens), tokens


def parser_for(tokenizer, controls):
    cls = ParserManager.get_parser(
        tool_parser_name="deepseek_v41",
        reasoning_parser_name="deepseek_v41",
        enable_auto_tools=True,
    )
    assert cls is not None
    return cls(tokenizer, chat_template_kwargs=controls)


@pytest.mark.parametrize("thinking", [False, True])
@pytest.mark.parametrize("special_calls", [False, True])
@pytest.mark.parametrize("chunk_size", [1, 7, 10000])
def test_registered_adapters_parse_parallel_calls_across_chunks(
    thinking,
    special_calls,
    chunk_size,
):
    text = ("Plan.</think>" if thinking else "") + "Checking." + CALLS
    tokenizer, tokens = tokenizer_for(text, special_calls)
    parser = parser_for(tokenizer, {"thinking": thinking})
    output = collect_output(
        replay_streaming(
            parser,
            tokens,
            chunk_size=chunk_size,
            finished_on_last=True,
            tools=DUMMY_TOOLS,
            prompt_token_ids=[50 if thinking else 51],
        )
    )
    assert output.reasoning == ("Plan." if thinking else "")
    assert output.content.strip() == "Checking."
    assert [call["name"] for call in output.tool_calls] == ["get_weather", "add"]
    assert [json.loads(call["arguments"]) for call in output.tool_calls] == [
        {"city": "杭州", "count": 42},
        {"x": 1.5, "y": 2.25},
    ]


@pytest.mark.parametrize("thinking", [False, True])
def test_registered_adapters_parse_complete_output(thinking):
    text = ("Plan.</think>" if thinking else "") + CALLS
    tokenizer, tokens = tokenizer_for(text, False)
    parser = parser_for(tokenizer, {"thinking": thinking})
    reasoning, content, calls = parser.parse(
        text,
        _test_request(tools=DUMMY_TOOLS),
        enable_auto_tools=True,
        model_output_token_ids=[tid for tid, _ in tokens],
    )
    assert (reasoning or "") == ("Plan." if thinking else "")
    assert not (content or "").strip()
    assert [call.name for call in calls] == ["get_weather", "add"]
    assert json.loads(calls[0].arguments) == {"city": "杭州", "count": 42}


@pytest.mark.parametrize("thinking", [False, True])
@pytest.mark.parametrize("chunk_size", [1, 7, 10000])
def test_v4_wrapper_name_opens_tool_block(thinking, chunk_size):
    text = ("Plan.</think>" if thinking else "") + "Checking." + V4_NAMED_CALLS
    tokenizer, tokens = tokenizer_for(text, False)
    output = collect_output(
        replay_streaming(
            parser_for(tokenizer, {"thinking": thinking}),
            tokens,
            chunk_size=chunk_size,
            finished_on_last=True,
            tools=DUMMY_TOOLS,
            prompt_token_ids=[50 if thinking else 51],
        )
    )
    reasoning, content, calls = parser_for(tokenizer, {"thinking": thinking}).parse(
        text,
        _test_request(tools=DUMMY_TOOLS),
        enable_auto_tools=True,
        model_output_token_ids=[tid for tid, _ in tokens],
    )
    assert output.reasoning == (reasoning or "") == ("Plan." if thinking else "")
    assert output.content.strip() == (content or "").strip() == "Checking."
    assert [call["name"] for call in output.tool_calls] == ["get_weather", "add"]
    assert [call.name for call in calls] == ["get_weather", "add"]
    assert (
        [json.loads(call["arguments"]) for call in output.tool_calls]
        == [json.loads(call.arguments) for call in calls]
        == [{"city": "杭州", "count": 42}, {"x": 1.5, "y": 2.25}]
    )


def test_v4_wrapper_name_ends_reasoning():
    text = "Plan." + V4_NAMED_CALLS
    tokenizer, tokens = tokenizer_for(text, False)
    output = collect_output(
        replay_streaming(
            parser_for(tokenizer, {"thinking": True}),
            tokens,
            chunk_size=1,
            finished_on_last=True,
            tools=DUMMY_TOOLS,
            prompt_token_ids=[50],
        )
    )
    assert output.reasoning == "Plan."
    assert not output.content.strip()
    assert [call["name"] for call in output.tool_calls] == ["get_weather", "add"]


@pytest.mark.parametrize(
    ("controls", "text", "expected_reasoning", "reasoning_tokens"),
    [
        ({"thinking": False}, "12", "", 0),
        ({"enable_thinking": False}, "12", "", 0),
        ({"thinking": True, "reasoning_effort": "none"}, "12", "", 0),
        ({}, "</think>12", "", 0),
        ({}, "Plan.</think>12", "Plan.", 5),
    ],
)
def test_reasoning_adapter_controls_and_usage(
    controls,
    text,
    expected_reasoning,
    reasoning_tokens,
):
    tokenizer, tokens = tokenizer_for(text, False)
    parser = parser_for(tokenizer, controls)
    output = collect_output(
        replay_streaming(
            parser,
            tokens,
            chunk_size=1,
            finished_on_last=True,
        )
    )
    assert output.reasoning == expected_reasoning
    assert output.content == "12"
    assert (
        parser.reasoning_parser.count_reasoning_tokens([tid for tid, _ in tokens])
        == reasoning_tokens
    )
    assert parser.is_reasoning_end([50, 100, 51])
    assert not parser.is_reasoning_end([51, 100, 50])


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(
    ("prompt_token_ids", "text", "expected_reasoning", "expected_content"),
    [
        # continue_final_message: the current turn already closed reasoning.
        ([54, 100, 55, 50, 101, 51, 102], "12", "", "12"),
        # A closed block in an earlier turn does not end this turn's reasoning.
        (
            [54, 100, 55, 50, 101, 51, 102, 54, 103, 55, 50],
            "Plan.</think>12",
            "Plan.",
            "12",
        ),
    ],
)
def test_prompt_closed_reasoning_is_scoped_to_current_turn(
    streaming,
    prompt_token_ids,
    text,
    expected_reasoning,
    expected_content,
):
    tokenizer, tokens = tokenizer_for(text, False)
    parser = parser_for(tokenizer, {"thinking": True})
    output_ids = [tid for tid, _ in tokens]
    if streaming:
        output = collect_output(
            replay_streaming(
                parser,
                tokens,
                chunk_size=1,
                finished_on_last=True,
                prompt_token_ids=prompt_token_ids,
            )
        )
        reasoning, content = output.reasoning, output.content
    else:
        parser.set_prompt_token_ids(prompt_token_ids)
        reasoning, content, _ = parser.parse(
            text, _test_request(), model_output_token_ids=output_ids
        )
    assert (reasoning or "") == expected_reasoning
    assert content == expected_content
    assert (parser.reasoning_parser.count_reasoning_tokens(output_ids) == 0) == (
        not expected_reasoning
    )


def test_python_argument_conversion_and_partial_values():
    converter = deepseek_v41_config().arg_converter
    assert converter is not None
    raw = (
        '<｜DSML｜ parameter name="object" string="false">'
        '{"a": [true, null]}</｜DSML｜ parameter>'
        '<｜DSML｜ parameter name="bad" string="false">[broken</｜DSML｜ parameter>'
        '<｜DSML｜ parameter name="bare">7</｜DSML｜ parameter>'
        '<｜DSML｜ parameter name="text" string="true">  a<b'
    )
    assert json.loads(converter(raw, True)) == {
        "object": {"a": [True, None]},
        "bad": "[broken",
        "bare": 7,
        "text": "  a<b",
    }


@pytest.mark.parametrize(
    "partial_tag", ['<｜DSML｜ parameter name="j', "<｜DSML｜ parameter na"]
)
def test_partial_tag_after_gt_is_held_back(partial_tag):
    config = deepseek_v41_config()
    assert config.arg_converter is not None
    assert config.arg_value_extender is not None
    raw = '<｜DSML｜ parameter name="k" string="true">a > b' + partial_tag
    assert json.loads(config.arg_converter(raw, True)) == {"k": "a > b"}
    assert config.arg_value_extender(raw) is None


def test_long_string_argument_streams_before_close():
    # Regression for #52846: a string body has no ">" so it used to be
    # buffered until the closing parameter tag arrived.
    body = "A" * 4096
    text = (
        '<｜DSML｜ calls>\n<｜DSML｜ invoke name="emit">\n'
        f'<｜DSML｜ parameter name="text" string="true">{body}'
        "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>"
    )
    tools = [
        {
            "type": "function",
            "function": {
                "name": "emit",
                "parameters": {
                    "type": "object",
                    "properties": {"text": {"type": "string"}},
                },
            },
        }
    ]
    tokenizer, tokens = tokenizer_for(text, False)
    parser = parser_for(tokenizer, {"thinking": False})
    results = replay_streaming(
        parser, tokens, chunk_size=32, finished_on_last=True, tools=tools
    )
    arg_chunks = [
        tool_call.function.arguments
        for result in results
        if result
        for tool_call in result.tool_calls or []
        if tool_call.function and tool_call.function.arguments
    ]
    assert len(arg_chunks) > len(body) // 64
    assert json.loads("".join(arg_chunks)) == {"text": body}


def _dsml_atom_tokenizer(segments: list[tuple[str, bool]]):
    """Build a MockTokenizer where segments with genuine=True emit the dedicated
    ``｜DSML｜`` token ID (56), while genuine=False splits it into character
    tokens (plain-text BPE prose)."""
    vocab = {
        "<think>": 50,
        "</think>": 51,
        "<｜User｜>": 54,
        "<｜Assistant｜>": 55,
        "｜DSML｜": 56,
    }
    tokens: list[tuple[int, str]] = []
    next_id = 100
    for text, genuine in segments:
        i = 0
        while i < len(text):
            if text.startswith("<think>", i):
                tokens.append((50, "<think>"))
                i += len("<think>")
            elif text.startswith("</think>", i):
                tokens.append((51, "</think>"))
                i += len("</think>")
            elif genuine and text.startswith("｜DSML｜", i):
                tokens.append((56, "｜DSML｜"))
                i += len("｜DSML｜")
            else:
                tokens.append((next_id, text[i]))
                next_id += 1
                i += 1
    full_text = "".join(t for t, _ in segments)
    tokenizer = MockTokenizer(vocab, tokens)
    # Match DeepSeek-V4.1's real tokenizer where ``｜DSML｜`` (128825) is an
    # added token with ``special=False`` so it is not in ``all_special_tokens``.
    tokenizer._all_special_tokens = [k for k in vocab if k != "｜DSML｜"]
    return tokenizer, tokens, full_text


@pytest.mark.parametrize("chunk_size", [1, 7, 10000])
@pytest.mark.parametrize(
    "raw",
    [
        "</think>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
        (
            '</think><｜DSML｜ parameter name="timeout_ms" string="false">'
            "5000</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>"
        ),
        (
            '</think><｜DSML｜ parameter name="content" string="true">abc'
            "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n"
            '<｜DSML｜ invoke name="get_weather">\n'
            '<｜DSML｜ parameter name="city" string="true">Hangzhou'
            "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>"
        ),
        (
            '</think><｜DSML｜ calls>\n<｜DSML｜ invoke name="get_weather">\n'
            '<｜DSML｜ parameter name="city" string="true">Hangzhou'
            "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n"
            '<｜DSML｜ parameter name="content" string="true">orphan2'
            "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>"
        ),
    ],
)
def test_orphan_genuine_dsml_raises_retryable_error(chunk_size, raw):
    """Genuine DSML-token orphan closers and headless parameters must raise
    RetryableRequestError instead of leaking raw markup with finish_reason=stop."""
    tokenizer, tokens, text = _dsml_atom_tokenizer([(raw, True)])
    parser = parser_for(tokenizer, {"thinking": True})
    with pytest.raises(RetryableRequestError) as stream_exc:
        collect_output(
            replay_streaming(
                parser,
                tokens,
                chunk_size=chunk_size,
                finished_on_last=True,
                tools=DUMMY_TOOLS,
                prompt_token_ids=[50],
            )
        )
    assert stream_exc.value.status_code == 503

    parser_full = parser_for(tokenizer, {"thinking": True})
    parser_full.set_prompt_token_ids([50])
    with pytest.raises(RetryableRequestError) as full_exc:
        parser_full.parse(
            text,
            _test_request(tools=DUMMY_TOOLS),
            enable_auto_tools=True,
            model_output_token_ids=[tid for tid, _ in tokens],
        )
    assert full_exc.value.status_code == 503


@pytest.mark.parametrize("chunk_size", [1, 7, 10000])
def test_plain_text_dsml_prose_is_preserved_even_before_genuine_call(chunk_size):
    """Plain-text BPE mentions of DSML closing tags must stay content verbatim
    without false-positive RetryableRequestError, even when followed by a real
    DSML-token tool call later in the same response."""
    prose = "Example closer: </｜DSML｜ invoke>\n</｜DSML｜ calls>\n"
    tokenizer, tokens, text = _dsml_atom_tokenizer(
        [("Plan.</think>", True), (prose, False), (CALLS, True)]
    )
    parser = parser_for(tokenizer, {"thinking": True})
    out = collect_output(
        replay_streaming(
            parser,
            tokens,
            chunk_size=chunk_size,
            finished_on_last=True,
            tools=DUMMY_TOOLS,
            prompt_token_ids=[50],
        )
    )
    assert out.reasoning == "Plan."
    assert out.content.strip() == prose.strip()
    assert [c["name"] for c in out.tool_calls] == ["get_weather", "add"]

    parser_full = parser_for(tokenizer, {"thinking": True})
    parser_full.set_prompt_token_ids([50])
    reasoning, content, calls = parser_full.parse(
        text,
        _test_request(tools=DUMMY_TOOLS),
        enable_auto_tools=True,
        model_output_token_ids=[tid for tid, _ in tokens],
    )
    assert reasoning == "Plan."
    assert (content or "").strip() == prose.strip()
    assert [c.name for c in calls or []] == ["get_weather", "add"]


def test_orphan_dsml_ignored_when_tools_disabled():
    """tool_choice='none' and tool-less requests must never raise on orphan DSML."""
    raw = "</think>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>"
    tokenizer, tokens, text = _dsml_atom_tokenizer([(raw, True)])
    output_ids = [tid for tid, _ in tokens]

    req_none = ChatCompletionRequest(
        model="test-model",
        messages=[{"role": "user", "content": "hi"}],
        tools=DUMMY_TOOLS,
        tool_choice="none",
    )
    p_none = parser_for(tokenizer, {"thinking": True})
    p_none.set_prompt_token_ids([50])
    _, content_none, calls_none = p_none.parse(
        text, req_none, enable_auto_tools=True, model_output_token_ids=output_ids
    )
    assert "</｜DSML｜ invoke>" in (content_none or "")
    assert not calls_none

    req_no_tools = _test_request(tools=None)
    p_no_tools = parser_for(tokenizer, {"thinking": True})
    p_no_tools.set_prompt_token_ids([50])
    _, content_no_tools, calls_no_tools = p_no_tools.parse(
        text, req_no_tools, enable_auto_tools=True, model_output_token_ids=output_ids
    )
    assert "</｜DSML｜ invoke>" in (content_no_tools or "")
    assert not calls_no_tools


@pytest.mark.parametrize("chunk_size", [1, 7, 10000])
@pytest.mark.parametrize(
    ("opener", "closer"),
    [
        ("<｜DSML｜ tool_calls>", "</｜DSML｜ tool_calls>"),
        ("<｜DSML｜tool_calls>", "</｜DSML｜tool_calls>"),
        ("<｜DSML｜ tool_call>", "</｜DSML｜ tool_call>"),
        ("<｜DSML｜tool_call>", "</｜DSML｜tool_call>"),
    ],
)
def test_drifted_wrapper_variants_parse_without_leaking_closers(
    chunk_size, opener, closer
):
    raw = (
        f"Plan.</think>Checking.{opener}\n"
        '<｜DSML｜ invoke name="get_weather">\n'
        '<｜DSML｜ parameter name="city" string="true">Hangzhou</｜DSML｜ parameter>\n'
        f"</｜DSML｜ invoke>\n{closer}"
    )
    tokenizer, tokens, text = _dsml_atom_tokenizer([(raw, True)])
    out = collect_output(
        replay_streaming(
            parser_for(tokenizer, {"thinking": True}),
            tokens,
            chunk_size=chunk_size,
            finished_on_last=True,
            tools=DUMMY_TOOLS,
            prompt_token_ids=[50],
        )
    )
    assert out.reasoning == "Plan."
    assert out.content.strip() == "Checking."
    assert [c["name"] for c in out.tool_calls] == ["get_weather"]

    p_full = parser_for(tokenizer, {"thinking": True})
    p_full.set_prompt_token_ids([50])
    reasoning, content, calls = p_full.parse(
        text,
        _test_request(tools=DUMMY_TOOLS),
        enable_auto_tools=True,
        model_output_token_ids=[tid for tid, _ in tokens],
    )
    assert reasoning == "Plan."
    assert (content or "").strip() == "Checking."
    assert [c.name for c in calls or []] == ["get_weather"]


def test_stray_closers_absorbed_in_reasoning_and_after_valid_call():
    # Stray genuine closer inside <think> is absorbed instead of leaking
    raw_reason = "Thinking </｜DSML｜ invoke> ok.</think>Final answer."
    tok_r, tokens_r, _ = _dsml_atom_tokenizer([(raw_reason, True)])
    out_r = collect_output(
        replay_streaming(
            parser_for(tok_r, {"thinking": True}),
            tokens_r,
            chunk_size=1,
            finished_on_last=True,
            tools=DUMMY_TOOLS,
            prompt_token_ids=[50],
        )
    )
    assert "</｜DSML｜ invoke>" not in out_r.reasoning
    assert out_r.content == "Final answer."
    assert out_r.tool_calls == []

    # Redundant closers after a valid call stay dropped in TOOL_BETWEEN
    raw_after = CALLS + "\n</｜DSML｜ invoke>\n</｜DSML｜ parameter>\n</｜DSML｜ calls>"
    tok_a, tokens_a, _ = _dsml_atom_tokenizer([("</think>" + raw_after, True)])
    out_a = collect_output(
        replay_streaming(
            parser_for(tok_a, {"thinking": True}),
            tokens_a,
            chunk_size=7,
            finished_on_last=True,
            tools=DUMMY_TOOLS,
            prompt_token_ids=[50],
        )
    )
    assert not out_a.content.strip()
    assert [c["name"] for c in out_a.tool_calls] == ["get_weather", "add"]
