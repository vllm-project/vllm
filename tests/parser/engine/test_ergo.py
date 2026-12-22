# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo output parsing of `<ctrl1>`/`<ctrl2>` reasoning and `<ctrl3>` JSON
`<ctrl4>` tool calls, and the grammars that constrain them."""

import json

import pytest

from tests.tokenizers_.test_ergo import ctrl, make_ergo_tokenizer
from vllm.config import StructuredOutputsConfig, VllmConfig
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.parser.ergo import ErgoParser
from vllm.parser.parser_manager import ParserManager
from vllm.tokenizers.ergo import ErgoTokenizer
from vllm.v1.structured_output.backend_types import StructuredOutputOptions
from vllm.v1.structured_output.backend_xgrammar import (
    XgrammarBackend,
    validate_xgrammar_grammar,
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "f",
            "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}},
        },
    }
]


@pytest.fixture(scope="module")
def tokenizer(tmp_path_factory) -> ErgoTokenizer:
    return make_ergo_tokenizer(tmp_path_factory.mktemp("ergo"))


def _output_ids(tokenizer: ErgoTokenizer, *parts: str | int) -> list[int]:
    ids: list[int] = []
    for part in parts:
        if isinstance(part, int):
            ids.append(ctrl(tokenizer, part))
        else:
            ids += tokenizer.encode(part)
    return ids


def _request(**kwargs) -> ChatCompletionRequest:
    return ChatCompletionRequest.model_validate(
        {"model": "ergo", "messages": [{"role": "user", "content": "hi"}], **kwargs}
    )


def _stream(parser: ErgoParser, tokenizer, ids, request, prompt_token_ids=None):
    reasoning, content = "", ""
    calls: dict[int, dict[str, str]] = {}
    for i, token_id in enumerate(ids):
        delta = parser.parse_delta(
            tokenizer.decode([token_id]),
            [token_id],
            request,
            prompt_token_ids,
            finished=i == len(ids) - 1,
        )
        if delta is None:
            continue
        reasoning += delta.reasoning or ""
        content += delta.content or ""
        for call in delta.tool_calls or []:
            entry = calls.setdefault(call.index, {"name": "", "arguments": ""})
            assert call.function is not None
            entry["name"] += call.function.name or ""
            entry["arguments"] += call.function.arguments or ""
    return reasoning, content, list(calls.values())


@pytest.mark.parametrize("streaming", [False, True])
def test_reasoning_content_and_tool_call(tokenizer, streaming):
    ids = _output_ids(
        tokenizer, "the quick", 2, "now", 3, '{"name":"f","arguments":{"x":1}}', 4
    )
    request = _request(tools=TOOLS)
    parser = ErgoParser(tokenizer, request.tools)
    if streaming:
        reasoning, content, calls = _stream(parser, tokenizer, ids, request)
    else:
        reasoning, content, tool_calls = parser.parse(
            tokenizer.decode(ids),
            request,
            enable_auto_tools=True,
            model_output_token_ids=ids,
        )
        calls = [{"name": c.name, "arguments": c.arguments} for c in tool_calls or []]
    assert reasoning == "the quick"
    assert content == "now"
    assert calls == [{"name": "f", "arguments": '{"x":1}'}]


@pytest.mark.parametrize("content", ["x = 1\\n", "x = 1\\n" * 2000])
def test_tool_call_arguments_stream_as_generated(tokenizer, content):
    args = f'{{"path": "a.py","content":"{content}"}}'
    ids = _output_ids(tokenizer, 2, 3, f'{{"name":"f","arguments":{args}}}', 4)
    request = _request(tools=TOOLS)
    parser = ErgoParser(tokenizer, request.tools)
    deltas = []
    for i, token_id in enumerate(ids):
        delta = parser.parse_delta(
            tokenizer.decode([token_id]),
            [token_id],
            request,
            None,
            finished=i == len(ids) - 1,
        )
        for call in (delta and delta.tool_calls) or []:
            if call.function and call.function.arguments:
                deltas.append(call.function.arguments)
    assert len(deltas) > 1
    assert "".join(deltas) == args


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ('{"x":"5","path":"a.py"}', '{"x":"5","path":"a.py"}'),
        ('{"path":"a.py","x":"5"}', '{"path":"a.py","x":"5"}'),
        ('{"x":"5"}', '{"x": 5}'),
    ],
)
def test_schema_coercion_keeps_streamed_arguments_complete(tokenizer, args, expected):
    ids = _output_ids(tokenizer, 2, 3, f'{{"name":"f","arguments":{args}}}', 4)
    request = _request(tools=TOOLS)
    parser = ErgoParser(tokenizer, request.tools)
    _, _, calls = _stream(parser, tokenizer, ids, request)
    assert calls == [{"name": "f", "arguments": expected}]


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(
    ("prompt_tail", "expected"), [((1,), ("brown", "")), ((1, 2), ("", "brown"))]
)
def test_prompt_tail_picks_reasoning_or_content(
    tokenizer, streaming, prompt_tail, expected
):
    """Output after an open `<ctrl1>` is reasoning; after a closed `<ctrl2>`
    (thinking off or a continued final message), it is content."""
    prompt = _output_ids(tokenizer, "User", 0, "hi", 100, "\nAssistant", 0)
    prompt += _output_ids(tokenizer, *prompt_tail)
    ids = _output_ids(tokenizer, "brown")
    request = _request()
    parser = ErgoParser(tokenizer, None)
    if streaming:
        reasoning, content, _ = _stream(parser, tokenizer, ids, request, prompt)
    else:
        parser.set_prompt_token_ids(prompt)
        reasoning, content, _ = parser.parse(
            tokenizer.decode(ids), request, model_output_token_ids=ids
        )
    assert (reasoning or "", content or "") == expected


def test_reasoning_end_detection_matches_extraction(tokenizer):
    parser = ErgoParser(tokenizer, None)
    assert not parser.is_reasoning_end(_output_ids(tokenizer, 0, 1, "brown"))
    assert parser.is_reasoning_end(_output_ids(tokenizer, 0, 1, "brown", 2))


STRICT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "f",
            "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}},
            "strict": True,
        },
    },
    {"type": "function", "function": {"name": "g", "parameters": {"type": "object"}}},
]
CALL = '{"name":"f","arguments":{"x":1}}'


def _constrained(
    tokenizer: ErgoTokenizer, tools=STRICT_TOOLS, tool_strict_level=None, **kwargs
):
    """The server-adjusted request and the grammar the engine compiles for it."""
    request = _request(tools=tools, **kwargs)
    parser_cls = ParserManager.get_parser(
        tool_parser_name="ergo",
        reasoning_parser_name="ergo",
        enable_auto_tools=True,
        tool_strict_level=tool_strict_level,
        tokenizer=tokenizer,
    )
    assert parser_cls is not None
    parser = parser_cls(tokenizer, request.tools, chat_template_kwargs={})
    request = parser.adjust_request(request)
    sampling_params = request.to_sampling_params(16, {})
    structured_outputs = sampling_params.structured_outputs
    if structured_outputs is None:
        return request, None
    validate_xgrammar_grammar(sampling_params)
    backend = XgrammarBackend(
        VllmConfig(structured_outputs_config=StructuredOutputsConfig()),
        tokenizer=tokenizer,
        vocab_size=tokenizer.vocab_size,
    )
    assert structured_outputs.structural_tag is not None
    grammar = backend.compile_grammar(
        StructuredOutputOptions.STRUCTURAL_TAG, structured_outputs.structural_tag
    )
    return request, grammar


def _accepts(grammar, ids: list[int]) -> bool:
    accepted = grammar.accept_tokens("r", ids)
    grammar.reset()
    return accepted


@pytest.mark.parametrize(
    "tool_choice", ["required", {"type": "function", "function": {"name": "f"}}]
)
def test_forced_tool_call_is_constrained_to_the_native_format(tokenizer, tool_choice):
    """The grammar forces native `<ctrl3>` calls the parser reads back."""
    request, grammar = _constrained(tokenizer, tool_choice=tool_choice)
    assert grammar is not None
    call = _output_ids(tokenizer, 3, CALL, 4)
    stop = _output_ids(tokenizer, 100)
    assert _accepts(grammar, call + stop)
    assert _accepts(grammar, call + call + _output_ids(tokenizer, "now", 100))

    output = _output_ids(tokenizer, "the quick", 2) + call
    _, content, tool_calls = ErgoParser(tokenizer, request.tools).parse(
        tokenizer.decode(output),
        request,
        enable_auto_tools=True,
        model_output_token_ids=output,
    )
    assert [(c.name, c.arguments) for c in tool_calls or []] == [("f", '{"x":1}')]
    assert not content

    for rejected in (
        _output_ids(tokenizer, "now", 3),
        _output_ids(tokenizer, 3, '{"name":"f","arguments":{"x":"a"}}'),
        _output_ids(tokenizer, 3, CALL, 100),
        stop,
    ):
        assert not _accepts(grammar, rejected)
    named = not isinstance(tool_choice, str)
    assert _accepts(grammar, _output_ids(tokenizer, 3, '{"name":"g"')) != named


def test_parallel_tool_calls_false_allows_one_call(tokenizer):
    _, grammar = _constrained(
        tokenizer, tool_choice="required", parallel_tool_calls=False
    )
    assert grammar is not None
    call = _output_ids(tokenizer, 3, CALL, 4)
    assert _accepts(grammar, call + _output_ids(tokenizer, 100))
    assert not _accepts(grammar, call + call)


@pytest.mark.parametrize("tools", [TOOLS, STRICT_TOOLS])
def test_auto_holds_calls_to_declared_tools(tokenizer, tools):
    """`auto` holds call names to the tools; only strict tools pin arguments."""
    _, grammar = _constrained(tokenizer, tools=tools, tool_choice="auto")
    assert grammar is not None
    assert _accepts(grammar, _output_ids(tokenizer, "now", 100))
    assert _accepts(grammar, _output_ids(tokenizer, "now", 3, CALL, 4, "now", 100))
    assert not _accepts(grammar, _output_ids(tokenizer, 3, '{"name":"h"'))
    free_args = _output_ids(tokenizer, 3, '{"name":"f","arguments":{"x":"a"}}', 4)
    assert _accepts(grammar, free_args) == (tools is TOOLS)


def test_strict_tool_without_parameters_still_takes_an_object(tokenizer):
    tools = [
        {
            "type": "function",
            "function": {"name": "e", "parameters": {}, "strict": True},
        }
    ]
    _, grammar = _constrained(tokenizer, tools=tools, tool_choice="required")
    assert grammar is not None
    prefix = '{"name":"e","arguments":'
    assert _accepts(grammar, _output_ids(tokenizer, 3, prefix + "{}}", 4))
    assert not _accepts(grammar, _output_ids(tokenizer, 3, prefix + "1"))


def test_text_between_calls_rejects_other_control_ids(tokenizer):
    _, grammar = _constrained(tokenizer, tool_choice="auto")
    assert grammar is not None
    for n in (0, 1, 4):
        assert not _accepts(grammar, _output_ids(tokenizer, "now", n))


def test_content_can_close_reasoning_again(tokenizer):
    """A model that kept reasoning in content ends it with a second `<ctrl2>`:
    the grammar admits it and the parser hides it."""
    request, grammar = _constrained(tokenizer, tool_choice="auto")
    assert grammar is not None
    visible = _output_ids(tokenizer, "now", 2, "brown", 3, CALL, 4)
    assert _accepts(grammar, visible + _output_ids(tokenizer, 100))

    output = _output_ids(tokenizer, "the quick", 2) + visible
    reasoning, content, tool_calls = ErgoParser(tokenizer, request.tools).parse(
        tokenizer.decode(output),
        request,
        enable_auto_tools=True,
        model_output_token_ids=output,
    )
    assert (reasoning, content) == ("the quick", "nowbrown")
    assert [(c.name, c.arguments) for c in tool_calls or []] == [("f", '{"x":1}')]


def test_parameter_level_refuses_a_broken_key_where_it_breaks(tokenizer):
    """At `function` an argument key is free text, so a broken closing quote is
    refused only when the call ends; `parameter` refuses it where it breaks."""
    broken = _output_ids(tokenizer, 3, '{"name":"f","arguments":{"x\\":1}}')
    _, function = _constrained(tokenizer, tools=TOOLS, tool_choice="auto")
    _, parameter = _constrained(
        tokenizer, tools=TOOLS, tool_choice="auto", tool_strict_level="parameter"
    )
    assert function is not None and parameter is not None
    assert _accepts(function, broken)
    assert not _accepts(function, broken + _output_ids(tokenizer, 4))
    assert not _accepts(parameter, broken)
    assert _accepts(parameter, _output_ids(tokenizer, 3, CALL, 4, 100))


@pytest.mark.parametrize("shape", ["member_before_arguments", "many_members"])
def test_tool_call_argument_scan_grows_linearly(tokenizer, monkeypatch, shape):
    import vllm.parser.ergo as ergo_module
    from vllm.parser.engine.parser_engine import ParserEngine
    from vllm.parser.utils import JsonMemberScan

    work = 0
    extract = ergo_module.extract_json_member_object
    safe_prefix = ParserEngine._safe_arg_prefix
    feed = JsonMemberScan.feed

    def counting_extract(raw, key):
        nonlocal work
        work += len(raw)
        return extract(raw, key)

    def counting_safe_prefix(json_str, string_keys=None):
        nonlocal work
        work += len(json_str)
        return safe_prefix(json_str, string_keys)

    def counting_feed(scan, text):
        nonlocal work
        work += len(text)
        return feed(scan, text)

    monkeypatch.setattr(ergo_module, "extract_json_member_object", counting_extract)
    monkeypatch.setattr(
        ParserEngine, "_safe_arg_prefix", staticmethod(counting_safe_prefix)
    )
    monkeypatch.setattr(JsonMemberScan, "feed", counting_feed)

    def scan_work(n: int) -> int:
        nonlocal work
        if shape == "many_members":
            body = {"name": "f", "arguments": {f"k{i}": i for i in range(n // 10)}}
        else:
            body = {"name": "f", "note": "x = 1\n" * (n // 6), "arguments": {"x": 1}}
        ids = _output_ids(tokenizer, 2, 3, json.dumps(body), 4)
        request = _request(tools=TOOLS)
        work = 0
        _stream(ErgoParser(tokenizer, request.tools), tokenizer, ids, request)
        return work

    # 4x the length: about 4x the work when linear, 16x when quadratic.
    assert scan_work(8000) < 6 * scan_work(2000)
