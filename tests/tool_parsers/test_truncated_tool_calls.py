# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.parser.parser_manager import ParserManager
from vllm.tokenizers import get_tokenizer

_QWEN = (
    "<tool_call>\n<function=get_weather><parameter=city>Paris</parameter>"
    "<parameter=unit>Use </tool_call>"
)
_CITY = "<arg_key>city</arg_key><arg_value>Paris</arg_value>"
_HERMES = '<tool_call>\n{"name":"get_weather","arguments":{"city":"Paris"}'


def _setup_parser(name, model, reasoning_parser):
    tokenizer = get_tokenizer(model)
    request = ChatCompletionRequest(
        model=model,
        messages=[{"role": "user", "content": "Weather?"}],
        tools=[{"type": "function", "function": {"name": "get_weather"}}],
    )
    parser_cls = ParserManager.get_parser(
        tool_parser_name=name,
        reasoning_parser_name=reasoning_parser,
        enable_auto_tools=True,
    )
    assert parser_cls is not None
    return tokenizer, request, parser_cls


@pytest.mark.parametrize(
    ("name", "model", "body"),
    [
        ("qwen3_coder", "Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8", _QWEN),
        ("step3p5", "stepfun-ai/Step-3.5-Flash", _QWEN),
        ("glm47", "zai-org/GLM-4.7", "<tool_call>get_weather" + _CITY),
        (
            "hy_v3",
            "tencent/Hy3-preview",
            "<tool_calls><tool_call>get_weather<tool_sep>" + _CITY,
        ),
        ("hermes", "Qwen/Qwen3-8B", _HERMES),
        ("hermes", "Qwen/Qwen3-8B", "<tool_call>\n<function=get_weather"),
    ],
    ids=["qwen3", "step3p5", "glm47", "hy_v3", "hermes", "hermes-opener"],
)
@pytest.mark.parametrize(
    ("reasoning_parser", "prefix", "expected_content"),
    [
        (None, "Checking.", "Checking."),
        (None, "", None),
        ("deepseek_r1", "Plan</think>", None),
    ],
    ids=["prose", "no-prose", "reasoning"],
)
def test_truncated_tool_call(
    name, model, body, reasoning_parser, prefix, expected_content
):
    """Every token cut inside the call preserves just the preceding prose."""
    tokenizer, request, parser_cls = _setup_parser(name, model, reasoning_parser)
    opener, tail = body.split("<tool_call>")
    start = prefix + opener + "<tool_call>"
    ids = tokenizer.encode(tail, add_special_tokens=False)
    for end in range(len(ids) + 1):
        cut = start + tokenizer.decode(ids[:end], skip_special_tokens=False)
        parser = parser_cls(tokenizer, request.tools)
        reasoning, content, calls = parser.parse(cut, request, enable_auto_tools=True)
        assert not calls, cut
        assert content == expected_content, cut
        assert reasoning == ("Plan" if reasoning_parser else None), cut


@pytest.mark.parametrize(
    ("name", "tag"),
    [
        ("hermes", "<tool_call>"),
        ("qwen3_json", "<tool_call>"),
        ("longcat", "<longcat_tool_call>"),
    ],
)
@pytest.mark.parametrize(
    "example",
    [
        "{ ... } for a request.",
        "<function=get> as the opening sequence.",
        '{"name":"get_weather","arguments":{}} as an example.',
    ],
)
def test_tool_call_example_in_prose(name, tag, example):
    text = f"Use {tag} {example}"
    _assert_prose(name, text)


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("granite", "Wrap a <tool_call> tag."),
        ("glm47", "Wrap a <tool_call> tag."),
        ("qwen3_coder", "Use <function=get> in samples."),
        ("qwen3_coder", "Wrap a <tool_call> tag."),
        ("minicpm5", "Before </think> after."),
    ],
)
def test_prose_after_reasoning(name, text):
    _assert_prose(name, text, "deepseek_r1")


def _assert_prose(name, text, reasoning_parser=None):
    model = "Qwen/Qwen3-0.6B"
    tokenizer, request, parser_cls = _setup_parser(name, model, reasoning_parser)
    parser = parser_cls(tokenizer, request.tools)
    output = ("Plan</think>" if reasoning_parser else "") + text
    reasoning, content, calls = parser.parse(
        output,
        request,
        enable_auto_tools=True,
        model_output_token_ids=tokenizer.encode(output, add_special_tokens=False),
    )
    assert not calls
    assert reasoning == ("Plan" if reasoning_parser else None)
    assert content == text
