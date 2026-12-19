# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Template check for `reasoning_reuse`: hybrid prefix caching keeps a tool
loop's first prompt state only for `within_tool_loop` and drops states the
template will not repeat, so a wrong answer costs cache hits either way."""

import asyncio
from unittest.mock import MagicMock

import jinja2
import pytest

from vllm.config import CacheConfig
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.chat_completion.template_reasoning import (
    TemplateReasoning,
    classify_template,
)
from vllm.parser import ParserManager
from vllm.renderers.hf import HfRenderer
from vllm.tokenizers import cached_tokenizer_from_config

from .test_serving_chat import (
    MockModelConfig,
    MockParallelConfig,
    MockVllmConfig,
    _build_mock_engine,
    _build_serving_chat,
)

_MESSAGES = """
{%- set ns = namespace(last_user=-1) %}
{%- for m in messages %}{% if m.role == 'user' %}{% set ns.last_user = loop.index0 %}
{%- endif %}{% endfor %}
{%- for m in messages %}<|{{ m.role }}|>
{%- if m.role != 'assistant' %}{{ m.content }}
{%- elif KEEP %}{% if m.reasoning %}<think>{{ m.reasoning }}</think>
{%- endif %}{{ m.content }}
{%- else %}PAST{{ m.content.split('</think>')[-1] }}{% endif %}
{%- for c in m.tool_calls or [] %}<tool_call>{{ c.function.name }}</tool_call>
{%- endfor %}<|end|>{% endfor %}
{%- if add_generation_prompt %}<|assistant|>GEN{% endif %}"""


def _template(keep: str, gen: str = "<think>", past: str = "") -> str:
    return _MESSAGES.replace("KEEP", keep).replace("GEN", gen).replace("PAST", past)


TEMPLATES = {
    "always": _template("true"),
    "within_tool_loop": _template("loop.index0 > ns.last_user"),
    "never": _template("false"),
    None: "{{ raise_exception('unsupported') }}",
}


def _classify(template: str, **kwargs) -> str | None:
    def raise_exception(msg):
        raise jinja2.TemplateError(msg)

    compiled = jinja2.Environment().from_string(template)

    async def render(messages):
        return compiled.render(
            messages=messages,
            add_generation_prompt=True,
            raise_exception=raise_exception,
        )

    return asyncio.run(classify_template(render, lambda ids: "", **kwargs))


@pytest.mark.parametrize("expected", list(TEMPLATES))
def test_classify_template(expected):
    assert _classify(TEMPLATES[expected]) == expected


def test_classify_template_closed_reasoning_checks_the_answer_alone():
    """With reasoning closed in the prompt the output is the answer alone, which
    this template repeats after a user message even though it drops reasoning."""
    template = _template("false", gen="<think></think>", past="<think></think>")
    assert _classify(template) == "always"


def test_classify_template_without_reasoning_parser_checks_the_answer_alone():
    """Without a reasoning parser or an open reasoning block in the prompt, the
    output is the answer alone."""
    template = _template("false", gen="")
    assert _classify(template, parses_reasoning=False) == "always"
    assert _classify(template) == "never"


def test_classify_template_without_reasoning_parser_sends_reasoning_inline():
    """Without a reasoning parser the reasoning comes back inside the content,
    which this template splits off at each new user message."""
    template = TEMPLATES["within_tool_loop"]
    assert _classify(template, parses_reasoning=False) == "within_tool_loop"


QWEN3 = "Qwen/Qwen3-0.6B"
LOOKUP = {
    "type": "function",
    "function": {
        "name": "lookup",
        "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
    },
}


class Qwen3ModelConfig(MockModelConfig):
    model = QWEN3
    tokenizer = QWEN3


@pytest.fixture(scope="module")
def qwen3():
    model_config = Qwen3ModelConfig()
    tokenizer = cached_tokenizer_from_config(model_config)
    renderer = HfRenderer(MockVllmConfig(model_config, MockParallelConfig()), tokenizer)
    parser_cls = ParserManager.get_parser(
        tool_parser_name="hermes",
        reasoning_parser_name="qwen3",
        enable_auto_tools=True,
        tokenizer=tokenizer,
    )
    assert parser_cls is not None
    return renderer, parser_cls(tokenizer, [LOOKUP])


@pytest.mark.parametrize(
    "fields,expected",
    [
        ({"tools": [LOOKUP]}, "within_tool_loop"),
        ({}, "within_tool_loop"),
        ({"reasoning_reuse": "always"}, "always"),
        ({"add_generation_prompt": False}, None),
    ],
)
def test_apply_with_qwen3_template(qwen3, fields, expected):
    """Qwen3 drops reasoning at each new user message and keeps it during a
    tool loop, with or without tools in the request. A value the client set
    is kept."""
    renderer, parser = qwen3
    check = TemplateReasoning(renderer)
    request = ChatCompletionRequest(
        model=QWEN3, messages=[{"role": "user", "content": "hi"}], **fields
    )
    params = request.to_sampling_params(100, {})

    asyncio.run(check.apply(request, params, parser))

    assert params.reasoning_reuse == expected


_FORCED = {"type": "function", "function": {"name": "lookup"}}


@pytest.mark.parametrize(
    "fields,expected",
    [
        ({"tools": [LOOKUP]}, "end"),
        ({}, []),
        ({"tools": [LOOKUP], "tool_choice": "none"}, []),
        # Forced calls are plain JSON, without the end token.
        ({"tools": [LOOKUP], "tool_choice": "required"}, None),
        ({"tools": [LOOKUP], "tool_choice": _FORCED}, None),
        ({"tools": [LOOKUP], "tool_call_end_token_ids": [5]}, [5]),
        ({"tools": [LOOKUP], "reasoning_reuse": "always"}, None),
    ],
)
def test_apply_sets_tool_call_end_token_ids(qwen3, fields, expected):
    """With `within_tool_loop`, the engine tells a tool call from a final answer
    by the tool parser's end token; a request without tools is a final
    answer. A value the client set is kept."""
    renderer, parser = qwen3
    check = TemplateReasoning(renderer)
    request = ChatCompletionRequest(
        model=QWEN3, messages=[{"role": "user", "content": "hi"}], **fields
    )
    params = request.to_sampling_params(100, {})

    asyncio.run(check.apply(request, params, parser))

    if expected == "end":
        expected = [renderer.get_tokenizer().get_vocab()["</tool_call>"]]
    assert params.tool_call_end_token_ids == expected


def test_apply_survives_cancelling_the_request_that_started_the_check(qwen3):
    """Requests share one template check, so cancelling the request that
    started it must leave the check usable by the others."""
    renderer, parser = qwen3
    check = TemplateReasoning(renderer)

    async def run():
        request = ChatCompletionRequest(
            model=QWEN3, messages=[{"role": "user", "content": "hi"}]
        )
        first = asyncio.ensure_future(
            check.apply(request, request.to_sampling_params(100, {}), parser)
        )
        await asyncio.sleep(0)
        first.cancel()
        params = request.to_sampling_params(100, {})
        await check.apply(request, params, parser)
        return params

    assert asyncio.run(run()).reasoning_reuse == "within_tool_loop"


@pytest.mark.parametrize(
    "is_hybrid,prefix_caching,checks",
    [(True, True, True), (True, False, False), (False, True, False)],
)
def test_check_runs_only_for_hybrid_prefix_caching(is_hybrid, prefix_caching, checks):
    """Only prefix caching on hybrid models reads `reasoning_reuse`, so other
    servers skip the template check."""
    engine = _build_mock_engine()
    engine.model_config.is_hybrid = is_hybrid
    engine.vllm_config = MagicMock()
    engine.vllm_config.cache_config = CacheConfig(enable_prefix_caching=prefix_caching)
    serving = _build_serving_chat(engine)
    assert (serving.template_reasoning is not None) == checks
