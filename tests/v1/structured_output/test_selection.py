# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Selection of the structured-output backend.

With `auto`, xgrammar is preferred and guidance is the fallback. Guidance can
only build llguidance tokenizers from fast Hugging Face or Tekken Mistral
tokenizers, so outlines is the fallback for other Mistral tokenizers.
"""

import pytest
from mistral_common.protocol.instruct.tool_calls import Tool, ToolChoiceEnum
from transformers import MistralCommonBackend, TokenizersBackend

from vllm.exceptions import VLLMValidationError
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.tokenizers import mistral as mistral_tokenizers
from vllm.tokenizers.mistral import MistralTokenizer
from vllm.v1.structured_output.backend_selection import compile_structured_output

pytestmark = pytest.mark.cpu_test

MISTRAL_TOKENIZER = "mistralai/Ministral-3-3B-Instruct-2512"
LARK_GRAMMAR = 'start: "hello"'
JSON_SCHEMA = {"type": "object", "properties": {"name": {"type": "string"}}}
MULTIPLE_OF_SCHEMA = {"type": "integer", "multipleOf": 2}
PATTERN_PROPERTIES_SCHEMA = {
    "type": "object",
    "properties": {"a": {"type": "string"}},
    "patternProperties": {"^a$": {"type": "string"}},
}
# xgrammar rejects these, guidance can enforce them.
GUIDANCE_ONLY_SCHEMAS = [
    pytest.param(MULTIPLE_OF_SCHEMA, id="multipleOf"),
    pytest.param(PATTERN_PROPERTIES_SCHEMA, id="patternProperties"),
]


class _StubBackend:
    def __init__(self, fails: bool = False):
        self.fails = fails

    def compile_grammar(self, request_type, grammar_spec, stop_token_ids=None):
        if self.fails:
            raise ValueError("cannot compile")
        return object()


def _stub_factory(*failing: str):
    return lambda backend_name: _StubBackend(fails=backend_name in failing)


class _StubMistralTokenizer:
    """Stands in for `vllm.tokenizers.mistral.MistralTokenizer`."""

    IS_MISTRAL_TOKENIZER = True

    def __init__(self, is_tekken: bool):
        self.is_tekken = is_tekken


class _StubSlowTokenizer:
    is_fast = False


def test_auto_prefers_xgrammar(compile_request):
    """Also for Lark grammars, unless the tokenizer is a Tekken Mistral one."""
    compiled = compile_request(StructuredOutputsParams(grammar=LARK_GRAMMAR))
    assert compiled.backend_name == "xgrammar"


@pytest.mark.parametrize("schema", GUIDANCE_ONLY_SCHEMAS)
def test_auto_falls_back_to_guidance(compile_request, schema):
    compiled = compile_request(StructuredOutputsParams(json=schema))
    assert compiled.backend_name == "guidance"


def test_auto_falls_back_to_outlines_for_non_tekken_mistral(monkeypatch):
    """Guidance rejects non-Tekken Mistral tokenizers, so a failed xgrammar
    compile falls back to outlines instead."""
    monkeypatch.setattr(mistral_tokenizers, "MistralTokenizer", _StubMistralTokenizer)
    params = SamplingParams(
        structured_outputs=StructuredOutputsParams(json=MULTIPLE_OF_SCHEMA)
    )
    compiled = compile_structured_output(
        params,
        "auto",
        _StubMistralTokenizer(is_tekken=False),
        _stub_factory("xgrammar"),
    )
    assert compiled.backend_name == "outlines"


@pytest.mark.parametrize("mode", [ToolChoiceEnum.required, ToolChoiceEnum.none])
def test_auto_selects_guidance_for_mistral_lark(mode: ToolChoiceEnum):
    """The Mistral tool parser generates Lark grammars for llguidance, which
    keeps special tokens such as `[TOOL_CALLS]` out of regex matches."""
    tokenizer = MistralTokenizer.from_pretrained(MISTRAL_TOKENIZER)
    factory = tokenizer.grammar_factory
    tool = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {"type": "object", "properties": {}},
        },
    }
    grammar = factory.get_lark_from_jinja(
        template=factory.select_jinja_template(),
        mode=mode,
        tools=[Tool.from_openai(tool)],
        json_schema=None,
        parallel_tool_calls=True,
        json_only=False,
        force_tool_names=False,
    )
    params = SamplingParams(structured_outputs=StructuredOutputsParams(grammar=grammar))
    compiled = compile_structured_output(params, "auto", tokenizer, _stub_factory())
    assert compiled.backend_name == "guidance"


@pytest.mark.parametrize(
    "tokenizer, match",
    [
        pytest.param(object.__new__(TokenizersBackend), None, id="fast-hf"),
        pytest.param(
            _StubSlowTokenizer(), "does not support this tokenizer", id="slow-hf"
        ),
        pytest.param(
            object.__new__(MistralCommonBackend),
            "does not support this tokenizer",
            id="raw-mistral-common",
        ),
        pytest.param(_StubMistralTokenizer(is_tekken=True), None, id="tekken-mistral"),
        pytest.param(
            _StubMistralTokenizer(is_tekken=False),
            "does not support this tokenizer",
            id="non-tekken-mistral",
        ),
    ],
)
def test_guidance_tokenizer_support(monkeypatch, tokenizer, match):
    """Guidance only supports fast HF and Tekken Mistral tokenizers (#52298)."""
    monkeypatch.setattr(mistral_tokenizers, "MistralTokenizer", _StubMistralTokenizer)
    params = SamplingParams(
        structured_outputs=StructuredOutputsParams(json=JSON_SCHEMA)
    )
    if match:
        with pytest.raises(VLLMValidationError, match=match):
            compile_structured_output(params, "guidance", tokenizer, _stub_factory())
        return
    compiled = compile_structured_output(params, "guidance", tokenizer, _stub_factory())
    assert compiled.backend_name == "guidance"


def test_auto_skips_guidance_for_unsupported_tokenizer():
    """Auto records the rejection and keeps trying instead of raising."""
    params = SamplingParams(
        structured_outputs=StructuredOutputsParams(json=JSON_SCHEMA)
    )
    with pytest.raises(VLLMValidationError, match="guidance: unsupported tokenizer"):
        compile_structured_output(
            params, "auto", _StubSlowTokenizer(), _stub_factory("xgrammar")
        )


def test_auto_reports_when_no_backend_can_compile(compile_request):
    """Neither xgrammar nor guidance supports `uniqueItems`."""
    params = StructuredOutputsParams(
        json={"type": "array", "items": {"type": "integer"}, "uniqueItems": True}
    )
    with pytest.raises(VLLMValidationError, match="No structured output backend"):
        compile_request(params)


def test_explicit_backend_failure_names_the_backend(compile_request):
    params = StructuredOutputsParams(regex="(")
    with pytest.raises(VLLMValidationError, match="'xgrammar' backend"):
        compile_request(params, "xgrammar")
