# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`adjust_request`: folding tools and JSON schemas into Cohere structural tags."""

from __future__ import annotations

import json
from collections import UserDict
from types import SimpleNamespace

import pytest
import xgrammar as xgr
from pydantic import ValidationError
from xgrammar.testing import _is_grammar_accept_string

from vllm.entrypoints.generate.base.protocol import (
    JsonSchemaResponseFormat,
    ResponseFormat,
    StructuralTagResponseFormat,
)
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.exceptions import VLLMValidationError
from vllm.parser.cohere_command import (
    CohereCommandParser,
    CohereNormalizedTool,
    _has_effective_tools,
    _response_format_type,
    _schema_dict_from_structured_outputs,
    collect_tool_schema,
    convert_schema_to_structural_tags,
)
from vllm.sampling_params import StructuredOutputsParams

from .utils import MockCohereTokenizer, make_parser

SCHEMA_A = {"type": "object", "properties": {"a": {"type": "string"}}}
SCHEMA_B = {"type": "object", "properties": {"b": {"type": "number"}}}
GET_WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
        },
    },
}
NESTED_DEFS_PARAMETERS = {
    "$defs": {
        "Location": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "country": {"type": "string"},
            },
            "required": ["city"],
        }
    },
    "type": "object",
    "properties": {"location": {"$ref": "#/$defs/Location"}},
    "required": ["location"],
}
NESTED_DEFS_TOOL = {
    "type": "function",
    "function": {"name": "get_weather", "parameters": NESTED_DEFS_PARAMETERS},
}
RECURSIVE_DEFS_PARAMETERS = {
    "$defs": {
        "Finding": {
            "type": "object",
            "properties": {
                "note": {"type": "string"},
                "related": {"type": "array", "items": {"$ref": "#/$defs/Finding"}},
            },
        }
    },
    "type": "object",
    "properties": {"finding": {"$ref": "#/$defs/Finding"}},
}
DRAFT07_DEFINITIONS_PARAMETERS = {
    "definitions": {
        "Location": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
        }
    },
    "type": "object",
    "properties": {"location": {"$ref": "#/definitions/Location"}},
}
VALID_STRUCTURAL_TAG = {
    "type": "structural_tag",
    "format": {
        "type": "triggered_tags",
        "tags": [
            {
                "begin": "<tool>",
                "content": {"type": "any_text"},
                "end": "</tool>",
            }
        ],
        "triggers": ["<tool>"],
    },
}


def _model_config(arch: str) -> SimpleNamespace:
    return SimpleNamespace(
        architecture=arch,
        architectures=[arch],
        hf_text_config=SimpleNamespace(architectures=[arch]),
    )


def _make_chat_request(**kwargs) -> ChatCompletionRequest:
    data = {"messages": [{"role": "user", "content": "hi"}], "model": "m"}
    data.update(kwargs)
    return ChatCompletionRequest.model_validate(data)


def _first_json_schema(tag_json: str) -> dict | None:
    outer = json.loads(tag_json)
    for t in (outer.get("format") or {}).get("tags") or []:
        c = t.get("content") or {}
        if c.get("type") == "json_schema":
            js = c.get("json_schema")
            return js if isinstance(js, dict) else None
    return None


def _content_types(tag_json: str) -> set[str]:
    outer = json.loads(tag_json)
    out: set[str] = set()
    for t in (outer.get("format") or {}).get("tags") or []:
        ty = (t.get("content") or {}).get("type")
        if isinstance(ty, str):
            out.add(ty)
    return out


@pytest.fixture(scope="module")
def parser(tokenizer: MockCohereTokenizer) -> CohereCommandParser:
    """Parser configured with a supported Cohere architecture."""
    parser = make_parser(
        tokenizer, "cohere_command4", model_config=_model_config("Cohere2ForCausalLM")
    )
    assert isinstance(parser, CohereCommandParser)
    return parser


@pytest.fixture(scope="module")
def parser_no_model_config(tokenizer: MockCohereTokenizer) -> CohereCommandParser:
    """Parser with no `model_config` (cannot resolve architecture)."""
    parser = make_parser(tokenizer, "cohere_command4")
    assert isinstance(parser, CohereCommandParser)
    return parser


@pytest.fixture(scope="module")
def parser_unsupported_arch(tokenizer: MockCohereTokenizer) -> CohereCommandParser:
    """Parser configured with an architecture that has no structural tag style."""
    parser = make_parser(
        tokenizer, "cohere_command4", model_config=_model_config("LlamaForCausalLM")
    )
    assert isinstance(parser, CohereCommandParser)
    return parser


class TestAdjustRequestPassthrough:
    def test_structured_outputs_structural_tag_not_modified(self, parser) -> None:
        tag = json.dumps(VALID_STRUCTURAL_TAG)
        r = _make_chat_request(structured_outputs={"structural_tag": tag})
        o = parser.adjust_request(r)
        assert o.structured_outputs.structural_tag == tag

    def test_response_format_structural_tag_short_circuit(self, parser) -> None:
        # ``ChatCompletionRequest`` validates ``response_format`` as a union;
        # bare ``{"type": "structural_tag"}`` is invalid (use pydantic model).
        rf = StructuralTagResponseFormat(
            type="structural_tag",
            format=VALID_STRUCTURAL_TAG["format"],
        )
        r = _make_chat_request(response_format=rf)
        o = parser.adjust_request(r)
        assert _response_format_type(o.response_format) == "structural_tag"
        assert o.structured_outputs is None


class TestAdjustRequestNoOp:
    def test_no_schema_no_tools(self, parser) -> None:
        o = parser.adjust_request(_make_chat_request())
        assert o.structured_outputs is None
        assert o.response_format is None

    def test_no_model_config(self, parser_no_model_config) -> None:
        inner = JsonSchemaResponseFormat(name="n", json_schema=SCHEMA_A)
        r = _make_chat_request(
            response_format=ResponseFormat(type="json_schema", json_schema=inner),
        )
        o = parser_no_model_config.adjust_request(r)
        assert o.response_format is not None
        assert o.structured_outputs is None


class TestAdjustRequestUnsupportedArchitecture:
    def test_json_schema_raises(self, parser_unsupported_arch) -> None:
        inner = JsonSchemaResponseFormat(name="n", json_schema=SCHEMA_A)
        r = _make_chat_request(
            response_format=ResponseFormat(type="json_schema", json_schema=inner),
        )
        with pytest.raises(ValueError, match="does not support"):
            parser_unsupported_arch.adjust_request(r)


class TestAdjustRequestFoldFromResponseFormat:
    @pytest.mark.parametrize(
        "response_format, expected_schema",
        [
            pytest.param(
                ResponseFormat(
                    type="json_schema",
                    json_schema=JsonSchemaResponseFormat(
                        name="n", json_schema=SCHEMA_A
                    ),
                ),
                SCHEMA_A,
                id="json_schema_pydantic",
            ),
            pytest.param(
                {
                    "type": "json_schema",
                    "json_schema": {"name": "n", "schema": SCHEMA_A},
                },
                SCHEMA_A,
                id="json_schema_dict",
            ),
            pytest.param(
                {"type": "json_object"},
                {"type": "object"},
                id="json_object",
            ),
        ],
    )
    def test_response_format_cleared(
        self, parser, response_format, expected_schema
    ) -> None:
        r = _make_chat_request(response_format=response_format)
        o = parser.adjust_request(r)
        assert o.response_format is None
        assert (
            _first_json_schema(o.structured_outputs.structural_tag) == expected_schema
        )


class TestHasEffectiveTools:
    @pytest.mark.parametrize(
        "tools, expected",
        [
            pytest.param(None, False, id="none"),
            pytest.param([], False, id="empty_list"),
            pytest.param("   ", False, id="blank_str"),
            pytest.param(
                [{"type": "function", "function": {"name": "f"}}],
                True,
                id="non_empty_list",
            ),
            pytest.param('{"x": 1}', True, id="non_empty_str"),
        ],
    )
    def test_has_effective_tools(self, tools, expected) -> None:
        assert _has_effective_tools(tools) is expected

    def test_convert_schema_json_only_with_empty_tools_list(self) -> None:
        tag = convert_schema_to_structural_tags(
            schema=SCHEMA_B,
            tools=[],
            model_architecture="Cohere2ForCausalLM",
        )
        assert tag is not None
        assert _first_json_schema(tag) == SCHEMA_B


class TestAdjustRequestFoldFromStructuredOutputs:
    @pytest.mark.parametrize(
        "structured_outputs, expected_schema",
        [
            pytest.param({"json": SCHEMA_B}, SCHEMA_B, id="json_dict"),
            pytest.param({"json": json.dumps(SCHEMA_B)}, SCHEMA_B, id="json_string"),
            pytest.param(
                {"json_object": True}, {"type": "object"}, id="json_object_flag"
            ),
            pytest.param(
                StructuredOutputsParams(json=SCHEMA_B),
                SCHEMA_B,
                id="structured_outputs_dataclass",
            ),
            pytest.param(
                {"json": {"name": "n", "schema": SCHEMA_A}},
                SCHEMA_A,
                id="openai_wrapper_dict_unwrapped",
            ),
        ],
    )
    def test_structured_outputs_folded(
        self, parser, structured_outputs, expected_schema
    ) -> None:
        o = parser.adjust_request(
            _make_chat_request(structured_outputs=structured_outputs),
        )
        assert (
            _first_json_schema(o.structured_outputs.structural_tag) == expected_schema
        )

    def test_responses_request_default_empty_tools(self, parser) -> None:
        """`ResponsesRequest.tools` defaults to `[]`, not `None`."""
        r = ResponsesRequest.model_validate(
            {
                "input": "hi",
                "model": "m",
                "structured_outputs": {"json": SCHEMA_B},
            }
        )
        assert r.tools == []
        o = parser.adjust_request(r)
        assert _first_json_schema(o.structured_outputs.structural_tag) == SCHEMA_B

    def test_json_userdict_mapping_unwrapped(self) -> None:
        inner = {"type": "object", "properties": {"u": {"type": "number"}}}
        so = StructuredOutputsParams(json=UserDict(inner))
        assert _schema_dict_from_structured_outputs(so) == inner

    @pytest.mark.parametrize(
        "json_value, match",
        [
            pytest.param("{not json}", "valid JSON", id="invalid_json_string"),
            pytest.param(
                json.dumps(["a", "b"]), "JSON object", id="non_object_json_string"
            ),
            pytest.param("   ", "empty", id="empty_json_string"),
        ],
    )
    def test_structured_outputs_json_string_raises(
        self, parser, json_value, match
    ) -> None:
        with pytest.raises(ValueError, match=match):
            parser.adjust_request(
                _make_chat_request(structured_outputs={"json": json_value}),
            )

    def test_deeply_nested_json_string_rejected(self, parser) -> None:
        """json.loads raises RecursionError on a string nested this deeply."""
        schema = '{"type": "array", "items": ' * 20_000 + "{}" + "}" * 20_000
        with pytest.raises(VLLMValidationError, match="nested too deeply"):
            parser.adjust_request(
                _make_chat_request(structured_outputs={"json": schema}),
            )

    @pytest.mark.parametrize(
        "construct",
        [
            pytest.param(
                lambda: _make_chat_request(structured_outputs={"json": [1, 2, 3]}),
                id="chat_completion_request",
            ),
            pytest.param(
                lambda: StructuredOutputsParams(json=[1, 2, 3]),
                id="structured_outputs_params",
            ),
        ],
    )
    def test_json_wrong_type_raises(self, construct) -> None:
        """Non-str / non-dict `json` fails at Pydantic validation."""
        with pytest.raises(ValidationError):
            construct()


class TestAdjustRequestPrecedence:
    def test_response_format_over_structured_outputs_json(self, parser) -> None:
        s_rf = {"type": "object", "properties": {"rf": {"type": "string"}}}
        s_so = {"type": "object", "properties": {"so": {"type": "number"}}}
        inner = JsonSchemaResponseFormat(name="n", json_schema=s_rf)
        r = _make_chat_request(
            response_format=ResponseFormat(type="json_schema", json_schema=inner),
            structured_outputs={"json": s_so},
        )
        o = parser.adjust_request(r)
        assert _first_json_schema(o.structured_outputs.structural_tag) == s_rf


class TestAdjustRequestTextPlusStructuredOutputs:
    def test_text_response_format_preserved(self, parser) -> None:
        sch = {"type": "object", "properties": {"k": {"type": "string"}}}
        r = _make_chat_request(
            response_format=ResponseFormat(type="text"),
            structured_outputs={"json": sch},
        )
        o = parser.adjust_request(r)
        assert o.response_format is not None
        assert o.response_format.type == "text"
        assert _first_json_schema(o.structured_outputs.structural_tag) == sch


class TestAdjustRequestTools:
    def test_tools_only_command_a_grammar(self, parser) -> None:
        o = parser.adjust_request(
            _make_chat_request(tools=[GET_WEATHER_TOOL], tool_choice="auto"),
        )
        assert "grammar" in _content_types(o.structured_outputs.structural_tag)

    def test_tools_plus_json_schema_both_kinds(self, parser) -> None:
        inner = JsonSchemaResponseFormat(
            name="n",
            json_schema={"type": "object", "properties": {"r": {"type": "string"}}},
        )
        r = _make_chat_request(
            response_format=ResponseFormat(type="json_schema", json_schema=inner),
            tools=[GET_WEATHER_TOOL],
            tool_choice="auto",
        )
        o = parser.adjust_request(r)
        types = _content_types(o.structured_outputs.structural_tag)
        assert "grammar" in types
        assert "json_schema" in types


class TestCollectToolSchemaDefs:
    def test_nested_defs_tool_adjust_request(self, parser) -> None:
        o = parser.adjust_request(
            _make_chat_request(tools=[NESTED_DEFS_TOOL], tool_choice="auto"),
        )
        assert "grammar" in _content_types(o.structured_outputs.structural_tag)

    @staticmethod
    def _tool_calls_json(name: str, parameters: dict) -> str:
        return json.dumps(
            [{"tool_call_id": "0", "tool_name": name, "parameters": parameters}]
        )

    def test_recursive_defs(self) -> None:
        grammar = collect_tool_schema(
            [CohereNormalizedTool(name="report", parameters=RECURSIVE_DEFS_PARAMETERS)]
        )
        nested = {"note": "a", "related": [{"note": "b", "related": []}]}
        assert _is_grammar_accept_string(
            grammar, self._tool_calls_json("report", {"finding": nested})
        )
        bad = {"note": 1, "related": []}
        assert not _is_grammar_accept_string(
            grammar, self._tool_calls_json("report", {"finding": bad})
        )

    def test_draft07_definitions(self) -> None:
        grammar = collect_tool_schema(
            [
                CohereNormalizedTool(
                    name="get_weather", parameters=DRAFT07_DEFINITIONS_PARAMETERS
                )
            ]
        )
        assert _is_grammar_accept_string(
            grammar,
            self._tool_calls_json("get_weather", {"location": {"city": "Prague"}}),
        )
        assert not _is_grammar_accept_string(
            grammar,
            self._tool_calls_json("get_weather", {"location": {"city": 1}}),
        )

    def test_deeply_nested_parameters_rejected(self) -> None:
        """Tool schemas are compiled here, before request validation, and end up
        inside an EBNF grammar that the nesting check cannot see later."""
        parameters = json.loads('{"type": "array", "items": ' * 200 + "{}" + "}" * 200)
        with pytest.raises(VLLMValidationError, match="nested too deeply"):
            collect_tool_schema(
                [CohereNormalizedTool(name="deep", parameters=parameters)]
            )

    def test_input_parameters_not_mutated(self) -> None:
        params = json.loads(json.dumps(NESTED_DEFS_PARAMETERS))
        collect_tool_schema(
            [CohereNormalizedTool(name="get_weather", parameters=params)]
        )
        assert params == NESTED_DEFS_PARAMETERS


@pytest.mark.parametrize("property_schema", [1, "string", None])
def test_malformed_tool_property_is_a_validation_error(property_schema):
    """Invalid client schemas must not escape as server-side RuntimeErrors."""
    parameters = {"type": "object", "properties": {"city": property_schema}}
    with pytest.raises(VLLMValidationError, match="tool.*schema") as exc:
        collect_tool_schema(
            [CohereNormalizedTool(name="get_weather", parameters=parameters)]
        )
    assert exc.value.parameter == "tools"
    assert isinstance(exc.value.__cause__, RuntimeError)
    assert parameters == {"type": "object", "properties": {"city": property_schema}}


class TestCollectToolSchemaToolNames:
    """Tool names are request-controlled; they must not break grammar
    construction when they carry regex-replacement or EBNF metacharacters."""

    @staticmethod
    def _tool_calls_json(name: str, parameters: dict) -> str:
        return json.dumps(
            [{"tool_call_id": "0", "tool_name": name, "parameters": parameters}]
        )

    @pytest.mark.parametrize(
        "name",
        [
            pytest.param(r"x\g<9>", id="resub_replacement_template"),
            pytest.param("my tool", id="whitespace"),
        ],
    )
    def test_hostile_name_grammar_matches_that_name(self, name: str) -> None:
        # ``\g<9>`` would raise re.error as an re.sub replacement template; a
        # space would corrupt the EBNF rule names. Both must now build a grammar
        # that still pins the real name as the ``tool_name`` const.
        grammar = collect_tool_schema([CohereNormalizedTool(name=name, parameters={})])
        assert _is_grammar_accept_string(grammar, self._tool_calls_json(name, {}))
        assert not _is_grammar_accept_string(
            grammar, self._tool_calls_json("other", {})
        )

    def test_ebnf_metacharacters_do_not_corrupt_grammar(self) -> None:
        # A name full of EBNF syntax must not leak into the rule structure; the
        # emitted grammar still compiles.
        grammar = collect_tool_schema(
            [CohereNormalizedTool(name='evil ::= "x" ; junk', parameters={})]
        )
        xgr.Grammar.from_ebnf(grammar)

    def test_duplicate_names_both_available(self) -> None:
        # Rules are not keyed by tool name, so a repeated name is not dropped.
        grammar = collect_tool_schema(
            [
                CohereNormalizedTool(name="dup", parameters={}),
                CohereNormalizedTool(name="dup", parameters={}),
            ]
        )
        assert _is_grammar_accept_string(grammar, self._tool_calls_json("dup", {}))

    def test_tool_named_like_a_rule(self) -> None:
        # A tool named ``root`` is called by that name, not a renamed one.
        grammar = collect_tool_schema(
            [CohereNormalizedTool(name="root", parameters={})]
        )
        assert _is_grammar_accept_string(grammar, self._tool_calls_json("root", {}))

    def test_string_literals_matching_rule_names_untouched(self) -> None:
        # Enum values that equal generated rule names must stay as written.
        parameters = {
            "type": "object",
            "properties": {"role": {"enum": ["root", "admin"]}},
        }
        grammar = collect_tool_schema(
            [
                CohereNormalizedTool(name="a", parameters=parameters),
                CohereNormalizedTool(name="b", parameters=SCHEMA_B),
            ]
        )
        assert _is_grammar_accept_string(
            grammar, self._tool_calls_json("a", {"role": "root"})
        )
        assert _is_grammar_accept_string(grammar, self._tool_calls_json("b", {"b": 1}))
        assert not _is_grammar_accept_string(
            grammar, self._tool_calls_json("a", {"role": "user"})
        )
