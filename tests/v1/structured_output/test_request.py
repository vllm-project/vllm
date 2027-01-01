# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for StructuredOutputRequest grammar-future polling."""

import itertools
import json
from concurrent.futures import Future
from copy import deepcopy

import pytest
import torch
import xgrammar as xgr

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionToolsParam
from vllm.sampling_params import StructuredOutputsParams
from vllm.tool_parsers.utils import get_json_schema_from_tools
from vllm.v1.structured_output.backend_types import StructuredOutputOptions
from vllm.v1.structured_output.request import (
    StructuredOutputRequest,
    get_structured_output_key,
)


def _request_with_future(fut: Future) -> StructuredOutputRequest:
    req = StructuredOutputRequest(params=StructuredOutputsParams(regex="a+"))
    req.grammar = fut
    return req


def test_pending_grammar_future_is_not_ready():
    req = _request_with_future(Future())
    assert not req.is_grammar_ready
    assert req.grammar is None


def test_grammar_compile_raising_timeout_error_is_a_failure():
    """A compile that raised TimeoutError must be treated as a failed compile,
    not as still-compiling (#53130)."""
    fut: Future = Future()
    fut.set_exception(TimeoutError("compiler timed out"))
    req = _request_with_future(fut)
    assert req.is_grammar_ready
    assert isinstance(req.grammar, TimeoutError)


def test_non_target_serialization_is_passthrough():
    schema = (
        '{"type":"object","properties":{"b":{"type":"string"},"a":{"type":"string"}},'
        '"anyOf":[{"type":"string"},{"type":"number"}]}'
    )
    assert get_structured_output_key(StructuredOutputsParams(json=schema)) == (
        StructuredOutputOptions.JSON,
        schema,
    )
    choice = ["A", "B"]
    assert get_structured_output_key(StructuredOutputsParams(choice=choice)) == (
        StructuredOutputOptions.CHOICE,
        json.dumps(choice),
    )
    assert get_structured_output_key(
        StructuredOutputsParams(structural_tag=schema)
    ) == (StructuredOutputOptions.STRUCTURAL_TAG, schema)

    invalid = '{"type":'
    assert get_structured_output_key(StructuredOutputsParams(json=invalid)) == (
        StructuredOutputOptions.JSON,
        invalid,
    )


def _generic_required_tools() -> list[ChatCompletionToolsParam]:
    definitions = [
        (
            "synthetic_z",
            {
                "$defs": {
                    "synthetic_z_text": {
                        "type": "string",
                        "enum": ["s0", "s1"],
                    }
                },
                "type": "object",
                "properties": {
                    "second": {"$ref": "#/$defs/synthetic_z_text"},
                    "first": {"type": "integer", "enum": [1, 2]},
                },
                "required": ["second", "first"],
                "additionalProperties": False,
            },
        ),
        (
            "synthetic_a",
            {
                "$defs": {
                    "synthetic_a_payload": {
                        "anyOf": [
                            {"type": "string", "enum": ["x", "y"]},
                            {"type": "integer", "enum": [3, 4]},
                        ]
                    }
                },
                "type": "object",
                "properties": {
                    "payload": {"$ref": "#/$defs/synthetic_a_payload"},
                    "pair": {
                        "type": "array",
                        "prefixItems": [
                            {"type": "string", "enum": ["l", "r"]},
                            {"type": "integer", "enum": [5, 6]},
                        ],
                        "minItems": 2,
                        "maxItems": 2,
                    },
                },
                "required": ["payload", "pair"],
                "additionalProperties": False,
            },
        ),
    ]
    return [
        ChatCompletionToolsParam(
            **{
                "type": "function",
                "function": {"name": name, "parameters": parameters},
            }
        )
        for name, parameters in definitions
    ]


def _required_schema(tools: list[ChatCompletionToolsParam]) -> dict:
    schema = get_json_schema_from_tools("required", tools)
    assert isinstance(schema, dict)
    return schema


def _finite_tool_outputs() -> list[str]:
    outputs = []
    for second, first in itertools.product(["s0", "s1"], [1, 2]):
        call = {
            "name": "synthetic_z",
            "parameters": {"second": second, "first": first},
        }
        outputs.append(json.dumps([call], separators=(",", ":")))
    for payload, left, right in itertools.product(["x", "y", 3, 4], ["l", "r"], [5, 6]):
        call = {
            "name": "synthetic_a",
            "parameters": {"payload": payload, "pair": [left, right]},
        }
        outputs.append(json.dumps([call], separators=(",", ":")))
    first_call = json.loads(outputs[0])[0]
    second_call = json.loads(outputs[-1])[0]
    outputs.append(json.dumps([first_call, second_call], separators=(",", ":")))
    return outputs


def test_generic_required_tool_order_canonicalizes_union_and_hoisted_defs():
    tools = _generic_required_tools()
    schema = _required_schema(deepcopy(tools))
    reversed_schema = _required_schema(list(reversed(deepcopy(tools))))
    original_schema = deepcopy(schema)

    key = get_structured_output_key(StructuredOutputsParams(json=schema))
    reversed_key = get_structured_output_key(
        StructuredOutputsParams(json=reversed_schema)
    )

    assert key == reversed_key
    assert schema == original_schema
    canonical = json.loads(key[1])
    assert list(canonical["$defs"]) == sorted(canonical["$defs"])
    branches = canonical["items"]["anyOf"]
    assert [branch["properties"]["name"]["enum"][0] for branch in branches] == sorted(
        branch["properties"]["name"]["enum"][0] for branch in branches
    )
    z_branch = next(
        branch
        for branch in branches
        if branch["properties"]["name"]["enum"][0] == "synthetic_z"
    )
    a_branch = next(
        branch
        for branch in branches
        if branch["properties"]["name"]["enum"][0] == "synthetic_a"
    )
    assert list(z_branch["properties"]["parameters"]["properties"]) == [
        "second",
        "first",
    ]
    assert z_branch["properties"]["parameters"]["required"] == ["second", "first"]
    payload = canonical["$defs"]["synthetic_a_payload"]
    assert [branch["type"] for branch in payload["anyOf"]] == ["string", "integer"]
    pair = a_branch["properties"]["parameters"]["properties"]["pair"]
    assert [branch["type"] for branch in pair["prefixItems"]] == ["string", "integer"]


def test_ambiguous_tool_discriminators_are_not_canonicalized():
    schema = _required_schema(deepcopy(_generic_required_tools()))
    branches = schema["items"]["anyOf"]
    branches[1]["properties"]["name"]["enum"][0] = branches[0]["properties"]["name"][
        "enum"
    ][0]
    reordered = deepcopy(schema)
    reordered["items"]["anyOf"].reverse()

    assert get_structured_output_key(
        StructuredOutputsParams(json=schema)
    ) != get_structured_output_key(StructuredOutputsParams(json=reordered))


def test_generic_required_tool_order_preserves_native_masks_and_outputs():
    tools = _generic_required_tools()
    specs = [
        json.dumps(schema, separators=(",", ":"))
        for schema in (
            _required_schema(deepcopy(tools)),
            _required_schema(list(reversed(deepcopy(tools)))),
        )
    ]
    assert specs[0] != specs[1]
    outputs = _finite_tool_outputs()
    vocab = sorted(set("".join(outputs))) + [
        '[{"name"',
        '},{"name"',
        '"parameters"',
        "<eos>",
    ]
    eos_id = len(vocab) - 1
    tokenizer_info = xgr.TokenizerInfo(vocab, stop_token_ids=[eos_id])
    contexts = []
    for spec in specs:
        compiler = xgr.GrammarCompiler(
            tokenizer_info,
            max_threads=1,
            cache_enabled=True,
            cache_limit_bytes=16 * 1024**2,
        )
        contexts.append(
            compiler.compile_json_schema(
                spec, any_whitespace=False, separators=(",", ":")
            )
        )

    mask_comparisons = 0
    for output in outputs:
        matchers = [xgr.GrammarMatcher(context) for context in contexts]
        masks = [xgr.allocate_token_bitmask(1, len(vocab)) for _ in matchers]
        for char in output:
            for matcher, mask in zip(matchers, masks):
                matcher.fill_next_token_bitmask(mask)
            assert torch.equal(masks[0], masks[1])
            token_id = vocab.index(char)
            assert [matcher.accept_token(token_id) for matcher in matchers] == [
                True,
                True,
            ]
            mask_comparisons += 1
        for matcher, mask in zip(matchers, masks):
            matcher.fill_next_token_bitmask(mask)
        assert torch.equal(masks[0], masks[1])
        assert [matcher.accept_token(eos_id) for matcher in matchers] == [True, True]
        assert all(matcher.is_terminated() for matcher in matchers)
        mask_comparisons += 1
    assert mask_comparisons > len(outputs)


def _positional_reference_schema(
    reference_key: str,
    in_defs: bool,
    pointer: str = "#/items/anyOf/1/properties/parameters",
) -> dict:
    a_parameters = {
        "type": "object",
        "properties": {"value": {"type": "string", "enum": ["ok"]}},
        "required": ["value"],
        "additionalProperties": False,
    }
    root: dict
    if in_defs:
        z_parameters = {"$ref": "#/$defs/z_parameters"}
        a_parameters = {"$ref": "#/$defs/a_parameters"}
        root = {
            "$defs": {
                "z_parameters": {reference_key: pointer},
                "a_parameters": a_parameters,
            }
        }
    else:
        z_parameters = {reference_key: pointer}
        root = {}
    root.update(
        {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "anyOf": [
                    {
                        "properties": {
                            "name": {"type": "string", "enum": ["z_tool"]},
                            "parameters": z_parameters,
                        },
                        "required": ["name", "parameters"],
                    },
                    {
                        "properties": {
                            "name": {"type": "string", "enum": ["a_tool"]},
                            "parameters": a_parameters,
                        },
                        "required": ["name", "parameters"],
                    },
                ],
            },
        }
    )
    return root


def test_positional_anyof_refs_skip_canonicalization_and_preserve_acceptance():
    schema = _positional_reference_schema("$ref", in_defs=False)
    reversed_schema = deepcopy(schema)
    reversed_schema["items"]["anyOf"].reverse()

    key = get_structured_output_key(StructuredOutputsParams(json=schema))
    reversed_key = get_structured_output_key(
        StructuredOutputsParams(json=reversed_schema)
    )
    assert key != reversed_key
    canonical = json.loads(key[1])
    assert [
        branch["properties"]["name"]["enum"][0]
        for branch in canonical["items"]["anyOf"]
    ] == ["z_tool", "a_tool"]
    assert canonical["items"]["anyOf"][0]["properties"]["parameters"]["$ref"] == (
        "#/items/anyOf/1/properties/parameters"
    )

    output = '[{"name":"z_tool","parameters":{"value":"ok"}}]'
    vocab = sorted(set(output)) + ["<eos>"]
    eos_id = len(vocab) - 1
    tokenizer_info = xgr.TokenizerInfo(vocab, stop_token_ids=[eos_id])
    compiler = xgr.GrammarCompiler(
        tokenizer_info,
        max_threads=1,
        cache_enabled=True,
        cache_limit_bytes=16 * 1024**2,
    )
    context = compiler.compile_json_schema(
        key[1], any_whitespace=False, separators=(",", ":")
    )
    matcher = xgr.GrammarMatcher(context)
    for char in output:
        assert matcher.accept_token(vocab.index(char))
    assert matcher.accept_token(eos_id)
    assert matcher.is_terminated()


@pytest.mark.parametrize(
    "reference_key", ["$ref", "$dynamicRef", "$recursiveRef", "$id"]
)
def test_positional_anyof_refs_in_defs_skip_canonicalization(reference_key: str):
    schema = _positional_reference_schema(reference_key, in_defs=True)
    reversed_schema = deepcopy(schema)
    reversed_schema["items"]["anyOf"].reverse()

    key = get_structured_output_key(StructuredOutputsParams(json=schema))
    reversed_key = get_structured_output_key(
        StructuredOutputsParams(json=reversed_schema)
    )
    assert key != reversed_key
    canonical = json.loads(key[1])
    assert [
        branch["properties"]["name"]["enum"][0]
        for branch in canonical["items"]["anyOf"]
    ] == ["z_tool", "a_tool"]
    assert canonical["$defs"]["z_parameters"][reference_key] == (
        "#/items/anyOf/1/properties/parameters"
    )


@pytest.mark.parametrize(
    "in_defs,reference_key", [(False, "$ref"), (True, "$recursiveRef")]
)
@pytest.mark.parametrize(
    "pointer",
    [
        "#/items/%61nyOf/1/properties/parameters",
        "#/%69tems/anyOf/1/properties/parameters",
        "#/items/anyOf/%31/properties/parameters",
        "#/items%2FanyOf%2F1%2fproperties%2Fparameters",
        "#/items/%61%6E%79%4F%66/%31/properties/parameters",
    ],
)
def test_percent_encoded_anyof_refs_skip_canonicalization(
    in_defs: bool, reference_key: str, pointer: str
):
    schema = _positional_reference_schema(reference_key, in_defs, pointer)
    reversed_schema = deepcopy(schema)
    reversed_schema["items"]["anyOf"].reverse()

    key = get_structured_output_key(StructuredOutputsParams(json=schema))
    reversed_key = get_structured_output_key(
        StructuredOutputsParams(json=reversed_schema)
    )
    assert key != reversed_key
    canonical = json.loads(key[1])
    assert [
        branch["properties"]["name"]["enum"][0]
        for branch in canonical["items"]["anyOf"]
    ] == ["z_tool", "a_tool"]
    if in_defs:
        assert canonical["$defs"]["z_parameters"][reference_key] == pointer
    else:
        assert (
            canonical["items"]["anyOf"][0]["properties"]["parameters"][reference_key]
            == pointer
        )
