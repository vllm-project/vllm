# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import dataclasses
import functools
import json
from concurrent.futures import Future
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import unquote

import regex as re

from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.v1.structured_output.backend_types import (
    StructuredOutputGrammar,
    StructuredOutputKey,
    StructuredOutputOptions,
)

if TYPE_CHECKING:
    from vllm.reasoning import ReasoningParser


def _canonicalize_json(value: Any) -> str:
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return value
    else:
        parsed = value
    if not _is_generic_required_tools_candidate(parsed):
        if isinstance(value, str):
            return value
        return json.dumps(value)
    parsed = _canonicalize_generic_required_tools(parsed)
    return json.dumps(parsed, ensure_ascii=False, separators=(",", ":"))


def _is_generic_required_tools_candidate(schema: Any) -> bool:
    if not isinstance(schema, dict) or schema.get("type") != "array":
        return False
    if schema.get("minItems") != 1:
        return False
    items = schema.get("items")
    if not isinstance(items, dict) or set(items) != {"type", "anyOf"}:
        return False
    if items["type"] != "object":
        return False
    branches = items["anyOf"]
    return isinstance(branches, list) and len(branches) >= 2


def _has_positional_anyof_reference(value: Any) -> bool:
    if isinstance(value, dict):
        for key, item in value.items():
            if key in {"$ref", "$dynamicRef", "$recursiveRef", "$id"} and isinstance(
                item, str
            ):
                normalized = unquote(item).lower()
                if re.search(r"/items/anyOf/\d+(?:/|$)", normalized, re.IGNORECASE):
                    return True
            if _has_positional_anyof_reference(item):
                return True
    elif isinstance(value, list):
        return any(_has_positional_anyof_reference(item) for item in value)
    return False


def _canonicalize_generic_required_tools(schema: Any) -> Any:
    """Sort only the disjoint tool union generated for generic required calls."""
    if _has_positional_anyof_reference(schema):
        return schema
    items = schema["items"]
    branches = items["anyOf"]

    names = []
    for branch in branches:
        if not isinstance(branch, dict) or set(branch) != {"properties", "required"}:
            return schema
        if branch["required"] != ["name", "parameters"]:
            return schema
        properties = branch["properties"]
        if not isinstance(properties, dict) or set(properties) != {
            "name",
            "parameters",
        }:
            return schema
        name_schema = properties["name"]
        if not isinstance(name_schema, dict) or set(name_schema) != {"type", "enum"}:
            return schema
        if name_schema["type"] != "string":
            return schema
        enum = name_schema["enum"]
        if not isinstance(enum, list) or len(enum) != 1:
            return schema
        name = enum[0]
        if not isinstance(name, str):
            return schema
        names.append(name)

    # Duplicate discriminators can keep ambiguous branches alive together.
    if len(set(names)) != len(names):
        return schema
    canonical = schema
    if names != sorted(names):
        sorted_branches = [
            branch
            for _, branch in sorted(zip(names, branches), key=lambda item: item[0])
        ]
        canonical = {**canonical, "items": {**items, "anyOf": sorted_branches}}

    # Generic tool building hoists parameter definitions in tool order. Sort
    # only that root map; definition bodies and properties remain untouched.
    defs = canonical.get("$defs")
    if (
        isinstance(defs, dict)
        and all(isinstance(key, str) for key in defs)
        and list(defs) != sorted(defs)
    ):
        canonical = {**canonical, "$defs": dict(sorted(defs.items()))}

    # Only replaced containers are copied. Caller-owned input, property order
    # and every array other than the disjoint outer union remain intact.
    return canonical


@dataclasses.dataclass
class StructuredOutputRequest:
    params: StructuredOutputsParams
    _grammar: (
        Future[StructuredOutputGrammar] | StructuredOutputGrammar | Exception | None
    ) = None
    reasoning_ended: bool | None = None
    reasoning_parser_kwargs: dict[str, Any] | None = None
    # Cached per request; do not share reasoning parsers across requests because
    # their behavior can depend on reasoning_parser_kwargs.
    reasoner: "ReasoningParser | None" = None
    # Implicit reasoning-end tokens the grammar rejects as the first content
    # token; masked while the request reasons. Computed on first use.
    masked_reasoning_end_ids: tuple[int, ...] | None = None

    @staticmethod
    def from_sampling_params(
        sampling_params: SamplingParams | None,
    ) -> "StructuredOutputRequest | None":
        if sampling_params is None:
            return None
        params = sampling_params.structured_outputs
        if not params or params.all_constraints_none():
            return None
        return StructuredOutputRequest(params=params)

    def _check_grammar_completion(self) -> bool:
        if isinstance(self._grammar, Future):
            if not self._grammar.done():
                return False
            try:
                self._grammar = self._grammar.result()
            except Exception as e:
                self._grammar = e
        return True

    @property
    def is_grammar_ready(self) -> bool:
        return self._check_grammar_completion()

    @property
    def grammar(self) -> StructuredOutputGrammar | Exception | None:
        if not self._check_grammar_completion():
            return None
        return cast(StructuredOutputGrammar | Exception | None, self._grammar)

    @grammar.setter
    def grammar(
        self, grammar: StructuredOutputGrammar | Future[StructuredOutputGrammar]
    ) -> None:
        self._grammar = grammar

    @functools.cached_property
    def structured_output_key(self) -> StructuredOutputKey:
        return get_structured_output_key(self.params)


def get_structured_output_key(params: StructuredOutputsParams) -> StructuredOutputKey:
    if params.json is not None:
        return StructuredOutputOptions.JSON, _canonicalize_json(params.json)
    if params.json_object:
        return StructuredOutputOptions.JSON_OBJECT, ""
    if params.regex is not None:
        return StructuredOutputOptions.REGEX, params.regex
    if params.choice is not None:
        if not isinstance(params.choice, str):
            json_str = json.dumps(params.choice)
        else:
            json_str = params.choice
        return StructuredOutputOptions.CHOICE, json_str
    if params.grammar is not None:
        return StructuredOutputOptions.GRAMMAR, params.grammar
    if params.structural_tag is not None:
        return StructuredOutputOptions.STRUCTURAL_TAG, params.structural_tag
    raise ValueError("No valid structured output parameter found")
