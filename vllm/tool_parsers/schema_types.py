# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""JSON types admitted by tool parameter schemas.

XML-style tool parsers receive every argument as raw text. These helpers use
the parameter's schema to decide whether to keep that text or decode it.
"""

from collections.abc import Callable, Iterable
from typing import Any, NamedTuple


class _MixedTypes(NamedTuple):
    """Keep the schema when a non-string alternative can restrict the value."""

    schema: dict
    root: dict


# Types admitted by each listed parameter of one tool, and by any other
# parameter (additionalProperties). None means unconstrained.
AllowedTypes = set[str] | _MixedTypes | None
ParameterTypes = tuple[dict[str, AllowedTypes], AllowedTypes]


def _json_type(value: Any) -> str:
    """JSON Schema type name of a decoded JSON value."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "integer" if value.is_integer() else "number"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return "string"


def _same_value(a: Any, b: Any) -> bool:
    """Compare JSON literals without equating booleans with 0 and 1."""
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same_value(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same_value(a[k], b[k]) for k in a)
    return a == b


def _schema_types(
    schema: Any,
    root: dict,
    refs: dict[str, set[str] | None],
    value: Any = ...,
) -> set[str] | None:
    """JSON types a parameter schema admits, or `None` if it admits any.

    Covers `type`, `const`, `enum`, local `$ref`, `anyOf`/`oneOf`
    (union) and `allOf` (intersection), so that e.g. pydantic's
    `Optional[str]` counts as a string. *refs* memoizes each `$ref`, which
    keeps the walk linear and ends cycles. With a decoded value, discard
    branches whose literal constraints rule out that value.
    """
    if not isinstance(schema, dict):
        return None
    constraints: list[set[str] | None] = []
    declared = schema.get("type")
    if isinstance(declared, str):
        constraints.append({declared})
    elif isinstance(declared, list):
        constraints.append({t for t in declared if isinstance(t, str)})
    if "const" in schema:
        if value is not ... and not _same_value(value, schema["const"]):
            return set()
        constraints.append({_json_type(schema["const"])})
    if isinstance(enum := schema.get("enum"), list):
        constraints.append(
            {_json_type(v) for v in enum if value is ... or _same_value(value, v)}
        )
    ref = schema.get("$ref")
    if isinstance(ref, str):
        if ref not in refs:
            refs[ref] = None  # a ref still being resolved is unconstrained
            node = root if ref.startswith("#/") else None  # e.g. #/$defs/Name
            for part in ref[2:].split("/"):
                if isinstance(node, dict):
                    node = node.get(part.replace("~1", "/").replace("~0", "~"))
            refs[ref] = _schema_types(node, root, refs, value)
        constraints.append(refs[ref])
    for key in ("anyOf", "oneOf"):
        if isinstance(schema.get(key), list) and schema[key]:
            union: set[str] = set()
            for branch in schema[key]:
                if (types := _schema_types(branch, root, refs, value)) is None:
                    break  # an unconstrained branch admits anything
                union |= types
            else:
                constraints.append(union)
    if isinstance(schema.get("allOf"), list):
        constraints.extend(_schema_types(s, root, refs, value) for s in schema["allOf"])
    known = [  # an integer is also a number
        t | {"integer"} if "number" in t else t for t in constraints if t is not None
    ]
    return set.intersection(*known) if known else None


def _allowed_types(
    schema: Any, root: dict, refs: dict[str, set[str] | None]
) -> AllowedTypes:
    kinds = _schema_types(schema, root, refs)
    # A null is already uniquely identified by its type.
    if kinds and "string" in kinds and kinds - {"string", "null"}:
        return _MixedTypes(schema, root)
    return kinds


def parameter_types(tools: Iterable[Any] | None) -> dict[str, ParameterTypes]:
    """Map tool name to `ParameterTypes`, for Chat or flat Responses tools."""
    types: dict[str, ParameterTypes] = {}
    for tool in tools or []:
        function = getattr(tool, "function", None) or tool
        if isinstance(function, dict):
            name, parameters = function.get("name"), function.get("parameters")
        else:
            name = getattr(function, "name", None)
            parameters = getattr(function, "parameters", None)
        if not name or not isinstance(parameters, dict):
            continue
        properties = parameters.get("properties")
        if not isinstance(properties, dict):
            properties = {}
        refs: dict[str, set[str] | None] = {}
        types[name] = (
            {k: _allowed_types(s, parameters, refs) for k, s in properties.items()},
            _allowed_types(parameters.get("additionalProperties"), parameters, refs),
        )
    return types


class ParameterTypesCache:
    """Parameter types of the last tools list seen, built on first use."""

    _last: tuple[Any, dict[str, ParameterTypes]] = (None, {})

    def for_tools(self, tools: Iterable[Any] | None) -> dict[str, ParameterTypes]:
        if tools is not self._last[0]:
            self._last = tools, parameter_types(tools)
        return self._last[1]


def convert_value(raw: str, allowed: AllowedTypes, decode: Callable[[str], Any]) -> Any:
    """When a string is allowed, keep the raw text unless its decoding
    satisfies a non-string alternative, including `const` and `enum`.
    """
    if allowed == {"string"}:
        return raw
    decoded = decode(raw)
    if isinstance(allowed, _MixedTypes):
        if isinstance(decoded, str):
            return raw
        allowed = _schema_types(allowed.schema, allowed.root, {}, decoded) or set()
    elif allowed is None or "string" not in allowed:
        return decoded
    return decoded if _json_type(decoded) in allowed - {"string"} else raw
