# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Helpers for the tool list of a Responses API request.

They work on tools as dicts or as models, so the request validators can use
them before and after field validation.
"""

from typing import Any

from pydantic import BaseModel

from vllm.exceptions import VLLMValidationError


def tool_field(tool: Any, field: str) -> Any:
    return tool.get(field) if isinstance(tool, dict) else getattr(tool, field, None)


def merge_additional_tools(tools: list[Any], added: list[Any]) -> list[Any]:
    """Append `added` to `tools`, keeping one definition per tool.

    Named tools are keyed by (type, namespace, name). A repeated key replaces
    the earlier definition in place, so the latest one wins (a client resending
    its history carries every redefinition), and a namespace that is already
    present is updated and gains only its new tools.
    """

    def is_namespace(tool: Any) -> bool:
        return (
            isinstance(tool, dict)
            and tool.get("type") == "namespace"
            and isinstance(tool.get("name"), str)
            and isinstance(tool.get("tools"), list)
        )

    def key(tool: Any, namespace: str | None = None) -> tuple | None:
        if isinstance(tool, dict) and isinstance(tool.get("name"), str):
            return (tool.get("type"), namespace, tool["name"])
        return None

    # Namespaces get their own tools list, so updating one never mutates input.
    merged = [{**t, "tools": list(t["tools"])} if is_namespace(t) else t for t in tools]
    namespaces: dict[str, int] = {}
    # Where each named tool lives: its index, or its namespace's index and its
    # index within that namespace.
    top_level: dict[tuple, int] = {}
    namespaced: dict[tuple, tuple[int, int]] = {}
    for index, tool in enumerate(merged):
        if is_namespace(tool):
            namespaces.setdefault(tool["name"], index)
            for position, namespaced_tool in enumerate(tool["tools"]):
                if (k := key(namespaced_tool, tool["name"])) is not None:
                    namespaced.setdefault(k, (index, position))
        elif (k := key(tool)) is not None:
            top_level.setdefault(k, index)

    for tool in added:
        if not is_namespace(tool):
            k = key(tool)
            if k in top_level:
                merged[top_level[k]] = tool
            else:
                if k is not None:
                    top_level[k] = len(merged)
                merged.append(tool)
            continue
        name = tool["name"]
        if name in namespaces:
            index = namespaces[name]
            merged[index] = {**tool, "tools": merged[index]["tools"]}
        else:
            index = namespaces[name] = len(merged)
            merged.append({**tool, "tools": []})
        for namespaced_tool in tool["tools"]:
            k = key(namespaced_tool, name)
            if k in namespaced:
                owner, slot = namespaced[k]
                merged[owner]["tools"][slot] = namespaced_tool
            else:
                if k is not None:
                    namespaced[k] = (index, len(merged[index]["tools"]))
                merged[index]["tools"].append(namespaced_tool)
    return merged


def merge_loaded_tools(earlier: list[Any], later: list[Any]) -> list[dict[str, Any]]:
    """The tools in `earlier` and `later` that tool search can load, with one
    definition per tool; a definition in `later` wins."""
    from vllm.tool_parsers.utils import TOOL_SEARCH_LOADABLE_TYPES

    loadable = [
        tool
        for tool in map(as_dict, [*earlier, *later])
        if isinstance(tool, dict)
        and tool.get("type") in TOOL_SEARCH_LOADABLE_TYPES
        and isinstance(tool.get("name"), str)
    ]
    return merge_additional_tools([], loadable)


def hoist_additional_tools_items(data: dict[str, Any]) -> dict[str, Any]:
    """See `ResponsesRequest.hoist_additional_tools_items`. Once the items are
    gone this does nothing, so it can run more than once."""
    input_data = data.get("input")
    if not isinstance(input_data, list):
        return data

    remaining_input = []
    additional_tools = []
    for item in input_data:
        if not (isinstance(item, dict) and item.get("type") == "additional_tools"):
            remaining_input.append(item)
            continue
        item_tools = item.get("tools")
        if not isinstance(item_tools, list):
            raise VLLMValidationError(
                "`additional_tools` input items must contain a `tools` list.",
                parameter="input",
            )
        additional_tools.extend(item_tools)

    if len(remaining_input) == len(input_data):
        return data
    data["input"] = remaining_input
    tools = data.get("tools")
    # A non-list `tools` is left to field validation, which rejects it. The
    # items still leave `input`, so an openai SDK without the
    # `additional_tools` input type adds no errors of its own to that one.
    if isinstance(tools, list | None):
        data["tools"] = merge_additional_tools(tools or [], additional_tools)
    return data


def as_dict(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(exclude_none=True)
    return value


def tool_keys(tools: list[Any]) -> set[tuple]:
    """(type, namespace, name) of each named tool, namespace members included."""
    keys: set[tuple] = set()
    for tool in tools:
        name = tool_field(tool, "name")
        if tool_field(tool, "type") == "namespace":
            for member in tool_field(tool, "tools") or []:
                keys.add((tool_field(member, "type"), name, tool_field(member, "name")))
        else:
            keys.add((tool_field(tool, "type"), None, name))
    return keys


def called_tool_names(tools: list[Any]) -> set[str]:
    """The names the model calls `tools` by (`<namespace>__<name>` for
    namespace members)."""
    from vllm.tool_parsers.utils import flat_namespace_tool_name

    names: set[str] = set()
    for tool in tools:
        name = tool_field(tool, "name")
        if not isinstance(name, str):
            continue
        if tool_field(tool, "type") != "namespace":
            names.add(name)
            continue
        for member in tool_field(tool, "tools") or []:
            member_name = tool_field(member, "name")
            if isinstance(member_name, str):
                names.add(flat_namespace_tool_name(name, member_name))
    return names


def undeclared_tools(tools: list[Any], loaded: list[Any]) -> list[Any]:
    """The tools in `loaded` that `tools` does not declare yet.

    Only functions, custom tools and namespaces of them can be loaded; other
    tool types are ignored. A tool counts as declared when the model would
    call a declared tool by the same name, whatever its type, so a loaded tool
    never shadows a declared one or the `tool_search` function. A namespace
    that is already declared keeps its own fields and only gains its
    undeclared tools.
    """
    from vllm.tool_parsers.utils import (
        TOOL_SEARCH_LOADABLE_TYPES,
        TOOL_SEARCH_TOOL_NAME,
        flat_namespace_tool_name,
    )

    declared = called_tool_names(tools) | {TOOL_SEARCH_TOOL_NAME}
    # (type, namespace, name) of each loaded name, so two different loaded
    # tools cannot share a name either. A repeat of the same tool is kept; the
    # merge keeps its latest definition.
    loaded_keys: dict[str, tuple] = {}

    def is_new(key: tuple, called_name: str) -> bool:
        if called_name in declared:
            return False
        return loaded_keys.setdefault(called_name, key) == key

    namespaces = {
        tool_field(tool, "name"): tool
        for tool in tools
        if tool_field(tool, "type") == "namespace"
    }
    added: list[Any] = []
    for tool in map(as_dict, loaded):
        if not isinstance(tool, dict) or not isinstance(tool.get("name"), str):
            continue
        tool_type, name = tool.get("type"), tool["name"]
        if tool_type not in TOOL_SEARCH_LOADABLE_TYPES:
            continue
        if tool_type != "namespace":
            if is_new((tool_type, None, name), name):
                added.append(tool)
            continue
        members = [
            member
            for member in map(as_dict, tool.get("tools") or [])
            if isinstance(member, dict)
            and member.get("type") in ("function", "custom")
            and isinstance(member.get("name"), str)
            and is_new(
                (member["type"], name, member["name"]),
                flat_namespace_tool_name(name, member["name"]),
            )
        ]
        if not members:
            continue
        namespace = as_dict(namespaces.get(name, tool))
        added.append({**namespace, "tools": members})
    return added


def without_tools(tools: list[Any], hidden: set[tuple]) -> list[Any]:
    """`tools` without the tools whose (type, namespace, name) is in `hidden`.

    A namespace left with no tools is dropped.
    """
    if not hidden:
        return tools
    kept: list[Any] = []
    for tool in tools:
        name = tool_field(tool, "name")
        if tool_field(tool, "type") != "namespace":
            if (tool_field(tool, "type"), None, name) not in hidden:
                kept.append(tool)
            continue
        members = tool_field(tool, "tools") or []
        visible = [
            member
            for member in members
            if (tool_field(member, "type"), name, tool_field(member, "name"))
            not in hidden
        ]
        if len(visible) == len(members):
            kept.append(tool)
        elif visible:
            kept.append(
                tool.model_copy(update={"tools": visible})
                if isinstance(tool, BaseModel)
                else {**tool, "tools": visible}
            )
    return kept


def resolve_named_tool_choice(tool_name: str, tools: list[Any]) -> str:
    """Resolve a named tool choice to the flat `<namespace>__<name>` form."""
    from vllm.tool_parsers.utils import flat_namespace_tool_name

    exact_names: set[str] = set()
    local_names: dict[str, list[str]] = {}
    for tool in tools:
        if tool_field(tool, "type") == "namespace":
            namespace = tool_field(tool, "name")
            namespaced_tools = tool_field(tool, "tools")
            if not isinstance(namespaced_tools, list) or not isinstance(namespace, str):
                return tool_name
            for namespaced_tool in namespaced_tools:
                local_name = tool_field(namespaced_tool, "name")
                if not isinstance(local_name, str):
                    continue
                flat_name = flat_namespace_tool_name(namespace, local_name)
                exact_names.add(flat_name)
                local_names.setdefault(local_name, []).append(flat_name)
        else:
            name = tool_field(tool, "name")
            if isinstance(name, str):
                exact_names.add(name)
    if tool_name in exact_names:
        return tool_name
    candidates = local_names.get(tool_name, [])
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        raise VLLMValidationError(
            f"Tool choice '{tool_name}' is ambiguous: it is defined in more "
            f"than one namespace ({', '.join(candidates)}). Select it by its "
            "full '<namespace>__<name>' name.",
            parameter="tool_choice",
        )
    raise VLLMValidationError(
        "Tool choice 'function' not found in 'tools' parameter.",
        parameter="tool_choice",
    )
