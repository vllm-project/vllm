# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


import json
from collections.abc import Callable, Sequence
from typing import Any, Literal, TypeAlias

from openai.types.responses import CustomTool, FunctionTool, ToolChoiceCustom
from openai.types.responses.response import ToolChoice as ResponsesToolChoice
from openai.types.responses.tool import Tool as ResponsesTool
from openai.types.responses.tool_choice_allowed import ToolChoiceAllowed
from openai.types.responses.tool_choice_function import ToolChoiceFunction
from pydantic import BaseModel
from xgrammar import StructuralTag, normalize_tool_choice
from xgrammar import get_model_structural_tag as get_xgrammar_model_structural_tag
from xgrammar.openai_tool_call_schema import (
    BuiltinToolParam,
    FunctionToolParam,
)
from xgrammar.structural_tag import (
    AnyTextFormat,
    ConstStringFormat,
    GrammarFormat,
    JSONSchemaFormat,
    OptionalFormat,
    OrFormat,
    PlusFormat,
    RegexFormat,
    SequenceFormat,
    StarFormat,
    TagFormat,
    TagsWithSeparatorFormat,
    TokenFormat,
    TokenTriggeredTagsFormat,
    TriggeredTagsFormat,
)

from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionNamedToolChoiceParam,
    ChatCompletionToolsParam,
)
from vllm.exceptions import VLLMValidationError
from vllm.tool_parsers.tool_strict_level import ToolStrictLevel
from vllm.tool_parsers.utils import (
    compile_custom_tool_grammar,
    custom_tool_parameters,
    custom_tools_with_grammar,
    get_function_tools,
    require_function_tools,
    warn_custom_tool_grammar_fallback,
)

ToolChoice: TypeAlias = (
    Literal["none", "auto", "required"]
    | ChatCompletionNamedToolChoiceParam
    | ResponsesToolChoice
    | None
)
AllowedToolRef: TypeAlias = dict[str, object]
SimplifiedToolChoice: TypeAlias = Literal["auto", "required", "forced"]
StructuralTagBuilder: TypeAlias = Callable[
    [
        list[FunctionToolParam],
        list[BuiltinToolParam],
        SimplifiedToolChoice,
        bool,
        str,
    ],
    StructuralTag,
]

# Keep this list in sync with xgrammar.builtin_structural_tag. It is used for
# vLLM-side validation and for documenting the xgrammar builtin surface that
# can be requested by tool parsers through ``structural_tag_model``.
XGRAMMAR_BUILTIN_STRUCTURAL_TAG_MODELS = frozenset(
    {
        "llama",
        "kimi",
        "deepseek_r1",
        "deepseek_v3_1",
        "qwen_3_5",
        "qwen_3_coder",
        "mimo",
        "qwen_3",
        "deepseek_v3_2",
        "deepseek_v4",
        "deepseek_v4_1",
    }
)
VLLM_BUILTIN_STRUCTURAL_TAG_MODELS = frozenset(
    {"ergo", "glm_4_7", "hermes", "hy_v4", "kimi_k3", "longcat", "plamo3"}
)
SUPPORTED_STRUCTURAL_TAG_MODELS = (
    XGRAMMAR_BUILTIN_STRUCTURAL_TAG_MODELS | VLLM_BUILTIN_STRUCTURAL_TAG_MODELS
)
CUSTOM_TOOL_GRAMMAR_MODELS = frozenset({"deepseek_v4", "deepseek_v4_1"})

_VLLM_STRUCTURAL_TAG_REGISTRY: dict[str, StructuralTagBuilder] = {}
_BUILTIN_TOOL_STRUCTURAL_TAG_MODELS: set[str] = set()


def register_vllm_structural_tag(
    model: str,
    *,
    builtin_tools: bool = False,
) -> Callable[[StructuralTagBuilder], StructuralTagBuilder]:
    """Register a vLLM-owned structural tag builder.

    Args:
        model: Structural tag model key.
        builtin_tools: Whether the model can call non-function tools, so its
            builder receives every request tool instead of only the function
            tools from `get_function_tools`.

    """

    def decorator(func: StructuralTagBuilder) -> StructuralTagBuilder:
        _VLLM_STRUCTURAL_TAG_REGISTRY[model] = func
        if builtin_tools:
            _BUILTIN_TOOL_STRUCTURAL_TAG_MODELS.add(model)
        return func

    return decorator


def get_structural_tag_tools(
    model: str,
    tools: Sequence[ChatCompletionToolsParam | ResponsesTool],
    tool_choice: ToolChoice,
) -> Sequence[ChatCompletionToolsParam | ResponsesTool]:
    """Return the tools a structural tag for `model` lets the model call.

    Most models are only shown function tools, so their grammar must cover
    exactly those: a tool missing from the prompt cannot be called, and one
    missing from the grammar is shown but blocked.

    Raises:
        VLLMValidationError: `tool_choice` requires a call, but the model
            has no tool it can call.

    """
    if model in _BUILTIN_TOOL_STRUCTURAL_TAG_MODELS:
        return tools
    if (
        tool_choice is None
        or tool_choice == "auto"
        or getattr(tool_choice, "mode", None) == "auto"
    ):
        return get_function_tools(tools)
    return require_function_tools(tools)


def _tool_is_strict(tool: ChatCompletionToolsParam | ResponsesTool) -> bool:
    if isinstance(tool, FunctionTool):
        return tool.strict is True
    if isinstance(tool, ChatCompletionToolsParam):
        return tool.function.strict is True
    return False


def _any_tool_strict(
    tools: Sequence[ChatCompletionToolsParam | ResponsesTool],
) -> bool:
    return any(_tool_is_strict(tool) for tool in tools)


def _with_tool_strict(
    tool: ChatCompletionToolsParam | ResponsesTool,
    strict: bool,
) -> ChatCompletionToolsParam | ResponsesTool:
    """Return a copy of `tool` with `strict` set, leaving the request's alone."""
    if isinstance(tool, FunctionTool):
        return tool.model_copy(update={"strict": strict})
    if isinstance(tool, ChatCompletionToolsParam):
        return tool.model_copy(
            update={"function": tool.function.model_copy(update={"strict": strict})}
        )
    return tool


def resolve_tool_strictness(
    tools: Sequence[ChatCompletionToolsParam | ResponsesTool],
    tool_choice: ToolChoice,
    strict_level: ToolStrictLevel,
) -> Sequence[ChatCompletionToolsParam | ResponsesTool] | None:
    """Decide whether a structural tag applies and pin each tool's `strict`.

    A tool without an explicit `strict` is treated as non-strict: its call
    envelope is still constrained, but its arguments stay free unless the
    server level is PARAMETER. `None` means no structural tag.
    """
    if (
        tool_choice == "auto"
        and strict_level == ToolStrictLevel.AUTO
        and not _any_tool_strict(tools)
    ):
        return None
    return [
        _with_tool_strict(
            tool, strict_level >= ToolStrictLevel.PARAMETER or _tool_is_strict(tool)
        )
        for tool in tools
    ]


def get_model_structural_tag(
    model: str,
    tools: Sequence[ChatCompletionToolsParam | ResponsesTool] | None,
    tool_choice: ToolChoice,
    reasoning: bool,
    token_suffix: str = "",
    strict_level: ToolStrictLevel = ToolStrictLevel.AUTO,
) -> StructuralTag | None:
    """Build a structural tag with xgrammar's builtin model templates."""
    if not tools or tool_choice == "none":
        return None

    grammar_tools = custom_tools_with_grammar(tools)
    if grammar_tools and model not in CUSTOM_TOOL_GRAMMAR_MODELS:
        warn_custom_tool_grammar_fallback(tools)

    tools = get_structural_tag_tools(model, tools, tool_choice)
    if not tools:
        return None
    tools = resolve_tool_strictness(tools, tool_choice, strict_level)
    if tools is None:
        return None

    dumped_tools = [_dump_tool_for_xgrammar(tool) for tool in tools]
    dumped_tool_choice = _dump_tool_choice_for_xgrammar(tool_choice)

    if model in _VLLM_STRUCTURAL_TAG_REGISTRY:
        function_tools, builtin_tools, simplified_tool_choice = normalize_tool_choice(
            dumped_tools,
            dumped_tool_choice,
        )
        return _VLLM_STRUCTURAL_TAG_REGISTRY[model](
            function_tools,
            builtin_tools,
            simplified_tool_choice,
            reasoning,
            token_suffix,
        )

    if model not in XGRAMMAR_BUILTIN_STRUCTURAL_TAG_MODELS:
        supported = sorted(SUPPORTED_STRUCTURAL_TAG_MODELS)
        raise ValueError(f"Unknown format type: {model}, supported types: {supported}")

    if token_suffix:
        raise ValueError(
            f"Structural tag model {model!r} is an xgrammar builtin with fixed "
            f"tokens and cannot apply token_suffix={token_suffix!r}"
        )

    tag = get_xgrammar_model_structural_tag(
        model=model,
        tools=dumped_tools,
        tool_choice=dumped_tool_choice,
        reasoning=reasoning,
    )
    if grammar_tools and model in CUSTOM_TOOL_GRAMMAR_MODELS:
        selected_tools, _, _ = normalize_tool_choice(dumped_tools, dumped_tool_choice)
        selected_grammar_tools = {
            tool.function.name: grammar_tools[tool.function.name]
            for tool in selected_tools
            if tool.function.name in grammar_tools
        }
        if selected_grammar_tools:
            # Raw payloads may contain envelope-looking text, so one call avoids
            # ambiguous list separators while the grammar owns the payload.
            limit_to_single_tool_call(tag)
            constrain_deepseek_custom_tool_inputs(
                tag, selected_grammar_tools, model=model
            )
    return tag


def constrain_deepseek_custom_tool_inputs(
    tag: StructuralTag, tools: dict[str, CustomTool], *, model: str
) -> None:
    """Replace JSON shims with raw-grammar DeepSeek parameter envelopes."""
    if model == "deepseek_v4":
        from vllm.parser.deepseek_v4 import (
            DSML_INVOKE_NAME_END,
            DSML_INVOKE_PREFIX,
            DSML_PARAM_CLOSE,
            DSML_PARAM_START,
        )
    else:
        from vllm.parser.deepseek_v4 import DSML_INVOKE_NAME_END
        from vllm.parser.deepseek_v41 import (
            DSML_INVOKE_PREFIX,
            DSML_PARAM_CLOSE,
            DSML_PARAM_START,
        )

    pending = {
        f"{DSML_INVOKE_PREFIX}{name}{DSML_INVOKE_NAME_END}\n": tool
        for name, tool in tools.items()
    }
    matched: set[str] = set()

    def visit(node: object) -> None:
        if isinstance(node, TagFormat):
            tool = pending.get(node.begin)
            if tool is not None:
                matched.add(node.begin)
                assert tool.format is not None and tool.format.type == "grammar"
                grammar = compile_custom_tool_grammar(
                    tool.format.syntax, tool.format.definition
                ).grammar
                node.content = TagFormat(
                    begin=f'{DSML_PARAM_START} name="input" string="true">',
                    content=GrammarFormat(grammar=str(grammar)),
                    end=f"{DSML_PARAM_CLOSE}\n",
                )
                return
        if isinstance(node, BaseModel):
            for name in type(node).model_fields:
                visit(getattr(node, name))
        elif isinstance(node, (list, tuple)):
            for element in node:
                visit(element)

    visit(tag.format)
    if matched:
        object.__setattr__(tag, "_custom_tool_grammar_enforced", True)
    if set(pending) - matched:
        raise VLLMValidationError(
            "Cannot constrain custom tool grammars in this DeepSeek format.",
            parameter="tools",
        )


_TOOL_CALL_LIST_FORMATS = (
    TriggeredTagsFormat,
    TokenTriggeredTagsFormat,
    TagsWithSeparatorFormat,
)


def limit_to_single_tool_call(tag: StructuralTag) -> StructuralTag:
    """Stop every tool-call list in `tag` after its first call, in place.

    Enforces `parallel_tool_calls=false` in the grammar. In every registered
    tag, `_TOOL_CALL_LIST_FORMATS` repeat tool calls, never arguments.
    """

    def visit(node: Any) -> None:
        if isinstance(node, BaseModel):
            if isinstance(node, _TOOL_CALL_LIST_FORMATS):
                node.stop_after_first = True
            for name in type(node).model_fields:
                visit(getattr(node, name))
        elif isinstance(node, (list, tuple)):
            for item in node:
                visit(item)

    visit(tag.format)
    return tag


def _dump_tool_for_xgrammar(
    tool: ChatCompletionToolsParam | ResponsesTool,
) -> dict[str, Any]:
    """Convert tool objects to xgrammar's Chat Completions tool protocol."""
    if isinstance(tool, FunctionTool):
        function: dict[str, Any] = {"name": tool.name}
        if tool.description is not None:
            function["description"] = tool.description
        if tool.parameters is not None:
            function["parameters"] = tool.parameters
        if tool.strict is not None:
            function["strict"] = tool.strict
        return {"type": "function", "function": function}
    if isinstance(tool, CustomTool):
        function = {"name": tool.name, "parameters": custom_tool_parameters()}
        if tool.description is not None:
            function["description"] = tool.description
        return {"type": "function", "function": function}
    dumped_tool = tool.model_dump(mode="json", exclude_none=True)
    if isinstance(tool, ChatCompletionToolsParam):
        return dumped_tool
    return dict(dumped_tool)


def _dump_tool_choice_for_xgrammar(
    tool_choice: ToolChoice,
) -> dict[str, Any] | str | None:
    """Convert tool_choice objects to xgrammar's expected protocol."""
    if tool_choice is None:
        return None

    if isinstance(tool_choice, str):
        return tool_choice

    if isinstance(tool_choice, ChatCompletionNamedToolChoiceParam):
        return tool_choice.model_dump(mode="json", exclude_none=True)

    if isinstance(tool_choice, (ToolChoiceFunction, ToolChoiceCustom)):
        return {
            "type": "function",
            "function": {"name": tool_choice.name},
        }

    if isinstance(tool_choice, ToolChoiceAllowed):
        return {
            "type": "allowed_tools",
            "allowed_tools": {
                "mode": tool_choice.mode,
                "tools": [
                    _dump_allowed_tool_ref_for_xgrammar(tool)
                    for tool in tool_choice.tools
                ],
            },
        }

    return tool_choice.model_dump(mode="json", exclude_none=True)


def _dump_allowed_tool_ref_for_xgrammar(tool_ref: AllowedToolRef) -> AllowedToolRef:
    if (
        tool_ref.get("type") == "function"
        and "function" not in tool_ref
        and "name" in tool_ref
    ):
        return {
            "type": "function",
            "function": {"name": tool_ref["name"]},
        }
    return tool_ref


def get_function_parameters(function) -> dict[str, Any] | bool:
    if getattr(function, "strict", None) is False:
        return True
    return function.parameters if function.parameters is not None else True


def _hermes_tool_tags(
    tools: list[FunctionToolParam],
    start_tag: str,
    end_tag: str,
) -> list[TagFormat]:
    arguments_field_prefix = '", "arguments": '
    formats = [
        # <tool_call>
        # {"name": "t1", "arguments": {"q": "v"}}
        # </tool_call>
        (start_tag + '\n{"name": "', "}\n" + end_tag),
        # <tool_call>{"name": "t1", "arguments": {"q": "v"}}</tool_call>
        (start_tag + '{"name": "', "}" + end_tag),
    ]

    return [
        TagFormat(
            begin=begin + tool.function.name + arguments_field_prefix,
            content=JSONSchemaFormat(
                json_schema=get_function_parameters(tool.function)
            ),
            end=end,
        )
        for tool in tools
        for begin, end in formats
    ]


def _hermes_style_structural_tag(
    tools: list[FunctionToolParam],
    tool_choice: SimplifiedToolChoice,
    start_tag: str,
    end_tag: str,
) -> StructuralTag:
    tags = _hermes_tool_tags(tools, start_tag, end_tag)
    if tool_choice == "auto":
        suffix_tag = (
            TriggeredTagsFormat(triggers=[start_tag], tags=tags)
            if tags
            else AnyTextFormat()
        )
    elif tool_choice == "forced":
        suffix_tag = TagsWithSeparatorFormat(
            tags=tags,
            separator="",
            at_least_one=True,
            stop_after_first=True,
        )
    else:
        suffix_tag = TagsWithSeparatorFormat(
            tags=tags,
            separator="",
            at_least_one=True,
        )

    return StructuralTag(format=suffix_tag)


@register_vllm_structural_tag("hermes")
def get_hermes_structural_tag(
    tools: list[FunctionToolParam],
    builtin_tools: list[BuiltinToolParam],
    tool_choice: SimplifiedToolChoice,
    reasoning: bool,
    token_suffix: str = "",
) -> StructuralTag:
    del builtin_tools, reasoning, token_suffix
    return _hermes_style_structural_tag(
        tools, tool_choice, "<tool_call>", "</tool_call>"
    )


@register_vllm_structural_tag("longcat")
def get_longcat_structural_tag(
    tools: list[FunctionToolParam],
    builtin_tools: list[BuiltinToolParam],
    tool_choice: SimplifiedToolChoice,
    reasoning: bool,
    token_suffix: str = "",
) -> StructuralTag:
    del builtin_tools, reasoning, token_suffix
    return _hermes_style_structural_tag(
        tools, tool_choice, "<longcat_tool_call>", "</longcat_tool_call>"
    )


def _minimax_tool_tags(tools: list[FunctionToolParam]) -> list[TagFormat]:
    return [
        TagFormat(
            begin=f'<invoke name="{tool.function.name}">\n',
            content=JSONSchemaFormat(
                json_schema=get_function_parameters(tool.function),
                style="minimax_xml",
            ),
            end="</invoke>\n",
        )
        for tool in tools
    ]


@register_vllm_structural_tag("minimax")
def get_minimax_structural_tag(
    tools: list[FunctionToolParam],
    builtin_tools: list[BuiltinToolParam],
    tool_choice: SimplifiedToolChoice,
    reasoning: bool,
    token_suffix: str = "",
) -> StructuralTag:
    del builtin_tools, reasoning, token_suffix

    tool_call_begin = "<minimax:tool_call>\n"
    tool_call_end = "</minimax:tool_call>"
    tool_call_trigger = "<minimax:tool_call>"

    tags = _minimax_tool_tags(tools)

    if tool_choice == "auto":
        suffix_tag = (
            TriggeredTagsFormat(
                triggers=[tool_call_trigger],
                tags=[
                    TagFormat(
                        begin=tool_call_begin,
                        content=TagsWithSeparatorFormat(
                            tags=tags,
                            separator="",
                            at_least_one=True,
                        ),
                        end=tool_call_end,
                    )
                ],
                excludes=["<think>", "</think>"],
            )
            if tags
            else AnyTextFormat(excludes=["<think>", "</think>"])
        )
    elif tool_choice == "forced":
        suffix_tag = SequenceFormat(
            elements=[
                ConstStringFormat(value="\n" + tool_call_begin),
                TagsWithSeparatorFormat(
                    tags=tags,
                    separator="",
                    at_least_one=True,
                    stop_after_first=True,
                ),
                ConstStringFormat(value=tool_call_end),
            ]
        )
    else:
        suffix_tag = SequenceFormat(
            elements=[
                ConstStringFormat(value="\n" + tool_call_begin),
                TagsWithSeparatorFormat(
                    tags=tags,
                    separator="",
                    at_least_one=True,
                ),
                ConstStringFormat(value=tool_call_end),
            ]
        )

    return StructuralTag(format=suffix_tag)


_PLAMO3_BEGIN_TOOL_REQUESTS = "<|plamo:begin_tool_requests:plamo|>"
_PLAMO3_END_TOOL_REQUESTS = "<|plamo:end_tool_requests:plamo|>"
_PLAMO3_BEGIN_TOOL_REQUEST = "<|plamo:begin_tool_request:plamo|>"
_PLAMO3_END_TOOL_REQUEST = "<|plamo:end_tool_request:plamo|>"
_PLAMO3_BEGIN_TOOL_NAME = "<|plamo:begin_tool_name:plamo|>"
_PLAMO3_END_TOOL_NAME = "<|plamo:end_tool_name:plamo|>"
_PLAMO3_BEGIN_TOOL_ARGUMENTS = (
    "<|plamo:begin_tool_arguments:plamo|><|plamo:constrain|>json<|plamo:msg|>"
)
_PLAMO3_END_TOOL_ARGUMENTS = "<|plamo:end_tool_arguments:plamo|>"
_PLAMO3_EOT = "<|plamo:tag|>"


@register_vllm_structural_tag("plamo3")
def get_plamo3_structural_tag(
    tools: list[FunctionToolParam],
    builtin_tools: list[BuiltinToolParam],
    tool_choice: SimplifiedToolChoice,
    reasoning: bool,
    token_suffix: str = "",
) -> StructuralTag:
    """Build PLaMo3's explicit tool-request structural tag."""
    del builtin_tools, reasoning, token_suffix

    request_tags = [
        TagFormat(
            begin=(
                _PLAMO3_BEGIN_TOOL_REQUEST
                + _PLAMO3_BEGIN_TOOL_NAME
                + tool.function.name
                + _PLAMO3_END_TOOL_NAME
                + _PLAMO3_BEGIN_TOOL_ARGUMENTS
            ),
            content=JSONSchemaFormat(
                json_schema=get_function_parameters(tool.function)
            ),
            end=_PLAMO3_END_TOOL_ARGUMENTS + _PLAMO3_END_TOOL_REQUEST,
        )
        for tool in tools
    ]
    requests_tag = TagFormat(
        begin=_PLAMO3_BEGIN_TOOL_REQUESTS,
        content=TagsWithSeparatorFormat(
            tags=request_tags,
            separator="",
            at_least_one=True,
            stop_after_first=tool_choice == "forced",
        ),
        end=[
            _PLAMO3_END_TOOL_REQUESTS,
            _PLAMO3_END_TOOL_REQUESTS + _PLAMO3_EOT,
        ],
    )

    if tool_choice == "auto":
        return StructuralTag(
            format=TriggeredTagsFormat(
                triggers=[_PLAMO3_BEGIN_TOOL_REQUESTS],
                tags=[requests_tag],
            )
        )
    return StructuralTag(format=requests_tag)


@register_vllm_structural_tag("ergo")
def get_ergo_structural_tag(
    tools: list[FunctionToolParam],
    builtin_tools: list[BuiltinToolParam],
    tool_choice: SimplifiedToolChoice,
    reasoning: bool,
    token_suffix: str = "",
) -> StructuralTag:
    """Build Ergo's `<ctrl3>{"name":...,"arguments":{...}}<ctrl4>` tag.

    The markers are CONTROL tokens given by name; the tool parser sets their ids.
    """
    del builtin_tools, reasoning, token_suffix

    def call_tag(tool: FunctionToolParam) -> TagFormat:
        parameters = get_function_parameters(tool.function)
        name = json.dumps(tool.function.name, ensure_ascii=False)
        return TagFormat(
            begin=TokenFormat(token="<ctrl3>"),
            content=SequenceFormat(
                elements=[
                    ConstStringFormat(value=f'{{"name":{name},"arguments":'),
                    JSONSchemaFormat(
                        # Arguments are always an object, also for `{}`.
                        json_schema=parameters
                        if isinstance(parameters, dict) and parameters
                        else {"type": "object"},
                        any_order=True,
                        max_whitespace_cnt=4,
                    ),
                    ConstStringFormat(value="}"),
                ]
            ),
            end=TokenFormat(token="<ctrl4>"),
        )

    return StructuralTag(
        format=TokenTriggeredTagsFormat(
            trigger_tokens=["<ctrl3>"],
            tags=[call_tag(tool) for tool in tools],
            at_least_one=tool_choice != "auto",
        )
    )


# ---------------------------------------------------------------------------
# Kimi K3 (XTML channel format)
# ---------------------------------------------------------------------------
# K3 assistant output after the reasoning gate (``<|close|>think<|sep|>``):
#   <|open|>response<|sep|> <content> <|close|>response<|sep|>
#   [ <|open|>tools<|sep|>
#       <|open|>call tool="NAME" index="1"<|sep|>
#         <|open|>argument key="K" type="TYPE"<|sep|>VALUE<|close|>argument<|sep|>
#       <|close|>call<|sep|> ...
#     <|close|>tools<|sep|> ]
# See ``encoding_k3.py`` (_render_assistant_segments / _open_tag / _attr) and
# ``kimi_k3_tool_parser.py`` for the exact byte-level encoding this mirrors.
_K3_OPEN = "<|open|>"
_K3_CLOSE = "<|close|>"
_K3_SEP = "<|sep|>"
_K3_RESPONSE_OPEN = f"{_K3_OPEN}response{_K3_SEP}"
_K3_RESPONSE_CLOSE = f"{_K3_CLOSE}response{_K3_SEP}"
_K3_TOOLS_OPEN = f"{_K3_OPEN}tools{_K3_SEP}"
_K3_TOOLS_CLOSE = f"{_K3_CLOSE}tools{_K3_SEP}"
_K3_CALL_CLOSE = f"{_K3_CLOSE}call{_K3_SEP}"
_K3_ARG_CLOSE = f"{_K3_CLOSE}argument{_K3_SEP}"
# The model closes the assistant turn with <|close|>message<|sep|> right before
# the end-of-message token. It is generated (not part of the prompt prefix), so
# the tag must permit it or the FSM would mask the model's natural terminator.
_K3_MESSAGE_CLOSE = f"{_K3_CLOSE}message{_K3_SEP}"
_K3_END_OF_MSG = "<|end_of_msg|>"

# JSON-schema type -> K3 XTML ``type=`` attribute value. Mirrors
# ``encoding_k3._xtml_type`` (integer collapses onto number).
_K3_JSON_TO_XTML_TYPE = {
    "string": "string",
    "integer": "number",
    "number": "number",
    "boolean": "boolean",
    "null": "null",
    "object": "object",
    "array": "array",
}


def _k3_escape_attr(value: str) -> str:
    """Mirror `encoding_k3._escape_attr_value` (`&` then `"`)."""
    return str(value).replace("&", "&amp;").replace('"', "&quot;")


_K3_STRING_ATOM = r"(?:[^<]|<[^|])"
"""One raw-string character: anything but the ambiguous "<|" marker prefix.
Allows '<' inside values (e.g. HTML snippets); a value *ending* in '<' or
containing a literal "<|" is not expressible and falls back to AnyText via
the pattern checks below never matching those cases at build time (schemas
cannot know values, so the only build-time effect is the length bound)."""


def _k3_bounded_string_regex(prop: dict[str, Any]) -> str | None:
    """Length/pattern constraint for the raw string channel, if expressible.

    The XTML string channel emits values raw (not JSON-quoted), so
    JSONSchemaFormat cannot enforce string constraints there; unconstrained
    AnyText lets maxLength/pattern violations through (observed on the walle
    verifier: over-long junk strings pass the grammar and fail validation).
    xgrammar's regex engine has no lookahead, so the close marker is kept
    unambiguous by excluding the "<|" prefix from value characters.

    Returns a regex for the value, or None to keep permissive AnyText.
    """
    max_len = prop.get("maxLength")
    min_len = prop.get("minLength", 0)
    if not isinstance(max_len, int) or max_len < 0 or max_len > 4096:
        return None
    if not isinstance(min_len, int) or min_len < 0 or min_len > max_len:
        min_len = 0
    return _K3_STRING_ATOM + f"{{{min_len},{max_len}}}"


_K3_SCHEMA_MAP_KEYWORDS = frozenset(
    {"properties", "patternProperties", "$defs", "definitions", "dependentSchemas"}
)
_K3_DATA_KEYWORDS = frozenset({"const", "enum", "default", "examples"})
_K3_ROOT_DEF = "__k3_parameters"


def _k3_map_refs(schema: Any, rewrite: Callable[[str], str]) -> Any:
    """Copy `schema` with every schema-level `$ref` passed through `rewrite`."""
    if isinstance(schema, list):
        return [_k3_map_refs(item, rewrite) for item in schema]
    if not isinstance(schema, dict):
        return schema
    mapped: dict[str, Any] = {}
    for keyword, value in schema.items():
        if keyword == "$ref" and isinstance(value, str):
            mapped[keyword] = rewrite(value)
        elif keyword in _K3_DATA_KEYWORDS:
            mapped[keyword] = value
        elif keyword in _K3_SCHEMA_MAP_KEYWORDS and isinstance(value, dict):
            mapped[keyword] = {
                name: _k3_map_refs(subschema, rewrite)
                for name, subschema in value.items()
            }
        else:
            mapped[keyword] = _k3_map_refs(value, rewrite)
    return mapped


def _k3_rebased_parameters(parameters: dict[str, Any]) -> dict[str, Any] | None:
    """Rebase `parameters` for embedding under `$defs/__k3_parameters`.

    Returns a copy whose JSON-pointer refs (`#`, `#/...`) are prefixed with
    `#/$defs/__k3_parameters`, or `None` when every such ref already targets
    the root `$defs` / `definitions` tables. Anchor (`#name`) and external refs
    are kept as they are.
    """
    leaves_defs = False

    def rebase(ref: str) -> str:
        nonlocal leaves_defs
        if ref != "#" and not ref.startswith("#/"):
            return ref
        leaves_defs |= not ref.startswith(("#/$defs/", "#/definitions/"))
        return f"#/$defs/{_K3_ROOT_DEF}{ref[1:]}"

    rebased = _k3_map_refs(parameters, rebase)
    return rebased if leaves_defs else None


def _k3_argument_tag(
    key: str,
    schema: dict[str, Any],
    root_defs: dict[str, Any] | None = None,
    rebased_root: dict[str, Any] | None = None,
) -> TagFormat | None:
    """Build one `argument` XTML tag for property `key`.

    `string` values are emitted raw (bounded by the close marker); every other
    JSON type is emitted as JSON and validated against the property schema. A
    property whose type is a union / missing is left permissive (any XTML type,
    raw value) so a valid call is never rejected.

    `root_defs` carries the tool parameters' root-level `$defs` /
    `definitions`: slicing a property out of the parameters document orphans
    its `#/$defs/...` references, so those tables must be re-attached to keep
    the embedded schema self-contained.

    `rebased_root` is the output of `_k3_rebased_parameters`: when set, the
    whole parameters document is attached instead to arguments that use
    JSON-pointer refs, so refs into its property tree (`#/properties/...`,
    `#`) keep resolving.
    """
    prop = schema if isinstance(schema, dict) else {}
    json_type = prop.get("type")
    xtml_type = (
        _K3_JSON_TO_XTML_TYPE.get(json_type) if isinstance(json_type, str) else None
    )
    if xtml_type is None:
        # Unknown / union type: constrain the key but keep the value permissive.
        return None
    begin = (
        f'{_K3_OPEN}argument key="{_k3_escape_attr(key)}" type="{xtml_type}"{_K3_SEP}'
    )
    if xtml_type == "string":
        # Raw string channel: JSONSchemaFormat can't apply (values are not
        # JSON-quoted), but an enum/const of strings is a finite set that can
        # be enforced exactly with const-string alternation. Enum semantics
        # are exclusive, so this never over-rejects. Fall back to permissive
        # AnyText for open-ended strings or non-representable enums.
        enum_values = prop.get("enum")
        if enum_values is None and isinstance(prop.get("const"), str):
            enum_values = [prop["const"]]
        if (
            isinstance(enum_values, list)
            and enum_values
            and len(enum_values) <= 256
            and all(isinstance(v, str) for v in enum_values)
            and not any("<|" in v for v in enum_values)
        ):
            branches = [ConstStringFormat(value=v) for v in enum_values]
            content: Any = (
                branches[0] if len(branches) == 1 else OrFormat(elements=branches)
            )
        elif (bounded := _k3_bounded_string_regex(prop)) is not None:
            content = RegexFormat(pattern=bounded)
        else:
            content = AnyTextFormat(excludes=[_K3_CLOSE])
    else:
        embedded = prop
        if rebased_root and rebased_root["properties"][key] != prop:
            embedded = dict(rebased_root["properties"][key])
            embedded["$defs"] = {
                **embedded.get("$defs", {}),
                _K3_ROOT_DEF: rebased_root,
            }
        elif root_defs:
            embedded = dict(prop)
            for defs_key, defs_value in root_defs.items():
                embedded.setdefault(defs_key, defs_value)
        content = JSONSchemaFormat(json_schema=embedded)
    return TagFormat(begin=begin, content=content, end=_K3_ARG_CLOSE)


def _k3_permissive_argument_tag() -> TagFormat:
    """A key/type-agnostic `argument` tag: any attributes, raw value.

    Used as a fallback so tools with union/loose schemas still get the XTML
    skeleton constrained without over-rejecting the value.
    """
    return TagFormat(
        begin=_K3_OPEN + "argument ",
        content=SequenceFormat(
            elements=[
                RegexFormat(pattern=r"[^<]*" + _K3_SEP.replace("|", r"\|")),
                AnyTextFormat(excludes=[_K3_CLOSE]),
            ]
        ),
        end=_K3_ARG_CLOSE,
    )


def _k3_arguments_block(parameters: dict[str, Any] | bool) -> Any:
    """Build `argument` tags for a tool's parameter schema.

    Require at least one tag when the root schema declares required properties.
    Otherwise, keep accepting zero-or-more tags. Arguments remain order-agnostic
    and non-unique.
    """
    if not isinstance(parameters, dict):
        return StarFormat(content=_k3_permissive_argument_tag())
    props = parameters.get("properties")
    if not isinstance(props, dict) or not props:
        # No declared properties: allow any argument blocks (or none).
        return StarFormat(content=_k3_permissive_argument_tag())
    root_defs = {
        defs_key: parameters[defs_key]
        for defs_key in ("$defs", "definitions")
        if isinstance(parameters.get(defs_key), dict)
    }
    rebased_root = _k3_rebased_parameters(parameters)
    tags: list[TagFormat] = []
    for key, prop in props.items():
        tag = _k3_argument_tag(key, prop, root_defs, rebased_root)
        tags.append(tag if tag is not None else _k3_permissive_argument_tag())
    inner = tags[0] if len(tags) == 1 else OrFormat(elements=list(tags))
    required = parameters.get("required")
    if isinstance(required, list) and required:
        return PlusFormat(content=inner)
    return StarFormat(content=inner)


def _k3_call_tag(tool: FunctionToolParam) -> TagFormat:
    """One `call` tag: `<|open|>call tool="N" index="<digits>"<|sep|> args`."""
    function = tool.function
    parameters = get_function_parameters(function)
    begin = f'{_K3_OPEN}call tool="{_k3_escape_attr(function.name)}" index="'
    return TagFormat(
        begin=begin,
        content=SequenceFormat(
            elements=[
                RegexFormat(pattern=r"[0-9]+"),
                ConstStringFormat(value=f'"{_K3_SEP}'),
                _k3_arguments_block(parameters),
            ]
        ),
        end=_K3_CALL_CLOSE,
    )


def _k3_response_prefix() -> list[Any]:
    """The response channel that always precedes the tools channel.

    `response` is generated in thinking mode (prefix ends at
    `<|open|>think<|sep|>`) but is part of the generation prefix in
    non-thinking mode, so its open marker is optional. Excluding the reserved
    marker heads commits `<|close|>` to the response-close branch immediately
    and prevents a nested channel from starting inside response text.
    """
    return [
        OptionalFormat(content=ConstStringFormat(value=_K3_RESPONSE_OPEN)),
        TagFormat(
            begin="",
            content=AnyTextFormat(excludes=[_K3_OPEN, _K3_CLOSE, _K3_END_OF_MSG]),
            end=_K3_RESPONSE_CLOSE,
        ),
    ]


def _k3_tools_channel(tools: list[FunctionToolParam]) -> TagFormat:
    return TagFormat(
        begin=_K3_TOOLS_OPEN,
        content=TagsWithSeparatorFormat(
            tags=[_k3_call_tag(tool) for tool in tools],
            separator="",
            at_least_one=True,
        ),
        end=_K3_TOOLS_CLOSE,
    )


@register_vllm_structural_tag("kimi_k3")
def get_kimi_k3_structural_tag(
    tools: list[FunctionToolParam],
    builtin_tools: list[BuiltinToolParam],
    tool_choice: SimplifiedToolChoice,
    reasoning: bool,
    token_suffix: str = "",
) -> StructuralTag:
    del builtin_tools, reasoning, token_suffix

    trailer = OptionalFormat(content=ConstStringFormat(value=_K3_MESSAGE_CLOSE))

    if not tools:
        return StructuralTag(
            format=SequenceFormat(elements=[*_k3_response_prefix(), trailer])
        )

    if tool_choice == "auto":
        tools_part: Any = OptionalFormat(content=_k3_tools_channel(tools))
    elif tool_choice == "forced":
        # K3 rejects named tool choice upstream; treat defensively as a single
        # mandatory call of the first tool.
        tools_part = _k3_tools_channel(tools[:1])
    else:  # required
        tools_part = _k3_tools_channel(tools)

    return StructuralTag(
        format=SequenceFormat(elements=[*_k3_response_prefix(), tools_part, trailer])
    )


# ---------------------------------------------------------------------------
# HYV4 (<tool_calls>/<tool_call>/<arg_key>/<arg_value> structural tokens)
# ---------------------------------------------------------------------------
# HYV4 assistant output after the reasoning gate (``</think:SUF>``):
#   <tool_calls:SUF>
#     <tool_call:SUF>NAME
#       <arg_key:SUF>K</arg_key:SUF><arg_value:SUF>V</arg_value:SUF>
#     </tool_call:SUF>
#   </tool_calls:SUF>
# Adjacent <tool_call> blocks have no separator, and argument values are emitted
# verbatim (no surrounding quotes), so the value body cannot be described by
# JSONSchemaFormat. Only the skeleton (tool names, argument keys, tag order) is
# constrained; each <arg_value> body stays free text.


def _hy_v4_argument_keys(parameters: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Split a tool's argument keys into `(required, optional)`.

    Both lists keep declaration order. Required keys missing from
    `properties` are still treated as required.
    """
    properties = parameters.get("properties") or {}
    required = parameters.get("required") or []
    required_set = set(required)
    required_keys = [k for k in properties if k in required_set]
    required_keys += [k for k in required if k not in properties]
    optional_keys = [k for k in properties if k not in required_set]
    return required_keys, optional_keys


@register_vllm_structural_tag("hy_v4")
def get_hy_v4_structural_tag(
    tools: list[FunctionToolParam],
    builtin_tools: list[BuiltinToolParam],
    tool_choice: SimplifiedToolChoice,
    reasoning: bool,
    token_suffix: str = "",
) -> StructuralTag:
    """Build HYV4 <tool_calls>/<tool_call>/<arg_key>/<arg_value> structural tags.

    Args:
        tools: Normalized function tools the model may call.
        builtin_tools: Unused; HYV4 has no builtin tools.
        tool_choice: Simplified tool choice.
        reasoning: Whether the grammar also covers the reasoning phase.
        token_suffix: Per-checkpoint structural-token suffix including the
            leading colon (e.g. `":6124c78e"`), or `""` when the checkpoint
            uses unsuffixed tokens. The HYV4 tool parser reads it off the
            tokenizer vocab and passes it to `get_model_structural_tag`.

    """
    del builtin_tools

    think_end = f"</think{token_suffix}>"
    tool_calls_begin = f"<tool_calls{token_suffix}>"
    tool_calls_end = f"</tool_calls{token_suffix}>"
    tool_call_begin = f"<tool_call{token_suffix}>"
    tool_call_end = f"</tool_call{token_suffix}>"
    arg_key_begin = f"<arg_key{token_suffix}>"
    arg_key_end = f"</arg_key{token_suffix}>"
    arg_value_begin = f"<arg_value{token_suffix}>"
    arg_value_end = f"</arg_value{token_suffix}>"

    def arg_pair(key: str) -> SequenceFormat:
        return SequenceFormat(
            elements=[
                ConstStringFormat(value=arg_key_begin),
                ConstStringFormat(value=key),
                ConstStringFormat(value=arg_key_end),
                ConstStringFormat(value=arg_value_begin),
                AnyTextFormat(),
                ConstStringFormat(value=arg_value_end),
            ]
        )

    def single_tool_call(tool: FunctionToolParam) -> TagFormat:
        function = tool.function
        parameters = (
            function.parameters if isinstance(function.parameters, dict) else {}
        )
        required_keys, optional_keys = _hy_v4_argument_keys(parameters)
        elements: list[Any] = [arg_pair(k) for k in required_keys]
        if optional_keys:
            # Optional keys may appear in any order, or not at all.
            optional_pairs = [arg_pair(k) for k in optional_keys]
            elements.append(
                StarFormat(
                    content=optional_pairs[0]
                    if len(optional_pairs) == 1
                    else OrFormat(elements=optional_pairs)
                )
            )
        content: Any = (
            SequenceFormat(elements=elements) if elements else AnyTextFormat()
        )
        return TagFormat(
            begin=tool_call_begin + function.name,
            content=content,
            end=tool_call_end,
        )

    tags = [single_tool_call(tool) for tool in tools]

    if tool_choice == "auto":
        block = TagFormat(
            begin=tool_calls_begin,
            content=TagsWithSeparatorFormat(
                tags=tags,
                separator="",
                at_least_one=True,
            ),
            end=tool_calls_end,
        )
        suffix_tag: Any = TriggeredTagsFormat(triggers=[tool_calls_begin], tags=[block])
    else:
        # HYV4 places tool_call blocks back-to-back with no separator. "forced"
        # has already been filtered down to the single named tool and must emit
        # exactly one block.
        suffix_tag = SequenceFormat(
            elements=[
                ConstStringFormat(value=tool_calls_begin),
                TagsWithSeparatorFormat(
                    tags=tags,
                    separator="",
                    at_least_one=True,
                    stop_after_first=tool_choice == "forced",
                ),
                ConstStringFormat(value=tool_calls_end),
            ]
        )

    if not reasoning:
        return StructuralTag(format=suffix_tag)

    # The reasoning phase is constrained too, so the tag must explicitly skip
    # the ``<think>...</think:SUF>`` prefix.
    prefix_tag = TagFormat(begin="", content=AnyTextFormat(), end=think_end)
    return StructuralTag(format=SequenceFormat(elements=[prefix_tag, suffix_tag]))


# ---------------------------------------------------------------------------
# GLM-4.7 tool calls (<tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value>)
# ---------------------------------------------------------------------------
# Assistant output after the reasoning gate (``</think>``):
#   [<text>]
#   <tool_call>NAME<arg_key>K1</arg_key><arg_value>V1</arg_value>...</tool_call>
# Values are raw JSON scalars: strings verbatim (unquoted), other types as
# bare JSON, matching how the chat template serializes tool-call history.

_GLM_4_7_VALUE_EXCLUDES = [
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<arg_key>",
    "</arg_key>",
    "<arg_value>",
    "</arg_value>",
]


# Only scalar values are pinned as bare JSON. Array and object values stay raw
# text: a JSON grammar there admits only JSON escapes after a backslash, so text
# the model writes with bare backslashes (a Windows path) is forced into escapes
# the model gives near-zero probability. The parser keeps the raw text when such
# a value is not valid JSON.
_GLM_4_7_JSON_SCALAR_TYPES = frozenset({"integer", "number", "boolean", "null"})


def _glm_4_7_value_format(prop: dict[str, Any]) -> Any:
    if "enum" in prop:
        values = [
            ConstStringFormat(value=v if isinstance(v, str) else json.dumps(v))
            for v in prop["enum"]
        ]
        return values[0] if len(values) == 1 else OrFormat(elements=values)
    prop_type = prop.get("type")
    types = prop_type if isinstance(prop_type, list) else [prop_type]
    if not types or not all(t in _GLM_4_7_JSON_SCALAR_TYPES for t in types):
        return AnyTextFormat(excludes=_GLM_4_7_VALUE_EXCLUDES)
    formats = [JSONSchemaFormat(json_schema={"type": t}) for t in types]
    return formats[0] if len(formats) == 1 else OrFormat(elements=formats)


def _glm_4_7_plain_properties(params: dict[str, Any]) -> dict[str, Any] | None:
    """Return `properties` when the schema is a plain object schema."""
    properties = params.get("properties")
    if (
        not isinstance(properties, dict)
        or not properties
        or params.get("additionalProperties") is True
        or any(
            key in params
            for key in ("$ref", "allOf", "anyOf", "oneOf", "patternProperties")
        )
    ):
        return None
    return properties


def _glm_4_7_tool_tag(tool: FunctionToolParam) -> TagFormat:
    """Shallow tag for a non-strict tool: keys and scalar value types pinned."""
    properties = _glm_4_7_plain_properties(tool.function.parameters or {})
    if properties is None:
        return TagFormat(
            begin=f"<tool_call>{tool.function.name}",
            content=JSONSchemaFormat(
                json_schema=True, style="glm_xml", any_order=False
            ),
            end="</tool_call>",
        )
    pairs: list[Any] = [
        SequenceFormat(
            elements=[
                ConstStringFormat(value=f"<arg_key>{key}</arg_key><arg_value>"),
                _glm_4_7_value_format(prop),
                ConstStringFormat(value="</arg_value>"),
            ]
        )
        for key, prop in properties.items()
    ]
    content: Any = (
        StarFormat(content=pairs[0] if len(pairs) == 1 else OrFormat(elements=pairs))
        if pairs
        else ConstStringFormat(value="")
    )
    return TagFormat(
        begin=f"<tool_call>{tool.function.name}",
        content=content,
        end="</tool_call>",
    )


def _glm_4_7_strict_tool_tag(tool: FunctionToolParam) -> TagFormat:
    """Schema-pinned tag matching the xgrammar builtin's strict content."""
    return TagFormat(
        begin=f"<tool_call>{tool.function.name}",
        content=JSONSchemaFormat(
            json_schema=tool.function.parameters
            if tool.function.parameters is not None
            else True,
            style="glm_xml",
            any_order=False,
        ),
        end="</tool_call>",
    )


@register_vllm_structural_tag("glm_4_7")
def get_glm_4_7_structural_tag(
    function_tools: list[FunctionToolParam],
    builtin_tools: list[BuiltinToolParam],
    tool_choice: Any,
    reasoning: bool,
    token_suffix: str = "",
) -> StructuralTag:
    """Build the GLM-4.7 structural tag, dispatching per tool on strictness.

    Args:
        function_tools: Normalized function tools with `strict` pinned by
            `resolve_tool_strictness`.
        builtin_tools: Unused; GLM-4.7 has no builtin tools.
        tool_choice: Simplified tool choice (`auto` / `required` /
            `forced`).
        reasoning: Whether the grammar also covers the reasoning phase.
        token_suffix: Unused; GLM-4.7 structural tokens are fixed.

    """
    del builtin_tools, token_suffix

    if function_tools and all(tool.function.strict for tool in function_tools):
        # Strict-only requests stay byte-identical to the xgrammar builtin.
        dumped_choice: Any = (
            {"type": "function", "function": {"name": function_tools[0].function.name}}
            if tool_choice == "forced"
            else tool_choice
        )
        dumped_tools = []
        for tool in function_tools:
            function: dict[str, Any] = {"name": tool.function.name, "strict": True}
            if tool.function.description is not None:
                function["description"] = tool.function.description
            if tool.function.parameters is not None:
                function["parameters"] = tool.function.parameters
            dumped_tools.append({"type": "function", "function": function})
        return get_xgrammar_model_structural_tag(
            model="glm_4_7",
            tools=dumped_tools,
            tool_choice=dumped_choice,
            reasoning=reasoning,
        )

    tags = [
        _glm_4_7_strict_tool_tag(tool)
        if tool.function.strict
        else _glm_4_7_tool_tag(tool)
        for tool in function_tools
    ]
    if tool_choice == "auto":
        # Keep the trigger itself out of the excludes so tag dispatch works.
        suffix_tag: Any = TriggeredTagsFormat(
            triggers=["<tool_call>"],
            tags=tags,
            excludes=[e for e in _GLM_4_7_VALUE_EXCLUDES if e != "<tool_call>"],
        )
    else:
        suffix_tag = TagsWithSeparatorFormat(
            tags=tags,
            separator="",
            at_least_one=True,
            stop_after_first=tool_choice == "forced",
        )
    if reasoning:
        prefix_tag = TagFormat(
            begin="",
            content=AnyTextFormat(excludes=_GLM_4_7_VALUE_EXCLUDES),
            end="</think>",
        )
        return StructuralTag(format=SequenceFormat(elements=[prefix_tag, suffix_tag]))
    return StructuralTag(format=suffix_tag)
