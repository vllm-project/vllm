# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""INTELLECT-4 parser for reasoning, content and tool calls.

An INTELLECT-4 completion (see `vllm/renderers/intellect4_encoding.py`)::

    reasoning<｜user｜><｜content｜>On it.</｜content｜></｜user｜>
    <｜tool｜><｜name｜>bash</｜name｜><｜content｜>
      <｜arg｜><｜name｜>command</｜name｜><｜content｜>ls -la</｜content｜></｜arg｜>
    </｜content｜></｜tool｜><｜return｜>

(Line breaks and indentation are for reading only.) Untagged text is reasoning,
the `<｜content｜>` field of a `<｜user｜>` block is content, and a `<｜tool｜>`
block is a tool call. Every tag is one special token and matches by token ID,
so the same spelling in reasoning, a message or a tool name stays text. A
call's arguments reach the argument converter as text, where the closing
sequence of a value ends it whether it is tokens or spelled out.

A constrained request keeps this format. The reasoning stays free, and the
grammar starts at the `<｜user｜>` or `<｜tool｜>` token that ends it: a
structured output is the content of a `<｜user｜>` block, and constrained tool
calls are `<｜tool｜>` blocks (the `intellect4` structural tag below).

Two-pass parsing through the reasoning and tool adapters lexes the tool pass
as text, so the registered `intellect4` parsers select this parser as one
unified parser instead.
"""

from __future__ import annotations

import functools
import json
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from openai.types.responses import ToolChoiceCustom, ToolChoiceFunction
from xgrammar import StructuralTag
from xgrammar.openai_tool_call_schema import BuiltinToolParam, FunctionToolParam
from xgrammar.structural_tag import (
    AnyTextFormat,
    ConstStringFormat,
    Format,
    JSONSchemaFormat,
    OptionalFormat,
    OrFormat,
    PlusFormat,
    SequenceFormat,
    StarFormat,
    TagFormat,
    TagsWithSeparatorFormat,
    TriggeredTagsFormat,
)

import vllm.envs as envs
from vllm.entrypoints.generate.base.protocol import DeltaMessage
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionNamedToolChoiceParam,
    ChatCompletionRequest,
)
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.exceptions import VLLMValidationError
from vllm.logger import init_logger
from vllm.parser.abstract_parser import (
    _xgrammar_supports,
    structured_outputs_to_format,
)
from vllm.parser.engine.adapters import ParserEngineReasoningAdapter
from vllm.parser.engine.events import EventType, SemanticEvent
from vllm.parser.engine.parser_engine import ParserEngine
from vllm.parser.engine.parser_engine_config import (
    ParserEngineConfig,
    ParserState,
    Transition,
)
from vllm.renderers.intellect4_encoding import RETURN, TAGS, close_tag, open_tag
from vllm.sampling_params import StructuredOutputsParams
from vllm.tool_parsers.abstract_tool_parser import Tool, ToolParser
from vllm.tool_parsers.schema_types import ParameterTypesCache, convert_value
from vllm.tool_parsers.structural_tag_registry import (
    SimplifiedToolChoice,
    get_function_parameters,
    get_model_structural_tag,
    limit_to_single_tool_call,
    register_vllm_structural_tag,
)
from vllm.tool_parsers.tool_strict_level import ToolStrictLevel

if TYPE_CHECKING:
    from vllm.tokenizers import TokenizerLike

logger = init_logger(__name__)

_TERMINALS = {
    "USER_START": open_tag("user"),
    "USER_END": close_tag("user"),
    "TOOL_START": open_tag("tool"),
    "TOOL_END": close_tag("tool"),
    "NAME_START": open_tag("name"),
    "NAME_END": close_tag("name"),
    "FIELD_START": open_tag("content"),
    "FIELD_END": close_tag("content"),
    "ARG_START": open_tag("arg"),
    "ARG_END": close_tag("arg"),
    "RETURN": RETURN,
}

# The most tokens that spell `RETURN` as text: a token is at least one byte.
_RETURN_TEXT_TOKENS = len(RETURN.encode())
_ARG_START = open_tag("arg") + open_tag("name")
_KEY_END = close_tag("name") + open_tag("content")
_VALUE_END = close_tag("content") + close_tag("arg")


def _skip_whitespace(text: str, pos: int) -> int:
    while pos < len(text) and text[pos].isspace():
        pos += 1
    return pos


def _ends_value(body: str, pos: int) -> bool:
    """Whether `_VALUE_END` at `pos` closes a value: what follows it, past
    any whitespace, is the next argument or the end of the body."""
    pos = _skip_whitespace(body, pos + len(_VALUE_END))
    if pos < len(body) and body.startswith(_TERMINALS["FIELD_END"], pos):
        pos = _skip_whitespace(body, pos + len(_TERMINALS["FIELD_END"]))
        return pos == len(body)
    return pos == len(body) or body.startswith(_TERMINALS["ARG_START"], pos)


def _intellect4_arg_converter(raw_args: str, partial: bool) -> str:
    """The JSON object of the complete arguments in a tool call body.

    A value ends at `</｜content｜></｜arg｜>` followed, past any whitespace, by
    the next `<｜arg｜>` or the end of the body. The engine passes the body as
    text, so that sequence ends a value whether it is tokens or spelled out.
    An argument cut off is left out. One linear scan; values stay raw
    strings, which `Intellect4Parser._fix_arg_types` then types by the
    tool's parameter schema.
    """
    arguments: dict[str, str] = {}
    start = raw_args.find(_ARG_START)
    while start != -1:
        key_end = raw_args.find(_KEY_END, start + len(_ARG_START))
        if key_end == -1:
            break
        value_start = key_end + len(_KEY_END)
        value_end = raw_args.find(_VALUE_END, value_start)
        while value_end != -1 and not _ends_value(raw_args, value_end):
            value_end = raw_args.find(_VALUE_END, value_end + 1)
        if value_end == -1:
            break
        arguments[raw_args[start + len(_ARG_START) : key_end]] = raw_args[
            value_start:value_end
        ]
        start = raw_args.find(_ARG_START, value_end + len(_VALUE_END))
    return json.dumps(arguments, ensure_ascii=False)


def _decode_value(raw: str) -> Any:
    """The JSON value `raw` spells, else `raw` itself. Python also reads
    `NaN` and the infinities, which are not JSON."""
    try:
        value = json.loads(raw)
        json.dumps(value, allow_nan=False)
    except ValueError:
        return raw
    return value


@functools.cache
def intellect4_config() -> ParserEngineConfig:
    transitions: dict[tuple[ParserState, str], Transition] = {
        # A <｜user｜> block holds the visible message. Its optional <｜name｜>
        # stays in the header state, which emits nothing.
        (ParserState.REASONING, "USER_START"): Transition(
            ParserState.MESSAGE_HEADER,
            (EventType.REASONING_END,),
        ),
        (ParserState.MESSAGE_HEADER, "NAME_START"): Transition(
            ParserState.MESSAGE_HEADER,
            (),
        ),
        (ParserState.MESSAGE_HEADER, "NAME_END"): Transition(
            ParserState.MESSAGE_HEADER,
            (),
        ),
        (ParserState.MESSAGE_HEADER, "FIELD_START"): Transition(
            ParserState.CONTENT,
            (),
        ),
        (ParserState.CONTENT, "FIELD_END"): Transition(
            ParserState.MESSAGE_HEADER,
            (),
        ),
        # Untagged text after a block is reasoning again.
        (ParserState.MESSAGE_HEADER, "USER_END"): Transition(
            ParserState.REASONING,
            (EventType.REASONING_START,),
        ),
        (ParserState.CONTENT, "USER_END"): Transition(
            ParserState.REASONING,
            (EventType.REASONING_START,),
        ),
        (ParserState.REASONING, "TOOL_START"): Transition(
            ParserState.TOOL_PREAMBLE,
            (EventType.REASONING_END, EventType.TOOL_CALL_START),
        ),
        (ParserState.TOOL_PREAMBLE, "NAME_START"): Transition(
            ParserState.TOOL_NAME,
            (),
        ),
        (ParserState.TOOL_NAME, "NAME_END"): Transition(
            ParserState.TOOL_BETWEEN,
            (),
        ),
        (ParserState.TOOL_BETWEEN, "FIELD_START"): Transition(
            ParserState.TOOL_ARGS,
            (),
        ),
    }
    # The stop token arrives without text; keep it out of the output. A call
    # it cuts off is read like a truncated one.
    for state in (
        ParserState.REASONING,
        ParserState.MESSAGE_HEADER,
        ParserState.CONTENT,
        ParserState.TOOL_PREAMBLE,
        ParserState.TOOL_NAME,
        ParserState.TOOL_BETWEEN,
        ParserState.TOOL_ARGS,
    ):
        transitions[(state, "RETURN")] = Transition(state, ())
    # The tags inside a tool call body are its raw arguments, which
    # _intellect4_arg_converter reads.
    for terminal in (
        "ARG_START",
        "ARG_END",
        "NAME_START",
        "NAME_END",
        "FIELD_START",
        "FIELD_END",
    ):
        transitions[(ParserState.TOOL_ARGS, terminal)] = Transition(
            ParserState.TOOL_ARGS,
            (EventType.ARG_VALUE_CHUNK,),
        )
    for state in (
        ParserState.TOOL_PREAMBLE,
        ParserState.TOOL_NAME,
        ParserState.TOOL_BETWEEN,
        ParserState.TOOL_ARGS,
    ):
        transitions[(state, "TOOL_END")] = Transition(
            ParserState.REASONING,
            (EventType.TOOL_CALL_END, EventType.REASONING_START),
        )

    return ParserEngineConfig(
        name="intellect4",
        initial_state=ParserState.REASONING,
        terminals=_TERMINALS,
        token_id_terminals=dict(_TERMINALS),
        transitions=transitions,
        arg_converter=_intellect4_arg_converter,
        stream_arg_deltas=False,
        tool_args_json=False,
        # A prompt ends at one of these, so the <｜user｜> and <｜tool｜> items
        # of earlier turns do not count as the end of this turn's reasoning.
        turn_boundary_tokens=frozenset({close_tag("environment"), RETURN}),
        # The tags delimit every field, and the renderer writes a turn back
        # exactly as it was generated.
        strip_trailing_reasoning_whitespace=False,
        drop_whitespace_only_content_before_tools=False,
        strip_content_whitespace_with_tools=False,
    )


_JSON_TYPES = frozenset({"integer", "number", "boolean", "null", "object", "array"})
# Text the grammar leaves free never spells a tag, which the parser would read
# as structure.
_NO_TAGS = list(TAGS)


def _named(name: str) -> str:
    """The name of a call or argument, up to the start of its content."""
    return (
        _TERMINALS["NAME_START"]
        + name
        + _TERMINALS["NAME_END"]
        + _TERMINALS["FIELD_START"]
    )


def _resolve_ref(schema: Any, root: dict[str, Any]) -> Any:
    """The schema a chain of local `$ref`s (`#/$defs/...` or
    `#/definitions/...`) leads to, with each referring schema's other keys
    kept. A cycle or a reference it cannot follow ends the chain."""
    seen: set[str] = set()
    while isinstance(schema, dict):
        ref = schema.get("$ref")
        if not isinstance(ref, str) or ref in seen:
            break
        seen.add(ref)
        kind, _, name = ref.removeprefix("#/").partition("/")
        definitions = root.get(kind) if kind in ("$defs", "definitions") else None
        target = definitions.get(name) if isinstance(definitions, dict) else None
        if not isinstance(target, dict):
            break
        schema = {**target, **{k: v for k, v in schema.items() if k != "$ref"}}
    return schema


def _raw_text() -> AnyTextFormat:
    return AnyTextFormat(excludes=_NO_TAGS)


def _value_format(schema: Any, root_defs: dict[str, Any]) -> Format:
    """One argument value as the parser reads it: a string raw, any other
    single type as JSON. The value of any other schema is free text: the
    parser reads a union as whichever of its types the text parses as, and
    an untyped schema as the JSON value the text spells, if any. `schema`
    has its local `$ref` resolved."""
    json_type = schema.get("type") if isinstance(schema, dict) else None
    if json_type == "string":
        choices = [schema["const"]] if "const" in schema else schema.get("enum")
        if (
            isinstance(choices, list)
            and choices
            and all(
                isinstance(c, str) and not any(tag in c for tag in TAGS)
                for c in choices
            )
        ):
            values = [ConstStringFormat(value=choice) for choice in choices]
            return values[0] if len(values) == 1 else OrFormat(elements=values)
        return _raw_text()
    if isinstance(json_type, str) and json_type in _JSON_TYPES:
        return JSONSchemaFormat(
            json_schema={**root_defs, **schema},
            excludes=_NO_TAGS,
        )
    return _raw_text()


def _arguments_format(parameters: dict[str, Any] | bool) -> Format:
    """The arguments of a call, in any order. At least one is written if the
    schema requires any; which ones, and that none repeats, is not enforced."""
    properties = parameters.get("properties") if isinstance(parameters, dict) else None
    if not isinstance(properties, dict) or not properties:
        # No declared arguments: any names and values, or none.
        return StarFormat(
            content=SequenceFormat(
                elements=[
                    TagFormat(
                        begin=_TERMINALS["ARG_START"] + _TERMINALS["NAME_START"],
                        content=AnyTextFormat(excludes=_NO_TAGS),
                        end=_TERMINALS["NAME_END"] + _TERMINALS["FIELD_START"],
                    ),
                    TagFormat(begin="", content=_raw_text(), end=_VALUE_END),
                ]
            )
        )
    assert isinstance(parameters, dict)
    # A property sliced out of the schema loses the definitions it refers to.
    root_defs = {
        key: parameters[key]
        for key in ("$defs", "definitions")
        if isinstance(parameters.get(key), dict)
    }
    arguments: list[Format] = [
        TagFormat(
            begin=_TERMINALS["ARG_START"] + _named(key),
            content=_value_format(_resolve_ref(schema, root_defs), root_defs),
            end=_VALUE_END,
        )
        for key, schema in properties.items()
    ]
    argument = arguments[0] if len(arguments) == 1 else OrFormat(elements=arguments)
    if parameters.get("required"):
        return PlusFormat(content=argument)
    return StarFormat(content=argument)


@register_vllm_structural_tag("intellect4")
def get_intellect4_structural_tag(
    tools: list[FunctionToolParam],
    builtin_tools: list[BuiltinToolParam],
    tool_choice: SimplifiedToolChoice,
    reasoning: bool,
    token_suffix: str = "",
) -> StructuralTag:
    """The tool calls of a completion, from the token that ends its reasoning."""
    del builtin_tools, reasoning, token_suffix
    calls = [
        TagFormat(
            begin=_TERMINALS["TOOL_START"] + _named(tool.function.name),
            content=_arguments_format(get_function_parameters(tool.function)),
            end=_TERMINALS["FIELD_END"] + _TERMINALS["TOOL_END"],
        )
        for tool in tools
    ]
    if tool_choice == "auto":
        # The text around the calls stays free: messages to the user, and
        # the reasoning between them.
        return StructuralTag(
            format=TriggeredTagsFormat(triggers=[_TERMINALS["TOOL_START"]], tags=calls)
        )
    return StructuralTag(
        format=SequenceFormat(
            elements=[
                TagsWithSeparatorFormat(
                    tags=calls,
                    separator="",
                    at_least_one=True,
                    stop_after_first=tool_choice == "forced",
                ),
                # The model yields with this token, which the grammar would
                # otherwise mask once the calls are complete.
                OptionalFormat(content=ConstStringFormat(value=RETURN)),
            ]
        )
    )


def _message(content: Format) -> Format:
    """A `<｜user｜>` message that holds `content`, then the end of the turn.
    xgrammar cannot keep the tags out of a regex or grammar."""
    if isinstance(content, JSONSchemaFormat):
        content.excludes = [*content.excludes, *_NO_TAGS]
    elif isinstance(content, OrFormat) and any(
        isinstance(choice, ConstStringFormat)
        and any(tag in choice.value for tag in TAGS)
        for choice in content.elements
    ):
        raise VLLMValidationError(
            "INTELLECT-4 structured output choices cannot contain the format's tags.",
            parameter="structured_outputs",
        )
    return SequenceFormat(
        elements=[
            ConstStringFormat(
                value=_TERMINALS["USER_START"] + _TERMINALS["FIELD_START"]
            ),
            content,
            ConstStringFormat(value=_TERMINALS["FIELD_END"] + _TERMINALS["USER_END"]),
            OptionalFormat(content=ConstStringFormat(value=RETURN)),
        ]
    )


class Intellect4Parser(ParserEngine):
    """INTELLECT-4 parser backed by the declarative parser engine."""

    # The engine reads the tags in the output text, which only this keeps.
    always_adjust_request = True

    def __init__(
        self,
        tokenizer: TokenizerLike,
        tools: list[Tool] | None = None,
        **kwargs,
    ) -> None:
        kwargs.setdefault("parser_engine_config", intellect4_config())
        super().__init__(tokenizer, tools, **kwargs)
        self._parameter_types = ParameterTypesCache()
        # A tag missing from the vocabulary would match as text instead.
        missing = sorted(set(_TERMINALS.values()) - self.vocab.keys())
        if missing:
            raise ValueError(
                f"The tokenizer lacks INTELLECT-4 special tokens: {missing}"
            )
        self._return_token_id = self.vocab[RETURN]

    def adjust_request(
        self, request: ChatCompletionRequest | ResponsesRequest
    ) -> ChatCompletionRequest | ResponsesRequest:
        request = super().adjust_request(request)
        tag = self._structural_tag(request)
        if tag is not None:
            request.structured_outputs = StructuredOutputsParams(
                structural_tag=json.dumps(tag.model_dump())
            )
            if isinstance(request, ResponsesRequest):
                request.text = None
            else:
                request.response_format = None
        return request

    def _structural_tag(
        self, request: ChatCompletionRequest | ResponsesRequest
    ) -> StructuralTag | None:
        """The request's constraints in the model's own format, or `None` if
        the request has none or frames its output itself."""
        tool_choice = request.tool_choice
        is_auto = tool_choice == "auto"
        forced = tool_choice == "required" or isinstance(
            tool_choice,
            (ChatCompletionNamedToolChoiceParam, ToolChoiceFunction, ToolChoiceCustom),
        )
        calls_allowed = bool(request.tools) and (is_auto or forced)

        answer = None
        output = request.extract_structured_outputs()
        if output is not None and calls_allowed and forced:
            logger.warning_once(
                "structured outputs are ignored because tool_choice forces tool call.",
                scope="local",
            )
        elif output is not None:
            if output.structural_tag is not None:
                return None
            # Another backend would constrain the output from outside the
            # message, where the model could never end its reasoning.
            if not _xgrammar_supports(output):
                raise VLLMValidationError(
                    "INTELLECT-4 structured outputs need a constraint that "
                    "xgrammar supports.",
                    parameter="structured_outputs",
                )
            content = structured_outputs_to_format(output)
            if content is not None:
                answer = _message(content)

        calls = None
        # Beside a structured answer, calls are the only other way to reply.
        if calls_allowed and (
            forced or answer is not None or envs.VLLM_ENFORCE_STRICT_TOOL_CALLING
        ):
            strict_level = self.tool_strict_level or ToolStrictLevel.AUTO
            single_call = request.parallel_tool_calls is False
            if single_call and answer is None:
                # Limiting the call count needs the call envelope in the grammar.
                strict_level = max(strict_level, ToolStrictLevel.FUNCTION)
            calls = get_model_structural_tag(
                model="intellect4",
                tools=request.tools,
                tool_choice="required" if answer is not None else tool_choice,
                reasoning=False,
                strict_level=strict_level,
            )
            if calls is not None and single_call:
                limit_to_single_tool_call(calls)

        if answer is None:
            return calls
        if calls is None:
            return StructuralTag(format=answer)
        return StructuralTag(format=OrFormat(elements=[calls.format, answer]))

    def _preprocess_feed(
        self,
        delta_text: str,
        delta_token_ids: Sequence[int],
    ) -> tuple[str, Sequence[int]]:
        """The engine keeps the stop token in the IDs and leaves its text out.
        Without that text, the scanner would take a `<｜return｜>` the model
        wrote as text for the stop token. Text that ends in the tag already
        holds it unless the tokens before the stop token spell it."""
        if not delta_token_ids or delta_token_ids[-1] != self._return_token_id:
            return delta_text, delta_token_ids
        if delta_text.endswith(RETURN) and not self.model_tokenizer.decode(
            delta_token_ids[-_RETURN_TEXT_TOKENS - 1 : -1]
        ).endswith(RETURN):
            return delta_text, delta_token_ids
        return delta_text + RETURN, delta_token_ids

    def _fix_arg_types(self, args_json: str, func_name: str, streamed: str = "") -> str:
        """Type each raw value by the types its schema admits, following
        local `$ref`s and unions. A value with no type is the JSON value it
        spells, and stays a string only when it is not JSON. `args_json` is
        kept when the typed JSON would rewrite `streamed`, the JSON already
        sent for this call."""
        try:
            arguments = json.loads(args_json)
        except ValueError:
            return args_json
        if not isinstance(arguments, dict):
            return args_json
        properties, extra = self._parameter_types.for_tools(self._tools).get(
            func_name, ({}, None)
        )
        for key, raw in arguments.items():
            if isinstance(raw, str):
                arguments[key] = convert_value(
                    raw, properties.get(key, extra), _decode_value
                )
        typed = json.dumps(arguments, ensure_ascii=False)
        return typed if typed.startswith(streamed) else args_json

    def _events_to_delta(
        self,
        events: list[SemanticEvent],
        finished: bool = False,
    ) -> DeltaMessage | None:
        delta = super()._events_to_delta(events, finished)
        # The engine holds back text that follows a tool call in the same
        # delta. Here that text is a <｜user｜> message, which is content
        # wherever it comes.
        if not self._deferred_content:
            return delta
        held, self._deferred_content = self._deferred_content, ""
        if delta is None:
            return DeltaMessage(content=held)
        delta.content = (delta.content or "") + held
        return delta


class Intellect4ReasoningParser(ParserEngineReasoningAdapter):
    """Selects `Intellect4Parser` as the reasoning parser. The engine asks this
    one where the reasoning ends, to hold a grammar back until then."""

    _parser_engine_cls = Intellect4Parser

    @classmethod
    def unified_parser_cls(cls) -> type[Intellect4Parser]:
        return Intellect4Parser


class Intellect4ToolParser(ToolParser):
    """Selects `Intellect4Parser` as the tool parser; `Intellect4Parser`
    extracts the tool calls."""

    @classmethod
    def unified_parser_cls(cls) -> type[Intellect4Parser]:
        return Intellect4Parser
