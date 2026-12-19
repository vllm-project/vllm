# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the engine-based INTELLECT-4 parser.

The tokenizer has one token per tag and one per character of any other text,
so a tag spelled out as text has different token IDs from the tag itself.
"""

import json

import pytest
from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers
from transformers import TokenizersBackend
from xgrammar import Grammar, StructuralTag
from xgrammar.testing import _is_grammar_accept_string

import vllm.envs as envs
from tests.parser.engine.conftest import make_mock_tokenizer
from vllm.config import StructuredOutputsConfig, VllmConfig
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionNamedFunction,
    ChatCompletionNamedToolChoiceParam,
    ChatCompletionRequest,
    ChatCompletionToolsParam,
    FunctionDefinition,
)
from vllm.exceptions import VLLMValidationError
from vllm.parser.intellect4 import Intellect4Parser
from vllm.parser.parser_manager import ParserManager
from vllm.reasoning import ReasoningParserManager
from vllm.renderers.intellect4_encoding import RETURN, TAGS, close_tag, open_tag
from vllm.tool_parsers.structural_tag_registry import get_model_structural_tag
from vllm.tool_parsers.tool_strict_level import ToolStrictLevel
from vllm.v1.structured_output.backend_types import StructuredOutputOptions
from vllm.v1.structured_output.backend_xgrammar import XgrammarBackend

_ELEMENTS = ("environment", "user", "tool", "name", "content", "arg")
_TAGS = [tag(name) for name in _ELEMENTS for tag in (open_tag, close_tag)] + [RETURN]
_VOCAB = {tag: 1000 + k for k, tag in enumerate(_TAGS)} | {"｜": 999}

TOOL_FLAGS = {"tool_parser_name": "intellect4", "enable_auto_tools": True}
TOOLS = [
    ChatCompletionToolsParam(
        function=FunctionDefinition(
            name="get_weather",
            parameters={
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "days": {"type": "integer"},
                    "units": {"type": ["string", "null"]},
                },
            },
        )
    )
]


@pytest.fixture
def tokenizer():
    return make_mock_tokenizer(_VOCAB, special_tokens=_TAGS)


@pytest.fixture
def parser(tokenizer) -> Intellect4Parser:
    return make_parser(tokenizer)


def make_parser(tokenizer) -> Intellect4Parser:
    parser_cls = ParserManager.get_parser(
        **TOOL_FLAGS, reasoning_parser_name="intellect4"
    )
    assert parser_cls is not None and issubclass(parser_cls, Intellect4Parser)
    return parser_cls(tokenizer, TOOLS)


def make_request(**kwargs) -> ChatCompletionRequest:
    kwargs.setdefault("tools", TOOLS)
    return ChatCompletionRequest(messages=[{"role": "user", "content": "hi"}], **kwargs)


def ids(*pieces: str) -> list[int]:
    """Token IDs: a piece that is a tag is its token, any other text is
    character tokens."""
    out: list[int] = []
    for piece in pieces:
        if piece in _TAGS:
            out.append(_VOCAB[piece])
        else:
            out.extend(_VOCAB.get(char, ord(char)) for char in piece)
    return out


def user_message(text: str) -> list[str]:
    return ["<｜user｜>", "<｜content｜>", text, "</｜content｜>", "</｜user｜>"]


def tool_call(name: str, **arguments: str) -> list[str]:
    pieces = ["<｜tool｜>", "<｜name｜>", name, "</｜name｜>", "<｜content｜>"]
    for key, value in arguments.items():
        pieces += ["<｜arg｜>", "<｜name｜>", key, "</｜name｜>"]
        pieces += ["<｜content｜>", value, "</｜content｜>", "</｜arg｜>"]
    return pieces + ["</｜content｜>", "</｜tool｜>"]


def text_of(parser, token_ids: list[int], stop_text: bool = True) -> str:
    """The text of `token_ids`. The engine leaves out the stop token's text."""
    if not stop_text and token_ids[-1:] == ids(RETURN):
        token_ids = token_ids[:-1]
    return parser.model_tokenizer.decode(token_ids)


def parse(parser, token_ids: list[int], request=None, stop_text: bool = True):
    """Reasoning, content and `(name, arguments)` of each call."""
    reasoning, content, calls = parser.parse(
        text_of(parser, token_ids, stop_text),
        request or make_request(),
        model_output_token_ids=token_ids,
    )
    return (
        reasoning,
        content,
        [(call.name, json.loads(call.arguments)) for call in calls or []],
    )


def stream(
    parser,
    token_ids: list[int],
    request=None,
    chunk_size: int = 1,
    tail: int = 0,
    stop_text: bool = True,
):
    """The same result from `chunk_size` tokens per delta, the last `tail`
    tokens in one, and the deltas."""
    request = request or make_request()
    reasoning, content, calls, deltas = "", "", {}, []
    split = len(token_ids) - tail
    chunks = [token_ids[k : k + chunk_size] for k in range(0, split, chunk_size)]
    chunks += [token_ids[split:]] if tail else []
    for k, chunk in enumerate(chunks):
        delta = parser.parse_delta(
            text_of(parser, chunk, stop_text),
            chunk,
            request,
            finished=k == len(chunks) - 1,
        )
        deltas.append(delta)
        if delta is None:
            continue
        reasoning += delta.reasoning or ""
        content += delta.content or ""
        for call in delta.tool_calls:
            name, arguments = calls.get(call.index, ("", ""))
            calls[call.index] = (
                name + (call.function.name or ""),
                arguments + (call.function.arguments or ""),
            )
    parsed = [
        (name, json.loads(arguments)) for _, (name, arguments) in sorted(calls.items())
    ]
    return (reasoning or None, content or None, parsed), deltas


COMPLETION = [
    "I should check.",
    *user_message("On it."),
    *tool_call("get_weather", city="Paris", days="2", units="null", extra="7"),
    RETURN,
]


class TestParse:
    def test_reasoning_content_and_typed_arguments(self, parser):
        reasoning, content, calls = parse(parser, ids(*COMPLETION))
        assert (reasoning, content) == ("I should check.", "On it.")
        # The tool's parameter schema types each raw value; one with no
        # schema is the JSON value it spells.
        assert calls == [
            ("get_weather", {"city": "Paris", "days": 2, "units": None, "extra": 7})
        ]
        assert parser.count_reasoning_tokens([]) == len("I should check.")

    def test_untagged_text_alone_is_reasoning(self, parser):
        assert parse(parser, ids("just thinking")) == ("just thinking", None, [])

    def test_message_name_is_not_content(self, parser):
        named = ["<｜user｜>", "<｜name｜>", "bot", "</｜name｜>"]
        named += ["<｜content｜>", "hi", "</｜content｜>", "</｜user｜>"]
        assert parse(parser, ids("r", *named)) == ("r", "hi", [])

    def test_blocks_in_any_order(self, parser):
        pieces = ["a", *user_message("b"), "c", *tool_call("get_weather")]
        pieces += [*user_message("d"), "e"]
        expected = ("ace", "bd", [("get_weather", {})])
        assert parse(parser, ids(*pieces)) == expected
        assert stream(make_parser(parser.model_tokenizer), ids(*pieces))[0] == expected

    def test_whitespace_is_kept(self, parser):
        pieces = ["think \n", *user_message(" spaced \n")]
        pieces += tool_call("get_weather", city=" x ")
        assert parse(parser, ids(*pieces)) == (
            "think \n",
            " spaced \n",
            [("get_weather", {"city": " x "})],
        )

    def test_unclosed_message_keeps_its_text(self, parser):
        token_ids = ids("<｜user｜>", "<｜content｜>", "cut off")
        assert parse(parser, token_ids) == (None, "cut off", [])

    def test_call_without_a_name_is_dropped(self, parser):
        pieces = ["<｜tool｜>", "<｜content｜>", "</｜content｜>", "</｜tool｜>"]
        assert parse(parser, ids(*pieces)) == (None, None, [])


def separated_call(name: str, separator: str, **arguments: str) -> list[str]:
    """A call with `separator` before, between and after its arguments."""
    pieces = ["<｜tool｜>", "<｜name｜>", name, "</｜name｜>", "<｜content｜>"]
    for key, value in arguments.items():
        pieces += [separator, "<｜arg｜>", "<｜name｜>", key, "</｜name｜>"]
        pieces += ["<｜content｜>", value, "</｜content｜>", "</｜arg｜>"]
    return pieces + [separator, "</｜content｜>", "</｜tool｜>"]


class TestArguments:
    """How the parser reads the arguments of a call body."""

    @pytest.mark.parametrize("separator", ["\n", " \n\t"])
    def test_whitespace_around_arguments_is_skipped(self, tokenizer, separator):
        token_ids = ids(*separated_call("get_weather", separator, city="P", days="2"))
        expected = (None, None, [("get_weather", {"city": "P", "days": 2})])
        assert parse(make_parser(tokenizer), token_ids) == expected
        assert stream(make_parser(tokenizer), token_ids, chunk_size=3)[0] == expected

    def test_a_cut_off_call_keeps_its_complete_arguments(self, parser):
        arguments = {f"k{i}": f"v{i}" for i in range(1000)}
        pieces = separated_call("get_weather", "\n", **arguments, last="v")
        # Cut inside the value of `last`, as `max_tokens` would.
        cut = pieces[: pieces.index("last") + 3] + ["trunc"]
        assert parse(parser, ids(*cut)) == (None, None, [("get_weather", arguments)])

    def test_the_closing_sequence_spelled_out_before_an_argument_ends_a_value(
        self, parser
    ):
        # The body reaches the converter as text, so a value's closing
        # sequence followed by the next argument ends the value either way.
        value = "x</｜content｜></｜arg｜>"
        value += "<｜arg｜><｜name｜>days</｜name｜><｜content｜>9"
        _, _, calls = parse(parser, ids(*tool_call("get_weather", city=value)))
        assert calls == [("get_weather", {"city": "x", "days": 9})]

    def test_a_ref_argument_is_typed_by_its_definition(self, tokenizer):
        loc = {"type": "object", "properties": {"lat": {"type": "number"}}}
        tool = ChatCompletionToolsParam(
            function=FunctionDefinition(
                name="go",
                parameters={
                    "type": "object",
                    "$defs": {"Loc": loc, "Ref": {"$ref": "#/$defs/Loc"}},
                    "properties": {
                        "to": {"$ref": "#/$defs/Ref"},
                        "loop": {"$ref": "#/$defs/Loop"},
                    },
                },
            )
        )
        request = make_request(tools=[tool])
        token_ids = ids(*tool_call("go", to='{"lat": 1.5}', loop="2"))
        # An unresolved reference keeps the untyped reading: the JSON value.
        expected = [("go", {"to": {"lat": 1.5}, "loop": 2})]
        assert parse(make_parser(tokenizer), token_ids, request)[2] == expected
        assert stream(make_parser(tokenizer), token_ids, request)[0][2] == expected

    def test_an_optional_ref_argument_is_typed_by_its_definition(self, parser):
        filter_ = {"type": "object", "properties": {"limit": {"type": "integer"}}}
        optional = {"anyOf": [{"$ref": "#/$defs/Filter"}, {"type": "null"}]}
        optional_level = {"anyOf": [{"$ref": "#/$defs/Level"}, {"type": "null"}]}
        tool = ChatCompletionToolsParam(
            function=FunctionDefinition(
                name="find",
                parameters={
                    "type": "object",
                    "$defs": {"Filter": filter_, "Level": {"enum": [1, 2]}},
                    "properties": {
                        "where": optional,
                        "level": optional_level,
                        "since": optional_level,
                    },
                },
            )
        )
        pieces = tool_call(
            "find", where='{"field": "a", "limit": 3}', level="2", since="null"
        )
        _, _, calls = parse(parser, ids(*pieces), make_request(tools=[tool]))
        where = {"field": "a", "limit": 3}
        assert calls == [("find", {"where": where, "level": 2, "since": None})]

    @pytest.mark.parametrize(
        ("schema", "raw", "expected"),
        [
            # A string is kept unless the text is another admitted type.
            ({"anyOf": [{"type": "string"}, {"type": "array"}]}, "2024", "2024"),
            ({"anyOf": [{"type": "string"}, {"type": "array"}]}, '["a"]', ["a"]),
            # NaN is not JSON, so it stays text.
            ({"type": "number"}, "NaN", "NaN"),
            ({}, '{"a": 1}', {"a": 1}),
            ({}, "hello", "hello"),
        ],
    )
    def test_a_value_is_only_an_admitted_type(self, parser, schema, raw, expected):
        tool = ChatCompletionToolsParam(
            function=FunctionDefinition(
                name="go",
                parameters={"type": "object", "properties": {"to": schema}},
            )
        )
        token_ids = ids(*tool_call("go", to=raw))
        _, _, calls = parse(parser, token_ids, make_request(tools=[tool]))
        assert calls == [("go", {"to": expected})]

    def test_arguments_are_typed_by_the_tools_of_each_request(self, tokenizer):
        # The parameter types are kept for one tools list, not for the parser.
        parser = make_parser(tokenizer)
        token_ids = ids(*tool_call("go", to="2"))
        for json_type, value in (("integer", 2), ("string", "2")):
            tool = ChatCompletionToolsParam(
                function=FunctionDefinition(
                    name="go",
                    parameters={
                        "type": "object",
                        "$defs": {"To": {"type": json_type}},
                        "properties": {"to": {"$ref": "#/$defs/To"}},
                    },
                )
            )
            request = make_request(tools=[tool])
            assert parse(parser, token_ids, request)[2] == [("go", {"to": value})]

    @pytest.mark.parametrize(
        ("pieces", "expected"),
        [
            # The stop token ends a message, or a call, as a cut would.
            (["r", "<｜user｜>", "<｜content｜>", "hi", RETURN], ("r", "hi", [])),
            (["r", "<｜user｜>", RETURN], ("r", None, [])),
            (
                tool_call("get_weather", city="P")[:-2] + [RETURN],
                (None, None, [("get_weather", {"city": "P"})]),
            ),
            (
                tool_call("get_weather", city="P", days="2")[:-5] + [RETURN],
                (None, None, [("get_weather", {"city": "P"})]),
            ),
            (
                ["<｜tool｜>", "<｜name｜>", "get_weather", RETURN],
                (None, None, [("get_weather", {})]),
            ),
        ],
    )
    def test_the_stop_token_is_never_text(self, tokenizer, pieces, expected):
        token_ids = ids(*pieces)
        assert parse(make_parser(tokenizer), token_ids) == expected
        assert stream(make_parser(tokenizer), token_ids)[0] == expected


class TestStream:
    @pytest.mark.parametrize("chunk_size", [1, 3, 8])
    def test_stream_matches_parse(self, tokenizer, chunk_size):
        token_ids = ids(*COMPLETION)
        result, _ = stream(make_parser(tokenizer), token_ids, chunk_size=chunk_size)
        assert result == parse(make_parser(tokenizer), token_ids)

    @pytest.mark.parametrize("chunk_size", [1, 2, 5, 20, 24, 1000])
    def test_a_message_after_a_call_keeps_its_place(self, tokenizer, chunk_size):
        # A delta can hold the end of a call and the text that follows it.
        pieces = [
            "a",
            *tool_call("get_weather", city="x"),
            *user_message("Hello world"),
        ]
        pieces += ["b", *tool_call("get_weather"), *user_message("\nDone."), RETURN]
        token_ids = ids(*pieces)
        result, deltas = stream(
            make_parser(tokenizer), token_ids, chunk_size=chunk_size
        )
        assert result == parse(make_parser(tokenizer), token_ids)
        assert result[1] == "Hello world\nDone."
        # The message streams no later than the next call does.
        content = ""
        for delta in filter(None, deltas):
            content += delta.content or ""
            if any(call.index == 1 for call in delta.tool_calls):
                break
        assert content.startswith("Hello world")

    def test_parallel_calls_keep_their_index(self, parser):
        pieces = tool_call("get_weather", city="a") + tool_call("get_weather", city="b")
        (_, _, calls), deltas = stream(parser, ids(*pieces))
        assert calls == [("get_weather", {"city": "a"}), ("get_weather", {"city": "b"})]
        call_ids = {call.id for delta in deltas if delta for call in delta.tool_calls}
        assert len(call_ids - {None}) == 2

    def test_stop_token_arrives_without_text(self, parser):
        request = make_request()
        token_ids = ids("thinking")
        parser.parse_delta("thinking", token_ids, request, finished=False)
        assert parser.parse_delta("", ids(RETURN), request, finished=True) is None

    def test_include_reasoning_false_streams_no_reasoning(self, parser):
        request = make_request(include_reasoning=False)
        (reasoning, content, calls), _ = stream(parser, ids(*COMPLETION), request)
        assert (reasoning, content, len(calls)) == (None, "On it.", 1)

    def test_stop_strings_do_not_delay_the_stream(self, parser):
        request = make_request(stop=["END"])
        _, deltas = stream(parser, ids("thinking", *user_message("answer")), request)
        assert deltas[0] is not None and deltas[0].reasoning == "t"

    def test_tool_choice_none_drops_calls(self, tokenizer):
        request = make_request(tool_choice="none")
        expected = ("I should check.", "On it.", [])
        assert parse(make_parser(tokenizer), ids(*COMPLETION), request) == expected
        result, _ = stream(make_parser(tokenizer), ids(*COMPLETION), request)
        assert result == expected

    def test_tool_call_with_text_held_back(self, tokenizer):
        # With stop strings the text lags the token IDs; here by 2
        # characters, 3 tokens per delta. One delta holds `</｜content｜>`,
        # `</｜arg｜>`, `</｜content｜>` and only part of the last tag's text.
        token_ids = ids(*tool_call("get_weather", city="Lisbon, Portugal"), RETURN)
        request = make_request(stop=["END"])
        parser = make_parser(tokenizer)
        calls: dict[int, tuple[str, str]] = {}
        emitted = 0
        for start in range(0, len(token_ids), 3):
            chunk = token_ids[start : start + 3]
            finished = start + 3 >= len(token_ids)
            text = text_of(parser, token_ids[: start + 3], stop_text=False)
            end = len(text) if finished else max(emitted, len(text) - 2)
            delta = parser.parse_delta(
                text[emitted:end], chunk, request, finished=finished
            )
            emitted = end
            for call in delta.tool_calls if delta else []:
                name, arguments = calls.get(call.index, ("", ""))
                calls[call.index] = (
                    name + (call.function.name or ""),
                    arguments + (call.function.arguments or ""),
                )
        parsed = [(name, json.loads(arguments)) for name, arguments in calls.values()]
        assert parsed == [("get_weather", {"city": "Lisbon, Portugal"})]


class TestLiteralTags:
    """A tag spelled out as text is text: only the tag's token is the tag.
    Inside a call's arguments, see `TestArguments`."""

    def test_spelled_out_call_is_reasoning(self, tokenizer):
        text = "".join(tool_call("get_weather", city="Paris"))
        token_ids = ids("say ", text)
        expected = ("say " + text, None, [])
        assert parse(make_parser(tokenizer), token_ids) == expected
        assert stream(make_parser(tokenizer), token_ids)[0] == expected

    def test_spelled_out_closers_stay_in_content(self, parser):
        text = "a </｜content｜></｜user｜><｜tool｜> b"
        assert parse(parser, ids(*user_message(text))) == (None, text, [])

    def test_spelled_out_closer_stays_in_an_argument(self, parser):
        value = "a</｜content｜></｜arg｜> b"
        _, _, calls = parse(parser, ids(*tool_call("get_weather", city=value)))
        assert calls == [("get_weather", {"city": value})]

    @pytest.mark.parametrize("streamed", [False, True])
    @pytest.mark.parametrize(
        ("pieces", "expected"),
        [
            (
                ["see " + RETURN, *tool_call("get_weather", city="P"), RETURN],
                ("see " + RETURN, None, [("get_weather", {"city": "P"})]),
            ),
            (
                [*tool_call("get_weather", city="a" + RETURN), RETURN],
                (None, None, [("get_weather", {"city": "a" + RETURN})]),
            ),
            (["done " + RETURN, RETURN], ("done " + RETURN, None, [])),
            (
                COMPLETION,
                (
                    "I should check.",
                    "On it.",
                    [
                        (
                            "get_weather",
                            {"city": "Paris", "days": 2, "units": None, "extra": 7},
                        )
                    ],
                ),
            ),
        ],
    )
    def test_spelled_out_return_before_the_stop_token(
        self, tokenizer, pieces, expected, streamed
    ):
        # The engine keeps the stop token's ID and leaves out its text. When
        # streamed, every token after the first arrives in one delta.
        token_ids = ids(*pieces)
        if streamed:
            result, _ = stream(
                make_parser(tokenizer),
                token_ids,
                tail=len(token_ids) - 1,
                stop_text=False,
            )
        else:
            result = parse(make_parser(tokenizer), token_ids, stop_text=False)
        assert result == expected


WEATHER = {
    "type": "object",
    "properties": {"city": {"type": "string"}},
    "required": ["city"],
    "additionalProperties": False,
}
JSON_ANSWER = {
    "type": "json_schema",
    "json_schema": {"name": "weather", "schema": WEATHER},
}
ANSWER = user_message('{"city": "Paris"}')
CALL = tool_call("get_weather", city="Paris", days="2")


def grammar(parser, **request_fields) -> Grammar | None:
    """The grammar that the parser gives the engine for a request."""
    request = parser.adjust_request(make_request(**request_fields))
    assert request.response_format is None
    if request.structured_outputs is None:
        return None
    tag = request.structured_outputs.structural_tag
    assert tag is not None
    return Grammar.from_structural_tag(json.loads(tag))


def accepts(grammar: Grammar, *pieces: str) -> bool:
    return _is_grammar_accept_string(grammar, "".join(pieces))


def call_grammar(tool_choice, *, strict: bool = True) -> Grammar:
    """The registered `intellect4` grammar for two tools: one with typed
    arguments, one that declares none."""
    weather = {
        "type": "object",
        "properties": {
            "city": {"type": "string"},
            "days": {"type": "integer"},
            "unit": {"type": "string", "enum": ["c", "f"]},
            "note": {"type": ["string", "null"]},
        },
        "required": ["city"],
    }
    tools = [
        ChatCompletionToolsParam(
            function=FunctionDefinition(
                name=name, parameters=parameters, strict=strict or None
            )
        )
        for name, parameters in (("get_weather", weather), ("now", {"type": "object"}))
    ]
    tag = get_model_structural_tag(
        model="intellect4", tools=tools, tool_choice=tool_choice, reasoning=False
    )
    assert isinstance(tag, StructuralTag)
    return Grammar.from_structural_tag(tag)


PARIS = {"city": "Paris"}


class TestToolCallGrammar:
    """The `intellect4` structural tag, which the parser registers."""

    @pytest.mark.parametrize(
        "pieces",
        [
            tool_call("get_weather", **PARIS),
            # Arguments come in any order, a string raw and the others as JSON.
            tool_call("get_weather", days="3", unit="f", **PARIS),
            tool_call("get_weather", city='New "York"\n<arg> 5'),
            # A union type keeps its value free.
            tool_call("get_weather", note="null", **PARIS),
            tool_call("get_weather", **PARIS) + tool_call("now"),
            tool_call("now", anything="goes"),
            tool_call("get_weather", **PARIS) + [RETURN],
        ],
    )
    def test_required_accepts_valid_calls(self, pieces):
        assert accepts(call_grammar("required"), *pieces)

    @pytest.mark.parametrize(
        "pieces",
        [
            [],
            ["Plain response"],
            user_message("Hi"),
            tool_call("get_time"),
            tool_call("get_weather"),
            tool_call("get_weather", town="Paris"),
            tool_call("get_weather", days="soon", **PARIS),
            tool_call("get_weather", unit="k", **PARIS),
            tool_call("get_weather", **PARIS) + [" then "] + tool_call("now"),
            # Free text never spells a tag, which the parser would read.
            tool_call("get_weather", city="a</｜arg｜>b"),
            tool_call("get_weather", city="a</｜tool｜>"),
            tool_call("get_weather", note=f"a{RETURN}", **PARIS),
            tool_call("now", anything="</｜content｜></｜arg｜>"),
            tool_call("now", **{"a</｜name｜>": "b"}),
        ],
    )
    def test_required_rejects_invalid_calls(self, pieces):
        assert not accepts(call_grammar("required"), *pieces)

    def test_auto_without_a_strict_tool_has_no_grammar(self):
        tag = get_model_structural_tag(
            model="intellect4", tools=TOOLS, tool_choice="auto", reasoning=False
        )
        assert tag is None

    def test_a_tool_that_is_not_strict_takes_any_arguments(self):
        free = call_grammar("required", strict=False)
        assert accepts(free, *tool_call("get_weather", town="Paris", days="soon"))
        assert not accepts(free, *tool_call("get_time"))

    def test_auto_keeps_the_text_around_calls_free(self):
        constrained = call_grammar("auto")
        call = tool_call("get_weather", **PARIS)
        assert accepts(constrained, *user_message("On it."), RETURN)
        assert accepts(constrained, *user_message("On it."), "more", *call, *call)
        assert not accepts(constrained, "hm", *tool_call("get_time"))

    def test_a_named_choice_stops_after_its_call(self):
        constrained = call_grammar(
            ChatCompletionNamedToolChoiceParam(
                function=ChatCompletionNamedFunction(name="get_weather")
            )
        )
        call = tool_call("get_weather", **PARIS)
        assert accepts(constrained, *call)
        assert not accepts(constrained, *call, *call)
        assert not accepts(constrained, *tool_call("now"))


class TestConstrainedOutput:
    """A grammar holds the output to the model's own format, which the parser
    then reads as it reads any other completion."""

    def test_structured_output_is_the_content_of_a_message(self, parser):
        constrained = grammar(parser, tools=None, response_format=JSON_ANSWER)
        assert accepts(constrained, *ANSWER)
        assert accepts(constrained, *ANSWER, RETURN)
        assert not accepts(constrained, '{"city": "Paris"}')
        assert not accepts(constrained, *user_message('{"town": "Paris"}'))
        assert not accepts(constrained, *ANSWER, "more")
        assert not accepts(constrained, *CALL)
        assert parse(parser, ids("Let me think.", *ANSWER, RETURN)) == (
            "Let me think.",
            '{"city": "Paris"}',
            [],
        )

    @pytest.mark.parametrize(
        ("constraint", "text"),
        [({"regex": "a+"}, "aaa"), ({"choice": ["yes", "no"]}, "no")],
    )
    def test_other_constraints_are_wrapped_alike(self, parser, constraint, text):
        constrained = grammar(parser, tools=None, structured_outputs=constraint)
        assert accepts(constrained, *user_message(text))
        assert not accepts(constrained, text)
        assert not accepts(constrained, *user_message("b"))

    def test_structured_output_or_a_tool_call(self, parser):
        constrained = grammar(parser, response_format=JSON_ANSWER)
        assert accepts(constrained, *ANSWER)
        assert accepts(constrained, *CALL, *CALL)
        assert not accepts(constrained, *user_message("free text"))
        assert not accepts(constrained, *ANSWER, *CALL)

    def test_required_tool_choice_allows_only_calls(self, parser):
        constrained = grammar(parser, tool_choice="required")
        assert accepts(constrained, *CALL, *CALL, RETURN)
        assert not accepts(constrained, *user_message("no"))
        # Arguments stay free unless a tool is strict.
        assert accepts(constrained, *tool_call("get_weather", days="soon"))
        assert not accepts(constrained, *tool_call("get_time"))

    def test_named_tool_choice_allows_one_call(self, parser):
        named = {"type": "function", "function": {"name": "get_weather"}}
        tools = [tool.model_dump() for tool in TOOLS]
        constrained = grammar(parser, tools=tools, tool_choice=named)
        assert accepts(constrained, *CALL)
        assert not accepts(constrained, *CALL, *CALL)

    def test_forced_tool_choice_drops_a_structured_output(self, parser):
        constrained = grammar(
            parser, tool_choice="required", response_format=JSON_ANSWER
        )
        assert accepts(constrained, *CALL)
        assert not accepts(constrained, *ANSWER)

    def test_parallel_tool_calls_false_allows_one_call(self, parser):
        constrained = grammar(parser, parallel_tool_calls=False)
        assert accepts(constrained, "thinking", *user_message("On it."), *CALL)
        assert not accepts(constrained, *CALL, *CALL)

    def test_auto_tool_choice_is_free_unless_strict(self, tokenizer):
        assert grammar(make_parser(tokenizer)) is None
        assert grammar(make_parser(tokenizer), tool_choice="none") is None

        strict = [tool.model_copy(deep=True) for tool in TOOLS]
        strict[0].function.strict = True
        constrained = grammar(make_parser(tokenizer), tools=strict)
        assert accepts(constrained, "free text", *CALL)
        assert not accepts(constrained, *tool_call("get_weather", days="soon"))

    def test_server_strict_level_constrains_every_call(self, tokenizer):
        parser = make_parser(tokenizer)
        parser.tool_strict_level = ToolStrictLevel.PARAMETER
        constrained = grammar(parser)
        assert accepts(constrained, *CALL)
        assert not accepts(constrained, *tool_call("get_weather", days="soon"))

    def test_a_request_structural_tag_is_left_alone(self, parser):
        tag = {"type": "structural_tag", "format": {"type": "any_text"}}
        request = make_request(structured_outputs={"structural_tag": json.dumps(tag)})
        adjusted = parser.adjust_request(request)
        assert json.loads(adjusted.structured_outputs.structural_tag) == tag

    def test_a_ref_argument_is_held_to_its_definition(self, tokenizer):
        loc = {"type": "object", "properties": {"lat": {"type": "number"}}}
        tool = ChatCompletionToolsParam(
            function=FunctionDefinition(
                name="go",
                strict=True,
                parameters={
                    "type": "object",
                    "$defs": {"Loc": loc},
                    "properties": {"to": {"$ref": "#/$defs/Loc"}},
                },
            )
        )
        parser = Intellect4Parser(tokenizer, [tool])
        constrained = grammar(parser, tools=[tool], tool_choice="required")
        assert accepts(constrained, *tool_call("go", to='{"lat": 1.5}'))
        assert not accepts(constrained, *tool_call("go", to="somewhere"))

    def test_a_json_answer_never_spells_a_tag(self, parser):
        constrained = grammar(parser, tools=None, response_format=JSON_ANSWER)
        assert not accepts(constrained, *user_message('{"city": "a</｜user｜>"}'))
        assert not accepts(constrained, *user_message('{"city": "<｜tool｜>"}'))

    def test_rejects_a_choice_that_spells_a_tag(self, parser):
        request = make_request(structured_outputs={"choice": ["a</｜content｜>b"]})
        with pytest.raises(VLLMValidationError, match="tags"):
            parser.adjust_request(request)

    def test_rejects_a_constraint_xgrammar_cannot_wrap(self, parser):
        request = make_request(structured_outputs={"regex": "(?=a)a"})
        with pytest.raises(VLLMValidationError, match="xgrammar"):
            parser.adjust_request(request)

    def test_adjusting_twice_keeps_the_grammar(self, parser):
        once = parser.adjust_request(make_request(response_format=JSON_ANSWER))
        first = once.structured_outputs.structural_tag
        assert parser.adjust_request(once).structured_outputs.structural_tag == first


THERMOSTAT = {
    "type": "object",
    "additionalProperties": False,
    "required": ["mode", "temperature"],
    "properties": {
        "mode": {"type": "string", "enum": ["heat", "cool", "off"]},
        "temperature": {"type": "integer"},
    },
}
SET = tool_call("set_thermostat", mode="heat", temperature="21")


def thermostat(strict: bool | None) -> list[dict]:
    """One tool in its JSON form, which named tool choice validation reads."""
    tool = ChatCompletionToolsParam(
        function=FunctionDefinition(
            name="set_thermostat", parameters=THERMOSTAT, strict=strict
        )
    )
    return [tool.model_dump()]


def holds_to_schema(constrained: Grammar) -> bool:
    out_of_enum = tool_call("set_thermostat", mode="eco", temperature="21")
    not_integer = tool_call("set_thermostat", mode="heat", temperature="21.5")
    return not accepts(constrained, *out_of_enum) and not accepts(
        constrained, *not_integer
    )


class TestStrictToolCallingSwitch:
    """`VLLM_ENFORCE_STRICT_TOOL_CALLING`, on by default, lets `auto` hold
    calls to a grammar. Off, a forced choice keeps its grammar, the only way
    to force a call in this format."""

    @pytest.mark.parametrize("on", [True, False])
    def test_auto_holds_a_strict_tool_to_its_schema_only_when_on(
        self, parser, monkeypatch, on
    ):
        monkeypatch.setattr(envs, "VLLM_ENFORCE_STRICT_TOOL_CALLING", on)
        constrained = grammar(parser, tools=thermostat(True))
        if not on:
            assert constrained is None
            return
        assert accepts(constrained, "free text", *SET, RETURN)
        assert holds_to_schema(constrained)

    @pytest.mark.parametrize("on", [True, False])
    @pytest.mark.parametrize("strict", [None, False])
    def test_auto_without_a_strict_tool_is_free_either_way(
        self, parser, monkeypatch, on, strict
    ):
        monkeypatch.setattr(envs, "VLLM_ENFORCE_STRICT_TOOL_CALLING", on)
        assert grammar(parser, tools=thermostat(strict)) is None

    @pytest.mark.parametrize("on", [True, False])
    @pytest.mark.parametrize("strict", [True, None, False])
    @pytest.mark.parametrize(
        "tool_choice",
        ["required", {"type": "function", "function": {"name": "set_thermostat"}}],
    )
    def test_a_forced_choice_is_constrained_either_way(
        self, parser, monkeypatch, on, strict, tool_choice
    ):
        monkeypatch.setattr(envs, "VLLM_ENFORCE_STRICT_TOOL_CALLING", on)
        constrained = grammar(parser, tools=thermostat(strict), tool_choice=tool_choice)
        assert accepts(constrained, *SET, RETURN)
        assert not accepts(constrained, *user_message("no"))
        assert not accepts(constrained, *tool_call("get_weather", city="Paris"))
        # Only a strict tool holds its arguments to the schema.
        assert holds_to_schema(constrained) == (strict is True)

    @pytest.mark.parametrize("on", [True, False])
    def test_the_server_strict_level_needs_the_switch_for_auto(
        self, parser, monkeypatch, on
    ):
        monkeypatch.setattr(envs, "VLLM_ENFORCE_STRICT_TOOL_CALLING", on)
        parser.tool_strict_level = ToolStrictLevel.PARAMETER
        constrained = grammar(parser, tools=thermostat(None))
        if not on:
            # Off, the switch wins over the server level.
            assert constrained is None
            return
        assert accepts(constrained, "free text", *SET, RETURN)
        assert holds_to_schema(constrained)


class TestReasoningGate:
    """The engine holds a grammar back while the model reasons, and asks the
    registered reasoning parser where that ends."""

    @pytest.fixture
    def reasoner(self, tokenizer):
        reasoner_cls = ReasoningParserManager.get_reasoning_parser("intellect4")
        return reasoner_cls(tokenizer, chat_template_kwargs={})

    def test_a_message_or_a_call_ends_the_reasoning(self, reasoner):
        ends = set(ids("<｜user｜>", "<｜tool｜>"))
        assert reasoner.reasoning_end_token_ids == ends
        # Both tokens open what the grammar constrains, so it starts on them.
        assert reasoner.implicit_reasoning_end_token_ids == ends
        end = reasoner.find_reasoning_end(ids("hm", *CALL))
        assert (end.offset, end.implicit) == (2, True)
        assert reasoner.find_reasoning_end(ids("hm")).offset == 2

    @pytest.mark.parametrize("last", ["</｜environment｜>", RETURN])
    def test_a_prompt_ends_before_the_reasoning(self, reasoner, last):
        earlier = ["<｜environment｜>", *user_message("hi"), "</｜environment｜>"]
        earlier += ["thought", *ANSWER, *CALL, RETURN, "<｜environment｜>"]
        prompt = ids(*earlier, *user_message("again"), last)
        assert not reasoner.is_reasoning_end(prompt)


def make_hf_tokenizer() -> TokenizersBackend:
    """One token per character, and each INTELLECT-4 tag as a special token."""
    chars = [chr(code) for code in range(32, 127)] + ["｜"]
    vocab = {"[UNK]": 0, **{char: k + 1 for k, char in enumerate(chars)}}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Split(Regex(r"[\s\S]"), "isolated")
    backend.decoder = decoders.Fuse()
    specials = ["<eos>", *TAGS]
    backend.add_special_tokens(
        [AddedToken(token, special=True, normalized=False) for token in specials]
    )
    return TokenizersBackend(tokenizer_object=backend, eos_token="<eos>")


class TestTokenLevelGrammar:
    """What the engine's xgrammar backend does with the grammar, by token ID."""

    @pytest.fixture
    def hf_tokenizer(self):
        return make_hf_tokenizer()

    def compile(self, hf_tokenizer, **request_fields):
        parser = Intellect4Parser(hf_tokenizer, TOOLS)
        request = parser.adjust_request(make_request(**request_fields))
        backend = XgrammarBackend(
            VllmConfig(
                structured_outputs_config=StructuredOutputsConfig(backend="xgrammar")
            ),
            tokenizer=hf_tokenizer,
            vocab_size=len(hf_tokenizer),
        )
        return backend.compile_grammar(
            StructuredOutputOptions.STRUCTURAL_TAG,
            request.structured_outputs.structural_tag,
        )

    def test_accepts_the_special_tokens_of_a_call(self, hf_tokenizer):
        constrained = self.compile(hf_tokenizer, tool_choice="required")
        token_ids = hf_tokenizer.encode("".join(CALL), add_special_tokens=False)
        # One token per tag and one per character of the rest.
        assert len(token_ids) == sum(1 if p in TAGS else len(p) for p in CALL)
        assert constrained.accept_tokens("request", token_ids)

    def test_masks_a_tag_token_inside_a_value(self, hf_tokenizer):
        constrained = self.compile(hf_tokenizer, tool_choice="required")
        pieces = tool_call("get_weather", city="a")
        prefix = hf_tokenizer.encode(
            "".join(pieces[: pieces.index("a") + 1]), add_special_tokens=False
        )
        assert constrained.accept_tokens("request", prefix)
        # Only the token that closes the value is a tag the grammar allows.
        allowed = [
            tag
            for tag in TAGS
            if constrained.validate_tokens(hf_tokenizer.convert_tokens_to_ids([tag]))
        ]
        assert allowed == ["</｜content｜>"]

    def test_masks_the_reasoning_end_the_grammar_cannot_start_with(self, hf_tokenizer):
        user, tool = hf_tokenizer.convert_tokens_to_ids(["<｜user｜>", "<｜tool｜>"])
        calls_only = self.compile(hf_tokenizer, tool_choice="required")
        assert calls_only.validate_tokens([tool]) == [tool]
        assert calls_only.validate_tokens([user]) == []
        answer_only = self.compile(
            hf_tokenizer, tools=None, response_format=JSON_ANSWER
        )
        assert answer_only.validate_tokens([user]) == [user]
        assert answer_only.validate_tokens([tool]) == []


class TestParserManager:
    @pytest.mark.parametrize(
        ("flags", "has_reasoning", "has_tools"),
        [
            (TOOL_FLAGS, False, True),
            ({"reasoning_parser_name": "intellect4"}, True, False),
            (TOOL_FLAGS | {"reasoning_parser_name": "intellect4"}, True, True),
        ],
    )
    def test_either_name_selects_the_parser(
        self, tokenizer, flags, has_reasoning, has_tools
    ):
        parser_cls = ParserManager.get_parser(**flags)
        assert issubclass(parser_cls, Intellect4Parser)
        assert (parser_cls.reasoning_parser_cls is not None) == has_reasoning
        assert (parser_cls.tool_parser_cls is not None) == has_tools
        token_ids = ids("r", *user_message("c"))
        assert parse(parser_cls(tokenizer), token_ids) == ("r", "c", [])

    def test_tool_parser_needs_auto_tool_choice(self):
        assert ParserManager.get_parser(tool_parser_name="intellect4") is None

    def test_rejects_another_reasoning_parser(self):
        with pytest.raises(TypeError, match="cannot be combined"):
            ParserManager.get_parser(**TOOL_FLAGS, reasoning_parser_name="deepseek_v4")

    def test_replaced_tool_adapter_uses_ordinary_composition(self, monkeypatch):
        from vllm.tool_parsers import ToolParser, ToolParserManager

        # Plugins can replace a builtin under the same CLI name.
        class ReplacementToolParser(ToolParser):
            pass

        monkeypatch.setitem(
            ToolParserManager.tool_parsers, "intellect4", ReplacementToolParser
        )
        parser_cls = ParserManager.get_parser(**TOOL_FLAGS)
        assert parser_cls.tool_parser_cls is ReplacementToolParser
        assert not issubclass(parser_cls, Intellect4Parser)

    def test_validates_the_tokenizer(self):
        with pytest.raises(TypeError, match="INTELLECT-4 special tokens"):
            ParserManager.get_parser(
                **TOOL_FLAGS, tokenizer=make_mock_tokenizer({"<｜user｜>": 1})
            )

    def test_request_keeps_special_tokens_in_the_text(self, parser):
        assert parser.always_adjust_request
        assert parser.adjust_request(make_request()).skip_special_tokens is False
