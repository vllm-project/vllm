# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the engine-based Inkling parser.

Inkling output is a sequence of typed content blocks delimited by dedicated
special tokens; the tool-call payload is `{"name":...,"args":{...}}`
between `<|content_invoke_tool_json|>` and `<|end_message|>`. The
cases mirror the Rust unified parser's tests
(`rust/src/parser/src/unified/inkling.rs`) where applicable.
"""

import dataclasses
import json

import pytest
import xgrammar

import vllm.parser.inkling as inkling_module
from tests.parser.engine.conftest import make_mock_tokenizer
from tests.parser.engine.streaming_helpers import (
    collect_content,
    collect_function_name,
    collect_tool_arguments,
)
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
    ChatCompletionToolsParam,
    FunctionDefinition,
)
from vllm.parser.abstract_parser import DelegatingParser
from vllm.parser.engine.events import EventType
from vllm.parser.engine.parser_engine import ParserEngine
from vllm.parser.engine.parser_engine_config import ParserState
from vllm.parser.engine.registered_adapters import (
    InklingParserReasoningAdapter,
    InklingParserToolAdapter,
)
from vllm.parser.engine.streaming_parser_engine import StreamingParserEngine
from vllm.parser.inkling import (
    InklingParser,
    _inkling_arg_converter,
    _inkling_arg_value_extender,
    inkling_config,
)
from vllm.parser.parser_manager import ParserManager
from vllm.parser.utils import (
    JsonMemberScan,
    extract_json_member_object,
    partial_escape_start,
)
from vllm.sampling_params import SamplingParams
from vllm.v1.structured_output.backend_xgrammar import validate_xgrammar_grammar

MSG_MODEL = "<|message_model|>"
TEXT_START = "<|content_text|>"
THINK_START = "<|content_thinking|>"
TOOL_JSON = "<|content_invoke_tool_json|>"
TOOL_TEXT = "<|content_invoke_tool_text|>"
TOOL_ERROR = "<|content_tool_error|>"
END_MESSAGE = "<|end_message|>"
END_SAMPLING = "<|content_model_end_sampling|>"

MSG_USER = "<|message_user|>"
MSG_SYSTEM = "<|message_system|>"
MSG_TOOL = "<|message_tool|>"

_TML_VOCAB = {
    MSG_USER: 200000,
    MSG_MODEL: 200001,
    MSG_SYSTEM: 200002,
    MSG_TOOL: 200003,
    TEXT_START: 200004,
    END_SAMPLING: 200006,
    THINK_START: 200008,
    END_MESSAGE: 200010,
    TOOL_ERROR: 200022,
    TOOL_JSON: 200049,
    TOOL_TEXT: 200057,
}


@pytest.fixture
def mock_tokenizer():
    return make_mock_tokenizer(_TML_VOCAB)


@pytest.fixture
def parser(mock_tokenizer):
    return InklingParser(mock_tokenizer)


def _tool_block(name: str, args: str) -> str:
    return f'{TOOL_JSON}{{"name":"{name}","args":{args}}}{END_MESSAGE}'


_MARKERS = sorted(_TML_VOCAB, key=len, reverse=True)


def _tokenize(text: str) -> list[tuple[int, str]]:
    """Tokenize like the real stream: markers are atomic special tokens,
    plain text becomes one token per character (matching the mock
    tokenizer's `chr`-based decode)."""
    tokens: list[tuple[int, str]] = []
    i = 0
    while i < len(text):
        for marker in _MARKERS:
            if text.startswith(marker, i):
                tokens.append((_TML_VOCAB[marker], marker))
                i += len(marker)
                break
        else:
            tokens.append((ord(text[i]), text[i]))
            i += 1
    return tokens


def _stream(parser, request, text: str, chunk_size: int):
    """Stream production-shaped deltas: `chunk_size` tokens per delta,
    with delta_token_ids covering every token (specials and text)."""
    tokens = _tokenize(text)
    results = []
    previous_text = ""
    previous_token_ids: list[int] = []
    for start in range(0, len(tokens), chunk_size):
        batch = tokens[start : start + chunk_size]
        delta_text = "".join(t for _, t in batch)
        delta_token_ids = [tid for tid, _ in batch]
        current_text = previous_text + delta_text
        current_token_ids = previous_token_ids + delta_token_ids
        delta = parser.extract_tool_calls_streaming(
            previous_text=previous_text,
            current_text=current_text,
            delta_text=delta_text,
            previous_token_ids=tuple(previous_token_ids),
            current_token_ids=tuple(current_token_ids),
            delta_token_ids=tuple(delta_token_ids),
            request=request,
        )
        results.append((delta, current_text))
        previous_text = current_text
        previous_token_ids = current_token_ids
    finish = parser.finish_streaming()
    if finish is not None:
        results.append((finish, text))
    return results


def _stream_text_only(parser, request, text: str, chunk_size: int):
    """Stream text-only deltas (no token ids), chunked at arbitrary
    character boundaries — exercises the text-lexing fallback path,
    including markers split across chunks."""
    results = []
    previous_text = ""
    for start in range(0, len(text), chunk_size):
        delta_text = text[start : start + chunk_size]
        current_text = previous_text + delta_text
        delta = parser.extract_tool_calls_streaming(
            previous_text=previous_text,
            current_text=current_text,
            delta_text=delta_text,
            previous_token_ids=(),
            current_token_ids=(),
            delta_token_ids=(),
            request=request,
        )
        results.append((delta, current_text))
        previous_text = current_text
    finish = parser.finish_streaming()
    if finish is not None:
        results.append((finish, text))
    return results


def _collect_reasoning(results) -> str:
    return "".join(d.reasoning for d, _ in results if d and d.reasoning)


def _function_tool(
    name: str = "get_weather", properties: dict | None = None
) -> ChatCompletionToolsParam:
    """A real function-tool definition, as a request would carry it."""
    return ChatCompletionToolsParam(
        function=FunctionDefinition(
            name=name,
            parameters={"type": "object", "properties": properties or {}},
        ),
    )


def _delegating(mock_tokenizer, tools=None):
    """Build the served reasoning+tool DelegatingParser for Inkling."""
    parser_cls = ParserManager.get_parser(
        tool_parser_name="inkling",
        reasoning_parser_name="inkling",
        enable_auto_tools=True,
    )
    assert parser_cls is not None
    return parser_cls(mock_tokenizer, tools or [])


class _TwoPassInklingParser(DelegatingParser):
    reasoning_parser_cls = InklingParserReasoningAdapter
    tool_parser_cls = InklingParserToolAdapter


def _stream_delegating(parser, request, text, chunk_size, prompt_token_ids):
    """Stream `text` through `DelegatingParser.parse_delta`, `chunk_size`
    tokens per delta; return `(content, reasoning, ordered tool names,
    ordered tool arguments)`. Arguments arrive in fragments, so they are
    concatenated per tool index."""
    tokens = _tokenize(text)
    content, reasoning = "", ""
    tools: dict[int, str] = {}
    args: dict[int, str] = {}
    for start in range(0, len(tokens), chunk_size):
        batch = tokens[start : start + chunk_size]
        delta = parser.parse_delta(
            "".join(t for _, t in batch),
            [tid for tid, _ in batch],
            request,
            prompt_token_ids=prompt_token_ids if start == 0 else None,
            finished=(start + chunk_size >= len(tokens)),
        )
        if delta and delta.content:
            content += delta.content
        if delta and delta.reasoning:
            reasoning += delta.reasoning
        if delta and delta.tool_calls:
            for tc in delta.tool_calls:
                if tc.function and tc.function.name:
                    tools[tc.index] = tc.function.name
                if tc.function and tc.function.arguments:
                    args[tc.index] = args.get(tc.index, "") + tc.function.arguments
    return (
        content,
        reasoning,
        [tools[k] for k in sorted(tools)],
        [args.get(k, "") for k in sorted(tools)],
    )


class TestArgConverter:
    def test_complete_wrapper(self):
        raw = '{"name":"get_weather","args":{"city":"SF"}}'
        assert _inkling_arg_converter(raw, False) == '{"city":"SF"}'

    def test_partial_before_args(self):
        assert _inkling_arg_converter('{"name":"get_w', True) == ""

    def test_partial_inside_args(self):
        raw = '{"name":"x","args":{"a":1'
        assert _inkling_arg_converter(raw, True) == '{"a":1'

    def test_prefix_stability(self):
        full = '{"name":"x","args":{"a":{"b":[1,2]},"c":"d"}}'
        prev = ""
        for end in range(len(full)):
            out = _inkling_arg_converter(full[:end], True)
            assert out.startswith(prev) or prev.startswith(out) or not prev
            if out.startswith(prev):
                prev = out

    def test_args_value_appearing_in_name(self):
        raw = '{"name":"args","args":{"k":1}}'
        assert _inkling_arg_converter(raw, False) == '{"k":1}'

    def test_whitespace_tolerated(self):
        raw = '{ "name" : "x" , "args" : {"a": 1} }'
        assert _inkling_arg_converter(raw, False) == '{"a": 1}'

    def test_missing_args_defaults_empty(self):
        assert _inkling_arg_converter('{"name":"x"}', False) == "{}"

    def test_non_object_args_rejected(self):
        with pytest.raises(ValueError, match="JSON object"):
            _inkling_arg_converter('{"name":"x","args":[1]}', False)


# Escapes, braces, non-ASCII and marker-like text that must stay inside the value.
LONG_ARG_LINE = 'if a < b: print("x\\y", {"k": [1, "}"]})  # <|end_message \u00e9\n'


def _long_tool_block(lines: int) -> str:
    args = json.dumps(
        {"path": "/repo/app.py", "mode": 644, "content": LONG_ARG_LINE * lines}
    )
    return _tool_block("write_file", args)


class TestArgValueExtender:
    """The open `args` object streams without re-running the converter."""

    @pytest.mark.parametrize("chunk_size", [1, 7, 64])
    def test_long_call_streams_non_streaming_arguments(
        self, mock_tokenizer, mock_request, chunk_size
    ):
        text = _long_tool_block(lines=200)

        results = _stream(InklingParser(mock_tokenizer), mock_request, text, chunk_size)
        result = InklingParser(mock_tokenizer).extract_tool_calls(text, mock_request)

        assert (
            collect_tool_arguments(results) == result.tool_calls[0].function.arguments
        )

    def test_conversions_do_not_grow_with_argument_length(
        self, mock_tokenizer, mock_request
    ):
        base = inkling_config()

        def streaming_conversions(lines: int) -> int:
            calls = 0

            def counting_converter(raw_args: str, partial: bool) -> str:
                nonlocal calls
                calls += partial
                return _inkling_arg_converter(raw_args, partial)

            parser = InklingParser(
                mock_tokenizer,
                parser_engine_config=dataclasses.replace(
                    base, arg_converter=counting_converter
                ),
            )
            _stream(parser, mock_request, _long_tool_block(lines), 4)
            return calls

        assert streaming_conversions(lines=20) == streaming_conversions(lines=200)

    def test_string_extender_stops_at_closing_quote(self):
        extend = _inkling_arg_value_extender('{"name":"f","args":{"a":"x')
        assert extend is not None
        assert [extend(d) for d in ["{y}", '\\"', "z\\\\", '"']] == [
            "{y}",
            '\\"',
            "z\\\\",
            None,
        ]

    def test_nested_extender_stops_when_value_closes(self):
        extend = _inkling_arg_value_extender('{"name":"f","args":{"a":{"b":"}')
        assert extend is not None
        assert [extend(d) for d in ['"', ',"c":[1,', "2]", "}"]] == [
            '"',
            ',"c":[1,',
            "2]",
            None,
        ]

    @pytest.mark.parametrize(
        "raw_args",
        [
            '{"name":"f"',
            '{"name":"f","args":{"a":"x"}',
            '{"name":"f","args":{"a":"x","b',
            '{"name":"f","args":{"a":',
            '{"name":"f","args":{"a": ',
        ],
        ids=["args_not_started", "args_closed", "key", "value_not_started", "ws"],
    )
    def test_no_extender_unless_value_is_open(self, raw_args):
        assert _inkling_arg_value_extender(raw_args) is None


_SCAN_CASES = {
    "escapes": '{"name":"f","args":{"s":"a\\"b\\\\c\\n\\u00e9","t":"x"}}',
    "braces_in_strings": '{"name":"f","args":{"c":"if (a) { b[0] = \\"}\\"; }","n":1}}',
    "nested": '{"name":"f","args":{"o":{"a":[1,{"b":[2,3]},"]"],"c":{}},"z":[[],{}]}}',
    "repeated_keys": '{"name":"f","args":{"a":"one","a":"two","b":{"a":1},"b":2}}',
    "args_absent": '{"name":"f","arguments":{"a":"x"}}',
    "member_before_args": '{"name":"f","note":"{\\"args\\":{}}","args":{"a":1}}',
    "args_not_object": '{"name":"f","args":[1,2]}',
    "whitespace": '{ "name" : "f" , "args" :  { "a" : "x y" ,\n "b" : [ 1 , 2 ] } }',
}


def _growth_block(shape: str, n: int) -> str:
    filler = ("x = f(a, b)  # step\n" * (n // 20 + 1))[:n]
    body: dict = {
        "args_absent": {"name": "w", "arguments": {"path": "/a", "content": filler}},
        "member_before_args": {"name": "w", "note": filler, "args": {"path": "/a"}},
        "many_members": {"name": "w", "args": {f"k{i}": i for i in range(n // 10)}},
        "long_string": {"name": "w", "args": {"path": "/a", "content": filler}},
    }[shape]
    return f"{TOOL_JSON}{json.dumps(body)}{END_MESSAGE}"


class TestIncrementalArgScan:
    """Streaming tool arguments scan each character a bounded number of times."""

    @pytest.mark.parametrize("args_text", _SCAN_CASES.values(), ids=_SCAN_CASES.keys())
    def test_scan_matches_full_rescan(self, args_text):
        scan, fed = JsonMemberScan("args"), ""
        for i in range(0, len(args_text), 3):
            scan.feed(args_text[i : i + 3])
            fed += args_text[i : i + 3]
            try:
                expected = extract_json_member_object(fed, "args")
            except ValueError:
                with pytest.raises(ValueError):
                    scan.span(fed)
                continue
            span = scan.span(fed)
            assert span == expected
            if span:
                assert ParserEngine._safe_arg_prefix_tail(
                    span, scan.last_colon, scan.last_comma, scan.last_key, None
                ) == ParserEngine._safe_arg_prefix(span)

    @pytest.mark.parametrize(
        "text, held",
        [
            ("ab", ""),
            ("ab\\", "\\"),
            ("ab\\\\", ""),
            ("ab\\\\\\", "\\"),
            ("ab\\n", ""),
            ("ab\\u", "\\u"),
            ("ab\\u12a", "\\u12a"),
            ("ab\\u12ab", ""),
            ("ab\\\\u12", ""),
            ("ab\\uzz", ""),
        ],
    )
    def test_partial_escape_start(self, text, held):
        assert text[partial_escape_start(text) :] == held

    def test_open_string_never_streams_part_of_an_escape(
        self, mock_tokenizer, mock_request
    ):
        """Text appended to an open string is held back while an escape is open."""
        args = '{"s":"a\\"b\\\\c\\u00e9 d\\n"}'
        text = f'{TOOL_JSON}{{"name":"f","args":{args}}}{END_MESSAGE}'
        results = _stream(InklingParser(mock_tokenizer), mock_request, text, 1)
        streamed = ""
        for delta, _ in results:
            for call in (delta.tool_calls if delta else None) or []:
                if call.function and call.function.arguments:
                    streamed += call.function.arguments
                    assert streamed == args or json.loads(streamed + '"}')
        assert streamed == args

    def test_string_value_extends_from_its_opening_quote(self):
        scan = JsonMemberScan("args")
        scan.feed('{"args":{"a": "')
        extend = scan.extender()
        assert extend is not None
        assert extend("x") == "x"

    @pytest.mark.parametrize("args_text", _SCAN_CASES.values(), ids=_SCAN_CASES.keys())
    def test_chunking_does_not_change_arguments(
        self, mock_tokenizer, mock_request, args_text
    ):
        text = f"{TOOL_JSON}{args_text}{END_MESSAGE}"

        def arguments(chunk_size: int) -> str:
            parser = InklingParser(mock_tokenizer)
            return collect_tool_arguments(
                _stream(parser, mock_request, text, chunk_size)
            )

        whole = arguments(len(text))
        assert [arguments(size) for size in (1, 3, 8)] == [whole] * 3

    @pytest.mark.parametrize(
        "shape", ["args_absent", "member_before_args", "many_members", "long_string"]
    )
    def test_scan_work_grows_linearly(
        self, monkeypatch, mock_tokenizer, mock_request, shape
    ):
        work = 0
        extract = inkling_module.extract_json_member_object
        safe_prefix = ParserEngine._safe_arg_prefix
        feed = JsonMemberScan.feed

        def counting_extract(raw, key):
            nonlocal work
            work += len(raw)
            return extract(raw, key)

        def counting_safe_prefix(json_str, string_keys=None):
            nonlocal work
            work += len(json_str)
            return safe_prefix(json_str, string_keys)

        def counting_feed(scan, text):
            nonlocal work
            work += len(text)
            return feed(scan, text)

        monkeypatch.setattr(
            inkling_module, "extract_json_member_object", counting_extract
        )
        monkeypatch.setattr(
            ParserEngine, "_safe_arg_prefix", staticmethod(counting_safe_prefix)
        )
        monkeypatch.setattr(JsonMemberScan, "feed", counting_feed)

        def scan_work(n: int) -> int:
            nonlocal work
            work = 0
            parser = InklingParser(mock_tokenizer)
            _stream(parser, mock_request, _growth_block(shape, n), 8)
            return work

        # 4x the length: about 4x the work when linear, 16x when quadratic.
        assert scan_work(8000) < 6 * scan_work(2000)


class TestNonStreaming:
    @pytest.mark.parametrize("suffix", ["", END_MESSAGE, END_SAMPLING])
    def test_bare_text_after_model_opener(self, parser, mock_request, suffix):
        reasoning, content, tools = parser.parse(f"hello world{suffix}", mock_request)
        assert reasoning is None
        assert content == "hello world"
        assert tools is None

    def test_plain_text(self, parser, mock_request):
        reasoning, content, tools = parser.parse(
            f"{TEXT_START}hello world{END_MESSAGE}", mock_request
        )
        assert reasoning is None
        assert content == "hello world"
        assert tools is None

    def test_reasoning_text_tool(self, parser, mock_request):
        text = (
            f"{THINK_START}I should check the weather.{END_MESSAGE}"
            f"{MSG_MODEL}{TEXT_START}Let me check.{END_MESSAGE}"
            f"{MSG_MODEL}" + _tool_block("get_weather", '{"city":"SF"}')
        )
        reasoning, content, tools = parser.parse(text, mock_request)
        assert reasoning == "I should check the weather."
        assert content == "Let me check."
        assert [t.name for t in tools] == ["get_weather"]
        assert json.loads(tools[0].arguments) == {"city": "SF"}

    def test_tool_header_name_is_not_visible_content(self, parser, mock_request):
        text = "get_weather" + _tool_block("get_weather", '{"city":"SF"}')
        _, content, tools = parser.parse(text, mock_request)
        assert content is None
        assert [tool.name for tool in tools] == ["get_weather"]

    def test_parallel_tool_calls(self, parser, mock_request):
        text = _tool_block("a", "{}") + MSG_MODEL + _tool_block("b", '{"x":[1,2]}')
        _, _, tools = parser.parse(text, mock_request)
        assert [t.name for t in tools] == ["a", "b"]
        assert json.loads(tools[0].arguments) == {}
        assert json.loads(tools[1].arguments) == {"x": [1, 2]}

    def test_nested_args(self, parser, mock_request):
        args = '{"q":{"deep":{"list":[{"k":"v"}]}},"s":"a}b"}'
        _, _, tools = parser.parse(_tool_block("f", args), mock_request)
        assert json.loads(tools[0].arguments) == json.loads(args)

    def test_invoke_tool_text_is_visible_text(self, parser, mock_request):
        reasoning, content, tools = parser.parse(
            f"{TOOL_TEXT}do something{END_MESSAGE}", mock_request
        )
        assert content == "do something"
        assert tools is None

    def test_tool_error_is_visible_text(self, parser, mock_request):
        _, content, tools = parser.parse(f"{TOOL_ERROR}boom{END_MESSAGE}", mock_request)
        assert content == "boom"
        assert tools is None

    def test_end_sampling_closes_blocks(self, parser, mock_request):
        reasoning, content, _ = parser.parse(
            f"{THINK_START}hm{END_MESSAGE}{MSG_MODEL}{TEXT_START}hi{END_SAMPLING}",
            mock_request,
        )
        assert reasoning == "hm"
        assert content == "hi"

    def test_multiple_reasoning_blocks_concatenate(self, parser, mock_request):
        text = (
            f"{THINK_START}one{END_MESSAGE}"
            f"{MSG_MODEL}{TEXT_START}mid{END_MESSAGE}"
            f"{MSG_MODEL}{THINK_START}two{END_MESSAGE}"
        )
        reasoning, content, _ = parser.parse(text, mock_request)
        assert reasoning == "onetwo"
        assert content == "mid"

    def test_text_after_tool_call(self, parser, mock_request):
        text = _tool_block("f", "{}") + f"{MSG_MODEL}{TEXT_START}done{END_MESSAGE}"
        _, content, tools = parser.parse(text, mock_request)
        assert [t.name for t in tools] == ["f"]
        assert content == "done"

    def test_incomplete_tool_call_at_eos(self, parser, mock_request):
        # Engine convention: best-effort with what arrived. (The Rust
        # parser instead errors with "incomplete Inkling tool call".)
        _, _, tools = parser.parse(
            f'{TOOL_JSON}{{"name":"d","args":{{"k":"v"', mock_request
        )
        assert [t.name for t in tools] == ["d"]

    def test_prose_marker_without_token_ids_is_structural(self, parser, mock_request):
        # Inkling opts into text-lexer terminal recognition so held-back
        # structural marker text from the detokenizer is still parsed.
        _, content, _ = parser.parse(
            f"{TEXT_START}see {TEXT_START} token{END_MESSAGE}", mock_request
        )
        assert content == "see  token"


class TestStreaming:
    @pytest.mark.parametrize("chunk_size", [1, 3, 7, 64, 4096])
    def test_chunk_invariance_tool_call(self, mock_tokenizer, mock_request, chunk_size):
        parser = InklingParser(mock_tokenizer)
        text = f"{TEXT_START}Check this.{END_MESSAGE}{MSG_MODEL}" + _tool_block(
            "get_weather", '{"city":"San Francisco"}'
        )
        results = _stream(parser, mock_request, text, chunk_size)
        assert collect_content(results) == "Check this."
        assert collect_function_name(results) == "get_weather"
        assert json.loads(collect_tool_arguments(results)) == {"city": "San Francisco"}

    @pytest.mark.parametrize("chunk_size", [1, 3, 7, 64])
    def test_chunk_invariance_tool_call_text_only(
        self, mock_tokenizer, mock_request, chunk_size
    ):
        # Same case through the text-lexing fallback (no token ids),
        # with markers split at arbitrary character boundaries.
        parser = InklingParser(mock_tokenizer)
        text = f"{TEXT_START}Check this.{END_MESSAGE}{MSG_MODEL}" + _tool_block(
            "get_weather", '{"city":"San Francisco"}'
        )
        results = _stream_text_only(parser, mock_request, text, chunk_size)
        assert collect_content(results) == "Check this."
        assert collect_function_name(results) == "get_weather"
        assert json.loads(collect_tool_arguments(results)) == {"city": "San Francisco"}

    @pytest.mark.parametrize("chunk_size", [1, 5, 11])
    def test_chunk_invariance_reasoning(self, mock_tokenizer, mock_request, chunk_size):
        parser = InklingParser(mock_tokenizer)
        text = (
            f"{THINK_START}thinking...{END_MESSAGE}"
            f"{MSG_MODEL}{TEXT_START}answer{END_MESSAGE}"
        )
        results = _stream(parser, mock_request, text, chunk_size)
        assert _collect_reasoning(results) == "thinking..."
        assert collect_content(results) == "answer"

    def test_split_marker_held_across_chunks(self, parser, mock_request):
        # Mirrors Rust `inkling_streaming_holds_split_markers`.
        text = f"{TEXT_START}hello{END_MESSAGE}"
        results = _stream_text_only(parser, mock_request, text, 9)
        assert collect_content(results) == "hello"

    def test_name_streams_before_args_complete(self, parser, mock_request):
        # Feed only up to the name's closing quote — the name delta must
        # already be emitted before any args arrive.
        prefix = f'{TOOL_JSON}{{"name":"get_weather",'
        results = _stream(parser, mock_request, prefix, 4096)
        assert collect_function_name(results) == "get_weather"

    def test_combined_parser_reasoning_to_tool_handoff_uses_text_markers(
        self, mock_tokenizer, mock_request
    ):
        parser_cls = ParserManager.get_parser(
            tool_parser_name="inkling",
            reasoning_parser_name="inkling",
            enable_auto_tools=True,
        )
        assert parser_cls is not None
        parser = parser_cls(mock_tokenizer, [])

        first = parser.parse_delta(
            THINK_START,
            [_TML_VOCAB[THINK_START]],
            mock_request,
            prompt_token_ids=[_TML_VOCAB[MSG_MODEL]],
            finished=False,
        )
        assert first is None

        second = parser.parse_delta(
            "thinking",
            [ord(c) for c in "thinking"],
            mock_request,
            finished=False,
        )
        assert second is not None
        assert second.reasoning == "thinking"

        # Mirrors the DelegatingParser handoff after reasoning closes: the
        # tool pass receives reconstructed text that starts at the Inkling
        # tool marker, while the token-id slice has already moved past it.
        body = (
            "get_weather"
            f'{TOOL_JSON}{{"name":"get_weather","args":{{"city":"Seattle"}}}}'
            f"{END_MESSAGE}"
        )
        third = parser.parse_delta(
            body,
            [_TML_VOCAB[END_MESSAGE], _TML_VOCAB[END_SAMPLING]],
            mock_request,
            finished=True,
        )
        assert third is not None
        assert third.tool_calls
        function = third.tool_calls[0].function
        assert function is not None
        assert function.name == "get_weather"
        assert function.arguments == '{"city":"Seattle"}'
        assert TOOL_JSON not in ((third.content or "") + (third.reasoning or ""))

    def test_streamed_args_are_object_only(self, parser, mock_request):
        # The streamed `arguments` must be the bare args object, never
        # the `{"name":...}` wrapper.
        text = _tool_block("f", '{"a":1}')
        results = _stream(parser, mock_request, text, 3)
        args = collect_tool_arguments(results)
        assert json.loads(args) == {"a": 1}
        assert "name" not in args

    @pytest.mark.parametrize("chunk_size", [1, 9])
    def test_parallel_calls_streaming(self, mock_tokenizer, mock_request, chunk_size):
        parser = InklingParser(mock_tokenizer)
        text = _tool_block("a", '{"i":1}') + MSG_MODEL + _tool_block("b", '{"i":2}')
        results = _stream(parser, mock_request, text, chunk_size)
        indexed: dict[int, dict[str, str]] = {}
        for delta, _ in results:
            if not (delta and delta.tool_calls):
                continue
            for tc in delta.tool_calls:
                slot = indexed.setdefault(tc.index, {"name": "", "args": ""})
                if tc.function and tc.function.name:
                    slot["name"] = tc.function.name
                if tc.function and tc.function.arguments:
                    slot["args"] += tc.function.arguments
        assert indexed[0]["name"] == "a"
        assert indexed[1]["name"] == "b"
        assert json.loads(indexed[0]["args"]) == {"i": 1}
        assert json.loads(indexed[1]["args"]) == {"i": 2}


class TestTruncatedArgsFlush:
    """Generation that stops inside the args object must still stream valid JSON.

    A dangling key, separator, partial literal, partial escape or number that ends
    at the cut is dropped, and the span is closed after its last complete value.
    """

    @pytest.mark.parametrize(
        "args, expected",
        [
            ('{"s": "hello", "n": 4', {"s": "hello"}),
            ('{"s": "hello", "n": 4 ', {"s": "hello", "n": 4}),
            ('{"s": "hello", "n": ', {"s": "hello"}),
            ('{"s": "hello", "xs": [1, 2', {"s": "hello", "xs": [1]}),
            ('{"s": "hello", "n', {"s": "hello"}),
            ('{"s": "hello", "n"', {"s": "hello"}),
            ('{"s": "hello", ', {"s": "hello"}),
            ('{"s": "hello", "ok": tr', {"s": "hello"}),
            ('{"s": "hello", "n": -', {"s": "hello"}),
            ('{"s": "hello \\u00e', {"s": "hello "}),
            ('{"s": "hello \\', {"s": "hello "}),
            ('{"n": 42, ', {"n": 42}),
            ('{"n": 42, "ok": tr', {"n": 42}),
            ('{"n": 42, "s": "hello", "ok": tr', {"n": 42, "s": "hello"}),
            ('{"n": tr', {}),
            ('{"s":"a","n":"42","ok":tr', {"s": "a", "n": "42"}),
        ],
        ids=[
            "number",
            "finished_number",
            "separator",
            "array",
            "key",
            "after_key",
            "comma",
            "literal",
            "sign",
            "unicode_escape",
            "lone_backslash",
            "comma_after_number",
            "literal_after_number",
            "literal_after_string_after_number",
            "first_value",
            "streamed_value_stays_uncoerced",
        ],
    )
    @pytest.mark.parametrize("end", ["", END_MESSAGE], ids=["eos", "end_message"])
    def test_truncated_args_still_stream_valid_json(
        self, mock_tokenizer, mock_request, args, expected, end
    ):
        """EOS, or a block end, inside the part of the args that could not stream."""
        tool = _function_tool(
            "f",
            {
                "s": {"type": "string"},
                "n": {"type": "integer"},
                "xs": {"type": "array", "items": {"type": "integer"}},
                "ok": {"type": "boolean"},
            },
        )
        parser = InklingParser(mock_tokenizer, [tool])
        text = f'{TOOL_JSON}{{"name":"f","args":{args}{end}'
        results = _stream(parser, mock_request, text, 1)
        assert json.loads(collect_tool_arguments(results)) == expected


class TestPromptSeededState:
    def test_prompt_ending_in_thinking_starts_reasoning(self, parser, mock_request):
        parser.adjust_initial_state_from_prompt([200001, _TML_VOCAB[THINK_START]])
        assert parser._engine.state == ParserState.REASONING

    def test_prompt_ending_in_text_starts_content(self, parser):
        parser.adjust_initial_state_from_prompt([200001, _TML_VOCAB[TEXT_START]])
        assert parser._engine.state == ParserState.CONTENT

    def test_generation_prompt_tail_starts_message_header(self, parser):
        parser.adjust_initial_state_from_prompt(
            [_TML_VOCAB[END_MESSAGE], _TML_VOCAB[MSG_MODEL]]
        )
        assert parser._engine.state == ParserState.MESSAGE_HEADER

    def test_generation_prompt_header_hides_tool_name(self, parser, mock_request):
        text = "get_weather" + _tool_block("get_weather", '{"city":"SF"}')
        delta = parser.parse_delta(
            text,
            [token_id for token_id, _ in _tokenize(text)],
            mock_request,
            prompt_token_ids=[_TML_VOCAB[END_MESSAGE], _TML_VOCAB[MSG_MODEL]],
            finished=True,
        )
        assert delta is not None
        assert delta.content is None
        assert delta.tool_calls[0].function.name == "get_weather"

    def test_generation_prompt_header_flushes_bare_text_at_finish(
        self, parser, mock_request
    ):
        prompt_token_ids = [_TML_VOCAB[END_MESSAGE], _TML_VOCAB[MSG_MODEL]]
        first = parser.parse_delta(
            "plain ",
            [ord(char) for char in "plain "],
            mock_request,
            prompt_token_ids=prompt_token_ids,
            finished=False,
        )
        assert first is None

        second = parser.parse_delta(
            "answer",
            [ord(char) for char in "answer"],
            mock_request,
            finished=True,
        )
        assert second is not None
        assert second.content == "plain answer"


class TestToolCallFiltering:
    """Inkling equivalents of the generic tool-call-filtering replay tests
    (Inkling is excluded from those in test_replay.py: its structural
    role/kind tokens and shared block-end token don't fit the generic
    reasoning/tool split model)."""

    def test_skip_tool_parsing_round_trip(self, mock_tokenizer, mock_request):
        # First pass (reasoning adapter, skip_tool_parsing): reasoning is
        # classified as reasoning while tool markup survives in content;
        # second pass (tool adapter) re-extracts the calls from it.
        text = (
            f"{THINK_START}plan{END_MESSAGE}{MSG_MODEL}"
            + _tool_block("f", '{"a":1}')
            + MSG_MODEL
            + _tool_block("g", '{"b":[2]}')
        )
        first = InklingParser(mock_tokenizer)
        first.skip_tool_parsing = True
        reasoning, content = first.extract_reasoning(text, mock_request)
        assert reasoning == "plan"
        assert content is not None
        assert content.count(TOOL_JSON) == 2

        second = InklingParser(mock_tokenizer)
        result = second.extract_tool_calls_from_content(content, mock_request)
        assert result.tools_called
        assert [tc.function.name for tc in result.tool_calls] == ["f", "g"]
        assert json.loads(result.tool_calls[0].function.arguments) == {"a": 1}
        assert json.loads(result.tool_calls[1].function.arguments) == {"b": [2]}

    @pytest.fixture
    def none_request(self, mock_request):
        mock_request.tools = [{"type": "function", "function": {"name": "f"}}]
        mock_request.tool_choice = "none"
        return mock_request

    def test_tool_choice_none_non_streaming(self, mock_tokenizer, none_request):
        parser = InklingParser(mock_tokenizer)
        text = (
            f"{THINK_START}plan{END_MESSAGE}"
            f"{MSG_MODEL}{TEXT_START}visible{END_MESSAGE}"
            f"{MSG_MODEL}" + _tool_block("f", '{"a":1}')
        )
        reasoning, content, tools = parser.parse(text, none_request)
        assert reasoning == "plan"
        assert content == "visible"
        assert not tools

    def test_tool_choice_none_streaming(self, mock_tokenizer, none_request):
        parser = InklingParser(mock_tokenizer)
        text = f"{TEXT_START}visible{END_MESSAGE}{MSG_MODEL}" + _tool_block(
            "f", '{"a":1}'
        )
        results = _stream(parser, none_request, text, 3)
        assert collect_content(results) == "visible"
        assert all(not (d and d.tool_calls) for d, _ in results)


class TestRegisteredAdapters:
    def test_adapters_resolve(self):
        from vllm.reasoning import ReasoningParserManager
        from vllm.tool_parsers import ToolParserManager

        reasoning_cls = ReasoningParserManager.get_reasoning_parser("inkling")
        tool_cls = ToolParserManager.get_tool_parser("inkling")
        assert issubclass(reasoning_cls, InklingParserReasoningAdapter)
        assert issubclass(tool_cls, InklingParserToolAdapter)
        assert reasoning_cls._parser_engine_cls is InklingParser
        assert tool_cls._parser_engine_cls is InklingParser
        assert tool_cls.supports_required_and_named is False

    def test_adapter_round_trip(self, mock_tokenizer, mock_request):
        from vllm.tool_parsers import ToolParserManager

        tool_cls = ToolParserManager.get_tool_parser("inkling")
        adapter = tool_cls(mock_tokenizer)
        result = adapter.extract_tool_calls(_tool_block("f", '{"a":1}'), mock_request)
        assert result.tools_called
        assert result.tool_calls[0].function.name == "f"
        assert json.loads(result.tool_calls[0].function.arguments) == {"a": 1}


class TestDelegatingTwoPass:
    """Served reasoning+tool `DelegatingParser` path (issue #51387).

    Unlike `TestStreaming` above (single engine, `skip_tool_parsing=False`),
    these drive the real two-pass parser, where the reasoning pass runs with
    `skip_tool_parsing=True` — the path where the trailing-marker leak lived.

    The bug is specific to the *tools-enabled* plain-text/reasoning path, so the
    content-only cases (which emit no tool call and would still pass in a
    no-tools mode) offer a real function tool on both the request and the
    parser, keeping `tool_choice="auto"`.
    """

    GEN_PROMPT = [_TML_VOCAB[MSG_MODEL]]

    def test_plain_text_non_streaming(self, mock_tokenizer, mock_request):
        tools = [_function_tool()]
        mock_request.tools = tools
        _, content, calls = _delegating(mock_tokenizer, tools).parse(
            f"{TEXT_START}The answer is 42.{END_MESSAGE}",
            mock_request,
            enable_auto_tools=True,
        )
        assert content == "The answer is 42."
        assert END_MESSAGE not in content
        assert not calls

    @pytest.mark.parametrize("chunk_size", [1, 3, 7, 64])
    def test_plain_text_streaming(self, mock_tokenizer, mock_request, chunk_size):
        tools = [_function_tool()]
        mock_request.tools = tools
        content, _, calls, _ = _stream_delegating(
            _delegating(mock_tokenizer, tools),
            mock_request,
            f"{TEXT_START}The answer is 42.{END_MESSAGE}",
            chunk_size,
            self.GEN_PROMPT,
        )
        assert content == "The answer is 42."
        assert END_MESSAGE not in content
        assert not calls

    def test_reasoning_then_text(self, mock_tokenizer, mock_request):
        tools = [_function_tool()]
        mock_request.tools = tools
        reasoning, content, _ = _delegating(mock_tokenizer, tools).parse(
            f"{THINK_START}plan{END_MESSAGE}"
            f"{MSG_MODEL}{TEXT_START}Let me look.{END_MESSAGE}",
            mock_request,
            enable_auto_tools=True,
        )
        assert reasoning == "plan"
        assert content == "Let me look."
        assert END_MESSAGE not in content

    def test_multi_tool_round_trip(self, mock_tokenizer, mock_request):
        _, _, tools = _delegating(mock_tokenizer).parse(
            _tool_block("f", '{"a":1}') + MSG_MODEL + _tool_block("g", '{"b":2}'),
            mock_request,
            enable_auto_tools=True,
        )
        assert [t.name for t in tools] == ["f", "g"]

    def test_text_then_tool(self, mock_tokenizer, mock_request):
        _, content, tools = _delegating(mock_tokenizer).parse(
            f"{TEXT_START}intro{END_MESSAGE}{MSG_MODEL}" + _tool_block("f", "{}"),
            mock_request,
            enable_auto_tools=True,
        )
        assert content == "intro"
        assert [t.name for t in tools] == ["f"]

    def test_tool_then_text(self, mock_tokenizer, mock_request):
        _, content, tools = _delegating(mock_tokenizer).parse(
            _tool_block("f", "{}") + MSG_MODEL + f"{TEXT_START}done{END_MESSAGE}",
            mock_request,
            enable_auto_tools=True,
        )
        assert content == "done"
        assert [t.name for t in tools] == ["f"]

    def test_two_tools_then_text(self, mock_tokenizer, mock_request):
        _, content, tools = _delegating(mock_tokenizer).parse(
            _tool_block("f", "{}")
            + MSG_MODEL
            + _tool_block("g", "{}")
            + MSG_MODEL
            + f"{TEXT_START}after{END_MESSAGE}",
            mock_request,
            enable_auto_tools=True,
        )
        assert content == "after"
        assert [t.name for t in tools] == ["f", "g"]

    def test_reasoning_then_tool_non_streaming(self, mock_tokenizer, mock_request):
        reasoning, _, tools = _delegating(mock_tokenizer).parse(
            f"{THINK_START}think{END_MESSAGE}{MSG_MODEL}" + _tool_block("f", '{"x":1}'),
            mock_request,
            enable_auto_tools=True,
        )
        assert reasoning == "think"
        assert [t.name for t in tools] == ["f"]

    def test_end_sampling_text_closer_consumed(self, mock_tokenizer, mock_request):
        tools = [_function_tool()]
        mock_request.tools = tools
        _, content, calls = _delegating(mock_tokenizer, tools).parse(
            f"{TEXT_START}hi{END_SAMPLING}",
            mock_request,
            enable_auto_tools=True,
        )
        assert content == "hi"
        assert END_SAMPLING not in content
        assert not calls

    def test_end_sampling_tool_closer_round_trips(self, mock_tokenizer, mock_request):
        _, _, tools = _delegating(mock_tokenizer).parse(
            f'{TOOL_JSON}{{"name":"f","args":{{}}}}{END_SAMPLING}',
            mock_request,
            enable_auto_tools=True,
        )
        assert [t.name for t in tools] == ["f"]

    def test_incomplete_tool_at_eos(self, mock_tokenizer, mock_request):
        _, _, tools = _delegating(mock_tokenizer).parse(
            f'{TOOL_JSON}{{"name":"d","args":{{"k":"v"',
            mock_request,
            enable_auto_tools=True,
        )
        assert [t.name for t in tools] == ["d"]

    def test_reset_reuse_after_incomplete_span(self, mock_tokenizer, mock_request):
        parser = _delegating(mock_tokenizer)
        parser.parse(
            f'{TOOL_JSON}{{"name":"d","args":{{"k":"v"',
            mock_request,
            enable_auto_tools=True,
        )
        _, content, _ = parser.parse(
            f"{TEXT_START}fresh{END_MESSAGE}",
            mock_request,
            enable_auto_tools=True,
        )
        assert content == "fresh"
        assert END_MESSAGE not in content

    @pytest.mark.parametrize("chunk_size", [1, 3, 64])
    def test_reasoning_then_tool_streaming(
        self, mock_tokenizer, mock_request, chunk_size
    ):
        content, _, tools, _ = _stream_delegating(
            _delegating(mock_tokenizer),
            mock_request,
            f"{THINK_START}plan{END_MESSAGE}{MSG_MODEL}"
            + _tool_block("get_weather", '{"city":"SF"}'),
            chunk_size,
            self.GEN_PROMPT,
        )
        assert tools == ["get_weather"]
        assert TOOL_JSON not in content
        assert END_MESSAGE not in content

    def test_function_name_not_in_content_after_reasoning(
        self, mock_tokenizer, mock_request
    ):
        name = "search_documents_by_keyword"
        tools = [_function_tool(name)]
        mock_request.tools = tools
        text = (
            f"{THINK_START} context.{END_MESSAGE}{MSG_MODEL}"
            f"{name}{_tool_block(name, '{}')}"
        )

        content, reasoning, names, args = _stream_delegating(
            _TwoPassInklingParser(mock_tokenizer, tools),
            mock_request,
            text,
            chunk_size=12,
            prompt_token_ids=self.GEN_PROMPT,
        )

        assert reasoning == " context."
        assert content == ""
        assert names == [name]
        assert json.loads(args[0]) == {}

    @pytest.mark.parametrize("opener", [TEXT_START, TOOL_TEXT, TOOL_ERROR])
    @pytest.mark.parametrize("chunk_size", [1, 3, 64])
    def test_visible_text_then_tool_streaming(
        self, mock_tokenizer, mock_request, chunk_size, opener
    ):
        """Visible content before a tool call, with no thinking block.

        The reasoning pass leaves its reasoning phase only on an explicit
        reasoning-end event. A response that opens with visible content never
        emitted one, so the tool pass never ran: the entire tool block came
        back as assistant content and no tool call was parsed. Every opener
        that starts a visible block has to confirm the boundary, which is why
        `TOOL_TEXT` and `TOOL_ERROR` are covered alongside `TEXT_START`.
        """
        tools = [_function_tool()]
        mock_request.tools = tools
        content, _, names, args = _stream_delegating(
            _delegating(mock_tokenizer, tools),
            mock_request,
            f"{opener}let me check{END_MESSAGE}{MSG_MODEL}"
            + _tool_block("get_weather", '{"city":"SF"}'),
            chunk_size,
            self.GEN_PROMPT,
        )
        assert content == "let me check"
        assert names == ["get_weather"]
        assert json.loads(args[0]) == {"city": "SF"}
        assert TOOL_JSON not in content
        assert END_MESSAGE not in content

    @pytest.mark.parametrize("chunk_size", [1, 3, 7, 64])
    def test_tool_start_from_message_header_streaming(
        self, mock_tokenizer, mock_request, chunk_size
    ):
        """A tool call with no block of any kind ahead of it.

        The generation prompt ends in `<|message_model|>`, so this fires
        TOOL_START straight from MESSAGE_HEADER. A tool block is the one
        opener that confirms no reasoning is open without rendering visible
        content, so it is the case the visible-block openers cannot cover.
        """
        tools = [_function_tool()]
        mock_request.tools = tools
        content, _, names, args = _stream_delegating(
            _delegating(mock_tokenizer, tools),
            mock_request,
            _tool_block("get_weather", '{"city":"Seattle"}'),
            chunk_size,
            self.GEN_PROMPT,
        )
        assert names == ["get_weather"]
        assert json.loads(args[0]) == {"city": "Seattle"}
        assert content == ""
        assert TOOL_JSON not in content
        assert END_MESSAGE not in content

    def test_function_name_header_before_tool_start_streaming(
        self, mock_tokenizer, mock_request
    ):
        """The optional function name between `<|message_model|>` and the
        content-kind marker is metadata: the buffered header must be
        discarded on the way out, not flushed into content."""
        tools = [_function_tool()]
        mock_request.tools = tools
        content, _, names, args = _stream_delegating(
            _delegating(mock_tokenizer, tools),
            mock_request,
            "someFn" + _tool_block("get_weather", '{"city":"Seattle"}'),
            1,
            self.GEN_PROMPT,
        )
        assert names == ["get_weather"]
        assert json.loads(args[0]) == {"city": "Seattle"}
        assert content == ""

    def test_content_state_tool_start_streaming(self, mock_tokenizer, mock_request):
        """Same opener reached from CONTENT rather than MESSAGE_HEADER: a
        text block closed with no `<|message_model|>` before the tool
        block. Preceding text must reach content exactly once, unmarked."""
        tools = [_function_tool()]
        mock_request.tools = tools
        content, _, names, args = _stream_delegating(
            _delegating(mock_tokenizer, tools),
            mock_request,
            f"{TEXT_START}intro{END_MESSAGE}"
            + _tool_block("get_weather", '{"city":"Seattle"}'),
            1,
            self.GEN_PROMPT,
        )
        assert names == ["get_weather"]
        assert json.loads(args[0]) == {"city": "Seattle"}
        assert content == "intro"


def test_content_tool_start_emits_reasoning_end_in_reasoning_pass():
    """(CONTENT, TOOL_START) must carry REASONING_END through the
    reasoning pass. Every visible-block opener already confirms the
    boundary (#49876), but the header-flush path
    (MESSAGE_HEADER --END_MESSAGE--> CONTENT) reaches CONTENT without
    one, so a tool block opening from there relies on this transition
    alone to hand off to the tool pass."""
    engine = StreamingParserEngine(inkling_config(), tokenizer=None)
    engine.skip_tool_parsing = True
    engine.reset(initial_state=ParserState.CONTENT)
    events = engine.parse_complete(f'{TOOL_JSON}{{"name":"f","args":{{}}}}')
    assert [e.type for e in events[:2]] == [
        EventType.REASONING_END,
        EventType.TEXT_CHUNK,
    ]
    assert events[1].value == TOOL_JSON


def test_skip_reasoning_parsing_inert_for_shared_markers():
    """`skip_reasoning_parsing` may only bypass reasoning-exclusive
    markers. Inkling has none — `<|end_message|>` is labelled THINK_END
    yet also closes text, header, and tool blocks — so the flag must be
    inert: a tool block still closes through its transition and following
    text returns to CONTENT instead of leaking into the argument stream."""
    engine = StreamingParserEngine(inkling_config(), tokenizer=None)
    engine.skip_reasoning_parsing = True
    engine.reset(initial_state=ParserState.CONTENT)
    events = engine.parse_complete(
        f'{TOOL_JSON}{{"name":"f","args":{{}}}}{END_MESSAGE}after'
    )
    types = [e.type for e in events]
    end_idx = types.index(EventType.TOOL_CALL_END)
    text_after = [e.value for e in events[end_idx:] if e.type == EventType.TEXT_CHUNK]
    assert text_after == ["after"]


class TestToolParserWithoutReasoningParser:
    """Inkling served with only the tool parser, no `--reasoning-parser`.

    That configuration turns on `skip_reasoning_parsing`, and Inkling
    labels `<|end_message|>` as THINK_END; a bypass keyed on the label
    would neutralize the closer of every block kind, leaking markers into
    content and leaving tool calls unterminated. Structure must keep
    parsing exactly as with the reasoning parser attached."""

    GEN_PROMPT = [_TML_VOCAB[MSG_MODEL]]

    def _tool_only(self, mock_tokenizer, tools=None):
        parser_cls = ParserManager.get_parser(
            tool_parser_name="inkling",
            enable_auto_tools=True,
        )
        assert parser_cls is not None
        return parser_cls(mock_tokenizer, tools or [])

    def test_plain_text_non_streaming(self, mock_tokenizer, mock_request):
        tools = [_function_tool()]
        mock_request.tools = tools
        _, content, calls = self._tool_only(mock_tokenizer, tools).parse(
            f"{TEXT_START}The answer is 42.{END_MESSAGE}",
            mock_request,
            enable_auto_tools=True,
        )
        assert content == "The answer is 42."
        assert not calls

    @pytest.mark.parametrize("chunk_size", [1, 3, 64])
    def test_plain_text_streaming(self, mock_tokenizer, mock_request, chunk_size):
        tools = [_function_tool()]
        mock_request.tools = tools
        content, _, names, _ = _stream_delegating(
            self._tool_only(mock_tokenizer, tools),
            mock_request,
            f"{TEXT_START}The answer is 42.{END_MESSAGE}",
            chunk_size,
            self.GEN_PROMPT,
        )
        assert content == "The answer is 42."
        assert not names

    def test_tool_block_non_streaming(self, mock_tokenizer, mock_request):
        _, content, calls = self._tool_only(mock_tokenizer).parse(
            _tool_block("get_weather", '{"city":"SF"}'),
            mock_request,
            enable_auto_tools=True,
        )
        assert [c.name for c in calls] == ["get_weather"]
        assert not content

    @pytest.mark.parametrize("chunk_size", [1, 3, 64])
    def test_tool_block_streaming(self, mock_tokenizer, mock_request, chunk_size):
        tools = [_function_tool()]
        mock_request.tools = tools
        content, _, names, args = _stream_delegating(
            self._tool_only(mock_tokenizer, tools),
            mock_request,
            _tool_block("get_weather", '{"city":"SF"}'),
            chunk_size,
            self.GEN_PROMPT,
        )
        assert names == ["get_weather"]
        assert json.loads(args[0]) == {"city": "SF"}
        assert content == ""

    def test_thinking_then_text_keeps_structure(self, mock_tokenizer, mock_request):
        tools = [_function_tool()]
        mock_request.tools = tools
        _, content, calls = self._tool_only(mock_tokenizer, tools).parse(
            f"{THINK_START}plan{END_MESSAGE}"
            f"{MSG_MODEL}{TEXT_START}Let me look.{END_MESSAGE}",
            mock_request,
            enable_auto_tools=True,
        )
        assert content == "Let me look."
        assert END_MESSAGE not in content
        assert THINK_START not in content
        assert not calls

    def test_thinking_then_tool_still_promotes(self, mock_tokenizer, mock_request):
        _, content, calls = self._tool_only(mock_tokenizer).parse(
            f"{THINK_START}think{END_MESSAGE}{MSG_MODEL}"
            + _tool_block("get_weather", '{"x":1}'),
            mock_request,
            enable_auto_tools=True,
        )
        assert [c.name for c in calls] == ["get_weather"]
        assert not content


_INKLING2_VOCAB = {**_TML_VOCAB, "<|content_xml|>": 200024}


class _ToolOnlyInklingParser(DelegatingParser):
    tool_parser_cls = InklingParserToolAdapter


class TestInkling2:
    """Inkling2 prompts render no generation prefix: they end between
    messages and the model emits its own `<|message_model|>` headers."""

    PROMPT = [
        _TML_VOCAB[MSG_SYSTEM],
        _TML_VOCAB[TEXT_START],
        ord("e"),
        _TML_VOCAB[END_MESSAGE],
        _TML_VOCAB[MSG_USER],
        _TML_VOCAB[TEXT_START],
        ord("q"),
        _TML_VOCAB[END_MESSAGE],
    ]
    OUTPUT = (
        f"{MSG_MODEL}{THINK_START}plan{END_MESSAGE}"
        f"{MSG_MODEL}{TEXT_START}Checking.{END_MESSAGE}"
        + MSG_MODEL
        + _tool_block("f", '{"a":1}')
        + MSG_MODEL
        + _tool_block("g", '{"b":[2]}')
    )

    @pytest.fixture
    def mock_tokenizer(self):
        return make_mock_tokenizer(_INKLING2_VOCAB)

    def test_prompt_does_not_end_reasoning(self, parser):
        assert not parser.is_reasoning_end(self.PROMPT)
        assert not parser.is_reasoning_end(
            self.PROMPT + [_TML_VOCAB[MSG_MODEL], _TML_VOCAB[THINK_START]]
        )
        assert parser.is_reasoning_end(
            self.PROMPT + [_TML_VOCAB[MSG_MODEL], _TML_VOCAB[TEXT_START], ord("x")]
        )

    def test_non_streaming(self, mock_tokenizer, mock_request):
        tools = [_function_tool("f"), _function_tool("g")]
        mock_request.tools = tools
        reasoning, content, calls = _delegating(mock_tokenizer, tools).parse(
            self.OUTPUT, mock_request, enable_auto_tools=True
        )
        assert reasoning == "plan"
        assert content == "Checking."
        assert [(c.name, json.loads(c.arguments)) for c in calls] == [
            ("f", {"a": 1}),
            ("g", {"b": [2]}),
        ]

    @pytest.mark.parametrize("chunk_size", [1, 3, 64])
    def test_streaming(self, mock_tokenizer, mock_request, chunk_size):
        tools = [_function_tool("f"), _function_tool("g")]
        mock_request.tools = tools
        content, reasoning, names, args = _stream_delegating(
            _delegating(mock_tokenizer, tools),
            mock_request,
            self.OUTPUT,
            chunk_size,
            self.PROMPT,
        )
        assert reasoning == "plan"
        assert content == "Checking."
        assert names == ["f", "g"]
        assert [json.loads(a) for a in args] == [{"a": 1}, {"b": [2]}]

    @pytest.mark.parametrize("chunk_size", [1, 64])
    def test_streaming_text_only(self, mock_tokenizer, mock_request, chunk_size):
        content, reasoning, names, _ = _stream_delegating(
            _delegating(mock_tokenizer),
            mock_request,
            f"{MSG_MODEL}{THINK_START}hm{END_MESSAGE}"
            f"{MSG_MODEL}{TEXT_START}4{END_SAMPLING}",
            chunk_size,
            self.PROMPT,
        )
        assert (reasoning, content, names) == ("hm", "4", [])

    @staticmethod
    def _json_request(tools=None, assistant: str | None = None):
        messages = [{"role": "user", "content": "q"}]
        if assistant is not None:
            messages.append({"role": "assistant", "content": assistant})
        return ChatCompletionRequest(
            model="inkling2",
            messages=messages,
            tools=tools,
            continue_final_message=assistant is not None,
            add_generation_prompt=assistant is None,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "answer",
                    "schema": {"type": "object", "properties": {"a": {}}},
                },
            },
        )

    @classmethod
    def _json_grammar_matcher(cls, parser, **request_kwargs):
        """Adjust a JSON-schema request and compile its grammar over a
        one-token-per-character vocab that holds the Inkling markers."""
        request = parser.adjust_request(cls._json_request(**request_kwargs))
        assert request.response_format is None
        assert request.resolve_reasoning_ended(None, cls.PROMPT) is True
        validate_xgrammar_grammar(
            SamplingParams(structured_outputs=request.structured_outputs)
        )

        vocab = [chr(i) if i < 128 else f"<unused_{i}>" for i in range(200058)]
        for marker, token_id in _INKLING2_VOCAB.items():
            vocab[token_id] = marker
        end_sampling = _TML_VOCAB[END_SAMPLING]
        compiler = xgrammar.GrammarCompiler(
            xgrammar.TokenizerInfo(vocab, stop_token_ids=[end_sampling])
        )
        compiled = compiler.compile_structural_tag(
            request.structured_outputs.structural_tag
        )
        return xgrammar.GrammarMatcher(compiled)

    @staticmethod
    def _accepts(matcher, output: str) -> bool:
        token_ids = [tid for tid, _ in _tokenize(output + END_SAMPLING)]
        return all(matcher.accept_token(tid) for tid in token_ids) and (
            matcher.is_terminated()
        )

    def test_json_response_format_frames_final_text(self, parser):
        matcher = self._json_grammar_matcher(parser)
        assert self._accepts(
            matcher,
            f"{MSG_MODEL}{THINK_START}any {{text}}{END_MESSAGE}"
            f'{MSG_MODEL}{TEXT_START}{{"a": 1}}{END_MESSAGE}',
        )

    def test_json_response_format_continues_empty_answer(self, parser):
        matcher = self._json_grammar_matcher(parser, assistant="")
        assert self._accepts(matcher, f"{{}}{END_MESSAGE}")

    def test_json_template_disables_request_continuation(self, mock_tokenizer):
        parser = InklingParser(
            mock_tokenizer, chat_template_kwargs={"continue_final_message": False}
        )
        matcher = self._json_grammar_matcher(parser, assistant="")
        assert self._accepts(matcher, f"{MSG_MODEL}{TEXT_START}{{}}{END_MESSAGE}")

    @pytest.mark.parametrize(
        "template_kwargs, request_continue",
        [({}, True), ({"continue_final_message": True}, False)],
    )
    def test_json_response_format_rejects_nonempty_continuation(
        self, mock_tokenizer, template_kwargs, request_continue
    ):
        parser = InklingParser(mock_tokenizer, chat_template_kwargs=template_kwargs)
        request = self._json_request(assistant="{")
        request.continue_final_message = request_continue
        with pytest.raises(ValueError, match="nonempty assistant message"):
            parser.adjust_request(request)

    @pytest.mark.parametrize(
        "output",
        [
            # JSON outside a text block.
            '{"a": 1}',
            # A final text block that is not the schema.
            f"{MSG_MODEL}{TEXT_START}plain{END_MESSAGE}",
            # Framing inside reasoning.
            f"{MSG_MODEL}{THINK_START}a{TOOL_JSON}{END_MESSAGE}",
            # Tool calls in place of the JSON answer, even under auto.
            f"{MSG_MODEL}{_tool_block('f', '{}')}",
        ],
    )
    def test_json_response_format_rejects(self, parser, output):
        matcher = self._json_grammar_matcher(parser, tools=[_function_tool("f")])
        assert not self._accepts(matcher, output)

    def test_json_response_format_with_tool_parser_only(self, mock_tokenizer):
        """The tool parser alone frames the grammar; it never sees the prompt."""
        matcher = self._json_grammar_matcher(
            _ToolOnlyInklingParser(mock_tokenizer, [_function_tool("f")]),
            tools=[_function_tool("f")],
        )
        assert self._accepts(matcher, f'{MSG_MODEL}{TEXT_START}{{"a":1}}{END_MESSAGE}')


def test_inkling_json_response_format_is_unframed(parser):
    """Inkling (v1) leaves a JSON response format to the default handling."""
    request = TestInkling2._json_request()
    response_format = request.response_format
    assert parser.adjust_request(request).response_format == response_format
