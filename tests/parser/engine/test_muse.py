# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the engine-based Muse Spark parser, streaming and non-streaming."""

import json

import pytest

from tests.parser.engine.replay_harness import (
    MockTokenizer,
    collect_output,
    replay_streaming,
    replay_with_text_holdback,
)
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
    ChatCompletionToolsParam,
)
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.parser.parser_manager import ParserManager
from vllm.reasoning import ReasoningParserManager

EOM, EOT, START, MESSAGE = "<|eom|>", "<|eot|>", "<|start|>", "<|message|>"
VOCAB = {EOM: 200007, EOT: 200008, START: 200022, MESSAGE: 200023}
H = f"{START}assistant"


def _tool(name: str, properties: dict | None = None) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "parameters": {"type": "object", "properties": properties or {}},
        },
    }


def _call(name: str, emitted: str | None = None, **params: str) -> str:
    body = "".join(
        f'<atem:parameter name="{key}">{value}</atem:parameter>\n'
        for key, value in params.items()
    )
    return (
        f" to={emitted or name}{MESSAGE}<atem:function_calls>\n"
        f'<atem:invoke name="{emitted or name}">\n{body}</atem:invoke>\n'
        "</atem:function_calls>"
    )


def _tokens(text: str) -> list[tuple[int, str]]:
    tokens: list[tuple[int, str]] = []
    i = 0
    while i < len(text):
        marker = next((m for m in VOCAB if text.startswith(m, i)), None)
        if marker is not None:
            tokens.append((VOCAB[marker], marker))
            i += len(marker)
        else:
            tokens.append((ord(text[i]), text[i]))
            i += 1
    return tokens


def _muse_parser(tokens: list[tuple[int, str]], tools: list[dict] | None = None):
    parser_cls = ParserManager.get_parser(
        tool_parser_name="muse", reasoning_parser_name="muse", enable_auto_tools=True
    )
    assert parser_cls is not None
    tool_params = [ChatCompletionToolsParam.model_validate(t) for t in tools or []]
    return parser_cls(MockTokenizer(dict(VOCAB), tokens), tool_params or None)


def _parse(
    raw: str, chunk: int | None, tools: list[dict] | None = None
) -> tuple[str, str, list[tuple[str, dict]]]:
    """Return reasoning, content and calls; `chunk=None` parses non-streaming."""
    tokens = _tokens(raw)
    parser = _muse_parser(tokens, tools)
    if chunk is None:
        request = ChatCompletionRequest(
            model="muse", messages=[{"role": "user", "content": "hi"}], tools=tools
        )
        reasoning, content, calls = parser.parse(
            raw,
            request,
            enable_auto_tools=True,
            model_output_token_ids=[tid for tid, _ in tokens],
        )
        found = [(c.name, json.loads(c.arguments)) for c in calls or []]
        return reasoning or "", content or "", found
    output = collect_output(
        replay_streaming(
            parser, tokens, chunk_size=chunk, finished_on_last=True, tools=tools
        )
    )
    found = [(c["name"], json.loads(c["arguments"])) for c in output.tool_calls]
    return output.reasoning, output.content, found


MODES = pytest.mark.parametrize("chunk", [1, 3, None], ids=["s1", "s3", "full"])


def _write_tool() -> dict:
    tool = _tool(
        "write",
        {
            "paths": {"type": "array", "items": {"type": "string"}, "minItems": 1},
            "text": {"type": "string", "maxLength": 128},
        },
    )
    tool["function"]["parameters"]["required"] = ["paths", "text"]
    return tool


@MODES
@pytest.mark.parametrize("kind", ["chat", "function", "namespace"])
@pytest.mark.parametrize("ending", ["", "\n", "}", "}\n"])
def test_json_members_in_single_array_parameter(chunk, kind, ending):
    tool = _write_tool()
    name = "write"
    if kind == "chat":
        request = ChatCompletionRequest(
            model="muse", messages=[{"role": "user", "content": "hi"}], tools=[tool]
        )
    else:
        function = {"type": "function", **tool["function"]}
        tools = [function]
        if kind == "namespace":
            name = "files__write"
            tools = [
                {
                    "type": "namespace",
                    "name": "files",
                    "description": "Files",
                    "tools": tools,
                }
            ]
        request = ResponsesRequest(model="muse", input="hi", tools=tools)
    text = '{ "a": 1.50, "b": 1e3, "quote": "a,b" }\n'
    fragment = '["a.json"], "text": ' + json.dumps(text) + ending
    raw = _call(name, paths=fragment) + EOT
    tokens = _tokens(raw)
    parser_cls = ParserManager.get_parser(
        tool_parser_name="muse", reasoning_parser_name="muse", enable_auto_tools=True
    )
    assert parser_cls is not None
    parser = parser_cls(MockTokenizer(dict(VOCAB), tokens), request.tools)
    if chunk is None:
        _, _, calls = parser.parse(
            raw,
            request,
            enable_auto_tools=True,
            model_output_token_ids=[tid for tid, _ in tokens],
        )
        found = [(c.name, json.loads(c.arguments)) for c in calls or []]
    else:
        arguments = ""
        names = ""
        for start in range(0, len(tokens), chunk):
            batch = tokens[start : start + chunk]
            delta = parser.parse_delta(
                "".join(t for _, t in batch),
                [i for i, _ in batch],
                request,
                prompt_token_ids=[] if start == 0 else None,
                finished=start + chunk >= len(tokens),
            )
            for call in delta.tool_calls or [] if delta else []:
                names += call.function.name or ""
                arguments += call.function.arguments or ""
        found = [(names, json.loads(arguments))]
    assert found == [(name, {"paths": ["a.json"], "text": text})]


@MODES
@pytest.mark.parametrize(
    "fragment",
    [
        '["a.json"], "text": "ok", "text": "duplicate"',
        '["a.json"], "paths": [], "text": "ok"',
        '["a.json"], "text": "ok", "unknown": true',
        '[1], "text": "ok"',
        '[], "text": "ok"',
        '["a.json"], "text": {}',
        '["a.json"], "text": NaN',
        '["a.json"], "text": Infinity',
        '["a.json"], "text": 1e999',
        '["a.json"], "text": "unfinished',
        '["a.json"], "text": "ok"}}',
        '["a.json"], "text": "ok"} trailing',
        '["a.json"], "text": "ok"} {"text": "another object"}',
        '["a.json"], "text": "ok", "text": "duplicate"}',
        '["a.json"], "text": "ok", "unknown": true}',
        '["a.json"], "text": "ok",',
        '["a.json"], "text": ' + json.dumps("x" * 129),
    ],
)
def test_invalid_json_members_remain_raw(chunk, fragment):
    raw = _call("write", paths=fragment) + EOT
    assert _parse(raw, chunk, [_write_tool()])[2] == [("write", {"paths": fragment})]


@MODES
@pytest.mark.parametrize(
    "schema_case", ["string", "union", "missing", "ref", "invalid"]
)
def test_json_members_require_unambiguous_array_schema(chunk, schema_case):
    tool = _write_tool()
    schema = tool["function"]["parameters"]
    if schema_case == "missing":
        schema["properties"].pop("paths")
    elif schema_case == "ref":
        schema["properties"]["text"] = {"$ref": "https://example.invalid/schema"}
    elif schema_case == "invalid":
        schema["required"] = "paths"
    else:
        schema["properties"]["paths"] = {
            "type": "string" if schema_case == "string" else ["array", "string"]
        }
    fragment = '["a.json"], "text": "ok"'
    raw = _call("write", paths=fragment) + EOT
    assert _parse(raw, chunk, [tool])[2] == [("write", {"paths": fragment})]


@MODES
@pytest.mark.parametrize(
    "constraint",
    [
        {"pattern": "^ok$"},
        {"anyOf": [{"pattern": "^ok$"}]},
    ],
)
def test_json_members_skip_unsupported_constraints(chunk, constraint):
    tool = _write_tool()
    tool["function"]["parameters"]["properties"]["text"].update(constraint)
    fragment = '["a.json"], "text": "ok"'
    raw = _call("write", paths=fragment) + EOT
    assert _parse(raw, chunk, [tool])[2] == [("write", {"paths": fragment})]


@MODES
def test_json_members_skip_array_item_patterns(chunk):
    tool = _write_tool()
    tool["function"]["parameters"]["properties"]["paths"]["items"]["pattern"] = "^a"
    fragment = '["a.json"], "text": "ok"'
    raw = _call("write", paths=fragment) + EOT
    assert _parse(raw, chunk, [tool])[2] == [("write", {"paths": fragment})]


@MODES
def test_json_members_skip_numeric_division(chunk):
    tool = _write_tool()
    tool["function"]["parameters"]["properties"]["text"] = {
        "type": "number",
        "multipleOf": 0.5,
    }
    fragment = '["a.json"], "text": ' + str(10**400)
    raw = _call("write", paths=fragment) + EOT
    assert _parse(raw, chunk, [tool])[2] == [("write", {"paths": fragment})]


@MODES
def test_json_members_do_not_override_other_atem_parameters(chunk):
    fragment = '["a.json"], "text": "embedded"'
    raw = _call("write", paths=fragment, text="explicit") + EOT
    assert _parse(raw, chunk, [_write_tool()])[2] == [
        ("write", {"paths": fragment, "text": "explicit"})
    ]


@MODES
def test_valid_array_and_separate_parameters_are_unchanged(chunk):
    text = '["a.json"], "text": "literal, not a field"'
    raw = _call("write", paths='["a.json"]', text=text) + EOT
    assert _parse(raw, chunk, [_write_tool()])[2] == [
        ("write", {"paths": ["a.json"], "text": text})
    ]


@MODES
@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity", "1e999"])
@pytest.mark.parametrize("ending", ["", "}"])
def test_recovered_numeric_members_must_be_finite(chunk, value, ending):
    tool = _write_tool()
    tool["function"]["parameters"]["properties"]["text"] = {"type": "number"}
    fragment = '["a.json"], "text": ' + value + ending
    raw = _call("write", paths=fragment) + EOT
    assert _parse(raw, chunk, [tool])[2] == [("write", {"paths": fragment})]


@MODES
def test_recovery_honors_declared_schema_dialect(chunk):
    tool = _write_tool()
    schema = tool["function"]["parameters"]
    schema["$schema"] = "http://json-schema.org/draft-07/schema#"
    schema["dependencies"] = {"text": ["encoding"]}
    fragment = '["a.json"], "text": "hello"'
    raw = _call("write", paths=fragment) + EOT
    assert _parse(raw, chunk, [tool])[2] == [("write", {"paths": fragment})]


@MODES
@pytest.mark.parametrize(
    ("raw", "reasoning", "content"),
    [
        (
            f" to=self{MESSAGE}Plan.{EOM}{H} to=user{MESSAGE}Done.{EOT}",
            "Plan.",
            "Done.",
        ),
        (f" to=developer{MESSAGE}internal{EOM}{H} to=user{MESSAGE}Ok.", "", "Ok."),
        (f" to=commentary{MESSAGE}Wait. {EOM}{H} to=user{MESSAGE}Ok.", "", "Wait. Ok."),
        (f" to=self{MESSAGE}Think. to=user{MESSAGE}Done.{EOT}", "Think. ", "Done."),
        ("Plain text.", "", "Plain text."),
    ],
    ids=["self-user", "developer", "commentary", "missing-eom", "unframed"],
)
def test_recipient_routes_body(chunk, raw, reasoning, content):
    assert _parse(raw, chunk) == (reasoning, content, [])


@MODES
def test_tool_header_after_body_without_eom_keeps_call(chunk):
    raw = f" to=self{MESSAGE}Need the time." + _call("time_now") + EOT
    assert _parse(raw, chunk, [_tool("time_now")]) == (
        "Need the time. ",
        "",
        [("time_now", {})],
    )


@MODES
def test_atem_quoted_in_answer_is_not_a_call(chunk):
    quoted = _call("get_weather", city="Rome").split(MESSAGE, 1)[1]
    raw = f" to=user{MESSAGE}Write {quoted} to call it.{EOT}"
    assert _parse(raw, chunk, [_tool("get_weather")])[2] == []


@MODES
def test_arguments_follow_the_registered_tool(chunk):
    tool = _tool("echo", {"text": {"type": "string"}, "count": {"type": "integer"}})
    raw = _call("echo", "echo.echo", text="25", count="25") + EOT
    assert _parse(raw, chunk, [tool])[2] == [("echo", {"text": "25", "count": 25})]


@MODES
@pytest.mark.parametrize("emitted", ["Bash.command", "Bash.execute", "Bash."])
def test_bare_tool_name_with_any_suffix_collapses(chunk, emitted):
    tool = _tool("Bash", {"timeout": {"type": "integer"}})
    raw = _call("Bash", emitted, timeout="5") + EOT
    assert _parse(raw, chunk, [tool])[2] == [("Bash", {"timeout": 5})]


@MODES
def test_suffix_is_kept_when_a_sibling_is_registered(chunk):
    raw = _call("Bash", "Bash.fetch") + EOT
    tools = [_tool("Bash"), _tool("Bash.run")]
    assert _parse(raw, chunk, tools)[2] == [("Bash.fetch", {})]


def test_reasoning_ends_only_at_a_tool_header_of_the_current_turn():
    prompt = _tokens(
        f"{H}{_call('get_weather', city='Paris')}{EOT}"
        f"{START}tool get_weather{MESSAGE}21{EOT}{H}"
    )
    output = _tokens(f" to=self{MESSAGE}Check.{EOM}{H}" + _call("time_now"))
    reasoner_cls = ReasoningParserManager.get_reasoning_parser("muse")
    reasoner = reasoner_cls(MockTokenizer(dict(VOCAB), prompt + output))
    ids = [tid for tid, _ in prompt + output]
    assert not reasoner.is_reasoning_end(ids[: len(prompt)])
    ended = [
        reasoner.is_reasoning_end_streaming(ids[: end + 1], ids[end : end + 1])
        for end in range(len(prompt), len(ids))
    ]
    tool_message = len(ids) - ids[::-1].index(VOCAB[MESSAGE]) - 1
    assert [i for i, e in enumerate(ended) if e] == [tool_message - len(prompt)]


def test_reasoning_tokens_include_reasoning_after_tool_call():
    tokens = _tokens(
        f" to=self{MESSAGE}ab{EOM}{H}"
        + _call("time_now")
        + f"{EOM}{H} to=self{MESSAGE}cde{EOM}{H} to=user{MESSAGE}Ok.{EOT}"
    )
    parser = _muse_parser(tokens)
    replay_streaming(parser, tokens, chunk_size=1, finished_on_last=True)
    assert parser.count_reasoning_tokens([tid for tid, _ in tokens]) == len("abcde")


def test_reasoning_tokens_count_text_held_back_by_the_detokenizer():
    tokens = _tokens(f" to=self{MESSAGE}abcd{EOM}{H} to=user{MESSAGE}Ok.{EOT}")
    parser = _muse_parser(tokens)
    replay_with_text_holdback(parser, tokens, text_delay=3)
    assert parser.count_reasoning_tokens([tid for tid, _ in tokens]) == len("abcd")


def test_parallel_tool_calls_survive_detokenizer_holdback():
    tools = [_tool("get_weather", {"city": {"type": "string"}})]
    tokens = _tokens(
        _call("get_weather", city="Paris")
        + f"{EOM}{H}"
        + _call("get_weather", city="Rome")
        + EOT
    )
    parser = _muse_parser(tokens, tools)
    output = collect_output(
        replay_with_text_holdback(parser, tokens, text_delay=3, tools=tools)
    )
    assert [(c["name"], json.loads(c["arguments"])) for c in output.tool_calls] == [
        ("get_weather", {"city": "Paris"}),
        ("get_weather", {"city": "Rome"}),
    ]
