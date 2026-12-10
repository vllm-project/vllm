# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from typing import cast

import pytest

from vllm.entrypoints.generate.base.protocol import DeltaMessage
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
)
from vllm.entrypoints.openai.chat_completion.stream_processor import (
    ChatStreamProcessor,
)
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.entrypoints.openai.responses.utils import build_response_output_items
from vllm.exceptions import VLLMValidationError
from vllm.parser.kimi_k3 import KimiK3Parser
from vllm.parser.parser_manager import ParserManager
from vllm.reasoning.kimi_k3_reasoning_parser import KimiK3ReasoningParser
from vllm.tokenizers.protocol import TokenizerLike
from vllm.tool_parsers.kimi_k3_tool_parser import KimiK3ToolParser

OPEN = "<|open|>"
CLOSE = "<|close|>"
SEP = "<|sep|>"
THINK_OPEN = f"{OPEN}think{SEP}"
THINK_CLOSE = f"{CLOSE}think{SEP}"
RESPONSE_CLOSE = f"{CLOSE}response{SEP}"
MESSAGE_CLOSE = f"{CLOSE}message{SEP}"


class DummyTokenizer:
    def get_vocab(self) -> dict[str, int]:
        return {}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text == THINK_OPEN:
            return [1, 2, 3]
        if text == THINK_CLOSE:
            return [4, 2, 3]
        return [ord(ch) for ch in text]


def _dummy_tokenizer() -> TokenizerLike:
    return cast(TokenizerLike, DummyTokenizer())


class KimiK3DelegatingParser(KimiK3Parser):
    reasoning_parser_cls = KimiK3ReasoningParser
    tool_parser_cls = KimiK3ToolParser


def test_parser_manager_selects_kimi_k3_parser():
    parser_cls = ParserManager.get_parser(
        tool_parser_name="kimi_k3",
        reasoning_parser_name="kimi_k3",
        enable_auto_tools=True,
    )

    assert parser_cls is not None
    assert issubclass(parser_cls, KimiK3Parser)
    assert parser_cls.reasoning_parser_cls is KimiK3ReasoningParser
    assert parser_cls.tool_parser_cls is KimiK3ToolParser


def _request() -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model="test-model",
        messages=[],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "calc",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ],
        tool_choice="auto",
    )


def _named_request() -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model="test-model",
        messages=[],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "calc",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ],
        tool_choice={"type": "function", "function": {"name": "calc"}},
    )


def _responses_request(*, tool_choice="auto") -> ResponsesRequest:
    return ResponsesRequest.model_validate(
        {
            "model": "test-model",
            "input": "Call the calc tool.",
            "tools": [
                {
                    "type": "function",
                    "name": "calc",
                    "parameters": {"type": "object", "properties": {}},
                }
            ],
            "tool_choice": tool_choice,
        }
    )


def _arg(key: str, typ: str, value: str) -> str:
    return f'{OPEN}argument key="{key}" type="{typ}"{SEP}{value}{CLOSE}argument{SEP}'


def _call(tool: str, index: int, *args: str) -> str:
    body = "".join(args)
    return f'{OPEN}call tool="{tool}" index="{index}"{SEP}{body}{CLOSE}call{SEP}'


def _response(content: str) -> str:
    return f"{OPEN}response{SEP}{content}{RESPONSE_CLOSE}"


def _tools(*calls: str) -> str:
    return f"{OPEN}tools{SEP}{''.join(calls)}{CLOSE}tools{SEP}"


def _stream(parser: KimiK3ToolParser, output: str, chunk_size: int):
    request = _request()
    previous_text = ""
    messages: list[DeltaMessage] = []
    for chunk_start in range(0, len(output), chunk_size):
        delta_text = output[chunk_start : chunk_start + chunk_size]
        current_text = previous_text + delta_text
        message = parser.extract_tool_calls_streaming(
            previous_text, current_text, delta_text, [], [], [], request
        )
        if message is not None:
            messages.append(message)
        previous_text = current_text
    return messages


def _streamed_functions(messages: list[DeltaMessage]) -> list[dict[str, str]]:
    functions: list[dict[str, str]] = []
    for message in messages:
        for call in message.tool_calls or []:
            assert call.function is not None
            if call.index == len(functions):
                assert call.id is not None
                assert call.function.name is not None
                functions.append({"name": call.function.name, "arguments": ""})
            else:
                assert call.index == len(functions) - 1
                assert call.function.name is None
            functions[call.index]["arguments"] += call.function.arguments or ""
    return functions


def test_extract_tool_calls_with_response_and_typed_arguments():
    parser = KimiK3ToolParser(_dummy_tokenizer())

    output = _response("answer") + _tools(
        _call(
            "calc",
            1,
            _arg("x", "number", "1"),
            _arg("flag", "boolean", "true"),
            _arg("text", "string", "raw"),
        )
    )
    extracted = parser.extract_tool_calls(output, _request())

    assert extracted.tools_called is True
    assert extracted.content == "answer"
    assert len(extracted.tool_calls) == 1
    tool_call = extracted.tool_calls[0]
    assert tool_call.function.name == "calc"
    assert json.loads(tool_call.function.arguments) == {
        "x": 1,
        "flag": True,
        "text": "raw",
    }


def test_delegating_parser_preserves_tool_calls_after_reasoning():
    parser = KimiK3DelegatingParser(_dummy_tokenizer())
    output = (
        f"{THINK_OPEN}step{THINK_CLOSE}"
        + _response("answer")
        + _tools(_call("calc", 1, _arg("x", "number", "1")))
    )

    reasoning, content, tool_calls = parser.parse(
        output,
        _request(),
        enable_auto_tools=True,
    )

    assert reasoning == "step"
    assert content == "answer"
    assert tool_calls is not None
    assert len(tool_calls) == 1
    assert tool_calls[0].name == "calc"
    assert json.loads(tool_calls[0].arguments) == {"x": 1}


def test_delegating_parser_required_tool_choice_uses_xtml_parser():
    parser = KimiK3DelegatingParser(_dummy_tokenizer())
    request = _request().model_copy(update={"tool_choice": "required"})
    output = (
        f"{THINK_OPEN}step{THINK_CLOSE}"
        + _response("")
        + _tools(_call("calc", 1, _arg("x", "number", "1")))
    )

    reasoning, content, tool_calls = parser.parse(
        output,
        request,
        enable_auto_tools=True,
    )

    assert reasoning == "step"
    assert content is None
    assert tool_calls is not None
    assert len(tool_calls) == 1
    assert tool_calls[0].name == "calc"
    assert json.loads(tool_calls[0].arguments) == {"x": 1}


def test_delegating_parser_named_tool_choice_uses_xtml_parser():
    parser = KimiK3DelegatingParser(_dummy_tokenizer())
    output = (
        f"{THINK_OPEN}step{THINK_CLOSE}"
        + _response("")
        + _tools(_call("calc", 1, _arg("x", "number", "1")))
    )

    reasoning, content, tool_calls = parser.parse(
        output,
        _named_request(),
        enable_auto_tools=True,
    )

    assert reasoning == "step"
    assert content is None
    assert tool_calls is not None
    assert len(tool_calls) == 1
    assert tool_calls[0].name == "calc"
    assert json.loads(tool_calls[0].arguments) == {"x": 1}


def test_delegating_parser_auto_no_call_strips_consumed_response_prefix():
    parser = KimiK3DelegatingParser(
        _dummy_tokenizer(), chat_template_kwargs={"thinking": False}
    )
    request = _request().model_copy(
        update={"chat_template_kwargs": {"thinking": False}}
    )

    reasoning, content, tool_calls = parser.parse(
        f"answer{RESPONSE_CLOSE}",
        request,
        enable_auto_tools=True,
    )

    assert reasoning is None
    assert content == "answer"
    assert tool_calls is None


def test_delegating_parser_required_call_strips_consumed_response_prefix():
    parser = KimiK3DelegatingParser(
        _dummy_tokenizer(), chat_template_kwargs={"thinking": False}
    )
    request = _request().model_copy(
        update={
            "tool_choice": "required",
            "chat_template_kwargs": {"thinking": False},
        }
    )
    output = RESPONSE_CLOSE + _tools(_call("calc", 1, _arg("x", "number", "1")))

    reasoning, content, tool_calls = parser.parse(
        output,
        request,
        enable_auto_tools=True,
    )

    assert reasoning is None
    assert content is None
    assert tool_calls is not None
    assert len(tool_calls) == 1
    assert tool_calls[0].name == "calc"
    assert json.loads(tool_calls[0].arguments) == {"x": 1}


def test_delegating_parser_truncated_tools_do_not_leak_xtml():
    parser = KimiK3DelegatingParser(
        _dummy_tokenizer(), chat_template_kwargs={"thinking": False}
    )
    request = _request().model_copy(
        update={
            "tool_choice": "required",
            "chat_template_kwargs": {"thinking": False},
        }
    )

    reasoning, content, tool_calls = parser.parse(
        (f'{RESPONSE_CLOSE}{OPEN}tools{SEP}{OPEN}call tool="calc" index="1"'),
        request,
        enable_auto_tools=True,
    )

    assert reasoning is None
    assert content is None
    assert tool_calls is None


def test_extract_tool_calls_unescapes_attributes():
    parser = KimiK3ToolParser(_dummy_tokenizer())

    output = _tools(_call("a&amp;b&quot;c", 1, _arg("k&amp;q", "string", "v")))
    extracted = parser.extract_tool_calls(output, _request())

    assert extracted.tools_called is True
    assert extracted.tool_calls[0].function.name == 'a&b"c'
    assert json.loads(extracted.tool_calls[0].function.arguments) == {"k&q": "v"}


def test_extract_tool_calls_allows_less_than_in_attributes():
    parser = KimiK3ToolParser(_dummy_tokenizer())

    output = _tools(_call("calc<beta", 1, _arg("foo<bar", "string", "raw")))
    extracted = parser.extract_tool_calls(output, _request())

    assert extracted.tools_called is True
    assert extracted.tool_calls[0].function.name == "calc<beta"
    assert json.loads(extracted.tool_calls[0].function.arguments) == {"foo<bar": "raw"}


def test_extract_content_from_whitespace_degraded_markers():
    parser = KimiK3ToolParser(_dummy_tokenizer())

    extracted = parser.extract_tool_calls(
        f"{OPEN} response {SEP}answer{CLOSE} response {SEP}",
        _request(),
    )

    assert extracted.tools_called is False
    assert extracted.content == "answer"


def test_streaming_split_markers_do_not_leak():
    parser = KimiK3ToolParser(_dummy_tokenizer())
    request = _request()
    previous_text = ""
    previous_ids: list[int] = []
    messages: list[DeltaMessage] = []
    chunks = [
        OPEN,
        "response",
        f"{SEP}Hi",
        OPEN,
        "tools",
        SEP,
        f'{OPEN}call tool="calc" index="1"{SEP}',
        _arg("x", "number", "1"),
        f"{CLOSE}call",
        SEP,
    ]

    for i, chunk in enumerate(chunks, start=1):
        current_text = previous_text + chunk
        current_ids = previous_ids + [i]
        delta = parser.extract_tool_calls_streaming(
            previous_text=previous_text,
            current_text=current_text,
            delta_text=chunk,
            previous_token_ids=previous_ids,
            current_token_ids=current_ids,
            delta_token_ids=[i],
            request=request,
        )
        if delta is not None:
            messages.append(delta)
        previous_text = current_text
        previous_ids = current_ids

    content = "".join(message.content or "" for message in messages)
    tool_deltas = [
        tool_call for message in messages for tool_call in (message.tool_calls or [])
    ]

    assert content == "Hi"
    assert OPEN not in content
    assert SEP not in content
    assert len(tool_deltas) == 3
    assert tool_deltas[0].function is not None
    assert tool_deltas[0].function.name == "calc"
    assert json.loads(
        "".join(
            delta.function.arguments or ""
            for delta in tool_deltas
            if delta.function is not None
        )
    ) == {"x": 1}


@pytest.mark.parametrize("chunk_size", [1, 3, 7, 16, 31, 128, 4096])
@pytest.mark.parametrize(
    "output",
    [
        _response("answer"),
        "answer" + RESPONSE_CLOSE,
        _response("answer")
        + _tools(
            _call(
                "calc",
                1,
                _arg("text", "string", 'quote " slash \\ newline\n'),
                _arg("bad", "object", "{"),
            ),
            _call("calc", 2, _arg("x", "number", "2"), _arg("y", "array", "[1]")),
        ),
        _response("answer") + f"{OPEN}{' ' * 32}tools{SEP}" + _call("calc", 1),
        _response("answer")
        + _tools(_call("calc", 1).replace(f"{CLOSE}call", f"{CLOSE}{' ' * 32}call")),
        _response("answer")
        + _tools(
            _call(
                "calc",
                1,
                _arg("text", "string", "value").replace(
                    f"{CLOSE}argument", f"{CLOSE}{' ' * 32}argument"
                ),
            )
        ),
        _response("answer") + _tools(f"{OPEN}call!" + _call("calc", 1)),
        _response("answer")
        + _tools(
            f'{OPEN}call tool="a{CLOSE}call{SEP}b"{SEP}'
            f"{CLOSE}call{SEP}" + _call("calc", 2)
        ),
        _response("answer")
        + _tools(f'{OPEN}call index="1"{SEP}{CLOSE}call{SEP}' + _call("calc", 2)),
    ],
    ids=[
        "response-only",
        "consumed-response-prefix",
        "parallel",
        "spaced-tools",
        "spaced-close",
        "spaced-argument-close",
        "invalid-opener",
        "close-in-attributes",
        "missing-name",
    ],
)
def test_streaming_call_boundaries(output, chunk_size):
    request = _request()
    expected = KimiK3ToolParser(_dummy_tokenizer()).extract_tool_calls(output, request)
    messages = _stream(KimiK3ToolParser(_dummy_tokenizer()), output, chunk_size)

    assert "".join(message.content or "" for message in messages) == "answer"
    assert _streamed_functions(messages) == [
        {"name": call.function.name, "arguments": call.function.arguments}
        for call in expected.tool_calls
    ]


def test_streaming_string_arguments_before_call_closes():
    value = "x" * 4096
    output = (
        f'{OPEN}tools{SEP}{OPEN}call tool="calc" index="1"{SEP}'
        f'{OPEN}argument key="text" type="string"{SEP}{value}'
    )

    messages = _stream(KimiK3ToolParser(_dummy_tokenizer()), output, 11)

    assert _streamed_functions(messages) == [
        {"name": "calc", "arguments": '{"text": "' + value}
    ]


def test_streaming_does_not_emit_partial_typed_arguments():
    request = _request()
    parser = KimiK3ToolParser(_dummy_tokenizer())
    previous_text = ""
    chunks = [
        f'{OPEN}tools{SEP}{OPEN}call tool="calc" index="1"{SEP}',
        f'{OPEN}argument key="opts" type="object"{SEP}{{"a":',
        f"1}}{CLOSE}argument{SEP}",
    ]
    messages = []
    for delta_text in chunks:
        current_text = previous_text + delta_text
        messages.append(
            parser.extract_tool_calls_streaming(
                previous_text, current_text, delta_text, [], [], [], request
            )
        )
        previous_text = current_text

    assert messages[1] is None
    message = messages[2]
    assert message is not None
    function = message.tool_calls[0].function
    assert function is not None
    assert function.arguments == '"opts": {"a": 1}'


@pytest.mark.parametrize("value_type", ["string", "number"])
def test_streaming_unclosed_argument_respects_call_boundary(value_type):
    value = "unterminated" if value_type == "string" else "1"
    output = _tools(
        f'{OPEN}call tool="calc" index="1"{SEP}'
        f'{OPEN}argument key="value" type="{value_type}"{SEP}{value}'
        f"{CLOSE}call{SEP}",
        _call("calc", 2, _arg("x", "number", "2")),
    )
    split_close = len(output.split(f"{CLOSE}call{SEP}", 1)[0]) + len(CLOSE)
    chunks = [
        output[:split_close],
        output[split_close : split_close + len("call")],
        output[split_close + len("call") :],
    ]
    request = _request()
    parser = KimiK3ToolParser(_dummy_tokenizer())
    previous_text = ""
    messages = []
    for delta_text in chunks:
        current_text = previous_text + delta_text
        message = parser.extract_tool_calls_streaming(
            previous_text, current_text, delta_text, [], [], [], request
        )
        if message is not None:
            messages.append(message)
        previous_text = current_text

    expected = KimiK3ToolParser(_dummy_tokenizer()).extract_tool_calls(output, request)
    streamed = _streamed_functions(messages)
    assert [call["name"] for call in streamed] == ["calc", "calc"]
    assert [call.function.name for call in expected.tool_calls] == ["calc", "calc"]
    assert streamed[1]["arguments"] == expected.tool_calls[1].function.arguments
    if value_type == "string":
        # String text is streamed before its closing marker arrives.
        assert json.loads(streamed[0]["arguments"]) == {"value": value}
    else:
        assert streamed[0]["arguments"] == expected.tool_calls[0].function.arguments


@pytest.mark.parametrize("chunk_size", [1, 3, 7, 4096])
def test_streaming_stops_at_tools_close(chunk_size):
    output = (
        _response("answer")
        + f'{OPEN}tools{SEP}{OPEN}call tool="calc" index="1"{SEP}'
        + f'{OPEN}argument key="text" type="string"{SEP}partial'
        + f"{CLOSE}tools{SEP}"
        + _call("calc", 2, _arg("x", "number", "2"))
    )

    messages = _stream(KimiK3ToolParser(_dummy_tokenizer()), output, chunk_size)
    streamed = _streamed_functions(messages)

    assert streamed == [{"name": "calc", "arguments": '{"text": "partial"}'}]
    assert all(OPEN not in call["arguments"] for call in streamed)
    assert all(CLOSE not in call["arguments"] for call in streamed)


@pytest.mark.parametrize("chunk_size", [1, 7, 4096])
def test_duplicate_argument_keys_keep_first_value(chunk_size):
    output = _tools(
        _call(
            "calc",
            1,
            _arg("text", "string", "first"),
            _arg("text", "object", '{"nested": true}'),
            _arg("x", "number", "3"),
            _arg("x", "number", "4"),
        ),
        _call("calc", 2, _arg("text", "string", "second call")),
    )
    expected = ['{"text": "first", "x": 3}', '{"text": "second call"}']

    parser = KimiK3ToolParser(_dummy_tokenizer())
    streamed = _streamed_functions(_stream(parser, output, chunk_size))
    assert [call["arguments"] for call in streamed] == expected

    parsed = parser.extract_tool_calls(output, _request())
    assert [call.function.arguments for call in parsed.tool_calls] == expected


@pytest.mark.parametrize("chunk_size", [1, 4096])
@pytest.mark.parametrize("close", ["call", "tools"])
def test_unclosed_duplicate_argument_keeps_json_valid(chunk_size, close):
    output = (
        f'{OPEN}tools{SEP}{OPEN}call tool="calc" index="1"{SEP}'
        + _arg("text", "string", "first")
        + f'{OPEN}argument key="text" type="string"{SEP}discarded'
        + f"{CLOSE}{close}{SEP}"
    )

    parser = KimiK3ToolParser(_dummy_tokenizer())
    streamed = _streamed_functions(_stream(parser, output, chunk_size))
    assert streamed == [{"name": "calc", "arguments": '{"text": "first"}'}]


def test_chat_stream_processor_streams_kimi_k3_tool_arguments():
    request = _request().model_copy(
        update={"chat_template_kwargs": {"thinking": False}}
    )
    parser = KimiK3DelegatingParser(
        _dummy_tokenizer(), chat_template_kwargs={"thinking": False}
    )
    processor = ChatStreamProcessor(
        request,
        parser,
        enable_auto_tools=True,
        parser_cls=KimiK3DelegatingParser,
    )
    chunks = [
        RESPONSE_CLOSE,
        f'{OPEN}tools{SEP}{OPEN}call tool="calc" index="1"{SEP}',
        f'{OPEN}argument key="code" type="string"{SEP}print(',
        '"hi")',
        f"{CLOSE}argument{SEP}"
        + _arg("code", "string", "discarded")
        + f"{CLOSE}call{SEP}{CLOSE}tools{SEP}",
    ]
    messages = []
    finish_reason = None
    for index, chunk in enumerate(chunks, start=1):
        delta, finish_reason = processor.step(
            chunk,
            [index],
            "stop" if index == len(chunks) else None,
            [0],
        )
        if delta is not None:
            messages.append(delta)

    assert [
        call.function.arguments
        for message in messages
        for call in message.tool_calls or []
        if call.function is not None
    ] == ["{", '"code": "print(', '\\"hi\\")', '"}']
    assert json.loads(_streamed_functions(messages)[0]["arguments"]) == {
        "code": 'print("hi")'
    }
    assert finish_reason == "tool_calls"


def test_tool_call_ids_are_unique_across_messages():
    output = _tools(_call("calc", 1))

    first = KimiK3ToolParser(_dummy_tokenizer()).extract_tool_calls(output, _request())
    second = KimiK3ToolParser(_dummy_tokenizer()).extract_tool_calls(output, _request())

    assert first.tool_calls[0].id != second.tool_calls[0].id


def test_streaming_consumed_response_prefix_no_call_keeps_content():
    parser = KimiK3ToolParser(_dummy_tokenizer())
    request = _request()
    previous_text = ""
    previous_ids: list[int] = []
    messages: list[DeltaMessage] = []
    chunks = ["O", "K", CLOSE, f"response{SEP}"]

    for i, chunk in enumerate(chunks, start=1):
        current_text = previous_text + chunk
        current_ids = previous_ids + [i]
        delta = parser.extract_tool_calls_streaming(
            previous_text=previous_text,
            current_text=current_text,
            delta_text=chunk,
            previous_token_ids=previous_ids,
            current_token_ids=current_ids,
            delta_token_ids=[i],
            request=request,
        )
        if delta is not None:
            messages.append(delta)
        previous_text = current_text
        previous_ids = current_ids

    assert "".join(message.content or "" for message in messages) == "OK"
    assert all(CLOSE not in (message.content or "") for message in messages)


def test_delegating_parser_tool_choice_none_strips_xtml_and_suppresses_calls():
    parser = KimiK3DelegatingParser(
        _dummy_tokenizer(), chat_template_kwargs={"thinking": False}
    )
    request = _request().model_copy(
        update={
            "tool_choice": "none",
            "chat_template_kwargs": {"thinking": False},
        }
    )
    messages: list[DeltaMessage] = []
    chunks = [
        OPEN,
        "response",
        f"{SEP}answer",
        RESPONSE_CLOSE,
        _tools(_call("calc", 1, _arg("x", "number", "1"))),
    ]

    for index, chunk in enumerate(chunks, start=1):
        delta = parser.parse_delta(
            delta_text=chunk,
            delta_token_ids=[index],
            request=request,
            prompt_token_ids=[1],
            finished=index == len(chunks),
        )
        if delta is not None:
            messages.append(delta)

    content = "".join(message.content or "" for message in messages)
    assert content == "answer"
    assert OPEN not in content
    assert CLOSE not in content
    assert SEP not in content
    assert all(not message.tool_calls for message in messages)


@pytest.mark.parametrize(
    "req",
    [
        _request(),
        _responses_request(),
    ],
)
def test_adjust_request_keeps_xtml_markers_contiguous(req):
    parser = KimiK3ToolParser(_dummy_tokenizer())

    adjusted = parser.adjust_request(req)

    assert adjusted.skip_special_tokens is False
    assert adjusted.spaces_between_special_tokens is False
    assert KimiK3ToolParser.supports_required_and_named is False


def test_adjust_request_required_uses_xtml_parser_not_json_guidance():
    parser = KimiK3ToolParser(_dummy_tokenizer())
    request = _request().model_copy(update={"tool_choice": "required"})

    adjusted = parser.adjust_request(request)

    assert adjusted.structured_outputs is None
    assert adjusted.skip_special_tokens is False
    assert adjusted.spaces_between_special_tokens is False


@pytest.mark.parametrize(
    "tool_request",
    [
        _named_request(),
        _responses_request(
            tool_choice={"type": "function", "name": "calc"},
        ),
    ],
)
def test_adjust_request_rejects_named_tool_choice(tool_request):
    parser = KimiK3ToolParser(_dummy_tokenizer())

    with pytest.raises(VLLMValidationError) as exc_info:
        parser.adjust_request(tool_request)

    assert exc_info.value.parameter == "tool_choice"
    assert "requires strict tool calling" in str(exc_info.value)


def test_responses_chat_params_carries_tool_choice_metadata():
    request = _responses_request(tool_choice="required")

    chat_params = request.build_chat_params()

    assert chat_params.tool_choice == "required"


def test_responses_chat_params_keeps_template_tool_choice_when_api_auto():
    request = _responses_request().model_copy(
        update={"chat_template_kwargs": {"tool_choice": "required"}}
    )

    chat_params = request.build_chat_params()

    assert chat_params.chat_template_kwargs["tool_choice"] == "required"
    assert chat_params.tool_choice == "auto"


def test_responses_required_tool_choice_uses_xtml_parser():
    parser = KimiK3DelegatingParser(
        _dummy_tokenizer(), chat_template_kwargs={"thinking": False}
    )
    request = _responses_request(tool_choice="required").model_copy(
        update={"chat_template_kwargs": {"thinking": False}}
    )
    output = RESPONSE_CLOSE + _tools(_call("calc", 1, _arg("x", "number", "1")))

    reasoning, content, tool_calls = parser.parse(
        output, request, enable_auto_tools=True, model_output_token_ids=[]
    )
    response_outputs = build_response_output_items(
        reasoning=reasoning,
        content=content,
        tool_calls=tool_calls,
        tools=request.tools,
    )

    assert len(response_outputs) == 1
    tool_call = response_outputs[0]
    assert tool_call.type == "function_call"
    assert tool_call.name == "calc"
    assert json.loads(tool_call.arguments) == {"x": 1}


def test_responses_named_tool_choice_uses_xtml_parser():
    parser = KimiK3DelegatingParser(
        _dummy_tokenizer(), chat_template_kwargs={"thinking": False}
    )
    request = _responses_request(
        tool_choice={"type": "function", "name": "calc"}
    ).model_copy(update={"chat_template_kwargs": {"thinking": False}})
    output = RESPONSE_CLOSE + _tools(_call("calc", 1, _arg("x", "number", "1")))

    reasoning, content, tool_calls = parser.parse(
        output, request, enable_auto_tools=True, model_output_token_ids=[]
    )
    response_outputs = build_response_output_items(
        reasoning=reasoning,
        content=content,
        tool_calls=tool_calls,
        tools=request.tools,
    )

    assert len(response_outputs) == 1
    tool_call = response_outputs[0]
    assert tool_call.type == "function_call"
    assert tool_call.name == "calc"
    assert json.loads(tool_call.arguments) == {"x": 1}


def test_chat_params_carries_tool_choice_metadata():
    request = _request().model_copy(update={"tool_choice": "required"})

    chat_params = request.build_chat_params()

    assert chat_params.tool_choice == "required"


def test_chat_params_carries_response_format_metadata():
    request = ChatCompletionRequest(
        model="test-model",
        messages=[],
        response_format={"type": "json_object"},
    )

    chat_params = request.build_chat_params()

    assert chat_params.response_format is request.response_format
    assert chat_params.tool_choice is None


def test_chat_params_keeps_template_tool_choice_when_api_auto():
    request = _request().model_copy(
        update={
            "tool_choice": "auto",
            "chat_template_kwargs": {"tool_choice": "required"},
        }
    )

    chat_params = request.build_chat_params()

    assert chat_params.chat_template_kwargs["tool_choice"] == "required"
    assert chat_params.tool_choice == "auto"


def _stream_deltas(
    parser: KimiK3ToolParser, deltas: list[str]
) -> tuple[str | None, list[tuple[str | None, str]]]:
    """Feed deltas through the streaming path and accumulate the result."""
    request = _request()
    previous_text = ""
    messages: list[DeltaMessage] = []
    for i, delta in enumerate(deltas, start=1):
        current_text = previous_text + delta
        message = parser.extract_tool_calls_streaming(
            previous_text=previous_text,
            current_text=current_text,
            delta_text=delta,
            previous_token_ids=[],
            current_token_ids=[i],
            delta_token_ids=[i],
            request=request,
        )
        if message is not None:
            messages.append(message)
        previous_text = current_text
    content = "".join(message.content or "" for message in messages) or None
    calls: list[tuple[str | None, str]] = []
    for message in messages:
        for tool_call in message.tool_calls or []:
            assert tool_call.function is not None
            calls.append((tool_call.function.name, tool_call.function.arguments or ""))
    return content, calls


def _extracted(
    parser: KimiK3ToolParser, output: str
) -> tuple[str | None, list[tuple[str | None, str]]]:
    extracted = parser.extract_tool_calls(output, _request())
    return extracted.content, [
        (tool_call.function.name, tool_call.function.arguments)
        for tool_call in extracted.tool_calls
    ]


# Realistic XTML assistant turns: the message close trailer is generated by
# the model on every turn, and the response open marker is only generated in
# thinking mode (otherwise it stays in the prompt prefix).
_PARITY_OUTPUTS = {
    "prefix_consumed": (
        "Let me check the weather."
        + RESPONSE_CLOSE
        + _tools(_call("get_weather", 1, _arg("city", "string", "Paris")))
        + MESSAGE_CLOSE
    ),
    "response_open": (
        _response("Checking.")
        + _tools(_call("run_query", 1, _arg("opts", "object", '{"a": 1}')))
        + MESSAGE_CLOSE
    ),
    "two_calls": (
        "First."
        + RESPONSE_CLOSE
        + _tools(
            _call("f1", 1, _arg("text", "string", "line1\nline2")),
            _call("f2", 2, _arg("n", "number", "3.14")),
        )
        + MESSAGE_CLOSE
    ),
    "no_tools": "Just chatting, no tools." + RESPONSE_CLOSE + MESSAGE_CLOSE,
}


def test_object_argument_is_json_decoded():
    parser = KimiK3ToolParser(_dummy_tokenizer())

    output = _response("Checking.") + _tools(
        _call("run_query", 1, _arg("opts", "object", '{"a": 1, "b": [true, null]}'))
    )
    _, calls = _extracted(parser, output)

    assert calls == [("run_query", json.dumps({"opts": {"a": 1, "b": [True, None]}}))]


def test_empty_and_missing_arguments():
    parser = KimiK3ToolParser(_dummy_tokenizer())

    output = _tools(
        _call("edge", 1, _arg("s", "string", ""), _arg("empty", "object", "{}")),
        _call("noargs", 2),
    )
    _, calls = _extracted(parser, output)

    assert [name for name, _ in calls] == ["edge", "noargs"]
    assert json.loads(calls[0][1]) == {"s": "", "empty": {}}
    assert json.loads(calls[1][1]) == {}


@pytest.mark.parametrize("name", list(_PARITY_OUTPUTS))
def test_streaming_char_deltas_match_non_streaming(name):
    output = _PARITY_OUTPUTS[name]
    parser = KimiK3ToolParser(_dummy_tokenizer())

    assert _stream_deltas(parser, list(output)) == _extracted(parser, output)


@pytest.mark.parametrize("name", list(_PARITY_OUTPUTS))
def test_truncated_output_parses_identically_in_both_paths(name):
    """Every prefix cut (e.g. max_tokens) must parse identically in both
    paths, and raw control markers must never surface in content."""
    output = _PARITY_OUTPUTS[name]
    for cut in range(len(output) + 1):
        prefix = output[:cut]
        expected = _extracted(KimiK3ToolParser(_dummy_tokenizer()), prefix)
        assert (
            _stream_deltas(KimiK3ToolParser(_dummy_tokenizer()), list(prefix))
            == expected
        ), f"cut at {cut}"
        # "<|" prefixes every XTML delimiter, so this also catches
        # partial fragments (e.g. "<|clos") a full-marker check misses.
        assert "<|" not in (expected[0] or ""), f"marker leak at cut {cut}"


@pytest.mark.parametrize("name", list(_PARITY_OUTPUTS))
def test_arbitrary_delta_split_parses_identically(name):
    """Splitting the full output at any delta boundary must not change the
    result."""
    output = _PARITY_OUTPUTS[name]
    expected = _extracted(KimiK3ToolParser(_dummy_tokenizer()), output)
    assert "<|" not in (expected[0] or "")
    for split in range(len(output) + 1):
        assert (
            _stream_deltas(
                KimiK3ToolParser(_dummy_tokenizer()),
                [output[:split], output[split:]],
            )
            == expected
        ), f"split at {split}"
