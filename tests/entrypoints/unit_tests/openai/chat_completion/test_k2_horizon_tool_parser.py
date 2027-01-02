# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""OpenAIServingChat regressions for K2 Horizon tool-call markup."""

import json
from collections.abc import AsyncIterator
from unittest.mock import MagicMock

import pytest

from tests.entrypoints.unit_tests.openai.chat_completion.test_serving_chat import (
    _build_minimal_metrics_serving_chat,
)
from tests.entrypoints.unit_tests.openai.utils import accumulate_streaming_response
from vllm.entrypoints.generate.base.protocol import RequestResponseMetadata
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
    ChatCompletionResponse,
)
from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat
from vllm.outputs import CompletionOutput, RequestOutput
from vllm.parser.parser_manager import ParserManager

pytestmark = pytest.mark.skip_global_cleanup

WRITE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "text": {"type": "string"},
                },
            },
        },
    },
]

LITERAL_TEXT = 'say "hi" </ifm|tool_call> and </ifm|tool_calls>'
MISSING_ARG_VALUE_OUTPUT = (
    "<ifm|tool_calls>\n"
    "<ifm|tool_call>write_file\n"
    "<ifm|arg_key>path</ifm|arg_key>\n"
    "<ifm|arg_value>a</ifm|arg_value>\n"
    "<ifm|arg_key>text</ifm|arg_key>\n"
    "<ifm|arg_value>one\n"
    "</ifm|tool_call>\n"
    "<ifm|tool_call>run\n"
    "<ifm|arg_key>command</ifm|arg_key>\n"
    "<ifm|arg_value>ls</ifm|arg_value>\n"
    "</ifm|tool_call>"
    "</ifm|tool_calls>"
)


def _xml_write_call(path: str, text: str) -> str:
    return (
        "<ifm|tool_call>write_file"
        "<ifm|arg_key>path</ifm|arg_key>"
        f"<ifm|arg_value>{path}</ifm|arg_value>"
        "<ifm|arg_key>text</ifm|arg_key>"
        f"<ifm|arg_value>{text}</ifm|arg_value>"
        "</ifm|tool_call>"
    )


def _json_write_call(path: str, text: str) -> str:
    payload = json.dumps(
        {"name": "write_file", "arguments": {"path": path, "text": text}}
    )
    return f"<ifm|tool_call>{payload}</ifm|tool_call>"


def _group(call: str, prefix: str = "") -> str:
    return f"{prefix}<ifm|tool_calls>{call}</ifm|tool_calls>"


def _request(tool_format: str | None = None) -> ChatCompletionRequest:
    chat_template_kwargs = (
        {"tool_call_format": tool_format} if tool_format is not None else None
    )
    return ChatCompletionRequest(
        model="k2-horizon",
        messages=[{"role": "user", "content": "test"}],
        tools=WRITE_TOOLS,
        tool_choice="auto",
        chat_template_kwargs=chat_template_kwargs,
        stream=False,
    )


def _chunk(text: str, token_ids: list[int], finish_reason: str | None) -> RequestOutput:
    return RequestOutput(
        request_id="test-req",
        prompt="test",
        prompt_token_ids=[1, 2, 3],
        prompt_logprobs=None,
        outputs=[
            CompletionOutput(
                index=0,
                text=text,
                token_ids=token_ids,
                cumulative_logprob=0.0,
                logprobs=None,
                finish_reason=finish_reason,
            )
        ],
        finished=finish_reason is not None,
    )


async def _engine_outputs(text: str, *, stream: bool) -> AsyncIterator[RequestOutput]:
    if not stream:
        yield _chunk(text, [1], "stop")
        return
    for char in text:
        yield _chunk(char, [1], None)
    yield _chunk("", [], "stop")


@pytest.fixture
def serving_chat() -> OpenAIServingChat:
    serving = _build_minimal_metrics_serving_chat(enable_per_request_metrics=False)
    serving.online_renderer.enable_auto_tools = True
    serving.online_renderer.parser = ParserManager.get_parser(
        tool_parser_name="k2_horizon",
        enable_auto_tools=True,
    )
    return serving


async def _complete(
    serving: OpenAIServingChat,
    request: ChatCompletionRequest,
    text: str,
    *,
    stream: bool,
) -> ChatCompletionResponse:
    parser, chat_params = serving.online_renderer.prepare_parser(request)
    assert parser is not None
    request.stream = stream
    tokenizer = MagicMock()
    metadata = RequestResponseMetadata(request_id="test-req")
    if stream:
        return await accumulate_streaming_response(
            serving.chat_completion_stream_generator(
                request=request,
                result_generator=_engine_outputs(text, stream=True),
                request_id="test-req",
                model_name="k2-horizon",
                conversation=[],
                tokenizer=tokenizer,
                request_metadata=metadata,
                parser=parser,
                chat_params=chat_params,
            )
        )
    response = await serving.chat_completion_full_generator(
        request=request,
        result_generator=_engine_outputs(text, stream=False),
        request_id="test-req",
        model_name="k2-horizon",
        conversation=[],
        tokenizer=tokenizer,
        request_metadata=metadata,
        parser=parser,
        chat_params=chat_params,
    )
    assert isinstance(response, ChatCompletionResponse)
    return response


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("tool_format", [None, "json"])
async def test_serving_literal_closing_tags_in_tool_arguments(
    serving_chat: OpenAIServingChat, stream: bool, tool_format: str | None
):
    request = _request(tool_format)
    call = (
        _json_write_call("notes.txt", LITERAL_TEXT)
        if tool_format == "json"
        else _xml_write_call("notes.txt", LITERAL_TEXT)
    )
    output = _group(call, prefix="Saving. ")

    response = await _complete(serving_chat, request, output, stream=stream)

    choice = response.choices[0]
    assert choice.message.content == "Saving. "
    assert choice.message.tool_calls is not None
    assert len(choice.message.tool_calls) == 1
    tool_call = choice.message.tool_calls[0]
    assert tool_call.function.name == "write_file"
    assert json.loads(tool_call.function.arguments) == {
        "path": "notes.txt",
        "text": LITERAL_TEXT,
    }
    assert choice.finish_reason == "tool_calls"


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_serving_missing_arg_value_close_is_content(
    serving_chat: OpenAIServingChat, stream: bool
):
    request = _request()
    response = await _complete(
        serving_chat, request, MISSING_ARG_VALUE_OUTPUT, stream=stream
    )

    choice = response.choices[0]
    assert not choice.message.tool_calls
    assert choice.message.content == MISSING_ARG_VALUE_OUTPUT
    assert choice.finish_reason == "stop"
