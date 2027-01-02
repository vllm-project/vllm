# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise completion-stream success accounting over a real HTTP connection."""

import asyncio
import json

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from vllm.benchmarks.lib.endpoint_request_func import (
    ASYNC_REQUEST_FUNCS,
    RequestFuncInput,
    RequestFuncOutput,
)

pytestmark = pytest.mark.skip_global_cleanup

DONE = b"data: [DONE]\n\n"


def _sse(payload: dict) -> bytes:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode()


def _choice(backend: str, **kwargs) -> bytes:
    content: dict = {"delta": {"content": "Hello 世界"}}
    if backend == "openai":
        content = {"text": "Hello 世界"}
    return _sse({"choices": [{"index": 0, **content, **kwargs}]})


async def _request(
    backend: str, stream: bytes, *, close_early: bool = False
) -> RequestFuncOutput:
    async def handler(request: web.Request) -> web.StreamResponse:
        payload = await request.json()
        assert payload["stream"] is True
        assert payload["stream_options"]["include_usage"] is True
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        # Split both UTF-8 characters and the terminal marker across writes.
        for offset in range(0, len(stream), 3):
            await response.write(stream[offset : offset + 3])
        if close_early:
            assert request.transport is not None
            request.transport.close()
            return response
        await response.write_eof()
        return response

    endpoint = "/v1/completions" if backend == "openai" else "/v1/chat/completions"
    app = web.Application()
    app.router.add_post(endpoint, handler)
    # Consume the partial body before the premature EOF reaches the client.
    async with (
        TestServer(app) as server,
        aiohttp.ClientSession(read_bufsize=1 if close_early else 2**16) as session,
    ):
        return await ASYNC_REQUEST_FUNCS[backend](
            RequestFuncInput(
                prompt="Say hello",
                api_url=str(server.make_url(endpoint)),
                prompt_len=2,
                output_len=4,
                model="test-model",
            ),
            session,
        )


@pytest.mark.parametrize("backend", ["openai", "openai-chat"])
@pytest.mark.parametrize("finish_reason", [None, "stop", "length"])
def test_eof_without_done_is_not_a_success(backend: str, finish_reason: str | None):
    """A proxy can close HTTP 200 cleanly after a token or even final usage."""
    stream = _choice(backend)
    if finish_reason:
        stream += _sse({"choices": [{"index": 0, "finish_reason": finish_reason}]})
        stream += _sse({"choices": [], "usage": {"completion_tokens": 4}})
    output = asyncio.run(_request(backend, stream))
    assert not output.success
    assert "[DONE]" in output.error
    assert output.generated_text == "Hello 世界"


@pytest.mark.parametrize("backend", ["openai", "openai-chat"])
def test_payload_error_preserves_partial_output(backend: str):
    """A failed chunked body keeps output received before the transport closes."""
    output = asyncio.run(_request(backend, _choice(backend), close_early=True))
    assert not output.success
    assert "ClientPayloadError" in output.error
    assert output.generated_text == "Hello 世界"


@pytest.mark.parametrize("backend", ["openai", "openai-chat"])
def test_payload_error_preserves_stream_error(backend: str):
    error = {"message": "generation failed", "type": "server_error"}
    stream = _choice(backend) + _sse({"error": error})
    output = asyncio.run(_request(backend, stream, close_early=True))
    assert not output.success
    assert output.generated_text == "Hello 世界"
    assert json.loads(output.error) == error


@pytest.mark.parametrize("backend", ["openai", "openai-chat"])
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize(
    "has_output", [False, True], ids=["before-output", "after-output"]
)
def test_stream_error_is_not_a_success(backend: str, nested: bool, has_output: bool):
    error = {"object": "error", "message": "generation failed", "type": "server_error"}
    stream = (
        (_choice(backend) if has_output else b"")
        + _sse({"error": error} if nested else error)
        + DONE
    )
    output = asyncio.run(_request(backend, stream))
    assert not output.success
    assert "generation failed" in output.error
    assert output.generated_text == ("Hello 世界" if has_output else "")


@pytest.mark.parametrize(
    ("backend", "finish_reason"),
    [
        ("openai", "abort"),
        ("openai-chat", "abort"),
        ("openai-chat", "server_interrupted"),
    ],
)
@pytest.mark.parametrize("combined_terminal", [False, True])
def test_server_abort_is_not_a_success(
    backend: str, finish_reason: str, combined_terminal: bool
):
    stream = _choice(
        backend, finish_reason=finish_reason if combined_terminal else None
    )
    if not combined_terminal:
        stream += _sse({"choices": [{"index": 0, "finish_reason": finish_reason}]})
    output = asyncio.run(_request(backend, stream + DONE))
    assert not output.success
    assert "abort" in output.error.lower()
    assert output.generated_text == "Hello 世界"


@pytest.mark.parametrize("backend", ["openai", "openai-chat"])
def test_server_abort_in_secondary_choice_is_not_a_success(backend: str):
    choice0_payload: dict[str, object] = (
        {"text": ""} if backend == "openai" else {"delta": {}}
    )
    stream = _choice(backend) + _sse(
        {
            "choices": [
                {"index": 0, **choice0_payload, "finish_reason": "stop"},
                {"index": 1, "finish_reason": "abort"},
            ]
        }
    )
    output = asyncio.run(_request(backend, stream + DONE))
    assert not output.success
    assert "abort" in output.error.lower()
    assert output.generated_text == "Hello 世界"


@pytest.mark.parametrize("backend", ["openai", "openai-chat"])
def test_server_abort_preserves_stream_error(backend: str):
    stream = (
        _choice(backend)
        + _sse({"error": {"message": "generation failed", "type": "server_error"}})
        + _sse({"choices": [{"index": 0, "finish_reason": "abort"}]})
        + DONE
    )
    output = asyncio.run(_request(backend, stream))
    assert not output.success
    assert "generation failed" in output.error
    assert output.generated_text == "Hello 世界"


@pytest.mark.parametrize("backend", ["openai", "openai-chat"])
def test_complete_empty_rendered_token_is_a_success(backend: str):
    choice = {"text": ""} if backend == "openai" else {"delta": {"content": ""}}
    stream = (
        _sse({"choices": [{"index": 0, **choice, "finish_reason": "stop"}]})
        + _sse({"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 1}})
        + DONE
    )
    output = asyncio.run(_request(backend, stream))
    assert output.success, output.error
    assert output.generated_text == ""
    assert output.output_tokens == 1
    assert output.ttft > 0


@pytest.mark.parametrize("backend", ["openai", "openai-chat"])
@pytest.mark.parametrize("finish_reason", ["stop", "length"])
def test_complete_stream_preserves_usage(backend: str, finish_reason: str):
    stream = _choice(backend, finish_reason=finish_reason)
    stream += (
        _sse({"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 4}})
        + DONE
    )
    output = asyncio.run(_request(backend, stream))
    assert output.success, output.error
    assert output.generated_text == "Hello 世界"
    assert output.prompt_len == 7
    assert output.output_tokens == 4
    assert output.ttft > 0
    assert output.latency == output.ttft
    assert output.itl == []


@pytest.mark.parametrize("backend", ["openai", "openai-chat"])
def test_done_without_output_still_fails(backend: str):
    output = asyncio.run(_request(backend, DONE))
    assert not output.success
    assert "TTFT" in output.error


@pytest.mark.parametrize(
    "output_field", ["tool_calls", "reasoning", "reasoning_content"]
)
@pytest.mark.parametrize("complete", [False, True], ids=["truncated", "complete"])
def test_non_text_chat_output_requires_done(output_field: str, complete: bool):
    delta: dict[str, object] = {
        "tool_calls": [
            {
                "index": 0,
                "id": "call_test",
                "type": "function",
                "function": {"name": "weather", "arguments": "{}"},
            }
        ]
    }
    if output_field != "tool_calls":
        delta = {output_field: "thinking"}
    finish_reason = "tool_calls" if output_field == "tool_calls" else "length"
    stream = _sse(
        {
            "choices": [
                {
                    "index": 0,
                    "delta": delta,
                    "finish_reason": finish_reason,
                }
            ]
        }
    ) + (DONE if complete else b"")
    output = asyncio.run(_request("openai-chat", stream))
    assert output.success is complete, output.error
    if not complete:
        assert "[DONE]" in output.error
    assert output.generated_text == ""
    assert output.ttft > 0


def test_chat_logprob_token_is_not_a_stream_terminator():
    alt = {"token": "[DONE]", "logprob": -2.0}
    item = {"token": "Hi", "logprob": -0.1, "top_logprobs": [alt]}
    choice = dict(index=0, delta={"content": "Hi"}, finish_reason="stop")
    stream = _sse({"choices": [dict(choice, logprobs={"content": [item]})]})
    result = asyncio.run(_request("openai-chat", stream))
    assert not result.success and "[DONE]" in result.error
    assert result.generated_text == "Hi"
    complete = asyncio.run(_request("openai-chat", stream + DONE))
    assert complete.success, complete.error
