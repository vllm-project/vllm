# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""E2E tests for `include_reasoning` with non-Harmony reasoning models.

Verifies that reasoning content is included by default and suppressed
when `include_reasoning=False`, for both streaming and non-streaming
Chat Completions, while reasoning tokens remain represented in usage.
"""

import json
from typing import Any

import httpx
import openai
import pytest
import pytest_asyncio

from tests.utils import RemoteOpenAIServer
from vllm.tokenizers import get_tokenizer

MODEL_NAME = "Qwen/Qwen3-0.6B"
MESSAGES = [{"role": "user", "content": "What is 1+1? Be concise."}]


@pytest.fixture(scope="module")
def server(request):
    args = [
        "--reasoning-parser",
        "qwen3",
        "--max-model-len",
        "2048",
        "--enforce-eager",
        "--gpu-memory-utilization",
        "0.4",
        *getattr(request, "param", []),
    ]
    with RemoteOpenAIServer(MODEL_NAME, args) as remote_server:
        yield remote_server


@pytest_asyncio.fixture
async def client(server):
    async with server.get_async_client() as async_client:
        yield async_client


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "server",
    [["--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder"]],
    indirect=True,
    ids=["qwen3_coder"],
)
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("include_stop", [False, True])
async def test_include_stop_token_in_chat_content(
    client: openai.AsyncOpenAI, stream: bool, include_stop: bool
):
    stop_id = get_tokenizer(MODEL_NAME).convert_tokens_to_ids("<think>")
    response = await client.chat.completions.create(
        model=MODEL_NAME,
        messages=MESSAGES,
        temperature=0,
        max_tokens=2,
        stream=stream,
        stream_options={"include_usage": True} if stream else None,
        extra_body={
            "chat_template_kwargs": {"enable_thinking": False},
            "allowed_token_ids": [stop_id],
            "stop_token_ids": [stop_id],
            "include_stop_str_in_output": include_stop,
        },
    )

    if stream:
        chunks = [chunk async for chunk in response]
        choices = [choice for chunk in chunks for choice in chunk.choices]
        content = "".join(choice.delta.content or "" for choice in choices)
        last = choices[-1]
        usage = chunks[-1].usage
    else:
        last = response.choices[0]
        content = last.message.content or ""
        usage = response.usage

    assert last.stop_reason == stop_id
    assert usage.completion_tokens == 1
    assert content == ("<think>" if include_stop else "")


@pytest.mark.asyncio
async def test_include_reasoning_true_non_streaming(client: openai.AsyncOpenAI):
    """Default: reasoning content appears in non-streaming response."""
    response = await client.chat.completions.create(
        model=MODEL_NAME,
        messages=MESSAGES,
        max_tokens=512,
        temperature=0,
        extra_body={"include_reasoning": True},
    )

    msg = response.choices[0].message
    reasoning = getattr(msg, "reasoning", None) or getattr(
        msg, "reasoning_content", None
    )
    assert reasoning, "Expected reasoning content when include_reasoning=True"
    assert msg.content, "Expected content in response"


@pytest.mark.asyncio
async def test_include_reasoning_false_non_streaming(client: openai.AsyncOpenAI):
    """Reasoning content is suppressed when include_reasoning=False."""
    response = await client.chat.completions.create(
        model=MODEL_NAME,
        messages=MESSAGES,
        max_tokens=512,
        temperature=0,
        extra_body={"include_reasoning": False},
    )

    msg = response.choices[0].message
    reasoning = getattr(msg, "reasoning", None) or getattr(
        msg, "reasoning_content", None
    )
    assert not reasoning, (
        f"Expected no reasoning when include_reasoning=False, got: {reasoning}"
    )
    assert msg.content, "Expected content in response even without reasoning"


@pytest.mark.asyncio
async def test_reasoning_tokens_in_usage(client: openai.AsyncOpenAI):
    """Hidden reasoning still contributes to terminal usage details."""
    response = await client.chat.completions.create(
        model=MODEL_NAME,
        messages=MESSAGES,
        max_tokens=64,
        extra_body={"include_reasoning": False},
    )

    assert response.usage is not None
    details = response.usage.completion_tokens_details
    assert details is not None
    assert details.reasoning_tokens > 0


@pytest.mark.asyncio
@pytest.mark.skip_rust_frontend("does not serve /v1/chat/completions/batch")
async def test_batch_reasoning_tokens_in_usage(server: RemoteOpenAIServer):
    """The batch endpoint reports hidden reasoning in usage like single chats."""
    async with httpx.AsyncClient() as http_client:
        response = await http_client.post(
            server.url_for("v1/chat/completions/batch"),
            json={
                "model": MODEL_NAME,
                "messages": [MESSAGES, MESSAGES],
                "max_tokens": 64,
                "temperature": 0,
                "include_reasoning": False,
            },
            timeout=120,
        )

    assert response.status_code == 200, response.text
    usage = response.json()["usage"]
    details = usage["completion_tokens_details"]
    assert details is not None
    assert 0 < details["reasoning_tokens"] <= usage["completion_tokens"]


@pytest.mark.asyncio
async def test_include_reasoning_true_streaming(client: openai.AsyncOpenAI):
    """Default: reasoning deltas appear in streaming response."""
    stream = await client.chat.completions.create(
        model=MODEL_NAME,
        messages=MESSAGES,
        max_tokens=512,
        temperature=0,
        stream=True,
        extra_body={"include_reasoning": True},
    )

    reasoning_parts = []
    content_parts = []
    async for chunk in stream:
        delta = chunk.choices[0].delta if chunk.choices else None
        if delta:
            r = getattr(delta, "reasoning", None) or getattr(
                delta, "reasoning_content", None
            )
            if r:
                reasoning_parts.append(r)
            if delta.content:
                content_parts.append(delta.content)

    reasoning_text = "".join(reasoning_parts)
    content_text = "".join(content_parts)

    assert reasoning_text, "Expected reasoning deltas when include_reasoning=True"
    assert content_text, "Expected content deltas in streaming response"


@pytest.mark.asyncio
async def test_include_reasoning_false_streaming(client: openai.AsyncOpenAI):
    """Reasoning deltas are suppressed in streaming when include_reasoning=False."""
    stream = await client.chat.completions.create(
        model=MODEL_NAME,
        messages=MESSAGES,
        max_tokens=512,
        temperature=0,
        stream=True,
        extra_body={"include_reasoning": False},
    )

    reasoning_parts = []
    content_parts = []
    async for chunk in stream:
        delta = chunk.choices[0].delta if chunk.choices else None
        if delta:
            r = getattr(delta, "reasoning", None) or getattr(
                delta, "reasoning_content", None
            )
            if r:
                reasoning_parts.append(r)
            if delta.content:
                content_parts.append(delta.content)

    reasoning_text = "".join(reasoning_parts)
    content_text = "".join(content_parts)

    assert not reasoning_text, (
        f"Expected no reasoning deltas when include_reasoning=False, "
        f"got: {reasoning_text[:100]}"
    )
    assert content_text, "Expected content deltas even without reasoning"


@pytest.mark.asyncio
async def test_default_includes_reasoning(client: openai.AsyncOpenAI):
    """Without specifying include_reasoning, reasoning appears (default=True)."""
    response = await client.chat.completions.create(
        model=MODEL_NAME,
        messages=MESSAGES,
        max_tokens=200,
    )

    msg = response.choices[0].message
    reasoning = getattr(msg, "reasoning", None) or getattr(
        msg, "reasoning_content", None
    )
    assert reasoning, "Expected reasoning content by default"


STRUCTURED_MESSAGES = [
    {"role": "user", "content": "What is 1+1? Answer with a JSON object."}
]
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "integer"}},
    "required": ["answer"],
}
STRUCTURED_FORMATS: dict[str, dict[str, Any]] = {
    "json_schema": {
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "answer", "schema": ANSWER_SCHEMA},
        }
    },
    "json_object": {"response_format": {"type": "json_object"}},
    "regex": {"structured_outputs": {"regex": r'\{"answer": [0-9]+\}'}},
}


@pytest.mark.asyncio
@pytest.mark.parametrize("fmt", list(STRUCTURED_FORMATS))
async def test_include_reasoning_false_structured_output(
    client: openai.AsyncOpenAI, fmt: str
):
    """Hiding the reasoning doesn't move where structured outputs start: the
    model still reasons first, and the constrained answer is returned in
    `content` rather than being parsed as (hidden) reasoning."""
    response = await client.chat.completions.create(
        model=MODEL_NAME,
        messages=STRUCTURED_MESSAGES,
        max_tokens=1024,
        temperature=0,
        extra_body={"include_reasoning": False, **STRUCTURED_FORMATS[fmt]},
    )

    choice = response.choices[0]
    assert choice.finish_reason == "stop", choice
    msg = choice.message
    assert getattr(msg, "reasoning", None) is None
    assert isinstance(json.loads(msg.content), dict), msg.content
    details = response.usage.completion_tokens_details
    assert details is not None and details.reasoning_tokens > 0


@pytest.mark.asyncio
async def test_include_reasoning_false_structured_output_streaming(
    client: openai.AsyncOpenAI,
):
    """Streaming variant: the JSON answer arrives as content deltas."""
    stream = await client.chat.completions.create(
        model=MODEL_NAME,
        messages=STRUCTURED_MESSAGES,
        max_tokens=1024,
        temperature=0,
        stream=True,
        extra_body={"include_reasoning": False, **STRUCTURED_FORMATS["json_schema"]},
    )

    reasoning_parts = []
    content_parts = []
    async for chunk in stream:
        delta = chunk.choices[0].delta if chunk.choices else None
        if delta:
            if getattr(delta, "reasoning", None):
                reasoning_parts.append(delta.reasoning)
            if delta.content:
                content_parts.append(delta.content)

    assert not reasoning_parts
    assert isinstance(json.loads("".join(content_parts))["answer"], int)
