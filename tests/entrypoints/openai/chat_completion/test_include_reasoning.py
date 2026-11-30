# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""E2E tests for `include_reasoning` with non-Harmony reasoning models.

Verifies that reasoning content is included by default and suppressed
when `include_reasoning=False`, for both streaming and non-streaming
Chat Completions, while reasoning tokens remain represented in usage.
"""

import json

import httpx
import openai
import pytest
import pytest_asyncio

import vllm.envs as envs
from tests.utils import RemoteOpenAIServer

MODEL_NAME = "Qwen/Qwen3-0.6B"
MESSAGES = [{"role": "user", "content": "What is 1+1? Be concise."}]


@pytest.fixture(scope="module")
def server():
    args = [
        "--reasoning-parser",
        "qwen3",
        "--max-model-len",
        "2048",
        "--enforce-eager",
        "--gpu-memory-utilization",
        "0.4",
    ]
    with RemoteOpenAIServer(MODEL_NAME, args) as remote_server:
        yield remote_server


@pytest_asyncio.fixture
async def client(server):
    async with server.get_async_client() as async_client:
        yield async_client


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
@pytest.mark.skipif(
    envs.VLLM_USE_RUST_FRONTEND,
    reason="the Rust frontend does not serve /v1/chat/completions/batch",
)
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


@pytest.fixture(scope="module")
def tool_parser_only_server():
    args = [
        "--tool-call-parser",
        "hermes",
        "--enable-auto-tool-choice",
        "--max-model-len",
        "2048",
        "--enforce-eager",
        "--gpu-memory-utilization",
        "0.4",
    ]
    with RemoteOpenAIServer(MODEL_NAME, args) as remote_server:
        yield remote_server


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_tool_parser_alone_keeps_metadata_with_hidden_reasoning(
    tool_parser_only_server: RemoteOpenAIServer, stream: bool
):
    """Only a reasoning parser can hide reasoning, so with just a tool parser
    `include_reasoning=false` keeps every token ID and logprob."""
    body = {
        "model": MODEL_NAME,
        "messages": MESSAGES,
        "max_tokens": 32,
        "temperature": 0,
        "logprobs": True,
        "return_token_ids": True,
        "include_reasoning": False,
        "chat_template_kwargs": {"enable_thinking": False},
        "stream": stream,
    }
    url = tool_parser_only_server.url_for("v1/chat/completions")
    async with httpx.AsyncClient(timeout=120) as http_client:
        if stream:
            choices = []
            async with http_client.stream("POST", url, json=body) as response:
                assert response.status_code == 200
                async for line in response.aiter_lines():
                    if line.startswith("data: ") and line != "data: [DONE]":
                        choices += json.loads(line[6:])["choices"]
        else:
            response = await http_client.post(url, json=body)
            assert response.status_code == 200, response.text
            choices = response.json()["choices"]

    token_ids = [t for choice in choices for t in choice.get("token_ids") or []]
    logprobs = [
        entry
        for choice in choices
        for entry in (choice.get("logprobs") or {}).get("content") or []
    ]
    assert token_ids
    assert len(logprobs) == len(token_ids)
