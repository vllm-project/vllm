# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

import anthropic
import pytest
import pytest_asyncio
import requests

from tests.utils import RemoteOpenAIServer

MODEL_NAME = "Qwen/Qwen3-0.6B"


@pytest.fixture(scope="module")
def server():
    args = [
        "--max-model-len",
        "2048",
        "--enforce-eager",
        "--enable-prompt-tokens-details",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "hermes",
        "--served-model-name",
        "claude-3-7-sonnet-latest",
    ]

    with RemoteOpenAIServer(MODEL_NAME, args) as remote_server:
        yield remote_server


@pytest_asyncio.fixture
async def client(server):
    async with server.get_async_client_anthropic() as async_client:
        yield async_client


@pytest.mark.asyncio
async def test_simple_messages(client: anthropic.AsyncAnthropic):
    resp = await client.messages.create(
        model="claude-3-7-sonnet-latest",
        max_tokens=1024,
        messages=[{"role": "user", "content": "how are you!"}],
    )
    assert resp.stop_reason == "end_turn"
    assert resp.role == "assistant"

    print(f"Anthropic response: {resp.model_dump_json()}")


@pytest.mark.asyncio
async def test_system_message(client: anthropic.AsyncAnthropic):
    resp = await client.messages.create(
        model="claude-3-7-sonnet-latest",
        max_tokens=1024,
        system="you are a helpful assistant",
        messages=[{"role": "user", "content": "how are you!"}],
    )
    assert resp.stop_reason == "end_turn"
    assert resp.role == "assistant"

    print(f"Anthropic response: {resp.model_dump_json()}")


@pytest.mark.asyncio
async def test_anthropic_streaming(client: anthropic.AsyncAnthropic):
    resp = await client.messages.create(
        model="claude-3-7-sonnet-latest",
        max_tokens=1024,
        messages=[{"role": "user", "content": "how are you!"}],
        stream=True,
    )

    first_chunk = None
    chunk_count = 0
    async for chunk in resp:
        chunk_count += 1
        if first_chunk is None and chunk.type == "message_start":
            first_chunk = chunk
        print(chunk.model_dump_json())

    assert chunk_count > 0
    assert first_chunk is not None, "message_start chunk was never observed"
    assert first_chunk.message is not None, "first chunk should include message"
    assert first_chunk.message.usage is not None, (
        "first chunk should include usage stats"
    )
    usage = first_chunk.message.usage
    assert usage.output_tokens == 0
    assert (
        usage.input_tokens
        + (usage.cache_read_input_tokens or 0)
        + (usage.cache_creation_input_tokens or 0)
    ) > 5


@pytest.mark.asyncio
async def test_anthropic_tool_call(client: anthropic.AsyncAnthropic):
    resp = await client.messages.create(
        model="claude-3-7-sonnet-latest",
        max_tokens=1024,
        messages=[
            {"role": "user", "content": "What's the weather like in New York today?"}
        ],
        tools=[
            {
                "name": "get_current_weather",
                "description": "Useful for querying the weather in a specified city.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "location": {
                            "type": "string",
                            "description": "City or region, for example: "
                            "New York, London, Tokyo, etc.",
                        }
                    },
                    "required": ["location"],
                },
            }
        ],
        stream=False,
    )
    assert resp.stop_reason == "tool_use"
    assert resp.role == "assistant"

    print(f"Anthropic response: {resp.model_dump_json()}")


@pytest.mark.asyncio
async def test_anthropic_tool_call_streaming(client: anthropic.AsyncAnthropic):
    resp = await client.messages.create(
        model="claude-3-7-sonnet-latest",
        max_tokens=1024,
        messages=[
            {
                "role": "user",
                "content": "What's the weather like in New York today?",
            }
        ],
        tools=[
            {
                "name": "get_current_weather",
                "description": "Useful for querying the weather in a specified city.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "location": {
                            "type": "string",
                            "description": "City or region, for example: "
                            "New York, London, Tokyo, etc.",
                        }
                    },
                    "required": ["location"],
                },
            }
        ],
        stream=True,
    )

    async for chunk in resp:
        print(chunk.model_dump_json())


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_anthropic_structured_output(
    client: anthropic.AsyncAnthropic, streaming: bool
):
    request = dict(
        model="claude-3-7-sonnet-latest",
        max_tokens=1024,
        messages=[{"role": "user", "content": "Say hello in plain text."}],
        extra_body={"temperature": 0.0},
        output_config={
            "format": {
                "type": "json_schema",
                "schema": {
                    "type": "object",
                    "properties": {"answer": {"const": 42}},
                    "required": ["answer"],
                    "additionalProperties": False,
                },
            }
        },
    )
    if streaming:
        async with client.messages.stream(**request) as stream:
            response = await stream.get_final_message()
    else:
        response = await client.messages.create(**request)
    text = "".join(block.text for block in response.content if block.type == "text")
    assert json.loads(text) == {"answer": 42}


@pytest.mark.asyncio
async def test_anthropic_streaming_cache_usage(client: anthropic.AsyncAnthropic):
    async def get_stream_usage(resp):
        start_usage = None
        usage = None
        async for chunk in resp:
            if (
                chunk.type == "message_start"
                and chunk.message is not None
                and chunk.message.usage is not None
            ):
                start_usage = chunk.message.usage
            elif chunk.type == "message_delta" and chunk.usage is not None:
                usage = chunk.usage

        assert usage is not None
        assert usage.input_tokens >= 0
        assert usage.output_tokens >= 0
        cache_created = usage.cache_creation_input_tokens
        cache_read = usage.cache_read_input_tokens
        assert cache_read is not None
        assert cache_created is not None
        assert cache_created >= 0
        assert cache_read >= 0
        assert start_usage is not None
        assert start_usage.input_tokens == usage.input_tokens
        assert start_usage.cache_read_input_tokens == cache_read
        assert start_usage.cache_creation_input_tokens == cache_created
        return usage

    request = dict(
        model="claude-3-7-sonnet-latest",
        max_tokens=1,
        extra_body={"temperature": 0.0},
        messages=[
            {
                "role": "user",
                "content": "Cache coverage sentinel. " * 256
                + "Answer with exactly one word: ok.",
            }
        ],
        stream=True,
    )

    cold_usage = await get_stream_usage(await client.messages.create(**request))
    assert cold_usage.cache_read_input_tokens == 0
    assert cold_usage.cache_creation_input_tokens is not None
    assert cold_usage.cache_creation_input_tokens > 0

    warm_usage = await get_stream_usage(await client.messages.create(**request))
    assert warm_usage.cache_read_input_tokens is not None
    assert warm_usage.cache_read_input_tokens > 0


@pytest.mark.asyncio
async def test_anthropic_server_tool_is_rejected(client: anthropic.AsyncAnthropic):
    with pytest.raises(anthropic.BadRequestError) as exc_info:
        await client.messages.create(
            model="claude-3-7-sonnet-latest",
            max_tokens=16,
            messages=[{"role": "user", "content": "What's new in vLLM?"}],
            tools=[
                {"type": "web_search_20250305", "name": "web_search", "max_uses": 8}
            ],
        )

    assert exc_info.value.status_code == 400
    error = exc_info.value.body["error"]
    assert error["type"] in {"Bad Request", "invalid_request_error"}
    message = error["message"]
    assert (
        "'web_search_20250305' is not supported" in message
        or "only client tools are supported" in message.lower()
    )
    assert "Field required" not in message


@pytest.mark.asyncio
async def test_min_tokens_delays_stop_sequence(client: anthropic.AsyncAnthropic):
    kwargs = dict(
        model="claude-3-7-sonnet-latest",
        max_tokens=64,
        stop_sequences=["\n"],
        messages=[{"role": "user", "content": "Write two short lines of poetry."}],
    )
    baseline = await client.messages.create(**kwargs, extra_body={"temperature": 0.0})
    assert baseline.stop_reason == "stop_sequence"
    assert baseline.usage.output_tokens < 16

    resp = await client.messages.create(
        **kwargs, extra_body={"temperature": 0.0, "min_tokens": 16}
    )
    assert resp.usage.output_tokens >= 16


@pytest.mark.asyncio
async def test_count_tokens_over_max_model_len(
    server: RemoteOpenAIServer, client: anthropic.AsyncAnthropic
):
    """Clients count tokens to learn whether a prompt fits, so a prompt longer
    than max_model_len is counted like /tokenize does, not rejected."""
    messages = [{"role": "user", "content": "word " * 3000}]
    response = requests.post(
        server.url_for("tokenize"),
        json={"model": "claude-3-7-sonnet-latest", "messages": messages},
    )
    response.raise_for_status()
    tokenized = response.json()
    assert tokenized["count"] > tokenized["max_model_len"]

    count = await client.messages.count_tokens(
        model="claude-3-7-sonnet-latest", messages=messages
    )
    assert count.input_tokens == tokenized["count"]

    with pytest.raises(anthropic.BadRequestError):
        await client.messages.create(
            model="claude-3-7-sonnet-latest", max_tokens=16, messages=messages
        )
