# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Any

import openai
import pytest
import pytest_asyncio

from tests.utils import RemoteOpenAIServer

pytestmark = pytest.mark.skip_rust_frontend("does not support --response-role")

MODEL_NAME = "vllm/tiny-random-LlamaForCausalLM"
_PREFIX = "The answer is "
_COMMON = {
    "model": MODEL_NAME,
    "messages": [
        {"role": "user", "content": "Count."},
        {"role": "assistant", "content": _PREFIX},
    ],
    "temperature": 0,
    "max_tokens": 1,
}
_CLOSED = {**_COMMON, "echo": True, "add_generation_prompt": False}
_CONTINUE = {"echo": True, "continue_final_message": True}
_TOOL_SEARCH = {
    **_CLOSED,
    "tools": [{"type": "function", "function": {"name": "get_weather"}}],
    "tool_choice": "none",
    "messages": [
        {
            "role": "tool",
            "tool_call_id": "search",
            "content": [{"type": "tool_reference", "name": "get_weather"}],
        },
        {"role": "user", "content": _PREFIX},
    ],
}
_UNLISTED = {**_TOOL_SEARCH, "chat_template_kwargs": {"tools": []}}


@pytest.fixture(scope="module")
def server():
    args = [
        "--tokenizer-mode",
        "deepseek_v41",
        "--response-role",
        "bot",
        "--enable-scale-out",
        "--enforce-eager",
    ]
    with RemoteOpenAIServer(MODEL_NAME, args) as remote_server:
        yield remote_server


@pytest_asyncio.fixture
async def client(server):
    async with server.get_async_client() as async_client:
        yield async_client


def _make_derender_request(chat_request):
    return {
        "chat_request": chat_request,
        "generate_response": {"choices": [{"index": 0, "token_ids": [1234]}]},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "suffix, body, expected_role",
    [
        pytest.param("", _CLOSED, "bot", id="chat-closed"),
        pytest.param(
            "/batch",
            {**_CLOSED, "messages": [_COMMON["messages"]]},
            "bot",
            id="batch-closed",
        ),
        pytest.param(
            "/derender", _make_derender_request(_CLOSED), "bot", id="derender-closed"
        ),
        pytest.param(
            "/derender",
            _make_derender_request(_COMMON | _CONTINUE),
            "assistant",
            id="derender-continuation",
        ),
        pytest.param("", _TOOL_SEARCH, "bot", id="chat-tool-search"),
        pytest.param(
            "/derender",
            _make_derender_request(_TOOL_SEARCH),
            "bot",
            id="derender-tool-search",
        ),
        pytest.param("", _UNLISTED, "user", id="chat-unlisted"),
        pytest.param(
            "/derender",
            _make_derender_request(_UNLISTED),
            "user",
            id="derender-unlisted",
        ),
    ],
)
async def test_chat_role_and_echo_follow_continuation(
    client: openai.AsyncOpenAI, suffix, body, expected_role
):
    """DeepSeek V4.1 reuses the last role only when that message stays open."""
    response = await client.post(
        f"/chat/completions{suffix}",
        body=body,
        cast_to=dict[str, Any],
        options={"timeout": 30},
    )
    message = response["choices"][0]["message"]
    assert message["role"] == expected_role
    echoed = (message["content"] or "").startswith(_PREFIX)
    assert echoed == (expected_role != "bot")


@pytest.mark.asyncio
async def test_stream_continuation_echoes_assistant_prefix(client: openai.AsyncOpenAI):
    stream = await client.chat.completions.create(
        **_COMMON, extra_body=_CONTINUE, stream=True
    )
    deltas = [chunk.choices[0].delta async for chunk in stream if chunk.choices]
    assert deltas[0].role == "assistant"
    assert "".join(delta.content or "" for delta in deltas).startswith(_PREFIX)
