# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import NamedTuple

import httpx
import openai  # use the official client for correctness check
import pytest
import pytest_asyncio

from tests.utils import RemoteOpenAIServer
from vllm.config import ModelConfig

# # any model with a chat template should work here
MODEL_NAME = "Qwen/Qwen2-1.5B-Instruct"


def get_vocab_size(model_name):
    config = ModelConfig(
        model=model_name,
        seed=0,
        dtype="float16",
    )
    return config.get_vocab_size()


@pytest.fixture(scope="module")
def server():
    args = [
        # use half precision for speed and memory savings in CI environment
        "--dtype",
        "float16",
        "--enforce-eager",
        "--max-model-len",
        "4080",
        "--max-logprobs",  # test prompt_logprobs equal to -1
        "151936",
    ]

    with RemoteOpenAIServer(MODEL_NAME, args) as remote_server:
        yield remote_server


@pytest_asyncio.fixture
async def client(server):
    async with server.get_async_client() as async_client:
        yield async_client


class TestCase(NamedTuple):
    model_name: str
    echo: bool


@pytest.mark.skip_rust_frontend("does not serve /v1/chat/completions/batch")
@pytest.mark.asyncio
async def test_closed_assistant_keeps_response_role():
    """DeepSeek V4 closes the final assistant even on explicit continuation."""
    model = "vllm/tiny-random-LlamaForCausalLM"
    args = [
        "--tokenizer-mode",
        "deepseek_v4",
        "--response-role",
        "bot",
        "--enable-scale-out",
        "--enforce-eager",
    ]
    prefix = "The answer is "
    messages = [
        {"role": "user", "content": "Count."},
        {"role": "assistant", "content": prefix},
    ]
    request = {
        "model": model,
        "messages": messages,
        "add_generation_prompt": False,
        "continue_final_message": True,
        "echo": True,
        "temperature": 0,
        "max_tokens": 1,
    }
    derender = {
        "chat_request": request,
        "generate_response": {"choices": [{"index": 0, "token_ids": [1234]}]},
    }
    with RemoteOpenAIServer(model, args) as server:
        async with httpx.AsyncClient(base_url=server.url_for(""), timeout=30) as client:
            for suffix, body in [
                ("", request),
                ("/batch", {**request, "messages": [messages]}),
                ("/derender", derender),
            ]:
                response = await client.post(f"/v1/chat/completions{suffix}", json=body)
                assert response.status_code == 200, response.text
                message = response.json()["choices"][0]["message"]
                assert message["role"] == "bot"
                assert not (message["content"] or "").startswith(prefix)


@pytest.mark.skip_rust_frontend("does not support --response-role")
@pytest.mark.asyncio
async def test_stream_echo_with_default_generation_prompt():
    """DeepSeek V4.1 keeps the prefix open when only continuation is requested."""
    model = "vllm/tiny-random-LlamaForCausalLM"
    args = [
        "--tokenizer-mode",
        "deepseek_v41",
        "--response-role",
        "bot",
        "--enforce-eager",
    ]
    prefix = "The answer is "
    with RemoteOpenAIServer(model, args) as server:
        async with server.get_async_client() as client:
            stream = await client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "user", "content": "Count."},
                    {"role": "assistant", "content": prefix},
                ],
                extra_body={"continue_final_message": True, "echo": True},
                temperature=0,
                max_tokens=1,
                stream=True,
            )
            deltas = [chunk.choices[0].delta async for chunk in stream if chunk.choices]
            assert deltas[0].role == "assistant"
            assert "".join(delta.content or "" for delta in deltas).startswith(prefix)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(model_name=MODEL_NAME, echo=True),
        TestCase(model_name=MODEL_NAME, echo=False),
    ],
)
async def test_chat_session_with_echo_and_continue_final_message(
    client: openai.AsyncOpenAI, test_case: TestCase
):
    saying: str = "Here is a common saying about apple. An apple a day, keeps"
    # test echo with continue_final_message parameter
    chat_completion = await client.chat.completions.create(
        model=test_case.model_name,
        messages=[
            {"role": "user", "content": "tell me a common saying"},
            {"role": "assistant", "content": saying},
        ],
        extra_body={
            "echo": test_case.echo,
            "continue_final_message": True,
            "add_generation_prompt": False,
        },
    )
    assert chat_completion.id is not None
    assert len(chat_completion.choices) == 1

    choice = chat_completion.choices[0]
    assert choice.finish_reason == "stop"

    message = choice.message
    if test_case.echo:
        assert message.content is not None and saying in message.content
    else:
        assert message.content is not None and saying not in message.content
    assert message.role == "assistant"


@pytest.mark.asyncio
async def test_prompt_logprobs(client: openai.AsyncOpenAI):
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Beijing is the capital of which country?"},
    ]

    completion = await client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        extra_body={"prompt_logprobs": -1},
    )

    assert completion.prompt_logprobs is not None
    assert len(completion.prompt_logprobs) > 0


@pytest.mark.asyncio
async def test_top_logprobs(client: openai.AsyncOpenAI):
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Beijing is the capital of which country?"},
    ]

    completion = await client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        max_tokens=1,
        extra_body={
            "top_logprobs": -1,
            "logprobs": True,
        },
    )
    assert completion.choices[0].logprobs is not None
    assert completion.choices[0].logprobs.content is not None
    assert len(completion.choices[0].logprobs.content) > 0
    assert len(
        completion.choices[0].logprobs.content[0].top_logprobs
    ) == get_vocab_size(MODEL_NAME)
