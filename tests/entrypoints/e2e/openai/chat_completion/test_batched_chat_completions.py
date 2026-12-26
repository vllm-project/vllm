# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import math

import httpx
import pytest

from tests.utils import RemoteOpenAIServer

# any model with a chat template defined in tokenizer_config should work here
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
MAX_BATCH_CONVERSATIONS = 2


@pytest.fixture(scope="module")
def default_server_args():
    return [
        # use half precision for speed and memory savings in CI environment
        "--max-model-len",
        "2048",
        "--max-num-seqs",
        "128",
        "--enable-prompt-tokens-details",
        "--enable-prefix-caching",
        "--block-size",
        "16",
        "--enforce-eager",
        "--enable-scale-out",
    ]


@pytest.fixture(scope="module")
def server(default_server_args):
    env = {"VLLM_MAX_COMPLETION_PROMPTS": str(MAX_BATCH_CONVERSATIONS)}
    with RemoteOpenAIServer(
        MODEL_NAME, default_server_args, env_dict=env
    ) as remote_server:
        yield remote_server


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "endpoint,payload",
    [
        pytest.param(
            "v1/chat/completions",
            {"messages": [{"role": "user", "content": "Hello"}]},
            id="chat",
        ),
        pytest.param(
            "v1/chat/completions/batch",
            {"messages": [[{"role": "user", "content": "Hello"}]]},
            id="batch-chat",
            marks=pytest.mark.skip_rust_frontend(
                "does not serve /v1/chat/completions/batch"
            ),
        ),
        pytest.param("v1/responses", {"input": "Hello"}, id="responses"),
        pytest.param(
            "inference/v1/generate",
            {"token_ids": [1], "sampling_params": {"max_tokens": 1}},
            id="tokens",
        ),
    ],
)
async def test_inference_invalid_model_error_is_bounded(
    server: RemoteOpenAIServer, endpoint: str, payload: dict
) -> None:
    async with httpx.AsyncClient() as http_client:
        response = await http_client.post(
            server.url_for(endpoint),
            json={"model": "x" * 16384, **payload},
            timeout=60,
        )

    assert response.status_code == 404
    assert response.json()["error"] == {
        "message": (
            f"The model `{'x' * 256}...` does not exist. Valid aliases: {MODEL_NAME}."
        ),
        "type": "NotFoundError",
        "param": "model",
        "code": 404,
    }


@pytest.mark.skip_rust_frontend("does not serve /v1/chat/completions/batch")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_name",
    [MODEL_NAME],
)
async def test_batched_chat_completions(
    server: RemoteOpenAIServer, model_name: str
) -> None:
    conversations = [
        [{"role": "user", "content": "Reply with exactly the word: alpha"}],
        [{"role": "user", "content": "Reply with exactly the word: beta"}],
    ]

    async with httpx.AsyncClient() as http_client:
        response = await http_client.post(
            f"{server.url_for('v1/chat/completions/batch')}",
            json={
                "model": model_name,
                "messages": conversations,
            },
            timeout=60,
        )

    assert response.status_code == 200, response.text
    data = response.json()

    choices = data["choices"]
    assert len(choices) == 2

    indices = {choice["index"] for choice in choices}
    assert indices == {0, 1}

    # Each conversation should produce a non-empty text response.
    for choice in choices:
        assert choice["message"]["content"]
        assert "prompt_token_ids" not in choice
        assert "prompt_logprobs" not in choice


@pytest.mark.skip_rust_frontend("does not serve /v1/chat/completions/batch")
@pytest.mark.asyncio
async def test_batched_chat_completions_rejects_too_many_conversations(
    server: RemoteOpenAIServer,
) -> None:
    conversation = [{"role": "user", "content": "Hello"}]

    async with httpx.AsyncClient() as http_client:
        response = await http_client.post(
            server.url_for("v1/chat/completions/batch"),
            json={
                "model": MODEL_NAME,
                "messages": [conversation] * (MAX_BATCH_CONVERSATIONS + 1),
                "max_tokens": 1,
            },
            timeout=60,
        )

    assert response.status_code == 400, response.text
    error = response.json()["error"]
    assert error["param"] == "body.messages"
    assert f"at most {MAX_BATCH_CONVERSATIONS} items" in error["message"]


@pytest.mark.skip_rust_frontend("does not serve /v1/chat/completions/batch")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_name",
    [MODEL_NAME],
)
async def test_batched_chat_completions_with_json_schema(
    server: RemoteOpenAIServer, model_name: str
) -> None:
    schema = {
        "type": "object",
        "properties": {
            "answer": {"type": "string", "enum": ["yes", "no"]},
        },
        "required": ["answer"],
    }
    conversations = [
        [{"role": "user", "content": "Is the sky blue? Answer in JSON."}],
        [{"role": "user", "content": "Is fire cold? Answer in JSON."}],
    ]

    async with httpx.AsyncClient() as http_client:
        response = await http_client.post(
            f"{server.url_for('v1/chat/completions/batch')}",
            json={
                "model": model_name,
                "messages": conversations,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "answer", "schema": schema, "strict": True},
                },
            },
            timeout=60,
        )

    assert response.status_code == 200, response.text
    data = response.json()

    choices = data["choices"]
    assert len(choices) == 2

    for choice in choices:
        parsed = json.loads(choice["message"]["content"])
        assert "answer" in parsed
        assert parsed["answer"] in ("yes", "no")


@pytest.mark.skip_rust_frontend("does not serve /v1/chat/completions/batch")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_name",
    [MODEL_NAME],
)
async def test_batched_chat_completions_logprobs_not_token_id_placeholders(
    server: RemoteOpenAIServer, model_name: str
) -> None:
    # Regression test: requesting `return_token_ids` alongside logprobs must not
    # corrupt the logprob `token` fields into "token_id:{id}" placeholders. That
    # placeholder rendering is controlled by `return_tokens_as_token_ids`, which
    # this request leaves unset.
    conversations = [
        [{"role": "user", "content": "Reply with exactly the word: alpha"}],
    ]

    async with httpx.AsyncClient() as http_client:
        response = await http_client.post(
            f"{server.url_for('v1/chat/completions/batch')}",
            json={
                "model": model_name,
                "messages": conversations,
                "logprobs": True,
                "top_logprobs": 1,
                "return_token_ids": True,
            },
            timeout=60,
        )

    assert response.status_code == 200, response.text
    data = response.json()

    choice = data["choices"][0]
    assert choice["prompt_token_ids"] == data["prompt_token_ids"]
    assert choice["prompt_token_ids"]
    assert "prompt_logprobs" not in choice
    content = choice["logprobs"]["content"]
    assert content
    for entry in content:
        assert not entry["token"].startswith("token_id:")
        for top in entry["top_logprobs"]:
            assert not top["token"].startswith("token_id:")


@pytest.mark.skip_rust_frontend("does not serve /v1/chat/completions/batch")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_name",
    [MODEL_NAME],
)
async def test_batched_chat_completions_return_tokens_as_token_ids(
    server: RemoteOpenAIServer, model_name: str
) -> None:
    # Complementary check: when `return_tokens_as_token_ids` is explicitly set,
    # the logprob tokens *should* be rendered as "token_id:{id}" placeholders,
    # proving the new field is actually wired through.
    conversations = [
        [{"role": "user", "content": "Reply with exactly the word: alpha"}],
    ]

    async with httpx.AsyncClient() as http_client:
        response = await http_client.post(
            f"{server.url_for('v1/chat/completions/batch')}",
            json={
                "model": model_name,
                "messages": conversations,
                "logprobs": True,
                "top_logprobs": 1,
                "return_tokens_as_token_ids": True,
            },
            timeout=60,
        )

    assert response.status_code == 200, response.text
    data = response.json()

    content = data["choices"][0]["logprobs"]["content"]
    assert content
    assert all(entry["token"].startswith("token_id:") for entry in content)


@pytest.mark.skip_rust_frontend("does not serve /v1/chat/completions/batch")
@pytest.mark.asyncio
async def test_batched_chat_completions_logprob_token_ids(
    server: RemoteOpenAIServer,
) -> None:
    conversations = [[{"role": "user", "content": "Hello"}]]

    async with httpx.AsyncClient() as http_client:
        response = await http_client.post(
            f"{server.url_for('v1/chat/completions/batch')}",
            json={
                "model": MODEL_NAME,
                "messages": conversations,
                "max_tokens": 1,
                "temperature": 0,
                "logprobs": True,
                "top_logprobs": 5,
                "logprob_token_ids": [100, 1000, 5000],
                "return_tokens_as_token_ids": True,
            },
            timeout=60,
        )

    assert response.status_code == 200, response.text
    content = response.json()["choices"][0]["logprobs"]["content"]
    assert content
    sampled_token = content[0]["token"]
    assert {entry["token"] for entry in content[0]["top_logprobs"]} == {
        "token_id:100",
        "token_id:1000",
        "token_id:5000",
        sampled_token,
    }


@pytest.mark.skip_rust_frontend("does not serve /v1/chat/completions/batch")
@pytest.mark.asyncio
async def test_batched_chat_completions_prompt_metadata(
    server: RemoteOpenAIServer,
) -> None:
    """Match each choice to its own rendered prompt, including logprob positions."""
    conversations = [
        [{"role": "user", "content": "Hello"}],
        [{"role": "user", "content": "How many days are in a week?"}],
    ]
    body = {
        "model": MODEL_NAME,
        "max_completion_tokens": 1,
        "temperature": 0,
        "return_token_ids": True,
        "prompt_logprobs": 1,
    }
    async with httpx.AsyncClient(timeout=60) as client:
        prompts = []
        for messages in conversations:
            response = await client.post(
                server.url_for("v1/chat/completions"),
                json={**body, "messages": messages},
            )
            assert response.status_code == 200, response.text
            single = response.json()
            assert "prompt_token_ids" not in single["choices"][0]
            assert "prompt_logprobs" not in single["choices"][0]
            assert len(single["prompt_token_ids"]) > 1
            prompts.append(single["prompt_token_ids"])

        response = await client.post(
            server.url_for("v1/chat/completions/batch"),
            json={**body, "messages": conversations},
        )

    assert response.status_code == 200, response.text
    data = response.json()
    assert data["prompt_token_ids"] is None
    assert data["prompt_logprobs"] is None
    assert [c["index"] for c in data["choices"]] == [0, 1]
    assert data["usage"]["prompt_tokens"] == sum(map(len, prompts))
    assert data["usage"]["completion_tokens"] == len(prompts)
    for choice, ids in zip(data["choices"], prompts, strict=True):
        assert choice["prompt_token_ids"] == ids
        assert len(choice["token_ids"]) == 1
        logprobs = choice["prompt_logprobs"]
        assert logprobs[0] is None
        for token_id, candidates in zip(ids[1:], logprobs[1:], strict=True):
            score = candidates[str(token_id)]["logprob"]
            assert type(score) in (int, float)
            assert math.isfinite(score) and score <= 0
            assert any(item["rank"] == 1 for item in candidates.values())


@pytest.mark.skip_rust_frontend("does not serve /v1/chat/completions/batch")
@pytest.mark.asyncio
async def test_singleton_batch_prompt_logprobs_without_ids(
    server: RemoteOpenAIServer,
) -> None:
    """With k=0, return only the actual token's score even when IDs are off."""
    async with httpx.AsyncClient(timeout=60) as client:
        response = await client.post(
            server.url_for("v1/chat/completions/batch"),
            json={
                "model": MODEL_NAME,
                "messages": [[{"role": "user", "content": "Hello"}]],
                "temperature": 0,
                "max_completion_tokens": 1,
                "prompt_logprobs": 0,
            },
        )
    assert response.status_code == 200, response.text
    data = response.json()
    (choice,) = data["choices"]
    assert "prompt_token_ids" not in choice
    assert data["prompt_token_ids"] is None
    scores = choice["prompt_logprobs"]
    assert scores == data["prompt_logprobs"]
    assert len(scores) == data["usage"]["prompt_tokens"] > 1
    assert scores[0] is None
    assert all(len(row) == 1 for row in scores[1:])


@pytest.mark.skip_rust_frontend("does not serve /v1/chat/completions/batch")
@pytest.mark.asyncio
async def test_batched_chat_completions_prompt_tokens_details(
    server: RemoteOpenAIServer,
) -> None:
    """Batch cache counts include both conversations."""
    conversation = [{"role": "user", "content": "Repeat the word alpha. " * 20}]
    body = {"model": MODEL_NAME, "max_tokens": 1, "temperature": 0}
    usages = []

    async with httpx.AsyncClient() as http_client:
        # Warm the prefix, measure one conversation, then measure a batch of two.
        for endpoint, messages in (
            ("v1/chat/completions", conversation),
            ("v1/chat/completions", conversation),
            ("v1/chat/completions/batch", [conversation] * 2),
        ):
            response = await http_client.post(
                server.url_for(endpoint),
                json={**body, "messages": messages},
                timeout=60,
            )
            assert response.status_code == 200, response.text
            usages.append(response.json()["usage"])

    single_details = usages[1]["prompt_tokens_details"]
    batch_details = usages[2]["prompt_tokens_details"]
    assert single_details is not None
    assert single_details["cached_tokens"] > 0
    assert batch_details is not None
    for field in ("cached_tokens", "created_cache_tokens"):
        assert batch_details[field] == 2 * single_details[field]
