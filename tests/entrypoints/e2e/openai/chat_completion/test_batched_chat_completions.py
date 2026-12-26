# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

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


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "batch",
    [
        pytest.param(False, id="chat"),
        pytest.param(
            True,
            id="batch-chat",
            marks=pytest.mark.skip_rust_frontend(
                "does not serve /v1/chat/completions/batch"
            ),
        ),
    ],
)
async def test_chat_message_validation_stops_at_first_invalid_message(
    server: RemoteOpenAIServer, batch: bool
) -> None:
    conversation = [{"role": "user", "content": "Hello"}]
    body = {"model": MODEL_NAME, "max_tokens": 1, "temperature": 0}
    first_invalid: list[None] | list[list[None]]
    more_invalid: list[None] | list[list[None]]
    valid: list[dict[str, str]] | list[list[dict[str, str]]]
    if batch:
        url = server.url_for("v1/chat/completions/batch")
        first_invalid = [[None]]
        more_invalid = [[None, None], [None]]
        valid = [conversation]
        first_location = "body.messages.0.0"
    else:
        url = server.url_for("v1/chat/completions")
        first_invalid = [None]
        more_invalid = [None, None]
        valid = conversation
        first_location = "body.messages.0"

    async with httpx.AsyncClient(timeout=60) as http_client:
        first = await http_client.post(url, json={**body, "messages": first_invalid})
        assert first.status_code == 400, first.text
        expected = first.json()["error"]
        assert expected["param"].startswith(first_location)

        multiple = await http_client.post(url, json={**body, "messages": more_invalid})
        assert multiple.status_code == 400, multiple.text
        assert multiple.json()["error"] == expected

        response = await http_client.post(url, json={**body, "messages": valid})
        assert response.status_code == 200, response.text
        assert len(response.json()["choices"]) == 1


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

    content = data["choices"][0]["logprobs"]["content"]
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
