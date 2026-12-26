# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for cache isolation between token counting and generation."""

import json

import openai
import pytest
import pytest_asyncio
import requests
from PIL import Image

from tests.utils import RemoteOpenAIServer
from vllm.multimodal.utils import encode_image_base64

MODEL_NAME = "Qwen/Qwen2.5-VL-3B-Instruct"


@pytest.fixture(scope="module")
def server():
    args = [
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "4096",
        "--max-num-seqs",
        "5",
        "--enforce-eager",
        "--limit-mm-per-prompt",
        json.dumps({"image": 1}),
        # The Rust frontend fetches from the loopback asset server only when its
        # host is listed.
        "--allowed-media-domains",
        "127.0.0.1",
    ]
    with RemoteOpenAIServer(MODEL_NAME, args) as remote_server:
        yield remote_server


@pytest_asyncio.fixture
async def client(server):
    async with server.get_async_client() as async_client:
        yield async_client


@pytest.mark.asyncio
async def test_tokenize_then_chat_completion_with_image(
    client: openai.AsyncOpenAI,
    server: RemoteOpenAIServer,
    local_asset_server,
):
    """Tokenize a multimodal message, then send the same message to chat
    completions.  The chat completion must succeed (not 500)."""
    image_url = local_asset_server.url_for("stop_sign.jpg")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": image_url}},
                {"type": "text", "text": "Describe this image briefly."},
            ],
        }
    ]

    tok_resp = requests.post(
        server.url_for("tokenize"),
        json={"model": MODEL_NAME, "messages": messages},
    )
    tok_resp.raise_for_status()
    tok_data = tok_resp.json()
    assert tok_data["count"] > 0, "Tokenization must return tokens"

    chat_completion = await client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        max_tokens=10,
        temperature=0.0,
    )

    assert chat_completion.choices[0].message.content, (
        "Chat completion must produce non-empty content after tokenize"
    )


@pytest.mark.asyncio
async def test_anthropic_count_tokens_then_messages_with_image(
    server: RemoteOpenAIServer,
):
    image = encode_image_base64(Image.new("RGB", (112, 112), "blue"))
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": image,
                    },
                },
                {"type": "text", "text": "What color is the image?"},
            ],
        }
    ]

    async with server.get_async_client_anthropic() as client:
        count = await client.messages.count_tokens(model=MODEL_NAME, messages=messages)
        assert count.input_tokens > 0

        response = await client.messages.create(
            model=MODEL_NAME,
            messages=messages,
            max_tokens=4,
            extra_body={"temperature": 0.0},
        )
        assert response.usage.input_tokens == count.input_tokens
        assert response.usage.output_tokens > 0
