# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Chat-path regression for multimodal processor cache state drift.

Chat twin of `test_mm_cache_state_drift.py`: pre-rendered features forwarded
through `kv_transfer_params.prompt_token_ids` + `prompt_features` on
`/v1/chat/completions` must mark the rebuilt items `skip_mm_cache` (#69392),
so they cannot evict or overwrite another image's entry in the receiver's
processor cache.
"""

from typing import Any

import httpx
import pytest
import pytest_asyncio
from PIL import Image

from tests.utils import RemoteOpenAIServer
from vllm.multimodal.utils import encode_image_url

MODEL_NAME = "Qwen/Qwen3-VL-2B-Instruct"
RENDER_ENDPOINT = "/v1/chat/completions/render"


@pytest.fixture(scope="module")
def server():
    args = [
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "4096",
        "--enforce-eager",
        "--no-enable-prefix-caching",
        "--enable-scale-out",
        "--mm-processor-cache-gb",
        "0.005",
        # The chat reuse path is gated behind the flag (#62333).
        "--enable-prompt-token-ids",
    ]

    with RemoteOpenAIServer(MODEL_NAME, args) as remote_server:
        yield remote_server


@pytest_asyncio.fixture
async def client(server: RemoteOpenAIServer):
    transport = httpx.AsyncHTTPTransport(uds=server.uds) if server.uds else None
    headers = {"Authorization": f"Bearer {server.DUMMY_API_KEY}"}
    async with httpx.AsyncClient(
        transport=transport,
        base_url=server.url_root,
        timeout=600,
        headers=headers,
    ) as c:
        yield c


@pytest.mark.asyncio
async def test_chat_forwarded_features_do_not_evict_processor_cache(client):
    """Forwarded features through the chat path must preserve an existing
    image cache entry, exactly like the generate path."""
    original_url = encode_image_url(
        Image.new("RGB", (224, 224), color=(255, 0, 0)), format="PNG"
    )

    def image_messages(urls: list[str]) -> list[dict[str, Any]]:
        return [
            {
                "role": "user",
                "content": [
                    *({"type": "image_url", "image_url": {"url": url}} for url in urls),
                    {"type": "text", "text": "Describe these images."},
                ],
            }
        ]

    original_messages = image_messages([original_url])

    # Capture the original hash and placeholder range for a cache-only
    # generate lookup after the forwarded chat request has been processed.
    original_render_resp = await client.post(
        RENDER_ENDPOINT,
        json={"model": MODEL_NAME, "messages": original_messages},
    )
    original_render_resp.raise_for_status()
    original_rendered = original_render_resp.json()

    # Warm the server's LRU through the regular multimodal chat endpoint.
    chat_resp = await client.post(
        "/v1/chat/completions",
        json={
            "model": MODEL_NAME,
            "messages": original_messages,
            "max_tokens": 1,
            "temperature": 0.0,
        },
    )
    chat_resp.raise_for_status()

    prerendered_urls = [
        encode_image_url(Image.new("RGB", (512, 512), color=color), format="PNG")
        for color in [(0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255)]
    ]
    render_resp = await client.post(
        RENDER_ENDPOINT,
        json={
            "model": MODEL_NAME,
            "messages": image_messages(prerendered_urls),
        },
    )
    render_resp.raise_for_status()
    rendered = render_resp.json()

    # With the small LRU, inserting these full tensors through the chat path
    # would evict the warmed original image if the reuse branch drops the
    # skip_mm_cache flag.
    forwarded_resp = await client.post(
        "/v1/chat/completions",
        json={
            "model": MODEL_NAME,
            "messages": image_messages(prerendered_urls),
            "max_tokens": 1,
            "temperature": 0.0,
            "kv_transfer_params": {
                "prompt_token_ids": rendered["token_ids"],
                "prompt_features": rendered["features"],
            },
        },
    )
    forwarded_resp.raise_for_status()

    # A hash-only generate request requires resolving the original feature
    # from the LRU: it must still be there.
    cache_only_resp = await client.post(
        "/inference/v1/generate",
        json={
            "token_ids": original_rendered["token_ids"],
            "features": {
                "mm_hashes": original_rendered["features"]["mm_hashes"],
                "mm_placeholders": original_rendered["features"]["mm_placeholders"],
            },
            "sampling_params": {"max_tokens": 1, "temperature": 0.0},
        },
    )
    cache_only_resp.raise_for_status()
    cache_only = cache_only_resp.json()
    assert cache_only["choices"]
    assert cache_only["choices"][0]["token_ids"]
