# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""End-to-end regression for multimodal processor cache state drift."""

from typing import Any

import httpx
import pytest
import pytest_asyncio
from PIL import Image

from tests.utils import RemoteOpenAIServer
from vllm.multimodal.utils import encode_image_url

pytestmark = pytest.mark.skip_rust_frontend(
    "supports --mm-processor-cache-gb only with the shm cache"
)

MODEL_NAME = "Qwen/Qwen3-VL-2B-Instruct"
CHAT_ENDPOINT = "/v1/chat/completions"
GEN_ENDPOINT = "/inference/v1/generate"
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
async def test_prerendered_features_do_not_evict_processor_cache(client):
    """Pre-rendered features must preserve an existing image cache entry."""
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

    original_request = {
        "model": MODEL_NAME,
        "messages": image_messages([original_url]),
        "max_tokens": 1,
        "temperature": 0.0,
    }

    # Warm the generate server's LRU through the regular multimodal endpoint.
    chat_resp = await client.post(CHAT_ENDPOINT, json=original_request)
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
    # With the small LRU, inserting these full tensors would evict the warmed
    # original image if InputProcessor drops the skip_mm_cache flag.
    prerendered_resp = await client.post(
        GEN_ENDPOINT,
        json={
            **rendered,
            "sampling_params": {"max_tokens": 1, "temperature": 0.0},
        },
    )
    prerendered_resp.raise_for_status()

    # The sender cache omits the original image tensors on a hit, so the
    # receiver must still have the cached feature to complete this request.
    replay_resp = await client.post(CHAT_ENDPOINT, json=original_request)
    replay_resp.raise_for_status()
    assert replay_resp.json()["usage"]["completion_tokens"] == 1
