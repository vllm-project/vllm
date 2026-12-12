# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

import openai  # use the official client for correctness check
import pybase64 as base64
import pytest
import pytest_asyncio
import requests
import torch
from transformers import AutoConfig

from tests.conftest import ImageTestAssets
from tests.utils import RemoteOpenAIServer
from vllm.utils.serial_utils import tensor2base64

pytestmark = pytest.mark.skip_rust_frontend(
    "does not accept image_embeds content parts"
)

# any model with a chat template should work here
MODEL_NAME = "llava-hf/llava-1.5-7b-hf"
CONFIG = AutoConfig.from_pretrained(MODEL_NAME)
MAXIMUM_IMAGES = 2


@pytest.fixture(scope="module")
def default_image_embeds_server_args() -> list[str]:
    return [
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "2048",
        "--max-num-seqs",
        "4",
        "--enforce-eager",
        "--limit-mm-per-prompt",
        json.dumps({"image": MAXIMUM_IMAGES}),
        "--enable-mm-embeds",
    ]


@pytest.fixture(scope="module")
def server_with_image_embeds(default_image_embeds_server_args):
    with RemoteOpenAIServer(
        MODEL_NAME, default_image_embeds_server_args, max_wait_seconds=600
    ) as remote_server:
        yield remote_server


@pytest_asyncio.fixture
async def client_with_image_embeds(server_with_image_embeds):
    async with server_with_image_embeds.get_async_client() as async_client:
        yield async_client


@pytest.mark.asyncio
@pytest.mark.parametrize("model_name", [MODEL_NAME])
@pytest.mark.parametrize("dtype", [torch.half, torch.float16, torch.float32])
async def test_chat_completions_with_image_embeds(
    client_with_image_embeds: openai.AsyncOpenAI,
    model_name: str,
    image_assets: ImageTestAssets,
    dtype: torch.dtype,
):
    # Test case: Single image embeds input
    image_embeds = image_assets[0].image_embeds.to(dtype=dtype)
    base64_image_embedding = tensor2base64(image_embeds)
    chat_completion = await client_with_image_embeds.chat.completions.create(
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Describe these images separately. For each image,"
                        "reply with a short sentence (no more than 10 words).",
                    },
                    {
                        "type": "image_embeds",
                        "image_embeds": base64_image_embedding,
                    },
                ],
            },
        ],
        model=model_name,
    )
    assert chat_completion.choices[0].message.content is not None
    assert isinstance(chat_completion.choices[0].message.content, str)
    assert len(chat_completion.choices[0].message.content) > 0


@pytest.mark.asyncio
async def test_chat_completions_with_mixed_image_embed_dtypes(
    client_with_image_embeds: openai.AsyncOpenAI,
):
    first = torch.zeros((1, CONFIG.text_config.hidden_size), dtype=torch.uint8)
    second = tensor2base64(torch.full_like(first, 0.5, dtype=torch.bfloat16))

    async def complete(first_embed: torch.Tensor):
        return await client_with_image_embeds.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_embeds",
                            "image_embeds": tensor2base64(first_embed),
                        },
                        {"type": "image_embeds", "image_embeds": second},
                        {"type": "text", "text": "Describe these images."},
                    ],
                }
            ],
            temperature=0,
            max_tokens=1,
        )

    # Change only the first image's storage dtype, not its shape or values.
    control = await complete(first.bfloat16())
    mixed = await complete(first)
    assert control.choices[0].message.content
    assert mixed.choices[0].message.content == control.choices[0].message.content


@pytest.mark.asyncio
async def test_unreadable_image_embeds_returns_bad_request(
    client_with_image_embeds: openai.AsyncOpenAI,
    server_with_image_embeds: RemoteOpenAIServer,
):
    unreadable = base64.b64encode(b"not a torch tensor").decode()

    with pytest.raises(openai.BadRequestError) as excinfo:
        await client_with_image_embeds.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_embeds",
                            "image_embeds": unreadable,
                        },
                        {"type": "text", "text": "Describe the image."},
                    ],
                }
            ],
            max_tokens=1,
        )

    error = excinfo.value
    assert error.status_code == 400
    error_details = error.response.json()["error"]
    assert error_details["type"] == "BadRequestError"
    assert error_details["param"] == "image_embeds"
    health = requests.get(server_with_image_embeds.url_for("health"), timeout=30)
    health.raise_for_status()
