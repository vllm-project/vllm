# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os

import httpx
import openai  # use the official client for correctness check
import pytest
import pytest_asyncio

from tests.conftest import AudioTestAssets
from tests.utils import RemoteOpenAIServer
from vllm.transformers_utils.repo_utils import hf_api

pytestmark = pytest.mark.skip_rust_frontend(
    "has no multimodal processor for Phi-4-multimodal"
)

# NOTE - the tests in this module are currently analogous to test_chat, but are
# separated to avoid OOM killing due to module-scoped servers, since we
# need a multimodal model for these tests.

# Contains a modality specific lora alongside the base model
MULTIMODAL_MODEL_NAME = hf_api().snapshot_download(
    "microsoft/Phi-4-multimodal-instruct"
)
AUDIO_LORA_PATH = os.path.join(MULTIMODAL_MODEL_NAME, "speech-lora")

ACTIVE_MM_LORA_RESPONSE = "Spoken text: The first words I spoke in the original chronograph, a little piece of practical poetry. Mary had a little lamb, it slept with quite a snow, and everywhere that Mary went, the lamb was sure to go."  # noqa: E501


@pytest.fixture(scope="module")
def multimodal_server():
    args = [
        # use half precision for speed and memory savings in CI environment
        "--dtype",
        "half",
        "--max-model-len",
        "4096",
        "--enforce-eager",
        # lora config below
        "--enable-lora",
        "--lora-modules",
        f"speech={AUDIO_LORA_PATH}",
        "--max-lora-rank",
        "320",
        "--max-num-seqs",
        "2",
        "--trust-remote-code",
        "--gpu-memory-utilization",
        "0.8",
        "--default-mm-loras",
        f'{{"audio": "{AUDIO_LORA_PATH}"}}',
        "--enable-scale-out",
    ]

    with RemoteOpenAIServer(
        MULTIMODAL_MODEL_NAME, args, max_wait_seconds=480
    ) as remote_server:
        yield remote_server


@pytest_asyncio.fixture
async def multi_modal_client(multimodal_server):
    async with multimodal_server.get_async_client() as async_client:
        yield async_client


def _transcribe_messages(audio_url: str) -> list[dict]:
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Can you transcribe this audio?"},
                {"type": "audio_url", "audio_url": {"url": audio_url}},
            ],
        }
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize(
    # base model with default lora should give the same response as lora model
    "model_name",
    [MULTIMODAL_MODEL_NAME, "speech"],
)
async def test_default_mm_lora_chat_completions(
    model_name: str,
    batched: bool,
    multi_modal_client: openai.AsyncOpenAI,
    audio_assets: AudioTestAssets,
):
    messages = _transcribe_messages(audio_assets[0].url)

    chat_completion = await multi_modal_client.post(
        "chat/completions/batch" if batched else "chat/completions",
        cast_to=openai.types.chat.ChatCompletion,
        body={
            "model": model_name,
            "messages": [messages] if batched else messages,
            "max_completion_tokens": 128,
            "temperature": 0.0,
        },
    )

    assert len(chat_completion.choices) == 1
    assert chat_completion.choices[0].message.content == ACTIVE_MM_LORA_RESPONSE


@pytest.mark.asyncio
@pytest.mark.skip_rust_frontend("render does not apply --default-mm-loras")
async def test_default_mm_lora_render_then_generate(
    multimodal_server: RemoteOpenAIServer, audio_assets: AudioTestAssets
):
    """Generate sees no messages, so render must name the default audio LoRA
    for render + generate to match chat completions."""
    transport = (
        httpx.AsyncHTTPTransport(uds=multimodal_server.uds)
        if multimodal_server.uds
        else None
    )
    body = {
        "model": MULTIMODAL_MODEL_NAME,
        "messages": _transcribe_messages(audio_assets[0].url),
        "max_completion_tokens": 128,
        "temperature": 0.0,
    }
    async with httpx.AsyncClient(
        transport=transport,
        base_url=multimodal_server.url_root,
        timeout=600,
        headers={"Authorization": f"Bearer {multimodal_server.DUMMY_API_KEY}"},
    ) as client:
        chat = await client.post(
            "/v1/chat/completions", json={**body, "return_token_ids": True}
        )
        chat.raise_for_status()
        render = await client.post(
            "/v1/chat/completions/render", json={**body, "mm_payload": "tensors"}
        )
        render.raise_for_status()
        generate = await client.post("/inference/v1/generate", json=render.json())
        generate.raise_for_status()

    expected = chat.json()["choices"][0]
    assert expected["message"]["content"] == ACTIVE_MM_LORA_RESPONSE
    assert generate.json()["choices"][0]["token_ids"] == expected["token_ids"]
    assert render.json()["model"] == "audio"
