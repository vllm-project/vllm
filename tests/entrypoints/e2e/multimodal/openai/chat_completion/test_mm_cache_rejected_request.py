# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A chat request that the server rejects after rendering its images must not
keep them in the shared memory processor cache.

The server renders a chat request, writing its images to the SHM ring, before
it validates the request, so a rejected request never reaches the engine and no
worker reads its images. FIFO reclaim then stopped at the first such image, and
the cache stored no new image once the ring wrapped around.
"""

import uuid

import openai
import pytest
import pytest_asyncio
from PIL import Image

from tests.utils import RemoteOpenAIServer
from vllm.multimodal.utils import encode_image_url

MODEL_NAME = "Qwen/Qwen3-VL-2B-Instruct"
MAX_MODEL_LEN = 4096
MAX_LOGPROBS = 5
# More images than the 50 MiB cache holds, so that each pass cycles through it.
NUM_IMAGES = 150


@pytest.fixture(scope="module")
def server():
    args = [
        "--max-model-len",
        str(MAX_MODEL_LEN),
        "--max-num-seqs",
        "4",
        "--max-logprobs",
        str(MAX_LOGPROBS),
        "--enforce-eager",
        "--limit-mm-per-prompt",
        '{"image": 1, "video": 0}',
        "--mm-processor-cache-type",
        "shm",
        "--mm-processor-cache-gb",
        "0.05",
        "--mm-shm-cache-max-object-size-mb",
        "4",
    ]
    with RemoteOpenAIServer(MODEL_NAME, args) as remote_server:
        yield remote_server


@pytest_asyncio.fixture
async def client(server):
    async with server.get_async_client() as async_client:
        yield async_client


def _image_part(image_uuid: str, index: int | None = None) -> dict:
    """An image that carries its pixels when `index` is set, else only its uuid."""
    if index is None:
        return {"type": "image_url", "image_url": {}, "uuid": image_uuid}
    color = (index * 37 % 256, index * 91 % 256, index * 53 % 256)
    url = encode_image_url(Image.new("RGB", (224, 224), color))
    return {"type": "image_url", "image_url": {"url": url}, "uuid": image_uuid}


async def _chat(
    client: openai.AsyncOpenAI, text: str, image: dict | None = None, **kwargs
):
    content: list[dict] = [{"type": "text", "text": text}]
    if image is not None:
        content.insert(0, image)
    return await client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": content}],
        max_completion_tokens=1,
        **kwargs,
    )


async def _is_cached(client: openai.AsyncOpenAI, image_uuid: str) -> bool:
    try:
        await _chat(client, "Hi.", _image_part(image_uuid))
    except openai.BadRequestError as error:
        assert "Cache miss" in str(error)
        return False
    return True


async def _uncached_images(client: openai.AsyncOpenAI, prefix: str) -> list[int]:
    """Send NUM_IMAGES new images, each followed by a request that carries only
    its uuid, and return the images that the cache did not keep."""
    missed = []
    for index in range(NUM_IMAGES):
        image_uuid = f"{prefix}-{index}"
        await _chat(client, "Hi.", _image_part(image_uuid, index))
        if not await _is_cached(client, image_uuid):
            missed.append(index)
    return missed


async def _reject_for_length(client: openai.AsyncOpenAI, run: str) -> None:
    """The chat handler rejects the request when it computes `max_tokens`."""
    # Size the text so that it fits max_model_len alone but not with the image.
    short = (await _chat(client, "word " * 100)).usage.prompt_tokens
    longer = (await _chat(client, "word " * 200)).usage.prompt_tokens
    with_image = await _chat(
        client, "word " * 100, _image_part(f"{run}-measure", NUM_IMAGES)
    )
    tokens_per_word = (longer - short) / 100
    template_tokens = short - 100 * tokens_per_word
    image_tokens = with_image.usage.prompt_tokens - short
    words = int((MAX_MODEL_LEN - image_tokens / 2 - template_tokens) / tokens_per_word)
    with pytest.raises(openai.BadRequestError, match="maximum context length"):
        await _chat(
            client, "word " * words, _image_part(f"{run}-rejected", NUM_IMAGES + 1)
        )


async def _reject_for_logprobs(client: openai.AsyncOpenAI, run: str) -> None:
    """The engine's input processor rejects the request."""
    with pytest.raises(openai.BadRequestError, match="logprobs"):
        await _chat(
            client,
            "Hi.",
            _image_part(f"{run}-rejected", NUM_IMAGES + 1),
            logprobs=True,
            top_logprobs=MAX_LOGPROBS + 1,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reject", [_reject_for_length, _reject_for_logprobs], ids=["length", "logprobs"]
)
async def test_rejected_request_leaves_cache_usable(client: openai.AsyncOpenAI, reject):
    run = uuid.uuid4().hex
    assert await _uncached_images(client, f"{run}-before") == []
    # The cache evicted the first image, so one pass cycles through all of it.
    assert not await _is_cached(client, f"{run}-before-0")

    await reject(client, run)

    assert await _uncached_images(client, f"{run}-after") == []
