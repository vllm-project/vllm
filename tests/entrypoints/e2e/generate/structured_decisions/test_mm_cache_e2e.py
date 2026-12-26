# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import requests
from PIL import Image

from tests.utils import RemoteOpenAIServer
from vllm.multimodal.utils import encode_image_url

MODEL_NAME = "Qwen/Qwen3.5-0.8B"


def image(red: int) -> str:
    return encode_image_url(Image.new("RGB", (512, 512), (red, 0, 0)), format="PNG")


@pytest.mark.skip_rust_frontend(
    "`--mm-processor-cache-gb` requires `--mm-processor-cache-type shm`"
)
def test_reads_keep_chat_image_cached():
    """Reads render images past the processor cache, so the engine must not
    cache them either, or a later chat with a cached image misses."""
    # Holds 6 512x512 uint8 images (~1.5 MiB each), so 8 read images
    # evict the chat image.
    args = ["--max-model-len=4096", "--enforce-eager", "--mm-processor-cache-gb=0.01"]
    image_part = {"type": "image_url", "image_url": {"url": image(0)}}
    messages = [{"role": "user", "content": [image_part]}]
    chat = {"model": MODEL_NAME, "max_tokens": 1, "messages": messages}
    with RemoteOpenAIServer(MODEL_NAME, args) as server:
        url = server.url_for("v1/chat/completions")
        response = requests.post(url, json=chat, timeout=60)
        assert response.status_code == 200, response.text
        for red in range(1, 9, 2):
            read = {
                "model": MODEL_NAME,
                "state": "Look at the images.",
                "images": [image(red), image(red + 1)],
                "questions": {"q": {"type": "noul", "instructions": "Is it red?"}},
                "chat_template_kwargs": {"enable_thinking": False},
            }
            read_url = server.url_for("v1/systemone")
            response = requests.post(read_url, json=read, timeout=60)
            assert response.status_code == 200, response.text
        response = requests.post(url, json=chat, timeout=60)
        assert response.status_code == 200, response.text


@pytest.mark.skip_rust_frontend("Clef requires the pooling endpoint")
def test_clef_flash_reuses_image_after_rejected_request():
    model = "Cloudflare/clef-flash"
    args = ["--max-model-len=4096", "--enforce-eager"]
    body = {"model": model, "state": "Look at the image.", "images": [image(255)]}
    with RemoteOpenAIServer(model, args) as server:
        url = server.url_for("v1/systemone")
        oversized = {"q": {"type": "noul", "instructions": "word " * 4096}}
        response = requests.post(url, json={**body, "questions": oversized}, timeout=60)
        assert response.status_code == 400
        assert "questions take" in response.json()["error"]["message"]

        question = {"q": {"type": "noul", "instructions": "Is the image red?"}}
        response = requests.post(url, json={**body, "questions": question}, timeout=60)
        assert response.status_code == 200, response.text
        assert response.json()["answers"]["q"]["noul"] > 0.5
