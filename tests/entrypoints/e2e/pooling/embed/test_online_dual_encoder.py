# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pybase64 as base64
import pytest
import requests

from tests.models.language.pooling.embed_utils import float_embeddings
from tests.models.utils import check_embeddings_close
from tests.utils import RemoteOpenAIServer
from vllm.entrypoints.pooling.embed.protocol import EmbeddingResponse
from vllm.multimodal.utils import encode_image_url, fetch_image

image_url = "https://vllm-public-assets.s3.us-west-2.amazonaws.com/multimodal_asset/cat_snow.jpg"
image_base64 = {"url": encode_image_url(fetch_image(image_url))}


@pytest.mark.parametrize(
    "dual_encoder_model",
    [
        "openai/clip-vit-base-patch32",
        "google/siglip-base-patch16-224",
        "google/siglip2-base-patch16-224",
    ],
)
def test_dual_encoder_chat_text_matches_input(dual_encoder_model: str):
    args = ["--runner", "pooling", "--enforce-eager", "--max-num-seqs", "5"]
    text = "a photo of a cat"

    with RemoteOpenAIServer(dual_encoder_model, args) as server:

        def embed(payload: dict) -> EmbeddingResponse:
            response = requests.post(
                server.url_for("v1/embeddings"),
                json={"model": dual_encoder_model, **payload},
            )
            response.raise_for_status()
            return EmbeddingResponse.model_validate(response.json())

        def user_message(part: dict) -> dict:
            return {"messages": [{"role": "user", "content": [part]}]}

        from_image = embed(
            user_message({"type": "image_url", "image_url": image_base64})
        )
        from_input = embed({"input": text})
        from_messages = embed(user_message({"type": "text", "text": text}))

    assert from_image.usage.prompt_tokens == 1
    assert from_messages.usage.prompt_tokens == from_input.usage.prompt_tokens
    check_embeddings_close(
        embeddings_0_lst=float_embeddings(from_input),
        embeddings_1_lst=float_embeddings(from_messages),
        name_0="input",
        name_1="messages",
    )


def test_concurrent_image_embeddings():
    """Two downloads must overlap even with one renderer and the MM cache."""
    model = "openai/clip-vit-base-patch32"
    image = base64.b64decode(image_base64["url"].split(",", 1)[1])
    downloads = threading.Barrier(2, timeout=5)

    class ImageHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            try:
                downloads.wait()
            except threading.BrokenBarrierError:
                self.send_error(400, "Image downloads did not overlap")
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(image)))
            self.end_headers()
            self.wfile.write(image)

    args = ["--runner", "pooling", "--enforce-eager", "--renderer-num-workers", "1"]
    env = {"VLLM_IMAGE_FETCH_TIMEOUT": "15", "VLLM_MEDIA_LOADING_THREAD_COUNT": "2"}
    with (
        RemoteOpenAIServer(model, args, env_dict=env) as server,
        ThreadingHTTPServer(("127.0.0.1", 0), ImageHandler) as origin,
    ):

        def embed(index: int):
            url = f"http://127.0.0.1:{origin.server_port}/{index}"
            part = {"type": "image_url", "image_url": {"url": url}}
            response = requests.post(
                server.url_for("v1/embeddings"),
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": [part]}],
                },
                timeout=30,
            )
            assert not downloads.broken, "The first fetch blocked the second"
            response.raise_for_status()
            return EmbeddingResponse.model_validate(response.json())

        thread = threading.Thread(target=origin.serve_forever, daemon=True)
        thread.start()
        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                first, second = pool.map(embed, range(2))
        finally:
            origin.shutdown()
            thread.join()

    assert first.usage.prompt_tokens == second.usage.prompt_tokens == 1
    check_embeddings_close(
        embeddings_0_lst=float_embeddings(first),
        embeddings_1_lst=float_embeddings(second),
        name_0="first",
        name_1="second",
    )
