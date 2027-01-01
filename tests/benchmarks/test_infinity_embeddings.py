# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from vllm.benchmarks.lib.endpoint_request_func import (
    ASYNC_REQUEST_FUNCS,
    RequestFuncInput,
)

pytestmark = [pytest.mark.skip_global_cleanup, pytest.mark.asyncio]


@pytest.mark.parametrize("num_images", [1, 2])
async def test_infinity_clip_sends_all_images_in_one_request(num_images):
    urls = [f"https://example.com/{i}.jpg" for i in range(num_images)]
    images = [{"type": "image_url", "image_url": {"url": url}} for url in urls]
    seen = []

    async def handler(request: web.Request) -> web.Response:
        seen.append(await request.json())
        return web.json_response({"usage": {"prompt_tokens": 42}})

    app = web.Application()
    app.router.add_post("/embeddings", handler)
    async with TestServer(app) as server, aiohttp.ClientSession() as session:
        request = RequestFuncInput(
            prompt="Describe the images.",
            api_url=str(server.make_url("/embeddings")),
            prompt_len=4,
            output_len=0,
            model="clip",
            multi_modal_content=images[0] if num_images == 1 else images,
        )
        output = await ASYNC_REQUEST_FUNCS["infinity-embeddings-clip"](request, session)

    assert output.success, output.error
    assert output.num_input_sequences == num_images
    expected_input = urls[0] if num_images == 1 else urls
    assert seen == [{"model": "clip", "modality": "image", "input": expected_input}]
