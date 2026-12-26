# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from vllm.benchmarks.lib.endpoint_request_func import (
    ASYNC_REQUEST_FUNCS,
    RequestFuncInput,
)

pytestmark = pytest.mark.skip_global_cleanup


@pytest.mark.parametrize(
    "backend", ["openai-embeddings", "infinity-embeddings", "vllm-pooling"]
)
@pytest.mark.parametrize(
    "inputs, count", [(["one", "two"], 2), ([[1], [2]], 2), ([1, 2], 1)]
)
def test_sequence_count_uses_sent_input(backend, inputs, count):
    endpoint = "/pooling" if backend == "vllm-pooling" else "/embeddings"

    async def handler(request):
        assert (await request.json())["input"] == inputs
        return web.json_response({"usage": {"prompt_tokens": 2}})

    async def run():
        app = web.Application()
        app.router.add_post(endpoint, handler)
        async with TestServer(app) as server, aiohttp.ClientSession() as session:
            req = RequestFuncInput(
                prompt="original",
                api_url=str(server.make_url(endpoint)),
                prompt_len=1,
                output_len=0,
                model="test",
                extra_body={"input": inputs},
            )
            return await ASYNC_REQUEST_FUNCS[backend](req, session)

    output = asyncio.run(run())
    assert output.success, output.error
    assert output.num_input_sequences == count
