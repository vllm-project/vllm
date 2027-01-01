# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check the rerank benchmark's request body over HTTP."""

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from vllm.benchmarks.lib.endpoint_request_func import (
    ASYNC_REQUEST_FUNCS,
    RequestFuncInput,
)

pytestmark = pytest.mark.skip_global_cleanup


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("extra_body", "expected"),
    [
        (None, {"truncate_prompt_tokens": -1}),
        ({"top_n": 1}, {"truncate_prompt_tokens": -1, "top_n": 1}),
        (
            {"truncate_prompt_tokens": 32, "return_documents": False},
            {"truncate_prompt_tokens": 32, "return_documents": False},
        ),
    ],
)
async def test_rerank_extra_body(extra_body, expected):
    seen = []

    async def rerank(request: web.Request) -> web.Response:
        seen.append(await request.json())
        return web.json_response({"usage": {"prompt_tokens": 8}})

    app = web.Application()
    app.router.add_post("/v1/rerank", rerank)
    async with TestServer(app) as server, aiohttp.ClientSession() as session:
        output = await ASYNC_REQUEST_FUNCS["vllm-rerank"](
            RequestFuncInput(
                prompt=["query", "first document", "second document"],
                api_url=str(server.make_url("/v1/rerank")),
                prompt_len=8,
                output_len=0,
                model="test",
                extra_body=extra_body,
                ignore_eos=True,
            ),
            session,
        )

    assert output.success
    assert output.prompt_len == 8
    assert output.num_input_sequences == 2
    assert seen == [
        {
            "model": "test",
            "query": "query",
            "documents": ["first document", "second document"],
            **expected,
        }
    ]
