# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests SSE keep-alive comments on streaming `/v1/messages` responses."""

import asyncio
from argparse import Namespace

import httpx
import pytest
from fastapi import FastAPI

from vllm.entrypoints.anthropic.api_router import attach_router
from vllm.entrypoints.serve.utils.sse_keep_alive import SSE_KEEP_ALIVE_COMMENT

pytestmark = pytest.mark.skip_global_cleanup


class _SlowMessages:
    async def create_messages(self, request, raw_request):
        async def gen():
            await asyncio.sleep(0.2)
            yield "event: message_stop\ndata: {}\n\n"

        return gen()


@pytest.mark.asyncio
@pytest.mark.parametrize(("interval", "expect_comment"), [(0.05, True), (0, False)])
async def test_messages_stream_keep_alive(interval: float, expect_comment: bool):
    app = FastAPI()
    attach_router(app)
    app.state.args = Namespace(sse_keep_alive_interval=interval)
    app.state.anthropic_serving_messages = _SlowMessages()

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        response = await c.post(
            "/v1/messages",
            json={
                "model": "m",
                "max_tokens": 1,
                "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )

    assert response.status_code == 200
    assert (SSE_KEEP_ALIVE_COMMENT in response.text) == expect_comment
    assert response.text.endswith("event: message_stop\ndata: {}\n\n")
