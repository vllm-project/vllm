# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Readiness checks against an HTTP endpoint, without a model or GPU."""

import asyncio

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from vllm.benchmarks.lib.endpoint_request_func import (
    RequestFuncInput,
    async_request_openai_completions,
)
from vllm.benchmarks.lib.ready_checker import wait_for_endpoint

pytestmark = pytest.mark.skip_global_cleanup


async def _check(server, session, timeout_seconds=2, retry_interval=5):
    return await wait_for_endpoint(
        async_request_openai_completions,
        RequestFuncInput(
            prompt="hello",
            api_url=str(server.make_url("/v1/completions")),
            prompt_len=1,
            output_len=1,
            model="test",
        ),
        session,
        timeout_seconds=timeout_seconds,
        retry_interval=retry_interval,
    )


@pytest.mark.asyncio
async def test_readiness_timeout_bounds_inflight_probe():
    arrived = asyncio.Event()
    release = asyncio.Event()

    async def completions(request):
        arrived.set()
        await release.wait()
        return web.Response(status=503)

    app = web.Application()
    app.router.add_post("/v1/completions", completions)
    async with TestServer(app) as server, aiohttp.ClientSession() as session:
        try:
            output = await asyncio.wait_for(_check(server, session), timeout=4)
            assert arrived.is_set()
            assert not output.success
            assert "timed out" in output.error.lower()
        finally:
            release.set()


@pytest.mark.asyncio
async def test_readiness_retry_wait_respects_remaining_time():
    async def completions(request):
        await asyncio.sleep(1.5)
        return web.Response(status=503)

    app = web.Application()
    app.router.add_post("/v1/completions", completions)
    async with TestServer(app) as server, aiohttp.ClientSession() as session:
        output = await asyncio.wait_for(_check(server, session), timeout=3)
        assert not output.success
        assert output.status_code == 503


@pytest.mark.asyncio
async def test_readiness_retries_then_succeeds():
    attempts = 0

    async def completions(request):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return web.Response(status=503)
        return web.Response(
            text='data: {"choices": [{"text": "hello"}]}\n\ndata: [DONE]\n\n',
            content_type="text/event-stream",
        )

    app = web.Application()
    app.router.add_post("/v1/completions", completions)
    async with TestServer(app) as server, aiohttp.ClientSession() as session:
        output = await _check(server, session, retry_interval=0)
        assert output.success
        assert attempts == 2
        assert output.generated_text == "hello"
