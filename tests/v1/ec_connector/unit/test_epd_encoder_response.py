# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio
import importlib.util
import sys
from pathlib import Path

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer


@pytest.mark.parametrize("outcome", ["failed", "cancelled", "success"])
def test_encoder_fanout_releases_responses(monkeypatch, outcome):
    path = (
        Path(__file__).parents[4]
        / "examples/disaggregated/disaggregated_encoder/disagg_epd_proxy.py"
    )
    spec = importlib.util.spec_from_file_location("epd_response_test", path)
    assert spec and spec.loader
    proxy = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, proxy)
    spec.loader.exec_module(proxy)

    async def run():
        release = asyncio.Event()
        second_started = asyncio.Event()
        second_received = asyncio.Event()

        async def fail(request):
            await request.read()
            await second_started.wait()
            if outcome == "cancelled":
                await release.wait()
            if outcome == "success":
                return web.json_response(
                    {"ec_transfer_params": {"hash-a": {"metadata": {"value": 1}}}}
                )
            return web.json_response({"error": "encoder failed"}, status=400)

        async def slow(request):
            await request.read()
            if outcome == "success":
                second_started.set()
                return web.json_response(
                    {"ec_transfer_params": {"hash-b": {"metadata": {"value": 2}}}}
                )
            response = web.StreamResponse(status=200)
            await response.prepare(request)
            await response.write(b"{")
            second_started.set()
            await release.wait()
            return response

        async def health(request):
            return web.Response(text="ok")

        server_a = web.Application()
        server_a.router.add_post("/v1/chat/completions", fail)
        server_b = web.Application()
        server_b.router.add_post("/v1/chat/completions", slow)
        server_b.router.add_get("/health", health)
        async with TestServer(server_a) as a, TestServer(server_b) as b:
            trace = aiohttp.TraceConfig()

            async def on_request_end(session, context, params):
                if params.url == b.make_url("/v1/chat/completions"):
                    second_received.set()

            trace.on_request_end.append(on_request_end)
            try:
                async with aiohttp.ClientSession(
                    connector=aiohttp.TCPConnector(limit_per_host=1),
                    trace_configs=[trace],
                ) as session:
                    monkeypatch.setattr(proxy, "encode_session", session)
                    body = {
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {"type": "image_url", "image_url": {"url": "a"}},
                                    {"type": "image_url", "image_url": {"url": "b"}},
                                ],
                            }
                        ]
                    }
                    task = asyncio.create_task(
                        proxy.fanout_encoder_primer(
                            body,
                            [
                                str(a.make_url("")).rstrip("/"),
                                str(b.make_url("")).rstrip("/"),
                            ],
                            "request",
                        )
                    )
                    if outcome == "cancelled":
                        await asyncio.wait_for(second_received.wait(), timeout=3)
                        task.cancel()
                        with pytest.raises(asyncio.CancelledError):
                            await task
                    elif outcome == "failed":
                        with pytest.raises(proxy.HTTPException) as exc:
                            await asyncio.wait_for(task, timeout=3)
                        assert exc.value.status_code == 400
                    else:
                        metadata, handles = await asyncio.wait_for(task, timeout=3)
                        assert set(handles) == {"hash-a", "hash-b"}
                        assert [
                            metadata[i][0]["metadata"]["value"] for i in (0, 1)
                        ] == [1, 2]
                    # The successful sibling has not finished streaming. Its
                    # connection slot must be freed when the other group fails.
                    async with asyncio.timeout(2):
                        async with session.get(b.make_url("/health")) as response:
                            assert await response.text() == "ok"
            finally:
                release.set()

    asyncio.run(run())
