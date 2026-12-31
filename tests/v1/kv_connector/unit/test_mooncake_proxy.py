# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import itertools
import runpy
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest

pytestmark = pytest.mark.cpu_test


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ["/v1/completions", "/v1/chat/completions"])
@pytest.mark.parametrize("stream", [False, True])
async def test_response_media_type_matches_payload(monkeypatch, endpoint, stream):
    """Clients must select SSE parsing for streaming completion responses."""
    path = (
        Path(__file__).parents[4]
        / "examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py"
    )
    proxy = runpy.run_path(str(path))["_handle_completions"].__globals__
    app = proxy["app"]
    app.state.ready = asyncio.Event()
    app.state.ready.set()
    app.state.prefill_iterator = itertools.cycle([({}, 0)])
    app.state.decode_iterator = itertools.cycle([0])
    app.state.decode_clients = [{}]
    payload = b'{"choices":[{"text":"hello"}]}'
    body = b"data: " + payload + b"\n\ndata: [DONE]\n\n" if stream else payload

    async def decode_response(*args, **kwargs):
        yield body

    monkeypatch.setitem(proxy, "send_request_to_service", AsyncMock())
    monkeypatch.setitem(proxy, "stream_service_response", decode_response)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://proxy"
    ) as client:
        response = await client.post(endpoint, json={"stream": stream})

    expected_type = "text/event-stream" if stream else "application/json"
    assert response.headers["content-type"].split(";")[0] == expected_type
    assert response.content == body


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["health503", "query503", "connect", "empty"])
async def test_registration_retries_until_prefill_is_registered(failure):
    path = (
        Path(__file__).parents[4]
        / "examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py"
    )
    proxy = runpy.run_path(str(path))
    app = proxy["app"]
    app.state.ready = asyncio.Event()
    first_attempt = asyncio.Event()
    counts = {"health": 0, "query": 0}

    def respond(request: httpx.Request) -> httpx.Response:
        endpoint = request.url.path.removeprefix("/")
        counts[endpoint] += 1
        if endpoint == "health":
            if failure == "health503" and counts[endpoint] == 1:
                first_attempt.set()
                return httpx.Response(503)
            return httpx.Response(200)
        if counts[endpoint] == 1:
            first_attempt.set()
            if failure == "query503":
                return httpx.Response(503)
            if failure == "connect":
                raise httpx.ConnectError("bootstrap unavailable", request=request)
            if failure == "empty":
                return httpx.Response(200, json={})
        return httpx.Response(200, json={"0": {"engine_id": "prefill-0"}})

    async with (
        httpx.AsyncClient(
            transport=httpx.MockTransport(respond), base_url="http://prefill"
        ) as client,
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://proxy"
        ) as proxy_client,
    ):
        prefiller = {
            "client": client,
            "url": "http://prefill",
            "bootstrap_addr": "http://bootstrap",
            "dp_engine_id": {},
        }
        task = asyncio.create_task(
            proxy["get_prefiller_info"]([prefiller], app.state.ready)
        )
        await asyncio.wait_for(first_attempt.wait(), timeout=2)
        during_registration = await proxy_client.get("/health")
        await asyncio.wait_for(task, timeout=5)
        after_registration = await proxy_client.get("/health")

    assert during_registration.status_code == 503
    assert after_registration.status_code == 200
    assert prefiller["dp_engine_id"] == {0: "prefill-0"}
    assert prefiller["dp_size"] == 1
    assert counts == {"health": 2, "query": 1 if failure == "health503" else 2}
