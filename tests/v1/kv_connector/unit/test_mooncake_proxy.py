# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import itertools
import json
import runpy
from pathlib import Path

import httpx
import pytest

pytestmark = pytest.mark.cpu_test


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ["/v1/completions", "/v1/chat/completions"])
@pytest.mark.parametrize("stream", [False, True])
async def test_proxy_handoff_and_response(endpoint, stream):
    """Decode must fetch KV from the rank that received the matching prefill."""
    path = (
        Path(__file__).parents[4]
        / "examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py"
    )
    proxy = runpy.run_path(str(path))
    app = proxy["app"]
    app.state.ready = asyncio.Event()
    app.state.ready.set()
    app.state.decode_iterator = itertools.cycle([0])
    payload = b'{"choices":[{"text":"hello"}]}'
    body = b"data: " + payload + b"\n\ndata: [DONE]\n\n" if stream else payload

    sent: asyncio.Queue[httpx.Request] = asyncio.Queue()

    def upstream(request: httpx.Request):
        sent.put_nowait(request)
        return httpx.Response(
            200, content=body if request.url.host == "decode" else b"{}"
        )

    engines = {0: "engine-0", 1: "engine-1"}
    bootstrap = "http://prefill:8998"
    transport = httpx.MockTransport(upstream)
    expected_type = "text/event-stream" if stream else "application/json"
    async with (
        httpx.AsyncClient(transport=transport, base_url="http://prefill") as prefill,
        httpx.AsyncClient(transport=transport, base_url="http://decode") as decode,
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://proxy"
        ) as client,
    ):
        prefill_info = {
            "client": prefill,
            "dp_size": len(engines),
            "dp_engine_id": engines,
            "bootstrap_addr": bootstrap,
        }
        app.state.prefill_iterator = proxy["prefiller_cycle"]([prefill_info])
        app.state.decode_clients = [{"client": decode}]
        ranks = set()
        transfers = set()
        for _ in engines:
            response = await client.post(endpoint, json={"stream": stream})
            assert response.headers["content-type"].split(";")[0] == expected_type
            assert response.content == body

            # Prefill runs in a background task. Either request can arrive first.
            requests = [await asyncio.wait_for(sent.get(), timeout=5) for _ in range(2)]
            by_host = {r.url.host: r for r in requests}
            p, d = by_host["prefill"], by_host["decode"]
            assert p.url.path == d.url.path == endpoint
            assert p.headers["X-Request-Id"] == d.headers["X-Request-Id"]
            rank = int(p.headers["X-data-parallel-rank"])
            p_kv = json.loads(p.content)["kv_transfer_params"]
            d_kv = json.loads(d.content)["kv_transfer_params"]
            assert p_kv["do_remote_decode"] and d_kv["do_remote_prefill"]
            assert p_kv["transfer_id"]
            assert p_kv["transfer_id"] == d_kv["transfer_id"]
            assert d_kv["remote_engine_id"] == engines[rank]
            assert d_kv["remote_bootstrap_addr"] == bootstrap
            ranks.add(rank)
            transfers.add(p_kv["transfer_id"])

    assert ranks == engines.keys()
    assert len(transfers) == len(engines)
