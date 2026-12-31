# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio

import httpx
import pytest
from fastapi import FastAPI, Request

from examples.disaggregated.lmcache.disagg_prefill_lmcache_v1 import (
    disagg_proxy_server as proxy,
)


@pytest.mark.parametrize(
    "values, expected",
    [
        ([0.125], [125.0, 125.0, 125.0]),
        ([0.1, 0.2, 0.3], [200.0, 200.0, 298.0]),
    ],
)
def test_prefill_latency_stats_in_milliseconds(capsys, values, expected):
    stats = proxy.StatsCalculator()
    for value in values:
        stats.add(value)
    stats._log_stats()
    output = capsys.readouterr().out
    actual = [
        float(line.split(":", 1)[1]) for line in output.splitlines() if "(ms):" in line
    ]
    assert actual == pytest.approx(expected)
    assert "Prefill request latency stats:" in output


@pytest.mark.parametrize("path", ["/completions", "/chat/completions"])
def test_proxy_records_prefill_latency(monkeypatch, capsys, path):
    prefill, decode = FastAPI(), FastAPI()
    calls = []

    @prefill.post(path)
    async def prefill_response(request: Request):
        calls.append(("prefill", await request.json()))
        return {"choices": []}

    @decode.post(path)
    async def decode_response(request: Request):
        calls.append(("decode", await request.json()))
        return {"choices": []}

    stats = proxy.StatsCalculator()
    monkeypatch.setattr(proxy, "stats_calculator", stats)

    async def run():
        async with (
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=prefill), base_url="http://prefill"
            ) as p_client,
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=decode), base_url="http://decode"
            ) as d_client,
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=proxy.app), base_url="http://proxy"
            ) as client,
        ):
            monkeypatch.setattr(
                proxy.app.state, "prefill_client", p_client, raising=False
            )
            monkeypatch.setattr(
                proxy.app.state, "decode_client", d_client, raising=False
            )
            response = await client.post("/v1" + path, json={"max_tokens": 8})
            assert response.status_code == 200
            assert [stage for stage, _ in calls] == ["prefill", "decode"]
            assert [body["max_tokens"] for _, body in calls] == [1, 8]

    asyncio.run(run())
    assert len(stats._stats) == 1
    assert stats._stats[0] > 0
    stats._log_stats()
    output = capsys.readouterr().out
    actual = float(
        next(line for line in output.splitlines() if "Average (ms):" in line).split(
            ":", 1
        )[1]
    )
    assert actual == pytest.approx(stats._stats[0] * 1000)
