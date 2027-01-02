# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import itertools
import json
import runpy
from pathlib import Path

import httpx
import pytest

pytestmark = pytest.mark.cpu_test


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reasoning_delta", [{"reasoning": "think"}, {"reasoning": "think", "content": None}]
)
async def test_nonstream_chat_reconstructs_answer_and_reuses_kv(reasoning_delta):
    path = (
        Path(__file__).parents[4]
        / "examples/disaggregated/disaggregated_serving/disagg_proxy_multiturn.py"
    )
    proxy = runpy.run_path(str(path))
    app = proxy["app"]
    prefill_payloads = []
    decode_payloads = []

    def prefill(request):
        prefill_payloads.append(json.loads(request.content))
        return httpx.Response(
            200, json={"kv_transfer_params": {"remote_request_id": "prefill"}}
        )

    def decode(request):
        decode_payloads.append(json.loads(request.content))
        chunks = [
            {"choices": [{"delta": {"role": "assistant", "content": ""}}]},
            {"choices": [{"delta": reasoning_delta}]},
            {
                "choices": [{"delta": {"content": "answer"}, "finish_reason": "stop"}],
                "kv_transfer_params": {
                    "remote_request_id": "decode",
                    "remote_block_ids": [[1, 2]],
                },
            },
        ]
        content = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
        return httpx.Response(
            200,
            text=content + "data: [DONE]\n\n",
            headers={"content-type": "text/event-stream"},
        )

    async with (
        httpx.AsyncClient(
            transport=httpx.MockTransport(prefill), base_url="http://prefill/v1"
        ) as p,
        httpx.AsyncClient(
            transport=httpx.MockTransport(decode), base_url="http://decode/v1"
        ) as d,
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://proxy"
        ) as client,
    ):
        app.state.prefill_clients = [proxy["ServiceClient"](p, "prefill", 80, 0)]
        app.state.decode_clients = [proxy["ServiceClient"](d, "decode", 80, 0)]
        app.state.prefill_iter = itertools.cycle([0])
        app.state.decode_iter = itertools.cycle([0])
        for _ in range(2):
            response = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "model",
                    "messages": [{"role": "user", "content": "q"}],
                    "conversation_id": "test",
                    "stream": False,
                },
            )
            assert response.status_code == 200
            choice = response.json()["choices"][0]
            assert choice["message"]["content"] == "answer"
            assert choice["finish_reason"] == "stop"

    assert prefill_payloads[0]["kv_transfer_params"]["remote_block_ids"] is None
    assert prefill_payloads[1]["kv_transfer_params"]["remote_request_id"] == "decode"
    assert prefill_payloads[1]["kv_transfer_params"]["remote_host"] == "decode"
    assert all(
        p["kv_transfer_params"]["remote_request_id"] == "prefill"
        for p in decode_payloads
    )
