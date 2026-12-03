# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The reference P/D proxies forward P's chat prompt token ids to D."""

import itertools
import json
import runpy
from pathlib import Path

import httpx
import pytest

pytestmark = pytest.mark.cpu_test

ROOT = Path(__file__).parents[4]
EXAMPLES = ROOT / "examples/disaggregated/disaggregated_serving"
BODY = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
P_KV = {"remote_block_ids": [1]}
IDS = [7, 8, 9]


def _servers(prompt_token_ids):
    """Fake P and D servers that record the request each one gets."""
    seen = {}

    def handle(request):
        seen[request.url.host] = json.loads(request.content)
        if request.url.host == "prefill":
            return httpx.Response(
                200,
                json={"kv_transfer_params": P_KV, "prompt_token_ids": prompt_token_ids},
            )
        return httpx.Response(200, text="data: [DONE]\n\n")

    transport = httpx.MockTransport(handle)
    p, d = (
        httpx.AsyncClient(transport=transport, base_url=f"http://{host}/v1")
        for host in ("prefill", "decode")
    )
    return p, d, seen


async def _post(app):
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://x") as c:
        (await c.post("/v1/chat/completions", json=BODY)).raise_for_status()


def _with_ids(kv_transfer_params, prompt_token_ids):
    if prompt_token_ids is None:
        return kv_transfer_params
    return {**kv_transfer_params, "prompt_token_ids": prompt_token_ids}


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt_token_ids", [IDS, None], ids=["ids", "no-ids"])
async def test_toy_proxy(prompt_token_ids):
    path = ROOT / "tests/v1/kv_connector/nixl_integration/toy_proxy_server.py"
    proxy = runpy.run_path(str(path))
    p, d, seen = _servers(prompt_token_ids)
    state = proxy["app"].state
    state.prefill_clients, state.decode_clients = [{"client": p}], [{"client": d}]
    state.prefill_iterator = state.decode_iterator = itertools.repeat(0)

    await _post(proxy["app"])

    assert seen["prefill"]["return_token_ids"] is True
    assert seen["decode"] == {
        **BODY,
        "kv_transfer_params": _with_ids(P_KV, prompt_token_ids),
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt_token_ids", [IDS, None], ids=["ids", "no-ids"])
async def test_multiturn_proxy(prompt_token_ids):
    proxy = runpy.run_path(str(EXAMPLES / "disagg_proxy_multiturn.py"))
    p, d, seen = _servers(prompt_token_ids)
    state = proxy["app"].state
    state.prefill_clients = [proxy["ServiceClient"](p, "prefill", 8100, 0)]
    state.decode_clients = [proxy["ServiceClient"](d, "decode", 8200, 0)]
    state.prefill_iter = state.decode_iter = itertools.repeat(0)

    await _post(proxy["app"])

    assert seen["prefill"]["return_token_ids"] is True
    p_kv = {**P_KV, "remote_host": "prefill"}
    assert seen["decode"] == {
        **BODY,
        "kv_transfer_params": _with_ids(p_kv, prompt_token_ids),
        "stream": True,
    }
