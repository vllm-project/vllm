# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`vllm bench serve --probe-request-rate` starts a probe every `1 / rate`
seconds, or right after the previous one if it took longer, so slow probes are
not sampled less often.

Driven against a stub OpenAI completions server: no GPU or model.
"""

import asyncio
import json
import time

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from vllm.benchmarks.datasets import SampleRequest
from vllm.benchmarks.serve import TaskType, benchmark

pytestmark = pytest.mark.skip_global_cleanup


async def _probe_arrivals(rate: float, probe_delay: float) -> list[float]:
    """Runs one measured request that stays open until 3 probes have arrived,
    with each probe reply delayed by `probe_delay`. Returns probe arrival times.
    """
    arrivals: list[float] = []
    enough_probes = asyncio.Event()

    async def completions(request: web.Request) -> web.Response:
        if (await request.json())["prompt"] == "main":
            await asyncio.wait_for(enough_probes.wait(), timeout=10)
        else:
            arrivals.append(time.perf_counter())
            if len(arrivals) == 3:
                enough_probes.set()
            await asyncio.sleep(probe_delay)
        body = "".join(
            f"data: {json.dumps(chunk)}\n\n"
            for chunk in (
                {"choices": [{"text": "hi"}]},
                {"usage": {"prompt_tokens": 1, "completion_tokens": 1}},
            )
        )
        return web.Response(
            text=body + "data: [DONE]\n\n", content_type="text/event-stream"
        )

    app = web.Application()
    app.router.add_post("/v1/completions", completions)
    sample = SampleRequest(prompt="main", prompt_len=1, expected_output_len=1)
    await _run_with_probes(app, sample, rate, "openai", "/v1/completions")
    return arrivals


async def _run_with_probes(
    app: web.Application,
    sample: SampleRequest,
    rate: float,
    backend: str,
    path: str,
    extra_body: dict | None = None,
):
    async with TestServer(app) as server:
        base_url = str(server.make_url("")).rstrip("/")
        await benchmark(
            task_type=TaskType.GENERATION,
            endpoint_type=backend,
            api_url=base_url + path,
            base_url=base_url,
            model_id="stub",
            model_name="stub",
            tokenizer=None,
            input_requests=[sample],
            logprobs=None,
            request_rate=float("inf"),
            burstiness=1.0,
            disable_tqdm=True,
            num_warmups=0,
            profile=False,
            selected_percentile_metrics=["e2el"],
            selected_percentiles=[99.0],
            ignore_eos=False,
            goodput_config_dict={},
            max_concurrency=1,
            lora_modules=None,
            extra_headers=None,
            extra_body=extra_body,
            ready_check_timeout_sec=0,
            probe_request_rate=rate,
        )


@pytest.mark.parametrize("probe_delay", [0.2, 0.4])
def test_probe_interval_counts_from_probe_start(probe_delay: float):
    interval = 0.25
    arrivals = asyncio.run(_probe_arrivals(1 / interval, probe_delay))
    gaps = [b - a for a, b in zip(arrivals, arrivals[1:])]
    # Pacing from each reply would add probe_delay, beyond the 0.1 tolerance.
    assert gaps[:2] == pytest.approx([max(interval, probe_delay)] * 2, abs=0.1)


@pytest.mark.asyncio
async def test_chat_probes_ignore_per_request_tools():
    tools = [{"type": "function", "function": {"name": "add"}}]
    messages = [{"role": "user", "content": "What is 2+2?"}]
    main_requests, probes = [], []
    probe_received = asyncio.Event()

    async def chat(request: web.Request) -> web.Response:
        payload = await request.json()
        if payload["messages"] == messages:
            main_requests.append(payload)
            await asyncio.wait_for(probe_received.wait(), timeout=10)
        else:
            probes.append(payload)
            probe_received.set()
        return web.Response(
            text='data: {"choices":[{"delta":{"content":"4"}}]}\n\n'
            'data: {"usage":{"completion_tokens":1}}\n\ndata: [DONE]\n\n',
            content_type="text/event-stream",
        )

    sample = SampleRequest(
        prompt="What is 2+2?",
        prompt_len=6,
        expected_output_len=8,
        chat_messages=messages,
        request_overrides={"tools": tools, "tool_choice": "auto"},
    )
    app = web.Application()
    app.router.add_post("/v1/chat/completions", chat)
    await _run_with_probes(
        app,
        sample,
        10,
        "openai-chat",
        "/v1/chat/completions",
        extra_body={"temperature": 0.3},
    )

    assert len(main_requests) == 1
    assert main_requests[0]["tools"] == tools
    assert main_requests[0]["tool_choice"] == "auto"
    assert probes
    for probe in probes:
        assert "tools" not in probe
        assert "tool_choice" not in probe
        assert probe["temperature"] == 0.3
