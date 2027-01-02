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
from typing import Any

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
    async with TestServer(app) as server:
        base_url = str(server.make_url("")).rstrip("/")
        await benchmark(
            task_type=TaskType.GENERATION,
            endpoint_type="openai",
            api_url=f"{base_url}/v1/completions",
            base_url=base_url,
            model_id="stub",
            model_name="stub",
            tokenizer=None,
            input_requests=[
                SampleRequest(prompt="main", prompt_len=1, expected_output_len=1)
            ],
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
            extra_body=None,
            ready_check_timeout_sec=0,
            probe_request_rate=rate,
        )
    return arrivals


@pytest.mark.parametrize("probe_delay", [0.2, 0.4])
def test_probe_interval_counts_from_probe_start(probe_delay: float):
    interval = 0.25
    arrivals = asyncio.run(_probe_arrivals(1 / interval, probe_delay))
    gaps = [b - a for a, b in zip(arrivals, arrivals[1:])]
    # Pacing from each reply would add probe_delay, beyond the 0.1 tolerance.
    assert gaps[:2] == pytest.approx([max(interval, probe_delay)] * 2, abs=0.1)


@pytest.mark.parametrize("probe_delay", [0.0, 0.2])
def test_probe_shutdown_does_not_wait_for_next_interval(probe_delay: float):
    async def _run() -> tuple[int, float, dict[str, Any]]:
        arrivals: list[float] = []
        probe_seen = asyncio.Event()

        async def completions(request: web.Request) -> web.Response:
            if (await request.json())["prompt"] == "main":
                await asyncio.wait_for(probe_seen.wait(), timeout=5)
            else:
                arrivals.append(time.perf_counter())
                probe_seen.set()
                if probe_delay > 0:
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
        async with TestServer(app) as server:
            base_url = str(server.make_url("")).rstrip("/")
            start = time.perf_counter()
            result = await benchmark(
                task_type=TaskType.GENERATION,
                endpoint_type="openai",
                api_url=f"{base_url}/v1/completions",
                base_url=base_url,
                model_id="stub",
                model_name="stub",
                tokenizer=None,
                input_requests=[
                    SampleRequest(prompt="main", prompt_len=1, expected_output_len=1)
                ],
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
                extra_body=None,
                ready_check_timeout_sec=0,
                probe_request_rate=0.5,
            )
            elapsed = time.perf_counter() - start
        return len(arrivals), elapsed, result

    num_probes, elapsed, result = asyncio.run(_run())
    assert num_probes == 1
    assert result["probe_completed"] == 1
    # With probe_request_rate=0.5 (2.0s interval), shutdown should return
    # promptly rather than sleeping out the remaining probe interval.
    assert elapsed < 0.8, f"benchmark hung waiting for next probe ({elapsed:.2f}s)"
