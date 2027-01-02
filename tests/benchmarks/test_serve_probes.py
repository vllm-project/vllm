# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`vllm bench serve --probe-request-rate` starts a probe every `1 / rate`
seconds, or right after the previous one if it took longer, so slow probes are
not sampled less often.

Driven against stub completions and rerank endpoints: no GPU or model.
"""

import asyncio
import json
import time

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from vllm.benchmarks.datasets import SampleRequest
from vllm.benchmarks.serve import TaskType, add_cli_args, benchmark, main_async
from vllm.utils.argparse_utils import FlexibleArgumentParser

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
    await _run_with_probes(
        app,
        task_type=TaskType.GENERATION,
        backend="openai",
        endpoint="/v1/completions",
        sample=SampleRequest(prompt="main", prompt_len=1, expected_output_len=1),
        rate=rate,
    )
    return arrivals


async def _run_with_probes(
    app: web.Application,
    *,
    task_type: TaskType,
    backend: str,
    endpoint: str,
    sample: SampleRequest,
    rate: float,
):
    async with TestServer(app) as server:
        base_url = str(server.make_url("")).rstrip("/")
        return await benchmark(
            task_type=task_type,
            endpoint_type=backend,
            api_url=base_url + endpoint,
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
            extra_body=None,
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
async def test_rerank_probes_send_query_and_document():
    received = []

    async def rerank(request: web.Request) -> web.Response:
        received.append(await request.json())
        return web.json_response(
            {
                "id": "rerank-test",
                "model": "stub",
                "results": [{"index": 0, "relevance_score": 1.0}],
                "usage": {"prompt_tokens": 3, "total_tokens": 3},
            }
        )

    app = web.Application()
    app.router.add_post("/v1/rerank", rerank)
    result = await _run_with_probes(
        app,
        task_type=TaskType.POOLING,
        backend="vllm-rerank",
        endpoint="/v1/rerank",
        sample=SampleRequest(
            prompt=["main", "doc"], prompt_len=3, expected_output_len=0
        ),
        rate=10,
    )

    probes = [body for body in received if body["query"] != "main"]
    assert result["completed"] == 1
    assert result["probe_completed"] == len(probes) >= 1
    for probe in probes:
        assert isinstance(probe["query"], str) and probe["query"].strip()
        docs = probe["documents"]
        assert isinstance(docs, list) and len(docs) == 1
        assert isinstance(docs[0], str) and docs[0].strip()


@pytest.mark.asyncio
async def test_openai_audio_rejects_probes_before_model_discovery():
    parser = FlexibleArgumentParser()
    add_cli_args(parser)
    async with TestServer(web.Application()) as server:
        args = parser.parse_args(
            [
                f"--base-url={str(server.make_url('')).rstrip('/')}",
                "--backend=openai-audio",
                "--endpoint=/v1/audio/transcriptions",
                "--probe-request-rate=5",
            ]
        )
        with pytest.raises(ValueError, match="--probe-request-rate.*openai-audio"):
            await main_async(args)
