# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from vllm.benchmarks import serve
from vllm.benchmarks.datasets import SampleRequest
from vllm.utils.argparse_utils import FlexibleArgumentParser

pytestmark = pytest.mark.skip_global_cleanup


@pytest.mark.parametrize(
    ("base_url", "endpoint", "expected"),
    [
        (
            "http://localhost:8000/v1",
            "/completions",
            "http://localhost:8000/reset_prefix_cache",
        ),
        (
            "http://localhost:8000/v1/",
            "/completions",
            "http://localhost:8000/reset_prefix_cache",
        ),
        (
            "http://localhost:8000",
            "/v1/completions",
            "http://localhost:8000/reset_prefix_cache",
        ),
        (
            "http://localhost:8000/tenant/v1",
            "/v1/completions",
            "http://localhost:8000/tenant/v1/reset_prefix_cache",
        ),
        (
            "http://localhost:8000/tenant/v1",
            "/custom",
            "http://localhost:8000/tenant/v1/reset_prefix_cache",
        ),
        (
            "http://localhost:8000/v1",
            "/pooling",
            "http://localhost:8000/v1/reset_prefix_cache",
        ),
        (
            "http://localhost:8000/proxy/v1",
            "chat/completions?stream=true",
            "http://localhost:8000/proxy/reset_prefix_cache",
        ),
    ],
)
def test_get_reset_prefix_cache_url(base_url, endpoint, expected):
    assert serve._get_reset_prefix_cache_url(base_url, endpoint) == expected


def test_reset_prefix_cache_cli_is_opt_in():
    parser = FlexibleArgumentParser()
    serve.add_cli_args(parser)

    assert parser.parse_args([]).reset_prefix_cache is False
    assert parser.parse_args(["--reset-prefix-cache"]).reset_prefix_cache is True


@pytest.mark.asyncio
async def test_benchmark_resets_after_warmups():
    events = []

    async def completions(request):
        events.append(request.path)
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        for chunk in (
            {"choices": [{"text": "hi"}]},
            {"usage": {"prompt_tokens": 1, "completion_tokens": 1}},
        ):
            await response.write(f"data: {json.dumps(chunk)}\n\n".encode())
        await response.write(b"data: [DONE]\n\n")
        return response

    async def reset_prefix_cache(request):
        assert request.headers["Authorization"] == "Bearer test-token"
        assert request.query["reset_external"] == "true"
        events.append(request.path)
        return web.json_response({"success": True})

    app = web.Application()
    app.router.add_post("/v1/completions", completions)
    app.router.add_post("/reset_prefix_cache", reset_prefix_cache)
    server = TestServer(app)
    client = TestClient(server)
    await client.start_server()
    try:
        base_url = str(server.make_url("")).rstrip("/")
        await serve.benchmark(
            task_type=serve.TaskType.GENERATION,
            endpoint_type="openai",
            api_url=f"{base_url}/v1/completions",
            base_url=base_url,
            model_id="test-model",
            model_name="test-model",
            tokenizer=None,
            input_requests=[
                SampleRequest(prompt="hello", prompt_len=1, expected_output_len=1)
            ],
            logprobs=None,
            request_rate=float("inf"),
            burstiness=1.0,
            disable_tqdm=True,
            num_warmups=2,
            profile=False,
            selected_percentile_metrics=["ttft"],
            selected_percentiles=[50],
            ignore_eos=True,
            goodput_config_dict={},
            max_concurrency=None,
            lora_modules=None,
            extra_headers={"Authorization": "Bearer test-token"},
            extra_body={},
            ready_check_timeout_sec=30,
            reset_prefix_cache_url=f"{base_url}/reset_prefix_cache",
        )
    finally:
        await client.close()

    assert events == [
        "/v1/completions",  # ready check
        "/v1/completions",  # warmup 1
        "/v1/completions",  # warmup 2
        "/reset_prefix_cache",
        "/v1/completions",  # measured request
    ]


@pytest.mark.asyncio
async def test_reset_prefix_cache_requests_external_reset():
    async def reset_prefix_cache(request):
        assert request.query == {"reset_external": "true"}
        return web.json_response({"success": True})

    app = web.Application()
    app.router.add_post("/reset_prefix_cache", reset_prefix_cache)
    async with TestServer(app) as server, aiohttp.ClientSession() as session:
        await serve._reset_prefix_cache(
            session,
            str(server.make_url("/reset_prefix_cache")),
            None,
        )


@pytest.mark.asyncio
async def test_reset_prefix_cache_404_has_actionable_error():
    server = TestServer(web.Application())
    client = TestClient(server)
    await client.start_server()
    try:
        with pytest.raises(RuntimeError) as exc_info:
            await serve._reset_prefix_cache(
                client.session,
                str(server.make_url("/reset_prefix_cache")),
                None,
            )
    finally:
        await client.close()

    message = str(exc_info.value)
    assert "HTTP 404" in message
    assert "VLLM_SERVER_DEV_MODE=1" in message
    assert "--enable-cache-reset" in message
    assert "--no-enable-prefix-caching" in message


@pytest.mark.asyncio
async def test_reset_prefix_cache_server_error_propagates():
    async def reset_prefix_cache(request):
        return web.Response(status=500)

    app = web.Application()
    app.router.add_post("/reset_prefix_cache", reset_prefix_cache)
    async with TestServer(app) as server, aiohttp.ClientSession() as session:
        with pytest.raises(aiohttp.ClientResponseError) as exc_info:
            await serve._reset_prefix_cache(
                session,
                str(server.make_url("/reset_prefix_cache")),
                None,
            )

    assert exc_info.value.status == 500


@pytest.mark.asyncio
async def test_reset_prefix_cache_rejected_response_fails():
    async def reset_prefix_cache(request):
        return web.json_response({"success": False})

    app = web.Application()
    app.router.add_post("/reset_prefix_cache", reset_prefix_cache)
    server = TestServer(app)
    client = TestClient(server)
    await client.start_server()
    try:
        with pytest.raises(RuntimeError, match="did not confirm"):
            await serve._reset_prefix_cache(
                client.session,
                str(server.make_url("/reset_prefix_cache")),
                None,
            )
    finally:
        await client.close()
