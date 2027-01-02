# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Failure reporting in the Python serving benchmark."""

import json
from pathlib import Path

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from vllm.benchmarks.serve import add_cli_args, main_async
from vllm.utils.argparse_utils import FlexibleArgumentParser


async def _run_benchmark(
    app: web.Application, tmp_path: Path, prompts: list[str], *extra_args: str
):
    dataset = tmp_path / "requests.jsonl"
    dataset.write_text("".join(json.dumps({"prompt": p}) + "\n" for p in prompts))
    parser = FlexibleArgumentParser()
    add_cli_args(parser)
    async with TestServer(app) as server:
        args = parser.parse_args(
            [
                f"--base-url={str(server.make_url('')).rstrip('/')}",
                "--model=stub",
                "--dataset-name=custom",
                f"--dataset-path={dataset}",
                "--skip-tokenizer-init",
                f"--num-prompts={len(prompts)}",
                "--ready-check-timeout-sec=0",
                *extra_args,
            ]
        )
        return await main_async(args)


@pytest.mark.skip_global_cleanup
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "backend,endpoint",
    [("openai", "/v1/completions"), ("openai-embeddings", "/v1/embeddings")],
)
async def test_measured_failures_by_status(
    backend: str, endpoint: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    prompts = ["ok", "503", "429", "429", "invalid"]

    async def handle(request: web.Request) -> web.Response:
        body = await request.json()
        if "cache_salt" in body:
            return web.Response(status=502)  # Warmup, not a measured failure.
        prompt = body.get("prompt", body.get("input"))
        if prompt == "invalid":
            return web.Response(text="not JSON\n\n")
        if prompt != "ok":
            return web.Response(status=int(prompt))
        if backend == "openai":
            return web.Response(
                text='data: {"choices":[{"text":"hi"}]}\n\ndata: [DONE]\n\n'
            )
        return web.json_response({"usage": {"prompt_tokens": 1}})

    app = web.Application()
    app.router.add_post(endpoint, handle)
    await _run_benchmark(
        app,
        tmp_path,
        prompts,
        f"--backend={backend}",
        f"--endpoint={endpoint}",
        "--num-warmups=1",
        "--save-result",
        f"--result-dir={tmp_path}",
        "--result-filename=result.json",
    )

    saved = json.loads((tmp_path / "result.json").read_text())
    assert saved["completed"] == 1
    assert saved["failed_by_status"] == {"429": 2, "503": 1, "unknown": 1}
    assert "errors" not in saved
    assert "429=2, 503=1, unknown=1" in capsys.readouterr().out


@pytest.mark.skip_global_cleanup
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "start_status,expected",
    [(200, ["start", "stop"]), (409, ["start"]), (502, ["start", "stop"])],
)
async def test_profile_cleanup_after_start(start_status, expected, tmp_path: Path):
    calls = []

    async def profile(request: web.Request) -> web.Response:
        cmd = request.match_info["cmd"]
        calls.append(cmd)
        return web.Response(status=start_status if cmd == "start" else 200)

    async def completions(request: web.Request) -> web.Response:
        return web.Response(
            text='data: {"choices":[{"text":"hi"}]}\n\ndata: [DONE]\n\n'
        )

    app = web.Application()
    app.router.add_post("/{cmd}_profile", profile)
    app.router.add_post("/v1/completions", completions)
    result = await _run_benchmark(app, tmp_path, ["hello"], "--profile")

    assert result["completed"] == 1
    assert calls == expected


@pytest.mark.skip_global_cleanup
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "after,expected_rate",
    [
        ((60, 120, 40, 120, 30), None),
        ((60, 120, 100, 120, 55), None),
        ((50, 120, 80, 120, 45), None),
        ((60, 120, 80, 90, 50), None),
        ((60, 120, 80, 120, 44), None),
        ((60, 120, 80, 120, 56), None),
        ((60, 120, 80, 120, 50), 50.0),
    ],
)
async def test_spec_decode_counter_deltas(tmp_path: Path, after, expected_rate):
    counters = (50, 100, 70, 100, 45)

    async def metrics(request: web.Request) -> web.Response:
        drafts, drafted, accepted, verified, accepted_first = counters
        return web.Response(
            text=f"""vllm:spec_decode_num_drafts_total {drafts}
vllm:spec_decode_num_draft_tokens_total {drafted}
vllm:spec_decode_num_accepted_tokens_total {accepted}
vllm:spec_decode_num_verified_tokens_total {verified}
vllm:spec_decode_num_draft_tokens_per_pos_total{{position="0"}} {drafts}
vllm:spec_decode_num_accepted_tokens_per_pos_total{{position="0"}} {accepted_first}
"""
        )

    async def completions(request: web.Request) -> web.Response:
        nonlocal counters
        counters = after
        return web.Response(
            text='data: {"choices":[{"text":"hi"}]}\n\ndata: [DONE]\n\n'
        )

    app = web.Application()
    app.router.add_get("/metrics", metrics)
    app.router.add_post("/v1/completions", completions)
    if expected_rate is None:
        with pytest.warns(UserWarning, match="inconsistent counter deltas"):
            result = await _run_benchmark(app, tmp_path, ["hello"])
        assert not any(key.startswith("spec_decode_") for key in result)
    else:
        result = await _run_benchmark(app, tmp_path, ["hello"])
        assert result["spec_decode_acceptance_rate"] == expected_rate
        assert result["spec_decode_acceptance_length"] == 2.0
        assert result["spec_decode_per_position_acceptance_rates"] == [0.5]
    assert result["completed"] == 1
    assert result["request_throughput"] > 0
