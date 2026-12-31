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


async def _run_failure_benchmark(
    tmp_path: Path, backend: str, endpoint: str, prompts: list[str], *extra_args: str
):
    async def handle(request: web.Request) -> web.Response:
        body = await request.json()
        if "cache_salt" in body:
            return web.Response(status=502)  # Warmup, not a measured failure.
        prompt = body.get("prompt", body.get("input"))
        if prompt == "invalid":
            return web.Response(text="not JSON\n\n")
        if prompt == "interrupted":
            return web.Response(
                text='data: {"choices":[{"text":"hi"}]}\n\n'
                'data: {"error":{"message":"aborted"}}\n\n'
            )
        if prompt != "ok":
            return web.Response(status=int(prompt))
        if backend == "openai":
            return web.Response(
                text='data: {"choices":[{"text":"hi"}]}\n\n'
                'data: {"choices":[{"text":"!"}]}\n\ndata: [DONE]\n\n'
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
        *extra_args,
    )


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
    await _run_failure_benchmark(tmp_path, backend, endpoint, prompts)
    saved = json.loads((tmp_path / "result.json").read_text())
    assert saved["completed"] == 1
    assert saved["failed_by_status"] == {"429": 2, "503": 1, "unknown": 1}
    assert "errors" not in saved
    assert "429=2, 503=1, unknown=1" in capsys.readouterr().out


@pytest.mark.skip_global_cleanup
@pytest.mark.asyncio
async def test_timeline_preserves_successful_request_indices(tmp_path: Path):
    await _run_failure_benchmark(
        tmp_path,
        "openai",
        "/v1/completions",
        ["503", "ok", "interrupted"],
        "--disable-shuffle",
        "--plot-timeline",
        "--save-detailed",
    )
    saved = json.loads((tmp_path / "result.json").read_text())
    assert saved["completed"] == 1
    assert saved["failed"] == 2
    assert len(saved["ttfts"]) == 3
    assert "timeline" not in saved
    html = (tmp_path / "result.timeline.html").read_text()
    assert "Req 1" in html
    assert "Req 0" not in html
    assert "Req 2" not in html


@pytest.mark.skip_global_cleanup
@pytest.mark.asyncio
async def test_timeline_all_failed(tmp_path: Path):
    with pytest.warns(UserWarning, match="No successful requests"):
        await _run_failure_benchmark(
            tmp_path, "openai", "/v1/completions", ["503"], "--plot-timeline"
        )
    assert not (tmp_path / "result.timeline.html").exists()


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
