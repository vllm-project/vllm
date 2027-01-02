# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Failure reporting and cache fill in the Python serving benchmark."""

import asyncio
import json
from pathlib import Path

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from vllm.benchmarks.datasets import SampleRequest
from vllm.benchmarks.serve import add_cli_args, main_async
from vllm.utils.argparse_utils import FlexibleArgumentParser


async def _run_benchmark(
    app: web.Application,
    tmp_path: Path,
    prompts: list[str],
    *extra_args: str,
    num_prompts: int | None = None,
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
                f"--num-prompts={num_prompts or len(prompts)}",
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
async def test_cache_fill_finishes_before_measured_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Fill requests must match measured ones in everything the prefix cache keys
    on (no salt, same LoRA assignment), finish first, and stay out of the results."""
    prompts = ["a", "b", "c", "d", "e"]
    samples = [
        SampleRequest(prompt=p, prompt_len=1, expected_output_len=7) for p in prompts
    ]
    monkeypatch.setattr(
        "vllm.benchmarks.serve.get_samples",
        lambda args, _: samples[: args.num_prompts],
    )
    events = []

    async def completions(request: web.Request) -> web.Response:
        body = await request.json()
        assert "cache_salt" not in body
        events.append(("start", body["prompt"], body["model"], body["max_tokens"]))
        await asyncio.sleep(0.2 if body["prompt"] in "ab" else 0.01)
        events.append(("end", body["prompt"]))
        return web.Response(
            text='data: {"choices":[{"text":"hi"}]}\n\ndata: [DONE]\n\n'
        )

    app = web.Application()
    app.router.add_post("/v1/completions", completions)
    result = await _run_benchmark(
        app,
        tmp_path,
        prompts,
        "--num-cache-fill-prompts=2",
        "--lora-modules",
        "x",
        "y",
        "--lora-assignment=round-robin",
        num_prompts=3,
    )

    assert sorted(e for e in events[:4] if e[0] == "start") == [
        ("start", "a", "x", 7),
        ("start", "b", "y", 7),
    ]
    assert sorted(e for e in events[4:] if e[0] == "start") == [
        ("start", "c", "x", 7),
        ("start", "d", "y", 7),
        ("start", "e", "x", 7),
    ]
    assert result["completed"] == 3
    assert result["num_prompts"] == 3
    assert result["num_cache_fill_prompts"] == 2
    # A server that is slow only while the cache is cold must not go unnoticed.
    assert result["cache_fill_duration"] >= 0.2
    assert result["cache_fill_mean_ttft_ms"] >= 200 > result["mean_ttft_ms"]


@pytest.mark.skip_global_cleanup
@pytest.mark.asyncio
async def test_failed_cache_fill_stops_the_run(tmp_path: Path):
    prompts = []

    async def completions(request: web.Request) -> web.Response:
        prompts.append((await request.json())["prompt"])
        return web.Response(status=503)

    app = web.Application()
    app.router.add_post("/v1/completions", completions)
    with pytest.raises(ValueError, match="2 of 2 cache fill requests failed"):
        await _run_benchmark(
            app,
            tmp_path,
            ["a", "b", "c"],
            "--num-cache-fill-prompts=2",
            "--disable-shuffle",
            num_prompts=1,
        )
    assert sorted(prompts) == ["a", "b"]


@pytest.mark.skip_global_cleanup
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "num_prompts,error",
    [(2, "need 4 prompts, but the dataset gave 3"), (-1, "positive")],
)
async def test_cache_fill_needs_enough_distinct_prompts(
    num_prompts, error, tmp_path: Path
):
    """Oversampling or a short draw would silently measure filled or fewer prompts."""
    with pytest.raises(ValueError, match=error):
        await _run_benchmark(
            web.Application(),
            tmp_path,
            ["a", "b", "c"],
            "--num-cache-fill-prompts=2",
            num_prompts=num_prompts,
        )


@pytest.mark.skip_global_cleanup
@pytest.mark.asyncio
async def test_cache_fill_rejects_requests_with_several_prompts(tmp_path: Path):
    """The fill is counted in prompts, but the requests are split after batching."""
    with pytest.raises(ValueError, match="does not support .*--random-batch-size"):
        await _run_benchmark(
            web.Application(),
            tmp_path,
            ["a", "b"],
            "--num-cache-fill-prompts=1",
            "--random-batch-size=2",
        )
