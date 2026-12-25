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


@pytest.mark.skip_global_cleanup
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "backend,endpoint",
    [("openai", "/v1/completions"), ("openai-embeddings", "/v1/embeddings")],
)
async def test_measured_failures_by_status(
    backend: str, endpoint: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    dataset = tmp_path / "requests.jsonl"
    prompts = ["ok", "503", "429", "429", "invalid"]
    dataset.write_text("".join(json.dumps({"prompt": p}) + "\n" for p in prompts))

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
    parser = FlexibleArgumentParser()
    add_cli_args(parser)
    async with TestServer(app) as server:
        args = parser.parse_args(
            [
                f"--base-url={str(server.make_url('')).rstrip('/')}",
                "--model=stub",
                f"--backend={backend}",
                f"--endpoint={endpoint}",
                "--dataset-name=custom",
                f"--dataset-path={dataset}",
                "--skip-tokenizer-init",
                f"--num-prompts={len(prompts)}",
                "--ready-check-timeout-sec=0",
                "--num-warmups=1",
                "--save-result",
                f"--result-dir={tmp_path}",
                "--result-filename=result.json",
            ]
        )
        await main_async(args)

    saved = json.loads((tmp_path / "result.json").read_text())
    assert saved["client"] == "python"
    assert saved["completed"] == 1
    assert saved["failed_by_status"] == {"429": 2, "503": 1, "unknown": 1}
    assert "errors" not in saved
    assert "429=2, 503=1, unknown=1" in capsys.readouterr().out
