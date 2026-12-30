# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise tokenizer-free custom datasets through the benchmark CLI."""

import json
from pathlib import Path

import numpy as np
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import TokenizersBackend

from vllm.benchmarks.lib.endpoint_request_func import RequestFuncOutput
from vllm.benchmarks.serve import add_cli_args, calculate_metrics, main_async
from vllm.utils.argparse_utils import FlexibleArgumentParser

# Exact prompt payload from the failing benchmark run against a
# Prithvi-EO-2.0 pooling endpoint (URL-in / base64-out format).
_PRITHVI_PROMPT = {
    "data": {
        "data": "https://huggingface.co/christian-pinto/Prithvi-EO-2.0-300M-TL-VLLM/resolve/main/India_900498_S2Hand.tif",
        "data_format": "url",
        "out_data_format": "b64_json",
        "indices": [1, 2, 3, 8, 11, 12],
    },
    "priority": 0,
    "softmax": False,
}


@pytest.mark.benchmark
@pytest.mark.skip_global_cleanup
@pytest.mark.asyncio
async def test_custom_pooling_sends_object_prompt_without_tokenizer(
    tmp_path: Path,
) -> None:
    dataset_path = tmp_path / "pooling.jsonl"
    dataset_path.write_text(json.dumps({"prompt": _PRITHVI_PROMPT}) + "\n")
    received = []

    async def pooling(request: web.Request) -> web.Response:
        received.append(await request.json())
        return web.json_response({"usage": {"prompt_tokens": 1}})

    app = web.Application()
    app.router.add_post("/pooling", pooling)
    parser = FlexibleArgumentParser()
    add_cli_args(parser)
    async with TestServer(app) as server:
        args = parser.parse_args(
            [
                "--base-url",
                str(server.make_url("")).rstrip("/"),
                "--model",
                "prithvi",
                "--backend",
                "vllm-pooling",
                "--endpoint",
                "/pooling",
                "--dataset-name",
                "custom",
                "--dataset-path",
                str(dataset_path),
                "--skip-tokenizer-init",
                "--num-prompts",
                "1",
                "--ready-check-timeout-sec",
                "0",
            ]
        )
        await main_async(args)

    [payload] = received
    assert "input" not in payload
    assert {key: payload[key] for key in _PRITHVI_PROMPT} == _PRITHVI_PROMPT


@pytest.mark.benchmark
@pytest.mark.skip_global_cleanup
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "counts,expect_tpot",
    [
        ([2], True),
        ([None], False),
        ([1], False),
        ([2, None], False),
        ([2, 0], False),
        ([2, 1], True),
    ],
)
async def test_stream_latency_without_tokenizer(
    tmp_path: Path, counts: list[int | None], expect_tpot: bool
):
    result = await _run_stream_benchmark(tmp_path, counts, "--save-detailed")

    assert result["completed"] == len(counts)
    assert "num_goodput_requests_with_unknown_tpot" not in result
    assert ("p99_tpot_ms" in result) == expect_tpot
    assert result["p99_ttft_ms"] == pytest.approx(
        np.percentile(result["ttfts"], 99) * 1000
    )
    if all(count == 1 for count in counts):
        assert "p99_itl_ms" not in result
    else:
        itls = [t for row in result["itls"] for t in row]
        assert result["p99_itl_ms"] == pytest.approx(np.percentile(itls, 99) * 1000)


async def _run_stream_benchmark(
    tmp_path: Path, counts: list[int | None], *extra_args: str
):
    dataset = tmp_path / "prompts.jsonl"
    dataset.write_text('{"prompt": "hello"}\n' * len(counts))
    replies = iter(counts)

    async def completions(request: web.Request) -> web.Response:
        count = next(replies)
        chunks = 1 if count == 1 else 2
        events = [{"choices": [{"text": "hi"}]} for _ in range(chunks)]
        if count is not None:
            events.append({"usage": {"completion_tokens": count}})
        body = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
        return web.Response(
            text=body + "data: [DONE]\n\n", content_type="text/event-stream"
        )

    app = web.Application()
    app.router.add_post("/v1/completions", completions)
    parser = FlexibleArgumentParser()
    add_cli_args(parser)
    async with TestServer(app) as server:
        args = parser.parse_args(
            [
                "--base-url",
                str(server.make_url("")).rstrip("/"),
                "--model",
                "test",
                "--backend",
                "openai",
                "--dataset-name",
                "custom",
                "--dataset-path",
                str(dataset),
                "--skip-tokenizer-init",
                "--num-prompts",
                str(len(counts)),
                "--ready-check-timeout-sec",
                "0",
                *extra_args,
            ]
        )
        return await main_async(args)


@pytest.mark.skip_global_cleanup
def test_unknown_tpot_only_counts_requests_meeting_other_objectives():
    outputs = [
        RequestFuncOutput(success=True, ttft=0.1, latency=0.2),
        RequestFuncOutput(success=False),
        RequestFuncOutput(success=True, ttft=0.03, latency=0.03, output_tokens=1),
        RequestFuncOutput(success=True, ttft=0.03, latency=0.4),
        RequestFuncOutput(success=True, ttft=0.03, latency=0.2),
    ]
    metrics, _ = calculate_metrics(
        [], outputs, 2.0, None, [], {"ttft": 50, "tpot": 0, "e2el": 300}
    )
    assert metrics.request_goodput == 1.0
    assert metrics.num_goodput_requests_with_unknown_tpot == 1


@pytest.mark.skip_global_cleanup
def test_tokenizer_fallback_resolves_unknown_tpot():
    backend = Tokenizer(WordLevel({"red": 0, "green": 1, "blue": 2}))
    backend.pre_tokenizer = Whitespace()
    tokenizer = TokenizersBackend(tokenizer_object=backend)
    output = RequestFuncOutput(
        success=True, generated_text="red green blue", ttft=0.05, latency=0.25
    )
    metrics, lengths = calculate_metrics(
        [], [output], 1.0, tokenizer, [], {"tpot": 200}
    )
    assert lengths == [3]
    assert metrics.request_goodput == 1.0
    assert metrics.num_goodput_requests_with_unknown_tpot == 0


@pytest.mark.skip_global_cleanup
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "counts,goal,expected",
    [
        ([2, 1], "tpot:0", 0),
        ([2, None], "tpot:0", 1),
        ([2, 0], "tpot:0", 1),
        ([None] * 3, "tpot:0", 3),
        ([None], "ttft:50", None),
        ([None], "e2el:50", None),
    ],
)
async def test_goodput_with_unknown_tpot(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    counts: list[int | None],
    goal: str,
    expected: int | None,
):
    await _run_stream_benchmark(
        tmp_path,
        counts,
        "--goodput",
        goal,
        "--save-result",
        f"--result-dir={tmp_path}",
        "--result-filename=result.json",
    )
    saved = json.loads((tmp_path / "result.json").read_text())
    key = "num_goodput_requests_with_unknown_tpot"
    if expected is None:
        assert key not in saved
    else:
        assert saved[key] == expected
    out = capsys.readouterr().out
    assert out.count("Request goodput may be overstated") == (1 if expected else 0)
    if expected:
        assert f"TPOT could not be measured for {expected} " in out
